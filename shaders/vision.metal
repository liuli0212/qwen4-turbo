#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float erf_f32(float x) {
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float a = min(fabs(x), 4.0f);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    return s * (1.0f - poly * exp(-a * a));
}

inline float gelu_exact_f(float x) {
    return 0.5f * x * (1.0f + erf_f32(x * 0.7071067811865475f));
}

inline float gelu_tanh_f(float x) {
    float u = clamp(0.7978845608028654f * (x + 0.044715f * x * x * x), -15.0f, 15.0f);
    float e2 = exp(-2.0f * fabs(u));
    float th = ((u < 0.0f) ? -1.0f : 1.0f) * (1.0f - e2) / (1.0f + e2);
    return 0.5f * x * (1.0f + th);
}

// ============================================================================
// 0. Prepare uint8 patches [N_p, 768] -> normalized BF16 [N_p, 1536]
//    (duplicates each spatial patch across the 2 temporal frames).
//    Grid: (3, N_p, 1), TG: (256, 1, 1)
// ============================================================================
kernel void vis_prepare_patches(
    device const uchar* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant uint& N_p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint j = gid.x;
    const uint p = gid.y;
    if (j >= 768u || p >= N_p) return;
    const bfloat v = bfloat(float(src[p * 768u + j]) * (1.0f / 127.5f) - 1.0f);
    device bfloat* d = dst + p * 1536u;
    d[j] = v;
    d[j + 768u] = v;
}

// ============================================================================
// 1. Hardware BF16 MMA GEMM (64x64x32 tile, FP32 accumulation):
//    Y[M, N] = act(X[M, K] @ W[N, K]^T + bias[N]) (+ Y[M, N] if add_res == 1)
//    Requires K % 16 == 0, N % 16 == 0 (handles K % 32 == 16 tail for K=4304).
//    Grid: ((N + 63) / 64, (M + 63) / 64, 1), TG: (128, 1, 1)
// ============================================================================
template <typename OutT>
inline void vis_gemm_bf16_impl(
    device const uint4* X,
    device const uint4* W,
    device const bfloat* bias,
    device OutT* Y,
    uint M, uint N, uint K,
    uint act_mode, uint add_res,
    threadgroup bfloat (&As)[64][32],
    threadgroup bfloat (&Bs)[64][32],
    threadgroup float (&Cs)[32][64],
    uint tid, uint sg, uint2 tg
) {
    const uint n0 = tg.x * 64u;
    const uint m0 = tg.y * 64u;
    if (n0 >= N || m0 >= M) return;

    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4u; ++i)
        #pragma unroll
        for (uint j = 0; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint row_u4 = K >> 3;
    const uint r = tid >> 1;          // 0..63
    const uint c = (tid & 1u) << 4;   // 0 or 16
    const uint gm = m0 + r;
    const uint gn = n0 + r;

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        const bool k_ok = (k0 + c) < K;
        if (gm < M && k_ok) {
            const uint u = gm * row_u4 + ((k0 + c) >> 3);
            *(threadgroup uint4*)(&As[r][c + 0u]) = X[u];
            *(threadgroup uint4*)(&As[r][c + 8u]) = X[u + 1u];
        } else {
            *(threadgroup uint4*)(&As[r][c + 0u]) = uint4(0u);
            *(threadgroup uint4*)(&As[r][c + 8u]) = uint4(0u);
        }
        if (gn < N && k_ok) {
            const uint u = gn * row_u4 + ((k0 + c) >> 3);
            *(threadgroup uint4*)(&Bs[r][c + 0u]) = W[u];
            *(threadgroup uint4*)(&Bs[r][c + 8u]) = W[u + 1u];
        } else {
            *(threadgroup uint4*)(&Bs[r][c + 0u]) = uint4(0u);
            *(threadgroup uint4*)(&Bs[r][c + 8u]) = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_iters = min(32u, K - k0);
        for (uint ks = 0u; ks < k_iters; ks += 8u) {
            simdgroup_bfloat8x8 a[4], b[4];
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) {
                simdgroup_load(a[i], &As[sg_m * 32u + i * 8u][ks], 32);
                simdgroup_load(b[i], &Bs[sg_n * 32u + i * 8u][ks], 32, ulong2(0, 0), true);
            }
            #pragma unroll
            for (uint i = 0; i < 4u; ++i)
                #pragma unroll
                for (uint j = 0; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint hm = 0u; hm < 2u; ++hm) {
        if (sg_m == hm) {
            #pragma unroll
            for (uint i = 0; i < 4u; ++i)
                #pragma unroll
                for (uint j = 0; j < 4u; ++j)
                    simdgroup_store(acc[i][j], &Cs[i * 8u][sg_n * 32u + j * 8u], 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 2048u; idx += 128u) {
            const uint lr = idx >> 6, lc = idx & 63u;
            const uint om = m0 + hm * 32u + lr, on = n0 + lc;
            if (om < M && on < N) {
                float v = Cs[lr][lc] + float(bias[on]);
                if (act_mode == 1u) v = gelu_tanh_f(v);
                else if (act_mode == 2u) v = gelu_exact_f(v);
                else if (act_mode == 3u) v = float(bfloat(v));
                if (add_res != 0u) Y[om * N + on] = OutT(float(Y[om * N + on]) + v);
                else               Y[om * N + on] = OutT(v);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void vis_gemm_bf16_to_bf16(
    device const uint4* X [[buffer(0)]],
    device const uint4* W [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant uint& M [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& act_mode [[buffer(7)]],
    constant uint& add_res [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    threadgroup union {
        struct {
            bfloat As[64][32];
            bfloat Bs[64][32];
        } ab;
        float Cs[32][64];
    } smem;
    vis_gemm_bf16_impl<bfloat>(X, W, bias, Y, M, N, K, act_mode, add_res,
                               smem.ab.As, smem.ab.Bs, smem.Cs, tid, sg, tg);
}

kernel void vis_gemm_bf16_to_f32(
    device const uint4* X [[buffer(0)]],
    device const uint4* W [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant uint& M [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& act_mode [[buffer(7)]],
    constant uint& add_res [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    threadgroup union {
        struct {
            bfloat As[64][32];
            bfloat Bs[64][32];
        } ab;
        float Cs[32][64];
    } smem;
    vis_gemm_bf16_impl<float>(X, W, bias, Y, M, N, K, act_mode, add_res,
                              smem.ab.As, smem.ab.Bs, smem.Cs, tid, sg, tg);
}

// ============================================================================
// 2. Add Bilinearly-Interpolated 2D Pos Embed [2304, 1152]
//    Grid: ((1152 + 255)/256, N_patches, 1), TG: (256, 1, 1)
// ============================================================================
kernel void vis_add_pos_embed(
    device float* H [[buffer(0)]],              // [N_p, 1152]
    device const bfloat* pos_table [[buffer(1)]], // [2304, 1152]
    device const int4* interp_idx [[buffer(2)]],  // [N_p]
    device const float4* interp_w [[buffer(3)]],  // [N_p]
    constant uint& N_p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, p = gid.y;
    if (d >= 1152u || p >= N_p) return;
    int4 idx = interp_idx[p];
    float4 w = interp_w[p];
    float p0 = float(pos_table[uint(idx.x) * 1152u + d]) * float(bfloat(w.x));
    float p1 = float(pos_table[uint(idx.y) * 1152u + d]) * float(bfloat(w.y));
    float p2 = float(pos_table[uint(idx.z) * 1152u + d]) * float(bfloat(w.z));
    float p3 = float(pos_table[uint(idx.w) * 1152u + d]) * float(bfloat(w.w));
    H[p * 1152u + d] += (p0 + p1 + p2 + p3);
}

// ============================================================================
// 3. Exact FP32 LayerNorm (D = 1152, eps = 1e-6), BF16 output
//    Grid: (N_p, 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void vis_layernorm_1152(
    device const float* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device const bfloat* B [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint p [[threadgroup_position_in_grid]]
) {
    device const float* xp = X + p * 1152u;
    device bfloat* yp = Y + p * 1152u;
    float sum = 0.0f;
    for (uint d = tid; d < 1152u; d += 256u) sum += xp[d];
    sum = simd_sum(sum);

    threadgroup float sg_s[8];
    uint sg = tid >> 5, lane = tid & 31u;
    if (lane == 0u) sg_s[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mu = ((lane < 8u) ? sg_s[lane] : 0.0f);
    mu = simd_sum(mu) * (1.0f / 1152.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sq = 0.0f;
    for (uint d = tid; d < 1152u; d += 256u) {
        float diff = xp[d] - mu;
        sq += diff * diff;
    }
    sq = simd_sum(sq);
    if (lane == 0u) sg_s[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float var = ((lane < 8u) ? sg_s[lane] : 0.0f);
    var = simd_sum(var) * (1.0f / 1152.0f);
    float inv_std = rsqrt(var + 1e-6f);

    for (uint d = tid; d < 1152u; d += 256u) {
        yp[d] = bfloat((xp[d] - mu) * inv_std * float(W[d]) + float(B[d]));
    }
}

// ============================================================================
// 4. 2D Vision RoPE in-place on BF16 Q (0..1151) and K (1152..2303)
//    Computes cos/sin ONCE per patch and applies across 8 heads per TG.
//    Grid: (4, N_p, 1), TG: (36, 1, 1)
// ============================================================================
kernel void vis_apply_2d_rope(
    device bfloat* qkv [[buffer(0)]],           // [N_p, 3456]
    device const int2* patch_rc [[buffer(1)]],  // [N_p] (row, col)
    constant uint& N_p [[buffer(2)]],
    uint d [[thread_index_in_threadgroup]],     // 0..35
    uint2 tg [[threadgroup_position_in_grid]]   // x: 0..3 (8 heads/TG), y: p
) {
    const uint p = tg.y;
    if (d >= 36u || p >= N_p) return;
    const int2 rc = patch_rc[p];
    const uint k = (d < 18u) ? d : (d - 18u);
    const float coord = float((d < 18u) ? rc.x : rc.y);
    const float inv_freq = pow(10000.0f, -float(2u * k) / 36.0f);
    const float ang = coord * inv_freq;
    const float c = cos(ang), s = sin(ang);

    device bfloat* base = qkv + p * 3456u + (tg.x * 8u) * 72u;
    #pragma unroll
    for (uint h = 0; h < 8u; ++h) {
        device bfloat* vec = base + h * 72u;
        const float x0 = float(vec[d]);
        const float x1 = float(vec[d + 36u]);
        vec[d]       = bfloat(x0 * c - x1 * s);
        vec[d + 36u] = bfloat(x1 * c + x0 * s);
    }
}

// ============================================================================
// 5. Hardware BF16 MMA FlashAttention-2 (Br=32, Bc=64, D=72):
//    - 4 simdgroups x 8 query rows = 32 queries per TG
//    - Q_reg[9] kept in registers, K/V loaded via uint4 into aliased smem
//    - In-register 8x8 diagonal matrix rescale (no O_smem!)
//    - Grid: (16 heads, (frame_len + 31) / 32, grid_t), TG: (128, 1, 1)
//      tg.z isolates each temporal frame strictly within frame_len.
// ============================================================================
kernel void vis_flash_attn(
    device const uint4* qkv [[buffer(0)]],       // [N_p, 432] uint4 (3456 bfloats)
    constant uint& frame_len [[buffer(1)]],
    device bfloat* attn_out [[buffer(2)]],       // [N_p, 1152] bfloat
    constant uint& N_p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    constexpr float scale = 0.11785113019775793f; // 1 / sqrt(72)
    const uint head = tg.x;
    const uint frame_base = tg.z * frame_len;
    const uint q_base = tg.y * 32u;
    const uint head_u4 = head * 9u;              // 72 bfloats = 9 uint4

    // 9216 + 4096 + 1024 = 14,336 B (< 16 KB -> 2 TGs/core)
    threadgroup union {
        bfloat kv[64][72];      // 9216 B
        float  S[4][8][64];     // 8192 B
        float  rbuf[4][8][8];   // 1024 B
    } smem;
    threadgroup bfloat P_smem[4][8][64]; // 4096 B
    threadgroup float  diag_f[4][64];    // 1024 B

    auto scale_u4 = [](uint4 u) -> uint4 {
        bfloat4 lo = bfloat4(float4(as_type<bfloat4>(u.xy)) * scale);
        bfloat4 hi = bfloat4(float4(as_type<bfloat4>(u.zw)) * scale);
        return uint4(as_type<uint2>(lo), as_type<uint2>(hi));
    };

    for (uint idx = tid; idx < 288u; idx += 128u) {
        const uint r = idx / 9u, c = idx % 9u;
        const uint qr = q_base + r;
        *(threadgroup uint4*)(&smem.kv[r][c * 8u]) =
            (qr < frame_len) ? scale_u4(qkv[(frame_base + qr) * 432u + head_u4 + c]) : uint4(0u);
    }
    diag_f[sg][lane] = 0.0f;
    diag_f[sg][lane + 32u] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_bfloat8x8 Q_reg[9];
    simdgroup_float8x8  O_reg[9];
    #pragma unroll
    for (uint d = 0; d < 9u; ++d) {
        simdgroup_load(Q_reg[d], &smem.kv[sg * 8u][d * 8u], 72);
        O_reg[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Precompute 5 uint4 load coordinates covering 64x9 = 576 across 128 threads
    uint rr[5], cc[5];
    #pragma unroll
    for (uint s = 0; s < 5u; ++s) {
        const uint idx = tid + s * 128u;
        rr[s] = idx / 9u;
        cc[s] = idx % 9u;
    }
    const bool has4 = (tid + 512u) < 576u;

    float row_m[8], row_l[8];
    #pragma unroll
    for (uint r = 0; r < 8u; ++r) {
        row_m[r] = -3.4028234e38f;
        row_l[r] = 0.0f;
    }

    for (uint k0 = 0u; k0 < frame_len; k0 += 64u) {
        // 1. Load K[64, 72] into smem.kv
        #pragma unroll
        for (uint s = 0; s < 4u; ++s) {
            const uint kr = k0 + rr[s];
            *(threadgroup uint4*)(&smem.kv[rr[s]][cc[s] * 8u]) =
                (kr < frame_len) ? qkv[(frame_base + kr) * 432u + 144u + head_u4 + cc[s]] : uint4(0u);
        }
        if (has4) {
            const uint kr = k0 + rr[4];
            *(threadgroup uint4*)(&smem.kv[rr[4]][cc[4] * 8u]) =
                (kr < frame_len) ? qkv[(frame_base + kr) * 432u + 144u + head_u4 + cc[4]] : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. S[8, 64] = Q_reg[8, 72] @ K[64, 72]^T
        simdgroup_float8x8 S0[4], S1[4];
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            S0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            S1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        #pragma unroll
        for (uint d = 0; d < 9u; ++d) {
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_bfloat8x8 k0t, k1t;
                simdgroup_load(k0t, &smem.kv[j * 8u][d * 8u], 72, ulong2(0, 0), true);
                simdgroup_load(k1t, &smem.kv[32u + j * 8u][d * 8u], 72, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S0[j], Q_reg[d], k0t, S0[j]);
                simdgroup_multiply_accumulate(S1[j], Q_reg[d], k1t, S1[j]);
            }
        }
        // Prefetch V[64, 72] into registers before syncing on smem reuse
        uint4 vreg[5];
        #pragma unroll
        for (uint s = 0; s < 4u; ++s) {
            const uint kr = k0 + rr[s];
            vreg[s] = (kr < frame_len) ? qkv[(frame_base + kr) * 432u + 288u + head_u4 + cc[s]] : uint4(0u);
        }
        vreg[4] = (has4 && (k0 + rr[4]) < frame_len)
            ? qkv[(frame_base + k0 + rr[4]) * 432u + 288u + head_u4 + cc[4]] : uint4(0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online softmax over S[8, 64] -> P_smem[8, 64] + diag_f
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            simdgroup_store(S0[j], &smem.S[sg][0][j * 8u], 64);
            simdgroup_store(S1[j], &smem.S[sg][0][32u + j * 8u], 64);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const bool ok0 = (k0 + lane) < frame_len;
        const bool ok1 = (k0 + lane + 32u) < frame_len;
        bool need_rescale = false;
        #pragma unroll
        for (uint r = 0; r < 8u; ++r) {
            const float sc0 = ok0 ? smem.S[sg][r][lane]       : -3.4028234e38f;
            const float sc1 = ok1 ? smem.S[sg][r][lane + 32u] : -3.4028234e38f;
            const float m_new = max(row_m[r], simd_max(max(sc0, sc1)));
            const float alpha = (k0 == 0u) ? 0.0f : fast::exp(row_m[r] - m_new);
            const float p0 = ok0 ? fast::exp(sc0 - m_new) : 0.0f;
            const float p1 = ok1 ? fast::exp(sc1 - m_new) : 0.0f;
            row_l[r] = row_l[r] * alpha + simd_sum(p0 + p1);
            row_m[r] = m_new;
            P_smem[sg][r][lane]       = bfloat(p0);
            P_smem[sg][r][lane + 32u] = bfloat(p1);
            if (lane == 0u) diag_f[sg][r * 9u] = alpha;
            if (k0 != 0u && alpha != 1.0f) need_rescale = true;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Write prefetched V into smem.kv + in-register diagonal rescale
        #pragma unroll
        for (uint s = 0; s < 4u; ++s) *(threadgroup uint4*)(&smem.kv[rr[s]][cc[s] * 8u]) = vreg[s];
        if (has4) *(threadgroup uint4*)(&smem.kv[rr[4]][cc[4] * 8u]) = vreg[4];
        if (need_rescale) {
            simdgroup_float8x8 D;
            simdgroup_load(D, &diag_f[sg][0], 8);
            #pragma unroll
            for (uint d = 0; d < 9u; ++d) simdgroup_multiply(O_reg[d], D, O_reg[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. O_reg[8, 72] += P[8, 64] @ V[64, 72]
        #pragma unroll
        for (uint half_k = 0; half_k < 64u; half_k += 32u) {
            simdgroup_bfloat8x8 pt[4];
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) simdgroup_load(pt[j], &P_smem[sg][0][half_k + j * 8u], 64);
            #pragma unroll
            for (uint d = 0; d < 9u; ++d) {
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_bfloat8x8 vt;
                    simdgroup_load(vt, &smem.kv[half_k + j * 8u][d * 8u], 72);
                    simdgroup_multiply_accumulate(O_reg[d], pt[j], vt, O_reg[d]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: normalize and store to BF16 attn_out via per-sg rbuf
    const uint lr0 = lane >> 3, lc0 = lane & 7u;
    const uint lr1 = lr0 + 4u;
    const uint qr0 = q_base + sg * 8u + lr0;
    const uint qr1 = q_base + sg * 8u + lr1;
    const float inv0 = (qr0 < frame_len) ? (1.0f / row_l[lr0]) : 0.0f;
    const float inv1 = (qr1 < frame_len) ? (1.0f / row_l[lr1]) : 0.0f;
    const uint head_off = head * 72u;
    #pragma unroll
    for (uint d = 0; d < 9u; ++d) {
        simdgroup_store(O_reg[d], &smem.rbuf[sg][0][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint col = head_off + d * 8u + lc0;
        if (qr0 < frame_len) attn_out[(frame_base + qr0) * 1152u + col] = bfloat(smem.rbuf[sg][lr0][lc0] * inv0);
        if (qr1 < frame_len) attn_out[(frame_base + qr1) * 1152u + col] = bfloat(smem.rbuf[sg][lr1][lc0] * inv1);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
