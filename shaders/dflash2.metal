#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float silu_f(float x) { return x / (1.0f + fast::exp(-x)); }

// ============================================================================
// 1. DFlash2 Embed Lookup (shares target Q8_g64 embed_tokens [248320, 2048])
//    Grid: (2048, L, 1), TG: (256, 1, 1)
// ============================================================================
kernel void df_embed_q8_g64(
    device const uint* W [[buffer(0)]],
    device const bfloat* S [[buffer(1)]],
    device const bfloat* B [[buffer(2)]],
    device const int* token_ids [[buffer(3)]],
    device float* out_x [[buffer(4)]], // [L, 2048]
    constant uint& L [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, t = gid.y;
    if (d >= 2048u || t >= L) return;
    uint tok = uint(token_ids[t]);
    uint word = W[tok * 512u + (d >> 2)];
    uint q = (word >> ((d & 3u) * 8u)) & 0xFFu;
    uint g = d >> 6;
    out_x[t * 2048u + d] = float(q) * float(S[tok * 32u + g]) + float(B[tok * 32u + g]);
}

// ============================================================================
// 2. Standard 1-Centered RMSNorm (D = 2048, nn.RMSNorm: x * inv_rms * w)
//    Grid: (T, 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void df_rms_norm_2048(
    device const float* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t [[threadgroup_position_in_grid]]
) {
    device const float4* x4 = (device const float4*)(x + t * 2048u);
    float4 v0 = x4[tid];
    float4 v1 = x4[tid + 256u];
    float sq = simd_sum(dot(v0, v0) + dot(v1, v1));
    threadgroup float sg_s[8];
    uint sg = tid >> 5, lane = tid & 31u;
    if (lane == 0u) sg_s[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = simd_sum((lane < 8u) ? sg_s[lane] : 0.0f);
    float inv = rsqrt(tot * (1.0f / 2048.0f) + eps);
    uint i0 = tid * 4u, i1 = (tid + 256u) * 4u;
    float4 w0 = float4(float(w[i0]), float(w[i0+1]), float(w[i0+2]), float(w[i0+3]));
    float4 w1 = float4(float(w[i1]), float(w[i1+1]), float(w[i1+2]), float(w[i1+3]));
    device float4* y4 = (device float4*)(y + t * 2048u);
    y4[tid]        = v0 * inv * w0;
    y4[tid + 256u] = v1 * inv * w1;
}

// ============================================================================
// 3. Fast BF16 Hardware MMA GEMMs (M<=16: m8_n16_k64; M>16: m64_n64_k32)
// ============================================================================
kernel void df_bf16_gemm_m8_n16(
    device const uint4* W [[buffer(0)]],  // [N, K/8] uint4 (BF16)
    device const float* X [[buffer(1)]],  // [T, K]
    device float* Y [[buffer(2)]],        // [T, N]
    constant uint& N [[buffer(3)]],
    constant uint& K [[buffer(4)]],
    constant uint& T [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]] // x: (N+15)/16, y: (T+7)/8
) {
    uint n0 = tg.x * 16u, m0 = tg.y * 8u;
    if (n0 >= N || m0 >= T) return;

    threadgroup bfloat As[8][64];
    threadgroup bfloat Bs[16][64];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row_u4 = K >> 3;
    uint a_r = tid >> 3, a_c = (tid & 7u) << 3;   // 64t -> 8x64: 8 floats/t
    uint b_r = tid >> 2, b_c = (tid & 3u) << 4;   // 64t -> 16x64: 16 bf16 (2 uint4s)/t
    uint gm = m0 + a_r, gn = n0 + b_r;

    for (uint k0 = 0; k0 < K; k0 += 64u) {
        if (gm < T) {
            device const float4* xp = (device const float4*)(X + gm * K + k0 + a_c);
            *(threadgroup bfloat4*)(&As[a_r][a_c + 0]) = bfloat4(xp[0]);
            *(threadgroup bfloat4*)(&As[a_r][a_c + 4]) = bfloat4(xp[1]);
        } else {
            *(threadgroup bfloat4*)(&As[a_r][a_c + 0]) = bfloat4(bfloat(0.0f));
            *(threadgroup bfloat4*)(&As[a_r][a_c + 4]) = bfloat4(bfloat(0.0f));
        }
        if (gn < N) {
            uint u4_i = gn * row_u4 + ((k0 + b_c) >> 3);
            uint4 w0 = W[u4_i], w1 = W[u4_i + 1u];
            *(threadgroup bfloat4*)(&Bs[b_r][b_c + 0])  = as_type<bfloat4>(w0.xy);
            *(threadgroup bfloat4*)(&Bs[b_r][b_c + 4])  = as_type<bfloat4>(w0.zw);
            *(threadgroup bfloat4*)(&Bs[b_r][b_c + 8])  = as_type<bfloat4>(w1.xy);
            *(threadgroup bfloat4*)(&Bs[b_r][b_c + 12]) = as_type<bfloat4>(w1.zw);
        } else {
            *(threadgroup bfloat4*)(&Bs[b_r][b_c + 0])  = bfloat4(bfloat(0.0f));
            *(threadgroup bfloat4*)(&Bs[b_r][b_c + 4])  = bfloat4(bfloat(0.0f));
            *(threadgroup bfloat4*)(&Bs[b_r][b_c + 8])  = bfloat4(bfloat(0.0f));
            *(threadgroup bfloat4*)(&Bs[b_r][b_c + 12]) = bfloat4(bfloat(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 64u; ks += 8u) {
            simdgroup_bfloat8x8 a, b;
            simdgroup_load(a, &As[0][ks], 64);
            simdgroup_load(b, &Bs[sg * 8u][ks], 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float Cs[8][16];
    simdgroup_store(acc, &Cs[0][sg * 8u], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 128u; i += 64u) {
        uint r = i >> 4, c = i & 15u;
        if (m0 + r < T && n0 + c < N) Y[(m0 + r) * N + (n0 + c)] = Cs[r][c];
    }
}

// Split-K BF16 Hardware MMA GEMM for M<=16 (saturates all 40 M4 Max cores on small N!)
// Grid: ((N+15)/16, K_splits, (T+7)/8), TG: (64, 1, 1)
// Writes part[((t * K_splits) + k_sp) * N + col]
kernel void df_bf16_gemm_m8_n16_sk(
    device const uint4* W [[buffer(0)]],  // [N, K/8] uint4 (BF16)
    device const float* X [[buffer(1)]],  // [T, K]
    device float* part [[buffer(2)]],     // [T, K_splits, N]
    constant uint& N [[buffer(3)]],
    constant uint& K [[buffer(4)]],
    constant uint& T [[buffer(5)]],
    constant uint& K_splits [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    uint n0 = tg.x * 16u, k_sp = tg.y, m0 = tg.z * 8u;
    if (n0 >= N || m0 >= T) return;

    uint k_per = K / K_splits; // guaranteed multiple of 64 (K in {2048, 6144, 10240}, splits in {4, 8})
    uint k_start = k_sp * k_per;
    uint k_end   = k_start + k_per;

    threadgroup bfloat As[8][64];
    threadgroup bfloat Bs[16][64];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row_u4 = K >> 3;
    uint a_r = tid >> 3, a_c = (tid & 7u) << 3;
    uint b_r = tid >> 2, b_c = (tid & 3u) << 4;
    uint gm = m0 + a_r, gn = n0 + b_r;

    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        if (gm < T) {
            device const float4* xp = (device const float4*)(X + gm * K + k0 + a_c);
            *(threadgroup bfloat4*)(&As[a_r][a_c + 0]) = bfloat4(xp[0]);
            *(threadgroup bfloat4*)(&As[a_r][a_c + 4]) = bfloat4(xp[1]);
        } else {
            *(threadgroup bfloat4*)(&As[a_r][a_c + 0]) = bfloat4(bfloat(0.0f));
            *(threadgroup bfloat4*)(&As[a_r][a_c + 4]) = bfloat4(bfloat(0.0f));
        }
        if (gn < N) {
            uint u4_i = gn * row_u4 + ((k0 + b_c) >> 3);
            uint4 w0 = W[u4_i], w1 = W[u4_i + 1u];
            *(threadgroup bfloat4*)(&Bs[b_r][b_c + 0])  = as_type<bfloat4>(w0.xy);
            *(threadgroup bfloat4*)(&Bs[b_r][b_c + 4])  = as_type<bfloat4>(w0.zw);
            *(threadgroup bfloat4*)(&Bs[b_r][b_c + 8])  = as_type<bfloat4>(w1.xy);
            *(threadgroup bfloat4*)(&Bs[b_r][b_c + 12]) = as_type<bfloat4>(w1.zw);
        } else {
            *(threadgroup bfloat4*)(&Bs[b_r][b_c + 0])  = bfloat4(bfloat(0.0f));
            *(threadgroup bfloat4*)(&Bs[b_r][b_c + 4])  = bfloat4(bfloat(0.0f));
            *(threadgroup bfloat4*)(&Bs[b_r][b_c + 8])  = bfloat4(bfloat(0.0f));
            *(threadgroup bfloat4*)(&Bs[b_r][b_c + 12]) = bfloat4(bfloat(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 64u; ks += 8u) {
            simdgroup_bfloat8x8 a, b;
            simdgroup_load(a, &As[0][ks], 64);
            simdgroup_load(b, &Bs[sg * 8u][ks], 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float Cs[8][16];
    simdgroup_store(acc, &Cs[0][sg * 8u], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 128u; i += 64u) {
        uint r = i >> 4, c = i & 15u;
        if (m0 + r < T && n0 + c < N) part[((m0 + r) * K_splits + k_sp) * N + (n0 + c)] = Cs[r][c];
    }
}

// Fast deterministic Split-K reduction: Grid ((N+255)/256, T, 1), TG (256, 1, 1) (~0.002 ms!)
kernel void df_splitk_reduce(
    device const float* part [[buffer(0)]], // [T, K_splits, N]
    device float* Y [[buffer(1)]],          // [T, N]
    constant uint& N [[buffer(2)]],
    constant uint& K_splits [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x, t = gid.y;
    if (c >= N) return;
    device const float* pt = part + t * K_splits * N + c;
    float s = 0.0f;
    for (uint k = 0; k < K_splits; ++k) s += pt[k * N];
    Y[t * N + c] = s;
}

kernel void df_bf16_gemm_m64_n64(
    device const uint4* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    constant uint& K [[buffer(4)]],
    constant uint& T [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    uint n0 = tg.x * 64u, m0 = tg.y * 64u;
    if (n0 >= N || m0 >= T) return;

    threadgroup bfloat As[64][32];
    threadgroup bfloat Bs[64][32];
    uint sg_m = sg >> 1, sg_n = sg & 1u;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4u; ++i)
        for (uint j = 0; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row_u4 = K >> 3;
    uint a_r = tid >> 1, a_c = (tid & 1u) << 4;
    uint b_r = tid >> 1, b_c = (tid & 1u) << 4;
    uint gm = m0 + a_r, gn = n0 + b_r;

    for (uint k0 = 0; k0 < K; k0 += 32u) {
        if (gm < T) {
            device const float4* xp = (device const float4*)(X + gm * K + k0 + a_c);
            *(threadgroup bfloat4*)(&As[a_r][a_c + 0])  = bfloat4(xp[0]);
            *(threadgroup bfloat4*)(&As[a_r][a_c + 4])  = bfloat4(xp[1]);
            *(threadgroup bfloat4*)(&As[a_r][a_c + 8])  = bfloat4(xp[2]);
            *(threadgroup bfloat4*)(&As[a_r][a_c + 12]) = bfloat4(xp[3]);
        } else {
            *(threadgroup bfloat4*)(&As[a_r][a_c + 0])  = bfloat4(bfloat(0.0f));
            *(threadgroup bfloat4*)(&As[a_r][a_c + 4])  = bfloat4(bfloat(0.0f));
            *(threadgroup bfloat4*)(&As[a_r][a_c + 8])  = bfloat4(bfloat(0.0f));
            *(threadgroup bfloat4*)(&As[a_r][a_c + 12]) = bfloat4(bfloat(0.0f));
        }
        if (gn < N) {
            uint u4_i = gn * row_u4 + ((k0 + b_c) >> 3);
            uint4 w0 = W[u4_i], w1 = W[u4_i + 1u];
            *(threadgroup bfloat4*)(&Bs[b_r][b_c + 0])  = as_type<bfloat4>(w0.xy);
            *(threadgroup bfloat4*)(&Bs[b_r][b_c + 4])  = as_type<bfloat4>(w0.zw);
            *(threadgroup bfloat4*)(&Bs[b_r][b_c + 8])  = as_type<bfloat4>(w1.xy);
            *(threadgroup bfloat4*)(&Bs[b_r][b_c + 12]) = as_type<bfloat4>(w1.zw);
        } else {
            *(threadgroup bfloat4*)(&Bs[b_r][b_c + 0])  = bfloat4(bfloat(0.0f));
            *(threadgroup bfloat4*)(&Bs[b_r][b_c + 4])  = bfloat4(bfloat(0.0f));
            *(threadgroup bfloat4*)(&Bs[b_r][b_c + 8])  = bfloat4(bfloat(0.0f));
            *(threadgroup bfloat4*)(&Bs[b_r][b_c + 12]) = bfloat4(bfloat(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_bfloat8x8 a[4], b[4];
            for (uint i = 0; i < 4u; ++i) simdgroup_load(a[i], &As[sg_m * 32u + i * 8u][ks], 32);
            for (uint j = 0; j < 4u; ++j) simdgroup_load(b[j], &Bs[sg_n * 32u + j * 8u][ks], 32, ulong2(0, 0), true);
            for (uint i = 0; i < 4u; ++i)
                for (uint j = 0; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float Cs[32][64];
    for (uint hm = 0; hm < 2u; ++hm) {
        if (sg_m == hm) {
            for (uint i = 0; i < 4u; ++i)
                for (uint j = 0; j < 4u; ++j)
                    simdgroup_store(acc[i][j], &Cs[i * 8u][sg_n * 32u + j * 8u], 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 2048u; idx += 128u) {
            uint r = idx >> 6, c = idx & 63u;
            if (m0 + hm * 32u + r < T && n0 + c < N) Y[(m0 + hm * 32u + r) * N + (n0 + c)] = Cs[r][c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fused BF16 Gate+Up+SwiGLU for L<=8 (W_gu interleaved [6144, 2, 2048] -> 12288 rows!)
// Grid: (768, 1, 1) [768 x 8 = 6144], TG: (64, 1, 1)
kernel void df_mlp_gu_swiglu_m8(
    device const uint4* W_gu [[buffer(0)]], // [12288, 256] uint4 (interleaved gate, up)
    device const float* X [[buffer(1)]],    // [L, 2048]
    device float* mid [[buffer(2)]],        // [L, 6144]
    constant uint& L [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg_x [[threadgroup_position_in_grid]]
) {
    uint row0 = tg_x * 8u; // 8 output rows = 16 interleaved rows!
    uint n0 = tg_x * 16u;
    threadgroup bfloat As[8][64];
    threadgroup bfloat Bs[16][64];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_r = tid >> 3, a_c = (tid & 7u) << 3;
    uint b_r = tid >> 2, b_c = (tid & 3u) << 4;
    uint gn = n0 + b_r;

    for (uint k0 = 0; k0 < 2048u; k0 += 64u) {
        if (a_r < L) {
            device const float4* xp = (device const float4*)(X + a_r * 2048u + k0 + a_c);
            *(threadgroup bfloat4*)(&As[a_r][a_c + 0]) = bfloat4(xp[0]);
            *(threadgroup bfloat4*)(&As[a_r][a_c + 4]) = bfloat4(xp[1]);
        } else {
            *(threadgroup bfloat4*)(&As[a_r][a_c + 0]) = bfloat4(bfloat(0.0f));
            *(threadgroup bfloat4*)(&As[a_r][a_c + 4]) = bfloat4(bfloat(0.0f));
        }
        uint u4_i = gn * 256u + ((k0 + b_c) >> 3);
        uint4 w0 = W_gu[u4_i], w1 = W_gu[u4_i + 1u];
        *(threadgroup bfloat4*)(&Bs[b_r][b_c + 0])  = as_type<bfloat4>(w0.xy);
        *(threadgroup bfloat4*)(&Bs[b_r][b_c + 4])  = as_type<bfloat4>(w0.zw);
        *(threadgroup bfloat4*)(&Bs[b_r][b_c + 8])  = as_type<bfloat4>(w1.xy);
        *(threadgroup bfloat4*)(&Bs[b_r][b_c + 12]) = as_type<bfloat4>(w1.zw);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 64u; ks += 8u) {
            simdgroup_bfloat8x8 a, b;
            simdgroup_load(a, &As[0][ks], 64);
            simdgroup_load(b, &Bs[sg * 8u][ks], 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float Cs[8][16];
    simdgroup_store(acc, &Cs[0][sg * 8u], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r = tid >> 3, c = tid & 7u;
    if (r < L) mid[r * 6144u + (row0 + c)] = silu_f(Cs[r][c * 2u]) * Cs[r][c * 2u + 1u];
}

// ============================================================================
// 4. GroupedDynamicCausalConv Prepare & Finish+Residual (kernel_size=2, group_size=16)
//    Grid: (2048, L, 1), TG: (256, 1, 1)
// ============================================================================
kernel void df_gdc_prepare(
    device const float* hidden [[buffer(0)]],      // [L, 2048]
    device const float* dynamic [[buffer(1)]],     // [L, 512] = [L, 2, 2, 128]
    device const bfloat* base_k [[buffer(2)]],     // [2, 2, 2048]
    device float* out [[buffer(3)]],               // [L, 2048]
    constant uint& L [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, t = gid.y;
    if (d >= 2048u || t >= L) return;
    uint grp = d >> 4; // group_size = 16 -> 128 groups
    float k0 = float(base_k[0u * 2048u + d]) + dynamic[t * 512u + 0u * 128u + grp];
    float v = k0 * hidden[t * 2048u + d];
    if (t >= 1u) {
        float k1 = float(base_k[1u * 2048u + d]) + dynamic[t * 512u + 1u * 128u + grp];
        v += k1 * hidden[(t - 1u) * 2048u + d];
    }
    out[t * 2048u + d] = v;
}

kernel void df_gdc_finish_add(
    device const float* hidden [[buffer(0)]],      // [L, 2048]
    device const float* dynamic [[buffer(1)]],     // [L, 512] = [L, 2, 2, 128]
    device const bfloat* base_k [[buffer(2)]],     // [2, 2, 2048]
    device float* residual [[buffer(3)]],          // [L, 2048] (in-place +=!)
    constant uint& L [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, t = gid.y;
    if (d >= 2048u || t >= L) return;
    uint grp = d >> 4;
    float k0 = float(base_k[2u * 2048u + d]) + dynamic[t * 512u + 2u * 128u + grp];
    float v = k0 * hidden[t * 2048u + d];
    if (t >= 1u) {
        float k1 = float(base_k[3u * 2048u + d]) + dynamic[t * 512u + 3u * 128u + grp];
        v += k1 * hidden[(t - 1u) * 2048u + d];
    }
    residual[t * 2048u + d] += v;
}

// ============================================================================
// 5. DFlash2 Context KV Norm + NeoX RoPE (dims=128, theta=1e7) + Ring-Buffer Store
//    Grid: (2, S, 1), TG: (64, 1, 1) -> 2 KV heads x S context tokens
// ============================================================================
kernel void df_ctx_kv_rope_store(
    device const float* ctx_kv [[buffer(0)]],      // [S, 512] (0..255 K, 256..511 V)
    device const bfloat* k_norm [[buffer(1)]],     // [128] (1-centered!)
    device bfloat* K_cache [[buffer(2)]],          // [2, 2048, 128]
    device bfloat* V_cache [[buffer(3)]],          // [2, 2048, 128]
    constant uint& kv_offset [[buffer(4)]],
    constant uint& window [[buffer(5)]],           // 2048
    constant float& eps [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]      // x: kvh(0..1), y: s(0..S-1)
) {
    uint h = tg.x, s = tg.y;
    uint pos = kv_offset + s;
    uint slot = pos & (window - 1u); // window == 2048 (power of 2!)

    threadgroup float buf[128];
    device const float* ksrc = ctx_kv + s * 512u + h * 128u;
    float v0 = ksrc[tid], v1 = ksrc[tid + 64u];
    buf[tid] = v0; buf[tid + 64u] = v1;
    float sq = simd_sum(v0 * v0 + v1 * v1);
    threadgroup float sg_s[2];
    if ((tid & 31u) == 0u) sg_s[tid >> 5] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((sg_s[0] + sg_s[1]) * (1.0f / 128.0f) + eps);
    buf[tid]       = v0 * inv * float(k_norm[tid]);
    buf[tid + 64u] = v1 * inv * float(k_norm[tid + 64u]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Full 128-dim NeoX RoPE (split-half: tid pairs with tid + 64!)
    float freq = pow(10000000.0f, -float(2u * tid) / 128.0f);
    float ang = float(pos) * freq;
    float c = cos(ang), sn = sin(ang);
    float x0 = buf[tid], x1 = buf[tid + 64u];
    device bfloat* kdst = K_cache + (h * window + slot) * 128u;
    kdst[tid]       = bfloat(x0 * c - x1 * sn);
    kdst[tid + 64u] = bfloat(x1 * c + x0 * sn);

    device const float* vsrc = ctx_kv + s * 512u + 256u + h * 128u;
    device bfloat* vdst = V_cache + (h * window + slot) * 128u;
    vdst[tid]       = bfloat(vsrc[tid]);
    vdst[tid + 64u] = bfloat(vsrc[tid + 64u]);
}

// ============================================================================
// 6. DFlash2 Proposal QKV Norm + NeoX RoPE (16 Q + 2 K + 2 V heads, head_dim=128)
//    Grid: (18, L, 1), TG: (64, 1, 1) -> 0..15 Q, 16..17 K+V
// ============================================================================
kernel void df_prop_qkv_rope(
    device const float* prop_qkv [[buffer(0)]],    // [L, 2560] (0..2047 Q, 2048..2303 K, 2304..2559 V)
    device const bfloat* q_norm [[buffer(1)]],     // [128]
    device const bfloat* k_norm [[buffer(2)]],     // [128]
    device float* Q_out [[buffer(3)]],             // [L, 16, 128]
    device bfloat* PK_out [[buffer(4)]],           // [2, L, 128]
    device bfloat* PV_out [[buffer(5)]],           // [2, L, 128]
    constant uint& new_offset [[buffer(6)]],
    constant uint& L [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]      // x: 0..17, y: t(0..L-1)
) {
    uint kind = tg.x, t = tg.y;
    uint pos = new_offset + t;
    bool is_q = (kind < 16u);
    uint h = is_q ? kind : (kind - 16u);
    device const float* src = is_q ? (prop_qkv + t * 2560u + h * 128u) : (prop_qkv + t * 2560u + 2048u + h * 128u);
    device const bfloat* nw = is_q ? q_norm : k_norm;

    float v0 = src[tid], v1 = src[tid + 64u];
    float sq = simd_sum(v0 * v0 + v1 * v1);
    threadgroup float sg_s[2];
    if ((tid & 31u) == 0u) sg_s[tid >> 5] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((sg_s[0] + sg_s[1]) * (1.0f / 128.0f) + eps);
    float x0 = v0 * inv * float(nw[tid]);
    float x1 = v1 * inv * float(nw[tid + 64u]);

    float freq = pow(10000000.0f, -float(2u * tid) / 128.0f);
    float ang = float(pos) * freq;
    float c = cos(ang), sn = sin(ang);
    float r0 = x0 * c - x1 * sn;
    float r1 = x1 * c + x0 * sn;

    if (is_q) {
        device float* dst = Q_out + (t * 16u + h) * 128u;
        dst[tid] = r0; dst[tid + 64u] = r1;
    } else {
        device bfloat* kdst = PK_out + (h * L + t) * 128u;
        kdst[tid] = bfloat(r0); kdst[tid + 64u] = bfloat(r1);
        device const float* vsrc = prop_qkv + t * 2560u + 2304u + h * 128u;
        device bfloat* vdst = PV_out + (h * L + t) * 128u;
        vdst[tid] = bfloat(vsrc[tid]); vdst[tid + 64u] = bfloat(vsrc[tid + 64u]);
    }
}

// ============================================================================
// 7. DFlash2 Sliding-Window GQA Attention (16 Q, 2 KV, head_dim=128)
//    Attends over C cached context tokens + L proposal tokens (non-causal or causal)
//    Grid: (16, L, 1), TG: (256, 1, 1) (8 simdgroups cooperatively reduce KV!)
// ============================================================================
kernel void df_gqa_attention(
    device const float* Q [[buffer(0)]],           // [L, 16, 128]
    device const bfloat* K_cache [[buffer(1)]],    // [2, 2048, 128]
    device const bfloat* V_cache [[buffer(2)]],    // [2, 2048, 128]
    device const bfloat* PK [[buffer(3)]],         // [2, L, 128]
    device const bfloat* PV [[buffer(4)]],         // [2, L, 128]
    device float* attn_out [[buffer(5)]],          // [L, 2048]
    constant uint& new_offset [[buffer(6)]],       // total ctx tokens ever stored
    constant uint& L [[buffer(7)]],                // 8
    constant uint& window [[buffer(8)]],           // 2048
    constant uint& is_causal [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]      // x: qh(0..15), y: t(0..L-1)
) {
    uint qh = tg.x, t = tg.y, kvh = qh >> 3;
    constexpr float scale = 1.0f / 11.313708498984761f; // 1 / sqrt(128)
    uint d_off = lane * 4u;
    device const float* qp = Q + (t * 16u + qh) * 128u + d_off;
    float4 qv = *(device const float4*)(qp) * scale;

    float4 ov = float4(0.0f);
    float max_s = -3.4028234e38f;
    float sum_e = 0.0f;

    uint ctx_len = min(new_offset, window - 1u);
    uint ctx_start = new_offset - ctx_len;
    uint prop_lim = is_causal ? (t + 1u) : L;
    // Sliding window check if causal: query at pos (new_offset + t) attends to >= (new_offset + t + 1 - window)
    uint min_ctx_idx = 0u;
    if (is_causal && (ctx_len + t + 1u) > window) min_ctx_idx = (ctx_len + t + 1u) - window;

    device const bfloat* Kbase = K_cache + kvh * window * 128u;
    device const bfloat* Vbase = V_cache + kvh * window * 128u;
    device const bfloat* PKbase = PK + kvh * L * 128u;
    device const bfloat* PVbase = PV + kvh * L * 128u;

    uint total_kv = (ctx_len - min_ctx_idx) + prop_lim;
    for (uint i = sg; i < total_kv; i += 8u) {
        device const bfloat* kp;
        device const bfloat* vp;
        uint c_avail = ctx_len - min_ctx_idx;
        if (i < c_avail) {
            uint slot = (ctx_start + min_ctx_idx + i) & (window - 1u);
            kp = Kbase + slot * 128u + d_off;
            vp = Vbase + slot * 128u + d_off;
        } else {
            uint pi = i - c_avail;
            kp = PKbase + pi * 128u + d_off;
            vp = PVbase + pi * 128u + d_off;
        }
        float4 kv = float4(float(kp[0]), float(kp[1]), float(kp[2]), float(kp[3]));
        float sc = simd_sum(dot(qv, kv));
        float nmax = max(max_s, sc);
        float fac = fast::exp(max_s - nmax);
        float es = fast::exp(sc - nmax);
        max_s = nmax;
        sum_e = sum_e * fac + es;
        float4 vv = float4(float(vp[0]), float(vp[1]), float(vp[2]), float(vp[3]));
        ov = ov * fac + vv * es;
    }

    threadgroup float tg_max[8];
    threadgroup float tg_sum[8];
    threadgroup float tg_out[8][128];
    if (lane == 0u) { tg_max[sg] = max_s; tg_sum[sg] = sum_e; }
    *(threadgroup float4*)(&tg_out[sg][d_off]) = ov;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tid = sg * 32u + lane;
    if (tid < 128u) {
        float gmax = tg_max[0];
        for (uint s = 1u; s < 8u; ++s) gmax = max(gmax, tg_max[s]);
        float gsum = 0.0f, gval = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            float f = fast::exp(tg_max[s] - gmax);
            gsum += tg_sum[s] * f;
            gval += tg_out[s][tid] * f;
        }
        attn_out[t * 2048u + qh * 128u + tid] = (gsum > 0.0f) ? (gval / gsum) : 0.0f;
    }
}

// ============================================================================
// 8. Full-Vocab (248,320 rows!) Single-Pass Q8_g64 LM Head Top-16 for T_out = 7! (~0.95 ms!)
//    Stage 1: Grid: (1024, 1, 1), TG: (128, 1, 1) -> 4 simdgroups x 8 rows = 32 rows/blk,
//    8 blks/TG = 256 contiguous rows/TG, keeps exact Top-16 in registers!
// ============================================================================
kernel void df_lm_head_top16_stage1(
    device const uint4* W [[buffer(0)]],        // [V, 128] uint4
    device const bfloat* S [[buffer(1)]],       // [V, 32]
    device const bfloat* B [[buffer(2)]],       // [V, 32]
    device const float* X [[buffer(3)]],        // [T_out, 2048] (starts at pos 1!)
    device float* part_val [[buffer(4)]],       // [T_out, 1024, 16]
    device int* part_idx [[buffer(5)]],         // [T_out, 1024, 16]
    constant uint& V [[buffer(6)]],
    constant uint& T_out [[buffer(7)]],         // 7
    device const uint* rows [[buffer(8)]],
    constant uint& use_rows [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg_x [[threadgroup_position_in_grid]]  // 0..1023
) {
    threadgroup half As[8][64];
    threadgroup half Bs[32][64];
    threadgroup float Cs[8][32];

    float tv[16];
    int   ti[16];
    for (uint k = 0; k < 16u; ++k) { tv[k] = -3.4028234e38f; ti[k] = 0; }
    float min_v = -3.4028234e38f;
    uint  min_p = 0u;

    uint total_blks = (V + 31u) / 32u;
    uint b_start = (tg_x * total_blks) / 1024u;
    uint b_end   = ((tg_x + 1u) * total_blks) / 1024u;

    uint a_r = tid >> 4, a_c = (tid & 15u) << 2; // 128 threads -> 8 rows x 16 float4!
    uint b_r = tid >> 2, b_c = (tid & 3u) << 4;  // 128 threads -> 32 rows x 4 uint4!

    for (uint blk = b_start; blk < b_end; ++blk) {
        uint n0 = blk * 32u;
        uint gn = (n0 + b_r < V) ? (use_rows ? rows[n0 + b_r] : (n0 + b_r)) : 0u;
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint g = 0; g < 32u; ++g) {
            uint k0 = g << 6;
            if (a_r < T_out) {
                float4 xv = *(device const float4*)(X + a_r * 2048u + k0 + a_c);
                *(threadgroup half4*)(&As[a_r][a_c]) = half4(xv);
            } else {
                *(threadgroup half4*)(&As[a_r][a_c]) = half4(0.0h);
            }
            if (n0 + b_r < V) {
                uint4 w = W[gn * 128u + (g << 2) + (tid & 3u)];
                half sc = half(float(S[gn * 32u + g])), bi = half(float(B[gn * 32u + g]));
                *(threadgroup half4*)(&Bs[b_r][b_c + 0])  = half4(as_type<uchar4>(w.x)) * sc + bi;
                *(threadgroup half4*)(&Bs[b_r][b_c + 4])  = half4(as_type<uchar4>(w.y)) * sc + bi;
                *(threadgroup half4*)(&Bs[b_r][b_c + 8])  = half4(as_type<uchar4>(w.z)) * sc + bi;
                *(threadgroup half4*)(&Bs[b_r][b_c + 12]) = half4(as_type<uchar4>(w.w)) * sc + bi;
            } else {
                *(threadgroup half4*)(&Bs[b_r][b_c + 0])  = half4(0.0h);
                *(threadgroup half4*)(&Bs[b_r][b_c + 4])  = half4(0.0h);
                *(threadgroup half4*)(&Bs[b_r][b_c + 8])  = half4(0.0h);
                *(threadgroup half4*)(&Bs[b_r][b_c + 12]) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0; ks < 64u; ks += 8u) {
                simdgroup_half8x8 a, b;
                simdgroup_load(a, &As[0][ks], 64);
                simdgroup_load(b, &Bs[sg * 8u][ks], 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc, &Cs[0][sg * 8u], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < T_out) {
            for (uint c = 0; c < 32u; ++c) {
                uint vid = n0 + c;
                if (vid >= V) break;
                float val = Cs[tid][c];
                if (val > min_v) {
                    tv[min_p] = val;
                    ti[min_p] = int(use_rows ? rows[vid] : vid);
                    float nm = tv[0]; uint np = 0u;
                    for (uint k = 1u; k < 16u; ++k) {
                        if (tv[k] < nm) { nm = tv[k]; np = k; }
                    }
                    min_v = nm; min_p = np;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < T_out) {
        device float* pv = part_val + (tid * 1024u + tg_x) * 16u;
        device int*   pi = part_idx + (tid * 1024u + tg_x) * 16u;
        for (uint k = 0; k < 16u; ++k) { pv[k] = tv[k]; pi[k] = ti[k]; }
    }
}

// Stage 2: Exact Global Top-16 per token across 1024*16 = 16384 candidates (Grid: (T_out, 1, 1), TG: (256, 1, 1))
kernel void df_lm_head_top16_stage2(
    device const float* part_val [[buffer(0)]], // [T_out, 16384]
    device const int* part_idx [[buffer(1)]],   // [T_out, 16384]
    device float* out_val [[buffer(2)]],        // [T_out, 16]
    device int* out_idx [[buffer(3)]],          // [T_out, 16]
    uint tid [[thread_index_in_threadgroup]],
    uint t [[threadgroup_position_in_grid]]
) {
    device const float* pv = part_val + t * 16384u;
    device const int*   pi = part_idx + t * 16384u;
    // Pre-reduce 64 candidates per thread -> local Top-16 in registers!
    float lv[16]; int li[16];
    uint base = tid * 64u;
    float min_v = pv[base]; uint min_p = 0u;
    for (uint j = 0; j < 16u; ++j) {
        lv[j] = pv[base + j];
        li[j] = pi[base + j];
        if (lv[j] < min_v) { min_v = lv[j]; min_p = j; }
    }
    for (uint j = 16u; j < 64u; ++j) {
        float v = pv[base + j];
        if (v > min_v) {
            lv[min_p] = v;
            li[min_p] = pi[base + j];
            float nm = lv[0]; uint np = 0u;
            for (uint k = 1u; k < 16u; ++k) { if (lv[k] < nm) { nm = lv[k]; np = k; } }
            min_v = nm; min_p = np;
        }
    }

    threadgroup float sg_v[8];
    threadgroup int   sg_i[8];
    threadgroup uint  sg_owner[8];
    threadgroup uint  best_owner_tg;
    uint sg = tid >> 5;

    for (uint k = 0; k < 16u; ++k) {
        float bm = -3.4028234e38f; uint bp = 0u;
        for (uint j = 0; j < 16u; ++j) { if (lv[j] > bm) { bm = lv[j]; bp = j; } }
        float sm = simd_max(bm);
        uint cand = (bm == sm) ? tid : 999u;
        uint win_t = simd_min(cand);
        if (tid == win_t) { sg_v[sg] = bm; sg_i[sg] = li[bp]; sg_owner[sg] = (tid << 4) | bp; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gm = sg_v[0]; int gi = sg_i[0]; uint go = sg_owner[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sg_v[s] > gm) { gm = sg_v[s]; gi = sg_i[s]; go = sg_owner[s]; }
            }
            out_val[t * 16u + k] = gm;
            out_idx[t * 16u + k] = gi;
            best_owner_tg = go;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == (best_owner_tg >> 4)) lv[best_owner_tg & 15u] = -3.4028234e38f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 9. DFlash2 CandidateSelector (Rank=256, TopK=16, 7 sequential positions, ~0.02 ms!)
//    Grid: (1, 1, 1), TG: (256, 1, 1) -> 16 candidates x 16 threads per candidate? Even cleaner:
//    8 simdgroups x 32 lanes (256 threads): 16 candidates processed in 2 waves of 8 (1 sg = 1 candidate, 32 lanes x 8 dims = 256!)
// ============================================================================
kernel void df_candidate_selector(
    device const float* h_proj [[buffer(0)]],       // [7, 256]
    device const float* unary [[buffer(1)]],        // [7, 16]
    device const int* cands [[buffer(2)]],          // [7, 16]
    device const bfloat* pred_cb [[buffer(3)]],     // [248320, 256]
    device const bfloat* succ_cb [[buffer(4)]],     // [248320, 256]
    device int* out_draft [[buffer(5)]],            // [7]
    constant int& anchor_tok [[buffer(6)]],
    constant uint& prop_len [[buffer(7)]],          // 7
    uint tid [[thread_index_in_threadgroup]]        // 0..255
) {
    uint sg = tid >> 5;   // 0..7
    uint lane = tid & 31u; // 0..31 -> 8 dims per lane = 256!
    uint d0 = lane * 8u;

    threadgroup float scores[16];
    threadgroup int cur_pred;
    if (tid == 0u) cur_pred = anchor_tok;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos = 0; pos < prop_len; ++pos) {
        int pred = cur_pred;
        device const bfloat* pp = pred_cb + uint(pred) * 256u + d0;
        device const float*  hp = h_proj + pos * 256u + d0;
        float ph[8];
        for (uint i = 0; i < 8u; ++i) ph[i] = float(pp[i]) * hp[i];

        for (uint wave = 0; wave < 2u; ++wave) {
            uint ci = wave * 8u + sg;
            int cand_tok = cands[pos * 16u + ci];
            device const bfloat* sp = succ_cb + uint(cand_tok) * 256u + d0;
            float acc = 0.0f;
            for (uint i = 0; i < 8u; ++i) acc += ph[i] * float(sp[i]);
            acc = simd_sum(acc);
            if (lane == 0u) scores[ci] = unary[pos * 16u + ci] + acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float bv = scores[0]; uint bi = 0u;
            for (uint c = 1u; c < 16u; ++c) {
                if (scores[c] > bv) { bv = scores[c]; bi = c; }
            }
            int chosen = cands[pos * 16u + bi];
            out_draft[pos] = chosen;
            // Conditional negative log probability over the selector's top 16.
            float z = 0.0f;
            for (uint c = 0; c < 16u; ++c) z += exp(scores[c] - bv);
            out_draft[8u + pos] = as_type<int>(log(z));
            cur_pred = chosen;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 10. FLASHDECODING SHARED-KV GQA-8 ATTENTION FOR DFLASH2 (8x LESS KV TRAFFIC!)
//     Grid: (2, L, 8) = 128 TGs, TG: (256, 1, 1) -> 8 sg = 8 Q heads sharing tk[4][32], tv[4][32]!
// ============================================================================
kernel void df_gqa_flash_p1(
    device const float* Q [[buffer(0)]],           // [L, 16, 128]
    device const uint2* K_cache [[buffer(1)]],     // [2, 2048, 32] uint2 (128 bfloat = 32 uint2)
    device const uint2* V_cache [[buffer(2)]],     // [2, 2048, 32] uint2
    device const uint2* PK [[buffer(3)]],          // [2, L, 32] uint2
    device const uint2* PV [[buffer(4)]],          // [2, L, 32] uint2
    device float* flash_part [[buffer(5)]],        // [L, 16, 8, 130]
    constant uint& new_offset [[buffer(6)]],
    constant uint& L [[buffer(7)]],
    constant uint& window [[buffer(8)]],
    constant uint& is_causal [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],       // 0..31 -> 4 dims (1 uint2 = 4 bfloats)
    uint sg_id [[simdgroup_index_in_threadgroup]], // 0..7 -> 8 Q heads!
    uint3 tg [[threadgroup_position_in_grid]]      // x: kvh(0..1), y: t(0..L-1), z: sp(0..7)
) {
    uint kvh = tg.x, t = tg.y, sp = tg.z;
    uint qh = kvh * 8u + sg_id;
    constexpr float scale = 1.0f / 11.313708498984761f;
    uint d_off = lane * 4u;
    float4 qv = *(device const float4*)(Q + (t * 16u + qh) * 128u + d_off) * scale;

    float4 ov = float4(0.0f);
    float max_s = -3.4028234e38f;
    float sum_e = 0.0f;

    uint ctx_len = min(new_offset, window - 1u);
    uint ctx_start = new_offset - ctx_len;
    uint prop_lim = is_causal ? (t + 1u) : L;
    uint min_ctx_idx = 0u;
    if (is_causal && (ctx_len + t + 1u) > window) min_ctx_idx = (ctx_len + t + 1u) - window;
    uint c_avail = ctx_len - min_ctx_idx;
    uint total_kv = c_avail + prop_lim;

    uint i_start = (sp * total_kv) / 8u;
    uint i_end   = ((sp + 1u) * total_kv) / 8u;

    device const uint2* Kbase  = K_cache + kvh * window * 32u;
    device const uint2* Vbase  = V_cache + kvh * window * 32u;
    device const uint2* PKbase = PK + kvh * L * 32u;
    device const uint2* PVbase = PV + kvh * L * 32u;

    threadgroup uint2 tk[4][32];
    threadgroup uint2 tv[4][32];
    threadgroup uint  tvalid[4];

    for (uint base = i_start; base < i_end; base += 4u) {
        uint b = sg_id & 3u;
        uint idx = base + b;
        bool valid = (idx < i_end);
        if (sg_id < 4u) {
            if (lane == 0u) tvalid[b] = valid ? 1u : 0u;
            if (valid) {
                if (idx < c_avail) {
                    uint slot = (ctx_start + min_ctx_idx + idx) & (window - 1u);
                    tk[b][lane] = Kbase[slot * 32u + lane];
                } else {
                    tk[b][lane] = PKbase[(idx - c_avail) * 32u + lane];
                }
            }
        } else {
            if (valid) {
                if (idx < c_avail) {
                    uint slot = (ctx_start + min_ctx_idx + idx) & (window - 1u);
                    tv[b][lane] = Vbase[slot * 32u + lane];
                } else {
                    tv[b][lane] = PVbase[(idx - c_avail) * 32u + lane];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint bi = 0u; bi < 4u; ++bi) {
            if (!tvalid[bi]) continue;
            float4 kv = float4(as_type<bfloat4>(tk[bi][lane]));
            float sc = simd_sum(dot(qv, kv));
            float nmax = max(max_s, sc);
            float fac = fast::exp(max_s - nmax);
            float es  = fast::exp(sc - nmax);
            max_s = nmax;
            sum_e = sum_e * fac + es;
            float4 vv = float4(as_type<bfloat4>(tv[bi][lane]));
            ov = ov * fac + vv * es;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* dst = flash_part + ((t * 16u + qh) * 8u + sp) * 130u;
    if (lane == 0u) { dst[0] = max_s; dst[1] = sum_e; }
    *(device float4*)(dst + 2u + d_off) = ov;
}

// Stage 2: Merge 8 splits (Grid: (16, L, 1), TG: (128, 1, 1))
kernel void df_gqa_flash_p2(
    device const float* flash_part [[buffer(0)]], // [L, 16, 8, 130]
    device float* attn_out [[buffer(1)]],         // [L, 2048]
    uint d [[thread_index_in_threadgroup]],       // 0..127
    uint2 tg [[threadgroup_position_in_grid]]     // x: qh(0..15), y: t(0..L-1)
) {
    uint qh = tg.x, t = tg.y;
    device const float* base = flash_part + (t * 16u + qh) * 8u * 130u;
    float gmax = -3.4028234e38f;
    for (uint s = 0u; s < 8u; ++s) gmax = max(gmax, base[s * 130u + 0u]);
    float gsum = 0.0f, gval = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
        float ms = base[s * 130u + 0u];
        float se = base[s * 130u + 1u];
        if (se > 0.0f) {
            float f = fast::exp(ms - gmax);
            gsum += se * f;
            gval += base[s * 130u + 2u + d] * f;
        }
    }
    attn_out[t * 2048u + qh * 128u + d] = (gsum > 0.0f) ? (gval / gsum) : 0.0f;
}
