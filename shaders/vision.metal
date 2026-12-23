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
// 1. Exact FP32 Hardware MMA GEMM for BF16 Vision Weights:
//    Y[M, N] = act(X[M, K] @ W[N, K]^T + bias[N]) (+ Y[M, N] if add_res == 1)
//    Requires K % 16 == 0, N % 16 == 0 (true for ALL Qwen4 vision matrices).
//    Grid: ((N + 31) / 32, (M + 31) / 32, 1), TG: (128, 1, 1)
// ============================================================================
kernel void vis_gemm_bf16(
    device const float* X [[buffer(0)]],        // [M, K]
    device const bfloat* W [[buffer(1)]],       // [N, K]
    device const bfloat* bias [[buffer(2)]],    // [N]
    device float* Y [[buffer(3)]],              // [M, N]
    constant uint& M [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& act_mode [[buffer(7)]],      // 0: none, 1: gelu_tanh, 2: gelu_exact
    constant uint& add_res [[buffer(8)]],       // 0: overwrite, 1: += residual in Y
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    uint n0 = tg.x * 32u;
    uint m0 = tg.y * 32u;

    threadgroup union {
        struct {
            float As[32][17];
            float Bs[32][17];
        } ab;
        float Cs[32][33];
    } smem;

    uint sg_m = sg >> 1; // 0..1
    uint sg_n = sg & 1u; // 0..1

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = tid >> 2;          // 0..31
    uint c = (tid & 3u) << 2;   // 0, 4, 8, 12
    uint gm = m0 + r;
    uint gn = n0 + r;

    for (uint k0 = 0u; k0 < K; k0 += 16u) {
        if (gm < M) {
            float4 xv = *(device const float4*)(X + gm * K + k0 + c);
            smem.ab.As[r][c + 0u] = xv.x;
            smem.ab.As[r][c + 1u] = xv.y;
            smem.ab.As[r][c + 2u] = xv.z;
            smem.ab.As[r][c + 3u] = xv.w;
        } else {
            smem.ab.As[r][c + 0u] = 0.0f;
            smem.ab.As[r][c + 1u] = 0.0f;
            smem.ab.As[r][c + 2u] = 0.0f;
            smem.ab.As[r][c + 3u] = 0.0f;
        }
        if (gn < N) {
            device const bfloat* wp = W + gn * K + k0 + c;
            smem.ab.Bs[r][c + 0u] = float(wp[0]);
            smem.ab.Bs[r][c + 1u] = float(wp[1]);
            smem.ab.Bs[r][c + 2u] = float(wp[2]);
            smem.ab.Bs[r][c + 3u] = float(wp[3]);
        } else {
            smem.ab.Bs[r][c + 0u] = 0.0f;
            smem.ab.Bs[r][c + 1u] = 0.0f;
            smem.ab.Bs[r][c + 2u] = 0.0f;
            smem.ab.Bs[r][c + 3u] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 16u; ks += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &smem.ab.As[sg_m * 16u + 0u][ks], 17);
            simdgroup_load(a1, &smem.ab.As[sg_m * 16u + 8u][ks], 17);
            simdgroup_load(b0, &smem.ab.Bs[sg_n * 16u + 0u][ks], 17, ulong2(0, 0), true);
            simdgroup_load(b1, &smem.ab.Bs[sg_n * 16u + 8u][ks], 17, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], &smem.Cs[sg_m * 16u + 0u][sg_n * 16u + 0u], 33);
    simdgroup_store(acc[0][1], &smem.Cs[sg_m * 16u + 0u][sg_n * 16u + 8u], 33);
    simdgroup_store(acc[1][0], &smem.Cs[sg_m * 16u + 8u][sg_n * 16u + 0u], 33);
    simdgroup_store(acc[1][1], &smem.Cs[sg_m * 16u + 8u][sg_n * 16u + 8u], 33);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 1024u; i += 128u) {
        uint lr = i >> 5, lc = i & 31u;
        uint om = m0 + lr, on = n0 + lc;
        if (om < M && on < N) {
            float v = smem.Cs[lr][lc] + float(bias[on]);
            if (act_mode == 1u) v = gelu_tanh_f(v);
            else if (act_mode == 2u) v = gelu_exact_f(v);
            if (add_res != 0u) Y[om * N + on] += v;
            else               Y[om * N + on]  = v;
        }
    }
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
    // Match reference: pos_embed returns BF16, weights cast to BF16, weighted sum in BF16/FP32
    float p0 = float(pos_table[uint(idx.x) * 1152u + d]) * float(bfloat(w.x));
    float p1 = float(pos_table[uint(idx.y) * 1152u + d]) * float(bfloat(w.y));
    float p2 = float(pos_table[uint(idx.z) * 1152u + d]) * float(bfloat(w.z));
    float p3 = float(pos_table[uint(idx.w) * 1152u + d]) * float(bfloat(w.w));
    H[p * 1152u + d] += (p0 + p1 + p2 + p3);
}

// ============================================================================
// 3. Exact FP32 LayerNorm (D = 1152, eps = 1e-6)
//    Grid: (N_p, 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void vis_layernorm_1152(
    device const float* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device const bfloat* B [[buffer(2)]],
    device float* Y [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint p [[threadgroup_position_in_grid]]
) {
    device const float* xp = X + p * 1152u;
    device float* yp = Y + p * 1152u;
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
        yp[d] = (xp[d] - mu) * inv_std * float(W[d]) + float(B[d]);
    }
}

// ============================================================================
// 4. 2D Vision RoPE in-place on Q (qkv[p, 0..1151]) and K (qkv[p, 1152..2303])
//    16 heads x head_dim=72 (rotary half=36: 0..17 -> row, 18..35 -> col; theta=10000)
//    Grid: (32, N_p, 1), TG: (36, 1, 1) -> qk_head = gid.x (0..15 Q, 16..31 K)
// ============================================================================
kernel void vis_apply_2d_rope(
    device float* qkv [[buffer(0)]],            // [N_p, 3456]
    device const int2* patch_rc [[buffer(1)]],  // [N_p] (row, col)
    constant uint& N_p [[buffer(2)]],
    uint d [[thread_index_in_threadgroup]],     // 0..35
    uint2 tg [[threadgroup_position_in_grid]]   // x: 0..31 (16 Q + 16 K), y: p
) {
    uint p = tg.y;
    if (d >= 36u || p >= N_p) return;
    int2 rc = patch_rc[p];
    uint k = (d < 18u) ? d : (d - 18u);
    float coord = float((d < 18u) ? rc.x : rc.y);
    float inv_freq = pow(10000.0f, -float(2u * k) / 36.0f);
    float ang = coord * inv_freq;
    float c = cos(ang), s = sin(ang);

    device float* vec = qkv + p * 3456u + tg.x * 72u;
    float x0 = vec[d];
    float x1 = vec[d + 36u];
    vec[d]       = x0 * c - x1 * s;
    vec[d + 36u] = x1 * c + x0 * s;
}

// ============================================================================
// 5. Full attention. One SIMD group processes a 2x2 patch group, sharing
// each key and value across four queries. The grid is even in both axes,
// so groups are complete and never cross a frame boundary.
// ============================================================================
kernel void vis_flash_attn(
    device const float* qkv [[buffer(0)]],       // [N_p, 3456]
    constant uint& frame_len [[buffer(1)]],
    device float* attn_out [[buffer(2)]],        // [N_p, 1152]
    constant uint& N_p [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr uint queries = 4;
    constexpr float scale = 0.11785113019775793f; // 1 / sqrt(72)
    const uint first = (tg.y * 4u + sg) * queries;
    if (first >= N_p) return;

    // 24 lanes cover the 72 channels. All 32 participate in simd_sum.
    const uint offset = tg.x * 72u + lane * 3u;
    float3 q[queries], out[queries];
    float peak[queries], sum[queries];
    for (uint i = 0; i < queries; ++i) {
        device const float* p = qkv + (first + i) * 3456u + offset;
        q[i] = lane < 24u ? float3(p[0], p[1], p[2]) * scale : float3(0);
        out[i] = float3(0);
        peak[i] = -3.4028234e38f;
        sum[i] = 0.0f;
    }

    const uint begin = (first / frame_len) * frame_len;
    for (uint j = begin; j < begin + frame_len; ++j) {
        device const float* p = qkv + j * 3456u + offset;
        float3 k = lane < 24u ? float3(p[1152], p[1153], p[1154]) : float3(0);
        float3 v = lane < 24u ? float3(p[2304], p[2305], p[2306]) : float3(0);
        for (uint i = 0; i < queries; ++i) {
            // Keep the original FP32 reduction and multiply-add order.
            float score = simd_sum(fma(q[i].z, k.z, fma(q[i].y, k.y, q[i].x * k.x)));
            float m = max(peak[i], score);
            float rescale = exp(peak[i] - m);
            float weight = exp(score - m);
            peak[i] = m;
            sum[i] = sum[i] * rescale + weight;
            out[i] = fma(weight, v, out[i] * rescale);
        }
    }

    if (lane < 24u) {
        for (uint i = 0; i < queries; ++i) {
            device float* dst = attn_out + (first + i) * 1152u + offset;
            float3 y = out[i] * (1.0f / sum[i]);
            dst[0] = y.x;
            dst[1] = y.y;
            dst[2] = y.z;
        }
    }
}
