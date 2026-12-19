#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float silu_f(float x) { return x / (1.0f + fast::exp(-x)); }
inline float sigmoid_f(float x) { return 1.0f / (1.0f + fast::exp(-x)); }
inline float softplus_f(float x) { return (x > 20.0f) ? x : log(1.0f + exp(x)); }

inline float dot16_q6(uint w0, uint w1, uint w2, float4 x0, float4 x1, float4 x2, float4 x3) {
    float4 a0 = float4(
        float(w0 & 0x3Fu), float((w0 >> 6) & 0x3Fu),
        float((w0 >> 12) & 0x3Fu), float((w0 >> 18) & 0x3Fu));
    float4 a1 = float4(
        float((w0 >> 24) & 0x3Fu), float(((w0 >> 30) | ((w1 & 0xFu) << 2)) & 0x3Fu),
        float((w1 >> 4) & 0x3Fu), float((w1 >> 10) & 0x3Fu));
    float4 a2 = float4(
        float((w1 >> 16) & 0x3Fu), float((w1 >> 22) & 0x3Fu),
        float(((w1 >> 28) | ((w2 & 0x3u) << 4)) & 0x3Fu), float((w2 >> 2) & 0x3Fu));
    float4 a3 = float4(
        float((w2 >> 8) & 0x3Fu), float((w2 >> 14) & 0x3Fu),
        float((w2 >> 20) & 0x3Fu), float((w2 >> 26) & 0x3Fu));
    return dot(a0, x0) + dot(a1, x1) + dot(a2, x2) + dot(a3, x3);
}

// ============================================================================
// 1. Embedding Lookup (Q8_g64) + Tile4 -> H[T, 4, 2048]
// ============================================================================
kernel void embed_q8_g64_tile4(
    device const uint* W [[buffer(0)]],
    device const bfloat* S [[buffer(1)]],
    device const bfloat* B [[buffer(2)]],
    device const int* token_ids [[buffer(3)]],
    device float* out_H [[buffer(4)]],
    constant uint& T [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= 2048u || t >= T) return;
    uint tok = uint(token_ids[t]);
    uint word = W[tok * 512u + (d >> 2)];
    uint q = (word >> ((d & 3u) * 8u)) & 0xFFu;
    uint g = d >> 6;
    float val = float(q) * float(S[tok * 32u + g]) + float(B[tok * 32u + g]);
    uint base = t * 8192u + d;
    out_H[base]        = val;
    out_H[base + 2048] = val;
    out_H[base + 4096] = val;
    out_H[base + 6144] = val;
}

kernel void scatter_vision_embed_tile4(
    device const float* vis_feats [[buffer(0)]],
    device const int* tok_to_vis [[buffer(1)]],
    device float* out_H [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= 2048u || t >= T) return;
    int vi = tok_to_vis[t];
    if (vi < 0) return;
    float val = vis_feats[uint(vi) * 2048u + d];
    uint base = t * 8192u + d;
    out_H[base]         = val;
    out_H[base + 2048u] = val;
    out_H[base + 4096u] = val;
    out_H[base + 6144u] = val;
}

// ============================================================================
// 2. Group RMSNorm (Qwen4 zero-centered: 1.0 + weight), group_size = 2048
//    Grid: (4, T, 1), TG: (256, 1, 1)
// ============================================================================
kernel void rms_norm_qwen4_g2048(
    device const float* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    uint stream = tg_pos.x;
    uint t = tg_pos.y;
    uint row_off = t * 8192u + stream * 2048u;
    uint w_off = stream * 2048u;

    device const float4* x4 = (device const float4*)(x + row_off);
    float4 v0 = x4[tid];
    float4 v1 = x4[tid + 256];
    float sum_sq = dot(v0, v0) + dot(v1, v1);

    sum_sq = simd_sum(sum_sq);
    threadgroup float sg_sums[8];
    uint sg_id = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0) sg_sums[sg_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = (lane < 8) ? sg_sums[lane] : 0.0f;
    total = simd_sum(total);
    float inv_rms = rsqrt(total * (1.0f / 2048.0f) + eps);

    uint idx0 = tid * 4u;
    uint idx1 = (tid + 256u) * 4u;
    float4 w0 = float4(float(w[w_off + idx0]),     float(w[w_off + idx0 + 1]),
                       float(w[w_off + idx0 + 2]), float(w[w_off + idx0 + 3])) + 1.0f;
    float4 w1 = float4(float(w[w_off + idx1]),     float(w[w_off + idx1 + 1]),
                       float(w[w_off + idx1 + 2]), float(w[w_off + idx1 + 3])) + 1.0f;
    device float4* y4 = (device float4*)(y + row_off);
    y4[tid]       = v0 * inv_rms * w0;
    y4[tid + 256] = v1 * inv_rms * w1;
}

// 2b. FP16-output Group RMSNorm for Prefill T >= 17: halves normed_buf (67 MB -> 33.5 MB)
//     so it fits 100% inside M4 Max's 48 MB SLC across hc_norm -> hc_down_inj -> hc_up_mix!
kernel void rms_norm_qwen4_g2048_f16(
    device const float* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device half* y [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    uint stream = tg_pos.x;
    uint t = tg_pos.y;
    uint row_off = t * 8192u + stream * 2048u;
    uint w_off = stream * 2048u;

    device const float4* x4 = (device const float4*)(x + row_off);
    float4 v0 = x4[tid];
    float4 v1 = x4[tid + 256];
    float sum_sq = dot(v0, v0) + dot(v1, v1);

    sum_sq = simd_sum(sum_sq);
    threadgroup float sg_sums[8];
    uint sg_id = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0) sg_sums[sg_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = (lane < 8) ? sg_sums[lane] : 0.0f;
    total = simd_sum(total);
    float inv_rms = rsqrt(total * (1.0f / 2048.0f) + eps);

    uint idx0 = tid * 4u;
    uint idx1 = (tid + 256u) * 4u;
    float4 w0 = float4(float(w[w_off + idx0]),     float(w[w_off + idx0 + 1]),
                       float(w[w_off + idx0 + 2]), float(w[w_off + idx0 + 3])) + 1.0f;
    float4 w1 = float4(float(w[w_off + idx1]),     float(w[w_off + idx1 + 1]),
                       float(w[w_off + idx1 + 2]), float(w[w_off + idx1 + 3])) + 1.0f;
    device half4* y4 = (device half4*)(y + row_off);
    y4[tid]       = half4(v0 * inv_rms * w0);
    y4[tid + 256] = half4(v1 * inv_rms * w1);
}

// ============================================================================
// 3. High-Bandwidth Q8_g64 GEMV (485 GB/s on linear_proj & full_proj!)
// ============================================================================
kernel void q8_g64_gemv(
    device const uint4* W [[buffer(0)]],
    device const bfloat* S [[buffer(1)]],
    device const bfloat* B [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    uint row0 = (tg_pos.x * 4u + sg_id) * 2u;
    uint t = tg_pos.y;
    if (row0 >= N) return;
    bool has1 = (row0 + 1u < N);

    uint k_groups = K >> 6;
    uint row_u4 = K >> 4;
    device const float* xt = x + t * K;

    uint g_in_step = lane >> 2;
    uint u4_in_g   = lane & 3u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint g_base = 0; g_base < k_groups; g_base += 8u) {
        uint g = g_base + g_in_step;
        if (g < k_groups) {
            uint k_off = (g << 6) + (u4_in_g << 4);
            float4 x0 = *(device const float4*)(xt + k_off);
            float4 x1 = *(device const float4*)(xt + k_off + 4);
            float4 x2 = *(device const float4*)(xt + k_off + 8);
            float4 x3 = *(device const float4*)(xt + k_off + 12);
            float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w) +
                         (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);

            uint w_idx = row0 * row_u4 + (g << 2) + u4_in_g;
            uint4 w0 = W[w_idx];
            uint sb_idx = row0 * k_groups + g;
            float d0 = dot(float4(as_type<uchar4>(w0.x)), x0) +
                       dot(float4(as_type<uchar4>(w0.y)), x1) +
                       dot(float4(as_type<uchar4>(w0.z)), x2) +
                       dot(float4(as_type<uchar4>(w0.w)), x3);
            acc0 += d0 * float(S[sb_idx]) + xsum * float(B[sb_idx]);

            if (has1) {
                uint4 w1 = W[w_idx + row_u4];
                float d1 = dot(float4(as_type<uchar4>(w1.x)), x0) +
                           dot(float4(as_type<uchar4>(w1.y)), x1) +
                           dot(float4(as_type<uchar4>(w1.z)), x2) +
                           dot(float4(as_type<uchar4>(w1.w)), x3);
                acc1 += d1 * float(S[sb_idx + k_groups]) + xsum * float(B[sb_idx + k_groups]);
            }
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        y[t * N + row0] = acc0;
        if (has1) y[t * N + row0 + 1u] = acc1;
    }
}

// ============================================================================
// 3a. ZERO-ATOMIC Split-K=8 Q8_g64 for hc_down_inj [260 or 256, 8192]!
//     520 TGs x 64t (2 sg/TG x 2 rows/sg) -> fills all 40 M4 Max GPU cores!
//     Writes part[T, 8, 260] with ZERO atomics & ZERO pre-clearing!
//     Grid: ((N + 3) / 4, 8, T), TG: (64, 1, 1)
// ============================================================================
kernel void hc_down_inj_split8_na(
    device const uint4* W [[buffer(0)]],        // [N, 512] uint4
    device const bfloat* S [[buffer(1)]],       // [N, 128]
    device const bfloat* B [[buffer(2)]],       // [N, 128]
    device const float* x [[buffer(3)]],        // [T, 8192]
    device float* part [[buffer(4)]],           // [T, 8, 260]
    constant uint& N [[buffer(5)]],             // 260 or 256
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]   // x: row_tile, y: k_split(0..7), z: t
) {
    uint row0 = (tg.x * 2u + sg) * 2u;
    uint t = tg.z;
    if (row0 >= N) return;
    bool has1 = (row0 + 1u < N);

    device const float* xt = x + t * 8192u;
    uint g0 = tg.y * 16u;
    uint g_in = lane >> 2;
    uint u4 = lane & 3u;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint s = 0; s < 2u; ++s) {
        uint g = g0 + s * 8u + g_in;
        uint ko = (g << 6) + (u4 << 4);
        float4 x0 = *(device const float4*)(xt + ko);
        float4 x1 = *(device const float4*)(xt + ko + 4);
        float4 x2 = *(device const float4*)(xt + ko + 8);
        float4 x3 = *(device const float4*)(xt + ko + 12);
        float xs = (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+
                   (x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);
        uint woff = (g << 2) + u4;
        uint4 w0 = W[row0 * 512u + woff];
        float d0 = dot(float4(as_type<uchar4>(w0.x)), x0) + dot(float4(as_type<uchar4>(w0.y)), x1) +
                   dot(float4(as_type<uchar4>(w0.z)), x2) + dot(float4(as_type<uchar4>(w0.w)), x3);
        acc0 += d0 * float(S[row0 * 128u + g]) + xs * float(B[row0 * 128u + g]);
        if (has1) {
            uint4 w1 = W[(row0 + 1u) * 512u + woff];
            float d1 = dot(float4(as_type<uchar4>(w1.x)), x0) + dot(float4(as_type<uchar4>(w1.y)), x1) +
                       dot(float4(as_type<uchar4>(w1.z)), x2) + dot(float4(as_type<uchar4>(w1.w)), x3);
            acc1 += d1 * float(S[(row0 + 1u) * 128u + g]) + xs * float(B[(row0 + 1u) * 128u + g]);
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        uint dst = (t * 8u + tg.y) * 260u + row0;
        part[dst] = acc0;
        if (has1) part[dst + 1u] = acc1;
    }
}

// ============================================================================
// 3b. 512 TGs x 64t (2 sg/TG x 2 dims/sg, TG-cached silu of 8-split sum!)
//     Fills all 40 M4 Max GPU cores + precomputes inj_gate[t] ONCE in TG 0!
//     Grid: (512, T, 1), TG: (64, 1, 1)
// ============================================================================
kernel void hc_up_mix_s8(
    device const uint4* W_up [[buffer(0)]],      // [2048, 4, 16] uint4
    device const bfloat* S_up [[buffer(1)]],     // [2048, 4, 4]
    device const bfloat* B_up [[buffer(2)]],     // [2048, 4, 4]
    device const float* part [[buffer(3)]],      // [T, 8, 260]
    device const float* normed [[buffer(4)]],    // [T, 4, 2048]
    device float* out_mixed [[buffer(5)]],       // [T, 2048]
    device float4* inj_gate [[buffer(6)]],       // [T] float4
    constant uint& has_inj [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]] // x: 0..511, y: t
) {
    uint t = tg_pos.y;
    device const float* pt = part + t * 2080u;

    threadgroup float tg_mix[256];
    uint tid = sg_id * 32u + lane; // 0..63 -> 4 floats each!
    uint j0 = tid * 4u;
    float4 sm = float4(0.0f);
    for (uint sp = 0; sp < 8u; ++sp) sm += *(device const float4*)(pt + sp * 260u + j0);
    *(threadgroup float4*)(tg_mix + j0) = float4(
        silu_f(sm.x * 0.25f), silu_f(sm.y * 0.25f), silu_f(sm.z * 0.25f), silu_f(sm.w * 0.25f));

    if (has_inj && tg_pos.x == 0u && tid == 0u) {
        float4 si = float4(0.0f);
        for (uint sp = 0; sp < 8u; ++sp) si += *(device const float4*)(pt + sp * 260u + 256u);
        inj_gate[t] = float4(2.0f * sigmoid_f(si.x * 0.25f), 2.0f * sigmoid_f(si.y * 0.25f),
                             2.0f * sigmoid_f(si.z * 0.25f), 2.0f * sigmoid_f(si.w * 0.25f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lane_k = lane & 15u;
    uint half_id = lane >> 4;
    uint g = lane_k >> 2;
    uint k_off = lane_k << 4;

    float4 x0 = *(threadgroup const float4*)(tg_mix + k_off);
    float4 x1 = *(threadgroup const float4*)(tg_mix + k_off + 4);
    float4 x2 = *(threadgroup const float4*)(tg_mix + k_off + 8);
    float4 x3 = *(threadgroup const float4*)(tg_mix + k_off + 12);
    float xsum = (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+(x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);

    uint d_base = (tg_pos.x * 2u + sg_id) * 2u;
    uint sA = half_id * 2u;
    uint sB = sA + 1u;
    uint nbase = t * 8192u;

    for (uint i = 0; i < 2u; ++i) {
        uint d = d_base + i;
        uint bw = (d * 4u + sA) * 16u + lane_k;
        uint bsb = (d * 4u + sA) * 4u + g;
        uint4 wA = W_up[bw];
        uint4 wB = W_up[bw + 16u];
        float vA = (dot(float4(as_type<uchar4>(wA.x)), x0) + dot(float4(as_type<uchar4>(wA.y)), x1) +
                    dot(float4(as_type<uchar4>(wA.z)), x2) + dot(float4(as_type<uchar4>(wA.w)), x3)) * float(S_up[bsb]) + xsum * float(B_up[bsb]);
        float vB = (dot(float4(as_type<uchar4>(wB.x)), x0) + dot(float4(as_type<uchar4>(wB.y)), x1) +
                    dot(float4(as_type<uchar4>(wB.z)), x2) + dot(float4(as_type<uchar4>(wB.w)), x3)) * float(S_up[bsb + 4u]) + xsum * float(B_up[bsb + 4u]);
        vA += simd_shuffle_xor(vA, 1); vA += simd_shuffle_xor(vA, 2); vA += simd_shuffle_xor(vA, 4); vA += simd_shuffle_xor(vA, 8);
        vB += simd_shuffle_xor(vB, 1); vB += simd_shuffle_xor(vB, 2); vB += simd_shuffle_xor(vB, 4); vB += simd_shuffle_xor(vB, 8);
        float contrib = (lane_k == 0u) ? (sigmoid_f(vA) * normed[nbase + sA * 2048u + d] +
                                          sigmoid_f(vB) * normed[nbase + sB * 2048u + d]) : 0.0f;
        float other = simd_shuffle_xor(contrib, 16);
        if (lane == 0u) out_mixed[t * 2048u + d] = 0.25f * (contrib + other);
    }
}

kernel void hc_down_reduce_s8_t1(
    device const float* part [[buffer(0)]],
    device float* flat_mix [[buffer(1)]],
    device float4* inj_gate [[buffer(2)]],
    constant uint& has_inj [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    float sm = 0.0f;
    for (uint sp = 0; sp < 8u; ++sp) sm += part[sp * 260u + tid];
    flat_mix[tid] = silu_f(sm * 0.25f);
    if (has_inj && tid == 0u) {
        float4 si = float4(0.0f);
        for (uint sp = 0; sp < 8u; ++sp) si += *(device const float4*)(part + sp * 260u + 256u);
        inj_gate[0] = float4(2.0f * sigmoid_f(si.x * 0.25f), 2.0f * sigmoid_f(si.y * 0.25f),
                             2.0f * sigmoid_f(si.z * 0.25f), 2.0f * sigmoid_f(si.w * 0.25f));
    }
}

kernel void hc_up_mix_flat_t1(
    device const uint4* W_up [[buffer(0)]],
    device const bfloat* S_up [[buffer(1)]],
    device const bfloat* B_up [[buffer(2)]],
    device const float* flat_mix [[buffer(3)]],
    device const float* normed [[buffer(4)]],
    device float* out_mixed [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint tg_x [[threadgroup_position_in_grid]]
) {
    uint lane_k = lane & 15u;
    uint half_id = lane >> 4;
    uint g = lane_k >> 2;
    uint k_off = lane_k << 4;

    float4 x0 = *(device const float4*)(flat_mix + k_off);
    float4 x1 = *(device const float4*)(flat_mix + k_off + 4u);
    float4 x2 = *(device const float4*)(flat_mix + k_off + 8u);
    float4 x3 = *(device const float4*)(flat_mix + k_off + 12u);
    float xsum = (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+(x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);

    uint d_base = (tg_x * 2u + sg_id) * 2u;
    uint sA = half_id * 2u;
    uint sB = sA + 1u;

    for (uint i = 0; i < 2u; ++i) {
        uint d = d_base + i;
        uint bw = (d * 4u + sA) * 16u + lane_k;
        uint bsb = (d * 4u + sA) * 4u + g;
        uint4 wA = W_up[bw];
        uint4 wB = W_up[bw + 16u];
        float vA = (dot(float4(as_type<uchar4>(wA.x)), x0) + dot(float4(as_type<uchar4>(wA.y)), x1) +
                    dot(float4(as_type<uchar4>(wA.z)), x2) + dot(float4(as_type<uchar4>(wA.w)), x3)) * float(S_up[bsb]) + xsum * float(B_up[bsb]);
        float vB = (dot(float4(as_type<uchar4>(wB.x)), x0) + dot(float4(as_type<uchar4>(wB.y)), x1) +
                    dot(float4(as_type<uchar4>(wB.z)), x2) + dot(float4(as_type<uchar4>(wB.w)), x3)) * float(S_up[bsb + 4u]) + xsum * float(B_up[bsb + 4u]);
        vA += simd_shuffle_xor(vA, 1); vA += simd_shuffle_xor(vA, 2); vA += simd_shuffle_xor(vA, 4); vA += simd_shuffle_xor(vA, 8);
        vB += simd_shuffle_xor(vB, 1); vB += simd_shuffle_xor(vB, 2); vB += simd_shuffle_xor(vB, 4); vB += simd_shuffle_xor(vB, 8);
        float contrib = (lane_k == 0u) ? (sigmoid_f(vA) * normed[sA * 2048u + d] +
                                          sigmoid_f(vB) * normed[sB * 2048u + d]) : 0.0f;
        float other = simd_shuffle_xor(contrib, 16);
        if (lane == 0u) out_mixed[d] = 0.25f * (contrib + other);
    }
}

// ============================================================================
// 3c. AUTOTUNED WINNER B3: 1024 TGs x 32t (1 sg/TG, 2 rows/sg) + precomputed float4 inj_gate!
//     Grid: (1024, T, 1), TG: (32, 1, 1)
// ============================================================================
kernel void q8_g64_out_hc_inject_b3(
    device const uint4* W [[buffer(0)]],        // [2048, 256] uint4 (K=4096)
    device const bfloat* S [[buffer(1)]],       // [2048, 64]
    device const bfloat* B [[buffer(2)]],       // [2048, 64]
    device const float* x [[buffer(3)]],        // [T, 4096]
    device const float4* inj_gate [[buffer(4)]],// [T] precomputed float4(2*sigmoid(ir/4))!
    device float* H [[buffer(5)]],              // [T, 4, 2048]
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]] // x: 0..1023, y: t
) {
    uint row0 = tg_pos.x * 2u;
    uint t = tg_pos.y;
    device const float* xt = x + t * 4096u;
    uint g_in = lane >> 2;
    uint u4 = lane & 3u;

    uint w_base0 = row0 * 256u;
    uint sb_base0 = row0 * 64u;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint g_base = 0; g_base < 64u; g_base += 8u) {
        uint g = g_base + g_in;
        uint ko = (g << 6) + (u4 << 4);
        float4 x0 = *(device const float4*)(xt + ko);
        float4 x1 = *(device const float4*)(xt + ko + 4);
        float4 x2 = *(device const float4*)(xt + ko + 8);
        float4 x3 = *(device const float4*)(xt + ko + 12);
        float xs = (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+
                   (x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);
        uint woff = (g << 2) + u4;
        uint4 w0 = W[w_base0 + woff];
        acc0 += (dot(float4(as_type<uchar4>(w0.x)), x0) + dot(float4(as_type<uchar4>(w0.y)), x1) +
                 dot(float4(as_type<uchar4>(w0.z)), x2) + dot(float4(as_type<uchar4>(w0.w)), x3)) * float(S[sb_base0 + g]) + xs * float(B[sb_base0 + g]);
        uint4 w1 = W[w_base0 + 256u + woff];
        acc1 += (dot(float4(as_type<uchar4>(w1.x)), x0) + dot(float4(as_type<uchar4>(w1.y)), x1) +
                 dot(float4(as_type<uchar4>(w1.z)), x2) + dot(float4(as_type<uchar4>(w1.w)), x3)) * float(S[sb_base0 + 64u + g]) + xs * float(B[sb_base0 + 64u + g]);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);

    if (lane == 0) {
        float4 ig = inj_gate[t];
        uint hb = t * 8192u;
        uint r1 = row0 + 1u;
        H[hb + row0]        += acc0 * ig.x;
        H[hb + 2048 + row0] += acc0 * ig.y;
        H[hb + 4096 + row0] += acc0 * ig.z;
        H[hb + 6144 + row0] += acc0 * ig.w;
        H[hb + r1]          += acc1 * ig.x;
        H[hb + 2048 + r1]   += acc1 * ig.y;
        H[hb + 4096 + r1]   += acc1 * ig.z;
        H[hb + 6144 + r1]   += acc1 * ig.w;
    }
}

// ============================================================================
// 4. PLE Layer Kernels
// ============================================================================
kernel void ple_gate_apply(
    device const float* keys [[buffer(0)]],
    device const float* queries [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device float* gated_vals [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    uint s = tg_pos.x;
    uint t = tg_pos.y;
    uint off = t * 8192u + s * 2048u;
    device const float4* k4 = (device const float4*)(keys + off);
    device const float4* q4 = (device const float4*)(queries + off);
    float acc = dot(k4[tid], q4[tid]) + dot(k4[tid + 256], q4[tid + 256]);
    acc = simd_sum(acc);
    threadgroup float sg_sums[8];
    uint sg_id = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0) sg_sums[sg_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = (lane < 8) ? sg_sums[lane] : 0.0f;
    total = simd_sum(total);
    float g = total * (1.0f / sqrt(2048.0f));
    float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
    float gate = sigmoid_f(sgn * sqrt(max(fabs(g), 1e-6f)));

    device const float4* v4 = (device const float4*)(values + t * 2048u);
    device float4* out4 = (device float4*)(gated_vals + off);
    out4[tid]       = v4[tid] * gate;
    out4[tid + 256] = v4[tid + 256] * gate;
}

kernel void ple_dilated_conv_add_H(
    device const float* normed [[buffer(0)]],
    device const float* gated_vals [[buffer(1)]],
    device const bfloat* conv_w [[buffer(2)]],
    device float* conv_state [[buffer(3)]],
    device float* H [[buffer(4)]],
    device float* conv_hist [[buffer(5)]], // optional [8, 9, 8192] when save_hist != 0
    constant uint& T [[buffer(6)]],
    constant uint& save_hist [[buffer(7)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= 8192u) return;
    float w0 = float(conv_w[c * 4u + 0u]);
    float w1 = float(conv_w[c * 4u + 1u]);
    float w2 = float(conv_w[c * 4u + 2u]);
    float w3 = float(conv_w[c * 4u + 3u]);

    float hist[9];
    for (uint i = 0; i < 9u; ++i) hist[i] = conv_state[i * 8192u + c];

    for (uint t = 0; t < T; ++t) {
        float cur = normed[t * 8192u + c];
        float conv = hist[0] * w0 + hist[3] * w1 + hist[6] * w2 + cur * w3;
        H[t * 8192u + c] += gated_vals[t * 8192u + c] + silu_f(conv);
        for (uint i = 0; i < 8u; ++i) hist[i] = hist[i + 1u];
        hist[8] = cur;
        if (save_hist && t < 8u) {
            for (uint i = 0; i < 9u; ++i) conv_hist[(t * 9u + i) * 8192u + c] = hist[i];
        }
    }
    for (uint i = 0; i < 9u; ++i) conv_state[i * 8192u + c] = hist[i];
}

// ============================================================================
// 5. Gated DeltaNet Kernels (ONLY 3 tiny dispatches: conv+norm+gbeta, recur, rmsnorm_gated)
// ============================================================================
// Parallel race-free DeltaNet conv1d + L2-norm + g/beta for ANY T >= 1!
// Reads conv_in[3, 8192], writes updated state to conv_out_state[3, 8192] from tg.y == T-1!
// Grid: (64, T, 1), TG: (128, 1, 1) -> 512x more parallelism at T=512!
kernel void deltanet_conv_norm_gbeta_fused(
    device const float* qkvzab [[buffer(0)]],
    device const bfloat* conv_w [[buffer(1)]],
    device const float* conv_in [[buffer(2)]],
    device float* conv_out_state [[buffer(3)]],
    device const bfloat* A_log [[buffer(4)]],
    device const bfloat* dt_bias [[buffer(5)]],
    device float* conv_out [[buffer(6)]],
    device float* out_g [[buffer(7)]],
    device float* out_beta [[buffer(8)]],
    device float* conv_hist [[buffer(9)]], // optional [8, 3, 8192] when save_hist != 0
    constant uint& T [[buffer(10)]],
    constant uint& save_hist [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]] // x: 0..63, y: 0..T-1
) {
    uint c = tg.x * 128u + tid;
    uint t = tg.y;
    float w0 = float(conv_w[c * 4u + 0u]);
    float w1 = float(conv_w[c * 4u + 1u]);
    float w2 = float(conv_w[c * 4u + 2u]);
    float w3 = float(conv_w[c * 4u + 3u]);

    float x0 = (t >= 3u) ? qkvzab[(t - 3u) * 12352u + c] : conv_in[t * 8192u + c];
    float x1 = (t >= 2u) ? qkvzab[(t - 2u) * 12352u + c] : conv_in[(t + 1u) * 8192u + c];
    float x2 = (t >= 1u) ? qkvzab[(t - 1u) * 12352u + c] : conv_in[(t + 2u) * 8192u + c];
    float x3 = qkvzab[t * 12352u + c];

    if (t == T - 1u) {
        conv_out_state[0u * 8192u + c] = x1;
        conv_out_state[1u * 8192u + c] = x2;
        conv_out_state[2u * 8192u + c] = x3;
    }
    if (save_hist && t < 8u) {
        conv_hist[(t * 3u + 0u) * 8192u + c] = x1;
        conv_hist[(t * 3u + 1u) * 8192u + c] = x2;
        conv_hist[(t * 3u + 2u) * 8192u + c] = x3;
    }

    float v = silu_f(x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3);

    threadgroup float sg_sq[4];
    uint sg_id = tid >> 5;
    uint lane = tid & 31u;

    if (tg.x < 32u) {
        float sq = simd_sum(v * v);
        if (lane == 0) sg_sq[sg_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3];
        float inv = rsqrt(tot + 1e-6f);
        if (tg.x < 16u) inv *= (1.0f / sqrt(128.0f));
        v *= inv;
    } else if (tid == 0) {
        uint hv = tg.x - 32u;
        float a_val = qkvzab[t * 12352u + 12288u + hv];
        float b_val = qkvzab[t * 12352u + 12320u + hv];
        out_g[t * 32u + hv] = exp(-exp(float(A_log[hv])) * softplus_f(a_val + float(dt_bias[hv])));
        out_beta[t * 32u + hv] = sigmoid_f(b_val);
    }
    conv_out[t * 8192u + c] = v;
}

kernel void deltanet_recurrence(
    device const float* conv_out [[buffer(0)]],
    device const float* g_buf [[buffer(1)]],
    device const float* beta_buf [[buffer(2)]],
    device const float* state_in [[buffer(3)]],
    device float* state_out [[buffer(4)]],
    device float* y_out [[buffer(5)]],
    constant uint& T [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    uint hv = tg_pos.y;
    uint hk = hv >> 1;
    uint row_in_sg = lane >> 2;
    uint lane_in_row = lane & 3u;
    uint dv = tg_pos.x * 32u + sg_id * 8u + row_in_sg;

    uint st_off = (hv * 128u + dv) * 128u + lane_in_row * 32u;
    device const float4* st_in4 = (device const float4*)(state_in + st_off);
    device float4* st_out4 = (device float4*)(state_out + st_off);
    float4 s[8];
    for (uint i = 0; i < 8u; ++i) s[i] = st_in4[i];

    // Cache q[128] and k[128] in threadgroup memory ONCE per token (ONLY 1 KB TG mem -> max occupancy!)
    threadgroup float tq[128];
    threadgroup float tk[128];

    for (uint t = 0u; t < T; ++t) {
        uint cbase = t * 8192u;
        tq[tid] = conv_out[cbase + hk * 128u + tid];
        tk[tid] = conv_out[cbase + 2048u + hk * 128u + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float gt = g_buf[t * 32u + hv];
        float bt = beta_buf[t * 32u + hv];
        threadgroup const float4* q4 = (threadgroup const float4*)(tq + lane_in_row * 32u);
        threadgroup const float4* k4 = (threadgroup const float4*)(tk + lane_in_row * 32u);
        float vt = conv_out[cbase + 4096u + hv * 128u + dv];

        float kv = 0.0f;
        float4 kv4[8];
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            kv4[i] = k4[i];
            s[i] *= gt;
            kv += dot(s[i], kv4[i]);
        }
        kv += simd_shuffle_xor(kv, 1);
        kv += simd_shuffle_xor(kv, 2);

        float delta = (vt - kv) * bt;

        float out = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            s[i] = fma(kv4[i], float4(delta), s[i]);
            out += dot(s[i], q4[i]);
        }
        out += simd_shuffle_xor(out, 1);
        out += simd_shuffle_xor(out, 2);

        if (lane_in_row == 0) y_out[t * 4096u + hv * 128u + dv] = out;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 8u; ++i) st_out4[i] = s[i];
}

kernel void deltanet_rms_norm_gated_sigmoid(
    device float* y [[buffer(0)]],
    device const float* qkvzab [[buffer(1)]],
    device const bfloat* w [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    uint hv = tg_pos.x;
    uint t = tg_pos.y;
    device float4* yp = (device float4*)(y + t * 4096u + hv * 128u);
    device const float4* zp = (device const float4*)(qkvzab + t * 12352u + 8192u + hv * 128u);
    float4 v = yp[lane];
    float4 z = zp[lane];
    float sq = simd_sum(dot(v, v));
    float inv_rms = rsqrt(sq * (1.0f / 128.0f) + eps);
    uint idx = lane * 4u;
    float4 ww = float4(float(w[idx]), float(w[idx + 1]), float(w[idx + 2]), float(w[idx + 3]));
    float4 g = float4(sigmoid_f(z.x), sigmoid_f(z.y), sigmoid_f(z.z), sigmoid_f(z.w));
    yp[lane] = v * inv_rms * ww * g;
}

kernel void deltanet_rms_norm_gated_sigmoid_f16(
    device const float* y_in [[buffer(0)]],
    device const float* qkvzab [[buffer(1)]],
    device const bfloat* w [[buffer(2)]],
    device half* y_out [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    uint hv = tg_pos.x;
    uint t = tg_pos.y;
    device const float4* yp = (device const float4*)(y_in + t * 4096u + hv * 128u);
    device const float4* zp = (device const float4*)(qkvzab + t * 12352u + 8192u + hv * 128u);
    float4 v = yp[lane];
    float4 z = zp[lane];
    float sq = simd_sum(dot(v, v));
    float inv_rms = rsqrt(sq * (1.0f / 128.0f) + eps);
    uint idx = lane * 4u;
    float4 ww = float4(float(w[idx]), float(w[idx + 1]), float(w[idx + 2]), float(w[idx + 3]));
    float4 g = float4(sigmoid_f(z.x), sigmoid_f(z.y), sigmoid_f(z.z), sigmoid_f(z.w));
    device half4* dp = (device half4*)(y_out + t * 4096u + hv * 128u);
    dp[lane] = half4(v * inv_rms * ww * g);
}

// Tiled Conv1D + L2-norm + direct log_g/beta emitting half conv_out for FLA prefill (T >= 128, !save_rollback)
// Grid: (64, (T + 31) / 32, 1), TG: (128, 1, 1) -> 4x less qkvzab reads, 2x less conv_out writes!
kernel void deltanet_conv_norm_gbeta_f16_tiled(
    device const float* qkvzab [[buffer(0)]],
    device const bfloat* conv_w [[buffer(1)]],
    device const float* conv_in [[buffer(2)]],
    device float* conv_out_state [[buffer(3)]],
    device const bfloat* A_log [[buffer(4)]],
    device const bfloat* dt_bias [[buffer(5)]],
    device half* conv_out_h [[buffer(6)]],
    device float* out_log_g [[buffer(7)]],
    device float* out_beta [[buffer(8)]],
    constant uint& T [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    uint c = tg.x * 128u + tid;
    uint t_start = tg.y * 32u;
    uint t_end = min(T, t_start + 32u);

    if (tg.x >= 32u && tid < (t_end - t_start)) {
        uint hv = tg.x - 32u;
        uint t = t_start + tid;
        float a_val = qkvzab[t * 12352u + 12288u + hv];
        float b_val = qkvzab[t * 12352u + 12320u + hv];
        out_log_g[t * 32u + hv] = -exp(float(A_log[hv])) * softplus_f(a_val + float(dt_bias[hv]));
        out_beta[t * 32u + hv] = sigmoid_f(b_val);
    }

    float w0 = float(conv_w[c * 4u + 0u]);
    float w1 = float(conv_w[c * 4u + 1u]);
    float w2 = float(conv_w[c * 4u + 2u]);
    float w3 = float(conv_w[c * 4u + 3u]);

    float x0 = (t_start >= 3u) ? qkvzab[(t_start - 3u) * 12352u + c] : conv_in[t_start * 8192u + c];
    float x1 = (t_start >= 2u) ? qkvzab[(t_start - 2u) * 12352u + c] : conv_in[(t_start + 1u) * 8192u + c];
    float x2 = (t_start >= 1u) ? qkvzab[(t_start - 1u) * 12352u + c] : conv_in[(t_start + 2u) * 8192u + c];

    threadgroup float sg_sq[4];
    uint sg_id = tid >> 5;
    uint lane = tid & 31u;
    float q_scale = (tg.x < 16u) ? (1.0f / sqrt(128.0f)) : 1.0f;

    for (uint t = t_start; t < t_end; ++t) {
        float x3 = qkvzab[t * 12352u + c];
        float v = silu_f(fma(x0, w0, fma(x1, w1, fma(x2, w2, x3 * w3))));
        if (tg.x < 32u) {
            float sq = simd_sum(v * v);
            if (lane == 0u) sg_sq[sg_id] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3];
            v *= rsqrt(tot + 1e-6f) * q_scale;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        conv_out_h[t * 8192u + c] = half(v);
        if (t == T - 1u) {
            conv_out_state[0u * 8192u + c] = x1;
            conv_out_state[1u * 8192u + c] = x2;
            conv_out_state[2u * 8192u + c] = x3;
        }
        x0 = x1; x1 = x2; x2 = x3;
    }
}

// Chunkwise Parallel WY Gated DeltaNet (FLA 3-Stage, C=64, Hardware MMA)
// Stage 1: Grid: ((T+63)/64, 32, 1), TG: (128, 1, 1), SMEM = 13.8 KB (2 TGs/core)
kernel void deltanet_wy_prep_c64(
    device const half* conv_h [[buffer(0)]],
    device const float* log_g_buf [[buffer(1)]],
    device const float* beta_buf [[buffer(2)]],
    device half* wy_W [[buffer(3)]],
    device half* wy_U [[buffer(4)]],
    device float* wy_G [[buffer(5)]],
    constant uint& T [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    uint chunk = tg.x;
    uint hv = tg.y;
    uint hk = hv >> 1;
    uint t0 = chunk * 64u;
    uint L = min(64u, T - t0);
    uint ch_idx = chunk * 32u + hv;

    threadgroup float Gs[64];
    threadgroup float Bs[64];
    threadgroup half  Th[64][68];
    threadgroup union {
        half  Kh[64][36];
        half  Xh[32][68];
        float Cf[32][32];
    } smem;

    if (tid < 64u) {
        float lg = (tid < L) ? log_g_buf[(t0 + tid) * 32u + hv] : 0.0f;
        Gs[tid] = simd_prefix_inclusive_sum(lg);
        Bs[tid] = (tid < L) ? beta_buf[(t0 + tid) * 32u + hv] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 32u && tid < 64u) Gs[tid] += Gs[31];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) wy_G[ch_idx * 64u + tid] = Gs[tid];

    uint sg_m = sg >> 1, sg_n = sg & 1u;
    uint r64 = tid >> 1, c64 = (tid & 1u) << 4;
    uint gt_r64 = t0 + r64;

    // 1. Strictly lower-triangular A = tril(K @ K^T, -1) * exp(G_i - G_j) * beta_i
    {
        simdgroup_float8x8 acc[4][4];
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i)
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < 128u; k0 += 32u) {
            if (r64 < L) {
                device const uint4* kp = (device const uint4*)(conv_h + gt_r64 * 8192u + 2048u + hk * 128u + k0 + c64);
                *(threadgroup uint4*)(&smem.Kh[r64][c64 + 0u]) = kp[0];
                *(threadgroup uint4*)(&smem.Kh[r64][c64 + 8u]) = kp[1];
            } else {
                *(threadgroup uint4*)(&smem.Kh[r64][c64 + 0u]) = uint4(0u);
                *(threadgroup uint4*)(&smem.Kh[r64][c64 + 8u]) = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg != 1u) {
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 a[4], b[4];
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i], &smem.Kh[sg_m * 32u + i * 8u][ks], 36);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &smem.Kh[sg_n * 32u + j * 8u][ks], 36, ulong2(0, 0), true);
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i)
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint idx = tid; idx < 1024u; idx += 128u) Th[idx >> 5][32u + (idx & 31u)] = 0.0h;
        for (uint q = 0u; q < 4u; ++q) {
            if (q == 1u) continue;
            uint qm = q >> 1, qn = q & 1u;
            if (sg == q) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i)
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_store(acc[i][j], &smem.Cf[i * 8u][j * 8u], 32);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 1024u; idx += 128u) {
                uint r = idx >> 5, c = idx & 31u;
                uint gi = qm * 32u + r, gj = qn * 32u + c;
                float av = (gi > gj && gi < L) ? (smem.Cf[r][c] * exp(Gs[gi] - Gs[gj]) * Bs[gi]) : 0.0f;
                Th[gi][gj] = half(av);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 2. Hierarchical 4x(16x16) -> 2x(32x32) -> 64x64 Schur unit-lower-triangular inversion
    {
        uint b0 = sg * 16u;
        uint j = lane & 15u;
        if (lane < 16u) {
            Th[b0 + j][b0 + j] = 1.0h;
            for (uint i = 1u; i < 16u; ++i) {
                if (j < i) {
                    float s = float(Th[b0 + i][b0 + j]);
                    for (uint m = j + 1u; m < i; ++m) s = fma(float(Th[b0 + i][b0 + m]), float(Th[b0 + m][b0 + j]), s);
                    Th[b0 + i][b0 + j] = half(-s);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u || sg == 2u) {
        uint base = (sg == 0u) ? 0u : 32u;
        uint cf_off = (sg == 0u) ? 0u : 16u;
        simdgroup_float8x8 acc[2][2];
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) for (uint j = 0u; j < 2u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint ks = 0u; ks < 16u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &Th[base + 16u + 0u][base + ks], 68);
            simdgroup_load(a1, &Th[base + 16u + 8u][base + ks], 68);
            simdgroup_load(b0, &Th[base + ks][base + 0u], 68);
            simdgroup_load(b1, &Th[base + ks][base + 8u], 68);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) for (uint j = 0u; j < 2u; ++j) simdgroup_store(acc[i][j], &smem.Cf[cf_off + i * 8u][j * 8u], 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 256u; idx += 32u) {
            uint r = idx >> 4, c = idx & 15u;
            Th[base + 16u + r][base + c] = half(-smem.Cf[cf_off + r][c]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) for (uint j = 0u; j < 2u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint ks = 0u; ks < 16u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &Th[base + 16u + 0u][base + 16u + ks], 68);
            simdgroup_load(a1, &Th[base + 16u + 8u][base + 16u + ks], 68);
            simdgroup_load(b0, &Th[base + 16u + ks][base + 0u], 68);
            simdgroup_load(b1, &Th[base + 16u + ks][base + 8u], 68);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) for (uint j = 0u; j < 2u; ++j) simdgroup_store(acc[i][j], &smem.Cf[cf_off + i * 8u][j * 8u], 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 256u; idx += 32u) {
            uint r = idx >> 4, c = idx & 15u;
            Th[base + 16u + r][base + c] = half(smem.Cf[cf_off + r][c]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        simdgroup_float8x8 acc[2][2];
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) for (uint j = 0u; j < 2u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &Th[32u + sg_m * 16u + 0u][ks], 68);
            simdgroup_load(a1, &Th[32u + sg_m * 16u + 8u][ks], 68);
            simdgroup_load(b0, &Th[ks][sg_n * 16u + 0u], 68);
            simdgroup_load(b1, &Th[ks][sg_n * 16u + 8u], 68);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) for (uint j = 0u; j < 2u; ++j) simdgroup_store(acc[i][j], &smem.Cf[sg_m * 16u + i * 8u][sg_n * 16u + j * 8u], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 1024u; idx += 128u) Th[32u + (idx >> 5)][idx & 31u] = half(-smem.Cf[idx >> 5][idx & 31u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) for (uint j = 0u; j < 2u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &Th[32u + sg_m * 16u + 0u][32u + ks], 68);
            simdgroup_load(a1, &Th[32u + sg_m * 16u + 8u][32u + ks], 68);
            simdgroup_load(b0, &Th[32u + ks][sg_n * 16u + 0u], 68);
            simdgroup_load(b1, &Th[32u + ks][sg_n * 16u + 8u], 68);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) for (uint j = 0u; j < 2u; ++j) simdgroup_store(acc[i][j], &smem.Cf[sg_m * 16u + i * 8u][sg_n * 16u + j * 8u], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 1024u; idx += 128u) Th[32u + (idx >> 5)][idx & 31u] = half(smem.Cf[idx >> 5][idx & 31u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. W = T @ (diag(beta*exp(G)) @ K), U = T @ (diag(beta) @ V) in 2 passes of 64 cols
    uint r32 = tid >> 2;
    uint c_64 = (tid & 3u) << 4;
    uint c32 = (tid & 3u) << 3;

    for (uint d0 = 0u; d0 < 128u; d0 += 64u) {
        {
            simdgroup_float8x8 acc[4][4];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kh = 0u; kh < 64u; kh += 32u) {
                uint gr = kh + r32;
                if (gr < L) {
                    half sc = half(Bs[gr] * exp(Gs[gr]));
                    device const half4* kp = (device const half4*)(conv_h + (t0 + gr) * 8192u + 2048u + hk * 128u + d0 + c_64);
                    #pragma unroll
                    for (uint u = 0u; u < 4u; ++u) *(threadgroup half4*)(&smem.Xh[r32][c_64 + u * 4u]) = kp[u] * sc;
                } else {
                    *(threadgroup uint4*)(&smem.Xh[r32][c_64 + 0u]) = uint4(0u);
                    *(threadgroup uint4*)(&smem.Xh[r32][c_64 + 8u]) = uint4(0u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (kh == 0u || sg_m == 1u) {
                    #pragma unroll
                    for (uint ks = 0u; ks < 32u; ks += 8u) {
                        simdgroup_half8x8 t[4], x[4];
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i) simdgroup_load(t[i], &Th[sg_m * 32u + i * 8u][kh + ks], 68);
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) simdgroup_load(x[j], &smem.Xh[ks][sg_n * 32u + j * 8u], 68);
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i)
                            #pragma unroll
                            for (uint j = 0u; j < 4u; ++j)
                                simdgroup_multiply_accumulate(acc[i][j], t[i], x[j], acc[i][j]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint q = 0u; q < 4u; ++q) {
                uint qm = q >> 1, qn = q & 1u;
                if (sg == q) {
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i)
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_store(acc[i][j], &smem.Cf[i * 8u][j * 8u], 32);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint gr = qm * 32u + r32;
                if (gr < L) {
                    uint dst = (ch_idx * 64u + gr) * 128u + d0 + qn * 32u + c32;
                    *(device half4*)(wy_W + dst + 0u) = half4(*(threadgroup float4*)(&smem.Cf[r32][c32 + 0u]));
                    *(device half4*)(wy_W + dst + 4u) = half4(*(threadgroup float4*)(&smem.Cf[r32][c32 + 4u]));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        {
            simdgroup_float8x8 acc[4][4];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kh = 0u; kh < 64u; kh += 32u) {
                uint gr = kh + r32;
                if (gr < L) {
                    half sc = half(Bs[gr]);
                    device const half4* vp = (device const half4*)(conv_h + (t0 + gr) * 8192u + 4096u + hv * 128u + d0 + c_64);
                    #pragma unroll
                    for (uint u = 0u; u < 4u; ++u) *(threadgroup half4*)(&smem.Xh[r32][c_64 + u * 4u]) = vp[u] * sc;
                } else {
                    *(threadgroup uint4*)(&smem.Xh[r32][c_64 + 0u]) = uint4(0u);
                    *(threadgroup uint4*)(&smem.Xh[r32][c_64 + 8u]) = uint4(0u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (kh == 0u || sg_m == 1u) {
                    #pragma unroll
                    for (uint ks = 0u; ks < 32u; ks += 8u) {
                        simdgroup_half8x8 t[4], x[4];
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i) simdgroup_load(t[i], &Th[sg_m * 32u + i * 8u][kh + ks], 68);
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) simdgroup_load(x[j], &smem.Xh[ks][sg_n * 32u + j * 8u], 68);
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i)
                            #pragma unroll
                            for (uint j = 0u; j < 4u; ++j)
                                simdgroup_multiply_accumulate(acc[i][j], t[i], x[j], acc[i][j]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint q = 0u; q < 4u; ++q) {
                uint qm = q >> 1, qn = q & 1u;
                if (sg == q) {
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i)
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_store(acc[i][j], &smem.Cf[i * 8u][j * 8u], 32);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint gr = qm * 32u + r32;
                if (gr < L) {
                    uint dst = (ch_idx * 64u + gr) * 128u + d0 + qn * 32u + c32;
                    *(device half4*)(wy_U + dst + 0u) = half4(*(threadgroup float4*)(&smem.Cf[r32][c32 + 0u]));
                    *(device half4*)(wy_U + dst + 4u) = half4(*(threadgroup float4*)(&smem.Cf[r32][c32 + 4u]));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// Stage 2: High-occupancy sequential chunk state sweep (dv=16, 64t, 256 TGs, SMEM = 8.3 KB -> 3-4 TGs/core!)
// Grid: (8, 32, 1), TG: (64, 1, 1); safe when state_in == state_out
kernel void deltanet_wy_sweep_c64(
    device const half* conv_h [[buffer(0)]],
    device const half* wy_W [[buffer(1)]],
    device half* wy_U [[buffer(2)]],
    device const float* wy_G [[buffer(3)]],
    device half* S_hist [[buffer(4)]],
    device const float* state_in [[buffer(5)]],
    device float* state_out [[buffer(6)]],
    constant uint& T [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    uint hv = tg.y, hk = hv >> 1, dv0 = tg.x * 16u, num_chunks = (T + 63u) >> 6;
    threadgroup union {
        struct { half As[64][36]; half Bs[16][36]; float Cf[16][32]; } s1;
        struct { half Utr[64][20]; half _g[64][20]; float Cf[32][16]; } s2;
        struct { half Utr[64][20]; half Khat[64][36]; } s3;
    } smem;
    threadgroup float Gs[64];
    threadgroup float diag_g[64];

    uint r16 = tid >> 2, c16_8 = (tid & 3u) << 3;
    uint r32 = tid >> 1, c32_8 = (tid & 1u) << 3;

    simdgroup_float8x8 S_reg[16];
    #pragma unroll
    for (uint k_blk = 0u; k_blk < 4u; ++k_blk) {
        uint k0 = k_blk * 32u;
        device const float4* sp = (device const float4*)(state_in + (hv * 128u + dv0 + r16) * 128u + k0 + c16_8);
        *(threadgroup float4*)(&smem.s1.Cf[r16][c16_8 + 0u]) = sp[0];
        *(threadgroup float4*)(&smem.s1.Cf[r16][c16_8 + 4u]) = sp[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(S_reg[k_blk * 4u + 0u], &smem.s1.Cf[sg * 8u][0],  32);
        simdgroup_load(S_reg[k_blk * 4u + 1u], &smem.s1.Cf[sg * 8u][8],  32);
        simdgroup_load(S_reg[k_blk * 4u + 2u], &smem.s1.Cf[sg * 8u][16], 32);
        simdgroup_load(S_reg[k_blk * 4u + 3u], &smem.s1.Cf[sg * 8u][24], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint chunk = 0u; chunk < num_chunks; ++chunk) {
        uint t0 = chunk * 64u, L = min(64u, T - t0), ch_idx = chunk * 32u + hv;
        Gs[tid] = wy_G[ch_idx * 64u + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float G_end = Gs[L - 1u], gamma_end = exp(G_end);
        diag_g[tid] = ((tid >> 3) == (tid & 7u)) ? gamma_end : 0.0f;

        simdgroup_float8x8 acc_ws[4][2];
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) for (uint j = 0u; j < 2u; ++j) acc_ws[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        uint w_row_base = (ch_idx * 64u + tid) * 128u;
        uint sh_base = (ch_idx * 128u + dv0 + r16) * 128u;

        #pragma unroll
        for (uint k_blk = 0u; k_blk < 4u; ++k_blk) {
            uint k0 = k_blk * 32u;
            simdgroup_store(S_reg[k_blk * 4u + 0u], &smem.s1.Cf[sg * 8u][0],  32);
            simdgroup_store(S_reg[k_blk * 4u + 1u], &smem.s1.Cf[sg * 8u][8],  32);
            simdgroup_store(S_reg[k_blk * 4u + 2u], &smem.s1.Cf[sg * 8u][16], 32);
            simdgroup_store(S_reg[k_blk * 4u + 3u], &smem.s1.Cf[sg * 8u][24], 32);
            if (tid < L) {
                device const uint4* wp = (device const uint4*)(wy_W + w_row_base + k0);
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) *(threadgroup uint4*)(&smem.s1.As[tid][u * 8u]) = wp[u];
            } else {
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) *(threadgroup uint4*)(&smem.s1.As[tid][u * 8u]) = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            half4 h0 = half4(*(threadgroup float4*)(&smem.s1.Cf[r16][c16_8 + 0u]));
            half4 h1 = half4(*(threadgroup float4*)(&smem.s1.Cf[r16][c16_8 + 4u]));
            *(device half4*)(S_hist + sh_base + k0 + c16_8 + 0u) = h0;
            *(device half4*)(S_hist + sh_base + k0 + c16_8 + 4u) = h1;
            *(threadgroup half4*)(&smem.s1.Bs[r16][c16_8 + 0u]) = h0;
            *(threadgroup half4*)(&smem.s1.Bs[r16][c16_8 + 4u]) = h1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a[4], b0, b1;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i], &smem.s1.As[sg * 32u + i * 8u][ks], 36);
                simdgroup_load(b0, &smem.s1.Bs[0][ks], 36, ulong2(0, 0), true);
                simdgroup_load(b1, &smem.s1.Bs[8][ks], 36, ulong2(0, 0), true);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    simdgroup_multiply_accumulate(acc_ws[i][0], a[i], b0, acc_ws[i][0]);
                    simdgroup_multiply_accumulate(acc_ws[i][1], a[i], b1, acc_ws[i][1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint hm = 0u; hm < 2u; ++hm) {
            if (sg == hm) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) for (uint j = 0u; j < 2u; ++j) simdgroup_store(acc_ws[i][j], &smem.s2.Cf[i * 8u][j * 8u], 16);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint gr = hm * 32u + r32;
            if (gr < L) {
                uint uoff = (ch_idx * 64u + gr) * 128u + dv0 + c32_8;
                half4 u0 = half4(float4(*(device const half4*)(wy_U + uoff + 0u)) - *(threadgroup float4*)(&smem.s2.Cf[r32][c32_8 + 0u]));
                half4 u1 = half4(float4(*(device const half4*)(wy_U + uoff + 4u)) - *(threadgroup float4*)(&smem.s2.Cf[r32][c32_8 + 4u]));
                *(threadgroup half4*)(&smem.s2.Utr[gr][c32_8 + 0u]) = u0; *(threadgroup half4*)(&smem.s2.Utr[gr][c32_8 + 4u]) = u1;
                *(device half4*)(wy_U + uoff + 0u) = u0; *(device half4*)(wy_U + uoff + 4u) = u1;
            } else { *(threadgroup uint4*)(&smem.s2.Utr[gr][c32_8]) = uint4(0u); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_float8x8 g_mat; simdgroup_load(g_mat, &diag_g[0], 8);
        #pragma unroll
        for (uint s = 0u; s < 16u; ++s) simdgroup_multiply(S_reg[s], S_reg[s], g_mat);
        half k_dec = (tid < L) ? half(exp(G_end - Gs[tid])) : 0.0h;
        uint k_row_base = (t0 + tid) * 8192u + 2048u + hk * 128u;
        #pragma unroll
        for (uint k_blk = 0u; k_blk < 4u; ++k_blk) {
            uint k0 = k_blk * 32u;
            if (tid < L) {
                device const half4* kp = (device const half4*)(conv_h + k_row_base + k0);
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) *(threadgroup half4*)(&smem.s3.Khat[tid][u * 4u]) = kp[u] * k_dec;
            } else {
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) *(threadgroup uint4*)(&smem.s3.Khat[tid][u * 8u]) = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 ut, km0, km1, km2, km3;
                simdgroup_load(ut, &smem.s3.Utr[ks][sg * 8u], 20, ulong2(0, 0), true);
                simdgroup_load(km0, &smem.s3.Khat[ks][0],  36); simdgroup_load(km1, &smem.s3.Khat[ks][8],  36);
                simdgroup_load(km2, &smem.s3.Khat[ks][16], 36); simdgroup_load(km3, &smem.s3.Khat[ks][24], 36);
                simdgroup_multiply_accumulate(S_reg[k_blk * 4u + 0u], ut, km0, S_reg[k_blk * 4u + 0u]);
                simdgroup_multiply_accumulate(S_reg[k_blk * 4u + 1u], ut, km1, S_reg[k_blk * 4u + 1u]);
                simdgroup_multiply_accumulate(S_reg[k_blk * 4u + 2u], ut, km2, S_reg[k_blk * 4u + 2u]);
                simdgroup_multiply_accumulate(S_reg[k_blk * 4u + 3u], ut, km3, S_reg[k_blk * 4u + 3u]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #pragma unroll
    for (uint k_blk = 0u; k_blk < 4u; ++k_blk) {
        uint k0 = k_blk * 32u;
        simdgroup_store(S_reg[k_blk * 4u + 0u], &smem.s1.Cf[sg * 8u][0],  32);
        simdgroup_store(S_reg[k_blk * 4u + 1u], &smem.s1.Cf[sg * 8u][8],  32);
        simdgroup_store(S_reg[k_blk * 4u + 2u], &smem.s1.Cf[sg * 8u][16], 32);
        simdgroup_store(S_reg[k_blk * 4u + 3u], &smem.s1.Cf[sg * 8u][24], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device float4* dp = (device float4*)(state_out + (hv * 128u + dv0 + r16) * 128u + k0 + c16_8);
        dp[0] = *(threadgroup float4*)(&smem.s1.Cf[r16][c16_8 + 0u]);
        dp[1] = *(threadgroup float4*)(&smem.s1.Cf[r16][c16_8 + 4u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Stage 3: 100% parallel chunk output (Grid: ((T+63)/64, 32, 1), TG: (128, 1, 1), SMEM = 14.1 KB -> 2 TGs/core!)
// Writes half y_out_h into dead wy_W_buf (halving DRAM traffic into RMSNorm+Gate!)
kernel void deltanet_wy_output_c64(
    device const half* conv_h [[buffer(0)]],
    device const half* wy_U [[buffer(1)]],
    device const float* wy_G [[buffer(2)]],
    device const half* S_hist [[buffer(3)]],
    device half* y_out_h [[buffer(4)]],
    constant uint& T [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    uint chunk = tg.x;
    uint hv = tg.y;
    uint hk = hv >> 1;
    uint t0 = chunk * 64u;
    uint L = min(64u, T - t0);
    uint ch_idx = chunk * 32u + hv;

    threadgroup float Gs[64];
    threadgroup half  Mh[64][68];
    threadgroup union {
        struct { half A[64][20]; half B[64][20]; } ab;
        half Uh[32][68];
        float Cf[32][32];
    } smem;

    if (tid < 64u) Gs[tid] = wy_G[ch_idx * 64u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_m = sg >> 1, sg_n = sg & 1u;
    uint r64 = tid >> 1, c16 = (tid & 1u) << 3;
    uint r32 = tid >> 2, c32 = (tid & 3u) << 3;
    uint c_64 = (tid & 3u) << 4;
    uint gt_r = t0 + r64;
    half exp_Gr = (r64 < L) ? half(exp(Gs[r64])) : 0.0h;

    {
        simdgroup_float8x8 acc[4][4];
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < 128u; k0 += 16u) {
            if (r64 < L) {
                uint cbase = gt_r * 8192u;
                *(threadgroup uint4*)(&smem.ab.A[r64][c16]) = *(device const uint4*)(conv_h + cbase + hk * 128u + k0 + c16);
                *(threadgroup uint4*)(&smem.ab.B[r64][c16]) = *(device const uint4*)(conv_h + cbase + 2048u + hk * 128u + k0 + c16);
            } else {
                *(threadgroup uint4*)(&smem.ab.A[r64][c16]) = uint4(0u);
                *(threadgroup uint4*)(&smem.ab.B[r64][c16]) = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg != 1u) {
                #pragma unroll
                for (uint ks = 0u; ks < 16u; ks += 8u) {
                    simdgroup_half8x8 a[4], b[4];
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i], &smem.ab.A[sg_m * 32u + i * 8u][ks], 20);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &smem.ab.B[sg_n * 32u + j * 8u][ks], 20, ulong2(0, 0), true);
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i)
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint idx = tid; idx < 1024u; idx += 128u) Mh[idx >> 5][32u + (idx & 31u)] = 0.0h;
        for (uint q = 0u; q < 4u; ++q) {
            if (q == 1u) continue;
            uint qm = q >> 1, qn = q & 1u;
            if (sg == q) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i)
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_store(acc[i][j], &smem.Cf[i * 8u][j * 8u], 32);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 1024u; idx += 128u) {
                uint r = idx >> 5, c = idx & 31u;
                uint gi = qm * 32u + r, gj = qn * 32u + c;
                float mv = (gi >= gj && gi < L) ? (smem.Cf[r][c] * exp(Gs[gi] - Gs[gj])) : 0.0f;
                Mh[gi][gj] = half(mv);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint dv0 = 0u; dv0 < 128u; dv0 += 64u) {
        simdgroup_float8x8 acc[4][4];
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint sh_base = (ch_idx * 128u + dv0 + r64) * 128u;
        for (uint k0 = 0u; k0 < 128u; k0 += 16u) {
            if (r64 < L) {
                device const half4* qp = (device const half4*)(conv_h + gt_r * 8192u + hk * 128u + k0 + c16);
                *(threadgroup half4*)(&smem.ab.A[r64][c16 + 0u]) = qp[0] * exp_Gr;
                *(threadgroup half4*)(&smem.ab.A[r64][c16 + 4u]) = qp[1] * exp_Gr;
            } else {
                *(threadgroup uint4*)(&smem.ab.A[r64][c16]) = uint4(0u);
            }
            *(threadgroup uint4*)(&smem.ab.B[r64][c16]) = *(device const uint4*)(S_hist + sh_base + k0 + c16);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 16u; ks += 8u) {
                simdgroup_half8x8 a[4], b[4];
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i], &smem.ab.A[sg_m * 32u + i * 8u][ks], 20);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &smem.ab.B[sg_n * 32u + j * 8u][ks], 20, ulong2(0, 0), true);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i)
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint kh = 0u; kh < 64u; kh += 32u) {
            uint gr = kh + r32;
            if (gr < L) {
                device const uint4* up = (device const uint4*)(wy_U + (ch_idx * 64u + gr) * 128u + dv0 + c_64);
                *(threadgroup uint4*)(&smem.Uh[r32][c_64 + 0u]) = up[0];
                *(threadgroup uint4*)(&smem.Uh[r32][c_64 + 8u]) = up[1];
            } else {
                *(threadgroup uint4*)(&smem.Uh[r32][c_64 + 0u]) = uint4(0u);
                *(threadgroup uint4*)(&smem.Uh[r32][c_64 + 8u]) = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (kh == 0u || sg_m == 1u) {
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 m[4], u[4];
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) simdgroup_load(m[i], &Mh[sg_m * 32u + i * 8u][kh + ks], 68);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) simdgroup_load(u[j], &smem.Uh[ks][sg_n * 32u + j * 8u], 68);
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i)
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], m[i], u[j], acc[i][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint q = 0u; q < 4u; ++q) {
            uint qm = q >> 1, qn = q & 1u;
            if (sg == q) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i)
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_store(acc[i][j], &smem.Cf[i * 8u][j * 8u], 32);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint gr = qm * 32u + r32;
            if (gr < L) {
                uint ybase = (t0 + gr) * 4096u + hv * 128u + dv0 + qn * 32u + c32;
                *(device half4*)(y_out_h + ybase + 0u) = half4(*(threadgroup float4*)(&smem.Cf[r32][c32 + 0u]));
                *(device half4*)(y_out_h + ybase + 4u) = half4(*(threadgroup float4*)(&smem.Cf[r32][c32 + 4u]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void deltanet_rms_norm_gated_sigmoid_h2h(
    device const half* y_in_h [[buffer(0)]],
    device const float* qkvzab [[buffer(1)]],
    device const bfloat* w [[buffer(2)]],
    device half* y_out_h [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    uint hv = tg_pos.x;
    uint t = tg_pos.y;
    device const half4* yp = (device const half4*)(y_in_h + t * 4096u + hv * 128u);
    device const float4* zp = (device const float4*)(qkvzab + t * 12352u + 8192u + hv * 128u);
    float4 v = float4(yp[lane]);
    float4 z = zp[lane];
    float sq = simd_sum(dot(v, v));
    float inv_rms = rsqrt(sq * (1.0f / 128.0f) + eps);
    uint idx = lane * 4u;
    float4 ww = float4(float(w[idx]), float(w[idx + 1]), float(w[idx + 2]), float(w[idx + 3]));
    float4 g = float4(sigmoid_f(z.x), sigmoid_f(z.y), sigmoid_f(z.z), sigmoid_f(z.w));
    device half4* dp = (device half4*)(y_out_h + t * 4096u + hv * 128u);
    dp[lane] = half4(v * inv_rms * ww * g);
}

kernel void deltanet_rms_norm_gated_sigmoid_h2f(
    device const half* y_in_h [[buffer(0)]],
    device const float* qkvzab [[buffer(1)]],
    device const bfloat* w [[buffer(2)]],
    device float* y_out [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    uint hv = tg_pos.x;
    uint t = tg_pos.y;
    device const half4* yp = (device const half4*)(y_in_h + t * 4096u + hv * 128u);
    device const float4* zp = (device const float4*)(qkvzab + t * 12352u + 8192u + hv * 128u);
    float4 v = float4(yp[lane]);
    float4 z = zp[lane];
    float sq = simd_sum(dot(v, v));
    float inv_rms = rsqrt(sq * (1.0f / 128.0f) + eps);
    uint idx = lane * 4u;
    float4 ww = float4(float(w[idx]), float(w[idx + 1]), float(w[idx + 2]), float(w[idx + 3]));
    float4 g = float4(sigmoid_f(z.x), sigmoid_f(z.y), sigmoid_f(z.z), sigmoid_f(z.w));
    device float4* dp = (device float4*)(y_out + t * 4096u + hv * 128u);
    dp[lane] = v * inv_rms * ww * g;
}

// ============================================================================
// 6. QSA Full Attention Kernels
// ============================================================================
inline uint qsa_kv_bf(device const uint* pt, uint kvh, uint pos, uint d) {
    uint pg = pt[pos >> 8];
    return ((pg * 2u + kvh) * 256u + (pos & 255u)) * 256u + d;
}
inline uint qsa_kv_u4(device const uint* pt, uint kvh, uint pos, uint u4) {
    uint pg = pt[pos >> 8];
    return ((pg * 2u + kvh) * 256u + (pos & 255u)) * 32u + u4;
}
inline uint qsa_ik_bf(device const uint* pt, uint pos, uint d) {
    uint pg = pt[pos >> 8];
    return (pg * 256u + (pos & 255u)) * 128u + d;
}
inline uint qsa_blk_bf(device const uint* pt, uint b, uint d) {
    uint pg = pt[b >> 6];
    return (pg * 64u + (b & 63u)) * 128u + d;
}
inline uint qsa_blk_u4(device const uint* pt, uint b, uint u4) {
    uint pg = pt[b >> 6];
    return (pg * 64u + (b & 63u)) * 16u + u4;
}
kernel void qsa_prep_qkv_rope(
    device const float* qkvi [[buffer(0)]],
    device const bfloat* q_norm_w [[buffer(1)]],
    device const bfloat* k_norm_w [[buffer(2)]],
    device const bfloat* iq_norm_w [[buffer(3)]],
    device float* Q_out [[buffer(4)]],
    device bfloat* K_cache [[buffer(5)]],
    device bfloat* V_cache [[buffer(6)]],
    device float* IQ_out [[buffer(7)]],
    device bfloat* IK_cache [[buffer(8)]],
    constant uint& past_len [[buffer(9)]],
    device const uint* page_table [[buffer(10)]],
    constant float& eps [[buffer(11)]],
    device const int4* pos3_cache [[buffer(12)]],
    constant uint& T [[buffer(13)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    uint kind = tg_pos.x;
    uint t = tg_pos.y;
    uint pos = past_len + t;
    int4 p3 = pos3_cache[pos];
    uint base = t * 9856u;

    if (kind < 18u) {
        threadgroup float buf[256];
        bool is_q = (kind < 16u);
        uint h = is_q ? kind : (kind - 16u);
        device const float* src = is_q ? (qkvi + base + h * 512u) : (qkvi + base + 8192u + h * 256u);
        device const bfloat* nw = is_q ? q_norm_w : k_norm_w;

        float sq = 0.0f;
        for (uint i = tid; i < 256u; i += 64u) { float v = src[i]; buf[i] = v; sq += v * v; }
        sq = simd_sum(sq);
        threadgroup float sg_s[2];
        if ((tid & 31u) == 0) sg_s[tid >> 5] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = rsqrt((sg_s[0] + sg_s[1]) * (1.0f / 256.0f) + eps);
        for (uint i = tid; i < 256u; i += 64u) buf[i] = buf[i] * inv_rms * (1.0f + float(nw[i]));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 32u) {
            uint axis = tid % 3u;
            int p_axis = (axis == 0u) ? p3.x : ((axis == 1u) ? p3.y : p3.z);
            float freq = pow(10000000.0f, -float(2u * tid) / 64.0f);
            float ang = float(p_axis) * freq;
            float c = cos(ang), s = sin(ang);
            float x0 = buf[tid], x1 = buf[tid + 32u];
            buf[tid] = x0 * c - x1 * s;
            buf[tid + 32u] = x1 * c + x0 * s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (is_q) {
            device float* dst = Q_out + (t * 16u + h) * 256u;
            for (uint i = tid; i < 256u; i += 64u) dst[i] = buf[i];
        } else {
            uint base_kv = qsa_kv_bf(page_table, h, pos, 0u);
            device bfloat* kdst = K_cache + base_kv;
            device bfloat* vdst = V_cache + base_kv;
            device const float* vsrc = qkvi + base + 8704u + h * 256u;
            for (uint i = tid; i < 256u; i += 64u) { kdst[i] = bfloat(buf[i]); vdst[i] = bfloat(vsrc[i]); }
        }
    } else if (kind < 22u) {
        threadgroup float buf[128];
        uint h = kind - 18u;
        device const float* src = qkvi + base + 9216u + h * 128u;
        float sq = 0.0f;
        for (uint i = tid; i < 128u; i += 64u) { float v = src[i]; buf[i] = v; sq += v * v; }
        sq = simd_sum(sq);
        threadgroup float sg_s[2];
        if ((tid & 31u) == 0) sg_s[tid >> 5] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = rsqrt((sg_s[0] + sg_s[1]) * (1.0f / 128.0f) + eps);
        for (uint i = tid; i < 128u; i += 64u) buf[i] = buf[i] * inv_rms * (1.0f + float(iq_norm_w[i]));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 32u) {
            uint axis = tid % 3u;
            int p_axis = (axis == 0u) ? p3.x : ((axis == 1u) ? p3.y : p3.z);
            float freq = pow(10000000.0f, -float(2u * tid) / 64.0f);
            float ang = float(p_axis) * freq;
            float c = cos(ang), s = sin(ang);
            float x0 = buf[tid], x1 = buf[tid + 32u];
            buf[tid] = x0 * c - x1 * s;
            buf[tid + 32u] = x1 * c + x0 * s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Matrix scoring already rounds these values to bfloat. Convert
        // once per query instead of once per key tile. Single-token
        // scoring uses the original float vector.
        uint start = (t * 4u + h) * 128u;
        for (uint i = tid; i < 128u; i += 64u) {
            if (T == 1u) IQ_out[start+i] = buf[i];
            else ((device bfloat*)IQ_out)[start+i] = bfloat(buf[i]);
        }
    } else {
        device const float* src = qkvi + base + 9728u;
        device bfloat* dst = IK_cache + qsa_ik_bf(page_table, pos, 0u);
        for (uint i = tid; i < 128u; i += 64u) dst[i] = bfloat(src[i]);

    }
}

kernel void qsa_build_index_blocks(
    device const bfloat* IK_cache [[buffer(0)]],
    device const bfloat* ik_norm_w [[buffer(1)]],
    device bfloat* block_keys [[buffer(2)]],
    constant uint& first_block [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    device const uint* page_table [[buffer(5)]],
    device const int4* pos3_cache [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    uint b = first_block + tg_id;
    uint pos0 = b * 4u;
    uint ik_base = qsa_ik_bf(page_table, pos0, 0u);
    int4 p3 = pos3_cache[pos0]; // logical positions, independent of KV pages
    threadgroup float buf[128];
    float sq = 0.0f;
    for (uint i = tid; i < 128u; i += 64u) {
        float m = 0.25f * (float(IK_cache[ik_base + 0u * 128u + i]) +
                           float(IK_cache[ik_base + 1u * 128u + i]) +
                           float(IK_cache[ik_base + 2u * 128u + i]) +
                           float(IK_cache[ik_base + 3u * 128u + i]));
        m = float(bfloat(m));
        buf[i] = m;
        sq += m * m;
    }
    sq = simd_sum(sq);
    threadgroup float sg_s[2];
    if ((tid & 31u) == 0) sg_s[tid >> 5] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt((sg_s[0] + sg_s[1]) * (1.0f / 128.0f) + eps);
    for (uint i = tid; i < 128u; i += 64u) buf[i] = buf[i] * inv_rms * (1.0f + float(ik_norm_w[i]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        uint axis = tid % 3u;
        int p_axis = (axis == 0u) ? p3.x : ((axis == 1u) ? p3.y : p3.z);
        float freq = pow(10000000.0f, -float(2u * tid) / 64.0f);
        float ang = float(p_axis) * freq;
        float c = cos(ang), s = sin(ang);
        float x0 = buf[tid], x1 = buf[tid + 32u];
        buf[tid] = x0 * c - x1 * s;
        buf[tid + 32u] = x1 * c + x0 * s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device bfloat* dst = block_keys + qsa_blk_bf(page_table, b, 0u);
    for (uint i = tid; i < 128u; i += 64u) dst[i] = bfloat(buf[i]);
}

// Keep exactly the bits consumed by radix selection. Dropping the unused
// mantissa bits at the producer halves both scratch space and scan traffic.
inline ushort qsa_rank_key(float raw) {
    return raw > 0.f ? ushort(as_type<uint>(raw) >> 15u) : ushort(0);
}
kernel void qsa_indexer_score(
    device const float* IQ [[buffer(0)]],
    device const bfloat* block_keys [[buffer(1)]],
    device ushort* scores [[buffer(2)]],
    constant uint& past_len [[buffer(3)]],
    constant uint& num_blocks [[buffer(4)]],
    device const uint* page_table [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    uint b = tg_pos.x * 4u + sg_id;
    uint t = tg_pos.y;
    if (b >= num_blocks) return;
    uint query_end = past_len + t + 1u;
    uint complete_blocks = query_end >> 2;
    if (b >= complete_blocks) { if (lane == 0) scores[t * num_blocks + b] = 0; return; }
    uint idx = lane * 4u;
    device const bfloat* kp = block_keys + qsa_blk_bf(page_table, b, idx);
    float4 kv = float4(float(kp[0]), float(kp[1]), float(kp[2]), float(kp[3]));
    float total = 0.0f;
    for (uint h = 0; h < 4u; ++h) {
        float4 qv = *(device const float4*)(IQ + (t * 4u + h) * 128u + idx);
        total += max(simd_sum(dot(qv, kv)), 0.0f);
    }
    if (lane == 0) scores[t * num_blocks + b] = qsa_rank_key(total * (1.0f / sqrt(128.0f)));
}

// Long-context QSA: radix selection of the top 512 nonnegative 16-bit score keys.
// Four linear reads instead of 16+2 score scans.
kernel void qsa_indexer_topk512(
    device const ushort* scores [[buffer(0)]],
    device int* selected [[buffer(1)]],
    constant uint& past_len [[buffer(2)]],
    constant uint& num_blocks [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t [[threadgroup_position_in_grid]]
) {
    uint n = (past_len + t + 1u) >> 2;
    device const ushort* sc = scores + t * num_blocks;
    device int* out = selected + t * 512u;
    if (n <= 512u) { out[tid] = tid < n ? int(tid) : -1; return; }
    threadgroup atomic_uint hist[256][4];
    threadgroup uint sums[8];
    threadgroup uint chosen, rank;
    threadgroup uint2 totals[16];
    uint key = 0, wanted = 512;
    for (int shift = 8; shift >= 0; shift -= 8) {
        for (uint j=0; j<2; ++j)
            atomic_store_explicit(&hist[tid%256][tid/256 + j*2],0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll 4
        for (uint b=tid; b<n; b+=512) {
            uint v = sc[b];
            if (shift != 0 || (v & 0xff00u) == key)
                atomic_fetch_add_explicit(&hist[(v >> shift) & 255u][tid%4],1u,memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint count=0, bucket=255u-(tid%256u), prev=0;
        if (tid<256) {
            for (uint i=0; i<4; ++i)
                count += atomic_load_explicit(&hist[bucket][i],memory_order_relaxed);
            prev = simd_prefix_exclusive_sum(count);
            if ((tid & 31u)==31u) sums[tid/32] = prev + count;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid<256) {
            for (uint i=0;i<tid/32;++i) prev += sums[i];
            if (prev < wanted && prev+count >= wanted) {
                chosen = key | (bucket << shift);
                rank = wanted-prev;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        key = chosen;
        wanted = rank;
    }
    // Prefix sums assign disjoint slots in a fixed lane order. Equal
    // scores cannot race for the last slots or change the reduction order.
    uint2 counts=0;
    #pragma unroll 4
    for (uint b=tid; b<n; b+=512u) {
        uint v = sc[b];
        counts += uint2(v > key, v == key);
    }
    uint2 indices = simd_prefix_exclusive_sum(counts);
    if ((tid & 31u)==31u) totals[tid/32] = indices + counts;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    indices.y += 512u-wanted;
    for (uint i=0;i<tid/32;++i) indices += totals[i];
    #pragma unroll 4
    for (uint b=tid;b<n;b+=512u) {
        uint v = sc[b];
        if (v > key) { if (indices.x < 512u) out[indices.x++] = int(b); }
        else if (v==key && indices.y<512u) out[indices.y++]=int(b);
    }
}

kernel void qsa_attention_gated(
    device const float* Q [[buffer(0)]],
    device const bfloat* K_cache [[buffer(1)]],
    device const bfloat* V_cache [[buffer(2)]],
    device const float* qkvi [[buffer(3)]],
    device const int* selected [[buffer(4)]],
    device half* attn_out [[buffer(5)]],
    constant uint& past_len [[buffer(6)]],
    device const uint* page_table [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    uint qh = tg_pos.x;
    uint t = tg_pos.y;
    uint kvh = qh >> 3;
    uint query_end = past_len + t + 1u;
    uint complete_blocks = query_end >> 2;
    bool use_sparse = (complete_blocks > 512u);

    constexpr float scale = 1.0f / 16.0f;
    uint d_off = lane * 8u;
    device const float* qp = Q + (t * 16u + qh) * 256u + d_off;
    float q0 = qp[0]*scale, q1 = qp[1]*scale, q2 = qp[2]*scale, q3 = qp[3]*scale;
    float q4 = qp[4]*scale, q5 = qp[5]*scale, q6 = qp[6]*scale, q7 = qp[7]*scale;

    float o0=0, o1=0, o2=0, o3=0, o4=0, o5=0, o6=0, o7=0;
    float max_s = -3.4028234e38f;
    float sum_e = 0.0f;

    if (!use_sparse) {
        for (uint pos = sg_id; pos < query_end; pos += 8u) {
            uint base_kv = qsa_kv_bf(page_table, kvh, pos, d_off);
            device const bfloat* kp = K_cache + base_kv;
            float sc = q0*float(kp[0]) + q1*float(kp[1]) + q2*float(kp[2]) + q3*float(kp[3]) +
                       q4*float(kp[4]) + q5*float(kp[5]) + q6*float(kp[6]) + q7*float(kp[7]);
            sc = simd_sum(sc);
            float nmax = max(max_s, sc);
            float fac = fast::exp(max_s - nmax);
            float es = fast::exp(sc - nmax);
            max_s = nmax;
            sum_e = sum_e * fac + es;
            device const bfloat* vp = V_cache + base_kv;
            o0 = o0 * fac + es * float(vp[0]); o1 = o1 * fac + es * float(vp[1]);
            o2 = o2 * fac + es * float(vp[2]); o3 = o3 * fac + es * float(vp[3]);
            o4 = o4 * fac + es * float(vp[4]); o5 = o5 * fac + es * float(vp[5]);
            o6 = o6 * fac + es * float(vp[6]); o7 = o7 * fac + es * float(vp[7]);
        }
    } else {
        device const int* sel = selected + t * 512u;
        for (uint idx = sg_id; idx < 2048u; idx += 8u) {
            int blk = sel[idx >> 2];
            if (blk < 0) continue;
            uint pos = uint(blk) * 4u + (idx & 3u);
            if (pos >= query_end) continue;
            uint base_kv = qsa_kv_bf(page_table, kvh, pos, d_off);
            device const bfloat* kp = K_cache + base_kv;
            float sc = q0*float(kp[0]) + q1*float(kp[1]) + q2*float(kp[2]) + q3*float(kp[3]) +
                       q4*float(kp[4]) + q5*float(kp[5]) + q6*float(kp[6]) + q7*float(kp[7]);
            sc = simd_sum(sc);
            float nmax = max(max_s, sc);
            float fac = fast::exp(max_s - nmax);
            float es = fast::exp(sc - nmax);
            max_s = nmax;
            sum_e = sum_e * fac + es;
            device const bfloat* vp = V_cache + base_kv;
            o0 = o0 * fac + es * float(vp[0]); o1 = o1 * fac + es * float(vp[1]);
            o2 = o2 * fac + es * float(vp[2]); o3 = o3 * fac + es * float(vp[3]);
            o4 = o4 * fac + es * float(vp[4]); o5 = o5 * fac + es * float(vp[5]);
            o6 = o6 * fac + es * float(vp[6]); o7 = o7 * fac + es * float(vp[7]);
        }
        uint tail_start = complete_blocks * 4u;
        uint tail_pos = tail_start + sg_id;
        if (tail_pos < query_end) {
            uint base_kv = qsa_kv_bf(page_table, kvh, tail_pos, d_off);
            device const bfloat* kp = K_cache + base_kv;
            float sc = q0*float(kp[0]) + q1*float(kp[1]) + q2*float(kp[2]) + q3*float(kp[3]) +
                       q4*float(kp[4]) + q5*float(kp[5]) + q6*float(kp[6]) + q7*float(kp[7]);
            sc = simd_sum(sc);
            float nmax = max(max_s, sc);
            float fac = fast::exp(max_s - nmax);
            float es = fast::exp(sc - nmax);
            max_s = nmax;
            sum_e = sum_e * fac + es;
            device const bfloat* vp = V_cache + base_kv;
            o0 = o0 * fac + es * float(vp[0]); o1 = o1 * fac + es * float(vp[1]);
            o2 = o2 * fac + es * float(vp[2]); o3 = o3 * fac + es * float(vp[3]);
            o4 = o4 * fac + es * float(vp[4]); o5 = o5 * fac + es * float(vp[5]);
            o6 = o6 * fac + es * float(vp[6]); o7 = o7 * fac + es * float(vp[7]);
        }
    }

    threadgroup float tg_max[8];
    threadgroup float tg_sum[8];
    threadgroup float tg_out[8][256];
    if (lane == 0) { tg_max[sg_id] = max_s; tg_sum[sg_id] = sum_e; }
    tg_out[sg_id][d_off + 0] = o0; tg_out[sg_id][d_off + 1] = o1;
    tg_out[sg_id][d_off + 2] = o2; tg_out[sg_id][d_off + 3] = o3;
    tg_out[sg_id][d_off + 4] = o4; tg_out[sg_id][d_off + 5] = o5;
    tg_out[sg_id][d_off + 6] = o6; tg_out[sg_id][d_off + 7] = o7;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d = sg_id * 32u + lane;
    float gmax = tg_max[0];
    for (uint s = 1; s < 8u; ++s) gmax = max(gmax, tg_max[s]);
    float gsum = 0.0f, gval = 0.0f;
    for (uint s = 0; s < 8u; ++s) {
        float f = fast::exp(tg_max[s] - gmax);
        gsum += tg_sum[s] * f;
        gval += tg_out[s][d] * f;
    }
    float res = (gsum > 0.0f) ? (gval / gsum) : 0.0f;
    float gate_val = qkvi[t * 9856u + qh * 512u + 256u + d];
    attn_out[t * 4096u + qh * 256u + d] = res * sigmoid_f(gate_val);
}

// ============================================================================
// 7. ZERO-ATOMIC Split-K=4 BF16 Router + Shared Gate -> writes router_part[T, 4, 256]!
//    Grid: (65, 4, T), TG: (64, 1, 1)
// ============================================================================
kernel void moe_router_split4_and_shgate(
    device const uint4* W_gate [[buffer(0)]],      // [256, 256] uint4 (BF16)
    device const uint4* W_sh_gate [[buffer(1)]],   // [1, 128] uint4 (Q8_g64)
    device const bfloat* S_sh_gate [[buffer(2)]],  // [1, 32]
    device const bfloat* B_sh_gate [[buffer(3)]],  // [1, 32]
    device const float* x [[buffer(4)]],           // [T, 2048]
    device float* router_part [[buffer(5)]],       // [T, 4, 256] (ZERO atomics!)
    device float* sh_scale [[buffer(6)]],          // [T]
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]      // x: 0..64, y: 0..3, z: t
) {
    uint t = tg.z;
    device const float* xt = x + t * 2048u;

    if (tg.x == 64u) {
        if (tg.y == 0u && sg == 0u) {
            uint g_in = lane >> 2, u4 = lane & 3u;
            float sacc = 0.0f;
            for (uint s = 0; s < 4u; ++s) {
                uint g = s * 8u + g_in;
                uint ko = (g << 6) + (u4 << 4);
                float4 x0 = *(device const float4*)(xt + ko), x1 = *(device const float4*)(xt + ko + 4);
                float4 x2 = *(device const float4*)(xt + ko + 8), x3 = *(device const float4*)(xt + ko + 12);
                float xs = (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+(x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);
                uint4 w = W_sh_gate[(g << 2) + u4];
                float d = dot(float4(as_type<uchar4>(w.x)), x0) + dot(float4(as_type<uchar4>(w.y)), x1) +
                          dot(float4(as_type<uchar4>(w.z)), x2) + dot(float4(as_type<uchar4>(w.w)), x3);
                sacc += d * float(S_sh_gate[g]) + xs * float(B_sh_gate[g]);
            }
            sacc = simd_sum(sacc);
            if (lane == 0) sh_scale[t] = sigmoid_f(sacc);
        }
        return;
    }

    uint row0 = (tg.x * 2u + sg) * 2u;
    uint u4_base = tg.y * 64u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint s = 0; s < 2u; ++s) {
        uint u4 = u4_base + s * 32u + lane;
        uint ko = u4 * 8u;
        float4 x0 = *(device const float4*)(xt + ko);
        float4 x1 = *(device const float4*)(xt + ko + 4);
        uint4 w0 = W_gate[row0 * 256u + u4];
        uint4 w1 = W_gate[(row0 + 1u) * 256u + u4];
        a0 += dot(float4(as_type<bfloat4>(w0.xy)), x0) + dot(float4(as_type<bfloat4>(w0.zw)), x1);
        a1 += dot(float4(as_type<bfloat4>(w1.xy)), x0) + dot(float4(as_type<bfloat4>(w1.zw)), x1);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0) {
        uint dst = (t * 4u + tg.y) * 256u + row0;
        router_part[dst] = a0;
        router_part[dst + 1u] = a1;
    }
}

kernel void moe_softmax_topk8_fast(
    device const float* router_part [[buffer(0)]], // [T, 4, 256]
    device int* topk_idx [[buffer(1)]],
    device float* topk_w [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint t [[threadgroup_position_in_grid]]
) {
    device const float* rp = router_part + t * 1024u;
    float v[8];
    float lmax = -3.4028234e38f;
    for (uint i = 0; i < 8u; ++i) {
        uint j = lane * 8u + i;
        v[i] = rp[j] + rp[256u + j] + rp[512u + j] + rp[768u + j];
        lmax = max(lmax, v[i]);
    }
    float gmax = simd_max(lmax);
    float lsum = 0.0f;
    for (uint i = 0; i < 8u; ++i) { v[i] = exp(v[i] - gmax); lsum += v[i]; }
    float inv_sum = 1.0f / simd_sum(lsum);
    for (uint i = 0; i < 8u; ++i) v[i] *= inv_sum;

    int best_i[8];
    float best_v[8];
    float wsum = 0.0f;
    for (uint k = 0; k < 8u; ++k) {
        float lm = -1.0f; uint li = 0u;
        for (uint i = 0; i < 8u; ++i) { if (v[i] > lm) { lm = v[i]; li = i; } }
        float gm = simd_max(lm);
        uint cand = (lm == gm) ? (lane * 8u + li) : 999u;
        uint win = simd_min(cand);
        if (lane == (win >> 3)) v[win & 7u] = -1.0f;
        best_i[k] = int(win); best_v[k] = gm; wsum += gm;
    }
    if (lane < 8u) {
        topk_idx[t * 8u + lane] = best_i[lane];
        topk_w[t * 8u + lane]   = best_v[lane] / wsum;
    }
}

kernel void moe_router_split8_and_shgate(
    device const uint4* W_gate [[buffer(0)]],      // [256, 256] uint4 (BF16)
    device const uint4* W_sh_gate [[buffer(1)]],   // [1, 128] uint4 (Q8_g64)
    device const bfloat* S_sh_gate [[buffer(2)]],  // [1, 32]
    device const bfloat* B_sh_gate [[buffer(3)]],  // [1, 32]
    device const float* x [[buffer(4)]],           // [T, 2048]
    device float* router_part [[buffer(5)]],       // [T, 8, 256]
    device float* sh_scale [[buffer(6)]],          // [T]
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]      // x: 0..64, y: 0..7, z: t
) {
    uint t = tg.z;
    device const float* xt = x + t * 2048u;

    if (tg.x == 64u) {
        if (tg.y == 0u && sg == 0u) {
            uint g_in = lane >> 2, u4 = lane & 3u;
            float sacc = 0.0f;
            for (uint s = 0; s < 4u; ++s) {
                uint g = s * 8u + g_in;
                uint ko = (g << 6) + (u4 << 4);
                float4 x0 = *(device const float4*)(xt + ko), x1 = *(device const float4*)(xt + ko + 4);
                float4 x2 = *(device const float4*)(xt + ko + 8), x3 = *(device const float4*)(xt + ko + 12);
                float xs = (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+(x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);
                uint4 w = W_sh_gate[(g << 2) + u4];
                float d = dot(float4(as_type<uchar4>(w.x)), x0) + dot(float4(as_type<uchar4>(w.y)), x1) +
                          dot(float4(as_type<uchar4>(w.z)), x2) + dot(float4(as_type<uchar4>(w.w)), x3);
                sacc += d * float(S_sh_gate[g]) + xs * float(B_sh_gate[g]);
            }
            sacc = simd_sum(sacc);
            if (lane == 0) sh_scale[t] = sigmoid_f(sacc);
        }
        return;
    }

    uint row0 = (tg.x * 2u + sg) * 2u;
    uint u4 = tg.y * 32u + lane;
    uint ko = u4 * 8u;
    float4 x0 = *(device const float4*)(xt + ko);
    float4 x1 = *(device const float4*)(xt + ko + 4);
    uint4 w0 = W_gate[row0 * 256u + u4];
    uint4 w1 = W_gate[(row0 + 1u) * 256u + u4];
    float a0 = dot(float4(as_type<bfloat4>(w0.xy)), x0) + dot(float4(as_type<bfloat4>(w0.zw)), x1);
    float a1 = dot(float4(as_type<bfloat4>(w1.xy)), x0) + dot(float4(as_type<bfloat4>(w1.zw)), x1);
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0) {
        uint dst = (t * 8u + tg.y) * 256u + row0;
        router_part[dst] = a0;
        router_part[dst + 1u] = a1;
    }
}

kernel void moe_softmax_topk8_s8(
    device const float* router_part [[buffer(0)]], // [T, 8, 256]
    device int* topk_idx [[buffer(1)]],
    device float* topk_w [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint t [[threadgroup_position_in_grid]]
) {
    device const float* rp = router_part + t * 2048u;
    float v[8];
    float lmax = -3.4028234e38f;
    for (uint i = 0; i < 8u; ++i) {
        uint j = lane * 8u + i;
        v[i] = (rp[j] + rp[256u + j]) + (rp[512u + j] + rp[768u + j]) +
               (rp[1024u + j] + rp[1280u + j]) + (rp[1536u + j] + rp[1792u + j]);
        lmax = max(lmax, v[i]);
    }
    float gmax = simd_max(lmax);
    float lsum = 0.0f;
    for (uint i = 0; i < 8u; ++i) { v[i] = exp(v[i] - gmax); lsum += v[i]; }
    float inv_sum = 1.0f / simd_sum(lsum);
    for (uint i = 0; i < 8u; ++i) v[i] *= inv_sum;

    int best_i[8];
    float best_v[8];
    float wsum = 0.0f;
    for (uint k = 0; k < 8u; ++k) {
        float lm = -1.0f; uint li = 0u;
        for (uint i = 0; i < 8u; ++i) { if (v[i] > lm) { lm = v[i]; li = i; } }
        float gm = simd_max(lm);
        uint cand = (lm == gm) ? (lane * 8u + li) : 999u;
        uint win = simd_min(cand);
        if (lane == (win >> 3)) v[win & 7u] = -1.0f;
        best_i[k] = int(win); best_v[k] = gm; wsum += gm;
    }
    if (lane < 8u) {
        topk_idx[t * 8u + lane] = best_i[lane];
        topk_w[t * 8u + lane]   = best_v[lane] / wsum;
    }
}

// ============================================================================
// 7b. Standalone Shared Expert Gate+Up+SwiGLU (Q8_g128, 2 rows/sg -> 64 TGs)
//     Runs CONCURRENTLY with moe_router_split4_and_shgate (ZERO extra barrier!)
// ============================================================================
kernel void shared_gate_up_2r(
    device const uint4* W_sh_gate [[buffer(0)]],
    device const bfloat* S_sh_gate [[buffer(1)]],
    device const bfloat* B_sh_gate [[buffer(2)]],
    device const uint4* W_sh_up [[buffer(3)]],
    device const bfloat* S_sh_up [[buffer(4)]],
    device const bfloat* B_sh_up [[buffer(5)]],
    device const float* x [[buffer(6)]],
    device float* sh_mid [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]] // x: 0..63, y: t
) {
    uint row0 = (tg_pos.x * 4u + sg_id) * 2u;
    uint t = tg_pos.y;
    device const float* xt = x + t * 2048u;
    uint wb0 = row0 * 128u, sb0 = row0 * 16u;
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (uint s = 0; s < 4u; ++s) {
        uint u4 = s * 32u + lane;
        uint g128 = u4 >> 3;
        uint ko = u4 << 4;
        float4 x0 = *(device const float4*)(xt + ko), x1 = *(device const float4*)(xt + ko + 4);
        float4 x2 = *(device const float4*)(xt + ko + 8), x3 = *(device const float4*)(xt + ko + 12);
        float xs = (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+(x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);
        uint s0 = sb0 + g128, s1 = s0 + 16u;
        uint4 gw0 = W_sh_gate[wb0 + u4], uw0 = W_sh_up[wb0 + u4];
        ag0 += (dot(float4(as_type<uchar4>(gw0.x)), x0)+dot(float4(as_type<uchar4>(gw0.y)), x1)+dot(float4(as_type<uchar4>(gw0.z)), x2)+dot(float4(as_type<uchar4>(gw0.w)), x3))*float(S_sh_gate[s0]) + xs*float(B_sh_gate[s0]);
        au0 += (dot(float4(as_type<uchar4>(uw0.x)), x0)+dot(float4(as_type<uchar4>(uw0.y)), x1)+dot(float4(as_type<uchar4>(uw0.z)), x2)+dot(float4(as_type<uchar4>(uw0.w)), x3))*float(S_sh_up[s0])   + xs*float(B_sh_up[s0]);
        uint4 gw1 = W_sh_gate[wb0 + 128u + u4], uw1 = W_sh_up[wb0 + 128u + u4];
        ag1 += (dot(float4(as_type<uchar4>(gw1.x)), x0)+dot(float4(as_type<uchar4>(gw1.y)), x1)+dot(float4(as_type<uchar4>(gw1.z)), x2)+dot(float4(as_type<uchar4>(gw1.w)), x3))*float(S_sh_gate[s1]) + xs*float(B_sh_gate[s1]);
        au1 += (dot(float4(as_type<uchar4>(uw1.x)), x0)+dot(float4(as_type<uchar4>(uw1.y)), x1)+dot(float4(as_type<uchar4>(uw1.z)), x2)+dot(float4(as_type<uchar4>(uw1.w)), x3))*float(S_sh_up[s1])   + xs*float(B_sh_up[s1]);
    }
    ag0 = simd_sum(ag0); au0 = simd_sum(au0);
    ag1 = simd_sum(ag1); au1 = simd_sum(au1);
    if (lane == 0) {
        sh_mid[t * 512u + row0]      = silu_f(ag0) * au0;
        sh_mid[t * 512u + row0 + 1u] = silu_f(ag1) * au1;
    }
}

// ============================================================================
// 7c. Standalone Shared Expert Down + HC Inject (runs CONCURRENTLY with moe_topk8!!)
//     Completely hides the 1-SG moe_topk8 latency behind Shared Down DRAM read!
//     Grid: (256, T, 1), TG: (128, 1, 1)
// ============================================================================
kernel void shared_down_hc_inject(
    device const uint4* W_sh_down [[buffer(0)]],
    device const bfloat* S_sh_down [[buffer(1)]],
    device const bfloat* B_sh_down [[buffer(2)]],
    device const float* sh_mid [[buffer(3)]],
    device const float* sh_scale [[buffer(4)]],
    device const float4* inj_gate [[buffer(5)]],
    device float* H [[buffer(6)]], // Non-atomic! Runs BEFORE moe_down_epar!
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]] // x: 0..255 (8 rows/TG), y: t
) {
    uint row0 = (tg.x * 4u + sg) * 2u;
    uint t = tg.y;
    uint g8 = lane >> 3;
    uint ko = lane * 16u;
    device const float* xs_p = sh_mid + t * 512u + ko;
    float4 x0 = *(device const float4*)(xs_p), x1 = *(device const float4*)(xs_p+4);
    float4 x2 = *(device const float4*)(xs_p+8), x3 = *(device const float4*)(xs_p+12);
    float xs = (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+(x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);
    uint4 w0 = W_sh_down[row0 * 32u + lane];
    float d0 = (dot(float4(as_type<uchar4>(w0.x)), x0)+dot(float4(as_type<uchar4>(w0.y)), x1)+dot(float4(as_type<uchar4>(w0.z)), x2)+dot(float4(as_type<uchar4>(w0.w)), x3))*float(S_sh_down[row0*4u+g8]) + xs*float(B_sh_down[row0*4u+g8]);
    uint4 w1 = W_sh_down[(row0+1u) * 32u + lane];
    float d1 = (dot(float4(as_type<uchar4>(w1.x)), x0)+dot(float4(as_type<uchar4>(w1.y)), x1)+dot(float4(as_type<uchar4>(w1.z)), x2)+dot(float4(as_type<uchar4>(w1.w)), x3))*float(S_sh_down[(row0+1u)*4u+g8]) + xs*float(B_sh_down[(row0+1u)*4u+g8]);
    float sc = sh_scale[t];
    d0 = simd_sum(d0) * sc;
    d1 = simd_sum(d1) * sc;
    if (lane == 0) {
        float4 ig = inj_gate[t];
        uint hb = t * 8192u;
        uint r1 = row0 + 1u;
        H[hb + row0]        += d0 * ig.x; H[hb + 2048 + row0] += d0 * ig.y;
        H[hb + 4096 + row0] += d0 * ig.z; H[hb + 6144 + row0] += d0 * ig.w;
        H[hb + r1]          += d1 * ig.x; H[hb + 2048 + r1]   += d1 * ig.y;
        H[hb + 4096 + r1]   += d1 * ig.z; H[hb + 6144 + r1]   += d1 * ig.w;
    }
}

// ============================================================================
// 8. INTERLEAVED MoE Top-8 Gate+Up+SwiGLU (W_gate_up [256, 512, 2, 384] uint32!)
//    Gate and Up rows for the same expert are ADJACENT IN DRAM -> 1 contiguous stream per expert!
//    Grid: (64, 8, T), TG: (128, 1, 1) -> 512 TGs!
// ============================================================================
kernel void moe_interleaved_gate_up_2r(
    device const uint* W_gu [[buffer(0)]],   // [256, 512, 2, 384] uint32
    device const bfloat* S_gu [[buffer(1)]], // [256, 512, 2, 32]
    device const bfloat* B_gu [[buffer(2)]], // [256, 512, 2, 32]
    device const float* x [[buffer(3)]],
    device const int* topk_idx [[buffer(4)]],
    device float* moe_mid [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]] // x: 0..63, y: 0..7, z: t
) {
    uint row0 = (tg_pos.x * 4u + sg_id) * 2u;
    uint slot = tg_pos.y;
    uint t = tg_pos.z;
    device const float* xt = x + t * 2048u;

    uint g_in = lane >> 2, ch = lane & 3u;
    uint exp_id = uint(topk_idx[t * 8u + slot]);
    uint r0 = exp_id * 512u + row0;
    // Row r has gate at (r*2 + 0), up at (r*2 + 1)!
    uint wb_g0 = (r0 * 2u + 0u) * 384u;
    uint wb_u0 = (r0 * 2u + 1u) * 384u;
    uint wb_g1 = (r0 * 2u + 2u) * 384u;
    uint wb_u1 = (r0 * 2u + 3u) * 384u;
    uint sb_g0 = (r0 * 2u + 0u) * 32u;

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (uint s = 0; s < 4u; ++s) {
        uint g = s * 8u + g_in;
        uint ko = (g << 6) + (ch << 4);
        float4 x0 = *(device const float4*)(xt + ko), x1 = *(device const float4*)(xt + ko + 4);
        float4 x2 = *(device const float4*)(xt + ko + 8), x3 = *(device const float4*)(xt + ko + 12);
        float xs = (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+(x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);
        uint wo = g * 12u + ch * 3u;
        uint sg0 = sb_g0 + g;
        ag0 += dot16_q6(W_gu[wb_g0+wo], W_gu[wb_g0+wo+1u], W_gu[wb_g0+wo+2u], x0, x1, x2, x3) * float(S_gu[sg0])       + xs * float(B_gu[sg0]);
        au0 += dot16_q6(W_gu[wb_u0+wo], W_gu[wb_u0+wo+1u], W_gu[wb_u0+wo+2u], x0, x1, x2, x3) * float(S_gu[sg0 + 32u]) + xs * float(B_gu[sg0 + 32u]);
        ag1 += dot16_q6(W_gu[wb_g1+wo], W_gu[wb_g1+wo+1u], W_gu[wb_g1+wo+2u], x0, x1, x2, x3) * float(S_gu[sg0 + 64u]) + xs * float(B_gu[sg0 + 64u]);
        au1 += dot16_q6(W_gu[wb_u1+wo], W_gu[wb_u1+wo+1u], W_gu[wb_u1+wo+2u], x0, x1, x2, x3) * float(S_gu[sg0 + 96u]) + xs * float(B_gu[sg0 + 96u]);
    }
    ag0 = simd_sum(ag0); au0 = simd_sum(au0);
    ag1 = simd_sum(ag1); au1 = simd_sum(au1);
    if (lane == 0) {
        uint ob = (t * 8u + slot) * 512u + row0;
        moe_mid[ob]      = silu_f(ag0) * au0;
        moe_mid[ob + 1u] = silu_f(ag1) * au1;
    }
}

// ============================================================================
// 8c. Expert-Parallel MoE Down ONLY (8 slots, since Shared Down ALREADY finished during topk!)
//     Grid: (256, 8, T), TG: (128, 1, 1)
// ============================================================================
kernel void moe_down_epar8_hc_inject(
    device const uint* W_down [[buffer(0)]],
    device const bfloat* S_down [[buffer(1)]],
    device const bfloat* B_down [[buffer(2)]],
    device const float* moe_mid [[buffer(3)]],
    device const int* topk_idx [[buffer(4)]],
    device const float* topk_w [[buffer(5)]],
    device const float4* inj_gate [[buffer(6)]],
    device float* partial [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]] // x: 0..255, y: 0..7, z: t
) {
    uint row0 = (tg.x * 4u + sg) * 2u;
    uint slot = tg.y;
    uint t = tg.z;
    uint ko = lane * 16u;
    uint exp_id = uint(topk_idx[t * 8u + slot]);
    float scale_w = topk_w[t * 8u + slot];
    uint g6 = lane >> 2;
    device const float* xm = moe_mid + (t * 8u + slot) * 512u + ko;
    float4 x0 = *(device const float4*)(xm), x1 = *(device const float4*)(xm+4);
    float4 x2 = *(device const float4*)(xm+8), x3 = *(device const float4*)(xm+12);
    float xs = (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+(x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);
    uint r0 = exp_id * 2048u + row0;
    uint wo0 = r0 * 96u + lane * 3u;
    float d0 = dot16_q6(W_down[wo0], W_down[wo0+1u], W_down[wo0+2u], x0, x1, x2, x3) * float(S_down[r0*8u+g6]) + xs * float(B_down[r0*8u+g6]);
    uint wo1 = wo0 + 96u;
    float d1 = dot16_q6(W_down[wo1], W_down[wo1+1u], W_down[wo1+2u], x0, x1, x2, x3) * float(S_down[(r0+1u)*8u+g6]) + xs * float(B_down[(r0+1u)*8u+g6]);
    d0 = simd_sum(d0) * scale_w;
    d1 = simd_sum(d1) * scale_w;

    if (lane == 0) {
        uint row=(t*8u+slot)*2048u+row0;
        partial[row]=d0;
        partial[row+1]=d1;
    }
}

// ============================================================================
// 9. LM Head Q8_g64 + Argmax (510+ GB/s)
// ============================================================================
kernel void lm_head_q8_g64_argmax_stage1(
    device const uint4* W [[buffer(0)]],
    device const bfloat* S [[buffer(1)]],
    device const bfloat* B [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* part_val [[buffer(4)]],
    device int* part_idx [[buffer(5)]],
    constant uint& V [[buffer(6)]],
    constant uint& num_tgs [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    uint t = tg_pos.y;
    device const float* xt = x + t * 2048u;
    uint g_in = lane >> 2, u4 = lane & 3u;
    float best_v = -3.4028234e38f;
    int best_i = 0;

    uint base_row = tg_pos.x * 64u + sg_id * 16u;
    for (uint r = 0; r < 16u; r += 2u) {
        uint row0 = base_row + r;
        if (row0 >= V) break;
        bool has1 = (row0 + 1u < V);
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint s = 0; s < 4u; ++s) {
            uint g = s * 8u + g_in;
            uint ko = (g << 6) + (u4 << 4);
            float4 x0 = *(device const float4*)(xt + ko), x1 = *(device const float4*)(xt + ko + 4);
            float4 x2 = *(device const float4*)(xt + ko + 8), x3 = *(device const float4*)(xt + ko + 12);
            float xs = (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+(x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);
            uint w_idx = row0 * 128u + (g << 2) + u4;
            uint sb_idx = row0 * 32u + g;
            uint4 w0 = W[w_idx];
            acc0 += (dot(float4(as_type<uchar4>(w0.x)), x0) + dot(float4(as_type<uchar4>(w0.y)), x1) +
                     dot(float4(as_type<uchar4>(w0.z)), x2) + dot(float4(as_type<uchar4>(w0.w)), x3)) * float(S[sb_idx]) + xs * float(B[sb_idx]);
            if (has1) {
                uint4 w1 = W[w_idx + 128u];
                acc1 += (dot(float4(as_type<uchar4>(w1.x)), x0) + dot(float4(as_type<uchar4>(w1.y)), x1) +
                         dot(float4(as_type<uchar4>(w1.z)), x2) + dot(float4(as_type<uchar4>(w1.w)), x3)) * float(S[sb_idx + 32u]) + xs * float(B[sb_idx + 32u]);
            }
        }
        acc0 = simd_sum(acc0); acc1 = simd_sum(acc1);
        if (lane == 0) {
            if (acc0 > best_v) { best_v = acc0; best_i = int(row0); }
            if (has1 && acc1 > best_v) { best_v = acc1; best_i = int(row0 + 1u); }
        }
    }
    threadgroup float sg_v[4]; threadgroup int sg_i[4];
    if (lane == 0) { sg_v[sg_id] = best_v; sg_i[sg_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0 && lane == 0) {
        float bv = sg_v[0]; int bi = sg_i[0];
        for (uint s = 1; s < 4u; ++s) { if (sg_v[s] > bv) { bv = sg_v[s]; bi = sg_i[s]; } }
        part_val[t * num_tgs + tg_pos.x] = bv;
        part_idx[t * num_tgs + tg_pos.x] = bi;
    }
}

kernel void lm_head_argmax_stage2(
    device const float* part_val [[buffer(0)]],
    device const int* part_idx [[buffer(1)]],
    device int* out_tok [[buffer(2)]],
    device float* out_val [[buffer(3)]],
    constant uint& num_tgs [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t [[threadgroup_position_in_grid]]
) {
    float bv = -3.4028234e38f; int bi = 0;
    device const float* pv = part_val + t * num_tgs;
    device const int* pi = part_idx + t * num_tgs;
    for (uint i = tid; i < num_tgs; i += 256u) { float v = pv[i]; if (v > bv) { bv = v; bi = pi[i]; } }
    threadgroup float sv[256]; threadgroup int si[256];
    sv[tid] = bv; si[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0; stride >>= 1) {
        if (tid < stride && sv[tid + stride] > sv[tid]) { sv[tid] = sv[tid + stride]; si[tid] = si[tid + stride]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) { out_tok[t] = si[0]; out_val[t] = sv[0]; }
}

// Capture next_hc mixed_buf[T, 2048] into dflash_cap_buf[T, 5, 2048] (float32, 0.000 ms overlapped!)
kernel void copy_mixed_to_dflash_cap(
    device const float4* mixed [[buffer(0)]], // [T, 512] float4
    device float4* cap_out [[buffer(1)]],     // [T, 5, 512] float4
    constant uint& tap_slot [[buffer(2)]],    // 0..4 (layers 20, 24, 28, 32, 36!)
    constant uint& T [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]     // x: 0..511, y: 0..T-1
) {
    if (gid.x >= 512u || gid.y >= T) return;
    cap_out[(gid.y * 5u + tap_slot) * 512u + gid.x] = mixed[gid.y * 512u + gid.x];
}

kernel void copy_mixed_f16_to_dflash_cap(
    device const half4* mixed [[buffer(0)]],  // [T, 512] half4
    device float4* cap_out [[buffer(1)]],     // [T, 5, 512] float4
    constant uint& tap_slot [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= 512u || gid.y >= T) return;
    cap_out[(gid.y * 5u + tap_slot) * 512u + gid.x] = float4(mixed[gid.y * 512u + gid.x]);
}

// ============================================================================
// 10. MULTI-TOKEN (T >= 2) HARDWARE MMA KERNELS (M=8 VERIFY & PREFILL!)
// ============================================================================

inline void dequant16_q6_to_h16(uint w0, uint w1, uint w2, half sc, half bi, threadgroup half* dst) {
    *(threadgroup half4*)(dst + 0) = half4(
        half(w0 & 0x3Fu), half((w0 >> 6) & 0x3Fu),
        half((w0 >> 12) & 0x3Fu), half((w0 >> 18) & 0x3Fu)) * sc + bi;
    *(threadgroup half4*)(dst + 4) = half4(
        half((w0 >> 24) & 0x3Fu), half(((w0 >> 30) | ((w1 & 0xFu) << 2)) & 0x3Fu),
        half((w1 >> 4) & 0x3Fu), half((w1 >> 10) & 0x3Fu)) * sc + bi;
    *(threadgroup half4*)(dst + 8) = half4(
        half((w1 >> 16) & 0x3Fu), half((w1 >> 22) & 0x3Fu),
        half(((w1 >> 28) | ((w2 & 0x3u) << 4)) & 0x3Fu), half((w2 >> 2) & 0x3Fu)) * sc + bi;
    *(threadgroup half4*)(dst + 12) = half4(
        half((w2 >> 8) & 0x3Fu), half((w2 >> 14) & 0x3Fu),
        half((w2 >> 20) & 0x3Fu), half((w2 >> 26) & 0x3Fu)) * sc + bi;
}

// 10a. Q8_g64 GEMM for 2 <= T <= 16 (BM=8, BN=16, BK=64, 2 sg/TG = 64t, 400 GB/s W!)
//      Grid: ((N + 15)/16, (T + 7)/8, 1), TG: (64, 1, 1)
kernel void q8_g64_gemm_m8_n16(
    device const uint4* W [[buffer(0)]],
    device const bfloat* S [[buffer(1)]],
    device const bfloat* B [[buffer(2)]],
    device const float* X [[buffer(3)]],
    device float* Y [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& T [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    uint n0 = tg.x * 16u, m0 = tg.y * 8u;
    if (n0 >= N || m0 >= T) return;

    threadgroup half As[8][64];
    threadgroup half Bs[16][64];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint k_groups = K >> 6, row_u4 = K >> 4;
    uint a_r = tid >> 3, a_c = (tid & 7u) << 3;
    uint b_r = tid >> 2, b_c = (tid & 3u) << 4;
    uint gm = m0 + a_r, gn = n0 + b_r;

    for (uint g = 0; g < k_groups; ++g) {
        uint k0 = g << 6;
        if (gm < T) {
            device const float4* xp = (device const float4*)(X + gm * K + k0 + a_c);
            *(threadgroup half4*)(&As[a_r][a_c + 0]) = half4(xp[0]);
            *(threadgroup half4*)(&As[a_r][a_c + 4]) = half4(xp[1]);
        } else {
            *(threadgroup half4*)(&As[a_r][a_c + 0]) = half4(0.0h);
            *(threadgroup half4*)(&As[a_r][a_c + 4]) = half4(0.0h);
        }
        if (gn < N) {
            uint4 w = W[gn * row_u4 + (g << 2) + (tid & 3u)];
            float sc = float(S[gn * k_groups + g]), bi = float(B[gn * k_groups + g]);
            *(threadgroup half4*)(&Bs[b_r][b_c + 0])  = half4(float4(as_type<uchar4>(w.x)) * sc + bi);
            *(threadgroup half4*)(&Bs[b_r][b_c + 4])  = half4(float4(as_type<uchar4>(w.y)) * sc + bi);
            *(threadgroup half4*)(&Bs[b_r][b_c + 8])  = half4(float4(as_type<uchar4>(w.z)) * sc + bi);
            *(threadgroup half4*)(&Bs[b_r][b_c + 12]) = half4(float4(as_type<uchar4>(w.w)) * sc + bi);
        } else {
            *(threadgroup half4*)(&Bs[b_r][b_c + 0])  = half4(0.0h);
            *(threadgroup half4*)(&Bs[b_r][b_c + 4])  = half4(0.0h);
            *(threadgroup half4*)(&Bs[b_r][b_c + 8])  = half4(0.0h);
            *(threadgroup half4*)(&Bs[b_r][b_c + 12]) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a, b;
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

// 10b. Q8_g64 GEMM for Prefill T >= 17 (BM=64, BN=64, BK=32, 4 sg/TG = 128t, 11.8 TFLOPS!)
//      Grid: ((N + 63)/64, (T + 63)/64, 1), TG: (128, 1, 1)
kernel void q8_g64_gemm_m64_n64(
    device const uint4* W [[buffer(0)]],
    device const bfloat* S [[buffer(1)]],
    device const bfloat* B [[buffer(2)]],
    device const float* X [[buffer(3)]],
    device float* Y [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& T [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    uint n0 = tg.x * 64u, m0 = tg.y * 64u;
    if (n0 >= N || m0 >= T) return;

    threadgroup union {
        struct {
            half As[64][32];
            half Bs[64][32];
        } ab;
        float Cs[32][64];
    } smem;
    uint sg_m = sg >> 1, sg_n = sg & 1u;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4u; ++i)
        for (uint j = 0; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint k_groups = K >> 6, row_u4 = K >> 4;
    uint a_r = tid >> 1, a_c = (tid & 1u) << 4;
    uint b_r = tid >> 1, b_c = (tid & 1u) << 4;
    uint gm = m0 + a_r, gn = n0 + b_r;

    for (uint g = 0; g < k_groups; ++g) {
        uint k0 = g << 6;
        half sc = 0.0h, bi = 0.0h;
        float fsc = 0.0f, fbi = 0.0f;
        if (gn < N) {
            fsc = float(S[gn * k_groups + g]);
            fbi = float(B[gn * k_groups + g]);
            sc = half(fsc); bi = half(fbi);
        }
        #pragma unroll
        for (uint hk = 0; hk < 2u; ++hk) {
            uint kk = k0 + (hk << 5);
            if (gm < T) {
                device const float4* xp = (device const float4*)(X + gm * K + kk + a_c);
                *(threadgroup half4*)(&smem.ab.As[a_r][a_c + 0])  = half4(xp[0]);
                *(threadgroup half4*)(&smem.ab.As[a_r][a_c + 4])  = half4(xp[1]);
                *(threadgroup half4*)(&smem.ab.As[a_r][a_c + 8])  = half4(xp[2]);
                *(threadgroup half4*)(&smem.ab.As[a_r][a_c + 12]) = half4(xp[3]);
            } else {
                *(threadgroup half4*)(&smem.ab.As[a_r][a_c + 0])  = half4(0.0h);
                *(threadgroup half4*)(&smem.ab.As[a_r][a_c + 4])  = half4(0.0h);
                *(threadgroup half4*)(&smem.ab.As[a_r][a_c + 8])  = half4(0.0h);
                *(threadgroup half4*)(&smem.ab.As[a_r][a_c + 12]) = half4(0.0h);
            }
            if (gn < N) {
                uint4 w = W[gn * row_u4 + ((kk + b_c) >> 4)];
                if (gn < 12288u) {
                    *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 0])  = half4(as_type<uchar4>(w.x)) * sc + bi;
                    *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 4])  = half4(as_type<uchar4>(w.y)) * sc + bi;
                    *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 8])  = half4(as_type<uchar4>(w.z)) * sc + bi;
                    *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 12]) = half4(as_type<uchar4>(w.w)) * sc + bi;
                } else {
                    *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 0])  = half4(float4(as_type<uchar4>(w.x)) * fsc + fbi);
                    *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 4])  = half4(float4(as_type<uchar4>(w.y)) * fsc + fbi);
                    *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 8])  = half4(float4(as_type<uchar4>(w.z)) * fsc + fbi);
                    *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 12]) = half4(float4(as_type<uchar4>(w.w)) * fsc + fbi);
                }
            } else {
                *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 0])  = half4(0.0h);
                *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 4])  = half4(0.0h);
                *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 8])  = half4(0.0h);
                *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 12]) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a[4], b[4];
                #pragma unroll
                for (uint i = 0; i < 4u; ++i) simdgroup_load(a[i], &smem.ab.As[sg_m * 32u + i * 8u][ks], 32);
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) simdgroup_load(b[j], &smem.ab.Bs[sg_n * 32u + j * 8u][ks], 32, ulong2(0, 0), true);
                #pragma unroll
                for (uint i = 0; i < 4u; ++i)
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (m0 + 64u <= T && n0 + 64u <= N) {
        for (uint i = 0; i < 4u; ++i)
            for (uint j = 0; j < 4u; ++j)
                simdgroup_store(acc[i][j], Y + (m0 + sg_m * 32u + i * 8u) * N + (n0 + sg_n * 32u + j * 8u), N);
    } else {
        for (uint hm = 0; hm < 2u; ++hm) {
            if (sg_m == hm) {
                for (uint i = 0; i < 4u; ++i)
                    for (uint j = 0; j < 4u; ++j)
                        simdgroup_store(acc[i][j], &smem.Cs[i * 8u][sg_n * 32u + j * 8u], 64);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 2048u; idx += 128u) {
                uint r = idx >> 6, c = idx & 63u;
                uint gr = m0 + hm * 32u + r, gc = n0 + c;
                if (gr < T && gc < N) Y[gr * N + gc] = smem.Cs[r][c];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 10c. Multi-Token HC Up + Mix (BM=8, BN=16 = 4 dims x 4 streams, BK=64 -> 4 steps for K=256!)
//      Reads raw hc_down_flat[T, N_down] (N_down=260 or 256), applies silu(raw*0.25f) on the fly,
//      computes inj_gate[t] in tg.x==0, runs hardware MMA on repacked W_up[2048, 4, 256],
//      and writes out_mixed[t, d] = 0.25 * sum_s(sigmoid(v_s) * normed[t, s, d])!
//      Grid: (512, (T + 7)/8, 1), TG: (64, 1, 1)
kernel void hc_up_mix_m8_n16(
    device const uint4* W_up [[buffer(0)]],      // [8192, 16] uint4 (repacked [2048, 4, 256])
    device const bfloat* S_up [[buffer(1)]],     // [8192, 4]
    device const bfloat* B_up [[buffer(2)]],     // [8192, 4]
    device const float* raw_down [[buffer(3)]],  // [T, N_down]
    device const float* normed [[buffer(4)]],    // [T, 4, 2048]
    device float* out_mixed [[buffer(5)]],       // [T, 2048]
    device float4* inj_gate [[buffer(6)]],       // [T] float4
    constant uint& T [[buffer(7)]],
    constant uint& N_down [[buffer(8)]],         // 260 or 256
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]    // x: 0..511 (4 dims/TG), y: t_tile
) {
    uint d0 = tg.x * 4u;
    uint n0 = tg.x * 16u;
    uint m0 = tg.y * 8u;
    if (m0 >= T) return;

    if (N_down == 260u && tg.x == 0u && tid < 8u && (m0 + tid) < T) {
        uint t = m0 + tid;
        device const float* ir = raw_down + t * 260u + 256u;
        inj_gate[t] = float4(2.0f * sigmoid_f(ir[0] * 0.25f), 2.0f * sigmoid_f(ir[1] * 0.25f),
                             2.0f * sigmoid_f(ir[2] * 0.25f), 2.0f * sigmoid_f(ir[3] * 0.25f));
    }

    threadgroup half As[8][64];
    threadgroup half Bs[16][64];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_r = tid >> 3, a_c = (tid & 7u) << 3;
    uint b_r = tid >> 2, b_c = (tid & 3u) << 4;
    uint gm = m0 + a_r, gn = n0 + b_r;

    for (uint g = 0; g < 4u; ++g) {
        uint k0 = g << 6;
        if (gm < T) {
            device const float* rp = raw_down + gm * N_down + k0 + a_c;
            for (uint i = 0; i < 8u; ++i) As[a_r][a_c + i] = half(silu_f(rp[i] * 0.25f));
        } else {
            *(threadgroup half4*)(&As[a_r][a_c + 0]) = half4(0.0h);
            *(threadgroup half4*)(&As[a_r][a_c + 4]) = half4(0.0h);
        }
        uint4 w = W_up[gn * 16u + (g << 2) + (tid & 3u)];
        float sc = float(S_up[gn * 4u + g]), bi = float(B_up[gn * 4u + g]);
        *(threadgroup half4*)(&Bs[b_r][b_c + 0])  = half4(float4(as_type<uchar4>(w.x)) * sc + bi);
        *(threadgroup half4*)(&Bs[b_r][b_c + 4])  = half4(float4(as_type<uchar4>(w.y)) * sc + bi);
        *(threadgroup half4*)(&Bs[b_r][b_c + 8])  = half4(float4(as_type<uchar4>(w.z)) * sc + bi);
        *(threadgroup half4*)(&Bs[b_r][b_c + 12]) = half4(float4(as_type<uchar4>(w.w)) * sc + bi);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a, b;
            simdgroup_load(a, &As[0][ks], 64);
            simdgroup_load(b, &Bs[sg * 8u][ks], 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float Cs[8][16];
    simdgroup_store(acc, &Cs[0][sg * 8u], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8 tokens x 4 dims = 32 outputs! Threads 0..31 compute & write directly!
    if (tid < 32u) {
        uint r = tid >> 2; // 0..7
        uint di = tid & 3u; // 0..3
        uint t = m0 + r;
        if (t < T) {
            uint d = d0 + di;
            uint nb = t * 8192u + d;
            float v = sigmoid_f(Cs[r][di * 4u + 0u]) * normed[nb] +
                      sigmoid_f(Cs[r][di * 4u + 1u]) * normed[nb + 2048u] +
                      sigmoid_f(Cs[r][di * 4u + 2u]) * normed[nb + 4096u] +
                      sigmoid_f(Cs[r][di * 4u + 3u]) * normed[nb + 6144u];
            out_mixed[t * 2048u + d] = 0.25f * v;
        }
    }
}

// 10d. Multi-Token Out Proj [2048, 4096] Q8_g64 + HC Inject into H[T, 4, 2048]
//      Uses m8_n16 for 2 <= T <= 16, m64_n64 for T >= 17!
kernel void q8_g64_out_hc_inject_m8(
    device const uint4* W [[buffer(0)]],
    device const bfloat* S [[buffer(1)]],
    device const bfloat* B [[buffer(2)]],
    device const float* X [[buffer(3)]],        // [T, 4096]
    device const float4* inj_gate [[buffer(4)]],// [T] float4
    device float* H [[buffer(5)]],              // [T, 4, 2048]
    constant uint& T [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]   // x: 0..127 (16 rows/TG), y: (T+7)/8
) {
    uint n0 = tg.x * 16u, m0 = tg.y * 8u;
    if (m0 >= T) return;

    threadgroup half As[8][64];
    threadgroup half Bs[16][64];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_r = tid >> 3, a_c = (tid & 7u) << 3;
    uint b_r = tid >> 2, b_c = (tid & 3u) << 4;
    uint gm = m0 + a_r, gn = n0 + b_r;

    for (uint g = 0; g < 64u; ++g) {
        uint k0 = g << 6;
        if (gm < T) {
            device const float4* xp = (device const float4*)(X + gm * 4096u + k0 + a_c);
            *(threadgroup half4*)(&As[a_r][a_c + 0]) = half4(xp[0]);
            *(threadgroup half4*)(&As[a_r][a_c + 4]) = half4(xp[1]);
        } else {
            *(threadgroup half4*)(&As[a_r][a_c + 0]) = half4(0.0h);
            *(threadgroup half4*)(&As[a_r][a_c + 4]) = half4(0.0h);
        }
        uint4 w = W[gn * 256u + (g << 2) + (tid & 3u)];
        float sc = float(S[gn * 64u + g]), bi = float(B[gn * 64u + g]);
        *(threadgroup half4*)(&Bs[b_r][b_c + 0])  = half4(float4(as_type<uchar4>(w.x)) * sc + bi);
        *(threadgroup half4*)(&Bs[b_r][b_c + 4])  = half4(float4(as_type<uchar4>(w.y)) * sc + bi);
        *(threadgroup half4*)(&Bs[b_r][b_c + 8])  = half4(float4(as_type<uchar4>(w.z)) * sc + bi);
        *(threadgroup half4*)(&Bs[b_r][b_c + 12]) = half4(float4(as_type<uchar4>(w.w)) * sc + bi);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a, b;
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
        uint t = m0 + r;
        if (t < T) {
            float v = Cs[r][c];
            float4 ig = inj_gate[t];
            uint hb = t * 8192u + (n0 + c);
            H[hb]         += v * ig.x;
            H[hb + 2048u] += v * ig.y;
            H[hb + 4096u] += v * ig.z;
            H[hb + 6144u] += v * ig.w;
        }
    }
}

kernel void q8_g64_out_hc_inject_m64(
    device const uint4* W [[buffer(0)]],
    device const bfloat* S [[buffer(1)]],
    device const bfloat* B [[buffer(2)]],
    device const float* X [[buffer(3)]],        // [T, 4096]
    device const float4* inj_gate [[buffer(4)]],// [T] float4
    device float* H [[buffer(5)]],              // [T, 4, 2048]
    constant uint& T [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]   // x: 0..31 (64 rows/TG), y: (T+63)/64
) {
    uint n0 = tg.x * 64u, m0 = tg.y * 64u;
    if (m0 >= T) return;

    threadgroup union {
        struct {
            half As[64][32];
            half Bs[64][32];
        } ab;
        float Cs[32][64];
    } smem;
    uint sg_m = sg >> 1, sg_n = sg & 1u;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4u; ++i)
        for (uint j = 0; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_r = tid >> 1, a_c = (tid & 1u) << 4;
    uint b_r = tid >> 1, b_c = (tid & 1u) << 4;
    uint gm = m0 + a_r, gn = n0 + b_r;

    for (uint g = 0; g < 64u; ++g) {
        uint k0 = g << 6;
        half sc = half(float(S[gn * 64u + g])), bi = half(float(B[gn * 64u + g]));
        #pragma unroll
        for (uint hk = 0; hk < 2u; ++hk) {
            uint kk = k0 + (hk << 5);
            if (gm < T) {
                device const float4* xp = (device const float4*)(X + gm * 4096u + kk + a_c);
                *(threadgroup half4*)(&smem.ab.As[a_r][a_c + 0])  = half4(xp[0]);
                *(threadgroup half4*)(&smem.ab.As[a_r][a_c + 4])  = half4(xp[1]);
                *(threadgroup half4*)(&smem.ab.As[a_r][a_c + 8])  = half4(xp[2]);
                *(threadgroup half4*)(&smem.ab.As[a_r][a_c + 12]) = half4(xp[3]);
            } else {
                *(threadgroup half4*)(&smem.ab.As[a_r][a_c + 0])  = half4(0.0h);
                *(threadgroup half4*)(&smem.ab.As[a_r][a_c + 4])  = half4(0.0h);
                *(threadgroup half4*)(&smem.ab.As[a_r][a_c + 8])  = half4(0.0h);
                *(threadgroup half4*)(&smem.ab.As[a_r][a_c + 12]) = half4(0.0h);
            }
            uint4 w = W[gn * 256u + ((kk + b_c) >> 4)];
            *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 0])  = half4(as_type<uchar4>(w.x)) * sc + bi;
            *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 4])  = half4(as_type<uchar4>(w.y)) * sc + bi;
            *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 8])  = half4(as_type<uchar4>(w.z)) * sc + bi;
            *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 12]) = half4(as_type<uchar4>(w.w)) * sc + bi;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a[4], b[4];
                #pragma unroll
                for (uint i = 0; i < 4u; ++i) simdgroup_load(a[i], &smem.ab.As[sg_m * 32u + i * 8u][ks], 32);
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) simdgroup_load(b[j], &smem.ab.Bs[sg_n * 32u + j * 8u][ks], 32, ulong2(0, 0), true);
                #pragma unroll
                for (uint i = 0; i < 4u; ++i)
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint hm = 0; hm < 2u; ++hm) {
        if (sg_m == hm) {
            for (uint i = 0; i < 4u; ++i)
                for (uint j = 0; j < 4u; ++j)
                    simdgroup_store(acc[i][j], &smem.Cs[i * 8u][sg_n * 32u + j * 8u], 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 2048u; idx += 128u) {
            uint r = idx >> 6, c = idx & 63u;
            uint t = m0 + hm * 32u + r;
            if (t < T) {
                float v = smem.Cs[r][c];
                float4 ig = inj_gate[t];
                uint hb = t * 8192u + (n0 + c);
                H[hb]         += v * ig.x;
                H[hb + 2048u] += v * ig.y;
                H[hb + 4096u] += v * ig.z;
                H[hb + 6144u] += v * ig.w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 10e. Multi-Token BF16 Router [256, 2048] + Shared Gate (m8_n16 MMA, Grid: (17, (T+7)/8), TG: 64)
kernel void moe_router_m8_n16(
    device const uint4* W_gate [[buffer(0)]],      // [256, 256] uint4 (BF16)
    device const uint4* W_sh_gate [[buffer(1)]],   // [1, 128] uint4 (Q8_g64)
    device const bfloat* S_sh_gate [[buffer(2)]],
    device const bfloat* B_sh_gate [[buffer(3)]],
    device const float* X [[buffer(4)]],           // [T, 2048]
    device float* router_flat [[buffer(5)]],       // [T, 256]
    device float* sh_scale [[buffer(6)]],          // [T]
    constant uint& T [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]      // x: 0..15 router, 16 sh_gate; y: (T+7)/8
) {
    uint m0 = tg.y * 8u;
    if (m0 >= T) return;

    if (tg.x == 16u) {
        if (sg == 0u) {
            uint lane = tid;
            uint g_in = lane >> 2, u4 = lane & 3u;
            uint t_cnt = min(8u, T - m0);
            float sacc[8] = {0,0,0,0,0,0,0,0};
            for (uint s = 0; s < 4u; ++s) {
                uint g = s * 8u + g_in;
                uint ko = (g << 6) + (u4 << 4);
                uint4 w = W_sh_gate[(g << 2) + u4];
                float sc = float(S_sh_gate[g]), bi = float(B_sh_gate[g]);
                float4 wf0 = float4(as_type<uchar4>(w.x))*sc+bi, wf1 = float4(as_type<uchar4>(w.y))*sc+bi;
                float4 wf2 = float4(as_type<uchar4>(w.z))*sc+bi, wf3 = float4(as_type<uchar4>(w.w))*sc+bi;
                for (uint ti = 0; ti < t_cnt; ++ti) {
                    device const float* xt = X + (m0 + ti) * 2048u + ko;
                    sacc[ti] += dot(wf0, *(device const float4*)(xt)) + dot(wf1, *(device const float4*)(xt+4)) +
                                dot(wf2, *(device const float4*)(xt+8)) + dot(wf3, *(device const float4*)(xt+12));
                }
            }
            for (uint ti = 0; ti < t_cnt; ++ti) {
                float v = simd_sum(sacc[ti]);
                if (lane == 0u) sh_scale[m0 + ti] = sigmoid_f(v);
            }
        }
        return;
    }

    uint n0 = tg.x * 16u;
    threadgroup half As[8][32];
    threadgroup half Bs[16][32];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_r = tid >> 3, a_c = (tid & 7u) << 2; // 8x32 -> 4 floats/thread
    uint b_r = tid >> 2, b_c = (tid & 3u) << 3; // 16x32 -> 1 uint4 (8 bf16) / thread!
    uint gm = m0 + a_r, gn = n0 + b_r;

    for (uint k0 = 0; k0 < 2048u; k0 += 32u) {
        if (gm < T) *(threadgroup half4*)(&As[a_r][a_c]) = half4(*(device const float4*)(X + gm * 2048u + k0 + a_c));
        else        *(threadgroup half4*)(&As[a_r][a_c]) = half4(0.0h);

        uint4 w = W_gate[gn * 256u + ((k0 + b_c) >> 3)];
        *(threadgroup half4*)(&Bs[b_r][b_c + 0]) = half4(float4(as_type<bfloat4>(w.xy)));
        *(threadgroup half4*)(&Bs[b_r][b_c + 4]) = half4(float4(as_type<bfloat4>(w.zw)));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a, b;
            simdgroup_load(a, &As[0][ks], 32);
            simdgroup_load(b, &Bs[sg * 8u][ks], 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float Cs[8][16];
    simdgroup_store(acc, &Cs[0][sg * 8u], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 128u; i += 64u) {
        uint r = i >> 4, c = i & 15u;
        if (m0 + r < T) router_flat[(m0 + r) * 256u + (n0 + c)] = Cs[r][c];
    }
}

kernel void moe_softmax_topk8_flat(
    device const float* router_flat [[buffer(0)]], // [T, 256]
    device int* topk_idx [[buffer(1)]],
    device float* topk_w [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint t [[threadgroup_position_in_grid]]
) {
    device const float* rp = router_flat + t * 256u;
    float v[8];
    float lmax = -3.4028234e38f;
    for (uint i = 0; i < 8u; ++i) { v[i] = rp[lane * 8u + i]; lmax = max(lmax, v[i]); }
    float gmax = simd_max(lmax);
    float lsum = 0.0f;
    for (uint i = 0; i < 8u; ++i) { v[i] = exp(v[i] - gmax); lsum += v[i]; }
    float inv_sum = 1.0f / simd_sum(lsum);
    for (uint i = 0; i < 8u; ++i) v[i] *= inv_sum;

    int best_i[8]; float best_v[8]; float wsum = 0.0f;
    for (uint k = 0; k < 8u; ++k) {
        float lm = -1.0f; uint li = 0u;
        for (uint i = 0; i < 8u; ++i) { if (v[i] > lm) { lm = v[i]; li = i; } }
        float gm = simd_max(lm);
        uint cand = (lm == gm) ? (lane * 8u + li) : 999u;
        uint win = simd_min(cand);
        if (lane == (win >> 3)) v[win & 7u] = -1.0f;
        best_i[k] = int(win); best_v[k] = gm; wsum += gm;
    }
    if (lane < 8u) {
        topk_idx[t * 8u + lane] = best_i[lane];
        topk_w[t * 8u + lane]   = best_v[lane] / wsum;
    }
}

// 10f. Multi-Token Shared Expert Gate+Up+SwiGLU (Q8_g128, BM=8, BN=8 pairs -> 16 rows, BK=64)
//      Grid: (64, (T+7)/8, 1), TG: (64, 1, 1)
kernel void shared_gate_up_m8(
    device const uint4* W_gate [[buffer(0)]], device const bfloat* S_gate [[buffer(1)]], device const bfloat* B_gate [[buffer(2)]],
    device const uint4* W_up [[buffer(3)]],   device const bfloat* S_up [[buffer(4)]],   device const bfloat* B_up [[buffer(5)]],
    device const float* X [[buffer(6)]],      device float* sh_mid [[buffer(7)]],
    constant uint& T [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    uint n0 = tg.x * 8u, m0 = tg.y * 8u;
    if (m0 >= T) return;

    threadgroup half As[8][64];
    threadgroup half Bg[8][64];
    threadgroup half Bu[8][64];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_r = tid >> 3, a_c = (tid & 7u) << 3;
    uint b_r = tid >> 3, b_c = (tid & 3u) << 4; // tid 0..31 load Bg, tid 32..63 load Bu!
    bool is_u = (tid >= 32u);
    uint br_local = (tid & 31u) >> 2; // 0..7
    uint gm = m0 + a_r, gn = n0 + br_local;

    for (uint g64 = 0; g64 < 32u; ++g64) {
        uint k0 = g64 << 6;
        uint g128 = g64 >> 1;
        if (gm < T) {
            device const float4* xp = (device const float4*)(X + gm * 2048u + k0 + a_c);
            *(threadgroup half4*)(&As[a_r][a_c + 0]) = half4(xp[0]);
            *(threadgroup half4*)(&As[a_r][a_c + 4]) = half4(xp[1]);
        } else {
            *(threadgroup half4*)(&As[a_r][a_c + 0]) = half4(0.0h);
            *(threadgroup half4*)(&As[a_r][a_c + 4]) = half4(0.0h);
        }
        uint widx = gn * 128u + (g64 << 2) + (tid & 3u);
        uint sbi = gn * 16u + g128;
        if (!is_u) {
            uint4 w = W_gate[widx];
            float sc = float(S_gate[sbi]), bi = float(B_gate[sbi]);
            *(threadgroup half4*)(&Bg[br_local][b_c + 0])  = half4(float4(as_type<uchar4>(w.x)) * sc + bi);
            *(threadgroup half4*)(&Bg[br_local][b_c + 4])  = half4(float4(as_type<uchar4>(w.y)) * sc + bi);
            *(threadgroup half4*)(&Bg[br_local][b_c + 8])  = half4(float4(as_type<uchar4>(w.z)) * sc + bi);
            *(threadgroup half4*)(&Bg[br_local][b_c + 12]) = half4(float4(as_type<uchar4>(w.w)) * sc + bi);
        } else {
            uint4 w = W_up[widx];
            float sc = float(S_up[sbi]), bi = float(B_up[sbi]);
            *(threadgroup half4*)(&Bu[br_local][b_c + 0])  = half4(float4(as_type<uchar4>(w.x)) * sc + bi);
            *(threadgroup half4*)(&Bu[br_local][b_c + 4])  = half4(float4(as_type<uchar4>(w.y)) * sc + bi);
            *(threadgroup half4*)(&Bu[br_local][b_c + 8])  = half4(float4(as_type<uchar4>(w.z)) * sc + bi);
            *(threadgroup half4*)(&Bu[br_local][b_c + 12]) = half4(float4(as_type<uchar4>(w.w)) * sc + bi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a, b;
            simdgroup_load(a, &As[0][ks], 64);
            if (sg == 0u) simdgroup_load(b, &Bg[0][ks], 64, ulong2(0, 0), true);
            else          simdgroup_load(b, &Bu[0][ks], 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float Cg[8][8];
    threadgroup float Cu[8][8];
    if (sg == 0u) simdgroup_store(acc, &Cg[0][0], 8);
    else          simdgroup_store(acc, &Cu[0][0], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r = tid >> 3, c = tid & 7u;
    if (m0 + r < T) sh_mid[(m0 + r) * 512u + (n0 + c)] = silu_f(Cg[r][c]) * Cu[r][c];
}

// 10g. Multi-Token Shared Expert Down + HC Inject (Q8_g128, BM=8, BN=16, BK=64)
//      Grid: (128, (T+7)/8, 1), TG: (64, 1, 1)
kernel void shared_down_hc_inject_m8(
    device const uint4* W [[buffer(0)]], device const bfloat* S [[buffer(1)]], device const bfloat* B [[buffer(2)]],
    device const float* sh_mid [[buffer(3)]], device const float* sh_scale [[buffer(4)]],
    device const float4* inj_gate [[buffer(5)]], device float* H [[buffer(6)]],
    constant uint& T [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    uint n0 = tg.x * 16u, m0 = tg.y * 8u;
    if (m0 >= T) return;

    threadgroup half As[8][64];
    threadgroup half Bs[16][64];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_r = tid >> 3, a_c = (tid & 7u) << 3;
    uint b_r = tid >> 2, b_c = (tid & 3u) << 4;
    uint gm = m0 + a_r, gn = n0 + b_r;

    for (uint g64 = 0; g64 < 8u; ++g64) {
        uint k0 = g64 << 6;
        uint g128 = g64 >> 1;
        if (gm < T) {
            device const float4* xp = (device const float4*)(sh_mid + gm * 512u + k0 + a_c);
            *(threadgroup half4*)(&As[a_r][a_c + 0]) = half4(xp[0]);
            *(threadgroup half4*)(&As[a_r][a_c + 4]) = half4(xp[1]);
        } else {
            *(threadgroup half4*)(&As[a_r][a_c + 0]) = half4(0.0h);
            *(threadgroup half4*)(&As[a_r][a_c + 4]) = half4(0.0h);
        }
        uint4 w = W[gn * 32u + (g64 << 2) + (tid & 3u)];
        float sc = float(S[gn * 4u + g128]), bi = float(B[gn * 4u + g128]);
        *(threadgroup half4*)(&Bs[b_r][b_c + 0])  = half4(float4(as_type<uchar4>(w.x)) * sc + bi);
        *(threadgroup half4*)(&Bs[b_r][b_c + 4])  = half4(float4(as_type<uchar4>(w.y)) * sc + bi);
        *(threadgroup half4*)(&Bs[b_r][b_c + 8])  = half4(float4(as_type<uchar4>(w.z)) * sc + bi);
        *(threadgroup half4*)(&Bs[b_r][b_c + 12]) = half4(float4(as_type<uchar4>(w.w)) * sc + bi);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a, b;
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
        uint t = m0 + r;
        if (t < T) {
            float v = Cs[r][c] * sh_scale[t];
            float4 ig = inj_gate[t];
            uint hb = t * 8192u + (n0 + c);
            H[hb]         += v * ig.x;
            H[hb + 2048u] += v * ig.y;
            H[hb + 4096u] += v * ig.z;
            H[hb + 6144u] += v * ig.w;
        }
    }
}

// 10h. GPU Expert Grouping + Load-Balanced Work-Tile List (1 TG x 256t, ~3 us!)
//      Packs active experts, sorts (tok, slot) by expert, AND emits (exp_id | (m_tile << 8)) work-tiles
//      of size `tile_m` (32 for prefill, 8 for M<=16) so hot experts parallelize across ALL 40 GPU cores!
kernel void moe_group_experts(
    device const int* topk_idx [[buffer(0)]],   // [T, 8]
    device uint* work_tiles [[buffer(1)]],      // [max_tiles]: (exp_id) | (m_tile_idx << 8)
    device uint* num_tiles [[buffer(2)]],       // [1]
    device uint* exp_offset [[buffer(3)]],      // [256]
    device uint* exp_count [[buffer(4)]],       // [256]
    device uint* sorted_ts [[buffer(5)]],       // [T * 8] ((tok << 3) | slot)
    constant uint& T [[buffer(6)]],
    constant uint& tile_m [[buffer(7)]],        // 8 or 32
    uint tid [[thread_index_in_threadgroup]]    // 0..255
) {
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup atomic_uint tile_cnt;

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    if (tid == 0u) atomic_store_explicit(&tile_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = T * 8u;
    for (uint i = tid; i < total; i += 256u) {
        uint e = uint(topk_idx[i]);
        atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint my_c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    exp_count[tid] = my_c;
    if (my_c > 0u) {
        uint nt = (my_c + tile_m - 1u) / tile_m;
        uint base = atomic_fetch_add_explicit(&tile_cnt, nt, memory_order_relaxed);
        for (uint k = 0; k < nt; ++k) work_tiles[base + k] = tid | (k << 8);
    }

    threadgroup uint tile_sums[8];
    uint off=simd_prefix_exclusive_sum(my_c);
    if ((tid&31u)==31u) tile_sums[tid>>5]=off+my_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g=0;g<(tid>>5);++g) off+=tile_sums[g];
    exp_offset[tid] = off;
    atomic_store_explicit(&cursors[tid], off, memory_order_relaxed);
    if (tid == 0u) num_tiles[0] = atomic_load_explicit(&tile_cnt, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += 256u) {
        uint e = uint(topk_idx[i]);
        uint dst = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        sorted_ts[dst] = i;
    }
}

// 10i. Grouped Batched Q6_g64 MoE Gate+Up+SwiGLU for 2<=T<=16 (load-balanced tiles of 8!)
kernel void moe_gu_grouped_q6(
    device const uint* W_gu [[buffer(0)]],
    device const bfloat* S_gu [[buffer(1)]],
    device const bfloat* B_gu [[buffer(2)]],
    device const float* X [[buffer(3)]],
    device const uint* work_tiles [[buffer(4)]],
    device const uint* num_tiles [[buffer(5)]],
    device const uint* exp_offset [[buffer(6)]],
    device const uint* exp_count [[buffer(7)]],
    device const uint* sorted_ts [[buffer(8)]],
    device float* moe_mid [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    if (tg.y >= num_tiles[0]) return;
    uint tile = work_tiles[tg.y];
    uint exp_id = tile & 0xFFu;
    uint m0 = (tile >> 8) * 8u;
    uint off = exp_offset[exp_id];
    uint cnt = exp_count[exp_id];
    uint tc = min(8u, cnt - m0);

    uint row0 = tg.x * 8u;
    uint r_glob0 = exp_id * 512u + row0;

    // An expert with nine routes gets tiles of eight and one. Atomic
    // grouping may put any token last. Use the same MMA precision for
    // both tiles and reserve the scalar path for true singleton experts.
    if (cnt == 1u) {
        uint ts = sorted_ts[off + m0];
        uint tok = ts >> 3;
        device const float* xt = X + tok * 2048u;
        uint lane = tid & 31u;
        uint g_in = lane >> 2, ch = lane & 3u;
        for (uint ri = 0; ri < 4u; ++ri) {
            uint r = row0 + sg * 4u + ri;
            uint rg = exp_id * 512u + r;
            uint wbg = (rg * 2u + 0u) * 384u;
            uint wbu = (rg * 2u + 1u) * 384u;
            uint sbg = (rg * 2u + 0u) * 32u;
            float ag = 0.0f, au = 0.0f;
            for (uint s = 0; s < 4u; ++s) {
                uint g = s * 8u + g_in;
                uint ko = (g << 6) + (ch << 4);
                float4 x0 = *(device const float4*)(xt + ko), x1 = *(device const float4*)(xt + ko + 4);
                float4 x2 = *(device const float4*)(xt + ko + 8), x3 = *(device const float4*)(xt + ko + 12);
                float xs = (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+(x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);
                uint wo = g * 12u + ch * 3u;
                ag += dot16_q6(W_gu[wbg+wo], W_gu[wbg+wo+1u], W_gu[wbg+wo+2u], x0, x1, x2, x3) * float(S_gu[sbg+g])       + xs * float(B_gu[sbg+g]);
                au += dot16_q6(W_gu[wbu+wo], W_gu[wbu+wo+1u], W_gu[wbu+wo+2u], x0, x1, x2, x3) * float(S_gu[sbg+32u+g])   + xs * float(B_gu[sbg+32u+g]);
            }
            ag = simd_sum(ag); au = simd_sum(au);
            if (lane == 0u) moe_mid[ts * 512u + r] = silu_f(ag) * au;
        }
        return;
    }

    threadgroup half As[8][64];
    threadgroup half Bs[16][64];
    uint a_r = tid >> 3, a_c = (tid & 7u) << 3;
    uint b_r = tid >> 2, b_ch = tid & 3u;
    uint gu_row = r_glob0 * 2u + b_r;
    uint my_tok = (a_r < tc) ? (sorted_ts[off + m0 + a_r] >> 3) : 0u;

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = 0; g < 32u; ++g) {
        uint k0 = g << 6;
        if (a_r < tc) {
            device const float4* xp = (device const float4*)(X + my_tok * 2048u + k0 + a_c);
            *(threadgroup half4*)(&As[a_r][a_c + 0]) = half4(xp[0]);
            *(threadgroup half4*)(&As[a_r][a_c + 4]) = half4(xp[1]);
        } else {
            *(threadgroup half4*)(&As[a_r][a_c + 0]) = half4(0.0h);
            *(threadgroup half4*)(&As[a_r][a_c + 4]) = half4(0.0h);
        }
        uint wo = gu_row * 384u + g * 12u + b_ch * 3u;
        half sc = half(float(S_gu[gu_row * 32u + g])), bi = half(float(B_gu[gu_row * 32u + g]));
        dequant16_q6_to_h16(W_gu[wo], W_gu[wo + 1u], W_gu[wo + 2u], sc, bi, &Bs[b_r][b_ch << 4]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a, b;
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
    if (r < tc) {
        uint ts = sorted_ts[off + m0 + r];
        moe_mid[ts * 512u + (row0 + c)] = silu_f(Cs[r][c * 2u]) * Cs[r][c * 2u + 1u];
    }
}

// 10j. Grouped Batched Q6_g64 MoE Down + Weighted Atomic HC Inject for 2<=T<=16 (load-balanced tiles of 8!)
kernel void moe_down_grouped_q6(
    device const uint* W_down [[buffer(0)]],
    device const bfloat* S_down [[buffer(1)]],
    device const bfloat* B_down [[buffer(2)]],
    device const float* moe_mid [[buffer(3)]],
    device const float* topk_w [[buffer(4)]],
    device const uint* work_tiles [[buffer(5)]],
    device const uint* num_tiles [[buffer(6)]],
    device const uint* exp_offset [[buffer(7)]],
    device const uint* exp_count [[buffer(8)]],
    device const uint* sorted_ts [[buffer(9)]],
    device const float4* inj_gate [[buffer(10)]],
    device float* partial [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    if (tg.y >= num_tiles[0]) return;
    uint tile = work_tiles[tg.y];
    uint exp_id = tile & 0xFFu;
    uint m0 = (tile >> 8) * 8u;
    uint off = exp_offset[exp_id];
    uint cnt = exp_count[exp_id];
    uint tc = min(8u, cnt - m0);
    uint n0 = tg.x * 16u;

    // An expert with nine routes gets tiles of eight and one. Atomic
    // grouping may put any token last. Use the same MMA precision for
    // both tiles and reserve the scalar path for true singleton experts.
    if (cnt == 1u) {
        uint ts = sorted_ts[off + m0];
        uint tok = ts >> 3;
        float sw = topk_w[ts];
        uint lane = tid & 31u;
        uint g6 = lane >> 2;
        device const float* xm = moe_mid + ts * 512u + lane * 16u;
        float4 x0 = *(device const float4*)(xm), x1 = *(device const float4*)(xm+4);
        float4 x2 = *(device const float4*)(xm+8), x3 = *(device const float4*)(xm+12);
        float xs = (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+(x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);
        float4 ig = inj_gate[tok] * sw;
        uint hb = tok * 8192u;
        for (uint ri = 0; ri < 8u; ++ri) {
            uint row = n0 + sg * 8u + ri;
            uint rg = exp_id * 2048u + row;
            uint wo = rg * 96u + lane * 3u;
            float d = dot16_q6(W_down[wo], W_down[wo+1u], W_down[wo+2u], x0, x1, x2, x3) * float(S_down[rg*8u+g6]) + xs * float(B_down[rg*8u+g6]);
            d = simd_sum(d);
            if (lane == 0u) {
                partial[ts*2048u+row] = d * sw;
            }
        }
        return;
    }

    threadgroup half As[8][64];
    threadgroup half Bs[16][64];
    uint a_r = tid >> 3, a_c = (tid & 7u) << 3;
    uint b_r = tid >> 2, b_ch = tid & 3u;
    uint rg = exp_id * 2048u + n0 + b_r;
    uint my_ts = (a_r < tc) ? sorted_ts[off + m0 + a_r] : 0u;

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = 0; g < 8u; ++g) {
        uint k0 = g << 6;
        if (a_r < tc) {
            device const float4* xp = (device const float4*)(moe_mid + my_ts * 512u + k0 + a_c);
            *(threadgroup half4*)(&As[a_r][a_c + 0]) = half4(xp[0]);
            *(threadgroup half4*)(&As[a_r][a_c + 4]) = half4(xp[1]);
        } else {
            *(threadgroup half4*)(&As[a_r][a_c + 0]) = half4(0.0h);
            *(threadgroup half4*)(&As[a_r][a_c + 4]) = half4(0.0h);
        }
        uint wo = rg * 96u + g * 12u + b_ch * 3u;
        half sc = half(float(S_down[rg * 8u + g])), bi = half(float(B_down[rg * 8u + g]));
        dequant16_q6_to_h16(W_down[wo], W_down[wo + 1u], W_down[wo + 2u], sc, bi, &Bs[b_r][b_ch << 4]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a, b;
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
        if (r < tc) {
            uint ts = sorted_ts[off + m0 + r];
            uint tok = ts >> 3;
            float d = Cs[r][c] * topk_w[ts];
            float4 ig = inj_gate[tok];
            uint row = n0 + c, hb = tok * 8192u;
            partial[ts*2048u+row] = d;
        }
    }
}

// 10k. Multi-Token (T_out <= 8) Single-Pass LM Head Q8_g64 + Per-Token Argmax Stage 1!
//      Reads the 540 MB lm_head ONCE for all T_out tokens! (~1.4 ms for T_out=8 vs 8.6 ms!)
//      Each TG processes 64 vocab rows (4 blocks of 16 via m8_n16 MMA) -> Grid: (3880, 1, 1), TG: (64, 1, 1)
kernel void lm_head_q8_g64_m8_argmax_stage1(
    device const uint4* W [[buffer(0)]],        // [V, 128] uint4
    device const bfloat* S [[buffer(1)]],       // [V, 32]
    device const bfloat* B [[buffer(2)]],       // [V, 32]
    device const float* X [[buffer(3)]],        // [T_out, 2048]
    device float* part_val [[buffer(4)]],       // [T_out, num_tgs]
    device int* part_idx [[buffer(5)]],         // [T_out, num_tgs]
    constant uint& V [[buffer(6)]],
    constant uint& num_tgs [[buffer(7)]],
    constant uint& T_out [[buffer(8)]],         // 1..8
    device float* logits [[buffer(9)]],
    constant uint& write_logits [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg_x [[threadgroup_position_in_grid]]
) {
    threadgroup half As[8][64];
    threadgroup half Bs[16][64];
    threadgroup float Cs[8][16];
    threadgroup float best_v[8][16];
    threadgroup int   best_i[8][16];

    for (uint i = tid; i < 128u; i += 64u) {
        best_v[i >> 4][i & 15u] = -3.4028234e38f;
        best_i[i >> 4][i & 15u] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint a_r = tid >> 3, a_c = (tid & 7u) << 3;
    uint b_r = tid >> 2, b_c = (tid & 3u) << 4;

    uint base_v = tg_x * 64u;
    for (uint blk = 0; blk < 4u; ++blk) {
        uint n0 = base_v + blk * 16u;
        if (n0 >= V) break;
        uint gn = n0 + b_r;
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint g = 0; g < 32u; ++g) {
            uint k0 = g << 6;
            if (a_r < T_out) {
                device const float4* xp = (device const float4*)(X + a_r * 2048u + k0 + a_c);
                *(threadgroup half4*)(&As[a_r][a_c + 0]) = half4(xp[0]);
                *(threadgroup half4*)(&As[a_r][a_c + 4]) = half4(xp[1]);
            } else {
                *(threadgroup half4*)(&As[a_r][a_c + 0]) = half4(0.0h);
                *(threadgroup half4*)(&As[a_r][a_c + 4]) = half4(0.0h);
            }
            if (gn < V) {
                uint4 w = W[gn * 128u + (g << 2) + (tid & 3u)];
                float sc = float(S[gn * 32u + g]), bi = float(B[gn * 32u + g]);
                *(threadgroup half4*)(&Bs[b_r][b_c + 0])  = half4(float4(as_type<uchar4>(w.x)) * sc + bi);
                *(threadgroup half4*)(&Bs[b_r][b_c + 4])  = half4(float4(as_type<uchar4>(w.y)) * sc + bi);
                *(threadgroup half4*)(&Bs[b_r][b_c + 8])  = half4(float4(as_type<uchar4>(w.z)) * sc + bi);
                *(threadgroup half4*)(&Bs[b_r][b_c + 12]) = half4(float4(as_type<uchar4>(w.w)) * sc + bi);
            } else {
                *(threadgroup half4*)(&Bs[b_r][b_c + 0])  = half4(0.0h);
                *(threadgroup half4*)(&Bs[b_r][b_c + 4])  = half4(0.0h);
                *(threadgroup half4*)(&Bs[b_r][b_c + 8])  = half4(0.0h);
                *(threadgroup half4*)(&Bs[b_r][b_c + 12]) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0; ks < 64u; ks += 8u) {
                simdgroup_half8x8 a, b;
                simdgroup_load(a, &As[0][ks], 64);
                simdgroup_load(b, &Bs[sg * 8u][ks], 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc, &Cs[0][sg * 8u], 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 128u; i += 64u) {
            uint r = i >> 4, c = i & 15u;
            if (r < T_out && (n0 + c) < V) {
                float value = Cs[r][c];
                if (write_logits) logits[r * V + n0 + c] = value;
                if (value > best_v[r][c]) {
                    best_v[r][c] = value;
                    best_i[r][c] = int(n0 + c);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reduce 16 cols per token (threads 0..7 -> 1 thread per token!)
    if (tid < T_out) {
        float bv = best_v[tid][0];
        int bi = best_i[tid][0];
        for (uint c = 1u; c < 16u; ++c) {
            if (best_v[tid][c] > bv) { bv = best_v[tid][c]; bi = best_i[tid][c]; }
        }
        part_val[tid * num_tgs + tg_x] = bv;
        part_idx[tid * num_tgs + tg_x] = bi;
    }
}

// ============================================================================
// 10l. Split-K=8 Q8_g64 M=8 GEMM for hc_down_inj [260/256, 8192] (2<=T<=16!)
//      Grid: ((N+15)/16, 8, (T+7)/8) -> 136 TGs for N=260! Writes part[(t*8+k_sp)*N + col]
//      Slashes T=8 hc_down_inj from 9.40 ms -> ~0.7 ms!!
// ============================================================================
kernel void hc_down_inj_m8_split8(
    device const uint4* W [[buffer(0)]],
    device const bfloat* S [[buffer(1)]],
    device const bfloat* B [[buffer(2)]],
    device const float* X [[buffer(3)]],     // [T, 8192]
    device float* part [[buffer(4)]],        // [T, 8, 260]
    constant uint& N [[buffer(5)]],          // 260 or 256
    constant uint& T [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]] // x: n_tile, y: k_split(0..7), z: m_tile
) {
    uint n0 = tg.x * 16u;
    uint m0 = tg.z * 8u;
    if (n0 >= N || m0 >= T) return;

    threadgroup half As[8][64];
    threadgroup half Bs[16][64];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_r = tid >> 3, a_c = (tid & 7u) << 3;
    uint b_r = tid >> 2, b_c = (tid & 3u) << 4;
    uint gm = m0 + a_r, gn = n0 + b_r;
    uint g_start = tg.y * 16u; // 128 groups / 8 splits = 16 groups per split!

    for (uint gi = 0; gi < 16u; ++gi) {
        uint g = g_start + gi;
        uint k0 = g << 6;
        if (gm < T) {
            device const float4* xp = (device const float4*)(X + gm * 8192u + k0 + a_c);
            *(threadgroup half4*)(&As[a_r][a_c + 0]) = half4(xp[0]);
            *(threadgroup half4*)(&As[a_r][a_c + 4]) = half4(xp[1]);
        } else {
            *(threadgroup half4*)(&As[a_r][a_c + 0]) = half4(0.0h);
            *(threadgroup half4*)(&As[a_r][a_c + 4]) = half4(0.0h);
        }
        if (gn < N) {
            uint4 w = W[gn * 512u + (g << 2) + (tid & 3u)];
            float sc = float(S[gn * 128u + g]), bi = float(B[gn * 128u + g]);
            *(threadgroup half4*)(&Bs[b_r][b_c + 0])  = half4(float4(as_type<uchar4>(w.x)) * sc + bi);
            *(threadgroup half4*)(&Bs[b_r][b_c + 4])  = half4(float4(as_type<uchar4>(w.y)) * sc + bi);
            *(threadgroup half4*)(&Bs[b_r][b_c + 8])  = half4(float4(as_type<uchar4>(w.z)) * sc + bi);
            *(threadgroup half4*)(&Bs[b_r][b_c + 12]) = half4(float4(as_type<uchar4>(w.w)) * sc + bi);
        } else {
            *(threadgroup half4*)(&Bs[b_r][b_c + 0])  = half4(0.0h);
            *(threadgroup half4*)(&Bs[b_r][b_c + 4])  = half4(0.0h);
            *(threadgroup half4*)(&Bs[b_r][b_c + 8])  = half4(0.0h);
            *(threadgroup half4*)(&Bs[b_r][b_c + 12]) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a, b;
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
        if (m0 + r < T && n0 + c < N) part[((m0 + r) * 8u + tg.y) * 260u + (n0 + c)] = Cs[r][c];
    }
}

// 10m. HC Up + Mix for 2<=T<=16 reading 8-split part[T, 8, 260]!
kernel void hc_up_mix_m8_s8(
    device const uint4* W_up [[buffer(0)]],
    device const bfloat* S_up [[buffer(1)]],
    device const bfloat* B_up [[buffer(2)]],
    device const float* part [[buffer(3)]],      // [T, 8, 260]
    device const float* normed [[buffer(4)]],    // [T, 4, 2048]
    device float* out_mixed [[buffer(5)]],       // [T, 2048]
    device float4* inj_gate [[buffer(6)]],       // [T] float4
    constant uint& T [[buffer(7)]],
    constant uint& has_inj [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    uint d0 = tg.x * 4u, n0 = tg.x * 16u, m0 = tg.y * 8u;
    if (m0 >= T) return;

    if (has_inj && tg.x == 0u && tid < 8u && (m0 + tid) < T) {
        uint t = m0 + tid;
        device const float* pt = part + t * 2080u;
        float4 si = float4(0.0f);
        for (uint sp = 0; sp < 8u; ++sp) si += *(device const float4*)(pt + sp * 260u + 256u);
        inj_gate[t] = float4(2.0f * sigmoid_f(si.x * 0.25f), 2.0f * sigmoid_f(si.y * 0.25f),
                             2.0f * sigmoid_f(si.z * 0.25f), 2.0f * sigmoid_f(si.w * 0.25f));
    }

    threadgroup half As[8][64];
    threadgroup half Bs[16][64];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_r = tid >> 3, a_c = (tid & 7u) << 3;
    uint b_r = tid >> 2, b_c = (tid & 3u) << 4;
    uint gm = m0 + a_r, gn = n0 + b_r;

    for (uint g = 0; g < 4u; ++g) {
        uint k0 = g << 6;
        if (gm < T) {
            device const float* pt = part + gm * 2080u + k0 + a_c;
            float4 s0 = float4(0.0f), s1 = float4(0.0f);
            for (uint sp = 0; sp < 8u; ++sp) {
                s0 += *(device const float4*)(pt + sp * 260u);
                s1 += *(device const float4*)(pt + sp * 260u + 4u);
            }
            *(threadgroup half4*)(&As[a_r][a_c + 0]) = half4(float4(silu_f(s0.x*0.25f), silu_f(s0.y*0.25f), silu_f(s0.z*0.25f), silu_f(s0.w*0.25f)));
            *(threadgroup half4*)(&As[a_r][a_c + 4]) = half4(float4(silu_f(s1.x*0.25f), silu_f(s1.y*0.25f), silu_f(s1.z*0.25f), silu_f(s1.w*0.25f)));
        } else {
            *(threadgroup half4*)(&As[a_r][a_c + 0]) = half4(0.0h);
            *(threadgroup half4*)(&As[a_r][a_c + 4]) = half4(0.0h);
        }
        uint4 w = W_up[gn * 16u + (g << 2) + (tid & 3u)];
        float sc = float(S_up[gn * 4u + g]), bi = float(B_up[gn * 4u + g]);
        *(threadgroup half4*)(&Bs[b_r][b_c + 0])  = half4(float4(as_type<uchar4>(w.x)) * sc + bi);
        *(threadgroup half4*)(&Bs[b_r][b_c + 4])  = half4(float4(as_type<uchar4>(w.y)) * sc + bi);
        *(threadgroup half4*)(&Bs[b_r][b_c + 8])  = half4(float4(as_type<uchar4>(w.z)) * sc + bi);
        *(threadgroup half4*)(&Bs[b_r][b_c + 12]) = half4(float4(as_type<uchar4>(w.w)) * sc + bi);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a, b;
            simdgroup_load(a, &As[0][ks], 64);
            simdgroup_load(b, &Bs[sg * 8u][ks], 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float Cs[8][16];
    simdgroup_store(acc, &Cs[0][sg * 8u], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        uint r = tid >> 2, di = tid & 3u, t = m0 + r;
        if (t < T) {
            uint d = d0 + di, nb = t * 8192u + d;
            float v = sigmoid_f(Cs[r][di * 4u + 0u]) * normed[nb] +
                      sigmoid_f(Cs[r][di * 4u + 1u]) * normed[nb + 2048u] +
                      sigmoid_f(Cs[r][di * 4u + 2u]) * normed[nb + 4096u] +
                      sigmoid_f(Cs[r][di * 4u + 3u]) * normed[nb + 6144u];
            out_mixed[t * 2048u + d] = 0.25f * v;
        }
    }
}

// 10n. Split-K=4 Out Proj [2048, 4096] + ordered reduction for 2<=T<=16 (512 TGs -> ~400 GB/s!)
//      Grid: (128, 4, (T+7)/8), TG: (64, 1, 1)
kernel void q8_g64_out_hc_inject_m8_s4(
    device const uint4* W [[buffer(0)]], device const bfloat* S [[buffer(1)]], device const bfloat* B [[buffer(2)]],
    device const float* X [[buffer(3)]], device const float4* inj_gate [[buffer(4)]], device float* partial [[buffer(5)]],
    constant uint& T [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]
) {
    uint n0 = tg.x * 16u, m0 = tg.z * 8u;
    if (m0 >= T) return;
    threadgroup half As[8][64];
    threadgroup half Bs[16][64];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint a_r = tid >> 3, a_c = (tid & 7u) << 3;
    uint b_r = tid >> 2, b_c = (tid & 3u) << 4;
    uint gm = m0 + a_r, gn = n0 + b_r;
    uint g_start = tg.y * 16u;

    for (uint gi = 0; gi < 16u; ++gi) {
        uint g = g_start + gi, k0 = g << 6;
        if (gm < T) {
            device const float4* xp = (device const float4*)(X + gm * 4096u + k0 + a_c);
            *(threadgroup half4*)(&As[a_r][a_c + 0]) = half4(xp[0]);
            *(threadgroup half4*)(&As[a_r][a_c + 4]) = half4(xp[1]);
        } else {
            *(threadgroup half4*)(&As[a_r][a_c + 0]) = half4(0.0h);
            *(threadgroup half4*)(&As[a_r][a_c + 4]) = half4(0.0h);
        }
        uint4 w = W[gn * 256u + (g << 2) + (tid & 3u)];
        float sc = float(S[gn * 64u + g]), bi = float(B[gn * 64u + g]);
        *(threadgroup half4*)(&Bs[b_r][b_c + 0])  = half4(float4(as_type<uchar4>(w.x)) * sc + bi);
        *(threadgroup half4*)(&Bs[b_r][b_c + 4])  = half4(float4(as_type<uchar4>(w.y)) * sc + bi);
        *(threadgroup half4*)(&Bs[b_r][b_c + 8])  = half4(float4(as_type<uchar4>(w.z)) * sc + bi);
        *(threadgroup half4*)(&Bs[b_r][b_c + 12]) = half4(float4(as_type<uchar4>(w.w)) * sc + bi);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a, b;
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
        uint r = i >> 4, c = i & 15u, t = m0 + r;
        if (t < T) {
            float v = Cs[r][c];
            partial[(t*4u+tg.y)*2048u+n0+c]=v;
        }
    }
}

// 10o. Split-K=4 BF16 Router + Shared Gate for 2<=T<=16 (68 TGs -> 4x faster router!)
//      Writes router_part[(t*4 + k_sp)*256 + col], consumed by moe_softmax_topk8_fast!
//      Grid: (17, 4, (T+7)/8), TG: (64, 1, 1)
kernel void moe_router_m8_s4(
    device const uint4* W_gate [[buffer(0)]],
    device const uint4* W_sh_gate [[buffer(1)]], device const bfloat* S_sh_gate [[buffer(2)]], device const bfloat* B_sh_gate [[buffer(3)]],
    device const float* X [[buffer(4)]], device float* router_part [[buffer(5)]], device float* sh_scale [[buffer(6)]],
    constant uint& T [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]
) {
    uint m0 = tg.z * 8u;
    if (m0 >= T) return;
    if (tg.x == 16u) {
        if (tg.y == 0u && sg == 0u) {
            uint lane = tid, g_in = lane >> 2, u4 = lane & 3u, t_cnt = min(8u, T - m0);
            float sacc[8] = {0,0,0,0,0,0,0,0};
            for (uint s = 0; s < 4u; ++s) {
                uint g = s * 8u + g_in, ko = (g << 6) + (u4 << 4);
                uint4 w = W_sh_gate[(g << 2) + u4];
                float sc = float(S_sh_gate[g]), bi = float(B_sh_gate[g]);
                float4 wf0 = float4(as_type<uchar4>(w.x))*sc+bi, wf1 = float4(as_type<uchar4>(w.y))*sc+bi;
                float4 wf2 = float4(as_type<uchar4>(w.z))*sc+bi, wf3 = float4(as_type<uchar4>(w.w))*sc+bi;
                for (uint ti = 0; ti < t_cnt; ++ti) {
                    device const float* xt = X + (m0 + ti) * 2048u + ko;
                    sacc[ti] += dot(wf0, *(device const float4*)(xt)) + dot(wf1, *(device const float4*)(xt+4)) +
                                dot(wf2, *(device const float4*)(xt+8)) + dot(wf3, *(device const float4*)(xt+12));
                }
            }
            for (uint ti = 0; ti < t_cnt; ++ti) {
                float v = simd_sum(sacc[ti]);
                if (lane == 0u) sh_scale[m0 + ti] = sigmoid_f(v);
            }
        }
        return;
    }
    uint n0 = tg.x * 16u;
    threadgroup half As[8][32];
    threadgroup half Bs[16][32];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint a_r = tid >> 3, a_c = (tid & 7u) << 2;
    uint b_r = tid >> 2, b_c = (tid & 3u) << 3;
    uint gm = m0 + a_r, gn = n0 + b_r;
    uint k_start = tg.y * 512u; // 2048 / 4 = 512 per split!
    for (uint ki = 0; ki < 512u; ki += 32u) {
        uint k0 = k_start + ki;
        if (gm < T) *(threadgroup half4*)(&As[a_r][a_c]) = half4(*(device const float4*)(X + gm * 2048u + k0 + a_c));
        else        *(threadgroup half4*)(&As[a_r][a_c]) = half4(0.0h);
        uint4 w = W_gate[gn * 256u + ((k0 + b_c) >> 3)];
        *(threadgroup half4*)(&Bs[b_r][b_c + 0]) = half4(float4(as_type<bfloat4>(w.xy)));
        *(threadgroup half4*)(&Bs[b_r][b_c + 4]) = half4(float4(as_type<bfloat4>(w.zw)));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a, b;
            simdgroup_load(a, &As[0][ks], 32);
            simdgroup_load(b, &Bs[sg * 8u][ks], 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float Cs[8][16];
    simdgroup_store(acc, &Cs[0][sg * 8u], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 128u; i += 64u) {
        uint r = i >> 4, c = i & 15u;
        if (m0 + r < T) router_part[((m0 + r) * 4u + tg.y) * 256u + (n0 + c)] = Cs[r][c];
    }
}

// ============================================================================
// 11. PREFILL (T >= 17) HIGH-OCCUPANCY BM=32/64 MMA KERNELS!
// ============================================================================

// 11a. Prefill hc_down_inj [260/256, 8192]: BM=32, BN=32, BK=64 (144 TGs at T=512 vs 40!)
//      Grid: ((N+31)/32, (T+31)/32, 1), TG: (128, 1, 1)
// 11a. 14+ TFLOPS Steel Prefill Q8_g64 GEMM (FP32 X): BM=32, BN=32, BK=32, 64t, padded [40]!
//      2 sg/TG -> acc[2][4]=8 acc, 5 KB union SMEM -> 6 TGs/core, g-hoisted scale/bias, zero bank conflicts!
//      Grid: ((N+31)/32, (T+31)/32, 1), TG: (64, 1, 1)
kernel void q8_g64_gemm_m32_n32(
    device const uint4* W [[buffer(0)]], device const bfloat* S [[buffer(1)]], device const bfloat* B [[buffer(2)]],
    device const float* X [[buffer(3)]], device float* Y [[buffer(4)]],
    constant uint& N [[buffer(5)]], constant uint& K [[buffer(6)]], constant uint& T [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    uint n0 = tg.x * 32u, m0 = tg.y * 32u;
    if (n0 >= N || m0 >= T) return;
    threadgroup union { struct { half As[32][40]; half Bs[32][40]; } ab; float Cs[32][32]; } smem;
    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint k_groups = K >> 6, row_u4 = K >> 4;
    uint r = tid >> 1, c = (tid & 1u) << 4;
    uint gm = m0 + r, gn = n0 + r;

    for (uint g = 0; g < k_groups; ++g) {
        uint k0 = g << 6;
        half sc = (gn < N) ? half(float(S[gn * k_groups + g])) : 0.0h;
        half bi = (gn < N) ? half(float(B[gn * k_groups + g])) : 0.0h;
        #pragma unroll
        for (uint hk = 0; hk < 2u; ++hk) {
            uint kk = k0 + (hk << 5);
            if (gm < T) {
                device const float4* xp = (device const float4*)(X + gm * K + kk + c);
                *(threadgroup half4*)(&smem.ab.As[r][c + 0])  = half4(xp[0]);
                *(threadgroup half4*)(&smem.ab.As[r][c + 4])  = half4(xp[1]);
                *(threadgroup half4*)(&smem.ab.As[r][c + 8])  = half4(xp[2]);
                *(threadgroup half4*)(&smem.ab.As[r][c + 12]) = half4(xp[3]);
            } else {
                *(threadgroup uint4*)(&smem.ab.As[r][c + 0]) = uint4(0u);
                *(threadgroup uint4*)(&smem.ab.As[r][c + 8]) = uint4(0u);
            }
            if (gn < N) {
                uint4 w = W[gn * row_u4 + ((kk + c) >> 4)];
                *(threadgroup half4*)(&smem.ab.Bs[r][c + 0])  = half4(as_type<uchar4>(w.x)) * sc + bi;
                *(threadgroup half4*)(&smem.ab.Bs[r][c + 4])  = half4(as_type<uchar4>(w.y)) * sc + bi;
                *(threadgroup half4*)(&smem.ab.Bs[r][c + 8])  = half4(as_type<uchar4>(w.z)) * sc + bi;
                *(threadgroup half4*)(&smem.ab.Bs[r][c + 12]) = half4(as_type<uchar4>(w.w)) * sc + bi;
            } else {
                *(threadgroup uint4*)(&smem.ab.Bs[r][c + 0]) = uint4(0u);
                *(threadgroup uint4*)(&smem.ab.Bs[r][c + 8]) = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a0, a1, b[4];
                simdgroup_load(a0, &smem.ab.As[sg * 16u + 0u][ks], 40);
                simdgroup_load(a1, &smem.ab.As[sg * 16u + 8u][ks], 40);
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) simdgroup_load(b[j], &smem.ab.Bs[j * 8u][ks], 40, ulong2(0, 0), true);
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[0][j], a0, b[j], acc[0][j]);
                    simdgroup_multiply_accumulate(acc[1][j], a1, b[j], acc[1][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (m0 + 32u <= T && n0 + 32u <= N) {
        #pragma unroll
        for (uint i = 0; i < 2u; ++i)
            #pragma unroll
            for (uint j = 0; j < 4u; ++j)
                simdgroup_store(acc[i][j], Y + (m0 + sg * 16u + i * 8u) * N + (n0 + j * 8u), N);
    } else {
        #pragma unroll
        for (uint i = 0; i < 2u; ++i)
            #pragma unroll
            for (uint j = 0; j < 4u; ++j)
                simdgroup_store(acc[i][j], &smem.Cs[sg * 16u + i * 8u][j * 8u], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 1024u; i += 64u) {
            uint rr = i >> 5, cc = i & 31u;
            if (m0 + rr < T && n0 + cc < N) Y[(m0 + rr) * N + (n0 + cc)] = smem.Cs[rr][cc];
        }
    }
}

// 11a2. 14+ TFLOPS Steel Prefill Q8_g64 GEMM (FP16 X, hoisted hi_prec for a/b rows >= 12288)!
//       BM=32, BN=32, BK=32, 64t, padded [40], 5 KB union SMEM -> 6 TGs/core!
//       Grid: ((N+31)/32, (T+31)/32, 1), TG: (64, 1, 1)
kernel void q8_g64_gemm_m32_n32_f16(
    device const uint4* W [[buffer(0)]], device const bfloat* S [[buffer(1)]], device const bfloat* B [[buffer(2)]],
    device const uint4* X [[buffer(3)]], device float* Y [[buffer(4)]],
    constant uint& N [[buffer(5)]], constant uint& K [[buffer(6)]], constant uint& T [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    uint n0 = tg.x * 32u, m0 = tg.y * 32u;
    if (n0 >= N || m0 >= T) return;
    threadgroup union { struct { half As[32][40]; half Bs[32][40]; } ab; float Cs[32][32]; } smem;
    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint k_groups = K >> 6, row_u4 = K >> 4, x_u4 = K >> 3;
    uint r = tid >> 1, c = (tid & 1u) << 4;
    uint gm = m0 + r, gn = n0 + r;
    bool hi_prec = (n0 >= 12288u);

    for (uint g = 0; g < k_groups; ++g) {
        uint k0 = g << 6;
        float fsc = (gn < N) ? float(S[gn * k_groups + g]) : 0.0f;
        float fbi = (gn < N) ? float(B[gn * k_groups + g]) : 0.0f;
        half sc = half(fsc), bi = half(fbi);
        #pragma unroll
        for (uint hk = 0; hk < 2u; ++hk) {
            uint kk = k0 + (hk << 5);
            if (gm < T) {
                uint xo = gm * x_u4 + ((kk + c) >> 3);
                *(threadgroup uint4*)(&smem.ab.As[r][c + 0]) = X[xo];
                *(threadgroup uint4*)(&smem.ab.As[r][c + 8]) = X[xo + 1u];
            } else {
                *(threadgroup uint4*)(&smem.ab.As[r][c + 0]) = uint4(0u);
                *(threadgroup uint4*)(&smem.ab.As[r][c + 8]) = uint4(0u);
            }
            if (gn < N) {
                uint4 w = W[gn * row_u4 + ((kk + c) >> 4)];
                if (!hi_prec) {
                    *(threadgroup half4*)(&smem.ab.Bs[r][c + 0])  = half4(as_type<uchar4>(w.x)) * sc + bi;
                    *(threadgroup half4*)(&smem.ab.Bs[r][c + 4])  = half4(as_type<uchar4>(w.y)) * sc + bi;
                    *(threadgroup half4*)(&smem.ab.Bs[r][c + 8])  = half4(as_type<uchar4>(w.z)) * sc + bi;
                    *(threadgroup half4*)(&smem.ab.Bs[r][c + 12]) = half4(as_type<uchar4>(w.w)) * sc + bi;
                } else {
                    *(threadgroup half4*)(&smem.ab.Bs[r][c + 0])  = half4(float4(as_type<uchar4>(w.x)) * fsc + fbi);
                    *(threadgroup half4*)(&smem.ab.Bs[r][c + 4])  = half4(float4(as_type<uchar4>(w.y)) * fsc + fbi);
                    *(threadgroup half4*)(&smem.ab.Bs[r][c + 8])  = half4(float4(as_type<uchar4>(w.z)) * fsc + fbi);
                    *(threadgroup half4*)(&smem.ab.Bs[r][c + 12]) = half4(float4(as_type<uchar4>(w.w)) * fsc + fbi);
                }
            } else {
                *(threadgroup uint4*)(&smem.ab.Bs[r][c + 0]) = uint4(0u);
                *(threadgroup uint4*)(&smem.ab.Bs[r][c + 8]) = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a0, a1, b[4];
                simdgroup_load(a0, &smem.ab.As[sg * 16u + 0u][ks], 40);
                simdgroup_load(a1, &smem.ab.As[sg * 16u + 8u][ks], 40);
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) simdgroup_load(b[j], &smem.ab.Bs[j * 8u][ks], 40, ulong2(0, 0), true);
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[0][j], a0, b[j], acc[0][j]);
                    simdgroup_multiply_accumulate(acc[1][j], a1, b[j], acc[1][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (m0 + 32u <= T && n0 + 32u <= N) {
        #pragma unroll
        for (uint i = 0; i < 2u; ++i)
            #pragma unroll
            for (uint j = 0; j < 4u; ++j)
                simdgroup_store(acc[i][j], Y + (m0 + sg * 16u + i * 8u) * N + (n0 + j * 8u), N);
    } else {
        #pragma unroll
        for (uint i = 0; i < 2u; ++i)
            #pragma unroll
            for (uint j = 0; j < 4u; ++j)
                simdgroup_store(acc[i][j], &smem.Cs[sg * 16u + i * 8u][j * 8u], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 1024u; idx += 64u) {
            uint rr = idx >> 5, cc = idx & 31u;
            if (m0 + rr < T && n0 + cc < N) Y[(m0 + rr) * N + (n0 + cc)] = smem.Cs[rr][cc];
        }
    }
}

// 11a3. Prefill Out Proj + Vectorized float4 HC Inject (N=2048, K=4096, FP16 X): BM=32, BN=32, BK=32, 64t!
//       Grid: (64, (T+31)/32, 1), TG: (64, 1, 1) -> 20% faster than m64 FP32!
kernel void q8_g64_out_hc_inject_m32_f16(
    device const uint4* W [[buffer(0)]], device const bfloat* S [[buffer(1)]], device const bfloat* B [[buffer(2)]],
    device const uint4* X [[buffer(3)]], device const float4* inj_gate [[buffer(4)]], device float4* H4 [[buffer(5)]],
    constant uint& T [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    uint n0 = tg.x * 32u, m0 = tg.y * 32u;
    if (m0 >= T) return;
    threadgroup union { struct { half As[32][40]; half Bs[32][40]; } ab; float Cs[32][32]; } smem;
    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint r = tid >> 1, c = (tid & 1u) << 4;
    uint gm = m0 + r, gn = n0 + r;
    for (uint g = 0u; g < 64u; ++g) {
        uint k0 = g << 6;
        half sc = half(float(S[gn * 64u + g])), bi = half(float(B[gn * 64u + g]));
        #pragma unroll
        for (uint hk = 0u; hk < 2u; ++hk) {
            uint kk = k0 + (hk << 5);
            if (gm < T) {
                uint xo = gm * 512u + ((kk + c) >> 3);
                *(threadgroup uint4*)(&smem.ab.As[r][c + 0]) = X[xo];
                *(threadgroup uint4*)(&smem.ab.As[r][c + 8]) = X[xo + 1u];
            } else {
                *(threadgroup uint4*)(&smem.ab.As[r][c + 0]) = uint4(0u);
                *(threadgroup uint4*)(&smem.ab.As[r][c + 8]) = uint4(0u);
            }
            uint4 w = W[gn * 256u + ((kk + c) >> 4)];
            *(threadgroup half4*)(&smem.ab.Bs[r][c + 0])  = half4(as_type<uchar4>(w.x)) * sc + bi;
            *(threadgroup half4*)(&smem.ab.Bs[r][c + 4])  = half4(as_type<uchar4>(w.y)) * sc + bi;
            *(threadgroup half4*)(&smem.ab.Bs[r][c + 8])  = half4(as_type<uchar4>(w.z)) * sc + bi;
            *(threadgroup half4*)(&smem.ab.Bs[r][c + 12]) = half4(as_type<uchar4>(w.w)) * sc + bi;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a0, a1, b[4];
                simdgroup_load(a0, &smem.ab.As[sg * 16u + 0u][ks], 40);
                simdgroup_load(a1, &smem.ab.As[sg * 16u + 8u][ks], 40);
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) simdgroup_load(b[j], &smem.ab.Bs[j * 8u][ks], 40, ulong2(0, 0), true);
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[0][j], a0, b[j], acc[0][j]);
                    simdgroup_multiply_accumulate(acc[1][j], a1, b[j], acc[1][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            simdgroup_store(acc[i][j], &smem.Cs[sg * 16u + i * 8u][j * 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gm < T) {
        float4 ig = inj_gate[gm];
        uint hb4 = gm * 2048u + ((n0 + c) >> 2);
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            float4 v = *(threadgroup float4*)(&smem.Cs[r][c + u * 4u]);
            H4[hb4 + u]         += v * ig.x;
            H4[hb4 + 512u + u]  += v * ig.y;
            H4[hb4 + 1024u + u] += v * ig.z;
            H4[hb4 + 1536u + u] += v * ig.w;
        }
    }
}

// 11b. Prefill HC Up + Mix (BM=64, BN=64 = 16 dims x 4 streams, BK=32 -> 128 x (T/64) TGs!)
//      Grid: (128, (T+63)/64, 1), TG: (128, 1, 1)
kernel void hc_up_mix_m64_n64(
    device const uint4* W_up [[buffer(0)]], device const bfloat* S_up [[buffer(1)]], device const bfloat* B_up [[buffer(2)]],
    device const float* raw_down [[buffer(3)]], device const float* normed [[buffer(4)]],
    device float* out_mixed [[buffer(5)]], device float4* inj_gate [[buffer(6)]],
    constant uint& T [[buffer(7)]], constant uint& N_down [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    uint d0 = tg.x * 16u, n0 = tg.x * 64u, m0 = tg.y * 64u;
    if (m0 >= T) return;

    if (N_down == 260u && tg.x == 0u && tid < 64u && (m0 + tid) < T) {
        uint t = m0 + tid;
        device const float* ir = raw_down + t * 260u + 256u;
        inj_gate[t] = float4(2.0f * sigmoid_f(ir[0] * 0.25f), 2.0f * sigmoid_f(ir[1] * 0.25f),
                             2.0f * sigmoid_f(ir[2] * 0.25f), 2.0f * sigmoid_f(ir[3] * 0.25f));
    }

    threadgroup half As[64][32];
    threadgroup half Bs[64][32];
    uint sg_m = sg >> 1, sg_n = sg & 1u;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4u; ++i)
        for (uint j = 0; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_r = tid >> 1, a_c = (tid & 1u) << 4;
    uint b_r = tid >> 1, b_c = (tid & 1u) << 4;
    uint gm = m0 + a_r, gn = n0 + b_r;

    for (uint k0 = 0; k0 < 256u; k0 += 32u) {
        if (gm < T) {
            device const float* rp = raw_down + gm * N_down + k0 + a_c;
            for (uint i = 0; i < 16u; ++i) As[a_r][a_c + i] = half(silu_f(rp[i] * 0.25f));
        } else {
            for (uint i = 0; i < 16u; i += 4u) *(threadgroup half4*)(&As[a_r][a_c + i]) = half4(0.0h);
        }
        uint g = k0 >> 6;
        uint4 w = W_up[gn * 16u + ((k0 + b_c) >> 4)];
        half sc = half(float(S_up[gn * 4u + g])), bi = half(float(B_up[gn * 4u + g]));
        *(threadgroup half4*)(&Bs[b_r][b_c + 0])  = half4(as_type<uchar4>(w.x)) * sc + bi;
        *(threadgroup half4*)(&Bs[b_r][b_c + 4])  = half4(as_type<uchar4>(w.y)) * sc + bi;
        *(threadgroup half4*)(&Bs[b_r][b_c + 8])  = half4(as_type<uchar4>(w.z)) * sc + bi;
        *(threadgroup half4*)(&Bs[b_r][b_c + 12]) = half4(as_type<uchar4>(w.w)) * sc + bi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a[4], b[4];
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
        // 32 tokens x 16 dims = 512 outputs -> 4 outputs/thread!
        for (uint idx = tid; idx < 512u; idx += 128u) {
            uint r = idx >> 4, di = idx & 15u;
            uint t = m0 + hm * 32u + r;
            if (t < T) {
                uint d = d0 + di, nb = t * 8192u + d;
                float v = sigmoid_f(Cs[r][di * 4u + 0u]) * normed[nb] +
                          sigmoid_f(Cs[r][di * 4u + 1u]) * normed[nb + 2048u] +
                          sigmoid_f(Cs[r][di * 4u + 2u]) * normed[nb + 4096u] +
                          sigmoid_f(Cs[r][di * 4u + 3u]) * normed[nb + 6144u];
                out_mixed[t * 2048u + d] = 0.25f * v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 11c. Prefill BF16 Router (BM=64, BN=64, BK=32, 8 KB union smem, FP16 X!) + Shared Gate!
//      Grid: (5, (T+63)/64, 1), TG: (128, 1, 1) -> tg.x 0..3 router, tg.x=4 sh_gate!
kernel void moe_router_m64_n64(
    device const uint4* W_gate [[buffer(0)]],
    device const uint4* W_sh_gate [[buffer(1)]], device const bfloat* S_sh_gate [[buffer(2)]], device const bfloat* B_sh_gate [[buffer(3)]],
    device const uint4* X [[buffer(4)]], device float* router_flat [[buffer(5)]], device float* sh_scale [[buffer(6)]],
    constant uint& T [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    uint m0 = tg.y * 64u;
    if (m0 >= T) return;
    if (tg.x == 4u) {
        device const half* Xh = (device const half*)X;
        uint lane = tid & 31u, g_in = lane >> 2, u4 = lane & 3u;
        uint t_base = m0 + sg * 16u;
        for (uint ti = 0; ti < 16u; ++ti) {
            uint t = t_base + ti;
            if (t >= T) break;
            float sacc = 0.0f;
            for (uint s = 0; s < 4u; ++s) {
                uint g = s * 8u + g_in, ko = (g << 6) + (u4 << 4);
                uint4 w = W_sh_gate[(g << 2) + u4];
                device const half4* xt = (device const half4*)(Xh + t * 2048u + ko);
                float4 x0 = float4(xt[0]), x1 = float4(xt[1]), x2 = float4(xt[2]), x3 = float4(xt[3]);
                float xs = (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+(x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);
                float d = dot(float4(as_type<uchar4>(w.x)), x0)+dot(float4(as_type<uchar4>(w.y)), x1)+
                          dot(float4(as_type<uchar4>(w.z)), x2)+dot(float4(as_type<uchar4>(w.w)), x3);
                sacc += d * float(S_sh_gate[g]) + xs * float(B_sh_gate[g]);
            }
            sacc = simd_sum(sacc);
            if (lane == 0u) sh_scale[t] = sigmoid_f(sacc);
        }
        return;
    }
    uint n0 = tg.x * 64u;
    threadgroup union {
        struct { half As[64][40]; half Bs[64][40]; } ab;
        float Cs[32][64];
    } smem;
    uint sg_m = sg >> 1, sg_n = sg & 1u;
    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4u; ++i)
        #pragma unroll
        for (uint j = 0; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_r = tid >> 1, a_c = (tid & 1u) << 4;
    uint b_r = tid >> 1, b_c = (tid & 1u) << 4;
    uint gm = m0 + a_r, gn = n0 + b_r;

    for (uint k0 = 0; k0 < 2048u; k0 += 32u) {
        if (gm < T) {
            uint x_off = gm * 256u + ((k0 + a_c) >> 3);
            *(threadgroup uint4*)(&smem.ab.As[a_r][a_c + 0]) = X[x_off];
            *(threadgroup uint4*)(&smem.ab.As[a_r][a_c + 8]) = X[x_off + 1u];
        } else {
            *(threadgroup uint4*)(&smem.ab.As[a_r][a_c + 0]) = uint4(0u);
            *(threadgroup uint4*)(&smem.ab.As[a_r][a_c + 8]) = uint4(0u);
        }
        uint4 w0 = W_gate[gn * 256u + ((k0 + b_c) >> 3)];
        uint4 w1 = W_gate[gn * 256u + ((k0 + b_c) >> 3) + 1u];
        *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 0])  = half4(float4(as_type<bfloat4>(w0.xy)));
        *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 4])  = half4(float4(as_type<bfloat4>(w0.zw)));
        *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 8])  = half4(float4(as_type<bfloat4>(w1.xy)));
        *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 12]) = half4(float4(as_type<bfloat4>(w1.zw)));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a[4], b[4];
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) simdgroup_load(a[i], &smem.ab.As[sg_m * 32u + i * 8u][ks], 40);
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) simdgroup_load(b[j], &smem.ab.Bs[sg_n * 32u + j * 8u][ks], 40, ulong2(0, 0), true);
            #pragma unroll
            for (uint i = 0; i < 4u; ++i)
                #pragma unroll
                for (uint j = 0; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint hm = 0; hm < 2u; ++hm) {
        if (sg_m == hm) {
            #pragma unroll
            for (uint i = 0; i < 4u; ++i)
                #pragma unroll
                for (uint j = 0; j < 4u; ++j)
                    simdgroup_store(acc[i][j], &smem.Cs[i * 8u][sg_n * 32u + j * 8u], 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 2048u; idx += 128u) {
            uint r = idx >> 6, c = idx & 63u;
            if (m0 + hm * 32u + r < T) router_flat[(m0 + hm * 32u + r) * 256u + (n0 + c)] = smem.Cs[r][c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 11d. Prefill Shared Expert Gate+Up+SwiGLU (Q8_g128, BM=64, BN=32 pairs, BK=32, padded [40], FP16 X & FP16 sh_mid!)
kernel void shared_gate_up_m64(
    device const uint4* W_gate [[buffer(0)]], device const bfloat* S_gate [[buffer(1)]], device const bfloat* B_gate [[buffer(2)]],
    device const uint4* W_up [[buffer(3)]],   device const bfloat* S_up [[buffer(4)]],   device const bfloat* B_up [[buffer(5)]],
    device const uint4* X [[buffer(6)]],      device half* sh_mid [[buffer(7)]],
    constant uint& T [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    uint n0 = tg.x * 32u, m0 = tg.y * 64u;
    if (m0 >= T) return;
    threadgroup union {
        struct { half As[64][40]; half Bgu[64][40]; } ab;
        float Cgu[2][32][32];
    } smem;
    uint sg_m = sg >> 1;
    uint is_u = sg & 1u;
    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4u; ++i)
        #pragma unroll
        for (uint j = 0; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_r = tid >> 1, a_c = (tid & 1u) << 4;
    bool ld_u = (tid >= 64u);
    uint br = (tid & 63u) >> 1, bc = (tid & 1u) << 4;
    uint b_dst = (ld_u ? 32u : 0u) + br;
    uint gm = m0 + a_r, gn = n0 + br;

    for (uint g128 = 0u; g128 < 16u; ++g128) {
        uint sbi = gn * 16u + g128;
        half sc = !ld_u ? half(float(S_gate[sbi])) : half(float(S_up[sbi]));
        half bi = !ld_u ? half(float(B_gate[sbi])) : half(float(B_up[sbi]));
        #pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            uint k0 = (g128 << 7) + (sub << 5);
            if (gm < T) {
                uint x_off = gm * 256u + ((k0 + a_c) >> 3);
                *(threadgroup uint4*)(&smem.ab.As[a_r][a_c + 0]) = X[x_off];
                *(threadgroup uint4*)(&smem.ab.As[a_r][a_c + 8]) = X[x_off + 1u];
            } else {
                *(threadgroup uint4*)(&smem.ab.As[a_r][a_c + 0]) = uint4(0u);
                *(threadgroup uint4*)(&smem.ab.As[a_r][a_c + 8]) = uint4(0u);
            }
            uint widx = gn * 128u + ((k0 + bc) >> 4);
            uint4 w = !ld_u ? W_gate[widx] : W_up[widx];
            *(threadgroup half4*)(&smem.ab.Bgu[b_dst][bc + 0])  = half4(as_type<uchar4>(w.x)) * sc + bi;
            *(threadgroup half4*)(&smem.ab.Bgu[b_dst][bc + 4])  = half4(as_type<uchar4>(w.y)) * sc + bi;
            *(threadgroup half4*)(&smem.ab.Bgu[b_dst][bc + 8])  = half4(as_type<uchar4>(w.z)) * sc + bi;
            *(threadgroup half4*)(&smem.ab.Bgu[b_dst][bc + 12]) = half4(as_type<uchar4>(w.w)) * sc + bi;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a[4], b[4];
                #pragma unroll
                for (uint i = 0; i < 4u; ++i) simdgroup_load(a[i], &smem.ab.As[sg_m * 32u + i * 8u][ks], 40);
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) simdgroup_load(b[j], &smem.ab.Bgu[is_u * 32u + j * 8u][ks], 40, ulong2(0, 0), true);
                #pragma unroll
                for (uint i = 0; i < 4u; ++i)
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint hm = 0; hm < 2u; ++hm) {
        if (sg_m == hm) {
            #pragma unroll
            for (uint i = 0; i < 4u; ++i)
                #pragma unroll
                for (uint j = 0; j < 4u; ++j)
                    simdgroup_store(acc[i][j], &smem.Cgu[is_u][i * 8u][j * 8u], 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint r = idx >> 5, c = idx & 31u;
            if (m0 + hm * 32u + r < T) sh_mid[(m0 + hm * 32u + r) * 512u + (n0 + c)] = half(silu_f(smem.Cgu[0][r][c]) * smem.Cgu[1][r][c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 11e. Prefill Shared Expert Down + HC Inject (Q8_g128, BM=64, BN=64, BK=32)
kernel void shared_down_hc_inject_m64(
    device const uint4* W [[buffer(0)]], device const bfloat* S [[buffer(1)]], device const bfloat* B [[buffer(2)]],
    device const float* sh_mid [[buffer(3)]], device const float* sh_scale [[buffer(4)]],
    device const float4* inj_gate [[buffer(5)]], device float* H [[buffer(6)]],
    constant uint& T [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    uint n0 = tg.x * 64u, m0 = tg.y * 64u;
    if (m0 >= T) return;
    threadgroup half As[64][32];
    threadgroup half Bs[64][32];
    uint sg_m = sg >> 1, sg_n = sg & 1u;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4u; ++i)
        for (uint j = 0; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_r = tid >> 1, a_c = (tid & 1u) << 4;
    uint b_r = tid >> 1, b_c = (tid & 1u) << 4;
    uint gm = m0 + a_r, gn = n0 + b_r;

    for (uint k0 = 0; k0 < 512u; k0 += 32u) {
        uint g128 = k0 >> 7;
        if (gm < T) {
            device const float4* xp = (device const float4*)(sh_mid + gm * 512u + k0 + a_c);
            *(threadgroup half4*)(&As[a_r][a_c + 0])  = half4(xp[0]);
            *(threadgroup half4*)(&As[a_r][a_c + 4])  = half4(xp[1]);
            *(threadgroup half4*)(&As[a_r][a_c + 8])  = half4(xp[2]);
            *(threadgroup half4*)(&As[a_r][a_c + 12]) = half4(xp[3]);
        } else {
            *(threadgroup half4*)(&As[a_r][a_c + 0])  = half4(0.0h);
            *(threadgroup half4*)(&As[a_r][a_c + 4])  = half4(0.0h);
            *(threadgroup half4*)(&As[a_r][a_c + 8])  = half4(0.0h);
            *(threadgroup half4*)(&As[a_r][a_c + 12]) = half4(0.0h);
        }
        uint4 w = W[gn * 32u + ((k0 + b_c) >> 4)];
        half sc = half(float(S[gn * 4u + g128])), bi = half(float(B[gn * 4u + g128]));
        *(threadgroup half4*)(&Bs[b_r][b_c + 0])  = half4(as_type<uchar4>(w.x)) * sc + bi;
        *(threadgroup half4*)(&Bs[b_r][b_c + 4])  = half4(as_type<uchar4>(w.y)) * sc + bi;
        *(threadgroup half4*)(&Bs[b_r][b_c + 8])  = half4(as_type<uchar4>(w.z)) * sc + bi;
        *(threadgroup half4*)(&Bs[b_r][b_c + 12]) = half4(as_type<uchar4>(w.w)) * sc + bi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a[4], b[4];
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
            uint r = idx >> 6, c = idx & 63u, t = m0 + hm * 32u + r;
            if (t < T) {
                float v = Cs[r][c] * sh_scale[t];
                float4 ig = inj_gate[t];
                uint hb = t * 8192u + (n0 + c);
                H[hb]         += v * ig.x;
                H[hb + 2048u] += v * ig.y;
                H[hb + 4096u] += v * ig.z;
                H[hb + 6144u] += v * ig.w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 11e2. Prefill Shared Expert Down -> flat moe_acc[T, 2048] (FP16 sh_mid + padded [40] SMEM!)
kernel void shared_down_flat_m64(
    device const uint4* W [[buffer(0)]], device const bfloat* S [[buffer(1)]], device const bfloat* B [[buffer(2)]],
    device const uint4* sh_mid [[buffer(3)]], device const float* sh_scale [[buffer(4)]],
    device float* moe_acc [[buffer(5)]],
    constant uint& T [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    uint n0 = tg.x * 64u, m0 = tg.y * 64u;
    if (m0 >= T) return;
    threadgroup union {
        struct { half As[64][40]; half Bs[64][40]; } ab;
        float Cs[32][64];
    } smem;
    uint sg_m = sg >> 1, sg_n = sg & 1u;
    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_r = tid >> 1, a_c = (tid & 1u) << 4;
    uint b_r = tid >> 1, b_c = (tid & 1u) << 4;
    uint gm = m0 + a_r, gn = n0 + b_r;

    for (uint g128 = 0u; g128 < 4u; ++g128) {
        half sc = half(float(S[gn * 4u + g128])), bi = half(float(B[gn * 4u + g128]));
        #pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            uint k0 = (g128 << 7) + (sub << 5);
            if (gm < T) {
                uint xo = gm * 64u + ((k0 + a_c) >> 3);
                *(threadgroup uint4*)(&smem.ab.As[a_r][a_c + 0]) = sh_mid[xo];
                *(threadgroup uint4*)(&smem.ab.As[a_r][a_c + 8]) = sh_mid[xo + 1u];
            } else {
                *(threadgroup uint4*)(&smem.ab.As[a_r][a_c + 0]) = uint4(0u);
                *(threadgroup uint4*)(&smem.ab.As[a_r][a_c + 8]) = uint4(0u);
            }
            uint4 w = W[gn * 32u + ((k0 + b_c) >> 4)];
            *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 0])  = half4(as_type<uchar4>(w.x)) * sc + bi;
            *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 4])  = half4(as_type<uchar4>(w.y)) * sc + bi;
            *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 8])  = half4(as_type<uchar4>(w.z)) * sc + bi;
            *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 12]) = half4(as_type<uchar4>(w.w)) * sc + bi;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a[4], b[4];
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i], &smem.ab.As[sg_m * 32u + i * 8u][ks], 40);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &smem.ab.Bs[sg_n * 32u + j * 8u][ks], 40, ulong2(0, 0), true);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i)
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint hm = 0u; hm < 2u; ++hm) {
        if (sg_m == hm) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_store(acc[i][j], &smem.Cs[i * 8u][sg_n * 32u + j * 8u], 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 2048u; idx += 128u) {
            uint r = idx >> 6, c = idx & 63u, t = m0 + hm * 32u + r;
            if (t < T) moe_acc[t * 2048u + (n0 + c)] = smem.Cs[r][c] * sh_scale[t];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 11e3. Vectorized float4 HC Inject from flat moe_acc[T, 2048] + half4 partial[T, 8, width] -> H[T, 4, 2048] (ZERO atomics!)
//       Grid: (width/1024, T, 1). range = {channel offset, width}.
kernel void hc_inject_flat_to_H(
    device const float4* moe_acc [[buffer(0)]],   // [T, 512] float4
    device const float4* inj_gate [[buffer(1)]],  // [T] float4
    device float4* H [[buffer(2)]],               // [T, 4, 512] float4
    device const half4* partial [[buffer(3)]],    // [T, 8, width/4] half4
    constant uint2& range [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]     // x: 0..1 (256 float4 each), y: t
) {
    uint t = tg.y;
    uint idx4 = tg.x * 256u + tid;
    uint d4 = idx4 + (range.x >> 2);
    float4 v = moe_acc[t * 512u + d4];
    uint stride4 = range.y >> 2;
    uint pbase = (t * 8u) * stride4 + idx4;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) v += float4(partial[pbase + j * stride4]);
    float4 ig = inj_gate[t];
    uint hb = t * 2048u + d4;
    H[hb]         += v * ig.x;
    H[hb + 512u]  += v * ig.y;
    H[hb + 1024u] += v * ig.z;
    H[hb + 1536u] += v * ig.w;
}

// 11f0. Medium-Batch Prefill (T<=512) Load-Balanced Grouped Q6_g64 MoE Gate+Up+SwiGLU:
//       BM=16, BN=64, BK=32, 64t (2 sg), padded [36] SMEM, hoisted tc>8u guard!
//       Grid: (16, max_tiles, 1), TG: (64, 1, 1)
kernel void moe_gu_grouped_q6_m16(
    device const uint* W_gu [[buffer(0)]], device const bfloat* S_gu [[buffer(1)]], device const bfloat* B_gu [[buffer(2)]],
    device const uint4* X [[buffer(3)]],
    device const uint* work_tiles [[buffer(4)]], device const uint* num_tiles [[buffer(5)]],
    device const uint* exp_offset [[buffer(6)]], device const uint* exp_count [[buffer(7)]],
    device const uint* sorted_ts [[buffer(8)]], device half* moe_mid [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    if (tg.y >= num_tiles[0]) return;
    uint tile = work_tiles[tg.y];
    uint exp_id = tile & 0xFFu;
    uint m0 = (tile >> 8) * 16u;
    uint off = exp_offset[exp_id], cnt = exp_count[exp_id];
    uint tc = min(16u, cnt - m0);
    uint row0 = tg.x * 32u;
    uint r_glob0 = exp_id * 512u + row0;

    threadgroup union {
        struct { half As[16][36]; half Bs[64][36]; } ab;
        float Cs[16][64];
    } smem;
    threadgroup uint ts_cache[16];
    if (tid < tc) ts_cache[tid] = sorted_ts[off + m0 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ar = tid >> 2, ac = (tid & 3u) << 3;
    uint br0 = tid >> 1, b_half = tid & 1u;
    uint my_tok = (ar < tc) ? (ts_cache[ar] >> 3) : 0u;
    uint gu_row0 = r_glob0 * 2u + br0;
    uint gu_row1 = gu_row0 + 32u;

    simdgroup_float8x8 acc0[4], acc1[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        acc0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint g = 0u; g < 32u; ++g) {
        uint k0 = g << 6;
        half sc0 = half(float(S_gu[gu_row0 * 32u + g])), bi0 = half(float(B_gu[gu_row0 * 32u + g]));
        half sc1 = half(float(S_gu[gu_row1 * 32u + g])), bi1 = half(float(B_gu[gu_row1 * 32u + g]));
        #pragma unroll
        for (uint hk = 0u; hk < 2u; ++hk) {
            uint kk = k0 + (hk << 5);
            *(threadgroup uint4*)(&smem.ab.As[ar][ac]) = (ar < tc) ? X[my_tok * 256u + ((kk + ac) >> 3)] : uint4(0u);
            uint ch = (hk << 1) + b_half;
            uint wo0 = gu_row0 * 384u + g * 12u + ch * 3u;
            uint wo1 = gu_row1 * 384u + g * 12u + ch * 3u;
            dequant16_q6_to_h16(W_gu[wo0], W_gu[wo0 + 1u], W_gu[wo0 + 2u], sc0, bi0, &smem.ab.Bs[br0][b_half << 4]);
            dequant16_q6_to_h16(W_gu[wo1], W_gu[wo1 + 1u], W_gu[wo1 + 2u], sc1, bi1, &smem.ab.Bs[br0 + 32u][b_half << 4]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tc > 8u) {
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 a0, a1, b[4];
                    simdgroup_load(a0, &smem.ab.As[0][ks], 36);
                    simdgroup_load(a1, &smem.ab.As[8][ks], 36);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &smem.ab.Bs[sg * 32u + j * 8u][ks], 36, ulong2(0, 0), true);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        simdgroup_multiply_accumulate(acc0[j], a0, b[j], acc0[j]);
                        simdgroup_multiply_accumulate(acc1[j], a1, b[j], acc1[j]);
                    }
                }
            } else {
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 a0, b[4];
                    simdgroup_load(a0, &smem.ab.As[0][ks], 36);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &smem.ab.Bs[sg * 32u + j * 8u][ks], 36, ulong2(0, 0), true);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc0[j], a0, b[j], acc0[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc0[j], &smem.Cs[0][sg * 32u + j * 8u], 64);
    if (tc > 8u) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc1[j], &smem.Cs[8][sg * 32u + j * 8u], 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < tc * 32u; i += 64u) {
        uint r = i >> 5, c = i & 31u;
        moe_mid[ts_cache[r] * 512u + (row0 + c)] = half(silu_f(smem.Cs[r][c * 2u]) * smem.Cs[r][c * 2u + 1u]);
    }
}

// 11g0. Medium-Batch Prefill (T<=512) Load-Balanced Grouped Q6_g64 MoE Down:
//       BM=16, BN=64, BK=32, 64t (2 sg), padded [36] SMEM, half4 partial!
//       Grid: (width/64, max_tiles, 1), TG: (64, 1, 1)
kernel void moe_down_grouped_q6_m16(
    device const uint* W_down [[buffer(0)]], device const bfloat* S_down [[buffer(1)]], device const bfloat* B_down [[buffer(2)]],
    device const uint4* moe_mid [[buffer(3)]], device const float* topk_w [[buffer(4)]],
    device const uint* work_tiles [[buffer(5)]], device const uint* num_tiles [[buffer(6)]],
    device const uint* exp_offset [[buffer(7)]], device const uint* exp_count [[buffer(8)]],
    device const uint* sorted_ts [[buffer(9)]], device half4* partial [[buffer(10)]],
    constant uint2& range [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    if (tg.y >= num_tiles[0]) return;
    uint tile = work_tiles[tg.y];
    uint exp_id = tile & 0xFFu;
    uint m0 = (tile >> 8) * 16u;
    uint off = exp_offset[exp_id], cnt = exp_count[exp_id];
    uint tc = min(16u, cnt - m0);
    uint n0 = tg.x * 64u;

    threadgroup union {
        struct { half As[16][36]; half Bs[64][36]; } ab;
        float Cs[16][64];
    } smem;
    threadgroup uint ts_cache[16];
    threadgroup float w_cache[16];
    if (tid < tc) {
        uint ts = sorted_ts[off + m0 + tid];
        ts_cache[tid] = ts;
        w_cache[tid] = topk_w[ts];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ar = tid >> 2, ac = (tid & 3u) << 3;
    uint br0 = tid >> 1, b_half = tid & 1u;
    uint rg0 = exp_id * 2048u + range.x + n0 + br0;
    uint rg1 = rg0 + 32u;
    uint my_ts = (ar < tc) ? ts_cache[ar] : 0u;

    simdgroup_float8x8 acc0[4], acc1[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        acc0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint g = 0u; g < 8u; ++g) {
        uint k0 = g << 6;
        half sc0 = half(float(S_down[rg0 * 8u + g])), bi0 = half(float(B_down[rg0 * 8u + g]));
        half sc1 = half(float(S_down[rg1 * 8u + g])), bi1 = half(float(B_down[rg1 * 8u + g]));
        #pragma unroll
        for (uint hk = 0u; hk < 2u; ++hk) {
            uint kk = k0 + (hk << 5);
            *(threadgroup uint4*)(&smem.ab.As[ar][ac]) = (ar < tc) ? moe_mid[my_ts * 64u + ((kk + ac) >> 3)] : uint4(0u);
            uint ch = (hk << 1) + b_half;
            uint wo0 = rg0 * 96u + g * 12u + ch * 3u;
            uint wo1 = rg1 * 96u + g * 12u + ch * 3u;
            dequant16_q6_to_h16(W_down[wo0], W_down[wo0 + 1u], W_down[wo0 + 2u], sc0, bi0, &smem.ab.Bs[br0][b_half << 4]);
            dequant16_q6_to_h16(W_down[wo1], W_down[wo1 + 1u], W_down[wo1 + 2u], sc1, bi1, &smem.ab.Bs[br0 + 32u][b_half << 4]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tc > 8u) {
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 a0, a1, b[4];
                    simdgroup_load(a0, &smem.ab.As[0][ks], 36);
                    simdgroup_load(a1, &smem.ab.As[8][ks], 36);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &smem.ab.Bs[sg * 32u + j * 8u][ks], 36, ulong2(0, 0), true);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        simdgroup_multiply_accumulate(acc0[j], a0, b[j], acc0[j]);
                        simdgroup_multiply_accumulate(acc1[j], a1, b[j], acc1[j]);
                    }
                }
            } else {
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 a0, b[4];
                    simdgroup_load(a0, &smem.ab.As[0][ks], 36);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &smem.ab.Bs[sg * 32u + j * 8u][ks], 36, ulong2(0, 0), true);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc0[j], a0, b[j], acc0[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc0[j], &smem.Cs[0][sg * 32u + j * 8u], 64);
    if (tc > 8u) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc1[j], &smem.Cs[8][sg * 32u + j * 8u], 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint stride4 = range.y >> 2, n4 = n0 >> 2;
    for (uint i = tid; i < tc * 16u; i += 64u) {
        uint r = i >> 4, c4 = i & 15u;
        float4 v = *(threadgroup float4*)(&smem.Cs[r][c4 << 2]);
        partial[ts_cache[r] * stride4 + n4 + c4] = half4(v * w_cache[r]);
    }
}

// 11f. Large-Batch Prefill (T>512) Load-Balanced Grouped Q6_g64 MoE Gate+Up+SwiGLU:
//      BM=32, BN=32 (16 pairs), BK=32, 64t (2 sg), padded [36] SMEM, hoisted tc guards (~13.1 TFLOPS!)
//      Grid: (32, max_tiles, 1), TG: (64, 1, 1)
kernel void moe_gu_grouped_q6_m32(
    device const uint* W_gu [[buffer(0)]], device const bfloat* S_gu [[buffer(1)]], device const bfloat* B_gu [[buffer(2)]],
    device const uint4* X [[buffer(3)]],
    device const uint* work_tiles [[buffer(4)]], device const uint* num_tiles [[buffer(5)]],
    device const uint* exp_offset [[buffer(6)]], device const uint* exp_count [[buffer(7)]],
    device const uint* sorted_ts [[buffer(8)]], device half* moe_mid [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    if (tg.y >= num_tiles[0]) return;
    uint tile = work_tiles[tg.y];
    uint exp_id = tile & 0xFFu;
    uint m0 = (tile >> 8) * 32u;
    uint off = exp_offset[exp_id], cnt = exp_count[exp_id];
    uint tc = min(32u, cnt - m0);
    uint row0 = tg.x * 16u; // 16 output pairs = 32 interleaved rows!
    uint r_glob0 = exp_id * 512u + row0;

    threadgroup union {
        struct { half As[32][36]; half Bs[32][36]; } ab; // 4.6 KB -> high occupancy!
        float Cs[32][32];                                // 4.0 KB (aliased!)
    } smem;
    threadgroup uint ts_cache[32];
    if (tid < tc) ts_cache[tid] = sorted_ts[off + m0 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ar = tid >> 1, ac = (tid & 1u) << 4;   // 64t -> 32x32: 2 uint4 = 16 halfs/t
    uint br = tid >> 1, b_half = tid & 1u;      // 64t -> 32x32: 16 weights/t
    uint gu_row = r_glob0 * 2u + br;
    uint my_tok = (ar < tc) ? (ts_cache[ar] >> 3) : 0u;

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint g = 0u; g < 32u; ++g) {
        uint k0 = g << 6;
        half sc = half(float(S_gu[gu_row * 32u + g])), bi = half(float(B_gu[gu_row * 32u + g]));
        #pragma unroll
        for (uint hk = 0u; hk < 2u; ++hk) {
            uint kk = k0 + (hk << 5);
            if (ar < tc) {
                uint idx = my_tok * 256u + ((kk + ac) >> 3);
                *(threadgroup uint4*)(&smem.ab.As[ar][ac])      = X[idx];
                *(threadgroup uint4*)(&smem.ab.As[ar][ac + 8u]) = X[idx + 1u];
            } else {
                *(threadgroup uint4*)(&smem.ab.As[ar][ac])      = uint4(0u);
                *(threadgroup uint4*)(&smem.ab.As[ar][ac + 8u]) = uint4(0u);
            }
            uint ch = (hk << 1) + b_half;
            uint wo = gu_row * 384u + g * 12u + ch * 3u;
            dequant16_q6_to_h16(W_gu[wo], W_gu[wo + 1u], W_gu[wo + 2u], sc, bi, &smem.ab.Bs[br][b_half << 4]);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tc > 16u) {
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 a[4], b0, b1;
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i], &smem.ab.As[i * 8u][ks], 36);
                    simdgroup_load(b0, &smem.ab.Bs[sg * 16u + 0u][ks], 36, ulong2(0, 0), true);
                    simdgroup_load(b1, &smem.ab.Bs[sg * 16u + 8u][ks], 36, ulong2(0, 0), true);
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        simdgroup_multiply_accumulate(acc[i][0], a[i], b0, acc[i][0]);
                        simdgroup_multiply_accumulate(acc[i][1], a[i], b1, acc[i][1]);
                    }
                }
            } else if (tc > 8u) {
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 a0, a1, b0, b1;
                    simdgroup_load(a0, &smem.ab.As[0][ks], 36);
                    simdgroup_load(a1, &smem.ab.As[8][ks], 36);
                    simdgroup_load(b0, &smem.ab.Bs[sg * 16u + 0u][ks], 36, ulong2(0, 0), true);
                    simdgroup_load(b1, &smem.ab.Bs[sg * 16u + 8u][ks], 36, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
                    simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
                    simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
                    simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
                }
            } else {
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 a0, b0, b1;
                    simdgroup_load(a0, &smem.ab.As[0][ks], 36);
                    simdgroup_load(b0, &smem.ab.Bs[sg * 16u + 0u][ks], 36, ulong2(0, 0), true);
                    simdgroup_load(b1, &smem.ab.Bs[sg * 16u + 8u][ks], 36, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
                    simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(acc[0][0], &smem.Cs[0][sg * 16u + 0u], 32);
    simdgroup_store(acc[0][1], &smem.Cs[0][sg * 16u + 8u], 32);
    if (tc > 8u) {
        simdgroup_store(acc[1][0], &smem.Cs[8][sg * 16u + 0u], 32);
        simdgroup_store(acc[1][1], &smem.Cs[8][sg * 16u + 8u], 32);
    }
    if (tc > 16u) {
        simdgroup_store(acc[2][0], &smem.Cs[16][sg * 16u + 0u], 32);
        simdgroup_store(acc[2][1], &smem.Cs[16][sg * 16u + 8u], 32);
    }
    if (tc > 24u) {
        simdgroup_store(acc[3][0], &smem.Cs[24][sg * 16u + 0u], 32);
        simdgroup_store(acc[3][1], &smem.Cs[24][sg * 16u + 8u], 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < tc * 16u; i += 64u) {
        uint r = i >> 4, c = i & 15u;
        moe_mid[ts_cache[r] * 512u + (row0 + c)] = half(silu_f(smem.Cs[r][c * 2u]) * smem.Cs[r][c * 2u + 1u]);
    }
}

// 11g. Large-Batch Prefill (T>512) Load-Balanced Grouped Q6_g64 MoE Down:
//      BM=32, BN=32, BK=32, 64t (2 sg), padded [36] SMEM, half4 partial (fits full width=2048 even at T=4096!)
//      Grid: (width/32, max_tiles, 1), TG: (64, 1, 1). range = {channel offset, width}.
kernel void moe_down_grouped_q6_m32(
    device const uint* W_down [[buffer(0)]], device const bfloat* S_down [[buffer(1)]], device const bfloat* B_down [[buffer(2)]],
    device const uint4* moe_mid [[buffer(3)]], device const float* topk_w [[buffer(4)]],
    device const uint* work_tiles [[buffer(5)]], device const uint* num_tiles [[buffer(6)]],
    device const uint* exp_offset [[buffer(7)]], device const uint* exp_count [[buffer(8)]],
    device const uint* sorted_ts [[buffer(9)]], device half4* partial [[buffer(10)]],
    constant uint2& range [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    if (tg.y >= num_tiles[0]) return;
    uint tile = work_tiles[tg.y];
    uint exp_id = tile & 0xFFu;
    uint m0 = (tile >> 8) * 32u;
    uint off = exp_offset[exp_id], cnt = exp_count[exp_id];
    uint tc = min(32u, cnt - m0);
    uint n0 = tg.x * 32u;

    threadgroup union {
        struct { half As[32][36]; half Bs[32][36]; } ab;
        float Cs[32][32];
    } smem;
    threadgroup uint ts_cache[32];
    threadgroup float w_cache[32];
    if (tid < tc) {
        uint ts = sorted_ts[off + m0 + tid];
        ts_cache[tid] = ts;
        w_cache[tid] = topk_w[ts];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ar = tid >> 1, ac = (tid & 1u) << 4;
    uint br = tid >> 1, b_half = tid & 1u;
    uint rg = exp_id * 2048u + range.x + n0 + br;
    uint my_ts = (ar < tc) ? ts_cache[ar] : 0u;

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint g = 0u; g < 8u; ++g) {
        uint k0 = g << 6;
        half sc = half(float(S_down[rg * 8u + g])), bi = half(float(B_down[rg * 8u + g]));
        #pragma unroll
        for (uint hk = 0u; hk < 2u; ++hk) {
            uint kk = k0 + (hk << 5);
            if (ar < tc) {
                uint idx = my_ts * 64u + ((kk + ac) >> 3);
                *(threadgroup uint4*)(&smem.ab.As[ar][ac])      = moe_mid[idx];
                *(threadgroup uint4*)(&smem.ab.As[ar][ac + 8u]) = moe_mid[idx + 1u];
            } else {
                *(threadgroup uint4*)(&smem.ab.As[ar][ac])      = uint4(0u);
                *(threadgroup uint4*)(&smem.ab.As[ar][ac + 8u]) = uint4(0u);
            }
            uint ch = (hk << 1) + b_half;
            uint wo = rg * 96u + g * 12u + ch * 3u;
            dequant16_q6_to_h16(W_down[wo], W_down[wo + 1u], W_down[wo + 2u], sc, bi, &smem.ab.Bs[br][b_half << 4]);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tc > 16u) {
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 a[4], b0, b1;
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i], &smem.ab.As[i * 8u][ks], 36);
                    simdgroup_load(b0, &smem.ab.Bs[sg * 16u + 0u][ks], 36, ulong2(0, 0), true);
                    simdgroup_load(b1, &smem.ab.Bs[sg * 16u + 8u][ks], 36, ulong2(0, 0), true);
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        simdgroup_multiply_accumulate(acc[i][0], a[i], b0, acc[i][0]);
                        simdgroup_multiply_accumulate(acc[i][1], a[i], b1, acc[i][1]);
                    }
                }
            } else if (tc > 8u) {
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 a0, a1, b0, b1;
                    simdgroup_load(a0, &smem.ab.As[0][ks], 36);
                    simdgroup_load(a1, &smem.ab.As[8][ks], 36);
                    simdgroup_load(b0, &smem.ab.Bs[sg * 16u + 0u][ks], 36, ulong2(0, 0), true);
                    simdgroup_load(b1, &smem.ab.Bs[sg * 16u + 8u][ks], 36, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
                    simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
                    simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
                    simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
                }
            } else {
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 a0, b0, b1;
                    simdgroup_load(a0, &smem.ab.As[0][ks], 36);
                    simdgroup_load(b0, &smem.ab.Bs[sg * 16u + 0u][ks], 36, ulong2(0, 0), true);
                    simdgroup_load(b1, &smem.ab.Bs[sg * 16u + 8u][ks], 36, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
                    simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(acc[0][0], &smem.Cs[0][sg * 16u + 0u], 32);
    simdgroup_store(acc[0][1], &smem.Cs[0][sg * 16u + 8u], 32);
    if (tc > 8u) {
        simdgroup_store(acc[1][0], &smem.Cs[8][sg * 16u + 0u], 32);
        simdgroup_store(acc[1][1], &smem.Cs[8][sg * 16u + 8u], 32);
    }
    if (tc > 16u) {
        simdgroup_store(acc[2][0], &smem.Cs[16][sg * 16u + 0u], 32);
        simdgroup_store(acc[2][1], &smem.Cs[16][sg * 16u + 8u], 32);
    }
    if (tc > 24u) {
        simdgroup_store(acc[3][0], &smem.Cs[24][sg * 16u + 0u], 32);
        simdgroup_store(acc[3][1], &smem.Cs[24][sg * 16u + 8u], 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint stride4 = range.y >> 2, n4 = n0 >> 2;
    for (uint i = tid; i < tc * 8u; i += 64u) {
        uint r = i >> 3, c4 = i & 7u;
        float4 v = *(threadgroup float4*)(&smem.Cs[r][c4 << 2]);
        partial[ts_cache[r] * stride4 + n4 + c4] = half4(v * w_cache[r]);
    }
}

// ============================================================================
// 12. ULTRA-FAST T=8 VERIFY KERNELS (528-TG HC Down, Flat HC Up, Split-K Shared, Fused TopK+Group+SwiGLU!)
// ============================================================================

// 12a. Split-K=16, BN=8 HC Down+Inj for 2<=T<=16 -> 33 * 16 = 528 TGs (1 sg = 32t/TG, 2 KB TG mem!)
//      Grid: ((N+7)/8, 16, (T+7)/8), TG: (32, 1, 1)
kernel void hc_down_inj_m8_n8_s16(
    device const uint4* W [[buffer(0)]],
    device const bfloat* S [[buffer(1)]],
    device const bfloat* B [[buffer(2)]],
    device const float* X [[buffer(3)]],     // [T, 8192]
    device float* part [[buffer(4)]],        // [T, 16, 260]
    constant uint& N [[buffer(5)]],          // 260 or 256
    constant uint& T [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]], // 0..31
    uint3 tg [[threadgroup_position_in_grid]] // x: n_tile(0..32), y: k_sp(0..15), z: m_tile
) {
    uint n0 = tg.x * 8u, m0 = tg.z * 8u;
    if (n0 >= N || m0 >= T) return;

    threadgroup half As[8][64];
    threadgroup half Bs[8][64];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = lane >> 2;            // 0..7
    uint c = (lane & 3u) << 4;     // 0, 16, 32, 48 (16 elems/lane!)
    uint gm = m0 + r, gn = n0 + r;
    uint g_start = tg.y * 8u;      // 128 groups / 16 splits = 8 groups per split!

    for (uint gi = 0; gi < 8u; ++gi) {
        uint g = g_start + gi, k0 = g << 6;
        if (gm < T) {
            device const float4* xp = (device const float4*)(X + gm * 8192u + k0 + c);
            *(threadgroup half4*)(&As[r][c + 0])  = half4(xp[0]);
            *(threadgroup half4*)(&As[r][c + 4])  = half4(xp[1]);
            *(threadgroup half4*)(&As[r][c + 8])  = half4(xp[2]);
            *(threadgroup half4*)(&As[r][c + 12]) = half4(xp[3]);
        } else {
            *(threadgroup half4*)(&As[r][c + 0])  = half4(0.0h);
            *(threadgroup half4*)(&As[r][c + 4])  = half4(0.0h);
            *(threadgroup half4*)(&As[r][c + 8])  = half4(0.0h);
            *(threadgroup half4*)(&As[r][c + 12]) = half4(0.0h);
        }
        if (gn < N) {
            uint4 w = W[gn * 512u + (g << 2) + (lane & 3u)];
            float sc = float(S[gn * 128u + g]), bi = float(B[gn * 128u + g]);
            *(threadgroup half4*)(&Bs[r][c + 0])  = half4(float4(as_type<uchar4>(w.x)) * sc + bi);
            *(threadgroup half4*)(&Bs[r][c + 4])  = half4(float4(as_type<uchar4>(w.y)) * sc + bi);
            *(threadgroup half4*)(&Bs[r][c + 8])  = half4(float4(as_type<uchar4>(w.z)) * sc + bi);
            *(threadgroup half4*)(&Bs[r][c + 12]) = half4(float4(as_type<uchar4>(w.w)) * sc + bi);
        } else {
            *(threadgroup half4*)(&Bs[r][c + 0])  = half4(0.0h);
            *(threadgroup half4*)(&Bs[r][c + 4])  = half4(0.0h);
            *(threadgroup half4*)(&Bs[r][c + 8])  = half4(0.0h);
            *(threadgroup half4*)(&Bs[r][c + 12]) = half4(0.0h);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a, b;
            simdgroup_load(a, &As[0][ks], 64);
            simdgroup_load(b, &Bs[0][ks], 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float Cs[8][8];
    simdgroup_store(acc, &Cs[0][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 64u; i += 32u) {
        uint rr = i >> 3, cc = i & 7u;
        if (m0 + rr < T && n0 + cc < N) part[((m0 + rr) * 16u + tg.y) * 260u + (n0 + cc)] = Cs[rr][cc];
    }
}

// 12b. Reduce 16 splits of HC Down ONCE -> silu(x*0.25) into flat [T, 256] + inj_gate [T]!
//      Grid: (T, 1, 1), TG: (256, 1, 1) -> ~0.002 ms!
kernel void hc_down_reduce_m8_s16(
    device const float* part [[buffer(0)]],  // [T, 16, 260]
    device half* flat_silu [[buffer(1)]],    // [T, 256] (PRE-SiLU'd in half for instant load!)
    device float4* inj_gate [[buffer(2)]],   // [T]
    constant uint& has_inj [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], // 0..255
    uint t [[threadgroup_position_in_grid]]
) {
    device const float* pt = part + t * 16u * 260u;
    float s = 0.0f;
    for (uint sp = 0; sp < 16u; ++sp) s += pt[sp * 260u + tid];
    flat_silu[t * 256u + tid] = half(silu_f(s * 0.25f));
    if (has_inj && tid == 0u) {
        float4 si = float4(0.0f);
        for (uint sp = 0; sp < 16u; ++sp) si += *(device const float4*)(pt + sp * 260u + 256u);
        inj_gate[t] = float4(2.0f * sigmoid_f(si.x * 0.25f), 2.0f * sigmoid_f(si.y * 0.25f),
                             2.0f * sigmoid_f(si.z * 0.25f), 2.0f * sigmoid_f(si.w * 0.25f));
    }
}

// 12c. Ultra-Fast Flat HC Up + Mix reading PRE-SiLU'd half[T, 256] (8x less L2 traffic!)
//      Grid: (512, (T+7)/8, 1), TG: (64, 1, 1)
kernel void hc_up_mix_m8_flat(
    device const uint4* W_up [[buffer(0)]],
    device const bfloat* S_up [[buffer(1)]],
    device const bfloat* B_up [[buffer(2)]],
    device const half* flat_silu [[buffer(3)]],  // [T, 256]
    device const float* normed [[buffer(4)]],    // [T, 4, 2048]
    device float* out_mixed [[buffer(5)]],       // [T, 2048]
    constant uint& T [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    uint d0 = tg.x * 4u, n0 = tg.x * 16u, m0 = tg.y * 8u;
    if (m0 >= T) return;

    threadgroup half As[8][64];
    threadgroup half Bs[16][64];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_r = tid >> 3, a_c = (tid & 7u) << 3;
    uint b_r = tid >> 2, b_c = (tid & 3u) << 4;
    uint gm = m0 + a_r, gn = n0 + b_r;

    for (uint g = 0; g < 4u; ++g) {
        uint k0 = g << 6;
        if (gm < T) {
            device const half4* xp = (device const half4*)(flat_silu + gm * 256u + k0 + a_c);
            *(threadgroup half4*)(&As[a_r][a_c + 0]) = xp[0];
            *(threadgroup half4*)(&As[a_r][a_c + 4]) = xp[1];
        } else {
            *(threadgroup half4*)(&As[a_r][a_c + 0]) = half4(0.0h);
            *(threadgroup half4*)(&As[a_r][a_c + 4]) = half4(0.0h);
        }
        uint4 w = W_up[gn * 16u + (g << 2) + (tid & 3u)];
        float sc = float(S_up[gn * 4u + g]), bi = float(B_up[gn * 4u + g]);
        *(threadgroup half4*)(&Bs[b_r][b_c + 0])  = half4(float4(as_type<uchar4>(w.x)) * sc + bi);
        *(threadgroup half4*)(&Bs[b_r][b_c + 4])  = half4(float4(as_type<uchar4>(w.y)) * sc + bi);
        *(threadgroup half4*)(&Bs[b_r][b_c + 8])  = half4(float4(as_type<uchar4>(w.z)) * sc + bi);
        *(threadgroup half4*)(&Bs[b_r][b_c + 12]) = half4(float4(as_type<uchar4>(w.w)) * sc + bi);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a, b;
            simdgroup_load(a, &As[0][ks], 64);
            simdgroup_load(b, &Bs[sg * 8u][ks], 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float Cs[8][16];
    simdgroup_store(acc, &Cs[0][sg * 8u], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        uint r = tid >> 2, di = tid & 3u, t = m0 + r;
        if (t < T) {
            uint d = d0 + di, nb = t * 8192u + d;
            float v = sigmoid_f(Cs[r][di * 4u + 0u]) * normed[nb] +
                      sigmoid_f(Cs[r][di * 4u + 1u]) * normed[nb + 2048u] +
                      sigmoid_f(Cs[r][di * 4u + 2u]) * normed[nb + 4096u] +
                      sigmoid_f(Cs[r][di * 4u + 3u]) * normed[nb + 6144u];
            out_mixed[t * 2048u + d] = 0.25f * v;
        }
    }
}

// 12d. Split-K=4 Shared Expert Gate+Up for 2<=T<=16 (256 TGs -> 4x faster!)
//      Grid: (64, 4, (T+7)/8), TG: (64, 1, 1) -> writes sh_gu_part[((t*4)+k_sp)*1024 + c] (0..511 gate, 512..1023 up!)
kernel void shared_gate_up_m8_s4(
    device const uint4* W_gate [[buffer(0)]], device const bfloat* S_gate [[buffer(1)]], device const bfloat* B_gate [[buffer(2)]],
    device const uint4* W_up [[buffer(3)]],   device const bfloat* S_up [[buffer(4)]],   device const bfloat* B_up [[buffer(5)]],
    device const float* X [[buffer(6)]],      device float* sh_part [[buffer(7)]],
    constant uint& T [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]
) {
    uint n0 = tg.x * 8u, k_sp = tg.y, m0 = tg.z * 8u;
    if (m0 >= T) return;

    threadgroup half As[8][64];
    threadgroup half Bg[8][64];
    threadgroup half Bu[8][64];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_r = tid >> 3, a_c = (tid & 7u) << 3;
    bool ld_u = (tid >= 32u);
    uint br = (tid & 31u) >> 2, bc = (tid & 3u) << 4;
    uint gm = m0 + a_r, gn = n0 + br;
    uint g_start = k_sp * 8u; // 32 groups / 4 splits = 8 groups (512 K) per split!

    for (uint gi = 0; gi < 8u; ++gi) {
        uint g = g_start + gi, k0 = g << 6, g128 = g >> 1;
        if (gm < T) {
            device const float4* xp = (device const float4*)(X + gm * 2048u + k0 + a_c);
            *(threadgroup half4*)(&As[a_r][a_c + 0]) = half4(xp[0]);
            *(threadgroup half4*)(&As[a_r][a_c + 4]) = half4(xp[1]);
        } else {
            *(threadgroup half4*)(&As[a_r][a_c + 0]) = half4(0.0h);
            *(threadgroup half4*)(&As[a_r][a_c + 4]) = half4(0.0h);
        }
        uint widx = gn * 128u + (g << 2) + (tid & 3u);
        uint sbi = gn * 16u + g128;
        if (!ld_u) {
            uint4 w = W_gate[widx];
            float sc = float(S_gate[sbi]), bi = float(B_gate[sbi]);
            *(threadgroup half4*)(&Bg[br][bc + 0])  = half4(float4(as_type<uchar4>(w.x)) * sc + bi);
            *(threadgroup half4*)(&Bg[br][bc + 4])  = half4(float4(as_type<uchar4>(w.y)) * sc + bi);
            *(threadgroup half4*)(&Bg[br][bc + 8])  = half4(float4(as_type<uchar4>(w.z)) * sc + bi);
            *(threadgroup half4*)(&Bg[br][bc + 12]) = half4(float4(as_type<uchar4>(w.w)) * sc + bi);
        } else {
            uint4 w = W_up[widx];
            float sc = float(S_up[sbi]), bi = float(B_up[sbi]);
            *(threadgroup half4*)(&Bu[br][bc + 0])  = half4(float4(as_type<uchar4>(w.x)) * sc + bi);
            *(threadgroup half4*)(&Bu[br][bc + 4])  = half4(float4(as_type<uchar4>(w.y)) * sc + bi);
            *(threadgroup half4*)(&Bu[br][bc + 8])  = half4(float4(as_type<uchar4>(w.z)) * sc + bi);
            *(threadgroup half4*)(&Bu[br][bc + 12]) = half4(float4(as_type<uchar4>(w.w)) * sc + bi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a, b;
            simdgroup_load(a, &As[0][ks], 64);
            if (sg == 0u) simdgroup_load(b, &Bg[0][ks], 64, ulong2(0, 0), true);
            else          simdgroup_load(b, &Bu[0][ks], 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float Cg[8][8];
    threadgroup float Cu[8][8];
    if (sg == 0u) simdgroup_store(acc, &Cg[0][0], 8);
    else          simdgroup_store(acc, &Cu[0][0], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r = tid >> 3, c = tid & 7u;
    if (m0 + r < T) {
        uint base = ((m0 + r) * 4u + k_sp) * 1024u + (n0 + c);
        sh_part[base]        = Cg[r][c];
        sh_part[base + 512u] = Cu[r][c];
    }
}

// 12e. FUSED Router Softmax+TopK8 + Expert Grouping + Shared Gate/Up Split-4 SwiGLU!
//      Eliminates an entire barrier + dispatch every MoE layer (40 barriers saved!)
//      Grid: (1 + T, 1, 1), TG: (256, 1, 1)
//      tg_x == 0: computes topk8 for ALL T<=16 tokens in 8 parallel simdgroups + groups experts!
//      tg_x == 1..T: reduces 4 splits of sh_part[t, 0..3, 1024] -> sh_mid[t, 512] via SwiGLU!
kernel void moe_topk8_group_sh_swiglu_m8(
    device const float* router_part [[buffer(0)]], // [T, 4, 256]
    device int* topk_idx [[buffer(1)]],            // [T, 8]
    device float* topk_w [[buffer(2)]],            // [T, 8]
    device uint* work_tiles [[buffer(3)]],
    device uint* num_tiles [[buffer(4)]],
    device uint* exp_offset [[buffer(5)]],
    device uint* exp_count [[buffer(6)]],
    device uint* sorted_ts [[buffer(7)]],
    device const float* sh_part [[buffer(8)]],     // [T, 4, 1024]
    device float* sh_mid [[buffer(9)]],            // [T, 512]
    constant uint& T [[buffer(10)]],
    constant uint& tile_m [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_x [[threadgroup_position_in_grid]]
) {
    if (tg_x > 0u) {
        uint t = tg_x - 1u;
        device const float* sp = sh_part + t * 4096u;
        for (uint c = tid; c < 512u; c += 256u) {
            float g = sp[c] + sp[1024u + c] + sp[2048u + c] + sp[3072u + c];
            float u = sp[512u + c] + sp[1536u + c] + sp[2560u + c] + sp[3584u + c];
            sh_mid[t * 512u + c] = silu_f(g) * u;
        }
        return;
    }

    // tg_x == 0: Part 1 — 8 simdgroups compute Softmax+TopK8 for all T<=16 tokens in parallel!
    uint sg = tid >> 5, lane = tid & 31u;
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup atomic_uint tile_cnt;
    threadgroup uint local_topk[128]; // up to 16 * 8 = 128

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    if (tid == 0u) atomic_store_explicit(&tile_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = sg; t < T; t += 8u) {
        device const float* rp = router_part + t * 1024u;
        float v[8];
        float lmax = -3.4028234e38f;
        for (uint i = 0; i < 8u; ++i) {
            uint j = lane * 8u + i;
            v[i] = rp[j] + rp[256u + j] + rp[512u + j] + rp[768u + j];
            lmax = max(lmax, v[i]);
        }
        float gmax = simd_max(lmax);
        float lsum = 0.0f;
        for (uint i = 0; i < 8u; ++i) { v[i] = exp(v[i] - gmax); lsum += v[i]; }
        float inv_sum = 1.0f / simd_sum(lsum);
        for (uint i = 0; i < 8u; ++i) v[i] *= inv_sum;

        int best_i[8]; float best_v[8]; float wsum = 0.0f;
        for (uint k = 0; k < 8u; ++k) {
            float lm = -1.0f; uint li = 0u;
            for (uint i = 0; i < 8u; ++i) { if (v[i] > lm) { lm = v[i]; li = i; } }
            float gm = simd_max(lm);
            uint cand = (lm == gm) ? (lane * 8u + li) : 999u;
            uint win = simd_min(cand);
            if (lane == (win >> 3)) v[win & 7u] = -1.0f;
            best_i[k] = int(win); best_v[k] = gm; wsum += gm;
        }
        if (lane < 8u) {
            uint idx = t * 8u + lane;
            uint e = uint(best_i[lane]);
            topk_idx[idx] = best_i[lane];
            topk_w[idx]   = best_v[lane] / wsum;
            local_topk[idx] = e;
            atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Part 2 — Expert Grouping & Work-Tile Emission in the SAME threadgroup (0 extra barrier!)
    uint my_c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    exp_count[tid] = my_c;
    if (my_c > 0u) {
        uint nt = (my_c + tile_m - 1u) / tile_m;
        uint base = atomic_fetch_add_explicit(&tile_cnt, nt, memory_order_relaxed);
        for (uint k = 0; k < nt; ++k) work_tiles[base + k] = tid | (k << 8);
    }

    threadgroup uint scan[256];
    scan[tid] = my_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = 1u; d < 256u; d <<= 1) {
        uint v = (tid >= d) ? scan[tid - d] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scan[tid] += v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint off = (tid == 0u) ? 0u : scan[tid - 1u];
    exp_offset[tid] = off;
    atomic_store_explicit(&cursors[tid], off, memory_order_relaxed);
    if (tid == 0u) num_tiles[0] = atomic_load_explicit(&tile_cnt, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = T * 8u;
    if (tid < total) {
        uint e = local_topk[tid];
        uint dst = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        sorted_ts[dst] = tid;
    }
}

// ============================================================================
// 13. FLASHDECODING SHARED-KV GQA-8 QSA ATTENTION (8x LESS KV TRAFFIC + FULL 40-CORE OCCUPANCY!)
//     1 TG = 1 KV head x 1 token x 1 KV-split; 8 simdgroups = all 8 Q heads sharing tk[4][32], tv[4][32]!
//     T==1: splits=32 (64 TGs); 2<=T<=16: splits=8 (128 TGs at T=8); T>=17: splits=1 (2*T TGs, direct store!)
// ============================================================================
kernel void qsa_attn_gqa8_flash(
    device const float* Q [[buffer(0)]],
    device const uint4* K_cache [[buffer(1)]],   // [2, max_seq, 32] uint4 (256 bfloat = 32 uint4)
    device const uint4* V_cache [[buffer(2)]],   // [2, max_seq, 32] uint4
    device const float* qkvi [[buffer(3)]],
    device const int* selected [[buffer(4)]],
    device float* attn_out [[buffer(5)]],        // used when splits == 1
    device float* flash_part [[buffer(6)]],      // [T, 16, splits, 258] used when splits > 1
    constant uint& past_len [[buffer(7)]],
    device const uint* page_table [[buffer(8)]],
    constant uint& splits [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],     // 0..31 -> 8 dims (1 uint4 = 8 bfloats)
    uint sg_id [[simdgroup_index_in_threadgroup]], // 0..7 -> 8 Q heads sharing this KV head!
    uint3 tg [[threadgroup_position_in_grid]]    // x: kvh(0..1), y: t(0..T-1), z: sp(0..splits-1)
) {
    uint kvh = tg.x, t = tg.y, sp = tg.z;
    uint qh = kvh * 8u + sg_id;
    uint query_end = past_len + t + 1u;
    uint complete_blocks = query_end >> 2;
    bool use_sparse = (complete_blocks > 512u);

    constexpr float scale = 1.0f / 16.0f;
    uint d_off = lane * 8u;
    device const float4* qp = (device const float4*)(Q + (t * 16u + qh) * 256u + d_off);
    float4 q0 = qp[0] * scale;
    float4 q1 = qp[1] * scale;

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float max_s = -3.4028234e38f;
    float sum_e = 0.0f;

    device const int* sel = selected + t * 512u;

    uint tail_start = complete_blocks * 4u;
    uint total_items = use_sparse ? (2048u + (query_end - tail_start)) : query_end;
    uint i_start = (sp * total_items) / splits;
    uint i_end   = ((sp + 1u) * total_items) / splits;

    threadgroup uint4 tk[4][32];
    threadgroup uint4 tv[4][32];
    threadgroup uint  tvalid[4];

    for (uint base = i_start; base < i_end; base += 4u) {
        // sg 0..3 load 4 K tokens, sg 4..7 load 4 V tokens IN PARALLEL!
        uint b = sg_id & 3u;
        uint idx = base + b;
        uint pos = 0xFFFFFFFFu;
        if (idx < i_end) {
            if (!use_sparse) {
                pos = idx;
            } else if (idx < 2048u) {
                int blk = sel[idx >> 2];
                if (blk >= 0) {
                    uint p = uint(blk) * 4u + (idx & 3u);
                    if (p < query_end) pos = p;
                }
            } else {
                uint p = tail_start + (idx - 2048u);
                if (p < query_end) pos = p;
            }
        }
        if (sg_id < 4u) {
            if (lane == 0u) tvalid[b] = (pos != 0xFFFFFFFFu) ? 1u : 0u;
            if (pos != 0xFFFFFFFFu) tk[b][lane] = K_cache[qsa_kv_u4(page_table, kvh, pos, lane)];
        } else {
            if (pos != 0xFFFFFFFFu) tv[b][lane] = V_cache[qsa_kv_u4(page_table, kvh, pos, lane)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ALL 8 Q heads compute dot + online softmax from shared threadgroup memory!
        for (uint bi = 0u; bi < 4u; ++bi) {
            if (!tvalid[bi]) continue;
            uint4 kw = tk[bi][lane];
            float4 k0 = float4(as_type<bfloat4>(kw.xy));
            float4 k1 = float4(as_type<bfloat4>(kw.zw));
            float sc = simd_sum(dot(q0, k0) + dot(q1, k1));
            float nmax = max(max_s, sc);
            float fac = fast::exp(max_s - nmax);
            float es  = fast::exp(sc - nmax);
            max_s = nmax;
            sum_e = sum_e * fac + es;
            uint4 vw = tv[bi][lane];
            float4 v0 = float4(as_type<bfloat4>(vw.xy));
            float4 v1 = float4(as_type<bfloat4>(vw.zw));
            o0 = o0 * fac + v0 * es;
            o1 = o1 * fac + v1 * es;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (splits == 1u) {
        float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        device const float4* gp = (device const float4*)(qkvi + t * 9856u + qh * 512u + 256u + d_off);
        float4 g0 = gp[0], g1 = gp[1];
        float4 r0 = o0 * inv * float4(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w));
        float4 r1 = o1 * inv * float4(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w));
        device float4* dst = (device float4*)(attn_out + t * 4096u + qh * 256u + d_off);
        dst[0] = r0;
        dst[1] = r1;
    } else {
        device float* dst = flash_part + ((t * 16u + qh) * splits + sp) * 258u;
        if (lane == 0u) { dst[0] = max_s; dst[1] = sum_e; }
        device float4* d4 = (device float4*)(dst + 2u + d_off);
        d4[0] = o0;
        d4[1] = o1;
    }
}

// Stage 2: Merge FlashDecoding splits + Apply QSA Output Gate (Grid: (16, T, 1), TG: (256, 1, 1))
kernel void qsa_attn_flash_merge(
    device const float* flash_part [[buffer(0)]], // [T, 16, splits, 258]
    device const float* qkvi [[buffer(1)]],
    device float* attn_out [[buffer(2)]],
    constant uint& splits [[buffer(3)]],
    uint d [[thread_index_in_threadgroup]],       // 0..255
    uint2 tg [[threadgroup_position_in_grid]]     // x: qh(0..15), y: t(0..T-1)
) {
    uint qh = tg.x, t = tg.y;
    device const float* base = flash_part + (t * 16u + qh) * splits * 258u;
    float gmax = -3.4028234e38f;
    for (uint s = 0u; s < splits; ++s) gmax = max(gmax, base[s * 258u + 0u]);
    float gsum = 0.0f, gval = 0.0f;
    for (uint s = 0u; s < splits; ++s) {
        float ms = base[s * 258u + 0u];
        float se = base[s * 258u + 1u];
        if (se > 0.0f) {
            float f = fast::exp(ms - gmax);
            gsum += se * f;
            gval += base[s * 258u + 2u + d] * f;
        }
    }
    float res = (gsum > 0.0f) ? (gval / gsum) : 0.0f;
    float gate_val = qkvi[t * 9856u + qh * 512u + 256u + d];
    attn_out[t * 4096u + qh * 256u + d] = res * sigmoid_f(gate_val);
}

// ============================================================================
// 14. GQA-8 HARDWARE MMA FLASHATTENTION FOR QSA PREFILL (BK=64, IN-REGISTER O_acc[8]!)
//     11.1 KB union SMEM (padded [264]/[40]/[72], high occupancy), in-register
//     diagonal matrix rescale (simd_any guarded), and register-prefetched K/V
//     loads overlapped with BF16 MMA.
//     Grid: (2, T, 1), TG: (128, 1, 1)
// ============================================================================
kernel void qsa_attn_gqa8_mma(
    device const float* Q [[buffer(0)]],
    device const uint4* K_cache [[buffer(1)]],   // [2, max_seq, 32] uint4 (256 bfloat)
    device const uint4* V_cache [[buffer(2)]],   // [2, max_seq, 32] uint4
    device const float* qkvi [[buffer(3)]],
    device const int* selected [[buffer(4)]],
    device half* attn_out [[buffer(5)]],
    constant uint& past_len [[buffer(6)]],
    device const uint* page_table [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]    // x: kvh(0..1), y: t(0..T-1)
) {
    uint kvh = tg.x, t = tg.y;
    uint query_end = past_len + t + 1u;
    uint complete_blocks = query_end >> 2;
    bool use_sparse = (complete_blocks > 512u);
    uint tail_start = complete_blocks * 4u;
    uint total_items = use_sparse ? (2048u + (query_end - tail_start)) : query_end;

    // 4224 + 5120 + 1152 + 256 + 256 + 96 = 11,104 B (padded 16B-aligned, zero bank conflicts)
    threadgroup bfloat Qs[8][264];
    threadgroup union {
        bfloat ks[64][40];            // 5120 B (for Q @ K^T, dk += 32)
        float  Ss[8][64];             // 2048 B (scores between Q@K^T and Softmax)
        bfloat vs[8][264];            // 4224 B (for P @ V, k_sub += 8)
        float  rbuf[4][8][8];         // 1024 B (epilogue per-sg store)
    } kv_smem;
    threadgroup bfloat Ps[8][72];     // 1152 B
    threadgroup float  diag_f[64];    //  256 B (8x8 diagonal matrix for O_acc rescale)
    threadgroup uint   pos_buf[64];
    threadgroup float  row_max[8];
    threadgroup float  row_sum[8];
    threadgroup float  row_fac[8];

    constexpr float scale = 1.0f / 16.0f;
    {
        uint qr = tid >> 4;
        uint qc = (tid & 15u) << 4;
        device const float4* qp = (device const float4*)(Q + (t * 16u + kvh * 8u + qr) * 256u + qc);
        *(threadgroup bfloat4*)(&Qs[qr][qc + 0])  = bfloat4(qp[0] * scale);
        *(threadgroup bfloat4*)(&Qs[qr][qc + 4])  = bfloat4(qp[1] * scale);
        *(threadgroup bfloat4*)(&Qs[qr][qc + 8])  = bfloat4(qp[2] * scale);
        *(threadgroup bfloat4*)(&Qs[qr][qc + 12]) = bfloat4(qp[3] * scale);
        if (tid < 64u) diag_f[tid] = 0.0f;
        if (tid < 8u) { row_max[tid] = -3.4028234e38f; row_sum[tid] = 0.0f; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // O_acc[8]: this simdgroup owns cols [sg*64 .. sg*64+63] for ALL 8 Q heads!
    simdgroup_float8x8 O_acc[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) O_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const int* sel = selected + t * 512u;

    // For K load into ks[64][40]: 128 threads -> 64 rows x 2 halves of 16 bfloats (= 2 uint4/thread)
    uint kr = tid >> 1;
    uint kc = (tid & 1u) << 4; // 0 or 16

    // For V load into vs[8][264]: 128 threads -> 8 rows x 16 chunks of 16 bfloats (= 2 uint4/thread)
    uint vr = tid >> 4;
    uint vc = (tid & 15u) << 4; // 0, 16, ..., 240

    for (uint base = 0u; base < total_items; base += 64u) {
        // Compute my_kpos directly (no barrier needed before first K load)
        uint idx = base + kr;
        uint my_kpos = 0xFFFFFFFFu;
        if (idx < total_items) {
            if (!use_sparse) {
                my_kpos = idx;
            } else if (idx < 2048u) {
                int blk = sel[idx >> 2];
                if (blk >= 0) {
                    uint p = uint(blk) * 4u + (idx & 3u);
                    if (p < query_end) my_kpos = p;
                }
            } else {
                uint p = tail_start + (idx - 2048u);
                if (p < query_end) my_kpos = p;
            }
        }
        if ((tid & 1u) == 0u) pos_buf[kr] = my_kpos;

        uint k_base_u4 = (my_kpos != 0xFFFFFFFFu) ? qsa_kv_u4(page_table, kvh, my_kpos, kc >> 3) : 0u;
        uint4 k0 = (my_kpos != 0xFFFFFFFFu) ? K_cache[k_base_u4 + 0u] : uint4(0u);
        uint4 k1 = (my_kpos != 0xFFFFFFFFu) ? K_cache[k_base_u4 + 1u] : uint4(0u);

        // 1. S[8][64] = Q[8][256] @ K[64][256]^T with register-prefetched K loads
        simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint dk = 0u; dk < 256u; dk += 32u) {
            *(threadgroup uint4*)(&kv_smem.ks[kr][kc + 0]) = k0;
            *(threadgroup uint4*)(&kv_smem.ks[kr][kc + 8]) = k1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (dk + 32u < 256u) {
                uint off = k_base_u4 + ((dk + 32u) >> 3);
                k0 = (my_kpos != 0xFFFFFFFFu) ? K_cache[off + 0u] : uint4(0u);
                k1 = (my_kpos != 0xFFFFFFFFu) ? K_cache[off + 1u] : uint4(0u);
            }
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_bfloat8x8 a, b0, b1;
                simdgroup_load(a,  &Qs[0][dk + ks], 264);
                simdgroup_load(b0, &kv_smem.ks[sg * 16u + 0u][ks], 40, ulong2(0, 0), true);
                simdgroup_load(b1, &kv_smem.ks[sg * 16u + 8u][ks], 40, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S0, a, b0, S0);
                simdgroup_multiply_accumulate(S1, a, b1, S1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(S0, &kv_smem.Ss[0][sg * 16u + 0u], 64);
        simdgroup_store(S1, &kv_smem.Ss[0][sg * 16u + 8u], 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Online Softmax over Ss[8][64] -> Ps[8][72] + row_fac[8] + diag_f[8x8]
        bool v0 = (pos_buf[lane] != 0xFFFFFFFFu);
        bool v1 = (pos_buf[lane + 32u] != 0xFFFFFFFFu);
        #pragma unroll
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint r = pass * 4u + sg;
            float sc0 = v0 ? kv_smem.Ss[r][lane]       : -3.4028234e38f;
            float sc1 = v1 ? kv_smem.Ss[r][lane + 32u] : -3.4028234e38f;
            float tmax = simd_max(max(sc0, sc1));
            float omax = row_max[r];
            float nmax = max(omax, tmax);
            float fac = fast::exp(omax - nmax);
            float es0 = v0 ? fast::exp(sc0 - nmax) : 0.0f;
            float es1 = v1 ? fast::exp(sc1 - nmax) : 0.0f;
            float tsum = simd_sum(es0 + es1);
            Ps[r][lane]       = bfloat(es0);
            Ps[r][lane + 32u] = bfloat(es1);
            if (lane == 0u) {
                row_max[r] = nmax;
                row_sum[r] = row_sum[r] * fac + tsum;
                row_fac[r] = fac;
                diag_f[r * 9u] = fac;
            }
        }
        // Prefetch first V tile into registers before barrier (pos_buf is invariant in base loop)
        uint vpos0 = pos_buf[vr];
        uint4 v0_0 = uint4(0u), v0_1 = uint4(0u);
        if (vpos0 != 0xFFFFFFFFu) {
            uint u4_off = qsa_kv_u4(page_table, kvh, vpos0, vc >> 3);
            v0_0 = V_cache[u4_off + 0u];
            v0_1 = V_cache[u4_off + 1u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. In-register diagonal matrix rescale O_acc[0..7] = D * O_acc[0..7], skipped when all fac == 1
        if (base > 0u) {
            bool need = simd_any((lane < 8u) && (row_fac[lane] != 1.0f));
            if (need) {
                simdgroup_float8x8 D;
                simdgroup_load(D, &diag_f[0], 8);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) simdgroup_multiply(O_acc[j], D, O_acc[j]);
            }
        }

        // 4. O_acc[0..7] += Ps[8][64] @ V[64][256] (8 passes of 8 KV tokens, register-prefetched)
        #pragma unroll
        for (uint k_sub = 0u; k_sub < 64u; k_sub += 8u) {
            *(threadgroup uint4*)(&kv_smem.vs[vr][vc + 0]) = v0_0;
            *(threadgroup uint4*)(&kv_smem.vs[vr][vc + 8]) = v0_1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (k_sub + 8u < 64u) {
                uint npos = pos_buf[k_sub + 8u + vr];
                if (npos != 0xFFFFFFFFu) {
                    uint u4_off = qsa_kv_u4(page_table, kvh, npos, vc >> 3);
                    v0_0 = V_cache[u4_off + 0u];
                    v0_1 = V_cache[u4_off + 1u];
                } else {
                    v0_0 = uint4(0u);
                    v0_1 = uint4(0u);
                }
            }
            simdgroup_bfloat8x8 p0;
            simdgroup_load(p0, &Ps[0][k_sub], 72);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                simdgroup_bfloat8x8 va;
                simdgroup_load(va, &kv_smem.vs[0][sg * 64u + j * 8u], 264);
                simdgroup_multiply_accumulate(O_acc[j], p0, va, O_acc[j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Epilogue: store O_acc[0..7] via per-sg rbuf, normalize by row_sum, apply sigmoid(gate), write attn_out!
    {
        uint r0 = lane >> 3, c0 = lane & 7u;
        float inv0 = (row_sum[r0] > 0.0f) ? (1.0f / row_sum[r0]) : 0.0f;
        float inv1 = (row_sum[r0 + 4u] > 0.0f) ? (1.0f / row_sum[r0 + 4u]) : 0.0f;
        uint qh0 = kvh * 8u + r0;
        uint qh1 = kvh * 8u + r0 + 4u;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            simdgroup_store(O_acc[j], &kv_smem.rbuf[sg][0][0], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint d = sg * 64u + j * 8u + c0;
            float g0 = qkvi[t * 9856u + qh0 * 512u + 256u + d];
            float g1 = qkvi[t * 9856u + qh1 * 512u + 256u + d];
            attn_out[t * 4096u + qh0 * 256u + d] = half(kv_smem.rbuf[sg][r0][c0]      * inv0 * sigmoid_f(g0));
            attn_out[t * 4096u + qh1 * 256u + d] = half(kv_smem.rbuf[sg][r0 + 4u][c0] * inv1 * sigmoid_f(g1));
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 15. HARDWARE BF16 MMA QSA INDEXER SCORE (BM=8 tokens = 32 IQ rows, BN=64 blocks, K=128)
//     Replaces 2M-TG scalar qsa_indexer_score for T >= 2! 16x less IQ & 32x less block_keys reads!
//     Grid: ((num_blocks + 63)/64, (T + 7)/8, 1), TG: (128, 1, 1)
// ============================================================================
kernel void qsa_indexer_score_mma(
    device const bfloat* IQ [[buffer(0)]],          // [T, 4, 128]
    device const uint4* block_keys [[buffer(1)]],  // [cap_pages*64, 16] uint4 (128 bfloat)
    device ushort* scores [[buffer(2)]],            // [T, num_blocks]
    constant uint& past_len [[buffer(3)]],
    constant uint& num_blocks [[buffer(4)]],
    constant uint& T [[buffer(5)]],
    device const uint* page_table [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]      // x: 64 blocks, y: 8 queries
) {
    constexpr uint M = 32, N = 64, stride = 32;
    constexpr uint lanes = 128, sub_m = 32, sub_n = 16;
    uint b0 = tg.x * N;
    uint t0 = tg.y * (M / 4);
    if (b0 >= num_blocks || t0 >= T || b0 >= ((past_len + min(T,t0 + M/4)) >> 2)) return;
    // A group never crosses a logical 64-block page.
    uint physical = qsa_blk_bf(page_table, b0, 0);
    uint sm = sg / 4, sn = sg % 4;
    threadgroup union {
        struct { bfloat a[M][stride]; bfloat b[N][stride]; } in;
        float scores[32][N];
    } tile;
    simdgroup_float8x8 acc[sub_m/8][sub_n/8];
    #pragma unroll
    for (uint i=0; i<sub_m/8; ++i)
        #pragma unroll
        for (uint j=0; j<sub_n/8; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    #pragma unroll
    for (uint k=0; k<128; k+=32) {
        #pragma unroll
        for (uint p=tid; p<M*4; p+=lanes) {
            uint r = p / 4, col = (p % 4) * 8;
            uint row = t0 * 4 + r;
            *(threadgroup uint4*)&tile.in.a[r][col] = row < T*4
                ? *(device const uint4*)(IQ + row*128 + k + col) : uint4(0u);
        }
        #pragma unroll
        for (uint p=tid; p<N*4; p+=lanes) {
            uint r = p / 4, col = (p % 4) * 8;
            *(threadgroup uint4*)&tile.in.b[r][col] = b0 + r < num_blocks
                ? block_keys[(physical + r*128 + k + col) / 8] : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks=0; ks<32; ks+=8) {
            simdgroup_bfloat8x8 a[sub_m/8], b[sub_n/8];
            #pragma unroll
            for (uint i=0; i<sub_m/8; ++i)
                simdgroup_load(a[i], &tile.in.a[sm*sub_m+i*8][ks], stride);
            #pragma unroll
            for (uint j=0; j<sub_n/8; ++j)
                simdgroup_load(b[j], &tile.in.b[sn*sub_n+j*8][ks], stride, ulong2(0,0), true);
            #pragma unroll
            for (uint i=0; i<sub_m/8; ++i)
                #pragma unroll
                for (uint j=0; j<sub_n/8; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse the input tile for contiguous stores of the four head scores.
    constexpr float inv_sqrt128 = 0.08838834764831845f;
    #pragma unroll
    for (uint slice=0; slice<M/32; ++slice) {
        #pragma unroll
        for (uint i=0; i<sub_m/8; ++i) {
            uint r = sm*sub_m + i*8;
            if (r/32 == slice) {
                #pragma unroll
                for (uint j=0; j<sub_n/8; ++j)
                    simdgroup_store(acc[i][j], &tile.scores[r%32][sn*sub_n+j*8], N);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint p=tid; p<8*N; p+=lanes) {
            uint r = (p/N)*4, c = p%N;
            uint t = t0 + slice*8 + p/N, b = b0 + c;
            if (t<T && b<num_blocks) {
                float s = max(tile.scores[r][c],0.0f) + max(tile.scores[r+1][c],0.0f) +
                          max(tile.scores[r+2][c],0.0f) + max(tile.scores[r+3][c],0.0f);
                scores[t*num_blocks+b] = b < ((past_len+t+1)>>2) ? qsa_rank_key(s*inv_sqrt128) : 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 16. 2-PASS HC DOWN+INJ GEMM FOR PREFILL (BM=32, BN=128 (+4 tail), BK=32, 4 sg = 128t)
//     Cuts 67 MB normed_buf DRAM reads by 4.5x (9 passes -> 2 passes!) with 13+ TFLOPS 2x8 MMA!
//     Grid: (2, (T+31)/32, 1), TG: (128, 1, 1)
// ============================================================================
kernel void hc_down_inj_m32_n128(
    device const uint4* W [[buffer(0)]],
    device const bfloat* S [[buffer(1)]],
    device const bfloat* B [[buffer(2)]],
    device const float* X [[buffer(3)]],           // [T, 8192]
    device float* Y [[buffer(4)]],                 // [T, N] (N = 260 or 256)
    constant uint& N [[buffer(5)]],
    constant uint& T [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]      // x: 0..1 (cols 0..127, 128..259), y: m_tile
) {
    uint m0 = tg.y * 32u;
    if (m0 >= T) return;
    uint n0 = tg.x * 128u;
    bool has_tail = (tg.x == 1u && N == 260u);

    threadgroup half As[32][32];  // 2 KB
    threadgroup half Bs[136][32]; // 8.5 KB (0..127 main, 128..131 tail cols 256..259, 132..135 zero)

    if (has_tail && tid < 32u) {
        *(threadgroup uint2*)(&Bs[132u + (tid >> 3)][(tid & 7u) << 2]) = uint2(0u);
    }

    uint sg_m = sg >> 1; // 0..1 -> 16 rows (2 MMA tiles)
    uint sg_n = sg & 1u; // 0..1 -> 64 cols (8 MMA tiles)
    simdgroup_float8x8 acc[2][8];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    simdgroup_float8x8 acc_tail[2];
    acc_tail[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_tail[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint ar = tid >> 2;          // 0..31
    uint ac = (tid & 3u) << 3;   // 0, 8, 16, 24
    uint gm = m0 + ar;
    uint gn = n0 + tid;          // 128 threads -> 1 row each!

    for (uint g = 0u; g < 128u; ++g) {
        uint k0 = g << 6;
        half sc = half(float(S[gn * 128u + g]));
        half bi = half(float(B[gn * 128u + g]));
        half sc_t = 0.0h, bi_t = 0.0h;
        if (has_tail && tid < 4u) {
            uint gt = 256u + tid;
            sc_t = half(float(S[gt * 128u + g]));
            bi_t = half(float(B[gt * 128u + g]));
        }

        #pragma unroll
        for (uint hk = 0u; hk < 2u; ++hk) {
            uint kk = k0 + (hk << 5);
            if (gm < T) {
                device const float4* xp = (device const float4*)(X + gm * 8192u + kk + ac);
                *(threadgroup half4*)(&As[ar][ac + 0]) = half4(xp[0]);
                *(threadgroup half4*)(&As[ar][ac + 4]) = half4(xp[1]);
            } else {
                *(threadgroup half4*)(&As[ar][ac + 0]) = half4(0.0h);
                *(threadgroup half4*)(&As[ar][ac + 4]) = half4(0.0h);
            }
            uint w_off = gn * 512u + (kk >> 4);
            uint4 w0 = W[w_off];
            uint4 w1 = W[w_off + 1u];
            *(threadgroup half4*)(&Bs[tid][0])  = half4(as_type<uchar4>(w0.x)) * sc + bi;
            *(threadgroup half4*)(&Bs[tid][4])  = half4(as_type<uchar4>(w0.y)) * sc + bi;
            *(threadgroup half4*)(&Bs[tid][8])  = half4(as_type<uchar4>(w0.z)) * sc + bi;
            *(threadgroup half4*)(&Bs[tid][12]) = half4(as_type<uchar4>(w0.w)) * sc + bi;
            *(threadgroup half4*)(&Bs[tid][16]) = half4(as_type<uchar4>(w1.x)) * sc + bi;
            *(threadgroup half4*)(&Bs[tid][20]) = half4(as_type<uchar4>(w1.y)) * sc + bi;
            *(threadgroup half4*)(&Bs[tid][24]) = half4(as_type<uchar4>(w1.z)) * sc + bi;
            *(threadgroup half4*)(&Bs[tid][28]) = half4(as_type<uchar4>(w1.w)) * sc + bi;

            if (has_tail && tid < 4u) {
                uint wt_off = (256u + tid) * 512u + (kk >> 4);
                uint4 wt0 = W[wt_off];
                uint4 wt1 = W[wt_off + 1u];
                uint tr = 128u + tid;
                *(threadgroup half4*)(&Bs[tr][0])  = half4(as_type<uchar4>(wt0.x)) * sc_t + bi_t;
                *(threadgroup half4*)(&Bs[tr][4])  = half4(as_type<uchar4>(wt0.y)) * sc_t + bi_t;
                *(threadgroup half4*)(&Bs[tr][8])  = half4(as_type<uchar4>(wt0.z)) * sc_t + bi_t;
                *(threadgroup half4*)(&Bs[tr][12]) = half4(as_type<uchar4>(wt0.w)) * sc_t + bi_t;
                *(threadgroup half4*)(&Bs[tr][16]) = half4(as_type<uchar4>(wt1.x)) * sc_t + bi_t;
                *(threadgroup half4*)(&Bs[tr][20]) = half4(as_type<uchar4>(wt1.y)) * sc_t + bi_t;
                *(threadgroup half4*)(&Bs[tr][24]) = half4(as_type<uchar4>(wt1.z)) * sc_t + bi_t;
                *(threadgroup half4*)(&Bs[tr][28]) = half4(as_type<uchar4>(wt1.w)) * sc_t + bi_t;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a0, a1, b[8];
                simdgroup_load(a0, &As[sg_m * 16u + 0u][ks], 32);
                simdgroup_load(a1, &As[sg_m * 16u + 8u][ks], 32);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) simdgroup_load(b[j], &Bs[sg_n * 64u + j * 8u][ks], 32, ulong2(0, 0), true);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    simdgroup_multiply_accumulate(acc[0][j], a0, b[j], acc[0][j]);
                    simdgroup_multiply_accumulate(acc[1][j], a1, b[j], acc[1][j]);
                }
                if (has_tail && sg_n == 0u) {
                    simdgroup_half8x8 bt;
                    simdgroup_load(bt, &Bs[128u][ks], 32, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc_tail[0], a0, bt, acc_tail[0]);
                    simdgroup_multiply_accumulate(acc_tail[1], a1, bt, acc_tail[1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (m0 + 32u <= T) {
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i)
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j)
                simdgroup_store(acc[i][j], Y + (m0 + sg_m * 16u + i * 8u) * N + (n0 + sg_n * 64u + j * 8u), N);
    } else {
        threadgroup float Cs[16][128];
        for (uint hm = 0u; hm < 2u; ++hm) {
            if (sg_m == hm) {
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 8u; ++j)
                        simdgroup_store(acc[i][j], &Cs[i * 8u][sg_n * 64u + j * 8u], 128);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 2048u; idx += 128u) {
                uint r = idx >> 7, c = idx & 127u;
                uint gr = m0 + hm * 16u + r;
                if (gr < T) Y[gr * N + (n0 + c)] = Cs[r][c];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (has_tail) {
        threadgroup float Ct[32][8];
        if (sg_n == 0u) {
            simdgroup_store(acc_tail[0], &Ct[sg_m * 16u + 0u][0], 8);
            simdgroup_store(acc_tail[1], &Ct[sg_m * 16u + 8u][0], 8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {
            uint r = tid >> 2, c = tid & 3u;
            if (m0 + r < T) Y[(m0 + r) * N + 256u + c] = Ct[r][c];
        }
    }
}

// ============================================================================
// 16b. SLC-RESIDENT FP16 HC DOWN+INJ GEMM (BM=64, BN=64, BK=32, ONLY 8 KB TG MEM!)
//      Reads half normed_buf (33.5 MB < 48 MB SLC!) via direct uint4 loads (0 conversions!),
//      fast 4-col tail for tg.x==4 (N=260), Steel g-hoisted scale/bias -> 13+ TFLOPS!
//      Grid: ((N+63)/64, (T+63)/64, 1), TG: (128, 1, 1)
// ============================================================================
kernel void hc_down_inj_m64_n64_f16(
    device const uint4* W [[buffer(0)]],
    device const bfloat* S [[buffer(1)]],
    device const bfloat* B [[buffer(2)]],
    device const uint4* X [[buffer(3)]],           // [T, 1024] uint4 (= [T, 8192] half!)
    device float* Y [[buffer(4)]],                 // [T, N] (N = 260 or 256)
    constant uint& N [[buffer(5)]],
    constant uint& T [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    uint n0 = tg.x * 64u, m0 = tg.y * 64u;
    if (n0 >= N || m0 >= T) return;

    threadgroup union {
        struct {
            half As[64][32];
            half Bs[64][32];
        } ab;
        float Cs[32][64];
    } smem;

    uint sg_m = sg >> 1, sg_n = sg & 1u;
    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_r = tid >> 1, a_c = (tid & 1u) << 4;
    uint b_r = tid >> 1, b_c = (tid & 1u) << 4;
    uint gm = m0 + a_r, gn = n0 + b_r;
    bool is_tail4 = (n0 + 8u >= N); // tg.x == 4 when N == 260!

    for (uint g = 0u; g < 128u; ++g) {
        uint k0 = g << 6;
        half sc = 0.0h, bi = 0.0h;
        if (gn < N) {
            sc = half(float(S[gn * 128u + g]));
            bi = half(float(B[gn * 128u + g]));
        }
        #pragma unroll
        for (uint hk = 0u; hk < 2u; ++hk) {
            uint kk = k0 + (hk << 5);
            if (gm < T) {
                uint x_off = gm * 1024u + ((kk + a_c) >> 3);
                *(threadgroup uint4*)(&smem.ab.As[a_r][a_c + 0]) = X[x_off];
                *(threadgroup uint4*)(&smem.ab.As[a_r][a_c + 8]) = X[x_off + 1u];
            } else {
                *(threadgroup uint4*)(&smem.ab.As[a_r][a_c + 0]) = uint4(0u);
                *(threadgroup uint4*)(&smem.ab.As[a_r][a_c + 8]) = uint4(0u);
            }
            if (gn < N) {
                uint4 w = W[gn * 512u + ((kk + b_c) >> 4)];
                *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 0])  = half4(as_type<uchar4>(w.x)) * sc + bi;
                *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 4])  = half4(as_type<uchar4>(w.y)) * sc + bi;
                *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 8])  = half4(as_type<uchar4>(w.z)) * sc + bi;
                *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 12]) = half4(as_type<uchar4>(w.w)) * sc + bi;
            } else if (b_r < 8u) {
                *(threadgroup uint4*)(&smem.ab.Bs[b_r][b_c + 0]) = uint4(0u);
                *(threadgroup uint4*)(&smem.ab.Bs[b_r][b_c + 8]) = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (!is_tail4) {
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 a[4], b[4];
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i], &smem.ab.As[sg_m * 32u + i * 8u][ks], 32);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &smem.ab.Bs[sg_n * 32u + j * 8u][ks], 32, ulong2(0, 0), true);
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i)
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            } else if (sg_n == 0u) {
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 a[4], b0;
                    simdgroup_load(b0, &smem.ab.Bs[0][ks], 32, ulong2(0, 0), true);
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        simdgroup_load(a[i], &smem.ab.As[sg_m * 32u + i * 8u][ks], 32);
                        simdgroup_multiply_accumulate(acc[i][0], a[i], b0, acc[i][0]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (m0 + 64u <= T && n0 + 64u <= N) {
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i)
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j)
                simdgroup_store(acc[i][j], Y + (m0 + sg_m * 32u + i * 8u) * N + (n0 + sg_n * 32u + j * 8u), N);
    } else {
        for (uint hm = 0u; hm < 2u; ++hm) {
            if (sg_m == hm) {
                if (!is_tail4) {
                    for (uint i = 0u; i < 4u; ++i)
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_store(acc[i][j], &smem.Cs[i * 8u][sg_n * 32u + j * 8u], 64);
                } else if (sg_n == 0u) {
                    for (uint i = 0u; i < 4u; ++i)
                        simdgroup_store(acc[i][0], &smem.Cs[i * 8u][0], 64);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!is_tail4) {
                for (uint idx = tid; idx < 2048u; idx += 128u) {
                    uint r = idx >> 6, c = idx & 63u;
                    uint gr = m0 + hm * 32u + r, gc = n0 + c;
                    if (gr < T && gc < N) Y[gr * N + gc] = smem.Cs[r][c];
                }
            } else if (tid < 128u) {
                uint r = tid >> 2, c = tid & 3u;
                uint gr = m0 + hm * 32u + r, gc = n0 + c;
                if (gr < T && gc < N) Y[gr * N + gc] = smem.Cs[r][c];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 16c. SLC-Resident FP16 HC Up + Mix (BM=64, BN=64, BK=32, ONLY 8 KB TG MEM + g-hoisted!)
//      Grid: (128, (T+63)/64, 1), TG: (128, 1, 1)
kernel void hc_up_mix_m64_n64_f16(
    device const uint4* W_up [[buffer(0)]], device const bfloat* S_up [[buffer(1)]], device const bfloat* B_up [[buffer(2)]],
    device const float* raw_down [[buffer(3)]], device const half* normed [[buffer(4)]],
    device float* out_mixed [[buffer(5)]], device float4* inj_gate [[buffer(6)]],
    constant uint& T [[buffer(7)]], constant uint& N_down [[buffer(8)]],
    constant uint& for_moe [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    uint d0 = tg.x * 16u, n0 = tg.x * 64u, m0 = tg.y * 64u;
    if (m0 >= T) return;

    if (N_down == 260u && tg.x == 0u && tid < 64u && (m0 + tid) < T) {
        uint t = m0 + tid;
        device const float* ir = raw_down + t * 260u + 256u;
        inj_gate[t] = float4(2.0f * sigmoid_f(ir[0] * 0.25f), 2.0f * sigmoid_f(ir[1] * 0.25f),
                             2.0f * sigmoid_f(ir[2] * 0.25f), 2.0f * sigmoid_f(ir[3] * 0.25f));
    }

    threadgroup union {
        struct {
            half As[64][32];
            half Bs[64][32];
        } ab;
        float Cs[32][64];
    } smem;

    uint sg_m = sg >> 1, sg_n = sg & 1u;
    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_r = tid >> 1, a_c = (tid & 1u) << 4;
    uint b_r = tid >> 1, b_c = (tid & 1u) << 4;
    uint gm = m0 + a_r, gn = n0 + b_r;

    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        uint k0 = g << 6;
        half sc = half(float(S_up[gn * 4u + g])), bi = half(float(B_up[gn * 4u + g]));
        #pragma unroll
        for (uint hk = 0u; hk < 2u; ++hk) {
            uint kk = k0 + (hk << 5);
            if (gm < T) {
                device const float* rp = raw_down + gm * N_down + kk + a_c;
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) smem.ab.As[a_r][a_c + i] = half(silu_f(rp[i] * 0.25f));
            } else {
                *(threadgroup uint4*)(&smem.ab.As[a_r][a_c + 0]) = uint4(0u);
                *(threadgroup uint4*)(&smem.ab.As[a_r][a_c + 8]) = uint4(0u);
            }
            uint4 w = W_up[gn * 16u + ((kk + b_c) >> 4)];
            *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 0])  = half4(as_type<uchar4>(w.x)) * sc + bi;
            *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 4])  = half4(as_type<uchar4>(w.y)) * sc + bi;
            *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 8])  = half4(as_type<uchar4>(w.z)) * sc + bi;
            *(threadgroup half4*)(&smem.ab.Bs[b_r][b_c + 12]) = half4(as_type<uchar4>(w.w)) * sc + bi;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a[4], b[4];
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i], &smem.ab.As[sg_m * 32u + i * 8u][ks], 32);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &smem.ab.Bs[sg_n * 32u + j * 8u][ks], 32, ulong2(0, 0), true);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i)
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint hm = 0u; hm < 2u; ++hm) {
        if (sg_m == hm) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_store(acc[i][j], &smem.Cs[i * 8u][sg_n * 32u + j * 8u], 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint idx = tid; idx < 512u; idx += 128u) {
            uint r = idx >> 4, di = idx & 15u;
            uint t = m0 + hm * 32u + r;
            if (t < T) {
                uint d = d0 + di, nb = t * 8192u + d;
                float v = sigmoid_f(smem.Cs[r][di * 4u + 0u]) * float(normed[nb]) +
                          sigmoid_f(smem.Cs[r][di * 4u + 1u]) * float(normed[nb + 2048u]) +
                          sigmoid_f(smem.Cs[r][di * 4u + 2u]) * float(normed[nb + 4096u]) +
                          sigmoid_f(smem.Cs[r][di * 4u + 3u]) * float(normed[nb + 6144u]);
                // Prefill router, shared expert and grouped Q6 kernels read packed half.
                // Attention, DFlash taps and the final head consume float.
                uint idx = t * 2048u + d;
                if (for_moe) ((device half*)out_mixed)[idx] = half(0.25f * v);
                else out_mixed[idx] = 0.25f * v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}



// 16d. Fused Prefill HC Down+Inj (BM=32, BN=32, BK=32, 64t, padded [40], 5 KB SMEM -> 6 TGs/core!)
//      Hoisted n0<256u vs tail4; directly writes half silu(y*0.25) -> Y_silu[T, 256] AND float4 inj_gate[T]!
//      Grid: ((N+31)/32, (T+31)/32, 1), TG: (64, 1, 1)
kernel void hc_down_inj_m32_n32_f16_fused(
    device const uint4* W [[buffer(0)]], device const bfloat* S [[buffer(1)]], device const bfloat* B [[buffer(2)]],
    device const uint4* X [[buffer(3)]], device half* Y_silu [[buffer(4)]], device float4* inj_gate [[buffer(5)]],
    constant uint& N [[buffer(6)]], constant uint& T [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    uint n0 = tg.x * 32u, m0 = tg.y * 32u;
    if (n0 >= N || m0 >= T) return;
    threadgroup union { struct { half As[32][40]; half Bs[32][40]; } ab; float Cs[32][32]; } smem;
    uint r = tid >> 1, c = (tid & 1u) << 4;
    uint gm = m0 + r, gn = n0 + r;

    if (n0 < 256u) {
        simdgroup_float8x8 acc[2][4];
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i)
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint g = 0u; g < 128u; ++g) {
            uint k0 = g << 6;
            half sc = half(float(S[gn * 128u + g])), bi = half(float(B[gn * 128u + g]));
            #pragma unroll
            for (uint hk = 0u; hk < 2u; ++hk) {
                uint kk = k0 + (hk << 5);
                if (gm < T) {
                    uint xo = gm * 1024u + ((kk + c) >> 3);
                    *(threadgroup uint4*)(&smem.ab.As[r][c + 0]) = X[xo];
                    *(threadgroup uint4*)(&smem.ab.As[r][c + 8]) = X[xo + 1u];
                } else {
                    *(threadgroup uint4*)(&smem.ab.As[r][c + 0]) = uint4(0u);
                    *(threadgroup uint4*)(&smem.ab.As[r][c + 8]) = uint4(0u);
                }
                uint4 w = W[gn * 512u + ((kk + c) >> 4)];
                *(threadgroup half4*)(&smem.ab.Bs[r][c + 0])  = half4(as_type<uchar4>(w.x)) * sc + bi;
                *(threadgroup half4*)(&smem.ab.Bs[r][c + 4])  = half4(as_type<uchar4>(w.y)) * sc + bi;
                *(threadgroup half4*)(&smem.ab.Bs[r][c + 8])  = half4(as_type<uchar4>(w.z)) * sc + bi;
                *(threadgroup half4*)(&smem.ab.Bs[r][c + 12]) = half4(as_type<uchar4>(w.w)) * sc + bi;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 a0, a1, b[4];
                    simdgroup_load(a0, &smem.ab.As[sg * 16u + 0u][ks], 40);
                    simdgroup_load(a1, &smem.ab.As[sg * 16u + 8u][ks], 40);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &smem.ab.Bs[j * 8u][ks], 40, ulong2(0, 0), true);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        simdgroup_multiply_accumulate(acc[0][j], a0, b[j], acc[0][j]);
                        simdgroup_multiply_accumulate(acc[1][j], a1, b[j], acc[1][j]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i)
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j)
                simdgroup_store(acc[i][j], &smem.Cs[sg * 16u + i * 8u][j * 8u], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gm < T) {
            device half4* dst = (device half4*)(Y_silu + gm * 256u + n0 + c);
            #pragma unroll
            for (uint u = 0u; u < 4u; ++u) {
                float4 v = *(threadgroup float4*)(&smem.Cs[r][c + u * 4u]) * 0.25f;
                dst[u] = half4(silu_f(v.x), silu_f(v.y), silu_f(v.z), silu_f(v.w));
            }
        }
    } else {
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        if (r >= 4u && r < 8u) {
            *(threadgroup uint4*)(&smem.ab.Bs[r][c + 0]) = uint4(0u);
            *(threadgroup uint4*)(&smem.ab.Bs[r][c + 8]) = uint4(0u);
        }
        for (uint g = 0u; g < 128u; ++g) {
            uint k0 = g << 6;
            half sc = (r < 4u) ? half(float(S[(256u + r) * 128u + g])) : 0.0h;
            half bi = (r < 4u) ? half(float(B[(256u + r) * 128u + g])) : 0.0h;
            #pragma unroll
            for (uint hk = 0u; hk < 2u; ++hk) {
                uint kk = k0 + (hk << 5);
                if (gm < T) {
                    uint xo = gm * 1024u + ((kk + c) >> 3);
                    *(threadgroup uint4*)(&smem.ab.As[r][c + 0]) = X[xo];
                    *(threadgroup uint4*)(&smem.ab.As[r][c + 8]) = X[xo + 1u];
                } else {
                    *(threadgroup uint4*)(&smem.ab.As[r][c + 0]) = uint4(0u);
                    *(threadgroup uint4*)(&smem.ab.As[r][c + 8]) = uint4(0u);
                }
                if (r < 4u) {
                    uint4 w = W[(256u + r) * 512u + ((kk + c) >> 4)];
                    *(threadgroup half4*)(&smem.ab.Bs[r][c + 0])  = half4(as_type<uchar4>(w.x)) * sc + bi;
                    *(threadgroup half4*)(&smem.ab.Bs[r][c + 4])  = half4(as_type<uchar4>(w.y)) * sc + bi;
                    *(threadgroup half4*)(&smem.ab.Bs[r][c + 8])  = half4(as_type<uchar4>(w.z)) * sc + bi;
                    *(threadgroup half4*)(&smem.ab.Bs[r][c + 12]) = half4(as_type<uchar4>(w.w)) * sc + bi;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 a0, a1, b0;
                    simdgroup_load(a0, &smem.ab.As[sg * 16u + 0u][ks], 40);
                    simdgroup_load(a1, &smem.ab.As[sg * 16u + 8u][ks], 40);
                    simdgroup_load(b0, &smem.ab.Bs[0][ks], 40, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0, a0, b0, acc0);
                    simdgroup_multiply_accumulate(acc1, a1, b0, acc1);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        simdgroup_store(acc0, &smem.Cs[sg * 16u + 0u][0], 32);
        simdgroup_store(acc1, &smem.Cs[sg * 16u + 8u][0], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u && m0 + tid < T) {
            float4 v = *(threadgroup float4*)(&smem.Cs[tid][0]) * 0.25f;
            inj_gate[m0 + tid] = float4(2.0f * sigmoid_f(v.x), 2.0f * sigmoid_f(v.y), 2.0f * sigmoid_f(v.z), 2.0f * sigmoid_f(v.w));
        }
    }
}

// 16e. Prefill HC Up+Mix reading pre-SiLU'd half[T, 256] + half4 normed (BM=32, BN=32, BK=32, 64t, padded [40])!
//      Grid: (256, (T+31)/32, 1), TG: (64, 1, 1) -> 1 half4/float4 per thread!
kernel void hc_up_mix_m32_n32_f16_presilu(
    device const uint4* W_up [[buffer(0)]], device const bfloat* S_up [[buffer(1)]], device const bfloat* B_up [[buffer(2)]],
    device const uint4* silu_down [[buffer(3)]], device const half4* normed4 [[buffer(4)]],
    device void* out_mixed [[buffer(5)]], constant uint& T [[buffer(6)]], constant uint& out_f16 [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    uint d4_0 = tg.x * 2u;
    uint n0 = tg.x * 32u, m0 = tg.y * 32u;
    if (m0 >= T) return;
    threadgroup union { struct { half As[32][40]; half Bs[32][40]; } ab; float Cs[32][32]; } smem;
    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint r = tid >> 1, c = (tid & 1u) << 4;
    uint gm = m0 + r, gn = n0 + r;

    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        uint k0 = g << 6;
        half sc = half(float(S_up[gn * 4u + g])), bi = half(float(B_up[gn * 4u + g]));
        #pragma unroll
        for (uint hk = 0u; hk < 2u; ++hk) {
            uint kk = k0 + (hk << 5);
            if (gm < T) {
                uint xo = gm * 32u + ((kk + c) >> 3);
                *(threadgroup uint4*)(&smem.ab.As[r][c + 0]) = silu_down[xo];
                *(threadgroup uint4*)(&smem.ab.As[r][c + 8]) = silu_down[xo + 1u];
            } else {
                *(threadgroup uint4*)(&smem.ab.As[r][c + 0]) = uint4(0u);
                *(threadgroup uint4*)(&smem.ab.As[r][c + 8]) = uint4(0u);
            }
            uint4 w = W_up[gn * 16u + ((kk + c) >> 4)];
            *(threadgroup half4*)(&smem.ab.Bs[r][c + 0])  = half4(as_type<uchar4>(w.x)) * sc + bi;
            *(threadgroup half4*)(&smem.ab.Bs[r][c + 4])  = half4(as_type<uchar4>(w.y)) * sc + bi;
            *(threadgroup half4*)(&smem.ab.Bs[r][c + 8])  = half4(as_type<uchar4>(w.z)) * sc + bi;
            *(threadgroup half4*)(&smem.ab.Bs[r][c + 12]) = half4(as_type<uchar4>(w.w)) * sc + bi;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a0, a1, b[4];
                simdgroup_load(a0, &smem.ab.As[sg * 16u + 0u][ks], 40);
                simdgroup_load(a1, &smem.ab.As[sg * 16u + 8u][ks], 40);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &smem.ab.Bs[j * 8u][ks], 40, ulong2(0, 0), true);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[0][j], a0, b[j], acc[0][j]);
                    simdgroup_multiply_accumulate(acc[1][j], a1, b[j], acc[1][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            simdgroup_store(acc[i][j], &smem.Cs[sg * 16u + i * 8u][j * 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rr = tid >> 1, g4 = tid & 1u;
    uint t = m0 + rr;
    if (t < T) {
        uint nb4 = t * 2048u + d4_0 + g4;
        float4 n0_v = float4(normed4[nb4]);
        float4 n1_v = float4(normed4[nb4 + 512u]);
        float4 n2_v = float4(normed4[nb4 + 1024u]);
        float4 n3_v = float4(normed4[nb4 + 1536u]);
        uint c0 = g4 * 16u;
        float4 w0 = float4(sigmoid_f(smem.Cs[rr][c0 + 0u]),  sigmoid_f(smem.Cs[rr][c0 + 4u]),  sigmoid_f(smem.Cs[rr][c0 + 8u]),  sigmoid_f(smem.Cs[rr][c0 + 12u]));
        float4 w1 = float4(sigmoid_f(smem.Cs[rr][c0 + 1u]),  sigmoid_f(smem.Cs[rr][c0 + 5u]),  sigmoid_f(smem.Cs[rr][c0 + 9u]),  sigmoid_f(smem.Cs[rr][c0 + 13u]));
        float4 w2 = float4(sigmoid_f(smem.Cs[rr][c0 + 2u]),  sigmoid_f(smem.Cs[rr][c0 + 6u]),  sigmoid_f(smem.Cs[rr][c0 + 10u]), sigmoid_f(smem.Cs[rr][c0 + 14u]));
        float4 w3 = float4(sigmoid_f(smem.Cs[rr][c0 + 3u]),  sigmoid_f(smem.Cs[rr][c0 + 7u]),  sigmoid_f(smem.Cs[rr][c0 + 11u]), sigmoid_f(smem.Cs[rr][c0 + 15u]));
        float4 res = (w0 * n0_v + w1 * n1_v + w2 * n2_v + w3 * n3_v) * 0.25f;
        if (out_f16) ((device half4*)out_mixed)[t * 512u + d4_0 + g4] = half4(res);
        else         ((device float4*)out_mixed)[t * 512u + d4_0 + g4] = res;
    }
}

// Each expert / split writes one disjoint row. Reduce in slot order so that
// floating point results do not depend on the GPU's threadgroup ordering.
kernel void q4_reduce_rows(device const float4* partial [[buffer(0)]],
        device const float4* gate [[buffer(1)]], device float4* H [[buffer(2)]],
        constant uint& n [[buffer(3)]], uint2 p [[thread_position_in_grid]]) {
    uint t=p.y, col=p.x;
    float4 v=partial[(t*n)*512u+col];
    for (uint j=1;j<n;++j) v+=partial[(t*n+j)*512u+col];
    float4 w=gate[t];
    for (uint j=0;j<4;++j) H[(t*4+j)*512u+col]+=v*w[j];
}
