#include <metal_stdlib>
using namespace metal;

// Pure DRAM read benchmark: read 128-bit uint4s across a huge buffer
kernel void stream_read_u4(
    device const uint4* src [[buffer(0)]],
    device uint4* dst [[buffer(1)]],
    constant uint& n_u4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint grid_size [[threads_per_grid]]
) {
    uint4 acc = uint4(0);
    for (uint i = gid; i < n_u4; i += grid_size) {
        acc ^= src[i];
    }
    if (acc.x == 0xdeadbeefu && acc.y == 0x12345678u) {
        dst[gid & 1023u] = acc;
    }
}

// Q8 group=64 GEMV microbenchmark: y[N] = W[N, K] * x[K]
// W packed as uint32 [N, K/4], scales/biases as bfloat [N, K/64]
// Each simdgroup (32 lanes) computes 1 or 4 rows? Let's test!
kernel void q8_g64_gemv_test(
    device const uint4* W [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    uint tid [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    // 4 simdgroups per threadgroup, each simdgroup computes 2 rows (8 rows/TG)
    constexpr uint SG_PER_TG = 4;
    constexpr uint ROWS_PER_SG = 2;
    uint row0 = (tg_id * SG_PER_TG + sg_id) * ROWS_PER_SG;
    if (row0 >= N) return;

    uint k_groups = K >> 6; // K / 64
    uint row_u4_stride = K >> 4; // K / 16 (since 1 uint4 = 16 bytes = 16 int8s)

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    bool has1 = (row0 + 1 < N);

    // Each lane handles 2 groups? No: 32 lanes * 16 elements = 512 elements per step!
    // Actually: 1 group = 64 elements = 4 uint4s.
    // Assign 4 lanes per group -> 32 lanes cover 8 groups = 512 elements per iter!
    uint g_in_step = tid >> 2;      // 0..7
    uint u4_in_g = tid & 3;         // 0..3 (each uint4 = 16 elements)

    for (uint g_base = 0; g_base < k_groups; g_base += 8) {
        uint g = g_base + g_in_step;
        if (g < k_groups) {
            uint k_base = (g << 6) + (u4_in_g << 4);
            float4 x0 = *(device const float4*)(x + k_base);
            float4 x1 = *(device const float4*)(x + k_base + 4);
            float4 x2 = *(device const float4*)(x + k_base + 8);
            float4 x3 = *(device const float4*)(x + k_base + 12);
            float xsum = (x0.x+x0.y+x0.z+x0.w) + (x1.x+x1.y+x1.z+x1.w) +
                         (x2.x+x2.y+x2.z+x2.w) + (x3.x+x3.y+x3.z+x3.w);

            uint w_off0 = row0 * row_u4_stride + (g << 2) + u4_in_g;
            uint4 w0 = W[w_off0];
            float s0 = float(scales[row0 * k_groups + g]);
            float b0 = float(biases[row0 * k_groups + g]);
            uchar4 c0 = as_type<uchar4>(w0.x);
            uchar4 c1 = as_type<uchar4>(w0.y);
            uchar4 c2 = as_type<uchar4>(w0.z);
            uchar4 c3 = as_type<uchar4>(w0.w);
            float d0 = dot(float4(c0), x0) + dot(float4(c1), x1) +
                       dot(float4(c2), x2) + dot(float4(c3), x3);
            acc0 += d0 * s0 + xsum * b0;

            if (has1) {
                uint4 w1 = W[w_off0 + row_u4_stride];
                float s1 = float(scales[(row0 + 1) * k_groups + g]);
                float b1 = float(biases[(row0 + 1) * k_groups + g]);
                uchar4 e0 = as_type<uchar4>(w1.x);
                uchar4 e1 = as_type<uchar4>(w1.y);
                uchar4 e2 = as_type<uchar4>(w1.z);
                uchar4 e3 = as_type<uchar4>(w1.w);
                float d1 = dot(float4(e0), x0) + dot(float4(e1), x1) +
                           dot(float4(e2), x2) + dot(float4(e3), x3);
                acc1 += d1 * s1 + xsum * b1;
            }
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (tid == 0) {
        y[row0] = acc0;
        if (has1) y[row0 + 1] = acc1;
    }
}
