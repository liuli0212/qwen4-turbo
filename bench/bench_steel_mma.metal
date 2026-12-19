#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// 1. Pure half8x8 x half8x8 -> float8x8 compute-only roofline (NO global load inside loop!)
kernel void pure_mma_f32acc(
    device float* out [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    simdgroup_half8x8 a[4], b[4];
    simdgroup_float8x8 c[4][4];
    for (uint i = 0; i < 4u; ++i) {
        a[i] = make_filled_simdgroup_matrix<half, 8, 8>(half(0.01f * (i + 1)));
        b[i] = make_filled_simdgroup_matrix<half, 8, 8>(half(0.02f * (i + 1)));
        for (uint j = 0; j < 4u; ++j) c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint k = 0; k < 256u; ++k) { // 256 * 16 * 1024 = 4,194,304 FLOPs per sg!
        for (uint i = 0; i < 4u; ++i)
            for (uint j = 0; j < 4u; ++j)
                simdgroup_multiply_accumulate(c[i][j], a[i], b[j], c[i][j]);
    }
    threadgroup float tmp[64];
    if (sg == 0u) simdgroup_store(c[0][0], tmp, 8);
    if (tid == 0u) out[tg.x] = tmp[0];
}

// 2. Pure half8x8 x half8x8 -> half8x8 compute-only roofline!
kernel void pure_mma_f16acc(
    device float* out [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    simdgroup_half8x8 a[4], b[4], c[4][4];
    for (uint i = 0; i < 4u; ++i) {
        a[i] = make_filled_simdgroup_matrix<half, 8, 8>(half(0.01f * (i + 1)));
        b[i] = make_filled_simdgroup_matrix<half, 8, 8>(half(0.02f * (i + 1)));
        for (uint j = 0; j < 4u; ++j) c[i][j] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    }
    for (uint k = 0; k < 256u; ++k) {
        for (uint i = 0; i < 4u; ++i)
            for (uint j = 0; j < 4u; ++j)
                simdgroup_multiply_accumulate(c[i][j], a[i], b[j], c[i][j]);
    }
    threadgroup half tmp[64];
    if (sg == 0u) simdgroup_store(c[0][0], tmp, 8);
    if (tid == 0u) out[tg.x] = float(tmp[0]);
}

// 3. Q8_g64 GEMM BM=64, BN=64, BK=32 — Steel style: A[64][32] row-major, B[32][64] TRANSPOSED during dequant!
//    Why?! So simdgroup_load(b, ..., false) needs NO hardware transpose AND zero bank conflicts!
kernel void q8_steel_m64_n64_k32(
    device const uint4* W [[buffer(0)]], device const bfloat* S [[buffer(1)]], device const bfloat* B [[buffer(2)]],
    device const float* X [[buffer(3)]], device float* Y [[buffer(4)]],
    constant uint& N [[buffer(5)]], constant uint& K [[buffer(6)]], constant uint& T [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    uint n0 = tg.x * 64u, m0 = tg.y * 64u;
    threadgroup half As[64][32];
    threadgroup half Bs[64][32];
    uint sg_m = sg >> 1, sg_n = sg & 1u;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4u; ++i) for (uint j = 0; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    uint k_groups = K >> 6, row_u4 = K >> 4;
    uint r = tid >> 1, c = (tid & 1u) << 4;
    uint gm = m0 + r, gn = n0 + r;

    // Pre-fetch registers for software pipelining!
    for (uint g = 0; g < k_groups; ++g) {
        uint k0 = g << 6;
        half sc = half(float(S[gn * k_groups + g])), bi = half(float(B[gn * k_groups + g]));
        // Load BOTH K halves (64 cols) for 1 scale/bias fetch!
        for (uint half_k = 0; half_k < 2u; ++half_k) {
            uint kk = k0 + (half_k << 5);
            device const float4* xp = (device const float4*)(X + gm * K + kk + c);
            uint4 w = W[gn * row_u4 + ((kk + c) >> 4)];
            *(threadgroup half4*)(&As[r][c + 0])  = half4(xp[0]);
            *(threadgroup half4*)(&As[r][c + 4])  = half4(xp[1]);
            *(threadgroup half4*)(&As[r][c + 8])  = half4(xp[2]);
            *(threadgroup half4*)(&As[r][c + 12]) = half4(xp[3]);
            *(threadgroup half4*)(&Bs[r][c + 0])  = half4(as_type<uchar4>(w.x)) * sc + bi;
            *(threadgroup half4*)(&Bs[r][c + 4])  = half4(as_type<uchar4>(w.y)) * sc + bi;
            *(threadgroup half4*)(&Bs[r][c + 8])  = half4(as_type<uchar4>(w.z)) * sc + bi;
            *(threadgroup half4*)(&Bs[r][c + 12]) = half4(as_type<uchar4>(w.w)) * sc + bi;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a[4], b[4];
                #pragma unroll
                for (uint i = 0; i < 4u; ++i) simdgroup_load(a[i], &As[sg_m * 32u + i * 8u][ks], 32);
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) simdgroup_load(b[j], &Bs[sg_n * 32u + j * 8u][ks], 32, ulong2(0,0), true);
                #pragma unroll
                for (uint i = 0; i < 4u; ++i)
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint i = 0; i < 4u; ++i) for (uint j = 0; j < 4u; ++j)
        simdgroup_store(acc[i][j], Y + (m0 + sg_m * 32u + i * 8u) * N + (n0 + sg_n * 32u + j * 8u), N);
}

// 4. Q8_g64 GEMM BM=32, BN=64, BK=64 (128t, 2x2 sg -> 16x32 = 8 acc, HALF the barriers, 12 KB TG mem!)
kernel void q8_m32_n64_k64(
    device const uint4* W [[buffer(0)]], device const bfloat* S [[buffer(1)]], device const bfloat* B [[buffer(2)]],
    device const float* X [[buffer(3)]], device float* Y [[buffer(4)]],
    constant uint& N [[buffer(5)]], constant uint& K [[buffer(6)]], constant uint& T [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    uint n0 = tg.x * 64u, m0 = tg.y * 32u;
    threadgroup half As[32][64]; // 4 KB
    threadgroup half Bs[64][64]; // 8 KB -> total 12 KB!
    uint sg_m = sg >> 1, sg_n = sg & 1u;
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2u; ++i) for (uint j = 0; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    uint k_groups = K >> 6, row_u4 = K >> 4;
    uint ar = tid >> 2, ac = (tid & 3u) << 4; // 128t -> 32x64: 16 floats/t
    uint br0 = tid >> 2, bc = (tid & 3u) << 4; // 128t -> 32x64 x 2 rows = 64x64!
    uint gm = m0 + ar;

    for (uint g = 0; g < k_groups; ++g) {
        uint k0 = g << 6;
        device const float4* xp = (device const float4*)(X + gm * K + k0 + ac);
        *(threadgroup half4*)(&As[ar][ac + 0])  = half4(xp[0]);
        *(threadgroup half4*)(&As[ar][ac + 4])  = half4(xp[1]);
        *(threadgroup half4*)(&As[ar][ac + 8])  = half4(xp[2]);
        *(threadgroup half4*)(&As[ar][ac + 12]) = half4(xp[3]);

        uint gn0 = n0 + br0, gn1 = gn0 + 32u;
        uint4 w0 = W[gn0 * row_u4 + (g << 2) + (tid & 3u)];
        half sc0 = half(float(S[gn0 * k_groups + g])), bi0 = half(float(B[gn0 * k_groups + g]));
        *(threadgroup half4*)(&Bs[br0][bc + 0])  = half4(as_type<uchar4>(w0.x)) * sc0 + bi0;
        *(threadgroup half4*)(&Bs[br0][bc + 4])  = half4(as_type<uchar4>(w0.y)) * sc0 + bi0;
        *(threadgroup half4*)(&Bs[br0][bc + 8])  = half4(as_type<uchar4>(w0.z)) * sc0 + bi0;
        *(threadgroup half4*)(&Bs[br0][bc + 12]) = half4(as_type<uchar4>(w0.w)) * sc0 + bi0;

        uint4 w1 = W[gn1 * row_u4 + (g << 2) + (tid & 3u)];
        half sc1 = half(float(S[gn1 * k_groups + g])), bi1 = half(float(B[gn1 * k_groups + g]));
        *(threadgroup half4*)(&Bs[br0 + 32u][bc + 0])  = half4(as_type<uchar4>(w1.x)) * sc1 + bi1;
        *(threadgroup half4*)(&Bs[br0 + 32u][bc + 4])  = half4(as_type<uchar4>(w1.y)) * sc1 + bi1;
        *(threadgroup half4*)(&Bs[br0 + 32u][bc + 8])  = half4(as_type<uchar4>(w1.z)) * sc1 + bi1;
        *(threadgroup half4*)(&Bs[br0 + 32u][bc + 12]) = half4(as_type<uchar4>(w1.w)) * sc1 + bi1;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b[4];
            simdgroup_load(a0, &As[sg_m * 16u + 0u][ks], 64);
            simdgroup_load(a1, &As[sg_m * 16u + 8u][ks], 64);
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) simdgroup_load(b[j], &Bs[sg_n * 32u + j * 8u][ks], 64, ulong2(0,0), true);
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_multiply_accumulate(acc[0][j], a0, b[j], acc[0][j]);
                simdgroup_multiply_accumulate(acc[1][j], a1, b[j], acc[1][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 2u; ++i) for (uint j = 0; j < 4u; ++j)
        simdgroup_store(acc[i][j], Y + (m0 + sg_m * 16u + i * 8u) * N + (n0 + sg_n * 32u + j * 8u), N);
}

// 5. Q8_g64 GEMM BM=32, BN=32, BK=32, 64t (2 sg -> 16x32 = 8 acc, ONLY 4 KB TG mem, 2x more TGs!)
kernel void q8_m32_n32_k32_64t(
    device const uint4* W [[buffer(0)]], device const bfloat* S [[buffer(1)]], device const bfloat* B [[buffer(2)]],
    device const float* X [[buffer(3)]], device float* Y [[buffer(4)]],
    constant uint& N [[buffer(5)]], constant uint& K [[buffer(6)]], constant uint& T [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    uint n0 = tg.x * 32u, m0 = tg.y * 32u;
    threadgroup half As[32][32]; // 2 KB
    threadgroup half Bs[32][32]; // 2 KB -> ONLY 4 KB!
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2u; ++i) for (uint j = 0; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    uint k_groups = K >> 6, row_u4 = K >> 4;
    uint r = tid >> 1, c = (tid & 1u) << 4;
    uint gm = m0 + r, gn = n0 + r;
    for (uint g = 0; g < k_groups; ++g) {
        uint k0 = g << 6;
        half sc = half(float(S[gn * k_groups + g])), bi = half(float(B[gn * k_groups + g]));
        for (uint hk = 0; hk < 2u; ++hk) {
            uint kk = k0 + (hk << 5);
            device const float4* xp = (device const float4*)(X + gm * K + kk + c);
            uint4 w = W[gn * row_u4 + ((kk + c) >> 4)];
            *(threadgroup half4*)(&As[r][c + 0])  = half4(xp[0]);
            *(threadgroup half4*)(&As[r][c + 4])  = half4(xp[1]);
            *(threadgroup half4*)(&As[r][c + 8])  = half4(xp[2]);
            *(threadgroup half4*)(&As[r][c + 12]) = half4(xp[3]);
            *(threadgroup half4*)(&Bs[r][c + 0])  = half4(as_type<uchar4>(w.x)) * sc + bi;
            *(threadgroup half4*)(&Bs[r][c + 4])  = half4(as_type<uchar4>(w.y)) * sc + bi;
            *(threadgroup half4*)(&Bs[r][c + 8])  = half4(as_type<uchar4>(w.z)) * sc + bi;
            *(threadgroup half4*)(&Bs[r][c + 12]) = half4(as_type<uchar4>(w.w)) * sc + bi;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a0, a1, b[4];
                simdgroup_load(a0, &As[sg * 16u + 0u][ks], 32);
                simdgroup_load(a1, &As[sg * 16u + 8u][ks], 32);
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) simdgroup_load(b[j], &Bs[j * 8u][ks], 32, ulong2(0,0), true);
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[0][j], a0, b[j], acc[0][j]);
                    simdgroup_multiply_accumulate(acc[1][j], a1, b[j], acc[1][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint i = 0; i < 2u; ++i) for (uint j = 0; j < 4u; ++j)
        simdgroup_store(acc[i][j], Y + (m0 + sg * 16u + i * 8u) * N + (n0 + j * 8u), N);
}

// 6. Q8_g64 GEMM BM=32, BN=64, BK=32 — DOUBLE BUFFERED TG (As[2][32][32], Bs[2][64][32] -> 12 KB, 1 barrier/iter!)
kernel void q8_m32_n64_k32_db(
    device const uint4* W [[buffer(0)]], device const bfloat* S [[buffer(1)]], device const bfloat* B [[buffer(2)]],
    device const float* X [[buffer(3)]], device float* Y [[buffer(4)]],
    constant uint& N [[buffer(5)]], constant uint& K [[buffer(6)]], constant uint& T [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    uint n0 = tg.x * 64u, m0 = tg.y * 32u;
    threadgroup half As[2][32][32]; // 4 KB
    threadgroup half Bs[2][64][32]; // 8 KB -> 12 KB
    uint sg_m = sg >> 1, sg_n = sg & 1u;
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2u; ++i) for (uint j = 0; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    uint k_groups = K >> 6, row_u4 = K >> 4;
    uint ar = tid >> 2, ac = (tid & 3u) << 3;
    uint br = tid >> 1, bc = (tid & 1u) << 4;
    uint gm = m0 + ar, gn = n0 + br;

    uint n_steps = K >> 5;
    // Prologue: load step 0 into buf 0
    {
        device const float4* xp = (device const float4*)(X + gm * K + ac);
        *(threadgroup half4*)(&As[0][ar][ac + 0]) = half4(xp[0]);
        *(threadgroup half4*)(&As[0][ar][ac + 4]) = half4(xp[1]);
        uint4 w = W[gn * row_u4 + (bc >> 4)];
        half sc = half(float(S[gn * k_groups])), bi = half(float(B[gn * k_groups]));
        *(threadgroup half4*)(&Bs[0][br][bc + 0])  = half4(as_type<uchar4>(w.x)) * sc + bi;
        *(threadgroup half4*)(&Bs[0][br][bc + 4])  = half4(as_type<uchar4>(w.y)) * sc + bi;
        *(threadgroup half4*)(&Bs[0][br][bc + 8])  = half4(as_type<uchar4>(w.z)) * sc + bi;
        *(threadgroup half4*)(&Bs[0][br][bc + 12]) = half4(as_type<uchar4>(w.w)) * sc + bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint st = 0; st < n_steps; ++st) {
        uint cur = st & 1u, nxt = cur ^ 1u;
        // Prefetch next global tile into registers BEFORE MMA!
        float4 x0, x1; uint4 wn; half scn, bin;
        if (st + 1u < n_steps) {
            uint k1 = (st + 1u) << 5, g1 = k1 >> 6;
            device const float4* xp = (device const float4*)(X + gm * K + k1 + ac);
            x0 = xp[0]; x1 = xp[1];
            wn = W[gn * row_u4 + ((k1 + bc) >> 4)];
            scn = half(float(S[gn * k_groups + g1])); bin = half(float(B[gn * k_groups + g1]));
        }
        #pragma unroll
        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b[4];
            simdgroup_load(a0, &As[cur][sg_m * 16u + 0u][ks], 32);
            simdgroup_load(a1, &As[cur][sg_m * 16u + 8u][ks], 32);
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) simdgroup_load(b[j], &Bs[cur][sg_n * 32u + j * 8u][ks], 32, ulong2(0,0), true);
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_multiply_accumulate(acc[0][j], a0, b[j], acc[0][j]);
                simdgroup_multiply_accumulate(acc[1][j], a1, b[j], acc[1][j]);
            }
        }
        if (st + 1u < n_steps) {
            *(threadgroup half4*)(&As[nxt][ar][ac + 0]) = half4(x0);
            *(threadgroup half4*)(&As[nxt][ar][ac + 4]) = half4(x1);
            *(threadgroup half4*)(&Bs[nxt][br][bc + 0])  = half4(as_type<uchar4>(wn.x)) * scn + bin;
            *(threadgroup half4*)(&Bs[nxt][br][bc + 4])  = half4(as_type<uchar4>(wn.y)) * scn + bin;
            *(threadgroup half4*)(&Bs[nxt][br][bc + 8])  = half4(as_type<uchar4>(wn.z)) * scn + bin;
            *(threadgroup half4*)(&Bs[nxt][br][bc + 12]) = half4(as_type<uchar4>(wn.w)) * scn + bin;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint i = 0; i < 2u; ++i) for (uint j = 0; j < 4u; ++j)
        simdgroup_store(acc[i][j], Y + (m0 + sg_m * 16u + i * 8u) * N + (n0 + sg_n * 32u + j * 8u), N);
}
