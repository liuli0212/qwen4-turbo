#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <vector>
#include <algorithm>

int main(int argc, char** argv) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        printf("GPU: %s\n", [[dev name] UTF8String]);
        printf("Max recommended working set: %.2f GB\n", dev.recommendedMaxWorkingSetSize / 1e9);

        NSError* err = nil;
        auto exe_dir = std::filesystem::weakly_canonical(argv[0]).parent_path();
        NSString* src = nil;
        for (const auto& cand : {exe_dir / "bw_bench.metal", exe_dir / "bench" / "bw_bench.metal",
                                 std::filesystem::path("bench/bw_bench.metal"), std::filesystem::path("bw_bench.metal")}) {
            if (std::filesystem::exists(cand)) {
                src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:cand.c_str()] encoding:NSUTF8StringEncoding error:&err];
                break;
            }
        }
        if (!src) {
            fprintf(stderr, "Metal source not found: %s\n", err ? [[err localizedDescription] UTF8String] : "bw_bench.metal");
            return 1;
        }
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.fastMathEnabled = YES;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "Compile error: %s\n", [[err localizedDescription] UTF8String]);
            return 1;
        }

        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLComputePipelineState> p_stream = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"stream_read_u4"] error:&err];
        id<MTLComputePipelineState> p_q8 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"q8_g64_gemv_test"] error:&err];

        // 1. STREAM Read across 1 GB buffer (larger than M4 Max SLC!)
        const size_t bytes = 1024ULL * 1024 * 1024; // 1 GiB
        uint32_t n_u4 = (uint32_t)(bytes / 16);
        id<MTLBuffer> bufSrc = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufDst = [dev newBufferWithLength:1024 * 16 options:MTLResourceStorageModeShared];
        memset(bufSrc.contents, 0x5A, bytes);

        auto benchStream = [&](int iters) {
            std::vector<double> times;
            for (int it = 0; it < iters; ++it) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_stream];
                [enc setBuffer:bufSrc offset:0 atIndex:0];
                [enc setBuffer:bufDst offset:0 atIndex:1];
                [enc setBytes:&n_u4 length:4 atIndex:2];
                // 40 GPU cores * 16 TGs * 256 threads = 163,840 threads
                [enc dispatchThreadgroups:MTLSizeMake(40 * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                double dt = cb.GPUEndTime - cb.GPUStartTime;
                if (it >= 2) times.push_back(dt);
            }
            std::sort(times.begin(), times.end());
            double med = times[times.size()/2];
            double best = times[0];
            printf("STREAM 1 GiB Read: median=%.3f ms (%.1f GB/s), best=%.3f ms (%.1f GB/s)\n",
                   med*1e3, (bytes / med) / 1e9, best*1e3, (bytes / best) / 1e9);
        };
        benchStream(15);

        // 2. Q8_g64 GEMV benchmark at lm_head size: N=248320, K=2048 (~540 MB)
        uint32_t N = 248320, K = 2048;
        size_t w_bytes = (size_t)N * K;
        size_t sb_bytes = (size_t)N * (K / 64) * 2;
        size_t total_q8 = w_bytes + 2 * sb_bytes;
        id<MTLBuffer> bufW = [dev newBufferWithLength:w_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufS = [dev newBufferWithLength:sb_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [dev newBufferWithLength:sb_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufX = [dev newBufferWithLength:K * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufY = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
        memset(bufW.contents, 0x33, w_bytes);
        memset(bufS.contents, 0x3F, sb_bytes);
        memset(bufB.contents, 0x00, sb_bytes);
        memset(bufX.contents, 0x3F, K * 4);

        std::vector<double> q8_times;
        for (int it = 0; it < 15; ++it) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_q8];
            [enc setBuffer:bufW offset:0 atIndex:0];
            [enc setBuffer:bufS offset:0 atIndex:1];
            [enc setBuffer:bufB offset:0 atIndex:2];
            [enc setBuffer:bufX offset:0 atIndex:3];
            [enc setBuffer:bufY offset:0 atIndex:4];
            [enc setBytes:&N length:4 atIndex:5];
            [enc setBytes:&K length:4 atIndex:6];
            uint32_t tgs = (N + 7) / 8;
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double dt = cb.GPUEndTime - cb.GPUStartTime;
            if (it >= 2) q8_times.push_back(dt);
        }
        std::sort(q8_times.begin(), q8_times.end());
        double med = q8_times[q8_times.size()/2];
        double best = q8_times[0];
        printf("Q8_g64 GEMV [248320 x 2048] (%.1f MB): median=%.3f ms (%.1f GB/s), best=%.3f ms (%.1f GB/s)\n",
               total_q8/1e6, med*1e3, (total_q8 / med) / 1e9, best*1e3, (total_q8 / best) / 1e9);
    }
    return 0;
}
