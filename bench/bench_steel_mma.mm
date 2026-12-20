#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <filesystem>
#include <vector>
#include <algorithm>
int main(int argc, char** argv) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError* err = nil;
        auto exe_dir = std::filesystem::weakly_canonical(argv[0]).parent_path();
        NSString* src = nil;
        for (const auto& cand : {exe_dir / "bench_steel_mma.metal", exe_dir / "bench" / "bench_steel_mma.metal",
                                 std::filesystem::path("bench/bench_steel_mma.metal"), std::filesystem::path("bench_steel_mma.metal")}) {
            if (std::filesystem::exists(cand)) {
                src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:cand.c_str()] encoding:NSUTF8StringEncoding error:&err];
                break;
            }
        }
        if (!src) { printf("Metal source not found: %s\n", err ? [[err localizedDescription] UTF8String] : "bench_steel_mma.metal"); return 1; }
        MTLCompileOptions* o = [MTLCompileOptions new]; o.mathMode = MTLMathModeFast;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:o error:&err];
        if (!lib) { printf("Compile err: %s\n", [[err localizedDescription] UTF8String]); return 1; }

        // 1. Pure MMA roofline
        id<MTLBuffer> out = [dev newBufferWithLength:4096*4 options:MTLResourceStorageModeShared];
        for (const char* k : {"pure_mma_f32acc", "pure_mma_f16acc"}) {
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithUTF8String:k]] error:&err];
            std::vector<double> ms;
            for (int it = 0; it < 15; ++it) {
                id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p]; [enc setBuffer:out offset:0 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(2048, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (it >= 3) ms.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
            }
            std::sort(ms.begin(), ms.end());
            double flops = 2048.0 * 4.0 * 256.0 * 16.0 * 1024.0;
            printf("%-22s | med=%6.3f ms | %5.2f TFLOPS (pure roofline)\n", k, ms[6], flops/(ms[6]*1e9));
        }

        // 2. Q8 GEMM variants (T=1024, N=12352, K=2048)
        uint32_t N = 12352, K = 2048, T = 1024;
        id<MTLBuffer> W = [dev newBufferWithLength:N*K options:MTLResourceStorageModeShared];
        id<MTLBuffer> S = [dev newBufferWithLength:N*(K/64)*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> B = [dev newBufferWithLength:N*(K/64)*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> X = [dev newBufferWithLength:T*K*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> Y = [dev newBufferWithLength:T*N*4 options:MTLResourceStorageModeShared];
        auto run = [&](const char* name, uint32_t bm, uint32_t bn, uint32_t tg) {
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithUTF8String:name]] error:&err];
            std::vector<double> ms;
            for (int it = 0; it < 15; ++it) {
                id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p];
                [enc setBuffer:W offset:0 atIndex:0]; [enc setBuffer:S offset:0 atIndex:1]; [enc setBuffer:B offset:0 atIndex:2];
                [enc setBuffer:X offset:0 atIndex:3]; [enc setBuffer:Y offset:0 atIndex:4];
                [enc setBytes:&N length:4 atIndex:5]; [enc setBytes:&K length:4 atIndex:6]; [enc setBytes:&T length:4 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((N+bn-1)/bn, (T+bm-1)/bm, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (it >= 3) ms.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
            }
            std::sort(ms.begin(), ms.end());
            double flops = 2.0 * T * N * K;
            printf("%-22s | med=%6.3f ms | %5.2f TFLOPS\n", name, ms[6], flops/(ms[6]*1e9));
        };
        run("q8_steel_m64_n64_k32", 64, 64, 128);
        run("q8_m32_n64_k64",       32, 64, 128);
        run("q8_m32_n32_k32_64t",   32, 32, 64);
        run("q8_m32_n64_k32_db",    32, 64, 128);
    }
    return 0;
}
