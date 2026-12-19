#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <vector>
#include <algorithm>

static const char* kSrc = R"(
#include <metal_stdlib>
using namespace metal;
kernel void noop_k(device float* a [[buffer(0)]], uint id [[thread_position_in_grid]]) {
    if (id == 0) a[0] = a[0] + 1.0f;
}
kernel void read_u4(device const uint4* src [[buffer(0)]], device uint4* dst [[buffer(1)]],
                    constant uint& n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gs [[threads_per_grid]]) {
    uint4 acc = uint4(0);
    for (uint i = gid; i < n; i += gs) acc ^= src[i];
    if (acc.x == 0xdeadbeefu) dst[gid & 1023u] = acc;
}
)";

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSrc] options:nil error:&err];
        auto pNoop = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"noop_k"] error:&err];
        auto pRead = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"read_u4"] error:&err];

        // 1. Measure 600 serial dispatches barrier tax vs 600 concurrent dispatches
        id<MTLBuffer> dummy = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        auto test_barriers = [&](const char* name, bool concurrent, bool add_barrier) {
            std::vector<double> ts;
            for (int it = 0; it < 15; ++it) {
                id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc = concurrent
                    ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                    : [cb computeCommandEncoder];
                [enc setComputePipelineState:pNoop];
                [enc setBuffer:dummy offset:0 atIndex:0];
                for (int i = 0; i < 600; ++i) {
                    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                    if (concurrent && add_barrier) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (it >= 3) ts.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
            }
            std::sort(ts.begin(), ts.end());
            printf("%-38s: %.3f ms (%.2f us/dispatch)\n", name, ts[ts.size()/2], ts[ts.size()/2]*1000.0/600.0);
        };
        test_barriers("600x noop Serial", false, false);
        test_barriers("600x noop Concurrent + Barrier", true, true);
        test_barriers("600x noop Concurrent NO Barrier", true, false);

        // 2. Measure 2 GiB read bandwidth: Shared vs Private vs Untracked
        size_t bytes = 2ULL * 1024 * 1024 * 1024;
        uint32_t n = (uint32_t)(bytes / 16);
        id<MTLBuffer> dst = [dev newBufferWithLength:16384 options:MTLResourceStorageModeShared];
        auto test_mem = [&](const char* name, MTLResourceOptions opts) {
            id<MTLBuffer> src = [dev newBufferWithLength:bytes options:opts];
            if ((opts & MTLResourceStorageModeMask) == MTLResourceStorageModeShared) memset(src.contents, 0x5A, bytes);
            else {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl fillBuffer:src range:NSMakeRange(0, bytes) value:0x5A];
                [bl endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            std::vector<double> ts;
            for (int it = 0; it < 12; ++it) {
                id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pRead];
                [enc setBuffer:src offset:0 atIndex:0]; [enc setBuffer:dst offset:0 atIndex:1]; [enc setBytes:&n length:4 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(40*32,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (it >= 3) ts.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
            }
            std::sort(ts.begin(), ts.end());
            double m = ts[ts.size()/2];
            printf("%-38s: %.3f ms -> %.1f GB/s\n", name, m, (bytes / 1e6) / m);
        };
        test_mem("2 GiB Shared (Tracked)", MTLResourceStorageModeShared);
        test_mem("2 GiB Shared (Untracked)", MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked);
        test_mem("2 GiB Private (Untracked)", MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked);
    }
    return 0;
}
