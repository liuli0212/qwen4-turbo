// clang++ -std=c++20 -O2 -fobjc-arc -framework Foundation -framework Metal tests/draft_head.mm -o /tmp/draft_head
// Run from the repository root. Synthetic Q8 values are exactly representable.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cfloat>
#include <cstdio>
#include <cstdlib>

int main() { @autoreleasepool {
    auto device = MTLCreateSystemDefaultDevice();
    auto queue = [device newCommandQueue];
    NSError* error = nil;
    auto source = [NSString stringWithContentsOfFile:@"shaders/dflash2.metal"
                                           encoding:NSUTF8StringEncoding error:&error];
    auto lib = source ? [device newLibraryWithSource:source options:nil error:&error] : nil;
    if (!lib) { NSLog(@"%@", error); return 1; }
    auto pipeline = [&](NSString* name) {
        NSError* err = nil;
        auto ps = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
        if (!ps) { NSLog(@"%@", err); std::exit(1); }
        return ps;
    };
    auto project = pipeline(@"df_lm_head_project");
    auto select = pipeline(@"df_lm_head_top16_stage1");
    auto buffer = [&](size_t n) { return [device newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    constexpr unsigned N = 248320, T = 7;
    auto w = buffer(N*2048), s = buffer(N*64), b = buffer(N*64), x = buffer(T*2048*4);
    auto rows = buffer(N*4), logits = buffer(T*N*4), values = buffer(T*16384*4), ids = buffer(values.length);
    // One nonzero per input, in different quantization groups. Repeated
    // weights exercise the exact tie order within each of the 1024 ranges.
    std::fill_n((uint16_t*)s.contents, N*32, 0x3f80);  // bf16 +1
    std::fill_n((uint16_t*)b.contents, N*32, 0xc300);  // bf16 -128
    auto weight = [](unsigned r, unsigned t) { return (r*13u + t*17u) % 37u; };
    for (unsigned t = 0; t < T; ++t) {
        unsigned k = (2047*t)/6;
        ((float*)x.contents)[t*2048 + k] = t+1;
        for (unsigned r = 0; r < N; ++r)
            ((uint8_t*)w.contents)[r*2048 + k] = weight(r, t);
    }
    for (unsigned i = 0; i < N; ++i) ((unsigned*)rows.contents)[i] = N-1-i;
    for (unsigned V : {4097u, 66037u, 156031u, N}) {
        unsigned mapped = V != N;
        auto cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [enc setComputePipelineState:project];
        unsigned i = 0;
        for (auto buf : {w, s, b, x, logits}) [enc setBuffer:buf offset:0 atIndex:i++];
        [enc setBytes:&V length:4 atIndex:5]; [enc setBytes:&T length:4 atIndex:6];
        [enc setBuffer:rows offset:0 atIndex:7]; [enc setBytes:&mapped length:4 atIndex:8];
        unsigned blocks = (V+31)/32;
        [enc dispatchThreadgroups:MTLSizeMake(blocks,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:select];
        i = 0;
        for (auto buf : {logits, values, ids}) [enc setBuffer:buf offset:0 atIndex:i++];
        [enc setBytes:&V length:4 atIndex:3]; [enc setBuffer:rows offset:0 atIndex:4];
        [enc setBytes:&mapped length:4 atIndex:5];
        [enc dispatchThreads:MTLSizeMake(1024,T,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) { NSLog(@"%@", cb.error); return 2; }

        for (unsigned t = 0; t < T; ++t) for (unsigned p = 0; p < 1024; ++p) {
            std::array<float,16> scores;
            scores.fill(-FLT_MAX);
            std::array<int,16> tokens{};
            unsigned end = std::min(V, ((p+1)*blocks/1024)*32);
            for (unsigned v = (p*blocks/1024)*32; v < end; ++v) {
                unsigned r = mapped ? N-1-v : v;
                float val = (float(weight(r,t))-128)*(t+1);
                if (((float*)logits.contents)[t*V+v] != val) {
                    std::fprintf(stderr, "projection mismatch V=%u t=%u row=%u\n", V,t,v);
                    return 3;
                }
                auto low = std::min_element(scores.begin(), scores.end());
                if (val > *low) {
                    tokens[low-scores.begin()] = r;
                    *low = val;
                }
            }
            size_t offset = (t*1024+p)*16;
            if (!std::equal(scores.begin(),scores.end(),(float*)values.contents+offset) ||
                !std::equal(tokens.begin(),tokens.end(),(int*)ids.contents+offset)) {
                std::fprintf(stderr, "top-16 mismatch V=%u t=%u partition=%u\n", V,t,p);
                return 4;
            }
        }
        std::printf("draft projection and top-16 OK (V=%u)\n", V);
    }
}}
