#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <random>
#include <vector>
#include <bit>
#include <cassert>
// Build: clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation tests/qsa_bench.mm -o /tmp/qsa_bench
int main() { @autoreleasepool {
    auto dev=MTLCreateSystemDefaultDevice();
    auto q=[dev newCommandQueue];
    NSError* err=nil;
    NSString* src=[NSString stringWithContentsOfFile:@"shaders/qwen4.metal" encoding:NSUTF8StringEncoding error:&err];
    auto lib=[dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) {NSLog(@"%@",err);return 1;}
    for(unsigned width: {641,1025,8192,16384,32768,65536,131072}) {
        unsigned rows=512, past=width*4-rows;
        auto a=[dev newBufferWithLength:size_t(width)*rows*4 options:MTLResourceStorageModeShared];
        auto b=[dev newBufferWithLength:rows*512*4 options:MTLResourceStorageModeShared];
        std::vector<float> data(width*rows);
        std::mt19937 rng(42);
        for(unsigned i=0; i<width*rows; ++i) data[i]=float(rng()%100000)/4000;
        std::fill_n(data.data(),width,-0.0f);
        std::fill_n(data.data()+width*2,width,-1.0f);
        std::fill_n(data.data()+width,width,3.14f);
        for (unsigned j=0;j<width;++j) data[4*width+j]=j%256;
        auto packed=static_cast<uint16_t*>(a.contents);
        for(size_t i=0;i<data.size();++i)
            packed[i]=data[i]>0.f ? std::bit_cast<unsigned>(data[i])>>15 : 0;
        for (auto name : {@"qsa_indexer_topk512"}) {
            auto ps=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
            if (!ps) {NSLog(@"%@",err);return 1;}
            double sum=0;
            for(int i=0; i<7; ++i) {
                auto cb=[q commandBuffer];auto e=[cb computeCommandEncoder];
                [e setComputePipelineState:ps];
                [e setBuffer:a offset:0 atIndex:0];[e setBuffer:b offset:0 atIndex:1];
                [e setBytes:&past length:4 atIndex:2];[e setBytes:&width length:4 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(512,1,1)];
                [e endEncoding];[cb commit];[cb waitUntilCompleted];
                assert(cb.error==nil);
                if (i>=2) sum+=(cb.GPUEndTime-cb.GPUStartTime)*1e3;
            }
            printf("%s %u blocks %.3f ms\n",name.UTF8String,width,sum/5);
            for (unsigned r=0;r<rows;++r) {
                unsigned n=(past+r+1)/4;
                std::vector<unsigned> scores(n), actual;
                std::vector<bool> seen(n);
                for (unsigned j=0;j<n;++j) scores[j]=data[r*width+j]>0.0f ? std::bit_cast<unsigned>(data[r*width+j])>>15 : 0u;
                for (int j=0;j<512;++j) {
                    unsigned k=((unsigned*)b.contents)[r*512+j];
                    if (k>=n || seen[k]) {printf("bad index %u\n",k);return 1;} seen[k]=true;actual.push_back(scores[k]);
                }
                std::nth_element(scores.begin(),scores.begin()+511,scores.end(),std::greater<>());
                unsigned threshold=scores[511];
                std::sort(scores.begin(),scores.begin()+512,std::greater<>());
                std::sort(actual.begin(),actual.end(),std::greater<>());
                if (!std::equal(actual.begin(),actual.end(),scores.begin())) return 2;
                // Every index must match the deterministic lane order, even
                // if thousands of blocks tie for the last few positions.
                unsigned cursor=0;
                for (bool ties : {false,true})
                    for (unsigned lane=0;lane<512 && cursor<512;++lane)
                        for (unsigned j=lane;j<n && cursor<512;j+=512) {
                            unsigned v=packed[r*width+j];
                            if (ties ? v==threshold : v>threshold) {
                                if (((unsigned*)b.contents)[r*512+cursor++]!=j) return 3;
                            }
                        }
                if (cursor!=512) return 4;
            }
        }
    }
} }
