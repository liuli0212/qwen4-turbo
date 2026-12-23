#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "safetensors.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace q4t::mtl {

inline id<MTLBuffer> alloc_shared_buffer(id<MTLDevice> dev, size_t bytes, const char* context = "MTLBuffer") {
    const size_t sz = std::max<size_t>(256u, (bytes + 255u) & ~size_t(255u));
    id<MTLBuffer> buf = [dev newBufferWithLength:sz
                                         options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!buf) throw std::runtime_error(std::string(context) + " allocation failed (" + std::to_string(sz) + " bytes)");
    return buf;
}

using Pipeline = id<MTLComputePipelineState>;

struct ShaderLibrary {
    id<MTLLibrary> lib = nil;
    std::string label;

    Pipeline make(const char* name) const {
        // Each engine starts with an empty pipeline set until its shaders load.
        if (!lib) return nil;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) throw std::runtime_error(std::string("Missing ") + label + " kernel: " + name);
        NSError* err = nil;
        Pipeline pipe = [lib.device newComputePipelineStateWithFunction:fn error:&err];
        if (!pipe) {
            throw std::runtime_error(label + " kernel pipeline failed (" + name + "): " +
                                     [[err localizedDescription] UTF8String]);
        }
        return pipe;
    }
};

inline ShaderLibrary compile_metal_library(id<MTLDevice> dev, const std::string& shader_path,
                                            const std::string& label,
                                           NSDictionary* macros = nil) {
    NSError* err = nil;
    NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:shader_path.c_str()]
                                              encoding:NSUTF8StringEncoding
                                                 error:&err];
    if (!src) throw std::runtime_error(std::string("Failed to read ") + label + " shader: " + shader_path);
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeFast;
    if (macros) opts.preprocessorMacros = macros;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
        throw std::runtime_error(label + " shader compile failed:\n" +
                                 std::string([[err localizedDescription] UTF8String]));
    }
    return {lib, label};
}

inline id<MTLBuffer> copy_tensor_to_buffer(id<MTLDevice> dev, const SafetensorsLoader& st,
                                           const std::string& name, const char* context = "MTLBuffer") {
    const auto& t = st.get(name);
    id<MTLBuffer> buf = alloc_shared_buffer(dev, t.nbytes, context);
    if (t.nbytes) std::memcpy(buf.contents, t.data, t.nbytes);
    return buf;
}

template <typename T>
inline void set_const(id<MTLComputeCommandEncoder> enc, const T& value, NSUInteger index) {
    [enc setBytes:&value length:sizeof(T) atIndex:index];
}

} // namespace q4t::mtl
