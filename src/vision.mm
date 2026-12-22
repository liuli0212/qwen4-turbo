#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "vision.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <deque>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

namespace q4t {

struct VisionEncoder::Impl {
    bool loaded = false;
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;

    id<MTLComputePipelineState> p_gemm = nil;
    id<MTLComputePipelineState> p_add_pos = nil;
    id<MTLComputePipelineState> p_ln = nil;
    id<MTLComputePipelineState> p_rope = nil;
    id<MTLComputePipelineState> p_attn = nil;

    struct LinearBF16 {
        id<MTLBuffer> w = nil;
        id<MTLBuffer> b = nil;
        uint32_t N = 0, K = 0;
    };
    struct NormBF16 {
        id<MTLBuffer> w = nil;
        id<MTLBuffer> b = nil;
    };
    struct BlockWeights {
        NormBF16 norm1, norm2;
        LinearBF16 qkv, proj, fc1, fc2;
    };

    LinearBF16 patch_proj;
    id<MTLBuffer> pos_embed = nil; // [2304, 1152] BF16
    std::vector<BlockWeights> blocks;
    NormBF16 merger_norm;
    LinearBF16 merger_fc1, merger_fc2;

    // Reusable scratch buffers (grown on demand)
    uint32_t cap_patches = 0;
    id<MTLBuffer> patch_in_buf = nil;   // [N_p, 1536] float
    id<MTLBuffer> h_buf = nil;          // [N_p, 1152] float
    id<MTLBuffer> ln_buf = nil;         // [N_p, 1152] float (reused as [N_p/4, 4608]!)
    id<MTLBuffer> qkv_buf = nil;        // [N_p, 3456] float
    id<MTLBuffer> attn_out_buf = nil;   // [N_p, 1152] float
    id<MTLBuffer> mlp_buf = nil;        // [N_p, 4304] float (reused for merger_fc1 [N_p/4, 4608]!)
    id<MTLBuffer> out_buf = nil;        // [N_p/4, 2048] float
    id<MTLBuffer> interp_idx_buf = nil; // [N_p] int4
    id<MTLBuffer> interp_w_buf = nil;   // [N_p] float4
    id<MTLBuffer> rc_buf = nil;         // [N_p] int2
    id<MTLBuffer> seg_buf = nil;        // [N_p] int2

    struct FeatKey {
        uint64_t hash;
        uint32_t grid_t, grid_h, grid_w;
        bool operator==(const FeatKey&) const = default;
    };
    struct FeatKeyHash {
        size_t operator()(const FeatKey& k) const noexcept {
            uint64_t h = k.hash;
            uint64_t g = (uint64_t(k.grid_t) << 42) ^ (uint64_t(k.grid_h) << 21) ^ uint64_t(k.grid_w);
            h ^= g + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return size_t(h);
        }
    };

    // LRU cache of encoded image embeddings keyed by (hash, grid_t, grid_h, grid_w).
    std::deque<FeatKey> lru_order;
    std::unordered_map<FeatKey, std::vector<float>, FeatKeyHash> feat_cache;
    std::vector<float> uncached_feats;

    id<MTLBuffer> alloc_buf(size_t bytes) {
        size_t sz = std::max<size_t>(256, (bytes + 255u) & ~size_t(255u));
        id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (!b) throw std::runtime_error("Vision MTLBuffer allocation failed");
        return b;
    }

    id<MTLComputePipelineState> make_pipe(const char* name) {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) throw std::runtime_error(std::string("Missing vision kernel: ") + name);
        NSError* err = nil;
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!p) throw std::runtime_error(std::string("Vision pipeline failed: ") + [[err localizedDescription] UTF8String]);
        return p;
    }

    void ensure_scratch(uint32_t n_p) {
        if (n_p <= cap_patches) return;
        uint32_t cap = std::max(n_p, std::max(1024u, cap_patches * 2u));
        patch_in_buf   = alloc_buf(size_t(cap) * 1536u * sizeof(float));
        h_buf          = alloc_buf(size_t(cap) * 1152u * sizeof(float));
        ln_buf         = alloc_buf(size_t(cap) * 1152u * sizeof(float));
        qkv_buf        = alloc_buf(size_t(cap) * 3456u * sizeof(float));
        attn_out_buf   = alloc_buf(size_t(cap) * 1152u * sizeof(float));
        mlp_buf        = alloc_buf(size_t(cap) * 4304u * sizeof(float));
        out_buf        = alloc_buf(size_t(cap / 4u + 1u) * 2048u * sizeof(float));
        interp_idx_buf = alloc_buf(size_t(cap) * 4u * sizeof(int32_t));
        interp_w_buf   = alloc_buf(size_t(cap) * 4u * sizeof(float));
        rc_buf         = alloc_buf(size_t(cap) * 2u * sizeof(int32_t));
        seg_buf        = alloc_buf(size_t(cap) * 2u * sizeof(int32_t));
        cap_patches = cap;
    }

    inline void encode_gemm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, const LinearBF16& lin,
                            id<MTLBuffer> y, uint32_t M, uint32_t act_mode = 0, uint32_t add_res = 0) {
        [enc setComputePipelineState:p_gemm];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:lin.w offset:0 atIndex:1];
        [enc setBuffer:lin.b offset:0 atIndex:2];
        [enc setBuffer:y offset:0 atIndex:3];
        [enc setBytes:&M length:4 atIndex:4];
        [enc setBytes:&lin.N length:4 atIndex:5];
        [enc setBytes:&lin.K length:4 atIndex:6];
        [enc setBytes:&act_mode length:4 atIndex:7];
        [enc setBytes:&add_res length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((lin.N + 31u) / 32u, (M + 31u) / 32u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    inline void encode_ln(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, const NormBF16& nm,
                          id<MTLBuffer> y, uint32_t M) {
        [enc setComputePipelineState:p_ln];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:nm.w offset:0 atIndex:1];
        [enc setBuffer:nm.b offset:0 atIndex:2];
        [enc setBuffer:y offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
};

VisionEncoder::VisionEncoder() : impl_(new Impl()) {}
VisionEncoder::~VisionEncoder() { delete impl_; }

void VisionEncoder::ensure_loaded(void* mtl_device, void* mtl_queue,
                                  const std::string& model_dir, const std::string& vision_shader_path) {
    if (impl_->loaded) return;
    @autoreleasepool {
        impl_->dev = (__bridge id<MTLDevice>)mtl_device;
        impl_->queue = (__bridge id<MTLCommandQueue>)mtl_queue;
        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:vision_shader_path.c_str()]
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!src) throw std::runtime_error("Failed to read vision shader: " + vision_shader_path);
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeFast;
        impl_->lib = [impl_->dev newLibraryWithSource:src options:opts error:&err];
        if (!impl_->lib) throw std::runtime_error("Vision shader compile failed:\n" + std::string([[err localizedDescription] UTF8String]));

        impl_->p_gemm    = impl_->make_pipe("vis_gemm_bf16");
        impl_->p_add_pos = impl_->make_pipe("vis_add_pos_embed");
        impl_->p_ln      = impl_->make_pipe("vis_layernorm_1152");
        impl_->p_rope    = impl_->make_pipe("vis_apply_2d_rope");
        impl_->p_attn    = impl_->make_pipe("vis_flash_attn");

        SafetensorsLoader vst;
        vst.load_dir(model_dir, "vision_tower.");
        auto copy_t = [&](const std::string& name) -> id<MTLBuffer> {
            const auto& t = vst.get(name);
            id<MTLBuffer> b = impl_->alloc_buf(t.nbytes);
            std::memcpy(b.contents, t.data, t.nbytes);
            return b;
        };
        auto load_lin = [&](const std::string& pfx, uint32_t N, uint32_t K) -> Impl::LinearBF16 {
            Impl::LinearBF16 l;
            l.N = N; l.K = K;
            l.w = copy_t(pfx + ".weight");
            l.b = copy_t(pfx + ".bias");
            return l;
        };
        auto load_nm = [&](const std::string& pfx) -> Impl::NormBF16 {
            return {copy_t(pfx + ".weight"), copy_t(pfx + ".bias")};
        };

        // Check patch_embed.proj.weight layout: [1152, 2, 16, 16, 3] (MLX) vs [1152, 3, 2, 16, 16] (PyTorch)
        {
            const auto& tw = vst.get("vision_tower.patch_embed.proj.weight");
            impl_->patch_proj.N = 1152;
            impl_->patch_proj.K = 1536;
            impl_->patch_proj.w = impl_->alloc_buf(tw.nbytes);
            if (tw.shape.size() == 5 && tw.shape[1] == 3 && tw.shape[4] != 3) {
                // Transpose NCDHW [1152, 3, 2, 16, 16] -> NDHWC [1152, 2, 16, 16, 3]
                const uint16_t* s = reinterpret_cast<const uint16_t*>(tw.data);
                uint16_t* d = reinterpret_cast<uint16_t*>(impl_->patch_proj.w.contents);
                for (int o = 0; o < 1152; ++o)
                    for (int c = 0; c < 3; ++c)
                        for (int dhw = 0; dhw < 512; ++dhw)
                            d[(o * 512 + dhw) * 3 + c] = s[(o * 3 + c) * 512 + dhw];
            } else {
                std::memcpy(impl_->patch_proj.w.contents, tw.data, tw.nbytes);
            }
            impl_->patch_proj.b = copy_t("vision_tower.patch_embed.proj.bias");
        }
        impl_->pos_embed = copy_t("vision_tower.pos_embed.weight");

        impl_->blocks.resize(27);
        for (int i = 0; i < 27; ++i) {
            std::string pfx = "vision_tower.blocks." + std::to_string(i) + ".";
            auto& b = impl_->blocks[i];
            b.norm1 = load_nm(pfx + "norm1");
            b.norm2 = load_nm(pfx + "norm2");
            b.qkv   = load_lin(pfx + "attn.qkv", 3456, 1152);
            b.proj  = load_lin(pfx + "attn.proj", 1152, 1152);
            b.fc1   = load_lin(pfx + "mlp.linear_fc1", 4304, 1152);
            b.fc2   = load_lin(pfx + "mlp.linear_fc2", 1152, 4304);
        }
        impl_->merger_norm = load_nm("vision_tower.merger.norm");
        impl_->merger_fc1  = load_lin("vision_tower.merger.linear_fc1", 4608, 4608);
        impl_->merger_fc2  = load_lin("vision_tower.merger.linear_fc2", 2048, 4608);
        impl_->loaded = true;
    }
}

const std::vector<float>& VisionEncoder::encode_image(const VisionImageInput& img, bool* cache_hit) {
    const uint32_t expected_merged = img.num_llm_tokens();
    const Impl::FeatKey key{img.hash, img.grid_t, img.grid_h, img.grid_w};
    if (img.hash != 0) {
        auto it = impl_->feat_cache.find(key);
        if (it != impl_->feat_cache.end() && it->second.size() == size_t(expected_merged) * 2048u) {
            auto& order = impl_->lru_order;
            auto hit = std::find(order.begin(), order.end(), key);
            if (hit != order.end()) std::rotate(hit, hit + 1, order.end());
            if (cache_hit) *cache_hit = true;
            return it->second;
        }
    }
    if (cache_hit) *cache_hit = false;
    @autoreleasepool {
        uint32_t gt = img.grid_t, gh = img.grid_h, gw = img.grid_w;
        uint32_t n_p = gt * gh * gw;
        uint32_t n_merged = gt * (gh / 2u) * (gw / 2u);
        if (img.patches_u8.empty())
            throw std::runtime_error("MISSING_IMAGE_DATA");
        if (img.patches_u8.size() != size_t(n_p) * 768u)
            throw std::invalid_argument("Invalid vision patch buffer size");
        impl_->ensure_scratch(n_p);

        static const std::array<float, 256> kU8ToF32 = [] {
            std::array<float, 256> t{};
            for (int i = 0; i < 256; ++i) t[i] = float(i) / 127.5f - 1.0f;
            return t;
        }();
        float* dst = reinterpret_cast<float*>(impl_->patch_in_buf.contents);
        const uint8_t* src = img.patches_u8.data();
        for (uint32_t p = 0; p < n_p; ++p) {
            float* d0 = dst + size_t(p) * 1536u;
            float* d1 = d0 + 768u;
            const uint8_t* s = src + size_t(p) * 768u;
            for (size_t j = 0; j < 768u; ++j) {
                const float v = kU8ToF32[s[j]];
                d0[j] = v;
                d1[j] = v;
            }
        }

        // Precompute bilinear 48x48 pos_embed indices/weights, 2D RoPE (row, col), and frame bounds in 2x2 merged block order!
        constexpr int G = 48; // sqrt(2304)
        std::vector<float> h_lin(gh), w_lin(gw);
        for (uint32_t r = 0; r < gh; ++r) h_lin[r] = (gh > 1u) ? (float(r) * float(G - 1) / float(gh - 1u)) : 0.0f;
        for (uint32_t c = 0; c < gw; ++c) w_lin[c] = (gw > 1u) ? (float(c) * float(G - 1) / float(gw - 1u)) : 0.0f;

        int32_t* p_idx = reinterpret_cast<int32_t*>(impl_->interp_idx_buf.contents);
        float*   p_w   = reinterpret_cast<float*>(impl_->interp_w_buf.contents);
        int32_t* p_rc  = reinterpret_cast<int32_t*>(impl_->rc_buf.contents);
        int32_t* p_seg = reinterpret_cast<int32_t*>(impl_->seg_buf.contents);

        uint32_t frame_len = gh * gw;
        uint32_t p = 0;
        for (uint32_t f = 0; f < gt; ++f) {
            int32_t seg_s = int32_t(f * frame_len);
            int32_t seg_e = seg_s + int32_t(frame_len);
            for (uint32_t bh = 0; bh < gh / 2u; ++bh) {
                for (uint32_t bw = 0; bw < gw / 2u; ++bw) {
                    for (uint32_t ih = 0; ih < 2u; ++ih) {
                        for (uint32_t iw = 0; iw < 2u; ++iw) {
                            uint32_t row = bh * 2u + ih;
                            uint32_t col = bw * 2u + iw;
                            float hi = h_lin[row], wi = w_lin[col];
                            int hf = std::min(int(hi), G-1), wf = std::min(int(wi), G-1);
                            int hc = std::min(hf + 1, G - 1), wc = std::min(wf + 1, G - 1);
                            float dh = hi - float(hf), dw = wi - float(wf);
                            p_idx[p * 4 + 0] = hf * G + wf;
                            p_idx[p * 4 + 1] = hf * G + wc;
                            p_idx[p * 4 + 2] = hc * G + wf;
                            p_idx[p * 4 + 3] = hc * G + wc;
                            p_w[p * 4 + 0] = (1.0f - dh) * (1.0f - dw);
                            p_w[p * 4 + 1] = (1.0f - dh) * dw;
                            p_w[p * 4 + 2] = dh * (1.0f - dw);
                            p_w[p * 4 + 3] = dh * dw;
                            p_rc[p * 2 + 0] = int32_t(row);
                            p_rc[p * 2 + 1] = int32_t(col);
                            p_seg[p * 2 + 0] = seg_s;
                            p_seg[p * 2 + 1] = seg_e;
                            ++p;
                        }
                    }
                }
            }
        }

        id<MTLCommandBuffer> cb = [impl_->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];

        // 1. PatchEmbed + PosEmbed
        impl_->encode_gemm(enc, impl_->patch_in_buf, impl_->patch_proj, impl_->h_buf, n_p, 0, 0);
        [enc setComputePipelineState:impl_->p_add_pos];
        [enc setBuffer:impl_->h_buf offset:0 atIndex:0];
        [enc setBuffer:impl_->pos_embed offset:0 atIndex:1];
        [enc setBuffer:impl_->interp_idx_buf offset:0 atIndex:2];
        [enc setBuffer:impl_->interp_w_buf offset:0 atIndex:3];
        [enc setBytes:&n_p length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((1152u + 255u) / 256u, n_p, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 2. 27 Vision Transformer Blocks
        for (int i = 0; i < 27; ++i) {
            const auto& b = impl_->blocks[i];
            impl_->encode_ln(enc, impl_->h_buf, b.norm1, impl_->ln_buf, n_p);
            impl_->encode_gemm(enc, impl_->ln_buf, b.qkv, impl_->qkv_buf, n_p, 0, 0);

            [enc setComputePipelineState:impl_->p_rope];
            [enc setBuffer:impl_->qkv_buf offset:0 atIndex:0];
            [enc setBuffer:impl_->rc_buf offset:0 atIndex:1];
            [enc setBytes:&n_p length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(32, n_p, 1) threadsPerThreadgroup:MTLSizeMake(36, 1, 1)];

            [enc setComputePipelineState:impl_->p_attn];
            [enc setBuffer:impl_->qkv_buf offset:0 atIndex:0];
            [enc setBuffer:impl_->seg_buf offset:0 atIndex:1];
            [enc setBuffer:impl_->attn_out_buf offset:0 atIndex:2];
            [enc setBytes:&n_p length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(16, (n_p + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            impl_->encode_gemm(enc, impl_->attn_out_buf, b.proj, impl_->h_buf, n_p, 0, 1);
            impl_->encode_ln(enc, impl_->h_buf, b.norm2, impl_->ln_buf, n_p);
            impl_->encode_gemm(enc, impl_->ln_buf, b.fc1, impl_->mlp_buf, n_p, 1, 0);
            impl_->encode_gemm(enc, impl_->mlp_buf, b.fc2, impl_->h_buf, n_p, 0, 1);
        }

        // 3. PatchMerger: LayerNorm(1152) on [n_p, 1152] -> contiguous reshape [n_merged, 4608] -> FC1 + exact GELU -> FC2 [n_merged, 2048]
        // Note: mlp_buf has capacity cap * 4304 floats > (cap / 4) * 4608 floats (since 4304 > 1152)!
        impl_->encode_ln(enc, impl_->h_buf, impl_->merger_norm, impl_->ln_buf, n_p);
        impl_->encode_gemm(enc, impl_->ln_buf, impl_->merger_fc1, impl_->mlp_buf, n_merged, 2, 0);
        impl_->encode_gemm(enc, impl_->mlp_buf, impl_->merger_fc2, impl_->out_buf, n_merged, 0, 0);

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) throw std::runtime_error("Metal vision encoder failed");

        std::vector<float> feats(size_t(n_merged) * 2048u);
        const float* out_p = reinterpret_cast<const float*>(impl_->out_buf.contents);
        // Round through BF16 just like the reference BF16 VisionModel output before scatter into H_buf!
        for (size_t i = 0; i < feats.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &out_p[i], 4);
            uint32_t r = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
            std::memcpy(&feats[i], &r, 4);
        }

        if (img.hash == 0) {
            impl_->uncached_feats = std::move(feats);
            return impl_->uncached_feats;
        }
        auto existing = impl_->feat_cache.find(key);
        if (existing != impl_->feat_cache.end()) {
            existing->second = std::move(feats);
            auto& order = impl_->lru_order;
            auto pos = std::find(order.begin(), order.end(), key);
            if (pos != order.end()) std::rotate(pos, pos + 1, order.end());
            else order.push_back(key);
            return existing->second;
        }
        if (impl_->feat_cache.size() >= 8) {
            Impl::FeatKey ev = impl_->lru_order.front();
            impl_->lru_order.pop_front();
            impl_->feat_cache.erase(ev);
        }
        impl_->lru_order.push_back(key);
        auto [ins_it, _] = impl_->feat_cache.emplace(key, std::move(feats));
        return ins_it->second;
    }
}

} // namespace q4t
