#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_utils.hpp"
#include "model_constants.hpp"
#include "safetensors.hpp"
#include "vision.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <unordered_map>

namespace q4t {

namespace {
enum class VisionAct : uint32_t { None = 0, QuickGELU = 1, ExactGELU = 2 };
} // namespace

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
    id<MTLBuffer> ln_buf = nil;         // [N_p, 1152] float (reused as [N_p/4, 4608])
    id<MTLBuffer> qkv_buf = nil;        // [N_p, 3456] float
    id<MTLBuffer> attn_out_buf = nil;   // [N_p, 1152] float
    id<MTLBuffer> mlp_buf = nil;        // [N_p, 4304] float (reused for merger_fc1 [N_p/4, 4608])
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
        return mtl::alloc_shared_buffer(dev, bytes, "Vision MTLBuffer");
    }

    id<MTLComputePipelineState> make_pipe(const char* name) {
        return mtl::make_compute_pipeline(dev, lib, name, "Vision kernel");
    }

    void ensure_scratch(uint32_t n_p) {
        if (n_p <= cap_patches) return;
        const uint32_t cap = std::max(n_p, std::max(1024u, cap_patches * 2u));
        patch_in_buf   = alloc_buf(size_t(cap) * arch::vis_patch_in_dim * sizeof(float));
        h_buf          = alloc_buf(size_t(cap) * arch::vis_hidden * sizeof(float));
        ln_buf         = alloc_buf(size_t(cap) * arch::vis_hidden * sizeof(float));
        qkv_buf        = alloc_buf(size_t(cap) * arch::vis_qkv_dim * sizeof(float));
        attn_out_buf   = alloc_buf(size_t(cap) * arch::vis_hidden * sizeof(float));
        mlp_buf        = alloc_buf(size_t(cap) * arch::vis_mlp_dim * sizeof(float));
        out_buf        = alloc_buf(size_t(cap / 4u + 1u) * arch::vis_out_dim * sizeof(float));
        interp_idx_buf = alloc_buf(size_t(cap) * 4u * sizeof(int32_t));
        interp_w_buf   = alloc_buf(size_t(cap) * 4u * sizeof(float));
        rc_buf         = alloc_buf(size_t(cap) * 2u * sizeof(int32_t));
        seg_buf        = alloc_buf(size_t(cap) * 2u * sizeof(int32_t));
        cap_patches = cap;
    }

    inline void encode_gemm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, const LinearBF16& lin,
                            id<MTLBuffer> y, uint32_t M,
                            VisionAct act = VisionAct::None, bool add_res = false) {
        const uint32_t act_u32 = static_cast<uint32_t>(act);
        const uint32_t res_u32 = add_res ? 1u : 0u;
        [enc setComputePipelineState:p_gemm];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:lin.w offset:0 atIndex:1];
        [enc setBuffer:lin.b offset:0 atIndex:2];
        [enc setBuffer:y offset:0 atIndex:3];
        mtl::set_const(enc, M, 4);
        mtl::set_const(enc, lin.N, 5);
        mtl::set_const(enc, lin.K, 6);
        mtl::set_const(enc, act_u32, 7);
        mtl::set_const(enc, res_u32, 8);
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

    const std::vector<float>* lookup_cache(const FeatKey& key, uint32_t expected_merged) {
        auto it = feat_cache.find(key);
        if (it == feat_cache.end() || it->second.size() != size_t(expected_merged) * arch::vis_out_dim)
            return nullptr;
        auto hit = std::find(lru_order.begin(), lru_order.end(), key);
        if (hit != lru_order.end()) std::rotate(hit, hit + 1, lru_order.end());
        return &it->second;
    }

    void prepare_patches(const VisionImageInput& img, uint32_t n_p) {
        static const std::array<float, 256> kU8ToF32 = [] {
            std::array<float, 256> t{};
            for (int i = 0; i < 256; ++i) t[i] = float(i) / 127.5f - 1.0f;
            return t;
        }();
        float* dst = reinterpret_cast<float*>(patch_in_buf.contents);
        const uint8_t* src = img.patches_u8.data();
        for (uint32_t p = 0; p < n_p; ++p) {
            float* d0 = dst + size_t(p) * arch::vis_patch_in_dim;
            float* d1 = d0 + kVisionPatchBytes;
            const uint8_t* s = src + size_t(p) * kVisionPatchBytes;
            for (size_t j = 0; j < kVisionPatchBytes; ++j) {
                const float v = kU8ToF32[s[j]];
                d0[j] = v;
                d1[j] = v;
            }
        }
    }

    // Precompute bilinear 48x48 pos_embed indices/weights, 2D RoPE (row, col),
    // and frame bounds in 2x2 merged block order.
    void build_grid_metadata(uint32_t gt, uint32_t gh, uint32_t gw) {
        constexpr int G = int(arch::vis_pos_grid);
        std::vector<float> h_lin(gh), w_lin(gw);
        for (uint32_t r = 0; r < gh; ++r) h_lin[r] = (gh > 1u) ? (float(r) * float(G - 1) / float(gh - 1u)) : 0.0f;
        for (uint32_t c = 0; c < gw; ++c) w_lin[c] = (gw > 1u) ? (float(c) * float(G - 1) / float(gw - 1u)) : 0.0f;

        int32_t* p_idx = reinterpret_cast<int32_t*>(interp_idx_buf.contents);
        float*   p_w   = reinterpret_cast<float*>(interp_w_buf.contents);
        int32_t* p_rc  = reinterpret_cast<int32_t*>(rc_buf.contents);
        int32_t* p_seg = reinterpret_cast<int32_t*>(seg_buf.contents);

        const uint32_t frame_len = gh * gw;
        uint32_t p = 0;
        for (uint32_t f = 0; f < gt; ++f) {
            const int32_t seg_s = int32_t(f * frame_len);
            const int32_t seg_e = seg_s + int32_t(frame_len);
            for (uint32_t bh = 0; bh < gh / 2u; ++bh) {
                for (uint32_t bw = 0; bw < gw / 2u; ++bw) {
                    for (uint32_t ih = 0; ih < 2u; ++ih) {
                        for (uint32_t iw = 0; iw < 2u; ++iw) {
                            const uint32_t row = bh * 2u + ih;
                            const uint32_t col = bw * 2u + iw;
                            const float hi = h_lin[row], wi = w_lin[col];
                            const int hf = std::min(int(hi), G - 1), wf = std::min(int(wi), G - 1);
                            const int hc = std::min(hf + 1, G - 1), wc = std::min(wf + 1, G - 1);
                            const float dh = hi - float(hf), dw = wi - float(wf);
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
    }

    void run_vit_gpu(uint32_t n_p, uint32_t n_merged) {
        id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];

        // 1. PatchEmbed + PosEmbed
        encode_gemm(enc, patch_in_buf, patch_proj, h_buf, n_p);
        [enc setComputePipelineState:p_add_pos];
        [enc setBuffer:h_buf offset:0 atIndex:0];
        [enc setBuffer:pos_embed offset:0 atIndex:1];
        [enc setBuffer:interp_idx_buf offset:0 atIndex:2];
        [enc setBuffer:interp_w_buf offset:0 atIndex:3];
        mtl::set_const(enc, n_p, 4);
        [enc dispatchThreadgroups:MTLSizeMake((arch::vis_hidden + 255u) / 256u, n_p, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 2. Vision Transformer Blocks
        for (uint32_t i = 0; i < arch::vis_num_blocks; ++i) {
            const auto& b = blocks[i];
            encode_ln(enc, h_buf, b.norm1, ln_buf, n_p);
            encode_gemm(enc, ln_buf, b.qkv, qkv_buf, n_p);

            [enc setComputePipelineState:p_rope];
            [enc setBuffer:qkv_buf offset:0 atIndex:0];
            [enc setBuffer:rc_buf offset:0 atIndex:1];
            mtl::set_const(enc, n_p, 2);
            [enc dispatchThreadgroups:MTLSizeMake(32, n_p, 1) threadsPerThreadgroup:MTLSizeMake(36, 1, 1)];

            [enc setComputePipelineState:p_attn];
            [enc setBuffer:qkv_buf offset:0 atIndex:0];
            [enc setBuffer:seg_buf offset:0 atIndex:1];
            [enc setBuffer:attn_out_buf offset:0 atIndex:2];
            mtl::set_const(enc, n_p, 3);
            [enc dispatchThreadgroups:MTLSizeMake(16, (n_p + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            encode_gemm(enc, attn_out_buf, b.proj, h_buf, n_p, VisionAct::None, true);
            encode_ln(enc, h_buf, b.norm2, ln_buf, n_p);
            encode_gemm(enc, ln_buf, b.fc1, mlp_buf, n_p, VisionAct::QuickGELU, false);
            encode_gemm(enc, mlp_buf, b.fc2, h_buf, n_p, VisionAct::None, true);
        }

        // 3. PatchMerger: LayerNorm(1152) on [n_p, 1152] -> contiguous reshape [n_merged, 4608] -> FC1 + exact GELU -> FC2 [n_merged, 2048]
        encode_ln(enc, h_buf, merger_norm, ln_buf, n_p);
        encode_gemm(enc, ln_buf, merger_fc1, mlp_buf, n_merged, VisionAct::ExactGELU, false);
        encode_gemm(enc, mlp_buf, merger_fc2, out_buf, n_merged);

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) throw std::runtime_error("Metal vision encoder failed");
    }

    const std::vector<float>& round_bf16_and_store(const FeatKey& key, uint32_t n_merged, bool cacheable) {
        std::vector<float> feats(size_t(n_merged) * arch::vis_out_dim);
        const float* out_p = reinterpret_cast<const float*>(out_buf.contents);
        // Round through BF16 just like the reference BF16 VisionModel output before scatter into H_buf.
        for (size_t i = 0; i < feats.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &out_p[i], 4);
            const uint32_t r = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
            std::memcpy(&feats[i], &r, 4);
        }

        if (!cacheable) {
            uncached_feats = std::move(feats);
            return uncached_feats;
        }
        if (feat_cache.size() >= arch::vis_lru_capacity) {
            const FeatKey ev = lru_order.front();
            lru_order.pop_front();
            feat_cache.erase(ev);
        }
        lru_order.push_back(key);
        auto [ins_it, _] = feat_cache.insert_or_assign(key, std::move(feats));
        return ins_it->second;
    }
};

VisionEncoder::VisionEncoder() : impl_(std::make_unique<Impl>()) {}
VisionEncoder::~VisionEncoder() = default;

void VisionEncoder::ensure_loaded(void* mtl_device, void* mtl_queue,
                                  const std::string& model_dir, const std::string& vision_shader_path) {
    if (impl_->loaded) return;
    @autoreleasepool {
        impl_->dev = (__bridge id<MTLDevice>)mtl_device;
        impl_->queue = (__bridge id<MTLCommandQueue>)mtl_queue;
        impl_->lib = mtl::compile_metal_library(impl_->dev, vision_shader_path, "Vision shader");

        impl_->p_gemm    = impl_->make_pipe("vis_gemm_bf16");
        impl_->p_add_pos = impl_->make_pipe("vis_add_pos_embed");
        impl_->p_ln      = impl_->make_pipe("vis_layernorm_1152");
        impl_->p_rope    = impl_->make_pipe("vis_apply_2d_rope");
        impl_->p_attn    = impl_->make_pipe("vis_flash_attn");

        SafetensorsLoader vst;
        vst.load_dir(model_dir, "vision_tower.");
        auto copy_t = [&](const std::string& name) -> id<MTLBuffer> {
            return mtl::copy_tensor_to_buffer(impl_->dev, vst, name, "Vision MTLBuffer");
        };
        auto load_lin = [&](const std::string& pfx, uint32_t N, uint32_t K) -> Impl::LinearBF16 {
            return {copy_t(pfx + ".weight"), copy_t(pfx + ".bias"), N, K};
        };
        auto load_nm = [&](const std::string& pfx) -> Impl::NormBF16 {
            return {copy_t(pfx + ".weight"), copy_t(pfx + ".bias")};
        };

        // Check patch_embed.proj.weight layout: [1152, 2, 16, 16, 3] (MLX) vs [1152, 3, 2, 16, 16] (PyTorch)
        {
            const auto& tw = vst.get("vision_tower.patch_embed.proj.weight");
            impl_->patch_proj.N = arch::vis_hidden;
            impl_->patch_proj.K = arch::vis_patch_in_dim;
            impl_->patch_proj.w = impl_->alloc_buf(tw.nbytes);
            if (tw.shape.size() == 5 && tw.shape[1] == 3 && tw.shape[4] != 3) {
                // Transpose NCDHW [1152, 3, 2, 16, 16] -> NDHWC [1152, 2, 16, 16, 3]
                const uint16_t* s = reinterpret_cast<const uint16_t*>(tw.data);
                uint16_t* d = reinterpret_cast<uint16_t*>(impl_->patch_proj.w.contents);
                for (uint32_t o = 0; o < arch::vis_hidden; ++o)
                    for (uint32_t c = 0; c < 3u; ++c)
                        for (uint32_t dhw = 0; dhw < 512u; ++dhw)
                            d[(o * 512u + dhw) * 3u + c] = s[(o * 3u + c) * 512u + dhw];
            } else {
                std::memcpy(impl_->patch_proj.w.contents, tw.data, tw.nbytes);
            }
            impl_->patch_proj.b = copy_t("vision_tower.patch_embed.proj.bias");
        }
        impl_->pos_embed = copy_t("vision_tower.pos_embed.weight");

        impl_->blocks.resize(arch::vis_num_blocks);
        for (uint32_t i = 0; i < arch::vis_num_blocks; ++i) {
            const std::string pfx = "vision_tower.blocks." + std::to_string(i) + ".";
            auto& b = impl_->blocks[i];
            b.norm1 = load_nm(pfx + "norm1");
            b.norm2 = load_nm(pfx + "norm2");
            b.qkv   = load_lin(pfx + "attn.qkv", arch::vis_qkv_dim, arch::vis_hidden);
            b.proj  = load_lin(pfx + "attn.proj", arch::vis_hidden, arch::vis_hidden);
            b.fc1   = load_lin(pfx + "mlp.linear_fc1", arch::vis_mlp_dim, arch::vis_hidden);
            b.fc2   = load_lin(pfx + "mlp.linear_fc2", arch::vis_hidden, arch::vis_mlp_dim);
        }
        impl_->merger_norm = load_nm("vision_tower.merger.norm");
        impl_->merger_fc1  = load_lin("vision_tower.merger.linear_fc1", arch::vis_merger_dim, arch::vis_merger_dim);
        impl_->merger_fc2  = load_lin("vision_tower.merger.linear_fc2", arch::vis_out_dim, arch::vis_merger_dim);
        impl_->loaded = true;
    }
}

const std::vector<float>& VisionEncoder::encode_image(const VisionImageInput& img, bool* cache_hit) {
    const uint32_t expected_merged = img.num_llm_tokens();
    const Impl::FeatKey key{img.hash, img.grid_t, img.grid_h, img.grid_w};
    if (img.hash != 0) {
        if (const auto* cached = impl_->lookup_cache(key, expected_merged)) {
            if (cache_hit) *cache_hit = true;
            return *cached;
        }
    }
    if (cache_hit) *cache_hit = false;
    @autoreleasepool {
        const uint32_t gt = img.grid_t, gh = img.grid_h, gw = img.grid_w;
        const uint32_t n_p = gt * gh * gw;
        const uint32_t n_merged = gt * (gh / 2u) * (gw / 2u);
        if (img.patches_u8.empty())
            throw std::runtime_error("MISSING_IMAGE_DATA");
        if (img.patches_u8.size() != size_t(n_p) * kVisionPatchBytes)
            throw std::invalid_argument("Invalid vision patch buffer size");

        impl_->ensure_scratch(n_p);
        impl_->prepare_patches(img, n_p);
        impl_->build_grid_metadata(gt, gh, gw);
        impl_->run_vit_gpu(n_p, n_merged);
        return impl_->round_bf16_and_store(key, n_merged, img.hash != 0);
    }
}

} // namespace q4t
