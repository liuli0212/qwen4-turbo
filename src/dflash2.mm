#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "dflash2.hpp"
#include "tool_draft.hpp"
#include "safetensors.hpp"

#include <algorithm>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace q4t {

struct DFLayerWeights {
    id<MTLBuffer> input_ln = nil;
    id<MTLBuffer> post_attn_ln = nil;
    id<MTLBuffer> attn_conv_base = nil; // [2, 2, 2048]
    id<MTLBuffer> attn_conv_proj = nil; // [512, 2048]
    id<MTLBuffer> mlp_conv_base = nil;  // [2, 2, 2048]
    id<MTLBuffer> mlp_conv_proj = nil;  // [512, 2048]
    id<MTLBuffer> qkv_proj = nil;       // [2560, 2048] fused q+k+v
    id<MTLBuffer> kv_proj = nil;        // [512, 2048] fused k+v (for context!)
    id<MTLBuffer> o_proj = nil;         // [2048, 2048]
    id<MTLBuffer> q_norm = nil;         // [128]
    id<MTLBuffer> k_norm = nil;         // [128]
    id<MTLBuffer> mlp_gu = nil;         // [12288, 2048] row-interleaved gate+up!
    id<MTLBuffer> mlp_down = nil;       // [2048, 6144]
};

struct DFLayerCache {
    id<MTLBuffer> k_cache = nil; // [2, 2048, 128] bf16
    id<MTLBuffer> v_cache = nil; // [2, 2048, 128] bf16
};

struct DFlash2Engine::Impl {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;

    // Shared target buffers (non-owning bridged references, target outlives draft)
    id<MTLBuffer> embed_w = nil, embed_s = nil, embed_b = nil;
    id<MTLBuffer> lm_w = nil, lm_s = nil, lm_b = nil;
    id<MTLBuffer> target_cap_buf = nil;

    // Pipelines
    id<MTLComputePipelineState> p_embed = nil;
    id<MTLComputePipelineState> p_rms = nil;
    id<MTLComputePipelineState> p_bf16_m8 = nil;
    id<MTLComputePipelineState> p_bf16_m8_sk = nil;
    id<MTLComputePipelineState> p_sk_reduce = nil;
    id<MTLComputePipelineState> p_bf16_m64 = nil;
    id<MTLComputePipelineState> p_mlp_gu_m8 = nil;
    id<MTLComputePipelineState> p_gdc_prep = nil;
    id<MTLComputePipelineState> p_gdc_fin = nil;
    id<MTLComputePipelineState> p_ctx_kv_rope = nil;
    id<MTLComputePipelineState> p_prop_qkv_rope = nil;
    id<MTLComputePipelineState> p_gqa = nil;
    id<MTLComputePipelineState> p_gqa_p1 = nil;
    id<MTLComputePipelineState> p_gqa_p2 = nil;
    id<MTLComputePipelineState> p_lm_project = nil;
    id<MTLComputePipelineState> p_lm_top16_s1 = nil;
    id<MTLComputePipelineState> p_lm_top16_s2 = nil;
    id<MTLComputePipelineState> p_selector = nil;

    // Weights
    SafetensorsLoader st;
    id<MTLBuffer> fc_w = nil;          // [2048, 10240]
    id<MTLBuffer> hidden_norm_w = nil; // [2048]
    id<MTLBuffer> norm_w = nil;        // [2048]
    id<MTLBuffer> sel_hproj_w = nil;   // [256, 2048]
    id<MTLBuffer> sel_pred_cb = nil;   // [248320, 256]
    id<MTLBuffer> sel_succ_cb = nil;   // [248320, 256]
    struct CacheBank {
        DFLayerCache caches[5];
        uint64_t branch_uid = 0;
        uint32_t valid_lo = 0;
        uint32_t valid_hi = 0;
        uint32_t max_written = 0;
    };
    DFLayerWeights layers[5];
    CacheBank banks[4]; // 0..2 mirror Qwen4Engine text slots, 3 = vision/non-reuse
    int active_bank = 3;

    // Scratch buffers
    id<MTLBuffer> tok_ids = nil;    // [8] int
    id<MTLBuffer> x_buf = nil;      // [8, 2048]
    id<MTLBuffer> norm_buf = nil;   // [8, 2048]
    id<MTLBuffer> dyn_buf = nil;    // [8, 512]
    id<MTLBuffer> prep_buf = nil;   // [8, 2048]
    id<MTLBuffer> qkv_buf = nil;    // [8, 2560]
    id<MTLBuffer> Q_buf = nil;      // [8, 16, 128]
    id<MTLBuffer> PK_buf = nil;     // [2, 8, 128] bf16
    id<MTLBuffer> PV_buf = nil;     // [2, 8, 128] bf16
    id<MTLBuffer> attn_buf = nil;   // [8, 2048]
    id<MTLBuffer> o_buf = nil;      // [8, 2048]
    id<MTLBuffer> mlp_mid = nil;    // [8, 6144]
    id<MTLBuffer> ctx_raw = nil;    // [2048, 2048] (fc output)
    id<MTLBuffer> ctx_norm = nil;   // [2048, 2048] (hidden_norm output)
    id<MTLBuffer> ctx_kv = nil;     // [2048, 512]
    id<MTLBuffer> h_proj_buf = nil; // [8, 256]
    id<MTLBuffer> lm_logits = nil; // [7, active vocabulary]
    id<MTLBuffer> lm_part_val = nil;// [8, 16384]
    id<MTLBuffer> lm_part_idx = nil;// [8, 16384]
    id<MTLBuffer> sk_part_buf = nil;// [16, 8, 2560] Split-K scratch
    id<MTLBuffer> gqa_flash_buf = nil;// [8, 16, 8, 130] FlashDecoding scratch
    id<MTLBuffer> top16_val = nil;  // [8, 16]
    id<MTLBuffer> top16_idx = nil;  // [8, 16]
    id<MTLBuffer> out_draft = nil;  // 8 token slots + 8 float costs

    // Draft-only shortlist. The target always uses the full vocabulary.
    static constexpr uint32_t vocab = 248320;
    id<MTLBuffer> rows = nil;
    uint32_t row_count = vocab;
    std::vector<uint8_t> included;
    void add_row(int token) {
        if (token < 0 || token >= int(vocab)) throw std::invalid_argument("Invalid draft token");
        if (!included[token]) {
            ((uint32_t*)rows.contents)[row_count++] = token;
            included[token] = 1;
        }
    }
    // Qwen4's common Chinese pieces mostly live above 96k. Expand the
    // draft table for multilingual requests and language switches.
    bool auto_expand = false;
    int high_tokens = 0;
    void observe_bonus(int token) {
        add_row(token);
        if (auto_expand && token >= 96000 && token < 248000 && ++high_tokens == 2) {
            for (int i = 65536; i < 155648; ++i) add_row(i);
            auto_expand = false;
        }
    }
    void init_rows(const std::vector<int>& prompt) {
        const char* env = std::getenv("Q4_DRAFT_VOCAB");
        int base = env ? std::clamp(std::atoi(env), 4096, int(vocab)) : 65536;
        if (!env && !prompt.empty()) {
            size_t high = 0;
            for (int t : prompt) high += (t >= 96000 && t < 248000);
            if (high * 20 > prompt.size()) base = 155648;
        }
        auto_expand = !env && base == 65536;
        high_tokens = 0;
        included.assign(vocab, 0);
        uint32_t* dst = (uint32_t*)rows.contents;
        uint32_t cnt = 0;
        std::memset(included.data(), 1, base);
        for (int i = 0; i < base; ++i) dst[cnt++] = (uint32_t)i;
        for (int i = 248000; i < int(vocab); ++i) {
            if (!included[i]) { included[i] = 1; dst[cnt++] = (uint32_t)i; }
        }
        row_count = cnt;
        for (int token : prompt) add_row(token);
    }
    int kv_offset = 0;
    static constexpr uint32_t WINDOW = 2048u;
    static constexpr int MASK_TOKEN_ID = 248077;
    static constexpr float EPS = 1e-6f;

    id<MTLComputePipelineState> make_pipe(const char* name) {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) throw std::runtime_error(std::string("Missing DFlash2 kernel: ") + name);
        NSError* err = nil;
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!p) throw std::runtime_error(std::string("DFlash2 pipeline err: ") + [[err localizedDescription] UTF8String]);
        return p;
    }

    id<MTLBuffer> alloc_buf(size_t bytes) {
        size_t sz = (bytes + 255u) & ~size_t(255u);
        if (sz == 0) sz = 256;
        id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (!b) throw std::runtime_error("DFlash2 MTLBuffer alloc failed");
        return b;
    }

    id<MTLBuffer> copy_tensor(const std::string& name) {
        const auto& t = st.get(name);
        id<MTLBuffer> b = alloc_buf(t.nbytes);
        std::memcpy(b.contents, t.data, t.nbytes);
        return b;
    }

    id<MTLBuffer> concat_tensors(const std::vector<std::string>& names) {
        size_t tot = 0;
        for (const auto& n : names) tot += st.get(n).nbytes;
        id<MTLBuffer> b = alloc_buf(tot);
        uint8_t* dst = (uint8_t*)b.contents;
        for (const auto& n : names) {
            const auto& t = st.get(n);
            std::memcpy(dst, t.data, t.nbytes);
            dst += t.nbytes;
        }
        return b;
    }

    id<MTLBuffer> interleave_bf16_gu(const std::string& g_name, const std::string& u_name) {
        const auto &gt = st.get(g_name), &ut = st.get(u_name);
        id<MTLBuffer> b = alloc_buf(gt.nbytes + ut.nbytes);
        uint8_t* dst = (uint8_t*)b.contents;
        constexpr size_t row_bytes = 2048 * 2;
        for (size_t r = 0; r < 6144; ++r) {
            std::memcpy(dst + (r * 2 + 0) * row_bytes, gt.data + r * row_bytes, row_bytes);
            std::memcpy(dst + (r * 2 + 1) * row_bytes, ut.data + r * row_bytes, row_bytes);
        }
        return b;
    }

    inline void encode_bf16_gemm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> W,
                                 id<MTLBuffer> X, size_t x_off, id<MTLBuffer> Y,
                                 uint32_t N, uint32_t K, uint32_t T, uint32_t k_splits = 1u) {
        if (T <= 16u && k_splits > 1u) {
            [enc setComputePipelineState:p_bf16_m8_sk];
            [enc setBuffer:W offset:0 atIndex:0]; [enc setBuffer:X offset:x_off atIndex:1]; [enc setBuffer:sk_part_buf offset:0 atIndex:2];
            [enc setBytes:&N length:4 atIndex:3]; [enc setBytes:&K length:4 atIndex:4];
            [enc setBytes:&T length:4 atIndex:5]; [enc setBytes:&k_splits length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, k_splits, (T + 7u) / 8u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            bar(enc);
            [enc setComputePipelineState:p_sk_reduce];
            [enc setBuffer:sk_part_buf offset:0 atIndex:0]; [enc setBuffer:Y offset:0 atIndex:1];
            [enc setBytes:&N length:4 atIndex:2]; [enc setBytes:&k_splits length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(N, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (T <= 16u) {
            [enc setComputePipelineState:p_bf16_m8];
            [enc setBuffer:W offset:0 atIndex:0]; [enc setBuffer:X offset:x_off atIndex:1]; [enc setBuffer:Y offset:0 atIndex:2];
            [enc setBytes:&N length:4 atIndex:3]; [enc setBytes:&K length:4 atIndex:4]; [enc setBytes:&T length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, (T + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            [enc setComputePipelineState:p_bf16_m64];
            [enc setBuffer:W offset:0 atIndex:0]; [enc setBuffer:X offset:x_off atIndex:1]; [enc setBuffer:Y offset:0 atIndex:2];
            [enc setBytes:&N length:4 atIndex:3]; [enc setBytes:&K length:4 atIndex:4]; [enc setBytes:&T length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (T + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void encode_draft_head(id<MTLComputeCommandEncoder> enc, uint32_t proposals) {
        uint32_t V = row_count, use_rows = V != vocab;
        [enc setComputePipelineState:p_lm_project];
        [enc setBuffer:lm_w offset:0 atIndex:0]; [enc setBuffer:lm_s offset:0 atIndex:1];
        [enc setBuffer:lm_b offset:0 atIndex:2]; [enc setBuffer:norm_buf offset:0 atIndex:3];
        [enc setBuffer:lm_logits offset:0 atIndex:4];
        [enc setBytes:&V length:4 atIndex:5]; [enc setBytes:&proposals length:4 atIndex:6];
        [enc setBuffer:rows offset:0 atIndex:7]; [enc setBytes:&use_rows length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((V + 31u) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        bar(enc);

        [enc setComputePipelineState:p_lm_top16_s1];
        [enc setBuffer:lm_logits offset:0 atIndex:0];
        [enc setBuffer:lm_part_val offset:0 atIndex:1]; [enc setBuffer:lm_part_idx offset:0 atIndex:2];
        [enc setBytes:&V length:4 atIndex:3]; [enc setBuffer:rows offset:0 atIndex:4];
        [enc setBytes:&use_rows length:4 atIndex:5];
        [enc dispatchThreads:MTLSizeMake(1024, proposals, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    inline void bar(id<MTLComputeCommandEncoder> enc) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
};

DFlash2Engine::DFlash2Engine() : impl_(new Impl()) {}
DFlash2Engine::~DFlash2Engine() { delete impl_; }

void DFlash2Engine::load(const std::string& draft_dir, const std::string& shader_path, Qwen4Engine& target) {
    @autoreleasepool {
        auto t0 = std::chrono::steady_clock::now();
        impl_->dev = (__bridge id<MTLDevice>)target.metal_device();
        impl_->queue = (__bridge id<MTLCommandQueue>)target.metal_queue();
        impl_->embed_w = (__bridge id<MTLBuffer>)target.embed_w_buf();
        impl_->embed_s = (__bridge id<MTLBuffer>)target.embed_s_buf();
        impl_->embed_b = (__bridge id<MTLBuffer>)target.embed_b_buf();
        impl_->lm_w = (__bridge id<MTLBuffer>)target.lm_head_w_buf();
        impl_->lm_s = (__bridge id<MTLBuffer>)target.lm_head_s_buf();
        impl_->lm_b = (__bridge id<MTLBuffer>)target.lm_head_b_buf();
        impl_->target_cap_buf = (__bridge id<MTLBuffer>)target.dflash_cap_buf();

        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:shader_path.c_str()]
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!src) throw std::runtime_error("Failed to read DFlash2 shader: " + shader_path);
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeFast;
        impl_->lib = [impl_->dev newLibraryWithSource:src options:opts error:&err];
        if (!impl_->lib) throw std::runtime_error("DFlash2 shader compile failed:\n" + std::string([[err localizedDescription] UTF8String]));

        impl_->p_embed         = impl_->make_pipe("df_embed_q8_g64");
        impl_->p_rms           = impl_->make_pipe("df_rms_norm_2048");
        impl_->p_bf16_m8       = impl_->make_pipe("df_bf16_gemm_m8_n16");
        impl_->p_bf16_m8_sk    = impl_->make_pipe("df_bf16_gemm_m8_n16_sk");
        impl_->p_sk_reduce     = impl_->make_pipe("df_splitk_reduce");
        impl_->p_bf16_m64      = impl_->make_pipe("df_bf16_gemm_m64_n64");
        impl_->p_mlp_gu_m8     = impl_->make_pipe("df_mlp_gu_swiglu_m8");
        impl_->p_gdc_prep      = impl_->make_pipe("df_gdc_prepare");
        impl_->p_gdc_fin       = impl_->make_pipe("df_gdc_finish_add");
        impl_->p_ctx_kv_rope   = impl_->make_pipe("df_ctx_kv_rope_store");
        impl_->p_prop_qkv_rope = impl_->make_pipe("df_prop_qkv_rope");
        impl_->p_gqa           = impl_->make_pipe("df_gqa_attention");
        impl_->p_gqa_p1        = impl_->make_pipe("df_gqa_flash_p1");
        impl_->p_gqa_p2        = impl_->make_pipe("df_gqa_flash_p2");
        impl_->p_lm_project    = impl_->make_pipe("df_lm_head_project");
        impl_->p_lm_top16_s1   = impl_->make_pipe("df_lm_head_top16_stage1");
        impl_->p_lm_top16_s2   = impl_->make_pipe("df_lm_head_top16_stage2");
        impl_->p_selector      = impl_->make_pipe("df_candidate_selector");

        impl_->st.load_single_file(draft_dir + "/model.safetensors");
        impl_->fc_w          = impl_->copy_tensor("fc.weight");
        impl_->hidden_norm_w = impl_->copy_tensor("hidden_norm.weight");
        impl_->norm_w        = impl_->copy_tensor("norm.weight");
        impl_->sel_hproj_w   = impl_->copy_tensor("candidate_selector.hidden_projection.weight");
        impl_->sel_pred_cb   = impl_->copy_tensor("candidate_selector.predecessor_codebook");
        impl_->sel_succ_cb   = impl_->copy_tensor("candidate_selector.successor_codebook");

        for (int i = 0; i < 5; ++i) {
            std::string pfx = "layers." + std::to_string(i) + ".";
            auto& lw = impl_->layers[i];
            lw.input_ln       = impl_->copy_tensor(pfx + "input_layernorm.weight");
            lw.post_attn_ln   = impl_->copy_tensor(pfx + "post_attention_layernorm.weight");
            lw.attn_conv_base = impl_->copy_tensor(pfx + "attention_conv.base_kernel");
            lw.attn_conv_proj = impl_->copy_tensor(pfx + "attention_conv.kernel_projection.weight");
            lw.mlp_conv_base  = impl_->copy_tensor(pfx + "mlp_conv.base_kernel");
            lw.mlp_conv_proj  = impl_->copy_tensor(pfx + "mlp_conv.kernel_projection.weight");
            lw.qkv_proj       = impl_->concat_tensors({pfx + "self_attn.q_proj.weight", pfx + "self_attn.k_proj.weight", pfx + "self_attn.v_proj.weight"});
            lw.kv_proj        = impl_->concat_tensors({pfx + "self_attn.k_proj.weight", pfx + "self_attn.v_proj.weight"});
            lw.o_proj         = impl_->copy_tensor(pfx + "self_attn.o_proj.weight");
            lw.q_norm         = impl_->copy_tensor(pfx + "self_attn.q_norm.weight");
            lw.k_norm         = impl_->copy_tensor(pfx + "self_attn.k_norm.weight");
            lw.mlp_gu         = impl_->interleave_bf16_gu(pfx + "mlp.gate_proj.weight", pfx + "mlp.up_proj.weight");
            lw.mlp_down       = impl_->copy_tensor(pfx + "mlp.down_proj.weight");

            for (int b = 0; b < 4; ++b) {
                impl_->banks[b].caches[i].k_cache = impl_->alloc_buf(2 * Impl::WINDOW * 128 * sizeof(uint16_t));
                impl_->banks[b].caches[i].v_cache = impl_->alloc_buf(2 * Impl::WINDOW * 128 * sizeof(uint16_t));
            }
        }

        impl_->tok_ids    = impl_->alloc_buf(8 * sizeof(int));
        impl_->x_buf      = impl_->alloc_buf(8 * 2048 * sizeof(float));
        impl_->norm_buf   = impl_->alloc_buf(8 * 2048 * sizeof(float));
        impl_->dyn_buf    = impl_->alloc_buf(8 * 512 * sizeof(float));
        impl_->prep_buf   = impl_->alloc_buf(8 * 2048 * sizeof(float));
        impl_->qkv_buf    = impl_->alloc_buf(8 * 2560 * sizeof(float));
        impl_->Q_buf      = impl_->alloc_buf(8 * 16 * 128 * sizeof(float));
        impl_->PK_buf     = impl_->alloc_buf(2 * 8 * 128 * sizeof(uint16_t));
        impl_->PV_buf     = impl_->alloc_buf(2 * 8 * 128 * sizeof(uint16_t));
        impl_->attn_buf   = impl_->alloc_buf(8 * 2048 * sizeof(float));
        impl_->o_buf      = impl_->alloc_buf(8 * 2048 * sizeof(float));
        impl_->mlp_mid    = impl_->alloc_buf(8 * 6144 * sizeof(float));
        impl_->ctx_raw    = impl_->alloc_buf(2048 * 2048 * sizeof(float));
        impl_->ctx_norm   = impl_->alloc_buf(2048 * 2048 * sizeof(float));
        impl_->ctx_kv     = impl_->alloc_buf(2048 * 512 * sizeof(float));
        impl_->h_proj_buf = impl_->alloc_buf(8 * 256 * sizeof(float));
        impl_->lm_logits = impl_->alloc_buf(7 * Impl::vocab * sizeof(float));
        impl_->lm_part_val = impl_->alloc_buf(8 * 16384 * sizeof(float));
        impl_->lm_part_idx = impl_->alloc_buf(8 * 16384 * sizeof(int));
        impl_->sk_part_buf = impl_->alloc_buf(16 * 8 * 2560 * sizeof(float));
        impl_->gqa_flash_buf = impl_->alloc_buf(8 * 16 * 8 * 130 * sizeof(float));
        impl_->top16_val  = impl_->alloc_buf(8 * 16 * sizeof(float));
        impl_->top16_idx  = impl_->alloc_buf(8 * 16 * sizeof(int));
        impl_->rows = impl_->alloc_buf(Impl::vocab * sizeof(uint32_t));
        impl_->init_rows({});
        impl_->out_draft  = impl_->alloc_buf(16 * sizeof(int));

        reset_cache();
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[qwen4-turbo] Loaded DFlash2-5L-BF16 draft model into Metal in %.2fs\n", sec);
    }
}

void DFlash2Engine::reset_cache() {
    auto& bank = impl_->banks[impl_->active_bank];
    bank.branch_uid = 0;
    bank.valid_lo = 0;
    bank.valid_hi = 0;
    bank.max_written = 0;
    impl_->kv_offset = 0;
}

double DFlash2Engine::draft_step(int anchor_token, int num_new_ctx, std::vector<int>& out_draft7, bool is_causal, int cap_row_offset) {
    @autoreleasepool {
        uint32_t L = 8u;
        uint32_t prop_len = 7u;
        float eps = Impl::EPS;
        uint32_t window = Impl::WINDOW;
        uint32_t causal_flag = is_causal ? 1u : 0u;
        auto& bank = impl_->banks[impl_->active_bank];

        // Prepare [anchor, MASK, MASK, MASK, MASK, MASK, MASK, MASK]
        int* tp = (int*)impl_->tok_ids.contents;
        tp[0] = anchor_token;
        for (int i = 1; i < 8; ++i) tp[i] = Impl::MASK_TOKEN_ID;

        // Handle sliding window truncation if num_new_ctx > 2047
        int skip = 0;
        if (num_new_ctx > 2047) {
            skip = num_new_ctx - 2047;
            impl_->kv_offset += skip;
            num_new_ctx = 2047;
        }
        uint32_t S = (uint32_t)num_new_ctx;
        uint32_t cur_off = (uint32_t)impl_->kv_offset;
        uint32_t new_off = cur_off + S;
        size_t cap_byte_off = size_t(cap_row_offset + skip) * 10240u * sizeof(float);

        auto commit_bank = [&]() {
            impl_->kv_offset = (int)new_off;
            if (S > 0u) {
                if (bank.valid_hi == 0u || cur_off > bank.valid_hi) {
                    bank.valid_lo = cur_off;
                    bank.max_written = new_off;
                } else {
                    bank.max_written = std::max(bank.max_written, new_off);
                    uint32_t min_valid = (bank.max_written > Impl::WINDOW) ? (bank.max_written - Impl::WINDOW) : 0u;
                    bank.valid_lo = std::max(bank.valid_lo, min_valid);
                }
                bank.valid_hi = new_off;
            }
        };

        static int prof_calls = 0;
        static bool do_prof = (std::getenv("Q4_DF_PROF") != nullptr);
        if (do_prof && ++prof_calls == 5) {
            auto timed = [&](auto&& fn) -> double {
                id<MTLCommandBuffer> tcb = [impl_->queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> tenc = [tcb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                fn(tenc);
                [tenc endEncoding]; [tcb commit]; [tcb waitUntilCompleted];
                return (tcb.GPUEndTime - tcb.GPUStartTime) * 1e3;
            };
            double t_fc = 0, t_kv = 0, t_convp = 0, t_qkv = 0, t_gqa = 0, t_o = 0, t_gu = 0, t_down = 0, t_lm1 = 0, t_lm2_sel = 0, t_misc = 0;
            t_fc += timed([&](id<MTLComputeCommandEncoder> e){
                [e setComputePipelineState:impl_->p_embed];
                [e setBuffer:impl_->embed_w offset:0 atIndex:0]; [e setBuffer:impl_->embed_s offset:0 atIndex:1];
                [e setBuffer:impl_->embed_b offset:0 atIndex:2]; [e setBuffer:impl_->tok_ids offset:0 atIndex:3];
                [e setBuffer:impl_->x_buf offset:0 atIndex:4]; [e setBytes:&L length:4 atIndex:5];
                [e dispatchThreads:MTLSizeMake(2048, L, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (S > 0u) impl_->encode_bf16_gemm(e, impl_->fc_w, impl_->target_cap_buf, cap_byte_off, impl_->ctx_raw, 2048u, 10240u, S, 4u);
            });
            if (S > 0u) t_misc += timed([&](id<MTLComputeCommandEncoder> e){
                [e setComputePipelineState:impl_->p_rms];
                [e setBuffer:impl_->ctx_raw offset:0 atIndex:0]; [e setBuffer:impl_->hidden_norm_w offset:0 atIndex:1];
                [e setBuffer:impl_->ctx_norm offset:0 atIndex:2]; [e setBytes:&eps length:4 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
            for (int i = 0; i < 5; ++i) {
                const auto& lw = impl_->layers[i]; auto& lc = bank.caches[i];
                t_kv += timed([&](id<MTLComputeCommandEncoder> e){
                    [e setComputePipelineState:impl_->p_rms];
                    [e setBuffer:impl_->x_buf offset:0 atIndex:0]; [e setBuffer:lw.input_ln offset:0 atIndex:1];
                    [e setBuffer:impl_->norm_buf offset:0 atIndex:2]; [e setBytes:&eps length:4 atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(L, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (S > 0u) impl_->encode_bf16_gemm(e, lw.kv_proj, impl_->ctx_norm, 0, impl_->ctx_kv, 512u, 2048u, S, 8u);
                });
                t_convp += timed([&](id<MTLComputeCommandEncoder> e){
                    impl_->encode_bf16_gemm(e, lw.attn_conv_proj, impl_->norm_buf, 0, impl_->dyn_buf, 512u, 2048u, L, 8u);
                    if (S > 0u) {
                        [e setComputePipelineState:impl_->p_ctx_kv_rope];
                        [e setBuffer:impl_->ctx_kv offset:0 atIndex:0]; [e setBuffer:lw.k_norm offset:0 atIndex:1];
                        [e setBuffer:lc.k_cache offset:0 atIndex:2]; [e setBuffer:lc.v_cache offset:0 atIndex:3];
                        [e setBytes:&cur_off length:4 atIndex:4]; [e setBytes:&window length:4 atIndex:5]; [e setBytes:&eps length:4 atIndex:6];
                        [e dispatchThreadgroups:MTLSizeMake(2, S, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                });
                t_misc += timed([&](id<MTLComputeCommandEncoder> e){
                    [e setComputePipelineState:impl_->p_gdc_prep];
                    [e setBuffer:impl_->norm_buf offset:0 atIndex:0]; [e setBuffer:impl_->dyn_buf offset:0 atIndex:1];
                    [e setBuffer:lw.attn_conv_base offset:0 atIndex:2]; [e setBuffer:impl_->prep_buf offset:0 atIndex:3];
                    [e setBytes:&L length:4 atIndex:4];
                    [e dispatchThreads:MTLSizeMake(2048, L, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
                t_qkv += timed([&](id<MTLComputeCommandEncoder> e){
                    impl_->encode_bf16_gemm(e, lw.qkv_proj, impl_->prep_buf, 0, impl_->qkv_buf, 2560u, 2048u, L, 4u);
                });
                t_gqa += timed([&](id<MTLComputeCommandEncoder> e){
                    [e setComputePipelineState:impl_->p_prop_qkv_rope];
                    [e setBuffer:impl_->qkv_buf offset:0 atIndex:0]; [e setBuffer:lw.q_norm offset:0 atIndex:1];
                    [e setBuffer:lw.k_norm offset:0 atIndex:2]; [e setBuffer:impl_->Q_buf offset:0 atIndex:3];
                    [e setBuffer:impl_->PK_buf offset:0 atIndex:4]; [e setBuffer:impl_->PV_buf offset:0 atIndex:5];
                    [e setBytes:&new_off length:4 atIndex:6]; [e setBytes:&L length:4 atIndex:7]; [e setBytes:&eps length:4 atIndex:8];
                    [e dispatchThreadgroups:MTLSizeMake(18, L, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    impl_->bar(e);
                    [e setComputePipelineState:impl_->p_gqa_p1];
                    [e setBuffer:impl_->Q_buf offset:0 atIndex:0]; [e setBuffer:lc.k_cache offset:0 atIndex:1];
                    [e setBuffer:lc.v_cache offset:0 atIndex:2]; [e setBuffer:impl_->PK_buf offset:0 atIndex:3];
                    [e setBuffer:impl_->PV_buf offset:0 atIndex:4]; [e setBuffer:impl_->gqa_flash_buf offset:0 atIndex:5];
                    [e setBytes:&new_off length:4 atIndex:6]; [e setBytes:&L length:4 atIndex:7];
                    [e setBytes:&window length:4 atIndex:8]; [e setBytes:&causal_flag length:4 atIndex:9];
                    [e dispatchThreadgroups:MTLSizeMake(2, L, 8) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    impl_->bar(e);
                    [e setComputePipelineState:impl_->p_gqa_p2];
                    [e setBuffer:impl_->gqa_flash_buf offset:0 atIndex:0]; [e setBuffer:impl_->attn_buf offset:0 atIndex:1];
                    [e dispatchThreadgroups:MTLSizeMake(16, L, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                });
                t_o += timed([&](id<MTLComputeCommandEncoder> e){
                    impl_->encode_bf16_gemm(e, lw.o_proj, impl_->attn_buf, 0, impl_->o_buf, 2048u, 2048u, L, 4u);
                });
                t_misc += timed([&](id<MTLComputeCommandEncoder> e){
                    [e setComputePipelineState:impl_->p_gdc_fin];
                    [e setBuffer:impl_->o_buf offset:0 atIndex:0]; [e setBuffer:impl_->dyn_buf offset:0 atIndex:1];
                    [e setBuffer:lw.attn_conv_base offset:0 atIndex:2]; [e setBuffer:impl_->x_buf offset:0 atIndex:3];
                    [e setBytes:&L length:4 atIndex:4];
                    [e dispatchThreads:MTLSizeMake(2048, L, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    impl_->bar(e);
                    [e setComputePipelineState:impl_->p_rms];
                    [e setBuffer:impl_->x_buf offset:0 atIndex:0]; [e setBuffer:lw.post_attn_ln offset:0 atIndex:1];
                    [e setBuffer:impl_->norm_buf offset:0 atIndex:2]; [e setBytes:&eps length:4 atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(L, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
                t_convp += timed([&](id<MTLComputeCommandEncoder> e){
                    impl_->encode_bf16_gemm(e, lw.mlp_conv_proj, impl_->norm_buf, 0, impl_->dyn_buf, 512u, 2048u, L, 8u);
                });
                t_misc += timed([&](id<MTLComputeCommandEncoder> e){
                    [e setComputePipelineState:impl_->p_gdc_prep];
                    [e setBuffer:impl_->norm_buf offset:0 atIndex:0]; [e setBuffer:impl_->dyn_buf offset:0 atIndex:1];
                    [e setBuffer:lw.mlp_conv_base offset:0 atIndex:2]; [e setBuffer:impl_->prep_buf offset:0 atIndex:3];
                    [e setBytes:&L length:4 atIndex:4];
                    [e dispatchThreads:MTLSizeMake(2048, L, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
                t_gu += timed([&](id<MTLComputeCommandEncoder> e){
                    [e setComputePipelineState:impl_->p_mlp_gu_m8];
                    [e setBuffer:lw.mlp_gu offset:0 atIndex:0]; [e setBuffer:impl_->prep_buf offset:0 atIndex:1];
                    [e setBuffer:impl_->mlp_mid offset:0 atIndex:2]; [e setBytes:&L length:4 atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(768, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                });
                t_down += timed([&](id<MTLComputeCommandEncoder> e){
                    impl_->encode_bf16_gemm(e, lw.mlp_down, impl_->mlp_mid, 0, impl_->o_buf, 2048u, 6144u, L, 4u);
                });
                t_misc += timed([&](id<MTLComputeCommandEncoder> e){
                    [e setComputePipelineState:impl_->p_gdc_fin];
                    [e setBuffer:impl_->o_buf offset:0 atIndex:0]; [e setBuffer:impl_->dyn_buf offset:0 atIndex:1];
                    [e setBuffer:lw.mlp_conv_base offset:0 atIndex:2]; [e setBuffer:impl_->x_buf offset:0 atIndex:3];
                    [e setBytes:&L length:4 atIndex:4];
                    [e dispatchThreads:MTLSizeMake(2048, L, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
            }
            t_misc += timed([&](id<MTLComputeCommandEncoder> e){
                [e setComputePipelineState:impl_->p_rms];
                [e setBuffer:impl_->x_buf offset:2048u*4u atIndex:0]; [e setBuffer:impl_->norm_w offset:0 atIndex:1];
                [e setBuffer:impl_->norm_buf offset:0 atIndex:2]; [e setBytes:&eps length:4 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(prop_len, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
            t_lm1 += timed([&](id<MTLComputeCommandEncoder> e){
                impl_->encode_draft_head(e, prop_len);
                impl_->encode_bf16_gemm(e, impl_->sel_hproj_w, impl_->norm_buf, 0, impl_->h_proj_buf, 256u, 2048u, prop_len);
            });
            t_lm2_sel += timed([&](id<MTLComputeCommandEncoder> e){
                [e setComputePipelineState:impl_->p_lm_top16_s2];
                [e setBuffer:impl_->lm_part_val offset:0 atIndex:0]; [e setBuffer:impl_->lm_part_idx offset:0 atIndex:1];
                [e setBuffer:impl_->top16_val offset:0 atIndex:2]; [e setBuffer:impl_->top16_idx offset:0 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(prop_len, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                impl_->bar(e);
                [e setComputePipelineState:impl_->p_selector];
                [e setBuffer:impl_->h_proj_buf offset:0 atIndex:0]; [e setBuffer:impl_->top16_val offset:0 atIndex:1];
                [e setBuffer:impl_->top16_idx offset:0 atIndex:2]; [e setBuffer:impl_->sel_pred_cb offset:0 atIndex:3];
                [e setBuffer:impl_->sel_succ_cb offset:0 atIndex:4]; [e setBuffer:impl_->out_draft offset:0 atIndex:5];
                [e setBytes:&anchor_token length:4 atIndex:6]; [e setBytes:&prop_len length:4 atIndex:7];
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
            double sum = t_fc + t_kv + t_convp + t_qkv + t_gqa + t_o + t_gu + t_down + t_lm1 + t_lm2_sel + t_misc;
            printf("\n=== DFLASH2 DRAFT_STEP PROFILE (S=%u, SUM=%.3f ms) ===\n", S, sum);
            printf("  fc (42MB)       : %.3f ms\n  ctx_kv (5x 2MB) : %.3f ms\n  conv_p (10x 2MB): %.3f ms\n  qkv (5x 10.5MB) : %.3f ms\n  gqa+rope (5x)   : %.3f ms\n  o_proj (5x 8MB) : %.3f ms\n  mlp_gu (5x 50MB): %.3f ms\n  mlp_dn (5x 25MB): %.3f ms\n  lm_project+top16: %.3f ms\n  lm_s2+sel       : %.3f ms\n  misc (rms+gdc)  : %.3f ms\n\n",
                   t_fc, t_kv, t_convp, t_qkv, t_gqa, t_o, t_gu, t_down, t_lm1, t_lm2_sel, t_misc);
            commit_bank();
            out_draft7.resize(7);
            const int* dp = (const int*)impl_->out_draft.contents;
            for (int i = 0; i < 7; ++i) out_draft7[i] = dp[i];
            return sum;
        }

        id<MTLCommandBuffer> cb = [impl_->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        // 1. CONCURRENT: Embed [anchor, MASK x 7] AND fc(target_cap[cap_row_offset+skip ..]) -> ctx_raw!
        [enc setComputePipelineState:impl_->p_embed];
        [enc setBuffer:impl_->embed_w offset:0 atIndex:0]; [enc setBuffer:impl_->embed_s offset:0 atIndex:1];
        [enc setBuffer:impl_->embed_b offset:0 atIndex:2]; [enc setBuffer:impl_->tok_ids offset:0 atIndex:3];
        [enc setBuffer:impl_->x_buf offset:0 atIndex:4]; [enc setBytes:&L length:4 atIndex:5];
        [enc dispatchThreads:MTLSizeMake(2048, L, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (S > 0u) {
            impl_->encode_bf16_gemm(enc, impl_->fc_w, impl_->target_cap_buf,
                                    cap_byte_off, impl_->ctx_raw, 2048u, 10240u, S, 4u);
        }
        impl_->bar(enc);

        if (S > 0u) {
            [enc setComputePipelineState:impl_->p_rms];
            [enc setBuffer:impl_->ctx_raw offset:0 atIndex:0]; [enc setBuffer:impl_->hidden_norm_w offset:0 atIndex:1];
            [enc setBuffer:impl_->ctx_norm offset:0 atIndex:2]; [enc setBytes:&eps length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            impl_->bar(enc);
        }

        // 2. Five DFlash2DecoderLayers
        for (int i = 0; i < 5; ++i) {
            const auto& lw = impl_->layers[i];
            auto& lc = bank.caches[i];

            // 2a. input_layernorm(x) AND ctx KV projection (CONCURRENT!)
            [enc setComputePipelineState:impl_->p_rms];
            [enc setBuffer:impl_->x_buf offset:0 atIndex:0]; [enc setBuffer:lw.input_ln offset:0 atIndex:1];
            [enc setBuffer:impl_->norm_buf offset:0 atIndex:2]; [enc setBytes:&eps length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(L, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (S > 0u) {
                impl_->encode_bf16_gemm(enc, lw.kv_proj, impl_->ctx_norm, 0, impl_->ctx_kv, 512u, 2048u, S, 8u);
            }
            impl_->bar(enc);

            // 2b. attention_conv.kernel_projection(norm_buf) AND ctx_kv_rope_store (CONCURRENT!)
            impl_->encode_bf16_gemm(enc, lw.attn_conv_proj, impl_->norm_buf, 0, impl_->dyn_buf, 512u, 2048u, L, 8u);
            if (S > 0u) {
                [enc setComputePipelineState:impl_->p_ctx_kv_rope];
                [enc setBuffer:impl_->ctx_kv offset:0 atIndex:0]; [enc setBuffer:lw.k_norm offset:0 atIndex:1];
                [enc setBuffer:lc.k_cache offset:0 atIndex:2]; [enc setBuffer:lc.v_cache offset:0 atIndex:3];
                [enc setBytes:&cur_off length:4 atIndex:4]; [enc setBytes:&window length:4 atIndex:5]; [enc setBytes:&eps length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(2, S, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            impl_->bar(enc);

            // 2c. attention_conv.prepare -> prep_buf
            [enc setComputePipelineState:impl_->p_gdc_prep];
            [enc setBuffer:impl_->norm_buf offset:0 atIndex:0]; [enc setBuffer:impl_->dyn_buf offset:0 atIndex:1];
            [enc setBuffer:lw.attn_conv_base offset:0 atIndex:2]; [enc setBuffer:impl_->prep_buf offset:0 atIndex:3];
            [enc setBytes:&L length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(2048, L, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            impl_->bar(enc);

            // 2d. Proposal QKV proj -> Q, PK, PV + RoPE
            impl_->encode_bf16_gemm(enc, lw.qkv_proj, impl_->prep_buf, 0, impl_->qkv_buf, 2560u, 2048u, L, 4u);
            impl_->bar(enc);

            [enc setComputePipelineState:impl_->p_prop_qkv_rope];
            [enc setBuffer:impl_->qkv_buf offset:0 atIndex:0]; [enc setBuffer:lw.q_norm offset:0 atIndex:1];
            [enc setBuffer:lw.k_norm offset:0 atIndex:2]; [enc setBuffer:impl_->Q_buf offset:0 atIndex:3];
            [enc setBuffer:impl_->PK_buf offset:0 atIndex:4]; [enc setBuffer:impl_->PV_buf offset:0 atIndex:5];
            [enc setBytes:&new_off length:4 atIndex:6]; [enc setBytes:&L length:4 atIndex:7]; [enc setBytes:&eps length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(18, L, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            impl_->bar(enc);

            // 2e. FlashDecoding Shared-KV GQA-8 Attention -> attn_buf -> o_proj -> attention_conv.finish + residual
            [enc setComputePipelineState:impl_->p_gqa_p1];
            [enc setBuffer:impl_->Q_buf offset:0 atIndex:0]; [enc setBuffer:lc.k_cache offset:0 atIndex:1];
            [enc setBuffer:lc.v_cache offset:0 atIndex:2]; [enc setBuffer:impl_->PK_buf offset:0 atIndex:3];
            [enc setBuffer:impl_->PV_buf offset:0 atIndex:4]; [enc setBuffer:impl_->gqa_flash_buf offset:0 atIndex:5];
            [enc setBytes:&new_off length:4 atIndex:6]; [enc setBytes:&L length:4 atIndex:7];
            [enc setBytes:&window length:4 atIndex:8]; [enc setBytes:&causal_flag length:4 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(2, L, 8) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            impl_->bar(enc);
            [enc setComputePipelineState:impl_->p_gqa_p2];
            [enc setBuffer:impl_->gqa_flash_buf offset:0 atIndex:0]; [enc setBuffer:impl_->attn_buf offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(16, L, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            impl_->bar(enc);

            impl_->encode_bf16_gemm(enc, lw.o_proj, impl_->attn_buf, 0, impl_->o_buf, 2048u, 2048u, L, 4u);
            impl_->bar(enc);

            [enc setComputePipelineState:impl_->p_gdc_fin];
            [enc setBuffer:impl_->o_buf offset:0 atIndex:0]; [enc setBuffer:impl_->dyn_buf offset:0 atIndex:1];
            [enc setBuffer:lw.attn_conv_base offset:0 atIndex:2]; [enc setBuffer:impl_->x_buf offset:0 atIndex:3];
            [enc setBytes:&L length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(2048, L, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            impl_->bar(enc);

            // 2f. post_attention_layernorm -> mlp_conv.prepare -> fused gate+up+SwiGLU -> down -> mlp_conv.finish + residual
            [enc setComputePipelineState:impl_->p_rms];
            [enc setBuffer:impl_->x_buf offset:0 atIndex:0]; [enc setBuffer:lw.post_attn_ln offset:0 atIndex:1];
            [enc setBuffer:impl_->norm_buf offset:0 atIndex:2]; [enc setBytes:&eps length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(L, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            impl_->bar(enc);

            impl_->encode_bf16_gemm(enc, lw.mlp_conv_proj, impl_->norm_buf, 0, impl_->dyn_buf, 512u, 2048u, L, 8u);
            impl_->bar(enc);

            [enc setComputePipelineState:impl_->p_gdc_prep];
            [enc setBuffer:impl_->norm_buf offset:0 atIndex:0]; [enc setBuffer:impl_->dyn_buf offset:0 atIndex:1];
            [enc setBuffer:lw.mlp_conv_base offset:0 atIndex:2]; [enc setBuffer:impl_->prep_buf offset:0 atIndex:3];
            [enc setBytes:&L length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(2048, L, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            impl_->bar(enc);

            [enc setComputePipelineState:impl_->p_mlp_gu_m8];
            [enc setBuffer:lw.mlp_gu offset:0 atIndex:0]; [enc setBuffer:impl_->prep_buf offset:0 atIndex:1];
            [enc setBuffer:impl_->mlp_mid offset:0 atIndex:2]; [enc setBytes:&L length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(768, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            impl_->bar(enc);

            impl_->encode_bf16_gemm(enc, lw.mlp_down, impl_->mlp_mid, 0, impl_->o_buf, 2048u, 6144u, L, 4u);
            impl_->bar(enc);

            [enc setComputePipelineState:impl_->p_gdc_fin];
            [enc setBuffer:impl_->o_buf offset:0 atIndex:0]; [enc setBuffer:impl_->dyn_buf offset:0 atIndex:1];
            [enc setBuffer:lw.mlp_conv_base offset:0 atIndex:2]; [enc setBuffer:impl_->x_buf offset:0 atIndex:3];
            [enc setBytes:&L length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(2048, L, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            impl_->bar(enc);
        }

        // 3. Final RMSNorm on positions 1..7 (offset 1 * 2048 * 4B!)
        [enc setComputePipelineState:impl_->p_rms];
        [enc setBuffer:impl_->x_buf offset:2048u * sizeof(float) atIndex:0];
        [enc setBuffer:impl_->norm_w offset:0 atIndex:1];
        [enc setBuffer:impl_->norm_buf offset:0 atIndex:2];
        [enc setBytes:&eps length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(prop_len, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        impl_->bar(enc);

        // 4. Score the draft vocabulary and select partial candidates.
        impl_->encode_draft_head(enc, prop_len);
        impl_->encode_bf16_gemm(enc, impl_->sel_hproj_w, impl_->norm_buf, 0, impl_->h_proj_buf, 256u, 2048u, prop_len);
        impl_->bar(enc);

        // 5. Global Top-16 merge (stage 2)
        [enc setComputePipelineState:impl_->p_lm_top16_s2];
        [enc setBuffer:impl_->lm_part_val offset:0 atIndex:0]; [enc setBuffer:impl_->lm_part_idx offset:0 atIndex:1];
        [enc setBuffer:impl_->top16_val offset:0 atIndex:2]; [enc setBuffer:impl_->top16_idx offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(prop_len, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        impl_->bar(enc);

        // 6. CandidateSelector (0.02 ms!) -> out_draft[0..6]
        [enc setComputePipelineState:impl_->p_selector];
        [enc setBuffer:impl_->h_proj_buf offset:0 atIndex:0]; [enc setBuffer:impl_->top16_val offset:0 atIndex:1];
        [enc setBuffer:impl_->top16_idx offset:0 atIndex:2]; [enc setBuffer:impl_->sel_pred_cb offset:0 atIndex:3];
        [enc setBuffer:impl_->sel_succ_cb offset:0 atIndex:4]; [enc setBuffer:impl_->out_draft offset:0 atIndex:5];
        [enc setBytes:&anchor_token length:4 atIndex:6]; [enc setBytes:&prop_len length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) throw std::runtime_error("Metal draft failed");
        commit_bank();

        out_draft7.resize(7);
        const int* dp = (const int*)impl_->out_draft.contents;
        for (int i = 0; i < 7; ++i) out_draft7[i] = dp[i];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
    }
}

namespace {

static void build_probs(const float* logits, int vocab, const SamplingParams& sp,
                        std::vector<std::pair<int, float>>& out_probs) {
    out_probs.clear();
    float max_l = -std::numeric_limits<float>::infinity();
    int first = 0;
#if defined(__aarch64__)
    // Ignore NaN and both infinities, exactly as in the scalar tail.
    float32x4_t peak = vdupq_n_f32(max_l);
    const auto finite_limit = vdupq_n_f32(std::numeric_limits<float>::max());
    for (; first + 4 <= vocab; first += 4) {
        auto v = vld1q_f32(logits + first);
        auto valid = vcleq_f32(vabsq_f32(v), finite_limit);
        peak = vmaxq_f32(peak, vbslq_f32(valid, v, peak));
    }
    max_l = vmaxvq_f32(peak);
#endif
    for (; first < vocab; ++first) {
        if (std::isfinite(logits[first]) && logits[first] > max_l) max_l = logits[first];
    }
    if (!std::isfinite(max_l)) {
        out_probs.assign(1, {0, 1.0f});
        return;
    }
    float temp = std::max(sp.temperature, 1e-5f);
    float inv_t = 1.0f / temp;
    float cutoff = max_l - 14.0f * temp; // exp(-14) < 1e-6
    auto include = [&](int i) {
        if (std::isfinite(logits[i]) && logits[i] >= cutoff)
            out_probs.emplace_back(i, logits[i]);
    };
    int i = 0;
#if defined(__aarch64__)
    // Keep candidate order stable for seeded sampling. Most groups are
    // entirely below the cutoff and need no scalar comparisons.
    for (; i + 16 <= vocab; i += 16) {
        auto v = vld1q_f32_x4(logits + i);
        auto a = vmaxnmq_f32(v.val[0], v.val[1]);
        auto b = vmaxnmq_f32(v.val[2], v.val[3]);
        if (vmaxnmvq_f32(vmaxnmq_f32(a, b)) < cutoff) continue;
        for (int j = 0; j < 16; ++j) include(i + j);
    }
#endif
    for (; i < vocab; ++i) include(i);
    const bool need_top_k = (sp.top_k > 0 && (int)out_probs.size() > sp.top_k);
    const bool need_top_p = (sp.top_p > 0.0f && sp.top_p < 1.0f && out_probs.size() > 1);
    if (need_top_k || need_top_p) {
        if (need_top_k && !need_top_p) {
            std::nth_element(out_probs.begin(), out_probs.begin() + sp.top_k, out_probs.end(),
                             [](const auto& a, const auto& b) { return a.second > b.second; });
            out_probs.resize(sp.top_k);
        } else {
            std::sort(out_probs.begin(), out_probs.end(),
                      [](const auto& a, const auto& b) { return a.second > b.second; });
            if (need_top_k) out_probs.resize(sp.top_k);
        }
    }
    double sum = 0.0;
    for (auto& kv : out_probs) {
        kv.second = std::exp((kv.second - max_l) * inv_t);
        sum += kv.second;
    }
    if (sum <= 0.0 || !std::isfinite(sum)) {
        out_probs.assign(1, {0, 1.0f});
        return;
    }
    float inv_sum = float(1.0 / sum);
    for (auto& kv : out_probs) kv.second *= inv_sum;
    if (need_top_p) {
        float cum = 0.0f;
        size_t keep = 0;
        for (size_t i = 0; i < out_probs.size(); ++i) {
            cum += out_probs[i].second;
            keep = i + 1;
            if (cum >= sp.top_p) break;
        }
        out_probs.resize(keep);
        float renorm = 1.0f / cum;
        for (auto& kv : out_probs) kv.second *= renorm;
    }
}

static int sample_from_probs(const std::vector<std::pair<int, float>>& probs,
                             std::mt19937_64& rng, int exclude_tok = -1) {
    float total = 0.0f;
    for (const auto& kv : probs) {
        if (kv.first != exclude_tok) total += kv.second;
    }
    if (total <= 0.0f) return probs[0].first;
    std::uniform_real_distribution<float> dist(0.0f, total);
    float r = dist(rng);
    float cum = 0.0f;
    int last = probs[0].first;
    for (const auto& kv : probs) {
        if (kv.first == exclude_tok) continue;
        last = kv.first;
        cum += kv.second;
        if (r <= cum) return kv.first;
    }
    return last;
}

static float prob_of(const std::vector<std::pair<int, float>>& probs, int tok) {
    for (const auto& kv : probs) {
        if (kv.first == tok) return kv.second;
    }
    return 0.0f;
}

} // namespace

SpeculativeStats DFlash2Engine::generate_greedy(Qwen4Engine& target,
                                                const std::vector<int>& prompt_ids,
                                                int max_new_tokens,
                                                std::vector<int>& out_tokens,
                                                bool stop_on_eos,
                                                bool is_causal,
                                                std::function<void(int)> on_token, bool reuse) {
    return generate(target, prompt_ids, max_new_tokens, out_tokens, SamplingParams{},
                    stop_on_eos, is_causal, std::move(on_token), reuse, nullptr);
}

SpeculativeStats DFlash2Engine::generate(Qwen4Engine& target,
                                         const std::vector<int>& prompt_ids,
                                         int max_new_tokens,
                                         std::vector<int>& out_tokens,
                                         const SamplingParams& sampling,
                                         bool stop_on_eos,
                                         bool is_causal,
                                         std::function<void(int)> on_token,
                                         bool reuse,
                                         const std::atomic<bool>* cancel,
                                         int original_length) {
    if (original_length < 0 || original_length > int(prompt_ids.size()))
        throw std::invalid_argument("Bad resume boundary");
    if (max_new_tokens < 1 || max_new_tokens > target.config().max_seq_len ||
        prompt_ids.empty() || prompt_ids.size() > size_t(target.config().max_seq_len - max_new_tokens))
        throw std::invalid_argument("Check prompt length, --max-tokens and --max-seq");
    auto start = std::chrono::steady_clock::now();
    out_tokens.clear();
    SpeculativeStats st{};
    target.take_rollback_gpu_ms();
    if (!reuse) target.reset_cache();
    auto is_stop = [&](int tok) { return stop_on_eos && (tok == target.config().eos_token_id || tok == 248046); };

    const bool do_sample = sampling.temperature > 0.0f;
    std::mt19937_64 rng(sampling.has_seed ? sampling.seed
        : (uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count());
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::vector<std::pair<int, float>> probs;
    const int vocab_sz = target.config().vocab_size;

    // 1. Prefill prompt with DFlash2 hidden capture enabled on last chunk!
    auto pre = reuse ? target.prefill_cached(prompt_ids, st.cached_tokens, max_new_tokens, do_sample, cancel)
                     : target.forward_greedy(prompt_ids, nullptr, true, do_sample);
    st.prefill_tokens = std::max(0, target.current_pos() - st.cached_tokens);
    st.prefill_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    st.prefill_gpu_ms = pre.gpu_ms;
    st.ssd_restore_ms = pre.ssd_restore_ms;
    if (cancel && cancel->load(std::memory_order_relaxed)) return st;
    int bonus = pre.next_token;
    if (do_sample) {
        build_probs(target.logits_ptr(), vocab_sz, sampling, probs);
        bonus = sample_from_probs(probs, rng);
    }
    out_tokens.push_back(bonus);
    if (on_token) on_token(bonus);
    if ((int)out_tokens.size() >= max_new_tokens || is_stop(bonus)) {
        st.total_generated = 0;
        return st;
    }

    auto wall0 = std::chrono::steady_clock::now();
    int ctx_len = 0;
    int cap_row_offset = 0;
    bool rows_ready = false;
    auto prepare_draft = [&]() {
        if (!rows_ready) {
            impl_->init_rows(prompt_ids);
            rows_ready = true;
        }
        if (reuse) {
            int slot = target.active_slot();
            impl_->active_bank = (slot >= 0 && slot < 3) ? slot : 3;
            auto& bank = impl_->banks[impl_->active_bank];
            uint64_t uid = target.branch_uid();
            int P = target.current_pos();
            int need_lo = std::max(0, P - 2047);
            int sync_pos = std::min((int)bank.valid_hi, target.dflash_valid_pos());
            int delta = P - sync_pos;
            bool can_incremental = (slot >= 0 && slot < 3) &&
                                   bank.branch_uid == uid &&
                                   sync_pos > 0 &&
                                   (int)bank.valid_lo <= need_lo &&
                                   sync_pos >= need_lo &&
                                   delta >= 0 && delta <= 2047;
            if (can_incremental) {
                ctx_len = target.load_dflash_tail(delta, cap_row_offset);
                if (ctx_len == delta) {
                    bank.valid_hi = (uint32_t)sync_pos;
                    impl_->kv_offset = sync_pos;
                } else {
                    reset_cache();
                    bank.branch_uid = uid;
                    ctx_len = target.load_dflash_tail(2047, cap_row_offset);
                    impl_->kv_offset = P - ctx_len;
                }
            } else {
                reset_cache();
                bank.branch_uid = uid;
                ctx_len = target.load_dflash_tail(2047, cap_row_offset);
                impl_->kv_offset = P - ctx_len;
            }
        } else {
            impl_->active_bank = 3;
            reset_cache();
            ctx_len = target.dflash_cap_len();
            int skipped_prefix = (int)prompt_ids.size() - ctx_len;
            if (skipped_prefix > 0) impl_->kv_offset += skipped_prefix;
        }

    };

    // Reuse recent tool-call templates even after </think> or across multiple
    // tool calls. When lookup yields back to DFlash2, prepare_draft() resyncs
    // per-branch draft KV incrementally from the committed hidden-state tail.
    ToolDraft tool_draft(prompt_ids, original_length);
    const bool allow_lookup = reuse && !do_sample && stop_on_eos;
    bool prepared = false;
    std::vector<int> draft7(7), cand8(8), pred8;

    const char* budget = std::getenv("Q4_BUDGET");
    float limit = budget ? std::atof(budget) : 1.4f;
    // Track recent useful work. Avoid scoring long proposals on difficult
    // passages and expand quickly on predictable code or structured output.
    const bool adaptive = !budget && std::getenv("Q4_ADAPTIVE") && std::atoi(std::getenv("Q4_ADAPTIVE"));
    float hit_rate=0.66f;
    while ((int)out_tokens.size() < max_new_tokens) {
        if (cancel && cancel->load(std::memory_order_relaxed)) break;
        int rem = max_new_tokens - (int)out_tokens.size();
        if (rem <= 1) {
            auto r = target.forward_greedy({bonus}, nullptr, reuse, do_sample);
            int tok = r.next_token;
            if (do_sample && target.logits_ptr()) {
                build_probs(target.logits_ptr(), vocab_sz, sampling, probs);
                tok = sample_from_probs(probs, rng);
            }
            if (reuse) target.record_commit({bonus}, 1, r.next_token);
            out_tokens.push_back(tok);
            if (on_token) on_token(tok);
            st.total_verify_gpu_ms += r.gpu_ms;
            st.total_steps++;
            st.total_verified++;
            break;
        }

        auto t0 = std::chrono::steady_clock::now();
        const int cap = std::min({8, rem, target.config().max_seq_len - target.current_pos()});
        const int proposed = allow_lookup ? tool_draft.propose(out_tokens, draft7, cap) : 0;
        float costs[7] = {};
        int block = 1;
        if (proposed) {
            // The target verifies every position, including arguments and EOS.
            // Mark draft KV stale so the next neural step resyncs incrementally.
            block += proposed;
            prepared = false;
        } else {
            if (!prepared) {
                prepare_draft();
                prepared = true;
            }
            impl_->observe_bonus(bonus);
            st.total_draft_gpu_ms += draft_step(bonus, ctx_len, draft7, is_causal, cap_row_offset);
            cap_row_offset = 0;
            if (reuse) target.set_dflash_valid_pos((int)impl_->banks[impl_->active_bank].valid_hi);

            std::memcpy(costs, (const int*)impl_->out_draft.contents + 8, sizeof(costs));
            float cost = 0;
            while (block < cap) {
                cost += costs[block - 1];
                if (limit > 0 && cost > limit && block >= 2) break;
                ++block;
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        cand8.resize(block);
        cand8[0] = bonus;
        std::copy_n(draft7.begin(), block - 1, cand8.begin() + 1);
        st.total_verify_gpu_ms += target.forward_batch_greedy(cand8, pred8, true, true, do_sample);
        auto t2 = std::chrono::steady_clock::now();
        int matched = 0;
        int next_bonus = 0;
        if (!do_sample) {
            while (matched + 1 < block && !is_stop(pred8[matched]) && pred8[matched] == cand8[matched + 1]) ++matched;
            next_bonus = pred8[matched];
        } else {
            const float* all_logits = target.logits_ptr();
            while (matched + 1 < block) {
                build_probs(all_logits + size_t(matched) * vocab_sz, vocab_sz, sampling, probs);
                int draft_tok = cand8[matched + 1];
                float p_acc = prob_of(probs, draft_tok);
                if (u01(rng) < p_acc) {
                    if (is_stop(draft_tok)) { next_bonus = draft_tok; break; }
                    ++matched;
                } else {
                    next_bonus = sample_from_probs(probs, rng, draft_tok);
                    break;
                }
            }
            if (matched + 1 == block) {
                build_probs(all_logits + size_t(matched) * vocab_sz, vocab_sz, sampling, probs);
                next_bonus = sample_from_probs(probs, rng);
            }
        }
        // Exclude the target bonus and keep prompt lookup separate from DFlash.
        if (proposed) {
            st.lookup_proposed += block - 1;
            st.lookup_accepted += matched;
        } else {
            st.draft_proposed += block - 1;
            st.draft_accepted += matched;
        }
        int accepted = matched + 1;
        if (adaptive && block>1) {
            hit_rate += 0.12f*(float(matched)/float(block-1)-hit_rate);
            limit=std::clamp(0.9f+2.4f*(hit_rate-0.52f),0.65f,1.9f);
        }
        st.total_rollback_gpu_ms += target.commit_verify(accepted, cand8);
        if (reuse) target.record_commit(cand8, accepted, pred8[matched]);
        st.total_steps++;
        st.total_verified += block;
        if (std::getenv("Q4_DF_DEBUG")) {
            auto t3 = std::chrono::steady_clock::now();
            auto ms = [](auto t){ return std::chrono::duration<double,std::milli>(t).count(); };
            printf("times %.3f %.3f %.3f ",ms(t1-t0),ms(t2-t1),ms(t3-t2));
            printf("step %d ctx=%d block=%d accepted=%d costs", st.total_steps, ctx_len, block, accepted);
            for (float c : costs) printf(" %.3f", c);
            printf("\n");
        }

        // Emit matched draft tokens + new bonus token!
        bool hit_eos = false;
        for (int j = 0; j < matched && (int)out_tokens.size() < max_new_tokens; ++j) {
            int tok = cand8[j + 1];
            out_tokens.push_back(tok);
            if (on_token) on_token(tok);
            if (is_stop(tok)) { hit_eos = true; break; }
        }
        if (!hit_eos && (int)out_tokens.size() < max_new_tokens) {
            out_tokens.push_back(next_bonus);
            if (on_token) on_token(next_bonus);
            if (is_stop(next_bonus)) hit_eos = true;
        }
        if (hit_eos) break;

        bonus = next_bonus;
        ctx_len = accepted; // Next draft step consumes target.dflash_cap_buf()[0 .. accepted-1]!
    }

    if (reuse) target.checkpoint();
    else target.wait_pending_rollback();
    st.total_rollback_gpu_ms += target.take_rollback_gpu_ms();
    st.total_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall0).count();
    st.total_generated = (int)out_tokens.size() - 1; // decode tokens (excluding prefill bonus)
    st.avg_accept_len = (st.total_steps > 0) ? (double(st.total_generated) / double(st.total_steps)) : 0.0;
    st.tok_per_sec = (st.total_wall_ms > 0.0) ? (st.total_generated * 1000.0 / st.total_wall_ms) : 0.0;
    return st;
}

} // namespace q4t
