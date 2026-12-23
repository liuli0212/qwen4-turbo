#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "dflash2.hpp"
#include "draft_window.hpp"
#include "metal_utils.hpp"
#include "model_constants.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace q4t {

using Encoder = id<MTLComputeCommandEncoder>;

struct DraftTimings {
    double fc = 0, kv = 0, conv = 0, qkv = 0, attention = 0, output = 0;
    double gate_up = 0, down = 0, head = 0, selector = 0, misc = 0;

    double report(uint32_t rows) const {
        double sum = fc + kv + conv + qkv + attention + output + gate_up + down + head + selector + misc;
        printf("\n=== DFLASH2 DRAFT_STEP PROFILE (S=%u, SUM=%.3f ms) ===\n", rows, sum);
        printf("  fc (42MB)       : %.3f ms\n  ctx_kv (5x 2MB) : %.3f ms\n  conv_p (10x 2MB): %.3f ms\n"
               "  qkv (5x 10.5MB) : %.3f ms\n  gqa+rope (5x)   : %.3f ms\n  o_proj (5x 8MB) : %.3f ms\n"
               "  mlp_gu (5x 50MB): %.3f ms\n  mlp_dn (5x 25MB): %.3f ms\n  lm_project+top16: %.3f ms\n"
               "  lm_s2+sel       : %.3f ms\n  misc (rms+gdc)  : %.3f ms\n\n",
               fc, kv, conv, qkv, attention, output, gate_up, down, head, selector, misc);
        return sum;
    }
};

struct DFLayerWeights {
    id<MTLBuffer> input_ln = nil;
    id<MTLBuffer> post_attn_ln = nil;
    id<MTLBuffer> attn_conv_base = nil; // [2, 2, 2048]
    id<MTLBuffer> attn_conv_proj = nil; // [512, 2048]
    id<MTLBuffer> mlp_conv_base = nil;  // [2, 2, 2048]
    id<MTLBuffer> mlp_conv_proj = nil;  // [512, 2048]
    id<MTLBuffer> qkv_proj = nil;       // [2560, 2048] fused q+k+v
    id<MTLBuffer> kv_proj = nil;        // [512, 2048] fused k+v (for context)
    id<MTLBuffer> o_proj = nil;         // [2048, 2048]
    id<MTLBuffer> q_norm = nil;         // [128]
    id<MTLBuffer> k_norm = nil;         // [128]
    id<MTLBuffer> mlp_gu = nil;         // [12288, 2048] row-interleaved gate+up
    id<MTLBuffer> mlp_down = nil;       // [2048, 6144]
};

struct DFLayerCache {
    id<MTLBuffer> k_cache = nil; // [2, 2048, 128] bf16
    id<MTLBuffer> v_cache = nil; // [2, 2048, 128] bf16
};

// Draft-only vocabulary shortlist. The target always scores the full vocabulary.
// Qwen4's common CJK tokens mostly live above 96k, so the table auto-expands
// for multilingual prompts or mid-generation language switches.
struct DraftVocabShortlist {
    static constexpr uint32_t kVocab = arch::vocab_size;
    static constexpr int kDefaultBase = 65536;
    static constexpr int kMultilingualBase = 155648;
    static constexpr int kHighTokenStart = 96000;
    static constexpr int kSpecialTokenStart = 248000;

    id<MTLBuffer> rows = nil;
    uint32_t count = kVocab;
    std::vector<uint8_t> included;
    bool auto_expand = false;
    int high_tokens = 0;

    void add(int token) {
        if (token < 0 || token >= int(kVocab)) throw std::invalid_argument("Invalid draft token");
        if (!included[token]) {
            static_cast<uint32_t*>(rows.contents)[count++] = uint32_t(token);
            included[token] = 1;
        }
    }

    void observe_bonus(int token) {
        add(token);
        if (auto_expand && token >= kHighTokenStart && token < kSpecialTokenStart && ++high_tokens == 2) {
            for (int i = kDefaultBase; i < kMultilingualBase; ++i) add(i);
            auto_expand = false;
        }
    }

    void reset_for_prompt(const std::vector<int>& prompt) {
        const char* env = std::getenv("Q4_DRAFT_VOCAB");
        int base = env ? std::clamp(std::atoi(env), 4096, int(kVocab)) : kDefaultBase;
        if (!env && !prompt.empty()) {
            size_t high = 0;
            for (int t : prompt) high += (t >= kHighTokenStart && t < kSpecialTokenStart);
            if (high * 20 > prompt.size()) base = kMultilingualBase;
        }
        auto_expand = !env && base == kDefaultBase;
        high_tokens = 0;
        included.assign(kVocab, 0);
        uint32_t* dst = static_cast<uint32_t*>(rows.contents);
        uint32_t cnt = 0;
        std::memset(included.data(), 1, size_t(base));
        for (int i = 0; i < base; ++i) dst[cnt++] = uint32_t(i);
        for (int i = kSpecialTokenStart; i < int(kVocab); ++i) {
            if (!included[i]) { included[i] = 1; dst[cnt++] = uint32_t(i); }
        }
        count = cnt;
        for (int token : prompt) add(token);
    }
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
        DFLayerCache caches[arch::df_num_layers];
        DraftWindow window;
    };
    DFLayerWeights layers[arch::df_num_layers];
    static constexpr int scratch_bank = slot::count;
    static constexpr int bank_count = slot::count + 1;
    CacheBank banks[bank_count];
    int active_bank = scratch_bank; // also used for uncached requests
    int draft_calls = 0;

    // Scratch buffers
    id<MTLBuffer> tok_ids = nil;       // [8] int
    id<MTLBuffer> x_buf = nil;         // [8, 2048]
    id<MTLBuffer> norm_buf = nil;      // [8, 2048]
    id<MTLBuffer> dyn_buf = nil;       // [8, 512]
    id<MTLBuffer> prep_buf = nil;      // [8, 2048]
    id<MTLBuffer> qkv_buf = nil;       // [8, 2560]
    id<MTLBuffer> Q_buf = nil;         // [8, 16, 128]
    id<MTLBuffer> PK_buf = nil;        // [2, 8, 128] bf16
    id<MTLBuffer> PV_buf = nil;        // [2, 8, 128] bf16
    id<MTLBuffer> attn_buf = nil;      // [8, 2048]
    id<MTLBuffer> o_buf = nil;         // [8, 2048]
    id<MTLBuffer> mlp_mid = nil;       // [8, 6144]
    id<MTLBuffer> ctx_raw = nil;       // [2048, 2048] (fc output)
    id<MTLBuffer> ctx_norm = nil;      // [2048, 2048] (hidden_norm output)
    id<MTLBuffer> ctx_kv = nil;        // [2048, 512]
    id<MTLBuffer> h_proj_buf = nil;    // [8, 256]
    id<MTLBuffer> lm_logits = nil;     // [7, active vocabulary]
    id<MTLBuffer> lm_part_val = nil;   // [8, 16384]
    id<MTLBuffer> lm_part_idx = nil;   // [8, 16384]
    id<MTLBuffer> sk_part_buf = nil;   // [16, 8, 2560] Split-K scratch
    id<MTLBuffer> gqa_flash_buf = nil; // [8, 16, 8, 130] FlashDecoding scratch
    id<MTLBuffer> top16_val = nil;     // [8, 16]
    id<MTLBuffer> top16_idx = nil;     // [8, 16]
    id<MTLBuffer> out_draft = nil;     // arch::DraftOutput (64 bytes)

    DraftVocabShortlist shortlist;

    static constexpr uint32_t WINDOW = DraftWindow::capacity;
    static constexpr uint32_t block = block_size, proposals = block - 1;
    static constexpr float EPS = 1e-6f;

    id<MTLComputePipelineState> make_pipe(const char* name) {
        return mtl::make_compute_pipeline(dev, lib, name, "DFlash2 kernel");
    }

    id<MTLBuffer> alloc_buf(size_t bytes) {
        return mtl::alloc_shared_buffer(dev, bytes, "DFlash2 MTLBuffer");
    }

    id<MTLBuffer> copy_tensor(const std::string& name) {
        return mtl::copy_tensor_to_buffer(dev, st, name, "DFlash2 MTLBuffer");
    }

    id<MTLBuffer> concat_tensors(const std::vector<std::string>& names) {
        size_t tot = 0;
        for (const auto& n : names) tot += st.get(n).nbytes;
        id<MTLBuffer> b = alloc_buf(tot);
        uint8_t* dst = static_cast<uint8_t*>(b.contents);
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
        uint8_t* dst = static_cast<uint8_t*>(b.contents);
        constexpr size_t row_bytes = arch::hidden_size * sizeof(uint16_t);
        for (size_t r = 0; r < arch::df_mlp_inter; ++r) {
            std::memcpy(dst + (r * 2 + 0) * row_bytes, gt.data + r * row_bytes, row_bytes);
            std::memcpy(dst + (r * 2 + 1) * row_bytes, ut.data + r * row_bytes, row_bytes);
        }
        return b;
    }

    void load_pipelines(const std::string& shader_path) {
        lib = mtl::compile_metal_library(dev, shader_path, "DFlash2 shader");
        p_embed         = make_pipe("df_embed_q8_g64");
        p_rms           = make_pipe("df_rms_norm_2048");
        p_bf16_m8       = make_pipe("df_bf16_gemm_m8_n16");
        p_bf16_m8_sk    = make_pipe("df_bf16_gemm_m8_n16_sk");
        p_sk_reduce     = make_pipe("df_splitk_reduce");
        p_bf16_m64      = make_pipe("df_bf16_gemm_m64_n64");
        p_mlp_gu_m8     = make_pipe("df_mlp_gu_swiglu_m8");
        p_gdc_prep      = make_pipe("df_gdc_prepare");
        p_gdc_fin       = make_pipe("df_gdc_finish_add");
        p_ctx_kv_rope   = make_pipe("df_ctx_kv_rope_store");
        p_prop_qkv_rope = make_pipe("df_prop_qkv_rope");
        p_gqa_p1        = make_pipe("df_gqa_flash_p1");
        p_gqa_p2        = make_pipe("df_gqa_flash_p2");
        p_lm_project    = make_pipe("df_lm_head_project");
        p_lm_top16_s1   = make_pipe("df_lm_head_top16_stage1");
        p_lm_top16_s2   = make_pipe("df_lm_head_top16_stage2");
        p_selector      = make_pipe("df_candidate_selector");
    }

    void load_weights(const std::string& draft_dir) {
        st.load_single_file(draft_dir + "/model.safetensors");
        fc_w          = copy_tensor("fc.weight");
        hidden_norm_w = copy_tensor("hidden_norm.weight");
        norm_w        = copy_tensor("norm.weight");
        sel_hproj_w   = copy_tensor("candidate_selector.hidden_projection.weight");
        sel_pred_cb   = copy_tensor("candidate_selector.predecessor_codebook");
        sel_succ_cb   = copy_tensor("candidate_selector.successor_codebook");

        for (uint32_t i = 0; i < arch::df_num_layers; ++i) {
            const std::string pfx = "layers." + std::to_string(i) + ".";
            auto& lw = layers[i];
            lw.input_ln       = copy_tensor(pfx + "input_layernorm.weight");
            lw.post_attn_ln   = copy_tensor(pfx + "post_attention_layernorm.weight");
            lw.attn_conv_base = copy_tensor(pfx + "attention_conv.base_kernel");
            lw.attn_conv_proj = copy_tensor(pfx + "attention_conv.kernel_projection.weight");
            lw.mlp_conv_base  = copy_tensor(pfx + "mlp_conv.base_kernel");
            lw.mlp_conv_proj  = copy_tensor(pfx + "mlp_conv.kernel_projection.weight");
            lw.qkv_proj       = concat_tensors({pfx + "self_attn.q_proj.weight", pfx + "self_attn.k_proj.weight", pfx + "self_attn.v_proj.weight"});
            lw.kv_proj        = concat_tensors({pfx + "self_attn.k_proj.weight", pfx + "self_attn.v_proj.weight"});
            lw.o_proj         = copy_tensor(pfx + "self_attn.o_proj.weight");
            lw.q_norm         = copy_tensor(pfx + "self_attn.q_norm.weight");
            lw.k_norm         = copy_tensor(pfx + "self_attn.k_norm.weight");
            lw.mlp_gu         = interleave_bf16_gu(pfx + "mlp.gate_proj.weight", pfx + "mlp.up_proj.weight");
            lw.mlp_down       = copy_tensor(pfx + "mlp.down_proj.weight");

            for (auto& bank : banks) {
                bank.caches[i].k_cache = alloc_buf(arch::df_kv_heads * WINDOW * arch::df_head_dim * sizeof(uint16_t));
                bank.caches[i].v_cache = alloc_buf(arch::df_kv_heads * WINDOW * arch::df_head_dim * sizeof(uint16_t));
            }
        }
    }

    void alloc_scratch() {
        tok_ids       = alloc_buf(block * sizeof(int));
        x_buf         = alloc_buf(block * arch::hidden_size * sizeof(float));
        norm_buf      = alloc_buf(block * arch::hidden_size * sizeof(float));
        dyn_buf       = alloc_buf(block * 512u * sizeof(float));
        prep_buf      = alloc_buf(block * arch::hidden_size * sizeof(float));
        qkv_buf       = alloc_buf(block * 2560u * sizeof(float));
        Q_buf         = alloc_buf(block * 16u * arch::df_head_dim * sizeof(float));
        PK_buf        = alloc_buf(arch::df_kv_heads * block * arch::df_head_dim * sizeof(uint16_t));
        PV_buf        = alloc_buf(arch::df_kv_heads * block * arch::df_head_dim * sizeof(uint16_t));
        attn_buf      = alloc_buf(block * arch::hidden_size * sizeof(float));
        o_buf         = alloc_buf(block * arch::hidden_size * sizeof(float));
        mlp_mid       = alloc_buf(block * arch::df_mlp_inter * sizeof(float));
        ctx_raw       = alloc_buf(WINDOW * arch::hidden_size * sizeof(float));
        ctx_norm      = alloc_buf(WINDOW * arch::hidden_size * sizeof(float));
        ctx_kv        = alloc_buf(WINDOW * 512u * sizeof(float));
        h_proj_buf    = alloc_buf(block * arch::df_selector_rank * sizeof(float));
        lm_logits     = alloc_buf(proposals * arch::vocab_size * sizeof(float));
        lm_part_val   = alloc_buf(block * 16384u * sizeof(float));
        lm_part_idx   = alloc_buf(block * 16384u * sizeof(int));
        sk_part_buf   = alloc_buf(16u * block * 2560u * sizeof(float));
        gqa_flash_buf = alloc_buf(block * 16u * 8u * 130u * sizeof(float));
        top16_val     = alloc_buf(block * 16u * sizeof(float));
        top16_idx     = alloc_buf(block * 16u * sizeof(int));
        shortlist.rows = alloc_buf(arch::vocab_size * sizeof(uint32_t));
        shortlist.reset_for_prompt({});
        out_draft     = alloc_buf(sizeof(arch::DraftOutput));
        for (auto& bank : banks) bank.window.reset();
    }

    inline void encode_bf16_gemm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> W,
                                 id<MTLBuffer> X, size_t x_off, id<MTLBuffer> Y,
                                 uint32_t N, uint32_t K, uint32_t T, uint32_t k_splits = 1u) {
        if (T <= 16u && k_splits > 1u) {
            [enc setComputePipelineState:p_bf16_m8_sk];
            [enc setBuffer:W offset:0 atIndex:0]; [enc setBuffer:X offset:x_off atIndex:1]; [enc setBuffer:sk_part_buf offset:0 atIndex:2];
            mtl::set_const(enc, N, 3); mtl::set_const(enc, K, 4);
            mtl::set_const(enc, T, 5); mtl::set_const(enc, k_splits, 6);
            [enc dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, k_splits, (T + 7u) / 8u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            bar(enc);
            [enc setComputePipelineState:p_sk_reduce];
            [enc setBuffer:sk_part_buf offset:0 atIndex:0]; [enc setBuffer:Y offset:0 atIndex:1];
            mtl::set_const(enc, N, 2); mtl::set_const(enc, k_splits, 3);
            [enc dispatchThreads:MTLSizeMake(N, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (T <= 16u) {
            [enc setComputePipelineState:p_bf16_m8];
            [enc setBuffer:W offset:0 atIndex:0]; [enc setBuffer:X offset:x_off atIndex:1]; [enc setBuffer:Y offset:0 atIndex:2];
            mtl::set_const(enc, N, 3); mtl::set_const(enc, K, 4); mtl::set_const(enc, T, 5);
            [enc dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, (T + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            [enc setComputePipelineState:p_bf16_m64];
            [enc setBuffer:W offset:0 atIndex:0]; [enc setBuffer:X offset:x_off atIndex:1]; [enc setBuffer:Y offset:0 atIndex:2];
            mtl::set_const(enc, N, 3); mtl::set_const(enc, K, 4); mtl::set_const(enc, T, 5);
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (T + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void encode_draft_head(id<MTLComputeCommandEncoder> enc, uint32_t num_proposals) {
        const uint32_t V = shortlist.count;
        const uint32_t use_rows = V != arch::vocab_size;
        [enc setComputePipelineState:p_lm_project];
        [enc setBuffer:lm_w offset:0 atIndex:0]; [enc setBuffer:lm_s offset:0 atIndex:1];
        [enc setBuffer:lm_b offset:0 atIndex:2]; [enc setBuffer:norm_buf offset:0 atIndex:3];
        [enc setBuffer:lm_logits offset:0 atIndex:4];
        mtl::set_const(enc, V, 5); mtl::set_const(enc, num_proposals, 6);
        [enc setBuffer:shortlist.rows offset:0 atIndex:7]; mtl::set_const(enc, use_rows, 8);
        [enc dispatchThreadgroups:MTLSizeMake((V + 31u) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        bar(enc);

        [enc setComputePipelineState:p_lm_top16_s1];
        [enc setBuffer:lm_logits offset:0 atIndex:0];
        [enc setBuffer:lm_part_val offset:0 atIndex:1]; [enc setBuffer:lm_part_idx offset:0 atIndex:2];
        mtl::set_const(enc, V, 3); [enc setBuffer:shortlist.rows offset:0 atIndex:4];
        mtl::set_const(enc, use_rows, 5);
        [enc dispatchThreads:MTLSizeMake(1024, num_proposals, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    inline void bar(id<MTLComputeCommandEncoder> enc) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    void rms(Encoder enc, id<MTLBuffer> input, id<MTLBuffer> weight, id<MTLBuffer> output,
             uint32_t count, size_t offset = 0) {
        [enc setComputePipelineState:p_rms];
        [enc setBuffer:input offset:offset atIndex:0]; [enc setBuffer:weight offset:0 atIndex:1];
        [enc setBuffer:output offset:0 atIndex:2]; mtl::set_const(enc, EPS, 3);
        [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void convolution(Encoder enc, id<MTLComputePipelineState> kernel, id<MTLBuffer> input,
                     id<MTLBuffer> base, id<MTLBuffer> output) {
        [enc setComputePipelineState:kernel];
        [enc setBuffer:input offset:0 atIndex:0]; [enc setBuffer:dyn_buf offset:0 atIndex:1];
        [enc setBuffer:base offset:0 atIndex:2]; [enc setBuffer:output offset:0 atIndex:3];
        mtl::set_const(enc, block, 4);
        [enc dispatchThreads:MTLSizeMake(arch::hidden_size, block, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void attention(Encoder enc, const DFLayerWeights& lw, const DFLayerCache& lc,
                   uint32_t position, uint32_t causal_flag) {
        [enc setComputePipelineState:p_prop_qkv_rope];
        [enc setBuffer:qkv_buf offset:0 atIndex:0]; [enc setBuffer:lw.q_norm offset:0 atIndex:1];
        [enc setBuffer:lw.k_norm offset:0 atIndex:2]; [enc setBuffer:Q_buf offset:0 atIndex:3];
        [enc setBuffer:PK_buf offset:0 atIndex:4]; [enc setBuffer:PV_buf offset:0 atIndex:5];
        mtl::set_const(enc, position, 6); mtl::set_const(enc, block, 7); mtl::set_const(enc, EPS, 8);
        [enc dispatchThreadgroups:MTLSizeMake(18, block, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        bar(enc);

        // Flash decoding over shared KV, followed by the split reduction.
        [enc setComputePipelineState:p_gqa_p1];
        [enc setBuffer:Q_buf offset:0 atIndex:0]; [enc setBuffer:lc.k_cache offset:0 atIndex:1];
        [enc setBuffer:lc.v_cache offset:0 atIndex:2]; [enc setBuffer:PK_buf offset:0 atIndex:3];
        [enc setBuffer:PV_buf offset:0 atIndex:4]; [enc setBuffer:gqa_flash_buf offset:0 atIndex:5];
        mtl::set_const(enc, position, 6); mtl::set_const(enc, block, 7);
        mtl::set_const(enc, WINDOW, 8); mtl::set_const(enc, causal_flag, 9);
        [enc dispatchThreadgroups:MTLSizeMake(2, block, 8) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar(enc);
        [enc setComputePipelineState:p_gqa_p2];
        [enc setBuffer:gqa_flash_buf offset:0 atIndex:0]; [enc setBuffer:attn_buf offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(16, block, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void select_candidates(Encoder enc, int anchor_token) {
        [enc setComputePipelineState:p_lm_top16_s2];
        [enc setBuffer:lm_part_val offset:0 atIndex:0]; [enc setBuffer:lm_part_idx offset:0 atIndex:1];
        [enc setBuffer:top16_val offset:0 atIndex:2]; [enc setBuffer:top16_idx offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(proposals, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar(enc);

        [enc setComputePipelineState:p_selector];
        [enc setBuffer:h_proj_buf offset:0 atIndex:0]; [enc setBuffer:top16_val offset:0 atIndex:1];
        [enc setBuffer:top16_idx offset:0 atIndex:2]; [enc setBuffer:sel_pred_cb offset:0 atIndex:3];
        [enc setBuffer:sel_succ_cb offset:0 atIndex:4]; [enc setBuffer:out_draft offset:0 atIndex:5];
        mtl::set_const(enc, anchor_token, 6); mtl::set_const(enc, proposals, 7);
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    static double submit(id<MTLCommandBuffer> cb, Encoder enc) {
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) throw std::runtime_error("Metal draft failed");
        return (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
    }

    template <typename StageFn>
    inline void encode_layer(uint32_t layer_idx, uint32_t start, uint32_t count, bool causal,
                             DraftTimings& times, StageFn&& stage) {
        const auto& lw = layers[layer_idx];
        const auto& lc = banks[active_bank].caches[layer_idx];
        // Independent context and proposal projections run concurrently.
        stage(times.kv, [&](Encoder e) {
            rms(e, x_buf, lw.input_ln, norm_buf, block);
            if (count) encode_bf16_gemm(e, lw.kv_proj, ctx_norm, 0, ctx_kv, 512, arch::hidden_size, count, 8);
        });
        stage(times.conv, [&](Encoder e) {
            encode_bf16_gemm(e, lw.attn_conv_proj, norm_buf, 0, dyn_buf, 512, arch::hidden_size, block, 8);
            if (!count) return;
            [e setComputePipelineState:p_ctx_kv_rope];
            [e setBuffer:ctx_kv offset:0 atIndex:0]; [e setBuffer:lw.k_norm offset:0 atIndex:1];
            [e setBuffer:lc.k_cache offset:0 atIndex:2]; [e setBuffer:lc.v_cache offset:0 atIndex:3];
            mtl::set_const(e, start, 4); mtl::set_const(e, WINDOW, 5);
            mtl::set_const(e, EPS, 6);
            [e dispatchThreadgroups:MTLSizeMake(arch::df_kv_heads, count, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        });
        stage(times.misc, [&](Encoder e) {
            convolution(e, p_gdc_prep, norm_buf, lw.attn_conv_base, prep_buf);
        });
        stage(times.qkv, [&](Encoder e) {
            encode_bf16_gemm(e, lw.qkv_proj, prep_buf, 0, qkv_buf, 2560, arch::hidden_size, block, 4);
        });
        stage(times.attention, [&](Encoder e) { attention(e, lw, lc, start + count, causal); });
        stage(times.output, [&](Encoder e) {
            encode_bf16_gemm(e, lw.o_proj, attn_buf, 0, o_buf, arch::hidden_size, arch::hidden_size, block, 4);
        });
        stage(times.misc, [&](Encoder e) {
            convolution(e, p_gdc_fin, o_buf, lw.attn_conv_base, x_buf);
            bar(e);
            rms(e, x_buf, lw.post_attn_ln, norm_buf, block);
        });
        stage(times.conv, [&](Encoder e) {
            encode_bf16_gemm(e, lw.mlp_conv_proj, norm_buf, 0, dyn_buf, 512, arch::hidden_size, block, 8);
        });
        stage(times.misc, [&](Encoder e) {
            convolution(e, p_gdc_prep, norm_buf, lw.mlp_conv_base, prep_buf);
        });
        stage(times.gate_up, [&](Encoder e) {
            [e setComputePipelineState:p_mlp_gu_m8];
            [e setBuffer:lw.mlp_gu offset:0 atIndex:0]; [e setBuffer:prep_buf offset:0 atIndex:1];
            [e setBuffer:mlp_mid offset:0 atIndex:2]; mtl::set_const(e, block, 3);
            [e dispatchThreadgroups:MTLSizeMake(768, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        });
        stage(times.down, [&](Encoder e) {
            encode_bf16_gemm(e, lw.mlp_down, mlp_mid, 0, o_buf, arch::hidden_size, arch::df_mlp_inter, block, 4);
        });
        stage(times.misc, [&](Encoder e) {
            convolution(e, p_gdc_fin, o_buf, lw.mlp_conv_base, x_buf);
        });
    }

    // One list of dispatches for both paths. Normal inference submits one
    // concurrent buffer. Only the profiler waits between individual stages.
    template<bool profile>
    double encode_step(int anchor, uint32_t start, uint32_t count, size_t byte_offset, bool causal) {
        DraftTimings times;
        id<MTLCommandBuffer> cb = nil;
        Encoder enc = nil;
        auto stage = [&](double& elapsed, auto&& encode) {
            if constexpr (profile) {
                auto buffer = [queue commandBufferWithUnretainedReferences];
                auto encoder = [buffer computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode(encoder);
                elapsed += submit(buffer, encoder);
            } else {
                if (enc) {
                    bar(enc);
                } else {
                    cb = [queue commandBufferWithUnretainedReferences];
                    enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                }
                encode(enc);
            }
        };

        stage(times.fc, [&](Encoder e) {
            [e setComputePipelineState:p_embed];
            [e setBuffer:embed_w offset:0 atIndex:0]; [e setBuffer:embed_s offset:0 atIndex:1];
            [e setBuffer:embed_b offset:0 atIndex:2]; [e setBuffer:tok_ids offset:0 atIndex:3];
            [e setBuffer:x_buf offset:0 atIndex:4]; mtl::set_const(e, block, 5);
            [e dispatchThreads:MTLSizeMake(arch::hidden_size, block, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (count) encode_bf16_gemm(e, fc_w, target_cap_buf, byte_offset, ctx_raw, arch::hidden_size, arch::df_tap_dim, count, 4);
        });
        if (count) stage(times.misc, [&](Encoder e) {
            rms(e, ctx_raw, hidden_norm_w, ctx_norm, count);
        });

        for (uint32_t i = 0; i < arch::df_num_layers; ++i)
            encode_layer(i, start, count, causal, times, stage);

        // Only proposal rows need scores. Row zero is the known anchor.
        stage(times.misc, [&](Encoder e) {
            rms(e, x_buf, norm_w, norm_buf, proposals, arch::hidden_size * sizeof(float));
        });
        stage(times.head, [&](Encoder e) {
            encode_draft_head(e, proposals);
            encode_bf16_gemm(e, sel_hproj_w, norm_buf, 0, h_proj_buf, arch::df_selector_rank, arch::hidden_size, proposals);
        });
        stage(times.selector, [&](Encoder e) { select_candidates(e, anchor); });
        if constexpr (profile) return times.report(count);
        return submit(cb, enc);
    }
};

DFlash2Engine::DFlash2Engine() : impl_(std::make_unique<Impl>()) {}
DFlash2Engine::~DFlash2Engine() = default;

void DFlash2Engine::load(const std::string& draft_dir, const std::string& shader_path, Qwen4Engine& target) {
    @autoreleasepool {
        const auto t0 = std::chrono::steady_clock::now();
        const auto shared = target.shared_metal_handles();
        impl_->dev            = (__bridge id<MTLDevice>)shared.device;
        impl_->queue          = (__bridge id<MTLCommandQueue>)shared.queue;
        impl_->embed_w        = (__bridge id<MTLBuffer>)shared.embed_w;
        impl_->embed_s        = (__bridge id<MTLBuffer>)shared.embed_s;
        impl_->embed_b        = (__bridge id<MTLBuffer>)shared.embed_b;
        impl_->lm_w           = (__bridge id<MTLBuffer>)shared.lm_head_w;
        impl_->lm_s           = (__bridge id<MTLBuffer>)shared.lm_head_s;
        impl_->lm_b           = (__bridge id<MTLBuffer>)shared.lm_head_b;
        impl_->target_cap_buf = (__bridge id<MTLBuffer>)shared.dflash_cap;

        impl_->load_pipelines(shader_path);
        impl_->load_weights(draft_dir);
        impl_->alloc_scratch();

        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[qwen4-turbo] Loaded DFlash2-5L-BF16 draft model into Metal in %.2fs\n", sec);
    }
}

void DFlash2Engine::reset_cache() {
    if (impl_->active_bank < 0 || impl_->active_bank >= Impl::bank_count)
        throw std::logic_error("Invalid DFlash2 active bank");
    impl_->banks[impl_->active_bank].window.reset();
}

double DFlash2Engine::draft_step(int anchor_token, int num_new_ctx, std::vector<int>& out_draft7,
                                bool is_causal, int cap_row_offset) {
    @autoreleasepool {
        int* tokens = static_cast<int*>(impl_->tok_ids.contents);
        tokens[0] = anchor_token;
        std::fill_n(tokens + 1, Impl::proposals, tok::draft_mask);

        auto& window = impl_->banks[impl_->active_bank].window;
        const int skip = std::max(0, num_new_ctx - DraftWindow::history);
        const int start = window.position() + skip;
        const int count = num_new_ctx - skip;
        const size_t offset = size_t(cap_row_offset + skip) * arch::df_tap_dim * sizeof(float);
        static const bool profile = std::getenv("Q4_DF_PROF") != nullptr;
        const double elapsed = profile && ++impl_->draft_calls == 5
            ? impl_->encode_step<true>(anchor_token, start, count, offset, is_causal)
            : impl_->encode_step<false>(anchor_token, start, count, offset, is_causal);
        window.commit(start, count);
        arch::DraftOutput out{};
        std::memcpy(&out, impl_->out_draft.contents, sizeof(out));
        out_draft7.assign(out.tokens, out.tokens + Impl::proposals);
        return elapsed;
    }
}

// At a frame boundary or after tool lookup, the draft may lag the target.
// Append only the missing rows if the same branch still covers the window.
void DFlash2Engine::prepare_draft(Qwen4Engine& target, const std::vector<int>& prompt,
                                 bool reuse, DraftContext& draft) {
    if (!draft.vocab_ready) {
        impl_->shortlist.reset_for_prompt(prompt);
        draft.vocab_ready = true;
    }
    impl_->active_bank = reuse ? target.active_slot() : Impl::scratch_bank;
    if (impl_->active_bank < 0 || impl_->active_bank >= Impl::bank_count)
        throw std::logic_error("Invalid DFlash2 active bank");
    auto& window = impl_->banks[impl_->active_bank].window;
    if (!reuse) {
        draft.rows = target.dflash_cap_len();
        window.reset(0, std::max(0, int(prompt.size()) - draft.rows));
        return;
    }
    const int pos = target.current_pos();
    const int synced = window.resume_from(target.branch_uid(), target.dflash_valid_pos(), pos);
    if (impl_->active_bank < slot::count && synced >= 0 &&
        target.load_dflash_tail(pos - synced, draft.offset) == pos - synced) {
        draft.rows = pos - synced;
        window.rewind(synced);
        return;
    }
    draft.rows = target.load_dflash_tail(DraftWindow::history, draft.offset);
    window.reset(target.branch_uid(), pos - draft.rows);
}

double DFlash2Engine::propose(Qwen4Engine& target, DraftContext& draft, int bonus,
                             bool reuse, bool causal) {
    if (impl_->active_bank < 0 || impl_->active_bank >= Impl::bank_count)
        throw std::logic_error("Invalid DFlash2 active bank");
    impl_->shortlist.observe_bonus(bonus);
    const double ms = draft_step(bonus, draft.rows, draft.tokens, causal, draft.offset);
    draft.offset = 0;
    if (reuse) target.set_dflash_valid_pos(impl_->banks[impl_->active_bank].window.position());
    arch::DraftOutput out{};
    std::memcpy(&out, impl_->out_draft.contents, sizeof(out));
    std::copy_n(out.costs, draft.costs.size(), draft.costs.begin());
    return ms;
}

} // namespace q4t
