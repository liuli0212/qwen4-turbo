#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "dflash2.hpp"
#include "draft_window.hpp"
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
        DraftWindow window;
    };
    DFLayerWeights layers[5];
    static constexpr int scratch_bank = slot::count;
    static constexpr int bank_count = slot::count + 1;
    CacheBank banks[bank_count];
    int active_bank = scratch_bank; // also used for uncached requests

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
    static constexpr uint32_t WINDOW = DraftWindow::capacity;
    static constexpr uint32_t block = block_size, proposals = block - 1;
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

    void rms(Encoder enc, id<MTLBuffer> input, id<MTLBuffer> weight, id<MTLBuffer> output,
             uint32_t count, size_t offset = 0) {
        [enc setComputePipelineState:p_rms];
        [enc setBuffer:input offset:offset atIndex:0]; [enc setBuffer:weight offset:0 atIndex:1];
        [enc setBuffer:output offset:0 atIndex:2]; [enc setBytes:&EPS length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void convolution(Encoder enc, id<MTLComputePipelineState> kernel, id<MTLBuffer> input,
                     id<MTLBuffer> base, id<MTLBuffer> output) {
        [enc setComputePipelineState:kernel];
        [enc setBuffer:input offset:0 atIndex:0]; [enc setBuffer:dyn_buf offset:0 atIndex:1];
        [enc setBuffer:base offset:0 atIndex:2]; [enc setBuffer:output offset:0 atIndex:3];
        [enc setBytes:&block length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(2048, block, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void attention(Encoder enc, const DFLayerWeights& lw, const DFLayerCache& lc,
                   uint32_t position, uint32_t causal_flag) {
        [enc setComputePipelineState:p_prop_qkv_rope];
        [enc setBuffer:qkv_buf offset:0 atIndex:0]; [enc setBuffer:lw.q_norm offset:0 atIndex:1];
        [enc setBuffer:lw.k_norm offset:0 atIndex:2]; [enc setBuffer:Q_buf offset:0 atIndex:3];
        [enc setBuffer:PK_buf offset:0 atIndex:4]; [enc setBuffer:PV_buf offset:0 atIndex:5];
        [enc setBytes:&position length:4 atIndex:6]; [enc setBytes:&block length:4 atIndex:7]; [enc setBytes:&EPS length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(18, block, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        bar(enc);

        // Flash decoding over shared KV, followed by the split reduction.
        [enc setComputePipelineState:p_gqa_p1];
        [enc setBuffer:Q_buf offset:0 atIndex:0]; [enc setBuffer:lc.k_cache offset:0 atIndex:1];
        [enc setBuffer:lc.v_cache offset:0 atIndex:2]; [enc setBuffer:PK_buf offset:0 atIndex:3];
        [enc setBuffer:PV_buf offset:0 atIndex:4]; [enc setBuffer:gqa_flash_buf offset:0 atIndex:5];
        [enc setBytes:&position length:4 atIndex:6]; [enc setBytes:&block length:4 atIndex:7];
        [enc setBytes:&WINDOW length:4 atIndex:8]; [enc setBytes:&causal_flag length:4 atIndex:9];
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
        [enc setBytes:&anchor_token length:4 atIndex:6]; [enc setBytes:&proposals length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    static double submit(id<MTLCommandBuffer> cb, Encoder enc) {
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) throw std::runtime_error("Metal draft failed");
        return (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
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
            [e setBuffer:x_buf offset:0 atIndex:4]; [e setBytes:&block length:4 atIndex:5];
            [e dispatchThreads:MTLSizeMake(2048, block, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (count) encode_bf16_gemm(e, fc_w, target_cap_buf, byte_offset, ctx_raw, 2048, 10240, count, 4);
        });
        if (count) stage(times.misc, [&](Encoder e) {
            rms(e, ctx_raw, hidden_norm_w, ctx_norm, count);
        });

        for (int i = 0; i < 5; ++i) {
            const auto& lw = layers[i];
            const auto& lc = banks[active_bank].caches[i];
            // Independent context and proposal projections run concurrently.
            stage(times.kv, [&](Encoder e) {
                rms(e, x_buf, lw.input_ln, norm_buf, block);
                if (count) encode_bf16_gemm(e, lw.kv_proj, ctx_norm, 0, ctx_kv, 512, 2048, count, 8);
            });
            stage(times.conv, [&](Encoder e) {
                encode_bf16_gemm(e, lw.attn_conv_proj, norm_buf, 0, dyn_buf, 512, 2048, block, 8);
                if (!count) return;
                [e setComputePipelineState:p_ctx_kv_rope];
                [e setBuffer:ctx_kv offset:0 atIndex:0]; [e setBuffer:lw.k_norm offset:0 atIndex:1];
                [e setBuffer:lc.k_cache offset:0 atIndex:2]; [e setBuffer:lc.v_cache offset:0 atIndex:3];
                [e setBytes:&start length:4 atIndex:4]; [e setBytes:&WINDOW length:4 atIndex:5];
                [e setBytes:&EPS length:4 atIndex:6];
                [e dispatchThreadgroups:MTLSizeMake(2, count, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            });
            stage(times.misc, [&](Encoder e) {
                convolution(e, p_gdc_prep, norm_buf, lw.attn_conv_base, prep_buf);
            });
            stage(times.qkv, [&](Encoder e) {
                encode_bf16_gemm(e, lw.qkv_proj, prep_buf, 0, qkv_buf, 2560, 2048, block, 4);
            });
            stage(times.attention, [&](Encoder e) { attention(e, lw, lc, start + count, causal); });
            stage(times.output, [&](Encoder e) {
                encode_bf16_gemm(e, lw.o_proj, attn_buf, 0, o_buf, 2048, 2048, block, 4);
            });
            stage(times.misc, [&](Encoder e) {
                convolution(e, p_gdc_fin, o_buf, lw.attn_conv_base, x_buf);
                bar(e);
                rms(e, x_buf, lw.post_attn_ln, norm_buf, block);
            });
            stage(times.conv, [&](Encoder e) {
                encode_bf16_gemm(e, lw.mlp_conv_proj, norm_buf, 0, dyn_buf, 512, 2048, block, 8);
            });
            stage(times.misc, [&](Encoder e) {
                convolution(e, p_gdc_prep, norm_buf, lw.mlp_conv_base, prep_buf);
            });
            stage(times.gate_up, [&](Encoder e) {
                [e setComputePipelineState:p_mlp_gu_m8];
                [e setBuffer:lw.mlp_gu offset:0 atIndex:0]; [e setBuffer:prep_buf offset:0 atIndex:1];
                [e setBuffer:mlp_mid offset:0 atIndex:2]; [e setBytes:&block length:4 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(768, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            });
            stage(times.down, [&](Encoder e) {
                encode_bf16_gemm(e, lw.mlp_down, mlp_mid, 0, o_buf, 2048, 6144, block, 4);
            });
            stage(times.misc, [&](Encoder e) {
                convolution(e, p_gdc_fin, o_buf, lw.mlp_conv_base, x_buf);
            });
        }

        // Only proposal rows need scores. Row zero is the known anchor.
        stage(times.misc, [&](Encoder e) {
            rms(e, x_buf, norm_w, norm_buf, proposals, 2048 * sizeof(float));
        });
        stage(times.head, [&](Encoder e) {
            encode_draft_head(e, proposals);
            encode_bf16_gemm(e, sel_hproj_w, norm_buf, 0, h_proj_buf, 256, 2048, proposals);
        });
        stage(times.selector, [&](Encoder e) { select_candidates(e, anchor); });
        if constexpr (profile) return times.report(count);
        return submit(cb, enc);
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

            for (auto& bank : impl_->banks) {
                bank.caches[i].k_cache = impl_->alloc_buf(2 * Impl::WINDOW * 128 * sizeof(uint16_t));
                bank.caches[i].v_cache = impl_->alloc_buf(2 * Impl::WINDOW * 128 * sizeof(uint16_t));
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

        for (auto& bank : impl_->banks) bank.window.reset();
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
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
        std::fill_n(tokens + 1, Impl::proposals, Impl::MASK_TOKEN_ID);

        auto& window = impl_->banks[impl_->active_bank].window;
        const int skip = std::max(0, num_new_ctx - DraftWindow::history);
        const int start = window.position() + skip;
        const int count = num_new_ctx - skip;
        const size_t offset = size_t(cap_row_offset + skip) * 10240 * sizeof(float);
        static const bool profile = std::getenv("Q4_DF_PROF") != nullptr;
        static int calls = 0;
        const double elapsed = profile && ++calls == 5
            ? impl_->encode_step<true>(anchor_token, start, count, offset, is_causal)
            : impl_->encode_step<false>(anchor_token, start, count, offset, is_causal);
        window.commit(start, count);
        const int* output = static_cast<const int*>(impl_->out_draft.contents);
        out_draft7.assign(output, output + Impl::proposals);
        return elapsed;
    }
}

// At a frame boundary or after tool lookup, the draft may lag the target.
// Append only the missing rows if the same branch still covers the window.
void DFlash2Engine::prepare_draft(Qwen4Engine& target, const std::vector<int>& prompt,
                                 bool reuse, DraftContext& draft) {
    if (!draft.vocab_ready) {
        impl_->init_rows(prompt);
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
    impl_->observe_bonus(bonus);
    const double ms = draft_step(bonus, draft.rows, draft.tokens, causal, draft.offset);
    draft.offset = 0;
    if (reuse) target.set_dflash_valid_pos(impl_->banks[impl_->active_bank].window.position());
    const auto* output = static_cast<const int*>(impl_->out_draft.contents);
    std::memcpy(draft.costs.data(), output + block_size, draft.costs.size() * sizeof(float));
    return ms;
}

} // namespace q4t
