#include "engine_impl.hpp"

namespace q4t {

ProfileBreakdown Qwen4Engine::profile_decode_step(int token) {
    return profile_batch({token}, true);
}

ProfileBreakdown Qwen4Engine::profile_batch(const std::vector<int>& tokens, bool run_all_lm_head) {
    @autoreleasepool {
        impl_->wait_pending_rollback();
        validate_tokens(tokens);
        if (tokens.size() > size_t(run_all_lm_head ? 8 : cfg_.max_batch_tokens))
            throw std::invalid_argument("Invalid profile batch size");
        ProfileBreakdown pb{};
        const uint32_t T = uint32_t(tokens.size());
        const uint32_t past_len = uint32_t(impl_->cur_pos);
        impl_->ensure_kv_pages(impl_->cur_pos + int(T));
        const float eps = cfg_.rms_norm_eps;
        std::memcpy(impl_->scratch.tok_ids.contents, tokens.data(), T * sizeof(int));
        impl_->compute_ple_embeddings(tokens);

        auto timed = [&](auto&& fn) -> double {
            id<MTLCommandBuffer> cb = [impl_->queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            fn(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            return (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        };

        impl_->use_bar = true;
        pb.embed_ms += timed([&](id<MTLComputeCommandEncoder> enc) {
            impl_->encode_embedding(enc, T);
        });

        for (int i = 0; i < cfg_.num_layers; ++i) {
            const auto& lw = impl_->weights.layers[i];
            if (lw.has_ple) pb.ple_ms += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_ple(enc, T, eps); });
            pb.hc_norm_ms     += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_hc_rms_g2048(enc, impl_->scratch.H, lw.attn_hc.hc_norm, impl_->scratch.normed, T, eps); });
            pb.hc_down_inj_ms += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_hc_down_split8(enc, lw.attn_hc.down_inj, impl_->scratch.normed, T); });
            pb.hc_up_mix_ms   += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_hc_up_mix(enc, lw.attn_hc.up, T, 1, 1); });

            if (lw.is_linear) {
                auto& lc = impl_->linear[lw.cache_index];
                pb.linear_proj_ms       += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_q8_g64(enc, lw.lin_qkvzab, impl_->scratch.mixed, impl_->scratch.qkvzab, T, T >= 17u); });
                id<MTLBuffer> y_buf = nil;
                pb.linear_conv_recur_ms += timed([&](id<MTLComputeCommandEncoder> enc) { y_buf = impl_->encode_deltanet_core(enc, lw, lc, T, eps); });
                pb.linear_out_ms        += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_out_hc_256(enc, lw.lin_out_proj, y_buf, T); });
            } else {
                auto& lc = impl_->current().kv[lw.cache_index];
                pb.full_proj_ms += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_q8_g64(enc, lw.attn_qkvi, impl_->scratch.mixed, impl_->scratch.qkvzab, T, T >= 17u); });
                pb.full_attn_ms += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_qsa_core(enc, lw, lc, T, past_len, eps); });
                pb.full_out_ms  += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_out_hc_256(enc, lw.attn_o_proj, impl_->scratch.attn_y, T); });
            }

            pb.hc_norm_ms     += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_hc_rms_g2048(enc, impl_->scratch.H, lw.mlp_hc.hc_norm, impl_->scratch.normed, T, eps); });
            pb.hc_down_inj_ms += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_hc_down_split8(enc, lw.mlp_hc.down_inj, impl_->scratch.normed, T); });
            pb.hc_up_mix_ms   += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_hc_up_mix(enc, lw.mlp_hc.up, T, 1, 1); });

            pb.moe_router_ms  += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_moe_router_stage(enc, lw, T); });
            pb.moe_gate_up_ms += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_moe_gate_up_stage(enc, lw, T); });
            pb.moe_down_sh_ms += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_moe_down_stage(enc, lw, T); });
        }

        pb.final_hc_ms += timed([&](id<MTLComputeCommandEncoder> enc) {
            impl_->encode_hc(enc, impl_->weights.final_hc, T, eps, false);
        });
        pb.lm_head_ms += timed([&](id<MTLComputeCommandEncoder> enc) {
            if (run_all_lm_head) impl_->encode_lm_head_argmax(enc, 0u, T);
            else                 impl_->encode_lm_head_argmax(enc, T - 1u, 1u);
        });

        impl_->cur_pos += int(T);
        pb.total_ms = pb.embed_ms + pb.ple_ms + pb.hc_norm_ms + pb.hc_down_inj_ms + pb.hc_up_mix_ms +
                      pb.linear_proj_ms + pb.linear_conv_recur_ms + pb.linear_out_ms +
                      pb.full_proj_ms + pb.full_attn_ms + pb.full_out_ms +
                      pb.moe_router_ms + pb.moe_gate_up_ms + pb.moe_down_sh_ms +
                      pb.final_hc_ms + pb.lm_head_ms;
        return pb;
    }
}

} // namespace q4t
