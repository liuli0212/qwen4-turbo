#include "engine_impl.hpp"

#include <exception>
#include <fstream>
#include <iterator>
#include <thread>

namespace q4t {

QLinearBuf Qwen4Engine::Impl::load_interleaved_moe_gu(const std::string& gate_base, const std::string& up_base) {
    const auto &gw = st.get(gate_base + ".weight"), &gs = st.get(gate_base + ".scales"), &gb = st.get(gate_base + ".biases");
    const auto &uw = st.get(up_base + ".weight"),   &us = st.get(up_base + ".scales"),   &ub = st.get(up_base + ".biases");
    QLinearBuf q;
    q.N = arch::moe_inter;
    q.K = arch::hidden_size;
    q.w = alloc_buf(gw.nbytes + uw.nbytes);
    q.s = alloc_buf(gs.nbytes + us.nbytes);
    q.b = alloc_buf(gb.nbytes + ub.nbytes);
    uint8_t *pw = static_cast<uint8_t*>(q.w.contents);
    uint8_t *ps = static_cast<uint8_t*>(q.s.contents);
    uint8_t *pb = static_cast<uint8_t*>(q.b.contents);
    constexpr size_t row_w = 384 * 4; // 1536 bytes (Q6 packed 2048 weights)
    constexpr size_t row_sb = 32 * 2; // 64 bytes (32 BF16 scales/biases)
    constexpr size_t total_rows = size_t(arch::num_experts) * arch::moe_inter;
    for (size_t r = 0; r < total_rows; ++r) {
        std::memcpy(pw + (r * 2 + 0) * row_w,  gw.data + r * row_w,  row_w);
        std::memcpy(pw + (r * 2 + 1) * row_w,  uw.data + r * row_w,  row_w);
        std::memcpy(ps + (r * 2 + 0) * row_sb, gs.data + r * row_sb, row_sb);
        std::memcpy(ps + (r * 2 + 1) * row_sb, us.data + r * row_sb, row_sb);
        std::memcpy(pb + (r * 2 + 0) * row_sb, gb.data + r * row_sb, row_sb);
        std::memcpy(pb + (r * 2 + 1) * row_sb, ub.data + r * row_sb, row_sb);
    }
    return q;
}

QLinearBuf Qwen4Engine::Impl::load_qlinear(const std::string& base, uint32_t N, uint32_t K) {
    QLinearBuf q;
    q.N = N;
    q.K = K;
    q.w = copy_tensor(base + ".weight");
    q.s = copy_tensor(base + ".scales");
    q.b = copy_tensor(base + ".biases");
    return q;
}

QLinearBuf Qwen4Engine::Impl::load_repacked_hc_up(const std::string& base) {
    const auto& tw = st.get(base + ".weight");
    const auto& ts = st.get(base + ".scales");
    const auto& tb = st.get(base + ".biases");
    QLinearBuf q;
    q.N = arch::hc_hidden;
    q.K = arch::hc_lowrank;
    q.w = alloc_buf(tw.nbytes);
    q.s = alloc_buf(ts.nbytes);
    q.b = alloc_buf(tb.nbytes);
    uint8_t *pw = static_cast<uint8_t*>(q.w.contents);
    uint8_t *ps = static_cast<uint8_t*>(q.s.contents);
    uint8_t *pb = static_cast<uint8_t*>(q.b.contents);
    for (uint32_t d = 0; d < arch::hidden_size; ++d) {
        for (uint32_t s = 0; s < arch::hc_streams; ++s) {
            const uint32_t src = s * arch::hidden_size + d;
            const uint32_t dst = d * arch::hc_streams + s;
            std::memcpy(pw + dst * 256u, tw.data + src * 256u, 256u);
            std::memcpy(ps + dst * 8u,   ts.data + src * 8u,   8u);
            std::memcpy(pb + dst * 8u,   tb.data + src * 8u,   8u);
        }
    }
    return q;
}

QLinearBuf Qwen4Engine::Impl::load_fused_qlinear(const std::vector<std::string>& bases, uint32_t total_N, uint32_t K) {
    size_t wt = 0, stot = 0, bt = 0;
    for (const auto& base : bases) {
        wt   += st.get(base + ".weight").nbytes;
        stot += st.get(base + ".scales").nbytes;
        bt   += st.get(base + ".biases").nbytes;
    }
    QLinearBuf q;
    q.N = total_N;
    q.K = K;
    q.w = alloc_buf(wt);
    q.s = alloc_buf(stot);
    q.b = alloc_buf(bt);
    uint8_t *pw = static_cast<uint8_t*>(q.w.contents);
    uint8_t *ps = static_cast<uint8_t*>(q.s.contents);
    uint8_t *pb = static_cast<uint8_t*>(q.b.contents);
    for (const auto& base : bases) {
        const auto &tw = st.get(base + ".weight"), &ts = st.get(base + ".scales"), &tb = st.get(base + ".biases");
        std::memcpy(pw, tw.data, tw.nbytes); pw += tw.nbytes;
        std::memcpy(ps, ts.data, ts.nbytes); ps += ts.nbytes;
        std::memcpy(pb, tb.data, tb.nbytes); pb += tb.nbytes;
    }
    return q;
}

void Qwen4Engine::Impl::load_pipelines(const std::string& shader_path) {
    lib = mtl::compile_metal_library(dev, shader_path, "Target shader");

    pipe.embed                  = make_pipe("embed_q8_g64_tile4");
    pipe.rms_g2048              = make_pipe("rms_norm_qwen4_g2048");
    pipe.rms_g2048_f16          = make_pipe("rms_norm_qwen4_g2048_f16");
    pipe.q8_g64_gemv            = make_pipe("q8_g64_gemv");
    pipe.q8_g64_m8              = make_pipe("q8_g64_gemm_m8_n16");
    pipe.q8_g64_m32n32          = make_pipe("q8_g64_gemm_m32_n32");
    pipe.q8_g64_m32n32_f16      = make_pipe("q8_g64_gemm_m32_n32_f16");

    pipe.hc_down_split8         = make_pipe("hc_down_inj_split8_na");
    pipe.hc_up_mix              = make_pipe("hc_up_mix_s8");
    pipe.out_hc_256             = make_pipe("q8_g64_out_hc_inject_b3");
    pipe.out_hc_m8_s4           = make_pipe("q8_g64_out_hc_inject_m8_s4");
    pipe.out_hc_m32_f16         = make_pipe("q8_g64_out_hc_inject_m32_f16");
    pipe.hcd_m8_n8_s16          = make_pipe("hc_down_inj_m8_n8_s16");
    pipe.hcd_red_m8_s16         = make_pipe("hc_down_reduce_m8_s16");
    pipe.hcu_m8_flat            = make_pipe("hc_up_mix_m8_flat");
    pipe.hcd_m32_n32_f16_fused  = make_pipe("hc_down_inj_m32_n32_f16_fused");
    pipe.hcu_m32_n32_f16_presilu = make_pipe("hc_up_mix_m32_n32_f16_presilu");
    pipe.reduce_rows            = make_pipe("q4_reduce_rows");
    pipe.hc_inj_flat            = make_pipe("hc_inject_flat_to_H");

    pipe.ple_gate               = make_pipe("ple_gate_apply");
    pipe.ple_conv_add           = make_pipe("ple_dilated_conv_add_H");
    pipe.deltanet_conv          = make_pipe("deltanet_conv_norm_gbeta_fused");
    pipe.deltanet_recur         = make_pipe("deltanet_recurrence");
    pipe.deltanet_norm          = make_pipe("deltanet_rms_norm_gated_sigmoid");
    pipe.deltanet_conv_f16      = make_pipe("deltanet_conv_norm_gbeta_f16_tiled");
    pipe.deltanet_wy_prep       = make_pipe("deltanet_wy_prep_c64");
    pipe.deltanet_wy_sweep      = make_pipe("deltanet_wy_sweep_c64");
    pipe.deltanet_wy_out        = make_pipe("deltanet_wy_output_c64");
    pipe.deltanet_norm_h2h      = make_pipe("deltanet_rms_norm_gated_sigmoid_h2h");
    pipe.deltanet_norm_f2h      = make_pipe("deltanet_rms_norm_gated_sigmoid_f16");

    pipe.qsa_prep               = make_pipe("qsa_prep_qkv_rope");
    pipe.qsa_blocks             = make_pipe("qsa_build_index_blocks");
    pipe.qsa_score              = make_pipe("qsa_indexer_score");
    pipe.qsa_score_mma          = make_pipe("qsa_indexer_score_mma");
    pipe.qsa_topk               = make_pipe("qsa_indexer_topk512");
    pipe.qsa_flash              = make_pipe("qsa_attn_gqa8_flash");
    pipe.qsa_merge              = make_pipe("qsa_attn_flash_merge");
    pipe.qsa_mma                = make_pipe("qsa_attn_gqa8_mma");

    pipe.moe_router_s4          = make_pipe("moe_router_split4_and_shgate");
    pipe.moe_router_m8_s4       = make_pipe("moe_router_m8_s4");
    pipe.moe_router_m64         = make_pipe("moe_router_m64_n64");
    pipe.moe_topk               = make_pipe("moe_softmax_topk8_fast");
    pipe.moe_topk_flat          = make_pipe("moe_softmax_topk8_flat");
    pipe.moe_tkg_sh_m8          = make_pipe("moe_topk8_group_sh_swiglu_m8");
    pipe.moe_group              = make_pipe("moe_group_experts");
    pipe.sh_gate_up_2r          = make_pipe("shared_gate_up_2r");
    pipe.sh_gu_m8_s4            = make_pipe("shared_gate_up_m8_s4");
    pipe.sh_gu_m64              = make_pipe("shared_gate_up_m64");
    pipe.sh_down_inj            = make_pipe("shared_down_hc_inject");
    pipe.sh_down_m8             = make_pipe("shared_down_hc_inject_m8");
    pipe.sh_down_flat_m64       = make_pipe("shared_down_flat_m64");
    pipe.moe_gu_inter           = make_pipe("moe_interleaved_gate_up_2r");
    pipe.moe_down_epar8         = make_pipe("moe_down_epar8_hc_inject");
    pipe.moe_gu_grp             = make_pipe("moe_gu_grouped_q6");
    pipe.moe_down_grp           = make_pipe("moe_down_grouped_q6");
    pipe.moe_gu_grp_m16         = make_pipe("moe_gu_grouped_q6_m16");
    pipe.moe_down_grp_m16       = make_pipe("moe_down_grouped_q6_m16");
    pipe.moe_gu_grp_m32         = make_pipe("moe_gu_grouped_q6_m32");
    pipe.moe_down_grp_m32       = make_pipe("moe_down_grouped_q6_m32");

    pipe.lm_stage1              = make_pipe("lm_head_q8_g64_argmax_stage1");
    pipe.lm_stage1_m8           = make_pipe("lm_head_q8_g64_m8_argmax_stage1");
    pipe.lm_stage2              = make_pipe("lm_head_argmax_stage2");
    pipe.copy_mixed_dflash      = make_pipe("copy_mixed_to_dflash_cap");
    pipe.copy_mixed_f16_dflash  = make_pipe("copy_mixed_f16_to_dflash_cap");
}

void Qwen4Engine::Impl::load_weights(const std::string& model_path, int num_layers) {
    st.load_dir(model_path, "language_model.");
    weights.embed_tokens      = load_qlinear("language_model.model.embed_tokens", arch::vocab_size, arch::hidden_size);
    weights.lm_head           = load_qlinear("language_model.lm_head", arch::vocab_size, arch::hidden_size);
    weights.final_hc.hc_norm  = copy_tensor("language_model.model.hyper_connection_mixer.hc_norm.weight");
    weights.final_hc.down_inj = load_qlinear("language_model.model.hyper_connection_mixer.input_mix_weight_down", arch::hc_lowrank, arch::hc_hidden);
    weights.final_hc.up       = load_repacked_hc_up("language_model.model.hyper_connection_mixer.input_mix_weight_up");

    {
        const std::string pfx = "language_model.model.layers.1.ple.";
        std::memcpy(weights.ple.multipliers, st.get(pfx + "ple_embedding.layer_multipliers").data, 3 * sizeof(int64_t));
        std::memcpy(weights.ple.head_sizes, st.get(pfx + "ple_embedding.ngram_heads_vocab_sizes").data, 16 * sizeof(int64_t));
        std::memcpy(weights.ple.head_offsets, st.get(pfx + "ple_embedding.ngram_heads_offsets").data, 16 * sizeof(int64_t));
        for (int sh = 0; sh < 128; ++sh) {
            const std::string sb = pfx + "ple_embedding.ngram_embedding.shards." + std::to_string(sh);
            weights.ple.shards[sh].w = st.get(sb + ".weight").data;
            weights.ple.shards[sh].s = st.get(sb + ".scales").data;
            weights.ple.shards[sh].b = st.get(sb + ".biases").data;
        }
        weights.ple.key_proj   = load_qlinear(pfx + "key_proj", arch::ple_conv_channels, arch::hidden_size);
        weights.ple.value_proj = load_qlinear(pfx + "value_proj", arch::hidden_size, arch::hidden_size);
        weights.ple.norm_key   = copy_tensor(pfx + "norm_key.weight");
        weights.ple.norm_query = copy_tensor(pfx + "norm_query.weight");
        weights.ple.norm_conv  = copy_tensor(pfx + "norm_conv.weight");
        weights.ple.conv1d_w   = copy_tensor(pfx + "conv1d.weight");
    }

    weights.layers.resize(num_layers);
    std::atomic<int> next_layer{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::exception_ptr load_err;
    std::vector<std::thread> workers;
    for (int th = 0; th < 10; ++th) {
        workers.emplace_back([&]() {
            @autoreleasepool {
                try {
                    while (!failed.load(std::memory_order_relaxed)) {
                        const int i = next_layer.fetch_add(1);
                        if (i >= num_layers) break;
                        const std::string pfx = "language_model.model.layers." + std::to_string(i) + ".";
                        auto& lw = weights.layers[i];
                        lw.is_linear = ((i + 1) % 4 != 0);
                        lw.has_ple   = (i == int(arch::ple_layer_idx));
                        lw.attn_hc.hc_norm = copy_tensor(pfx + "attn_hyper_connection.hc_norm.weight");
                        lw.attn_hc.down_inj = load_fused_qlinear({
                            pfx + "attn_hyper_connection.input_mix_weight_down",
                            pfx + "attn_hyper_connection.block_inject_weight"
                        }, arch::hc_lowrank + arch::hc_streams, arch::hc_hidden);
                        lw.attn_hc.up = load_repacked_hc_up(pfx + "attn_hyper_connection.input_mix_weight_up");
                        lw.mlp_hc.hc_norm = copy_tensor(pfx + "mlp_hyper_connection.hc_norm.weight");
                        lw.mlp_hc.down_inj = load_fused_qlinear({
                            pfx + "mlp_hyper_connection.input_mix_weight_down",
                            pfx + "mlp_hyper_connection.block_inject_weight"
                        }, arch::hc_lowrank + arch::hc_streams, arch::hc_hidden);
                        lw.mlp_hc.up = load_repacked_hc_up(pfx + "mlp_hyper_connection.input_mix_weight_up");
                        if (lw.is_linear) {
                            lw.lin_qkvzab = load_fused_qlinear({
                                pfx + "linear_attn.in_proj_qkv", pfx + "linear_attn.in_proj_z",
                                pfx + "linear_attn.in_proj_a", pfx + "linear_attn.in_proj_b"
                            }, arch::lin_qkvzab_dim, arch::hidden_size);
                            lw.lin_conv_w   = copy_tensor(pfx + "linear_attn.conv1d.weight");
                            lw.lin_A_log    = copy_tensor(pfx + "linear_attn.A_log");
                            lw.lin_dt_bias  = copy_tensor(pfx + "linear_attn.dt_bias");
                            lw.lin_norm_w   = copy_tensor(pfx + "linear_attn.norm.weight");
                            lw.lin_out_proj = load_qlinear(pfx + "linear_attn.out_proj", arch::hidden_size, arch::lin_out_dim);
                        } else {
                            lw.attn_qkvi = load_fused_qlinear({
                                pfx + "self_attn.q_proj", pfx + "self_attn.k_proj",
                                pfx + "self_attn.v_proj", pfx + "self_attn.indexer.index_qk_proj"
                            }, arch::qsa_qkv_proj_dim, arch::hidden_size);
                            lw.attn_q_norm = copy_tensor(pfx + "self_attn.q_norm.weight");
                            lw.attn_k_norm = copy_tensor(pfx + "self_attn.k_norm.weight");
                            lw.idx_q_norm  = copy_tensor(pfx + "self_attn.indexer.q_layernorm.weight");
                            lw.idx_k_norm  = copy_tensor(pfx + "self_attn.indexer.k_layernorm.weight");
                            lw.attn_o_proj = load_qlinear(pfx + "self_attn.o_proj", arch::hidden_size, arch::lin_out_dim);
                        }
                        lw.router_w  = copy_tensor(pfx + "mlp.gate.weight");
                        lw.sh_gate_w = load_qlinear(pfx + "mlp.shared_expert_gate", 1, arch::hidden_size);
                        lw.sh_gate   = load_qlinear(pfx + "mlp.shared_expert.gate_proj", arch::shared_inter, arch::hidden_size);
                        lw.sh_up     = load_qlinear(pfx + "mlp.shared_expert.up_proj", arch::shared_inter, arch::hidden_size);
                        lw.sh_down   = load_qlinear(pfx + "mlp.shared_expert.down_proj", arch::hidden_size, arch::shared_inter);
                        lw.moe_gu    = load_interleaved_moe_gu(pfx + "mlp.switch_mlp.gate_proj", pfx + "mlp.switch_mlp.up_proj");
                        lw.moe_down  = load_qlinear(pfx + "mlp.switch_mlp.down_proj", arch::hidden_size, arch::moe_inter);
                    }
                } catch (...) {
                    failed.store(true, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!load_err) load_err = std::current_exception();
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    if (load_err) std::rethrow_exception(load_err);
}

void Qwen4Engine::Impl::alloc_scratch(const Qwen4Config& cfg, int max_seq_len) {
    const uint32_t max_pages_total = uint32_t((max_seq_len + int(QSA_PAGE_TOKENS) - 1) / int(QSA_PAGE_TOKENS) + 1);
    reset_positions(max_seq_len);
    page_table = alloc_buf(size_t(max_pages_total) * sizeof(uint32_t));
    {
        uint32_t* pt = static_cast<uint32_t*>(page_table.contents);
        for (uint32_t p = 0; p < max_pages_total; ++p) pt[p] = p;
    }
    const uint32_t init_pages = std::min(max_pages_total, 32u);
    linear.clear();
    size_t qsa_layers = 0;
    for (auto& layer : weights.layers) {
        if (layer.is_linear) {
            layer.cache_index = linear.size();
            auto& lc = linear.emplace_back();
            lc.conv_state[0]    = alloc_buf(arch::lin_conv_hist * arch::lin_conv_channels * sizeof(float));
            lc.conv_state[1]    = alloc_buf(arch::lin_conv_hist * arch::lin_conv_channels * sizeof(float));
            lc.conv_ping        = 0;
            lc.ssm_state[0]     = alloc_buf(arch::lin_v_heads * arch::lin_head_dim * arch::lin_head_dim * sizeof(float));
            lc.ssm_state[1]     = alloc_buf(arch::lin_v_heads * arch::lin_head_dim * arch::lin_head_dim * sizeof(float));
            lc.ssm_ping         = 0;
            lc.verify_conv_hist = alloc_buf(8u * arch::lin_conv_hist * arch::lin_conv_channels * sizeof(float));
            lc.verify_conv_out  = alloc_buf(8u * arch::lin_conv_channels * sizeof(float));
            lc.verify_g         = alloc_buf(8u * arch::lin_v_heads * sizeof(float));
            lc.verify_beta      = alloc_buf(8u * arch::lin_v_heads * sizeof(float));
        } else {
            layer.cache_index = qsa_layers++;
        }
    }
    current().kv.resize(qsa_layers);
    for (auto& lc : current().kv) init_qsa_layer_pages(lc, init_pages);
    ple_conv_state = alloc_buf(arch::ple_conv_hist_rows * arch::ple_conv_channels * sizeof(float));
    ple_conv_hist  = alloc_buf(8u * arch::ple_conv_hist_rows * arch::ple_conv_channels * sizeof(float));

    const size_t Tmax = max_rows = size_t(cfg.max_batch_tokens);
    scratch.tok_ids      = alloc_buf(Tmax * sizeof(int));
    scratch.H            = alloc_buf(Tmax * arch::hc_hidden * sizeof(float));
    scratch.normed       = alloc_buf(Tmax * arch::hc_hidden * sizeof(float));
    scratch.hc_down_part = alloc_buf(Tmax * 8u * 260u * sizeof(float));
    scratch.hc_down_flat = alloc_buf(16u * arch::hc_lowrank * sizeof(uint16_t));
    scratch.sh_gu_part   = alloc_buf(16u * 4u * 1024u * sizeof(float));
    scratch.inj_gate     = alloc_buf(Tmax * arch::hc_streams * sizeof(float));
    scratch.mixed        = alloc_buf(Tmax * arch::hidden_size * sizeof(float));
    scratch.qkvzab       = alloc_buf(Tmax * arch::lin_qkvzab_dim * sizeof(float));
    scratch.conv_out     = alloc_buf(Tmax * arch::lin_conv_channels * sizeof(float));
    scratch.g            = alloc_buf(Tmax * arch::lin_v_heads * sizeof(float));
    scratch.beta         = alloc_buf(Tmax * arch::lin_v_heads * sizeof(float));
    scratch.attn_y       = alloc_buf(Tmax * arch::lin_out_dim * sizeof(float));
    scratch.qsa_Q        = alloc_buf(Tmax * arch::qsa_q_heads * arch::qsa_head_dim * sizeof(float));
    scratch.qsa_IQ       = alloc_buf(Tmax * arch::qsa_idx_heads * arch::qsa_idx_head_dim * sizeof(float));
    qsa_scores_cap_blocks = std::min(uint32_t(max_seq_len / 4 + 2), 32768u + 2u);
    scratch.qsa_scores   = alloc_buf(Tmax * size_t(qsa_scores_cap_blocks) * sizeof(uint16_t));
    scratch.qsa_sel      = alloc_buf(Tmax * 512u * sizeof(int));
    scratch.qsa_flash    = alloc_buf(16u * 16u * 32u * 258u * sizeof(float));
    scratch.ple_emb      = alloc_buf(Tmax * arch::hidden_size * sizeof(float));
    scratch.ple_val      = alloc_buf(Tmax * arch::hidden_size * sizeof(float));
    scratch.ple_q        = alloc_buf(Tmax * arch::hc_hidden * sizeof(float));
    scratch.ple_gated    = alloc_buf(Tmax * arch::hc_hidden * sizeof(float));
    scratch.router       = alloc_buf(Tmax * 4u * arch::num_experts * sizeof(float));
    scratch.topk_idx     = alloc_buf(Tmax * arch::top_k * sizeof(int));
    scratch.topk_w       = alloc_buf(Tmax * arch::top_k * sizeof(float));
    scratch.sh_scale     = alloc_buf(Tmax * sizeof(float));
    scratch.partial      = alloc_buf(Tmax * 8u * 1024u * sizeof(float));
    scratch.moe_mid      = alloc_buf(Tmax * arch::top_k * arch::moe_inter * sizeof(float));
    scratch.sh_mid       = alloc_buf(Tmax * arch::shared_inter * sizeof(float));
    scratch.lm_part_val  = alloc_buf(Tmax * 3880u * sizeof(float));
    scratch.lm_part_idx  = alloc_buf(Tmax * 3880u * sizeof(int));
    scratch.out_tok      = alloc_buf(Tmax * sizeof(int));
    scratch.out_val      = alloc_buf(Tmax * sizeof(float));
    scratch.active_exps  = alloc_buf(std::max<size_t>(512u, 256u + Tmax / 2u) * sizeof(uint32_t));
    scratch.num_active   = alloc_buf(16u);
    scratch.exp_offset   = alloc_buf(arch::num_experts * sizeof(uint32_t));
    scratch.exp_count    = alloc_buf(arch::num_experts * sizeof(uint32_t));
    scratch.sorted_ts    = alloc_buf(Tmax * arch::top_k * sizeof(uint32_t));
    scratch.dflash_cap   = alloc_buf(Tmax * arch::df_tap_dim * sizeof(float));
}

void Qwen4Engine::load(const std::string& model_dir, const std::string& shader_path,
                       int max_seq_len, const std::string& vision_shader_path) {
    @autoreleasepool {
        cfg_.max_seq_len = impl_->policy.capacity = max_seq_len;
        if (const char* value = std::getenv("Q4_SECONDARY_LIMIT"))
            impl_->policy.secondary_limit = std::clamp(std::atoi(value), 32768, 524288);
        namespace fs = std::filesystem;
        impl_->model_dir = model_dir;
        impl_->vision_shader_path = vision_shader_path.empty()
            ? (fs::path(shader_path).parent_path() / "vision.metal").string()
            : vision_shader_path;
        std::string signature = fs::canonical(model_dir).string();
        std::vector<std::string> shards;
        for (const auto& f : fs::directory_iterator(model_dir)) {
            if (f.path().extension() == ".safetensors")
                shards.push_back(f.path().filename().string() + std::to_string(int64_t(f.last_write_time().time_since_epoch().count())));
        }
        std::sort(shards.begin(), shards.end());
        for (const auto& shard : shards) signature += shard;
        // Change this ABI tag when token semantics, recurrent state, vision
        // preprocessing or KV layouts change. Hash both target and vision shaders.
        std::ifstream shader_file(shader_path, std::ios::binary);
        if (!shader_file) throw std::runtime_error("Missing target shader");
        signature += "|qsa-bf16-state-f32-v8|";
        signature.append(std::istreambuf_iterator<char>(shader_file), std::istreambuf_iterator<char>());
        std::ifstream vision_file(impl_->vision_shader_path, std::ios::binary);
        if (!vision_file) throw std::runtime_error("Missing vision shader");
        signature += "|vision-preproc-v1|";
        signature.append(std::istreambuf_iterator<char>(vision_file), std::istreambuf_iterator<char>());
        impl_->cache_namespace = "v8-" + PageStore::hex(PageStore::hash(signature.data(), signature.size()));
        impl_->store.open(impl_->ssd_cache_dir());
        const char* env = std::getenv("Q4_CHUNK");
        cfg_.max_batch_tokens = std::clamp(env ? std::atoi(env) : 4096, 2048, 8192);
        const auto t0 = std::chrono::steady_clock::now();
        impl_->dev = MTLCreateSystemDefaultDevice();
        if (!impl_->dev) throw std::runtime_error("No Metal device");
        impl_->queue = [impl_->dev newCommandQueue];
        impl_->rb_queue = [impl_->dev newCommandQueue];
        impl_->pipe_ev = [impl_->dev newEvent];
        impl_->rb_ev = [impl_->dev newEvent];

        impl_->load_pipelines(shader_path);
        impl_->load_weights(model_dir, cfg_.num_layers);
        impl_->alloc_scratch(cfg_, max_seq_len);

        reset_cache();
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[qwen4-turbo] Loaded Qwen4-35B-A3B-oQ6e into Metal in %.2fs (max_seq=%d)\n", sec, max_seq_len);
    }
}

} // namespace q4t
