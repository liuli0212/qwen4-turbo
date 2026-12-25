#include "engine_impl.hpp"

#include <fstream>
#include <iterator>
#include <future>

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

void Qwen4Engine::Impl::load_layer(int i) {
    const std::string pfx = "language_model.model.layers." + std::to_string(i) + ".";
    auto& lw = weights.layers[i];
    lw.is_linear = (i + 1) % 4 != 0;

    auto load_hc = [&](const std::string& base) {
        HyperConnWeights hc;
        hc.hc_norm = copy_tensor(base + "hc_norm.weight");
        hc.down_inj = load_fused_qlinear({
            base + "input_mix_weight_down", base + "block_inject_weight"
        }, arch::hc_lowrank + arch::hc_streams, arch::hc_hidden);
        hc.up = load_repacked_hc_up(base + "input_mix_weight_up");
        return hc;
    };
    lw.attn_hc = load_hc(pfx + "attn_hyper_connection.");
    lw.mlp_hc = load_hc(pfx + "mlp_hyper_connection.");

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

void Qwen4Engine::Impl::load_weights(const std::string& model_path) {
    st.load_dir(model_path, "language_model.");
    weights.embed_tokens      = load_qlinear("language_model.model.embed_tokens", arch::vocab_size, arch::hidden_size);
    weights.lm_head           = load_qlinear("language_model.lm_head", arch::vocab_size, arch::hidden_size);
    weights.final_hc.hc_norm  = copy_tensor("language_model.model.hyper_connection_mixer.hc_norm.weight");
    weights.final_hc.down_inj = load_qlinear("language_model.model.hyper_connection_mixer.input_mix_weight_down", arch::hc_lowrank, arch::hc_hidden);
    weights.final_hc.up       = load_repacked_hc_up("language_model.model.hyper_connection_mixer.input_mix_weight_up");

    {
        const std::string pfx = "language_model.model.layers." + std::to_string(arch::ple_layer_idx) + ".ple.";
        std::memcpy(weights.ple.multipliers, st.get(pfx + "ple_embedding.layer_multipliers").data, sizeof(weights.ple.multipliers));
        std::memcpy(weights.ple.head_sizes, st.get(pfx + "ple_embedding.ngram_heads_vocab_sizes").data, sizeof(weights.ple.head_sizes));
        std::memcpy(weights.ple.head_offsets, st.get(pfx + "ple_embedding.ngram_heads_offsets").data, sizeof(weights.ple.head_offsets));
        for (size_t sh = 0; sh < std::size(weights.ple.shards); ++sh) {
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

    // Workers write disjoint layers. Joining through futures propagates
    // load failures and waits for outstanding writes even on early exit.
    weights.layers.resize(arch::num_layers);
    std::atomic<int> next_layer{0};
    std::array<std::future<void>, 10> workers;
    for (auto& worker : workers) {
        worker = std::async(std::launch::async, [&] {
            @autoreleasepool {
                try {
                    for (;;) {
                        const int i = next_layer.fetch_add(1);
                        if (i >= arch::num_layers) return;
                        load_layer(i);
                    }
                } catch (...) {
                    next_layer.store(arch::num_layers);
                    throw;
                }
            }
        });
    }
    for (auto& worker : workers) worker.get();
}

void Qwen4Engine::Impl::alloc_scratch(const Qwen4Config& cfg) {
    const int max_seq_len = cfg.max_seq_len;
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
    if (qsa_layers != scratch.ik_ring.size()) throw std::logic_error("Unexpected QSA layer count");
    for (auto& ring : scratch.ik_ring) ring = alloc_buf(ik_rows * ik_row_bytes);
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
    scratch.dflash_cap   = alloc_buf(Tmax * arch::df_tap_dim * sizeof(uint16_t));
}

void Qwen4Engine::load(const std::string& model_dir, const std::string& shader_path,
                       int max_seq_len, const std::string& vision_shader_path) {
    @autoreleasepool {
        cfg_.max_seq_len = impl_->slot_limit = max_seq_len;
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
        signature += "|qsa-bf16-state-f32-tail-bf16-v8-ik-tail1|";
        signature.append(std::istreambuf_iterator<char>(shader_file), std::istreambuf_iterator<char>());
        std::ifstream vision_file(impl_->vision_shader_path, std::ios::binary);
        if (!vision_file) throw std::runtime_error("Missing vision shader");
        signature += "|vision-preproc-v1|";
        signature.append(std::istreambuf_iterator<char>(vision_file), std::istreambuf_iterator<char>());
        impl_->cache_namespace = "v8-" + PageStore::hex(PageStore::hash(signature.data(), signature.size()));
        impl_->store.open(impl_->ssd_cache_dir());
        if (const char* min_tokens = std::getenv("Q4_CACHE_MIN"))
            impl_->cache_min_tokens = std::clamp(std::atoi(min_tokens), 256, 524288);
        else if (impl_->store.enabled)
            impl_->cache_min_tokens = 256; // Legacy standalone --persist default.
        auto seconds = [](const char* name, int fallback) {
            const char* value = std::getenv(name);
            return value ? std::max(0, std::atoi(value)) : fallback;
        };
        const char* gib = std::getenv("Q4_TRIM_GIB");
        const int trim = std::max(5, seconds("Q4_TRIM_SECONDS", 1800));
        impl_->idle = IdlePolicy{
            std::max(5, seconds("Q4_SAVE_SECONDS", 300)), trim,
            std::max(trim + 1, seconds("Q4_UNLOAD_SECONDS", 7200)),
            seconds("Q4_SLOT_IDLE_SECONDS", 1800), gib ? std::max(1.0, std::atof(gib)) : 64.0,
            seconds("Q4_IDLE_INT8", 0) == 1, Impl::monotonic_seconds()
        };
        const char* env = std::getenv("Q4_CHUNK");
        cfg_.max_batch_tokens = std::clamp(env ? std::atoi(env) : 4096, 2048, 8192);
        const auto t0 = std::chrono::steady_clock::now();
        impl_->dev = MTLCreateSystemDefaultDevice();
        if (!impl_->dev) throw std::runtime_error("No Metal device");
        impl_->queue = [impl_->dev newCommandQueue];
        impl_->rb_queue = [impl_->dev newCommandQueue];
        impl_->pipe_ev = [impl_->dev newEvent];
        impl_->rb_ev = [impl_->dev newEvent];

        // Include up to three preceding rows, then round to whole four-row blocks.
        impl_->ik_rows = (uint32_t(cfg_.max_batch_tokens) + 3u + 3u) & ~3u;
        impl_->pipe = MetalPipelines(impl_->dev, shader_path, impl_->ik_rows);
        impl_->load_weights(model_dir);
        if (const char* pv = std::getenv("Q4_PRELOAD_VISION"); pv && std::atoi(pv) > 0) {
            impl_->vision.ensure_loaded((__bridge void*)impl_->dev, (__bridge void*)impl_->queue,
                                        model_dir, impl_->vision_shader_path);
        }
        impl_->alloc_scratch(cfg_);

        reset_cache();
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[qwen4-turbo] Loaded Qwen4-35B-A3B-oQ6e into Metal in %.2fs (max_seq=%d)\n", sec, max_seq_len);
    }
}

} // namespace q4t
