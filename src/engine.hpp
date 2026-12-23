#pragma once
#include "special_tokens.hpp"
#include "vision.hpp"
#include "slot_policy.hpp"
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace q4t {

struct Qwen4Config {
    int num_layers = 40;
    int hidden_size = 2048;
    int hc_count = 4;
    int hc_lowrank = 256;
    int vocab_size = tok::vocab_size;
    int eos_token_id = tok::eos;
    int num_experts = 256;
    int top_k = 8;
    int moe_inter = 512;
    int shared_inter = 512;
    // DeltaNet
    int lin_k_heads = 16;
    int lin_v_heads = 32;
    int lin_head_dim = 128;
    int lin_conv_k = 4;
    // QSA
    int attn_q_heads = 16;
    int attn_kv_heads = 2;
    int attn_head_dim = 256;
    int idx_n_heads = 4;
    int idx_head_dim = 128;
    int idx_budget = 2048;
    int idx_compress = 4;
    // PLE
    int ple_layer_idx = 1; // 0-indexed (ple_layer_ids=[2])
    int ple_conv_k = 4;
    int ple_ngram_size = 3;
    int ple_heads_per_ngram = 8;
    int ple_num_shards = 128;
    float rms_norm_eps = 1e-6f;
    int max_seq_len = 20480;
    int max_batch_tokens = 2048; // chunk size for prefill (amortizes 26 GB of 256 MoE experts!)
};

struct ProfileBreakdown {
    double total_ms = 0.0;
    double hc_norm_ms = 0.0;
    double hc_down_inj_ms = 0.0;
    double hc_up_mix_ms = 0.0;
    double linear_proj_ms = 0.0;
    double linear_conv_recur_ms = 0.0;
    double linear_out_ms = 0.0;
    double full_proj_ms = 0.0;
    double full_attn_ms = 0.0;
    double full_out_ms = 0.0;
    double moe_router_ms = 0.0;
    double moe_gate_up_ms = 0.0;
    double moe_down_sh_ms = 0.0;
    double ple_ms = 0.0;
    double lm_head_ms = 0.0;
    double embed_ms = 0.0;
    double final_hc_ms = 0.0;

    ProfileBreakdown& operator+=(const ProfileBreakdown& o) noexcept {
        total_ms += o.total_ms;
        hc_norm_ms += o.hc_norm_ms;
        hc_down_inj_ms += o.hc_down_inj_ms;
        hc_up_mix_ms += o.hc_up_mix_ms;
        linear_proj_ms += o.linear_proj_ms;
        linear_conv_recur_ms += o.linear_conv_recur_ms;
        linear_out_ms += o.linear_out_ms;
        full_proj_ms += o.full_proj_ms;
        full_attn_ms += o.full_attn_ms;
        full_out_ms += o.full_out_ms;
        moe_router_ms += o.moe_router_ms;
        moe_gate_up_ms += o.moe_gate_up_ms;
        moe_down_sh_ms += o.moe_down_sh_ms;
        ple_ms += o.ple_ms;
        lm_head_ms += o.lm_head_ms;
        embed_ms += o.embed_ms;
        final_hc_ms += o.final_hc_ms;
        return *this;
    }
};

struct SharedMetalHandles {
    void* device = nullptr;
    void* queue = nullptr;
    void* embed_w = nullptr;
    void* embed_s = nullptr;
    void* embed_b = nullptr;
    void* lm_head_w = nullptr;
    void* lm_head_s = nullptr;
    void* lm_head_b = nullptr;
    void* dflash_cap = nullptr;
};

struct SamplingParams {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 0;
    bool has_seed = false;
};

struct VisionStats {
    double ms = 0.0;
    int images_total = 0;
    int skipped_by_kv = 0;
    int lru_hits = 0;
    int gpu_encodes = 0;

    int encoder_calls() const { return lru_hits + gpu_encodes; }
};

struct StepResult {
    int next_token = 0;
    float max_logit = 0.0f;
    double gpu_ms = 0.0;
    double wall_ms = 0.0;
    double ssd_restore_ms = 0.0;
    VisionStats vision;
};

// Callback invoked during verification to inspect GPU activations (name, float* data, count)
using VerifyCallback = std::function<void(const std::string&, const float*, size_t)>;

class Qwen4Engine {
public:
    Qwen4Engine();
    ~Qwen4Engine();
    Qwen4Engine(const Qwen4Engine&) = delete;
    Qwen4Engine& operator=(const Qwen4Engine&) = delete;

    void load(const std::string& model_dir, const std::string& shader_path,
              int max_seq_len = 20480, const std::string& vision_shader_path = {});
    void reset_cache();
    StepResult prefill_cached(const std::vector<int>& tokens, int& reused, int budget,
                              bool want_logits = false, const std::atomic<bool>* cancel = nullptr,
                              const CacheRequest& request = {},
                              const std::vector<VisionImageInput>& images = {});
    void persist_cache();
    void discard_staging();
    bool maintenance(bool trim, int spacing);
    void pack_idle();
    void report_store();
    bool reclaim_slot(int slot);
    void record_commit(const std::vector<int>& tokens, int count, int next_token);
    void checkpoint();

    // Forward a chunk of tokens (prefill T>=1 or decode T=1).
    // Returns greedy next_token for the LAST token in `tokens`.
    // If capture_dflash=true, captures next_hc [T_last_chunk, 5, 2048] (or up to 2047 last tokens) for DFlash2!
    StepResult forward_greedy(const std::vector<int>& tokens, VerifyCallback verify_cb = nullptr,
                              bool capture_dflash = false, bool want_logits = false);

    // Forward T (1..8) candidate tokens in ONE pass and return greedy next_token for EVERY position [0..T-1].
    // Saves exact GPU verify rollback state if save_rollback=true; captures DFlash2 next_hc if capture_dflash=true!
    double forward_batch_greedy(const std::vector<int>& tokens, std::vector<int>& out_next_tokens,
                                bool capture_dflash = false, bool save_rollback = false,
                                bool want_logits = false);

    const float* logits_ptr() const;

    // Commit `accepted_tokens` (1 <= accepted_tokens <= verify_tokens.size()) after forward_batch_greedy(..., save_rollback=true).
    // Returns GPU rollback time in ms (0.0 ms when all 8 accepted, ~0.35 ms otherwise!).
    double commit_verify(int accepted_tokens, const std::vector<int>& verify_tokens);

    // Run a single-token decode step with full per-stage GPU profiling (split command buffers)
    ProfileBreakdown profile_decode_step(int token);
    // Profile any batch size T (e.g. T=8 verify or T=512 prefill) per stage!
    ProfileBreakdown profile_batch(const std::vector<int>& tokens, bool run_all_lm_head = false);

    // Shared Metal device, queue and weight buffers for DFlash2Engine (zero-copy sharing!)
    SharedMetalHandles shared_metal_handles() const;
    int   dflash_cap_len() const;
    int   active_slot() const;
    uint64_t branch_uid() const;
    int   dflash_valid_pos() const;
    void  set_dflash_valid_pos(int pos);
    int   load_dflash_tail(int max_rows, int& out_row_offset);
    void  wait_pending_rollback();
    double take_rollback_gpu_ms();

    int current_pos() const;
    const Qwen4Config& config() const { return cfg_; }

private:
    struct PreparedVision;
    StepResult forward_chunks(std::span<const int> tokens, const VerifyCallback& verify_cb,
                              bool capture_dflash, bool want_logits, const PreparedVision* images);
    void validate_tokens(std::span<const int> tokens) const;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Qwen4Config cfg_;
};

} // namespace q4t
