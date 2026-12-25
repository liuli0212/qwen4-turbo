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
    int vocab_size = tok::vocab_size;
    int eos_token_id = tok::eos;
    int max_seq_len = 20480;
    int max_batch_tokens = 2048; // prefill chunk size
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
    int ssd_candidates = -1;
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
    struct PreparedVision;
    struct Cursor {
        int slot = -1;
        int input_end = 0, limit = 0;
        std::vector<ImageSpan> spans;
        std::shared_ptr<PreparedVision> vision;
    };
    StepResult prefill_step(Cursor& cursor, const std::vector<int>& tokens, int& reused,
                            int budget, bool want_logits, const CacheRequest& request,
                            const std::vector<VisionImageInput>& images);
    bool activate(const Cursor& cursor);
    void close_slot(int index, bool finish);
    void persist_cache();
    struct MaintenanceResult {
        std::string action;
        bool ok = true, trimmed = false, unload = false;
    };
    MaintenanceResult maintain(std::string action, int reclaim_seconds = -1);
    void report_store();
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
    bool reclaim_idle(int min_idle_seconds);
    bool save_and_trim(bool trim, int spacing);
    StepResult forward_chunks(std::span<const int> tokens, const VerifyCallback& verify_cb,
                              bool capture_dflash, bool want_logits, const PreparedVision* images);
    void validate_tokens(std::span<const int> tokens) const;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Qwen4Config cfg_;
};

} // namespace q4t
