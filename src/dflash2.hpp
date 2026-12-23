#pragma once
#include "engine.hpp"
#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace q4t {

struct SpeculativeStats {
    int cached_tokens = 0;
    int total_generated = 0;
    int total_verified = 0;
    int total_steps = 0;
    int prefill_tokens = 0;
    int draft_proposed = 0, draft_accepted = 0;
    int lookup_proposed = 0, lookup_accepted = 0;
    double avg_accept_len = 0.0;
    double prefill_wall_ms = 0.0;
    double prefill_gpu_ms = 0.0;
    double ssd_restore_ms = 0.0;
    double vision_ms = 0.0;
    int images_total = 0;
    int images_skipped_by_kv = 0;
    int vision_encoder_calls = 0;
    int vision_lru_hits = 0;
    int vision_gpu_encodes = 0;
    double total_wall_ms = 0.0;
    double total_draft_gpu_ms = 0.0;
    double total_verify_gpu_ms = 0.0;
    double total_rollback_gpu_ms = 0.0;
    double tok_per_sec = 0.0;
};

class DFlash2Engine {
public:
    DFlash2Engine();
    ~DFlash2Engine();
    DFlash2Engine(const DFlash2Engine&) = delete;
    DFlash2Engine& operator=(const DFlash2Engine&) = delete;

    void load(const std::string& draft_dir, const std::string& shader_path, Qwen4Engine& target);
    void reset_cache();

    // Runs 1 DFlash2 draft step using the `num_new_ctx` newly captured hidden states in target.dflash_cap_buf()
    // starting at row `cap_row_offset` and `anchor_token`, producing 7 draft tokens in `out_draft7`. Returns GPU time in ms.
    double draft_step(int anchor_token, int num_new_ctx, std::vector<int>& out_draft7, bool is_causal = false, int cap_row_offset = 0);

    // Each proposal must match the batched target. FP rounding can differ from T=1.
    SpeculativeStats generate_greedy(Qwen4Engine& target,
                                     const std::vector<int>& prompt_ids,
                                     int max_new_tokens,
                                     std::vector<int>& out_tokens,
                                     bool stop_on_eos = true,
                                     bool is_causal = false,
                                     std::function<void(int)> on_token = nullptr, bool reuse = false);

    SpeculativeStats generate(Qwen4Engine& target,
                              const std::vector<int>& prompt_ids,
                              int max_new_tokens,
                              std::vector<int>& out_tokens,
                              const SamplingParams& sampling,
                              bool stop_on_eos = true,
                              bool is_causal = false,
                              std::function<void(int)> on_token = nullptr,
                              bool reuse = false,
                              const std::atomic<bool>* cancel = nullptr,
                              const CacheRequest& request = {},
                              const std::vector<VisionImageInput>& images = {});

private:
    static constexpr int block_size = 8; // one anchor and seven proposals
    struct DraftContext {
        std::vector<int> tokens = std::vector<int>(block_size - 1);
        std::array<float, block_size - 1> costs{};
        int rows = 0, offset = 0;
        bool vocab_ready = false;
    };
    void prepare_draft(Qwen4Engine& target, const std::vector<int>& prompt, bool reuse, DraftContext& draft);
    double propose(Qwen4Engine& target, DraftContext& draft, int bonus, bool reuse, bool causal);

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace q4t
