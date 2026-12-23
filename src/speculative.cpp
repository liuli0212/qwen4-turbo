#include "dflash2.hpp"
#include "sampling.hpp"
#include "tool_draft.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace q4t {
namespace {
using Clock = std::chrono::steady_clock;

double ms(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

// A fixed budget overrides adaptive sizing. Always score the first proposal.
class DraftBudget {
    static constexpr float kDefaultLimit = 1.4f;
    static constexpr float kDefaultHitRate = 0.66f;
    static constexpr float kEmaAlpha = 0.12f;
    static constexpr float kAdaptiveBase = 0.9f;
    static constexpr float kAdaptiveSlope = 2.4f;
    static constexpr float kAdaptiveCenter = 0.52f;
    static constexpr float kMinLimit = 0.65f;
    static constexpr float kMaxLimit = 1.9f;

    float limit = kDefaultLimit;
    float hit_rate = kDefaultHitRate;
    bool adaptive = false;

public:
    DraftBudget() {
        if (const char* value = std::getenv("Q4_BUDGET")) limit = std::atof(value);
        else if (const char* flag = std::getenv("Q4_ADAPTIVE")) adaptive = std::atoi(flag) != 0;
    }

    int block_length(const auto& costs, int cap) const {
        float cost = 0;
        for (int i = 1; i < cap; ++i) {
            cost += costs[i - 1];
            if (i >= 2 && limit > 0 && cost > limit) return i;
        }
        return cap;
    }

    void observe(int matched, int proposals) {
        if (!adaptive || proposals == 0) return;
        hit_rate += kEmaAlpha * (float(matched) / float(proposals) - hit_rate);
        limit = std::clamp(kAdaptiveBase + kAdaptiveSlope * (hit_rate - kAdaptiveCenter),
                           kMinLimit, kMaxLimit);
    }
};

void record_block(SpeculativeStats& stats, bool lookup, int block, int matched) {
    ++stats.total_steps;
    stats.total_verified += block;
    if (lookup) {
        stats.lookup_proposed += block - 1;
        stats.lookup_accepted += matched;
    } else {
        stats.draft_proposed += block - 1;
        stats.draft_accepted += matched;
    }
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
                                         const CacheRequest& request,
                                         const std::vector<VisionImageInput>& images) {
    const int original_length = request.original_length;
    if (original_length < 0 || original_length > int(prompt_ids.size()))
        throw std::invalid_argument("Bad resume boundary");
    if (max_new_tokens < 1 || max_new_tokens > target.config().max_seq_len ||
        prompt_ids.empty() || prompt_ids.size() > size_t(target.config().max_seq_len - max_new_tokens))
        throw std::invalid_argument("Check prompt length, --max-tokens and --max-seq");
    const auto start = Clock::now();
    out_tokens.clear();
    SpeculativeStats st{};
    target.take_rollback_gpu_ms();
    if (!reuse) target.reset_cache();

    TokenSampler sampler(sampling, target.config(), stop_on_eos);
    const bool sample = sampler.sampling();
    auto logits = [&] { return sample ? target.logits_ptr() : nullptr; };
    auto cancelled = [&] { return cancel && cancel->load(std::memory_order_relaxed); };
    auto emit = [&](int token) {
        out_tokens.push_back(token);
        if (on_token) on_token(token);
    };

    auto pre = reuse ? target.prefill_cached(prompt_ids, st.cached_tokens, max_new_tokens, sample, cancel, request, images)
                     : target.forward_greedy(prompt_ids, nullptr, true, sample);
    st.prefill_tokens = std::max(0, target.current_pos() - st.cached_tokens);
    st.prefill_wall_ms = ms(Clock::now() - start);
    st.prefill_gpu_ms = pre.gpu_ms;
    st.ssd_restore_ms = pre.ssd_restore_ms;
    st.vision_ms = pre.vision_ms;
    st.images_total = pre.images_total;
    st.images_skipped_by_kv = pre.images_skipped_by_kv;
    st.vision_encoder_calls = pre.vision_encoder_calls;
    st.vision_lru_hits = pre.vision_lru_hits;
    st.vision_gpu_encodes = pre.vision_gpu_encodes;
    if (cancelled()) return st;
    int bonus = sampler.next(pre.next_token, logits());
    emit(bonus);
    if (max_new_tokens == 1 || sampler.is_stop(bonus)) return st;

    const auto decode_start = Clock::now();
    const bool trace = std::getenv("Q4_DF_DEBUG") != nullptr;
    const bool allow_lookup = reuse && !sample && stop_on_eos;
    ToolDraft tools(prompt_ids, original_length);
    DraftContext draft;
    DraftBudget budget;
    bool needs_sync = true;
    std::vector<int> candidates(block_size), predictions;

    while (int(out_tokens.size()) < max_new_tokens && !cancelled()) {
        const int remaining = max_new_tokens - int(out_tokens.size());
        if (remaining == 1) {
            const auto step = target.forward_greedy({bonus}, nullptr, reuse, sample);
            int token = sampler.next(step.next_token, logits());
            if (reuse) target.record_commit({bonus}, 1, step.next_token);
            emit(token);
            st.total_verify_gpu_ms += step.gpu_ms;
            record_block(st, false, 1, 0);
            break;
        }

        const auto t0 = trace ? Clock::now() : Clock::time_point{};
        const int cap = std::min({block_size, remaining, target.config().max_seq_len - target.current_pos()});
        const int lookup = allow_lookup ? tools.propose(out_tokens, draft.tokens, cap) : 0;
        int block;
        if (lookup) {
            block = 1 + lookup;
            needs_sync = true; // tool lookup bypasses the draft KV cache
        } else {
            if (needs_sync) prepare_draft(target, prompt_ids, reuse, draft);
            needs_sync = false;
            st.total_draft_gpu_ms += propose(target, draft, bonus, reuse, is_causal);
            block = budget.block_length(draft.costs, cap);
        }

        const auto t1 = trace ? Clock::now() : Clock::time_point{};
        candidates.resize(block);
        candidates[0] = bonus;
        std::copy_n(draft.tokens.begin(), block - 1, candidates.begin() + 1);
        st.total_verify_gpu_ms += target.forward_batch_greedy(candidates, predictions, true, true, sample);
        const auto t2 = trace ? Clock::now() : Clock::time_point{};
        const auto [matched, next_bonus] = sampler.verify(candidates, predictions, logits());

        // Commit the previous bonus and verified prefix. The cache records
        // the target argmax, which can differ from a sampled next bonus.
        const int accepted = matched + 1;
        st.total_rollback_gpu_ms += target.commit_verify(accepted, candidates);
        if (reuse) target.record_commit(candidates, accepted, predictions[matched]);
        record_block(st, lookup != 0, block, matched);
        budget.observe(matched, block - 1);
        if (trace) {
            printf("times %.3f %.3f %.3f ", ms(t1 - t0), ms(t2 - t1), ms(Clock::now() - t2));
            printf("step %d ctx=%d block=%d accepted=%d costs", st.total_steps, draft.rows, block, accepted);
            for (float cost : draft.costs) printf(" %.3f", lookup ? 0.0f : cost);
            printf("\n");
        }

        // Verification excludes EOS from the matched prefix and block <= remaining.
        for (int i = 1; i <= matched; ++i) emit(candidates[i]);
        bonus = next_bonus;
        emit(bonus);
        if (sampler.is_stop(bonus)) break;
        draft.rows = accepted;
    }

    if (reuse) target.checkpoint();
    else target.wait_pending_rollback();
    st.total_rollback_gpu_ms += target.take_rollback_gpu_ms();
    st.total_wall_ms = ms(Clock::now() - decode_start);
    // Decode-phase token count only (out_tokens[0] is the prefill bonus token).
    st.total_generated = int(out_tokens.size()) - 1;
    if (st.total_steps) st.avg_accept_len = double(st.total_generated) / st.total_steps;
    if (st.total_wall_ms > 0) st.tok_per_sec = st.total_generated * 1000.0 / st.total_wall_ms;
    return st;
}

} // namespace q4t
