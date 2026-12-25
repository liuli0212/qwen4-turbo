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

struct DFlash2Engine::Session {
    GenerationRequest request;
    TokenSampler sampler;
    ToolDraft tools;
    const bool reuse, is_causal;
    Qwen4Engine::Cursor cursor;
    SpeculativeStats st;
    DraftContext draft;
    DraftBudget budget;
    std::vector<int> out_tokens, candidates, predictions;
    bool needs_sync = true, ended = false;
    const bool trace = std::getenv("Q4_DF_DEBUG") != nullptr;

    Session(GenerationRequest req, const Qwen4Config& config, bool cache, bool causal)
        : request(std::move(req)), sampler(request.sampling, config, request.stop_on_eos),
          tools(request.tokens), reuse(cache), is_causal(causal) {}

    void decode(DFlash2Engine& engine, Qwen4Engine& target);
};

std::shared_ptr<DFlash2Engine::Session> DFlash2Engine::open(
    Qwen4Engine& target, GenerationRequest request, bool reuse, bool causal) {
    const int length = int(request.tokens.size()), limit = target.config().max_seq_len;
    if (!length || request.max_tokens < 1 || request.max_tokens > limit - length)
        throw std::invalid_argument("Invalid prompt or output length");
    return std::make_shared<Session>(std::move(request), target.config(), reuse, causal);
}

DFlash2Engine::Output DFlash2Engine::step(Qwen4Engine& target, Session& s) {
    if (s.ended) throw std::invalid_argument("Session already ended");
    const auto start = Clock::now();
    auto& req = s.request;
    auto& st = s.st;
    const auto before = s.out_tokens.size();
    if (s.cursor.slot >= 0 && target.activate(s.cursor)) s.needs_sync = true;
    if (!before) {
        const bool sample = s.sampler.sampling();
        if (!s.reuse) target.reset_cache();
        auto pre = s.reuse
            ? target.prefill_step(s.cursor, req.tokens, st.cached_tokens, req.max_tokens,
                                  sample, req.cache, req.images)
            : target.forward_greedy(req.tokens, nullptr, true, sample);
        st.prefill_tokens = target.current_pos() - st.cached_tokens;
        st.prefill_gpu_ms += pre.gpu_ms;
        if (pre.ssd_candidates >= 0) st.ssd_candidates = pre.ssd_candidates;
        st.ssd_restore_ms += pre.ssd_restore_ms;
        if (pre.vision.images_total) st.vision = pre.vision;
        if (target.current_pos() == int(req.tokens.size())) {
            s.out_tokens.push_back(s.sampler.next(pre.next_token, sample ? target.logits_ptr() : nullptr));
            s.cursor.vision.reset();
            req.images.clear();
        }
        st.prefill_wall_ms += ms(Clock::now() - start);
    } else {
        s.decode(*this, target);
        st.total_wall_ms += ms(Clock::now() - start);
    }
    s.ended = int(s.out_tokens.size()) == req.max_tokens ||
              (!s.out_tokens.empty() && s.sampler.is_stop(s.out_tokens.back()));
    return {std::span<const int>(s.out_tokens).subspan(before), s.ended};
}

// The last emitted token is not in KV yet. Keep it as the next verify anchor.
void DFlash2Engine::Session::decode(DFlash2Engine& engine, Qwen4Engine& target) {
    const int bonus = out_tokens.back();
    const int remaining = request.max_tokens - int(out_tokens.size());
    const bool sample = sampler.sampling();
    const bool allow_lookup = reuse && !sample && request.stop_on_eos;
    auto logits = [&] { return sample ? target.logits_ptr() : nullptr; };
    if (remaining == 1) {
        const auto step = target.forward_greedy({bonus}, nullptr, reuse, sample);
        int token = sampler.next(step.next_token, logits());
        if (reuse) target.record_commit({bonus}, 1, step.next_token);
        out_tokens.push_back(token);
        st.total_verify_gpu_ms += step.gpu_ms;
        record_block(st, false, 1, 0);
        return;
    }

    const int cap = std::min({block_size, remaining, target.config().max_seq_len - target.current_pos()});
    const int lookup = allow_lookup ? tools.propose(out_tokens, draft.tokens, cap) : 0;
    int block;
    if (lookup) {
        block = 1 + lookup;
        needs_sync = true; // tool lookup bypasses the draft KV cache
    } else {
        if (needs_sync) engine.prepare_draft(target, request.tokens, reuse, draft);
        needs_sync = false;
        st.total_draft_gpu_ms += engine.propose(target, draft, bonus, reuse, is_causal);
        block = budget.block_length(draft.costs, cap);
    }

    candidates.resize(block);
    candidates[0] = bonus;
    std::copy_n(draft.tokens.begin(), block - 1, candidates.begin() + 1);
    st.total_verify_gpu_ms += target.forward_batch_greedy(candidates, predictions, true, true, sample);
    const auto [matched, next_bonus] = sampler.verify(candidates, predictions, logits());

    // Commit the previous bonus and verified prefix. The cache records
    // the target argmax, which can differ from a sampled next bonus.
    const int accepted = matched + 1;
    st.total_rollback_gpu_ms += target.commit_verify(accepted, candidates);
    if (reuse) target.record_commit(candidates, accepted, predictions[matched]);
    record_block(st, lookup != 0, block, matched);
    budget.observe(matched, block - 1);
    out_tokens.insert(out_tokens.end(), candidates.begin() + 1, candidates.begin() + accepted);
    out_tokens.push_back(next_bonus);
    if (trace) {
        fprintf(stderr, "step %d ctx=%d block=%d accepted=%d costs", st.total_steps, draft.rows, block, accepted);
        for (float cost : draft.costs) fprintf(stderr, " %.3f", lookup ? 0.0f : cost);
        fprintf(stderr, "\n");
    }
    draft.rows = accepted;
}

SpeculativeStats DFlash2Engine::close(Qwen4Engine& target, Session& s, bool finish) {
    if (s.cursor.slot >= 0) target.close_slot(s.cursor.slot, finish);
    else if (!s.reuse) target.wait_pending_rollback();
    auto& st = s.st;
    st.total_rollback_gpu_ms += target.take_rollback_gpu_ms();
    st.total_generated = std::max(0, int(s.out_tokens.size()) - 1);
    if (st.total_steps) st.avg_accept_len = double(st.total_generated) / st.total_steps;
    if (st.total_wall_ms > 0) st.tok_per_sec = st.total_generated * 1000.0 / st.total_wall_ms;
    return st;
}

SpeculativeStats DFlash2Engine::generate_greedy(Qwen4Engine& target,
                                                const std::vector<int>& prompt_ids,
                                                int max_new_tokens,
                                                std::vector<int>& out_tokens,
                                                bool stop_on_eos,
                                                bool is_causal,
                                                std::function<void(int)> on_token, bool reuse) {
    GenerationRequest req{.max_tokens = max_new_tokens, .stop_on_eos = stop_on_eos, .tokens = prompt_ids};
    auto session = open(target, std::move(req), reuse, is_causal);
    while (!session->ended) {
        auto result = step(target, *session);
        if (on_token) for (int token : result.tokens) on_token(token);
    }
    auto stats = close(target, *session, true);
    out_tokens = std::move(session->out_tokens);
    return stats;
}

} // namespace q4t
