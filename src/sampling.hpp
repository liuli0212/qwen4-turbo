#pragma once

#include "engine.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <random>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace q4t {

// One RNG stream per generation, shared by prefill, verification and the
// last single-token step. Greedy verification never reads the logits buffer.
class TokenSampler {
public:
    TokenSampler(const SamplingParams& params, const Qwen4Config& config, bool stop_on_eos)
        : sp(params), vocab(config.vocab_size), eos(config.eos_token_id), stop(stop_on_eos),
          rng(sp.has_seed ? sp.seed : std::chrono::high_resolution_clock::now().time_since_epoch().count()) {}

    bool sampling() const { return sp.temperature > 0.0f; }
    bool is_stop(int token) const { return stop && (token == eos || token == tok::im_end); }

    int next(int greedy, const float* logits) {
        if (!sampling() || !logits) return greedy;
        build_probs(logits);
        return draw();
    }

    // Row i predicts candidate i+1. An EOS terminates the block as the
    // uncommitted bonus, even when it agrees with a draft proposal.
    struct Match { int matched, bonus; };

    Match verify(const std::vector<int>& candidates, const std::vector<int>& predictions,
                 const float* logits) {
        const int last = int(candidates.size()) - 1;
        if (!sampling()) {
            int i = 0;
            while (i < last && !is_stop(predictions[i]) && predictions[i] == candidates[i + 1]) ++i;
            return {i, predictions[i]};
        }
        // Deterministic draft proposal has q(proposal)=1, so standard speculative
        // rejection sampling reduces to accepting with probability p(proposal) and,
        // on rejection, sampling from the residual distribution p \ {proposal}.
        std::uniform_real_distribution<float> uniform(0, 1);
        for (int i = 0; i < last; ++i) {
            build_probs(logits + size_t(i) * vocab);
            const int proposal = candidates[i + 1];
            if (uniform(rng) >= probability(proposal)) return {i, draw(proposal)};
            if (is_stop(proposal)) return {i, proposal};
        }
        return {last, next(predictions[last], logits + size_t(last) * vocab)};
    }

private:
    struct Candidate {
        int token;
        float value; // holds raw logit during collection/sort, then normalized probability
    };

    SamplingParams sp;
    int vocab, eos;
    bool stop;
    std::mt19937_64 rng;
    std::vector<Candidate> probs;

    float peak_logit(const float* logits) const {
        float max_l = -std::numeric_limits<float>::infinity();
        int first = 0;
#if defined(__aarch64__)
        // Ignore NaN and both infinities, exactly as in the scalar tail.
        float32x4_t peak = vdupq_n_f32(max_l);
        const auto finite_limit = vdupq_n_f32(std::numeric_limits<float>::max());
        for (; first + 4 <= vocab; first += 4) {
            auto v = vld1q_f32(logits + first);
            auto valid = vcleq_f32(vabsq_f32(v), finite_limit);
            peak = vmaxq_f32(peak, vbslq_f32(valid, v, peak));
        }
        max_l = vmaxvq_f32(peak);
#endif
        for (; first < vocab; ++first) {
            if (std::isfinite(logits[first]) && logits[first] > max_l) max_l = logits[first];
        }
        return max_l;
    }

    void collect_candidates(const float* logits, float cutoff) {
        probs.clear();
        auto include = [&](int i) {
            if (std::isfinite(logits[i]) && logits[i] >= cutoff)
                probs.push_back(Candidate{i, logits[i]});
        };
        int i = 0;
#if defined(__aarch64__)
        // Keep candidate order stable for seeded sampling. Most groups are
        // entirely below the cutoff and need no scalar comparisons.
        for (; i + 16 <= vocab; i += 16) {
            auto v = vld1q_f32_x4(logits + i);
            auto a = vmaxnmq_f32(v.val[0], v.val[1]);
            auto b = vmaxnmq_f32(v.val[2], v.val[3]);
            if (vmaxnmvq_f32(vmaxnmq_f32(a, b)) < cutoff) continue;
            for (int j = 0; j < 16; ++j) include(i + j);
        }
#endif
        for (; i < vocab; ++i) include(i);
    }

    void build_probs(const float* logits) {
        const float peak = peak_logit(logits);
        if (!std::isfinite(peak)) {
            probs.assign(1, {0, 1.0f});
            return;
        }
        const float temp = std::max(sp.temperature, 1e-5f);
        collect_candidates(logits, peak - 14.0f * temp); // exp(-14) < 1e-6

        // Apply top-k first so nucleus sampling only sorts the retained logits.
        // Break ties by token id, including at the partition boundary.
        auto higher = [](const Candidate& a, const Candidate& b) {
            return a.value == b.value ? a.token < b.token : a.value > b.value;
        };
        if (sp.top_k > 0 && int(probs.size()) > sp.top_k) {
            std::nth_element(probs.begin(), probs.begin() + sp.top_k, probs.end(), higher);
            probs.resize(sp.top_k);
        }
        const bool top_p = sp.top_p > 0.0f && sp.top_p < 1.0f && probs.size() > 1;
        if (top_p) std::sort(probs.begin(), probs.end(), higher);

        const float inv_t = 1.0f / temp;
        double sum = 0.0;
        for (auto& c : probs) {
            c.value = std::exp((c.value - peak) * inv_t);
            sum += c.value;
        }
        if (sum <= 0.0 || !std::isfinite(sum)) {
            probs.assign(1, Candidate{0, 1.0f});
            return;
        }
        float inv_sum = float(1.0 / sum);
        for (auto& c : probs) c.value *= inv_sum;
        if (top_p) {
            float cum = 0.0f;
            size_t keep = 0;
            for (size_t i = 0; i < probs.size(); ++i) {
                cum += probs[i].value;
                keep = i + 1;
                if (cum >= sp.top_p) break;
            }
            probs.resize(keep);
            float renorm = 1.0f / cum;
            for (auto& c : probs) c.value *= renorm;
        }
    }

    int draw(int exclude_tok = -1) {
        float total = 0.0f;
        for (const auto& c : probs) {
            if (c.token != exclude_tok) total += c.value;
        }
        if (total <= 0.0f) return probs[0].token;
        std::uniform_real_distribution<float> dist(0.0f, total);
        float r = dist(rng);
        float cum = 0.0f;
        int last = probs[0].token;
        for (const auto& c : probs) {
            if (c.token == exclude_tok) continue;
            last = c.token;
            cum += c.value;
            if (r <= cum) return c.token;
        }
        return last;
    }

    float probability(int tok) const {
        for (const auto& c : probs) {
            if (c.token == tok) return c.value;
        }
        return 0.0f;
    }
};

} // namespace q4t
