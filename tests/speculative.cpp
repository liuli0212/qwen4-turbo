#include "../src/draft_window.hpp"
#include "../src/sampling.hpp"
#include <cassert>
#include <cstdio>
#include <limits>

using namespace q4t;

static void draft_window() {
    DraftWindow window;
    window.reset(31);
    assert(window.resume_from(31, 0, 8) == -1);
    window.commit(0, 1000);
    assert(window.resume_from(31, 980, 1010) == 980);
    assert(window.resume_from(31, 1010, 1010) == 1000);
    assert(window.resume_from(32, 1000, 1010) == -1); // slot was reassigned
    assert(window.resume_from(31, 1000, 999) == -1);

    window.commit(1000, 1050);
    // Rows 0 and 1 were overwritten. Rewinding cannot make them valid.
    assert(window.resume_from(31, 2049, 2049) == 2049);
    window.rewind(2049);
    assert(window.position() == 2049);
    assert(window.resume_from(31, 2048, 2048) == -1);
    window.commit(2049, 1);
    assert(window.resume_from(31, 2050, 2050) == 2050);

    window.reset(32);
    window.commit(4096, DraftWindow::history);
    const int end = 4096 + DraftWindow::history;
    assert(window.resume_from(32, end, end) == end);
    assert(window.resume_from(32, end, end + DraftWindow::capacity) == -1);
}

static void verify_block() {
    Qwen4Config config;
    config.vocab_size = 4;
    config.eos_token_id = 3;
    const std::vector<int> candidates{0, 1, 3}, predictions{1, 3, 2};
    const float logits[] = {0, 4, 0, 0,  0, 0, 0, 4,  0, 0, 4, 0};
    for (float temperature : {0.0f, 0.8f}) {
        SamplingParams params{.temperature = temperature, .top_k = 1, .seed = 0, .has_seed = true};
        const auto* scores = temperature > 0 ? logits : nullptr;
        TokenSampler stop(params, config, true);
        auto eos = stop.verify(candidates, predictions, scores);
        assert(eos.matched == 1 && eos.bonus == 3);
        assert(stop.is_stop(248046));

        TokenSampler full(params, config, false);
        auto all = full.verify(candidates, predictions, scores);
        assert(all.matched == 2 && all.bonus == 2);
        auto rejected = full.verify({0, 2, 3}, predictions, scores);
        assert(rejected.matched == 0 && rejected.bonus == 1);
        auto single = full.verify({0}, {1}, scores);
        assert(single.matched == 0 && single.bonus == 1);
    }
}

static void sample_logits() {
    Qwen4Config config;
    config.vocab_size = 19; // also exercise the scalar tail on ARM
    SamplingParams params{.temperature = 1, .top_p = 0.5f, .top_k = 2, .seed = 0, .has_seed = true};
    TokenSampler sampler(params, config, true);
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<float> logits(config.vocab_size, -inf);
    logits[1] = inf;
    logits[2] = std::numeric_limits<float>::quiet_NaN();
    assert(sampler.next(1, logits.data()) == 0);
    logits[3] = 1;
    logits[7] = 2;
    logits[18] = 3;
    assert(sampler.next(1, logits.data()) == 18);

    // A top-k partition must give the same seeded nucleus draws as masking
    // every token below the cutoff, even when many logits tie for last place.
    config.vocab_size = 257;
    SamplingParams defaults{.temperature = 0.6f, .top_p = 0.95f, .top_k = 20, .seed = 5, .has_seed = true};
    TokenSampler partitioned(defaults, config, true);
    defaults.top_k = 0;
    TokenSampler reference(defaults, config, true);
    logits.assign(config.vocab_size, 0.0f);
    logits[232] = 0.5f;
    auto masked = logits;
    for (int i = 19; i < config.vocab_size; ++i)
        if (i != 232) masked[i] = -inf;
    for (int i = 0; i < 128; ++i)
        assert(partitioned.next(0, logits.data()) == reference.next(0, masked.data()));
}

int main() {
    draft_window();
    verify_block();
    sample_logits();
    std::puts("Draft window, rewind, rejection, EOS and bonus handling passed");
}
