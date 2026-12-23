// Pure routing, multimodal prefix and PIN/R matrix tests. No Metal device or model required.
#include "../src/slot_policy.hpp"
#include <cassert>
#include <cstdio>

using namespace q4t;

struct Point { int pos; };
struct Branch {
    std::vector<int> prefix;
    std::vector<ImageSpan> images;
    std::vector<Point> points;
};

static void test_multimodal_prefix() {
    // Same tokens and same image -> full match
    const std::vector<int> tok_a = {1, 2, 248053, 248056, 248056, 248056, 248056, 248054, 9, 10};
    const ImageSpan img1{0x1111ULL, 3, 4, 4, 0};
    const ImageSpan img1_diff{0x2222ULL, 3, 4, 4, 0};
    assert(slot::common_multimodal_prefix(tok_a, {img1}, tok_a, {img1}) == int(tok_a.size()));

    // Same tokens & grid size, DIFFERENT image hash -> truncate before <|vision_start|> (248053) at index 2!
    assert(slot::common_multimodal_prefix(tok_a, {img1}, tok_a, {img1_diff}) == 2);

    // Same tokens & hash, no 248053 before image -> truncate at img.start (3)
    auto tok_no_vs = tok_a;
    tok_no_vs[2] = 777;
    assert(slot::common_multimodal_prefix(tok_no_vs, {img1}, tok_no_vs, {img1_diff}) == 3);

    // Text-only prefix followed by newly appended image -> keep all pre-image tokens (except 248053 if matched)
    const std::vector<int> text_only = {1, 2, 248053, 5, 6};
    assert(slot::common_multimodal_prefix(text_only, {}, tok_a, {img1}) == 2);
    const std::vector<int> text_clean = {1, 2, 99, 100};
    assert(slot::common_multimodal_prefix(text_clean, {}, tok_a, {img1}) == 2);

    // Second image appended after matching first image -> match everything up to second image
    std::vector<int> tok_two = tok_a;
    tok_two.insert(tok_two.end(), {248053, 248056, 248056, 248054, 88});
    const ImageSpan img2{0x3333ULL, 11, 2, 4, 0};
    assert(slot::common_multimodal_prefix(tok_a, {img1}, tok_two, {img1, img2}) == int(tok_a.size()));

    // Mid-image token truncation never leaves a half-image common prefix
    std::vector<int> tok_half(tok_a.begin(), tok_a.begin() + 5);
    assert(slot::common_multimodal_prefix(tok_a, {img1}, tok_half, {}) == 2);

    // spans_before & in_any_span
    assert(!slot::in_any_span({img1, img2}, 3));
    assert(slot::in_any_span({img1, img2}, 4));
    assert(slot::in_any_span({img1, img2}, 6));
    assert(!slot::in_any_span({img1, img2}, 7));
    assert(slot::spans_before({img1, img2}, 6).empty());
    assert(slot::spans_before({img1, img2}, 7) == std::vector<ImageSpan>{img1});
    assert(slot::spans_before({img1, img2}, 13) == (std::vector<ImageSpan>{img1, img2}));
}

static void test_pin_and_reserve_matrix() {
    const slot::Policy policy{65536, 32768};
    std::array<Branch, slot::count> branches;
    const std::vector<int> p0(2000, 10);
    const std::vector<int> p1(2000, 20);
    const std::vector<int> p2(2000, 30);
    branches[0] = {p0, {}, {{2000}}};
    branches[1] = {p1, {}, {{2000}}};
    branches[2] = {p2, {}, {{2000}}};

    // Exhaustive check across all 8 values of 3-bit pinned_mask (0..7)
    for (uint32_t mask = 0; mask <= 7; ++mask) {
        // Test short request (needed = 4000 <= 16384), medium (needed = 24000 <= 32768), large (needed = 40000 <= 65536)
        for (int needed : {4000, 24000, 40000}) {
            const int budget = needed - int(p0.size());
            bool any_eligible = false;
            for (int s = 0; s < slot::count; ++s) {
                if (!(mask & (1u << s)) && needed <= policy.limit(s)) any_eligible = true;
            }
            if (!any_eligible) {
                try {
                    (void)policy.plan(branches, p0, {}, budget, {.pinned_mask = mask});
                    assert(false);
                } catch (const std::invalid_argument&) {}
            } else {
                auto sel = policy.plan(branches, p0, {}, budget, {.pinned_mask = mask});
                // Neither source nor destination may be a pinned slot!
                assert((mask & (1u << sel.source)) == 0);
                assert((mask & (1u << sel.destination)) == 0);
                assert(needed <= policy.limit(sel.destination));
            }
        }
    }

    // Matching slot is pinned -> must skip it and pick an unpinned slot with mem_pos == 0
    auto hit_pinned = policy.plan(branches, p0, {}, 1000, {.pinned_mask = 1u << 0});
    assert(hit_pinned.source != 0 && hit_pinned.destination != 0 && hit_pinned.mem_pos == 0);

    // Promotion: source is slot 2 (unpinned, matches p2), needed = 20000 > 16384:
    // - If slot 0 is pinned (mask=1), promote 2 -> 1!
    auto promo_to_1 = policy.plan(branches, p2, {}, 18000, {.pinned_mask = 1u << 0});
    assert(promo_to_1.source == 2 && promo_to_1.destination == 1 && promo_to_1.mem_pos == 2000);
    // - If slot 1 is pinned (mask=2), promote 2 -> 0!
    auto promo_to_0 = policy.plan(branches, p2, {}, 18000, {.pinned_mask = 1u << 1});
    assert(promo_to_0.source == 2 && promo_to_0.destination == 0 && promo_to_0.mem_pos == 2000);
    // - If slots 0 & 1 are both pinned (mask=3), promotion must fail cleanly!
    try {
        (void)policy.plan(branches, p2, {}, 18000, {.pinned_mask = (1u << 0) | (1u << 1)});
        assert(false);
    } catch (const std::invalid_argument&) {}

    // Reserved resume R <slot> succeeds for its own slot and recovers mem_pos
    auto res0 = policy.plan(branches, p0, {}, 1000, {.reserved_slot = 0});
    assert(res0.source == 0 && res0.destination == 0 && res0.mem_pos == 2000);
    auto res1 = policy.plan(branches, p1, {}, 1000, {.reserved_slot = 1});
    assert(res1.source == 1 && res1.destination == 1 && res1.mem_pos == 2000);

    // Invalid pin mask (>= 8) must throw
    try {
        (void)policy.plan(branches, p0, {}, 100, {.pinned_mask = 8});
        assert(false);
    } catch (const std::invalid_argument&) {}
}

int main() {
    const slot::Policy policy{65536, 32768};
    std::array<Branch, slot::count> branches;
    const std::vector<int> input{1, 2, 3, 4};
    auto expect = [&](int needed, int from, int to, CacheRequest request = {}) {
        auto result = policy.plan(branches, input, {}, needed - int(input.size()), request);
        assert(result.source == from && result.destination == to);
    };
    expect(16384, 2, 2);
    expect(16385, 0, 0);
    expect(16385, 1, 1, {.transient = true});
    assert(policy.new_chat(4096, 2048, false, 0, 0) == 0);
    assert(policy.new_chat(4096, 2048, false, 1024, 0) == 1);
    assert(policy.new_chat(4096, 2048, false, 20000, 18000) == 2);

    // A longer token match alone cannot beat a deeper committed checkpoint.
    branches[0] = {input, {}, {{1}}};
    branches[1] = {{1, 2, 3, 9}, {}, {{2}, {4}}};
    branches[2] = {input, {}, {{2}}};
    expect(10, 1, 1);
    expect(10, 0, 0, {.reserved_slot = 0});
    branches[2].points.push_back({3});
    expect(16384, 2, 2);
    expect(16385, 2, 1);
    expect(32769, 2, 0);
    branches[0] = {};
    expect(16385, 2, 0);
    for (int reserved : {2, 3}) {
        try {
            expect(16385, reserved, reserved, {.reserved_slot = reserved});
            assert(false);
        } catch (const std::invalid_argument&) {}
    }

    std::vector<int> resumed(2060, 42);
    resumed[2046] = 248068;
    resumed[2047] = 248069;
    CacheRequest request{.original_length = 2048, .boundary = 1200};
    assert(request.prompt_anchor(resumed) == 2047);
    resumed[1199] = 248045;
    assert(request.prompt_anchor(resumed) == 1200);
    assert(CacheRequest{}.prompt_anchor(resumed) == 2060);

    // A changed image can only reuse a checkpoint before its vision marker.
    const std::vector<int> prompt{1, 2, tok::vision_start, tok::image_pad, tok::vision_end};
    const ImageSpan image{1, 3, 2, 2, 0}, changed{2, 3, 2, 2, 0};
    branches = {};
    branches[2] = {prompt, {image}, {{2}, {5}}};
    const auto promoted = policy.plan(branches, prompt, {changed}, 20000, {});
    assert(promoted.source == 2 && promoted.destination == 0 && promoted.mem_pos == 2);
    const auto resumed_hit = policy.plan(branches, prompt, {image}, 10, {.reserved_slot = 2});
    assert(resumed_hit.mem_pos == 5);

    test_multimodal_prefix();
    test_pin_and_reserve_matrix();
    std::puts("Slot routing, multimodal prefix, promotion, PIN/R matrix and prompt anchors passed");
}
