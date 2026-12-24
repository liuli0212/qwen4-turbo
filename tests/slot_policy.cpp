// Pure routing, multimodal prefix, JOB/HOLD and reclaim candidate tests. No Metal device or model required.
#include "../src/slot_policy.hpp"
#include <cassert>
#include <cstdio>

using namespace q4t;

struct Point { int pos; bool turn_boundary = false; };
struct Branch {
    std::vector<int> prefix;
    std::vector<ImageSpan> images;
    std::vector<Point> points;
    bool transient = false;
    uint64_t last_used = 0;
    uint64_t owner_id = 0;
    double last_used_sec = -1.0;
    double reclaim_retry_sec = 0.0;

    bool has_resident_memory() const {
        return !prefix.empty() || !points.empty();
    }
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

static void test_routing() {
    std::array<Branch, slot::count> branches;
    const std::vector<int> input{1, 2, 3, 4};
    auto select = [&](CacheRequest request = {}) {
        return slot::plan(branches, input, {}, request);
    };
    assert(select().index == 0);
    branches[0].prefix.resize(30000, 5);
    assert(select().index == 1);
    branches[1].prefix.resize(35000, 6);
    assert(select().index == 2);
    branches[2].prefix.resize(32, 7);
    branches[2].last_used = 10;
    assert(select().index == 2); // a recent title is cheaper than either long context
    branches[1].transient = true;
    assert(select().index == 1);
    branches[1].points.push_back({10000, true});
    assert(select().index == 2); // a transient fork still has a parent
    branches[2].prefix.resize(50000, 7);
    branches[0].last_used = 9;
    assert(select().index == 1); // oldest of three long conversations

    // Compare checkpoint depths, not just raw prefix lengths.
    branches[0] = {input, {}, {{1}}, false, 0, 10};
    branches[1] = {{1, 2, 3, 9}, {}, {{2}, {4}}, false, 0, 20};
    branches[2] = {input, {}, {{3}}, false, 0, 30};
    const std::array<uint64_t, slot::count> ids{10, 20, 30};
    for (uint32_t mask = 0; mask < 7; ++mask) {
        std::vector<uint64_t> holds;
        for (int i = 0; i < slot::count; ++i)
            if (mask & (1u << i)) holds.push_back(ids[i]);
        auto sel = select({.held_job_ids = holds});
        int expected = !(mask & 4) ? 2 : !(mask & 2) ? 1 : 0;
        assert(sel.index == expected && sel.mem_pos == expected + 1);
        for (int i = 0; i < slot::count; ++i) branches[i].prefix[0] = 8;
        auto miss = select({.held_job_ids = holds});
        assert(!(mask & (1u << miss.index)) && !miss.mem_pos);
        for (auto& b : branches) b.prefix[0] = 1;
    }

    // Resume an existing job in place, ignoring deeper matches in other slots.
    for (int i = 0; i < slot::count; ++i) {
        auto res = select({.job_id = ids[i]});
        assert(res.index == i && res.mem_pos == i + 1);
    }
    // After a process restart (all owner_id == 0), a known job_id falls back cleanly.
    for (auto& b : branches) b.owner_id = 0;
    auto restarted = select({.job_id = 20});
    assert(restarted.index == 2 && restarted.mem_pos == 3);

    branches[0].owner_id = 10;
    branches[1].owner_id = 20;
    branches[2].owner_id = 30;
    for (auto req : {
             CacheRequest{.held_job_ids = {10, 20, 30}},
             CacheRequest{.held_job_ids = {0}},
             CacheRequest{.held_job_ids = {10, 10}},
             CacheRequest{.held_job_ids = {10, 20, 30, 40}},
             CacheRequest{.job_id = 10, .held_job_ids = {10}},
         }) {
        try {
            select(req);
            assert(false);
        } catch (const std::invalid_argument&) {}
    }
}

static void test_reclaim_candidate() {
    std::array<Branch, slot::count> branches;
    const std::vector<int> data{1, 2, 3};
    branches[0] = {data, {}, {{3}}, false, 0, 0, 100.0, 0.0};
    branches[1] = {data, {}, {{3}}, false, 0, 0, 200.0, 0.0};
    // Slot 2 has no resident memory even though its timestamp is old.
    branches[2] = {{}, {}, {}, false, 0, 0, 10.0, 0.0};

    // Active slot 1; oldest eligible is slot 0 (idle 1800s at now=1900).
    assert(slot::pick_reclaim_candidate(branches, 1, 1899.0, 1800.0) == -1);
    assert(slot::pick_reclaim_candidate(branches, 1, 1900.0, 1800.0) == 0);
    // Active slot 0 cannot reclaim itself; slot 1 is only idle for 1700s at now=1900.
    assert(slot::pick_reclaim_candidate(branches, 0, 1900.0, 1800.0) == -1);
    assert(slot::pick_reclaim_candidate(branches, 0, 2000.0, 1800.0) == 1);
    // Cooldown after a deferred reclaim attempt skips slot 0 until retry deadline.
    branches[0].reclaim_retry_sec = 2200.0;
    assert(slot::pick_reclaim_candidate(branches, 1, 2199.0, 1800.0) == -1);
    assert(slot::pick_reclaim_candidate(branches, 1, 2200.0, 1800.0) == 0);
    // Immediate reclaim (min_idle_sec == 0) works; negative disables.
    branches[0].reclaim_retry_sec = 0.0;
    assert(slot::pick_reclaim_candidate(branches, 1, 100.0, 0.0) == 0);
    assert(slot::pick_reclaim_candidate(branches, 1, 10000.0, -1.0) == -1);
    assert(slot::pick_reclaim_candidate(branches, 3, 10000.0, 0.0) == -1);
    // Both resident: picks the oldest inactive slot.
    branches[2] = {data, {}, {{3}}, false, 0, 0, 50.0, 0.0};
    assert(slot::pick_reclaim_candidate(branches, 1, 1900.0, 1800.0) == 2);
}

int main() {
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
    std::array<Branch, slot::count> branches;
    branches[2] = {prompt, {image}, {{2}, {5}}, false, 0, 77};
    const auto partial = slot::plan(branches, prompt, {changed}, {});
    assert(partial.index == 2 && partial.mem_pos == 2);
    const auto resumed_hit = slot::plan(branches, prompt, {image}, {.job_id = 77});
    assert(resumed_hit.mem_pos == 5);

    test_multimodal_prefix();
    test_routing();
    test_reclaim_candidate();
    std::puts("Slot routing, multimodal prefix, eviction, JOB/HOLD matrix, reclaim and prompt anchors passed");
}
