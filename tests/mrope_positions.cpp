// Pure M-RoPE position tracker and ImageSpan parser tests. No Metal or model required.
#include "../src/mrope_positions.hpp"
#include <cassert>
#include <cstdio>
#include <vector>

using namespace q4t;

static void check_matches_full(const std::vector<int>& buf, const std::vector<ImageSpan>& spans, int total_len) {
    std::vector<int> expected(size_t(total_len) * 4, 0);
    MRopePositionTracker::fill_full(expected.data(), spans, total_len);
    for (int i = 0; i < total_len; ++i) {
        for (int k = 0; k < 4; ++k) {
            if (buf[size_t(i) * 4 + k] != expected[size_t(i) * 4 + k]) {
                fprintf(stderr, "M-RoPE mismatch at row %d col %d: got %d expected %d\n",
                        i, k, buf[size_t(i) * 4 + k], expected[size_t(i) * 4 + k]);
                assert(false);
            }
        }
    }
}

static void test_mrope_transitions() {
    constexpr int CAP = 70000;
    std::vector<int> buf(size_t(CAP) * 4, -999);
    MRopePositionTracker tracker;
    tracker.reset(buf.data(), CAP);

    // 1. text -> text is O(1) no-op
    assert(!tracker.rebuild(buf.data(), {}, 1000));
    assert(!tracker.rebuild(buf.data(), {}, 50000));
    check_matches_full(buf, {}, 50000);

    // 2. 64k long vision -> 2k short text -> 40k long text (stale-row leak regression!)
    const std::vector<ImageSpan> vis_a = {
        ImageSpan{0x1111ULL, 100, 16, 16, 0},   // 64 tokens, span=8, delta=56
        ImageSpan{0x2222ULL, 10000, 20, 12, 0}, // 60 tokens, span=10, delta=50
    };
    assert(tracker.rebuild(buf.data(), vis_a, 65536));
    assert(tracker.dirty_end == 65536 && tracker.covered_len == 65536);
    check_matches_full(buf, vis_a, 65536);

    // Same layout, smaller total_len -> O(1) skip
    assert(!tracker.rebuild(buf.data(), vis_a, 32000));
    check_matches_full(buf, vis_a, 32000);

    // Same layout, expanding budget: 65536 -> 69000 (incremental tail extension)
    assert(tracker.rebuild(buf.data(), vis_a, 69000));
    assert(tracker.covered_len == 69000 && tracker.dirty_end == 69000);
    check_matches_full(buf, vis_a, 69000);

    // Vision -> 2k short text: restores [0, 69000) to identity in one pass
    assert(tracker.rebuild(buf.data(), {}, 2048));
    assert(tracker.dirty_end == 0 && tracker.active_spans.empty());
    check_matches_full(buf, {}, 2048);

    // 2k short text -> 40k long text: O(1) skip, and [2k, 40k) MUST be clean identity!
    assert(!tracker.rebuild(buf.data(), {}, 40960));
    check_matches_full(buf, {}, 40960);
    check_matches_full(buf, {}, CAP);

    // 3. Vision A (64k) -> Vision B (2k) -> Vision B (40k) -> Text (50k)
    const std::vector<ImageSpan> vis_b = {
        ImageSpan{0x3333ULL, 50, 8, 12, 0}, // 24 tokens, span=6, delta=18
    };
    assert(tracker.rebuild(buf.data(), vis_a, 64000));
    check_matches_full(buf, vis_a, 64000);

    assert(tracker.rebuild(buf.data(), vis_b, 2048));
    assert(tracker.dirty_end == 64000 && tracker.covered_len == 2048);
    check_matches_full(buf, vis_b, 2048);

    // Extending Vision B from 2048 to 40960 overwrites stale Vision A rows cleanly
    assert(tracker.rebuild(buf.data(), vis_b, 40960));
    assert(tracker.covered_len == 40960 && tracker.dirty_end == 64000);
    check_matches_full(buf, vis_b, 40960);

    assert(tracker.rebuild(buf.data(), {}, 50000));
    assert(tracker.dirty_end == 0);
    check_matches_full(buf, {}, 50000);
    check_matches_full(buf, {}, CAP);
}

static void test_parse_image_spans() {
    VisionImageInput img1{0xabcULL, 1, 4, 6, std::vector<uint8_t>(24 * 768, 0)}; // 6 tokens
    VisionImageInput img2{0xdefULL, 1, 2, 4, {}};  // 2 tokens, metadata-only (0 bytes)

    std::vector<int> tokens = {10, 248053, 248056, 248056, 248056, 248056, 248056, 248056,
                               248054, 99, 248053, 248056, 248056, 248054, 42};
    auto spans = parse_image_spans(tokens, {img1, img2}, 1024);
    assert(spans.size() == 2);
    assert(spans[0] == (ImageSpan{0xabcULL, 2, 4, 6, 0}));
    assert(spans[0].token_count() == 6 && spans[0].end() == 8);
    assert(spans[0].mrope_span() == 3 && spans[0].mrope_delta() == 3);
    assert(spans[1] == (ImageSpan{0xdefULL, 11, 2, 4, 0}));
    assert(spans[1].token_count() == 2 && spans[1].end() == 13);

    // Pure text allows empty images even if literal 248056 appears
    assert(parse_image_spans(tokens, {}, 1024).empty());

    // Error cases throw std::invalid_argument
    auto must_fail = [&](const std::vector<int>& toks, const std::vector<VisionImageInput>& imgs) {
        try {
            (void)parse_image_spans(toks, imgs, 1024);
            assert(false);
        } catch (const std::invalid_argument&) {}
    };

    // Extra stray 248056
    auto stray = tokens;
    stray.push_back(248056);
    must_fail(stray, {img1, img2});

    // Non-contiguous pad
    auto split = tokens;
    split[4] = 999;
    split.push_back(248056);
    must_fail(split, {img1, img2});

    // Zero hash
    auto bad_hash = img1;
    bad_hash.hash = 0;
    must_fail(tokens, {bad_hash, img2});

    // Odd grid dimension
    auto bad_grid = img1;
    bad_grid.grid_h = 3;
    must_fail(tokens, {bad_grid, img2});

    // Bad non-empty patch length
    auto bad_patch = img1;
    bad_patch.patches_u8.pop_back();
    must_fail(tokens, {bad_patch, img2});

    // Too many images (> kMaxImagesPerRequest)
    std::vector<VisionImageInput> too_many(kMaxImagesPerRequest + 1, img2);
    must_fail(tokens, too_many);
}

int main() {
    test_mrope_transitions();
    test_parse_image_spans();
    std::puts("M-RoPE position tracker transitions and ImageSpan parsing passed");
}
