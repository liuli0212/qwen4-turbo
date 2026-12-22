#pragma once

#include "vision.hpp"
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace q4t {

// Pure-CPU validation & extraction of contiguous <|image_pad|> (248056) spans.
// Throws std::invalid_argument before any slot state is modified.
inline std::vector<ImageSpan> parse_image_spans(
    const std::vector<int>& tokens,
    const std::vector<VisionImageInput>& images,
    int max_seq_len) {
    if (tokens.empty() || tokens.size() > size_t(max_seq_len))
        throw std::invalid_argument("Empty input or sequence exceeds --max-seq");
    if (images.size() > kMaxImagesPerRequest)
        throw std::invalid_argument("Too many images in request");
    if (images.empty()) return {};

    for (const auto& img : images) {
        if (!img.hash || img.grid_t != 1u ||
            img.grid_h < 2u || img.grid_h > 512u || (img.grid_h % 2u) != 0 ||
            img.grid_w < 2u || img.grid_w > 512u || (img.grid_w % 2u) != 0)
            throw std::invalid_argument("Invalid vision image metadata");
        const size_t n_patches = size_t(img.grid_h) * img.grid_w;
        if (!img.patches_u8.empty() && img.patches_u8.size() != n_patches * 768u)
            throw std::invalid_argument("Invalid vision patch buffer size");
    }

    std::vector<ImageSpan> spans;
    spans.reserve(images.size());
    size_t i = 0;
    const size_t n = tokens.size();
    for (const auto& img : images) {
        while (i < n && tokens[i] != 248056) ++i;
        if (i >= n) throw std::invalid_argument("Image pad count mismatch");
        const uint32_t start = uint32_t(i);
        const uint32_t count = img.num_llm_tokens();
        if (i + count > n) throw std::invalid_argument("Bad image placement");
        for (uint32_t k = 0; k < count; ++k) {
            if (tokens[i + k] != 248056) throw std::invalid_argument("Bad image placement");
        }
        spans.push_back(ImageSpan{img.hash, start, img.grid_h, img.grid_w, 0});
        i += count;
    }
    while (i < n) {
        if (tokens[i] == 248056) throw std::invalid_argument("Image pad count mismatch");
        ++i;
    }
    return spans;
}

// Tracks the M-RoPE [capacity, 4] position buffer with zero stale-row leakage.
// Invariants:
//   - Rows [0, covered_len) exactly match `active_spans`.
//   - Every row i >= dirty_end is guaranteed to be identity (i, i, i, 0).
struct MRopePositionTracker {
    std::vector<ImageSpan> active_spans;
    int capacity = 0;
    int covered_len = 0;
    int dirty_end = 0;

    static void fill_identity(int* buf, int from, int to) {
        for (int i = from; i < to; ++i) {
            buf[4 * i + 0] = i;
            buf[4 * i + 1] = i;
            buf[4 * i + 2] = i;
            buf[4 * i + 3] = 0;
        }
    }

    static void fill_full(int* buf, const std::vector<ImageSpan>& spans, int total_len) {
        int i = 0, next = 0;
        for (const auto& s : spans) {
            const int start = int(s.start);
            while (i < start && i < total_len) {
                buf[4 * i + 0] = next;
                buf[4 * i + 1] = next;
                buf[4 * i + 2] = next;
                buf[4 * i + 3] = 0;
                ++next;
                ++i;
            }
            const int h = int(s.grid_h / 2u);
            const int w = int(s.grid_w / 2u);
            for (int r = 0; r < h; ++r) {
                for (int c = 0; c < w; ++c) {
                    if (i >= total_len) break;
                    buf[4 * i + 0] = next;
                    buf[4 * i + 1] = next + r;
                    buf[4 * i + 2] = next + c;
                    buf[4 * i + 3] = 0;
                    ++i;
                }
            }
            next += std::max(h, w);
        }
        while (i < total_len) {
            buf[4 * i + 0] = next;
            buf[4 * i + 1] = next;
            buf[4 * i + 2] = next;
            buf[4 * i + 3] = 0;
            ++next;
            ++i;
        }
    }

    void reset(int* buf, int cap) {
        fill_identity(buf, 0, cap);
        active_spans.clear();
        capacity = cap;
        covered_len = cap;
        dirty_end = 0;
    }

    // Returns true if any rows in `buf` were modified.
    bool rebuild(int* buf, const std::vector<ImageSpan>& spans, int total_len) {
        total_len = std::clamp(total_len, 0, capacity);

        // 1. text -> text: identity table is already clean across [0, capacity).
        if (spans.empty() && active_spans.empty())
            return false;

        // 2. vision -> text: restore [0, dirty_end) to identity in one pass.
        if (spans.empty()) {
            fill_identity(buf, 0, dirty_end);
            active_spans.clear();
            dirty_end = 0;
            covered_len = capacity;
            return true;
        }

        // 3. Same image layout: skip if already covered, or extend tail incrementally.
        if (spans == active_spans) {
            if (total_len <= covered_len)
                return false;
            if (covered_len < int(spans.back().end())) {
                fill_full(buf, spans, total_len);
            } else {
                int64_t delta_sum = 0;
                for (const auto& s : spans) delta_sum += s.mrope_delta();
                int next = int(int64_t(covered_len) - delta_sum);
                for (int i = covered_len; i < total_len; ++i) {
                    buf[4 * i + 0] = next;
                    buf[4 * i + 1] = next;
                    buf[4 * i + 2] = next;
                    buf[4 * i + 3] = 0;
                    ++next;
                }
            }
            covered_len = total_len;
            dirty_end = std::max(dirty_end, total_len);
            return true;
        }

        // 4. Changed image layout: rebuild [0, total_len) from scratch.
        fill_full(buf, spans, total_len);
        active_spans = spans;
        covered_len = total_len;
        dirty_end = std::max(dirty_end, total_len);
        return true;
    }
};

} // namespace q4t
