#pragma once

#include "special_tokens.hpp"
#include "vision.hpp"
#include <algorithm>
#include <array>
#include <tuple>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace q4t {

// These hints belong to a single input frame, including a resumed generation.
struct CacheRequest {
    int reserved_slot = -1;
    uint32_t pinned_mask = 0;
    int original_length = 0;
    int boundary = 0;
    bool transient = false;

    int prompt_anchor(const std::vector<int>& tokens) const {
        const int length = int(tokens.size());
        // Repairs and resumes share the same tool boundary.
        if (boundary > 0 && boundary < length && tokens[boundary - 1] == tok::im_start)
            return boundary;

        // Exclude replayed output and the closing think token that Hermes
        // may replace when it renders the next turn.
        const int base = original_length > 0 && original_length <= length ? original_length : length;
        if (base >= 2048 && tokens[base - 2] == tok::think_open && tokens[base - 1] == tok::think_close)
            return base - 1;
        return base;
    }
};

namespace slot {
constexpr int count = 3;
constexpr uint32_t all_slots_mask = (1u << count) - 1u;
constexpr bool is_valid(int index) { return index >= 0 && index < count; }
constexpr size_t snapshot_limit = 7;
constexpr int prefix_interval = 16384;

inline bool in_any_span(const std::vector<ImageSpan>& spans, int pos) {
    for (const auto& s : spans) {
        if (int(s.start) >= pos) break;
        if (pos < int(s.end())) return true;
    }
    return false;
}

inline std::vector<ImageSpan> spans_before(const std::vector<ImageSpan>& spans, int pos) {
    std::vector<ImageSpan> out;
    for (const auto& s : spans) {
        if (int(s.end()) <= pos) out.push_back(s);
        else break;
    }
    return out;
}

inline int common_multimodal_prefix(
    const std::vector<int>& tok_a, const std::vector<ImageSpan>& img_a,
    const std::vector<int>& tok_b, const std::vector<ImageSpan>& img_b) {
    int common = int(std::mismatch(tok_a.begin(), tok_a.end(),
                                   tok_b.begin(), tok_b.end()).first - tok_a.begin());

    size_t i = 0;
    while (i < img_a.size() && i < img_b.size()) {
        const auto& a = img_a[i];
        const auto& b = img_b[i];
        if (int(a.start) >= common && int(b.start) >= common) break;
        if (a != b) {
            common = std::min(common, int(std::min(a.start, b.start)));
            break;
        }
        if (int(a.end()) > common) {
            common = int(a.start);
            break;
        }
        ++i;
    }
    if (i < img_a.size() && int(img_a[i].start) < common)
        common = std::min(common, int(img_a[i].start));
    if (i < img_b.size() && int(img_b[i].start) < common)
        common = std::min(common, int(img_b[i].start));

    if (common > 0 && tok_a[common - 1] == tok::vision_start &&
        ((i < img_a.size() && int(img_a[i].start) == common) ||
         (i < img_b.size() && int(img_b[i].start) == common))) {
        --common;
    }
    return common;
}

inline int reusable_checkpoint(const auto& branch, const std::vector<int>& tokens,
                               const std::vector<ImageSpan>& images = {}) {
    if (branch.points.empty()) return 0;
    const int common = common_multimodal_prefix(branch.prefix, branch.images, tokens, images);
    for (auto it = branch.points.rbegin(); it != branch.points.rend(); ++it) {
        if (it->pos <= common) return it->pos;
    }
    return 0;
}

// A transient fork can still hold a committed parent. Only pure scratch
// work is cheaper to lose than a short conversation.
inline auto eviction_rank(const auto& branch) {
    const bool scratch = branch.transient && std::none_of(
        branch.points.begin(), branch.points.end(), [](const auto& p) { return p.turn_boundary; });
    const size_t n = branch.prefix.size();
    enum Cost { empty, temporary, title, short_prompt, long_prompt };
    Cost cost = long_prompt;
    if (!n) cost = empty;
    else if (scratch) cost = temporary;
    else if (n <= 1024) cost = title;
    else if (n < prefix_interval) cost = short_prompt;
    return std::tuple{cost, branch.last_used};
}

struct Selection {
    int index = -1;
    int mem_pos = 0;
};

// All slots have the same capacity. Resume in place, otherwise prefer the
// deepest usable checkpoint and consult eviction cost only on a miss.
inline Selection plan(const auto& branches, const std::vector<int>& tokens,
                      const std::vector<ImageSpan>& images, const CacheRequest& request) {
    if (request.pinned_mask & ~all_slots_mask)
        throw std::invalid_argument("Invalid pin mask");
    if (request.reserved_slot >= 0) {
        const int i = request.reserved_slot;
        if (!is_valid(i) || request.pinned_mask)
            throw std::invalid_argument("Invalid reserved slot");
        return {i, reusable_checkpoint(branches[i], tokens, images)};
    }

    Selection best;
    for (int i = 0; i < count; ++i) {
        if (request.pinned_mask & (1u << i)) continue;
        const int pos = reusable_checkpoint(branches[i], tokens, images);
        if (pos > best.mem_pos || best.index < 0 ||
            (!best.mem_pos && eviction_rank(branches[i]) < eviction_rank(branches[best.index])))
            best = {i, pos};
    }
    if (best.index < 0) throw std::invalid_argument("No unpinned slot");
    return best;
}
} // namespace slot
} // namespace q4t
