#pragma once

#include "special_tokens.hpp"
#include "vision.hpp"
#include <algorithm>
#include <array>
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
constexpr int primary = 0, secondary = 1, short_chat = 2;
constexpr int count = 3;
constexpr uint32_t all_slots_mask = (1u << count) - 1u;
constexpr bool is_valid(int index) { return index >= 0 && index < count; }
constexpr std::array<size_t, count> snapshot_limits = {12, 6, 3};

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
    const int common = common_multimodal_prefix(branch.prefix, branch.images, tokens, images);
    for (auto it = branch.points.rbegin(); it != branch.points.rend(); ++it) {
        if (it->pos <= common) return it->pos;
    }
    return 0;
}

// Only a checkpoint with matching tokens and images can restore the recurrent state.
// Ties go to the lower slot number, independently of which slot is active.
inline int best_match(const auto& branches, const std::vector<int>& tokens,
                      const std::vector<ImageSpan>& images = {},
                      uint32_t pinned_mask = 0) {
    int selected = -1, longest = 0;
    for (int i = 0; i < count; ++i) {
        if (pinned_mask & (1u << i)) continue;
        const int pos = reusable_checkpoint(branches[i], tokens, images);
        if (pos > longest) {
            selected = i;
            longest = pos;
        }
    }
    return selected;
}

struct Policy {
    int capacity, secondary_limit;

    int limit(int index) const {
        if (index == short_chat) return std::min(capacity, 16384);
        if (index == secondary) return std::min(capacity, secondary_limit);
        return capacity;
    }

    bool eligible(int index, int needed, uint32_t pinned_mask) const {
        return is_valid(index) && !(pinned_mask & (1u << index)) && needed <= limit(index);
    }

    // Keep titles and background work out of long conversations where possible.
    int new_chat(int needed, int length, bool transient, int main_size, int second_size,
                 uint32_t pinned_mask = 0) const {
        const int small = limit(short_chat);
        if (transient) {
            if (needed <= small && eligible(short_chat, needed, pinned_mask))
                return short_chat;
            if (needed <= limit(secondary) && eligible(secondary, needed, pinned_mask))
                return secondary;
        }
        if (eligible(short_chat, needed, pinned_mask) &&
            (length <= 1024 || (main_size > small && second_size > small)))
            return short_chat;
        if (eligible(secondary, needed, pinned_mask) &&
            main_size && (!second_size || main_size >= length))
            return secondary;
        if (eligible(primary, needed, pinned_mask))
            return primary;
        // Fallback when preferred slot is pinned: pick the best fitting unpinned slot.
        if (eligible(short_chat, needed, pinned_mask) &&
            (second_size > 0 || !eligible(secondary, needed, pinned_mask)))
            return short_chat;
        if (eligible(secondary, needed, pinned_mask))
            return secondary;
        if (eligible(short_chat, needed, pinned_mask))
            return short_chat;
        return -1;
    }

    struct Selection {
        int source = -1;
        int destination = -1;
        int mem_pos = 0;
    };

    // Side-effect-free slot planning for two-phase commit.
    Selection plan(const auto& branches, const std::vector<int>& tokens,
                   const std::vector<ImageSpan>& images, int budget,
                   const CacheRequest& request) const {
        if (request.pinned_mask & ~all_slots_mask)
            throw std::invalid_argument("Invalid pin mask");
        const int length = int(tokens.size());
        const int needed = length + budget;
        const int reserved = request.reserved_slot;
        if (reserved >= 0) {
            if (!is_valid(reserved) || needed > limit(reserved))
                throw std::invalid_argument("Invalid reserved slot");
            const int mem_pos = reusable_checkpoint(branches[reserved], tokens, images);
            return {reserved, reserved, mem_pos};
        }

        const uint32_t pinned = request.pinned_mask;
        const int main_size = int(branches[primary].prefix.size());
        const int second_size = int(branches[secondary].prefix.size());
        int source = best_match(branches, tokens, images, pinned);
        int mem_pos = 0;
        if (source >= 0) {
            mem_pos = reusable_checkpoint(branches[source], tokens, images);
        } else {
            source = new_chat(needed, length, request.transient, main_size, second_size, pinned);
            if (source < 0)
                throw std::invalid_argument("No eligible unpinned slot");
        }
        if (eligible(source, needed, pinned)) return {source, source, mem_pos};

        // Promote a growing conversation together with its committed pages.
        if (eligible(secondary, needed, pinned) && (main_size || !eligible(primary, needed, pinned)))
            return {source, secondary, mem_pos};
        if (eligible(primary, needed, pinned))
            return {source, primary, mem_pos};
        throw std::invalid_argument("No eligible unpinned slot for promotion");
    }

    Selection select(const auto& branches, const std::vector<int>& tokens,
                     const std::vector<ImageSpan>& images, int budget,
                     const CacheRequest& request) const {
        return plan(branches, tokens, images, budget, request);
    }

    Selection select(const auto& branches, const std::vector<int>& tokens, int budget,
                     const CacheRequest& request) const {
        static const std::vector<ImageSpan> empty_images;
        return plan(branches, tokens, empty_images, budget, request);
    }
};
} // namespace slot
} // namespace q4t
