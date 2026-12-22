#pragma once

#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>

namespace q4t {

// These hints belong to a single input frame, including a resumed generation.
struct CacheRequest {
    int reserved_slot = -1;
    int original_length = 0;
    int boundary = 0;
    bool transient = false;

    int prompt_anchor(const std::vector<int>& tokens) const {
        const int length = int(tokens.size());
        // Repairs and resumes share the same tool boundary.
        if (boundary > 0 && boundary < length && tokens[boundary - 1] == 248045)
            return boundary;

        // Exclude replayed output and the closing think token that Hermes
        // may replace when it renders the next turn.
        const int base = original_length > 0 && original_length <= length ? original_length : length;
        if (base >= 2048 && tokens[base - 2] == 248068 && tokens[base - 1] == 248069)
            return base - 1;
        return base;
    }
};

namespace slot {
constexpr int primary = 0, secondary = 1, short_chat = 2, vision = 3;
constexpr int text_count = vision;
constexpr int count = vision + 1;
constexpr bool is_text(int index) { return index >= 0 && index < text_count; }
constexpr std::array<size_t, count> snapshot_limits = {12, 6, 3, 3};

inline int common_prefix(const std::vector<int>& a, const std::vector<int>& b) {
    return int(std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first - a.begin());
}

// Only a checkpoint with matching tokens can restore the recurrent state.
// Ties go to the lower slot number, independently of which slot is active.
inline int best_match(const auto& branches, const std::vector<int>& tokens) {
    int selected = -1, longest = 0;
    for (int i = 0; i < text_count; ++i) {
        const auto& branch = branches[i];
        const int common = common_prefix(branch.prefix, tokens);
        for (auto it = branch.points.rbegin(); it != branch.points.rend(); ++it) {
            if (it->pos > common) continue;
            if (it->pos > longest) {
                selected = i;
                longest = it->pos;
            }
            break;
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

    // Keep titles and background work out of long conversations where possible.
    int new_chat(int needed, int length, bool transient, int main_size, int second_size) const {
        const int small = limit(short_chat);
        if (transient && needed <= limit(secondary))
            return needed <= small ? short_chat : secondary;
        if (needed <= small && (length <= 1024 || (main_size > small && second_size > small)))
            return short_chat;
        if (needed <= limit(secondary) && main_size && (!second_size || main_size >= length))
            return secondary;
        return primary;
    }

    struct Selection { int source, destination; };

    Selection select(const auto& branches, const std::vector<int>& tokens, int budget,
                     const CacheRequest& request) const {
        const int length = int(tokens.size());
        const int needed = length + budget;
        const int reserved = request.reserved_slot;
        if (reserved >= 0) {
            if (reserved >= text_count || needed > limit(reserved))
                throw std::invalid_argument("Invalid reserved slot");
            return {reserved, reserved};
        }

        const int main_size = int(branches[primary].prefix.size());
        int source = best_match(branches, tokens);
        if (source < 0)
            source = new_chat(needed, length, request.transient, main_size,
                              int(branches[secondary].prefix.size()));
        if (needed <= limit(source)) return {source, source};

        // Promote a growing conversation together with its committed pages.
        return {source, needed <= limit(secondary) && main_size ? secondary : primary};
    }
};
} // namespace slot
} // namespace q4t
