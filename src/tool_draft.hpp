#pragma once
#include "special_tokens.hpp"
#include <algorithm>
#include <vector>

namespace q4t {

// Reuse the structure of recent native tool calls as draft tokens only.
// No cross-request state. The target must score and accept every position.
class ToolDraft {
    static constexpr int kMaxScanBack = 32768;
    static constexpr int kMaxCallLen = 512;
    static constexpr size_t kMaxCachedCalls = 8;
    static constexpr int kMinMismatchPrefix = 6;
    static constexpr int kMaxMatchWindow = 16;
    static constexpr int kMinPartialMatch = 5;

    const std::vector<int>& prompt;
    const int base;
    struct Span { int first, last; };
    struct Match { int pos = 0, remaining = 0; };
    std::vector<Span> calls;
    int processed = 0, start = -1;
    bool in_think = false, scanned = false;

    inline int emitted_token(const std::vector<int>& output, int replay, int i) const {
        return i < replay ? prompt[base + i] : output[i - replay];
    }

    inline void advance_state(const std::vector<int>& output, int replay) {
        const int total = replay + int(output.size());
        for (; processed < total; ++processed) {
            const int token = emitted_token(output, replay, processed);
            if (in_think) {
                if (token == tok::think_close) in_think = false;
                continue;
            }
            if (token == tok::think_open) {
                in_think = true;
                start = -1;
                continue;
            }
            if (token == tok::tool_call_open) start = processed;
            if (token == tok::tool_call_close || token == tok::im_end) start = -1;
        }
    }

    inline void scan_history() {
        scanned = true;
        int last = -1;
        for (int i = base - 1; i >= std::max(0, base - kMaxScanBack); --i) {
            if (prompt[i] == tok::tool_call_close) {
                last = i + 1;
                if (last < base && prompt[last] == tok::im_end) ++last;
            } else if (prompt[i] == tok::tool_call_open && last > i) {
                if (last - i <= kMaxCallLen) calls.push_back({i, last});
                last = -1;
                if (calls.size() == kMaxCachedCalls) break;
            }
        }
    }

    inline Match find_best_match(const std::vector<int>& output, int replay, int length) const {
        int best = 0;
        Match result;
        const int window = std::min(length, kMaxMatchWindow);
        const int last_emitted = emitted_token(output, replay, processed - 1);
        for (auto [first, last] : calls) {
            for (int i = first; i + 1 < last; ++i) {
                // After a long match, the target may have changed one
                // argument token. Try resuming at the following position.
                const bool changed = prompt[i] != last_emitted;
                if (changed && length < kMinMismatchPrefix) continue;
                int n = 1;
                while (n < window && i - n >= first &&
                       prompt[i - n] == emitted_token(output, replay, processed - 1 - n)) {
                    ++n;
                }
                if (changed && n < kMinMismatchPrefix) continue;
                if (n < kMinPartialMatch && n != length) continue;
                const int score = 2 * n - int(changed);
                if (score > best) {
                    best = score;
                    result.pos = i + 1;
                    result.remaining = last - result.pos;
                }
            }
        }
        return best ? result : Match{};
    }

public:
    // BASE is the original prompt length. The remainder of a resume frame
    // belongs to the current output, never to the historical call catalog.
    explicit ToolDraft(const std::vector<int>& ids, int original_length = 0)
        : prompt(ids), base(original_length > 0 && original_length <= int(ids.size())
                            ? original_length : int(ids.size())),
          in_think(base > 0 && ids[base - 1] == tok::think_open) {}

    int propose(const std::vector<int>& output, std::vector<int>& draft, int cap) {
        const int replay = int(prompt.size()) - base;
        advance_state(output, replay);
        if (start < 0 || cap <= 1) return 0;
        const int length = processed - start;
        if (!scanned) scan_history();
        const Match match = find_best_match(output, replay, length);
        if (!match.remaining) return 0;
        const int count = std::min(cap - 1, match.remaining);
        std::copy_n(prompt.begin() + match.pos, count, draft.begin());
        return count;
    }
};

} // namespace q4t
