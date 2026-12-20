#pragma once
#include <algorithm>
#include <vector>

namespace q4t {

// Reuse the structure of recent native tool calls as draft tokens only.
// No cross-request state. The target must score and accept every position.
class ToolDraft {
    static constexpr int open = 248058, close = 248059, end = 248046;
    static constexpr int think_open = 248068, think_close = 248069;
    const std::vector<int>& prompt;
    const int base;
    struct Span { int first, last; };
    std::vector<Span> calls;
    int processed = 0, start = -1;
    bool in_think = false, scanned = false;

public:
    // BASE is the original prompt length. The remainder of a resume frame
    // belongs to the current output, never to the historical call catalog.
    explicit ToolDraft(const std::vector<int>& ids, int original_length = 0)
        : prompt(ids), base(original_length > 0 && original_length <= int(ids.size())
                            ? original_length : int(ids.size())),
          in_think(base > 0 && ids[base - 1] == think_open) {}

    int propose(const std::vector<int>& output, std::vector<int>& draft, int cap) {
        const int replay = int(prompt.size()) - base;
        auto emitted = [&](int i) { return i < replay ? prompt[base + i] : output[i - replay]; };
        for (; processed < replay + int(output.size()); ++processed) {
            int token = emitted(processed);
            if (in_think) {
                if (token == think_close) in_think = false;
                continue;
            }
            if (token == think_open) {
                in_think = true;
                start = -1;
                continue;
            }
            if (token == open) start = processed;
            if (token == close || token == end) start = -1;
        }
        if (start < 0 || cap <= 1) return 0;
        int length = processed - start;
        if (!scanned) {
            scanned = true;
            int last = -1;
            for (int i = base - 1; i >= std::max(0, base - 32768); --i) {
                if (prompt[i] == close) {
                    last = i + 1;
                    if (last < base && prompt[last] == end) ++last;
                } else if (prompt[i] == open && last > i) {
                    if (last - i <= 512) calls.push_back({i, last});
                    last = -1;
                    if (calls.size() == 8) break;
                }
            }
        }
        int best = 0, pos = 0, remaining = 0;
        for (auto [first, last] : calls) {
            for (int i = first; i + 1 < last; ++i) {
                // After a long match, the target may have changed one
                // argument token. Try resuming at the following position.
                bool changed = prompt[i] != emitted(processed - 1);
                if (changed && length < 6) continue;
                int n = 1;
                while (n < std::min(length, 16) && i-n >= first &&
                       prompt[i-n] == emitted(processed-1-n)) ++n;
                if (changed && n < 6) continue;
                if (n < 5 && n != length) continue;
                int score = 2 * n - int(changed);
                if (score > best) {
                    best = score;
                    pos = i + 1;
                    remaining = last - pos;
                }
            }
        }
        if (!best) return 0;
        int count = std::min(cap - 1, remaining);
        std::copy_n(prompt.begin() + pos, count, draft.begin());
        return count;
    }
};

} // namespace q4t
