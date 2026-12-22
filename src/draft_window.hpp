#pragma once

#include <algorithm>
#include <cstdint>

namespace q4t {

// One ring of draft KV per slot. A rewind changes the logical end but cannot
// recover rows overwritten by a later write to the same physical ring.
class DraftWindow {
public:
    static constexpr int capacity = 2048;
    static constexpr int history = capacity - 1; // reserve the anchor row

    void reset(uint64_t branch = 0, int start = 0) {
        uid = branch;
        first = end = high_water = start;
    }

    int position() const { return end; }

    // Return the first row to refill, or -1 if the whole tail must be loaded.
    int resume_from(uint64_t branch, int target_valid, int position) const {
        const int needed = std::max(0, position - history);
        const int synced = std::min(end, target_valid);
        if (uid != branch || first > needed || synced < needed || synced <= 0 || synced > position)
            return -1;
        return synced;
    }

    void rewind(int synced) { end = synced; }

    void commit(int start, int count) {
        if (start > end) reset(uid, start); // oversized capture skipped older rows
        end = start + count;
        high_water = std::max(high_water, end);
        first = std::max(first, high_water - capacity);
    }

private:
    uint64_t uid = 0;
    int first = 0, end = 0, high_water = 0;
};

} // namespace q4t
