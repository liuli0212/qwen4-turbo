#pragma once

#include <algorithm>
#include <cstdint>

namespace q4t::kv {
constexpr uint32_t page_tokens = 256;
constexpr uint32_t step_tokens = 64 * 1024;
constexpr uint32_t threshold = 2 * step_tokens;

// Only on a full miss. A rewind must retain all pages covering its prefix.
constexpr bool oversized(uint32_t allocated_pages, uint32_t tokens) {
    const uint32_t allocated = allocated_pages * page_tokens;
    return allocated >= 32768 && tokens <= allocated / 4;
}

// Only grow. A restore may jump directly to an arbitrary prefix length.
// Keep small allocations geometric, then round up on a fixed token grid.
constexpr uint32_t capacity(uint32_t current, uint32_t required, uint32_t limit,
                            uint32_t step) {
    if (required <= current) return current;
    const uint32_t target = required <= 2 * step
        ? std::min(2 * step, std::max(required, current * 2))
        : ((required + step - 1) / step) * step;
    return std::min(target, limit);
}

constexpr uint32_t pages(uint32_t current, uint32_t tokens, uint32_t limit) {
    const auto ceil_pages = [](uint32_t n) { return (n + page_tokens - 1) / page_tokens; };
    return capacity(current, std::max(1u, ceil_pages(tokens)), ceil_pages(limit),
                    step_tokens / page_tokens);
}

constexpr uint32_t score_blocks(uint32_t current, uint32_t tokens, uint32_t limit) {
    // Each score covers four tokens. Keep both guard entries outside rounding.
    constexpr uint32_t guard = 2;
    if (current >= tokens / 4 + guard) return current;
    return capacity(current > guard ? current - guard : 0, tokens / 4, limit / 4,
                    step_tokens / 4) + guard;
}
} // namespace q4t::kv
