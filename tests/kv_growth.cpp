// clang++ -std=c++20 -O2 tests/kv_growth.cpp -o /tmp/kv_growth && /tmp/kv_growth
#include "../src/kv_growth.hpp"
#include <cassert>
#include <cstdio>
#include <initializer_list>

using namespace q4t::kv;

constexpr uint32_t main_limit = 524288;


static void sweep(uint32_t limit, uint32_t initial) {
    uint32_t cap = initial;
    uint32_t scores = 2048; // post-trim
    for (uint32_t n = 1; n <= limit; ++n) {
        const auto next = pages(cap, n, limit);
        const auto blocks = score_blocks(scores, n, limit);
        assert(next >= cap && blocks >= scores);
        assert(next * page_tokens >= n && next <= (limit + 255) / 256);
        assert(blocks >= n / 4 + 2 && blocks <= limit / 4 + 2);
        if (n > threshold) {
            assert(next * page_tokens - n < step_tokens);
            assert(blocks - (n / 4 + 2) < step_tokens / 4);
        }
        cap = next;
        scores = blocks;
    }
    // Rewinds must not truncate the retained prefix.
    assert(pages(cap, 1, limit) == cap);
    assert(score_blocks(scores, 1, limit) == scores);
}

int main() {
    static_assert(pages(0, 1, main_limit) == 1);
    static_assert(pages(32, 8192, main_limit) == 32);
    static_assert(pages(32, 8193, main_limit) == 64);
    static_assert(pages(465, 123027, main_limit) == 512);
    static_assert(pages(512, 131073, main_limit) == 768);
    static_assert(pages(768, 196609, main_limit) == 1024);
    static_assert(pages(0, 400000, main_limit) == 1792);
    static_assert(oversized(128, 8192) && !oversized(128, 8193));
    static_assert(oversized(2048, 1024) && !oversized(64, 32));
    static_assert(pages(32, main_limit, main_limit) == 2048);
    static_assert(score_blocks(32770, 131072, main_limit) == 32770);
    static_assert(score_blocks(32770, 131076, main_limit) == 49154);
    static_assert(score_blocks(49154, 196612, main_limit) == 65538);
    for (auto limit : {16384u, 131081u, 262144u, 327680u, main_limit})
        for (auto initial : {0u, 4u, 32u}) sweep(limit, initial);

    // Two independent SSD restores followed by interleaved turns.
    uint32_t main = 32, aux = 0;
    for (auto n : {108466, 108911, 117103, 131129, 191811, 216265, 218733, 229391})
        main = pages(main, n, main_limit);
    for (auto n : {59333, 108946, 112173, 118298, 131597, 191811, 213904, 219233})
        aux = pages(aux, n, main_limit);
    assert(main == 1024 && aux == 1024);
    std::puts("KV growth, score guards, rewind, slot limits and restore traces passed");
}
