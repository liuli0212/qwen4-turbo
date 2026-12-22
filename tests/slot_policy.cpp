// Pure routing and boundary tests. No Metal device or model required.
#include "../src/slot_policy.hpp"
#include <cassert>
#include <cstdio>

using namespace q4t;

struct Point { int pos; };
struct Branch {
    std::vector<int> prefix;
    std::vector<Point> points;
};

int main() {
    const slot::Policy policy{65536, 32768};
    std::array<Branch, slot::text_count> branches;
    const std::vector<int> input{1, 2, 3, 4};
    auto expect = [&](int needed, int from, int to, CacheRequest request = {}) {
        auto result = policy.select(branches, input, needed - int(input.size()), request);
        assert(result.source == from && result.destination == to);
    };
    expect(16384, 2, 2);
    expect(16385, 0, 0);
    expect(16385, 1, 1, {.transient = true});
    assert(policy.new_chat(4096, 2048, false, 0, 0) == 0);
    assert(policy.new_chat(4096, 2048, false, 1024, 0) == 1);
    assert(policy.new_chat(4096, 2048, false, 20000, 18000) == 2);

    // A longer token match alone cannot beat a deeper committed checkpoint.
    branches[0] = {input, {{1}}};
    branches[1] = {{1, 2, 3, 9}, {{2}, {4}}};
    branches[2] = {input, {{2}}};
    expect(10, 1, 1);
    expect(10, 0, 0, {.reserved_slot = 0});
    branches[2].points.push_back({3});
    expect(16384, 2, 2);
    expect(16385, 2, 1);
    expect(32769, 2, 0);
    branches[0] = {};
    expect(16385, 2, 0);
    for (int reserved : {2, 3}) {
        try {
            expect(16385, reserved, reserved, {.reserved_slot = reserved});
            assert(false);
        } catch (const std::invalid_argument&) {}
    }

    std::vector<int> resumed(2060, 42);
    resumed[2046] = 248068;
    resumed[2047] = 248069;
    CacheRequest request{.original_length = 2048, .boundary = 1200};
    assert(request.prompt_anchor(resumed) == 2047);
    resumed[1199] = 248045;
    assert(request.prompt_anchor(resumed) == 1200);
    assert(CacheRequest{}.prompt_anchor(resumed) == 2060);
    std::puts("Slot routing, promotion, reservations and prompt anchors passed");
}
