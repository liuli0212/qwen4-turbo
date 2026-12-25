#include "../src/idle_policy.hpp"
#include <cassert>
#include <string_view>

using q4t::IdlePolicy;

int main() {
    IdlePolicy policy{300, 1800, 7200, 1800, 64, false, 1000};
    auto at = [&](int elapsed, int pressure = 1, double gib = 45, bool persist = true) {
        return std::string_view(policy.choose(policy.last_use + elapsed, pressure, gib, persist));
    };
    assert(at(4) == "NONE");
    assert(at(5) == "RECLAIM");
    policy.slot_seconds = 0;
    assert(at(299) == "NONE");
    assert(at(300) == "IDLESAVE");
    assert(at(300, 1, 45, false) == "NONE");
    policy.record("IDLESAVE", false, 1300);
    assert(at(359) == "NONE");
    assert(at(360) == "IDLESAVE");
    policy.record("IDLESAVE", true, 1360);
    assert(at(361) == "NONE");
    policy.slot_seconds = 1800;
    assert(at(361) == "RECLAIM");
    assert(at(1800, 1, 64) == "RECLAIM");
    assert(at(1800, 1, 65) == "TRIM");
    policy.cold_int8 = true;
    assert(at(1800, 1, 65) == "PACK");
    policy.record("PACK", true, 2800);
    assert(at(1801, 1, 65) == "RECLAIM");
    assert(at(7200) == "UNLOAD");

    policy.used(9000);
    assert(at(300) == "IDLESAVE");
    assert(at(10, 2) == "RECLAIM");
    assert(at(11, 2) == "DROP");
    policy.record("DROP", true, 9011);
    assert(at(12, 2) == "RECLAIM");
    assert(at(16, 4) == "EVICT");
    assert(at(300, 4) == "EVICT");
}
