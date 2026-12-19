// clang++ -std=c++20 tests/stage_lease.cpp -o /tmp/stage_lease
#include <cassert>
#include <cstring>
#include "../src/page_store.hpp"
int main() {
    using Store=q4t::PageStore;
    char name[]="/tmp/q4-stage-XXXXXX";
    if (!mkdtemp(name)) return 1;
    {
        Store s, other;
        s.open(name);
        other.open(name);
        assert(s.enabled && !other.enabled && other.lock_fd==-1);
        auto a=s.begin_stage(), b=s.begin_stage();
        auto first=s.stage(Store::Bytes(2048,1),a);
        auto second=s.stage(Store::Bytes(2048,2),b);
        s.stage(Store::Bytes(2048,2),a);
        s.abandon(a);
        s.flush();
        assert(!s.exists(first) && s.exists(second) && s.written==4096);
        s.abandon(b);
        s.flush();
        assert(!s.exists(second));
    }
    std::filesystem::remove_all(name);
}
