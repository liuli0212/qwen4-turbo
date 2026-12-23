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
        // A missing final group fails the main write. Even with its whole
        // prefix still leased, the dependent index must not be published.
        std::vector<int> ids(2048,1);
        auto main=s.publish(ids,2048,0,{second,first},Store::Bytes(16));
        auto prefix=s.publish(ids,1024,0,{second},Store::Bytes(16),{},{},main);
        s.flush();
        assert(!main->load() && !prefix->load() && s.faults==1);
        assert(!std::filesystem::exists(s.index(ids.data(),1024)));
        s.abandon(b);
        s.flush();
        assert(!s.exists(second));
    }
    std::filesystem::remove_all(name);
}
