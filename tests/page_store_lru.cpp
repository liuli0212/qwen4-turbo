// clang++ -std=c++20 -Wall -Wextra tests/page_store_lru.cpp -o /tmp/page_store_lru && /tmp/page_store_lru
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/time.h>
#include "../src/page_store.hpp"

namespace fs = std::filesystem;

static void set_mtime(const fs::path& p, std::time_t t) {
    struct timespec ts[2] = {{t, 0}, {t, 0}};
    assert(utimensat(AT_FDCWD, p.c_str(), ts, AT_SYMLINK_NOFOLLOW) == 0);
}

static std::time_t get_mtime(const fs::path& p) {
    struct stat st{};
    assert(lstat(p.c_str(), &st) == 0);
    return st.st_mtime;
}

static void write_dummy(const fs::path& p, const char* data, std::time_t t) {
    int fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
    assert(fd >= 0);
    assert(::write(fd, data, std::strlen(data)) == ssize_t(std::strlen(data)));
    close(fd);
    set_mtime(p, t);
}

int main() {
    using Store = q4t::PageStore;
    char root_tpl[] = "/tmp/q4-lru-XXXXXX";
    if (!mkdtemp(root_tpl)) return 1;
    const fs::path root(root_tpl);
    const std::time_t now = std::time(nullptr);
    const std::time_t ten_days_ago = now - 10 * 86400;

    const auto v8 = [&](char tag) { return root / ("v8-" + std::string(64,tag)); };
    const auto v7 = [&](char tag) { return root / ("v7-" + std::string(64,tag)); };
    const std::string digest(64,'a');
    const auto active=v8('a'), fresh_v8=v8('b'), locked_v8=v8('c'), foreign_v8=v8('d');
    const auto stale_v6=root/"v6-9897660301909928090", stale_v7=v7('e'), stale_v8=v8('e');
    const auto missing_lock=v8('f'), short_name=root/"v1-abc", monitor_dir=root/".monitor";
    const auto linked=v8('1'), bad_index=v8('2'), unknown=v8('3'), bad_lock=v8('4');
    for (const auto& d : {stale_v6,stale_v7,stale_v8,fresh_v8,locked_v8,foreign_v8,monitor_dir,
                          missing_lock,short_name,linked,bad_index,unknown,bad_lock}) {
        fs::create_directories(d);
        if (d!=missing_lock && d!=bad_lock)
            write_dummy(d/".lock","",ten_days_ago);
        write_dummy(d/(digest+".kv"),"kv",ten_days_ago);
        write_dummy(d/(digest+".state"),"state",ten_days_ago);
        write_dummy(d/("256-"+digest+".idx"),"idx",ten_days_ago);
        write_dummy(d/(digest+".kv.tmp"),"tmp",ten_days_ago);
    }
    write_dummy(fresh_v8/(digest+".kv"),"kv",now-60);
    write_dummy(foreign_v8/"notes.tmp","keep",ten_days_ago);
    write_dummy(unknown/"other.kv","keep",ten_days_ago);
    write_dummy(bad_index/("999999-"+digest+".idx"),"keep",ten_days_ago);
    fs::create_symlink(stale_v6/".lock",bad_lock/".lock");
    fs::create_symlink(foreign_v8/"notes.tmp",linked/(std::string(64,'b')+".state"));
    fs::create_directory_symlink(foreign_v8,v8('5'));
    for (const auto& d:fs::directory_iterator(root))
        if (!d.is_symlink()) set_mtime(d.path(),ten_days_ago);
    int held_fd = ::open((locked_v8 / ".lock").c_str(), O_RDWR | O_NOFOLLOW);
    assert(held_fd>=0 && flock(held_fd,LOCK_EX|LOCK_NB)==0);
    fs::create_directories(active);
    for (const auto* name:{"notes.tmp","other.idx","data.state","blob.kv"})
        write_dummy(active/name,"keep",ten_days_ago);

    setenv("Q4_CACHE_STALE_DAYS", "7", 1);
    setenv("Q4_CACHE_TOUCH_SECONDS", "600", 1);

    {
        Store s;
        s.open(active.string());
        assert(s.enabled);
        s.flush();

        assert(!fs::exists(stale_v6) && !fs::exists(stale_v7) && !fs::exists(stale_v8));
        for (const auto& d:{fresh_v8,locked_v8,foreign_v8,monitor_dir,missing_lock,
                             short_name,linked,bad_index,unknown,bad_lock})
            assert(fs::exists(d/(digest+".kv")));
        assert(fs::is_symlink(v8('5')) && fs::exists(foreign_v8/"notes.tmp"));
        for (const auto* name:{"notes.tmp","other.idx","data.state","blob.kv"})
            assert(fs::exists(active/name));
        assert(!fs::exists(missing_lock/".lock"));

        // 2. Test LRU touch + debounce + eviction order
        std::vector<int> idsA(256, 1), idsB(256, 2), idsC(256, 3);
        auto lA = s.begin_stage();
        auto dA = s.stage(Store::Bytes(4096, 11), lA);
        auto tA = s.publish(idsA, 256, 10, {dA}, Store::Bytes(4096, 1), std::move(lA));
        auto lB = s.begin_stage();
        auto dB = s.stage(Store::Bytes(4096, 22), lB);
        auto tB = s.publish(idsB, 256, 11, {dB}, Store::Bytes(4096, 2), std::move(lB));
        s.flush();
        assert(tA->load() == 256 && tB->load() == 256);

        const fs::path idxA = s.index(idsA.data(), 256);
        const fs::path idxB = s.index(idsB.data(), 256);
        const fs::path idxC = s.index(idsC.data(), 256);

        // Make A older than B, then hit-touch A -> A must become newer than B.
        set_mtime(idxA, now - 3600);
        set_mtime(idxB, now - 1800);
        s.touch_unlocked(idxA);
        const std::time_t touchedA = get_mtime(idxA);
        assert(touchedA >= now - 5);

        // Verify debounce: backdating by 100s (< 600s) should NOT re-touch.
        set_mtime(idxA, now - 100);
        s.touch_unlocked(idxA);
        assert(get_mtime(idxA) == now - 100);

        // Restore A's mtime to newest, cap store to fit 2 checkpoints (each ~9.3KB),
        // then publish C -> B (oldest) must be evicted while A (LRU-touched) and C survive!
        set_mtime(idxA, now - 10);
        s.cap = 22000;
        auto lC = s.begin_stage();
        auto dC = s.stage(Store::Bytes(4096, 33), lC);
        auto tC = s.publish(idsC, 256, 12, {dC}, Store::Bytes(4096, 3), std::move(lC));
        s.flush();
        assert(tC->load() == 256);

        assert(fs::exists(idxA));
        assert(!fs::exists(idxB));
        assert(fs::exists(idxC));
        assert(s.exists(dA));
        assert(!s.exists(dB));
        assert(s.exists(dC));

        // 3. Test QGP5 multimodal manifests: spans survive collect(), hash-isolated,
        //    empty spans match pure-text filename, and malformed spans are rejected.
        s.cap = 1ULL << 20;
        std::vector<int> idsVis(256, 7);
        const std::vector<q4t::ImageSpan> spans1 = {
            q4t::ImageSpan{0x123456789abcdef0ULL, 10, 4, 6, 0},
            q4t::ImageSpan{0xfedcba9876543210ULL, 50, 8, 8, 0},
        };
        const std::vector<q4t::ImageSpan> spans2 = {
            q4t::ImageSpan{0x9999999999999999ULL, 10, 4, 6, 0},
            q4t::ImageSpan{0xfedcba9876543210ULL, 50, 8, 8, 0},
        };
        // Empty spans must produce the exact same filename as pure-text index()
        assert(s.index(idsVis.data(), 256) == s.index(idsVis.data(), 256, {}));
        assert(s.index(idsVis.data(), 256, spans1) != s.index(idsVis.data(), 256, {}));
        assert(s.index(idsVis.data(), 256, spans1) != s.index(idsVis.data(), 256, spans2));

        auto lV = s.begin_stage();
        auto dV = s.stage(Store::Bytes(4096, 44), lV);
        auto tV = s.publish(idsVis, 256, 42, {dV}, Store::Bytes(4096, 4), std::move(lV), spans1);
        s.flush();
        assert(tV->load() == 256);

        const fs::path idxV = s.index(idsVis.data(), 256, spans1);
        assert(fs::exists(idxV));
        assert(fs::file_size(idxV) == Store::index_size(256, 2));

        // Trigger collect() explicitly -> multimodal index MUST NOT be deleted!
        s.schedule([&]{ s.collect(); });
        s.flush();
        assert(fs::exists(idxV) && s.exists(dV));

        Store::Manifest m;
        assert(s.manifest(idxV, 256, m, idsVis.data(), &spans1));
        assert(m.h.image_count == 2 && m.spans == spans1);
        // Reject when caller expects different spans or empty spans
        assert(!s.manifest(idxV, 256, m, idsVis.data(), &spans2));
        assert(!s.manifest(idxV, 256, m, idsVis.data(), nullptr));

        // Reject invalid spans at publish time
        const std::vector<q4t::ImageSpan> bad_overlap = {
            q4t::ImageSpan{1, 10, 4, 4, 0},
            q4t::ImageSpan{2, 12, 4, 4, 0}, // overlaps [10, 14)
        };
        auto tBad = s.publish(idsVis, 256, 42, {dV}, Store::Bytes(4096, 5), {}, bad_overlap);
        s.flush();
        assert(tBad->load() == 0);
    }

    close(held_fd);
    // One idle checkpoint plus one active checkpoint fits. A second active
    // commit crosses the global budget and should reclaim idle orphan files.
    const auto budget=root/"budget", idle=budget/v8('1').filename(), current=budget/v8('2').filename();
    setenv("Q4_CACHE_MAX_GB","1",1);
    auto commit=[](Store& store, int tag) {
        std::vector<int> ids(256,tag);
        auto lease=store.begin_stage();
        auto d=store.stage(Store::Bytes(4096,tag),lease);
        auto ticket=store.publish(ids,256,10,{d},Store::Bytes(4096,tag+1),std::move(lease));
        store.flush();
        assert(ticket->load()==256);
        return store.index(ids.data(),256);
    };
    fs::path old;
    {
        Store s;
        s.open(idle.string());
        old=commit(s,1);
    }
    {
        Store s;
        // Use a sparse unreferenced blob to leave room for just one write.
        // The capacity pass must remove the orphan before evicting any index.
        auto filler=idle/(digest+".kv");
        write_dummy(filler,"x",now);
        fs::resize_file(filler,(1ULL<<30)-22000);
        s.open(current.string());
        s.flush();
        auto threshold=s.next_sweep_at;
        auto first=commit(s,2);
        assert(s.written.load()<threshold && s.next_sweep_at==threshold && fs::exists(filler));
        auto second=commit(s,3);
        assert(s.written.load()>threshold && !fs::exists(filler));
        assert(fs::exists(old) && fs::exists(first) && fs::exists(second));
    }
    fs::remove_all(root);
    std::puts("PageStore v8/QGP5 multimodal manifests, LRU touch, debounce and stale namespace pruning passed");
    return 0;
}
