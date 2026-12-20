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

    const auto v7 = [&](char tag) { return root / ("v7-" + std::string(64,tag)); };
    const std::string digest(64,'a');
    const auto active=v7('a'), fresh_v7=v7('b'), locked_v7=v7('c'), foreign_v7=v7('d');
    const auto stale_v6=root/"v6-9897660301909928090", stale_v7=v7('e');
    const auto missing_lock=v7('f'), short_name=root/"v1-abc", monitor_dir=root/".monitor";
    const auto linked=v7('1'), bad_index=v7('2'), unknown=v7('3'), bad_lock=v7('4');
    for (const auto& d : {stale_v6,stale_v7,fresh_v7,locked_v7,foreign_v7,monitor_dir,
                          missing_lock,short_name,linked,bad_index,unknown,bad_lock}) {
        fs::create_directories(d);
        if (d!=missing_lock && d!=bad_lock)
            write_dummy(d/".lock","",ten_days_ago);
        write_dummy(d/(digest+".kv"),"kv",ten_days_ago);
        write_dummy(d/(digest+".state"),"state",ten_days_ago);
        write_dummy(d/("256-"+digest+".idx"),"idx",ten_days_ago);
        write_dummy(d/(digest+".kv.tmp"),"tmp",ten_days_ago);
    }
    write_dummy(fresh_v7/(digest+".kv"),"kv",now-60);
    write_dummy(foreign_v7/"notes.tmp","keep",ten_days_ago);
    write_dummy(unknown/"other.kv","keep",ten_days_ago);
    write_dummy(bad_index/("999999-"+digest+".idx"),"keep",ten_days_ago);
    fs::create_symlink(stale_v6/".lock",bad_lock/".lock");
    fs::create_symlink(foreign_v7/"notes.tmp",linked/(std::string(64,'b')+".state"));
    fs::create_directory_symlink(foreign_v7,v7('5'));
    for (const auto& d:fs::directory_iterator(root))
        if (!d.is_symlink()) set_mtime(d.path(),ten_days_ago);
    int held_fd = ::open((locked_v7 / ".lock").c_str(), O_RDWR | O_NOFOLLOW);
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

        assert(!fs::exists(stale_v6) && !fs::exists(stale_v7));
        for (const auto& d:{fresh_v7,locked_v7,foreign_v7,monitor_dir,missing_lock,
                             short_name,linked,bad_index,unknown,bad_lock})
            assert(fs::exists(d/(digest+".kv")));
        assert(fs::is_symlink(v7('5')) && fs::exists(foreign_v7/"notes.tmp"));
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
    }

    close(held_fd);
    fs::remove_all(root);
    std::puts("PageStore LRU touch, debounce and stale namespace pruning passed");
    return 0;
}
