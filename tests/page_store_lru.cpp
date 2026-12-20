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

    // 1. Prepare sibling namespaces before opening active v7-aaaa1111
    const fs::path active = root / "v7-aaaa1111";
    const fs::path stale_v6 = root / "v6-98976603";
    const fs::path fresh_v7 = root / "v7-bbbb2222";
    const fs::path locked_v7 = root / "v7-cccc3333";
    const fs::path foreign_v7 = root / "v7-dddd4444";
    const fs::path monitor_dir = root / ".monitor";

    for (const auto& d : {stale_v6, fresh_v7, locked_v7, foreign_v7, monitor_dir}) {
        fs::create_directories(d);
    }
    write_dummy(stale_v6 / "256-deadbeef.idx", "idx", ten_days_ago);
    write_dummy(stale_v6 / "01.kv", "kv", ten_days_ago);
    write_dummy(stale_v6 / "02.state", "st", ten_days_ago);
    write_dummy(stale_v6 / ".lock", "", ten_days_ago);
    set_mtime(stale_v6, ten_days_ago);

    write_dummy(fresh_v7 / "256-fresh.idx", "idx", now - 60);
    set_mtime(fresh_v7, now - 60);

    write_dummy(locked_v7 / ".lock", "", ten_days_ago);
    write_dummy(locked_v7 / "256-locked.idx", "idx", ten_days_ago);
    set_mtime(locked_v7, ten_days_ago);
    int held_fd = ::open((locked_v7 / ".lock").c_str(), O_RDWR | O_NOFOLLOW);
    assert(held_fd >= 0);
    assert(flock(held_fd, LOCK_EX | LOCK_NB) == 0);

    write_dummy(foreign_v7 / "notes.txt", "keep", ten_days_ago);
    set_mtime(foreign_v7, ten_days_ago);

    write_dummy(monitor_dir / "writes-2026-12-01.log", "1 1\n", ten_days_ago);
    set_mtime(monitor_dir, ten_days_ago);

    setenv("Q4_CACHE_STALE_DAYS", "7", 1);
    setenv("Q4_CACHE_TOUCH_SECONDS", "600", 1);

    {
        Store s;
        s.open(active.string());
        assert(s.enabled);
        s.flush();

        // Stale v6 namespace must be removed; all protected siblings must survive.
        assert(!fs::exists(stale_v6));
        assert(fs::exists(fresh_v7));
        assert(fs::exists(locked_v7));
        assert(fs::exists(foreign_v7));
        assert(fs::exists(monitor_dir));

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
