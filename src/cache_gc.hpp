#pragma once

// Included after PageStore. Global maintenance is independent of model loading.
// A scanner pins each idle directory and its existing lock until eviction ends.
#include <chrono>
#include <unordered_map>
#include <cstdio>
#include <cstring>

namespace q4t::cache_gc {
using Path = PageStore::Path;
struct Fd {
    int fd = -1;
    Fd() = default;
    Fd(const Fd&) = delete;
    ~Fd() { if (fd >= 0) close(fd); }
};

struct File {
    std::string name;
    ino_t inode;
    uint64_t size;
    timespec mtime;
    size_t refs = 0;

    bool matches(const struct stat& s) const {
        return S_ISREG(s.st_mode) && s.st_uid == geteuid() && s.st_nlink == 1 &&
               inode == s.st_ino && size == uint64_t(s.st_size) &&
               mtime.tv_sec == s.st_mtimespec.tv_sec && mtime.tv_nsec == s.st_mtimespec.tv_nsec;
    }
};

struct Stats {
    uint64_t bytes = 0, removed = 0, cap = 0;
    size_t scanned = 0, files = 0, expired = 0, evicted = 0, orphan = 0;
    size_t locked = 0, unsafe = 0, invalid = 0, errors = 0, busy = 0;
    bool preview = false;

    void log(const char* trigger, long long elapsed_ms) const {
        fprintf(stderr, "SSD_GC {\"time\":%lld,\"scope\":\"global\",\"trigger\":\"%s\","
            "\"duration_ms\":%lld,\"dry_run\":%s,\"scanned_dirs\":%zu,\"cap_bytes\":%llu,\"before_bytes\":%llu,"
            "\"after_bytes\":%llu,\"over_bytes\":%llu,\"%s_files\":%zu,\"%s_bytes\":%llu,"
            "\"expired_dirs\":%zu,\"evicted_indexes\":%zu,\"orphan_files\":%zu,"
            "\"locked_dirs\":%zu,\"unsafe_dirs\":%zu,\"invalid_dirs\":%zu,\"busy\":%zu,\"errors\":%zu}\n",
            (long long)time(nullptr), trigger, elapsed_ms, preview ? "true":"false", scanned, cap, bytes+removed,
            bytes, bytes > cap ? bytes-cap : 0, preview ? "planned":"deleted", files,
            preview ? "planned":"deleted", removed, expired, evicted, orphan, locked, unsafe, invalid, busy, errors);
    }
};

struct Namespace {
    Fd dir, lock;
    std::string name;
    struct stat original{};
    std::unordered_map<std::string, File> files;
    std::time_t latest = 0;
    bool stale = false;

    // Count managed files even in a busy directory. Never follow a link.
    bool inspect(int root, Stats& stats, std::time_t now, uint64_t ttl) {
        dir.fd = openat(root, name.c_str(), O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);
        if (dir.fd < 0 || fstat(dir.fd, &original) || original.st_uid != geteuid()) {
            ++stats.unsafe;
            return false;
        }
        latest = original.st_mtime;
        lock.fd = openat(dir.fd, ".lock", O_RDWR|O_NONBLOCK|O_NOFOLLOW|O_CLOEXEC);
        struct stat owner{};
        bool safe = lock.fd >= 0 && !fstat(lock.fd, &owner) && S_ISREG(owner.st_mode) &&
                    owner.st_size == 0 && owner.st_uid == geteuid() && owner.st_nlink == 1;
        const bool busy = safe && flock(lock.fd, LOCK_EX|LOCK_NB) != 0;
        int copy = dup(dir.fd);
        DIR* raw = copy < 0 ? nullptr : fdopendir(copy);
        if (!raw) {
            if (copy >= 0) close(copy);
            ++stats.errors;
            return false;
        }
        std::unique_ptr<DIR,decltype(&closedir)> entries(raw,closedir);
        for (;;) {
            errno = 0;
            auto* entry = readdir(raw);
            if (!entry) {
                if (errno) { ++stats.errors; return false; }
                break;
            }
            std::string f = entry->d_name;
            if (f == "." || f == "..") continue;
            struct stat st{};
            if (fstatat(dir.fd,f.c_str(),&st,AT_SYMLINK_NOFOLLOW) ||
                !S_ISREG(st.st_mode) || st.st_uid != geteuid() || st.st_nlink != 1 ||
                (f != ".lock" && !PageStore::cache_filename(f))) {
                safe = false;
                continue;
            }
            if (f == ".lock" && (st.st_ino != owner.st_ino || st.st_dev != owner.st_dev)) safe = false;
            latest = std::max(latest, st.st_mtime);
            stats.bytes += st.st_size;
            if (!busy && safe) files.emplace(f, File{f, st.st_ino, uint64_t(st.st_size), st.st_mtimespec});
        }
        if (busy) { ++stats.locked; return false; }
        if (!safe || !files.contains(".lock") || latest > now) { ++stats.unsafe; return false; }
        stale = ttl && uint64_t(now - latest) >= ttl;
        return true;
    }
    bool same_dir(int root) const {
        struct stat st{};
        return !fstatat(root,name.c_str(),&st,AT_SYMLINK_NOFOLLOW) &&
               S_ISDIR(st.st_mode) && st.st_dev == original.st_dev &&
               st.st_ino == original.st_ino && st.st_uid == geteuid();
    }
    bool pinned(int root) const {
        struct stat st{};
        return same_dir(root) && !fstatat(dir.fd,".lock",&st,AT_SYMLINK_NOFOLLOW) &&
               files.at(".lock").matches(st);
    }
    bool erase(int root, const File& f, Stats& stats) const {
        struct stat st{};
        if (!pinned(root) || fstatat(dir.fd,f.name.c_str(),&st,AT_SYMLINK_NOFOLLOW) ||
            !f.matches(st) || (!stats.preview && unlinkat(dir.fd,f.name.c_str(),0))) {
            ++stats.errors;
            return false;
        }
        stats.bytes -= f.size;
        stats.removed += f.size;
        ++stats.files;
        return true;
    }
    void expire(int root, Stats& stats) {
        // Drop manifests first. A failed unlink must not strand a live index.
        for (bool indexes : {true,false}) {
            for (const auto& [n,f] : files) {
                if (n == ".lock" || n.ends_with(".idx") != indexes) continue;
                if (!erase(root,f,stats)) return;
            }
        }
        if (!erase(root,files.at(".lock"),stats)) return;
        if (!stats.preview && (!same_dir(root) || unlinkat(root,name.c_str(),AT_REMOVEDIR))) ++stats.errors;
        else ++stats.expired;
    }
};

struct Checkpoint {
    Namespace* ns;
    File* index;
    std::vector<File*> refs;

    // QGP4 and QGP5 have the same trailing page list and checksum. Only
    // inspect the small manifest; never load the KV or recurrent state.
    bool read() {
        if (index->size < 48+32 || index->size > PageStore::index_size(524288,kMaxImagesPerRequest)) return false;
        Fd file;
        file.fd = openat(ns->dir.fd,index->name.c_str(),O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC);
        struct stat st{};
        if (file.fd < 0 || fstat(file.fd,&st) || !index->matches(st)) return false;
        PageStore::Bytes b(index->size);
        size_t off = 0;
        while (off < b.size()) {
            auto n = ::read(file.fd,b.data()+off,b.size()-off);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            off += size_t(n);
        }
        const auto check = PageStore::hash(b.data(), b.size()-32);
        if (memcmp(check.data(), b.data()+b.size()-32, 32)) return false;
        uint32_t h[5];
        memcpy(h,b.data(),sizeof(h));
        const bool old = h[0] == 0x34504751; // QGP4
        if (!old && h[0] != PageStore::magic) return false;
        const auto pos = h[1], count = h[3], images = old ? 0u : h[4];
        if (pos < 256 || pos > 524288 || images > kMaxImagesPerRequest ||
            count != (pos + PageStore::group - 1)/PageStore::group ||
            !index->name.starts_with(std::to_string(pos)+"-") ||
            b.size() != PageStore::index_size(pos,images) - (old ? 4 : 0)) return false;
        auto add = [&](size_t start, const char* ext) {
            PageStore::Digest digest;
            memcpy(digest.data(),b.data()+start,digest.size());
            auto it = ns->files.find(PageStore::hex(digest)+ext);
            if (it == ns->files.end()) return false;
            refs.push_back(&it->second);
            ++it->second.refs;
            return true;
        };
        if (!add(old ? 16 : 20, ".state")) return false;
        for (unsigned i=0; i<count; ++i)
            if (!add(b.size()-32*(i+2),".kv")) return false;
        return true;
    }
};

inline void sweep(const Path& parent, uint64_t ttl, Stats& stats) {
    Fd root;
    root.fd = ::open(parent.c_str(),O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);
    if (root.fd < 0) { if (errno != ENOENT) ++stats.errors; return; }
    if (flock(root.fd,LOCK_EX|LOCK_NB)) { ++stats.busy; return; }
    std::vector<std::unique_ptr<Namespace>> idle;
    const auto now = std::time(nullptr);
    // Finish enumeration before removing directories.
    for (const auto& entry : std::filesystem::directory_iterator(parent)) {
        auto name = entry.path().filename().string();
        if (!PageStore::is_namespace_name(name)) continue;
        ++stats.scanned;
        auto ns = std::make_unique<Namespace>();
        ns->name = name;
        if (ns->inspect(root.fd,stats,now,ttl)) idle.push_back(std::move(ns));
    }
    for (auto& ns : idle) if (ns->stale) ns->expire(root.fd,stats);
    if (stats.bytes <= stats.cap) return;

    std::vector<Checkpoint> points;
    for (auto& ns : idle) {
        if (ns->stale) continue;
        const size_t start = points.size();
        bool valid = true;
        for (auto& [name,f] : ns->files) {
            if (!name.ends_with(".idx")) continue;
            points.push_back({ns.get(),&f,{}});
            if (!points.back().read()) { valid = false; break; }
        }
        if (!valid) { ++stats.invalid; points.resize(start); continue; }
        for (auto& [name,f] : ns->files) {
            if (name == ".lock" || name.ends_with(".idx") || f.refs) continue;
            if (ns->erase(root.fd,f,stats)) ++stats.orphan;
        }
    }
    std::sort(points.begin(),points.end(),[](const Checkpoint& a,const Checkpoint& b) {
        auto x = a.index->mtime, y = b.index->mtime;
        if (x.tv_sec != y.tv_sec) return x.tv_sec < y.tv_sec;
        if (x.tv_nsec != y.tv_nsec) return x.tv_nsec < y.tv_nsec;
        if (a.index->name != b.index->name) return a.index->name < b.index->name;
        return a.ns->name < b.ns->name;
    });
    for (auto& point : points) {
        if (stats.bytes <= stats.cap) break;
        auto& ns = *point.ns;
        if (!ns.erase(root.fd,*point.index,stats)) continue;
        ++stats.evicted;
        for (File* f : point.refs) if (!--f->refs) ns.erase(root.fd,*f,stats);
    }
}
} // namespace q4t::cache_gc

inline bool q4t::PageStore::sweep_cache(const Path& root, const char* trigger, bool preview,
                                        uint64_t* headroom) const {
    using namespace std::chrono;
    const auto start = steady_clock::now();
    cache_gc::Stats stats;
    stats.cap = cap;
    stats.preview = preview;
    try { cache_gc::sweep(root,stale_namespace_sec,stats); }
    catch (...) { ++stats.errors; }
    if (headroom && !stats.busy && !stats.errors && stats.locked == 1 && stats.bytes < cap)
        *headroom = cap - stats.bytes;
    stats.log(trigger, duration_cast<milliseconds>(steady_clock::now()-start).count());
    return !stats.errors;
}
