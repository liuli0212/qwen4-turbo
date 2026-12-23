#pragma once
#include "special_tokens.hpp"
#include "vision.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <condition_variable>
#include <mutex>
#include <shared_mutex>
#include <unordered_set>
#include <sys/stat.h>
#include <sys/file.h>
#include <fcntl.h>
#include <array>
#include <functional>
#include <filesystem>
#include <fstream>
#include <thread>
#include <deque>
#include <vector>
#include <atomic>
#include <ctime>
#include <memory>
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <dirent.h>
#include <string_view>
#include <unistd.h>

namespace q4t {
// One process owns a namespace. Only the writer publishes new files. Readers
// verify every component before trusting it. Manifests are committed last.
struct PageStore {
    using Path = std::filesystem::path;
    using Bytes = std::vector<unsigned char>;
    using Digest = std::array<unsigned char,32>;
    struct Header {
        uint32_t magic, pos;
        int32_t next;
        uint32_t count;
        uint32_t image_count;
        Digest state;
    };
    static_assert(sizeof(Header) == 52);
    static constexpr uint32_t magic = 0x35504751; // "QGP5"
    static constexpr int group = 1024;
    static Digest hash(const void* data, size_t n) {
        Digest d;
        CC_SHA256(data, CC_LONG(n), d.data());
        return d;
    }
    static std::string hex(const Digest& d) {
        static const char chars[]="0123456789abcdef";
        std::string s;
        for (auto b:d) { s+=chars[b>>4]; s+=chars[b&15]; }
        return s;
    }
    static void append(Bytes& b, const void* p, size_t n) {
        auto src = static_cast<const unsigned char*>(p);
        b.insert(b.end(),src,src+n);
    }
    Path dir;
    int lock_fd=-1;
    uint64_t cap=32ULL<<30;
    uint32_t minimum=256, stride=1;
    bool enabled=false;
    std::atomic<uint64_t> written{0}, restored{0}, faults{0};
    // Writer-thread-only accounting. Keep only daily byte increments and
    // successful manifest counts, never paths, tokens or request identifiers.
    Path ledger;
    uint64_t unreported=0, commits=0;
    std::string day;
    uint32_t idle_stride=4096;
    uint32_t touch_debounce_sec=600;
    uint64_t stale_namespace_sec=7ULL*86400;
    static bool digest_name(std::string_view s) {
        return s.size()==64 && s.find_first_not_of("0123456789abcdef")==s.npos;
    }
    static bool decimal(std::string_view s, uint64_t lo, uint64_t hi) {
        if (s.empty() || (s.size()>1 && s.front()=='0')) return false;
        uint64_t n=0;
        auto end=s.data()+s.size();
        auto r=std::from_chars(s.data(),end,n);
        return r.ec==std::errc{} && r.ptr==end && n>=lo && n<=hi;
    }
    static bool is_namespace_name(std::string_view s) {
        return ((s.starts_with("v8-") || s.starts_with("v7-")) && digest_name(s.substr(3))) ||
               (s.starts_with("v6-") && decimal(s.substr(3),0,UINT64_MAX));
    }
    // Accept only names produced by index(), state(), page() and put().
    static bool cache_filename(std::string_view name) {
        if (name.ends_with(".tmp")) name.remove_suffix(4);
        if (name.ends_with(".kv")) return digest_name(name.substr(0,name.size()-3));
        if (name.ends_with(".state")) return digest_name(name.substr(0,name.size()-6));
        if (!name.ends_with(".idx")) return false;
        name.remove_suffix(4);
        auto dash=name.find('-');
        return dash!=name.npos && decimal(name.substr(0,dash),256,524288) &&
               digest_name(name.substr(dash+1));
    }
    static size_t write_all(int fd, const void* buf, size_t len) noexcept {
        const auto* p = static_cast<const unsigned char*>(buf);
        size_t offset = 0;
        while (offset < len) {
            const ssize_t n = ::write(fd, p + offset, len - offset);
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (n == 0) break;
            offset += size_t(n);
        }
        return offset;
    }
    void record(bool force=false) {
        if (ledger.empty() || (!unreported && !commits) ||
            (!force && unreported < (256ULL<<20))) return;
        const auto file=ledger/("writes-"+day+".log");
        int fd=::open(file.c_str(), O_CREAT|O_APPEND|O_WRONLY|O_NOFOLLOW,0600);
        if (fd<0) { ++faults; return; }
        auto line=std::to_string(unreported)+" "+std::to_string(commits)+"\n";
        const size_t size=write_all(fd,line.data(),line.size());
        close(fd);
        if (size==line.size()) unreported=commits=0;
        else ++faults;
    }
    void account(size_t amount) {
        written+=amount;
        if (ledger.empty()) return;
        std::time_t now=std::time(nullptr);
        std::tm local{};
        localtime_r(&now,&local);
        char today[16];
        std::strftime(today,sizeof(today),"%Y-%m-%d",&local);
        if (day!=today) { record(true); day=today; }
        unreported+=amount;
        record();
    }
    std::mutex mu;
    mutable std::shared_mutex fs_mu;
    std::condition_variable cv;
    std::deque<std::function<void()>> jobs;
    std::thread io;
    bool exit=false, working=false;
    void open(const std::string& name) {
        if (name.empty()) return;
        dir=name;
        std::error_code ec;
        std::filesystem::create_directories(dir,ec);
        if (ec || std::filesystem::is_symlink(dir,ec) || chmod(dir.c_str(),0700)) return;
        lock_fd=::open((dir/".lock").c_str(),O_CREAT|O_RDWR|O_NOFOLLOW,0600);
        if (lock_fd<0) return;
        if (flock(lock_fd,LOCK_EX|LOCK_NB)) {
            close(lock_fd); lock_fd=-1;
            return;
        }
        if (auto v=getenv("Q4_CACHE_MAX_GB")) cap=uint64_t(std::clamp(atoi(v),1,512))<<30;
        if (auto v=getenv("Q4_CACHE_MIN")) minimum=std::clamp(atoi(v),256,524288);
        if (auto v=getenv("Q4_CACHE_STRIDE")) stride=std::clamp(atoi(v),1,65536);
        if (auto v=getenv("Q4_IDLE_STRIDE")) idle_stride=std::clamp(atoi(v),1,65536);
        if (auto v=getenv("Q4_CACHE_TOUCH_SECONDS")) touch_debounce_sec=uint32_t(std::clamp(atoi(v),0,86400));
        if (auto v=getenv("Q4_CACHE_STALE_DAYS")) stale_namespace_sec=uint64_t(std::clamp(atoi(v),0,365))*86400ULL;
        if (auto v=getenv("Q4_CACHE_STALE_SECONDS")) stale_namespace_sec=uint64_t(std::max(0,atoi(v)));
        if (auto v=getenv("Q4_WRITE_LEDGER"); v && *v) ledger=v;
        enabled=true;
        io=std::thread([this] {
            std::unique_lock<std::mutex> lk(mu);
            for (;;) {
                cv.wait(lk,[&]{return exit || !jobs.empty();});
                if (jobs.empty()) break;
                auto job=std::move(jobs.front()); jobs.pop_front(); working=true;
                lk.unlock();
                try { job(); } catch (...) { ++faults; }
                lk.lock();
                if (jobs.empty()) {
                    lk.unlock();
                    try { record(true); } catch (...) { ++faults; }
                    lk.lock();
                }
                working=false; cv.notify_all();
            }
        });
        schedule([this]{
            collect();
            prune_stale_namespaces();
        });
    }
    ~PageStore() {
        { std::lock_guard<std::mutex> lk(mu); exit=true; }
        cv.notify_all();
        if (io.joinable()) io.join();
        if (lock_fd>=0) close(lock_fd);
    }
    void schedule(std::function<void()> f) {
        // Limit in-flight copies. Never give background I/O live Metal buffers.
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk,[&]{return jobs.size()<5;});
        jobs.push_back(std::move(f)); cv.notify_all();
    }
    void flush() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk,[&]{return jobs.empty() && !working;});
    }
    bool put(const Path& file, const Bytes& bytes) {
        auto tmp=file.string()+".tmp";
        int fd=::open(tmp.c_str(),O_WRONLY|O_CREAT|O_TRUNC|O_NOFOLLOW,0600);
        if (fd<0) { ++faults; return false; }
        const size_t offset = write_all(fd, bytes.data(), bytes.size());
        account(offset);
        if (close(fd) || offset!=bytes.size()) {
            unlink(tmp.c_str()); ++faults; return false;
        }
        std::unique_lock<std::shared_mutex> flk(fs_mu);
        if (rename(tmp.c_str(),file.c_str())) {
            unlink(tmp.c_str()); ++faults; return false;
        }
        return true;
    }
    bool read_checked_unlocked(const Path& file, size_t n, Bytes& b,const Digest* expected=nullptr) {
        std::error_code ec;
        if (std::filesystem::is_symlink(file,ec) || std::filesystem::file_size(file,ec)!=n || ec) return false;
        b.resize(n);
        std::ifstream in(file,std::ios::binary);
        if (!in.read(reinterpret_cast<char*>(b.data()),n)) return false;
        if (expected) return hash(b.data(),n)==*expected;
        if (n<32) return false;
        auto got=hash(b.data(),n-32);
        return !memcmp(got.data(),b.data()+n-32,32);
    }
    bool read_checked(const Path& file, size_t n, Bytes& b,const Digest* expected=nullptr) {
        std::shared_lock<std::shared_mutex> flk(fs_mu);
        return read_checked_unlocked(file, n, b, expected);
    }
    bool room(size_t bytes) {
        std::error_code ec;
        auto space=std::filesystem::space(dir,ec);
        return !ec && bytes<=cap && space.available>bytes+(4ULL<<30);
    }
    Path page(const Digest& d) const { return dir/(hex(d)+".kv"); }
    Path state(const Digest& d) const { return dir/(hex(d)+".state"); }
    bool exists(const Digest& d) {
        std::shared_lock<std::shared_mutex> flk(fs_mu);
        std::error_code ec;
        return std::filesystem::is_regular_file(page(d),ec);
    }
    // A suspended prompt may have uncommitted groups on disk. Only the
    // writer touches these sets. Expired leases can be swept immediately.
    using GroupSet=std::unordered_set<std::string>;
    using Lease=std::shared_ptr<GroupSet>;
    std::vector<std::weak_ptr<GroupSet>> staging;
    Lease begin_stage() {
        auto lease=std::make_shared<GroupSet>();
        schedule([this,lease]{staging.push_back(lease);});
        return lease;
    }
    void abandon(Lease& lease) {
        if (!lease) return;
        lease.reset();
        schedule([this]{collect();});
    }
    bool put_blob(const Path& path,const Digest& d,const Bytes& b) {
        // A rewind can reproduce the same page or state. Never reuse a
        // damaged file just because its name matches the expected digest.
        std::error_code ec;
        if (std::filesystem::is_regular_file(path,ec)) {
            Bytes check;
            if (read_checked(path,b.size(),check,&d)) return true;
        }
        if (!room(b.size())) { ++faults; return false; }
        return put(path,b);
    }
    Digest stage(Bytes&& b, Lease lease={}) {
        auto d=hash(b.data(),b.size());
        schedule([this,d,lease,b=std::move(b)] {
            if (lease) lease->insert(page(d).string());
            put_blob(page(d),d,b);
        });
        return d;
    }
    static size_t index_size(uint32_t pos, uint32_t image_count = 0) {
        return sizeof(Header) + size_t(pos) * 4 + size_t(image_count) * sizeof(ImageSpan)
               + ((pos + group - 1) / group + 1) * 32;
    }
    static bool validate_spans(const std::vector<ImageSpan>& spans, uint32_t pos) {
        if (spans.size() > kMaxImagesPerRequest) return false;
        uint64_t prev_end = 0;
        for (size_t i = 0; i < spans.size(); ++i) {
            const auto& s = spans[i];
            if (!s.hash || s._pad != 0) return false;
            if (!is_valid_vision_grid(s.grid_h, s.grid_w)) return false;
            const uint64_t tc = uint64_t(s.grid_h / 2u) * uint64_t(s.grid_w / 2u);
            if (tc == 0) return false;
            const uint64_t end = uint64_t(s.start) + tc;
            if (end > pos) return false;
            if (i > 0 && s.start < prev_end) return false;
            prev_end = end;
        }
        return true;
    }
    Path index(const int* ids, int pos, const std::vector<ImageSpan>& spans = {}) const {
        CC_SHA256_CTX ctx;
        CC_SHA256_Init(&ctx);
        CC_SHA256_Update(&ctx, ids, CC_LONG(size_t(pos) * 4));
        if (!spans.empty())
            CC_SHA256_Update(&ctx, spans.data(), CC_LONG(spans.size() * sizeof(ImageSpan)));
        Digest d;
        CC_SHA256_Final(d.data(), &ctx);
        return dir / (std::to_string(pos) + "-" + hex(d) + ".idx");
    }
    // A queued write is not a committed recovery point. Resolve its ticket
    // only after atomically publishing its index on the writer thread.
    using Ticket=std::shared_ptr<std::atomic<int>>;
    Ticket publish(const std::vector<int>& ids, int pos, int next, std::vector<Digest> pages, Bytes&& data,
                   Lease lease = {}, std::vector<ImageSpan> spans = {}, Ticket after = {}) {
        auto ticket=std::make_shared<std::atomic<int>>(0);
        if (pos < 256 || pos > 524288 || !validate_spans(spans, uint32_t(pos))) {
            ++faults;
            return ticket;
        }
        auto dest=index(ids.data(), pos, spans);
        std::vector<int> prompt(ids.begin(),ids.begin()+pos);
        schedule([this,ticket,after,pos,next,dest,lease=std::move(lease),pages=std::move(pages),
                  prompt=std::move(prompt),spans=std::move(spans),buf=std::move(data)]() mutable {
            // A supplementary prefix shares pages with its primary manifest.
            // The single writer has already resolved that publication.
            if (after && !after->load()) return;
            // Prior writer jobs have finished. This writer cannot run a
            // collection concurrently with publication.
            lease.reset();
            for (const auto& d:pages) if (!exists(d)) { ++faults; collect(); return; }
            Header h{magic, uint32_t(pos), next, uint32_t(pages.size()),
                     uint32_t(spans.size()), hash(buf.data(), buf.size())};
            if (!room(buf.size() + index_size(uint32_t(pos), h.image_count))) { ++faults; collect(); return; }
            if (!put_blob(state(h.state),h.state,buf)) { collect(); return; }
            Bytes m;
            m.reserve(index_size(uint32_t(pos), h.image_count));
            append(m,&h,sizeof(h));
            append(m,prompt.data(),prompt.size()*4);
            if (!spans.empty()) append(m, spans.data(), spans.size() * sizeof(ImageSpan));
            append(m,pages.data(),pages.size()*32);
            auto sig=hash(m.data(),m.size());
            append(m,sig.data(),32);
            if (!put(dest,m)) { collect(); return; }
            ++commits;
            record(true);
            collect();
            ticket->store(pos, std::memory_order_release);
        });
        return ticket;
    }
    struct Manifest { Header h; std::vector<ImageSpan> spans; std::vector<Digest> pages; };
    // Zero-overhead RAII shared-lock session for multi-step SSD reads/probing.
    class ReadSession {
        PageStore& store_;
        std::shared_lock<std::shared_mutex> lock_;
    public:
        explicit ReadSession(PageStore& store) : store_(store), lock_(store.fs_mu) {}
        ReadSession(const ReadSession&) = delete;
        ReadSession& operator=(const ReadSession&) = delete;

        std::vector<int> candidates(int low, int high) { return store_.candidates_unlocked(low, high); }
        bool manifest(const Path& file, int pos, Manifest& out,
                      const int* expected_ids = nullptr,
                      const std::vector<ImageSpan>* expected_spans = nullptr) {
            return store_.manifest_unlocked(file, pos, out, expected_ids, expected_spans);
        }
        bool read_checked(const Path& file, size_t n, Bytes& b, const Digest* expected = nullptr) {
            return store_.read_checked_unlocked(file, n, b, expected);
        }
        void touch(const Path& file) const { store_.touch_unlocked(file); }
        Path index(const int* ids, int pos, const std::vector<ImageSpan>& spans = {}) const {
            return store_.index(ids, pos, spans);
        }
        Path state(const Digest& d) const { return store_.state(d); }
        Path page(const Digest& d) const { return store_.page(d); }
    };
    ReadSession read_session() { return ReadSession(*this); }

    bool manifest_unlocked(const Path& file, int pos, Manifest& out,
                           const int* expected_ids = nullptr,
                           const std::vector<ImageSpan>* expected_spans = nullptr) {
        if (pos < 256 || pos > 524288) return false;
        std::error_code ec;
        if (std::filesystem::is_symlink(file, ec) || ec) return false;
        const uint64_t fsz = std::filesystem::file_size(file, ec);
        if (ec) return false;
        const size_t min_sz = index_size(uint32_t(pos), 0);
        const size_t max_sz = index_size(uint32_t(pos), kMaxImagesPerRequest);
        if (fsz < min_sz || fsz > max_sz) return false;

        Bytes b;
        if (!read_checked_unlocked(file, size_t(fsz), b)) return false;
        auto& h = out.h;
        memcpy(&h, b.data(), sizeof(h));
        if (h.magic != magic || h.pos != uint32_t(pos) || h.count != (h.pos + group - 1) / group ||
            h.image_count > kMaxImagesPerRequest || h.next < 0 || h.next >= tok::vocab_size ||
            fsz != index_size(h.pos, h.image_count))
            return false;

        const size_t spans_off = sizeof(h) + size_t(pos) * 4;
        out.spans.resize(h.image_count);
        if (h.image_count)
            memcpy(out.spans.data(), b.data() + spans_off, size_t(h.image_count) * sizeof(ImageSpan));
        if (!validate_spans(out.spans, h.pos)) return false;

        const size_t pages_off = spans_off + size_t(h.image_count) * sizeof(ImageSpan);
        out.pages.resize(h.count);
        memcpy(out.pages.data(), b.data() + pages_off, size_t(h.count) * 32);

        if (expected_ids) {
            if (memcmp(expected_ids, b.data() + sizeof(h), size_t(pos) * 4) != 0) return false;
            if (expected_spans) {
                if (out.spans != *expected_spans) return false;
            } else if (!out.spans.empty()) {
                return false;
            }
        }
        return true;
    }
    bool manifest(const Path& file, int pos, Manifest& out,
                  const int* expected_ids = nullptr,
                  const std::vector<ImageSpan>* expected_spans = nullptr) {
        std::shared_lock<std::shared_mutex> flk(fs_mu);
        return manifest_unlocked(file, pos, out, expected_ids, expected_spans);
    }
    std::vector<int> candidates_unlocked(int low,int high) {
        std::vector<int> positions;
        std::error_code ec;
        for (auto& e:std::filesystem::directory_iterator(dir,ec)) {
            if (e.path().extension()!=".idx") continue;
            long p=strtol(e.path().filename().c_str(),nullptr,10);
            if (p>low && p<=high && p<=524288) positions.push_back(int(p));
        }
        std::sort(positions.begin(),positions.end(),std::greater<int>());
        positions.erase(std::unique(positions.begin(),positions.end()),positions.end());
        return positions;
    }
    std::vector<int> candidates(int low,int high) {
        std::shared_lock<std::shared_mutex> flk(fs_mu);
        return candidates_unlocked(low, high);
    }
    void touch_unlocked(const Path& file) const {
        struct stat st{};
        if (lstat(file.c_str(),&st)!=0 || !S_ISREG(st.st_mode)) return;
        const std::time_t now=std::time(nullptr);
        if (touch_debounce_sec>0 && now>=st.st_mtime &&
            uint64_t(now-st.st_mtime)<touch_debounce_sec) return;
        utimensat(AT_FDCWD,file.c_str(),nullptr,AT_SYMLINK_NOFOLLOW);
    }
    void prune_one(const Path& sibling, std::time_t now) const {
        // Pin the directory and its existing lock before trusting any metadata.
        // Never create a lock in a directory whose ownership is uncertain.
        int fd=::open(sibling.c_str(),O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);
        if (fd<0) return;
        std::unique_ptr<DIR,decltype(&closedir)> listing(fdopendir(fd),closedir);
        if (!listing) { close(fd); return; }
        struct Lock {
            int fd;
            ~Lock() { if (fd>=0) close(fd); }
        } lock{openat(fd,".lock",O_RDWR|O_NONBLOCK|O_NOFOLLOW|O_CLOEXEC)};
        if (lock.fd<0 || flock(lock.fd,LOCK_EX|LOCK_NB)!=0) return;

        struct stat directory{}, owner{};
        auto stale=[&](const struct stat& st) {
            return st.st_uid==geteuid() && now>=st.st_mtime &&
                   uint64_t(now-st.st_mtime)>=stale_namespace_sec;
        };
        if (fstat(fd,&directory) || !stale(directory) || fstat(lock.fd,&owner) ||
            !S_ISREG(owner.st_mode) || owner.st_size!=0 || !stale(owner)) return;

        struct File { std::string name; ino_t inode; };
        std::vector<File> files;
        bool saw_lock=false;
        for (;;) {
            errno=0;
            auto item=readdir(listing.get());
            if (!item) { if (errno) return; break; }
            std::string name=item->d_name;
            if (name=="." || name=="..") continue;
            struct stat st{};
            if (fstatat(fd,name.c_str(),&st,AT_SYMLINK_NOFOLLOW) ||
                !S_ISREG(st.st_mode) || st.st_nlink!=1 || !stale(st)) return;
            if (name==".lock") {
                if (owner.st_ino!=st.st_ino || owner.st_dev!=st.st_dev) return;
                saw_lock=true;
            } else {
                if (!cache_filename(name)) return;
                files.push_back({name,st.st_ino});
            }
        }
        struct stat current{};
        if (!saw_lock || lstat(sibling.c_str(),&current) ||
            directory.st_dev!=current.st_dev || directory.st_ino!=current.st_ino ||
            !stale(current)) return;
        for (const auto& f:files) {
            if (fstatat(fd,f.name.c_str(),&current,AT_SYMLINK_NOFOLLOW) ||
                current.st_ino!=f.inode || !stale(current) ||
                unlinkat(fd,f.name.c_str(),0)) return;
        }
        if (fstatat(fd,".lock",&current,AT_SYMLINK_NOFOLLOW) ||
            current.st_ino!=owner.st_ino || unlinkat(fd,".lock",0)) return;
        if (!lstat(sibling.c_str(),&current) && directory.st_dev==current.st_dev &&
            directory.st_ino==current.st_ino) ::rmdir(sibling.c_str());
    }
    void prune_stale_namespaces() {
        if (!enabled || !stale_namespace_sec || !is_namespace_name(dir.filename().string())) return;
        auto parent=dir.parent_path();
        if (parent.empty()) return;
        const auto now=std::time(nullptr);
        std::error_code ec;
        for (const auto& entry:std::filesystem::directory_iterator(parent,ec)) {
            const auto& sibling=entry.path();
            if (sibling!=dir && is_namespace_name(sibling.filename().string()))
                prune_one(sibling,now);
        }
    }
    // Run only on the writer. Reference-count by walking committed manifests
    // newest first. Unpublished/torn checkpoints are never needed on restart.
    void collect() {
        std::unique_lock<std::shared_mutex> flk(fs_mu);
        std::error_code ec;
        std::vector<std::pair<std::filesystem::file_time_type,Path>> manifests;
        for (auto& e:std::filesystem::directory_iterator(dir,ec)) {
            if (!cache_filename(e.path().filename().string()) ||
                !std::filesystem::is_regular_file(e.symlink_status(ec))) continue;
            if (e.path().extension()==".idx") manifests.emplace_back(e.last_write_time(ec),e.path());
            if (e.path().extension()==".tmp" && e.is_regular_file(ec)) std::filesystem::remove(e.path(),ec);
        }
        std::sort(manifests.rbegin(),manifests.rend());
        uint64_t used=0;
        std::unordered_set<std::string> keep;
        for (const auto& item:manifests) {
            const auto& file=item.second;
            Manifest m;
            int pos=atoi(file.filename().c_str());
            if (!manifest_unlocked(file,pos,m)) {std::filesystem::remove(file,ec);continue;}
            std::vector<Path> files{state(m.h.state)};
            for (auto& d:m.pages) files.push_back(page(d));
            uint64_t extra = index_size(m.h.pos, m.h.image_count);
            for (auto& f:files) if (!keep.count(f.string())) {
                auto n=std::filesystem::file_size(f,ec);
                if (ec || n>cap) {extra=cap+1; break;}
                extra+=n;
            }
            if (used+extra>cap) {std::filesystem::remove(file,ec);continue;}
            for (auto& f:files) keep.insert(f.string());
            used+=extra;
        }
        for (auto it=staging.begin();it!=staging.end();) {
            if (auto live=it->lock()) { keep.insert(live->begin(),live->end()); ++it; }
            else it=staging.erase(it);
        }
        for (auto& e:std::filesystem::directory_iterator(dir,ec)) {
            auto ext=e.path().extension();
            if ((ext==".state" || ext==".kv") && !keep.count(e.path().string()) &&
                cache_filename(e.path().filename().string()) &&
                std::filesystem::is_regular_file(e.symlink_status(ec))) std::filesystem::remove(e.path(),ec);
        }
    }
};
} // namespace q4t
