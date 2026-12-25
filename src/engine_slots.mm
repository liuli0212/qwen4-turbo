#include "engine_impl.hpp"
#include "diagnostics.hpp"
#include <sys/sysctl.h>

namespace q4t {

// Append preserves the live prefix. Restore overwrites it under RestoreGuard,
// including when a parked branch has packed K/V and no writable buffers.
void Qwen4Engine::Impl::ensure_kv_pages(int needed_tokens, PageUse use) {
    auto& branch = current();
    const bool restore = use == PageUse::Restore;
    for (auto& lc : branch.kv) {
        const uint32_t pages = kv::pages(lc.cap_pages, needed_tokens, slot_limit);
        if (pages == lc.cap_pages) {
            if (!restore) continue;
            if (lc.k_cache && lc.v_cache && lc.iblk_cache) {
                lc.cold_k = {};
                lc.cold_v = {};
                continue;
            }
        }

        // Replace one complete layer at a time to bound peak memory.
        @autoreleasepool {
            QsaCache next;
            init_qsa_layer_pages(next, pages);
            if (!restore && lc.k_cache) {
                const uint32_t live = (cur_pos + QSA_PAGE_TOKENS - 1) / QSA_PAGE_TOKENS;
                const size_t keep = std::min(lc.cap_pages, live + 1);
                parallel_copy(next.k_cache.contents, lc.k_cache.contents, keep * K_PAGE_BYTES);
                parallel_copy(next.v_cache.contents, lc.v_cache.contents, keep * K_PAGE_BYTES);
                parallel_copy(next.iblk_cache.contents, lc.iblk_cache.contents, keep * IBLK_PAGE_BYTES);
                next.built_blocks = lc.built_blocks;
            }
            lc = std::move(next);
        }
    }
    if (restore) branch.approximate = false;
    const uint32_t blocks = kv::score_blocks(qsa_scores_cap_blocks, needed_tokens, slot_limit);
    if (blocks > qsa_scores_cap_blocks) {
        scratch.qsa_scores = alloc_buf(max_rows * size_t(blocks) * sizeof(uint16_t));
        qsa_scores_cap_blocks = blocks;
    }
}

void Qwen4Engine::Impl::invalidate_current_branch() {
    auto& branch = current();
    // A failed restore can fall back to prefill within this same request.
    const auto occupied = branch.occupied;
    const bool transient = branch.transient;
    const int anchor = branch.prompt_anchor;
    discard(branch);
    branch.occupied = occupied;
    branch.transient = transient;
    branch.prompt_anchor = anchor;
    branch.kv.resize(qsa_count());
    pending.clear();
    cur_pos = 0;
    dflash_cap_end_pos = -1;
}

void Qwen4Engine::Impl::discard(Branch& branch) {
    store.abandon(branch.lease);
    branch = Branch{};
}

void Qwen4Engine::Impl::switch_to(int index) {
    if (active == index) return;
    branches[index].kv.resize(qsa_count());
    active = index;
    cur_pos = 0; // the shared recurrent buffers still belong to the previous slot
    dflash_cap_end_pos = -1;
    pending.clear();
}

// Invalidate descendants before any writes to the shared prefix.
void Qwen4Engine::Impl::rewind_branch(int pos) {
    auto& branch = current();
    auto& points = branch.points;
    while (!points.empty() && points.back().pos > pos) {
        release_snap(std::move(points.back()));
        points.pop_back();
    }
    branch.truncate_prefix(pos);
    auto& groups = branch.disk_groups;
    groups.resize(std::min(groups.size(), size_t(pos / PageStore::group)));
    if (pos < branch.saved_pos) branch.saved_pos = 0;
}

void Qwen4Engine::Impl::pack_idle(Branch& branch) {
    if (branch.points.empty() || branch.approximate) return;
    const int pos = branch.points.back().pos;
    if (pos < 16384) return;
    // Round only at complete page boundaries. Each page contains two heads.
    const size_t old = size_t((pos - 8192) / 256) * 256u * 512u;
    const size_t total = size_t((pos + 255) / 256) * 256u * 512u;
    for (auto& lc : branch.kv) {
        if (!lc.k_cache || !lc.v_cache) continue;
        lc.cold_k.pack(static_cast<const uint16_t*>(lc.k_cache.contents), old, total);
        lc.k_cache = nil;
        lc.cold_v.pack(static_cast<const uint16_t*>(lc.v_cache.contents), old, total);
        lc.v_cache = nil;
    }
    branch.approximate = true; // never publish packed data as exact
}

void Qwen4Engine::Impl::unpack_kv() {
    for (auto& lc : current().kv) {
        if (lc.cold_k.codes.empty()) continue;
        const size_t bytes = size_t(lc.cap_pages) * K_PAGE_BYTES;
        id<MTLBuffer> nk = alloc_buf(bytes);
        id<MTLBuffer> nv = alloc_buf(bytes);
        lc.cold_k.unpack_and_clear(static_cast<uint16_t*>(nk.contents), bytes / 2u);
        lc.cold_v.unpack_and_clear(static_cast<uint16_t*>(nv.contents), bytes / 2u);
        lc.k_cache = nk;
        lc.v_cache = nv;
    }
}

void Qwen4Engine::Impl::transfer(Snapshot& point, bool save) {
    wait_pending_rollback();
    constexpr size_t ple_floats  = arch::ple_conv_hist_rows * arch::ple_conv_channels;
    constexpr size_t conv_floats = arch::lin_conv_hist * arch::lin_conv_channels;
    constexpr size_t ssm_floats  = arch::lin_v_heads * arch::lin_head_dim * arch::lin_head_dim;
    constexpr size_t lin_stride  = conv_floats + ssm_floats;
    const size_t nlin = linear.size();
    const size_t total_floats = ple_floats + nlin * lin_stride;
    // Four-row alignment keeps even a wrapped tail contiguous.
    const size_t bytes = ik_tail_bytes(point.pos) / arch::num_qsa_layers;
    if (bytes) {
        const size_t offset = (uint32_t(point.pos & ~3) % ik_rows) * ik_row_bytes;
        for (size_t i = 0; i < scratch.ik_ring.size(); ++i) {
            auto* live = static_cast<uint8_t*>(scratch.ik_ring[i].contents) + offset;
            auto* saved = point.ik_tail.data() + i * bytes;
            if (save) std::memcpy(saved, live, bytes);
            else std::memcpy(live, saved, bytes);
        }
    }
    if (save) point.states.resize_uninit(total_floats);
    float* base = point.states.data();
    if (save) std::memcpy(base, ple_conv_state.contents, ple_floats * sizeof(float));
    else      std::memcpy(ple_conv_state.contents, base, ple_floats * sizeof(float));

    LinearCache* caches_ptr = linear.data();
    dispatch_apply(nlin, DISPATCH_APPLY_AUTO, ^(size_t k) {
        auto& lc = caches_ptr[k];
        float* dst = base + ple_floats + k * lin_stride;
        void* conv_p = lc.conv_state[lc.conv_ping].contents;
        void* ssm_p  = lc.ssm_state[lc.ssm_ping].contents;
        if (save) {
            std::memcpy(dst, conv_p, conv_floats * sizeof(float));
            std::memcpy(dst + conv_floats, ssm_p, ssm_floats * sizeof(float));
        } else {
            std::memcpy(conv_p, dst, conv_floats * sizeof(float));
            std::memcpy(ssm_p, dst + conv_floats, ssm_floats * sizeof(float));
        }
    });
    if (!save) {
        for (auto& lc : current().kv) lc.built_blocks = uint32_t(point.pos / 4);
    }
    if (save) std::copy_n(ple_tok_hist, 2, point.hist);
    else      std::copy_n(point.hist, 2, ple_tok_hist);
}

// Keep a common prefix through long prefills. Discard intermediate
// checkpoints before completed turns, never the current anchor or input.
std::deque<Qwen4Engine::Impl::Snapshot>::iterator Qwen4Engine::Impl::eviction_candidate() {
    auto& points = current().points;
    auto oldest = points.end();
    auto prefix = points.end();
    for (auto it = points.begin(); it != points.end(); ++it) {
        if (it->pos == current().prompt_anchor || it->pos == input_end) continue;
        if (it->pos == slot::prefix_interval) prefix = it;
        else if (!it->turn_boundary) return it;
        else if (oldest == points.end()) oldest = it;
    }
    return oldest != points.end() ? oldest : prefix;
}

void Qwen4Engine::Impl::checkpoint_capture() {
    const auto* data = static_cast<const float*>(scratch.dflash_cap.contents);
    const int keep = std::min(2047, last_dflash_cap_len);
    checkpoint_from(data + size_t(last_dflash_cap_len - keep) * row, size_t(keep) * row);
}

void Qwen4Engine::Impl::checkpoint_from(const float* recent_data, size_t recent_total_floats) {
    wait_pending_rollback();
    auto& points = current().points;
    if (cur_pos != int(current().prefix.size())) throw std::logic_error("Prefix state mismatch");
    const size_t wanted = size_t(std::min(2047, cur_pos)) * row;
    const size_t recent = std::min(wanted, recent_total_floats);
    // Recycle the victim immediately unless we still need its draft tail.
    auto drop = points.size() >= slot::snapshot_limit ? eviction_candidate() : points.end();
    Snapshot s;
    if (drop != points.end() && drop + 1 != points.end() && snap_pool.empty()) {
        s = std::move(*drop);
        points.erase(drop);
        drop = points.end();
    } else {
        s = acquire_snap();
    }

    s.turn_boundary = false; // recycled storage
    s.pos = cur_pos;
    s.next = next_id;
    std::memcpy(s.hidden, static_cast<const float*>(scratch.mixed.contents) + arch::hidden_size * hidden_index,
                sizeof(s.hidden));
    s.tail.resize_uninit(wanted);
    const size_t old_n = wanted - recent;
    if (old_n > 0) {
        const auto& old = points.back().tail;
        parallel_memcpy_floats(s.tail.data(), old.data() + (old.size() - old_n), old_n);
    }
    if (recent > 0) {
        parallel_memcpy_floats(s.tail.data() + old_n, recent_data + (recent_total_floats - recent), recent);
    }
    transfer(s, true);

    if (drop != points.end()) {
        release_snap(std::move(*drop));
        points.erase(drop);
    }
    points.push_back(std::move(s));
}

// Check the committed manifest and component sizes without re-reading
// several GiB of KV. The normal restore path still verifies each digest.
bool Qwen4Engine::Impl::recovery_available(const Branch& branch, int target) {
    const int pos = branch.saved_pos;
    if (!pos || target - pos >= int(store.idle_stride)) return false;
    const auto& prefix = branch.prefix;
    if (!can_read_ssd(pos) || pos > int(prefix.size()) || slot::in_any_span(branch.images, pos)) return false;
    const auto spans = slot::spans_before(branch.images, pos);
    PageStore::ReadSession session(store);
    PageStore::Manifest m;
    if (!session.manifest(session.index(prefix.data(), pos, spans), pos, m, prefix.data(), &spans))
        return false;
    return verify_ssd_checkpoint_files(session, m, pos);
}

// Never publish a read-only fork or a partial prefill during reclamation.
bool Qwen4Engine::Impl::prepare_reclaim(int index) {
    auto& branch = branches[index];
    if (branch.lease || !settle_save(branch)) return false;
    const auto& points = branch.points;
    if (branch.transient) {
        // Scratch work can be dropped unless it protects a live parent.
        for (auto it = points.rbegin(); it != points.rend(); ++it)
            if (it->turn_boundary) return recovery_available(branch, it->pos);
        return true;
    }
    if (points.empty()) return branch.prefix.empty();
    if (points.back().pos < cache_min_tokens) return true;

    const int target = branch.save_position(store);
    if (!can_write_ssd(branch, target) || target > int(branch.prefix.size())) return false;
    if (!branch.saved_pos || target - branch.saved_pos >= int(store.idle_stride)) {
        auto* point = branch.point_at(target);
        if (branch.approximate || !point || !point->turn_boundary) return false;
        if (!save_idle(branch, store.idle_stride)) return false;
    }
    return recovery_available(branch, target);
}

static size_t snapshot_bytes(const auto& snapshots) {
    size_t bytes = 0;
    for (const auto& s : snapshots)
        bytes += sizeof(s) + (s.states.capacity() + s.tail.capacity()) * sizeof(float);
    return bytes;
}

struct BranchMemory {
    size_t capacity_tokens = 0;
    size_t kv_bytes = 0;
    size_t packed_bytes = 0;
    size_t snap_bytes = 0;
};

static BranchMemory measure_branch_memory(const auto& branch) {
    BranchMemory m;
    for (const auto& lc : branch.kv) {
        m.capacity_tokens = size_t(lc.cap_pages) * kv::page_tokens;
        m.kv_bytes += lc.k_cache.length + lc.v_cache.length + lc.iblk_cache.length;
        for (const auto* cold : {&lc.cold_k, &lc.cold_v})
            m.packed_bytes += cold->codes.capacity() + cold->scales.capacity() * sizeof(float) +
                              cold->tail.capacity() * sizeof(uint16_t);
    }
    m.kv_bytes += m.packed_bytes;
    m.snap_bytes = snapshot_bytes(branch.points);
    return m;
}

void Qwen4Engine::Impl::report_memory() const {
    const double now = monotonic_seconds();
    std::array<BranchMemory, slot::count> stats;
    size_t total_kv = 0, total_snap = 0;
    for (int i = 0; i < slot::count; ++i) {
        stats[i] = measure_branch_memory(branches[i]);
        total_kv += stats[i].kv_bytes;
        total_snap += stats[i].snap_bytes;
    }
    printf(",\"memory\":{\"active_slot\":%d,\"kv_bytes\":%zu,\"snapshot_bytes\":%zu,"
           "\"score_bytes\":%zu,\"ik_ring_bytes\":%zu,\"pool_bytes\":%zu,"
           "\"reclaimed\":%llu,\"deferred\":%llu,\"released_bytes\":%llu,\"slots\":[",
           active, total_kv, total_snap,
           size_t(scratch.qsa_scores.length),
           ik_rows * ik_row_bytes * scratch.ik_ring.size(),
           snapshot_bytes(snap_pool),
           (unsigned long long)reclaim_count,
           (unsigned long long)reclaim_deferred,
           (unsigned long long)reclaim_released_bytes);
    for (int i = 0; i < slot::count; ++i) {
        const auto& branch = branches[i];
        const auto& m = stats[i];
        const bool occupied = !branch.prefix.empty() || !branch.points.empty();
        printf("%s{\"slot\":%d,\"tokens\":%zu,\"capacity_tokens\":%zu,"
               "\"kv_bytes\":%zu,\"packed_bytes\":%zu,\"snapshots\":%zu,"
               "\"snapshot_bytes\":%zu,\"transient\":%s,\"idle_seconds\":",
               i ? "," : "", i, branch.prefix.size(), m.capacity_tokens,
               m.kv_bytes, m.packed_bytes, branch.points.size(), m.snap_bytes,
               branch.transient ? "true" : "false");
        if (occupied && branch.last_used_sec >= 0.0)
            printf("%lld}", (long long)std::max(0.0, now - branch.last_used_sec));
        else
            printf("null}");
    }
    printf("]}");
}

void Qwen4Engine::reset_cache() {
    auto& x = *impl_;
    x.wait_pending_rollback();
    auto& branch = x.current();
    x.store.abandon(branch.lease);
    for (auto& point : branch.points) x.release_snap(std::move(point));
    branch.points.clear();
    branch.reused_pos = branch.saved_pos = 0;
    branch.last_used_sec = -1.0;
    branch.reclaim_retry_sec = 0.0;
    branch.ticket.reset();
    branch.approximate = false;
    branch.uid = ++x.next_branch_uid;
    branch.dflash_valid_pos = 0;
    branch.disk_groups.clear();
    branch.prefix.clear();
    branch.images.clear();
    for (auto& lc : branch.kv) {
        if (!lc.cold_k.codes.empty()) lc = QsaCache{};
        lc.built_blocks = 0;
    }

    x.dflash_cap_end_pos = -1;
    x.pending.clear();
    x.cur_pos = 0;
    x.ple_tok_hist[0] = x.ple_tok_hist[1] = cfg_.eos_token_id;
    std::memset(x.ple_conv_state.contents, 0, arch::ple_conv_hist_rows * arch::ple_conv_channels * sizeof(float));
    for (auto& lc : x.linear) {
        lc.conv_ping = lc.ssm_ping = 0;
        std::memset(lc.conv_state[0].contents, 0, arch::lin_conv_hist * arch::lin_conv_channels * sizeof(float));
        std::memset(lc.ssm_state[0].contents, 0, arch::lin_v_heads * arch::lin_head_dim * arch::lin_head_dim * sizeof(float));
    }
}

void Qwen4Engine::persist_cache() {
    auto& x = *impl_;
    x.wait_pending_rollback();
    auto& branch = x.current();
    if (branch.points.empty() || branch.transient) return;
    // Protect the input and committed suffix even when SSD caching is off.
    branch.points.back().turn_boundary = true;
    if (auto* anchor = branch.point_at(branch.prompt_anchor)) anchor->turn_boundary = true;
    if (x.store.enabled) x.save_ssd_checkpoint(branch);
}

static int memory_pressure() {
    int level = 1;
    size_t size = sizeof(level);
    return sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, nullptr, 0) ? 1 : level;
}

Qwen4Engine::MaintenanceResult Qwen4Engine::maintain(std::string action, int reclaim_seconds) {
    auto& x = *impl_;
    auto& idle = x.idle;
    const bool automatic = action == "AUTO";
    if (automatic)
        action = idle.choose(Impl::monotonic_seconds(), memory_pressure(), phys_footprint_gb(), x.store.enabled);
    MaintenanceResult result{action};
    if (action == "NONE" && automatic) return result;
    if (action == "RECLAIM") {
        result.ok = reclaim_idle(automatic ? idle.slot_seconds : reclaim_seconds);
        if (automatic && !result.ok) return {"NONE"};
        return result;
    }

    result.unload = action == "UNLOAD" || action == "EVICT";
    result.trimmed = action == "TRIM" || action == "DROP" || action == "PACK";
    if (action == "SAVE") {
        result.ok = x.store.enabled && save_and_trim(false, 1);
    } else if (action == "FLUSH" || action == "DROP" || action == "EVICT") {
        // Under pressure drain outstanding writes without starting new ones.
        result.ok = save_and_trim(action == "DROP", 0);
    } else if (action == "IDLESAVE" || action == "UNLOAD" || action == "TRIM" || action == "PACK") {
        result.ok = save_and_trim(action == "TRIM", x.store.idle_stride);
        if (action == "PACK" && result.ok)
            for (auto& branch : x.branches) x.pack_idle(branch);
    } else {
        throw std::invalid_argument("Unknown maintenance action");
    }
    idle.record(action, result.ok, Impl::monotonic_seconds());
    return result;
}

bool Qwen4Engine::save_and_trim(bool trim, int spacing) {
    auto& x = *impl_;
    x.wait_pending_rollback();
    bool ok = true;
    if (x.store.enabled && spacing > 0) {
        // Prioritize the active conversation under a tight SSD quota.
        ok = x.save_idle(x.current(), spacing);
        for (int i = 0; i < slot::count; ++i) {
            if (i == x.active || x.branches[i].points.empty()) continue;
            if (!x.save_idle(x.branches[i], spacing)) ok = false;
        }
    }
    x.store.flush();
    if (trim) {
        for (auto& branch : x.branches) x.discard(branch);
        x.switch_to(0);
        reset_cache();
        x.rebuild_positions({}, 0);
        x.snap_pool.clear();
        x.current().kv.resize(x.qsa_count());
        for (auto& lc : x.current().kv) x.init_qsa_layer_pages(lc, 4);
        x.qsa_scores_cap_blocks = 2048;
        x.scratch.qsa_scores = x.alloc_buf(x.max_rows * 2048u * sizeof(uint16_t));
    }
    return ok;
}

void Qwen4Engine::close_slot(int index, bool finish) {
    auto& x = *impl_;
    auto& branch = x.branches[index];
    if (index == x.active) {
        checkpoint();
        if (finish) persist_cache();
    }
    if (!finish) {
        branch.prompt_anchor = -1;
        x.store.abandon(branch.lease);
    }
    if (!branch.prefix.empty() || !branch.points.empty()) {
        branch.last_used_sec = Impl::monotonic_seconds();
        branch.reclaim_retry_sec = 0.0;
    }
    branch.occupied = false;
    x.idle.used(Impl::monotonic_seconds());
}

bool Qwen4Engine::reclaim_idle(int min_idle_seconds) {
    auto& x = *impl_;
    const double now = Impl::monotonic_seconds();
    const int index = slot::pick_reclaim_candidate(
        x.branches, x.active, now, double(min_idle_seconds));
    if (index < 0) return false;
    auto& branch = x.branches[index];
    const auto mem = measure_branch_memory(branch);
    const size_t released = mem.kv_bytes + mem.snap_bytes;
    x.wait_pending_rollback();
    if (!x.prepare_reclaim(index)) {
        ++x.reclaim_deferred;
        branch.reclaim_retry_sec = now + slot::reclaim_retry_delay_sec;
        return false;
    }
    x.discard(branch);
    ++x.reclaim_count;
    x.reclaim_released_bytes += released;
    return true;
}

void Qwen4Engine::report_store() {
    if (std::getenv("Q4_SLOT_METRICS")) impl_->report_memory();
    auto& s = impl_->store;
    printf(",\"store\":{\"enabled\":%s,\"written_bytes\":%llu,\"restored_tokens\":%llu,\"errors\":%llu}",
           s.enabled ? "true" : "false",
           (unsigned long long)s.written.load(),
           (unsigned long long)s.restored.load(),
           (unsigned long long)s.faults.load());
}

void Qwen4Engine::checkpoint() {
    auto& x = *impl_;
    if (x.pending.empty()) {
        x.wait_pending_rollback();
        return;
    }
    x.checkpoint_from(x.pending.data(), x.pending.size());
    x.pending.clear();
}

void Qwen4Engine::record_commit(const std::vector<int>& tokens, int count, int next_token) {
    auto& x = *impl_;
    auto& prefix = x.current().prefix;
    prefix.insert(prefix.end(), tokens.begin(), tokens.begin() + count);
    x.next_id = next_token;
    x.hidden_index = uint32_t(count - 1);
    const auto* data = static_cast<const float*>(x.scratch.dflash_cap.contents);
    x.pending.insert(x.pending.end(), data, data + size_t(count) * Impl::row);
    if (x.pending.size() >= 384 * Impl::row) checkpoint();
}

int Qwen4Engine::load_dflash_tail(int max_rows, int& out_row_offset) {
    auto& x = *impl_;
    out_row_offset = 0;
    if (max_rows <= 0 || x.current().points.empty()) {
        x.last_dflash_cap_len = 0;
        return 0;
    }
    const auto& tail = x.current().points.back().tail;
    // A verified tool prefix can precede the first neural draft. Include
    // these accepted rows without forcing a full snapshot of recurrent state.
    const int avail = int((tail.size() + x.pending.size()) / Impl::row);
    const int want = std::min(max_rows, avail);
    if (want <= 0) {
        x.last_dflash_cap_len = 0;
        return 0;
    }
    if (x.dflash_cap_end_pos == x.cur_pos && x.last_dflash_cap_len >= want) {
        out_row_offset = x.last_dflash_cap_len - want;
        return want;
    }
    const size_t n_floats = size_t(want) * Impl::row;
    const size_t recent = std::min(n_floats, x.pending.size());
    const size_t prior = n_floats - recent;
    float* dst = static_cast<float*>(x.scratch.dflash_cap.contents);
    if (prior)  parallel_memcpy_floats(dst, tail.data() + (tail.size() - prior), prior);
    if (recent) parallel_memcpy_floats(dst + prior, x.pending.data() + (x.pending.size() - recent), recent);
    x.last_dflash_cap_len = want;
    x.dflash_cap_end_pos = x.cur_pos;
    return want;
}

} // namespace q4t
