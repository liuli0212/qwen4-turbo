#include "engine_impl.hpp"

namespace q4t {

bool Qwen4Engine::Impl::settle_save(Branch& branch) {
    if (!branch.ticket) return true;
    if (!branch.ticket->load()) store.flush();
    const int committed = branch.ticket->load();
    branch.ticket.reset();
    if (committed) branch.saved_pos = committed;
    return committed != 0;
}

// A prefill can stage complete groups without a snapshot. Only a committed
// snapshot can publish the recurrent state and index.
bool Qwen4Engine::Impl::save_ssd_checkpoint(Branch& branch, int spacing, int stage_end) {
    const int n = stage_end ? stage_end : branch.save_position(store);
    const auto* point = stage_end ? nullptr : branch.point_at(n);
    if (!stage_end && !point) return true;
    settle_save(branch);
    if (branch.approximate || !can_write_ssd(branch, n) || n > int(branch.prefix.size())) return true;
    if (!stage_end && slot::in_any_span(branch.images, n)) return true;
    if (!spacing) spacing = int(store.stride);
    if (branch.saved_pos && n - branch.saved_pos < spacing) return true;

    const size_t num_pages = (n + 255) / 256;
    constexpr size_t reserve = 192ULL << 20;
    if (num_pages * bytes_per_page + reserve > store.cap || !store.room(reserve)) {
        if (point) ++store.faults;
        return false;
    }
    if (!point && !branch.lease) branch.lease = store.begin_stage();
    auto& disk_groups = branch.disk_groups;
    const int groups = (n + PageStore::group - 1) / PageStore::group;
    // Only full groups preceding the common prefix are immutable.
    disk_groups.resize(std::min(disk_groups.size(), size_t(n / PageStore::group)));
    for (int g = 0; g < groups; ++g) {
        if (size_t(g) < disk_groups.size() && store.exists(disk_groups[g])) continue;
        const size_t first = size_t(g) * (PageStore::group / 256);
        const size_t count = std::min(size_t(PageStore::group / 256), num_pages - first);
        PageStore::Bytes data;
        data.reserve(count * bytes_per_page);
        auto copy = [&](id<MTLBuffer> buf, size_t stride, KvBufferKind kind) {
            const size_t off = first * stride;
            // Never persist uncommitted rows from the last (partial) page.
            const size_t rows = std::min(count * 256u, size_t(n) - first * 256u);
            const auto* src = static_cast<const uint8_t*>(buf.contents) + off;
            if ((kind == KvBufferKind::Key || kind == KvBufferKind::Value) && (rows % 256u)) {
                // Layout is [page][kv_head][token][256], not token-major.
                // Zero the uncommitted tail of BOTH K/V heads separately.
                const size_t full = (count - 1u) * stride;
                const size_t head = stride / 2u;
                const size_t start = data.size();
                data.resize(start + count * stride, 0);
                auto* dst = data.data() + start;
                std::memcpy(dst, src, full);
                for (size_t h = 0; h < 2; ++h)
                    std::memcpy(dst + full + h * head, src + full + h * head, (rows % 256u) * (head / 256u));
            } else {
                const size_t len = (kind == KvBufferKind::IndexerBlock)
                    ? (rows / 4u) * (stride / 64u)
                    : rows * (stride / 256u);
                PageStore::append(data, src, len);
                data.resize(data.size() + count * stride - len, 0);
            }
        };
        visit_kv_buffers(branch, copy);
        auto digest = store.stage(std::move(data), branch.lease);
        if (size_t(g) < disk_groups.size())
            disk_groups[g] = digest;
        else
            disk_groups.push_back(digest);
    }
    if (!point) return true;
    auto publish = [&](const Snapshot& s, PageStore::Lease lease, PageStore::Ticket after = {}) {
        const size_t count = (s.pos + PageStore::group - 1) / PageStore::group;
        std::vector<PageStore::Digest> pages(disk_groups.begin(), disk_groups.begin() + count);
        PageStore::Bytes buf;
        buf.reserve(sizeof(s.hidden) + s.states.nbytes() + s.tail.nbytes() + ik_tail_bytes(s.pos));
        PageStore::append(buf, s.hidden, sizeof(s.hidden));
        PageStore::append(buf, s.states.data(), s.states.nbytes());
        PageStore::append(buf, s.tail.data(), s.tail.nbytes());
        PageStore::append(buf, s.ik_tail.data(), ik_tail_bytes(s.pos));
        return store.publish(branch.prefix, s.pos, s.next, std::move(pages), std::move(buf),
                             std::move(lease), slot::spans_before(branch.images, s.pos), after);
    };
    branch.ticket = publish(*point, std::move(branch.lease));

    // On the first durable turn, keep one shorter restart point for prompts
    // that share a long header but diverge before the full input boundary.
    // Reuse an existing prefill snapshot and whole page groups only. Never
    // split a forward pass or advance the normal save stride for this copy.
    if (!branch.saved_pos && store.stride > 1 && point->turn_boundary &&
        num_pages * bytes_per_page + 2 * reserve <= store.cap) {
        // Prefer a prefix that actually served this request. On a cold
        // start fall back to the latest aligned point, as before.
        const Snapshot* prefix = nullptr;
        for (auto it = branch.points.rbegin(); it != branch.points.rend(); ++it) {
            const int pos = it->pos;
            if (pos < slot::prefix_interval || !can_write_ssd(branch, pos)) break;
            if (pos >= n || it->turn_boundary || pos % max_rows || pos % PageStore::group ||
                slot::in_any_span(branch.images, pos)) continue;
            if (!prefix || pos == branch.reused_pos) prefix = &*it;
            if (pos <= branch.reused_pos) break;
        }
        if (prefix && store.room(2 * reserve)) publish(*prefix, {}, branch.ticket);
    }
    if (n % PageStore::group) disk_groups.pop_back();
    return true;
}

bool Qwen4Engine::Impl::save_idle(Branch& branch, int spacing) {
    settle_save(branch);
    // No suspended clients during maintenance. A disconnect may have
    // left staged groups without a complete input boundary.
    if (branch.lease && (branch.points.empty() || branch.points.back().pos < branch.prompt_anchor)) {
        store.abandon(branch.lease);
        branch.prompt_anchor = -1;
    }
    const bool ok = save_ssd_checkpoint(branch, spacing);
    store.flush();
    return settle_save(branch) && ok;
}

bool Qwen4Engine::Impl::verify_ssd_checkpoint_files(PageStore::ReadSession& session,
                                                    const PageStore::Manifest& m, int pos) const {
    std::error_code ec;
    const size_t state_bytes = sizeof(Snapshot::hidden) + state_floats * sizeof(float) +
                               size_t(std::min(2047, pos)) * row * sizeof(uint16_t) + ik_tail_bytes(pos);
    if (std::filesystem::file_size(session.state(m.h.state), ec) != state_bytes || ec) return false;
    size_t pages = (size_t(pos) + QSA_PAGE_TOKENS - 1u) / QSA_PAGE_TOKENS;
    for (const auto& d : m.pages) {
        const size_t count = std::min(pages, size_t(PageStore::group / QSA_PAGE_TOKENS));
        if (std::filesystem::file_size(session.page(d), ec) != count * bytes_per_page || ec) return false;
        pages -= count;
    }
    return pages == 0;
}

int Qwen4Engine::Impl::probe_ssd_checkpoint(const std::vector<int>& tokens,
                                            const std::vector<ImageSpan>& req_spans, int min_pos) {
    if (!can_read_ssd(int(tokens.size())) || min_pos >= int(tokens.size())) return 0;
    store.flush();
    PageStore::ReadSession session(store);
    const auto candidates = session.candidates(min_pos, int(tokens.size()));
    for (int n : candidates) {
        if (slot::in_any_span(req_spans, n)) continue;
        const auto spans = slot::spans_before(req_spans, n);
        const auto file = session.index(tokens.data(), n, spans);
        PageStore::Manifest m;
        if (!session.manifest(file, n, m, tokens.data(), &spans)) continue;
        if (verify_ssd_checkpoint_files(session, m, n)) return n;
    }
    return 0;
}

bool Qwen4Engine::Impl::load_ssd_checkpoint(const std::vector<int>& tokens,
                                            const std::vector<ImageSpan>& req_spans, int min_pos) {
    auto& branch = current();
    if (!can_read_ssd(int(tokens.size())) || min_pos >= int(tokens.size())) return false;
    // Drain any cross-branch background writes/collections first, then hold
    // a shared filesystem lock so collect() cannot unlink files mid-restore.
    store.flush();
    PageStore::ReadSession session(store);
    const auto candidates = session.candidates(min_pos, int(tokens.size()));
    if (!min_pos) ssd_candidates = int(candidates.size());
    struct RestoreGuard {
        Impl& impl;
        bool dirty = false;
        bool committed = false;
        ~RestoreGuard() {
            if (dirty && !committed) impl.invalidate_current_branch();
        }
    } guard{*this};
    for (int n : candidates) {
        if (slot::in_any_span(req_spans, n)) continue;
        auto spans = slot::spans_before(req_spans, n);
        const auto file = session.index(tokens.data(), n, spans);
        PageStore::Manifest m;
        if (!session.manifest(file, n, m, tokens.data(), &spans)) {
            std::error_code ec;
            if (std::filesystem::is_regular_file(file, ec)) ++store.faults;
            continue;
        }
        Snapshot s{};
        s.turn_boundary = true;
        s.pos = n;
        s.next = m.h.next;
        s.hist[0] = tokens[n - 2];
        s.hist[1] = tokens[n - 1];
        const size_t tail = size_t(std::min(2047, n)) * row;
        const size_t states_bytes = state_floats * sizeof(float);
        const size_t tail_bytes = tail * sizeof(uint16_t);
        PageStore::Bytes buf;
        const auto state = session.state(m.h.state);
        if (!session.read_checked(state, sizeof(s.hidden) + states_bytes + tail_bytes + ik_tail_bytes(n), buf, &m.h.state)) {
            ++store.faults;
            continue;
        }
        std::memcpy(s.hidden, buf.data(), sizeof(s.hidden));
        s.states.resize_uninit(state_floats);
        s.tail.resize_uninit(tail);
        std::memcpy(s.states.data(), buf.data() + sizeof(s.hidden), states_bytes);
        std::memcpy(s.tail.data(), buf.data() + sizeof(s.hidden) + states_bytes, tail_bytes);
        std::memcpy(s.ik_tail.data(), buf.data() + buf.size() - ik_tail_bytes(n), ik_tail_bytes(n));
        PageStore::Bytes().swap(buf);
        // Ensure K/V buffers are writable (even after INT8 pack_idle) and
        // avoid moving the just-restored prefix again on the first chunk.
        // Arm RestoreGuard before the first destructive mutation so any
        // allocation, I/O, copy or state-transfer failure leaves the slot
        // cleanly invalidated instead of exposing half-overwritten KV.
        guard.dirty = true;
        const bool reserve_prompt = !branch.transient && tokens.size() >= kv::threshold;
        ensure_kv_pages(reserve_prompt ? int(tokens.size()) : n, PageUse::Restore);
        bool valid = true;
        for (size_t g = 0; g < m.pages.size(); ++g) {
            const size_t first = g * (PageStore::group / 256);
            const size_t count = std::min(size_t(PageStore::group / 256), size_t((n + 255) / 256) - first);
            auto& d = m.pages[g];
            if (!session.read_checked(session.page(d), bytes_per_page * count, buf, &d)) {
                // Live buffers may already contain a partially restored prefix.
                ++store.faults;
                branch.points.clear();
                pending.clear();
                branch.prefix.clear();
                branch.images.clear();
                branch.disk_groups.clear();
                branch.saved_pos = cur_pos = 0;
                valid = false;
                break;
            }
            size_t off = 0;
            auto copy = [&](id<MTLBuffer> dst, size_t stride, KvBufferKind) {
                std::memcpy(static_cast<uint8_t*>(dst.contents) + first * stride, buf.data() + off, count * stride);
                off += count * stride;
            };
            visit_kv_buffers(branch, copy);
        }
        if (!valid) continue;
        branch.points.clear();
        pending.clear();
        branch.prefix.assign(tokens.begin(), tokens.begin() + n);
        branch.images = std::move(spans);
        transfer(s, false);
        cur_pos = branch.saved_pos = n;
        next_id = s.next;
        branch.uid = ++next_branch_uid;
        branch.dflash_valid_pos = 0;
        dflash_cap_end_pos = -1;
        branch.disk_groups = std::move(m.pages);
        if (n % PageStore::group) branch.disk_groups.pop_back();
        branch.points.push_back(std::move(s));
        guard.committed = true;
        if (!branch.transient) session.touch(file);
        store.restored += n;
        return true;
    }
    return false;
}

} // namespace q4t
