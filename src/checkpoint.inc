    // Called only for committed states, never for speculative KV rows.
    static constexpr size_t bytes_per_page = 10 * (2 * K_PAGE_BYTES + IK_PAGE_BYTES + IBLK_PAGE_BYTES);
    static constexpr size_t state_floats = 30 * (3 * 8192 + 32 * 128 * 128) + 9 * 8192;
    bool can_read_ssd(int n) const { return store.enabled && n >= int(store.minimum); }
    bool can_write_ssd(const Branch& branch, int n) const { return !branch.transient && can_read_ssd(n); }

    bool settle_save(Branch& branch) {
        if (!branch.ticket) return true;
        if (!branch.ticket->load()) store.flush();
        const int committed = branch.ticket->load();
        branch.ticket.reset();
        if (committed) branch.saved_pos = committed;
        return committed != 0;
    }

    static void visit_kv_buffers(Branch& branch, const auto& copy) {
        for (auto& lc : branch.kv) {
            copy(lc.k_cache, K_PAGE_BYTES);
            copy(lc.v_cache, K_PAGE_BYTES);
            copy(lc.ik_cache, IK_PAGE_BYTES);
            copy(lc.iblk_cache, IBLK_PAGE_BYTES);
        }
    }

    // A prefill can stage complete groups without a snapshot. Only a committed
    // snapshot can publish the recurrent state and index.
    bool save_ssd_checkpoint(Branch& branch, int spacing = 0, int stage_end = 0) {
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
            size_t first = g * (PageStore::group / 256);
            size_t count = std::min(size_t(PageStore::group / 256), num_pages - first);
            PageStore::Bytes data;
            data.reserve(count * bytes_per_page);
            auto copy = [&](id<MTLBuffer> buf, size_t stride) {
                size_t off = first * stride;
                // Never persist uncommitted rows from the last (partial) page.
                size_t rows = std::min(count * 256, size_t(n) - first * 256);
                auto src = (const uint8_t*)buf.contents + off;
                if (stride == K_PAGE_BYTES && rows % 256) {
                    // Layout is [page][kv_head][token][256], not token-major.
                    // Zero the uncommitted tail of BOTH K/V heads separately.
                    const size_t full = (count - 1) * stride;
                    const size_t head = stride / 2;
                    size_t start = data.size();
                    data.resize(start + count * stride, 0);
                    auto dst = data.data() + start;
                    memcpy(dst, src, full);
                    for (size_t h = 0; h < 2; ++h)
                        memcpy(dst + full + h * head, src + full + h * head, (rows % 256) * (head / 256));
                } else {
                    size_t len =
                        (stride == IBLK_PAGE_BYTES ? (rows / 4) * (stride / 64) : rows * (stride / 256));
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
        const auto& s = *point;
        PageStore::Bytes buf;
        buf.reserve(sizeof(s.hidden) + (s.states.size() + s.tail.size()) * 4);
        PageStore::append(buf, s.hidden, sizeof(s.hidden));
        PageStore::append(buf, s.states.data(), s.states.size() * 4);
        PageStore::append(buf, s.tail.data(), s.tail.size() * 4);
        auto spans = slot::spans_before(branch.images, n);
        branch.ticket =
            store.publish(branch.prefix, n, s.next, disk_groups, std::move(buf),
                          std::move(branch.lease), std::move(spans));
        if (n % PageStore::group) disk_groups.pop_back();
        return true;
    }

    bool save_idle(Branch& branch, int spacing) {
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

    int probe_ssd_checkpoint(const std::vector<int>& tokens,
                             const std::vector<ImageSpan>& req_spans, int min_pos) {
        if (!can_read_ssd(int(tokens.size())) || min_pos >= int(tokens.size())) return 0;
        store.flush();
        std::shared_lock<std::shared_mutex> flk(store.fs_mu);
        const auto candidates = store.candidates_unlocked(min_pos, int(tokens.size()));
        for (int n : candidates) {
            if (slot::in_any_span(req_spans, n)) continue;
            auto spans = slot::spans_before(req_spans, n);
            auto file = store.index(tokens.data(), n, spans);
            PageStore::Manifest m;
            if (!store.manifest_unlocked(file, n, m, tokens.data(), &spans)) continue;
            std::error_code ec;
            const size_t state_bytes =
                sizeof(Snapshot::hidden) + (state_floats + size_t(std::min(2047, n)) * row) * sizeof(float);
            if (fs::file_size(store.state(m.h.state), ec) != state_bytes || ec) continue;
            size_t pages = (n + QSA_PAGE_TOKENS - 1) / QSA_PAGE_TOKENS;
            bool ok = true;
            for (const auto& d : m.pages) {
                const size_t count = std::min(pages, size_t(PageStore::group / QSA_PAGE_TOKENS));
                if (fs::file_size(store.page(d), ec) != count * bytes_per_page || ec) {
                    ok = false;
                    break;
                }
                pages -= count;
            }
            if (ok && pages == 0) return n;
        }
        return 0;
    }

    bool load_ssd_checkpoint(const std::vector<int>& tokens,
                             const std::vector<ImageSpan>& req_spans, int min_pos) {
        auto& branch = current();
        if (!can_read_ssd(int(tokens.size())) || min_pos >= int(tokens.size())) return false;
        // Drain any cross-branch background writes/collections first, then hold
        // a shared filesystem lock so collect() cannot unlink files mid-restore.
        store.flush();
        std::shared_lock<std::shared_mutex> flk(store.fs_mu);
        const auto candidates = store.candidates_unlocked(min_pos, int(tokens.size()));
        if (!min_pos && std::getenv("Q4_PERF_STATS")) printf("CANDIDATES %zu\n", candidates.size());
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
            auto file = store.index(tokens.data(), n, spans);
            PageStore::Manifest m;
            if (!store.manifest_unlocked(file, n, m, tokens.data(), &spans)) {
                std::error_code ec;
                if (fs::is_regular_file(file, ec)) ++store.faults;
                continue;
            }
            Snapshot s{};
            s.turn_boundary = true;
            s.pos = n;
            s.next = m.h.next;
            s.hist[0] = tokens[n - 2];
            s.hist[1] = tokens[n - 1];
            size_t tail = std::min(2047, n) * row;
            PageStore::Bytes buf;
            auto state = store.state(m.h.state);
            if (!store.read_checked_unlocked(state, sizeof(s.hidden) + (state_floats + tail) * 4, buf,
                                             &m.h.state)) {
                ++store.faults;
                continue;
            }
            memcpy(s.hidden, buf.data(), sizeof(s.hidden));
            s.states.resize_uninit(state_floats);
            s.tail.resize_uninit(tail);
            memcpy(s.states.data(), buf.data() + sizeof(s.hidden), state_floats * 4);
            memcpy(s.tail.data(), buf.data() + sizeof(s.hidden) + state_floats * 4, tail * 4);
            PageStore::Bytes().swap(buf);
            // Ensure K/V buffers are writable (even after INT8 pack_idle) and
            // avoid moving the just-restored prefix again on the first chunk.
            // Arm RestoreGuard before the first destructive mutation so any
            // allocation, I/O, copy or state-transfer failure leaves the slot
            // cleanly invalidated instead of exposing half-overwritten KV.
            guard.dirty = true;
            ensure_writable_kv_pages(!branch.transient && tokens.size() >= kv::threshold ? int(tokens.size()) : n);
            bool valid = true;
            for (size_t g = 0; g < m.pages.size(); ++g) {
                size_t first = g * (PageStore::group / 256);
                size_t count = std::min(size_t(PageStore::group / 256), size_t((n + 255) / 256) - first);
                auto& d = m.pages[g];
                if (!store.read_checked_unlocked(store.page(d), bytes_per_page * count, buf, &d)) {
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
                auto copy = [&](id<MTLBuffer> dst, size_t stride) {
                    memcpy((uint8_t*)dst.contents + first * stride, buf.data() + off, count * stride);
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
            branch.approximate = false;
            cur_pos = branch.saved_pos = n;
            next_id = s.next;
            branch.uid = ++next_branch_uid;
            branch.dflash_valid_pos = 0;
            dflash_cap_end_pos = -1;
            branch.disk_groups = std::move(m.pages);
            if (n % PageStore::group) branch.disk_groups.pop_back();
            branch.points.push_back(std::move(s));
            guard.committed = true;
            if (!branch.transient) store.touch_unlocked(file);
            store.restored += n;
            return true;
        }
        return false;
    }
