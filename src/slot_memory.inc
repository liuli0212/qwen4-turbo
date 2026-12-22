    // Check the committed manifest and component sizes without re-reading
    // several GiB of KV. The normal restore path still verifies each digest.
    bool recovery_available(const Branch& branch, int target) {
        const int pos = branch.saved_pos;
        if (!pos || target - pos >= int(store.idle_stride)) return false;
        const auto& prefix = branch.prefix;
        if (!can_read_ssd(pos) || pos > int(prefix.size()) || slot::in_any_span(branch.images, pos)) return false;
        const auto spans = slot::spans_before(branch.images, pos);
        std::shared_lock lock(store.fs_mu);
        PageStore::Manifest m;
        if (!store.manifest_unlocked(store.index(prefix.data(), pos, spans), pos, m, prefix.data(), &spans))
            return false;
        std::error_code ec;
        const size_t state_bytes =
            sizeof(Snapshot::hidden) + (state_floats + size_t(std::min(2047, pos)) * row) * sizeof(float);
        if (fs::file_size(store.state(m.h.state), ec) != state_bytes) return false;
        size_t pages = (pos + QSA_PAGE_TOKENS - 1) / QSA_PAGE_TOKENS;
        for (const auto& digest : m.pages) {
            const size_t count = std::min(pages, size_t(PageStore::group / QSA_PAGE_TOKENS));
            if (fs::file_size(store.page(digest), ec) != count * bytes_per_page) return false;
            pages -= count;
        }
        return pages == 0;
    }

    // Never publish a read-only fork or a partial prefill during reclamation.
    bool prepare_reclaim(int index) {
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
        if (index == slot::short_chat && points.back().pos < int(store.minimum)) return true;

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

    void report_memory() const {
        printf("MEMORY {\"active_slot\":%d,\"score_bytes\":%zu,\"pool_bytes\":%zu,\"slots\":[", active,
               size_t(qsa_scores_buf.length), snapshot_bytes(snap_pool));
        for (int i = 0; i < slot::count; ++i) {
            const auto& branch = branches[i];
            size_t bytes = 0, packed = 0, capacity = 0;
            for (const auto& lc : branch.kv) {
                capacity = size_t(lc.cap_pages) * QSA_PAGE_TOKENS;
                bytes += lc.k_cache.length + lc.v_cache.length + lc.ik_cache.length + lc.iblk_cache.length;
                for (const auto* cold : {&lc.cold_k, &lc.cold_v})
                    packed += cold->codes.capacity() + cold->scales.capacity() * sizeof(float) +
                              cold->tail.capacity() * sizeof(uint16_t);
            }
            printf("%s{\"slot\":%d,\"tokens\":%zu,\"capacity_tokens\":%zu,"
                   "\"kv_bytes\":%zu,\"packed_bytes\":%zu,\"snapshots\":%zu,"
                   "\"snapshot_bytes\":%zu,\"transient\":%s}",
                   i ? "," : "", i, branch.prefix.size(), capacity, bytes + packed, packed,
                   branch.points.size(), snapshot_bytes(branch.points), branch.transient ? "true" : "false");
        }
        puts("]}");
    }
