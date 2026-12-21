    // Check the committed manifest and component sizes without re-reading
    // several GiB of KV. The normal restore path still verifies each digest.
    bool recovery_available(int pos) {
        if (!can_read_ssd(pos) || pos > int(prefix.size())) return false;
        std::shared_lock lock(store.fs_mu);
        PageStore::Manifest m;
        if (!store.manifest_unlocked(store.index(prefix.data(),pos),pos,m,prefix.data()))
            return false;
        std::error_code ec;
        const size_t state_bytes = sizeof(Snapshot::hidden) +
            (state_floats + size_t(std::min(2047,pos))*row)*sizeof(float);
        if (fs::file_size(store.state(m.h.state),ec) != state_bytes) return false;
        size_t pages = (pos + QSA_PAGE_TOKENS - 1) / QSA_PAGE_TOKENS;
        for (const auto& digest : m.pages) {
            const size_t count = std::min(pages, size_t(PageStore::group/QSA_PAGE_TOKENS));
            if (fs::file_size(store.page(digest),ec) != count*bytes_per_page) return false;
            pages -= count;
        }
        return pages == 0;
    }

    // Called only by the exclusive maintenance owner with a parked slot
    // temporarily selected. Never publish a fork or a partial prefill.
    bool prepare_reclaim(int slot) {
        if (lease || !settle_save()) return false;
        if (transient) {
            // Pure scratch work is disposable. Keep any protected parent
            // unless its prompt can already be recovered without writing.
            int parent = 0;
            for (const auto& point : points)
                if (point.turn_boundary) parent = point.pos;
            return !parent || (saved_pos > 0 && parent - saved_pos < int(store.idle_stride)
                               && recovery_available(saved_pos));
        }
        if (points.empty()) return prefix.empty();
        if (slot == 2 && points.back().pos < int(store.minimum)) return true;
        int target = store.stride == 1 ? points.back().pos : prompt_anchor;
        if (!can_write_ssd(target) || target > int(prefix.size())) return false;
        if (target - saved_pos >= int(store.idle_stride) || !saved_pos) {
            if (approximate) return false;
            auto point = std::find_if(points.begin(), points.end(),
                [target](const Snapshot& s) { return s.pos == target && s.turn_boundary; });
            if (point == points.end() || !save_ssd_checkpoint(*point, store.idle_stride))
                return false;
            store.flush();
            if (!settle_save()) return false;
        }
        return saved_pos > 0 && target - saved_pos < int(store.idle_stride)
               && recovery_available(saved_pos);
    }

    static size_t snapshot_bytes(const auto& snapshots) {
        size_t bytes = 0;
        for (const auto& s : snapshots)
            bytes += sizeof(s) + (s.states.capacity() + s.tail.capacity()) * sizeof(float);
        return bytes;
    }

    void report_memory() const {
        printf("MEMORY {\"active_slot\":%d,\"score_bytes\":%zu,\"pool_bytes\":%zu,\"slots\":[",
               active, size_t(qsa_scores_buf.length), snapshot_bytes(snap_pool));
        for (int i = 0; i < (active == 3 ? 4 : 3); ++i) {
            const auto& layers = i == active ? caches : parked[i].kv;
            const auto& snaps = i == active ? points : parked[i].points;
            const auto& ids = i == active ? prefix : parked[i].prefix;
            size_t bytes = 0, packed = 0, capacity = 0;
            for (const auto& lc : layers) {
                if (lc.is_linear) continue;
                capacity = size_t(lc.cap_pages) * QSA_PAGE_TOKENS;
                bytes += lc.k_cache.length + lc.v_cache.length + lc.ik_cache.length + lc.iblk_cache.length;
                for (const auto* cold : {&lc.cold_k, &lc.cold_v})
                    packed += cold->codes.capacity() + cold->scales.capacity()*sizeof(float)
                            + cold->tail.capacity()*sizeof(uint16_t);
            }
            printf("%s{\"slot\":%d,\"tokens\":%zu,\"capacity_tokens\":%zu,"
                   "\"kv_bytes\":%zu,\"packed_bytes\":%zu,\"snapshots\":%zu,"
                   "\"snapshot_bytes\":%zu,\"transient\":%s}",
                   i ? "," : "", i, ids.size(), capacity, bytes + packed, packed,
                   snaps.size(), snapshot_bytes(snaps),
                   (i == active ? transient : parked[i].transient) ? "true" : "false");
        }
        puts("]}");
    }
