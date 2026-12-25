#include "engine_impl.hpp"

namespace q4t {

void Qwen4Engine::Impl::advance_ple_history(std::span<const int> tokens) {
    ple_tok_hist[0] = tokens.size() == 1 ? ple_tok_hist[1] : tokens[tokens.size() - 2];
    ple_tok_hist[1] = tokens.back();
}

void Qwen4Engine::Impl::compute_ple_embeddings(std::span<const int> tokens) {
    const int T = int(tokens.size());
    auto token_at = [&](int i) -> int64_t {
        return i < 0 ? ple_tok_hist[i + 2] : tokens[i];
    };
    float* out = static_cast<float*>(scratch.ple_emb.contents);
    const auto& ple = weights.ple;
    const int64_t m0 = ple.multipliers[0], m1 = ple.multipliers[1], m2 = ple.multipliers[2];
    auto lookup = [&](int t, int start, int end) {
        // A trigram cannot cross EOS, even when it straddles two chunks.
        const int64_t prev = token_at(t - 1);
        const int64_t prev2 = prev == tok::eos ? tok::eos : token_at(t - 2);
        const int64_t mix2 = (tokens[t] * m0) ^ (prev * m1);
        const int64_t mix3 = mix2 ^ (prev2 * m2);
        float* dst = out + size_t(t) * arch::hidden_size;
        for (int h = start; h < end; ++h) {
            const int64_t global_row = (((h < 8) ? mix2 : mix3) % ple.head_sizes[h]) + ple.head_offsets[h];
            const int shard_idx = int(global_row / ple.shard_size);
            const int64_t local_row = global_row - int64_t(shard_idx) * ple.shard_size;
            const auto& sh = ple.shards[shard_idx];
            uint32_t wwords[24];
            uint16_t s16[4], b16[4];
            std::memcpy(wwords, sh.w + local_row * 96, 96);
            std::memcpy(s16, sh.s + local_row * 8, 8);
            std::memcpy(b16, sh.b + local_row * 8, 8);
            float* hdst = dst + h * 128;
            for (int g = 0; g < 4; ++g) {
                const float sc = bf16_to_f32(s16[g]), bi = bf16_to_f32(b16[g]);
                for (int ch = 0; ch < 2; ++ch) {
                    const int bw = g * 6 + ch * 3;
                    const uint32_t w0 = wwords[bw], w1 = wwords[bw + 1], w2 = wwords[bw + 2];
                    float* c = hdst + g * 32 + ch * 16;
                    c[0]  = float(w0 & 0x3Fu) * sc + bi;
                    c[1]  = float((w0 >> 6) & 0x3Fu) * sc + bi;
                    c[2]  = float((w0 >> 12) & 0x3Fu) * sc + bi;
                    c[3]  = float((w0 >> 18) & 0x3Fu) * sc + bi;
                    c[4]  = float((w0 >> 24) & 0x3Fu) * sc + bi;
                    c[5]  = float(((w0 >> 30) | ((w1 & 0xFu) << 2)) & 0x3Fu) * sc + bi;
                    c[6]  = float((w1 >> 4) & 0x3Fu) * sc + bi;
                    c[7]  = float((w1 >> 10) & 0x3Fu) * sc + bi;
                    c[8]  = float((w1 >> 16) & 0x3Fu) * sc + bi;
                    c[9]  = float((w1 >> 22) & 0x3Fu) * sc + bi;
                    c[10] = float(((w1 >> 28) | ((w2 & 0x3u) << 4)) & 0x3Fu) * sc + bi;
                    c[11] = float((w2 >> 2) & 0x3Fu) * sc + bi;
                    c[12] = float((w2 >> 8) & 0x3Fu) * sc + bi;
                    c[13] = float((w2 >> 14) & 0x3Fu) * sc + bi;
                    c[14] = float((w2 >> 20) & 0x3Fu) * sc + bi;
                    c[15] = float((w2 >> 26) & 0x3Fu) * sc + bi;
                }
            }
        }
    };
    // The 128 shards are file-backed. On a cold map each head can fault
    // on three independent pages. Issue those reads in parallel.
    if (T <= 16) {
        dispatch_apply(size_t(T) * 16, DISPATCH_APPLY_AUTO, ^(size_t job) {
            const int h = int(job % 16);
            lookup(int(job / 16), h, h + 1);
        });
    } else {
        dispatch_apply(size_t(T), DISPATCH_APPLY_AUTO, ^(size_t t) {
            lookup(int(t), 0, 16);
        });
    }
    // Speculative batches only advance history once their accepted prefix is known.
    if (!save_rollback_active) advance_ple_history(tokens);
}

Qwen4Engine::PreparedVision Qwen4Engine::Impl::prepare_new_images(
    const std::vector<ImageSpan>& req_spans,
    const std::vector<VisionImageInput>& images,
    int reused, int length, VisionStats& stats) {
    PreparedVision out;
    stats.images_total = int(req_spans.size());
    stats.skipped_by_kv = 0;
    size_t new_vis_tokens = 0;
    for (const auto& s : req_spans) {
        if (int(s.end()) <= reused) ++stats.skipped_by_kv;
        else new_vis_tokens += s.token_count();
    }
    if (new_vis_tokens == 0) return out;

    const auto t0 = std::chrono::steady_clock::now();
    vision.ensure_loaded((__bridge void*)dev, (__bridge void*)queue, model_dir, vision_shader_path);
    if (!pipe.scatter) pipe.scatter = pipe.shader.make("scatter_vision_embed_tile4");
    out.features = alloc_buf(new_vis_tokens * arch::hidden_size * sizeof(float));
    out.indices  = alloc_buf(size_t(length) * sizeof(int));
    int* idx = static_cast<int*>(out.indices.contents);
    std::fill_n(idx, length, -1);

    out.first_image = length;
    out.last_image = 0;
    int row_idx = 0;
    for (size_t k = 0; k < req_spans.size(); ++k) {
        const auto& s = req_spans[k];
        if (int(s.end()) <= reused) continue;
        bool lru_hit = false;
        const auto& vals = vision.encode_image(images[k], &lru_hit);
        if (lru_hit) ++stats.lru_hits;
        else         ++stats.gpu_encodes;
        const uint32_t tc = s.token_count();
        if (vals.size() != size_t(tc) * arch::hidden_size)
            throw std::runtime_error("Bad image features");
        std::memcpy(static_cast<float*>(out.features.contents) + size_t(row_idx) * arch::hidden_size,
                    vals.data(), vals.size() * sizeof(float));
        out.first_image = std::min(out.first_image, int(s.start));
        out.last_image = std::max(out.last_image, int(s.end()));
        for (uint32_t p = s.start; p < s.end(); ++p) idx[p] = row_idx++;
    }
    stats.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

Qwen4Engine::Qwen4Engine() : impl_(std::make_unique<Impl>()) {}

Qwen4Engine::~Qwen4Engine() {
    // Destructors must not throw during Metal error unwinding. The normal
    // inference and checkpoint paths still propagate rollback errors.
    if (impl_ && impl_->pending_rb_cb) [impl_->pending_rb_cb waitUntilCompleted];
}

int Qwen4Engine::current_pos() const { return impl_->cur_pos; }

// A continuation never goes through prefix matching. Only an actual switch
// needs to materialize shared recurrent buffers and the draft tail.
bool Qwen4Engine::activate(const Cursor& cursor) {
    auto& x = *impl_;
    if (x.active == cursor.slot) return false;
    if (x.current().occupied) {
        checkpoint();
        auto& points = x.current().points;
        if (x.cur_pos && (points.empty() || points.back().pos != x.cur_pos))
            x.checkpoint_capture();
    }
    x.switch_to(cursor.slot);
    x.input_end = cursor.input_end;
    x.rebuild_positions(cursor.spans, cursor.limit);
    if (x.current().occupied) {
        auto& point = x.current().points.back();
        x.transfer(point, false);
        x.cur_pos = point.pos;
        x.next_id = point.next;
    }
    return true;
}

StepResult Qwen4Engine::prefill_step(Cursor& cursor, const std::vector<int>& tokens, int& reused,
                                    int budget, bool want_logits, const CacheRequest& request,
                                    const std::vector<VisionImageInput>& images) {
    auto& x = *impl_;
    const int length = int(tokens.size());
    auto& req_spans = cursor.spans;
    StepResult result{};
    if (cursor.slot < 0) {
        x.wait_pending_rollback();
        // --- Phase 1: Read-only validation, planning, SSD probe & non-destructive vision encode ---
        if (tokens.empty() || budget < 0 || tokens.size() > size_t(cfg_.max_seq_len) ||
            tokens.size() + size_t(budget) > size_t(cfg_.max_seq_len))
            throw std::invalid_argument("Empty input or sequence exceeds --max-seq");
        for (int tok : tokens)
            if (tok < 0 || tok >= cfg_.vocab_size) throw std::invalid_argument("Token outside vocabulary");

        req_spans = parse_image_spans(tokens, images, cfg_.max_seq_len);
        const auto plan = slot::plan(x.branches, tokens, req_spans);

        const auto& src_branch = x.branches[plan.index];
        const bool will_protect_parent = request.transient && std::any_of(
            src_branch.points.begin(), src_branch.points.end(),
            [&](const Impl::Snapshot& s) { return s.turn_boundary && s.pos <= plan.mem_pos; });
        const bool ssd_could_skip_image = !req_spans.empty() && std::any_of(
            req_spans.begin(), req_spans.end(),
            [&](const ImageSpan& s) { return int(s.end()) > plan.mem_pos; });
        const int ssd_pos = (!will_protect_parent && ssd_could_skip_image)
            ? x.probe_ssd_checkpoint(tokens, req_spans, plan.mem_pos)
            : 0;
        const int planned_reused = std::max(plan.mem_pos, ssd_pos);
        auto prepared = x.prepare_new_images(req_spans, images, planned_reused, length, result.vision);

        // --- Phase 2: Commit slot switch, restore, and run span-safe chunked prefill ---
        cursor.input_end = length;
        cursor.limit = length + budget;
        cursor.slot = plan.index;
        activate(cursor);
        auto& branch = x.current();
        branch.occupied = true;
        branch.reclaim_retry_sec = 0.0;
        branch.transient = request.transient;
        if (branch.transient) x.store.abandon(branch.lease);
        x.settle_save(branch);
        x.input_end = length;
        branch.prompt_anchor = request.prompt_anchor(tokens);
        for (const auto& s : req_spans) {
            if (int(s.start) < branch.prompt_anchor && branch.prompt_anchor < int(s.end())) {
                branch.prompt_anchor = int(s.start);
                break;
            }
        }
        x.rewind_branch(plan.mem_pos);
        // A full replacement no longer needs any old pages. Keep modest buffers
        // for reuse, but release a large allocation before a much smaller prompt.
        if (!plan.mem_pos && !branch.kv.empty() &&
            kv::oversized(branch.kv.front().cap_pages, length)) {
            for (auto& layer : branch.kv) layer = QsaCache{};
        }
        const auto start = std::chrono::steady_clock::now();
        // SSD restore replaces all KV pages. A read-only fork must keep its parent.
        x.ssd_candidates = -1;
        if (!will_protect_parent && x.load_ssd_checkpoint(tokens, req_spans, plan.mem_pos)) {
            result.ssd_restore_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
        } else if (branch.points.empty()) {
            reset_cache();
        } else {
            x.unpack_kv();
            auto& point = branch.points.back();
            if (x.cur_pos != point.pos) x.transfer(point, false);
            x.cur_pos = point.pos;
            x.next_id = point.next;
        }
        result.ssd_candidates = x.ssd_candidates;
        branch.last_used = ++x.use_counter;
        reused = branch.reused_pos = x.cur_pos;
        result.next_token = x.next_id;

        // If SSD load failed after probe succeeded, encode any newly exposed images.
        if (reused < planned_reused && !req_spans.empty())
            prepared = x.prepare_new_images(req_spans, images, reused, length, result.vision);

        x.rebuild_positions(req_spans, std::min(length + budget, cfg_.max_seq_len));

        if (!branch.transient && length >= int(kv::threshold) && reused < length)
            x.ensure_kv_pages(length);
        if (prepared.features) {
            cursor.vision = std::make_shared<PreparedVision>(std::move(prepared));
        }
    }
    auto& branch = x.current();
    int step = cfg_.max_batch_tokens;
    if (branch.transient) step = std::min(step, 2048); // yield during long summaries
    auto chunk_end = [&](int pos) {
        const int boundary = pos < branch.prompt_anchor ? branch.prompt_anchor : length;
        int end = std::min(pos + step, boundary);
        for (const auto& s : req_spans) {
            if (int(s.start) < end && end < int(s.end())) {
                end = (int(s.start) > pos) ? int(s.start) : std::min(int(s.end()), boundary);
                break;
            }
        }
        return end;
    };
    if (x.cur_pos < length) {
        const int prev_pos = x.cur_pos;
        const int end = chunk_end(prev_pos);
        const auto chunk = std::span(tokens).subspan(prev_pos, end - prev_pos);
        StepResult r;
        try {
            r = forward_chunks(chunk, nullptr, true, want_logits && end == length,
                               cursor.vision.get());
        } catch (...) {
            if (!branch.points.empty()) {
                auto& pt = branch.points.back();
                x.transfer(pt, false);
                x.cur_pos = pt.pos;
                branch.truncate_prefix(pt.pos);
                x.next_id = pt.next;
            } else {
                reset_cache();
            }
            throw;
        }
        result.next_token = x.next_id = r.next_token;
        result.gpu_ms += r.gpu_ms;
        result.wall_ms += r.wall_ms;
        branch.prefix.insert(branch.prefix.end(), chunk.begin(), chunk.end());
        for (const auto& s : req_spans) {
            if (int(s.start) >= prev_pos && int(s.end()) <= end)
                branch.images.push_back(s);
        }

        // A short next chunk will need this tail. A pause also needs an exact
        // checkpoint, even when it arrives while staging pages on SSD.
        const bool save_tail = end < length && chunk_end(end) - end < 2047;
        const bool checkpoint = save_tail || end == branch.prompt_anchor || end == length || end % slot::prefix_interval == 0;
        if (checkpoint) x.checkpoint_capture();
        if (x.can_write_ssd(branch, length) && x.store.stride > 1 &&
            end < length && end % PageStore::group == 0)
            x.save_ssd_checkpoint(branch, 0, end);
    }
    if (!branch.prefix.empty() || !branch.points.empty())
        branch.last_used_sec = Impl::monotonic_seconds();
    if (want_logits && reused == length) {
        auto& snap = branch.points.back();
        std::memcpy(x.scratch.mixed.contents, snap.hidden, sizeof(snap.hidden));
        auto cb = [x.queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        x.encode_single_logits(enc, 0);
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) throw std::runtime_error("Metal cached LM head failed");
    }
    return result;
}

void Qwen4Engine::validate_tokens(std::span<const int> tokens) const {
    const int limit = cfg_.max_seq_len;
    if (tokens.empty() || tokens.size() > size_t(limit - current_pos()))
        throw std::invalid_argument("Empty input or sequence exceeds --max-seq");
    for (int tok : tokens)
        if (tok < 0 || tok >= cfg_.vocab_size) throw std::invalid_argument("Token outside vocabulary");
}

// Single-buffer: all layers. Pipelined: 0 | 1..39. DFlash: 0 | 1..4 | 5..39.
// Keep the same layer and output encoding across all three schedules.
double Qwen4Engine::Impl::run_chunk(std::span<const int> tokens,
                                   Pass pass, bool want_logits, const PreparedVision* images) {
    static const int mode = [] {
        const char* value = std::getenv("Q4_CB_MODE");
        return value ? std::atoi(value) : 2;
    }();
    const bool batch = pass == Pass::VerifyBatch;
    const bool pipelined = batch || mode == 2 || mode == 3;
    use_bar = batch || mode == 1 || mode == 2;
    const auto dispatch = use_bar ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;
    const uint32_t T = uint32_t(tokens.size());
    if (!pipelined) compute_ple_embeddings(tokens);

    auto first = [queue commandBufferWithUnretainedReferences];
    if (pending_rb_cb) [first encodeWaitForEvent:rb_ev value:rb_ev_val];
    auto cb = first;
    auto enc = [cb computeCommandEncoderWithDispatchType:dispatch];
    encode_embedding(enc, T);
    bar(enc);
    if (images) inject_images(enc, T, cur_pos, *images);

    // Buffers have untracked hazards. Signal each prefix before opening
    // the next encoder, so GPU work can overlap CPU preparation.
    auto submit_prefix = [&] {
        [enc endEncoding];
        [cb encodeSignalEvent:pipe_ev value:++ev_val];
        [cb commit];
    };
    auto resume = [&] {
        cb = [queue commandBufferWithUnretainedReferences];
        [cb encodeWaitForEvent:pipe_ev value:ev_val];
        enc = [cb computeCommandEncoderWithDispatchType:dispatch];
    };
    int layer = 0;
    auto encode_until = [&](int end) {
        for (; layer < end; ++layer) encode_layer(enc, layer, T, cur_pos);
    };
    if (pipelined) {
        encode_until(arch::ple_layer_idx);
        submit_prefix();
        // Layer 1 is the first PLE consumer.
        compute_ple_embeddings(tokens);
        resume();
    }
    id<MTLCommandBuffer> middle = nil;
    if (batch) {
        encode_until(5);
        middle = cb;
        submit_prefix();
        resume();
    }
    encode_until(arch::num_layers);
    if (pass != Pass::Intermediate) {
        encode_hc(enc, weights.final_hc, T, false);
        bar(enc);
        const uint32_t rows = batch ? T : 1;
        encode_lm_head_argmax(enc, T - rows, rows, want_logits);
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error || middle.error || first.error)
        throw std::runtime_error(batch ? "Metal verification failed" : "Metal inference failed");
    return (cb.GPUEndTime - first.GPUStartTime) * 1e3;
}

StepResult Qwen4Engine::forward_greedy(const std::vector<int>& tokens, VerifyCallback verify_cb,
                                       bool capture_dflash, bool want_logits) {
    return forward_chunks(tokens, verify_cb, capture_dflash, want_logits, nullptr);
}

StepResult Qwen4Engine::forward_chunks(std::span<const int> tokens, const VerifyCallback& verify_cb,
                                       bool capture_dflash, bool want_logits, const PreparedVision* images) {
    @autoreleasepool {
        impl_->wait_pending_rollback();
        const auto wall0 = std::chrono::steady_clock::now();
        double total_gpu_ms = 0.0;
        validate_tokens(tokens);
        const int total_T = int(tokens.size());
        int processed = 0;
        StepResult res{};
        impl_->save_rollback_active = false;
        impl_->last_dflash_cap_len = 0;

        // Tiny prompts have only a few rows per expert. Use the existing
        // M8 kernels in up to three small passes rather than launching M16.
        const bool small = !verify_cb && total_T > 16 && total_T <= 48;
        const int max_chunk = small ? 16 : cfg_.max_batch_tokens;
        while (processed < total_T) {
            const int remaining = total_T - processed;
            int chunk = std::min(remaining, max_chunk);
            // DFlash reads up to 2047 real context tokens from the final chunk.
            // Balance the last two chunks to avoid a short, incomplete KV window.
            if (!small && capture_dflash && remaining > max_chunk && remaining - max_chunk < 2048)
                chunk = remaining - 2048;
            const bool is_last_chunk = (chunk == remaining);
            const auto sub = tokens.subspan(processed, chunk);
            impl_->capture_dflash_active = capture_dflash && (small || is_last_chunk);
            impl_->capture_offset = small ? size_t(processed) * Impl::row * sizeof(uint16_t) : 0;
            if (impl_->capture_dflash_active) impl_->last_dflash_cap_len += chunk;

            const uint32_t T = uint32_t(chunk);
            impl_->ensure_kv_pages(impl_->cur_pos + chunk);
            std::memcpy(impl_->scratch.tok_ids.contents, sub.data(), sub.size_bytes());
            if (verify_cb) {
                impl_->compute_ple_embeddings(sub);
                total_gpu_ms += impl_->inspect_chunk(T, is_last_chunk, verify_cb);
            } else {
                const auto pass = is_last_chunk ? Impl::Pass::Last : Impl::Pass::Intermediate;
                total_gpu_ms += impl_->run_chunk(sub, pass, want_logits, images);
            }
            impl_->hidden_index = T - 1u;
            impl_->cur_pos += chunk;
            processed += chunk;
        }
        impl_->capture_dflash_active = false;
        impl_->dflash_cap_end_pos = (capture_dflash && impl_->last_dflash_cap_len > 0) ? impl_->cur_pos : -1;
        res.next_token = static_cast<const int*>(impl_->scratch.out_tok.contents)[0];
        res.max_logit  = static_cast<const float*>(impl_->scratch.out_val.contents)[0];
        res.gpu_ms = total_gpu_ms;
        res.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall0).count();
        return res;
    }
}

double Qwen4Engine::forward_batch_greedy(const std::vector<int>& tokens, std::vector<int>& out_next_tokens,
                                         bool capture_dflash, bool save_rollback,
                                         bool want_logits) {
    @autoreleasepool {
        if (tokens.empty() || tokens.size() > 8) throw std::invalid_argument("Expected 1..8 verification tokens");
        validate_tokens(tokens);
        const uint32_t T = uint32_t(tokens.size());
        impl_->ensure_kv_pages(impl_->cur_pos + int(T));

        impl_->verify_start_pos = impl_->cur_pos;
        impl_->verify_T = int(T);
        impl_->save_rollback_active = save_rollback;
        impl_->capture_offset = 0;
        impl_->capture_dflash_active = capture_dflash;
        impl_->last_dflash_cap_len = capture_dflash ? int(T) : 0;
        impl_->dflash_cap_end_pos = -1;

        std::memcpy(impl_->scratch.tok_ids.contents, tokens.data(), T * sizeof(int));
        const double gpu_ms = impl_->run_chunk(tokens, Impl::Pass::VerifyBatch, want_logits, nullptr);
        impl_->wait_pending_rollback();
        impl_->capture_dflash_active = false;
        impl_->save_rollback_active = false;
        if (!save_rollback) impl_->cur_pos += int(T);
        out_next_tokens.resize(T);
        const int* out_p = static_cast<const int*>(impl_->scratch.out_tok.contents);
        for (uint32_t i = 0; i < T; ++i) out_next_tokens[i] = out_p[i];
        return gpu_ms;
    }
}

const float* Qwen4Engine::logits_ptr() const {
    return impl_->scratch.logits ? static_cast<const float*>(impl_->scratch.logits.contents) : nullptr;
}

double Qwen4Engine::commit_verify(int accepted_tokens, const std::vector<int>& verify_tokens) {
    @autoreleasepool {
        impl_->wait_pending_rollback();
        if (accepted_tokens < 1 || accepted_tokens > impl_->verify_T ||
            verify_tokens.size() != size_t(impl_->verify_T))
            throw std::invalid_argument("Invalid verification prefix");
        const int k = accepted_tokens; // 1 <= k <= verify_T
        impl_->cur_pos = impl_->verify_start_pos + k;

        impl_->advance_ple_history(std::span(verify_tokens).first(k));

        // Roll back QSA built_blocks (KV entries [0..k-1] are already written in place).
        const uint32_t max_blk = uint32_t(impl_->cur_pos / 4);
        for (auto& lc : impl_->current().kv) lc.built_blocks = std::min(lc.built_blocks, max_blk);

        // If all tokens matched, the alternate state is already correct.
        if (k == impl_->verify_T) {
            for (auto& lc : impl_->linear) lc.ssm_ping ^= 1;
            return 0.0;
        }

        // Roll back a partial match asynchronously during the next draft step.
        //    - Copy ple_conv_hist[k-1] -> ple_conv_state
        //    - Copy verify_conv_hist[k-1] -> conv_state[conv_ping] for all 30 DeltaNet layers
        //    - Replay ONLY deltanet_recurrence for T=k from untouched ssm_state[ssm_ping] -> ssm_state[ssm_ping^1]
        id<MTLCommandBuffer> cb = [impl_->rb_queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        const size_t ple_sz = arch::ple_conv_hist_rows * arch::ple_conv_channels * sizeof(float);
        [blit copyFromBuffer:impl_->ple_conv_hist sourceOffset:size_t(k - 1) * ple_sz
                    toBuffer:impl_->ple_conv_state destinationOffset:0 size:ple_sz];
        const size_t conv_sz = arch::lin_conv_hist * arch::lin_conv_channels * sizeof(float);
        for (auto& lc : impl_->linear) {
            [blit copyFromBuffer:lc.verify_conv_hist sourceOffset:size_t(k - 1) * conv_sz
                        toBuffer:lc.conv_state[lc.conv_ping] destinationOffset:0 size:conv_sz];
        }
        [blit endEncoding];

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        const uint32_t Tk = uint32_t(k);
        id<MTLBuffer> rb_out = impl_->scratch.rollback_scratch_buf();
        size_t scratch_off = 0;
        [enc setComputePipelineState:impl_->pipe.deltanet_recur];
        for (auto& lc : impl_->linear) {
            id<MTLBuffer> ssm_in  = lc.ssm_state[lc.ssm_ping];
            id<MTLBuffer> ssm_out = lc.ssm_state[lc.ssm_ping ^ 1];
            lc.ssm_ping ^= 1;
            [enc setBuffer:lc.verify_conv_out offset:0 atIndex:0];
            [enc setBuffer:lc.verify_g offset:0 atIndex:1];
            [enc setBuffer:lc.verify_beta offset:0 atIndex:2];
            [enc setBuffer:ssm_in offset:0 atIndex:3];
            [enc setBuffer:ssm_out offset:0 atIndex:4];
            [enc setBuffer:rb_out offset:scratch_off atIndex:5];
            scratch_off += size_t(k) * arch::lin_out_dim * sizeof(float); // distinct output for concurrent layers
            mtl::set_const(enc, Tk, 6);
            [enc dispatchThreadgroups:MTLSizeMake(4, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc endEncoding];
        const uint64_t ev_next = ++impl_->rb_ev_val;
        [cb encodeSignalEvent:impl_->rb_ev value:ev_next];
        [cb commit];
        impl_->pending_rb_cb = cb;
        return 0.0;
    }
}

SharedMetalHandles Qwen4Engine::shared_metal_handles() const {
    return {
        (__bridge void*)impl_->dev,
        (__bridge void*)impl_->queue,
        (__bridge void*)impl_->weights.embed_tokens.w,
        (__bridge void*)impl_->weights.embed_tokens.s,
        (__bridge void*)impl_->weights.embed_tokens.b,
        (__bridge void*)impl_->weights.lm_head.w,
        (__bridge void*)impl_->weights.lm_head.s,
        (__bridge void*)impl_->weights.lm_head.b,
        (__bridge void*)impl_->scratch.dflash_cap,
    };
}

int      Qwen4Engine::dflash_cap_len() const      { return impl_->last_dflash_cap_len; }
int      Qwen4Engine::active_slot() const         { return impl_->active; }
uint64_t Qwen4Engine::branch_uid() const          { return impl_->current().uid; }
int      Qwen4Engine::dflash_valid_pos() const    { return impl_->current().dflash_valid_pos; }
void     Qwen4Engine::set_dflash_valid_pos(int p) { impl_->current().dflash_valid_pos = p; }
void     Qwen4Engine::wait_pending_rollback()     { impl_->wait_pending_rollback(); }

double Qwen4Engine::take_rollback_gpu_ms() {
    const double v = impl_->accum_rb_gpu_ms;
    impl_->accum_rb_gpu_ms = 0.0;
    return v;
}

} // namespace q4t
