#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "engine.hpp"
#include "page_store.hpp"
#include "cold_kv.hpp"
#include "kv_growth.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <unistd.h>
#include <sys/mman.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <thread>

namespace q4t {

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct RawFloatBuf {
    float* ptr = nullptr;
    size_t len = 0;
    size_t cap = 0;
    RawFloatBuf() = default;
    ~RawFloatBuf() { std::free(ptr); }
    RawFloatBuf(const RawFloatBuf&) = delete;
    RawFloatBuf& operator=(const RawFloatBuf&) = delete;
    RawFloatBuf(RawFloatBuf&& o) noexcept : ptr(o.ptr), len(o.len), cap(o.cap) {
        o.ptr = nullptr; o.len = 0; o.cap = 0;
    }
    RawFloatBuf& operator=(RawFloatBuf&& o) noexcept {
        if (this != &o) {
            std::free(ptr);
            ptr = o.ptr; len = o.len; cap = o.cap;
            o.ptr = nullptr; o.len = 0; o.cap = 0;
        }
        return *this;
    }
    void reserve_uninit(size_t n) {
        if (n > cap) {
            float* p = static_cast<float*>(std::malloc(n * sizeof(float)));
            if (!p) throw std::bad_alloc();
            std::free(ptr);
            ptr = p;
            cap = n;
        }
    }
    void resize_uninit(size_t n) {
        reserve_uninit(n);
        len = n;
    }
    void clear() noexcept { len = 0; }
    float* data() noexcept { return ptr; }
    const float* data() const noexcept { return ptr; }
    size_t size() const noexcept { return len; }
    size_t capacity() const noexcept { return cap; }
    bool empty() const noexcept { return len == 0; }
};

static inline void parallel_copy(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return;
    if (bytes < 1024 * 1024) {
        std::memcpy(dst, src, bytes);
        return;
    }
    constexpr size_t parts = 8;
    const size_t chunk = (bytes + parts - 1) / parts;
    dispatch_apply(parts, DISPATCH_APPLY_AUTO, ^(size_t p) {
        const size_t start = p * chunk;
        if (start < bytes)
            std::memcpy(static_cast<char*>(dst) + start, static_cast<const char*>(src) + start,
                        std::min(chunk, bytes - start));
    });
}

static inline void parallel_memcpy_floats(float* dst, const float* src, size_t n_floats) {
    parallel_copy(dst, src, n_floats * sizeof(float));
}

struct QLinearBuf {
    id<MTLBuffer> w = nil;
    id<MTLBuffer> s = nil;
    id<MTLBuffer> b = nil;
    uint32_t N = 0;
    uint32_t K = 0;
};

struct HyperConnWeights {
    id<MTLBuffer> hc_norm = nil;
    QLinearBuf down_inj;
    QLinearBuf up;
};

struct PLEWeights {
    int64_t multipliers[3] = {0, 0, 0};
    int64_t head_sizes[16] = {0};
    int64_t head_offsets[16] = {0};
    int64_t shard_size = 1250028;
    struct ShardPtr { const uint8_t *w = nullptr, *s = nullptr, *b = nullptr; };
    ShardPtr shards[128];
    QLinearBuf key_proj, value_proj;
    id<MTLBuffer> norm_key = nil, norm_query = nil, norm_conv = nil, conv1d_w = nil;
};

struct LayerWeights {
    bool is_linear = true;
    bool has_ple = false;
    HyperConnWeights attn_hc, mlp_hc;
    QLinearBuf lin_qkvzab, lin_out_proj;
    id<MTLBuffer> lin_conv_w = nil, lin_A_log = nil, lin_dt_bias = nil, lin_norm_w = nil;
    QLinearBuf attn_qkvi, attn_o_proj;
    id<MTLBuffer> attn_q_norm = nil, attn_k_norm = nil, idx_q_norm = nil, idx_k_norm = nil;
    id<MTLBuffer> router_w = nil;
    QLinearBuf sh_gate_w, sh_gate, sh_up, sh_down;
    QLinearBuf moe_gu, moe_down; // moe_gu = row-interleaved gate+up [256, 512, 2, ...]
};

struct LayerCache {
    bool is_linear = true;
    id<MTLBuffer> conv_state[2] = {nil, nil};
    int conv_ping = 0;
    id<MTLBuffer> ssm_state[2] = {nil, nil};
    int ssm_ping = 0;
    // Verify rollback buffers (only used when save_rollback=true for T<=8!)
    id<MTLBuffer> verify_conv_hist = nil; // [8, 3, 8192]
    id<MTLBuffer> verify_conv_out = nil;  // [8, 8192]
    id<MTLBuffer> verify_g = nil;         // [8, 32]
    id<MTLBuffer> verify_beta = nil;      // [8, 32]
    id<MTLBuffer> k_cache = nil, v_cache = nil, ik_cache = nil, iblk_cache = nil;
    uint32_t built_blocks = 0;
    uint32_t cap_pages = 0;
    ColdKV cold_k, cold_v;
};

struct Qwen4Engine::Impl {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLCommandQueue> rb_queue = nil;
    id<MTLLibrary> lib = nil;
    id<MTLEvent> pipe_ev = nil;
    id<MTLEvent> rb_ev = nil;
    uint64_t ev_val = 0;
    uint64_t rb_ev_val = 0;
    id<MTLCommandBuffer> pending_rb_cb = nil;
    double accum_rb_gpu_ms = 0.0;
    std::vector<int> lin_layers;

    id<MTLComputePipelineState> p_embed = nil;
    id<MTLComputePipelineState> p_rms_g2048 = nil;
    id<MTLComputePipelineState> p_q8_g64_gemv = nil;
    id<MTLComputePipelineState> p_hc_down_split4 = nil;
    id<MTLComputePipelineState> p_hc_up_mix = nil;
    id<MTLComputePipelineState> p_out_hc_256 = nil;
    id<MTLComputePipelineState> p_ple_gate = nil;
    id<MTLComputePipelineState> p_ple_conv_add = nil;
    id<MTLComputePipelineState> p_deltanet_conv = nil;
    id<MTLComputePipelineState> p_deltanet_recur = nil;
    id<MTLComputePipelineState> p_deltanet_norm = nil;
    id<MTLComputePipelineState> p_qsa_prep = nil;
    id<MTLComputePipelineState> p_qsa_blocks = nil;
    id<MTLComputePipelineState> p_qsa_score = nil;
    id<MTLComputePipelineState> p_qsa_topk = nil;
    id<MTLComputePipelineState> p_moe_router_s4 = nil;
    id<MTLComputePipelineState> p_moe_topk = nil;
    id<MTLComputePipelineState> p_sh_gate_up_2r = nil;
    id<MTLComputePipelineState> p_sh_down_inj = nil;
    id<MTLComputePipelineState> p_moe_gu_inter = nil;
    id<MTLComputePipelineState> p_moe_down_epar8 = nil;
    id<MTLComputePipelineState> p_lm_stage1 = nil;
    id<MTLComputePipelineState> p_lm_stage2 = nil;
    id<MTLComputePipelineState> p_hc_stream_mean = nil;
    id<MTLComputePipelineState> p_copy_mixed_f16_dflash = nil;
    // Multi-token (T >= 2) hardware MMA + Grouped MoE pipelines
    id<MTLComputePipelineState> p_q8_g64_m8 = nil;
    id<MTLComputePipelineState> p_q8_g64_m64 = nil;
    id<MTLComputePipelineState> p_q8_g64_m32n32_f16 = nil;
    id<MTLComputePipelineState> p_hc_up_mix_m8 = nil;
    id<MTLComputePipelineState> p_out_hc_m8 = nil;
    id<MTLComputePipelineState> p_out_hc_m64 = nil;
    id<MTLComputePipelineState> p_out_hc_m32_f16 = nil;
    id<MTLComputePipelineState> p_moe_router_m8 = nil;
    id<MTLComputePipelineState> p_moe_topk_flat = nil;
    id<MTLComputePipelineState> p_sh_gu_m8 = nil;
    id<MTLComputePipelineState> p_sh_down_m8 = nil;
    id<MTLComputePipelineState> p_moe_group = nil;
    id<MTLComputePipelineState> p_moe_gu_grp = nil;
    id<MTLComputePipelineState> p_moe_down_grp = nil;
    id<MTLComputePipelineState> p_lm_stage1_m8 = nil;
    // Split-K M=8 & BM=32/64 Prefill pipelines
    id<MTLComputePipelineState> p_hcd_m8_s8 = nil;
    id<MTLComputePipelineState> p_hcu_m8_s8 = nil;
    id<MTLComputePipelineState> p_out_hc_m8_s4 = nil;
    id<MTLComputePipelineState> p_moe_router_m8_s4 = nil;
    id<MTLComputePipelineState> p_q8_g64_m32n32 = nil;
    id<MTLComputePipelineState> p_hcu_m64_n64 = nil;
    id<MTLComputePipelineState> p_moe_router_m64 = nil;
    id<MTLComputePipelineState> p_sh_gu_m64 = nil;
    id<MTLComputePipelineState> p_sh_down_m64 = nil;
    id<MTLComputePipelineState> p_moe_gu_grp_m16 = nil;
    id<MTLComputePipelineState> p_moe_down_grp_m16 = nil;
    id<MTLComputePipelineState> p_moe_gu_grp_m32 = nil;
    id<MTLComputePipelineState> p_moe_down_grp_m32 = nil;
    // Ultra-fast T=8 Verify pipelines
    id<MTLComputePipelineState> p_hcd_m8_n8_s16 = nil;
    id<MTLComputePipelineState> p_hcd_red_m8_s16 = nil;
    id<MTLComputePipelineState> p_hcu_m8_flat = nil;
    id<MTLComputePipelineState> p_sh_gu_m8_s4 = nil;
    id<MTLComputePipelineState> p_moe_tkg_sh_m8 = nil;
    id<MTLComputePipelineState> p_qsa_flash = nil;
    id<MTLComputePipelineState> p_qsa_merge = nil;
    id<MTLComputePipelineState> p_qsa_mma = nil;
    id<MTLComputePipelineState> p_qsa_score_mma = nil;
    id<MTLComputePipelineState> p_hcd_m32_n128 = nil;
    id<MTLComputePipelineState> p_rms_g2048_f16 = nil;
    id<MTLComputePipelineState> p_hcd_m64_n64_f16 = nil;
    id<MTLComputePipelineState> p_hcd_m32_n32_f16_fused = nil;
    id<MTLComputePipelineState> p_hcu_m64_n64_f16 = nil;
    id<MTLComputePipelineState> p_hcu_m32_n32_f16_presilu = nil;
    id<MTLComputePipelineState> p_sh_down_flat_m64 = nil;
    id<MTLComputePipelineState> p_hc_inj_flat = nil;
    // Chunkwise Parallel WY Gated DeltaNet (FLA C=64) pipelines
    id<MTLComputePipelineState> p_deltanet_conv_f16 = nil;
    id<MTLComputePipelineState> p_deltanet_wy_prep = nil;
    id<MTLComputePipelineState> p_deltanet_wy_sweep = nil;
    id<MTLComputePipelineState> p_deltanet_wy_out = nil;
    id<MTLComputePipelineState> p_deltanet_norm_h2f = nil;
    id<MTLComputePipelineState> p_deltanet_norm_h2h = nil;
    id<MTLComputePipelineState> p_deltanet_norm_f2h = nil;

    SafetensorsLoader st;

    QLinearBuf embed_tokens, lm_head;
    HyperConnWeights final_hc;
    PLEWeights ple;
    std::vector<LayerWeights> layers;
    std::vector<LayerCache> caches;
    id<MTLBuffer> ple_conv_state = nil;
    id<MTLBuffer> ple_conv_hist = nil; // [8, 9, 8192]
    int64_t ple_tok_hist[2] = {248044, 248044};
    int64_t saved_ple_tok_hist[2] = {248044, 248044};
    int cur_pos = 0;

    // Each branch owns the append-only QSA buffers. Checkpoints only
    // copy recurrent states and the last draft window, independent of length.
    static constexpr size_t row = 5 * 2048;
    struct Snapshot {
        int pos = 0, next = 0;
        // RAM only. A reviewed branch must not age out its parent's state
        // simply by decoding more than one rolling window.
        bool turn_boundary = false;
        int64_t hist[2] = {0, 0};
        RawFloatBuf states, tail;
        // Last committed normalized hidden state: 8 KiB instead of a full
        // vocabulary distribution. Allows a fresh sample even on an exact hit.
        float hidden[2048];
    };
    std::deque<Snapshot> points;
    std::vector<Snapshot> snap_pool;
    std::vector<int> prefix;
    std::vector<float> pending;
    int next_id = 0;
    uint32_t hidden_index = 0;
    uint64_t next_branch_uid = 1;
    uint64_t branch_uid = 1;
    int dflash_valid_pos = 0;
    int dflash_cap_end_pos = -1;

    Snapshot acquire_snap() {
        if (!snap_pool.empty()) {
            Snapshot s = std::move(snap_pool.back());
            snap_pool.pop_back();
            return s;
        }
        return Snapshot{};
    }
    void release_snap(Snapshot&& s) {
        if (snap_pool.size() < 4u && (s.states.capacity() > 0 || s.tail.capacity() > 0)) {
            s.states.clear();
            s.tail.clear();
            snap_pool.push_back(std::move(s));
        }
    }
    void wait_pending_rollback() {
        if (pending_rb_cb) {
            [pending_rb_cb waitUntilCompleted];
            if (pending_rb_cb.error) {
                pending_rb_cb = nil;
                throw std::runtime_error("Metal rollback failed");
            }
            accum_rb_gpu_ms += (pending_rb_cb.GPUEndTime - pending_rb_cb.GPUStartTime) * 1e3;
            pending_rb_cb = nil;
        }
    }

    id<MTLBuffer> page_table = nil;
    id<MTLBuffer> positions = nil;
    VisionEncoder vision;
    std::vector<uint64_t> image_key;
    id<MTLBuffer> vis_features = nil, vis_indices = nil;
    id<MTLComputePipelineState> scatter = nil;
    int first_image = 0, last_image = 0;

    void inject_images(id<MTLComputeCommandEncoder> enc, uint32_t T, int start) {
        if (image_key.empty() || start >= last_image || start + int(T) <= first_image) return;
        [enc setComputePipelineState:scatter];
        [enc setBuffer:vis_features offset:0 atIndex:0];
        [enc setBuffer:vis_indices offset:size_t(start)*sizeof(int) atIndex:1];
        [enc setBuffer:H_buf offset:0 atIndex:2];
        [enc setBytes:&T length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(2048,T,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        bar(enc);
    }

    void reset_positions(int capacity) {
        if (!positions) positions = alloc_buf(size_t(capacity)*16);
        auto p = static_cast<int*>(positions.contents);
        for (int i=0;i<capacity;++i) {
            p[i*4]=p[i*4+1]=p[i*4+2]=i;
            p[i*4+3]=0;
        }
    }
    size_t max_rows = 4096;
    uint32_t qsa_scores_cap_blocks = 0;

    static constexpr uint32_t QSA_PAGE_TOKENS = kv::page_tokens;
    static constexpr size_t K_PAGE_BYTES    = 2u * QSA_PAGE_TOKENS * 256u * sizeof(uint16_t);   // 256 KB
    static constexpr size_t IK_PAGE_BYTES   = QSA_PAGE_TOKENS * 128u * sizeof(uint16_t);        // 64 KB
    static constexpr size_t IBLK_PAGE_BYTES = (QSA_PAGE_TOKENS / 4u) * 128u * sizeof(uint16_t); // 16 KB

    void init_qsa_layer_pages(LayerCache& lc, uint32_t pages) {
        lc.cap_pages = pages;
        lc.k_cache    = alloc_buf(size_t(pages) * K_PAGE_BYTES);
        lc.v_cache    = alloc_buf(size_t(pages) * K_PAGE_BYTES);
        lc.ik_cache   = alloc_buf(size_t(pages) * IK_PAGE_BYTES);
        lc.iblk_cache = alloc_buf(size_t(pages) * IBLK_PAGE_BYTES);
    }

    void ensure_kv_pages(int needed_tokens) {
        for (auto& lc : caches) {
            if (lc.is_linear) continue;
            const uint32_t new_pages = kv::pages(lc.cap_pages, needed_tokens, active_limit);
            if (new_pages == lc.cap_pages) continue;
            // Drain temporary Metal references before growing the next layer.
            @autoreleasepool {
                id<MTLBuffer> nk    = alloc_buf(size_t(new_pages) * K_PAGE_BYTES);
                id<MTLBuffer> nv    = alloc_buf(size_t(new_pages) * K_PAGE_BYTES);
                id<MTLBuffer> nik   = alloc_buf(size_t(new_pages) * IK_PAGE_BYTES);
                id<MTLBuffer> niblk = alloc_buf(size_t(new_pages) * IBLK_PAGE_BYTES);
                size_t copy_pages = std::min(uint32_t((cur_pos + int(QSA_PAGE_TOKENS) - 1) / int(QSA_PAGE_TOKENS) + 1), lc.cap_pages);
                if (copy_pages > 0 && lc.k_cache) {
                    parallel_copy(nk.contents,    lc.k_cache.contents,    copy_pages * K_PAGE_BYTES);
                    parallel_copy(nv.contents,    lc.v_cache.contents,    copy_pages * K_PAGE_BYTES);
                    parallel_copy(nik.contents,   lc.ik_cache.contents,   copy_pages * IK_PAGE_BYTES);
                    parallel_copy(niblk.contents, lc.iblk_cache.contents, copy_pages * IBLK_PAGE_BYTES);
                }
                lc.k_cache = nk; lc.v_cache = nv; lc.ik_cache = nik; lc.iblk_cache = niblk;
                lc.cap_pages = new_pages;
            }
        }
        const uint32_t new_blocks = kv::score_blocks(qsa_scores_cap_blocks, needed_tokens, active_limit);
        if (new_blocks > qsa_scores_cap_blocks) {
            qsa_scores_buf = alloc_buf(max_rows * size_t(new_blocks) * sizeof(uint16_t));
            qsa_scores_cap_blocks = new_blocks;
        }
    }

    // A short, unrelated title/summary must not evict a long agent session.
    // Swap the QSA buffers, then reconstruct other state from the selected point.
    int active_limit = 0;
    int secondary_limit = 32768;
    PageStore store;
    bool approximate=false;
    int saved_pos=0;
    PageStore::Lease lease;
    PageStore::Ticket ticket;
    std::vector<PageStore::Digest> disk_groups;
    struct Branch {
        bool approximate=false;
        int saved_pos=0, prompt_anchor=-1;
        bool transient=false;
        uint64_t branch_uid=0;
        int dflash_valid_pos=0;
        PageStore::Lease lease;
        PageStore::Ticket ticket;
        std::vector<PageStore::Digest> disk_groups;
        std::deque<Snapshot> points;
        std::vector<int> prefix;
        std::vector<LayerCache> kv;
    };
    // Current state lives in caches/prefix/points. Park only the inactive
    // branches here. Slot 2 absorbs short unrelated requests (e.g. titles).
    Branch parked[3];
    int active = 0;
    int reserved = -1;
    int return_slot = -1;
    int prompt_boundary = 0, original_length = 0;
    bool transient = false, request_transient = false;
    int input_end = -1;
    int prompt_anchor = -1;

    void swap_branch(Branch& slot) {
        if (slot.kv.empty()) slot.kv.resize(caches.size());
        for (size_t i = 0; i < caches.size(); ++i) {
            if (caches[i].is_linear) continue;
            slot.kv[i].is_linear = false;
            std::swap(caches[i], slot.kv[i]);
        }
        points.swap(slot.points);
        std::swap(approximate,slot.approximate);
        std::swap(saved_pos,slot.saved_pos);
        std::swap(prompt_anchor,slot.prompt_anchor);
        std::swap(transient,slot.transient);
        std::swap(branch_uid,slot.branch_uid);
        std::swap(dflash_valid_pos,slot.dflash_valid_pos);
        dflash_cap_end_pos = -1;
        ticket.swap(slot.ticket);
        lease.swap(slot.lease);
        disk_groups.swap(slot.disk_groups);
        prefix.swap(slot.prefix);
    }

    void pack_idle() {
        if (points.empty() || points.back().pos<16384 || approximate || !image_key.empty()) return;
        const auto& s=points.back();

        // Round only at complete page boundaries. Each page contains two heads.
        size_t old=size_t((s.pos-8192)/256)*256*512;
        size_t total=size_t((s.pos+255)/256)*256*512;
        for (auto& lc:caches) if (!lc.is_linear) {
            lc.cold_k.pack((const uint16_t*)lc.k_cache.contents,old,total);
            lc.k_cache=nil;
            lc.cold_v.pack((const uint16_t*)lc.v_cache.contents,old,total);
            lc.v_cache=nil;
        }
        // Do not ever publish approximate data as exact state.
        approximate=true;
    }
    void activate() {
        for (auto& lc:caches) if (!lc.is_linear && !lc.cold_k.codes.empty()) {
            size_t bytes=lc.cap_pages*K_PAGE_BYTES;
            lc.k_cache=alloc_buf(bytes);
            lc.cold_k.unpack((uint16_t*)lc.k_cache.contents,bytes/2);
            lc.v_cache=alloc_buf(bytes);
            lc.cold_v.unpack((uint16_t*)lc.v_cache.contents,bytes/2);
        }
    }

    // Vision uses a transient fourth branch. Keep all three text KV banks
    // parked, and reload recurrent state from a snapshot on re-entry.
    void leave_vision(int capacity) {
        if (return_slot<0) return;
        active=return_slot;
        return_slot=-1;
        swap_branch(parked[active]);
        parked[active]=Branch{};
        cur_pos=0;
        pending.clear();
        image_key.clear();
        vis_features=nil; vis_indices=nil;
        reset_positions(capacity);
    }
    void select_branch(const std::vector<int>& ids, int needed, int capacity) {
        if (return_slot>=0) {
            active_limit=capacity;
            if (reserved>=0) throw std::logic_error("Cannot reserve text slot for image");
            return;
        }
        const int limits[] = {capacity, std::min(capacity,secondary_limit), std::min(capacity,16384)};
        int selected = -1, best = 0;
        for (int i = 0; i < 3; ++i) {
            const auto& seq = active == i ? prefix : parked[i].prefix;
            const auto& saved = active == i ? points : parked[i].points;
            int n = int(std::mismatch(seq.begin(), seq.end(), ids.begin(), ids.end()).first - seq.begin());
            for (auto it = saved.rbegin(); it != saved.rend(); ++it) {
                if (it->pos <= n) {
                    if (it->pos > best) { best = it->pos; selected = i; }
                    break;
                }
            }
        }
        if (selected < 0) {
            const auto& main = active == 0 ? prefix : parked[0].prefix;
            const auto& secondary = active == 1 ? prefix : parked[1].prefix;
            // Keep two independent long conversations even when the newer
            // one is longer. Prefer an empty bank before evicting a prefix.
            if (request_transient && needed <= limits[1]) {
                selected = needed <= limits[2] ? 2 : 1;
            } else if (needed <= limits[2] && (ids.size() <= 1024 ||
                (main.size() > size_t(limits[2]) && secondary.size() > size_t(limits[2])))) {
                selected = 2;
            } else if (needed <= limits[1] && !main.empty() &&
                       (secondary.empty() || main.size() >= ids.size())) {
                selected = 1;
            } else {
                selected = 0;
            }
        }
        if (reserved>=0) {
            if (reserved>2 || needed>limits[reserved]) throw std::invalid_argument("Invalid reserved slot");
            selected=reserved; reserved=-1;
        }
        if (active != selected) {
            swap_branch(parked[active]);
            swap_branch(parked[selected]);
            active = selected;
            cur_pos = 0; // restore the selected recurrent state before appending
        }
        if (needed > limits[active]) {
            // Promote a growing conversation without losing its valid pages.
            // Slot 2 may be a new chat which simply started out very short.
            int dst = needed <= limits[1] && !parked[0].prefix.empty() ? 1 : 0;
            store.abandon(parked[dst].lease);
            parked[dst] = Branch{};
            active = dst;
        }
        active_limit = limits[active];
    }

    void transfer(Snapshot& point, bool save) {
        wait_pending_rollback();
        constexpr size_t ple_floats  = 9u * 8192u;
        constexpr size_t conv_floats = 3u * 8192u;
        constexpr size_t ssm_floats  = 32u * 128u * 128u;
        constexpr size_t lin_stride  = conv_floats + ssm_floats;
        const size_t nlin = lin_layers.size();
        const size_t total_floats = ple_floats + nlin * lin_stride;
        if (save) point.states.resize_uninit(total_floats);
        float* base = point.states.data();
        if (save) std::memcpy(base, ple_conv_state.contents, ple_floats * sizeof(float));
        else std::memcpy(ple_conv_state.contents, base, ple_floats * sizeof(float));

        LayerCache* caches_ptr = caches.data();
        const int* lin_ptr = lin_layers.data();
        dispatch_apply(nlin, DISPATCH_APPLY_AUTO, ^(size_t k) {
            LayerCache& lc = caches_ptr[lin_ptr[k]];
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
            for (auto& lc : caches) if (!lc.is_linear) lc.built_blocks = point.pos / 4;
        }
        if (save) std::copy_n(ple_tok_hist, 2, point.hist);
        else std::copy_n(point.hist, 2, ple_tok_hist);
    }

    // Keep the newest completed turn boundaries in the existing budget.
    // Never evict this frame's anchor/input. When a short slot runs out of
    // space, sacrifice the oldest boundary first. A mismatch still invalidates
    // every descendant before any KV rows are overwritten.
    auto eviction_candidate() {
        auto oldest = points.end();
        for (auto it = points.begin(); it != points.end(); ++it) {
            if (it->pos == prompt_anchor || it->pos == input_end) continue;
            if (!it->turn_boundary) return it;
            if (oldest == points.end()) oldest = it;
        }
        return oldest;
    }

    void checkpoint_from(const float* recent_data, size_t recent_total_floats) {
        wait_pending_rollback();
        if (cur_pos != int(prefix.size())) throw std::logic_error("Prefix state mismatch");
        const size_t wanted = std::min(2047, cur_pos) * row;
        const size_t recent = std::min(wanted, recent_total_floats);
        const size_t limit = active == 0 ? 12u : (active == 1 ? 6u : 3u);

        // If at capacity and pool is empty, recycle the evictable slot in place
        // before copying so we avoid fresh mmap + page faults.
        Snapshot s;
        if (snap_pool.empty() && points.size() >= limit) {
            auto drop = eviction_candidate();
            if (drop != points.end() && (drop + 1) != points.end()) {
                s = std::move(*drop);
                points.erase(drop);
                s.states.clear();
                s.tail.clear();
            } else {
                s = acquire_snap();
            }
        } else {
            s = acquire_snap();
        }

        s.turn_boundary = false; // recycled storage
        s.pos = cur_pos;
        s.next = next_id;
        std::memcpy(s.hidden, static_cast<const float*>(mixed_buf.contents) + 2048u * hidden_index, sizeof(s.hidden));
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

        // Copy the draft tail before dropping the previous last point.
        // Choose before insertion so the new point is never a victim.
        if (points.size() >= limit) {
            auto drop = eviction_candidate();
            release_snap(std::move(*drop));
            points.erase(drop);
        }
        points.push_back(std::move(s));
    }

    std::string cache_namespace;
    std::string ssd_cache_dir() const {
        if (!image_key.empty()) return {};
        const char* env = std::getenv("Q4_CACHE_DIR");
        if (env && *env) return std::string(env) + "/" + cache_namespace;
        return {}; // The API enables persistence by passing a private directory.
    }

    #include "checkpoint.inc"
    #include "slot_memory.inc"
    int verify_start_pos = 0;
    int verify_T = 0;
    bool save_rollback_active = false;
    int last_dflash_cap_len = 0;

    // Scratch buffers
    id<MTLBuffer> tok_ids_buf = nil;
    id<MTLBuffer> H_buf = nil;
    id<MTLBuffer> normed_buf = nil;
    id<MTLBuffer> hc_down_part_buf = nil; // [T, 8, 260]
    id<MTLBuffer> hc_down_flat_buf = nil; // [16, 256] half (pre-SiLU'd for T<=16!)
    id<MTLBuffer> sh_gu_part_buf = nil;   // [16, 4, 1024] float (Split-K=4 shared gate+up!)
    id<MTLBuffer> inj_gate_buf = nil;     // [T] float4
    id<MTLBuffer> mixed_buf = nil;
    id<MTLBuffer> qkvzab_buf = nil;
    id<MTLBuffer> conv_out_buf = nil;
    id<MTLBuffer> g_buf = nil, beta_buf = nil;
    id<MTLBuffer> attn_y_buf = nil;
    id<MTLBuffer> qsa_Q_buf = nil, qsa_IQ_buf = nil, qsa_scores_buf = nil, qsa_sel_buf = nil, qsa_flash_buf = nil;
    id<MTLBuffer> ple_emb_buf = nil, ple_val_buf = nil, ple_q_buf = nil, ple_gated_buf = nil;
    id<MTLBuffer> router_buf = nil, topk_idx_buf = nil, topk_w_buf = nil, sh_scale_buf = nil;
    id<MTLBuffer> moe_mid_buf = nil, sh_mid_buf = nil;
    id<MTLBuffer> lm_part_val = nil, lm_part_idx = nil, out_tok_buf = nil, out_val_buf = nil;
    id<MTLBuffer> logits_buf = nil;
    // Grouped MoE scratch buffers
    id<MTLBuffer> active_exps_buf = nil, num_active_buf = nil, exp_offset_buf = nil, exp_count_buf = nil, sorted_ts_buf = nil;
    // DFlash2 target hidden capture buffer [Tmax, 5, 2048] float32
    id<MTLBuffer> dflash_cap_buf = nil;
    // Chunked WY (C=64) Hardware MMA DeltaNet scratch buffers
    id<MTLBuffer> wy_W_buf = nil, wy_U_buf = nil, wy_P_buf = nil, wy_Khat_buf = nil, wy_Qtilde_buf = nil, wy_Gend_buf = nil;
    bool capture_dflash_active = false;
    size_t capture_offset = 0;

    id<MTLComputePipelineState> make_pipe(const char* name) {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) throw std::runtime_error(std::string("Missing Metal kernel: ") + name);
        NSError* err = nil;
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!p) throw std::runtime_error(std::string("Pipeline error for ") + name + ": " + [[err localizedDescription] UTF8String]);
        return p;
    }

    id<MTLBuffer> alloc_buf(size_t bytes) {
        size_t sz = (bytes + 255u) & ~size_t(255u);
        if (sz == 0) sz = 256;
        id<MTLBuffer> buf = [dev newBufferWithLength:sz
                                             options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (!buf) throw std::runtime_error("MTLBuffer allocation failed");
        return buf;
    }

    // Load & row-interleave MoE switch_mlp gate_proj & up_proj: [256, 512, 2, ...]
    QLinearBuf load_interleaved_moe_gu(const std::string& gate_base, const std::string& up_base) {
        const auto &gw = st.get(gate_base + ".weight"), &gs = st.get(gate_base + ".scales"), &gb = st.get(gate_base + ".biases");
        const auto &uw = st.get(up_base + ".weight"),   &us = st.get(up_base + ".scales"),   &ub = st.get(up_base + ".biases");
        QLinearBuf q; q.N = 512; q.K = 2048;
        q.w = alloc_buf(gw.nbytes + uw.nbytes);
        q.s = alloc_buf(gs.nbytes + us.nbytes);
        q.b = alloc_buf(gb.nbytes + ub.nbytes);
        uint8_t *pw = (uint8_t*)q.w.contents, *ps = (uint8_t*)q.s.contents, *pb = (uint8_t*)q.b.contents;
        constexpr size_t row_w = 384 * 4; // 1536 bytes
        constexpr size_t row_sb = 32 * 2; // 64 bytes
        constexpr size_t total_rows = 256ULL * 512ULL;
        for (size_t r = 0; r < total_rows; ++r) {
            std::memcpy(pw + (r * 2 + 0) * row_w,  gw.data + r * row_w,  row_w);
            std::memcpy(pw + (r * 2 + 1) * row_w,  uw.data + r * row_w,  row_w);
            std::memcpy(ps + (r * 2 + 0) * row_sb, gs.data + r * row_sb, row_sb);
            std::memcpy(ps + (r * 2 + 1) * row_sb, us.data + r * row_sb, row_sb);
            std::memcpy(pb + (r * 2 + 0) * row_sb, gb.data + r * row_sb, row_sb);
            std::memcpy(pb + (r * 2 + 1) * row_sb, ub.data + r * row_sb, row_sb);
        }
        return q;
    }

    id<MTLBuffer> copy_tensor(const std::string& name) {
        const auto& t = st.get(name);
        id<MTLBuffer> buf = alloc_buf(t.nbytes);
        std::memcpy(buf.contents, t.data, t.nbytes);
        return buf;
    }

    QLinearBuf load_qlinear(const std::string& base, uint32_t N, uint32_t K) {
        QLinearBuf q; q.N = N; q.K = K;
        q.w = copy_tensor(base + ".weight");
        q.s = copy_tensor(base + ".scales");
        q.b = copy_tensor(base + ".biases");
        return q;
    }

    QLinearBuf load_repacked_hc_up(const std::string& base) {
        const auto& tw = st.get(base + ".weight");
        const auto& ts = st.get(base + ".scales");
        const auto& tb = st.get(base + ".biases");
        QLinearBuf q; q.N = 8192; q.K = 256;
        q.w = alloc_buf(tw.nbytes); q.s = alloc_buf(ts.nbytes); q.b = alloc_buf(tb.nbytes);
        uint8_t *pw = (uint8_t*)q.w.contents, *ps = (uint8_t*)q.s.contents, *pb = (uint8_t*)q.b.contents;
        for (uint32_t d = 0; d < 2048; ++d) {
            for (uint32_t s = 0; s < 4; ++s) {
                uint32_t src = s * 2048u + d, dst = d * 4u + s;
                std::memcpy(pw + dst * 256u, tw.data + src * 256u, 256u);
                std::memcpy(ps + dst * 8u,   ts.data + src * 8u,   8u);
                std::memcpy(pb + dst * 8u,   tb.data + src * 8u,   8u);
            }
        }
        return q;
    }

    QLinearBuf load_fused_qlinear(const std::vector<std::string>& bases, uint32_t total_N, uint32_t K) {
        size_t wt = 0, stot = 0, bt = 0;
        for (const auto& base : bases) {
            wt += st.get(base + ".weight").nbytes;
            stot += st.get(base + ".scales").nbytes;
            bt += st.get(base + ".biases").nbytes;
        }
        QLinearBuf q; q.N = total_N; q.K = K;
        q.w = alloc_buf(wt); q.s = alloc_buf(stot); q.b = alloc_buf(bt);
        uint8_t *pw = (uint8_t*)q.w.contents, *ps = (uint8_t*)q.s.contents, *pb = (uint8_t*)q.b.contents;
        for (const auto& base : bases) {
            const auto &tw = st.get(base + ".weight"), &ts = st.get(base + ".scales"), &tb = st.get(base + ".biases");
            std::memcpy(pw, tw.data, tw.nbytes); pw += tw.nbytes;
            std::memcpy(ps, ts.data, ts.nbytes); ps += ts.nbytes;
            std::memcpy(pb, tb.data, tb.nbytes); pb += tb.nbytes;
        }
        return q;
    }

    void compute_ple_embeddings(const std::vector<int>& tokens) {
        int T = (int)tokens.size();
        int64_t eos = 248044;
        std::vector<int64_t> hist(2 + T);
        hist[0] = ple_tok_hist[0]; hist[1] = ple_tok_hist[1];
        for (int i = 0; i < T; ++i) hist[2 + i] = tokens[i];
        ple_tok_hist[0] = hist[T]; ple_tok_hist[1] = hist[T + 1];

        int L = 2 + T;
        std::vector<int64_t> prev_eos(L, -1);
        int64_t last_eos = -1;
        for (int i = 0; i < L; ++i) { prev_eos[i] = last_eos; if (hist[i] == eos) last_eos = i; }
        auto shifted = [&](int i, int shift) -> int64_t {
            if (shift == 0) return hist[i];
            int64_t pos_in_seg = i - (prev_eos[i] + 1);
            return (pos_in_seg >= shift && i >= shift) ? hist[i - shift] : eos;
        };

        float* out = (float*)ple_emb_buf.contents;
        int64_t m0 = ple.multipliers[0], m1 = ple.multipliers[1], m2 = ple.multipliers[2];
        auto lookup = [&](int t, int start, int end) {
            int i = 2 + t;
            int64_t mix2 = (shifted(i, 0) * m0) ^ (shifted(i, 1) * m1);
            int64_t mix3 = mix2 ^ (shifted(i, 2) * m2);
            float* dst = out + t * 2048;
            for (int h = start; h < end; ++h) {
                int64_t global_row = (((h < 8) ? mix2 : mix3) % ple.head_sizes[h]) + ple.head_offsets[h];
                int shard_idx = (int)(global_row / ple.shard_size);
                int64_t local_row = global_row - int64_t(shard_idx) * ple.shard_size;
                const auto& sh = ple.shards[shard_idx];
                uint32_t wwords[24]; uint16_t s16[4], b16[4];
                std::memcpy(wwords, sh.w + local_row * 96, 96);
                std::memcpy(s16, sh.s + local_row * 8, 8);
                std::memcpy(b16, sh.b + local_row * 8, 8);
                float* hdst = dst + h * 128;
                for (int g = 0; g < 4; ++g) {
                    float sc = bf16_to_f32(s16[g]), bi = bf16_to_f32(b16[g]);
                    for (int ch = 0; ch < 2; ++ch) {
                        int bw = g * 6 + ch * 3;
                        uint32_t w0 = wwords[bw], w1 = wwords[bw+1], w2 = wwords[bw+2];
                        float* c = hdst + g * 32 + ch * 16;
                        c[0] = float(w0 & 0x3Fu)*sc+bi; c[1] = float((w0>>6)&0x3Fu)*sc+bi;
                        c[2] = float((w0>>12)&0x3Fu)*sc+bi; c[3] = float((w0>>18)&0x3Fu)*sc+bi;
                        c[4] = float((w0>>24)&0x3Fu)*sc+bi; c[5] = float(((w0>>30)|((w1&0xFu)<<2))&0x3Fu)*sc+bi;
                        c[6] = float((w1>>4)&0x3Fu)*sc+bi; c[7] = float((w1>>10)&0x3Fu)*sc+bi;
                        c[8] = float((w1>>16)&0x3Fu)*sc+bi; c[9] = float((w1>>22)&0x3Fu)*sc+bi;
                        c[10]= float(((w1>>28)|((w2&0x3u)<<4))&0x3Fu)*sc+bi; c[11]= float((w2>>2)&0x3Fu)*sc+bi;
                        c[12]= float((w2>>8)&0x3Fu)*sc+bi; c[13]= float((w2>>14)&0x3Fu)*sc+bi;
                        c[14]= float((w2>>20)&0x3Fu)*sc+bi; c[15]= float((w2>>26)&0x3Fu)*sc+bi;
                    }
                }
            }
        };
        // The 128 shards are file-backed. On a cold map each head can fault
        // on three independent pages. Issue those reads in parallel.
        if (T <= 16) {
            dispatch_apply(size_t(T) * 16, DISPATCH_APPLY_AUTO, ^(size_t job) {
                int h = job % 16;
                lookup(int(job / 16), h, h + 1);
            });
        } else {
            dispatch_apply(size_t(T), DISPATCH_APPLY_AUTO, ^(size_t t) {
                lookup(int(t), 0, 16);
            });
        }
    }

    inline void encode_q8_g64(id<MTLComputeCommandEncoder> enc, const QLinearBuf& ql,
                              id<MTLBuffer> x, id<MTLBuffer> y, uint32_t T, bool x_is_f16 = false) {
        if (T == 1u) {
            [enc setComputePipelineState:p_q8_g64_gemv];
            [enc setBuffer:ql.w offset:0 atIndex:0]; [enc setBuffer:ql.s offset:0 atIndex:1]; [enc setBuffer:ql.b offset:0 atIndex:2];
            [enc setBuffer:x offset:0 atIndex:3]; [enc setBuffer:y offset:0 atIndex:4];
            [enc setBytes:&ql.N length:4 atIndex:5]; [enc setBytes:&ql.K length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((ql.N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (T <= 16u) {
            [enc setComputePipelineState:p_q8_g64_m8];
            [enc setBuffer:ql.w offset:0 atIndex:0]; [enc setBuffer:ql.s offset:0 atIndex:1]; [enc setBuffer:ql.b offset:0 atIndex:2];
            [enc setBuffer:x offset:0 atIndex:3]; [enc setBuffer:y offset:0 atIndex:4];
            [enc setBytes:&ql.N length:4 atIndex:5]; [enc setBytes:&ql.K length:4 atIndex:6]; [enc setBytes:&T length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((ql.N + 15u) / 16u, (T + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            [enc setComputePipelineState:x_is_f16 ? p_q8_g64_m32n32_f16 : p_q8_g64_m32n32];
            [enc setBuffer:ql.w offset:0 atIndex:0]; [enc setBuffer:ql.s offset:0 atIndex:1]; [enc setBuffer:ql.b offset:0 atIndex:2];
            [enc setBuffer:x offset:0 atIndex:3]; [enc setBuffer:y offset:0 atIndex:4];
            [enc setBytes:&ql.N length:4 atIndex:5]; [enc setBytes:&ql.K length:4 atIndex:6]; [enc setBytes:&T length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((ql.N + 31u) / 32u, (T + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    }

    inline void encode_rms_g2048(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> w,
                                 id<MTLBuffer> y, uint32_t T, float eps) {
        [enc setComputePipelineState:p_rms_g2048];
        [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:w offset:0 atIndex:1]; [enc setBuffer:y offset:0 atIndex:2];
        [enc setBytes:&eps length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(4, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    inline void encode_hc_rms_g2048(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> w,
                                    id<MTLBuffer> y, uint32_t T, float eps) {
        [enc setComputePipelineState:(T >= 17u) ? p_rms_g2048_f16 : p_rms_g2048];
        [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:w offset:0 atIndex:1]; [enc setBuffer:y offset:0 atIndex:2];
        [enc setBytes:&eps length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(4, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    inline void encode_hc_down_split4(id<MTLComputeCommandEncoder> enc, const QLinearBuf& ql,
                                      id<MTLBuffer> x, uint32_t T) {
        if (T == 1u) {
            [enc setComputePipelineState:p_hc_down_split4];
            [enc setBuffer:ql.w offset:0 atIndex:0]; [enc setBuffer:ql.s offset:0 atIndex:1]; [enc setBuffer:ql.b offset:0 atIndex:2];
            [enc setBuffer:x offset:0 atIndex:3]; [enc setBuffer:hc_down_part_buf offset:0 atIndex:4];
            [enc setBytes:&ql.N length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((ql.N + 3u) / 4u, 8, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else if (T <= 16u) {
            [enc setComputePipelineState:p_hcd_m8_n8_s16];
            [enc setBuffer:ql.w offset:0 atIndex:0]; [enc setBuffer:ql.s offset:0 atIndex:1]; [enc setBuffer:ql.b offset:0 atIndex:2];
            [enc setBuffer:x offset:0 atIndex:3]; [enc setBuffer:hc_down_part_buf offset:0 atIndex:4];
            [enc setBytes:&ql.N length:4 atIndex:5]; [enc setBytes:&T length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((ql.N + 7u) / 8u, 16, (T + 7u) / 8u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            [enc setComputePipelineState:p_hcd_m32_n32_f16_fused];
            [enc setBuffer:ql.w offset:0 atIndex:0]; [enc setBuffer:ql.s offset:0 atIndex:1]; [enc setBuffer:ql.b offset:0 atIndex:2];
            [enc setBuffer:x offset:0 atIndex:3]; [enc setBuffer:hc_down_part_buf offset:0 atIndex:4];
            [enc setBuffer:inj_gate_buf offset:0 atIndex:5];
            [enc setBytes:&ql.N length:4 atIndex:6]; [enc setBytes:&T length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((ql.N + 31u) / 32u, (T + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    }

    inline void encode_hc_up_mix(id<MTLComputeCommandEncoder> enc, const QLinearBuf& up,
                                 uint32_t T, uint32_t has_inj, uint32_t out_f16 = 0) {
        if (T == 1u) {
            [enc setComputePipelineState:p_hc_up_mix];
            [enc setBuffer:up.w offset:0 atIndex:0]; [enc setBuffer:up.s offset:0 atIndex:1]; [enc setBuffer:up.b offset:0 atIndex:2];
            [enc setBuffer:hc_down_part_buf offset:0 atIndex:3]; [enc setBuffer:normed_buf offset:0 atIndex:4];
            [enc setBuffer:mixed_buf offset:0 atIndex:5]; [enc setBuffer:inj_gate_buf offset:0 atIndex:6];
            [enc setBytes:&has_inj length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else if (T <= 16u) {
            [enc setComputePipelineState:p_hcd_red_m8_s16];
            [enc setBuffer:hc_down_part_buf offset:0 atIndex:0]; [enc setBuffer:hc_down_flat_buf offset:0 atIndex:1];
            [enc setBuffer:inj_gate_buf offset:0 atIndex:2]; [enc setBytes:&has_inj length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            bar(enc);
            [enc setComputePipelineState:p_hcu_m8_flat];
            [enc setBuffer:up.w offset:0 atIndex:0]; [enc setBuffer:up.s offset:0 atIndex:1]; [enc setBuffer:up.b offset:0 atIndex:2];
            [enc setBuffer:hc_down_flat_buf offset:0 atIndex:3]; [enc setBuffer:normed_buf offset:0 atIndex:4];
            [enc setBuffer:mixed_buf offset:0 atIndex:5]; [enc setBytes:&T length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(512, (T + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            [enc setComputePipelineState:p_hcu_m32_n32_f16_presilu];
            [enc setBuffer:up.w offset:0 atIndex:0]; [enc setBuffer:up.s offset:0 atIndex:1]; [enc setBuffer:up.b offset:0 atIndex:2];
            [enc setBuffer:hc_down_part_buf offset:0 atIndex:3]; [enc setBuffer:normed_buf offset:0 atIndex:4];
            [enc setBuffer:mixed_buf offset:0 atIndex:5];
            [enc setBytes:&T length:4 atIndex:6]; [enc setBytes:&out_f16 length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(256, (T + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    }

    id<MTLBuffer> partial_buf = nil;
    id<MTLComputePipelineState> p_reduce_rows = nil;
    void reduce_rows(id<MTLComputeCommandEncoder> enc, uint32_t T, uint32_t n) {
        bar(enc);
        [enc setComputePipelineState:p_reduce_rows];
        [enc setBuffer:partial_buf offset:0 atIndex:0];
        [enc setBuffer:inj_gate_buf offset:0 atIndex:1];
        [enc setBuffer:H_buf offset:0 atIndex:2];
        [enc setBytes:&n length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(512,T,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }
    inline void encode_out_hc_256(id<MTLComputeCommandEncoder> enc, const QLinearBuf& proj,
                                  id<MTLBuffer> x, uint32_t T) {
        if (T == 1u) {
            [enc setComputePipelineState:p_out_hc_256];
            [enc setBuffer:proj.w offset:0 atIndex:0]; [enc setBuffer:proj.s offset:0 atIndex:1]; [enc setBuffer:proj.b offset:0 atIndex:2];
            [enc setBuffer:x offset:0 atIndex:3]; [enc setBuffer:inj_gate_buf offset:0 atIndex:4]; [enc setBuffer:H_buf offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else if (T <= 16u) {
            [enc setComputePipelineState:p_out_hc_m8_s4];
            [enc setBuffer:proj.w offset:0 atIndex:0]; [enc setBuffer:proj.s offset:0 atIndex:1]; [enc setBuffer:proj.b offset:0 atIndex:2];
            [enc setBuffer:x offset:0 atIndex:3]; [enc setBuffer:inj_gate_buf offset:0 atIndex:4]; [enc setBuffer:partial_buf offset:0 atIndex:5];
            [enc setBytes:&T length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(128, 4, (T + 7u) / 8u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            reduce_rows(enc,T,4);
        } else {
            [enc setComputePipelineState:p_out_hc_m32_f16];
            [enc setBuffer:proj.w offset:0 atIndex:0]; [enc setBuffer:proj.s offset:0 atIndex:1]; [enc setBuffer:proj.b offset:0 atIndex:2];
            [enc setBuffer:x offset:0 atIndex:3]; [enc setBuffer:inj_gate_buf offset:0 atIndex:4]; [enc setBuffer:H_buf offset:0 atIndex:5];
            [enc setBytes:&T length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(64, (T + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    }

    bool use_bar = true;
    inline void bar(id<MTLComputeCommandEncoder> enc) {
        if (use_bar) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    inline void encode_ple(id<MTLComputeCommandEncoder> enc, uint32_t T, float eps) {
        encode_q8_g64(enc, ple.key_proj, ple_emb_buf, qkvzab_buf, T);
        encode_q8_g64(enc, ple.value_proj, ple_emb_buf, ple_val_buf, T);
        bar(enc);
        encode_rms_g2048(enc, qkvzab_buf, ple.norm_key, normed_buf, T, eps);
        encode_rms_g2048(enc, H_buf, ple.norm_query, ple_q_buf, T, eps);
        bar(enc);
        [enc setComputePipelineState:p_ple_gate];
        [enc setBuffer:normed_buf offset:0 atIndex:0]; [enc setBuffer:ple_q_buf offset:0 atIndex:1];
        [enc setBuffer:ple_val_buf offset:0 atIndex:2]; [enc setBuffer:ple_gated_buf offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(4, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar(enc);
        encode_rms_g2048(enc, ple_gated_buf, ple.norm_conv, normed_buf, T, eps);
        bar(enc);
        uint32_t save_h = save_rollback_active ? 1u : 0u;
        [enc setComputePipelineState:p_ple_conv_add];
        [enc setBuffer:normed_buf offset:0 atIndex:0]; [enc setBuffer:ple_gated_buf offset:0 atIndex:1];
        [enc setBuffer:ple.conv1d_w offset:0 atIndex:2]; [enc setBuffer:ple_conv_state offset:0 atIndex:3];
        [enc setBuffer:H_buf offset:0 atIndex:4]; [enc setBuffer:ple_conv_hist offset:0 atIndex:5];
        [enc setBytes:&T length:4 atIndex:6]; [enc setBytes:&save_h length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar(enc);
    }

    void ensure_wy_buffers() {
        if (wy_W_buf) return;
        size_t max_chunks = (max_rows + 63u) / 64u;
        wy_W_buf    = alloc_buf(max_chunks * 32u * 64u * 128u * sizeof(uint16_t));
        wy_U_buf    = alloc_buf(max_chunks * 32u * 64u * 128u * sizeof(uint16_t));
        wy_Gend_buf = alloc_buf(max_chunks * 32u * 64u * sizeof(float));
        wy_P_buf    = alloc_buf(max_chunks * 32u * 128u * 128u * sizeof(uint16_t));
    }

    inline id<MTLBuffer> encode_deltanet_core(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw,
                                              LayerCache& lc, uint32_t T, float eps) {
        id<MTLBuffer> cin = lc.conv_state[lc.conv_ping];
        id<MTLBuffer> cout = lc.conv_state[lc.conv_ping ^ 1];
        lc.conv_ping ^= 1;
        id<MTLBuffer> ssm_in = lc.ssm_state[lc.ssm_ping];

        if (T >= 128u && !save_rollback_active) {
            ensure_wy_buffers();
            uint32_t num_chunks = (T + 63u) / 64u;
            [enc setComputePipelineState:p_deltanet_conv_f16];
            [enc setBuffer:qkvzab_buf offset:0 atIndex:0]; [enc setBuffer:lw.lin_conv_w offset:0 atIndex:1];
            [enc setBuffer:cin offset:0 atIndex:2]; [enc setBuffer:cout offset:0 atIndex:3];
            [enc setBuffer:lw.lin_A_log offset:0 atIndex:4]; [enc setBuffer:lw.lin_dt_bias offset:0 atIndex:5];
            [enc setBuffer:conv_out_buf offset:0 atIndex:6]; [enc setBuffer:g_buf offset:0 atIndex:7];
            [enc setBuffer:beta_buf offset:0 atIndex:8]; [enc setBytes:&T length:4 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(64, (T + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            bar(enc);

            [enc setComputePipelineState:p_deltanet_wy_prep];
            [enc setBuffer:conv_out_buf offset:0 atIndex:0]; [enc setBuffer:g_buf offset:0 atIndex:1];
            [enc setBuffer:beta_buf offset:0 atIndex:2]; [enc setBuffer:wy_W_buf offset:0 atIndex:3];
            [enc setBuffer:wy_U_buf offset:0 atIndex:4]; [enc setBuffer:wy_Gend_buf offset:0 atIndex:5];
            [enc setBytes:&T length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(num_chunks, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            bar(enc);

            [enc setComputePipelineState:p_deltanet_wy_sweep];
            [enc setBuffer:conv_out_buf offset:0 atIndex:0]; [enc setBuffer:wy_W_buf offset:0 atIndex:1];
            [enc setBuffer:wy_U_buf offset:0 atIndex:2]; [enc setBuffer:wy_Gend_buf offset:0 atIndex:3];
            [enc setBuffer:wy_P_buf offset:0 atIndex:4]; [enc setBuffer:ssm_in offset:0 atIndex:5];
            [enc setBuffer:ssm_in offset:0 atIndex:6]; [enc setBytes:&T length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(8, 32, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            bar(enc);

            [enc setComputePipelineState:p_deltanet_wy_out];
            [enc setBuffer:conv_out_buf offset:0 atIndex:0]; [enc setBuffer:wy_U_buf offset:0 atIndex:1];
            [enc setBuffer:wy_Gend_buf offset:0 atIndex:2]; [enc setBuffer:wy_P_buf offset:0 atIndex:3];
            [enc setBuffer:wy_W_buf offset:0 atIndex:4]; [enc setBytes:&T length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(num_chunks, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            bar(enc);

            [enc setComputePipelineState:p_deltanet_norm_h2h];
            [enc setBuffer:wy_W_buf offset:0 atIndex:0]; [enc setBuffer:qkvzab_buf offset:0 atIndex:1];
            [enc setBuffer:lw.lin_norm_w offset:0 atIndex:2]; [enc setBuffer:attn_y_buf offset:0 atIndex:3];
            [enc setBytes:&eps length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(32, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            return attn_y_buf;
        }

        id<MTLBuffer> c_out_buf = save_rollback_active ? lc.verify_conv_out : conv_out_buf;
        id<MTLBuffer> g_out_buf = save_rollback_active ? lc.verify_g : g_buf;
        id<MTLBuffer> b_out_buf = save_rollback_active ? lc.verify_beta : beta_buf;
        uint32_t save_h = save_rollback_active ? 1u : 0u;

        [enc setComputePipelineState:p_deltanet_conv];
        [enc setBuffer:qkvzab_buf offset:0 atIndex:0]; [enc setBuffer:lw.lin_conv_w offset:0 atIndex:1];
        [enc setBuffer:cin offset:0 atIndex:2]; [enc setBuffer:cout offset:0 atIndex:3];
        [enc setBuffer:lw.lin_A_log offset:0 atIndex:4]; [enc setBuffer:lw.lin_dt_bias offset:0 atIndex:5];
        [enc setBuffer:c_out_buf offset:0 atIndex:6]; [enc setBuffer:g_out_buf offset:0 atIndex:7];
        [enc setBuffer:b_out_buf offset:0 atIndex:8]; [enc setBuffer:lc.verify_conv_hist offset:0 atIndex:9];
        [enc setBytes:&T length:4 atIndex:10]; [enc setBytes:&save_h length:4 atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(64, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        bar(enc);

        // When save_rollback_active=true, keep ssm_state[ssm_ping] untouched and write to ssm_state[ssm_ping^1]!
        // When save_rollback_active=false, update in-place (ssm_in == ssm_out)!
        id<MTLBuffer> ssm_out = save_rollback_active ? lc.ssm_state[lc.ssm_ping ^ 1] : ssm_in;
        [enc setComputePipelineState:p_deltanet_recur];
        [enc setBuffer:c_out_buf offset:0 atIndex:0]; [enc setBuffer:g_out_buf offset:0 atIndex:1];
        [enc setBuffer:b_out_buf offset:0 atIndex:2]; [enc setBuffer:ssm_in offset:0 atIndex:3];
        [enc setBuffer:ssm_out offset:0 atIndex:4]; [enc setBuffer:attn_y_buf offset:0 atIndex:5];
        [enc setBytes:&T length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(4, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        bar(enc);
        if (T >= 17u) {
            // Write half output into dead conv_out_buf to avoid in-place float->half aliasing on attn_y_buf.
            [enc setComputePipelineState:p_deltanet_norm_f2h];
            [enc setBuffer:attn_y_buf offset:0 atIndex:0]; [enc setBuffer:qkvzab_buf offset:0 atIndex:1];
            [enc setBuffer:lw.lin_norm_w offset:0 atIndex:2]; [enc setBuffer:conv_out_buf offset:0 atIndex:3];
            [enc setBytes:&eps length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(32, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            return conv_out_buf;
        }
        [enc setComputePipelineState:p_deltanet_norm];
        [enc setBuffer:attn_y_buf offset:0 atIndex:0]; [enc setBuffer:qkvzab_buf offset:0 atIndex:1];
        [enc setBuffer:lw.lin_norm_w offset:0 atIndex:2]; [enc setBytes:&eps length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(32, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return attn_y_buf;
    }

    inline void encode_deltanet(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw,
                                LayerCache& lc, uint32_t T, float eps) {
        encode_q8_g64(enc, lw.lin_qkvzab, mixed_buf, qkvzab_buf, T, T >= 17u);
        bar(enc);
        id<MTLBuffer> y_buf = encode_deltanet_core(enc, lw, lc, T, eps);
        bar(enc);
        encode_out_hc_256(enc, lw.lin_out_proj, y_buf, T);
        bar(enc);
    }

    inline void encode_qsa(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw,
                           LayerCache& lc, uint32_t T, uint32_t past_len, uint32_t max_seq, float eps) {
        encode_q8_g64(enc, lw.attn_qkvi, mixed_buf, qkvzab_buf, T, T >= 17u);
        bar(enc);
        [enc setComputePipelineState:p_qsa_prep];
        [enc setBuffer:qkvzab_buf offset:0 atIndex:0]; [enc setBuffer:lw.attn_q_norm offset:0 atIndex:1];
        [enc setBuffer:lw.attn_k_norm offset:0 atIndex:2]; [enc setBuffer:lw.idx_q_norm offset:0 atIndex:3];
        [enc setBuffer:qsa_Q_buf offset:0 atIndex:4]; [enc setBuffer:lc.k_cache offset:0 atIndex:5];
        [enc setBuffer:lc.v_cache offset:0 atIndex:6]; [enc setBuffer:qsa_IQ_buf offset:0 atIndex:7];
        [enc setBuffer:lc.ik_cache offset:0 atIndex:8]; [enc setBytes:&past_len length:4 atIndex:9];
        [enc setBuffer:page_table offset:0 atIndex:10]; [enc setBuffer:positions offset:0 atIndex:12]; [enc setBytes:&eps length:4 atIndex:11];
        [enc setBytes:&T length:4 atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(23, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        bar(enc);

        uint32_t total_blocks = (past_len + T) / 4u;
        if (total_blocks > lc.built_blocks) {
            uint32_t num_new = total_blocks - lc.built_blocks, first_blk = lc.built_blocks;
            [enc setComputePipelineState:p_qsa_blocks];
            [enc setBuffer:lc.ik_cache offset:0 atIndex:0]; [enc setBuffer:lw.idx_k_norm offset:0 atIndex:1];
            [enc setBuffer:lc.iblk_cache offset:0 atIndex:2]; [enc setBytes:&first_blk length:4 atIndex:3];
            [enc setBytes:&eps length:4 atIndex:4]; [enc setBuffer:page_table offset:0 atIndex:5]; [enc setBuffer:positions offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(num_new, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            lc.built_blocks = total_blocks;
            bar(enc);
        }
        if (total_blocks > 512u) {
            if (T >= 2u) {
                [enc setComputePipelineState:p_qsa_score_mma];
                [enc setBuffer:qsa_IQ_buf offset:0 atIndex:0]; [enc setBuffer:lc.iblk_cache offset:0 atIndex:1];
                [enc setBuffer:qsa_scores_buf offset:0 atIndex:2]; [enc setBytes:&past_len length:4 atIndex:3];
                [enc setBytes:&total_blocks length:4 atIndex:4]; [enc setBytes:&T length:4 atIndex:5];
                [enc setBuffer:page_table offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((total_blocks + 63u) / 64u, (T + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:p_qsa_score];
                [enc setBuffer:qsa_IQ_buf offset:0 atIndex:0]; [enc setBuffer:lc.iblk_cache offset:0 atIndex:1];
                [enc setBuffer:qsa_scores_buf offset:0 atIndex:2]; [enc setBytes:&past_len length:4 atIndex:3];
                [enc setBytes:&total_blocks length:4 atIndex:4]; [enc setBuffer:page_table offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((total_blocks + 3u) / 4u, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            bar(enc);
            [enc setComputePipelineState:p_qsa_topk];
            [enc setBuffer:qsa_scores_buf offset:0 atIndex:0]; [enc setBuffer:qsa_sel_buf offset:0 atIndex:1];
            [enc setBytes:&past_len length:4 atIndex:2]; [enc setBytes:&total_blocks length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            bar(enc);
        }
        if (T >= 17u) {
            [enc setComputePipelineState:p_qsa_mma];
            [enc setBuffer:qsa_Q_buf offset:0 atIndex:0]; [enc setBuffer:lc.k_cache offset:0 atIndex:1];
            [enc setBuffer:lc.v_cache offset:0 atIndex:2]; [enc setBuffer:qkvzab_buf offset:0 atIndex:3];
            [enc setBuffer:qsa_sel_buf offset:0 atIndex:4]; [enc setBuffer:attn_y_buf offset:0 atIndex:5];
            [enc setBytes:&past_len length:4 atIndex:6]; [enc setBuffer:page_table offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(2, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            bar(enc);
        } else {
            uint32_t splits = ((past_len + T) < 64u) ? 1u : ((T == 1u) ? 32u : 8u);
            [enc setComputePipelineState:p_qsa_flash];
            [enc setBuffer:qsa_Q_buf offset:0 atIndex:0]; [enc setBuffer:lc.k_cache offset:0 atIndex:1];
            [enc setBuffer:lc.v_cache offset:0 atIndex:2]; [enc setBuffer:qkvzab_buf offset:0 atIndex:3];
            [enc setBuffer:qsa_sel_buf offset:0 atIndex:4]; [enc setBuffer:attn_y_buf offset:0 atIndex:5];
            [enc setBuffer:qsa_flash_buf offset:0 atIndex:6]; [enc setBytes:&past_len length:4 atIndex:7];
            [enc setBuffer:page_table offset:0 atIndex:8]; [enc setBytes:&splits length:4 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(2, T, splits) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            bar(enc);
            if (splits > 1u) {
                [enc setComputePipelineState:p_qsa_merge];
                [enc setBuffer:qsa_flash_buf offset:0 atIndex:0]; [enc setBuffer:qkvzab_buf offset:0 atIndex:1];
                [enc setBuffer:attn_y_buf offset:0 atIndex:2]; [enc setBytes:&splits length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(16, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(enc);
            }
        }
        encode_out_hc_256(enc, lw.attn_o_proj, attn_y_buf, T);
        bar(enc);
    }

    // Every channel is independent. With half4 partial storage, full width=2048
    // fits in a single pass up to T=max_rows (halving DRAM traffic and eliminating 2nd pass).
    inline void encode_grouped_down(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw,
                                    uint32_t T, uint32_t max_tiles, bool use_m16) {
        const uint32_t width = 2048u;
        const uint32_t range[2] = {0u, width};
        [enc setComputePipelineState:use_m16 ? p_moe_down_grp_m16 : p_moe_down_grp_m32];
        [enc setBuffer:lw.moe_down.w offset:0 atIndex:0]; [enc setBuffer:lw.moe_down.s offset:0 atIndex:1]; [enc setBuffer:lw.moe_down.b offset:0 atIndex:2];
        [enc setBuffer:moe_mid_buf offset:0 atIndex:3]; [enc setBuffer:topk_w_buf offset:0 atIndex:4];
        [enc setBuffer:active_exps_buf offset:0 atIndex:5]; [enc setBuffer:num_active_buf offset:0 atIndex:6];
        [enc setBuffer:exp_offset_buf offset:0 atIndex:7]; [enc setBuffer:exp_count_buf offset:0 atIndex:8];
        [enc setBuffer:sorted_ts_buf offset:0 atIndex:9]; [enc setBuffer:partial_buf offset:0 atIndex:10];
        [enc setBytes:range length:sizeof(range) atIndex:11];
        uint32_t gx = use_m16 ? (width / 64u) : (width / 32u);
        [enc dispatchThreadgroups:MTLSizeMake(gx, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        bar(enc);

        [enc setComputePipelineState:p_hc_inj_flat];
        [enc setBuffer:attn_y_buf offset:0 atIndex:0]; [enc setBuffer:inj_gate_buf offset:0 atIndex:1];
        [enc setBuffer:H_buf offset:0 atIndex:2];
        [enc setBuffer:partial_buf offset:0 atIndex:3];
        [enc setBytes:range length:sizeof(range) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(width / 1024u, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar(enc);
    }

    inline void encode_moe(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw, uint32_t T) {
        if (T == 1u) {
            // CONCURRENT GROUP 1: Router Split-4 + Shared Gate AND Shared Expert Gate+Up+SwiGLU
            [enc setComputePipelineState:p_moe_router_s4];
            [enc setBuffer:lw.router_w offset:0 atIndex:0];
            [enc setBuffer:lw.sh_gate_w.w offset:0 atIndex:1]; [enc setBuffer:lw.sh_gate_w.s offset:0 atIndex:2]; [enc setBuffer:lw.sh_gate_w.b offset:0 atIndex:3];
            [enc setBuffer:mixed_buf offset:0 atIndex:4]; [enc setBuffer:router_buf offset:0 atIndex:5]; [enc setBuffer:sh_scale_buf offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(65, 4, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:p_sh_gate_up_2r];
            [enc setBuffer:lw.sh_gate.w offset:0 atIndex:0]; [enc setBuffer:lw.sh_gate.s offset:0 atIndex:1]; [enc setBuffer:lw.sh_gate.b offset:0 atIndex:2];
            [enc setBuffer:lw.sh_up.w offset:0 atIndex:3]; [enc setBuffer:lw.sh_up.s offset:0 atIndex:4]; [enc setBuffer:lw.sh_up.b offset:0 atIndex:5];
            [enc setBuffer:mixed_buf offset:0 atIndex:6]; [enc setBuffer:sh_mid_buf offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            bar(enc);

            [enc setComputePipelineState:p_moe_topk];
            [enc setBuffer:router_buf offset:0 atIndex:0]; [enc setBuffer:topk_idx_buf offset:0 atIndex:1]; [enc setBuffer:topk_w_buf offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            bar(enc);

            [enc setComputePipelineState:p_moe_gu_inter];
            [enc setBuffer:lw.moe_gu.w offset:0 atIndex:0]; [enc setBuffer:lw.moe_gu.s offset:0 atIndex:1]; [enc setBuffer:lw.moe_gu.b offset:0 atIndex:2];
            [enc setBuffer:mixed_buf offset:0 atIndex:3]; [enc setBuffer:topk_idx_buf offset:0 atIndex:4]; [enc setBuffer:moe_mid_buf offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(64, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_sh_down_inj];
            [enc setBuffer:lw.sh_down.w offset:0 atIndex:0]; [enc setBuffer:lw.sh_down.s offset:0 atIndex:1]; [enc setBuffer:lw.sh_down.b offset:0 atIndex:2];
            [enc setBuffer:sh_mid_buf offset:0 atIndex:3]; [enc setBuffer:sh_scale_buf offset:0 atIndex:4];
            [enc setBuffer:inj_gate_buf offset:0 atIndex:5]; [enc setBuffer:H_buf offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            bar(enc);

            [enc setComputePipelineState:p_moe_down_epar8];
            [enc setBuffer:lw.moe_down.w offset:0 atIndex:0]; [enc setBuffer:lw.moe_down.s offset:0 atIndex:1]; [enc setBuffer:lw.moe_down.b offset:0 atIndex:2];
            [enc setBuffer:moe_mid_buf offset:0 atIndex:3]; [enc setBuffer:topk_idx_buf offset:0 atIndex:4]; [enc setBuffer:topk_w_buf offset:0 atIndex:5];
            [enc setBuffer:inj_gate_buf offset:0 atIndex:6]; [enc setBuffer:partial_buf offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(256, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            reduce_rows(enc,T,8);
            bar(enc);
        } else if (T <= 16u) {
            uint32_t m_tiles = (T + 7u) / 8u;
            uint32_t tile_m = 8u;
            uint32_t max_tiles = std::min(T * 8u, 256u) + (T * 8u) / 8u;

            [enc setComputePipelineState:p_moe_router_m8_s4];
            [enc setBuffer:lw.router_w offset:0 atIndex:0];
            [enc setBuffer:lw.sh_gate_w.w offset:0 atIndex:1]; [enc setBuffer:lw.sh_gate_w.s offset:0 atIndex:2]; [enc setBuffer:lw.sh_gate_w.b offset:0 atIndex:3];
            [enc setBuffer:mixed_buf offset:0 atIndex:4]; [enc setBuffer:router_buf offset:0 atIndex:5]; [enc setBuffer:sh_scale_buf offset:0 atIndex:6];
            [enc setBytes:&T length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(17, 4, m_tiles) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:p_sh_gu_m8_s4];
            [enc setBuffer:lw.sh_gate.w offset:0 atIndex:0]; [enc setBuffer:lw.sh_gate.s offset:0 atIndex:1]; [enc setBuffer:lw.sh_gate.b offset:0 atIndex:2];
            [enc setBuffer:lw.sh_up.w offset:0 atIndex:3]; [enc setBuffer:lw.sh_up.s offset:0 atIndex:4]; [enc setBuffer:lw.sh_up.b offset:0 atIndex:5];
            [enc setBuffer:mixed_buf offset:0 atIndex:6]; [enc setBuffer:sh_gu_part_buf offset:0 atIndex:7]; [enc setBytes:&T length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(64, 4, m_tiles) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            bar(enc);

            [enc setComputePipelineState:p_moe_tkg_sh_m8];
            [enc setBuffer:router_buf offset:0 atIndex:0]; [enc setBuffer:topk_idx_buf offset:0 atIndex:1]; [enc setBuffer:topk_w_buf offset:0 atIndex:2];
            [enc setBuffer:active_exps_buf offset:0 atIndex:3]; [enc setBuffer:num_active_buf offset:0 atIndex:4];
            [enc setBuffer:exp_offset_buf offset:0 atIndex:5]; [enc setBuffer:exp_count_buf offset:0 atIndex:6];
            [enc setBuffer:sorted_ts_buf offset:0 atIndex:7]; [enc setBuffer:sh_gu_part_buf offset:0 atIndex:8];
            [enc setBuffer:sh_mid_buf offset:0 atIndex:9]; [enc setBytes:&T length:4 atIndex:10]; [enc setBytes:&tile_m length:4 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(1u + T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            bar(enc);

            // CONCURRENT: Grouped MoE Gate+Up AND Shared Expert Down+HC Inject (100% OVERLAPPED!)
            [enc setComputePipelineState:p_moe_gu_grp];
            [enc setBuffer:lw.moe_gu.w offset:0 atIndex:0]; [enc setBuffer:lw.moe_gu.s offset:0 atIndex:1]; [enc setBuffer:lw.moe_gu.b offset:0 atIndex:2];
            [enc setBuffer:mixed_buf offset:0 atIndex:3]; [enc setBuffer:active_exps_buf offset:0 atIndex:4];
            [enc setBuffer:num_active_buf offset:0 atIndex:5]; [enc setBuffer:exp_offset_buf offset:0 atIndex:6];
            [enc setBuffer:exp_count_buf offset:0 atIndex:7]; [enc setBuffer:sorted_ts_buf offset:0 atIndex:8];
            [enc setBuffer:moe_mid_buf offset:0 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(64, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:p_sh_down_m8];
            [enc setBuffer:lw.sh_down.w offset:0 atIndex:0]; [enc setBuffer:lw.sh_down.s offset:0 atIndex:1]; [enc setBuffer:lw.sh_down.b offset:0 atIndex:2];
            [enc setBuffer:sh_mid_buf offset:0 atIndex:3]; [enc setBuffer:sh_scale_buf offset:0 atIndex:4];
            [enc setBuffer:inj_gate_buf offset:0 atIndex:5]; [enc setBuffer:H_buf offset:0 atIndex:6];
            [enc setBytes:&T length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(128, m_tiles, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            bar(enc);

            [enc setComputePipelineState:p_moe_down_grp];
            [enc setBuffer:lw.moe_down.w offset:0 atIndex:0]; [enc setBuffer:lw.moe_down.s offset:0 atIndex:1]; [enc setBuffer:lw.moe_down.b offset:0 atIndex:2];
            [enc setBuffer:moe_mid_buf offset:0 atIndex:3]; [enc setBuffer:topk_w_buf offset:0 atIndex:4];
            [enc setBuffer:active_exps_buf offset:0 atIndex:5]; [enc setBuffer:num_active_buf offset:0 atIndex:6];
            [enc setBuffer:exp_offset_buf offset:0 atIndex:7]; [enc setBuffer:exp_count_buf offset:0 atIndex:8];
            [enc setBuffer:sorted_ts_buf offset:0 atIndex:9]; [enc setBuffer:inj_gate_buf offset:0 atIndex:10];
            [enc setBuffer:partial_buf offset:0 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(128, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            reduce_rows(enc,T,8);
            bar(enc);
        } else {
            // Prefill (T >= 17): Adaptive BM=16 (T<=512) or BM=32 64t (T>512) Grouped MoE!
            uint32_t m64 = (T + 63u) / 64u;
            bool use_m16 = (T <= 512u);
            uint32_t tile_m = use_m16 ? 16u : 32u;
            uint32_t max_tiles = std::min(T * 8u, 256u) + (T * 8u) / tile_m;

            [enc setComputePipelineState:p_moe_router_m64];
            [enc setBuffer:lw.router_w offset:0 atIndex:0];
            [enc setBuffer:lw.sh_gate_w.w offset:0 atIndex:1]; [enc setBuffer:lw.sh_gate_w.s offset:0 atIndex:2]; [enc setBuffer:lw.sh_gate_w.b offset:0 atIndex:3];
            [enc setBuffer:mixed_buf offset:0 atIndex:4]; [enc setBuffer:router_buf offset:0 atIndex:5]; [enc setBuffer:sh_scale_buf offset:0 atIndex:6];
            [enc setBytes:&T length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(5, m64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_sh_gu_m64];
            [enc setBuffer:lw.sh_gate.w offset:0 atIndex:0]; [enc setBuffer:lw.sh_gate.s offset:0 atIndex:1]; [enc setBuffer:lw.sh_gate.b offset:0 atIndex:2];
            [enc setBuffer:lw.sh_up.w offset:0 atIndex:3]; [enc setBuffer:lw.sh_up.s offset:0 atIndex:4]; [enc setBuffer:lw.sh_up.b offset:0 atIndex:5];
            [enc setBuffer:mixed_buf offset:0 atIndex:6]; [enc setBuffer:sh_mid_buf offset:0 atIndex:7]; [enc setBytes:&T length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(16, m64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            bar(enc);

            [enc setComputePipelineState:p_moe_topk_flat];
            [enc setBuffer:router_buf offset:0 atIndex:0]; [enc setBuffer:topk_idx_buf offset:0 atIndex:1]; [enc setBuffer:topk_w_buf offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            bar(enc);

            [enc setComputePipelineState:p_moe_group];
            [enc setBuffer:topk_idx_buf offset:0 atIndex:0]; [enc setBuffer:active_exps_buf offset:0 atIndex:1];
            [enc setBuffer:num_active_buf offset:0 atIndex:2]; [enc setBuffer:exp_offset_buf offset:0 atIndex:3];
            [enc setBuffer:exp_count_buf offset:0 atIndex:4]; [enc setBuffer:sorted_ts_buf offset:0 atIndex:5];
            [enc setBytes:&T length:4 atIndex:6]; [enc setBytes:&tile_m length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            bar(enc);

            // CONCURRENT: Load-Balanced MoE Gate+Up (FP16 moe_mid) AND Shared Expert Down -> SLC flat moe_acc!
            [enc setComputePipelineState:use_m16 ? p_moe_gu_grp_m16 : p_moe_gu_grp_m32];
            [enc setBuffer:lw.moe_gu.w offset:0 atIndex:0]; [enc setBuffer:lw.moe_gu.s offset:0 atIndex:1]; [enc setBuffer:lw.moe_gu.b offset:0 atIndex:2];
            [enc setBuffer:mixed_buf offset:0 atIndex:3]; [enc setBuffer:active_exps_buf offset:0 atIndex:4];
            [enc setBuffer:num_active_buf offset:0 atIndex:5]; [enc setBuffer:exp_offset_buf offset:0 atIndex:6];
            [enc setBuffer:exp_count_buf offset:0 atIndex:7]; [enc setBuffer:sorted_ts_buf offset:0 atIndex:8];
            [enc setBuffer:moe_mid_buf offset:0 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(use_m16 ? 16u : 32u, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:p_sh_down_flat_m64];
            [enc setBuffer:lw.sh_down.w offset:0 atIndex:0]; [enc setBuffer:lw.sh_down.s offset:0 atIndex:1]; [enc setBuffer:lw.sh_down.b offset:0 atIndex:2];
            [enc setBuffer:sh_mid_buf offset:0 atIndex:3]; [enc setBuffer:sh_scale_buf offset:0 atIndex:4];
            [enc setBuffer:attn_y_buf offset:0 atIndex:5]; [enc setBytes:&T length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(32, m64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            bar(enc);

            encode_grouped_down(enc, lw, T, max_tiles, use_m16);
        }
    }

    inline void encode_lm_head_logits(id<MTLComputeCommandEncoder> enc, uint32_t token_offset_in_mixed, uint32_t T_out) {
        if (!logits_buf) logits_buf = alloc_buf(size_t(8) * 248320u * sizeof(float));
        size_t x_off = size_t(token_offset_in_mixed) * 2048u * sizeof(float);
        if (T_out == 1u) {
            [enc setComputePipelineState:p_q8_g64_gemv];
            [enc setBuffer:lm_head.w offset:0 atIndex:0]; [enc setBuffer:lm_head.s offset:0 atIndex:1]; [enc setBuffer:lm_head.b offset:0 atIndex:2];
            [enc setBuffer:mixed_buf offset:x_off atIndex:3]; [enc setBuffer:logits_buf offset:0 atIndex:4];
            [enc setBytes:&lm_head.N length:4 atIndex:5]; [enc setBytes:&lm_head.K length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((lm_head.N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:p_q8_g64_m8];
            [enc setBuffer:lm_head.w offset:0 atIndex:0]; [enc setBuffer:lm_head.s offset:0 atIndex:1]; [enc setBuffer:lm_head.b offset:0 atIndex:2];
            [enc setBuffer:mixed_buf offset:x_off atIndex:3]; [enc setBuffer:logits_buf offset:0 atIndex:4];
            [enc setBytes:&lm_head.N length:4 atIndex:5]; [enc setBytes:&lm_head.K length:4 atIndex:6]; [enc setBytes:&T_out length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((lm_head.N + 15u) / 16u, (T_out + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    }

    inline void encode_lm_head_argmax(id<MTLComputeCommandEncoder> enc, uint32_t token_offset_in_mixed,
                                     uint32_t T_out, bool want_logits = false) {
        uint32_t V = 248320, num_tgs = (V + 63u) / 64u;
        if (T_out == 1u) {
            [enc setComputePipelineState:p_lm_stage1];
            [enc setBuffer:lm_head.w offset:0 atIndex:0]; [enc setBuffer:lm_head.s offset:0 atIndex:1]; [enc setBuffer:lm_head.b offset:0 atIndex:2];
            [enc setBuffer:mixed_buf offset:size_t(token_offset_in_mixed) * 2048u * sizeof(float) atIndex:3];
            [enc setBuffer:lm_part_val offset:0 atIndex:4]; [enc setBuffer:lm_part_idx offset:0 atIndex:5];
            [enc setBytes:&V length:4 atIndex:6]; [enc setBytes:&num_tgs length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:p_lm_stage1_m8];
            if (!logits_buf) logits_buf = alloc_buf(size_t(8) * V * sizeof(float));
            uint32_t write_logits = want_logits;
            [enc setBuffer:logits_buf offset:0 atIndex:9];
            [enc setBytes:&write_logits length:4 atIndex:10];
            [enc setBuffer:lm_head.w offset:0 atIndex:0]; [enc setBuffer:lm_head.s offset:0 atIndex:1]; [enc setBuffer:lm_head.b offset:0 atIndex:2];
            [enc setBuffer:mixed_buf offset:size_t(token_offset_in_mixed) * 2048u * sizeof(float) atIndex:3];
            [enc setBuffer:lm_part_val offset:0 atIndex:4]; [enc setBuffer:lm_part_idx offset:0 atIndex:5];
            [enc setBytes:&V length:4 atIndex:6]; [enc setBytes:&num_tgs length:4 atIndex:7]; [enc setBytes:&T_out length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        bar(enc);
        [enc setComputePipelineState:p_lm_stage2];
        [enc setBuffer:lm_part_val offset:0 atIndex:0]; [enc setBuffer:lm_part_idx offset:0 atIndex:1];
        [enc setBuffer:out_tok_buf offset:0 atIndex:2]; [enc setBuffer:out_val_buf offset:0 atIndex:3];
        [enc setBytes:&num_tgs length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(T_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    inline void encode_layer(id<MTLComputeCommandEncoder> enc, int i, uint32_t T, uint32_t past_len, uint32_t max_seq, float eps) {
        const auto& lw = layers[i];
        auto& lc = caches[i];
        if (lw.has_ple) encode_ple(enc, T, eps);

        encode_hc_rms_g2048(enc, H_buf, lw.attn_hc.hc_norm, normed_buf, T, eps);
        bar(enc);
        encode_hc_down_split4(enc, lw.attn_hc.down_inj, normed_buf, T);
        bar(enc);
        encode_hc_up_mix(enc, lw.attn_hc.up, T, 1, 1);
        bar(enc);

        // Capture next_hc (layers 20, 24, 28, 32, 36 attn_hc mixed_buf -> exact DFlash2 tap for [19,23,27,31,35]!)
        // Runs CONCURRENTLY with attention projection (both read mixed_buf -> 0.000 ms overhead!)
        if (capture_dflash_active && (i == 20 || i == 24 || i == 28 || i == 32 || i == 36)) {
            uint32_t slot = (uint32_t)((i - 20) / 4);
            [enc setComputePipelineState:(T >= 17u) ? p_copy_mixed_f16_dflash : p_hc_stream_mean];
            [enc setBuffer:mixed_buf offset:0 atIndex:0]; [enc setBuffer:dflash_cap_buf offset:capture_offset atIndex:1];
            [enc setBytes:&slot length:4 atIndex:2]; [enc setBytes:&T length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(512, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        if (lw.is_linear) encode_deltanet(enc, lw, lc, T, eps);
        else encode_qsa(enc, lw, lc, T, past_len, max_seq, eps);

        encode_hc_rms_g2048(enc, H_buf, lw.mlp_hc.hc_norm, normed_buf, T, eps);
        bar(enc);
        encode_hc_down_split4(enc, lw.mlp_hc.down_inj, normed_buf, T);
        bar(enc);
        encode_hc_up_mix(enc, lw.mlp_hc.up, T, 1, 1);
        bar(enc);
        encode_moe(enc, lw, T);
    }
};

Qwen4Engine::Qwen4Engine() : impl_(new Impl()) {}
Qwen4Engine::~Qwen4Engine() {
    // Destructors must not throw during Metal error unwinding. The normal
    // inference and checkpoint paths still propagate rollback errors.
    if (impl_ && impl_->pending_rb_cb) [impl_->pending_rb_cb waitUntilCompleted];
    delete impl_;
}
int Qwen4Engine::current_pos() const { return impl_->cur_pos; }

void Qwen4Engine::load(const std::string& model_dir, const std::string& shader_path, int max_seq_len) {
    @autoreleasepool {
        cfg_.max_seq_len = impl_->active_limit = max_seq_len;
        if (const char* value = std::getenv("Q4_SECONDARY_LIMIT"))
            impl_->secondary_limit = std::clamp(std::atoi(value), 32768, 524288);
        namespace fs = std::filesystem;
        std::string signature = fs::canonical(model_dir).string();
        std::vector<std::string> shards;
        for (const auto& f : fs::directory_iterator(model_dir)) {
            if (f.path().extension() == ".safetensors")
                shards.push_back(f.path().filename().string() + std::to_string(int64_t(f.last_write_time().time_since_epoch().count())));
        }
        std::sort(shards.begin(),shards.end());
        for (const auto& shard : shards) signature += shard;
        // Change this ABI tag when token semantics, recurrent state or KV
        // layouts change. Hash the actual target shader as well as the model.
        std::ifstream shader_file(shader_path, std::ios::binary);
        if (!shader_file) throw std::runtime_error("Missing target shader");
        signature += "|qsa-bf16-state-f32-v7|";
        signature.append(std::istreambuf_iterator<char>(shader_file),std::istreambuf_iterator<char>());
        impl_->cache_namespace = "v7-" + PageStore::hex(PageStore::hash(signature.data(), signature.size()));
        impl_->store.open(impl_->ssd_cache_dir());
        const char* env = std::getenv("Q4_CHUNK");
        cfg_.max_batch_tokens = std::clamp(env ? std::atoi(env) : 4096, 2048, 8192);
        auto t0 = std::chrono::steady_clock::now();
        impl_->dev = MTLCreateSystemDefaultDevice();
        if (!impl_->dev) throw std::runtime_error("No Metal device");
        impl_->queue = [impl_->dev newCommandQueue];
        impl_->rb_queue = [impl_->dev newCommandQueue];
        impl_->pipe_ev = [impl_->dev newEvent];
        impl_->rb_ev = [impl_->dev newEvent];

        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:shader_path.c_str()]
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!src) throw std::runtime_error("Failed to read shader: " + shader_path);
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeFast;
        impl_->lib = [impl_->dev newLibraryWithSource:src options:opts error:&err];
        if (!impl_->lib) throw std::runtime_error("Shader compile failed:\n" + std::string([[err localizedDescription] UTF8String]));

        impl_->p_embed          = impl_->make_pipe("embed_q8_g64_tile4");
        impl_->p_rms_g2048      = impl_->make_pipe("rms_norm_qwen4_g2048");
        impl_->p_q8_g64_gemv    = impl_->make_pipe("q8_g64_gemv");
        impl_->p_hc_down_split4 = impl_->make_pipe("hc_down_inj_split8_na");
        impl_->p_hc_up_mix      = impl_->make_pipe("hc_up_mix_s8");
        impl_->p_out_hc_256     = impl_->make_pipe("q8_g64_out_hc_inject_b3");
        impl_->p_ple_gate       = impl_->make_pipe("ple_gate_apply");
        impl_->p_ple_conv_add   = impl_->make_pipe("ple_dilated_conv_add_H");
        impl_->p_deltanet_conv  = impl_->make_pipe("deltanet_conv_norm_gbeta_fused");
        impl_->p_deltanet_recur = impl_->make_pipe("deltanet_recurrence");
        impl_->p_deltanet_norm  = impl_->make_pipe("deltanet_rms_norm_gated_sigmoid");
        impl_->p_qsa_prep       = impl_->make_pipe("qsa_prep_qkv_rope");
        impl_->p_qsa_blocks     = impl_->make_pipe("qsa_build_index_blocks");
        impl_->p_qsa_score      = impl_->make_pipe("qsa_indexer_score");
        impl_->p_qsa_topk       = impl_->make_pipe("qsa_indexer_topk512");
        impl_->p_moe_router_s4  = impl_->make_pipe("moe_router_split4_and_shgate");
        impl_->p_moe_topk       = impl_->make_pipe("moe_softmax_topk8_fast");
        impl_->p_sh_gate_up_2r  = impl_->make_pipe("shared_gate_up_2r");
        impl_->p_sh_down_inj    = impl_->make_pipe("shared_down_hc_inject");
        impl_->p_moe_gu_inter   = impl_->make_pipe("moe_interleaved_gate_up_2r");
        impl_->p_moe_down_epar8 = impl_->make_pipe("moe_down_epar8_hc_inject");
        impl_->p_lm_stage1      = impl_->make_pipe("lm_head_q8_g64_argmax_stage1");
        impl_->p_lm_stage2      = impl_->make_pipe("lm_head_argmax_stage2");
        impl_->p_hc_stream_mean = impl_->make_pipe("copy_mixed_to_dflash_cap");
        impl_->p_copy_mixed_f16_dflash = impl_->make_pipe("copy_mixed_f16_to_dflash_cap");
        impl_->p_q8_g64_m8      = impl_->make_pipe("q8_g64_gemm_m8_n16");
        impl_->p_q8_g64_m64     = impl_->make_pipe("q8_g64_gemm_m64_n64");
        impl_->p_q8_g64_m32n32_f16 = impl_->make_pipe("q8_g64_gemm_m32_n32_f16");
        impl_->p_hc_up_mix_m8   = impl_->make_pipe("hc_up_mix_m8_n16");
        impl_->p_out_hc_m8      = impl_->make_pipe("q8_g64_out_hc_inject_m8");
        impl_->p_out_hc_m64     = impl_->make_pipe("q8_g64_out_hc_inject_m64");
        impl_->p_out_hc_m32_f16 = impl_->make_pipe("q8_g64_out_hc_inject_m32_f16");
        impl_->p_moe_router_m8  = impl_->make_pipe("moe_router_m8_n16");
        impl_->p_moe_topk_flat  = impl_->make_pipe("moe_softmax_topk8_flat");
        impl_->p_sh_gu_m8       = impl_->make_pipe("shared_gate_up_m8");
        impl_->p_sh_down_m8     = impl_->make_pipe("shared_down_hc_inject_m8");
        impl_->p_moe_group      = impl_->make_pipe("moe_group_experts");
        impl_->p_moe_gu_grp     = impl_->make_pipe("moe_gu_grouped_q6");
        impl_->p_moe_down_grp   = impl_->make_pipe("moe_down_grouped_q6");
        impl_->p_lm_stage1_m8   = impl_->make_pipe("lm_head_q8_g64_m8_argmax_stage1");
        impl_->p_hcd_m8_s8      = impl_->make_pipe("hc_down_inj_m8_split8");
        impl_->p_hcu_m8_s8      = impl_->make_pipe("hc_up_mix_m8_s8");
        impl_->p_out_hc_m8_s4   = impl_->make_pipe("q8_g64_out_hc_inject_m8_s4");
        impl_->p_moe_router_m8_s4 = impl_->make_pipe("moe_router_m8_s4");
        impl_->p_q8_g64_m32n32  = impl_->make_pipe("q8_g64_gemm_m32_n32");
        impl_->p_hcu_m64_n64    = impl_->make_pipe("hc_up_mix_m64_n64");
        impl_->p_moe_router_m64 = impl_->make_pipe("moe_router_m64_n64");
        impl_->p_sh_gu_m64      = impl_->make_pipe("shared_gate_up_m64");
        impl_->p_sh_down_m64    = impl_->make_pipe("shared_down_hc_inject_m64");
        impl_->p_moe_gu_grp_m16 = impl_->make_pipe("moe_gu_grouped_q6_m16");
        impl_->p_moe_down_grp_m16 = impl_->make_pipe("moe_down_grouped_q6_m16");
        impl_->p_moe_gu_grp_m32 = impl_->make_pipe("moe_gu_grouped_q6_m32");
        impl_->p_moe_down_grp_m32 = impl_->make_pipe("moe_down_grouped_q6_m32");
        impl_->p_hcd_m8_n8_s16  = impl_->make_pipe("hc_down_inj_m8_n8_s16");
        impl_->p_hcd_red_m8_s16 = impl_->make_pipe("hc_down_reduce_m8_s16");
        impl_->p_hcu_m8_flat    = impl_->make_pipe("hc_up_mix_m8_flat");
        impl_->p_sh_gu_m8_s4    = impl_->make_pipe("shared_gate_up_m8_s4");
        impl_->p_moe_tkg_sh_m8  = impl_->make_pipe("moe_topk8_group_sh_swiglu_m8");
        impl_->p_qsa_flash      = impl_->make_pipe("qsa_attn_gqa8_flash");
        impl_->p_qsa_merge      = impl_->make_pipe("qsa_attn_flash_merge");
        impl_->p_qsa_mma        = impl_->make_pipe("qsa_attn_gqa8_mma");
        impl_->p_qsa_score_mma  = impl_->make_pipe("qsa_indexer_score_mma");
        impl_->p_hcd_m32_n128   = impl_->make_pipe("hc_down_inj_m32_n128");
        impl_->p_rms_g2048_f16  = impl_->make_pipe("rms_norm_qwen4_g2048_f16");
        impl_->p_hcd_m64_n64_f16 = impl_->make_pipe("hc_down_inj_m64_n64_f16");
        impl_->p_hcd_m32_n32_f16_fused = impl_->make_pipe("hc_down_inj_m32_n32_f16_fused");
        impl_->p_hcu_m64_n64_f16 = impl_->make_pipe("hc_up_mix_m64_n64_f16");
        impl_->p_hcu_m32_n32_f16_presilu = impl_->make_pipe("hc_up_mix_m32_n32_f16_presilu");
        impl_->p_sh_down_flat_m64  = impl_->make_pipe("shared_down_flat_m64");
        impl_->p_reduce_rows = impl_->make_pipe("q4_reduce_rows");
        impl_->p_hc_inj_flat       = impl_->make_pipe("hc_inject_flat_to_H");
        impl_->p_deltanet_conv_f16 = impl_->make_pipe("deltanet_conv_norm_gbeta_f16_tiled");
        impl_->p_deltanet_wy_prep  = impl_->make_pipe("deltanet_wy_prep_c64");
        impl_->p_deltanet_wy_sweep = impl_->make_pipe("deltanet_wy_sweep_c64");
        impl_->p_deltanet_wy_out   = impl_->make_pipe("deltanet_wy_output_c64");
        impl_->p_deltanet_norm_h2f = impl_->make_pipe("deltanet_rms_norm_gated_sigmoid_h2f");
        impl_->p_deltanet_norm_h2h = impl_->make_pipe("deltanet_rms_norm_gated_sigmoid_h2h");
        impl_->p_deltanet_norm_f2h = impl_->make_pipe("deltanet_rms_norm_gated_sigmoid_f16");

        impl_->st.load_dir(model_dir, "language_model.");
        impl_->embed_tokens = impl_->load_qlinear("language_model.model.embed_tokens", 248320, 2048);
        impl_->lm_head = impl_->load_qlinear("language_model.lm_head", 248320, 2048);
        impl_->final_hc.hc_norm = impl_->copy_tensor("language_model.model.hyper_connection_mixer.hc_norm.weight");
        impl_->final_hc.down_inj = impl_->load_qlinear("language_model.model.hyper_connection_mixer.input_mix_weight_down", 256, 8192);
        impl_->final_hc.up = impl_->load_repacked_hc_up("language_model.model.hyper_connection_mixer.input_mix_weight_up");

        {
            std::string pfx = "language_model.model.layers.1.ple.";
            std::memcpy(impl_->ple.multipliers, impl_->st.get(pfx + "ple_embedding.layer_multipliers").data, 3 * sizeof(int64_t));
            std::memcpy(impl_->ple.head_sizes, impl_->st.get(pfx + "ple_embedding.ngram_heads_vocab_sizes").data, 16 * sizeof(int64_t));
            std::memcpy(impl_->ple.head_offsets, impl_->st.get(pfx + "ple_embedding.ngram_heads_offsets").data, 16 * sizeof(int64_t));
            for (int sh = 0; sh < 128; ++sh) {
                std::string sb = pfx + "ple_embedding.ngram_embedding.shards." + std::to_string(sh);
                impl_->ple.shards[sh].w = impl_->st.get(sb + ".weight").data;
                impl_->ple.shards[sh].s = impl_->st.get(sb + ".scales").data;
                impl_->ple.shards[sh].b = impl_->st.get(sb + ".biases").data;
            }
            impl_->ple.key_proj = impl_->load_qlinear(pfx + "key_proj", 8192, 2048);
            impl_->ple.value_proj = impl_->load_qlinear(pfx + "value_proj", 2048, 2048);
            impl_->ple.norm_key = impl_->copy_tensor(pfx + "norm_key.weight");
            impl_->ple.norm_query = impl_->copy_tensor(pfx + "norm_query.weight");
            impl_->ple.norm_conv = impl_->copy_tensor(pfx + "norm_conv.weight");
            impl_->ple.conv1d_w = impl_->copy_tensor(pfx + "conv1d.weight");
        }

        impl_->layers.resize(cfg_.num_layers);
        std::atomic<int> next_layer{0};
        std::atomic<bool> failed{false};
        std::mutex err_mu;
        std::exception_ptr load_err;
        std::vector<std::thread> workers;
        for (int th = 0; th < 10; ++th) {
            workers.emplace_back([&]() {
                @autoreleasepool {
                    try {
                        while (!failed.load(std::memory_order_relaxed)) {
                            int i = next_layer.fetch_add(1);
                            if (i >= cfg_.num_layers) break;
                            std::string pfx = "language_model.model.layers." + std::to_string(i) + ".";
                            auto& lw = impl_->layers[i];
                            lw.is_linear = ((i + 1) % 4 != 0);
                            lw.has_ple = (i == 1);
                            lw.attn_hc.hc_norm = impl_->copy_tensor(pfx + "attn_hyper_connection.hc_norm.weight");
                            lw.attn_hc.down_inj = impl_->load_fused_qlinear({
                                pfx + "attn_hyper_connection.input_mix_weight_down",
                                pfx + "attn_hyper_connection.block_inject_weight"
                            }, 260, 8192);
                            lw.attn_hc.up = impl_->load_repacked_hc_up(pfx + "attn_hyper_connection.input_mix_weight_up");
                            lw.mlp_hc.hc_norm = impl_->copy_tensor(pfx + "mlp_hyper_connection.hc_norm.weight");
                            lw.mlp_hc.down_inj = impl_->load_fused_qlinear({
                                pfx + "mlp_hyper_connection.input_mix_weight_down",
                                pfx + "mlp_hyper_connection.block_inject_weight"
                            }, 260, 8192);
                            lw.mlp_hc.up = impl_->load_repacked_hc_up(pfx + "mlp_hyper_connection.input_mix_weight_up");
                            if (lw.is_linear) {
                                lw.lin_qkvzab = impl_->load_fused_qlinear({
                                    pfx + "linear_attn.in_proj_qkv", pfx + "linear_attn.in_proj_z",
                                    pfx + "linear_attn.in_proj_a", pfx + "linear_attn.in_proj_b"
                                }, 12352, 2048);
                                lw.lin_conv_w = impl_->copy_tensor(pfx + "linear_attn.conv1d.weight");
                                lw.lin_A_log = impl_->copy_tensor(pfx + "linear_attn.A_log");
                                lw.lin_dt_bias = impl_->copy_tensor(pfx + "linear_attn.dt_bias");
                                lw.lin_norm_w = impl_->copy_tensor(pfx + "linear_attn.norm.weight");
                                lw.lin_out_proj = impl_->load_qlinear(pfx + "linear_attn.out_proj", 2048, 4096);
                            } else {
                                lw.attn_qkvi = impl_->load_fused_qlinear({
                                    pfx + "self_attn.q_proj", pfx + "self_attn.k_proj",
                                    pfx + "self_attn.v_proj", pfx + "self_attn.indexer.index_qk_proj"
                                }, 9856, 2048);
                                lw.attn_q_norm = impl_->copy_tensor(pfx + "self_attn.q_norm.weight");
                                lw.attn_k_norm = impl_->copy_tensor(pfx + "self_attn.k_norm.weight");
                                lw.idx_q_norm = impl_->copy_tensor(pfx + "self_attn.indexer.q_layernorm.weight");
                                lw.idx_k_norm = impl_->copy_tensor(pfx + "self_attn.indexer.k_layernorm.weight");
                                lw.attn_o_proj = impl_->load_qlinear(pfx + "self_attn.o_proj", 2048, 4096);
                            }
                            lw.router_w = impl_->copy_tensor(pfx + "mlp.gate.weight");
                            lw.sh_gate_w = impl_->load_qlinear(pfx + "mlp.shared_expert_gate", 1, 2048);
                            lw.sh_gate = impl_->load_qlinear(pfx + "mlp.shared_expert.gate_proj", 512, 2048);
                            lw.sh_up = impl_->load_qlinear(pfx + "mlp.shared_expert.up_proj", 512, 2048);
                            lw.sh_down = impl_->load_qlinear(pfx + "mlp.shared_expert.down_proj", 2048, 512);
                            lw.moe_gu = impl_->load_interleaved_moe_gu(pfx + "mlp.switch_mlp.gate_proj", pfx + "mlp.switch_mlp.up_proj");
                            lw.moe_down = impl_->load_qlinear(pfx + "mlp.switch_mlp.down_proj", 2048, 512);
                        }
                    } catch (...) {
                        failed.store(true, std::memory_order_relaxed);
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (!load_err) load_err = std::current_exception();
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
        if (load_err) std::rethrow_exception(load_err);

        uint32_t max_pages_total = uint32_t((max_seq_len + int(Impl::QSA_PAGE_TOKENS) - 1) / int(Impl::QSA_PAGE_TOKENS) + 1);
        impl_->reset_positions(max_seq_len);
        impl_->page_table = impl_->alloc_buf(size_t(max_pages_total) * sizeof(uint32_t));
        {
            uint32_t* pt = (uint32_t*)impl_->page_table.contents;
            for (uint32_t p = 0; p < max_pages_total; ++p) pt[p] = p;
        }
        uint32_t init_pages = std::min(max_pages_total, 32u);
        impl_->caches.resize(cfg_.num_layers);
        impl_->lin_layers.clear();
        for (int i = 0; i < cfg_.num_layers; ++i) {
            auto& lc = impl_->caches[i];
            lc.is_linear = impl_->layers[i].is_linear;
            if (lc.is_linear) {
                impl_->lin_layers.push_back(i);
                lc.conv_state[0] = impl_->alloc_buf(3 * 8192 * sizeof(float));
                lc.conv_state[1] = impl_->alloc_buf(3 * 8192 * sizeof(float));
                lc.conv_ping = 0;
                lc.ssm_state[0] = impl_->alloc_buf(32 * 128 * 128 * sizeof(float));
                lc.ssm_state[1] = impl_->alloc_buf(32 * 128 * 128 * sizeof(float));
                lc.ssm_ping = 0;
                lc.verify_conv_hist = impl_->alloc_buf(8 * 3 * 8192 * sizeof(float));
                lc.verify_conv_out  = impl_->alloc_buf(8 * 8192 * sizeof(float));
                lc.verify_g         = impl_->alloc_buf(8 * 32 * sizeof(float));
                lc.verify_beta      = impl_->alloc_buf(8 * 32 * sizeof(float));
            } else {
                impl_->init_qsa_layer_pages(lc, init_pages);
            }
        }
        impl_->ple_conv_state = impl_->alloc_buf(9 * 8192 * sizeof(float));
        impl_->ple_conv_hist  = impl_->alloc_buf(8 * 9 * 8192 * sizeof(float));

        size_t Tmax = impl_->max_rows = (size_t)cfg_.max_batch_tokens;
        impl_->tok_ids_buf = impl_->alloc_buf(Tmax * sizeof(int));
        impl_->H_buf = impl_->alloc_buf(Tmax * 8192 * sizeof(float));
        impl_->normed_buf = impl_->alloc_buf(Tmax * 8192 * sizeof(float));
        impl_->hc_down_part_buf = impl_->alloc_buf(Tmax * 8 * 260 * sizeof(float));
        impl_->hc_down_flat_buf = impl_->alloc_buf(16 * 256 * sizeof(uint16_t));
        impl_->sh_gu_part_buf   = impl_->alloc_buf(16 * 4 * 1024 * sizeof(float));
        impl_->inj_gate_buf = impl_->alloc_buf(Tmax * 4 * sizeof(float));
        impl_->mixed_buf = impl_->alloc_buf(Tmax * 2048 * sizeof(float));
        impl_->qkvzab_buf = impl_->alloc_buf(Tmax * 12352 * sizeof(float));
        impl_->conv_out_buf = impl_->alloc_buf(Tmax * 8192 * sizeof(float));
        impl_->g_buf = impl_->alloc_buf(Tmax * 32 * sizeof(float));
        impl_->beta_buf = impl_->alloc_buf(Tmax * 32 * sizeof(float));
        impl_->attn_y_buf = impl_->alloc_buf(Tmax * 4096 * sizeof(float));
        impl_->qsa_Q_buf = impl_->alloc_buf(Tmax * 16 * 256 * sizeof(float));
        impl_->qsa_IQ_buf = impl_->alloc_buf(Tmax * 4 * 128 * sizeof(float));
        impl_->qsa_scores_cap_blocks = std::min(uint32_t(max_seq_len / 4 + 2), 32768u + 2);
        impl_->qsa_scores_buf = impl_->alloc_buf(Tmax * size_t(impl_->qsa_scores_cap_blocks) * sizeof(uint16_t));
        impl_->qsa_sel_buf = impl_->alloc_buf(Tmax * 512 * sizeof(int));
        impl_->qsa_flash_buf = impl_->alloc_buf(16 * 16 * 32 * 258 * sizeof(float));
        impl_->ple_emb_buf = impl_->alloc_buf(Tmax * 2048 * sizeof(float));
        impl_->ple_val_buf = impl_->alloc_buf(Tmax * 2048 * sizeof(float));
        impl_->ple_q_buf = impl_->alloc_buf(Tmax * 8192 * sizeof(float));
        impl_->ple_gated_buf = impl_->alloc_buf(Tmax * 8192 * sizeof(float));
        impl_->router_buf = impl_->alloc_buf(Tmax * 4 * 256 * sizeof(float));
        impl_->topk_idx_buf = impl_->alloc_buf(Tmax * 8 * sizeof(int));
        impl_->topk_w_buf = impl_->alloc_buf(Tmax * 8 * sizeof(float));
        impl_->sh_scale_buf = impl_->alloc_buf(Tmax * sizeof(float));
        impl_->partial_buf = impl_->alloc_buf(Tmax * 8 * 1024 * sizeof(float));
        impl_->moe_mid_buf = impl_->alloc_buf(Tmax * 8 * 512 * sizeof(float));
        impl_->sh_mid_buf = impl_->alloc_buf(Tmax * 512 * sizeof(float));
        impl_->lm_part_val = impl_->alloc_buf(Tmax * 3880 * sizeof(float));
        impl_->lm_part_idx = impl_->alloc_buf(Tmax * 3880 * sizeof(int));
        impl_->out_tok_buf = impl_->alloc_buf(Tmax * sizeof(int));
        impl_->out_val_buf = impl_->alloc_buf(Tmax * sizeof(float));
        impl_->active_exps_buf = impl_->alloc_buf(std::max<size_t>(512u, 256u + Tmax / 2u) * sizeof(uint32_t));
        impl_->num_active_buf  = impl_->alloc_buf(16);
        impl_->exp_offset_buf  = impl_->alloc_buf(256 * sizeof(uint32_t));
        impl_->exp_count_buf   = impl_->alloc_buf(256 * sizeof(uint32_t));
        impl_->sorted_ts_buf   = impl_->alloc_buf(Tmax * 8 * sizeof(uint32_t));
        impl_->dflash_cap_buf  = impl_->alloc_buf(Tmax * 5 * 2048 * sizeof(float));

        reset_cache();
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[qwen4-turbo] Loaded Qwen4-35B-A3B-oQ6e into Metal in %.2fs (max_seq=%d)\n", sec, max_seq_len);
    }
}

void Qwen4Engine::set_images(const std::vector<int>& tokens, const std::vector<VisionImageInput>& images,
                              const std::string& model_dir, const std::string& shader_path) {
    auto& x = *impl_;
    x.wait_pending_rollback();
    if (images.empty()) { x.leave_vision(cfg_.max_seq_len); return; }
    if (tokens.size() > size_t(cfg_.max_seq_len)) throw std::invalid_argument("Image context overflow");
    std::vector<uint64_t> key;
    int total = 0;
    if (!images.empty()) {
        for (const auto& img : images) {
            key.push_back(img.hash);
            key.push_back(uint64_t(img.grid_h)<<32 | img.grid_w);
            total += img.num_llm_tokens();
        }
        for (int i=0; i<int(tokens.size()); ++i) if (tokens[i]==248056) key.push_back(i);
        if (key.size() != images.size()*2 + total) throw std::invalid_argument("Image pad count mismatch");
    }
    if (key == x.image_key) return;
    // Validate and encode all images into temporary buffers BEFORE mutating
    // the active branch or image_key so errors never leave partial state.
    x.vision.ensure_loaded(metal_device(),metal_queue(),model_dir,shader_path);
    if (!x.scatter) x.scatter = x.make_pipe("scatter_vision_embed_tile4");
    id<MTLBuffer> new_vis_features = x.alloc_buf(size_t(total)*2048*sizeof(float));
    id<MTLBuffer> new_vis_indices = x.alloc_buf(size_t(cfg_.max_seq_len)*sizeof(int));
    std::vector<int> new_pos(size_t(cfg_.max_seq_len)*4, 0);
    auto idx = static_cast<int*>(new_vis_indices.contents);
    std::fill_n(idx,cfg_.max_seq_len,-1);
    int i=0, next=0, row=0;
    int first_img = cfg_.max_seq_len;
    auto text_pos = [&]() {
        new_pos[4*i]=new_pos[4*i+1]=new_pos[4*i+2]=next++;
        ++i;
    };
    for (const auto& img : images) {
        while (i<int(tokens.size()) && tokens[i]!=248056) text_pos();
        first_img = std::min(first_img,i);
        const auto& vals = x.vision.encode_image(img);
        int h=int(img.grid_h)/2, w=int(img.grid_w)/2;
        if (vals.size()!=size_t(h*w)*2048) throw std::runtime_error("Bad image features");
        std::memcpy(static_cast<float*>(new_vis_features.contents)+size_t(row)*2048, vals.data(),vals.size()*sizeof(float));
        for (int r=0;r<h;++r) for(int c=0;c<w;++c) {
            if (i>=int(tokens.size()) || tokens[i]!=248056) throw std::invalid_argument("Bad image placement");
            new_pos[i*4]=next; new_pos[i*4+1]=next+r; new_pos[i*4+2]=next+c;
            idx[i++]=row++;
        }
        next+=std::max(h,w);
    }
    int last_img=i;
    while (i<cfg_.max_seq_len) text_pos();

    // Commit atomically after all validation and encoding succeeded.
    if (x.return_slot<0) {
        x.return_slot=x.active;
        x.swap_branch(x.parked[x.active]);
        x.active=3;
    }
    // A changed image invalidates only the transient branch.
    reset_cache();
    x.image_key = std::move(key);
    x.vis_features = new_vis_features;
    x.vis_indices = new_vis_indices;
    x.first_image = first_img;
    x.last_image = last_img;
    std::memcpy(x.positions.contents, new_pos.data(), new_pos.size()*sizeof(int));
}

void Qwen4Engine::reset_cache() {
    impl_->wait_pending_rollback();
    impl_->store.abandon(impl_->lease);
    for (auto& pt : impl_->points) impl_->release_snap(std::move(pt));
    impl_->points.clear();
    impl_->saved_pos=0;
    impl_->ticket.reset();
    impl_->approximate=false;
    impl_->branch_uid = ++impl_->next_branch_uid;
    impl_->dflash_valid_pos = 0;
    impl_->dflash_cap_end_pos = -1;
    for (auto& lc:impl_->caches) if (!lc.cold_k.codes.empty()) {
        lc.cold_k={}; lc.cold_v={}; lc.cap_pages=0;
    }
    impl_->disk_groups.clear();
    impl_->prefix.clear();
    impl_->pending.clear();
    impl_->cur_pos = 0;
    impl_->ple_tok_hist[0] = cfg_.eos_token_id;
    impl_->ple_tok_hist[1] = cfg_.eos_token_id;
    std::memset(impl_->ple_conv_state.contents, 0, 9 * 8192 * sizeof(float));
    for (auto& lc : impl_->caches) {
        if (lc.is_linear) {
            lc.conv_ping = 0;
            lc.ssm_ping = 0;
            std::memset(lc.conv_state[0].contents, 0, 3 * 8192 * sizeof(float));
            std::memset(lc.ssm_state[0].contents, 0, 32 * 128 * 128 * sizeof(float));
        } else {
            lc.built_blocks = 0;
        }
    }
}

void Qwen4Engine::set_prompt_boundary(int position, bool transient, int original) {
    impl_->prompt_boundary=position;
    impl_->request_transient=transient;
    impl_->original_length=original;
}
void Qwen4Engine::discard_staging() {
    auto& x=*impl_;
    // An interrupted prefill is not an idle-save candidate.
    x.prompt_anchor=-1;
    x.store.abandon(x.lease);
}

void Qwen4Engine::persist_cache() {
    auto& x=*impl_;
    x.wait_pending_rollback();
    if (x.points.empty() || x.transient || !x.image_key.empty()) return;
    // Preserve both the committed suffix and the stable input (e.g. if
    // Hermes re-renders reasoning). Works even with SSD caching disabled.
    x.points.back().turn_boundary = true;
    for (auto& point : x.points)
        if (point.pos == x.prompt_anchor) point.turn_boundary = true;
    if (!x.store.enabled) return;
    if (x.store.stride==1) x.save_ssd_checkpoint(x.points.back());
    else {
        // Persist the common prompt boundary even when the model chooses a
        // different completion on a later turn. Decoded text is recomputable.
        for (const auto& s:x.points)
            if (s.pos==x.prompt_anchor) { x.save_ssd_checkpoint(s); return; }
    }
}

void Qwen4Engine::reserve_slot(int slot) { impl_->reserved=slot; }
void Qwen4Engine::pack_idle() {
    auto& x=*impl_;
    x.wait_pending_rollback();
    x.leave_vision(cfg_.max_seq_len);
    x.pack_idle();
    for (int i=0;i<3;++i) if (i!=x.active && !x.parked[i].points.empty()) {
        x.swap_branch(x.parked[i]);
        x.pack_idle();
        x.swap_branch(x.parked[i]);
    }
    report_store();
}

bool Qwen4Engine::maintenance(bool trim, int spacing) {
    auto& x=*impl_;
    x.wait_pending_rollback();
    bool ok=true;
    if (trim || spacing!=0) x.leave_vision(cfg_.max_seq_len);
    if (spacing<0) spacing=x.store.idle_stride;
    if (x.store.enabled && spacing>0) {
        auto save=[&] {
            x.settle_save();
            // Maintenance has exclusive ownership and no suspended clients.
            // Release groups abandoned by a disconnect while waiting to resume.
            if (x.lease && (x.points.empty() || x.points.back().pos<x.prompt_anchor)) {
                x.store.abandon(x.lease);
                x.prompt_anchor=-1;
            }
            if (x.points.empty()) return;
            const int target=x.store.stride==1 ? x.points.back().pos : x.prompt_anchor;
            for (const auto& s:x.points) if (s.pos==target) {
                if (!x.save_ssd_checkpoint(s,spacing)) ok=false;
                x.store.flush();
                if (!x.settle_save()) ok=false;
                break;
            }
        };
        save();
        for (int i=0;i<3;++i) if (i!=x.active && !x.parked[i].points.empty()) {
            x.swap_branch(x.parked[i]);
            save();
            x.swap_branch(x.parked[i]);
        }
    }
    x.store.flush();
    if (trim) {
        for (auto& slot:x.parked) { x.store.abandon(slot.lease); slot=Impl::Branch{}; }
        reset_cache();
        x.snap_pool.clear();
        x.active=0;
        x.active_limit=cfg_.max_seq_len;
        for (auto& lc:x.caches) if (!lc.is_linear) x.init_qsa_layer_pages(lc,4);
        x.qsa_scores_cap_blocks=2048;
        x.qsa_scores_buf=x.alloc_buf(x.max_rows*2048*2);
        x.image_key.clear();
        x.vis_features=nil; x.vis_indices=nil;
        x.reset_positions(cfg_.max_seq_len);
    }
    report_store();
    return ok;
}

bool Qwen4Engine::reclaim_slot(int slot) {
    auto& x = *impl_;
    if (slot < 0 || slot >= 3 || x.active == slot || x.return_slot >= 0) return false;
    auto& branch = x.parked[slot];
    if (branch.kv.empty()) return false;
    x.wait_pending_rollback();
    x.swap_branch(branch);
    bool ok = false;
    try {
        ok = x.prepare_reclaim(slot);
    } catch (...) {
        x.swap_branch(branch);
        throw;
    }
    x.swap_branch(branch);
    if (ok) branch = Impl::Branch{};
    return ok;
}

void Qwen4Engine::report_store() {
    if (std::getenv("Q4_SLOT_METRICS")) impl_->report_memory();
    printf("SLOT %d\n",impl_->active);
    auto& s=impl_->store;
    printf("STORE %d %llu %llu %llu\n",s.enabled,(unsigned long long)s.written.load(),
           (unsigned long long)s.restored.load(),(unsigned long long)s.faults.load());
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
    x.prefix.insert(x.prefix.end(), tokens.begin(), tokens.begin() + count);
    x.next_id = next_token;
    x.hidden_index = count - 1;
    auto data = static_cast<const float*>(x.dflash_cap_buf.contents);
    x.pending.insert(x.pending.end(), data, data + count * Impl::row);
    if (x.pending.size() >= 384 * Impl::row) checkpoint();
}

StepResult Qwen4Engine::prefill_cached(const std::vector<int>& tokens, int& reused, int budget, bool want_logits, const std::atomic<bool>* cancel) {
    auto& x = *impl_;
    x.wait_pending_rollback();
    x.pending.clear();
    x.select_branch(tokens, int(tokens.size()) + budget, cfg_.max_seq_len);
    // Assignment must follow slot selection. Idle/manual saves visit parked slots too.
    x.transient=x.request_transient;
    if (x.transient) x.store.abandon(x.lease);
    x.settle_save();
    if (cancel) printf("SLOT %d\n",x.active);
    // Hermes may restore a response containing reasoning even when this
    // request used thinking=off. The template then changes the last token.
    const int length = int(tokens.size());
    // A resumed frame includes generated tokens. Do not advance the durable
    // checkpoint into the generated suffix simply because this job yielded.
    const int base = x.original_length>0 && x.original_length<=length ? x.original_length : length;
    const bool split = base >= 2048 && tokens[base-2] == 248068 && tokens[base-1] == 248069;
    x.input_end=length;
    x.prompt_anchor = split ? base - 1 : base;
    // Protect the shared tool boundary instead of allocating an extra
    // snapshot. The server uses the same boundary across a repair and resume.
    if (x.prompt_boundary>0 && x.prompt_boundary<length &&
        tokens[x.prompt_boundary-1]==248045) x.prompt_anchor=x.prompt_boundary;
    auto mismatch = std::mismatch(tokens.begin(), tokens.end(), x.prefix.begin(), x.prefix.end());
    int common = int(mismatch.first - tokens.begin());
    // Drop descendants BEFORE any writes to the shared KV buffers.
    while (!x.points.empty() && x.points.back().pos > common) {
        x.release_snap(std::move(x.points.back()));
        x.points.pop_back();
    }
    int mem_pos = x.points.empty() ? 0 : x.points.back().pos;
    if (mem_pos<x.saved_pos || size_t(mem_pos)<x.disk_groups.size()*PageStore::group) {
        x.disk_groups.resize(std::min(x.disk_groups.size(),size_t(mem_pos/PageStore::group)));
        if (mem_pos<x.saved_pos) x.saved_pos=0;
    }
    auto ssd_t0 = std::chrono::steady_clock::now();
    // An SSD restore replaces the whole branch, including recurrent states.
    // A read-only fork with a live parent must keep that exact KV history.
    const bool protect_parent = x.transient && std::any_of(
        x.points.begin(), x.points.end(), [](const auto& s) { return s.turn_boundary; });
    const bool ssd_loaded = !protect_parent && x.load_ssd_checkpoint(tokens, mem_pos);
    double ssd_restore_ms = 0.0;
    if (ssd_loaded) {
        ssd_restore_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - ssd_t0).count();
    } else {
        if (x.points.empty()) reset_cache();
        else {
            x.activate();
            auto& s = x.points.back();
            if (x.cur_pos != s.pos) x.transfer(s, false);
            x.cur_pos = s.pos;
            x.prefix.resize(s.pos);
            x.next_id = s.next;
        }
    }
    reused = x.cur_pos;
    x.dflash_valid_pos = std::min(x.dflash_valid_pos, reused);
    StepResult result{};
    result.next_token = x.next_id;
    result.ssd_restore_ms = ssd_restore_ms;
    // Reserve the known prompt once, without charging unused output budget.
    // Background forks stay incremental so a yield need not pin a large bank.
    if (!x.transient && length >= int(kv::threshold) && reused < length &&
        !(cancel && cancel->load(std::memory_order_relaxed)))
        x.ensure_kv_pages(length);
    // A summary must reach a preemption boundary even during long prefill.
    // Preserve the usual larger batch on the main conversation.
    const int step_chunk = cancel && x.transient ? std::min(2048, cfg_.max_batch_tokens)
                                                : (cancel ? 1 : 8) * cfg_.max_batch_tokens;
    while (x.cur_pos < length) {
        // Periodic rewind points even during a single long prefill.
        int end = std::min(length, x.cur_pos + step_chunk);
        if (x.cur_pos < x.prompt_anchor && end > x.prompt_anchor) end = x.prompt_anchor;
        std::vector<int> chunk(tokens.begin() + x.cur_pos, tokens.begin() + end);
        auto r = forward_greedy(chunk, nullptr, true, want_logits && end == length);
        result.next_token = x.next_id = r.next_token;
        result.gpu_ms += r.gpu_ms;
        result.wall_ms += r.wall_ms;
        x.prefix.insert(x.prefix.end(), chunk.begin(), chunk.end());

        int next_end = std::min(length, end + step_chunk);
        if (end < x.prompt_anchor && next_end > x.prompt_anchor) next_end = x.prompt_anchor;
        const bool need_tail_for_next = (end < length) && ((next_end - end) < 2047);
        const bool is_boundary = (end == x.prompt_anchor) || (end == length) || (end % 16384 == 0);
        auto do_cp = [&]() {
            const float* data = static_cast<const float*>(x.dflash_cap_buf.contents);
            const size_t cap_rows = size_t(x.last_dflash_cap_len);
            const size_t keep = std::min<size_t>(2047u, cap_rows);
            x.checkpoint_from(data + (cap_rows - keep) * Impl::row, keep * Impl::row);
        };
        const bool cancelled_now = cancel && cancel->load(std::memory_order_relaxed);
        bool did_cp = false;
        if (is_boundary || need_tail_for_next || cancelled_now) {
            do_cp();
            did_cp = true;
        }
        // A disconnect can arrive while the GPU is computing a whole
        // chunk. Preserve the RAM checkpoint for a yield, skip new I/O.
        if (cancelled_now) return result;
        if (x.can_write_ssd(length) && x.store.stride>1 && end%PageStore::group==0 && end<length) {
            if (did_cp) x.save_ssd_checkpoint(x.points.back(),0,true);
            else {
                Impl::Snapshot stage_s{};
                stage_s.pos = end;
                x.save_ssd_checkpoint(stage_s,0,true);
            }
        }
        if (cancel && cancel->load(std::memory_order_relaxed)) {
            if (!did_cp) do_cp();
            return result;
        }
    }
    if (want_logits && reused == length) {
        auto& snap = x.points.back();
        std::memcpy(x.mixed_buf.contents, snap.hidden, sizeof(snap.hidden));
        auto cb = [x.queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        x.encode_lm_head_logits(enc, 0, 1);
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) throw std::runtime_error("Metal cached LM head failed");
    }
    return result;
}

void Qwen4Engine::validate_tokens(const std::vector<int>& tokens) const {
    if (tokens.empty() || tokens.size() > size_t(impl_->active_limit - current_pos()))
        throw std::invalid_argument("Empty input or sequence exceeds --max-seq");
    for (int tok : tokens)
        if (tok < 0 || tok >= cfg_.vocab_size) throw std::invalid_argument("Token outside vocabulary");
}

StepResult Qwen4Engine::forward_greedy(const std::vector<int>& tokens, VerifyCallback verify_cb,
                                       bool capture_dflash, bool want_logits) {
    @autoreleasepool {
        impl_->wait_pending_rollback();
        auto wall0 = std::chrono::steady_clock::now();
        double total_gpu_ms = 0.0;
        validate_tokens(tokens);
        int total_T = (int)tokens.size();
        int processed = 0;
        StepResult res{};
        impl_->save_rollback_active = false;
        impl_->last_dflash_cap_len = 0;

        // Tiny prompts have only a few rows per expert. Use the existing
        // M8 kernels in up to seven small passes rather than padding to M32.
        const bool small = !verify_cb && total_T > 16 && total_T <= 112;
        const int max_chunk = small ? 16 : cfg_.max_batch_tokens;
        while (processed < total_T) {
            int remaining = total_T - processed;
            int chunk = std::min(remaining, max_chunk);
            // DFlash reads up to 2047 real context tokens from the final chunk.
            // Balance the last two chunks to avoid a short, incomplete KV window.
            if (!small && capture_dflash && remaining > max_chunk && remaining - max_chunk < 2048)
                chunk = remaining - 2048;
            bool is_last_chunk = (chunk == remaining);
            std::vector<int> sub(tokens.begin() + processed, tokens.begin() + processed + chunk);
            impl_->capture_dflash_active = capture_dflash && (small || is_last_chunk);
            impl_->capture_offset = small ? size_t(processed) * 5 * 2048 * sizeof(float) : 0;
            if (impl_->capture_dflash_active) impl_->last_dflash_cap_len += chunk;

            uint32_t T = (uint32_t)chunk;
            uint32_t past_len = (uint32_t)impl_->cur_pos;
            impl_->ensure_kv_pages(impl_->cur_pos + int(T));
            uint32_t max_seq = (uint32_t)impl_->active_limit;
            float eps = cfg_.rms_norm_eps;

            std::memcpy(impl_->tok_ids_buf.contents, sub.data(), T * sizeof(int));
            if (verify_cb) impl_->compute_ple_embeddings(sub);

            if (!verify_cb) {
                static int cb_mode = []() {
                    const char* e = std::getenv("Q4_CB_MODE");
                    return e ? std::atoi(e) : 2;
                }();
                bool is_conc = (cb_mode == 1 || cb_mode == 2);
                bool is_2cb  = (cb_mode == 2 || cb_mode == 3);
                impl_->use_bar = is_conc;
                MTLDispatchType dt = is_conc ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;

                if (!is_2cb) {
                    impl_->compute_ple_embeddings(sub);
                    id<MTLCommandBuffer> cb = [impl_->queue commandBufferWithUnretainedReferences];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:dt];
                    [enc setComputePipelineState:impl_->p_embed];
                    [enc setBuffer:impl_->embed_tokens.w offset:0 atIndex:0];
                    [enc setBuffer:impl_->embed_tokens.s offset:0 atIndex:1];
                    [enc setBuffer:impl_->embed_tokens.b offset:0 atIndex:2];
                    [enc setBuffer:impl_->tok_ids_buf offset:0 atIndex:3];
                    [enc setBuffer:impl_->H_buf offset:0 atIndex:4];
                    [enc setBytes:&T length:4 atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(2048, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    impl_->bar(enc);
                    impl_->inject_images(enc, T, past_len);

                    for (int i = 0; i < cfg_.num_layers; ++i) impl_->encode_layer(enc, i, T, past_len, max_seq, eps);
                    if (is_last_chunk) {
                        impl_->encode_hc_rms_g2048(enc, impl_->H_buf, impl_->final_hc.hc_norm, impl_->normed_buf, T, eps);
                        impl_->bar(enc);
                        impl_->encode_hc_down_split4(enc, impl_->final_hc.down_inj, impl_->normed_buf, T);
                        impl_->bar(enc);
                        impl_->encode_hc_up_mix(enc, impl_->final_hc.up, T, 0);
                        impl_->bar(enc);
                        impl_->encode_lm_head_argmax(enc, T - 1u, 1u);
                        if (want_logits) {
                            impl_->bar(enc);
                            impl_->encode_lm_head_logits(enc, T - 1u, 1u);
                        }
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.error) throw std::runtime_error("Metal inference failed");
                    total_gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                } else {
                    id<MTLCommandBuffer> cb0 = [impl_->queue commandBufferWithUnretainedReferences];
                    id<MTLComputeCommandEncoder> enc0 = [cb0 computeCommandEncoderWithDispatchType:dt];
                    [enc0 setComputePipelineState:impl_->p_embed];
                    [enc0 setBuffer:impl_->embed_tokens.w offset:0 atIndex:0];
                    [enc0 setBuffer:impl_->embed_tokens.s offset:0 atIndex:1];
                    [enc0 setBuffer:impl_->embed_tokens.b offset:0 atIndex:2];
                    [enc0 setBuffer:impl_->tok_ids_buf offset:0 atIndex:3];
                    [enc0 setBuffer:impl_->H_buf offset:0 atIndex:4];
                    [enc0 setBytes:&T length:4 atIndex:5];
                    [enc0 dispatchThreads:MTLSizeMake(2048, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    impl_->bar(enc0);
                    impl_->inject_images(enc0, T, past_len);

                    impl_->encode_layer(enc0, 0, T, past_len, max_seq, eps);
                    [enc0 endEncoding];
                    uint64_t ev_next = ++impl_->ev_val;
                    [cb0 encodeSignalEvent:impl_->pipe_ev value:ev_next];
                    [cb0 commit];
                    impl_->compute_ple_embeddings(sub);

                    id<MTLCommandBuffer> cb1 = [impl_->queue commandBufferWithUnretainedReferences];
                    [cb1 encodeWaitForEvent:impl_->pipe_ev value:ev_next];
                    id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoderWithDispatchType:dt];
                    for (int i = 1; i < cfg_.num_layers; ++i) impl_->encode_layer(enc1, i, T, past_len, max_seq, eps);

                    if (is_last_chunk) {
                        impl_->encode_hc_rms_g2048(enc1, impl_->H_buf, impl_->final_hc.hc_norm, impl_->normed_buf, T, eps);
                        impl_->bar(enc1);
                        impl_->encode_hc_down_split4(enc1, impl_->final_hc.down_inj, impl_->normed_buf, T);
                        impl_->bar(enc1);
                        impl_->encode_hc_up_mix(enc1, impl_->final_hc.up, T, 0);
                        impl_->bar(enc1);
                        impl_->encode_lm_head_argmax(enc1, T - 1u, 1u);
                        if (want_logits) {
                            impl_->bar(enc1);
                            impl_->encode_lm_head_logits(enc1, T - 1u, 1u);
                        }
                    }
                    [enc1 endEncoding];
                    [cb1 commit];
                    [cb1 waitUntilCompleted];
                    if (cb1.error || cb0.error) throw std::runtime_error("Metal inference failed");
                    total_gpu_ms += (cb1.GPUEndTime - cb0.GPUStartTime) * 1e3;
                }
            } else {
                impl_->use_bar = true;
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                auto flush_and_cb = [&](const std::string& tag, id<MTLBuffer> buf, size_t count) {
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    total_gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                    verify_cb(tag, (const float*)buf.contents, count);
                    cb = [impl_->queue commandBuffer]; enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                };
                [enc setComputePipelineState:impl_->p_embed];
                [enc setBuffer:impl_->embed_tokens.w offset:0 atIndex:0];
                [enc setBuffer:impl_->embed_tokens.s offset:0 atIndex:1];
                [enc setBuffer:impl_->embed_tokens.b offset:0 atIndex:2];
                [enc setBuffer:impl_->tok_ids_buf offset:0 atIndex:3];
                [enc setBuffer:impl_->H_buf offset:0 atIndex:4];
                [enc setBytes:&T length:4 atIndex:5];
                [enc dispatchThreads:MTLSizeMake(2048, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                flush_and_cb("embed_H", impl_->H_buf, T * 8192);

                for (int i = 0; i < cfg_.num_layers; ++i) {
                    const auto& lw = impl_->layers[i];
                    auto& lc = impl_->caches[i];
                    if (lw.has_ple) {
                        impl_->encode_ple(enc, T, eps);
                        flush_and_cb("layer1_after_ple", impl_->H_buf, T * 8192);
                    }
                    impl_->encode_hc_rms_g2048(enc, impl_->H_buf, lw.attn_hc.hc_norm, impl_->normed_buf, T, eps);
                    impl_->bar(enc);
                    impl_->encode_hc_down_split4(enc, lw.attn_hc.down_inj, impl_->normed_buf, T);
                    impl_->bar(enc);
                    impl_->encode_hc_up_mix(enc, lw.attn_hc.up, T, 1, 1);
                    impl_->bar(enc);
                    if (lw.is_linear) impl_->encode_deltanet(enc, lw, lc, T, eps);
                    else impl_->encode_qsa(enc, lw, lc, T, past_len, max_seq, eps);
                    impl_->encode_hc_rms_g2048(enc, impl_->H_buf, lw.mlp_hc.hc_norm, impl_->normed_buf, T, eps);
                    impl_->bar(enc);
                    impl_->encode_hc_down_split4(enc, lw.mlp_hc.down_inj, impl_->normed_buf, T);
                    impl_->bar(enc);
                    impl_->encode_hc_up_mix(enc, lw.mlp_hc.up, T, 1, 1);
                    impl_->bar(enc);
                    impl_->encode_moe(enc, lw, T);
                    if (i == 0 || i == 1 || i == 2 || i == 3 || i == 19 || i == 23 || i == 27 || i == 31 || i == 35 || i == 39) {
                        flush_and_cb("layer" + std::to_string(i), impl_->H_buf, T * 8192);
                    }
                }
                if (is_last_chunk) {
                    impl_->encode_hc_rms_g2048(enc, impl_->H_buf, impl_->final_hc.hc_norm, impl_->normed_buf, T, eps);
                    impl_->bar(enc);
                    impl_->encode_hc_down_split4(enc, impl_->final_hc.down_inj, impl_->normed_buf, T);
                    impl_->bar(enc);
                    impl_->encode_hc_up_mix(enc, impl_->final_hc.up, T, 0);
                    flush_and_cb("final_h", impl_->mixed_buf, T * 2048);
                    impl_->encode_lm_head_argmax(enc, T - 1u, 1u);
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                total_gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
            }
            impl_->hidden_index = T - 1;
            impl_->cur_pos += chunk;
            processed += chunk;
        }
        impl_->capture_dflash_active = false;
        impl_->dflash_cap_end_pos = (capture_dflash && impl_->last_dflash_cap_len > 0) ? impl_->cur_pos : -1;
        res.next_token = ((const int*)impl_->out_tok_buf.contents)[0];
        res.max_logit = ((const float*)impl_->out_val_buf.contents)[0];
        res.gpu_ms = total_gpu_ms;
        res.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall0).count();
        return res;
    }
}

ProfileBreakdown Qwen4Engine::profile_decode_step(int token) {
    return profile_batch({token}, true);
}

ProfileBreakdown Qwen4Engine::profile_batch(const std::vector<int>& tokens, bool run_all_lm_head) {
    @autoreleasepool {
        impl_->wait_pending_rollback();
        validate_tokens(tokens);
        if (tokens.size() > size_t(run_all_lm_head ? 8 : cfg_.max_batch_tokens))
            throw std::invalid_argument("Invalid profile batch size");
        ProfileBreakdown pb{};
        uint32_t T = (uint32_t)tokens.size();
        uint32_t past_len = (uint32_t)impl_->cur_pos;
        impl_->ensure_kv_pages(impl_->cur_pos + int(T));
        float eps = cfg_.rms_norm_eps;
        std::memcpy(impl_->tok_ids_buf.contents, tokens.data(), T * sizeof(int));
        impl_->compute_ple_embeddings(tokens);

        auto timed = [&](auto&& fn) -> double {
            id<MTLCommandBuffer> cb = [impl_->queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            fn(enc);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            return (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        };

        impl_->use_bar = true;
        pb.embed_ms += timed([&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:impl_->p_embed];
            [enc setBuffer:impl_->embed_tokens.w offset:0 atIndex:0]; [enc setBuffer:impl_->embed_tokens.s offset:0 atIndex:1];
            [enc setBuffer:impl_->embed_tokens.b offset:0 atIndex:2]; [enc setBuffer:impl_->tok_ids_buf offset:0 atIndex:3];
            [enc setBuffer:impl_->H_buf offset:0 atIndex:4]; [enc setBytes:&T length:4 atIndex:5];
            [enc dispatchThreads:MTLSizeMake(2048, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });

        for (int i = 0; i < cfg_.num_layers; ++i) {
            const auto& lw = impl_->layers[i]; auto& lc = impl_->caches[i];
            if (lw.has_ple) pb.ple_ms += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_ple(enc, T, eps); });
            pb.hc_norm_ms += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_hc_rms_g2048(enc, impl_->H_buf, lw.attn_hc.hc_norm, impl_->normed_buf, T, eps); });
            pb.hc_down_inj_ms += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_hc_down_split4(enc, lw.attn_hc.down_inj, impl_->normed_buf, T); });
            pb.hc_up_mix_ms += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_hc_up_mix(enc, lw.attn_hc.up, T, 1, 1); });

            if (lw.is_linear) {
                pb.linear_proj_ms += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_q8_g64(enc, lw.lin_qkvzab, impl_->mixed_buf, impl_->qkvzab_buf, T, T >= 17u); });
                id<MTLBuffer> y_buf = nil;
                pb.linear_conv_recur_ms += timed([&](id<MTLComputeCommandEncoder> enc) {
                    y_buf = impl_->encode_deltanet_core(enc, lw, lc, T, eps);
                });
                pb.linear_out_ms += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_out_hc_256(enc, lw.lin_out_proj, y_buf, T); });
            } else {
                pb.full_proj_ms += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_q8_g64(enc, lw.attn_qkvi, impl_->mixed_buf, impl_->qkvzab_buf, T, T >= 17u); });
                pb.full_attn_ms += timed([&](id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:impl_->p_qsa_prep];
                    [enc setBuffer:impl_->qkvzab_buf offset:0 atIndex:0]; [enc setBuffer:lw.attn_q_norm offset:0 atIndex:1];
                    [enc setBuffer:lw.attn_k_norm offset:0 atIndex:2]; [enc setBuffer:lw.idx_q_norm offset:0 atIndex:3];
                    [enc setBuffer:impl_->qsa_Q_buf offset:0 atIndex:4]; [enc setBuffer:lc.k_cache offset:0 atIndex:5];
                    [enc setBuffer:lc.v_cache offset:0 atIndex:6]; [enc setBuffer:impl_->qsa_IQ_buf offset:0 atIndex:7];
                    [enc setBuffer:lc.ik_cache offset:0 atIndex:8]; [enc setBytes:&past_len length:4 atIndex:9];
                    [enc setBuffer:impl_->page_table offset:0 atIndex:10]; [enc setBuffer:impl_->positions offset:0 atIndex:12]; [enc setBytes:&eps length:4 atIndex:11];
                    [enc setBytes:&T length:4 atIndex:13];
                    [enc dispatchThreadgroups:MTLSizeMake(23, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    impl_->bar(enc);
                    uint32_t total_blocks = (past_len + T) / 4u;
                    if (total_blocks > lc.built_blocks) {
                        uint32_t num_new = total_blocks - lc.built_blocks, first_blk = lc.built_blocks;
                        [enc setComputePipelineState:impl_->p_qsa_blocks];
                        [enc setBuffer:lc.ik_cache offset:0 atIndex:0]; [enc setBuffer:lw.idx_k_norm offset:0 atIndex:1];
                        [enc setBuffer:lc.iblk_cache offset:0 atIndex:2]; [enc setBytes:&first_blk length:4 atIndex:3];
                        [enc setBytes:&eps length:4 atIndex:4]; [enc setBuffer:impl_->page_table offset:0 atIndex:5]; [enc setBuffer:impl_->positions offset:0 atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(num_new, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        lc.built_blocks = total_blocks;
                        impl_->bar(enc);
                    }
                    if (total_blocks > 512u) {
                        if (T >= 2u) {
                            [enc setComputePipelineState:impl_->p_qsa_score_mma];
                            [enc setBuffer:impl_->qsa_IQ_buf offset:0 atIndex:0]; [enc setBuffer:lc.iblk_cache offset:0 atIndex:1];
                            [enc setBuffer:impl_->qsa_scores_buf offset:0 atIndex:2]; [enc setBytes:&past_len length:4 atIndex:3];
                            [enc setBytes:&total_blocks length:4 atIndex:4]; [enc setBytes:&T length:4 atIndex:5];
                            [enc setBuffer:impl_->page_table offset:0 atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake((total_blocks + 63u) / 64u, (T + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            [enc setComputePipelineState:impl_->p_qsa_score];
                            [enc setBuffer:impl_->qsa_IQ_buf offset:0 atIndex:0]; [enc setBuffer:lc.iblk_cache offset:0 atIndex:1];
                            [enc setBuffer:impl_->qsa_scores_buf offset:0 atIndex:2]; [enc setBytes:&past_len length:4 atIndex:3];
                            [enc setBytes:&total_blocks length:4 atIndex:4]; [enc setBuffer:impl_->page_table offset:0 atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake((total_blocks + 3u) / 4u, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        impl_->bar(enc);
                        [enc setComputePipelineState:impl_->p_qsa_topk];
                        [enc setBuffer:impl_->qsa_scores_buf offset:0 atIndex:0]; [enc setBuffer:impl_->qsa_sel_buf offset:0 atIndex:1];
                        [enc setBytes:&past_len length:4 atIndex:2]; [enc setBytes:&total_blocks length:4 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                        impl_->bar(enc);
                    }
                    if (T >= 17u) {
                        [enc setComputePipelineState:impl_->p_qsa_mma];
                        [enc setBuffer:impl_->qsa_Q_buf offset:0 atIndex:0]; [enc setBuffer:lc.k_cache offset:0 atIndex:1];
                        [enc setBuffer:lc.v_cache offset:0 atIndex:2]; [enc setBuffer:impl_->qkvzab_buf offset:0 atIndex:3];
                        [enc setBuffer:impl_->qsa_sel_buf offset:0 atIndex:4]; [enc setBuffer:impl_->attn_y_buf offset:0 atIndex:5];
                        [enc setBytes:&past_len length:4 atIndex:6]; [enc setBuffer:impl_->page_table offset:0 atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(2, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        uint32_t splits = ((past_len + T) < 64u) ? 1u : ((T == 1u) ? 32u : 8u);
                        [enc setComputePipelineState:impl_->p_qsa_flash];
                        [enc setBuffer:impl_->qsa_Q_buf offset:0 atIndex:0]; [enc setBuffer:lc.k_cache offset:0 atIndex:1];
                        [enc setBuffer:lc.v_cache offset:0 atIndex:2]; [enc setBuffer:impl_->qkvzab_buf offset:0 atIndex:3];
                        [enc setBuffer:impl_->qsa_sel_buf offset:0 atIndex:4]; [enc setBuffer:impl_->attn_y_buf offset:0 atIndex:5];
                        [enc setBuffer:impl_->qsa_flash_buf offset:0 atIndex:6]; [enc setBytes:&past_len length:4 atIndex:7];
                        [enc setBuffer:impl_->page_table offset:0 atIndex:8]; [enc setBytes:&splits length:4 atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(2, T, splits) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        if (splits > 1u) {
                            impl_->bar(enc);
                            [enc setComputePipelineState:impl_->p_qsa_merge];
                            [enc setBuffer:impl_->qsa_flash_buf offset:0 atIndex:0]; [enc setBuffer:impl_->qkvzab_buf offset:0 atIndex:1];
                            [enc setBuffer:impl_->attn_y_buf offset:0 atIndex:2]; [enc setBytes:&splits length:4 atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(16, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                    }
                });
                pb.full_out_ms += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_out_hc_256(enc, lw.attn_o_proj, impl_->attn_y_buf, T); });
            }

            pb.hc_norm_ms += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_hc_rms_g2048(enc, impl_->H_buf, lw.mlp_hc.hc_norm, impl_->normed_buf, T, eps); });
            pb.hc_down_inj_ms += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_hc_down_split4(enc, lw.mlp_hc.down_inj, impl_->normed_buf, T); });
            pb.hc_up_mix_ms += timed([&](id<MTLComputeCommandEncoder> enc) { impl_->encode_hc_up_mix(enc, lw.mlp_hc.up, T, 1, 1); });

            if (T == 1u) {
                pb.moe_router_ms += timed([&](id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:impl_->p_moe_router_s4];
                    [enc setBuffer:lw.router_w offset:0 atIndex:0];
                    [enc setBuffer:lw.sh_gate_w.w offset:0 atIndex:1]; [enc setBuffer:lw.sh_gate_w.s offset:0 atIndex:2]; [enc setBuffer:lw.sh_gate_w.b offset:0 atIndex:3];
                    [enc setBuffer:impl_->mixed_buf offset:0 atIndex:4]; [enc setBuffer:impl_->router_buf offset:0 atIndex:5]; [enc setBuffer:impl_->sh_scale_buf offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(65, 4, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc setComputePipelineState:impl_->p_sh_gate_up_2r];
                    [enc setBuffer:lw.sh_gate.w offset:0 atIndex:0]; [enc setBuffer:lw.sh_gate.s offset:0 atIndex:1]; [enc setBuffer:lw.sh_gate.b offset:0 atIndex:2];
                    [enc setBuffer:lw.sh_up.w offset:0 atIndex:3]; [enc setBuffer:lw.sh_up.s offset:0 atIndex:4]; [enc setBuffer:lw.sh_up.b offset:0 atIndex:5];
                    [enc setBuffer:impl_->mixed_buf offset:0 atIndex:6]; [enc setBuffer:impl_->sh_mid_buf offset:0 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    impl_->bar(enc);
                    [enc setComputePipelineState:impl_->p_moe_topk];
                    [enc setBuffer:impl_->router_buf offset:0 atIndex:0]; [enc setBuffer:impl_->topk_idx_buf offset:0 atIndex:1]; [enc setBuffer:impl_->topk_w_buf offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                });
                pb.moe_gate_up_ms += timed([&](id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:impl_->p_moe_gu_inter];
                    [enc setBuffer:lw.moe_gu.w offset:0 atIndex:0]; [enc setBuffer:lw.moe_gu.s offset:0 atIndex:1]; [enc setBuffer:lw.moe_gu.b offset:0 atIndex:2];
                    [enc setBuffer:impl_->mixed_buf offset:0 atIndex:3]; [enc setBuffer:impl_->topk_idx_buf offset:0 atIndex:4]; [enc setBuffer:impl_->moe_mid_buf offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(64, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:impl_->p_sh_down_inj];
                    [enc setBuffer:lw.sh_down.w offset:0 atIndex:0]; [enc setBuffer:lw.sh_down.s offset:0 atIndex:1]; [enc setBuffer:lw.sh_down.b offset:0 atIndex:2];
                    [enc setBuffer:impl_->sh_mid_buf offset:0 atIndex:3]; [enc setBuffer:impl_->sh_scale_buf offset:0 atIndex:4];
                    [enc setBuffer:impl_->inj_gate_buf offset:0 atIndex:5]; [enc setBuffer:impl_->H_buf offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                });
                pb.moe_down_sh_ms += timed([&](id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:impl_->p_moe_down_epar8];
                    [enc setBuffer:lw.moe_down.w offset:0 atIndex:0]; [enc setBuffer:lw.moe_down.s offset:0 atIndex:1]; [enc setBuffer:lw.moe_down.b offset:0 atIndex:2];
                    [enc setBuffer:impl_->moe_mid_buf offset:0 atIndex:3]; [enc setBuffer:impl_->topk_idx_buf offset:0 atIndex:4]; [enc setBuffer:impl_->topk_w_buf offset:0 atIndex:5];
                    [enc setBuffer:impl_->inj_gate_buf offset:0 atIndex:6]; [enc setBuffer:impl_->partial_buf offset:0 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(256, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            impl_->reduce_rows(enc,T,8);
                });
            } else if (T <= 16u) {
                uint32_t m_tiles = (T + 7u) / 8u, tile_m = 8u;
                uint32_t max_tiles = std::min(T * 8u, 256u) + (T * 8u) / 8u;
                pb.moe_router_ms += timed([&](id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:impl_->p_moe_router_m8_s4];
                    [enc setBuffer:lw.router_w offset:0 atIndex:0];
                    [enc setBuffer:lw.sh_gate_w.w offset:0 atIndex:1]; [enc setBuffer:lw.sh_gate_w.s offset:0 atIndex:2]; [enc setBuffer:lw.sh_gate_w.b offset:0 atIndex:3];
                    [enc setBuffer:impl_->mixed_buf offset:0 atIndex:4]; [enc setBuffer:impl_->router_buf offset:0 atIndex:5]; [enc setBuffer:impl_->sh_scale_buf offset:0 atIndex:6];
                    [enc setBytes:&T length:4 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(17, 4, m_tiles) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc setComputePipelineState:impl_->p_sh_gu_m8_s4];
                    [enc setBuffer:lw.sh_gate.w offset:0 atIndex:0]; [enc setBuffer:lw.sh_gate.s offset:0 atIndex:1]; [enc setBuffer:lw.sh_gate.b offset:0 atIndex:2];
                    [enc setBuffer:lw.sh_up.w offset:0 atIndex:3]; [enc setBuffer:lw.sh_up.s offset:0 atIndex:4]; [enc setBuffer:lw.sh_up.b offset:0 atIndex:5];
                    [enc setBuffer:impl_->mixed_buf offset:0 atIndex:6]; [enc setBuffer:impl_->sh_gu_part_buf offset:0 atIndex:7]; [enc setBytes:&T length:4 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(64, 4, m_tiles) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    impl_->bar(enc);
                    [enc setComputePipelineState:impl_->p_moe_tkg_sh_m8];
                    [enc setBuffer:impl_->router_buf offset:0 atIndex:0]; [enc setBuffer:impl_->topk_idx_buf offset:0 atIndex:1]; [enc setBuffer:impl_->topk_w_buf offset:0 atIndex:2];
                    [enc setBuffer:impl_->active_exps_buf offset:0 atIndex:3]; [enc setBuffer:impl_->num_active_buf offset:0 atIndex:4];
                    [enc setBuffer:impl_->exp_offset_buf offset:0 atIndex:5]; [enc setBuffer:impl_->exp_count_buf offset:0 atIndex:6];
                    [enc setBuffer:impl_->sorted_ts_buf offset:0 atIndex:7]; [enc setBuffer:impl_->sh_gu_part_buf offset:0 atIndex:8];
                    [enc setBuffer:impl_->sh_mid_buf offset:0 atIndex:9]; [enc setBytes:&T length:4 atIndex:10]; [enc setBytes:&tile_m length:4 atIndex:11];
                    [enc dispatchThreadgroups:MTLSizeMake(1u + T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
                pb.moe_gate_up_ms += timed([&](id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:impl_->p_moe_gu_grp];
                    [enc setBuffer:lw.moe_gu.w offset:0 atIndex:0]; [enc setBuffer:lw.moe_gu.s offset:0 atIndex:1]; [enc setBuffer:lw.moe_gu.b offset:0 atIndex:2];
                    [enc setBuffer:impl_->mixed_buf offset:0 atIndex:3]; [enc setBuffer:impl_->active_exps_buf offset:0 atIndex:4];
                    [enc setBuffer:impl_->num_active_buf offset:0 atIndex:5]; [enc setBuffer:impl_->exp_offset_buf offset:0 atIndex:6];
                    [enc setBuffer:impl_->exp_count_buf offset:0 atIndex:7]; [enc setBuffer:impl_->sorted_ts_buf offset:0 atIndex:8];
                    [enc setBuffer:impl_->moe_mid_buf offset:0 atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(64, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc setComputePipelineState:impl_->p_sh_down_m8];
                    [enc setBuffer:lw.sh_down.w offset:0 atIndex:0]; [enc setBuffer:lw.sh_down.s offset:0 atIndex:1]; [enc setBuffer:lw.sh_down.b offset:0 atIndex:2];
                    [enc setBuffer:impl_->sh_mid_buf offset:0 atIndex:3]; [enc setBuffer:impl_->sh_scale_buf offset:0 atIndex:4];
                    [enc setBuffer:impl_->inj_gate_buf offset:0 atIndex:5]; [enc setBuffer:impl_->H_buf offset:0 atIndex:6];
                    [enc setBytes:&T length:4 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(128, m_tiles, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                });
                pb.moe_down_sh_ms += timed([&](id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:impl_->p_moe_down_grp];
                    [enc setBuffer:lw.moe_down.w offset:0 atIndex:0]; [enc setBuffer:lw.moe_down.s offset:0 atIndex:1]; [enc setBuffer:lw.moe_down.b offset:0 atIndex:2];
                    [enc setBuffer:impl_->moe_mid_buf offset:0 atIndex:3]; [enc setBuffer:impl_->topk_w_buf offset:0 atIndex:4];
                    [enc setBuffer:impl_->active_exps_buf offset:0 atIndex:5]; [enc setBuffer:impl_->num_active_buf offset:0 atIndex:6];
                    [enc setBuffer:impl_->exp_offset_buf offset:0 atIndex:7]; [enc setBuffer:impl_->exp_count_buf offset:0 atIndex:8];
                    [enc setBuffer:impl_->sorted_ts_buf offset:0 atIndex:9]; [enc setBuffer:impl_->inj_gate_buf offset:0 atIndex:10];
                    [enc setBuffer:impl_->partial_buf offset:0 atIndex:11];
                    [enc dispatchThreadgroups:MTLSizeMake(128, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            impl_->reduce_rows(enc,T,8);
                });
            } else {
                uint32_t m64 = (T + 63u) / 64u;
                bool use_m16 = (T <= 512u);
                uint32_t tile_m = use_m16 ? 16u : 32u;
                uint32_t max_tiles = std::min(T * 8u, 256u) + (T * 8u) / tile_m;
                pb.moe_router_ms += timed([&](id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:impl_->p_moe_router_m64];
                    [enc setBuffer:lw.router_w offset:0 atIndex:0];
                    [enc setBuffer:lw.sh_gate_w.w offset:0 atIndex:1]; [enc setBuffer:lw.sh_gate_w.s offset:0 atIndex:2]; [enc setBuffer:lw.sh_gate_w.b offset:0 atIndex:3];
                    [enc setBuffer:impl_->mixed_buf offset:0 atIndex:4]; [enc setBuffer:impl_->router_buf offset:0 atIndex:5]; [enc setBuffer:impl_->sh_scale_buf offset:0 atIndex:6];
                    [enc setBytes:&T length:4 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(5, m64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:impl_->p_sh_gu_m64];
                    [enc setBuffer:lw.sh_gate.w offset:0 atIndex:0]; [enc setBuffer:lw.sh_gate.s offset:0 atIndex:1]; [enc setBuffer:lw.sh_gate.b offset:0 atIndex:2];
                    [enc setBuffer:lw.sh_up.w offset:0 atIndex:3]; [enc setBuffer:lw.sh_up.s offset:0 atIndex:4]; [enc setBuffer:lw.sh_up.b offset:0 atIndex:5];
                    [enc setBuffer:impl_->mixed_buf offset:0 atIndex:6]; [enc setBuffer:impl_->sh_mid_buf offset:0 atIndex:7]; [enc setBytes:&T length:4 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(16, m64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    impl_->bar(enc);
                    [enc setComputePipelineState:impl_->p_moe_topk_flat];
                    [enc setBuffer:impl_->router_buf offset:0 atIndex:0]; [enc setBuffer:impl_->topk_idx_buf offset:0 atIndex:1]; [enc setBuffer:impl_->topk_w_buf offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    impl_->bar(enc);
                    [enc setComputePipelineState:impl_->p_moe_group];
                    [enc setBuffer:impl_->topk_idx_buf offset:0 atIndex:0]; [enc setBuffer:impl_->active_exps_buf offset:0 atIndex:1];
                    [enc setBuffer:impl_->num_active_buf offset:0 atIndex:2]; [enc setBuffer:impl_->exp_offset_buf offset:0 atIndex:3];
                    [enc setBuffer:impl_->exp_count_buf offset:0 atIndex:4]; [enc setBuffer:impl_->sorted_ts_buf offset:0 atIndex:5];
                    [enc setBytes:&T length:4 atIndex:6]; [enc setBytes:&tile_m length:4 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
                pb.moe_gate_up_ms += timed([&](id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:use_m16 ? impl_->p_moe_gu_grp_m16 : impl_->p_moe_gu_grp_m32];
                    [enc setBuffer:lw.moe_gu.w offset:0 atIndex:0]; [enc setBuffer:lw.moe_gu.s offset:0 atIndex:1]; [enc setBuffer:lw.moe_gu.b offset:0 atIndex:2];
                    [enc setBuffer:impl_->mixed_buf offset:0 atIndex:3]; [enc setBuffer:impl_->active_exps_buf offset:0 atIndex:4];
                    [enc setBuffer:impl_->num_active_buf offset:0 atIndex:5]; [enc setBuffer:impl_->exp_offset_buf offset:0 atIndex:6];
                    [enc setBuffer:impl_->exp_count_buf offset:0 atIndex:7]; [enc setBuffer:impl_->sorted_ts_buf offset:0 atIndex:8];
                    [enc setBuffer:impl_->moe_mid_buf offset:0 atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(use_m16 ? 16u : 32u, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc setComputePipelineState:impl_->p_sh_down_flat_m64];
                    [enc setBuffer:lw.sh_down.w offset:0 atIndex:0]; [enc setBuffer:lw.sh_down.s offset:0 atIndex:1]; [enc setBuffer:lw.sh_down.b offset:0 atIndex:2];
                    [enc setBuffer:impl_->sh_mid_buf offset:0 atIndex:3]; [enc setBuffer:impl_->sh_scale_buf offset:0 atIndex:4];
                    [enc setBuffer:impl_->attn_y_buf offset:0 atIndex:5]; [enc setBytes:&T length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(32, m64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                });
                pb.moe_down_sh_ms += timed([&](id<MTLComputeCommandEncoder> enc) {
                    impl_->encode_grouped_down(enc, lw, T, max_tiles, use_m16);
                });
            }
        }

        pb.final_hc_ms += timed([&](id<MTLComputeCommandEncoder> enc) {
            impl_->encode_hc_rms_g2048(enc, impl_->H_buf, impl_->final_hc.hc_norm, impl_->normed_buf, T, eps);
            impl_->bar(enc);
            impl_->encode_hc_down_split4(enc, impl_->final_hc.down_inj, impl_->normed_buf, T);
            impl_->bar(enc);
            impl_->encode_hc_up_mix(enc, impl_->final_hc.up, T, 0);
        });
        pb.lm_head_ms += timed([&](id<MTLComputeCommandEncoder> enc) {
            if (run_all_lm_head) impl_->encode_lm_head_argmax(enc, 0u, T);
            else                 impl_->encode_lm_head_argmax(enc, T - 1u, 1u);
        });

        impl_->cur_pos += (int)T;
        pb.total_ms = pb.embed_ms + pb.ple_ms + pb.hc_norm_ms + pb.hc_down_inj_ms + pb.hc_up_mix_ms +
                      pb.linear_proj_ms + pb.linear_conv_recur_ms + pb.linear_out_ms +
                      pb.full_proj_ms + pb.full_attn_ms + pb.full_out_ms +
                      pb.moe_router_ms + pb.moe_gate_up_ms + pb.moe_down_sh_ms +
                      pb.final_hc_ms + pb.lm_head_ms;
        return pb;
    }
}

double Qwen4Engine::forward_batch_greedy(const std::vector<int>& tokens, std::vector<int>& out_next_tokens,
                                         bool capture_dflash, bool save_rollback,
                                         bool want_logits) {
    @autoreleasepool {
        if (tokens.empty() || tokens.size() > 8) throw std::invalid_argument("Expected 1..8 verification tokens");
        validate_tokens(tokens);
        uint32_t T = (uint32_t)tokens.size();
        uint32_t past_len = (uint32_t)impl_->cur_pos;
        impl_->ensure_kv_pages(impl_->cur_pos + int(T));
        uint32_t max_seq = (uint32_t)impl_->active_limit;
        float eps = cfg_.rms_norm_eps;

        impl_->verify_start_pos = impl_->cur_pos;
        impl_->verify_T = (int)T;
        impl_->saved_ple_tok_hist[0] = impl_->ple_tok_hist[0];
        impl_->saved_ple_tok_hist[1] = impl_->ple_tok_hist[1];
        impl_->save_rollback_active = save_rollback;
        impl_->capture_offset = 0;
        impl_->capture_dflash_active = capture_dflash;
        impl_->last_dflash_cap_len = capture_dflash ? (int)T : 0;
        impl_->dflash_cap_end_pos = -1;

        std::memcpy(impl_->tok_ids_buf.contents, tokens.data(), T * sizeof(int));
        impl_->use_bar = true;

        id<MTLCommandBuffer> cb0 = [impl_->queue commandBufferWithUnretainedReferences];
        if (impl_->pending_rb_cb) {
            [cb0 encodeWaitForEvent:impl_->rb_ev value:impl_->rb_ev_val];
        }
        id<MTLComputeCommandEncoder> enc0 = [cb0 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [enc0 setComputePipelineState:impl_->p_embed];
        [enc0 setBuffer:impl_->embed_tokens.w offset:0 atIndex:0];
        [enc0 setBuffer:impl_->embed_tokens.s offset:0 atIndex:1];
        [enc0 setBuffer:impl_->embed_tokens.b offset:0 atIndex:2];
        [enc0 setBuffer:impl_->tok_ids_buf offset:0 atIndex:3];
        [enc0 setBuffer:impl_->H_buf offset:0 atIndex:4];
        [enc0 setBytes:&T length:4 atIndex:5];
        [enc0 dispatchThreads:MTLSizeMake(2048, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        impl_->bar(enc0);
        impl_->encode_layer(enc0, 0, T, past_len, max_seq, eps);
        [enc0 endEncoding];
        uint64_t ev_next = ++impl_->ev_val;
        [cb0 encodeSignalEvent:impl_->pipe_ev value:ev_next];
        [cb0 commit];
        // Layer 1 is the first PLE consumer. Start layer 0 on the GPU
        // before touching the memory-mapped n-gram pages on the CPU.
        impl_->compute_ple_embeddings(tokens);

        id<MTLCommandBuffer> cb1 = [impl_->queue commandBufferWithUnretainedReferences];
        [cb1 encodeWaitForEvent:impl_->pipe_ev value:ev_next];
        id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        // Submit a short prefix while the CPU encodes the remaining layers.
        // These buffers use untracked hazards, so explicitly order the passes.
        constexpr int split = 5;
        for (int i = 1; i < split; ++i) impl_->encode_layer(enc1, i, T, past_len, max_seq, eps);
        [enc1 endEncoding];
        ev_next = ++impl_->ev_val;
        [cb1 encodeSignalEvent:impl_->pipe_ev value:ev_next];
        [cb1 commit];
        id<MTLCommandBuffer> tail = [impl_->queue commandBufferWithUnretainedReferences];
        [tail encodeWaitForEvent:impl_->pipe_ev value:ev_next];
        enc1 = [tail computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        for (int i = split; i < cfg_.num_layers; ++i) impl_->encode_layer(enc1, i, T, past_len, max_seq, eps);

        impl_->encode_hc_rms_g2048(enc1, impl_->H_buf, impl_->final_hc.hc_norm, impl_->normed_buf, T, eps);
        impl_->bar(enc1);
        impl_->encode_hc_down_split4(enc1, impl_->final_hc.down_inj, impl_->normed_buf, T);
        impl_->bar(enc1);
        impl_->encode_hc_up_mix(enc1, impl_->final_hc.up, T, 0);
        impl_->bar(enc1);
        // Multi-token verification already computes the full logits in stage 1.
        impl_->encode_lm_head_argmax(enc1, 0u, T, want_logits);
        if (want_logits && T == 1u) {
            impl_->bar(enc1);
            impl_->encode_lm_head_logits(enc1, 0u, T);
        }
        [enc1 endEncoding];
        [tail commit];
        [tail waitUntilCompleted];
        if (tail.error || cb1.error || cb0.error) throw std::runtime_error("Metal verification failed");
        impl_->wait_pending_rollback();
        impl_->capture_dflash_active = false;
        impl_->save_rollback_active = false;
        if (!save_rollback) impl_->cur_pos += (int)T;
        out_next_tokens.resize(T);
        const int* out_p = (const int*)impl_->out_tok_buf.contents;
        for (uint32_t i = 0; i < T; ++i) out_next_tokens[i] = out_p[i];
        return (tail.GPUEndTime - cb0.GPUStartTime) * 1e3;
    }
}

const float* Qwen4Engine::logits_ptr() const {
    return impl_->logits_buf ? (const float*)impl_->logits_buf.contents : nullptr;
}

double Qwen4Engine::commit_verify(int accepted_tokens, const std::vector<int>& verify_tokens) {
    @autoreleasepool {
        impl_->wait_pending_rollback();
        if (accepted_tokens < 1 || accepted_tokens > impl_->verify_T ||
            verify_tokens.size() != size_t(impl_->verify_T))
            throw std::invalid_argument("Invalid verification prefix");
        int k = accepted_tokens; // 1 <= k <= verify_T
        impl_->cur_pos = impl_->verify_start_pos + k;

        // 1. Update PLE token history to exact last 2 accepted tokens!
        if (k == 1) {
            impl_->ple_tok_hist[0] = impl_->saved_ple_tok_hist[1];
            impl_->ple_tok_hist[1] = verify_tokens[0];
        } else {
            impl_->ple_tok_hist[0] = verify_tokens[k - 2];
            impl_->ple_tok_hist[1] = verify_tokens[k - 1];
        }

        // 2. Roll back QSA built_blocks (KV entries [0..k-1] are already written in place!)
        uint32_t max_blk = (uint32_t)(impl_->cur_pos / 4);
        for (auto& lc : impl_->caches) {
            if (!lc.is_linear && lc.built_blocks > max_blk) lc.built_blocks = max_blk;
        }

        // 3. Fast path: ALL tokens accepted! Just flip ssm_ping (0.000 ms!)
        if (k == impl_->verify_T) {
            for (auto& lc : impl_->caches) {
                if (lc.is_linear) lc.ssm_ping ^= 1;
            }
            return 0.0;
        }

        // 4. Exact async GPU rollback for 1 <= k < verify_T (~0.25 ms overlapped with next draft_step!):
        //    - Copy ple_conv_hist[k-1] -> ple_conv_state
        //    - Copy verify_conv_hist[k-1] -> conv_state[conv_ping] for all 30 DeltaNet layers
        //    - Replay ONLY deltanet_recurrence for T=k from untouched ssm_state[ssm_ping] -> ssm_state[ssm_ping^1]!
        id<MTLCommandBuffer> cb = [impl_->rb_queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        size_t ple_sz = 9 * 8192 * sizeof(float);
        [blit copyFromBuffer:impl_->ple_conv_hist sourceOffset:size_t(k - 1) * ple_sz
                    toBuffer:impl_->ple_conv_state destinationOffset:0 size:ple_sz];
        size_t conv_sz = 3 * 8192 * sizeof(float);
        for (auto& lc : impl_->caches) {
            if (lc.is_linear) {
                [blit copyFromBuffer:lc.verify_conv_hist sourceOffset:size_t(k - 1) * conv_sz
                            toBuffer:lc.conv_state[lc.conv_ping] destinationOffset:0 size:conv_sz];
            }
        }
        [blit endEncoding];

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        uint32_t Tk = (uint32_t)k;
        size_t scratch = 0;
        [enc setComputePipelineState:impl_->p_deltanet_recur];
        for (auto& lc : impl_->caches) {
            if (lc.is_linear) {
                id<MTLBuffer> ssm_in  = lc.ssm_state[lc.ssm_ping];
                id<MTLBuffer> ssm_out = lc.ssm_state[lc.ssm_ping ^ 1];
                lc.ssm_ping ^= 1;
                [enc setBuffer:lc.verify_conv_out offset:0 atIndex:0];
                [enc setBuffer:lc.verify_g offset:0 atIndex:1];
                [enc setBuffer:lc.verify_beta offset:0 atIndex:2];
                [enc setBuffer:ssm_in offset:0 atIndex:3];
                [enc setBuffer:ssm_out offset:0 atIndex:4];
                [enc setBuffer:impl_->attn_y_buf offset:scratch atIndex:5];
                scratch += size_t(k) * 4096 * sizeof(float); // distinct output for concurrent layers
                [enc setBytes:&Tk length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(4, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }
        [enc endEncoding];
        uint64_t ev_next = ++impl_->rb_ev_val;
        [cb encodeSignalEvent:impl_->rb_ev value:ev_next];
        [cb commit];
        impl_->pending_rb_cb = cb;
        return 0.0;
    }
}

void* Qwen4Engine::metal_device() const { return (__bridge void*)impl_->dev; }
void* Qwen4Engine::metal_queue()  const { return (__bridge void*)impl_->queue; }
void* Qwen4Engine::embed_w_buf()  const { return (__bridge void*)impl_->embed_tokens.w; }
void* Qwen4Engine::embed_s_buf()  const { return (__bridge void*)impl_->embed_tokens.s; }
void* Qwen4Engine::embed_b_buf()  const { return (__bridge void*)impl_->embed_tokens.b; }
void* Qwen4Engine::lm_head_w_buf()const { return (__bridge void*)impl_->lm_head.w; }
void* Qwen4Engine::lm_head_s_buf()const { return (__bridge void*)impl_->lm_head.s; }
void* Qwen4Engine::lm_head_b_buf()const { return (__bridge void*)impl_->lm_head.b; }
void* Qwen4Engine::dflash_cap_buf()const{ return (__bridge void*)impl_->dflash_cap_buf; }
int   Qwen4Engine::dflash_cap_len()const{ return impl_->last_dflash_cap_len; }
int   Qwen4Engine::active_slot() const  { return impl_->active; }
uint64_t Qwen4Engine::branch_uid() const{ return impl_->branch_uid; }
int   Qwen4Engine::dflash_valid_pos() const { return impl_->dflash_valid_pos; }
void  Qwen4Engine::set_dflash_valid_pos(int pos) { impl_->dflash_valid_pos = pos; }
void  Qwen4Engine::wait_pending_rollback() { impl_->wait_pending_rollback(); }
double Qwen4Engine::take_rollback_gpu_ms() {
    double v = impl_->accum_rb_gpu_ms;
    impl_->accum_rb_gpu_ms = 0.0;
    return v;
}
int Qwen4Engine::load_dflash_tail(int max_rows, int& out_row_offset) {
    auto& x = *impl_;
    out_row_offset = 0;
    if (max_rows <= 0 || x.points.empty()) {
        x.last_dflash_cap_len = 0;
        return 0;
    }
    const auto& tail = x.points.back().tail;
    // A verified tool prefix can precede the first neural draft. Include
    // these accepted rows without forcing a full snapshot of recurrent state.
    int avail = int((tail.size() + x.pending.size()) / Impl::row);
    int want = std::min(max_rows, avail);
    if (want <= 0) {
        x.last_dflash_cap_len = 0;
        return 0;
    }
    if (x.dflash_cap_end_pos == x.cur_pos && x.last_dflash_cap_len >= want) {
        out_row_offset = x.last_dflash_cap_len - want;
        return want;
    }
    size_t n_floats = size_t(want) * Impl::row;
    size_t recent = std::min(n_floats, x.pending.size());
    size_t prior = n_floats - recent;
    float* dst = static_cast<float*>(x.dflash_cap_buf.contents);
    if (prior) parallel_memcpy_floats(dst, tail.data() + (tail.size() - prior), prior);
    if (recent) parallel_memcpy_floats(dst + prior, x.pending.data() + (x.pending.size() - recent), recent);
    x.last_dflash_cap_len = want;
    x.dflash_cap_end_pos = x.cur_pos;
    return want;
}

} // namespace q4t
