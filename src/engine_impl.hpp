#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "cold_kv.hpp"
#include "engine.hpp"
#include "kv_growth.hpp"
#include "idle_policy.hpp"
#include "metal_utils.hpp"
#include "model_constants.hpp"
#include "mrope_positions.hpp"
#include "page_store.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace q4t {

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline void parallel_copy(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return;
    if (bytes < 1024 * 1024) {
        std::memcpy(dst, src, bytes);
        return;
    }
    constexpr size_t parts = 8;
    const size_t chunk = (bytes + parts - 1) / parts;
    dispatch_apply(parts, DISPATCH_APPLY_AUTO, ^(size_t p) {
        const size_t start = p * chunk;
        if (start < bytes) {
            std::memcpy(static_cast<char*>(dst) + start,
                        static_cast<const char*>(src) + start,
                        std::min(chunk, bytes - start));
        }
    });
}

inline void parallel_memcpy_bf16(uint16_t* dst, const uint16_t* src, size_t n_bf16) {
    parallel_copy(dst, src, n_bf16 * sizeof(uint16_t));
}

template <typename T>
struct RawBuf {
    T* ptr = nullptr;
    size_t len = 0;
    size_t cap = 0;
    RawBuf() = default;
    ~RawBuf() { std::free(ptr); }
    RawBuf(const RawBuf&) = delete;
    RawBuf& operator=(const RawBuf&) = delete;
    RawBuf(RawBuf&& o) noexcept : ptr(o.ptr), len(o.len), cap(o.cap) {
        o.ptr = nullptr; o.len = 0; o.cap = 0;
    }
    RawBuf& operator=(RawBuf&& o) noexcept {
        if (this != &o) {
            std::free(ptr);
            ptr = o.ptr; len = o.len; cap = o.cap;
            o.ptr = nullptr; o.len = 0; o.cap = 0;
        }
        return *this;
    }
    void reserve_uninit(size_t n) {
        if (n > cap) {
            T* p = static_cast<T*>(std::malloc(n * sizeof(T)));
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
    T* data() noexcept { return ptr; }
    const T* data() const noexcept { return ptr; }
    size_t size() const noexcept { return len; }
    size_t capacity() const noexcept { return cap; }
    size_t nbytes() const noexcept { return len * sizeof(T); }
    size_t capacity_bytes() const noexcept { return cap * sizeof(T); }
    bool empty() const noexcept { return len == 0; }
};

using RawFloatBuf = RawBuf<float>;
using RawBf16Buf  = RawBuf<uint16_t>;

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
    size_t cache_index = 0; // index within linear or QSA layers, in model order
    bool is_linear = true;
    HyperConnWeights attn_hc, mlp_hc;
    QLinearBuf lin_qkvzab, lin_out_proj;
    id<MTLBuffer> lin_conv_w = nil, lin_A_log = nil, lin_dt_bias = nil, lin_norm_w = nil;
    QLinearBuf attn_qkvi, attn_o_proj;
    id<MTLBuffer> attn_q_norm = nil, attn_k_norm = nil, idx_q_norm = nil, idx_k_norm = nil;
    id<MTLBuffer> router_w = nil;
    QLinearBuf sh_gate_w, sh_gate, sh_up, sh_down;
    QLinearBuf moe_gu, moe_down; // moe_gu = row-interleaved gate+up [256, 512, 2, ...]
};

struct LinearCache {
    id<MTLBuffer> conv_state[2] = {nil, nil};
    int conv_ping = 0;
    id<MTLBuffer> ssm_state[2] = {nil, nil};
    int ssm_ping = 0;
    // Verify rollback buffers (only used when save_rollback=true for T<=8)
    id<MTLBuffer> verify_conv_hist = nil; // [8, 3, 8192]
    id<MTLBuffer> verify_conv_out = nil;  // [8, 8192]
    id<MTLBuffer> verify_g = nil;         // [8, 32]
    id<MTLBuffer> verify_beta = nil;      // [8, 32]
};

struct QsaCache {
    id<MTLBuffer> k_cache = nil, v_cache = nil, iblk_cache = nil;
    uint32_t built_blocks = 0;
    uint32_t cap_pages = 0;
    ColdKV cold_k, cold_v;
};

struct MetalPipelines {
    MetalPipelines() = default;
    MetalPipelines(id<MTLDevice> dev, const std::string& path, uint32_t ik_rows)
        : shader(mtl::compile_metal_library(dev, path, "Target", @{@"QSA_IK_ROWS": @(ik_rows)})) {}

    mtl::ShaderLibrary shader;

    mtl::Pipeline embed = shader.make("embed_q8_g64_tile4");
    mtl::Pipeline rms_g2048 = shader.make("rms_norm_qwen4_g2048");
    mtl::Pipeline rms_g2048_f16 = shader.make("rms_norm_qwen4_g2048_f16");
    mtl::Pipeline q8_g64_gemv = shader.make("q8_g64_gemv");
    mtl::Pipeline q8_g64_m8 = shader.make("q8_g64_gemm_m8_n16");
    mtl::Pipeline q8_g64_m32n32 = shader.make("q8_g64_gemm_m32_n32");
    mtl::Pipeline q8_g64_m32n32_f16 = shader.make("q8_g64_gemm_m32_n32_f16");

    // Hyper-Connections
    mtl::Pipeline hc_down_split8 = shader.make("hc_down_inj_split8_na");
    mtl::Pipeline hc_up_mix = shader.make("hc_up_mix_s8");
    mtl::Pipeline out_hc_256 = shader.make("q8_g64_out_hc_inject_b3");
    mtl::Pipeline out_hc_m8_s4 = shader.make("q8_g64_out_hc_inject_m8_s4");
    mtl::Pipeline out_hc_m32_f16 = shader.make("q8_g64_out_hc_inject_m32_f16");
    mtl::Pipeline hcd_m8_n8_s16 = shader.make("hc_down_inj_m8_n8_s16");
    mtl::Pipeline hcd_red_m8_s16 = shader.make("hc_down_reduce_m8_s16");
    mtl::Pipeline hcu_m8_flat = shader.make("hc_up_mix_m8_flat");
    mtl::Pipeline hcd_m32_n32_f16_fused = shader.make("hc_down_inj_m32_n32_f16_fused");
    mtl::Pipeline hcu_m32_n32_f16_presilu = shader.make("hc_up_mix_m32_n32_f16_presilu");
    mtl::Pipeline reduce_rows = shader.make("q4_reduce_rows");
    mtl::Pipeline hc_inj_flat = shader.make("hc_inject_flat_to_H");

    // PLE & DeltaNet
    mtl::Pipeline ple_gate = shader.make("ple_gate_apply");
    mtl::Pipeline ple_conv_add = shader.make("ple_dilated_conv_add_H");
    mtl::Pipeline deltanet_conv = shader.make("deltanet_conv_norm_gbeta_fused");
    mtl::Pipeline deltanet_recur = shader.make("deltanet_recurrence");
    mtl::Pipeline deltanet_norm = shader.make("deltanet_rms_norm_gated_sigmoid");
    mtl::Pipeline deltanet_conv_f16 = shader.make("deltanet_conv_norm_gbeta_f16_tiled");
    mtl::Pipeline deltanet_wy_prep = shader.make("deltanet_wy_prep_c64");
    mtl::Pipeline deltanet_wy_sweep = shader.make("deltanet_wy_sweep_c64");
    mtl::Pipeline deltanet_wy_out = shader.make("deltanet_wy_output_c64");
    mtl::Pipeline deltanet_norm_h2h = shader.make("deltanet_rms_norm_gated_sigmoid_h2h");
    mtl::Pipeline deltanet_norm_f2h = shader.make("deltanet_rms_norm_gated_sigmoid_f16");

    // QSA Sparse Attention
    mtl::Pipeline qsa_prep = shader.make("qsa_prep_qkv_rope_ring");
    mtl::Pipeline qsa_blocks = shader.make("qsa_build_index_blocks_ring");
    mtl::Pipeline qsa_score = shader.make("qsa_indexer_score");
    mtl::Pipeline qsa_score_mma = shader.make("qsa_indexer_score_mma");
    mtl::Pipeline qsa_topk = shader.make("qsa_indexer_topk512");
    mtl::Pipeline qsa_flash = shader.make("qsa_attn_gqa8_flash");
    mtl::Pipeline qsa_merge = shader.make("qsa_attn_flash_merge");
    mtl::Pipeline qsa_mma = shader.make("qsa_attn_gqa8_mma");

    // MoE & Shared Expert
    mtl::Pipeline moe_router_s4 = shader.make("moe_router_split4_and_shgate");
    mtl::Pipeline moe_router_m8_s4 = shader.make("moe_router_m8_s4");
    mtl::Pipeline moe_router_m64 = shader.make("moe_router_m64_n64");
    mtl::Pipeline moe_topk = shader.make("moe_softmax_topk8_fast");
    mtl::Pipeline moe_topk_flat = shader.make("moe_softmax_topk8_flat");
    mtl::Pipeline moe_tkg_sh_m8 = shader.make("moe_topk8_group_sh_swiglu_m8");
    mtl::Pipeline moe_group = shader.make("moe_group_experts");
    mtl::Pipeline sh_gate_up_2r = shader.make("shared_gate_up_2r");
    mtl::Pipeline sh_gu_m8_s4 = shader.make("shared_gate_up_m8_s4");
    mtl::Pipeline sh_gu_m64 = shader.make("shared_gate_up_m64");
    mtl::Pipeline sh_down_inj = shader.make("shared_down_hc_inject");
    mtl::Pipeline sh_down_m8 = shader.make("shared_down_hc_inject_m8");
    mtl::Pipeline sh_down_flat_m64 = shader.make("shared_down_flat_m64");
    mtl::Pipeline moe_gu_inter = shader.make("moe_interleaved_gate_up_2r");
    mtl::Pipeline moe_down_epar8 = shader.make("moe_down_epar8_hc_inject");
    mtl::Pipeline moe_gu_grp = shader.make("moe_gu_grouped_q6");
    mtl::Pipeline moe_down_grp = shader.make("moe_down_grouped_q6");
    mtl::Pipeline moe_gu_grp_m16 = shader.make("moe_gu_grouped_q6_m16");
    mtl::Pipeline moe_down_grp_m16 = shader.make("moe_down_grouped_q6_m16");
    mtl::Pipeline moe_gu_grp_m32 = shader.make("moe_gu_grouped_q6_m32");
    mtl::Pipeline moe_down_grp_m32 = shader.make("moe_down_grouped_q6_m32");

    // LM Head & DFlash capture
    mtl::Pipeline lm_stage1 = shader.make("lm_head_q8_g64_argmax_stage1");
    mtl::Pipeline lm_stage1_m8 = shader.make("lm_head_q8_g64_m8_argmax_stage1");
    mtl::Pipeline lm_stage2 = shader.make("lm_head_argmax_stage2");
    mtl::Pipeline copy_mixed_dflash = shader.make("copy_mixed_to_dflash_cap");
    mtl::Pipeline copy_mixed_f16_dflash = shader.make("copy_mixed_f16_to_dflash_cap");

    // Text-only requests never need the vision scatter pipeline.
    mtl::Pipeline scatter = nil;
};

struct ModelWeights {
    QLinearBuf embed_tokens, lm_head;
    HyperConnWeights final_hc;
    PLEWeights ple;
    std::vector<LayerWeights> layers;
};

struct ScratchBuffers {
    id<MTLBuffer> tok_ids = nil;
    id<MTLBuffer> H = nil;
    id<MTLBuffer> normed = nil;
    id<MTLBuffer> hc_down_part = nil; // [T, 8, 260]
    id<MTLBuffer> hc_down_flat = nil; // [16, 256] half (pre-SiLU for T<=16)
    id<MTLBuffer> sh_gu_part = nil;   // [16, 4, 1024] float (Split-K=4 shared gate+up)
    id<MTLBuffer> inj_gate = nil;     // [T] float4
    id<MTLBuffer> mixed = nil;
    id<MTLBuffer> qkvzab = nil;
    id<MTLBuffer> conv_out = nil;
    id<MTLBuffer> g = nil;
    id<MTLBuffer> beta = nil;
    // Primary role: DeltaNet/QSA attention output [T, 4096] float.
    // Reused safely via named aliases after attention output is consumed:
    //   - moe_acc_buf(): prefill MoE flat accumulator [T, 2048] float (T >= 17).
    //   - rollback_scratch_buf(): concurrent 30-layer replay slices (30 * k * 4096 * 4 <= Tmax * 4096 * 4).
    id<MTLBuffer> attn_y = nil;
    id<MTLBuffer> partial = nil;
    // Only the active slot runs on the GPU. Each QSA layer needs its own tail.
    std::array<id<MTLBuffer>, arch::num_qsa_layers> ik_ring{};
    id<MTLBuffer> qsa_Q = nil, qsa_IQ = nil, qsa_scores = nil, qsa_sel = nil, qsa_flash = nil;
    id<MTLBuffer> ple_emb = nil, ple_val = nil, ple_q = nil, ple_gated = nil;
    id<MTLBuffer> router = nil, topk_idx = nil, topk_w = nil, sh_scale = nil;
    id<MTLBuffer> moe_mid = nil, sh_mid = nil;
    id<MTLBuffer> lm_part_val = nil, lm_part_idx = nil, out_tok = nil, out_val = nil;
    id<MTLBuffer> logits = nil;
    // Grouped MoE scratch buffers
    id<MTLBuffer> active_exps = nil, num_active = nil, exp_offset = nil, exp_count = nil, sorted_ts = nil;
    // DFlash2 target hidden capture buffer [Tmax, 5, 2048] float32
    id<MTLBuffer> dflash_cap = nil;
    // Chunked WY (C=64) Hardware MMA DeltaNet scratch buffers
    id<MTLBuffer> wy_W = nil, wy_U = nil, wy_P = nil, wy_Gend = nil;

    inline id<MTLBuffer> moe_acc_buf() const noexcept { return attn_y; }
    inline id<MTLBuffer> rollback_scratch_buf() const noexcept { return attn_y; }
};

// Only needed while the current prompt is being prefilled.
struct Qwen4Engine::PreparedVision {
    id<MTLBuffer> features = nil;
    id<MTLBuffer> indices = nil;
    int first_image = 0;
    int last_image = 0;
};

struct Qwen4Engine::Impl {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLCommandQueue> rb_queue = nil;
    id<MTLEvent> pipe_ev = nil;
    id<MTLEvent> rb_ev = nil;
    uint64_t ev_val = 0;
    uint64_t rb_ev_val = 0;
    id<MTLCommandBuffer> pending_rb_cb = nil;
    double accum_rb_gpu_ms = 0.0;

    MetalPipelines pipe;
    SafetensorsLoader st;
    ModelWeights weights;
    ScratchBuffers scratch;

    std::vector<LinearCache> linear;
    id<MTLBuffer> ple_conv_state = nil;
    id<MTLBuffer> ple_conv_hist = nil; // [8, 9, 8192]
    int64_t ple_tok_hist[2] = {tok::eos, tok::eos};
    int cur_pos = 0;

    // Each branch owns append-only QSA buffers. Checkpoints only copy
    // recurrent states and the last draft window, independent of length.
    static constexpr size_t row = arch::df_tap_dim; // 5 * 2048
    static constexpr uint32_t QSA_PAGE_TOKENS = kv::page_tokens;
    static constexpr size_t K_PAGE_BYTES    = 2u * QSA_PAGE_TOKENS * 256u * sizeof(uint16_t);   // 256 KB
    static constexpr size_t ik_row_bytes = arch::qsa_idx_head_dim * sizeof(uint16_t);
    uint32_t ik_rows = 0;
    static constexpr size_t ik_tail_bytes(int pos) {
        return size_t(pos % 4) * ik_row_bytes * arch::num_qsa_layers;
    }
    static constexpr size_t IBLK_PAGE_BYTES = (QSA_PAGE_TOKENS / 4u) * 128u * sizeof(uint16_t); // 16 KB
    static constexpr size_t bytes_per_page  = arch::num_qsa_layers * (2 * K_PAGE_BYTES + IBLK_PAGE_BYTES);
    static constexpr size_t state_floats    =
        arch::num_linear_layers * (arch::lin_conv_hist * arch::lin_conv_channels + arch::lin_v_heads * arch::lin_head_dim * arch::lin_head_dim) +
        arch::ple_conv_hist_rows * arch::ple_conv_channels;

    struct Snapshot {
        int pos = 0, next = 0;
        // RAM only. A reviewed branch must not age out its parent's state
        // simply by decoding more than one rolling window.
        bool turn_boundary = false;
        int64_t hist[2] = {0, 0};
        RawFloatBuf states;
        RawBf16Buf tail;
        // Packed by layer. Only ik_tail_bytes(pos) bytes are live.
        std::array<uint8_t, 3 * ik_row_bytes * arch::num_qsa_layers> ik_tail{};
        // Last committed normalized hidden state: 8 KiB instead of a full
        // vocabulary distribution. Allows a fresh sample even on an exact hit.
        float hidden[arch::hidden_size];
    };

    // A slot owns its KV pages and all metadata needed to resume or save it.
    // Linear and PLE buffers are shared scratch, restored from a snapshot on entry.
    struct Branch {
        std::vector<QsaCache> kv;
        std::vector<int> prefix;
        std::vector<ImageSpan> images;
        std::deque<Snapshot> points;
        uint64_t uid = 0;
        uint64_t last_used = 0;
        bool occupied = false;
        double last_used_sec = -1.0;
        double reclaim_retry_sec = 0.0;
        int dflash_valid_pos = 0;
        int prompt_anchor = -1;
        bool transient = false;
        bool approximate = false;

        int reused_pos = 0;
        int saved_pos = 0;
        PageStore::Lease lease;
        PageStore::Ticket ticket;
        std::vector<PageStore::Digest> disk_groups;

        bool has_resident_memory() const {
            if (!prefix.empty() || !points.empty()) return true;
            for (const auto& lc : kv) {
                if (lc.k_cache || lc.v_cache || lc.iblk_cache ||
                    !lc.cold_k.codes.empty() || !lc.cold_v.codes.empty())
                    return true;
            }
            return false;
        }

        Snapshot* point_at(int pos) {
            for (auto& point : points)
                if (point.pos == pos) return &point;
            return nullptr;
        }

        int save_position(const PageStore& store) const {
            return store.stride == 1 && !points.empty() ? points.back().pos : prompt_anchor;
        }

        void truncate_prefix(int pos) {
            prefix.resize(pos);
            while (!images.empty() && int(images.back().end()) > pos) images.pop_back();
            dflash_valid_pos = std::min(dflash_valid_pos, pos);
        }
    };

    // Short inactive sessions can be reclaimed even without a backing store.
    int cache_min_tokens = 16384;
    PageStore store;
    IdlePolicy idle;
    std::array<Branch, slot::count> branches;
    int active = 0;
    int slot_limit = 0;
    uint64_t use_counter = 0;
    uint64_t next_branch_uid = 0;
    uint64_t reclaim_count = 0;
    uint64_t reclaim_deferred = 0;
    uint64_t reclaim_released_bytes = 0;
    static double monotonic_seconds() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    Branch& current() { return branches[active]; }
    size_t qsa_count() const { return weights.layers.size() - linear.size(); }

    // Only the current frame can have uncommitted output or a live GPU capture.
    std::vector<Snapshot> snap_pool;
    std::vector<uint16_t> pending;
    int ssd_candidates = -1;
    int input_end = -1;
    int next_id = 0;
    uint32_t hidden_index = 0;
    int dflash_cap_end_pos = -1;
    int last_dflash_cap_len = 0;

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
    MRopePositionTracker pos_tracker;
    std::string model_dir, vision_shader_path;
    VisionEncoder vision;

    size_t max_rows = 4096;
    uint32_t qsa_scores_cap_blocks = 0;
    std::string cache_namespace;
    int verify_start_pos = 0;
    int verify_T = 0;
    bool save_rollback_active = false;
    bool capture_dflash_active = false;
    size_t capture_offset = 0;
    bool use_bar = true;

    id<MTLBuffer> alloc_buf(size_t bytes) {
        return mtl::alloc_shared_buffer(dev, bytes, "Target MTLBuffer");
    }

    id<MTLBuffer> copy_tensor(const std::string& name) {
        return mtl::copy_tensor_to_buffer(dev, st, name, "Target MTLBuffer");
    }

    std::string ssd_cache_dir() const {
        const char* persist = std::getenv("Q4_PERSIST");
        if (!persist || std::string_view(persist) != "1") return {};
        const char* env = std::getenv("Q4_CACHE_DIR");
        if (env && *env) return std::string(env) + "/" + cache_namespace;
        return {}; // Require explicit opt-in (--persist / Q4_PERSIST=1) and a private directory.
    }

    bool can_read_ssd(int n) const { return store.enabled && n >= cache_min_tokens; }
    bool can_write_ssd(const Branch& branch, int n) const { return !branch.transient && can_read_ssd(n); }

    void reset_positions(int capacity) {
        if (!positions) positions = alloc_buf(size_t(capacity) * 16u);
        pos_tracker.reset(static_cast<int*>(positions.contents), capacity);
    }

    void rebuild_positions(const std::vector<ImageSpan>& spans, int total_len) {
        pos_tracker.rebuild(static_cast<int*>(positions.contents), spans, total_len);
    }

    void init_qsa_layer_pages(QsaCache& lc, uint32_t pages) {
        lc.cap_pages  = pages;
        lc.k_cache    = alloc_buf(size_t(pages) * K_PAGE_BYTES);
        lc.v_cache    = alloc_buf(size_t(pages) * K_PAGE_BYTES);
        lc.iblk_cache = alloc_buf(size_t(pages) * IBLK_PAGE_BYTES);
    }

    void ensure_wy_buffers() {
        if (scratch.wy_W) return;
        const size_t max_chunks = (max_rows + 63u) / 64u;
        scratch.wy_W    = alloc_buf(max_chunks * 32u * 64u * 128u * sizeof(uint16_t));
        scratch.wy_U    = alloc_buf(max_chunks * 32u * 64u * 128u * sizeof(uint16_t));
        scratch.wy_Gend = alloc_buf(max_chunks * 32u * 64u * sizeof(float));
        scratch.wy_P    = alloc_buf(max_chunks * 32u * 128u * 128u * sizeof(uint16_t));
    }

    // Out-of-line implementations across engine_load.mm, engine.mm,
    // engine_slots.mm, and engine_checkpoint.mm.
    QLinearBuf load_interleaved_moe_gu(const std::string& gate_base, const std::string& up_base);
    QLinearBuf load_qlinear(const std::string& base, uint32_t N, uint32_t K);
    QLinearBuf load_repacked_hc_up(const std::string& base);
    QLinearBuf load_fused_qlinear(const std::vector<std::string>& bases, uint32_t total_N, uint32_t K);
    void load_layer(int i);
    void load_weights(const std::string& model_dir);
    void alloc_scratch(const Qwen4Config& cfg);

    void advance_ple_history(std::span<const int> tokens);
    void compute_ple_embeddings(std::span<const int> tokens);
    enum class Pass { Intermediate, Last, VerifyBatch };
    double run_chunk(std::span<const int> tokens, Pass pass,
                     bool want_logits, const PreparedVision* images);
    double inspect_chunk(uint32_t T, bool last, const VerifyCallback& inspect);
    PreparedVision prepare_new_images(const std::vector<ImageSpan>& req_spans,
                                        const std::vector<VisionImageInput>& images,
                                        int reused, int length, VisionStats& stats);

    enum class PageUse { Append, Restore };
    void ensure_kv_pages(int needed_tokens, PageUse use = PageUse::Append);
    void invalidate_current_branch();
    void discard(Branch& branch);
    void switch_to(int index);
    void rewind_branch(int checkpoint_pos);
    void pack_idle(Branch& branch);
    void unpack_kv();
    void transfer(Snapshot& point, bool save);
    std::deque<Snapshot>::iterator eviction_candidate();
    void checkpoint_capture();
    void checkpoint_from(const uint16_t* recent_data, size_t recent_total);
    bool recovery_available(const Branch& branch, int target);
    bool prepare_reclaim(int index);
    void report_memory() const;

    bool settle_save(Branch& branch);
    enum class KvBufferKind { Key, Value, IndexerBlock };
    template <typename Fn>
    static void visit_kv_buffers(Branch& branch, const Fn& copy) {
        for (auto& lc : branch.kv) {
            copy(lc.k_cache,    K_PAGE_BYTES,    KvBufferKind::Key);
            copy(lc.v_cache,    K_PAGE_BYTES,    KvBufferKind::Value);
            copy(lc.iblk_cache, IBLK_PAGE_BYTES, KvBufferKind::IndexerBlock);
        }
    }
    bool save_ssd_checkpoint(Branch& branch, int spacing = 0, int stage_end = 0);
    bool save_idle(Branch& branch, int spacing);
    bool verify_ssd_checkpoint_files(PageStore::ReadSession& session,
                                     const PageStore::Manifest& m, int pos) const;
    int  probe_ssd_checkpoint(const std::vector<int>& tokens,
                              const std::vector<ImageSpan>& req_spans, int min_pos);
    bool load_ssd_checkpoint(const std::vector<int>& tokens,
                             const std::vector<ImageSpan>& req_spans, int min_pos);

    // -------------------------------------------------------------------------
    // Hot inline GPU dispatch helpers (keep zero call overhead across 40 layers)
    // -------------------------------------------------------------------------
    inline void bar(id<MTLComputeCommandEncoder> enc) {
        if (use_bar) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    inline void inject_images(id<MTLComputeCommandEncoder> enc, uint32_t T, int start,
                              const PreparedVision& images) {
        if (start >= images.last_image || start + int(T) <= images.first_image) return;
        [enc setComputePipelineState:pipe.scatter];
        [enc setBuffer:images.features offset:0 atIndex:0];
        [enc setBuffer:images.indices offset:size_t(start) * sizeof(int) atIndex:1];
        [enc setBuffer:scratch.H offset:0 atIndex:2];
        mtl::set_const(enc, T, 3);
        [enc dispatchThreads:MTLSizeMake(arch::hidden_size, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar(enc);
    }

    inline void encode_q8_g64(id<MTLComputeCommandEncoder> enc, const QLinearBuf& ql,
                              id<MTLBuffer> x, id<MTLBuffer> y, uint32_t T,
                              bool x_is_f16 = false, size_t x_offset = 0) {
        auto bind = [&](id<MTLComputePipelineState> kernel) {
            [enc setComputePipelineState:kernel];
            [enc setBuffer:ql.w offset:0 atIndex:0];
            [enc setBuffer:ql.s offset:0 atIndex:1];
            [enc setBuffer:ql.b offset:0 atIndex:2];
            [enc setBuffer:x offset:x_offset atIndex:3];
            [enc setBuffer:y offset:0 atIndex:4];
            mtl::set_const(enc, ql.N, 5);
            mtl::set_const(enc, ql.K, 6);
        };
        if (T == 1u) {
            bind(pipe.q8_g64_gemv);
            [enc dispatchThreadgroups:MTLSizeMake((ql.N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (T <= 16u) {
            bind(pipe.q8_g64_m8);
            mtl::set_const(enc, T, 7);
            [enc dispatchThreadgroups:MTLSizeMake((ql.N + 15u) / 16u, (T + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            bind(x_is_f16 ? pipe.q8_g64_m32n32_f16 : pipe.q8_g64_m32n32);
            mtl::set_const(enc, T, 7);
            [enc dispatchThreadgroups:MTLSizeMake((ql.N + 31u) / 32u, (T + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    }

    inline void encode_rms_g2048(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> w,
                                 id<MTLBuffer> y, uint32_t T) {
        [enc setComputePipelineState:pipe.rms_g2048];
        [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:w offset:0 atIndex:1]; [enc setBuffer:y offset:0 atIndex:2];
        mtl::set_const(enc, arch::rms_norm_eps, 3);
        [enc dispatchThreadgroups:MTLSizeMake(arch::hc_streams, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    inline void encode_hc_rms_g2048(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> w,
                                    id<MTLBuffer> y, uint32_t T) {
        [enc setComputePipelineState:(T >= 17u) ? pipe.rms_g2048_f16 : pipe.rms_g2048];
        [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:w offset:0 atIndex:1]; [enc setBuffer:y offset:0 atIndex:2];
        mtl::set_const(enc, arch::rms_norm_eps, 3);
        [enc dispatchThreadgroups:MTLSizeMake(arch::hc_streams, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    inline void encode_hc_down_split8(id<MTLComputeCommandEncoder> enc, const QLinearBuf& ql,
                                      id<MTLBuffer> x, uint32_t T) {
        if (T == 1u) {
            [enc setComputePipelineState:pipe.hc_down_split8];
            [enc setBuffer:ql.w offset:0 atIndex:0]; [enc setBuffer:ql.s offset:0 atIndex:1]; [enc setBuffer:ql.b offset:0 atIndex:2];
            [enc setBuffer:x offset:0 atIndex:3]; [enc setBuffer:scratch.hc_down_part offset:0 atIndex:4];
            mtl::set_const(enc, ql.N, 5);
            [enc dispatchThreadgroups:MTLSizeMake((ql.N + 3u) / 4u, 8, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else if (T <= 16u) {
            [enc setComputePipelineState:pipe.hcd_m8_n8_s16];
            [enc setBuffer:ql.w offset:0 atIndex:0]; [enc setBuffer:ql.s offset:0 atIndex:1]; [enc setBuffer:ql.b offset:0 atIndex:2];
            [enc setBuffer:x offset:0 atIndex:3]; [enc setBuffer:scratch.hc_down_part offset:0 atIndex:4];
            mtl::set_const(enc, ql.N, 5); mtl::set_const(enc, T, 6);
            [enc dispatchThreadgroups:MTLSizeMake((ql.N + 7u) / 8u, 16, (T + 7u) / 8u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            [enc setComputePipelineState:pipe.hcd_m32_n32_f16_fused];
            [enc setBuffer:ql.w offset:0 atIndex:0]; [enc setBuffer:ql.s offset:0 atIndex:1]; [enc setBuffer:ql.b offset:0 atIndex:2];
            [enc setBuffer:x offset:0 atIndex:3]; [enc setBuffer:scratch.hc_down_part offset:0 atIndex:4];
            [enc setBuffer:scratch.inj_gate offset:0 atIndex:5];
            mtl::set_const(enc, ql.N, 6); mtl::set_const(enc, T, 7);
            [enc dispatchThreadgroups:MTLSizeMake((ql.N + 31u) / 32u, (T + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    }

    inline void encode_hc_up_mix(id<MTLComputeCommandEncoder> enc, const QLinearBuf& up,
                                 uint32_t T, uint32_t has_inj, uint32_t out_f16 = 0) {
        if (T == 1u) {
            [enc setComputePipelineState:pipe.hc_up_mix];
            [enc setBuffer:up.w offset:0 atIndex:0]; [enc setBuffer:up.s offset:0 atIndex:1]; [enc setBuffer:up.b offset:0 atIndex:2];
            [enc setBuffer:scratch.hc_down_part offset:0 atIndex:3]; [enc setBuffer:scratch.normed offset:0 atIndex:4];
            [enc setBuffer:scratch.mixed offset:0 atIndex:5]; [enc setBuffer:scratch.inj_gate offset:0 atIndex:6];
            mtl::set_const(enc, has_inj, 7);
            [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else if (T <= 16u) {
            [enc setComputePipelineState:pipe.hcd_red_m8_s16];
            [enc setBuffer:scratch.hc_down_part offset:0 atIndex:0]; [enc setBuffer:scratch.hc_down_flat offset:0 atIndex:1];
            [enc setBuffer:scratch.inj_gate offset:0 atIndex:2]; mtl::set_const(enc, has_inj, 3);
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            bar(enc);
            [enc setComputePipelineState:pipe.hcu_m8_flat];
            [enc setBuffer:up.w offset:0 atIndex:0]; [enc setBuffer:up.s offset:0 atIndex:1]; [enc setBuffer:up.b offset:0 atIndex:2];
            [enc setBuffer:scratch.hc_down_flat offset:0 atIndex:3]; [enc setBuffer:scratch.normed offset:0 atIndex:4];
            [enc setBuffer:scratch.mixed offset:0 atIndex:5]; mtl::set_const(enc, T, 6);
            [enc dispatchThreadgroups:MTLSizeMake(512, (T + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            [enc setComputePipelineState:pipe.hcu_m32_n32_f16_presilu];
            [enc setBuffer:up.w offset:0 atIndex:0]; [enc setBuffer:up.s offset:0 atIndex:1]; [enc setBuffer:up.b offset:0 atIndex:2];
            [enc setBuffer:scratch.hc_down_part offset:0 atIndex:3]; [enc setBuffer:scratch.normed offset:0 atIndex:4];
            [enc setBuffer:scratch.mixed offset:0 atIndex:5];
            mtl::set_const(enc, T, 6); mtl::set_const(enc, out_f16, 7);
            [enc dispatchThreadgroups:MTLSizeMake(256, (T + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    }

    inline void reduce_rows(id<MTLComputeCommandEncoder> enc, uint32_t T, uint32_t n) {
        bar(enc);
        [enc setComputePipelineState:pipe.reduce_rows];
        [enc setBuffer:scratch.partial offset:0 atIndex:0];
        [enc setBuffer:scratch.inj_gate offset:0 atIndex:1];
        [enc setBuffer:scratch.H offset:0 atIndex:2];
        mtl::set_const(enc, n, 3);
        [enc dispatchThreads:MTLSizeMake(512, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    inline void encode_out_hc_256(id<MTLComputeCommandEncoder> enc, const QLinearBuf& proj,
                                  id<MTLBuffer> x, uint32_t T) {
        if (T == 1u) {
            [enc setComputePipelineState:pipe.out_hc_256];
            [enc setBuffer:proj.w offset:0 atIndex:0]; [enc setBuffer:proj.s offset:0 atIndex:1]; [enc setBuffer:proj.b offset:0 atIndex:2];
            [enc setBuffer:x offset:0 atIndex:3]; [enc setBuffer:scratch.inj_gate offset:0 atIndex:4]; [enc setBuffer:scratch.H offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else if (T <= 16u) {
            [enc setComputePipelineState:pipe.out_hc_m8_s4];
            [enc setBuffer:proj.w offset:0 atIndex:0]; [enc setBuffer:proj.s offset:0 atIndex:1]; [enc setBuffer:proj.b offset:0 atIndex:2];
            [enc setBuffer:x offset:0 atIndex:3]; [enc setBuffer:scratch.inj_gate offset:0 atIndex:4]; [enc setBuffer:scratch.partial offset:0 atIndex:5];
            mtl::set_const(enc, T, 6);
            [enc dispatchThreadgroups:MTLSizeMake(128, 4, (T + 7u) / 8u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            reduce_rows(enc, T, 4);
        } else {
            [enc setComputePipelineState:pipe.out_hc_m32_f16];
            [enc setBuffer:proj.w offset:0 atIndex:0]; [enc setBuffer:proj.s offset:0 atIndex:1]; [enc setBuffer:proj.b offset:0 atIndex:2];
            [enc setBuffer:x offset:0 atIndex:3]; [enc setBuffer:scratch.inj_gate offset:0 atIndex:4]; [enc setBuffer:scratch.H offset:0 atIndex:5];
            mtl::set_const(enc, T, 6);
            [enc dispatchThreadgroups:MTLSizeMake(64, (T + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    }

    inline void encode_ple(id<MTLComputeCommandEncoder> enc, uint32_t T) {
        encode_q8_g64(enc, weights.ple.key_proj, scratch.ple_emb, scratch.qkvzab, T);
        encode_q8_g64(enc, weights.ple.value_proj, scratch.ple_emb, scratch.ple_val, T);
        bar(enc);
        encode_rms_g2048(enc, scratch.qkvzab, weights.ple.norm_key, scratch.normed, T);
        encode_rms_g2048(enc, scratch.H, weights.ple.norm_query, scratch.ple_q, T);
        bar(enc);
        [enc setComputePipelineState:pipe.ple_gate];
        [enc setBuffer:scratch.normed offset:0 atIndex:0]; [enc setBuffer:scratch.ple_q offset:0 atIndex:1];
        [enc setBuffer:scratch.ple_val offset:0 atIndex:2]; [enc setBuffer:scratch.ple_gated offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(4, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar(enc);
        encode_rms_g2048(enc, scratch.ple_gated, weights.ple.norm_conv, scratch.normed, T);
        bar(enc);
        const uint32_t save_h = save_rollback_active ? 1u : 0u;
        [enc setComputePipelineState:pipe.ple_conv_add];
        [enc setBuffer:scratch.normed offset:0 atIndex:0]; [enc setBuffer:scratch.ple_gated offset:0 atIndex:1];
        [enc setBuffer:weights.ple.conv1d_w offset:0 atIndex:2]; [enc setBuffer:ple_conv_state offset:0 atIndex:3];
        [enc setBuffer:scratch.H offset:0 atIndex:4]; [enc setBuffer:ple_conv_hist offset:0 atIndex:5];
        mtl::set_const(enc, T, 6); mtl::set_const(enc, save_h, 7);
        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar(enc);
    }

    inline id<MTLBuffer> encode_deltanet_core(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw,
                                              LinearCache& lc, uint32_t T) {
        id<MTLBuffer> cin = lc.conv_state[lc.conv_ping];
        id<MTLBuffer> cout = lc.conv_state[lc.conv_ping ^ 1];
        lc.conv_ping ^= 1;
        id<MTLBuffer> ssm_in = lc.ssm_state[lc.ssm_ping];

        if (T >= 64u && !save_rollback_active) {
            ensure_wy_buffers();
            const uint32_t num_chunks = (T + 63u) / 64u;
            [enc setComputePipelineState:pipe.deltanet_conv_f16];
            [enc setBuffer:scratch.qkvzab offset:0 atIndex:0]; [enc setBuffer:lw.lin_conv_w offset:0 atIndex:1];
            [enc setBuffer:cin offset:0 atIndex:2]; [enc setBuffer:cout offset:0 atIndex:3];
            [enc setBuffer:lw.lin_A_log offset:0 atIndex:4]; [enc setBuffer:lw.lin_dt_bias offset:0 atIndex:5];
            [enc setBuffer:scratch.conv_out offset:0 atIndex:6]; [enc setBuffer:scratch.g offset:0 atIndex:7];
            [enc setBuffer:scratch.beta offset:0 atIndex:8]; mtl::set_const(enc, T, 9);
            [enc dispatchThreadgroups:MTLSizeMake(64, (T + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            bar(enc);

            [enc setComputePipelineState:pipe.deltanet_wy_prep];
            [enc setBuffer:scratch.conv_out offset:0 atIndex:0]; [enc setBuffer:scratch.g offset:0 atIndex:1];
            [enc setBuffer:scratch.beta offset:0 atIndex:2]; [enc setBuffer:scratch.wy_W offset:0 atIndex:3];
            [enc setBuffer:scratch.wy_U offset:0 atIndex:4]; [enc setBuffer:scratch.wy_Gend offset:0 atIndex:5];
            mtl::set_const(enc, T, 6);
            [enc dispatchThreadgroups:MTLSizeMake(num_chunks, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            bar(enc);

            [enc setComputePipelineState:pipe.deltanet_wy_sweep];
            [enc setBuffer:scratch.conv_out offset:0 atIndex:0]; [enc setBuffer:scratch.wy_W offset:0 atIndex:1];
            [enc setBuffer:scratch.wy_U offset:0 atIndex:2]; [enc setBuffer:scratch.wy_Gend offset:0 atIndex:3];
            [enc setBuffer:scratch.wy_P offset:0 atIndex:4]; [enc setBuffer:ssm_in offset:0 atIndex:5];
            [enc setBuffer:ssm_in offset:0 atIndex:6]; mtl::set_const(enc, T, 7);
            [enc dispatchThreadgroups:MTLSizeMake(8, 32, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            bar(enc);

            [enc setComputePipelineState:pipe.deltanet_wy_out];
            [enc setBuffer:scratch.conv_out offset:0 atIndex:0]; [enc setBuffer:scratch.wy_U offset:0 atIndex:1];
            [enc setBuffer:scratch.wy_Gend offset:0 atIndex:2]; [enc setBuffer:scratch.wy_P offset:0 atIndex:3];
            [enc setBuffer:scratch.wy_W offset:0 atIndex:4]; mtl::set_const(enc, T, 5);
            [enc dispatchThreadgroups:MTLSizeMake(num_chunks, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            bar(enc);

            [enc setComputePipelineState:pipe.deltanet_norm_h2h];
            [enc setBuffer:scratch.wy_W offset:0 atIndex:0]; [enc setBuffer:scratch.qkvzab offset:0 atIndex:1];
            [enc setBuffer:lw.lin_norm_w offset:0 atIndex:2]; [enc setBuffer:scratch.attn_y offset:0 atIndex:3];
            mtl::set_const(enc, arch::rms_norm_eps, 4);
            [enc dispatchThreadgroups:MTLSizeMake(32, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            return scratch.attn_y;
        }

        id<MTLBuffer> c_out_buf = save_rollback_active ? lc.verify_conv_out : scratch.conv_out;
        id<MTLBuffer> g_out_buf = save_rollback_active ? lc.verify_g : scratch.g;
        id<MTLBuffer> b_out_buf = save_rollback_active ? lc.verify_beta : scratch.beta;
        const uint32_t save_h = save_rollback_active ? 1u : 0u;

        [enc setComputePipelineState:pipe.deltanet_conv];
        [enc setBuffer:scratch.qkvzab offset:0 atIndex:0]; [enc setBuffer:lw.lin_conv_w offset:0 atIndex:1];
        [enc setBuffer:cin offset:0 atIndex:2]; [enc setBuffer:cout offset:0 atIndex:3];
        [enc setBuffer:lw.lin_A_log offset:0 atIndex:4]; [enc setBuffer:lw.lin_dt_bias offset:0 atIndex:5];
        [enc setBuffer:c_out_buf offset:0 atIndex:6]; [enc setBuffer:g_out_buf offset:0 atIndex:7];
        [enc setBuffer:b_out_buf offset:0 atIndex:8]; [enc setBuffer:lc.verify_conv_hist offset:0 atIndex:9];
        mtl::set_const(enc, T, 10); mtl::set_const(enc, save_h, 11);
        [enc dispatchThreadgroups:MTLSizeMake(64, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        bar(enc);

        // When save_rollback_active=true, keep ssm_state[ssm_ping] untouched and write to ssm_state[ssm_ping^1].
        // When save_rollback_active=false, update in-place (ssm_in == ssm_out).
        id<MTLBuffer> ssm_out = save_rollback_active ? lc.ssm_state[lc.ssm_ping ^ 1] : ssm_in;
        [enc setComputePipelineState:pipe.deltanet_recur];
        [enc setBuffer:c_out_buf offset:0 atIndex:0]; [enc setBuffer:g_out_buf offset:0 atIndex:1];
        [enc setBuffer:b_out_buf offset:0 atIndex:2]; [enc setBuffer:ssm_in offset:0 atIndex:3];
        [enc setBuffer:ssm_out offset:0 atIndex:4]; [enc setBuffer:scratch.attn_y offset:0 atIndex:5];
        mtl::set_const(enc, T, 6);
        [enc dispatchThreadgroups:MTLSizeMake(4, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        bar(enc);
        if (T >= 17u) {
            // Write half output into dead conv_out buffer to avoid in-place float->half aliasing on attn_y.
            [enc setComputePipelineState:pipe.deltanet_norm_f2h];
            [enc setBuffer:scratch.attn_y offset:0 atIndex:0]; [enc setBuffer:scratch.qkvzab offset:0 atIndex:1];
            [enc setBuffer:lw.lin_norm_w offset:0 atIndex:2]; [enc setBuffer:scratch.conv_out offset:0 atIndex:3];
            mtl::set_const(enc, arch::rms_norm_eps, 4);
            [enc dispatchThreadgroups:MTLSizeMake(32, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            return scratch.conv_out;
        }
        [enc setComputePipelineState:pipe.deltanet_norm];
        [enc setBuffer:scratch.attn_y offset:0 atIndex:0]; [enc setBuffer:scratch.qkvzab offset:0 atIndex:1];
        [enc setBuffer:lw.lin_norm_w offset:0 atIndex:2]; mtl::set_const(enc, arch::rms_norm_eps, 3);
        [enc dispatchThreadgroups:MTLSizeMake(32, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return scratch.attn_y;
    }

    inline void encode_deltanet(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw,
                                LinearCache& lc, uint32_t T) {
        encode_q8_g64(enc, lw.lin_qkvzab, scratch.mixed, scratch.qkvzab, T, T >= 17u);
        bar(enc);
        id<MTLBuffer> y_buf = encode_deltanet_core(enc, lw, lc, T);
        bar(enc);
        encode_out_hc_256(enc, lw.lin_out_proj, y_buf, T);
        bar(enc);
    }

    inline void encode_qsa_core(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw,
                                QsaCache& lc, uint32_t T, uint32_t past_len) {
        [enc setComputePipelineState:pipe.qsa_prep];
        [enc setBuffer:scratch.qkvzab offset:0 atIndex:0]; [enc setBuffer:lw.attn_q_norm offset:0 atIndex:1];
        [enc setBuffer:lw.attn_k_norm offset:0 atIndex:2]; [enc setBuffer:lw.idx_q_norm offset:0 atIndex:3];
        [enc setBuffer:scratch.qsa_Q offset:0 atIndex:4]; [enc setBuffer:lc.k_cache offset:0 atIndex:5];
        [enc setBuffer:lc.v_cache offset:0 atIndex:6]; [enc setBuffer:scratch.qsa_IQ offset:0 atIndex:7];
        [enc setBuffer:scratch.ik_ring[lw.cache_index] offset:0 atIndex:8]; mtl::set_const(enc, past_len, 9);
        [enc setBuffer:page_table offset:0 atIndex:10]; mtl::set_const(enc, arch::rms_norm_eps, 11);
        [enc setBuffer:positions offset:0 atIndex:12]; mtl::set_const(enc, T, 13);
        [enc dispatchThreadgroups:MTLSizeMake(23, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        bar(enc);

        const uint32_t total_blocks = (past_len + T) / 4u;
        if (total_blocks > lc.built_blocks) {
            const uint32_t num_new = total_blocks - lc.built_blocks, first_blk = lc.built_blocks;
            [enc setComputePipelineState:pipe.qsa_blocks];
            [enc setBuffer:scratch.ik_ring[lw.cache_index] offset:0 atIndex:0]; [enc setBuffer:lw.idx_k_norm offset:0 atIndex:1];
            [enc setBuffer:lc.iblk_cache offset:0 atIndex:2]; mtl::set_const(enc, first_blk, 3);
            mtl::set_const(enc, arch::rms_norm_eps, 4); [enc setBuffer:page_table offset:0 atIndex:5]; [enc setBuffer:positions offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(num_new, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            lc.built_blocks = total_blocks;
            bar(enc);
        }
        if (total_blocks > 512u) {
            if (T >= 2u) {
                [enc setComputePipelineState:pipe.qsa_score_mma];
                [enc setBuffer:scratch.qsa_IQ offset:0 atIndex:0]; [enc setBuffer:lc.iblk_cache offset:0 atIndex:1];
                [enc setBuffer:scratch.qsa_scores offset:0 atIndex:2]; mtl::set_const(enc, past_len, 3);
                mtl::set_const(enc, total_blocks, 4); mtl::set_const(enc, T, 5);
                [enc setBuffer:page_table offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((total_blocks + 63u) / 64u, (T + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:pipe.qsa_score];
                [enc setBuffer:scratch.qsa_IQ offset:0 atIndex:0]; [enc setBuffer:lc.iblk_cache offset:0 atIndex:1];
                [enc setBuffer:scratch.qsa_scores offset:0 atIndex:2]; mtl::set_const(enc, past_len, 3);
                mtl::set_const(enc, total_blocks, 4); [enc setBuffer:page_table offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((total_blocks + 3u) / 4u, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            bar(enc);
            [enc setComputePipelineState:pipe.qsa_topk];
            [enc setBuffer:scratch.qsa_scores offset:0 atIndex:0]; [enc setBuffer:scratch.qsa_sel offset:0 atIndex:1];
            mtl::set_const(enc, past_len, 2); mtl::set_const(enc, total_blocks, 3);
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            bar(enc);
        }
        if (T >= 17u) {
            [enc setComputePipelineState:pipe.qsa_mma];
            [enc setBuffer:scratch.qsa_Q offset:0 atIndex:0]; [enc setBuffer:lc.k_cache offset:0 atIndex:1];
            [enc setBuffer:lc.v_cache offset:0 atIndex:2]; [enc setBuffer:scratch.qkvzab offset:0 atIndex:3];
            [enc setBuffer:scratch.qsa_sel offset:0 atIndex:4]; [enc setBuffer:scratch.attn_y offset:0 atIndex:5];
            mtl::set_const(enc, past_len, 6); [enc setBuffer:page_table offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(2, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            const uint32_t splits = ((past_len + T) < 64u) ? 1u : ((T == 1u) ? 32u : 8u);
            [enc setComputePipelineState:pipe.qsa_flash];
            [enc setBuffer:scratch.qsa_Q offset:0 atIndex:0]; [enc setBuffer:lc.k_cache offset:0 atIndex:1];
            [enc setBuffer:lc.v_cache offset:0 atIndex:2]; [enc setBuffer:scratch.qkvzab offset:0 atIndex:3];
            [enc setBuffer:scratch.qsa_sel offset:0 atIndex:4]; [enc setBuffer:scratch.attn_y offset:0 atIndex:5];
            [enc setBuffer:scratch.qsa_flash offset:0 atIndex:6]; mtl::set_const(enc, past_len, 7);
            [enc setBuffer:page_table offset:0 atIndex:8]; mtl::set_const(enc, splits, 9);
            [enc dispatchThreadgroups:MTLSizeMake(2, T, splits) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (splits > 1u) {
                bar(enc);
                [enc setComputePipelineState:pipe.qsa_merge];
                [enc setBuffer:scratch.qsa_flash offset:0 atIndex:0]; [enc setBuffer:scratch.qkvzab offset:0 atIndex:1];
                [enc setBuffer:scratch.attn_y offset:0 atIndex:2]; mtl::set_const(enc, splits, 3);
                [enc dispatchThreadgroups:MTLSizeMake(16, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
    }

    inline void encode_qsa(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw,
                           QsaCache& lc, uint32_t T, uint32_t past_len) {
        encode_q8_g64(enc, lw.attn_qkvi, scratch.mixed, scratch.qkvzab, T, T >= 17u);
        bar(enc);
        encode_qsa_core(enc, lw, lc, T, past_len);
        bar(enc);
        encode_out_hc_256(enc, lw.attn_o_proj, scratch.attn_y, T);
        bar(enc);
    }

    // Unified 3-stage MoE dispatch helpers shared by encode_moe and profile_batch.
    inline void encode_moe_router_stage(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw, uint32_t T) {
        if (T == 1u) {
            [enc setComputePipelineState:pipe.moe_router_s4];
            [enc setBuffer:lw.router_w offset:0 atIndex:0];
            [enc setBuffer:lw.sh_gate_w.w offset:0 atIndex:1]; [enc setBuffer:lw.sh_gate_w.s offset:0 atIndex:2]; [enc setBuffer:lw.sh_gate_w.b offset:0 atIndex:3];
            [enc setBuffer:scratch.mixed offset:0 atIndex:4]; [enc setBuffer:scratch.router offset:0 atIndex:5]; [enc setBuffer:scratch.sh_scale offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(65, 4, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:pipe.sh_gate_up_2r];
            [enc setBuffer:lw.sh_gate.w offset:0 atIndex:0]; [enc setBuffer:lw.sh_gate.s offset:0 atIndex:1]; [enc setBuffer:lw.sh_gate.b offset:0 atIndex:2];
            [enc setBuffer:lw.sh_up.w offset:0 atIndex:3]; [enc setBuffer:lw.sh_up.s offset:0 atIndex:4]; [enc setBuffer:lw.sh_up.b offset:0 atIndex:5];
            [enc setBuffer:scratch.mixed offset:0 atIndex:6]; [enc setBuffer:scratch.sh_mid offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            bar(enc);

            [enc setComputePipelineState:pipe.moe_topk];
            [enc setBuffer:scratch.router offset:0 atIndex:0]; [enc setBuffer:scratch.topk_idx offset:0 atIndex:1]; [enc setBuffer:scratch.topk_w offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else if (T <= 16u) {
            const uint32_t m_tiles = (T + 7u) / 8u;
            const uint32_t tile_m = 8u;
            [enc setComputePipelineState:pipe.moe_router_m8_s4];
            [enc setBuffer:lw.router_w offset:0 atIndex:0];
            [enc setBuffer:lw.sh_gate_w.w offset:0 atIndex:1]; [enc setBuffer:lw.sh_gate_w.s offset:0 atIndex:2]; [enc setBuffer:lw.sh_gate_w.b offset:0 atIndex:3];
            [enc setBuffer:scratch.mixed offset:0 atIndex:4]; [enc setBuffer:scratch.router offset:0 atIndex:5]; [enc setBuffer:scratch.sh_scale offset:0 atIndex:6];
            mtl::set_const(enc, T, 7);
            [enc dispatchThreadgroups:MTLSizeMake(17, 4, m_tiles) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:pipe.sh_gu_m8_s4];
            [enc setBuffer:lw.sh_gate.w offset:0 atIndex:0]; [enc setBuffer:lw.sh_gate.s offset:0 atIndex:1]; [enc setBuffer:lw.sh_gate.b offset:0 atIndex:2];
            [enc setBuffer:lw.sh_up.w offset:0 atIndex:3]; [enc setBuffer:lw.sh_up.s offset:0 atIndex:4]; [enc setBuffer:lw.sh_up.b offset:0 atIndex:5];
            [enc setBuffer:scratch.mixed offset:0 atIndex:6]; [enc setBuffer:scratch.sh_gu_part offset:0 atIndex:7]; mtl::set_const(enc, T, 8);
            [enc dispatchThreadgroups:MTLSizeMake(64, 4, m_tiles) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            bar(enc);

            [enc setComputePipelineState:pipe.moe_tkg_sh_m8];
            [enc setBuffer:scratch.router offset:0 atIndex:0]; [enc setBuffer:scratch.topk_idx offset:0 atIndex:1]; [enc setBuffer:scratch.topk_w offset:0 atIndex:2];
            [enc setBuffer:scratch.active_exps offset:0 atIndex:3]; [enc setBuffer:scratch.num_active offset:0 atIndex:4];
            [enc setBuffer:scratch.exp_offset offset:0 atIndex:5]; [enc setBuffer:scratch.exp_count offset:0 atIndex:6];
            [enc setBuffer:scratch.sorted_ts offset:0 atIndex:7]; [enc setBuffer:scratch.sh_gu_part offset:0 atIndex:8];
            [enc setBuffer:scratch.sh_mid offset:0 atIndex:9]; mtl::set_const(enc, T, 10); mtl::set_const(enc, tile_m, 11);
            [enc dispatchThreadgroups:MTLSizeMake(1u + T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            const uint32_t m64 = (T + 63u) / 64u;
            const uint32_t tile_m = (T <= 512u) ? 16u : 32u;
            [enc setComputePipelineState:pipe.moe_router_m64];
            [enc setBuffer:lw.router_w offset:0 atIndex:0];
            [enc setBuffer:lw.sh_gate_w.w offset:0 atIndex:1]; [enc setBuffer:lw.sh_gate_w.s offset:0 atIndex:2]; [enc setBuffer:lw.sh_gate_w.b offset:0 atIndex:3];
            [enc setBuffer:scratch.mixed offset:0 atIndex:4]; [enc setBuffer:scratch.router offset:0 atIndex:5]; [enc setBuffer:scratch.sh_scale offset:0 atIndex:6];
            mtl::set_const(enc, T, 7);
            [enc dispatchThreadgroups:MTLSizeMake(5, m64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pipe.sh_gu_m64];
            [enc setBuffer:lw.sh_gate.w offset:0 atIndex:0]; [enc setBuffer:lw.sh_gate.s offset:0 atIndex:1]; [enc setBuffer:lw.sh_gate.b offset:0 atIndex:2];
            [enc setBuffer:lw.sh_up.w offset:0 atIndex:3]; [enc setBuffer:lw.sh_up.s offset:0 atIndex:4]; [enc setBuffer:lw.sh_up.b offset:0 atIndex:5];
            [enc setBuffer:scratch.mixed offset:0 atIndex:6]; [enc setBuffer:scratch.sh_mid offset:0 atIndex:7]; mtl::set_const(enc, T, 8);
            [enc dispatchThreadgroups:MTLSizeMake(16, m64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            bar(enc);

            [enc setComputePipelineState:pipe.moe_topk_flat];
            [enc setBuffer:scratch.router offset:0 atIndex:0]; [enc setBuffer:scratch.topk_idx offset:0 atIndex:1]; [enc setBuffer:scratch.topk_w offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            bar(enc);

            [enc setComputePipelineState:pipe.moe_group];
            [enc setBuffer:scratch.topk_idx offset:0 atIndex:0]; [enc setBuffer:scratch.active_exps offset:0 atIndex:1];
            [enc setBuffer:scratch.num_active offset:0 atIndex:2]; [enc setBuffer:scratch.exp_offset offset:0 atIndex:3];
            [enc setBuffer:scratch.exp_count offset:0 atIndex:4]; [enc setBuffer:scratch.sorted_ts offset:0 atIndex:5];
            mtl::set_const(enc, T, 6); mtl::set_const(enc, tile_m, 7);
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    inline void encode_moe_gate_up_stage(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw, uint32_t T) {
        if (T == 1u) {
            [enc setComputePipelineState:pipe.moe_gu_inter];
            [enc setBuffer:lw.moe_gu.w offset:0 atIndex:0]; [enc setBuffer:lw.moe_gu.s offset:0 atIndex:1]; [enc setBuffer:lw.moe_gu.b offset:0 atIndex:2];
            [enc setBuffer:scratch.mixed offset:0 atIndex:3]; [enc setBuffer:scratch.topk_idx offset:0 atIndex:4]; [enc setBuffer:scratch.moe_mid offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(64, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pipe.sh_down_inj];
            [enc setBuffer:lw.sh_down.w offset:0 atIndex:0]; [enc setBuffer:lw.sh_down.s offset:0 atIndex:1]; [enc setBuffer:lw.sh_down.b offset:0 atIndex:2];
            [enc setBuffer:scratch.sh_mid offset:0 atIndex:3]; [enc setBuffer:scratch.sh_scale offset:0 atIndex:4];
            [enc setBuffer:scratch.inj_gate offset:0 atIndex:5]; [enc setBuffer:scratch.H offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (T <= 16u) {
            const uint32_t m_tiles = (T + 7u) / 8u;
            const uint32_t max_tiles = std::min(T * 8u, 256u) + (T * 8u) / 8u;
            [enc setComputePipelineState:pipe.moe_gu_grp];
            [enc setBuffer:lw.moe_gu.w offset:0 atIndex:0]; [enc setBuffer:lw.moe_gu.s offset:0 atIndex:1]; [enc setBuffer:lw.moe_gu.b offset:0 atIndex:2];
            [enc setBuffer:scratch.mixed offset:0 atIndex:3]; [enc setBuffer:scratch.active_exps offset:0 atIndex:4];
            [enc setBuffer:scratch.num_active offset:0 atIndex:5]; [enc setBuffer:scratch.exp_offset offset:0 atIndex:6];
            [enc setBuffer:scratch.exp_count offset:0 atIndex:7]; [enc setBuffer:scratch.sorted_ts offset:0 atIndex:8];
            [enc setBuffer:scratch.moe_mid offset:0 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(64, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:pipe.sh_down_m8];
            [enc setBuffer:lw.sh_down.w offset:0 atIndex:0]; [enc setBuffer:lw.sh_down.s offset:0 atIndex:1]; [enc setBuffer:lw.sh_down.b offset:0 atIndex:2];
            [enc setBuffer:scratch.sh_mid offset:0 atIndex:3]; [enc setBuffer:scratch.sh_scale offset:0 atIndex:4];
            [enc setBuffer:scratch.inj_gate offset:0 atIndex:5]; [enc setBuffer:scratch.H offset:0 atIndex:6];
            mtl::set_const(enc, T, 7);
            [enc dispatchThreadgroups:MTLSizeMake(128, m_tiles, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            const uint32_t m64 = (T + 63u) / 64u;
            const bool use_m16 = (T <= 512u);
            const uint32_t tile_m = use_m16 ? 16u : 32u;
            const uint32_t max_tiles = std::min(T * 8u, 256u) + (T * 8u) / tile_m;
            [enc setComputePipelineState:use_m16 ? pipe.moe_gu_grp_m16 : pipe.moe_gu_grp_m32];
            [enc setBuffer:lw.moe_gu.w offset:0 atIndex:0]; [enc setBuffer:lw.moe_gu.s offset:0 atIndex:1]; [enc setBuffer:lw.moe_gu.b offset:0 atIndex:2];
            [enc setBuffer:scratch.mixed offset:0 atIndex:3]; [enc setBuffer:scratch.active_exps offset:0 atIndex:4];
            [enc setBuffer:scratch.num_active offset:0 atIndex:5]; [enc setBuffer:scratch.exp_offset offset:0 atIndex:6];
            [enc setBuffer:scratch.exp_count offset:0 atIndex:7]; [enc setBuffer:scratch.sorted_ts offset:0 atIndex:8];
            [enc setBuffer:scratch.moe_mid offset:0 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(use_m16 ? 16u : 32u, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:pipe.sh_down_flat_m64];
            [enc setBuffer:lw.sh_down.w offset:0 atIndex:0]; [enc setBuffer:lw.sh_down.s offset:0 atIndex:1]; [enc setBuffer:lw.sh_down.b offset:0 atIndex:2];
            [enc setBuffer:scratch.sh_mid offset:0 atIndex:3]; [enc setBuffer:scratch.sh_scale offset:0 atIndex:4];
            [enc setBuffer:scratch.moe_acc_buf() offset:0 atIndex:5]; mtl::set_const(enc, T, 6);
            [enc dispatchThreadgroups:MTLSizeMake(32, m64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    inline void encode_moe_down_stage(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw, uint32_t T) {
        if (T == 1u) {
            [enc setComputePipelineState:pipe.moe_down_epar8];
            [enc setBuffer:lw.moe_down.w offset:0 atIndex:0]; [enc setBuffer:lw.moe_down.s offset:0 atIndex:1]; [enc setBuffer:lw.moe_down.b offset:0 atIndex:2];
            [enc setBuffer:scratch.moe_mid offset:0 atIndex:3]; [enc setBuffer:scratch.topk_idx offset:0 atIndex:4]; [enc setBuffer:scratch.topk_w offset:0 atIndex:5];
            [enc setBuffer:scratch.inj_gate offset:0 atIndex:6]; [enc setBuffer:scratch.partial offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(256, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            reduce_rows(enc, T, 8);
        } else if (T <= 16u) {
            const uint32_t max_tiles = std::min(T * 8u, 256u) + (T * 8u) / 8u;
            [enc setComputePipelineState:pipe.moe_down_grp];
            [enc setBuffer:lw.moe_down.w offset:0 atIndex:0]; [enc setBuffer:lw.moe_down.s offset:0 atIndex:1]; [enc setBuffer:lw.moe_down.b offset:0 atIndex:2];
            [enc setBuffer:scratch.moe_mid offset:0 atIndex:3]; [enc setBuffer:scratch.topk_w offset:0 atIndex:4];
            [enc setBuffer:scratch.active_exps offset:0 atIndex:5]; [enc setBuffer:scratch.num_active offset:0 atIndex:6];
            [enc setBuffer:scratch.exp_offset offset:0 atIndex:7]; [enc setBuffer:scratch.exp_count offset:0 atIndex:8];
            [enc setBuffer:scratch.sorted_ts offset:0 atIndex:9]; [enc setBuffer:scratch.inj_gate offset:0 atIndex:10];
            [enc setBuffer:scratch.partial offset:0 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(128, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            reduce_rows(enc, T, 8);
        } else {
            const bool use_m16 = (T <= 512u);
            const uint32_t tile_m = use_m16 ? 16u : 32u;
            const uint32_t max_tiles = std::min(T * 8u, 256u) + (T * 8u) / tile_m;
            const uint32_t range[2] = {0u, arch::hidden_size};
            [enc setComputePipelineState:use_m16 ? pipe.moe_down_grp_m16 : pipe.moe_down_grp_m32];
            [enc setBuffer:lw.moe_down.w offset:0 atIndex:0]; [enc setBuffer:lw.moe_down.s offset:0 atIndex:1]; [enc setBuffer:lw.moe_down.b offset:0 atIndex:2];
            [enc setBuffer:scratch.moe_mid offset:0 atIndex:3]; [enc setBuffer:scratch.topk_w offset:0 atIndex:4];
            [enc setBuffer:scratch.active_exps offset:0 atIndex:5]; [enc setBuffer:scratch.num_active offset:0 atIndex:6];
            [enc setBuffer:scratch.exp_offset offset:0 atIndex:7]; [enc setBuffer:scratch.exp_count offset:0 atIndex:8];
            [enc setBuffer:scratch.sorted_ts offset:0 atIndex:9]; [enc setBuffer:scratch.partial offset:0 atIndex:10];
            [enc setBytes:range length:sizeof(range) atIndex:11];
            const uint32_t gx = use_m16 ? (arch::hidden_size / 64u) : (arch::hidden_size / 32u);
            [enc dispatchThreadgroups:MTLSizeMake(gx, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            bar(enc);

            [enc setComputePipelineState:pipe.hc_inj_flat];
            [enc setBuffer:scratch.moe_acc_buf() offset:0 atIndex:0]; [enc setBuffer:scratch.inj_gate offset:0 atIndex:1];
            [enc setBuffer:scratch.H offset:0 atIndex:2]; [enc setBuffer:scratch.partial offset:0 atIndex:3];
            [enc setBytes:range length:sizeof(range) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(arch::hidden_size / 1024u, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    inline void encode_moe(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw, uint32_t T) {
        encode_moe_router_stage(enc, lw, T);
        bar(enc);
        encode_moe_gate_up_stage(enc, lw, T);
        bar(enc);
        encode_moe_down_stage(enc, lw, T);
        bar(enc);
    }

    inline id<MTLBuffer> logits_buffer() {
        if (!scratch.logits) scratch.logits = alloc_buf(size_t(8) * arch::vocab_size * sizeof(float));
        return scratch.logits;
    }

    inline void encode_single_logits(id<MTLComputeCommandEncoder> enc, size_t offset) {
        encode_q8_g64(enc, weights.lm_head, scratch.mixed, logits_buffer(), 1, false, offset);
    }

    inline void encode_lm_head_argmax(id<MTLComputeCommandEncoder> enc, uint32_t token_offset_in_mixed,
                                      uint32_t T_out, bool want_logits = false) {
        const uint32_t V = arch::vocab_size, num_tgs = (V + 63u) / 64u;
        const size_t x_off = size_t(token_offset_in_mixed) * arch::hidden_size * sizeof(float);
        [enc setComputePipelineState:(T_out == 1 ? pipe.lm_stage1 : pipe.lm_stage1_m8)];
        [enc setBuffer:weights.lm_head.w offset:0 atIndex:0];
        [enc setBuffer:weights.lm_head.s offset:0 atIndex:1];
        [enc setBuffer:weights.lm_head.b offset:0 atIndex:2];
        [enc setBuffer:scratch.mixed offset:x_off atIndex:3];
        [enc setBuffer:scratch.lm_part_val offset:0 atIndex:4];
        [enc setBuffer:scratch.lm_part_idx offset:0 atIndex:5];
        mtl::set_const(enc, V, 6);
        mtl::set_const(enc, num_tgs, 7);
        if (T_out > 1) {
            mtl::set_const(enc, T_out, 8);
            [enc setBuffer:logits_buffer() offset:0 atIndex:9];
            mtl::set_const(enc, uint32_t(want_logits), 10);
        }
        const NSUInteger threads = T_out == 1 ? 128 : 64;
        [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        bar(enc);
        [enc setComputePipelineState:pipe.lm_stage2];
        [enc setBuffer:scratch.lm_part_val offset:0 atIndex:0]; [enc setBuffer:scratch.lm_part_idx offset:0 atIndex:1];
        [enc setBuffer:scratch.out_tok offset:0 atIndex:2]; [enc setBuffer:scratch.out_val offset:0 atIndex:3];
        mtl::set_const(enc, num_tgs, 4);
        [enc dispatchThreadgroups:MTLSizeMake(T_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        // Only the multi-row kernel produces logits during argmax.
        if (want_logits && T_out == 1) {
            bar(enc);
            encode_single_logits(enc, x_off);
        }
    }

    inline void encode_embedding(id<MTLComputeCommandEncoder> enc, uint32_t T) {
        [enc setComputePipelineState:pipe.embed];
        [enc setBuffer:weights.embed_tokens.w offset:0 atIndex:0];
        [enc setBuffer:weights.embed_tokens.s offset:0 atIndex:1];
        [enc setBuffer:weights.embed_tokens.b offset:0 atIndex:2];
        [enc setBuffer:scratch.tok_ids offset:0 atIndex:3];
        [enc setBuffer:scratch.H offset:0 atIndex:4];
        mtl::set_const(enc, T, 5);
        [enc dispatchThreads:MTLSizeMake(arch::hidden_size, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    inline void encode_hc(id<MTLComputeCommandEncoder> enc, const HyperConnWeights& hc,
                          uint32_t T, bool inject = true) {
        encode_hc_rms_g2048(enc, scratch.H, hc.hc_norm, scratch.normed, T);
        bar(enc);
        encode_hc_down_split8(enc, hc.down_inj, scratch.normed, T);
        bar(enc);
        // Intermediate layers inject the residual and emit half precision.
        // The final head reads float output without residual injection.
        const uint32_t flag = inject ? 1u : 0u;
        encode_hc_up_mix(enc, hc.up, T, flag, flag);
    }

    inline void encode_layer(id<MTLComputeCommandEncoder> enc, int i, uint32_t T, uint32_t past_len) {
        if (i == arch::ple_layer_idx) encode_ple(enc, T);
        encode_layer_body(enc, i, T, past_len, capture_dflash_active);
    }

    // Verification inspects the PLE output before running the same layer body.
    inline void encode_layer_body(id<MTLComputeCommandEncoder> enc, int i, uint32_t T,
                                  uint32_t past_len, bool capture) {
        const auto& lw = weights.layers[i];
        encode_hc(enc, lw.attn_hc, T);
        bar(enc);

        // DFlash2 reads the previous layer output alongside the attention projection.
        if (capture && i >= 20 && i <= 36 && i % 4 == 0) {
            const uint32_t slot_idx = uint32_t((i - 20) / 4);
            [enc setComputePipelineState:(T >= 17u) ? pipe.copy_mixed_f16_dflash : pipe.copy_mixed_dflash];
            [enc setBuffer:scratch.mixed offset:0 atIndex:0]; [enc setBuffer:scratch.dflash_cap offset:capture_offset atIndex:1];
            mtl::set_const(enc, slot_idx, 2); mtl::set_const(enc, T, 3);
            [enc dispatchThreads:MTLSizeMake(512, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        if (lw.is_linear) encode_deltanet(enc, lw, linear[lw.cache_index], T);
        else encode_qsa(enc, lw, current().kv[lw.cache_index], T, past_len);

        encode_hc(enc, lw.mlp_hc, T);
        bar(enc);
        encode_moe(enc, lw, T);
    }
};

} // namespace q4t
