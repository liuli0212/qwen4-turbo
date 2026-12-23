#pragma once
#include "special_tokens.hpp"
#include <cstddef>
#include <cstdint>

namespace q4t::arch {

// Qwen4-35B-A3B backbone dimensions
inline constexpr int num_layers = 40;
inline constexpr float rms_norm_eps = 1e-6f;
inline constexpr uint32_t num_linear_layers = 30;
inline constexpr uint32_t num_qsa_layers = 10;
inline constexpr uint32_t hidden_size = 2048;
inline constexpr uint32_t hc_streams = 4;
inline constexpr uint32_t hc_hidden = hc_streams * hidden_size; // 8192
inline constexpr uint32_t hc_lowrank = 256;
inline constexpr uint32_t num_experts = 256;
inline constexpr uint32_t top_k = 8;
inline constexpr uint32_t moe_inter = 512;
inline constexpr uint32_t shared_inter = 512;
inline constexpr uint32_t vocab_size = tok::vocab_size;

// DeltaNet recurrent dimensions
inline constexpr uint32_t lin_k_heads = 16;
inline constexpr uint32_t lin_v_heads = 32;
inline constexpr uint32_t lin_head_dim = 128;
inline constexpr uint32_t lin_conv_channels = 8192; // Q(2048)+K(2048)+V(4096)
inline constexpr uint32_t lin_conv_hist = 3;
inline constexpr uint32_t lin_qkvzab_dim = 12352;
inline constexpr uint32_t lin_out_dim = 4096;

// QSA sparse attention dimensions
inline constexpr uint32_t qsa_q_heads = 16;
inline constexpr uint32_t qsa_kv_heads = 2;
inline constexpr uint32_t qsa_head_dim = 256;
inline constexpr uint32_t qsa_page_tokens = 256;
inline constexpr uint32_t qsa_qkv_proj_dim = 9856;
inline constexpr uint32_t qsa_idx_heads = 4;
inline constexpr uint32_t qsa_idx_head_dim = 128;

// PLE dimensions
inline constexpr int ple_layer_idx = 1;
inline constexpr uint32_t ple_conv_hist_rows = 9;
inline constexpr uint32_t ple_conv_channels = 8192;

// DFlash2 draft model dimensions & GPU ABI
inline constexpr uint32_t df_num_layers = 5;
inline constexpr uint32_t df_num_taps = 5;
inline constexpr uint32_t df_tap_dim = df_num_taps * hidden_size; // 10240
inline constexpr uint32_t df_block_size = 8;
inline constexpr uint32_t df_proposals = df_block_size - 1;
inline constexpr uint32_t df_selector_rank = 256;
inline constexpr uint32_t df_kv_heads = 2;
inline constexpr uint32_t df_head_dim = 128;
inline constexpr uint32_t df_mlp_inter = 6144;

// GPU <-> CPU ABI for df_candidate_selector out_draft buffer (64 bytes).
struct DraftOutput {
    int32_t tokens[df_block_size]; // [0..6] proposed tokens ([7] unused)
    float costs[df_block_size];    // [0..6] conditional NLL over top-16 ([7] unused)
};
static_assert(sizeof(DraftOutput) == 64);

// Vision encoder (ViT + 2x2 PatchMerger) dimensions
inline constexpr uint32_t vis_num_blocks = 27;
inline constexpr uint32_t vis_patch_in_dim = 1536; // 2 frames * 16 * 16 * 3
inline constexpr uint32_t vis_hidden = 1152;
inline constexpr uint32_t vis_qkv_dim = 3456;
inline constexpr uint32_t vis_mlp_dim = 4304;
inline constexpr uint32_t vis_merger_dim = 4608;   // 4 * 1152
inline constexpr uint32_t vis_out_dim = hidden_size;
inline constexpr uint32_t vis_pos_grid = 48;       // sqrt(2304)
inline constexpr size_t   vis_lru_capacity = 8;

static_assert(vis_mlp_dim >= vis_merger_dim / 4,
              "mlp_buf [cap, 4304] must accommodate merger_fc1 [cap/4, 4608]");

} // namespace q4t::arch
