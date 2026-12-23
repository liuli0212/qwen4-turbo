#pragma once
#include <algorithm>
#include <cstdint>
#include <istream>
#include <memory>
#include <string>
#include <vector>

namespace q4t {

struct ImageSpan {
    uint64_t hash = 0;      // First 8 bytes of raw image SHA256 (non-zero, matches VisionImageInput::hash)
    uint32_t start = 0;     // Index of the first <|image_pad|> (tok::image_pad) token in prompt
    uint32_t grid_h = 0;    // Vision grid height (even in [2, 512], LLM tokens = (grid_h/2) * (grid_w/2))
    uint32_t grid_w = 0;    // Vision grid width (even in [2, 512])
    uint32_t _pad = 0;      // Explicit zero padding for deterministic SHA256 and memcmp

    uint32_t token_count() const { return (grid_h / 2u) * (grid_w / 2u); }
    uint32_t end() const { return start + token_count(); }
    uint32_t mrope_span() const { return std::max(grid_h / 2u, grid_w / 2u); }
    uint32_t mrope_delta() const { return token_count() - mrope_span(); }
    bool operator==(const ImageSpan&) const = default;
};
static_assert(sizeof(ImageSpan) == 24);

static constexpr uint32_t kMaxImagesPerRequest = 8;
static constexpr uint32_t kMaxVisionPatches = 32768;
static constexpr uint32_t kMaxVisionGridDim = 512;
static constexpr uint32_t kVisionPatchBytes = 768; // 16 * 16 * 3 uint8 RGB
static constexpr uint32_t kVisionBundleMagic = 0x56345132u; // "2Q4V"
static constexpr uint32_t kVisionFlagMetaOnly = 0u;
static constexpr uint32_t kVisionFlagUint8 = 1u;

constexpr bool is_valid_vision_grid(uint32_t grid_h, uint32_t grid_w) noexcept {
    return grid_h >= 2u && grid_h <= kMaxVisionGridDim && (grid_h % 2u) == 0u &&
           grid_w >= 2u && grid_w <= kMaxVisionGridDim && (grid_w % 2u) == 0u;
}

// Wire format for 2Q4V binary vision bundles written by runtime.py.
struct VisionBundleHeader {
    uint32_t magic = 0;
    uint32_t count = 0;
};
static_assert(sizeof(VisionBundleHeader) == 8);

struct VisionImageHeader {
    uint64_t hash = 0;
    uint32_t grid_t = 0;
    uint32_t grid_h = 0;
    uint32_t grid_w = 0;
    uint32_t flags = 0;
};
static_assert(sizeof(VisionImageHeader) == 24);

struct VisionImageInput {
    uint64_t hash = 0;
    uint32_t grid_t = 1;
    uint32_t grid_h = 0;
    uint32_t grid_w = 0;
    // Single-frame uint8 RGB patch pixels of length (grid_h * grid_w * kVisionPatchBytes)
    // ordered as (grid_h/2, grid_w/2, 2, 2, ps=16, ps=16, C=3).
    // Empty when sent as metadata-only (KV/LRU skip); VisionEncoder throws
    // "MISSING_IMAGE_DATA" on an LRU miss so Python can materialize and retry.
    std::vector<uint8_t> patches_u8;

    bool has_patches() const { return !patches_u8.empty(); }
    uint32_t num_llm_tokens() const { return grid_t * (grid_h / 2u) * (grid_w / 2u); }
};

// Loads binary vision bundle written by runtime.py ("2Q4V" magic).
// Throws FrameError (from agent_protocol.hpp) on malformed or truncated frames.
std::vector<VisionImageInput> load_vision_bundle(std::istream& in);

class VisionEncoder {
public:
    VisionEncoder();
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    // Lazy-initializes vision_tower.* (~0.89 GB BF16) onto the shared Metal device.
    void ensure_loaded(void* mtl_device, void* mtl_queue,
                       const std::string& model_dir, const std::string& vision_shader_path);

    // Encodes `img` to [num_llm_tokens(), 2048] FP32 embeddings (with in-RAM LRU feature cache!).
    const std::vector<float>& encode_image(const VisionImageInput& img, bool* cache_hit = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace q4t
