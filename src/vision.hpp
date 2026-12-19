#pragma once
#include <istream>
#include <cstdint>
#include <string>
#include <vector>

namespace q4t {

struct VisionImageInput {
    uint64_t hash = 0;
    uint32_t grid_t = 1;
    uint32_t grid_h = 0;
    uint32_t grid_w = 0;
    // Normalized float32 patch pixels of length (grid_t * grid_h * grid_w * 1536)
    // ordered as (grid_t, grid_h/2, grid_w/2, 2, 2, tps=2, ps=16, ps=16, C=3).
    std::vector<float> patches;

    uint32_t num_llm_tokens() const { return grid_t * (grid_h / 2u) * (grid_w / 2u); }
};

// Loads binary vision bundle written by agent_api.py ("1Q4V" magic).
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
    const std::vector<float>& encode_image(const VisionImageInput& img);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace q4t
