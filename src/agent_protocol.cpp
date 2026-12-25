#include "agent_protocol.hpp"
#include <algorithm>
#include <charconv>
#include <string_view>

namespace q4t {

namespace {

template <typename Int>
bool parse_strict_int(std::string_view s, Int& out) noexcept {
    if (s.empty()) return false;
    const char* end = s.data() + s.size();
    auto res = std::from_chars(s.data(), end, out, 10);
    return res.ec == std::errc{} && res.ptr == end;
}

} // namespace

std::vector<int> read_token_list(std::istream& input) {
    std::vector<int> tokens;
    int token;
    while (input >> token) tokens.push_back(token);
    if (!input.eof()) throw std::invalid_argument("Malformed token list");
    return tokens;
}

std::vector<VisionImageInput> load_vision_bundle(std::istream& in) {
    VisionBundleHeader bh{};
    in.read(reinterpret_cast<char*>(&bh), sizeof(bh));
    if (!in || bh.magic != kVisionBundleMagic || bh.count > kMaxImagesPerRequest)
        throw FrameError("Invalid vision bundle header");

    size_t total = 0;
    std::vector<VisionImageInput> images(bh.count);
    for (auto& img : images) {
        VisionImageHeader ih{};
        in.read(reinterpret_cast<char*>(&ih), sizeof(ih));
        if (!in || !ih.hash || ih.grid_t != 1u || !is_valid_vision_grid(ih.grid_h, ih.grid_w))
            throw FrameError("Invalid vision grid dimensions");
        if (ih.flags != kVisionFlagMetaOnly && ih.flags != kVisionFlagUint8)
            throw FrameError("Invalid vision image flags");

        img.hash = ih.hash;
        img.grid_t = ih.grid_t;
        img.grid_h = ih.grid_h;
        img.grid_w = ih.grid_w;

        const size_t patches = size_t(img.grid_h) * img.grid_w;
        total += patches;
        if (total > kMaxVisionPatches) throw FrameError("Invalid vision grid dimensions");
        if (ih.flags == kVisionFlagUint8) {
            img.patches_u8.resize(patches * kVisionPatchBytes);
            in.read(reinterpret_cast<char*>(img.patches_u8.data()), img.patches_u8.size());
            if (!in) throw FrameError("Truncated vision patch data");
        }
    }
    return images;
}

// OPEN transient anchor max_tokens stop_on_eos temperature top_p top_k seed @count
GenerationRequest read_agent_request(std::istream& header, std::istream& payload, int max_seq) {
    GenerationRequest req;
    if (!(header >> req.cache.transient >> req.cache.boundary))
        throw FrameError("Invalid OPEN header");
    auto& sampling = req.sampling;
    std::string seed;
    if (!(header >> req.max_tokens >> req.stop_on_eos >> sampling.temperature
                >> sampling.top_p >> sampling.top_k >> seed))
        throw FrameError("Expected sampling params");
    sampling.has_seed = seed != "-1";
    if (sampling.has_seed && !parse_strict_int(seed, sampling.seed))
        throw FrameError("Invalid seed");
    if ((header >> std::ws).peek() != '@') throw FrameError("Missing token payload");

    // Binary requests carry exactly count int32 tokens and one image bundle.
    static_assert(sizeof(int) == 4);
    header.get();
    int count;
    if (!(header >> count) || count < 1 || count > max_seq || !header.eof())
        throw FrameError("Bad binary frame length");
    req.tokens.resize(count);
    if (!payload.read(reinterpret_cast<char*>(req.tokens.data()), count * sizeof(int)))
        throw FrameError("Truncated binary frame");
    req.images = load_vision_bundle(payload);
    return req;
}

} // namespace q4t
