#include "agent_protocol.hpp"

namespace q4t {

std::vector<int> read_token_list(std::istream& input) {
    std::vector<int> tokens;
    int token;
    while (input >> token) tokens.push_back(token);
    if (!input.eof()) throw std::invalid_argument("Malformed token list");
    return tokens;
}

std::vector<VisionImageInput> load_vision_bundle(std::istream& in) {
    size_t total = 0;
    uint32_t magic = 0, count = 0;
    in.read(reinterpret_cast<char*>(&magic), 4);
    in.read(reinterpret_cast<char*>(&count), 4);
    if (!in || magic != kVisionBundleMagic || count > kMaxImagesPerRequest)
        throw FrameError("Invalid vision bundle header");
    std::vector<VisionImageInput> images(count);
    for (auto& img : images) {
        uint32_t flags = 0;
        in.read(reinterpret_cast<char*>(&img.hash), 8);
        in.read(reinterpret_cast<char*>(&img.grid_t), 4);
        in.read(reinterpret_cast<char*>(&img.grid_h), 4);
        in.read(reinterpret_cast<char*>(&img.grid_w), 4);
        in.read(reinterpret_cast<char*>(&flags), 4);
        if (!in || !img.hash || img.grid_t != 1 ||
            !img.grid_h || img.grid_h > 512 || img.grid_h % 2 ||
            !img.grid_w || img.grid_w > 512 || img.grid_w % 2)
            throw FrameError("Invalid vision grid dimensions");
        if (flags != kVisionFlagMetaOnly && flags != kVisionFlagUint8)
            throw FrameError("Invalid vision image flags");

        const size_t patches = size_t(img.grid_h) * img.grid_w;
        total += patches;
        if (total > kMaxVisionPatches) throw FrameError("Invalid vision grid dimensions");
        if (flags == kVisionFlagUint8) {
            img.patches_u8.resize(patches * 768u);
            in.read(reinterpret_cast<char*>(img.patches_u8.data()), img.patches_u8.size());
            if (!in) throw FrameError("Truncated vision patch data");
        }
    }
    return images;
}

// Mirror Job.write_frame in runtime.py. The legacy line protocol omits S
// and carries only an output limit and an EOS flag before the token list.
static void read_options(std::string first, std::istream& input, int max_seq, GenerationRequest& req) {
    auto& cache = req.cache;
    cache.transient = first == "TRANSIENT";
    if (cache.transient && !(input >> first))
        throw std::invalid_argument("Missing transient request");

    auto boundary = [&](const char* name, int& value, const char* error) {
        if (first == name && (!(input >> value >> first) || value <= 0 || value >= max_seq))
            throw std::invalid_argument(error);
    };
    boundary("BASE", cache.original_length, "Invalid original prompt length");
    boundary("ANCHOR", cache.boundary, "Invalid prompt boundary");
    if (first == "R") {
        if (!(input >> cache.reserved_slot >> first) || first != "S" ||
            !slot::is_valid(cache.reserved_slot))
            throw std::invalid_argument("Invalid slot request");
    } else if (first == "PIN") {
        int mask = -1;
        if (!(input >> mask >> first) || first != "S" ||
            mask < 0 || mask > int(slot::all_slots_mask))
            throw std::invalid_argument("Invalid pin mask");
        cache.pinned_mask = uint32_t(mask);
    }

    if (first != "S") {
        req.max_tokens = std::stoi(first);
        if (!(input >> req.stop_on_eos)) throw std::invalid_argument("Expected limit and EOS flag");
        return;
    }

    auto& sampling = req.sampling;
    std::string seed;
    if (!(input >> req.max_tokens >> req.stop_on_eos >> sampling.temperature
                >> sampling.top_p >> sampling.top_k >> seed))
        throw std::invalid_argument("Expected sampling params");
    if (seed == "-1" || seed == "none") return;
    if (seed[0] == '-') throw std::invalid_argument("Invalid seed");
    size_t parsed = 0;
    sampling.seed = std::stoull(seed, &parsed, 10);
    if (parsed != seed.size()) throw std::invalid_argument("Invalid seed");
    sampling.has_seed = true;
}

GenerationRequest read_agent_request(std::string first, std::istream& header,
                                     std::istream& payload, int max_seq) {
    GenerationRequest req;
    read_options(first, header, max_seq, req);
    if ((header >> std::ws).peek() != '@') {
        req.tokens = read_token_list(header);
        return req;
    }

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
