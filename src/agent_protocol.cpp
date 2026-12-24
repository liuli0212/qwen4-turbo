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

bool parse_hold_list(std::string_view s, std::vector<uint64_t>& out) {
    out.clear();
    if (s.empty()) return false;
    size_t start = 0;
    while (true) {
        const size_t comma = s.find(',', start);
        const std::string_view item = (comma == std::string_view::npos)
            ? s.substr(start)
            : s.substr(start, comma - start);
        uint64_t id = 0;
        if (!parse_strict_int(item, id) || id == 0) return false;
        if (out.size() >= slot::count) return false;
        if (std::find(out.begin(), out.end(), id) != out.end()) return false;
        out.push_back(id);
        if (comma == std::string_view::npos) return true;
        start = comma + 1;
    }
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

// Mirror Job.write_frame in runtime.py. The legacy line protocol omits S
// and carries only an output limit and an EOS flag before the token list.
static void read_options(std::string tok, std::istream& input, int max_seq, GenerationRequest& req) {
    auto& cache = req.cache;
    if (tok == "TRANSIENT") {
        cache.transient = true;
        if (!(input >> tok)) throw std::invalid_argument("Missing transient request");
    }

    auto read_boundary = [&](const char* keyword, int& out_value, const char* error_msg) {
        if (tok != keyword) return;
        if (!(input >> out_value) || out_value <= 0 || out_value >= max_seq || !(input >> tok))
            throw std::invalid_argument(error_msg);
    };
    read_boundary("BASE", cache.original_length, "Invalid original prompt length");
    read_boundary("ANCHOR", cache.boundary, "Invalid prompt boundary");

    bool expect_sampling = false;
    if (tok == "JOB") {
        std::string id_str;
        if (!(input >> id_str) || !parse_strict_int(id_str, cache.job_id) || cache.job_id == 0 ||
            !(input >> tok))
            throw std::invalid_argument("Invalid job id");
        expect_sampling = true;
    }
    if (tok == "HOLD") {
        std::string list_str;
        if (!(input >> list_str) || !parse_hold_list(list_str, cache.held_job_ids) ||
            (cache.job_id != 0 && cache.holds(cache.job_id)) || !(input >> tok))
            throw std::invalid_argument("Invalid hold list");
        expect_sampling = true;
    }
    if (expect_sampling && tok != "S")
        throw std::invalid_argument("Expected sampling params");

    if (tok != "S") {
        if (!parse_strict_int(tok, req.max_tokens))
            throw std::invalid_argument("Invalid output limit");
        if (!(input >> req.stop_on_eos)) throw std::invalid_argument("Expected limit and EOS flag");
        return;
    }

    auto& sampling = req.sampling;
    std::string seed;
    if (!(input >> req.max_tokens >> req.stop_on_eos >> sampling.temperature
                >> sampling.top_p >> sampling.top_k >> seed))
        throw std::invalid_argument("Expected sampling params");
    if (seed == "-1" || seed == "none") return;
    if (!parse_strict_int(seed, sampling.seed))
        throw std::invalid_argument("Invalid seed");
    sampling.has_seed = true;
}

GenerationRequest read_agent_request(std::string first, std::istream& header,
                                     std::istream& payload, int max_seq) {
    GenerationRequest req;
    read_options(std::move(first), header, max_seq, req);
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
