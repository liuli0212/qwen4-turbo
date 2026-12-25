#include "../src/agent_protocol.hpp"
#include <cassert>
#include <cstdio>
#include <sstream>

using namespace q4t;

static GenerationRequest read(std::string line, std::string data = {}) {
    std::istringstream header(line), payload(data);
    return read_agent_request(header, payload, 65536);
}

int main() {
    const uint32_t payload[] = {11, 12, 13, 14, kVisionBundleMagic, 0};
    std::string data(reinterpret_cast<const char*>(payload), sizeof(payload));
    auto request = read("1 2 8 1 0.5 0.9 10 0 @4", data);
    assert(request.tokens == std::vector<int>({11, 12, 13, 14}));
    assert(request.cache.transient && request.cache.boundary == 2);
    assert(request.sampling.has_seed && request.sampling.seed == 0);
    assert(request.max_tokens == 8 && request.stop_on_eos && request.images.empty());

    // One token, one uint8 single-frame image: hash=42, 1 x 2 x 2, flags=1, 4*768 uint8 bytes.
    const uint32_t frame[] = {17, kVisionBundleMagic, 1, 42, 0, 1, 2, 2, kVisionFlagUint8};
    std::string image(reinterpret_cast<const char*>(frame), sizeof(frame));
    const std::vector<uint8_t> patches(4 * 768, 128u);
    image.append(reinterpret_cast<const char*>(patches.data()), patches.size());
    const auto visual = read("0 0 4 0 0 1 0 -1 @1", image);
    assert(visual.images.size() == 1 && visual.images[0].hash == 42);
    assert(visual.images[0].num_llm_tokens() == 1 && visual.images[0].patches_u8 == patches);
    image.pop_back();
    try {
        read("0 0 4 0 0 1 0 -1 @1", image);
        assert(false);
    } catch (const FrameError&) {}

    // Metadata-only image (flags=0, 0 payload bytes) + 8 x 64x64 (= 32768 patches) accepted.
    {
        std::string meta_frame;
        const uint32_t hdr[] = {17, kVisionBundleMagic, 8};
        meta_frame.append(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t entry[] = {100 + i, 0, 1, 64, 64, kVisionFlagMetaOnly};
            meta_frame.append(reinterpret_cast<const char*>(entry), sizeof(entry));
        }
        const auto mreq = read("0 0 4 0 0 1 0 -1 @1", meta_frame);
        assert(mreq.images.size() == 8);
        for (uint32_t i = 0; i < 8; ++i) {
            assert(mreq.images[i].hash == 100 + i && mreq.images[i].patches_u8.empty());
        }
    }

    // Invalid flags (=2), legacy 1Q4V magic, and patch budget > 32768 must fail with FrameError.
    {
        const uint32_t bad_flag[] = {17, kVisionBundleMagic, 1, 42, 0, 1, 2, 2, 2};
        try {
            read("0 0 4 0 0 1 0 -1 @1", std::string(reinterpret_cast<const char*>(bad_flag), sizeof(bad_flag)));
            assert(false);
        } catch (const FrameError&) {}

        const uint32_t old_magic[] = {17, 0x56345131u, 0};
        try {
            read("0 0 4 0 0 1 0 -1 @1", std::string(reinterpret_cast<const char*>(old_magic), sizeof(old_magic)));
            assert(false);
        } catch (const FrameError&) {}

        std::string over_budget;
        const uint32_t hdr[] = {17, kVisionBundleMagic, 8};
        over_budget.append(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t entry[] = {200 + i, 0, 1, 66, 64, kVisionFlagMetaOnly}; // 8 * 4224 > 32768
            over_budget.append(reinterpret_cast<const char*>(entry), sizeof(entry));
        }
        try {
            read("0 0 4 0 0 1 0 -1 @1", over_budget);
            assert(false);
        } catch (const FrameError&) {}
    }

    for (auto text : {"0 0 4 0 0 1 0 -1 @0", "0 0 4 0 0 1 0 -1 @65537", "0 0 4 0 0 1 0 -1 @4 more", "0 0 4 0 0 1 0 -1 @7", "0 0 4 0 0 1 0 -1 @3", "0 0 4 0 0 1 0 -1 @5"}) {
        try {
            read(text, data);
            assert(false);
        } catch (const FrameError&) {}
    }
    std::puts("Request headers, sampling options, binary framing and error isolation passed");
}
