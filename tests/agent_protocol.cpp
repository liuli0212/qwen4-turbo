#include "../src/agent_protocol.hpp"
#include <cassert>
#include <cstdio>
#include <sstream>

using namespace q4t;

static GenerationRequest read(std::string line, std::string data = {}) {
    std::istringstream header(line), payload(data);
    std::string first;
    header >> first;
    return read_agent_request(first, header, payload, 65536);
}

int main() {
    const uint32_t payload[] = {11, 12, 13, 14, kVisionBundleMagic, 0};
    std::string data(reinterpret_cast<const char*>(payload), sizeof(payload));
    auto request = read("TRANSIENT BASE 3 ANCHOR 2 JOB 9 HOLD 3,7 S 8 1 0.5 0.9 10 0 @4", data);
    assert(request.tokens == std::vector<int>({11, 12, 13, 14}));
    assert(request.cache.transient && request.cache.original_length == 3);
    assert(request.cache.boundary == 2 && request.cache.job_id == 9);
    assert(request.cache.held_job_ids == (std::vector<uint64_t>{3, 7}));
    assert(request.sampling.has_seed && request.sampling.seed == 0);
    assert(request.max_tokens == 8 && request.stop_on_eos && request.images.empty());

    // One token, one uint8 single-frame image: hash=42, 1 x 2 x 2, flags=1, 4*768 uint8 bytes.
    const uint32_t frame[] = {17, kVisionBundleMagic, 1, 42, 0, 1, 2, 2, kVisionFlagUint8};
    std::string image(reinterpret_cast<const char*>(frame), sizeof(frame));
    const std::vector<uint8_t> patches(4 * 768, 128u);
    image.append(reinterpret_cast<const char*>(patches.data()), patches.size());
    const auto visual = read("4 0 @1", image);
    assert(visual.images.size() == 1 && visual.images[0].hash == 42);
    assert(visual.images[0].num_llm_tokens() == 1 && visual.images[0].patches_u8 == patches);
    image.pop_back();
    try {
        read("4 0 @1", image);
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
        const auto mreq = read("4 0 @1", meta_frame);
        assert(mreq.images.size() == 8);
        for (uint32_t i = 0; i < 8; ++i) {
            assert(mreq.images[i].hash == 100 + i && mreq.images[i].patches_u8.empty());
        }
    }

    // Invalid flags (=2), legacy 1Q4V magic, and patch budget > 32768 must fail with FrameError.
    {
        const uint32_t bad_flag[] = {17, kVisionBundleMagic, 1, 42, 0, 1, 2, 2, 2};
        try {
            read("4 0 @1", std::string(reinterpret_cast<const char*>(bad_flag), sizeof(bad_flag)));
            assert(false);
        } catch (const FrameError&) {}

        const uint32_t old_magic[] = {17, 0x56345131u, 0};
        try {
            read("4 0 @1", std::string(reinterpret_cast<const char*>(old_magic), sizeof(old_magic)));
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
            read("4 0 @1", over_budget);
            assert(false);
        } catch (const FrameError&) {}
    }

    {
        auto job_only = read("JOB 42 S 8 1 0 1 0 -1 @4", data);
        assert(job_only.cache.job_id == 42 && job_only.cache.held_job_ids.empty());
        auto hold_only = read("HOLD 1,2,3 S 8 1 0 1 0 -1 @4", data);
        assert(hold_only.cache.job_id == 0);
        assert(hold_only.cache.held_job_ids == (std::vector<uint64_t>{1, 2, 3}));
    }

    for (const auto& text : {"JOB 0 S 4 1 0 1 0 -1 7",
                             "JOB -1 S 4 1 0 1 0 -1 7",
                             "JOB 1 4 0 7",
                             "HOLD 0 S 4 1 0 1 0 -1 7",
                             "HOLD 1,1 S 4 1 0 1 0 -1 7",
                             "HOLD 1,,2 S 4 1 0 1 0 -1 7",
                             "HOLD 1,2,3,4 S 4 1 0 1 0 -1 7",
                             "JOB 5 HOLD 5 S 4 1 0 1 0 -1 7",
                             "HOLD 1 4 0 7",
                             "R 0 S 4 1 0 1 0 -1 7",
                             "PIN 1 S 4 1 0 1 0 -1 7",
                             "BASE 0 4 0 7", "JOB 2 S invalid",
                             "S 4 0 0 1 0 -2 7", "4 0 7 junk"}) {
        try {
            read(text);
            assert(false);
        } catch (const std::invalid_argument&) {}
    }
    auto legacy = read("4 0 7 8");
    assert(!legacy.stop_on_eos && legacy.cache.job_id == 0 && legacy.cache.held_job_ids.empty() && !legacy.cache.transient);
    assert(!legacy.sampling.has_seed && legacy.tokens == std::vector<int>({7, 8}));
    assert(!read("S 4 0 0 1 0 none 7").sampling.has_seed);
    for (auto text : {"4 0 @0", "4 0 @65537", "4 0 @4 more", "4 0 @7", "4 0 @3", "4 0 @5"}) {
        try {
            read(text, data);
            assert(false);
        } catch (const FrameError&) {}
    }
    std::puts("Request headers, resume metadata, binary framing and error isolation passed");
}
