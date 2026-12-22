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
    const uint32_t payload[] = {11, 12, 13, 14, 0x56345131, 0};
    std::string data(reinterpret_cast<const char*>(payload), sizeof(payload));
    auto request = read("TRANSIENT BASE 3 ANCHOR 2 R 1 S 8 1 0.5 0.9 10 0 @4", data);
    assert(request.tokens == std::vector<int>({11, 12, 13, 14}));
    assert(request.cache.transient && request.cache.original_length == 3);
    assert(request.cache.boundary == 2 && request.cache.reserved_slot == 1);
    assert(request.sampling.has_seed && request.sampling.seed == 0);
    assert(request.max_tokens == 8 && request.stop_on_eos && request.images.empty());

    // One token, one image, a 64-bit hash, then a 1 x 2 x 2 patch grid.
    const uint32_t frame[] = {17, 0x56345131, 1, 42, 0, 1, 2, 2};
    std::string image(reinterpret_cast<const char*>(frame), sizeof(frame));
    const std::vector<float> patches(4 * 1536, 0.5f);
    image.append(reinterpret_cast<const char*>(patches.data()), patches.size() * sizeof(float));
    const auto visual = read("4 0 @1", image);
    assert(visual.images.size() == 1 && visual.images[0].hash == 42);
    assert(visual.images[0].num_llm_tokens() == 1 && visual.images[0].patches == patches);
    image.pop_back();
    try {
        read("4 0 @1", image);
        assert(false);
    } catch (const FrameError&) {}

    for (int mask = 0; mask <= 7; ++mask) {
        auto pinned = read("PIN " + std::to_string(mask) + " S 8 1 0 1 0 -1 @4", data);
        assert(pinned.cache.pinned_mask == uint32_t(mask) && pinned.cache.reserved_slot == -1);
    }

    for (const auto& text : {"R 3 S 4 1 0 1 0 -1 7", "PIN -1 S 4 1 0 1 0 -1 7",
                             "PIN 8 S 4 1 0 1 0 -1 7", "PIN 1 4 0 7",
                             "R 0 PIN 1 S 4 1 0 1 0 -1 7",
                             "BASE 0 4 0 7", "R 0 S invalid",
                             "S 4 0 0 1 0 -2 7", "4 0 7 junk"}) {
        try {
            read(text);
            assert(false);
        } catch (const std::invalid_argument&) {}
    }
    auto legacy = read("4 0 7 8");
    assert(!legacy.stop_on_eos && legacy.cache.reserved_slot == -1 && !legacy.cache.transient);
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
