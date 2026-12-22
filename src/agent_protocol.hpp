#pragma once

#include "engine.hpp"
#include <istream>
#include <stdexcept>

namespace q4t {

// One request per header. No options survive into the next request.
struct GenerationRequest {
    int max_tokens = 512;
    bool stop_on_eos = true;
    SamplingParams sampling;
    CacheRequest cache;
    std::vector<int> tokens;
    std::vector<VisionImageInput> images;
};

// A bad binary frame leaves the next header's byte offset unknown.
// Other request errors can be reported without closing the stream.
struct FrameError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

GenerationRequest read_agent_request(std::string first, std::istream& header,
                                     std::istream& payload, int max_seq);
std::vector<int> read_token_list(std::istream& input);

} // namespace q4t
