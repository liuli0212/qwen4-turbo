// Run from the repository root with the model directory as the only argument.
#import <Metal/Metal.h>
#include "vision.hpp"
#include <cassert>
#include <random>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        auto queue = [dev newCommandQueue];
        q4t::VisionEncoder encoder;
        encoder.ensure_loaded((__bridge void*)dev, (__bridge void*)queue, argv[1], "shaders/vision.metal");

        // Force a frame boundary inside a threadgroup and a partial final group.
        std::mt19937 rng(1234);
        for (auto [h, w] : {std::pair{2u, 2u}, {2u, 6u}, {6u, 6u}, {8u, 8u}}) {
            q4t::VisionImageInput frame, batch;
            frame.grid_h = batch.grid_h = h;
            frame.grid_w = batch.grid_w = w;
            batch.grid_t = 2;
            frame.patches_u8.resize(h * w * q4t::kVisionPatchBytes);
            std::vector<float> expected;
            for (unsigned i = 0; i < batch.grid_t; ++i) {
                for (auto& pixel : frame.patches_u8) pixel = rng() >> 24;
                batch.patches_u8.insert(batch.patches_u8.end(), frame.patches_u8.begin(), frame.patches_u8.end());
                const auto& features = encoder.encode_image(frame);
                assert(!features.empty());
                expected.insert(expected.end(), features.begin(), features.end());
            }
            assert(encoder.encode_image(batch) == expected);
        }
    }
}
