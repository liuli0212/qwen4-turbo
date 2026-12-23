#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace q4t {
// Cold-only, optional. The last several thousand tokens stay BF16. Keep
// indexer features and recurrent snapshots exact. Group size = 64 channels.
struct ColdKV {
    std::vector<int8_t> codes;
    std::vector<float> scales;
    std::vector<uint16_t> tail;
    static constexpr size_t group=64;
    static float decode(uint16_t w) { return std::bit_cast<float>(uint32_t(w)<<16); }
    static uint16_t encode(float value) {
        uint32_t bits=std::bit_cast<uint32_t>(value);
        return uint16_t((bits+0x7fffu+((bits>>16)&1u))>>16);
    }
    void pack(const uint16_t* src,size_t old,size_t total) {
        if (old>total || old%group) throw std::invalid_argument("Invalid cold KV length");
        codes.resize(old);
        scales.resize(old/group);
        tail.assign(src+old,src+total);
        for (size_t i=0;i<old;i+=group) {
            uint16_t peak=0;
            for (size_t j=0;j<group;j++) peak=std::max(peak,uint16_t(src[i+j]&0x7fff));
            if (peak>=0x7f80) throw std::invalid_argument("Invalid cache value");
            float scale=decode(peak)/127.f;
            scales[i/group]=scale;
            float inv=scale>1.e-35f ? 1.f/scale : 0.f;
            for (size_t j=0;j<group;j++)
                codes[i+j]=int8_t(std::nearbyint(decode(src[i+j])*inv));
        }
    }
    // Unpacks INT8 + BF16 tail into dst and releases the packed storage.
    void unpack_and_clear(uint16_t* dst,size_t capacity) {
        if (codes.size()+tail.size()>capacity) throw std::logic_error("Cold KV overflow");
        for (size_t i=0;i<codes.size();i+=group)
            for (size_t j=0;j<group;++j) dst[i+j]=encode(codes[i+j]*scales[i/group]);
        std::copy(tail.begin(),tail.end(),dst+codes.size());
        *this=ColdKV{};
    }
};
} // namespace q4t
