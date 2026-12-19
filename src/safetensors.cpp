#include "safetensors.hpp"
#include "json_mini.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

namespace q4t {

SafetensorsLoader::~SafetensorsLoader() {
    for (auto& f : files_) {
        if (f.base && f.base != MAP_FAILED) munmap(f.base, f.size);
        if (f.fd >= 0) close(f.fd);
    }
}

void SafetensorsLoader::map_file(const std::string& path, const std::string& required_prefix) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Failed to open " + path);
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        close(fd);
        throw std::runtime_error("fstat failed on " + path);
    }
    size_t sz = (size_t)st.st_size;
    // Use MAP_PRIVATE | PROT_READ (or PROT_READ|PROT_WRITE for zero-copy Metal if needed)
    void* ptr = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) {
        close(fd);
        throw std::runtime_error("mmap failed on " + path);
    }
    madvise(ptr, sz, MADV_RANDOM);

    int fidx = (int)files_.size();
    files_.push_back(MappedFile{fd, static_cast<uint8_t*>(ptr), sz, path});
    const uint8_t* base = static_cast<const uint8_t*>(ptr);

    if (sz < 8) throw std::runtime_error("Safetensors file too small: " + path);
    uint64_t hlen = 0;
    std::memcpy(&hlen, base, 8);
    if (hlen > sz - 8 || hlen > (64ULL << 20)) throw std::runtime_error("Bad header length in " + path);

    JsonValue header = JsonParser::parse(reinterpret_cast<const char*>(base + 8), (size_t)hlen);
    size_t data_base = 8 + (size_t)hlen;
    size_t data_len = sz - data_base;

    for (const auto& [k, v] : header.as_obj()) {
        if (k == "__metadata__") continue;
        if (!required_prefix.empty() && k.rfind(required_prefix, 0) != 0) continue;
        TensorInfo info;
        info.name = k;
        info.dtype = v.at("dtype").as_str();
        for (const auto& s : v.at("shape").as_arr()) info.shape.push_back(s.as_i64());
        const auto& offs = v.at("data_offsets").as_arr();
        if (offs.size() != 2) throw std::runtime_error("Bad data_offsets in " + path);
        int64_t s0 = offs[0].as_i64();
        int64_t s1 = offs[1].as_i64();
        if (s0 < 0 || s1 < s0 || (uint64_t)s1 > data_len)
            throw std::runtime_error("Tensor data_offsets out of bounds in " + path + ": " + k);
        size_t o0 = (size_t)s0;
        size_t o1 = (size_t)s1;
        info.file_idx = fidx;
        info.file_offset = data_base + o0;
        info.data = base + data_base + o0;
        info.nbytes = o1 - o0;
        tensors_.emplace(k, std::move(info));
    }
}

void SafetensorsLoader::load_single_file(const std::string& path) {
    map_file(path, "");
}

void SafetensorsLoader::load_dir(const std::string& dir, const std::string& required_prefix) {
    std::string idx_path = dir + "/model.safetensors.index.json";
    std::ifstream ifs(idx_path);
    if (!ifs) {
        // Fallback to single model.safetensors
        map_file(dir + "/model.safetensors", required_prefix);
        return;
    }
    std::stringstream ss;
    ss << ifs.rdbuf();
    JsonValue idx = JsonParser::parse(ss.str());
    const auto& wmap = idx.at("weight_map").as_obj();
    std::set<std::string> shards;
    for (const auto& [k, v] : wmap) {
        if (!required_prefix.empty() && k.rfind(required_prefix, 0) != 0) continue;
        shards.insert(v.as_str());
    }
    for (const auto& s : shards) {
        if (s.empty() || s.find('/') != std::string::npos || s.find('\\') != std::string::npos || s == "." || s == "..")
            throw std::runtime_error("Invalid safetensors shard name: " + s);
        map_file(dir + "/" + s, required_prefix);
    }
}

bool SafetensorsLoader::has(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const TensorInfo& SafetensorsLoader::get(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("Missing tensor: " + name);
    return it->second;
}

} // namespace q4t
