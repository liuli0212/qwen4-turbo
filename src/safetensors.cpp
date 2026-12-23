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
#include <utility>

namespace q4t {

MappedFile::~MappedFile() { reset(); }

MappedFile::MappedFile(MappedFile&& other) noexcept
    : fd(std::exchange(other.fd, -1)),
      base(std::exchange(other.base, nullptr)),
      size(std::exchange(other.size, 0)),
      path(std::move(other.path)) {}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        reset();
        fd = std::exchange(other.fd, -1);
        base = std::exchange(other.base, nullptr);
        size = std::exchange(other.size, 0);
        path = std::move(other.path);
    }
    return *this;
}

void MappedFile::reset() noexcept {
    if (base && base != MAP_FAILED) munmap(base, size);
    base = nullptr;
    size = 0;
    if (fd >= 0) close(fd);
    fd = -1;
}

void SafetensorsLoader::map_file(const std::string& path, const std::string& required_prefix) {
    struct ScopedFd {
        int fd = -1;
        ~ScopedFd() { if (fd >= 0) close(fd); }
        int release() noexcept { return std::exchange(fd, -1); }
    } sfd{open(path.c_str(), O_RDONLY)};
    if (sfd.fd < 0) throw std::runtime_error("Failed to open " + path);

    struct stat st{};
    if (fstat(sfd.fd, &st) != 0) throw std::runtime_error("fstat failed on " + path);
    if (st.st_size < 8) throw std::runtime_error("Safetensors file too small: " + path);
    const size_t sz = static_cast<size_t>(st.st_size);

    void* ptr = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, sfd.fd, 0);
    if (ptr == MAP_FAILED) throw std::runtime_error("mmap failed on " + path);
    madvise(ptr, sz, MADV_RANDOM);

    MappedFile mapped(sfd.release(), static_cast<uint8_t*>(ptr), sz, path);
    const uint8_t* base = mapped.base;

    uint64_t hlen = 0;
    std::memcpy(&hlen, base, 8);
    if (hlen > sz - 8 || hlen > (64ULL << 20)) throw std::runtime_error("Bad header length in " + path);

    JsonValue header = JsonParser::parse(reinterpret_cast<const char*>(base + 8), static_cast<size_t>(hlen));
    const size_t data_base = 8 + static_cast<size_t>(hlen);
    const size_t data_len = sz - data_base;

    const int fidx = static_cast<int>(files_.size());
    files_.push_back(std::move(mapped));

    for (const auto& [k, v] : header.as_obj()) {
        if (k == "__metadata__") continue;
        if (!required_prefix.empty() && k.rfind(required_prefix, 0) != 0) continue;
        TensorInfo info;
        info.name = k;
        info.dtype = v.at("dtype").as_str();
        for (const auto& s : v.at("shape").as_arr()) info.shape.push_back(s.as_i64());
        const auto& offs = v.at("data_offsets").as_arr();
        if (offs.size() != 2) throw std::runtime_error("Bad data_offsets in " + path);
        const int64_t s0 = offs[0].as_i64();
        const int64_t s1 = offs[1].as_i64();
        if (s0 < 0 || s1 < s0 || static_cast<uint64_t>(s1) > data_len)
            throw std::runtime_error("Tensor data_offsets out of bounds in " + path + ": " + k);
        const size_t o0 = static_cast<size_t>(s0);
        const size_t o1 = static_cast<size_t>(s1);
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
    const std::string idx_path = dir + "/model.safetensors.index.json";
    std::ifstream ifs(idx_path);
    if (!ifs) {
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
