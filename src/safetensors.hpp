#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4t {

struct TensorInfo {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
    int file_idx = -1;
    size_t file_offset = 0;
};

struct MappedFile {
    int fd = -1;
    uint8_t* base = nullptr;
    size_t size = 0;
    std::string path;
};

class SafetensorsLoader {
public:
    SafetensorsLoader() = default;
    ~SafetensorsLoader();
    SafetensorsLoader(const SafetensorsLoader&) = delete;
    SafetensorsLoader& operator=(const SafetensorsLoader&) = delete;

    // Load a sharded model directory (reads model.safetensors.index.json) or single file
    void load_dir(const std::string& dir, const std::string& required_prefix = "");
    void load_single_file(const std::string& path);

    bool has(const std::string& name) const;
    const TensorInfo& get(const std::string& name) const;
    const std::vector<MappedFile>& files() const { return files_; }

private:
    void map_file(const std::string& path, const std::string& required_prefix);
    std::vector<MappedFile> files_;
    std::unordered_map<std::string, TensorInfo> tensors_;
};

} // namespace q4t
