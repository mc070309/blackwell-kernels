#pragma once

#include "blackwell/common.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace blackwell {

struct SafetensorInfo {
    std::string          name;
    std::string          dtype; // "BF16", "F16", "F32"
    std::vector<int64_t> shape;
    uint64_t             data_begin = 0;
    uint64_t             data_end   = 0;
    uint64_t             n_elems    = 0;
};

// Zero-dependency C++20 Safetensors reader (direct binary read for BF16/F16/F32).
class SafetensorsFile {
public:
    explicit SafetensorsFile(const std::string& path);

    bool                  has_tensor(const std::string& name) const;
    const SafetensorInfo& tensor_info(const std::string& name) const;
    std::vector<bf16>     read_bf16(const std::string& name) const;
    std::vector<float>    read_f32(const std::string& name) const;
    size_t                tensor_count() const noexcept { return tensors_.size(); }

private:
    std::string                                     path_;
    uint64_t                                        data_base_ = 0;
    std::unordered_map<std::string, SafetensorInfo> tensors_;
};

} // namespace blackwell
