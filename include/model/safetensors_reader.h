#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mytrue_vllm {

struct TensorDescriptor {
  std::string name;
  std::string dtype;
  std::vector<std::int64_t> shape;
  std::int64_t data_begin = 0;
  std::int64_t data_end = 0;
};

class SafeTensorsReader {
 public:
  explicit SafeTensorsReader(const std::string& path);
  const TensorDescriptor& Get(const std::string& name) const;
  bool Contains(const std::string& name) const;
  const std::uint8_t* DataPtr(const TensorDescriptor& desc) const;

 private:
  std::vector<std::uint8_t> bytes_;
  std::unordered_map<std::string, TensorDescriptor> tensors_;
  std::size_t data_offset_ = 0;
};

}  // namespace mytrue_vllm
