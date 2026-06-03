#include "model/safetensors_reader.h"

#include <cstring>
#include <fstream>
#include <iterator>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace mytrue_vllm {

namespace {

std::vector<std::int64_t> ParseShape(const std::string& text) {
  std::vector<std::int64_t> shape;
  if (text.empty()) {
    return shape;
  }
  std::stringstream ss(text);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (item.empty()) {
      continue;
    }
    shape.push_back(std::stoll(item));
  }
  return shape;
}

}  // namespace

SafeTensorsReader::SafeTensorsReader(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    throw std::runtime_error("failed to open safetensors file: " + path);
  }

  bytes_ = std::vector<std::uint8_t>(
      std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
  if (bytes_.size() < sizeof(std::uint64_t)) {
    throw std::runtime_error("invalid safetensors file: too small");
  }

  std::uint64_t header_size = 0;
  std::memcpy(&header_size, bytes_.data(), sizeof(header_size));
  data_offset_ = sizeof(std::uint64_t) + static_cast<std::size_t>(header_size);
  if (bytes_.size() < data_offset_) {
    throw std::runtime_error("invalid safetensors file: truncated header");
  }

  const std::string header(
      reinterpret_cast<const char*>(bytes_.data() + sizeof(std::uint64_t)),
      static_cast<std::size_t>(header_size));

  const std::regex entry_pattern(
      "\"([^\"]+)\"\\s*:\\s*\\{[^{}]*\"dtype\"\\s*:\\s*\"([^\"]+)\""
      "[^{}]*\"shape\"\\s*:\\s*\\[([^\\]]*)\\][^{}]*\"data_offsets\""
      "\\s*:\\s*\\[(\\d+)\\s*,\\s*(\\d+)\\]");

  for (std::sregex_iterator it(header.begin(), header.end(), entry_pattern), end;
       it != end; ++it) {
    TensorDescriptor desc;
    desc.name = (*it)[1].str();
    desc.dtype = (*it)[2].str();
    desc.shape = ParseShape((*it)[3].str());
    desc.data_begin = std::stoll((*it)[4].str());
    desc.data_end = std::stoll((*it)[5].str());
    tensors_.emplace(desc.name, std::move(desc));
  }

  if (tensors_.empty()) {
    throw std::runtime_error("no tensors parsed from safetensors header");
  }
}

const TensorDescriptor& SafeTensorsReader::Get(const std::string& name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) {
    throw std::runtime_error("missing tensor: " + name);
  }
  return it->second;
}

bool SafeTensorsReader::Contains(const std::string& name) const {
  return tensors_.find(name) != tensors_.end();
}

const std::uint8_t* SafeTensorsReader::DataPtr(const TensorDescriptor& desc) const {
  return bytes_.data() + data_offset_ + static_cast<std::size_t>(desc.data_begin);
}

}  // namespace mytrue_vllm
