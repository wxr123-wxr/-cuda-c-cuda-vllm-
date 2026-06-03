#pragma once

#include <cstdint>

#include "model/model_config.h"

namespace mytrue_vllm {

enum class KVCacheBackendType {
  kContinuous = 0,
  kPaged = 1,
};

class KVCacheBackend {
 public:
  virtual ~KVCacheBackend() = default;

  virtual void Allocate(const ModelConfig& cfg, std::int32_t max_seq_len) = 0;
  virtual std::int32_t num_layers() const = 0;
  virtual std::int32_t max_seq_len() const = 0;
  virtual std::int32_t seq_len() const = 0;
  virtual void Reset() = 0;
};

}  // namespace mytrue_vllm
