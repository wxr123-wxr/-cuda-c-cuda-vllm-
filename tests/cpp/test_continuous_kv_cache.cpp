#include <stdexcept>
#include <type_traits>

#include "memory/kv_cache_backend.h"
#include "memory/continuous_kv_cache.h"
#include "model/model_config.h"
#include "runtime/model_runner.h"

namespace {

using PrepareWithBackendFn =
    void (mytrue_vllm::ModelRunner::*)(std::int32_t, mytrue_vllm::KVCacheBackendType);

static_assert(std::is_same_v<
              decltype(static_cast<PrepareWithBackendFn>(&mytrue_vllm::ModelRunner::Prepare)),
              PrepareWithBackendFn>);

void ValidateBackendLifecycle(
    mytrue_vllm::KVCacheBackend& backend,
    const mytrue_vllm::ModelConfig& cfg) {
  backend.Allocate(cfg, 32);
  if (backend.num_layers() != 2) {
    throw std::runtime_error("backend layer count mismatch");
  }
  if (backend.max_seq_len() != 32) {
    throw std::runtime_error("backend max seq len mismatch");
  }
  if (backend.seq_len() != 0) {
    throw std::runtime_error("backend seq len should start at zero");
  }
  backend.Reset();
  if (backend.seq_len() != 0) {
    throw std::runtime_error("backend reset should preserve zero seq len");
  }
}

}  // namespace

int main() {
  mytrue_vllm::ModelConfig cfg;
  cfg.num_hidden_layers = 2;
  cfg.num_key_value_heads = 2;
  cfg.hidden_size = 16;

  mytrue_vllm::ContinuousKVCache cache;
  ValidateBackendLifecycle(cache, cfg);
  if (cache.num_layers() != 2) {
    throw std::runtime_error("kv cache layer allocation failed");
  }
  return 0;
}
