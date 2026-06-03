#pragma once

#include <cstdint>
#include <string>

namespace mytrue_vllm {

enum class ModelFamily : std::int32_t {
  kUnknown = 0,
  kQwen = 1,
  kLlama = 2,
};

inline const char* ModelFamilyName(ModelFamily family) {
  switch (family) {
    case ModelFamily::kUnknown:
      return "unknown";
    case ModelFamily::kQwen:
      return "qwen";
    case ModelFamily::kLlama:
      return "llama";
  }
  return "unknown";
}

struct ModelConfig {
  ModelFamily family = ModelFamily::kUnknown;
  std::int32_t hidden_size = 0;
  std::int32_t intermediate_size = 0;
  std::int32_t num_hidden_layers = 0;
  std::int32_t num_attention_heads = 0;
  std::int32_t num_key_value_heads = 0;
  std::int32_t vocab_size = 0;
  std::int32_t max_position_embeddings = 0;
  float rms_norm_eps = 0.0f;
  float rope_theta = 0.0f;
};

ModelConfig LoadModelConfig(const std::string& path);

}  // namespace mytrue_vllm
