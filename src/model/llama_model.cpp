#include "model/llama_model.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/types.h"
#include "model/model_config.h"
#include "model/weight_loader.h"

namespace mytrue_vllm {

namespace {

std::size_t NumElements(const HostTensor& tensor) {
  std::size_t out = 1;
  for (std::int64_t dim : tensor.shape) {
    out *= static_cast<std::size_t>(dim);
  }
  return out;
}

float BFloat16ToFloat(std::uint16_t bits) {
  const std::uint32_t widened = static_cast<std::uint32_t>(bits) << 16;
  float out = 0.0f;
  std::memcpy(&out, &widened, sizeof(out));
  return out;
}

float Float16ToFloat(std::uint16_t bits) {
  const std::uint32_t sign = (bits & 0x8000u) << 16;
  const std::uint32_t exponent = (bits >> 10) & 0x1fu;
  const std::uint32_t mantissa = bits & 0x03ffu;

  std::uint32_t out_bits = 0;
  if (exponent == 0) {
    if (mantissa == 0) {
      out_bits = sign;
    } else {
      std::uint32_t normalized_mantissa = mantissa;
      std::int32_t adjusted_exponent = -1;
      while ((normalized_mantissa & 0x0400u) == 0) {
        normalized_mantissa <<= 1;
        --adjusted_exponent;
      }
      normalized_mantissa &= 0x03ffu;
      out_bits = sign |
                 static_cast<std::uint32_t>((127 - 15 + 1 + adjusted_exponent) << 23) |
                 (normalized_mantissa << 13);
    }
  } else if (exponent == 0x1fu) {
    out_bits = sign | 0x7f800000u | (mantissa << 13);
  } else {
    out_bits = sign | static_cast<std::uint32_t>((exponent + (127 - 15)) << 23) |
               (mantissa << 13);
  }

  float out = 0.0f;
  std::memcpy(&out, &out_bits, sizeof(out));
  return out;
}

std::vector<float> ConvertHostTensorToFloat(const HostTensor& tensor) {
  const std::size_t numel = NumElements(tensor);
  std::vector<float> out(numel, 0.0f);
  if (numel == 0) {
    return out;
  }

  if (tensor.dtype == "F32") {
    std::memcpy(out.data(), tensor.bytes.data(), numel * sizeof(float));
    return out;
  }

  if (tensor.dtype == "BF16" || tensor.dtype == "F16") {
    const auto* src = reinterpret_cast<const std::uint16_t*>(tensor.bytes.data());
    for (std::size_t idx = 0; idx < numel; ++idx) {
      out[idx] = tensor.dtype == "BF16" ? BFloat16ToFloat(src[idx]) : Float16ToFloat(src[idx]);
    }
    return out;
  }

  throw std::runtime_error("unsupported tensor dtype: " + tensor.dtype);
}

}  // namespace

void LlamaModel::Load(const std::string& model_dir) {
  cfg_ = LoadModelConfig(model_dir + "/config.json");
  if (cfg_.family != ModelFamily::kLlama) {
    throw std::runtime_error("LlamaModel requires a llama config");
  }

  LlamaWeights weights = LoadLlamaWeights(model_dir);

  embedding_table_host_ = ConvertHostTensorToFloat(weights.embed_tokens);
  CopyVectorToDeviceBuffer(embedding_table_host_, embedding_table_device_);
  final_norm_weight_ = ConvertHostTensorToFloat(weights.final_norm);
  CopyVectorToDeviceBuffer(final_norm_weight_, final_norm_weight_device_);

  layers_.clear();
  layers_.reserve(weights.layers.size());
  for (const auto& layer_weights : weights.layers) {
    DecoderLayer layer(cfg_);
    layer.Load(layer_weights);
    layers_.push_back(std::move(layer));
  }

  if (!weights.lm_head.bytes.empty()) {
    lm_head_.LoadFromHost(weights.lm_head);
  } else {
    lm_head_.LoadFromFloatMatrix(
        embedding_table_host_,
        cfg_.vocab_size,
        cfg_.hidden_size);
  }
}

}  // namespace mytrue_vllm
