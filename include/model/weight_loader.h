#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mytrue_vllm {

struct HostTensor {
  std::string dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::uint8_t> bytes;
};

struct DecoderLayerWeights {
  HostTensor input_norm;
  HostTensor q_proj;
  HostTensor q_proj_bias;
  HostTensor k_proj;
  HostTensor k_proj_bias;
  HostTensor v_proj;
  HostTensor v_proj_bias;
  HostTensor o_proj;
  HostTensor post_attention_norm;
  HostTensor gate_proj;
  HostTensor up_proj;
  HostTensor down_proj;
};

struct DecoderOnlyWeights {
  HostTensor embed_tokens;
  std::vector<DecoderLayerWeights> layers;
  HostTensor final_norm;
  HostTensor lm_head;
};

using QwenLayerWeights = DecoderLayerWeights;
using QwenWeights = DecoderOnlyWeights;
using LlamaLayerWeights = DecoderLayerWeights;
using LlamaWeights = DecoderOnlyWeights;

QwenWeights LoadQwenWeights(const std::string& model_dir);
LlamaWeights LoadLlamaWeights(const std::string& model_dir);

}  // namespace mytrue_vllm
