#include "model/weight_loader.h"

#include <filesystem>
#include <stdexcept>
#include <string>

#include "model/model_config.h"
#include "model/safetensors_reader.h"

namespace fs = std::filesystem;

namespace mytrue_vllm {

namespace {

HostTensor CopyTensor(const SafeTensorsReader& reader, const TensorDescriptor& desc) {
  HostTensor out;
  out.dtype = desc.dtype;
  out.shape = desc.shape;
  const std::uint8_t* src = reader.DataPtr(desc);
  out.bytes.assign(src, src + (desc.data_end - desc.data_begin));
  return out;
}

void ExpectFamily(
    const ModelConfig& cfg,
    ModelFamily expected_family,
    const std::string& loader_name) {
  if (cfg.family != expected_family) {
    throw std::runtime_error(
        loader_name + " received a non-" + std::string(ModelFamilyName(expected_family)) +
        " config");
  }
}

DecoderOnlyWeights LoadDecoderOnlyWeights(
    const std::string& model_dir,
    const ModelConfig& cfg) {
  SafeTensorsReader reader((fs::path(model_dir) / "model.safetensors").string());

  DecoderOnlyWeights out;
  out.embed_tokens = CopyTensor(reader, reader.Get("model.embed_tokens.weight"));
  out.final_norm = CopyTensor(reader, reader.Get("model.norm.weight"));
  if (reader.Contains("lm_head.weight")) {
    out.lm_head = CopyTensor(reader, reader.Get("lm_head.weight"));
  }
  out.layers.resize(cfg.num_hidden_layers);

  for (std::int32_t layer_idx = 0; layer_idx < cfg.num_hidden_layers; ++layer_idx) {
    const std::string prefix = "model.layers." + std::to_string(layer_idx);
    auto& layer = out.layers[layer_idx];
    layer.input_norm = CopyTensor(reader, reader.Get(prefix + ".input_layernorm.weight"));
    layer.q_proj = CopyTensor(reader, reader.Get(prefix + ".self_attn.q_proj.weight"));
    if (reader.Contains(prefix + ".self_attn.q_proj.bias")) {
      layer.q_proj_bias = CopyTensor(reader, reader.Get(prefix + ".self_attn.q_proj.bias"));
    }
    layer.k_proj = CopyTensor(reader, reader.Get(prefix + ".self_attn.k_proj.weight"));
    if (reader.Contains(prefix + ".self_attn.k_proj.bias")) {
      layer.k_proj_bias = CopyTensor(reader, reader.Get(prefix + ".self_attn.k_proj.bias"));
    }
    layer.v_proj = CopyTensor(reader, reader.Get(prefix + ".self_attn.v_proj.weight"));
    if (reader.Contains(prefix + ".self_attn.v_proj.bias")) {
      layer.v_proj_bias = CopyTensor(reader, reader.Get(prefix + ".self_attn.v_proj.bias"));
    }
    layer.o_proj = CopyTensor(reader, reader.Get(prefix + ".self_attn.o_proj.weight"));
    layer.post_attention_norm =
        CopyTensor(reader, reader.Get(prefix + ".post_attention_layernorm.weight"));
    layer.gate_proj = CopyTensor(reader, reader.Get(prefix + ".mlp.gate_proj.weight"));
    layer.up_proj = CopyTensor(reader, reader.Get(prefix + ".mlp.up_proj.weight"));
    layer.down_proj = CopyTensor(reader, reader.Get(prefix + ".mlp.down_proj.weight"));
  }

  return out;
}

}  // namespace

QwenWeights LoadQwenWeights(const std::string& model_dir) {
  const ModelConfig cfg =
      LoadModelConfig((fs::path(model_dir) / "config.json").string());
  ExpectFamily(cfg, ModelFamily::kQwen, "LoadQwenWeights");
  return LoadDecoderOnlyWeights(model_dir, cfg);
}

LlamaWeights LoadLlamaWeights(const std::string& model_dir) {
  const ModelConfig cfg =
      LoadModelConfig((fs::path(model_dir) / "config.json").string());
  ExpectFamily(cfg, ModelFamily::kLlama, "LoadLlamaWeights");
  return LoadDecoderOnlyWeights(model_dir, cfg);
}

}  // namespace mytrue_vllm
