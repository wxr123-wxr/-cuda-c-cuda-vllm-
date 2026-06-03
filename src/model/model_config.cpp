#include "model/model_config.h"

#include <fstream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mytrue_vllm {

namespace {

std::string ReadAllText(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) {
    throw std::runtime_error("failed to open config: " + path);
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

std::int32_t ExtractIntField(const std::string& text, const std::string& key) {
  const std::regex pattern("\"" + key + "\"\\s*:\\s*(-?\\d+)");
  std::smatch match;
  if (!std::regex_search(text, match, pattern)) {
    throw std::runtime_error("missing int field: " + key);
  }
  return static_cast<std::int32_t>(std::stoi(match[1].str()));
}

float ExtractFloatField(const std::string& text, const std::string& key) {
  const std::regex pattern("\"" + key + "\"\\s*:\\s*(-?\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?)");
  std::smatch match;
  if (!std::regex_search(text, match, pattern)) {
    throw std::runtime_error("missing float field: " + key);
  }
  return std::stof(match[1].str());
}

std::string ExtractOptionalStringField(const std::string& text, const std::string& key) {
  const std::regex pattern("\"" + key + "\"\\s*:\\s*\"([^\"]+)\"");
  std::smatch match;
  if (!std::regex_search(text, match, pattern)) {
    return "";
  }
  return match[1].str();
}

std::vector<std::string> ExtractStringArrayField(
    const std::string& text,
    const std::string& key) {
  const std::regex array_pattern("\"" + key + "\"\\s*:\\s*\\[([^\\]]*)\\]");
  std::smatch array_match;
  if (!std::regex_search(text, array_match, array_pattern)) {
    return {};
  }

  std::vector<std::string> values;
  const std::string array_body = array_match[1].str();
  const std::regex value_pattern("\"([^\"]+)\"");
  for (std::sregex_iterator it(array_body.begin(), array_body.end(), value_pattern), end;
       it != end; ++it) {
    values.push_back((*it)[1].str());
  }
  return values;
}

ModelFamily DetectFamilyFromModelType(const std::string& model_type) {
  if (model_type.empty()) {
    return ModelFamily::kUnknown;
  }
  if (model_type == "qwen2") {
    return ModelFamily::kQwen;
  }
  if (model_type == "llama") {
    return ModelFamily::kLlama;
  }
  throw std::runtime_error("unsupported or unknown model family in config");
}

ModelFamily DetectFamilyFromArchitectures(const std::vector<std::string>& architectures) {
  if (architectures.empty()) {
    return ModelFamily::kUnknown;
  }

  ModelFamily detected = ModelFamily::kUnknown;
  for (const std::string& architecture : architectures) {
    ModelFamily current = ModelFamily::kUnknown;
    if (architecture == "Qwen2ForCausalLM") {
      current = ModelFamily::kQwen;
    } else if (architecture == "LlamaForCausalLM") {
      current = ModelFamily::kLlama;
    } else {
      throw std::runtime_error("unsupported or unknown model family in config");
    }

    if (detected != ModelFamily::kUnknown && detected != current) {
      throw std::runtime_error("conflicting model family signals in config");
    }
    detected = current;
  }

  return detected;
}

ModelFamily DetectModelFamily(const std::string& text) {
  const ModelFamily from_model_type =
      DetectFamilyFromModelType(ExtractOptionalStringField(text, "model_type"));
  const ModelFamily from_architectures =
      DetectFamilyFromArchitectures(ExtractStringArrayField(text, "architectures"));

  if (from_model_type != ModelFamily::kUnknown &&
      from_architectures != ModelFamily::kUnknown &&
      from_model_type != from_architectures) {
    throw std::runtime_error("conflicting model family signals in config");
  }

  if (from_model_type != ModelFamily::kUnknown) {
    return from_model_type;
  }
  if (from_architectures != ModelFamily::kUnknown) {
    return from_architectures;
  }

  throw std::runtime_error("unsupported or unknown model family in config");
}

}  // namespace

ModelConfig LoadModelConfig(const std::string& path) {
  const std::string text = ReadAllText(path);

  ModelConfig cfg;
  cfg.family = DetectModelFamily(text);
  cfg.hidden_size = ExtractIntField(text, "hidden_size");
  cfg.intermediate_size = ExtractIntField(text, "intermediate_size");
  cfg.num_hidden_layers = ExtractIntField(text, "num_hidden_layers");
  cfg.num_attention_heads = ExtractIntField(text, "num_attention_heads");
  cfg.num_key_value_heads = ExtractIntField(text, "num_key_value_heads");
  cfg.vocab_size = ExtractIntField(text, "vocab_size");
  cfg.max_position_embeddings = ExtractIntField(text, "max_position_embeddings");
  cfg.rms_norm_eps = ExtractFloatField(text, "rms_norm_eps");
  cfg.rope_theta = ExtractFloatField(text, "rope_theta");
  return cfg;
}

}  // namespace mytrue_vllm
