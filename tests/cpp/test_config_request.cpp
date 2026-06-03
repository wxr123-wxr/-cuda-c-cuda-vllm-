#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include "engine/request.h"
#include "model/model_config.h"

namespace fs = std::filesystem;

namespace {

fs::path SourceRoot() {
  return fs::path(__FILE__).parent_path().parent_path().parent_path();
}

fs::path WriteConfigFile(const std::string& file_name, const std::string& payload) {
  const fs::path dir = SourceRoot() / "build" / "generated_test_configs";
  fs::create_directories(dir);
  const fs::path path = dir / file_name;
  std::ofstream ofs(path);
  if (!ofs) {
    throw std::runtime_error("failed to create config fixture: " + path.string());
  }
  ofs << payload;
  return path;
}

void ExpectLoadConfigFails(
    const fs::path& path,
    const std::string& expected_message_fragment) {
  try {
    (void)mytrue_vllm::LoadModelConfig(path.string());
  } catch (const std::runtime_error& ex) {
    if (std::string(ex.what()).find(expected_message_fragment) != std::string::npos) {
      return;
    }
    throw std::runtime_error(
        "unexpected config failure message for " + path.string() + ": " + ex.what());
  }
  throw std::runtime_error("expected config loading to fail for " + path.string());
}

}  // namespace

int main() {
  const auto qwen_cfg = mytrue_vllm::LoadModelConfig(
      (SourceRoot() / "tests" / "fixtures" / "configs" / "toy_qwen_config.json").string());
  if (qwen_cfg.family != mytrue_vllm::ModelFamily::kQwen) {
    throw std::runtime_error("toy_qwen config should be recognized as qwen");
  }
  if (qwen_cfg.hidden_size != 16 || qwen_cfg.num_attention_heads != 4 ||
      qwen_cfg.num_key_value_heads != 2) {
    throw std::runtime_error("qwen model config parsed incorrectly");
  }

  const fs::path llama_config = WriteConfigFile(
      "toy_llama_config.json",
      R"({
  "architectures": ["LlamaForCausalLM"],
  "model_type": "llama",
  "hidden_size": 16,
  "intermediate_size": 32,
  "num_hidden_layers": 2,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "vocab_size": 64,
  "max_position_embeddings": 128,
  "rms_norm_eps": 1e-06,
  "rope_theta": 10000.0
}
)");
  const auto llama_cfg = mytrue_vllm::LoadModelConfig(llama_config.string());
  if (llama_cfg.family != mytrue_vllm::ModelFamily::kLlama) {
    throw std::runtime_error("toy_llama config should be recognized as llama");
  }
  if (llama_cfg.hidden_size != 16 || llama_cfg.num_attention_heads != 4 ||
      llama_cfg.num_key_value_heads != 2) {
    throw std::runtime_error("llama model config parsed incorrectly");
  }

  const fs::path conflicting_config = WriteConfigFile(
      "conflicting_family_config.json",
      R"({
  "architectures": ["LlamaForCausalLM"],
  "model_type": "qwen2",
  "hidden_size": 16,
  "intermediate_size": 32,
  "num_hidden_layers": 2,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "vocab_size": 64,
  "max_position_embeddings": 128,
  "rms_norm_eps": 1e-06,
  "rope_theta": 10000.0
}
)");
  ExpectLoadConfigFails(conflicting_config, "conflicting model family");

  const fs::path unknown_config = WriteConfigFile(
      "unknown_family_config.json",
      R"({
  "architectures": ["UnsupportedForCausalLM"],
  "model_type": "unsupported",
  "hidden_size": 16,
  "intermediate_size": 32,
  "num_hidden_layers": 2,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "vocab_size": 64,
  "max_position_embeddings": 128,
  "rms_norm_eps": 1e-06,
  "rope_theta": 10000.0
}
)");
  ExpectLoadConfigFails(unknown_config, "unsupported or unknown model family");

  mytrue_vllm::Request req;
  req.request_id = "req-1";
  req.prompt_token_ids = {11, 22, 33};
  req.all_token_ids = req.prompt_token_ids;
  req.num_prompt_tokens = 3;
  req.max_new_tokens = 4;
  req.AppendGeneratedToken(44);

  if (req.cur_seq_len != 4 || req.num_generated_tokens != 1 ||
      req.generated_token_ids.back() != 44) {
    throw std::runtime_error("request state update failed");
  }
  return 0;
}
