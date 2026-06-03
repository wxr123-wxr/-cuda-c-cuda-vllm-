#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "model/weight_loader.h"

namespace fs = std::filesystem;

namespace {

struct TensorSpec {
  std::string name;
  std::string dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::uint8_t> bytes;
};

class ScopedTempDir {
 public:
  explicit ScopedTempDir(const std::string& prefix) {
    const auto unique_id =
        std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = fs::temp_directory_path() /
            (prefix + "_" + std::to_string(static_cast<long long>(unique_id)));
    fs::remove_all(path_);
    fs::create_directories(path_);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    fs::remove_all(path_, ec);
  }

  const fs::path& path() const { return path_; }

 private:
  fs::path path_;
};

fs::path SourceRoot() {
  return fs::path(__FILE__).parent_path().parent_path().parent_path();
}

std::vector<std::uint8_t> MakeZeroTensorBytes(const std::vector<std::int64_t>& shape) {
  std::size_t numel = 1;
  for (const std::int64_t dim : shape) {
    numel *= static_cast<std::size_t>(dim);
  }
  return std::vector<std::uint8_t>(numel * sizeof(std::uint16_t), 0);
}

std::string FormatShape(const std::vector<std::int64_t>& shape) {
  std::ostringstream oss;
  for (std::size_t idx = 0; idx < shape.size(); ++idx) {
    if (idx > 0) {
      oss << ", ";
    }
    oss << shape[idx];
  }
  return oss.str();
}

void WriteSafeTensorsFile(
    const fs::path& path,
    const std::vector<TensorSpec>& tensors) {
  std::ostringstream header;
  header << "{";
  std::int64_t current_offset = 0;
  for (std::size_t idx = 0; idx < tensors.size(); ++idx) {
    const auto& tensor = tensors[idx];
    if (idx > 0) {
      header << ",";
    }
    header << "\"" << tensor.name << "\":{"
           << "\"dtype\":\"" << tensor.dtype << "\","
           << "\"shape\":[" << FormatShape(tensor.shape) << "],"
           << "\"data_offsets\":[" << current_offset << ","
           << (current_offset + static_cast<std::int64_t>(tensor.bytes.size())) << "]}";
    current_offset += static_cast<std::int64_t>(tensor.bytes.size());
  }
  header << "}";

  std::ofstream ofs(path, std::ios::binary);
  if (!ofs) {
    throw std::runtime_error("failed to create safetensors fixture: " + path.string());
  }

  const std::string header_text = header.str();
  const auto header_size = static_cast<std::uint64_t>(header_text.size());
  ofs.write(reinterpret_cast<const char*>(&header_size), sizeof(header_size));
  ofs.write(header_text.data(), static_cast<std::streamsize>(header_text.size()));
  for (const auto& tensor : tensors) {
    ofs.write(
        reinterpret_cast<const char*>(tensor.bytes.data()),
        static_cast<std::streamsize>(tensor.bytes.size()));
  }
}

void WriteTextFile(const fs::path& path, const std::string& text) {
  std::ofstream ofs(path);
  if (!ofs) {
    throw std::runtime_error("failed to create text fixture: " + path.string());
  }
  ofs << text;
}

ScopedTempDir CreateToyLlamaFixture() {
  ScopedTempDir dir("mytrue_vllm_toy_llama");
  WriteTextFile(
      dir.path() / "config.json",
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

  std::vector<TensorSpec> tensors;
  tensors.push_back({"model.embed_tokens.weight", "F16", {64, 16}, MakeZeroTensorBytes({64, 16})});
  tensors.push_back({"model.norm.weight", "F16", {16}, MakeZeroTensorBytes({16})});
  tensors.push_back({"lm_head.weight", "F16", {64, 16}, MakeZeroTensorBytes({64, 16})});

  for (std::int32_t layer_idx = 0; layer_idx < 2; ++layer_idx) {
    const std::string prefix = "model.layers." + std::to_string(layer_idx);
    tensors.push_back({prefix + ".input_layernorm.weight", "F16", {16}, MakeZeroTensorBytes({16})});
    tensors.push_back({prefix + ".self_attn.q_proj.weight", "F16", {16, 16}, MakeZeroTensorBytes({16, 16})});
    tensors.push_back({prefix + ".self_attn.k_proj.weight", "F16", {8, 16}, MakeZeroTensorBytes({8, 16})});
    tensors.push_back({prefix + ".self_attn.v_proj.weight", "F16", {8, 16}, MakeZeroTensorBytes({8, 16})});
    tensors.push_back({prefix + ".self_attn.o_proj.weight", "F16", {16, 16}, MakeZeroTensorBytes({16, 16})});
    tensors.push_back(
        {prefix + ".post_attention_layernorm.weight", "F16", {16}, MakeZeroTensorBytes({16})});
    tensors.push_back({prefix + ".mlp.gate_proj.weight", "F16", {32, 16}, MakeZeroTensorBytes({32, 16})});
    tensors.push_back({prefix + ".mlp.up_proj.weight", "F16", {32, 16}, MakeZeroTensorBytes({32, 16})});
    tensors.push_back({prefix + ".mlp.down_proj.weight", "F16", {16, 32}, MakeZeroTensorBytes({16, 32})});
  }

  WriteSafeTensorsFile(dir.path() / "model.safetensors", tensors);
  return dir;
}

void ExpectLoadFails(
    const std::string& label,
    const std::function<void()>& load_fn,
    const std::string& expected_message_fragment) {
  try {
    load_fn();
  } catch (const std::runtime_error& ex) {
    if (std::string(ex.what()).find(expected_message_fragment) != std::string::npos) {
      return;
    }
    throw std::runtime_error("unexpected failure for " + label + ": " + ex.what());
  }
  throw std::runtime_error("expected " + label + " to fail");
}

}  // namespace

int main() {
  const auto qwen_weights = mytrue_vllm::LoadQwenWeights(
      (SourceRoot() / "tests" / "fixtures" / "toy_qwen").string());
  if (qwen_weights.layers.size() != 2) {
    throw std::runtime_error("unexpected qwen layer count");
  }
  if (qwen_weights.embed_tokens.shape.at(0) != 64 ||
      qwen_weights.layers[0].q_proj.shape.at(0) != 16) {
    throw std::runtime_error("unexpected qwen tensor shape");
  }

  const ScopedTempDir llama_fixture = CreateToyLlamaFixture();
  const auto llama_weights = mytrue_vllm::LoadLlamaWeights(llama_fixture.path().string());
  if (llama_weights.layers.size() != 2) {
    throw std::runtime_error("unexpected llama layer count");
  }
  if (llama_weights.embed_tokens.shape.at(0) != 64 ||
      llama_weights.layers[0].k_proj.shape.at(0) != 8) {
    throw std::runtime_error("unexpected llama tensor shape");
  }

  ExpectLoadFails(
      "qwen loader on llama config",
      [&]() { (void)mytrue_vllm::LoadQwenWeights(llama_fixture.path().string()); },
      "non-qwen");
  ExpectLoadFails(
      "llama loader on qwen config",
      [&]() {
        (void)mytrue_vllm::LoadLlamaWeights(
            (SourceRoot() / "tests" / "fixtures" / "toy_qwen").string());
      },
      "non-llama");

  return 0;
}
