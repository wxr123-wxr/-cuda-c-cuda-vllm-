#include "model/decoder_layer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "common/cuda_utils.h"
#include "common/types.h"
#include "kernels/launchers.h"
#include "runtime/tensor_view_utils.h"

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

std::vector<float> TransposeRowMajor(
    const std::vector<float>& input,
    std::int32_t rows,
    std::int32_t cols) {
  std::vector<float> out(static_cast<std::size_t>(rows) * cols, 0.0f);
  for (std::int32_t row = 0; row < rows; ++row) {
    for (std::int32_t col = 0; col < cols; ++col) {
      out[static_cast<std::size_t>(col) * rows + row] =
          input[static_cast<std::size_t>(row) * cols + col];
    }
  }
  return out;
}

void CopyVectorToDeviceBuffer(
    const std::vector<float>& values,
    DeviceBuffer& buffer) {
  if (values.empty()) {
    buffer.AllocateBytes(0);
    return;
  }
  buffer.AllocateBytes(values.size() * sizeof(float));
  buffer.CopyFromHost(values.data(), values.size() * sizeof(float));
}

void RunLinearDevice(
    const float* input_device,
    std::int32_t rows,
    const DeviceLinear& linear,
    GemmRunner& gemm,
    DeviceBuffer& output_buffer,
    cudaStream_t stream) {
  if (rows <= 0) {
    output_buffer.AllocateBytes(0);
    return;
  }
  if (input_device == nullptr) {
    throw std::runtime_error("RunLinearDevice received a null input");
  }

  const std::size_t output_bytes =
      static_cast<std::size_t>(rows) * linear.out_features * sizeof(float);
  output_buffer.AllocateBytes(output_bytes);
  if (stream == nullptr) {
    gemm.MatMulFp32(
        input_device,
        static_cast<const float*>(linear.weight_t.data()),
        static_cast<float*>(output_buffer.data()),
        rows,
        linear.out_features,
        linear.in_features);
  } else {
    gemm.MatMulFp32(
        input_device,
        static_cast<const float*>(linear.weight_t.data()),
        static_cast<float*>(output_buffer.data()),
        rows,
        linear.out_features,
        linear.in_features,
        stream);
  }

  if (linear.bias_device.size_bytes() == 0) {
    return;
  }
  LaunchAddBias(
      MakeCudaTensor(
          static_cast<float*>(output_buffer.data()),
          {rows, linear.out_features}),
      MakeCudaTensor(
          static_cast<const float*>(linear.bias_device.data()),
          {linear.out_features}),
      stream);
}

std::vector<float> RunLinearHost(
    const std::vector<float>& input,
    std::int32_t rows,
    const DeviceLinear& linear,
    GemmRunner& gemm,
    WorkspaceManager& input_workspace,
    WorkspaceManager& output_workspace,
    cudaStream_t stream) {
  if (rows <= 0) {
    return {};
  }
  if (static_cast<std::size_t>(rows) * linear.in_features != input.size()) {
    throw std::runtime_error("RunLinearHost received mismatched input shape");
  }

  const std::size_t input_bytes = input.size() * sizeof(float);
  const std::size_t output_bytes =
      static_cast<std::size_t>(rows) * linear.out_features * sizeof(float);
  void* d_input = input_workspace.Request(input_bytes);
  void* d_output = output_workspace.Request(output_bytes);

  if (stream == nullptr) {
    MYTRUE_CUDA_CHECK(cudaMemcpy(d_input, input.data(), input_bytes, cudaMemcpyHostToDevice));
    gemm.MatMulFp32(
        static_cast<const float*>(d_input),
        static_cast<const float*>(linear.weight_t.data()),
        static_cast<float*>(d_output),
        rows,
        linear.out_features,
        linear.in_features);
  } else {
    MYTRUE_CUDA_CHECK(
        cudaMemcpyAsync(d_input, input.data(), input_bytes, cudaMemcpyHostToDevice, stream));
    gemm.MatMulFp32(
        static_cast<const float*>(d_input),
        static_cast<const float*>(linear.weight_t.data()),
        static_cast<float*>(d_output),
        rows,
        linear.out_features,
        linear.in_features,
        stream);
  }

  std::vector<float> output(static_cast<std::size_t>(rows) * linear.out_features, 0.0f);
  if (stream == nullptr) {
    MYTRUE_CUDA_CHECK(
        cudaMemcpy(output.data(), d_output, output_bytes, cudaMemcpyDeviceToHost));
  } else {
    MYTRUE_CUDA_CHECK(
        cudaMemcpyAsync(output.data(), d_output, output_bytes, cudaMemcpyDeviceToHost, stream));
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  if (!linear.bias.empty()) {
    for (std::int32_t row = 0; row < rows; ++row) {
      float* row_ptr = output.data() + static_cast<std::size_t>(row) * linear.out_features;
      for (std::int32_t col = 0; col < linear.out_features; ++col) {
        row_ptr[col] += linear.bias[col];
      }
    }
  }

  return output;
}

std::vector<float> RunLinearHost(
    const std::vector<float>& input,
    std::int32_t rows,
    const DeviceLinear& linear,
    GemmRunner& gemm,
    WorkspaceManager& input_workspace,
    WorkspaceManager& output_workspace) {
  return RunLinearHost(
      input,
      rows,
      linear,
      gemm,
      input_workspace,
      output_workspace,
      nullptr);
}

}  // namespace

void DeviceLinear::LoadFromHost(const HostTensor& weight, const HostTensor* bias_tensor) {
  if (weight.shape.size() != 2) {
    throw std::runtime_error("linear weight must be rank-2");
  }
  const auto rows = static_cast<std::int32_t>(weight.shape[0]);
  const auto cols = static_cast<std::int32_t>(weight.shape[1]);
  LoadFromFloatMatrix(ConvertHostTensorToFloat(weight), rows, cols);
  if (bias_tensor != nullptr && !bias_tensor->bytes.empty()) {
    bias = ConvertHostTensorToFloat(*bias_tensor);
    CopyVectorToDeviceBuffer(bias, bias_device);
  } else {
    bias.clear();
    bias_device.AllocateBytes(0);
  }
}

void DeviceLinear::LoadFromFloatMatrix(
    const std::vector<float>& weight_matrix,
    std::int32_t rows,
    std::int32_t cols) {
  in_features = cols;
  out_features = rows;
  bias.clear();
  bias_device.AllocateBytes(0);
  const std::vector<float> transposed = TransposeRowMajor(weight_matrix, rows, cols);
  weight_t.AllocateBytes(transposed.size() * sizeof(float));
  weight_t.CopyFromHost(transposed.data(), transposed.size() * sizeof(float));
}

DecoderLayer::DecoderLayer(const ModelConfig& cfg) : cfg_(cfg) {}

void DecoderLayer::Load(const DecoderLayerWeights& weights) {
  input_norm_weight_ = ConvertHostTensorToFloat(weights.input_norm);
  CopyVectorToDeviceBuffer(input_norm_weight_, input_norm_weight_device_);
  q_proj_.LoadFromHost(weights.q_proj, &weights.q_proj_bias);
  k_proj_.LoadFromHost(weights.k_proj, &weights.k_proj_bias);
  v_proj_.LoadFromHost(weights.v_proj, &weights.v_proj_bias);
  o_proj_.LoadFromHost(weights.o_proj);
  post_attention_norm_weight_ = ConvertHostTensorToFloat(weights.post_attention_norm);
  CopyVectorToDeviceBuffer(
      post_attention_norm_weight_,
      post_attention_norm_weight_device_);
  gate_proj_.LoadFromHost(weights.gate_proj);
  up_proj_.LoadFromHost(weights.up_proj);
  down_proj_.LoadFromHost(weights.down_proj);
}

void DecoderLayer::ForwardPrefill(
    std::vector<float>& hidden_states,
    const std::vector<std::int32_t>& positions,
    LayerKVCache& layer_kv_cache,
    GemmRunner& gemm,
    WorkspaceManager& input_workspace,
    WorkspaceManager& output_workspace) const {
  const std::int32_t seq_len = static_cast<std::int32_t>(positions.size());
  const std::int32_t hidden_size = cfg_.hidden_size;
  const std::int32_t num_attention_heads = cfg_.num_attention_heads;
  const std::int32_t num_key_value_heads = cfg_.num_key_value_heads;
  const std::int32_t head_dim = hidden_size / num_attention_heads;
  const std::int32_t kv_hidden_size = num_key_value_heads * head_dim;
  const std::int32_t intermediate_size = cfg_.intermediate_size;

  if (static_cast<std::size_t>(seq_len) * hidden_size != hidden_states.size()) {
    throw std::runtime_error("hidden state size mismatch");
  }
  if (layer_kv_cache.key.size() <
          static_cast<std::size_t>(seq_len) * kv_hidden_size ||
      layer_kv_cache.value.size() <
          static_cast<std::size_t>(seq_len) * kv_hidden_size) {
    throw std::runtime_error("layer kv cache capacity is insufficient");
  }

  std::vector<float> normed(hidden_states.size(), 0.0f);
  LaunchRmsNorm(
      MakeCpuTensor(hidden_states.data(), {seq_len, hidden_size}),
      MakeCpuTensor(input_norm_weight_.data(), {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCpuTensor(normed.data(), {seq_len, hidden_size}));

  std::vector<float> q = RunLinearHost(
      normed, seq_len, q_proj_, gemm, input_workspace, output_workspace);
  std::vector<float> k = RunLinearHost(
      normed, seq_len, k_proj_, gemm, input_workspace, output_workspace);
  std::vector<float> v = RunLinearHost(
      normed, seq_len, v_proj_, gemm, input_workspace, output_workspace);

  LaunchRoPE(
      MakeCpuTensor(q.data(), {seq_len, num_attention_heads, head_dim}),
      MakeCpuTensor(k.data(), {seq_len, num_key_value_heads, head_dim}),
      positions.data(),
      cfg_.rope_theta);

  std::copy(k.begin(), k.end(), layer_kv_cache.key.begin());
  std::copy(v.begin(), v.end(), layer_kv_cache.value.begin());

  std::vector<float> attn_context(
      static_cast<std::size_t>(seq_len) * hidden_size,
      0.0f);
  LaunchDenseAttentionPrefill(
      MakeCpuTensor(q.data(), {seq_len, num_attention_heads, head_dim}),
      MakeCpuTensor(k.data(), {seq_len, num_key_value_heads, head_dim}),
      MakeCpuTensor(v.data(), {seq_len, num_key_value_heads, head_dim}),
      MakeCpuTensor(attn_context.data(), {seq_len, num_attention_heads, head_dim}));

  std::vector<float> attn_output = RunLinearHost(
      attn_context, seq_len, o_proj_, gemm, input_workspace, output_workspace);
  for (std::size_t idx = 0; idx < hidden_states.size(); ++idx) {
    hidden_states[idx] += attn_output[idx];
  }

  std::vector<float> post_attn_norm(hidden_states.size(), 0.0f);
  LaunchRmsNorm(
      MakeCpuTensor(hidden_states.data(), {seq_len, hidden_size}),
      MakeCpuTensor(post_attention_norm_weight_.data(), {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCpuTensor(post_attn_norm.data(), {seq_len, hidden_size}));

  std::vector<float> gate = RunLinearHost(
      post_attn_norm, seq_len, gate_proj_, gemm, input_workspace, output_workspace);
  std::vector<float> up = RunLinearHost(
      post_attn_norm, seq_len, up_proj_, gemm, input_workspace, output_workspace);

  std::vector<float> activated(static_cast<std::size_t>(seq_len) * intermediate_size, 0.0f);
  for (std::size_t idx = 0; idx < activated.size(); ++idx) {
    const float gate_value = gate[idx];
    const float silu = gate_value / (1.0f + std::exp(-gate_value));
    activated[idx] = silu * up[idx];
  }

  std::vector<float> mlp_output = RunLinearHost(
      activated, seq_len, down_proj_, gemm, input_workspace, output_workspace);
  for (std::size_t idx = 0; idx < hidden_states.size(); ++idx) {
    hidden_states[idx] += mlp_output[idx];
  }
}

void DecoderLayer::ForwardDecode(
    std::vector<float>& hidden_state,
    std::int32_t position,
    LayerKVCache& layer_kv_cache,
    GemmRunner& gemm,
    WorkspaceManager& input_workspace,
    WorkspaceManager& output_workspace) const {
  const std::int32_t hidden_size = cfg_.hidden_size;
  const std::int32_t num_attention_heads = cfg_.num_attention_heads;
  const std::int32_t num_key_value_heads = cfg_.num_key_value_heads;
  const std::int32_t head_dim = hidden_size / num_attention_heads;
  const std::int32_t kv_hidden_size = num_key_value_heads * head_dim;
  const std::int32_t intermediate_size = cfg_.intermediate_size;

  if (position < 0) {
    throw std::runtime_error("decode position must be non-negative");
  }
  if (static_cast<std::int32_t>(hidden_state.size()) != hidden_size) {
    throw std::runtime_error("decode hidden state size mismatch");
  }
  if (layer_kv_cache.key.size() <
          static_cast<std::size_t>(position + 1) * kv_hidden_size ||
      layer_kv_cache.value.size() <
          static_cast<std::size_t>(position + 1) * kv_hidden_size) {
    throw std::runtime_error("layer kv cache capacity is insufficient for decode");
  }

  std::vector<float> normed(hidden_size, 0.0f);
  LaunchRmsNorm(
      MakeCpuTensor(hidden_state.data(), {1, hidden_size}),
      MakeCpuTensor(input_norm_weight_.data(), {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCpuTensor(normed.data(), {1, hidden_size}));

  std::vector<float> q = RunLinearHost(
      normed, 1, q_proj_, gemm, input_workspace, output_workspace);
  std::vector<float> k = RunLinearHost(
      normed, 1, k_proj_, gemm, input_workspace, output_workspace);
  std::vector<float> v = RunLinearHost(
      normed, 1, v_proj_, gemm, input_workspace, output_workspace);

  const std::int32_t positions[1] = {position};
  LaunchRoPE(
      MakeCpuTensor(q.data(), {1, num_attention_heads, head_dim}),
      MakeCpuTensor(k.data(), {1, num_key_value_heads, head_dim}),
      positions,
      cfg_.rope_theta);

  const std::size_t cache_offset = static_cast<std::size_t>(position) * kv_hidden_size;
  std::copy(k.begin(), k.end(), layer_kv_cache.key.begin() + cache_offset);
  std::copy(v.begin(), v.end(), layer_kv_cache.value.begin() + cache_offset);

  std::vector<float> attn_context(hidden_size, 0.0f);
  LaunchDenseAttentionDecode(
      MakeCpuTensor(q.data(), {1, num_attention_heads, head_dim}),
      MakeCpuTensor(layer_kv_cache.key.data(), {position + 1, num_key_value_heads, head_dim}),
      MakeCpuTensor(layer_kv_cache.value.data(), {position + 1, num_key_value_heads, head_dim}),
      MakeCpuTensor(attn_context.data(), {1, num_attention_heads, head_dim}));

  std::vector<float> attn_output = RunLinearHost(
      attn_context, 1, o_proj_, gemm, input_workspace, output_workspace);
  for (std::int32_t idx = 0; idx < hidden_size; ++idx) {
    hidden_state[idx] += attn_output[idx];
  }

  std::vector<float> post_attn_norm(hidden_size, 0.0f);
  LaunchRmsNorm(
      MakeCpuTensor(hidden_state.data(), {1, hidden_size}),
      MakeCpuTensor(post_attention_norm_weight_.data(), {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCpuTensor(post_attn_norm.data(), {1, hidden_size}));

  std::vector<float> gate = RunLinearHost(
      post_attn_norm, 1, gate_proj_, gemm, input_workspace, output_workspace);
  std::vector<float> up = RunLinearHost(
      post_attn_norm, 1, up_proj_, gemm, input_workspace, output_workspace);

  std::vector<float> activated(intermediate_size, 0.0f);
  for (std::int32_t idx = 0; idx < intermediate_size; ++idx) {
    const float gate_value = gate[idx];
    const float silu = gate_value / (1.0f + std::exp(-gate_value));
    activated[idx] = silu * up[idx];
  }

  std::vector<float> mlp_output = RunLinearHost(
      activated, 1, down_proj_, gemm, input_workspace, output_workspace);
  for (std::int32_t idx = 0; idx < hidden_size; ++idx) {
    hidden_state[idx] += mlp_output[idx];
  }
}

void DecoderLayer::ForwardPrefillPaged(
    std::vector<float>& hidden_states,
    const std::vector<std::int32_t>& positions,
    const std::vector<TokenBlockLocation>& token_locations,
    PagedKVCache& kv_cache,
    std::int32_t layer_idx,
    GemmRunner& gemm,
    WorkspaceManager& input_workspace,
    WorkspaceManager& output_workspace) const {
  ForwardPrefillPaged(
      hidden_states,
      positions,
      token_locations,
      kv_cache,
      layer_idx,
      gemm,
      input_workspace,
      output_workspace,
      nullptr);
}

void DecoderLayer::ForwardPrefillPaged(
    std::vector<float>& hidden_states,
    const std::vector<std::int32_t>& positions,
    const std::vector<TokenBlockLocation>& token_locations,
    PagedKVCache& kv_cache,
    std::int32_t layer_idx,
    GemmRunner& gemm,
    WorkspaceManager& input_workspace,
    WorkspaceManager& output_workspace,
    cudaStream_t compute_stream) const {
  const std::int32_t seq_len = static_cast<std::int32_t>(positions.size());
  const std::int32_t hidden_size = cfg_.hidden_size;
  const std::int32_t num_attention_heads = cfg_.num_attention_heads;
  const std::int32_t num_key_value_heads = cfg_.num_key_value_heads;
  const std::int32_t head_dim = hidden_size / num_attention_heads;
  const std::int32_t kv_hidden_size = num_key_value_heads * head_dim;
  const std::int32_t intermediate_size = cfg_.intermediate_size;

  if (static_cast<std::size_t>(seq_len) * hidden_size != hidden_states.size()) {
    throw std::runtime_error("hidden state size mismatch");
  }
  if (static_cast<std::int32_t>(token_locations.size()) != seq_len) {
    throw std::runtime_error("paged kv cache token location count mismatch");
  }

  std::vector<float> normed(hidden_states.size(), 0.0f);
  LaunchRmsNorm(
      MakeCpuTensor(hidden_states.data(), {seq_len, hidden_size}),
      MakeCpuTensor(input_norm_weight_.data(), {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCpuTensor(normed.data(), {seq_len, hidden_size}));

  std::vector<float> q = RunLinearHost(
      normed, seq_len, q_proj_, gemm, input_workspace, output_workspace, compute_stream);
  std::vector<float> k = RunLinearHost(
      normed, seq_len, k_proj_, gemm, input_workspace, output_workspace, compute_stream);
  std::vector<float> v = RunLinearHost(
      normed, seq_len, v_proj_, gemm, input_workspace, output_workspace, compute_stream);

  LaunchRoPE(
      MakeCpuTensor(q.data(), {seq_len, num_attention_heads, head_dim}),
      MakeCpuTensor(k.data(), {seq_len, num_key_value_heads, head_dim}),
      positions.data(),
      cfg_.rope_theta);

  for (std::int32_t token_idx = 0; token_idx < seq_len; ++token_idx) {
    const auto token_begin = static_cast<std::size_t>(token_idx) * kv_hidden_size;
    std::vector<float> key_token(
        k.begin() + static_cast<std::ptrdiff_t>(token_begin),
        k.begin() + static_cast<std::ptrdiff_t>(token_begin + kv_hidden_size));
    std::vector<float> value_token(
        v.begin() + static_cast<std::ptrdiff_t>(token_begin),
        v.begin() + static_cast<std::ptrdiff_t>(token_begin + kv_hidden_size));
    kv_cache.WriteToken(
        layer_idx,
        token_locations[static_cast<std::size_t>(token_idx)],
        key_token,
        value_token);
  }

  std::vector<float> attn_context(
      static_cast<std::size_t>(seq_len) * hidden_size,
      0.0f);
  LaunchDenseAttentionPrefill(
      MakeCpuTensor(q.data(), {seq_len, num_attention_heads, head_dim}),
      MakeCpuTensor(k.data(), {seq_len, num_key_value_heads, head_dim}),
      MakeCpuTensor(v.data(), {seq_len, num_key_value_heads, head_dim}),
      MakeCpuTensor(attn_context.data(), {seq_len, num_attention_heads, head_dim}));

  std::vector<float> attn_output = RunLinearHost(
      attn_context, seq_len, o_proj_, gemm, input_workspace, output_workspace, compute_stream);
  for (std::size_t idx = 0; idx < hidden_states.size(); ++idx) {
    hidden_states[idx] += attn_output[idx];
  }

  std::vector<float> post_attn_norm(hidden_states.size(), 0.0f);
  LaunchRmsNorm(
      MakeCpuTensor(hidden_states.data(), {seq_len, hidden_size}),
      MakeCpuTensor(post_attention_norm_weight_.data(), {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCpuTensor(post_attn_norm.data(), {seq_len, hidden_size}));

  std::vector<float> gate = RunLinearHost(
      post_attn_norm,
      seq_len,
      gate_proj_,
      gemm,
      input_workspace,
      output_workspace,
      compute_stream);
  std::vector<float> up = RunLinearHost(
      post_attn_norm, seq_len, up_proj_, gemm, input_workspace, output_workspace, compute_stream);

  std::vector<float> activated(static_cast<std::size_t>(seq_len) * intermediate_size, 0.0f);
  for (std::size_t idx = 0; idx < activated.size(); ++idx) {
    const float gate_value = gate[idx];
    const float silu = gate_value / (1.0f + std::exp(-gate_value));
    activated[idx] = silu * up[idx];
  }

  std::vector<float> mlp_output = RunLinearHost(
      activated, seq_len, down_proj_, gemm, input_workspace, output_workspace, compute_stream);
  for (std::size_t idx = 0; idx < hidden_states.size(); ++idx) {
    hidden_states[idx] += mlp_output[idx];
  }
}

void DecoderLayer::ForwardPrefillPagedChunk(
    std::vector<float>& hidden_states,
    const std::vector<std::int32_t>& positions,
    const std::vector<TokenBlockLocation>& token_locations,
    const DecodeAttentionMetadata& attention_metadata,
    std::int32_t chunk_start,
    PagedKVCache& kv_cache,
    std::int32_t layer_idx,
    GemmRunner& gemm,
    WorkspaceManager& input_workspace,
    WorkspaceManager& output_workspace) const {
  ForwardPrefillPagedChunk(
      hidden_states,
      positions,
      token_locations,
      attention_metadata,
      chunk_start,
      kv_cache,
      layer_idx,
      gemm,
      input_workspace,
      output_workspace,
      nullptr);
}

void DecoderLayer::ForwardPrefillPagedChunk(
    std::vector<float>& hidden_states,
    const std::vector<std::int32_t>& positions,
    const std::vector<TokenBlockLocation>& token_locations,
    const DecodeAttentionMetadata& attention_metadata,
    std::int32_t chunk_start,
    PagedKVCache& kv_cache,
    std::int32_t layer_idx,
    GemmRunner& gemm,
    WorkspaceManager& input_workspace,
    WorkspaceManager& output_workspace,
    cudaStream_t compute_stream) const {
  const std::int32_t seq_len = static_cast<std::int32_t>(positions.size());
  const std::int32_t hidden_size = cfg_.hidden_size;
  const std::int32_t num_attention_heads = cfg_.num_attention_heads;
  const std::int32_t num_key_value_heads = cfg_.num_key_value_heads;
  const std::int32_t head_dim = hidden_size / num_attention_heads;
  const std::int32_t kv_hidden_size = num_key_value_heads * head_dim;
  const std::int32_t intermediate_size = cfg_.intermediate_size;

  if (chunk_start < 0) {
    throw std::runtime_error("paged chunk prefill start must be non-negative");
  }
  if (static_cast<std::size_t>(seq_len) * hidden_size != hidden_states.size()) {
    throw std::runtime_error("hidden state size mismatch");
  }
  if (static_cast<std::int32_t>(token_locations.size()) != seq_len) {
    throw std::runtime_error("paged kv cache token location count mismatch");
  }

  std::vector<float> normed(hidden_states.size(), 0.0f);
  LaunchRmsNorm(
      MakeCpuTensor(hidden_states.data(), {seq_len, hidden_size}),
      MakeCpuTensor(input_norm_weight_.data(), {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCpuTensor(normed.data(), {seq_len, hidden_size}));

  std::vector<float> q = RunLinearHost(
      normed, seq_len, q_proj_, gemm, input_workspace, output_workspace, compute_stream);
  std::vector<float> k = RunLinearHost(
      normed, seq_len, k_proj_, gemm, input_workspace, output_workspace, compute_stream);
  std::vector<float> v = RunLinearHost(
      normed, seq_len, v_proj_, gemm, input_workspace, output_workspace, compute_stream);

  LaunchRoPE(
      MakeCpuTensor(q.data(), {seq_len, num_attention_heads, head_dim}),
      MakeCpuTensor(k.data(), {seq_len, num_key_value_heads, head_dim}),
      positions.data(),
      cfg_.rope_theta);

  for (std::int32_t token_idx = 0; token_idx < seq_len; ++token_idx) {
    const auto token_begin = static_cast<std::size_t>(token_idx) * kv_hidden_size;
    std::vector<float> key_token(
        k.begin() + static_cast<std::ptrdiff_t>(token_begin),
        k.begin() + static_cast<std::ptrdiff_t>(token_begin + kv_hidden_size));
    std::vector<float> value_token(
        v.begin() + static_cast<std::ptrdiff_t>(token_begin),
        v.begin() + static_cast<std::ptrdiff_t>(token_begin + kv_hidden_size));
    kv_cache.WriteToken(
        layer_idx,
        token_locations[static_cast<std::size_t>(token_idx)],
        key_token,
        value_token);
  }

  const auto& layer_cache = kv_cache.Layer(layer_idx);
  std::vector<float> attn_context(
      static_cast<std::size_t>(seq_len) * hidden_size,
      0.0f);
  LaunchPagedAttentionPrefill(
      MakeCpuTensor(q.data(), {seq_len, num_attention_heads, head_dim}),
      MakeCpuTensor(
          layer_cache.key_pool.data(),
          {kv_cache.total_block_count(), num_key_value_heads, kv_cache.block_tokens(), head_dim}),
      MakeCpuTensor(
          layer_cache.value_pool.data(),
          {kv_cache.total_block_count(), num_key_value_heads, kv_cache.block_tokens(), head_dim}),
      attention_metadata,
      chunk_start,
      MakeCpuTensor(attn_context.data(), {seq_len, num_attention_heads, head_dim}));

  std::vector<float> attn_output = RunLinearHost(
      attn_context, seq_len, o_proj_, gemm, input_workspace, output_workspace, compute_stream);
  for (std::size_t idx = 0; idx < hidden_states.size(); ++idx) {
    hidden_states[idx] += attn_output[idx];
  }

  std::vector<float> post_attn_norm(hidden_states.size(), 0.0f);
  LaunchRmsNorm(
      MakeCpuTensor(hidden_states.data(), {seq_len, hidden_size}),
      MakeCpuTensor(post_attention_norm_weight_.data(), {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCpuTensor(post_attn_norm.data(), {seq_len, hidden_size}));

  std::vector<float> gate = RunLinearHost(
      post_attn_norm,
      seq_len,
      gate_proj_,
      gemm,
      input_workspace,
      output_workspace,
      compute_stream);
  std::vector<float> up = RunLinearHost(
      post_attn_norm, seq_len, up_proj_, gemm, input_workspace, output_workspace, compute_stream);

  std::vector<float> activated(static_cast<std::size_t>(seq_len) * intermediate_size, 0.0f);
  for (std::size_t idx = 0; idx < activated.size(); ++idx) {
    const float gate_value = gate[idx];
    const float silu = gate_value / (1.0f + std::exp(-gate_value));
    activated[idx] = silu * up[idx];
  }

  std::vector<float> mlp_output = RunLinearHost(
      activated, seq_len, down_proj_, gemm, input_workspace, output_workspace, compute_stream);
  for (std::size_t idx = 0; idx < hidden_states.size(); ++idx) {
    hidden_states[idx] += mlp_output[idx];
  }
}

void DecoderLayer::ForwardPrefillPagedPackedGroup(
    std::vector<float>& hidden_states,
    const std::vector<std::int32_t>& positions,
    const std::vector<TokenBlockLocation>& token_locations,
    const PackedPrefillAttentionMetadata& attention_metadata,
    PagedKVCache& kv_cache,
    std::int32_t layer_idx,
    GemmRunner& gemm,
    WorkspaceManager& input_workspace,
    WorkspaceManager& output_workspace) const {
  ForwardPrefillPagedPackedGroup(
      hidden_states,
      positions,
      token_locations,
      attention_metadata,
      kv_cache,
      layer_idx,
      gemm,
      input_workspace,
      output_workspace,
      nullptr);
}

void DecoderLayer::ForwardPrefillPagedPackedGroup(
    std::vector<float>& hidden_states,
    const std::vector<std::int32_t>& positions,
    const std::vector<TokenBlockLocation>& token_locations,
    const PackedPrefillAttentionMetadata& attention_metadata,
    PagedKVCache& kv_cache,
    std::int32_t layer_idx,
    GemmRunner& gemm,
    WorkspaceManager& input_workspace,
    WorkspaceManager& output_workspace,
    cudaStream_t compute_stream) const {
  const std::int32_t seq_len = static_cast<std::int32_t>(positions.size());
  const std::int32_t hidden_size = cfg_.hidden_size;
  const std::int32_t num_attention_heads = cfg_.num_attention_heads;
  const std::int32_t num_key_value_heads = cfg_.num_key_value_heads;
  const std::int32_t head_dim = hidden_size / num_attention_heads;
  const std::int32_t kv_hidden_size = num_key_value_heads * head_dim;
  const std::int32_t intermediate_size = cfg_.intermediate_size;

  if (seq_len <= 0) {
    throw std::runtime_error("packed prefill group must contain at least one token");
  }
  if (static_cast<std::size_t>(seq_len) * hidden_size != hidden_states.size()) {
    throw std::runtime_error("hidden state size mismatch");
  }
  if (static_cast<std::int32_t>(token_locations.size()) != seq_len) {
    throw std::runtime_error("paged kv cache token location count mismatch");
  }
  if (attention_metadata.packed_token_count != seq_len) {
    throw std::runtime_error("packed prefill attention metadata must match the token count");
  }

  std::vector<float> normed(hidden_states.size(), 0.0f);
  LaunchRmsNorm(
      MakeCpuTensor(hidden_states.data(), {seq_len, hidden_size}),
      MakeCpuTensor(input_norm_weight_.data(), {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCpuTensor(normed.data(), {seq_len, hidden_size}));

  std::vector<float> q = RunLinearHost(
      normed, seq_len, q_proj_, gemm, input_workspace, output_workspace, compute_stream);
  std::vector<float> k = RunLinearHost(
      normed, seq_len, k_proj_, gemm, input_workspace, output_workspace, compute_stream);
  std::vector<float> v = RunLinearHost(
      normed, seq_len, v_proj_, gemm, input_workspace, output_workspace, compute_stream);

  LaunchRoPE(
      MakeCpuTensor(q.data(), {seq_len, num_attention_heads, head_dim}),
      MakeCpuTensor(k.data(), {seq_len, num_key_value_heads, head_dim}),
      positions.data(),
      cfg_.rope_theta);

  for (std::int32_t token_idx = 0; token_idx < seq_len; ++token_idx) {
    const auto token_begin = static_cast<std::size_t>(token_idx) * kv_hidden_size;
    std::vector<float> key_token(
        k.begin() + static_cast<std::ptrdiff_t>(token_begin),
        k.begin() + static_cast<std::ptrdiff_t>(token_begin + kv_hidden_size));
    std::vector<float> value_token(
        v.begin() + static_cast<std::ptrdiff_t>(token_begin),
        v.begin() + static_cast<std::ptrdiff_t>(token_begin + kv_hidden_size));
    kv_cache.WriteToken(
        layer_idx,
        token_locations[static_cast<std::size_t>(token_idx)],
        key_token,
        value_token);
  }

  const auto& layer_cache = kv_cache.Layer(layer_idx);
  std::vector<float> attn_context(
      static_cast<std::size_t>(seq_len) * hidden_size,
      0.0f);
  LaunchPagedAttentionPackedPrefill(
      MakeCpuTensor(q.data(), {seq_len, num_attention_heads, head_dim}),
      MakeCpuTensor(
          layer_cache.key_pool.data(),
          {kv_cache.total_block_count(), num_key_value_heads, kv_cache.block_tokens(), head_dim}),
      MakeCpuTensor(
          layer_cache.value_pool.data(),
          {kv_cache.total_block_count(), num_key_value_heads, kv_cache.block_tokens(), head_dim}),
      attention_metadata,
      MakeCpuTensor(attn_context.data(), {seq_len, num_attention_heads, head_dim}));

  std::vector<float> attn_output = RunLinearHost(
      attn_context, seq_len, o_proj_, gemm, input_workspace, output_workspace, compute_stream);
  for (std::size_t idx = 0; idx < hidden_states.size(); ++idx) {
    hidden_states[idx] += attn_output[idx];
  }

  std::vector<float> post_attn_norm(hidden_states.size(), 0.0f);
  LaunchRmsNorm(
      MakeCpuTensor(hidden_states.data(), {seq_len, hidden_size}),
      MakeCpuTensor(post_attention_norm_weight_.data(), {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCpuTensor(post_attn_norm.data(), {seq_len, hidden_size}));

  std::vector<float> gate = RunLinearHost(
      post_attn_norm,
      seq_len,
      gate_proj_,
      gemm,
      input_workspace,
      output_workspace,
      compute_stream);
  std::vector<float> up = RunLinearHost(
      post_attn_norm, seq_len, up_proj_, gemm, input_workspace, output_workspace, compute_stream);

  std::vector<float> activated(static_cast<std::size_t>(seq_len) * intermediate_size, 0.0f);
  for (std::size_t idx = 0; idx < activated.size(); ++idx) {
    const float gate_value = gate[idx];
    const float silu = gate_value / (1.0f + std::exp(-gate_value));
    activated[idx] = silu * up[idx];
  }

  std::vector<float> mlp_output = RunLinearHost(
      activated, seq_len, down_proj_, gemm, input_workspace, output_workspace, compute_stream);
  for (std::size_t idx = 0; idx < hidden_states.size(); ++idx) {
    hidden_states[idx] += mlp_output[idx];
  }
}

void DecoderLayer::ForwardPrefillPagedPackedGroupDevice(
    float* hidden_states_device,
    const std::vector<std::int32_t>& positions,
    const std::vector<TokenBlockLocation>& token_locations,
    const PackedPrefillAttentionMetadata& attention_metadata,
    PackedPrefillCudaKernelMode cuda_kernel_mode,
    PackedPrefillAttentionLaunchStats* launch_stats,
    PagedKVCache& kv_cache,
    std::int32_t layer_idx,
    GemmRunner& gemm,
    WorkspaceManager& input_workspace,
    WorkspaceManager& output_workspace) const {
  ForwardPrefillPagedPackedGroupDevice(
      hidden_states_device,
      positions,
      token_locations,
      attention_metadata,
      cuda_kernel_mode,
      launch_stats,
      kv_cache,
      layer_idx,
      gemm,
      input_workspace,
      output_workspace,
      nullptr);
}

void DecoderLayer::ForwardPrefillPagedPackedGroupDevice(
    float* hidden_states_device,
    const std::vector<std::int32_t>& positions,
    const std::vector<TokenBlockLocation>& token_locations,
    const PackedPrefillAttentionMetadata& attention_metadata,
    PackedPrefillCudaKernelMode cuda_kernel_mode,
    PackedPrefillAttentionLaunchStats* launch_stats,
    PagedKVCache& kv_cache,
    std::int32_t layer_idx,
    GemmRunner& gemm,
    WorkspaceManager& input_workspace,
    WorkspaceManager& output_workspace,
    cudaStream_t compute_stream) const {
  (void)input_workspace;
  (void)output_workspace;

  const std::int32_t seq_len = static_cast<std::int32_t>(positions.size());
  const std::int32_t hidden_size = cfg_.hidden_size;
  const std::int32_t num_attention_heads = cfg_.num_attention_heads;
  const std::int32_t num_key_value_heads = cfg_.num_key_value_heads;
  const std::int32_t head_dim = hidden_size / num_attention_heads;
  const std::int32_t kv_hidden_size = num_key_value_heads * head_dim;
  const std::int32_t intermediate_size = cfg_.intermediate_size;
  const cudaStream_t device_stream = compute_stream;

  if (hidden_states_device == nullptr) {
    throw std::runtime_error("packed prefill device path received null hidden states");
  }
  if (seq_len <= 0) {
    throw std::runtime_error("packed prefill group must contain at least one token");
  }
  if (static_cast<std::int32_t>(token_locations.size()) != seq_len) {
    throw std::runtime_error("paged kv cache token location count mismatch");
  }
  if (attention_metadata.packed_token_count != seq_len) {
    throw std::runtime_error("packed prefill attention metadata must match the token count");
  }

  DeviceBuffer normed;
  DeviceBuffer q;
  DeviceBuffer k;
  DeviceBuffer v;
  DeviceBuffer attn_context;
  DeviceBuffer attn_output;
  DeviceBuffer post_attn_norm;
  DeviceBuffer gate;
  DeviceBuffer up;
  DeviceBuffer activated;
  DeviceBuffer mlp_output;

  const std::size_t hidden_bytes =
      static_cast<std::size_t>(seq_len) * hidden_size * sizeof(float);
  normed.AllocateBytes(hidden_bytes);
  LaunchRmsNorm(
      MakeCudaTensor(hidden_states_device, {seq_len, hidden_size}),
      MakeCudaTensor(
          static_cast<const float*>(input_norm_weight_device_.data()),
          {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCudaTensor(static_cast<float*>(normed.data()), {seq_len, hidden_size}),
      device_stream);

  RunLinearDevice(
      static_cast<const float*>(normed.data()),
      seq_len,
      q_proj_,
      gemm,
      q,
      device_stream);
  RunLinearDevice(
      static_cast<const float*>(normed.data()),
      seq_len,
      k_proj_,
      gemm,
      k,
      device_stream);
  RunLinearDevice(
      static_cast<const float*>(normed.data()),
      seq_len,
      v_proj_,
      gemm,
      v,
      device_stream);

  LaunchRoPE(
      MakeCudaTensor(
          static_cast<float*>(q.data()),
          {seq_len, num_attention_heads, head_dim}),
      MakeCudaTensor(
          static_cast<float*>(k.data()),
          {seq_len, num_key_value_heads, head_dim}),
      positions.data(),
      cfg_.rope_theta,
      device_stream);

  for (std::int32_t token_idx = 0; token_idx < seq_len; ++token_idx) {
    const std::size_t token_begin = static_cast<std::size_t>(token_idx) * kv_hidden_size;
    kv_cache.WriteTokenDevice(
        layer_idx,
        token_locations[static_cast<std::size_t>(token_idx)],
        static_cast<const float*>(k.data()) + token_begin,
        static_cast<const float*>(v.data()) + token_begin,
        device_stream);
  }

  attn_context.AllocateBytes(hidden_bytes);
  PackedPrefillAttentionLaunchOptions launch_options;
  launch_options.cuda_kernel_mode = cuda_kernel_mode;
  PackedPrefillAttentionLaunchStats local_launch_stats;
  LaunchPagedAttentionPackedPrefill(
      MakeCudaTensor(
          static_cast<const float*>(q.data()),
          {seq_len, num_attention_heads, head_dim}),
      kv_cache.LayerKeyDeviceTensor(layer_idx),
      kv_cache.LayerValueDeviceTensor(layer_idx),
      attention_metadata,
      launch_options,
      &local_launch_stats,
      MakeCudaTensor(
          static_cast<float*>(attn_context.data()),
          {seq_len, num_attention_heads, head_dim}),
      device_stream);
  if (launch_stats != nullptr) {
    *launch_stats = local_launch_stats;
  }

  RunLinearDevice(
      static_cast<const float*>(attn_context.data()),
      seq_len,
      o_proj_,
      gemm,
      attn_output,
      device_stream);
  LaunchResidualAdd(
      MakeCudaTensor(hidden_states_device, {seq_len, hidden_size}),
      MakeCudaTensor(
          static_cast<const float*>(attn_output.data()),
          {seq_len, hidden_size}),
      device_stream);

  post_attn_norm.AllocateBytes(hidden_bytes);
  LaunchRmsNorm(
      MakeCudaTensor(hidden_states_device, {seq_len, hidden_size}),
      MakeCudaTensor(
          static_cast<const float*>(post_attention_norm_weight_device_.data()),
          {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCudaTensor(
          static_cast<float*>(post_attn_norm.data()),
          {seq_len, hidden_size}),
      device_stream);

  RunLinearDevice(
      static_cast<const float*>(post_attn_norm.data()),
      seq_len,
      gate_proj_,
      gemm,
      gate,
      device_stream);
  RunLinearDevice(
      static_cast<const float*>(post_attn_norm.data()),
      seq_len,
      up_proj_,
      gemm,
      up,
      device_stream);

  activated.AllocateBytes(
      static_cast<std::size_t>(seq_len) * intermediate_size * sizeof(float));
  LaunchSiluMul(
      MakeCudaTensor(
          static_cast<const float*>(gate.data()),
          {seq_len, intermediate_size}),
      MakeCudaTensor(
          static_cast<const float*>(up.data()),
          {seq_len, intermediate_size}),
      MakeCudaTensor(
          static_cast<float*>(activated.data()),
          {seq_len, intermediate_size}),
      device_stream);

  RunLinearDevice(
      static_cast<const float*>(activated.data()),
      seq_len,
      down_proj_,
      gemm,
      mlp_output,
      device_stream);
  LaunchResidualAdd(
      MakeCudaTensor(hidden_states_device, {seq_len, hidden_size}),
      MakeCudaTensor(
          static_cast<const float*>(mlp_output.data()),
          {seq_len, hidden_size}),
      device_stream);
}

void DecoderLayer::ForwardDecodePaged(
    std::vector<float>& hidden_state,
    std::int32_t position,
    const TokenBlockLocation& token_location,
    const DecodeAttentionMetadata& attention_metadata,
    PagedKVCache& kv_cache,
    std::int32_t layer_idx,
    GemmRunner& gemm,
    WorkspaceManager& input_workspace,
    WorkspaceManager& output_workspace) const {
  ForwardDecodePaged(
      hidden_state,
      position,
      token_location,
      attention_metadata,
      kv_cache,
      layer_idx,
      gemm,
      input_workspace,
      output_workspace,
      nullptr);
}

void DecoderLayer::ForwardDecodePagedDevice(
    float* hidden_state_device,
    const std::int32_t* device_position,
    const std::int32_t* device_kv_seq_len,
    const std::int32_t* device_block_table,
    std::int32_t num_blocks,
    PagedKVCache& kv_cache,
    std::int32_t layer_idx,
    GemmRunner& gemm,
    cudaStream_t compute_stream) const {
  const std::int32_t hidden_size = cfg_.hidden_size;
  const std::int32_t num_attention_heads = cfg_.num_attention_heads;
  const std::int32_t num_key_value_heads = cfg_.num_key_value_heads;
  const std::int32_t head_dim = hidden_size / num_attention_heads;
  const std::int32_t kv_hidden_size = num_key_value_heads * head_dim;
  const std::int32_t intermediate_size = cfg_.intermediate_size;
  const cudaStream_t device_stream = compute_stream;

  if (hidden_state_device == nullptr || device_position == nullptr || device_kv_seq_len == nullptr ||
      device_block_table == nullptr) {
    throw std::runtime_error("decode graph device path received a null pointer");
  }

  const std::size_t hidden_bytes = static_cast<std::size_t>(hidden_size) * sizeof(float);
  const std::size_t kv_hidden_bytes =
      static_cast<std::size_t>(kv_hidden_size) * sizeof(float);
  const std::size_t intermediate_bytes =
      static_cast<std::size_t>(intermediate_size) * sizeof(float);

  decode_normed_device_.ReserveBytes(hidden_bytes);
  decode_q_device_.ReserveBytes(hidden_bytes);
  decode_k_device_.ReserveBytes(kv_hidden_bytes);
  decode_v_device_.ReserveBytes(kv_hidden_bytes);
  decode_attn_context_device_.ReserveBytes(hidden_bytes);
  decode_post_attn_norm_device_.ReserveBytes(hidden_bytes);
  decode_gate_device_.ReserveBytes(intermediate_bytes);
  decode_up_device_.ReserveBytes(intermediate_bytes);
  decode_activated_device_.ReserveBytes(intermediate_bytes);

  auto rethrow_with_context = [](const char* step, const std::exception& ex) {
    throw std::runtime_error(std::string("ForwardDecodePagedDevice ") + step + ": " + ex.what());
  };

  try {
    LaunchRmsNorm(
        MakeCudaTensor(hidden_state_device, {1, hidden_size}),
        MakeCudaTensor(
            static_cast<const float*>(input_norm_weight_device_.data()),
            {hidden_size}),
        cfg_.rms_norm_eps,
        MakeCudaTensor(
            static_cast<float*>(decode_normed_device_.data()),
            {1, hidden_size}),
        device_stream);
  } catch (const std::exception& ex) {
    rethrow_with_context("input_rmsnorm", ex);
  }

  try {
    RunLinearDevice(
        static_cast<const float*>(decode_normed_device_.data()),
        1,
        q_proj_,
        gemm,
        decode_q_device_,
        device_stream);
    RunLinearDevice(
        static_cast<const float*>(decode_normed_device_.data()),
        1,
        k_proj_,
        gemm,
        decode_k_device_,
        device_stream);
    RunLinearDevice(
        static_cast<const float*>(decode_normed_device_.data()),
        1,
        v_proj_,
        gemm,
        decode_v_device_,
        device_stream);
  } catch (const std::exception& ex) {
    rethrow_with_context("qkv_linear", ex);
  }

  try {
    LaunchRoPEDevicePositions(
        MakeCudaTensor(
            static_cast<float*>(decode_q_device_.data()),
            {1, num_attention_heads, head_dim}),
        MakeCudaTensor(
            static_cast<float*>(decode_k_device_.data()),
            {1, num_key_value_heads, head_dim}),
        device_position,
        cfg_.rope_theta,
        device_stream);
  } catch (const std::exception& ex) {
    rethrow_with_context("rope", ex);
  }

  try {
    LaunchPagedKVWriteTokenDevice(
        kv_cache.LayerKeyDeviceTensor(layer_idx),
        kv_cache.LayerValueDeviceTensor(layer_idx),
        device_block_table,
        num_blocks,
        device_kv_seq_len,
        static_cast<const float*>(decode_k_device_.data()),
        static_cast<const float*>(decode_v_device_.data()),
        device_stream);
  } catch (const std::exception& ex) {
    rethrow_with_context("kv_write", ex);
  }

  try {
    LaunchPagedAttentionDecodeDevice(
        MakeCudaTensor(
            static_cast<const float*>(decode_q_device_.data()),
            {1, num_attention_heads, head_dim}),
        kv_cache.LayerKeyDeviceTensor(layer_idx),
        kv_cache.LayerValueDeviceTensor(layer_idx),
        device_block_table,
        num_blocks,
        device_kv_seq_len,
        MakeCudaTensor(
            static_cast<float*>(decode_attn_context_device_.data()),
            {1, num_attention_heads, head_dim}),
        device_stream);
  } catch (const std::exception& ex) {
    rethrow_with_context("paged_attention_decode", ex);
  }

  try {
    RunLinearDevice(
        static_cast<const float*>(decode_attn_context_device_.data()),
        1,
        o_proj_,
        gemm,
        decode_attn_output_device_,
        device_stream);
    LaunchResidualAdd(
        MakeCudaTensor(hidden_state_device, {1, hidden_size}),
        MakeCudaTensor(
            static_cast<const float*>(decode_attn_output_device_.data()),
            {1, hidden_size}),
        device_stream);
  } catch (const std::exception& ex) {
    rethrow_with_context("attn_output", ex);
  }

  try {
    LaunchRmsNorm(
        MakeCudaTensor(hidden_state_device, {1, hidden_size}),
        MakeCudaTensor(
            static_cast<const float*>(post_attention_norm_weight_device_.data()),
            {hidden_size}),
        cfg_.rms_norm_eps,
        MakeCudaTensor(
            static_cast<float*>(decode_post_attn_norm_device_.data()),
            {1, hidden_size}),
        device_stream);
  } catch (const std::exception& ex) {
    rethrow_with_context("post_attn_rmsnorm", ex);
  }

  try {
    RunLinearDevice(
        static_cast<const float*>(decode_post_attn_norm_device_.data()),
        1,
        gate_proj_,
        gemm,
        decode_gate_device_,
        device_stream);
    RunLinearDevice(
        static_cast<const float*>(decode_post_attn_norm_device_.data()),
        1,
        up_proj_,
        gemm,
        decode_up_device_,
        device_stream);
    LaunchSiluMul(
        MakeCudaTensor(
            static_cast<const float*>(decode_gate_device_.data()),
            {1, intermediate_size}),
        MakeCudaTensor(
            static_cast<const float*>(decode_up_device_.data()),
            {1, intermediate_size}),
        MakeCudaTensor(
            static_cast<float*>(decode_activated_device_.data()),
            {1, intermediate_size}),
        device_stream);
    RunLinearDevice(
        static_cast<const float*>(decode_activated_device_.data()),
        1,
        down_proj_,
        gemm,
        decode_mlp_output_device_,
        device_stream);
    LaunchResidualAdd(
        MakeCudaTensor(hidden_state_device, {1, hidden_size}),
        MakeCudaTensor(
            static_cast<const float*>(decode_mlp_output_device_.data()),
            {1, hidden_size}),
        device_stream);
  } catch (const std::exception& ex) {
    rethrow_with_context("mlp", ex);
  }
}

void DecoderLayer::ForwardDecodePaged(
    std::vector<float>& hidden_state,
    std::int32_t position,
    const TokenBlockLocation& token_location,
    const DecodeAttentionMetadata& attention_metadata,
    PagedKVCache& kv_cache,
    std::int32_t layer_idx,
    GemmRunner& gemm,
    WorkspaceManager& input_workspace,
    WorkspaceManager& output_workspace,
    cudaStream_t compute_stream) const {
  const std::int32_t hidden_size = cfg_.hidden_size;
  const std::int32_t num_attention_heads = cfg_.num_attention_heads;
  const std::int32_t num_key_value_heads = cfg_.num_key_value_heads;
  const std::int32_t head_dim = hidden_size / num_attention_heads;
  const std::int32_t kv_hidden_size = num_key_value_heads * head_dim;
  const std::int32_t intermediate_size = cfg_.intermediate_size;

  if (position < 0) {
    throw std::runtime_error("decode position must be non-negative");
  }
  if (static_cast<std::int32_t>(hidden_state.size()) != hidden_size) {
    throw std::runtime_error("decode hidden state size mismatch");
  }

  std::vector<float> normed(hidden_size, 0.0f);
  LaunchRmsNorm(
      MakeCpuTensor(hidden_state.data(), {1, hidden_size}),
      MakeCpuTensor(input_norm_weight_.data(), {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCpuTensor(normed.data(), {1, hidden_size}));

  std::vector<float> q = RunLinearHost(
      normed, 1, q_proj_, gemm, input_workspace, output_workspace, compute_stream);
  std::vector<float> k = RunLinearHost(
      normed, 1, k_proj_, gemm, input_workspace, output_workspace, compute_stream);
  std::vector<float> v = RunLinearHost(
      normed, 1, v_proj_, gemm, input_workspace, output_workspace, compute_stream);

  const std::int32_t positions[1] = {position};
  LaunchRoPE(
      MakeCpuTensor(q.data(), {1, num_attention_heads, head_dim}),
      MakeCpuTensor(k.data(), {1, num_key_value_heads, head_dim}),
      positions,
      cfg_.rope_theta);

  kv_cache.WriteToken(layer_idx, token_location, k, v);
  const auto& layer_cache = kv_cache.Layer(layer_idx);

  std::vector<float> attn_context(hidden_size, 0.0f);
  LaunchPagedAttentionDecode(
      MakeCpuTensor(q.data(), {1, num_attention_heads, head_dim}),
      MakeCpuTensor(
          layer_cache.key_pool.data(),
          {kv_cache.total_block_count(), num_key_value_heads, kv_cache.block_tokens(), head_dim}),
      MakeCpuTensor(
          layer_cache.value_pool.data(),
          {kv_cache.total_block_count(), num_key_value_heads, kv_cache.block_tokens(), head_dim}),
      attention_metadata,
      MakeCpuTensor(attn_context.data(), {1, num_attention_heads, head_dim}));

  std::vector<float> attn_output = RunLinearHost(
      attn_context, 1, o_proj_, gemm, input_workspace, output_workspace, compute_stream);
  for (std::int32_t idx = 0; idx < hidden_size; ++idx) {
    hidden_state[idx] += attn_output[idx];
  }

  std::vector<float> post_attn_norm(hidden_size, 0.0f);
  LaunchRmsNorm(
      MakeCpuTensor(hidden_state.data(), {1, hidden_size}),
      MakeCpuTensor(post_attention_norm_weight_.data(), {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCpuTensor(post_attn_norm.data(), {1, hidden_size}));

  std::vector<float> gate = RunLinearHost(
      post_attn_norm, 1, gate_proj_, gemm, input_workspace, output_workspace, compute_stream);
  std::vector<float> up = RunLinearHost(
      post_attn_norm, 1, up_proj_, gemm, input_workspace, output_workspace, compute_stream);

  std::vector<float> activated(intermediate_size, 0.0f);
  for (std::int32_t idx = 0; idx < intermediate_size; ++idx) {
    const float gate_value = gate[idx];
    const float silu = gate_value / (1.0f + std::exp(-gate_value));
    activated[idx] = silu * up[idx];
  }

  std::vector<float> mlp_output = RunLinearHost(
      activated, 1, down_proj_, gemm, input_workspace, output_workspace, compute_stream);
  for (std::int32_t idx = 0; idx < hidden_size; ++idx) {
    hidden_state[idx] += mlp_output[idx];
  }
}

}  // namespace mytrue_vllm
