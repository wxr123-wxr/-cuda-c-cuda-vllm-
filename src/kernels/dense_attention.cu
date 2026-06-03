#include "kernels/launchers.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace mytrue_vllm {

namespace {

const float* TokenHeadPtr(
    const float* base,
    std::int32_t token_idx,
    std::int32_t num_heads,
    std::int32_t head_idx,
    std::int32_t head_dim) {
  return base + (static_cast<std::size_t>(token_idx) * num_heads + head_idx) * head_dim;
}

}  // namespace

void LaunchDenseAttentionPrefill(
    const TensorView& q,
    const TensorView& k,
    const TensorView& v,
    TensorView output) {
  if (q.dtype != DType::kFloat32 || k.dtype != DType::kFloat32 ||
      v.dtype != DType::kFloat32 || output.dtype != DType::kFloat32) {
    throw std::runtime_error("LaunchDenseAttentionPrefill only supports float32");
  }
  if (q.device != DeviceType::kCPU || k.device != DeviceType::kCPU ||
      v.device != DeviceType::kCPU || output.device != DeviceType::kCPU) {
    throw std::runtime_error("LaunchDenseAttentionPrefill only supports CPU tensors");
  }
  if (q.shape.size() != 3 || k.shape.size() != 3 || v.shape.size() != 3 ||
      output.shape != q.shape) {
    throw std::runtime_error("LaunchDenseAttentionPrefill received invalid shapes");
  }

  const std::int32_t seq_len = static_cast<std::int32_t>(q.shape[0]);
  const std::int32_t num_attention_heads = static_cast<std::int32_t>(q.shape[1]);
  const std::int32_t num_key_value_heads = static_cast<std::int32_t>(k.shape[1]);
  const std::int32_t head_dim = static_cast<std::int32_t>(q.shape[2]);

  if (v.shape != k.shape || k.shape[0] != q.shape[0] || k.shape[2] != q.shape[2] ||
      num_attention_heads % num_key_value_heads != 0) {
    throw std::runtime_error("LaunchDenseAttentionPrefill received incompatible q/k/v tensors");
  }

  const std::int32_t group_size = num_attention_heads / num_key_value_heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const auto* q_ptr = static_cast<const float*>(q.data);
  const auto* k_ptr = static_cast<const float*>(k.data);
  const auto* v_ptr = static_cast<const float*>(v.data);
  auto* out_ptr = static_cast<float*>(output.data);

  std::fill(
      out_ptr,
      out_ptr + static_cast<std::size_t>(seq_len) * num_attention_heads * head_dim,
      0.0f);
  std::vector<float> scores(seq_len, 0.0f);

  for (std::int32_t head = 0; head < num_attention_heads; ++head) {
    const std::int32_t kv_head = head / group_size;
    for (std::int32_t query_pos = 0; query_pos < seq_len; ++query_pos) {
      const float* q_vec = TokenHeadPtr(q_ptr, query_pos, num_attention_heads, head, head_dim);

      float max_score = -std::numeric_limits<float>::infinity();
      for (std::int32_t key_pos = 0; key_pos <= query_pos; ++key_pos) {
        const float* k_vec =
            TokenHeadPtr(k_ptr, key_pos, num_key_value_heads, kv_head, head_dim);
        float score = 0.0f;
        for (std::int32_t dim = 0; dim < head_dim; ++dim) {
          score += q_vec[dim] * k_vec[dim];
        }
        score *= scale;
        scores[key_pos] = score;
        max_score = std::max(max_score, score);
      }

      float denom = 0.0f;
      for (std::int32_t key_pos = 0; key_pos <= query_pos; ++key_pos) {
        scores[key_pos] = std::exp(scores[key_pos] - max_score);
        denom += scores[key_pos];
      }

      float* out_vec = out_ptr +
                       (static_cast<std::size_t>(query_pos) * num_attention_heads + head) *
                           head_dim;
      for (std::int32_t key_pos = 0; key_pos <= query_pos; ++key_pos) {
        const float weight = scores[key_pos] / denom;
        const float* v_vec =
            TokenHeadPtr(v_ptr, key_pos, num_key_value_heads, kv_head, head_dim);
        for (std::int32_t dim = 0; dim < head_dim; ++dim) {
          out_vec[dim] += weight * v_vec[dim];
        }
      }
    }
  }
}

void LaunchDenseAttentionDecode(
    const TensorView& q,
    const TensorView& k,
    const TensorView& v,
    TensorView output) {
  if (q.dtype != DType::kFloat32 || k.dtype != DType::kFloat32 ||
      v.dtype != DType::kFloat32 || output.dtype != DType::kFloat32) {
    throw std::runtime_error("LaunchDenseAttentionDecode only supports float32");
  }
  if (q.device != DeviceType::kCPU || k.device != DeviceType::kCPU ||
      v.device != DeviceType::kCPU || output.device != DeviceType::kCPU) {
    throw std::runtime_error("LaunchDenseAttentionDecode only supports CPU tensors");
  }
  if (q.shape.size() != 3 || k.shape.size() != 3 || v.shape.size() != 3 ||
      output.shape != q.shape) {
    throw std::runtime_error("LaunchDenseAttentionDecode received invalid shapes");
  }

  const std::int32_t query_len = static_cast<std::int32_t>(q.shape[0]);
  const std::int32_t cache_len = static_cast<std::int32_t>(k.shape[0]);
  const std::int32_t num_attention_heads = static_cast<std::int32_t>(q.shape[1]);
  const std::int32_t num_key_value_heads = static_cast<std::int32_t>(k.shape[1]);
  const std::int32_t head_dim = static_cast<std::int32_t>(q.shape[2]);

  if (query_len != 1 || cache_len <= 0 || v.shape != k.shape || k.shape[2] != q.shape[2] ||
      num_attention_heads % num_key_value_heads != 0) {
    throw std::runtime_error("LaunchDenseAttentionDecode received incompatible q/k/v tensors");
  }

  const std::int32_t group_size = num_attention_heads / num_key_value_heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const auto* q_ptr = static_cast<const float*>(q.data);
  const auto* k_ptr = static_cast<const float*>(k.data);
  const auto* v_ptr = static_cast<const float*>(v.data);
  auto* out_ptr = static_cast<float*>(output.data);

  std::fill(out_ptr, out_ptr + static_cast<std::size_t>(num_attention_heads) * head_dim, 0.0f);
  std::vector<float> scores(cache_len, 0.0f);

  for (std::int32_t head = 0; head < num_attention_heads; ++head) {
    const std::int32_t kv_head = head / group_size;
    const float* q_vec = TokenHeadPtr(q_ptr, 0, num_attention_heads, head, head_dim);

    float max_score = -std::numeric_limits<float>::infinity();
    for (std::int32_t key_pos = 0; key_pos < cache_len; ++key_pos) {
      const float* k_vec =
          TokenHeadPtr(k_ptr, key_pos, num_key_value_heads, kv_head, head_dim);
      float score = 0.0f;
      for (std::int32_t dim = 0; dim < head_dim; ++dim) {
        score += q_vec[dim] * k_vec[dim];
      }
      score *= scale;
      scores[key_pos] = score;
      max_score = std::max(max_score, score);
    }

    float denom = 0.0f;
    for (std::int32_t key_pos = 0; key_pos < cache_len; ++key_pos) {
      scores[key_pos] = std::exp(scores[key_pos] - max_score);
      denom += scores[key_pos];
    }

    float* out_vec = out_ptr + static_cast<std::size_t>(head) * head_dim;
    for (std::int32_t key_pos = 0; key_pos < cache_len; ++key_pos) {
      const float weight = scores[key_pos] / denom;
      const float* v_vec =
          TokenHeadPtr(v_ptr, key_pos, num_key_value_heads, kv_head, head_dim);
      for (std::int32_t dim = 0; dim < head_dim; ++dim) {
        out_vec[dim] += weight * v_vec[dim];
      }
    }
  }
}

}  // namespace mytrue_vllm
