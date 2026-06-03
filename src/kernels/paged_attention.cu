#include "kernels/launchers.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "runtime/attention_metadata.h"
#include "runtime/device_buffer.h"

namespace mytrue_vllm {

namespace {

constexpr int kPackedPrefillMaxSpecializedThreads = 128;

__host__ __device__ const float* PagedTokenHeadPtr(
    const float* base,
    std::int32_t physical_block_idx,
    std::int32_t num_key_value_heads,
    std::int32_t kv_head_idx,
    std::int32_t block_tokens,
    std::int32_t block_offset,
    std::int32_t head_dim) {
  return base +
         ((((static_cast<std::size_t>(physical_block_idx) * num_key_value_heads) +
            kv_head_idx) *
               block_tokens +
           block_offset) *
              head_dim);
}

__host__ __device__ const float* DenseTokenHeadPtr(
    const float* base,
    std::int32_t token_idx,
    std::int32_t num_heads,
    std::int32_t head_idx,
    std::int32_t head_dim) {
  return base + (static_cast<std::size_t>(token_idx) * num_heads + head_idx) * head_dim;
}

__host__ __device__ std::size_t PagedTokenHeadOffset(
    std::int32_t physical_block_idx,
    std::int32_t num_key_value_heads,
    std::int32_t kv_head_idx,
    std::int32_t block_tokens,
    std::int32_t block_offset,
    std::int32_t head_dim) {
  return ((((static_cast<std::size_t>(physical_block_idx) * num_key_value_heads) +
      kv_head_idx) * block_tokens + block_offset) * head_dim);
}

__global__ void WritePagedKVTokenDeviceKernel(
    float* key_cache,
    float* value_cache,
    const std::int32_t* block_table,
    std::int32_t num_blocks,
    const std::int32_t* kv_seq_len_ptr,
    const float* key_token,
    const float* value_token,
    std::int32_t total_physical_blocks,
    std::int32_t num_key_value_heads,
    std::int32_t block_tokens,
    std::int32_t head_dim) {
  if (block_table == nullptr || kv_seq_len_ptr == nullptr || key_token == nullptr ||
      value_token == nullptr) {
    return;
  }

  const std::int32_t kv_seq_len = kv_seq_len_ptr[0];
  if (kv_seq_len <= 0) {
    return;
  }

  const std::int32_t token_idx = kv_seq_len - 1;
  const std::int32_t logical_block_idx = token_idx / block_tokens;
  if (logical_block_idx < 0 || logical_block_idx >= num_blocks) {
    return;
  }

  const std::int32_t block_offset = token_idx % block_tokens;
  const std::int32_t physical_block_idx = block_table[logical_block_idx];
  if (physical_block_idx < 0 || physical_block_idx >= total_physical_blocks) {
    return;
  }

  for (std::int32_t kv_head_idx = 0; kv_head_idx < num_key_value_heads; ++kv_head_idx) {
    const std::size_t cache_offset = PagedTokenHeadOffset(
        physical_block_idx,
        num_key_value_heads,
        kv_head_idx,
        block_tokens,
        block_offset,
        head_dim);
    const std::size_t token_offset =
        static_cast<std::size_t>(kv_head_idx) * static_cast<std::size_t>(head_dim);
    for (std::int32_t dim = 0; dim < head_dim; ++dim) {
      key_cache[cache_offset + dim] = key_token[token_offset + dim];
      value_cache[cache_offset + dim] = value_token[token_offset + dim];
    }
  }
}

__global__ void PagedAttentionDecodeDeviceKernel(
    const float* q,
    const float* key_cache,
    const float* value_cache,
    const std::int32_t* block_table,
    std::int32_t num_blocks,
    const std::int32_t* kv_seq_len_ptr,
    std::int32_t total_physical_blocks,
    std::int32_t num_attention_heads,
    std::int32_t num_key_value_heads,
    std::int32_t block_tokens,
    std::int32_t head_dim,
    float* output) {
  if (q == nullptr || key_cache == nullptr || value_cache == nullptr || output == nullptr ||
      block_table == nullptr || kv_seq_len_ptr == nullptr) {
    return;
  }

  const std::int32_t cache_len = kv_seq_len_ptr[0];
  if (cache_len <= 0 || num_attention_heads <= 0 || num_key_value_heads <= 0 ||
      head_dim <= 0) {
    return;
  }

  const std::int32_t group_size = num_attention_heads / num_key_value_heads;
  const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

  for (std::int32_t head = 0; head < num_attention_heads; ++head) {
    const std::int32_t kv_head = head / group_size;
    const float* q_vec = q + static_cast<std::size_t>(head) * head_dim;

    float max_score = -FLT_MAX;
    for (std::int32_t key_pos = 0; key_pos < cache_len; ++key_pos) {
      const std::int32_t logical_block_idx = key_pos / block_tokens;
      if (logical_block_idx < 0 || logical_block_idx >= num_blocks) {
        return;
      }
      const std::int32_t block_offset = key_pos % block_tokens;
      const std::int32_t physical_block_idx = block_table[logical_block_idx];
      if (physical_block_idx < 0 || physical_block_idx >= total_physical_blocks) {
        return;
      }

      const float* k_vec = key_cache + PagedTokenHeadOffset(
          physical_block_idx,
          num_key_value_heads,
          kv_head,
          block_tokens,
          block_offset,
          head_dim);
      float score = 0.0f;
      for (std::int32_t dim = 0; dim < head_dim; ++dim) {
        score += q_vec[dim] * k_vec[dim];
      }
      score *= scale;
      if (score > max_score) {
        max_score = score;
      }
    }

    float denom = 0.0f;
    for (std::int32_t key_pos = 0; key_pos < cache_len; ++key_pos) {
      const std::int32_t logical_block_idx = key_pos / block_tokens;
      const std::int32_t block_offset = key_pos % block_tokens;
      const std::int32_t physical_block_idx = block_table[logical_block_idx];
      const float* k_vec = key_cache + PagedTokenHeadOffset(
          physical_block_idx,
          num_key_value_heads,
          kv_head,
          block_tokens,
          block_offset,
          head_dim);
      float score = 0.0f;
      for (std::int32_t dim = 0; dim < head_dim; ++dim) {
        score += q_vec[dim] * k_vec[dim];
      }
      denom += expf(score * scale - max_score);
    }

    float* out_vec = output + static_cast<std::size_t>(head) * head_dim;
    for (std::int32_t dim = 0; dim < head_dim; ++dim) {
      out_vec[dim] = 0.0f;
    }
    if (denom == 0.0f) {
      continue;
    }

    for (std::int32_t key_pos = 0; key_pos < cache_len; ++key_pos) {
      const std::int32_t logical_block_idx = key_pos / block_tokens;
      const std::int32_t block_offset = key_pos % block_tokens;
      const std::int32_t physical_block_idx = block_table[logical_block_idx];
      const float* k_vec = key_cache + PagedTokenHeadOffset(
          physical_block_idx,
          num_key_value_heads,
          kv_head,
          block_tokens,
          block_offset,
          head_dim);
      const float* v_vec = value_cache + PagedTokenHeadOffset(
          physical_block_idx,
          num_key_value_heads,
          kv_head,
          block_tokens,
          block_offset,
          head_dim);
      float score = 0.0f;
      for (std::int32_t dim = 0; dim < head_dim; ++dim) {
        score += q_vec[dim] * k_vec[dim];
      }
      const float weight = expf(score * scale - max_score) / denom;
      for (std::int32_t dim = 0; dim < head_dim; ++dim) {
        out_vec[dim] += weight * v_vec[dim];
      }
    }
  }
}

void ValidatePackedPrefillMetadataHost(
    const PackedPrefillAttentionMetadata& attention_metadata,
    std::int32_t total_physical_blocks,
    std::int32_t block_tokens) {
  if (attention_metadata.query_segment_ids == nullptr ||
      attention_metadata.query_positions == nullptr ||
      attention_metadata.segment_block_tables == nullptr ||
      attention_metadata.segment_block_table_indptr == nullptr) {
    throw std::runtime_error("LaunchPagedAttentionPackedPrefill requires packed metadata");
  }
  if (attention_metadata.segment_block_table_indptr[0] != 0) {
    throw std::runtime_error(
        "LaunchPagedAttentionPackedPrefill requires a zero-based block table indptr");
  }

  for (std::int32_t segment_idx = 0; segment_idx < attention_metadata.num_segments;
       ++segment_idx) {
    const std::int32_t block_begin =
        attention_metadata.segment_block_table_indptr[segment_idx];
    const std::int32_t block_end =
        attention_metadata.segment_block_table_indptr[segment_idx + 1];
    if (block_begin < 0 || block_end < block_begin) {
      throw std::runtime_error(
          "LaunchPagedAttentionPackedPrefill received an invalid block table indptr");
    }
    for (std::int32_t block_idx = block_begin; block_idx < block_end; ++block_idx) {
      const std::int32_t physical_block_idx =
          attention_metadata.segment_block_tables[block_idx];
      if (physical_block_idx < 0 || physical_block_idx >= total_physical_blocks) {
        throw std::runtime_error(
            "LaunchPagedAttentionPackedPrefill received invalid physical block");
      }
    }
  }

  for (std::int32_t packed_token_idx = 0;
       packed_token_idx < attention_metadata.packed_token_count;
       ++packed_token_idx) {
    const std::int32_t segment_id =
        attention_metadata.query_segment_ids[packed_token_idx];
    const std::int32_t query_position =
        attention_metadata.query_positions[packed_token_idx];
    if (segment_id < 0 || segment_id >= attention_metadata.num_segments) {
      throw std::runtime_error(
          "LaunchPagedAttentionPackedPrefill received an invalid segment id");
    }
    if (query_position < 0) {
      throw std::runtime_error(
          "LaunchPagedAttentionPackedPrefill requires non-negative query positions");
    }

    const std::int32_t block_begin =
        attention_metadata.segment_block_table_indptr[segment_id];
    const std::int32_t block_end =
        attention_metadata.segment_block_table_indptr[segment_id + 1];
    const std::int32_t num_blocks = block_end - block_begin;
    const std::int32_t cache_len = query_position + 1;
    if (num_blocks < (cache_len + block_tokens - 1) / block_tokens) {
      throw std::runtime_error(
          "LaunchPagedAttentionPackedPrefill received inconsistent metadata");
    }
  }
}

bool CanUsePackedPrefillSpecializedKernel(
    std::int32_t head_dim,
    DeviceType device) {
  return device == DeviceType::kCUDA && head_dim > 0 &&
      head_dim <= kPackedPrefillMaxSpecializedThreads &&
      head_dim % 4 == 0;
}

void FillPackedPrefillLaunchStats(
    PackedPrefillAttentionLaunchStats* stats,
    PackedPrefillCudaKernelVariant variant,
    const char* fallback_reason) {
  if (stats == nullptr) {
    return;
  }
  stats->cuda_kernel_variant = variant;
  stats->fallback_reason = fallback_reason;
}

std::int32_t PackedPrefillSpecializedThreads(std::int32_t head_dim) {
  std::int32_t threads = 1;
  while (threads < head_dim && threads < kPackedPrefillMaxSpecializedThreads) {
    threads <<= 1;
  }
  return threads;
}

__global__ void PagedAttentionPackedPrefillBaselineKernel(
    const float* q,
    const float* key_cache,
    const float* value_cache,
    const std::int32_t* query_segment_ids,
    const std::int32_t* query_positions,
    const std::int32_t* segment_block_tables,
    const std::int32_t* segment_block_table_indptr,
    std::int32_t num_attention_heads,
    std::int32_t num_key_value_heads,
    std::int32_t block_tokens,
    std::int32_t head_dim,
    float scale,
    float* output) {
  if (threadIdx.x != 0) {
    return;
  }

  const std::int32_t packed_token_idx = static_cast<std::int32_t>(blockIdx.x);
  const std::int32_t head = static_cast<std::int32_t>(blockIdx.y);
  const std::int32_t group_size = num_attention_heads / num_key_value_heads;
  const std::int32_t kv_head = head / group_size;

  const std::int32_t segment_id = query_segment_ids[packed_token_idx];
  const std::int32_t query_position = query_positions[packed_token_idx];
  const std::int32_t block_begin = segment_block_table_indptr[segment_id];
  const std::int32_t* block_table = segment_block_tables + block_begin;
  const float* q_vec = DenseTokenHeadPtr(
      q,
      packed_token_idx,
      num_attention_heads,
      head,
      head_dim);
  float* out_vec =
      output +
      (static_cast<std::size_t>(packed_token_idx) * num_attention_heads + head) * head_dim;

  for (std::int32_t dim = 0; dim < head_dim; ++dim) {
    out_vec[dim] = 0.0f;
  }

  float max_score = -FLT_MAX;
  for (std::int32_t key_pos = 0; key_pos <= query_position; ++key_pos) {
    const std::int32_t logical_block_idx = key_pos / block_tokens;
    const std::int32_t block_offset = key_pos % block_tokens;
    const std::int32_t physical_block_idx = block_table[logical_block_idx];
    const float* k_vec = PagedTokenHeadPtr(
        key_cache,
        physical_block_idx,
        num_key_value_heads,
        kv_head,
        block_tokens,
        block_offset,
        head_dim);
    float score = 0.0f;
    for (std::int32_t dim = 0; dim < head_dim; ++dim) {
      score += q_vec[dim] * k_vec[dim];
    }
    max_score = fmaxf(max_score, score * scale);
  }

  float denom = 0.0f;
  for (std::int32_t key_pos = 0; key_pos <= query_position; ++key_pos) {
    const std::int32_t logical_block_idx = key_pos / block_tokens;
    const std::int32_t block_offset = key_pos % block_tokens;
    const std::int32_t physical_block_idx = block_table[logical_block_idx];
    const float* k_vec = PagedTokenHeadPtr(
        key_cache,
        physical_block_idx,
        num_key_value_heads,
        kv_head,
        block_tokens,
        block_offset,
        head_dim);
    float score = 0.0f;
    for (std::int32_t dim = 0; dim < head_dim; ++dim) {
      score += q_vec[dim] * k_vec[dim];
    }
    const float weight = expf(score * scale - max_score);
    denom += weight;

    const float* v_vec = PagedTokenHeadPtr(
        value_cache,
        physical_block_idx,
        num_key_value_heads,
        kv_head,
        block_tokens,
        block_offset,
        head_dim);
    for (std::int32_t dim = 0; dim < head_dim; ++dim) {
      out_vec[dim] += weight * v_vec[dim];
    }
  }

  if (denom > 0.0f) {
    for (std::int32_t dim = 0; dim < head_dim; ++dim) {
      out_vec[dim] /= denom;
    }
  }
}

__global__ void PagedAttentionPackedPrefillSpecializedKernel(
    const float* q,
    const float* key_cache,
    const float* value_cache,
    const std::int32_t* query_segment_ids,
    const std::int32_t* query_positions,
    const std::int32_t* segment_block_tables,
    const std::int32_t* segment_block_table_indptr,
    std::int32_t num_attention_heads,
    std::int32_t num_key_value_heads,
    std::int32_t block_tokens,
    std::int32_t head_dim,
    float scale,
    float* output) {
  __shared__ float q_shared[kPackedPrefillMaxSpecializedThreads];
  __shared__ double reduce_shared[kPackedPrefillMaxSpecializedThreads];
  __shared__ double score_shared;
  __shared__ double running_max_shared;
  __shared__ double running_sum_shared;

  const std::int32_t packed_token_idx = static_cast<std::int32_t>(blockIdx.x);
  const std::int32_t head = static_cast<std::int32_t>(blockIdx.y);
  const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
  const std::int32_t group_size = num_attention_heads / num_key_value_heads;
  const std::int32_t kv_head = head / group_size;

  const std::int32_t segment_id = query_segment_ids[packed_token_idx];
  const std::int32_t query_position = query_positions[packed_token_idx];
  const std::int32_t block_begin = segment_block_table_indptr[segment_id];
  const std::int32_t* block_table = segment_block_tables + block_begin;
  const float* q_vec = DenseTokenHeadPtr(
      q,
      packed_token_idx,
      num_attention_heads,
      head,
      head_dim);
  float* out_vec =
      output +
      (static_cast<std::size_t>(packed_token_idx) * num_attention_heads + head) * head_dim;

  double running_out = 0.0;
  if (tid < head_dim) {
    q_shared[tid] = q_vec[tid];
  }
  if (tid == 0) {
    running_max_shared = -DBL_MAX;
    running_sum_shared = 0.0;
  }
  __syncthreads();

  for (std::int32_t key_pos = 0; key_pos <= query_position; ++key_pos) {
    const std::int32_t logical_block_idx = key_pos / block_tokens;
    const std::int32_t block_offset = key_pos % block_tokens;
    const std::int32_t physical_block_idx = block_table[logical_block_idx];
    const float* k_vec = PagedTokenHeadPtr(
        key_cache,
        physical_block_idx,
        num_key_value_heads,
        kv_head,
        block_tokens,
        block_offset,
        head_dim);
    reduce_shared[tid] =
        tid < head_dim ? static_cast<double>(q_shared[tid]) * k_vec[tid] : 0.0;
    __syncthreads();

    for (std::int32_t stride = static_cast<std::int32_t>(blockDim.x) / 2; stride > 0;
         stride >>= 1) {
      if (tid < stride) {
        reduce_shared[tid] += reduce_shared[tid + stride];
      }
      __syncthreads();
    }

    if (tid == 0) {
      score_shared = reduce_shared[0] * static_cast<double>(scale);
    }
    __syncthreads();

    const double score = score_shared;
    const double previous_running_max = running_max_shared;
    const double previous_running_sum = running_sum_shared;
    const double updated_running_max = fmax(previous_running_max, score);
    const double previous_scale =
        previous_running_sum > 0.0 ? exp(previous_running_max - updated_running_max) : 0.0;
    const double current_weight = exp(score - updated_running_max);

    if (tid < head_dim) {
      const float* v_vec = PagedTokenHeadPtr(
          value_cache,
          physical_block_idx,
          num_key_value_heads,
          kv_head,
          block_tokens,
          block_offset,
          head_dim);
      running_out =
          running_out * previous_scale + current_weight * static_cast<double>(v_vec[tid]);
    }
    __syncthreads();

    if (tid == 0) {
      running_max_shared = updated_running_max;
      running_sum_shared = previous_running_sum * previous_scale + current_weight;
    }
    __syncthreads();
  }

  if (tid < head_dim) {
    const double denom = running_sum_shared;
    out_vec[tid] = denom > 0.0 ? static_cast<float>(running_out / denom) : 0.0f;
  }
}

}  // namespace

bool PackedPrefillSpecializedKernelSupported(
    std::int32_t head_dim,
    DeviceType device) {
  return CanUsePackedPrefillSpecializedKernel(head_dim, device);
}

void LaunchPagedAttentionDecode(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    const DecodeAttentionMetadata& attention_metadata,
    TensorView output) {
  if (q.dtype != DType::kFloat32 || key_cache.dtype != DType::kFloat32 ||
      value_cache.dtype != DType::kFloat32 || output.dtype != DType::kFloat32) {
    throw std::runtime_error("LaunchPagedAttentionDecode only supports float32");
  }
  if (q.device != DeviceType::kCPU || key_cache.device != DeviceType::kCPU ||
      value_cache.device != DeviceType::kCPU || output.device != DeviceType::kCPU) {
    throw std::runtime_error("LaunchPagedAttentionDecode only supports CPU tensors");
  }
  if (q.shape.size() != 3 || key_cache.shape.size() != 4 || value_cache.shape.size() != 4 ||
      output.shape != q.shape) {
    throw std::runtime_error("LaunchPagedAttentionDecode received invalid shapes");
  }

  const std::int32_t query_len = static_cast<std::int32_t>(q.shape[0]);
  const std::int32_t total_physical_blocks = static_cast<std::int32_t>(key_cache.shape[0]);
  const std::int32_t num_attention_heads = static_cast<std::int32_t>(q.shape[1]);
  const std::int32_t num_key_value_heads = static_cast<std::int32_t>(key_cache.shape[1]);
  const std::int32_t block_tokens = static_cast<std::int32_t>(key_cache.shape[2]);
  const std::int32_t head_dim = static_cast<std::int32_t>(q.shape[2]);

  const std::int32_t cache_len = attention_metadata.kv_seq_len;
  const std::int32_t logical_block_count = attention_metadata.num_blocks;
  const std::int32_t* block_table = attention_metadata.block_table;

  if (query_len != 1 || cache_len <= 0 || value_cache.shape != key_cache.shape ||
      key_cache.shape[3] != q.shape[2] || num_attention_heads % num_key_value_heads != 0) {
    throw std::runtime_error("LaunchPagedAttentionDecode received incompatible q/k/v tensors");
  }
  if (block_table == nullptr) {
    throw std::runtime_error("LaunchPagedAttentionDecode requires a block table");
  }
  if (logical_block_count != (cache_len + block_tokens - 1) / block_tokens) {
    throw std::runtime_error("LaunchPagedAttentionDecode received inconsistent metadata");
  }
  const std::int32_t group_size = num_attention_heads / num_key_value_heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const auto* q_ptr = static_cast<const float*>(q.data);
  const auto* key_ptr = static_cast<const float*>(key_cache.data);
  const auto* value_ptr = static_cast<const float*>(value_cache.data);
  auto* out_ptr = static_cast<float*>(output.data);

  std::fill(out_ptr, out_ptr + static_cast<std::size_t>(num_attention_heads) * head_dim, 0.0f);
  std::vector<float> scores(cache_len, 0.0f);

  for (std::int32_t logical_block_idx = 0; logical_block_idx < logical_block_count;
       ++logical_block_idx) {
    const std::int32_t physical_block_idx = block_table[logical_block_idx];
    if (physical_block_idx < 0 || physical_block_idx >= total_physical_blocks) {
      throw std::runtime_error("LaunchPagedAttentionDecode received invalid physical block");
    }
  }

  for (std::int32_t head = 0; head < num_attention_heads; ++head) {
    const std::int32_t kv_head = head / group_size;
    const float* q_vec = DenseTokenHeadPtr(q_ptr, 0, num_attention_heads, head, head_dim);

    float max_score = -std::numeric_limits<float>::infinity();
    for (std::int32_t key_pos = 0; key_pos < cache_len; ++key_pos) {
      const std::int32_t logical_block_idx = key_pos / block_tokens;
      const std::int32_t block_offset = key_pos % block_tokens;
      const std::int32_t physical_block_idx = block_table[logical_block_idx];
      const float* k_vec = PagedTokenHeadPtr(
          key_ptr,
          physical_block_idx,
          num_key_value_heads,
          kv_head,
          block_tokens,
          block_offset,
          head_dim);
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
      const std::int32_t logical_block_idx = key_pos / block_tokens;
      const std::int32_t block_offset = key_pos % block_tokens;
      const std::int32_t physical_block_idx = block_table[logical_block_idx];
      const float* v_vec = PagedTokenHeadPtr(
          value_ptr,
          physical_block_idx,
          num_key_value_heads,
          kv_head,
          block_tokens,
          block_offset,
          head_dim);
      const float weight = scores[key_pos] / denom;
      for (std::int32_t dim = 0; dim < head_dim; ++dim) {
        out_vec[dim] += weight * v_vec[dim];
      }
    }
  }
}

void LaunchPagedKVWriteTokenDevice(
    const TensorView& key_cache,
    const TensorView& value_cache,
    const std::int32_t* device_block_table,
    std::int32_t num_blocks,
    const std::int32_t* device_kv_seq_len,
    const float* key_token_device,
    const float* value_token_device) {
  LaunchPagedKVWriteTokenDevice(
      key_cache,
      value_cache,
      device_block_table,
      num_blocks,
      device_kv_seq_len,
      key_token_device,
      value_token_device,
      nullptr);
}

void LaunchPagedKVWriteTokenDevice(
    const TensorView& key_cache,
    const TensorView& value_cache,
    const std::int32_t* device_block_table,
    std::int32_t num_blocks,
    const std::int32_t* device_kv_seq_len,
    const float* key_token_device,
    const float* value_token_device,
    cudaStream_t stream) {
  if (key_cache.dtype != DType::kFloat32 || value_cache.dtype != DType::kFloat32) {
    throw std::runtime_error("LaunchPagedKVWriteTokenDevice only supports float32");
  }
  if (key_cache.device != DeviceType::kCUDA || value_cache.device != DeviceType::kCUDA) {
    throw std::runtime_error("LaunchPagedKVWriteTokenDevice requires CUDA tensors");
  }
  if (key_cache.shape.size() != 4 || value_cache.shape != key_cache.shape) {
    throw std::runtime_error("LaunchPagedKVWriteTokenDevice received invalid cache shapes");
  }
  if (device_block_table == nullptr || device_kv_seq_len == nullptr ||
      key_token_device == nullptr || value_token_device == nullptr) {
    throw std::runtime_error("LaunchPagedKVWriteTokenDevice received a null device pointer");
  }

  WritePagedKVTokenDeviceKernel<<<1, 1, 0, stream>>>(
      static_cast<float*>(key_cache.data),
      static_cast<float*>(value_cache.data),
      device_block_table,
      num_blocks,
      device_kv_seq_len,
      key_token_device,
      value_token_device,
      static_cast<std::int32_t>(key_cache.shape[0]),
      static_cast<std::int32_t>(key_cache.shape[1]),
      static_cast<std::int32_t>(key_cache.shape[2]),
      static_cast<std::int32_t>(key_cache.shape[3]));
  MYTRUE_CUDA_CHECK(cudaGetLastError());
}

void LaunchPagedAttentionDecodeDevice(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    const std::int32_t* device_block_table,
    std::int32_t num_blocks,
    const std::int32_t* device_kv_seq_len,
    TensorView output) {
  LaunchPagedAttentionDecodeDevice(
      q,
      key_cache,
      value_cache,
      device_block_table,
      num_blocks,
      device_kv_seq_len,
      output,
      nullptr);
}

void LaunchPagedAttentionDecodeDevice(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    const std::int32_t* device_block_table,
    std::int32_t num_blocks,
    const std::int32_t* device_kv_seq_len,
    TensorView output,
    cudaStream_t stream) {
  if (q.dtype != DType::kFloat32 || key_cache.dtype != DType::kFloat32 ||
      value_cache.dtype != DType::kFloat32 || output.dtype != DType::kFloat32) {
    throw std::runtime_error("LaunchPagedAttentionDecodeDevice only supports float32");
  }
  if (q.device != DeviceType::kCUDA || key_cache.device != DeviceType::kCUDA ||
      value_cache.device != DeviceType::kCUDA || output.device != DeviceType::kCUDA) {
    throw std::runtime_error("LaunchPagedAttentionDecodeDevice requires CUDA tensors");
  }
  if (q.shape.size() != 3 || key_cache.shape.size() != 4 || value_cache.shape != key_cache.shape ||
      output.shape != q.shape) {
    throw std::runtime_error("LaunchPagedAttentionDecodeDevice received invalid shapes");
  }
  if (device_block_table == nullptr || device_kv_seq_len == nullptr) {
    throw std::runtime_error("LaunchPagedAttentionDecodeDevice received a null device pointer");
  }
  const std::int32_t num_attention_heads = static_cast<std::int32_t>(q.shape[1]);
  const std::int32_t num_key_value_heads = static_cast<std::int32_t>(key_cache.shape[1]);
  if (num_key_value_heads <= 0 || num_attention_heads % num_key_value_heads != 0) {
    throw std::runtime_error(
        "LaunchPagedAttentionDecodeDevice received incompatible q/k/v tensors");
  }

  PagedAttentionDecodeDeviceKernel<<<1, 1, 0, stream>>>(
      static_cast<const float*>(q.data),
      static_cast<const float*>(key_cache.data),
      static_cast<const float*>(value_cache.data),
      device_block_table,
      num_blocks,
      device_kv_seq_len,
      static_cast<std::int32_t>(key_cache.shape[0]),
      static_cast<std::int32_t>(q.shape[1]),
      static_cast<std::int32_t>(key_cache.shape[1]),
      static_cast<std::int32_t>(key_cache.shape[2]),
      static_cast<std::int32_t>(q.shape[2]),
      static_cast<float*>(output.data));
  MYTRUE_CUDA_CHECK(cudaGetLastError());
}

void LaunchPagedAttentionPrefill(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    const DecodeAttentionMetadata& attention_metadata,
    std::int32_t chunk_start,
    TensorView output) {
  if (q.dtype != DType::kFloat32 || key_cache.dtype != DType::kFloat32 ||
      value_cache.dtype != DType::kFloat32 || output.dtype != DType::kFloat32) {
    throw std::runtime_error("LaunchPagedAttentionPrefill only supports float32");
  }
  if (q.device != DeviceType::kCPU || key_cache.device != DeviceType::kCPU ||
      value_cache.device != DeviceType::kCPU || output.device != DeviceType::kCPU) {
    throw std::runtime_error("LaunchPagedAttentionPrefill only supports CPU tensors");
  }
  if (q.shape.size() != 3 || key_cache.shape.size() != 4 || value_cache.shape.size() != 4 ||
      output.shape != q.shape) {
    throw std::runtime_error("LaunchPagedAttentionPrefill received invalid shapes");
  }

  const std::int32_t query_len = static_cast<std::int32_t>(q.shape[0]);
  const std::int32_t total_physical_blocks = static_cast<std::int32_t>(key_cache.shape[0]);
  const std::int32_t num_attention_heads = static_cast<std::int32_t>(q.shape[1]);
  const std::int32_t num_key_value_heads = static_cast<std::int32_t>(key_cache.shape[1]);
  const std::int32_t block_tokens = static_cast<std::int32_t>(key_cache.shape[2]);
  const std::int32_t head_dim = static_cast<std::int32_t>(q.shape[2]);

  const std::int32_t cache_len = attention_metadata.kv_seq_len;
  const std::int32_t logical_block_count = attention_metadata.num_blocks;
  const std::int32_t* block_table = attention_metadata.block_table;

  if (query_len <= 0 || cache_len <= 0 || chunk_start < 0 ||
      value_cache.shape != key_cache.shape || key_cache.shape[3] != q.shape[2] ||
      num_attention_heads % num_key_value_heads != 0) {
    throw std::runtime_error("LaunchPagedAttentionPrefill received incompatible q/k/v tensors");
  }
  if (block_table == nullptr || logical_block_count <= 0) {
    throw std::runtime_error("LaunchPagedAttentionPrefill requires a block table");
  }
  if (chunk_start + query_len != cache_len ||
      logical_block_count != (cache_len + block_tokens - 1) / block_tokens) {
    throw std::runtime_error("LaunchPagedAttentionPrefill received inconsistent metadata");
  }

  const std::int32_t group_size = num_attention_heads / num_key_value_heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const auto* q_ptr = static_cast<const float*>(q.data);
  const auto* key_ptr = static_cast<const float*>(key_cache.data);
  const auto* value_ptr = static_cast<const float*>(value_cache.data);
  auto* out_ptr = static_cast<float*>(output.data);

  std::fill(
      out_ptr,
      out_ptr + static_cast<std::size_t>(query_len) * num_attention_heads * head_dim,
      0.0f);
  std::vector<float> scores(cache_len, 0.0f);

  for (std::int32_t logical_block_idx = 0; logical_block_idx < logical_block_count;
       ++logical_block_idx) {
    const std::int32_t physical_block_idx = block_table[logical_block_idx];
    if (physical_block_idx < 0 || physical_block_idx >= total_physical_blocks) {
      throw std::runtime_error("LaunchPagedAttentionPrefill received invalid physical block");
    }
  }

  for (std::int32_t head = 0; head < num_attention_heads; ++head) {
    const std::int32_t kv_head = head / group_size;
    for (std::int32_t local_query_idx = 0; local_query_idx < query_len; ++local_query_idx) {
      const std::int32_t absolute_query_position = chunk_start + local_query_idx;
      const float* q_vec = DenseTokenHeadPtr(
          q_ptr,
          local_query_idx,
          num_attention_heads,
          head,
          head_dim);

      float max_score = -std::numeric_limits<float>::infinity();
      for (std::int32_t key_pos = 0; key_pos <= absolute_query_position; ++key_pos) {
        const std::int32_t logical_block_idx = key_pos / block_tokens;
        const std::int32_t block_offset = key_pos % block_tokens;
        const std::int32_t physical_block_idx = block_table[logical_block_idx];
        const float* k_vec = PagedTokenHeadPtr(
            key_ptr,
            physical_block_idx,
            num_key_value_heads,
            kv_head,
            block_tokens,
            block_offset,
            head_dim);
        float score = 0.0f;
        for (std::int32_t dim = 0; dim < head_dim; ++dim) {
          score += q_vec[dim] * k_vec[dim];
        }
        score *= scale;
        scores[key_pos] = score;
        max_score = std::max(max_score, score);
      }

      float denom = 0.0f;
      for (std::int32_t key_pos = 0; key_pos <= absolute_query_position; ++key_pos) {
        scores[key_pos] = std::exp(scores[key_pos] - max_score);
        denom += scores[key_pos];
      }

      float* out_vec =
          out_ptr +
          (static_cast<std::size_t>(local_query_idx) * num_attention_heads + head) * head_dim;
      for (std::int32_t key_pos = 0; key_pos <= absolute_query_position; ++key_pos) {
        const std::int32_t logical_block_idx = key_pos / block_tokens;
        const std::int32_t block_offset = key_pos % block_tokens;
        const std::int32_t physical_block_idx = block_table[logical_block_idx];
        const float* v_vec = PagedTokenHeadPtr(
            value_ptr,
            physical_block_idx,
            num_key_value_heads,
            kv_head,
            block_tokens,
            block_offset,
            head_dim);
        const float weight = scores[key_pos] / denom;
        for (std::int32_t dim = 0; dim < head_dim; ++dim) {
          out_vec[dim] += weight * v_vec[dim];
        }
      }
    }
  }
}

void LaunchPagedAttentionPackedPrefill(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    const PackedPrefillAttentionMetadata& attention_metadata,
    TensorView output) {
  LaunchPagedAttentionPackedPrefill(
      q,
      key_cache,
      value_cache,
      attention_metadata,
      output,
      nullptr);
}

void LaunchPagedAttentionPackedPrefill(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    const PackedPrefillAttentionMetadata& attention_metadata,
    TensorView output,
    cudaStream_t stream) {
  PackedPrefillAttentionLaunchOptions options;
  LaunchPagedAttentionPackedPrefill(
      q,
      key_cache,
      value_cache,
      attention_metadata,
      options,
      nullptr,
      output,
      stream);
}

void LaunchPagedAttentionPackedPrefill(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    const PackedPrefillAttentionMetadata& attention_metadata,
    const PackedPrefillAttentionLaunchOptions& options,
    PackedPrefillAttentionLaunchStats* stats,
    TensorView output) {
  LaunchPagedAttentionPackedPrefill(
      q,
      key_cache,
      value_cache,
      attention_metadata,
      options,
      stats,
      output,
      nullptr);
}

void LaunchPagedAttentionPackedPrefill(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    const PackedPrefillAttentionMetadata& attention_metadata,
    const PackedPrefillAttentionLaunchOptions& options,
    PackedPrefillAttentionLaunchStats* stats,
    TensorView output,
    cudaStream_t stream) {
  if (q.dtype != DType::kFloat32 || key_cache.dtype != DType::kFloat32 ||
      value_cache.dtype != DType::kFloat32 || output.dtype != DType::kFloat32) {
    throw std::runtime_error("LaunchPagedAttentionPackedPrefill only supports float32");
  }
  if (q.shape.size() != 3 || key_cache.shape.size() != 4 || value_cache.shape.size() != 4 ||
      output.shape != q.shape) {
    throw std::runtime_error("LaunchPagedAttentionPackedPrefill received invalid shapes");
  }

  const std::int32_t packed_token_count = static_cast<std::int32_t>(q.shape[0]);
  const std::int32_t total_physical_blocks = static_cast<std::int32_t>(key_cache.shape[0]);
  const std::int32_t num_attention_heads = static_cast<std::int32_t>(q.shape[1]);
  const std::int32_t num_key_value_heads = static_cast<std::int32_t>(key_cache.shape[1]);
  const std::int32_t block_tokens = static_cast<std::int32_t>(key_cache.shape[2]);
  const std::int32_t head_dim = static_cast<std::int32_t>(q.shape[2]);

  if (packed_token_count <= 0 || attention_metadata.packed_token_count != packed_token_count ||
      attention_metadata.num_segments <= 0 || value_cache.shape != key_cache.shape ||
      key_cache.shape[3] != q.shape[2] || num_attention_heads % num_key_value_heads != 0) {
    throw std::runtime_error(
        "LaunchPagedAttentionPackedPrefill received incompatible q/k/v tensors");
  }

  ValidatePackedPrefillMetadataHost(
      attention_metadata, total_physical_blocks, block_tokens);

  const auto* q_ptr = static_cast<const float*>(q.data);
  const auto* key_ptr = static_cast<const float*>(key_cache.data);
  const auto* value_ptr = static_cast<const float*>(value_cache.data);
  const std::int32_t group_size = num_attention_heads / num_key_value_heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  if (q.device == DeviceType::kCPU && key_cache.device == DeviceType::kCPU &&
      value_cache.device == DeviceType::kCPU && output.device == DeviceType::kCPU) {
    FillPackedPrefillLaunchStats(
        stats,
        PackedPrefillCudaKernelVariant::kNotApplicable,
        "");
    auto* out_ptr = static_cast<float*>(output.data);
    std::fill(
        out_ptr,
        out_ptr + static_cast<std::size_t>(packed_token_count) * num_attention_heads * head_dim,
        0.0f);

    for (std::int32_t head = 0; head < num_attention_heads; ++head) {
      const std::int32_t kv_head = head / group_size;
      for (std::int32_t packed_token_idx = 0; packed_token_idx < packed_token_count;
           ++packed_token_idx) {
        const std::int32_t segment_id =
            attention_metadata.query_segment_ids[packed_token_idx];
        const std::int32_t query_position =
            attention_metadata.query_positions[packed_token_idx];
        const std::int32_t block_begin =
            attention_metadata.segment_block_table_indptr[segment_id];
        const std::int32_t* block_table =
            attention_metadata.segment_block_tables + block_begin;
        const float* q_vec = DenseTokenHeadPtr(
            q_ptr,
            packed_token_idx,
            num_attention_heads,
            head,
            head_dim);
        const std::int32_t cache_len = query_position + 1;
        std::vector<float> scores(static_cast<std::size_t>(cache_len), 0.0f);
        float max_score = -std::numeric_limits<float>::infinity();
        for (std::int32_t key_pos = 0; key_pos < cache_len; ++key_pos) {
          const std::int32_t logical_block_idx = key_pos / block_tokens;
          const std::int32_t block_offset = key_pos % block_tokens;
          const std::int32_t physical_block_idx = block_table[logical_block_idx];
          const float* k_vec = PagedTokenHeadPtr(
              key_ptr,
              physical_block_idx,
              num_key_value_heads,
              kv_head,
              block_tokens,
              block_offset,
              head_dim);
          float score = 0.0f;
          for (std::int32_t dim = 0; dim < head_dim; ++dim) {
            score += q_vec[dim] * k_vec[dim];
          }
          score *= scale;
          scores[static_cast<std::size_t>(key_pos)] = score;
          max_score = std::max(max_score, score);
        }

        float denom = 0.0f;
        for (std::int32_t key_pos = 0; key_pos < cache_len; ++key_pos) {
          float& score = scores[static_cast<std::size_t>(key_pos)];
          score = std::exp(score - max_score);
          denom += score;
        }

        float* out_vec =
            out_ptr +
            (static_cast<std::size_t>(packed_token_idx) * num_attention_heads + head) * head_dim;
        for (std::int32_t key_pos = 0; key_pos < cache_len; ++key_pos) {
          const std::int32_t logical_block_idx = key_pos / block_tokens;
          const std::int32_t block_offset = key_pos % block_tokens;
          const std::int32_t physical_block_idx = block_table[logical_block_idx];
          const float* v_vec = PagedTokenHeadPtr(
              value_ptr,
              physical_block_idx,
              num_key_value_heads,
              kv_head,
              block_tokens,
              block_offset,
              head_dim);
          const float weight = scores[static_cast<std::size_t>(key_pos)] / denom;
          for (std::int32_t dim = 0; dim < head_dim; ++dim) {
            out_vec[dim] += weight * v_vec[dim];
          }
        }
      }
    }
    return;
  }

  if (q.device != DeviceType::kCUDA || key_cache.device != DeviceType::kCUDA ||
      value_cache.device != DeviceType::kCUDA || output.device != DeviceType::kCUDA) {
    throw std::runtime_error(
        "LaunchPagedAttentionPackedPrefill requires all tensors on the same device");
  }

  const bool specialized_supported =
      CanUsePackedPrefillSpecializedKernel(head_dim, q.device);
  if (options.cuda_kernel_mode == PackedPrefillCudaKernelMode::kSpecialized &&
      !specialized_supported) {
    throw std::runtime_error(
        "LaunchPagedAttentionPackedPrefill specialized kernel unsupported_head_dim");
  }

  DeviceBuffer query_segment_ids_buffer;
  DeviceBuffer query_positions_buffer;
  DeviceBuffer segment_block_tables_buffer;
  DeviceBuffer segment_block_table_indptr_buffer;
  query_segment_ids_buffer.AllocateBytes(
      static_cast<std::size_t>(packed_token_count) * sizeof(std::int32_t));
  query_positions_buffer.AllocateBytes(
      static_cast<std::size_t>(packed_token_count) * sizeof(std::int32_t));

  const std::size_t segment_block_table_entries = static_cast<std::size_t>(
      attention_metadata.segment_block_table_indptr[attention_metadata.num_segments]);
  segment_block_tables_buffer.AllocateBytes(
      segment_block_table_entries * sizeof(std::int32_t));
  segment_block_table_indptr_buffer.AllocateBytes(
      static_cast<std::size_t>(attention_metadata.num_segments + 1) * sizeof(std::int32_t));

  if (stream == nullptr) {
    query_segment_ids_buffer.CopyFromHost(
        attention_metadata.query_segment_ids,
        static_cast<std::size_t>(packed_token_count) * sizeof(std::int32_t));
    query_positions_buffer.CopyFromHost(
        attention_metadata.query_positions,
        static_cast<std::size_t>(packed_token_count) * sizeof(std::int32_t));
  } else {
    query_segment_ids_buffer.CopyFromHostAsync(
        attention_metadata.query_segment_ids,
        static_cast<std::size_t>(packed_token_count) * sizeof(std::int32_t),
        stream);
    query_positions_buffer.CopyFromHostAsync(
        attention_metadata.query_positions,
        static_cast<std::size_t>(packed_token_count) * sizeof(std::int32_t),
        stream);
  }
  if (segment_block_table_entries > 0) {
    if (stream == nullptr) {
      segment_block_tables_buffer.CopyFromHost(
          attention_metadata.segment_block_tables,
          segment_block_table_entries * sizeof(std::int32_t));
    } else {
      segment_block_tables_buffer.CopyFromHostAsync(
          attention_metadata.segment_block_tables,
          segment_block_table_entries * sizeof(std::int32_t),
          stream);
    }
  }
  if (stream == nullptr) {
    segment_block_table_indptr_buffer.CopyFromHost(
        attention_metadata.segment_block_table_indptr,
        static_cast<std::size_t>(attention_metadata.num_segments + 1) * sizeof(std::int32_t));
  } else {
    segment_block_table_indptr_buffer.CopyFromHostAsync(
        attention_metadata.segment_block_table_indptr,
        static_cast<std::size_t>(attention_metadata.num_segments + 1) * sizeof(std::int32_t),
        stream);
  }

  dim3 grid(
      static_cast<unsigned int>(packed_token_count),
      static_cast<unsigned int>(num_attention_heads),
      1);
  const auto* query_segment_ids_ptr =
      static_cast<const std::int32_t*>(query_segment_ids_buffer.data());
  const auto* query_positions_ptr =
      static_cast<const std::int32_t*>(query_positions_buffer.data());
  const auto* segment_block_tables_ptr =
      static_cast<const std::int32_t*>(segment_block_tables_buffer.data());
  const auto* segment_block_table_indptr_ptr =
      static_cast<const std::int32_t*>(segment_block_table_indptr_buffer.data());

  if ((options.cuda_kernel_mode == PackedPrefillCudaKernelMode::kAuto ||
       options.cuda_kernel_mode == PackedPrefillCudaKernelMode::kSpecialized) &&
      specialized_supported) {
    FillPackedPrefillLaunchStats(
        stats,
        PackedPrefillCudaKernelVariant::kSpecialized,
        "");
    const std::int32_t threads = PackedPrefillSpecializedThreads(head_dim);
    PagedAttentionPackedPrefillSpecializedKernel<<<grid, threads, 0, stream>>>(
        q_ptr,
        key_ptr,
        value_ptr,
        query_segment_ids_ptr,
        query_positions_ptr,
        segment_block_tables_ptr,
        segment_block_table_indptr_ptr,
        num_attention_heads,
        num_key_value_heads,
        block_tokens,
        head_dim,
        scale,
        static_cast<float*>(output.data));
    MYTRUE_CUDA_CHECK(cudaGetLastError());
    return;
  }

  if (options.cuda_kernel_mode == PackedPrefillCudaKernelMode::kAuto &&
      !specialized_supported) {
    FillPackedPrefillLaunchStats(
        stats,
        PackedPrefillCudaKernelVariant::kBaselineFallback,
        "unsupported_head_dim");
  } else {
    FillPackedPrefillLaunchStats(
        stats,
        PackedPrefillCudaKernelVariant::kBaseline,
        "");
  }

  PagedAttentionPackedPrefillBaselineKernel<<<grid, 32, 0, stream>>>(
      q_ptr,
      key_ptr,
      value_ptr,
      query_segment_ids_ptr,
      query_positions_ptr,
      segment_block_tables_ptr,
      segment_block_table_indptr_ptr,
      num_attention_heads,
      num_key_value_heads,
      block_tokens,
      head_dim,
      scale,
      static_cast<float*>(output.data));
  MYTRUE_CUDA_CHECK(cudaGetLastError());
}

}  // namespace mytrue_vllm
