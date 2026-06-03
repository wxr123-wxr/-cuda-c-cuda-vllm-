#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

#include "kernels/launchers.h"
#include "runtime/attention_metadata.h"
#include "runtime/device_buffer.h"
#include "runtime/tensor.h"

namespace {

using mytrue_vllm::DType;
using mytrue_vllm::DeviceBuffer;
using mytrue_vllm::DeviceType;
using mytrue_vllm::TensorView;

mytrue_vllm::TensorView MakeTensor(
    std::vector<float>& data,
    std::initializer_list<std::int64_t> shape) {
  TensorView tensor;
  tensor.data = data.data();
  tensor.dtype = DType::kFloat32;
  tensor.device = DeviceType::kCPU;
  tensor.shape.assign(shape.begin(), shape.end());
  return tensor;
}

struct DeviceTensor {
  DeviceBuffer buffer;
  TensorView view;

  DeviceTensor(const std::vector<float>& host, std::initializer_list<std::int64_t> shape) {
    buffer.AllocateBytes(host.size() * sizeof(float));
    if (!host.empty()) {
      buffer.CopyFromHost(host.data(), host.size() * sizeof(float));
    }
    view.data = buffer.data();
    view.dtype = DType::kFloat32;
    view.device = DeviceType::kCUDA;
    view.shape.assign(shape.begin(), shape.end());
  }

  DeviceTensor(std::size_t element_count, std::initializer_list<std::int64_t> shape) {
    buffer.AllocateBytes(element_count * sizeof(float));
    view.data = buffer.data();
    view.dtype = DType::kFloat32;
    view.device = DeviceType::kCUDA;
    view.shape.assign(shape.begin(), shape.end());
  }

  std::vector<float> CopyToHost(std::size_t element_count) const {
    std::vector<float> host(element_count, 0.0f);
    if (element_count > 0) {
      buffer.CopyToHost(host.data(), element_count * sizeof(float));
    }
    return host;
  }
};

bool CanRunCudaPagedAttentionTests() {
  int device_count = 0;
  const cudaError_t status = cudaGetDeviceCount(&device_count);
  if (status != cudaSuccess) {
    std::cerr << "Skipping CUDA paged attention tests: "
              << cudaGetErrorString(status) << '\n';
    static_cast<void>(cudaGetLastError());
    return false;
  }
  if (device_count <= 0) {
    std::cerr << "Skipping CUDA paged attention tests: no CUDA device available\n";
    return false;
  }
  return true;
}

void ExpectAllClose(
    const std::vector<float>& actual,
    const std::vector<float>& expected,
    float tolerance,
    const char* message) {
  if (actual.size() != expected.size()) {
    throw std::runtime_error("vector size mismatch");
  }

  for (std::size_t idx = 0; idx < actual.size(); ++idx) {
    if (std::fabs(actual[idx] - expected[idx]) > tolerance) {
      throw std::runtime_error(
          std::string(message) + " at index " + std::to_string(idx) +
          " actual=" + std::to_string(actual[idx]) +
          " expected=" + std::to_string(expected[idx]));
    }
  }
}

void ExpectNotIdentical(
    const std::vector<float>& lhs,
    const std::vector<float>& rhs,
    float tolerance,
    const char* message) {
  if (lhs.size() != rhs.size()) {
    throw std::runtime_error("vector size mismatch");
  }

  for (std::size_t idx = 0; idx < lhs.size(); ++idx) {
    if (std::fabs(lhs[idx] - rhs[idx]) > tolerance) {
      return;
    }
  }

  throw std::runtime_error(message);
}

void ExpectKernelVariant(
    const mytrue_vllm::PackedPrefillAttentionLaunchStats& stats,
    mytrue_vllm::PackedPrefillCudaKernelVariant expected_variant,
    const char* expected_fallback_reason) {
  if (stats.cuda_kernel_variant != expected_variant) {
    throw std::runtime_error(
        std::string("unexpected CUDA kernel variant: actual=") +
        mytrue_vllm::PackedPrefillCudaKernelVariantName(stats.cuda_kernel_variant) +
        " expected=" +
        mytrue_vllm::PackedPrefillCudaKernelVariantName(expected_variant));
  }
  if (std::string(stats.fallback_reason) != expected_fallback_reason) {
    throw std::runtime_error(
        std::string("unexpected fallback reason: actual=") + stats.fallback_reason +
        " expected=" + expected_fallback_reason);
  }
}

void ExpectSubstring(
    const std::string& haystack,
    const char* needle,
    const char* message) {
  if (haystack.find(needle) == std::string::npos) {
    throw std::runtime_error(
        std::string(message) + " actual_message=" + haystack +
        " expected_substring=" + needle);
  }
}

std::vector<float> TokenHeadSlice(
    const std::vector<float>& data,
    std::int32_t token_idx,
    std::int32_t head_idx,
    std::int32_t num_attention_heads,
    std::int32_t head_dim) {
  const std::size_t begin =
      (static_cast<std::size_t>(token_idx) * num_attention_heads + head_idx) * head_dim;
  return std::vector<float>(data.begin() + begin, data.begin() + begin + head_dim);
}

std::vector<float> MaterializePagedKvSequenceForHead(
    const std::vector<float>& paged_pool,
    const std::vector<std::int32_t>& segment_block_tables,
    const std::vector<std::int32_t>& segment_block_table_indptr,
    std::int32_t segment_id,
    std::int32_t query_position,
    std::int32_t kv_head_idx,
    std::int32_t num_key_value_heads,
    std::int32_t block_tokens,
    std::int32_t head_dim) {
  std::vector<float> dense_sequence(
      static_cast<std::size_t>(query_position + 1) * head_dim,
      0.0f);
  const std::int32_t block_begin = segment_block_table_indptr[segment_id];
  for (std::int32_t key_pos = 0; key_pos <= query_position; ++key_pos) {
    const std::int32_t logical_block_idx = key_pos / block_tokens;
    const std::int32_t block_offset = key_pos % block_tokens;
    const std::int32_t physical_block_idx =
        segment_block_tables[block_begin + logical_block_idx];
    const std::size_t source_begin =
        ((((static_cast<std::size_t>(physical_block_idx) * num_key_value_heads) +
           kv_head_idx) *
              block_tokens +
          block_offset) *
             head_dim);
    const std::size_t target_begin = static_cast<std::size_t>(key_pos) * head_dim;
    for (std::int32_t dim = 0; dim < head_dim; ++dim) {
      dense_sequence[target_begin + dim] = paged_pool[source_begin + dim];
    }
  }
  return dense_sequence;
}

void TestPagedAttentionDecodeMatchesDenseDecode() {
  constexpr std::int32_t cache_len = 3;
  constexpr std::int32_t block_tokens = 2;
  constexpr std::int32_t num_attention_heads = 1;
  constexpr std::int32_t num_key_value_heads = 1;
  constexpr std::int32_t head_dim = 2;

  std::vector<float> q{1.0f, 0.0f};
  std::vector<float> key_pool{
      1.0f, 0.0f,
      0.0f, 1.0f,
      1.0f, 1.0f,
      0.0f, 0.0f,
  };
  std::vector<float> value_pool{
      1.0f, 10.0f,
      2.0f, 20.0f,
      3.0f, 30.0f,
      0.0f, 0.0f,
  };
  std::vector<std::int32_t> block_table{0, 1};
  std::vector<float> dense_key{
      1.0f, 0.0f,
      0.0f, 1.0f,
      1.0f, 1.0f,
  };
  std::vector<float> dense_value{
      1.0f, 10.0f,
      2.0f, 20.0f,
      3.0f, 30.0f,
  };
  std::vector<float> paged_output(2, 0.0f);
  std::vector<float> dense_output(2, 0.0f);
  mytrue_vllm::DecodeAttentionMetadata attention_metadata;
  attention_metadata.block_table = block_table.data();
  attention_metadata.num_blocks = static_cast<std::int32_t>(block_table.size());
  attention_metadata.query_position = cache_len - 1;
  attention_metadata.kv_seq_len = cache_len;

  mytrue_vllm::LaunchPagedAttentionDecode(
      MakeTensor(q, {1, num_attention_heads, head_dim}),
      MakeTensor(key_pool, {2, num_key_value_heads, block_tokens, head_dim}),
      MakeTensor(value_pool, {2, num_key_value_heads, block_tokens, head_dim}),
      attention_metadata,
      MakeTensor(paged_output, {1, num_attention_heads, head_dim}));
  mytrue_vllm::LaunchDenseAttentionDecode(
      MakeTensor(q, {1, num_attention_heads, head_dim}),
      MakeTensor(dense_key, {cache_len, num_key_value_heads, head_dim}),
      MakeTensor(dense_value, {cache_len, num_key_value_heads, head_dim}),
      MakeTensor(dense_output, {1, num_attention_heads, head_dim}));

  ExpectAllClose(
      paged_output,
      dense_output,
      1e-5f,
      "paged attention decode output mismatch");
}

void TestPagedAttentionPrefillMatchesDensePrefill() {
  constexpr std::int32_t full_seq_len = 4;
  constexpr std::int32_t chunk_start = 2;
  constexpr std::int32_t chunk_len = 2;
  constexpr std::int32_t block_tokens = 2;
  constexpr std::int32_t num_attention_heads = 1;
  constexpr std::int32_t num_key_value_heads = 1;
  constexpr std::int32_t head_dim = 2;

  std::vector<float> dense_q{
      0.3f, 0.1f,
      0.2f, 0.4f,
      1.0f, 0.0f,
      0.0f, 1.0f,
  };
  std::vector<float> dense_k{
      1.0f, 0.0f,
      0.0f, 1.0f,
      1.0f, 1.0f,
      -1.0f, 1.0f,
  };
  std::vector<float> dense_v{
      1.0f, 10.0f,
      2.0f, 20.0f,
      4.0f, 40.0f,
      8.0f, 80.0f,
  };
  std::vector<float> chunk_q{
      1.0f, 0.0f,
      0.0f, 1.0f,
  };
  std::vector<float> key_pool{
      1.0f, 1.0f,
      -1.0f, 1.0f,
      1.0f, 0.0f,
      0.0f, 1.0f,
  };
  std::vector<float> value_pool{
      4.0f, 40.0f,
      8.0f, 80.0f,
      1.0f, 10.0f,
      2.0f, 20.0f,
  };
  std::vector<std::int32_t> block_table{1, 0};
  std::vector<float> paged_output(chunk_len * head_dim, 0.0f);
  std::vector<float> dense_output(full_seq_len * head_dim, 0.0f);
  mytrue_vllm::DecodeAttentionMetadata attention_metadata;
  attention_metadata.block_table = block_table.data();
  attention_metadata.num_blocks = static_cast<std::int32_t>(block_table.size());
  attention_metadata.query_position = full_seq_len - 1;
  attention_metadata.kv_seq_len = full_seq_len;

  mytrue_vllm::LaunchDenseAttentionPrefill(
      MakeTensor(dense_q, {full_seq_len, num_attention_heads, head_dim}),
      MakeTensor(dense_k, {full_seq_len, num_key_value_heads, head_dim}),
      MakeTensor(dense_v, {full_seq_len, num_key_value_heads, head_dim}),
      MakeTensor(dense_output, {full_seq_len, num_attention_heads, head_dim}));
  mytrue_vllm::LaunchPagedAttentionPrefill(
      MakeTensor(chunk_q, {chunk_len, num_attention_heads, head_dim}),
      MakeTensor(key_pool, {2, num_key_value_heads, block_tokens, head_dim}),
      MakeTensor(value_pool, {2, num_key_value_heads, block_tokens, head_dim}),
      attention_metadata,
      chunk_start,
      MakeTensor(paged_output, {chunk_len, num_attention_heads, head_dim}));

  const std::vector<float> expected_chunk_output{
      dense_output[4],
      dense_output[5],
      dense_output[6],
      dense_output[7],
  };
  const std::vector<float> first_query_output{
      paged_output[0],
      paged_output[1],
  };
  const std::vector<float> second_query_output{
      paged_output[2],
      paged_output[3],
  };

  ExpectAllClose(
      paged_output,
      expected_chunk_output,
      1e-5f,
      "paged chunked-prefill attention output mismatch");
  ExpectNotIdentical(
      first_query_output,
      second_query_output,
      1e-5f,
      "paged chunked-prefill attention should respect intra-chunk causal growth");
}

void TestPagedAttentionPackedPrefillMatchesPerSegmentBaseline() {
  constexpr std::int32_t block_tokens = 2;
  constexpr std::int32_t num_attention_heads = 1;
  constexpr std::int32_t num_key_value_heads = 1;
  constexpr std::int32_t head_dim = 2;

  std::vector<float> key_pool{
      1.0f, 0.0f,
      0.0f, 1.0f,
      1.0f, 1.0f,
      -1.0f, 1.0f,
      0.5f, 1.5f,
      1.5f, 0.5f,
  };
  std::vector<float> value_pool{
      1.0f, 10.0f,
      2.0f, 20.0f,
      3.0f, 30.0f,
      4.0f, 40.0f,
      5.0f, 50.0f,
      6.0f, 60.0f,
  };

  std::vector<float> segment_a_q{
      1.0f, 0.0f,
      0.0f, 1.0f,
  };
  std::vector<float> segment_b_q{
      1.0f, 0.5f,
      0.5f, 1.0f,
  };
  std::vector<float> packed_q = segment_a_q;
  packed_q.insert(packed_q.end(), segment_b_q.begin(), segment_b_q.end());

  std::vector<std::int32_t> segment_a_block_table{0};
  std::vector<std::int32_t> segment_b_block_table{1, 2};

  mytrue_vllm::DecodeAttentionMetadata segment_a_metadata;
  segment_a_metadata.block_table = segment_a_block_table.data();
  segment_a_metadata.num_blocks = static_cast<std::int32_t>(segment_a_block_table.size());
  segment_a_metadata.query_position = 1;
  segment_a_metadata.kv_seq_len = 2;

  mytrue_vllm::DecodeAttentionMetadata segment_b_metadata;
  segment_b_metadata.block_table = segment_b_block_table.data();
  segment_b_metadata.num_blocks = static_cast<std::int32_t>(segment_b_block_table.size());
  segment_b_metadata.query_position = 3;
  segment_b_metadata.kv_seq_len = 4;

  std::vector<float> segment_a_output(4, 0.0f);
  std::vector<float> segment_b_output(4, 0.0f);
  mytrue_vllm::LaunchPagedAttentionPrefill(
      MakeTensor(segment_a_q, {2, num_attention_heads, head_dim}),
      MakeTensor(key_pool, {3, num_key_value_heads, block_tokens, head_dim}),
      MakeTensor(value_pool, {3, num_key_value_heads, block_tokens, head_dim}),
      segment_a_metadata,
      0,
      MakeTensor(segment_a_output, {2, num_attention_heads, head_dim}));
  mytrue_vllm::LaunchPagedAttentionPrefill(
      MakeTensor(segment_b_q, {2, num_attention_heads, head_dim}),
      MakeTensor(key_pool, {3, num_key_value_heads, block_tokens, head_dim}),
      MakeTensor(value_pool, {3, num_key_value_heads, block_tokens, head_dim}),
      segment_b_metadata,
      2,
      MakeTensor(segment_b_output, {2, num_attention_heads, head_dim}));

  std::vector<float> expected_output = segment_a_output;
  expected_output.insert(expected_output.end(), segment_b_output.begin(), segment_b_output.end());

  std::vector<std::int32_t> query_segment_ids{0, 0, 1, 1};
  std::vector<std::int32_t> query_positions{0, 1, 2, 3};
  std::vector<std::int32_t> segment_block_tables{0, 1, 2};
  std::vector<std::int32_t> segment_block_table_indptr{0, 1, 3};
  mytrue_vllm::PackedPrefillAttentionMetadata packed_metadata;
  packed_metadata.query_segment_ids = query_segment_ids.data();
  packed_metadata.query_positions = query_positions.data();
  packed_metadata.segment_block_tables = segment_block_tables.data();
  packed_metadata.segment_block_table_indptr = segment_block_table_indptr.data();
  packed_metadata.packed_token_count = static_cast<std::int32_t>(query_segment_ids.size());
  packed_metadata.num_segments = 2;

  std::vector<float> packed_output(8, 0.0f);
  mytrue_vllm::LaunchPagedAttentionPackedPrefill(
      MakeTensor(packed_q, {4, num_attention_heads, head_dim}),
      MakeTensor(key_pool, {3, num_key_value_heads, block_tokens, head_dim}),
      MakeTensor(value_pool, {3, num_key_value_heads, block_tokens, head_dim}),
      packed_metadata,
      MakeTensor(packed_output, {4, num_attention_heads, head_dim}));

  ExpectAllClose(
      packed_output,
      expected_output,
      1e-5f,
      "packed paged prefill attention should match the per-segment baseline");
}

void TestPagedAttentionPackedPrefillCudaMatchesCpuBaseline() {
  if (!CanRunCudaPagedAttentionTests()) {
    return;
  }

  constexpr std::int32_t block_tokens = 2;
  constexpr std::int32_t num_attention_heads = 1;
  constexpr std::int32_t num_key_value_heads = 1;
  constexpr std::int32_t head_dim = 2;

  std::vector<float> key_pool{
      1.0f, 0.0f,
      0.0f, 1.0f,
      1.0f, 1.0f,
      -1.0f, 1.0f,
      0.5f, 1.5f,
      1.5f, 0.5f,
  };
  std::vector<float> value_pool{
      1.0f, 10.0f,
      2.0f, 20.0f,
      3.0f, 30.0f,
      4.0f, 40.0f,
      5.0f, 50.0f,
      6.0f, 60.0f,
  };
  std::vector<float> packed_q{
      1.0f, 0.0f,
      0.0f, 1.0f,
      1.0f, 0.5f,
      0.5f, 1.0f,
  };
  std::vector<std::int32_t> query_segment_ids{0, 0, 1, 1};
  std::vector<std::int32_t> query_positions{0, 1, 2, 3};
  std::vector<std::int32_t> segment_block_tables{0, 1, 2};
  std::vector<std::int32_t> segment_block_table_indptr{0, 1, 3};
  mytrue_vllm::PackedPrefillAttentionMetadata packed_metadata;
  packed_metadata.query_segment_ids = query_segment_ids.data();
  packed_metadata.query_positions = query_positions.data();
  packed_metadata.segment_block_tables = segment_block_tables.data();
  packed_metadata.segment_block_table_indptr = segment_block_table_indptr.data();
  packed_metadata.packed_token_count = static_cast<std::int32_t>(query_segment_ids.size());
  packed_metadata.num_segments = 2;

  std::vector<float> cpu_output(8, 0.0f);
  mytrue_vllm::LaunchPagedAttentionPackedPrefill(
      MakeTensor(packed_q, {4, num_attention_heads, head_dim}),
      MakeTensor(key_pool, {3, num_key_value_heads, block_tokens, head_dim}),
      MakeTensor(value_pool, {3, num_key_value_heads, block_tokens, head_dim}),
      packed_metadata,
      MakeTensor(cpu_output, {4, num_attention_heads, head_dim}));

  DeviceTensor device_q(packed_q, {4, num_attention_heads, head_dim});
  DeviceTensor device_key_cache(key_pool, {3, num_key_value_heads, block_tokens, head_dim});
  DeviceTensor device_value_cache(
      value_pool, {3, num_key_value_heads, block_tokens, head_dim});
  DeviceTensor device_output(cpu_output.size(), {4, num_attention_heads, head_dim});

  mytrue_vllm::LaunchPagedAttentionPackedPrefill(
      device_q.view,
      device_key_cache.view,
      device_value_cache.view,
      packed_metadata,
      device_output.view);

  ExpectAllClose(
      device_output.CopyToHost(cpu_output.size()),
      cpu_output,
      1e-5f,
      "packed paged prefill CUDA output should match CPU baseline");
}

void TestPagedAttentionPackedPrefillCudaMatchesCpuBaselineWithGroupedHeads() {
  if (!CanRunCudaPagedAttentionTests()) {
    return;
  }

  constexpr std::int32_t block_tokens = 2;
  constexpr std::int32_t num_attention_heads = 4;
  constexpr std::int32_t num_key_value_heads = 2;
  constexpr std::int32_t head_dim = 2;

  std::vector<float> key_pool{
      1.0f, 0.0f,
      0.0f, 1.0f,
      1.0f, 1.0f,
      2.0f, 0.0f,

      0.0f, 2.0f,
      2.0f, 2.0f,
      1.0f, -1.0f,
      0.5f, 1.5f,

      1.5f, 0.5f,
      -0.5f, 1.0f,
      2.0f, 1.0f,
      1.0f, 2.0f,
  };
  std::vector<float> value_pool{
      10.0f, 1.0f,
      20.0f, 2.0f,
      30.0f, 3.0f,
      40.0f, 4.0f,

      100.0f, 10.0f,
      200.0f, 20.0f,
      300.0f, 30.0f,
      400.0f, 40.0f,

      50.0f, 5.0f,
      60.0f, 6.0f,
      500.0f, 50.0f,
      600.0f, 60.0f,
  };
  std::vector<float> packed_q{
      1.0f, 0.0f,
      1.0f, 0.0f,
      0.0f, 1.0f,
      0.0f, 1.0f,

      0.2f, 0.8f,
      0.2f, 0.8f,
      1.2f, 0.1f,
      1.2f, 0.1f,

      1.0f, 1.0f,
      1.0f, 1.0f,
      0.3f, 0.9f,
      0.3f, 0.9f,

      1.5f, 0.5f,
      1.5f, 0.5f,
      0.2f, 1.4f,
      0.2f, 1.4f,
  };
  std::vector<std::int32_t> query_segment_ids{0, 0, 1, 1};
  std::vector<std::int32_t> query_positions{1, 2, 0, 1};
  std::vector<std::int32_t> segment_block_tables{0, 1, 2};
  std::vector<std::int32_t> segment_block_table_indptr{0, 2, 3};
  mytrue_vllm::PackedPrefillAttentionMetadata packed_metadata;
  packed_metadata.query_segment_ids = query_segment_ids.data();
  packed_metadata.query_positions = query_positions.data();
  packed_metadata.segment_block_tables = segment_block_tables.data();
  packed_metadata.segment_block_table_indptr = segment_block_table_indptr.data();
  packed_metadata.packed_token_count = static_cast<std::int32_t>(query_segment_ids.size());
  packed_metadata.num_segments = 2;

  std::vector<float> cpu_output(
      static_cast<std::size_t>(packed_metadata.packed_token_count) * num_attention_heads * head_dim,
      0.0f);
  mytrue_vllm::LaunchPagedAttentionPackedPrefill(
      MakeTensor(packed_q, {4, num_attention_heads, head_dim}),
      MakeTensor(key_pool, {3, num_key_value_heads, block_tokens, head_dim}),
      MakeTensor(value_pool, {3, num_key_value_heads, block_tokens, head_dim}),
      packed_metadata,
      MakeTensor(cpu_output, {4, num_attention_heads, head_dim}));

  const std::vector<std::int32_t> expected_kv_head_for_attention_head{0, 0, 1, 1};

  for (std::int32_t token_idx = 0; token_idx < packed_metadata.packed_token_count; ++token_idx) {
    const std::vector<float> head0 =
        TokenHeadSlice(cpu_output, token_idx, 0, num_attention_heads, head_dim);
    const std::vector<float> head1 =
        TokenHeadSlice(cpu_output, token_idx, 1, num_attention_heads, head_dim);
    const std::vector<float> head2 =
        TokenHeadSlice(cpu_output, token_idx, 2, num_attention_heads, head_dim);
    const std::vector<float> head3 =
        TokenHeadSlice(cpu_output, token_idx, 3, num_attention_heads, head_dim);

    ExpectAllClose(
        head0,
        head1,
        1e-6f,
        "heads in kv group 0 should produce identical CPU outputs");
    ExpectAllClose(
        head2,
        head3,
        1e-6f,
        "heads in kv group 1 should produce identical CPU outputs");
    ExpectNotIdentical(
        head0,
        head2,
        1e-5f,
        "different kv groups should produce distinct CPU outputs");

    for (std::int32_t head_idx = 0; head_idx < num_attention_heads; ++head_idx) {
      std::vector<float> q_head =
          TokenHeadSlice(packed_q, token_idx, head_idx, num_attention_heads, head_dim);
      std::vector<float> dense_k = MaterializePagedKvSequenceForHead(
          key_pool,
          segment_block_tables,
          segment_block_table_indptr,
          query_segment_ids[token_idx],
          query_positions[token_idx],
          expected_kv_head_for_attention_head[head_idx],
          num_key_value_heads,
          block_tokens,
          head_dim);
      std::vector<float> dense_v = MaterializePagedKvSequenceForHead(
          value_pool,
          segment_block_tables,
          segment_block_table_indptr,
          query_segment_ids[token_idx],
          query_positions[token_idx],
          expected_kv_head_for_attention_head[head_idx],
          num_key_value_heads,
          block_tokens,
          head_dim);
      std::vector<float> dense_output(head_dim, 0.0f);
      mytrue_vllm::LaunchDenseAttentionDecode(
          MakeTensor(q_head, {1, 1, head_dim}),
          MakeTensor(dense_k, {query_positions[token_idx] + 1, 1, head_dim}),
          MakeTensor(dense_v, {query_positions[token_idx] + 1, 1, head_dim}),
          MakeTensor(dense_output, {1, 1, head_dim}));
      ExpectAllClose(
          TokenHeadSlice(cpu_output, token_idx, head_idx, num_attention_heads, head_dim),
          dense_output,
          1e-5f,
          "packed paged CPU output should match explicit dense kv-head oracle");
    }
  }

  DeviceTensor device_q(packed_q, {4, num_attention_heads, head_dim});
  DeviceTensor device_key_cache(key_pool, {3, num_key_value_heads, block_tokens, head_dim});
  DeviceTensor device_value_cache(
      value_pool, {3, num_key_value_heads, block_tokens, head_dim});
  DeviceTensor device_output(cpu_output.size(), {4, num_attention_heads, head_dim});

  mytrue_vllm::LaunchPagedAttentionPackedPrefill(
      device_q.view,
      device_key_cache.view,
      device_value_cache.view,
      packed_metadata,
      device_output.view);

  ExpectAllClose(
      device_output.CopyToHost(cpu_output.size()),
      cpu_output,
      1e-4f,
      "grouped-head packed paged prefill CUDA output should match CPU baseline");
}

void TestPagedAttentionPackedPrefillCudaBaselineStats() {
  if (!CanRunCudaPagedAttentionTests()) {
    return;
  }

  constexpr std::int32_t block_tokens = 2;
  constexpr std::int32_t num_attention_heads = 1;
  constexpr std::int32_t num_key_value_heads = 1;
  constexpr std::int32_t head_dim = 4;

  std::vector<float> key_pool{
      1.0f, 0.0f, 0.5f, -0.5f,
      0.0f, 1.0f, -0.5f, 0.5f,
      1.0f, 1.0f, 0.25f, 0.75f,
      -1.0f, 1.0f, 0.75f, 0.25f,
      0.5f, 1.5f, 1.0f, 0.0f,
      1.5f, 0.5f, 0.0f, 1.0f,
  };
  std::vector<float> value_pool{
      1.0f, 10.0f, 100.0f, 1000.0f,
      2.0f, 20.0f, 200.0f, 2000.0f,
      3.0f, 30.0f, 300.0f, 3000.0f,
      4.0f, 40.0f, 400.0f, 4000.0f,
      5.0f, 50.0f, 500.0f, 5000.0f,
      6.0f, 60.0f, 600.0f, 6000.0f,
  };
  std::vector<float> packed_q{
      1.0f, 0.0f, 0.25f, 0.75f,
      0.0f, 1.0f, 0.75f, 0.25f,
      1.0f, 0.5f, 0.5f, 1.0f,
      0.5f, 1.0f, 1.0f, 0.5f,
  };
  std::vector<std::int32_t> query_segment_ids{0, 0, 1, 1};
  std::vector<std::int32_t> query_positions{0, 1, 2, 3};
  std::vector<std::int32_t> segment_block_tables{0, 1, 2};
  std::vector<std::int32_t> segment_block_table_indptr{0, 1, 3};
  mytrue_vllm::PackedPrefillAttentionMetadata packed_metadata;
  packed_metadata.query_segment_ids = query_segment_ids.data();
  packed_metadata.query_positions = query_positions.data();
  packed_metadata.segment_block_tables = segment_block_tables.data();
  packed_metadata.segment_block_table_indptr = segment_block_table_indptr.data();
  packed_metadata.packed_token_count = static_cast<std::int32_t>(query_segment_ids.size());
  packed_metadata.num_segments = 2;

  DeviceTensor device_q(packed_q, {4, num_attention_heads, head_dim});
  DeviceTensor device_key_cache(key_pool, {3, num_key_value_heads, block_tokens, head_dim});
  DeviceTensor device_value_cache(
      value_pool, {3, num_key_value_heads, block_tokens, head_dim});
  DeviceTensor device_output(16, {4, num_attention_heads, head_dim});
  mytrue_vllm::PackedPrefillAttentionLaunchOptions options;
  options.cuda_kernel_mode = mytrue_vllm::PackedPrefillCudaKernelMode::kBaseline;
  mytrue_vllm::PackedPrefillAttentionLaunchStats stats;

  mytrue_vllm::LaunchPagedAttentionPackedPrefill(
      device_q.view,
      device_key_cache.view,
      device_value_cache.view,
      packed_metadata,
      options,
      &stats,
      device_output.view);

  ExpectKernelVariant(
      stats,
      mytrue_vllm::PackedPrefillCudaKernelVariant::kBaseline,
      "");
}

void TestPagedAttentionPackedPrefillCpuOverloadStats() {
  constexpr std::int32_t block_tokens = 2;
  constexpr std::int32_t num_attention_heads = 1;
  constexpr std::int32_t num_key_value_heads = 1;
  constexpr std::int32_t head_dim = 2;

  std::vector<float> key_pool{
      1.0f, 0.0f,
      0.0f, 1.0f,
      1.0f, 1.0f,
      -1.0f, 1.0f,
      0.5f, 1.5f,
      1.5f, 0.5f,
  };
  std::vector<float> value_pool{
      1.0f, 10.0f,
      2.0f, 20.0f,
      3.0f, 30.0f,
      4.0f, 40.0f,
      5.0f, 50.0f,
      6.0f, 60.0f,
  };
  std::vector<float> packed_q{
      1.0f, 0.0f,
      0.0f, 1.0f,
      1.0f, 0.5f,
      0.5f, 1.0f,
  };
  std::vector<std::int32_t> query_segment_ids{0, 0, 1, 1};
  std::vector<std::int32_t> query_positions{0, 1, 2, 3};
  std::vector<std::int32_t> segment_block_tables{0, 1, 2};
  std::vector<std::int32_t> segment_block_table_indptr{0, 1, 3};
  mytrue_vllm::PackedPrefillAttentionMetadata packed_metadata;
  packed_metadata.query_segment_ids = query_segment_ids.data();
  packed_metadata.query_positions = query_positions.data();
  packed_metadata.segment_block_tables = segment_block_tables.data();
  packed_metadata.segment_block_table_indptr = segment_block_table_indptr.data();
  packed_metadata.packed_token_count = static_cast<std::int32_t>(query_segment_ids.size());
  packed_metadata.num_segments = 2;

  std::vector<float> output(8, 0.0f);
  mytrue_vllm::PackedPrefillAttentionLaunchOptions options;
  mytrue_vllm::PackedPrefillAttentionLaunchStats stats;

  mytrue_vllm::LaunchPagedAttentionPackedPrefill(
      MakeTensor(packed_q, {4, num_attention_heads, head_dim}),
      MakeTensor(key_pool, {3, num_key_value_heads, block_tokens, head_dim}),
      MakeTensor(value_pool, {3, num_key_value_heads, block_tokens, head_dim}),
      packed_metadata,
      options,
      &stats,
      MakeTensor(output, {4, num_attention_heads, head_dim}));

  ExpectKernelVariant(
      stats,
      mytrue_vllm::PackedPrefillCudaKernelVariant::kNotApplicable,
      "");
}

void TestPagedAttentionPackedPrefillCudaAutoFallbackStats() {
  if (!CanRunCudaPagedAttentionTests()) {
    return;
  }

  constexpr std::int32_t block_tokens = 2;
  constexpr std::int32_t num_attention_heads = 1;
  constexpr std::int32_t num_key_value_heads = 1;
  constexpr std::int32_t head_dim = 3;

  std::vector<float> key_pool{
      1.0f, 0.0f, 0.5f,
      0.0f, 1.0f, -0.5f,
      1.0f, 1.0f, 0.25f,
      -1.0f, 1.0f, 0.75f,
      0.5f, 1.5f, 1.0f,
      1.5f, 0.5f, 0.0f,
  };
  std::vector<float> value_pool{
      1.0f, 10.0f, 100.0f,
      2.0f, 20.0f, 200.0f,
      3.0f, 30.0f, 300.0f,
      4.0f, 40.0f, 400.0f,
      5.0f, 50.0f, 500.0f,
      6.0f, 60.0f, 600.0f,
  };
  std::vector<float> packed_q{
      1.0f, 0.0f, 0.25f,
      0.0f, 1.0f, 0.75f,
      1.0f, 0.5f, 0.5f,
      0.5f, 1.0f, 1.0f,
  };
  std::vector<std::int32_t> query_segment_ids{0, 0, 1, 1};
  std::vector<std::int32_t> query_positions{0, 1, 2, 3};
  std::vector<std::int32_t> segment_block_tables{0, 1, 2};
  std::vector<std::int32_t> segment_block_table_indptr{0, 1, 3};
  mytrue_vllm::PackedPrefillAttentionMetadata packed_metadata;
  packed_metadata.query_segment_ids = query_segment_ids.data();
  packed_metadata.query_positions = query_positions.data();
  packed_metadata.segment_block_tables = segment_block_tables.data();
  packed_metadata.segment_block_table_indptr = segment_block_table_indptr.data();
  packed_metadata.packed_token_count = static_cast<std::int32_t>(query_segment_ids.size());
  packed_metadata.num_segments = 2;

  std::vector<float> cpu_output(12, 0.0f);
  mytrue_vllm::LaunchPagedAttentionPackedPrefill(
      MakeTensor(packed_q, {4, num_attention_heads, head_dim}),
      MakeTensor(key_pool, {3, num_key_value_heads, block_tokens, head_dim}),
      MakeTensor(value_pool, {3, num_key_value_heads, block_tokens, head_dim}),
      packed_metadata,
      MakeTensor(cpu_output, {4, num_attention_heads, head_dim}));

  DeviceTensor device_q(packed_q, {4, num_attention_heads, head_dim});
  DeviceTensor device_key_cache(key_pool, {3, num_key_value_heads, block_tokens, head_dim});
  DeviceTensor device_value_cache(
      value_pool, {3, num_key_value_heads, block_tokens, head_dim});
  DeviceTensor device_output(12, {4, num_attention_heads, head_dim});
  mytrue_vllm::PackedPrefillAttentionLaunchOptions options;
  options.cuda_kernel_mode = mytrue_vllm::PackedPrefillCudaKernelMode::kAuto;
  mytrue_vllm::PackedPrefillAttentionLaunchStats stats;

  mytrue_vllm::LaunchPagedAttentionPackedPrefill(
      device_q.view,
      device_key_cache.view,
      device_value_cache.view,
      packed_metadata,
      options,
      &stats,
      device_output.view);

  ExpectKernelVariant(
      stats,
      mytrue_vllm::PackedPrefillCudaKernelVariant::kBaselineFallback,
      "unsupported_head_dim");
  ExpectAllClose(
      device_output.CopyToHost(cpu_output.size()),
      cpu_output,
      1e-4f,
      "packed paged prefill CUDA auto fallback should match CPU baseline oracle");
}

void TestPagedAttentionPackedPrefillCudaSpecializedMatchesCpuBaseline() {
  if (!CanRunCudaPagedAttentionTests()) {
    return;
  }

  constexpr std::int32_t block_tokens = 2;
  constexpr std::int32_t num_attention_heads = 4;
  constexpr std::int32_t num_key_value_heads = 2;
  constexpr std::int32_t head_dim = 4;

  std::vector<float> key_pool{
      1.0f, 0.0f, 0.5f, -0.5f,
      0.0f, 1.0f, -0.5f, 0.5f,
      1.0f, 1.0f, 0.25f, 0.75f,
      2.0f, 0.0f, 0.5f, 1.0f,

      0.0f, 2.0f, 1.0f, -1.0f,
      2.0f, 2.0f, -0.5f, 0.5f,
      1.0f, -1.0f, 0.25f, 1.5f,
      0.5f, 1.5f, 1.25f, -0.25f,

      1.5f, 0.5f, 0.0f, 1.0f,
      -0.5f, 1.0f, 1.5f, 0.0f,
      2.0f, 1.0f, -1.0f, 0.5f,
      1.0f, 2.0f, 0.75f, 1.25f,
  };
  std::vector<float> value_pool{
      1.0f, 0.1f, 2.0f, 0.5f,
      2.0f, 0.2f, 3.0f, 0.6f,
      3.0f, 0.3f, 4.0f, 0.7f,
      4.0f, 0.4f, 5.0f, 0.8f,

      10.0f, 1.0f, 20.0f, 2.0f,
      20.0f, 2.0f, 30.0f, 3.0f,
      30.0f, 3.0f, 40.0f, 4.0f,
      40.0f, 4.0f, 50.0f, 5.0f,

      5.0f, 0.5f, 6.0f, 0.9f,
      6.0f, 0.6f, 7.0f, 1.0f,
      15.0f, 1.5f, 25.0f, 2.5f,
      16.0f, 1.6f, 26.0f, 2.6f,
  };
  std::vector<float> packed_q{
      1.0f, 0.0f, 0.25f, 0.75f,
      1.0f, 0.0f, 0.25f, 0.75f,
      0.0f, 1.0f, 0.75f, 0.25f,
      0.0f, 1.0f, 0.75f, 0.25f,

      0.2f, 0.8f, 1.0f, -0.2f,
      0.2f, 0.8f, 1.0f, -0.2f,
      1.2f, 0.1f, -0.3f, 0.7f,
      1.2f, 0.1f, -0.3f, 0.7f,

      1.0f, 1.0f, 0.5f, 0.5f,
      1.0f, 1.0f, 0.5f, 0.5f,
      0.3f, 0.9f, 1.1f, -0.4f,
      0.3f, 0.9f, 1.1f, -0.4f,

      1.5f, 0.5f, -0.25f, 0.75f,
      1.5f, 0.5f, -0.25f, 0.75f,
      0.2f, 1.4f, 0.6f, 0.8f,
      0.2f, 1.4f, 0.6f, 0.8f,
  };
  std::vector<std::int32_t> query_segment_ids{0, 0, 1, 1};
  std::vector<std::int32_t> query_positions{1, 2, 0, 1};
  std::vector<std::int32_t> segment_block_tables{0, 1, 2};
  std::vector<std::int32_t> segment_block_table_indptr{0, 2, 3};
  mytrue_vllm::PackedPrefillAttentionMetadata packed_metadata;
  packed_metadata.query_segment_ids = query_segment_ids.data();
  packed_metadata.query_positions = query_positions.data();
  packed_metadata.segment_block_tables = segment_block_tables.data();
  packed_metadata.segment_block_table_indptr = segment_block_table_indptr.data();
  packed_metadata.packed_token_count = 4;
  packed_metadata.num_segments = 2;

  std::vector<float> cpu_output(
      static_cast<std::size_t>(packed_metadata.packed_token_count) * num_attention_heads * head_dim,
      0.0f);
  mytrue_vllm::LaunchPagedAttentionPackedPrefill(
      MakeTensor(packed_q, {4, num_attention_heads, head_dim}),
      MakeTensor(key_pool, {3, num_key_value_heads, block_tokens, head_dim}),
      MakeTensor(value_pool, {3, num_key_value_heads, block_tokens, head_dim}),
      packed_metadata,
      MakeTensor(cpu_output, {4, num_attention_heads, head_dim}));

  DeviceTensor device_q(packed_q, {4, num_attention_heads, head_dim});
  DeviceTensor device_key_cache(key_pool, {3, num_key_value_heads, block_tokens, head_dim});
  DeviceTensor device_value_cache(
      value_pool, {3, num_key_value_heads, block_tokens, head_dim});
  DeviceTensor device_output(cpu_output.size(), {4, num_attention_heads, head_dim});
  mytrue_vllm::PackedPrefillAttentionLaunchOptions options;
  options.cuda_kernel_mode = mytrue_vllm::PackedPrefillCudaKernelMode::kSpecialized;
  mytrue_vllm::PackedPrefillAttentionLaunchStats stats;

  mytrue_vllm::LaunchPagedAttentionPackedPrefill(
      device_q.view,
      device_key_cache.view,
      device_value_cache.view,
      packed_metadata,
      options,
      &stats,
      device_output.view);

  ExpectKernelVariant(
      stats,
      mytrue_vllm::PackedPrefillCudaKernelVariant::kSpecialized,
      "");
  ExpectAllClose(
      device_output.CopyToHost(cpu_output.size()),
      cpu_output,
      1e-4f,
      "packed paged prefill CUDA specialized output should match CPU baseline oracle");
}

void TestPagedAttentionPackedPrefillCudaSpecializedRejectsUnsupportedHeadDim() {
  if (!CanRunCudaPagedAttentionTests()) {
    return;
  }

  constexpr std::int32_t block_tokens = 2;
  constexpr std::int32_t num_attention_heads = 1;
  constexpr std::int32_t num_key_value_heads = 1;
  constexpr std::int32_t head_dim = 3;

  std::vector<float> key_pool{
      1.0f, 0.0f, 0.5f,
      0.0f, 1.0f, -0.5f,
  };
  std::vector<float> value_pool{
      1.0f, 10.0f, 100.0f,
      2.0f, 20.0f, 200.0f,
  };
  std::vector<float> packed_q{
      1.0f, 0.0f, 0.25f,
  };
  std::vector<std::int32_t> query_segment_ids{0};
  std::vector<std::int32_t> query_positions{0};
  std::vector<std::int32_t> segment_block_tables{0};
  std::vector<std::int32_t> segment_block_table_indptr{0, 1};
  mytrue_vllm::PackedPrefillAttentionMetadata packed_metadata;
  packed_metadata.query_segment_ids = query_segment_ids.data();
  packed_metadata.query_positions = query_positions.data();
  packed_metadata.segment_block_tables = segment_block_tables.data();
  packed_metadata.segment_block_table_indptr = segment_block_table_indptr.data();
  packed_metadata.packed_token_count = 1;
  packed_metadata.num_segments = 1;

  DeviceTensor device_q(packed_q, {1, num_attention_heads, head_dim});
  DeviceTensor device_key_cache(key_pool, {1, num_key_value_heads, block_tokens, head_dim});
  DeviceTensor device_value_cache(
      value_pool, {1, num_key_value_heads, block_tokens, head_dim});
  DeviceTensor device_output(3, {1, num_attention_heads, head_dim});
  mytrue_vllm::PackedPrefillAttentionLaunchOptions options;
  options.cuda_kernel_mode = mytrue_vllm::PackedPrefillCudaKernelMode::kSpecialized;
  mytrue_vllm::PackedPrefillAttentionLaunchStats stats;

  try {
    mytrue_vllm::LaunchPagedAttentionPackedPrefill(
        device_q.view,
        device_key_cache.view,
        device_value_cache.view,
        packed_metadata,
        options,
        &stats,
        device_output.view);
  } catch (const std::runtime_error& ex) {
    ExpectSubstring(
        ex.what(),
        "unsupported_head_dim",
        "specialized packed prefill should fail closed for unsupported head_dim");
    return;
  }

  throw std::runtime_error(
      "expected specialized packed prefill to reject unsupported_head_dim");
}

void TestPagedAttentionPackedPrefillCudaAutoSpecializedStatsWithPaddedLanes() {
  if (!CanRunCudaPagedAttentionTests()) {
    return;
  }

  constexpr std::int32_t block_tokens = 2;
  constexpr std::int32_t num_attention_heads = 4;
  constexpr std::int32_t num_key_value_heads = 2;
  constexpr std::int32_t head_dim = 36;
  constexpr std::int32_t total_physical_blocks = 3;
  constexpr std::int32_t packed_token_count = 4;

  std::vector<float> key_pool(
      static_cast<std::size_t>(total_physical_blocks) * num_key_value_heads * block_tokens *
          head_dim,
      0.0f);
  std::vector<float> value_pool(key_pool.size(), 0.0f);
  std::vector<float> packed_q(
      static_cast<std::size_t>(packed_token_count) * num_attention_heads * head_dim,
      0.0f);

  for (std::int32_t physical_block_idx = 0; physical_block_idx < total_physical_blocks;
       ++physical_block_idx) {
    for (std::int32_t kv_head_idx = 0; kv_head_idx < num_key_value_heads; ++kv_head_idx) {
      for (std::int32_t block_offset = 0; block_offset < block_tokens; ++block_offset) {
        for (std::int32_t dim = 0; dim < head_dim; ++dim) {
          const std::size_t idx =
              ((((static_cast<std::size_t>(physical_block_idx) * num_key_value_heads) +
                 kv_head_idx) *
                    block_tokens +
                block_offset) *
                   head_dim) +
              dim;
          key_pool[idx] = static_cast<float>(
              ((physical_block_idx * 11 + kv_head_idx * 7 + block_offset * 5 + dim * 3) % 23) -
              11) *
              0.05f;
          value_pool[idx] = static_cast<float>(
              ((physical_block_idx * 13 + kv_head_idx * 17 + block_offset * 3 + dim * 2) % 29) -
              14) *
              0.15f;
        }
      }
    }
  }

  for (std::int32_t token_idx = 0; token_idx < packed_token_count; ++token_idx) {
    for (std::int32_t head_idx = 0; head_idx < num_attention_heads; ++head_idx) {
      for (std::int32_t dim = 0; dim < head_dim; ++dim) {
        const std::size_t idx =
            ((static_cast<std::size_t>(token_idx) * num_attention_heads + head_idx) * head_dim) +
            dim;
        packed_q[idx] = static_cast<float>(
            ((token_idx * 19 + head_idx * 11 + dim * 5) % 31) - 15) *
            0.04f;
      }
    }
  }

  std::vector<std::int32_t> query_segment_ids{0, 0, 1, 1};
  std::vector<std::int32_t> query_positions{1, 2, 0, 1};
  std::vector<std::int32_t> segment_block_tables{0, 1, 2};
  std::vector<std::int32_t> segment_block_table_indptr{0, 2, 3};
  mytrue_vllm::PackedPrefillAttentionMetadata packed_metadata;
  packed_metadata.query_segment_ids = query_segment_ids.data();
  packed_metadata.query_positions = query_positions.data();
  packed_metadata.segment_block_tables = segment_block_tables.data();
  packed_metadata.segment_block_table_indptr = segment_block_table_indptr.data();
  packed_metadata.packed_token_count = packed_token_count;
  packed_metadata.num_segments = 2;

  std::vector<float> cpu_output(
      static_cast<std::size_t>(packed_token_count) * num_attention_heads * head_dim,
      0.0f);
  mytrue_vllm::LaunchPagedAttentionPackedPrefill(
      MakeTensor(packed_q, {packed_token_count, num_attention_heads, head_dim}),
      MakeTensor(
          key_pool,
          {total_physical_blocks, num_key_value_heads, block_tokens, head_dim}),
      MakeTensor(
          value_pool,
          {total_physical_blocks, num_key_value_heads, block_tokens, head_dim}),
      packed_metadata,
      MakeTensor(cpu_output, {packed_token_count, num_attention_heads, head_dim}));

  DeviceTensor device_q(packed_q, {packed_token_count, num_attention_heads, head_dim});
  DeviceTensor device_key_cache(
      key_pool,
      {total_physical_blocks, num_key_value_heads, block_tokens, head_dim});
  DeviceTensor device_value_cache(
      value_pool,
      {total_physical_blocks, num_key_value_heads, block_tokens, head_dim});
  DeviceTensor device_output(
      cpu_output.size(),
      {packed_token_count, num_attention_heads, head_dim});
  mytrue_vllm::PackedPrefillAttentionLaunchOptions options;
  options.cuda_kernel_mode = mytrue_vllm::PackedPrefillCudaKernelMode::kAuto;
  mytrue_vllm::PackedPrefillAttentionLaunchStats stats;

  mytrue_vllm::LaunchPagedAttentionPackedPrefill(
      device_q.view,
      device_key_cache.view,
      device_value_cache.view,
      packed_metadata,
      options,
      &stats,
      device_output.view);

  ExpectKernelVariant(
      stats,
      mytrue_vllm::PackedPrefillCudaKernelVariant::kSpecialized,
      "");
  ExpectAllClose(
      device_output.CopyToHost(cpu_output.size()),
      cpu_output,
      1e-4f,
      "packed paged prefill CUDA auto should dispatch specialized kernel and match CPU oracle");
}

}  // namespace

int main() {
  try {
    TestPagedAttentionDecodeMatchesDenseDecode();
    TestPagedAttentionPrefillMatchesDensePrefill();
    TestPagedAttentionPackedPrefillMatchesPerSegmentBaseline();
    TestPagedAttentionPackedPrefillCudaMatchesCpuBaseline();
    TestPagedAttentionPackedPrefillCudaMatchesCpuBaselineWithGroupedHeads();
    TestPagedAttentionPackedPrefillCudaBaselineStats();
    TestPagedAttentionPackedPrefillCpuOverloadStats();
    TestPagedAttentionPackedPrefillCudaAutoFallbackStats();
    TestPagedAttentionPackedPrefillCudaSpecializedMatchesCpuBaseline();
    TestPagedAttentionPackedPrefillCudaSpecializedRejectsUnsupportedHeadDim();
    TestPagedAttentionPackedPrefillCudaAutoSpecializedStatsWithPaddedLanes();
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "test_paged_attention failed: " << ex.what() << '\n';
  } catch (...) {
    std::cerr << "test_paged_attention failed: unknown exception\n";
  }

  return 1;
}
