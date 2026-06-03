#include "model/decoder_only_model_base.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/cuda_utils.h"
#include "kernels/launchers.h"
#include "memory/continuous_kv_cache.h"
#include "memory/paged_kv_cache.h"
#include "runtime/tensor_view_utils.h"

namespace mytrue_vllm {

namespace {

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
    MYTRUE_CUDA_CHECK(cudaMemcpy(output.data(), d_output, output_bytes, cudaMemcpyDeviceToHost));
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

void ValidatePackedPrefillForwardInputs(
    const std::vector<PackedPrefillSegmentForwardInput>& segments,
    const std::vector<std::int32_t>& packed_token_ids,
    const std::vector<std::int32_t>& packed_token_positions) {
  if (segments.empty()) {
    throw std::runtime_error("packed prefill group must contain at least one segment");
  }
  if (packed_token_ids.empty()) {
    throw std::runtime_error("packed prefill group token ids must not be empty");
  }
  if (packed_token_ids.size() != packed_token_positions.size()) {
    throw std::runtime_error(
        "packed prefill group token ids and positions must stay aligned");
  }

  std::size_t expected_token_count = 0;
  for (const PackedPrefillSegmentForwardInput& segment : segments) {
    if (segment.sequence_id < 0) {
      throw std::runtime_error("packed prefill segment sequence id must be non-negative");
    }
    if (segment.chunk_start < 0 || segment.chunk_end <= segment.chunk_start) {
      throw std::runtime_error(
          "packed prefill segment chunk span must be positive and non-empty");
    }
    expected_token_count += static_cast<std::size_t>(segment.chunk_end - segment.chunk_start);
  }
  if (expected_token_count != packed_token_ids.size()) {
    throw std::runtime_error(
        "packed prefill group token count must match covered segment chunk spans");
  }
}

}  // namespace

void DecoderOnlyModelBase::CopyVectorToDeviceBuffer(
    const std::vector<float>& values,
    DeviceBuffer& buffer) {
  if (values.empty()) {
    buffer.AllocateBytes(0);
    return;
  }
  buffer.AllocateBytes(values.size() * sizeof(float));
  buffer.CopyFromHost(values.data(), values.size() * sizeof(float));
}

ModelStepOutput DecoderOnlyModelBase::ForwardPrefillArgmax(
    const std::vector<std::int32_t>& prompt_token_ids,
    KVCacheBackend& kv_cache,
    std::int32_t sequence_id) {
  return ForwardPrefillArgmax(prompt_token_ids, kv_cache, nullptr, sequence_id);
}

ModelStepOutput DecoderOnlyModelBase::ForwardPrefillArgmax(
    const std::vector<std::int32_t>& prompt_token_ids,
    KVCacheBackend& kv_cache,
    cudaStream_t compute_stream,
    std::int32_t sequence_id) {
  if (prompt_token_ids.empty()) {
    throw std::runtime_error("prompt token ids must not be empty");
  }

  const std::int32_t seq_len = static_cast<std::int32_t>(prompt_token_ids.size());
  const std::int32_t hidden_size = cfg_.hidden_size;
  std::vector<float> hidden_states(static_cast<std::size_t>(seq_len) * hidden_size, 0.0f);
  std::vector<std::int32_t> positions(seq_len, 0);
  for (std::int32_t idx = 0; idx < seq_len; ++idx) {
    positions[idx] = idx;
  }

  LaunchEmbeddingGather(
      MakeCpuTensor(embedding_table_host_.data(), {cfg_.vocab_size, hidden_size}),
      prompt_token_ids.data(),
      seq_len,
      MakeCpuTensor(hidden_states.data(), {seq_len, hidden_size}));

  std::int32_t logical_block_count = 0;
  std::int32_t kv_cache_seq_len = 0;
  cudaStream_t lm_head_stream = nullptr;
  if (auto* continuous_cache = dynamic_cast<ContinuousKVCache*>(&kv_cache)) {
    if (continuous_cache->num_layers() != cfg_.num_hidden_layers ||
        continuous_cache->max_seq_len() < seq_len) {
      throw std::runtime_error("kv cache is not prepared for prefill");
    }
    continuous_cache->Reset();
    for (std::size_t layer_idx = 0; layer_idx < layers_.size(); ++layer_idx) {
      const auto& layer = layers_[layer_idx];
      layer.ForwardPrefill(
          hidden_states,
          positions,
          continuous_cache->Layer(static_cast<std::int32_t>(layer_idx)),
          gemm_,
          input_workspace_,
          output_workspace_);
    }
    continuous_cache->SetSeqLen(seq_len);
    kv_cache_seq_len = continuous_cache->seq_len();
  } else if (auto* paged_cache = dynamic_cast<PagedKVCache*>(&kv_cache)) {
    if (paged_cache->num_layers() != cfg_.num_hidden_layers ||
        paged_cache->max_seq_len() < seq_len) {
      throw std::runtime_error("kv cache is not prepared for prefill");
    }
    lm_head_stream = compute_stream;
    if (sequence_id < 0) {
      paged_cache->Reset();
    } else if (paged_cache->SequenceSeqLen(sequence_id) != 0) {
      throw std::runtime_error("paged sequence is not empty for prefill");
    }
    std::vector<TokenBlockLocation> token_locations;
    token_locations.reserve(static_cast<std::size_t>(seq_len));
    for (std::int32_t idx = 0; idx < seq_len; ++idx) {
      token_locations.push_back(
          sequence_id < 0 ? paged_cache->AppendTokenSlot()
                          : paged_cache->AppendTokenSlot(sequence_id));
    }
    for (std::size_t layer_idx = 0; layer_idx < layers_.size(); ++layer_idx) {
      const auto& layer = layers_[layer_idx];
      layer.ForwardPrefillPaged(
          hidden_states,
          positions,
          token_locations,
          *paged_cache,
          static_cast<std::int32_t>(layer_idx),
          gemm_,
          input_workspace_,
          output_workspace_,
          compute_stream);
    }
    logical_block_count = sequence_id < 0 ? paged_cache->logical_block_count()
                                          : paged_cache->LogicalBlockCount(sequence_id);
    kv_cache_seq_len = sequence_id < 0 ? paged_cache->seq_len()
                                       : paged_cache->SequenceSeqLen(sequence_id);
  } else {
    throw std::runtime_error("unsupported kv cache backend for prefill");
  }

  std::vector<float> final_hidden(hidden_states.size(), 0.0f);
  LaunchRmsNorm(
      MakeCpuTensor(hidden_states.data(), {seq_len, hidden_size}),
      MakeCpuTensor(final_norm_weight_.data(), {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCpuTensor(final_hidden.data(), {seq_len, hidden_size}));

  const auto last_begin =
      final_hidden.begin() + static_cast<std::ptrdiff_t>(seq_len - 1) * hidden_size;
  std::vector<float> last_token(last_begin, last_begin + hidden_size);
  const std::vector<float> logits = RunLinearHost(
      last_token,
      1,
      lm_head_,
      gemm_,
      input_workspace_,
      output_workspace_,
      lm_head_stream);

  const auto best_it = std::max_element(logits.begin(), logits.end());
  ModelStepOutput output;
  output.argmax_token_id = static_cast<std::int32_t>(std::distance(logits.begin(), best_it));
  output.processed_tokens = seq_len;
  output.kv_cache_seq_len = kv_cache_seq_len;
  output.kv_cache_logical_block_count = logical_block_count;
  output.attention_backend = "dense";
  return output;
}

ModelStepOutput DecoderOnlyModelBase::ForwardPrefillChunkArgmax(
    const std::vector<std::int32_t>& prompt_token_ids,
    std::int32_t start,
    std::int32_t end,
    KVCacheBackend& kv_cache,
    std::int32_t sequence_id) {
  return ForwardPrefillChunkArgmax(
      prompt_token_ids, start, end, kv_cache, nullptr, sequence_id);
}

ModelStepOutput DecoderOnlyModelBase::ForwardPrefillChunkArgmax(
    const std::vector<std::int32_t>& prompt_token_ids,
    std::int32_t start,
    std::int32_t end,
    KVCacheBackend& kv_cache,
    cudaStream_t compute_stream,
    std::int32_t sequence_id) {
  if (prompt_token_ids.empty()) {
    throw std::runtime_error("prompt token ids must not be empty");
  }
  if (start < 0 || end <= start || end > static_cast<std::int32_t>(prompt_token_ids.size())) {
    throw std::runtime_error("invalid prefill chunk range");
  }

  const std::vector<std::int32_t> chunk_token_ids(
      prompt_token_ids.begin() + static_cast<std::ptrdiff_t>(start),
      prompt_token_ids.begin() + static_cast<std::ptrdiff_t>(end));
  return ForwardPrefillChunkTokensArgmax(
      chunk_token_ids, start, kv_cache, compute_stream, sequence_id);
}

ModelStepOutput DecoderOnlyModelBase::ForwardPrefillChunkTokensArgmax(
    const std::vector<std::int32_t>& chunk_token_ids,
    std::int32_t chunk_start,
    KVCacheBackend& kv_cache,
    cudaStream_t compute_stream,
    std::int32_t sequence_id) {
  if (chunk_token_ids.empty()) {
    throw std::runtime_error("prefill chunk token ids must not be empty");
  }
  if (chunk_start < 0) {
    throw std::runtime_error("prefill chunk start must be non-negative");
  }

  const std::int32_t chunk_len = static_cast<std::int32_t>(chunk_token_ids.size());
  const std::int32_t chunk_end = chunk_start + chunk_len;

  if (auto* paged_cache = dynamic_cast<PagedKVCache*>(&kv_cache);
      paged_cache != nullptr && sequence_id >= 0) {
    if (paged_cache->num_layers() != cfg_.num_hidden_layers ||
        paged_cache->max_seq_len() < chunk_end ||
        paged_cache->SequenceSeqLen(sequence_id) != chunk_start) {
      throw std::runtime_error("kv cache is not ready for paged chunk prefill");
    }

    const std::int32_t hidden_size = cfg_.hidden_size;
    std::vector<float> hidden_states(static_cast<std::size_t>(chunk_len) * hidden_size, 0.0f);
    LaunchEmbeddingGather(
        MakeCpuTensor(embedding_table_host_.data(), {cfg_.vocab_size, hidden_size}),
        chunk_token_ids.data(),
        chunk_len,
        MakeCpuTensor(hidden_states.data(), {chunk_len, hidden_size}));

    std::vector<std::int32_t> positions(chunk_len, 0);
    std::vector<TokenBlockLocation> token_locations;
    token_locations.reserve(static_cast<std::size_t>(chunk_len));
    for (std::int32_t token_idx = 0; token_idx < chunk_len; ++token_idx) {
      positions[static_cast<std::size_t>(token_idx)] = chunk_start + token_idx;
      token_locations.push_back(paged_cache->AppendTokenSlot(sequence_id));
    }

    const OwnedDecodeAttentionMetadata attention_metadata =
        BuildOwnedDecodeAttentionMetadata(*paged_cache, sequence_id, chunk_end - 1, chunk_end);
    for (std::size_t layer_idx = 0; layer_idx < layers_.size(); ++layer_idx) {
      const auto& layer = layers_[layer_idx];
      layer.ForwardPrefillPagedChunk(
          hidden_states,
          positions,
          token_locations,
          attention_metadata.view(),
          chunk_start,
          *paged_cache,
          static_cast<std::int32_t>(layer_idx),
          gemm_,
          input_workspace_,
          output_workspace_,
          compute_stream);
    }

    std::vector<float> final_hidden(hidden_states.size(), 0.0f);
    LaunchRmsNorm(
        MakeCpuTensor(hidden_states.data(), {chunk_len, hidden_size}),
        MakeCpuTensor(final_norm_weight_.data(), {hidden_size}),
        cfg_.rms_norm_eps,
        MakeCpuTensor(final_hidden.data(), {chunk_len, hidden_size}));

    const auto last_begin =
        final_hidden.begin() + static_cast<std::ptrdiff_t>(chunk_len - 1) * hidden_size;
    std::vector<float> last_token(last_begin, last_begin + hidden_size);
    const std::vector<float> logits = RunLinearHost(
        last_token,
        1,
        lm_head_,
        gemm_,
        input_workspace_,
        output_workspace_,
        compute_stream);

    const auto best_it = std::max_element(logits.begin(), logits.end());
    ModelStepOutput output;
    output.argmax_token_id = static_cast<std::int32_t>(std::distance(logits.begin(), best_it));
    output.processed_tokens = chunk_end;
    output.kv_cache_seq_len = paged_cache->SequenceSeqLen(sequence_id);
    output.kv_cache_logical_block_count = paged_cache->LogicalBlockCount(sequence_id);
    output.attention_backend = "paged_prefill";
    output.actual_decode_block_table = attention_metadata.block_table_storage;
    output.actual_decode_query_position = attention_metadata.query_position;
    output.actual_decode_kv_seq_len = attention_metadata.kv_seq_len;
    output.has_actual_decode_metadata = true;
    return output;
  }

  ModelStepOutput output;
  for (std::int32_t token_idx = 0; token_idx < chunk_len; ++token_idx) {
    output = ForwardDecodeArgmax(
        chunk_token_ids[static_cast<std::size_t>(token_idx)],
        chunk_start + token_idx,
        kv_cache,
        compute_stream,
        sequence_id);
  }
  return output;
}

std::vector<ModelStepOutput> DecoderOnlyModelBase::ForwardPrefillGraphBatchArgmax(
    const PrefillGraphBatchHostInput& host_input,
    PagedKVCache& kv_cache,
    cudaStream_t compute_stream) {
  if (host_input.entry_indptr.size() < 2) {
    throw std::runtime_error("prefill graph batch must contain at least one entry");
  }

  const std::size_t entry_count = host_input.entry_indptr.size() - 1;
  if (host_input.sequence_ids.size() != entry_count ||
      host_input.chunk_starts.size() != entry_count ||
      host_input.chunk_ends.size() != entry_count) {
    throw std::runtime_error(
        "prefill graph batch entry metadata must stay entry-aligned");
  }

  std::vector<ModelStepOutput> outputs;
  outputs.reserve(entry_count);
  for (std::size_t entry_idx = 0; entry_idx < entry_count; ++entry_idx) {
    const std::int32_t token_begin = host_input.entry_indptr[entry_idx];
    const std::int32_t token_end = host_input.entry_indptr[entry_idx + 1];
    if (token_begin < 0 || token_end < token_begin ||
        static_cast<std::size_t>(token_end) > host_input.token_ids.size()) {
      throw std::runtime_error("prefill graph batch token span is out of bounds");
    }

    const std::vector<std::int32_t> chunk_token_ids(
        host_input.token_ids.begin() + token_begin,
        host_input.token_ids.begin() + token_end);
    outputs.push_back(ForwardPrefillChunkTokensArgmax(
        chunk_token_ids,
        host_input.chunk_starts[entry_idx],
        kv_cache,
        compute_stream,
        host_input.sequence_ids[entry_idx]));
  }

  return outputs;
}

std::vector<ModelStepOutput> DecoderOnlyModelBase::ForwardPackedPrefillGroupArgmax(
    const std::vector<PackedPrefillSegmentForwardInput>& segments,
    const std::vector<std::int32_t>& packed_token_ids,
    const std::vector<std::int32_t>& packed_token_positions,
    KVCacheBackend& kv_cache,
    cudaStream_t compute_stream) {
  ValidatePackedPrefillForwardInputs(segments, packed_token_ids, packed_token_positions);

  auto* paged_cache = dynamic_cast<PagedKVCache*>(&kv_cache);
  if (paged_cache == nullptr) {
    throw std::runtime_error("packed prefill group requires a paged kv cache backend");
  }

  const std::int32_t packed_token_count = static_cast<std::int32_t>(packed_token_ids.size());
  const std::int32_t hidden_size = cfg_.hidden_size;
  std::vector<float> hidden_states(
      static_cast<std::size_t>(packed_token_count) * hidden_size,
      0.0f);
  LaunchEmbeddingGather(
      MakeCpuTensor(embedding_table_host_.data(), {cfg_.vocab_size, hidden_size}),
      packed_token_ids.data(),
      packed_token_count,
      MakeCpuTensor(hidden_states.data(), {packed_token_count, hidden_size}));

  std::vector<std::int32_t> positions = packed_token_positions;
  std::vector<TokenBlockLocation> token_locations;
  token_locations.reserve(packed_token_ids.size());

  OwnedPackedPrefillAttentionMetadata attention_metadata;
  attention_metadata.query_segment_ids.reserve(packed_token_ids.size());
  attention_metadata.query_positions.reserve(packed_token_positions.size());
  attention_metadata.segment_block_table_indptr.reserve(segments.size() + 1);
  attention_metadata.segment_block_table_indptr.push_back(0);

  std::vector<std::int32_t> segment_last_token_indices;
  segment_last_token_indices.reserve(segments.size());

  std::size_t packed_token_idx = 0;
  for (std::size_t segment_idx = 0; segment_idx < segments.size(); ++segment_idx) {
    const PackedPrefillSegmentForwardInput& segment = segments[segment_idx];
    if (paged_cache->num_layers() != cfg_.num_hidden_layers ||
        paged_cache->max_seq_len() < segment.chunk_end ||
        paged_cache->SequenceSeqLen(segment.sequence_id) != segment.chunk_start) {
      throw std::runtime_error("kv cache is not ready for packed paged prefill");
    }

    const std::int32_t segment_token_count = segment.chunk_end - segment.chunk_start;
    for (std::int32_t token_offset = 0; token_offset < segment_token_count; ++token_offset) {
      if (packed_token_idx >= packed_token_positions.size()) {
        throw std::runtime_error(
            "packed prefill group token layout terminated before covering all segment tokens");
      }
      const std::int32_t expected_position = segment.chunk_start + token_offset;
      if (packed_token_positions[packed_token_idx] != expected_position) {
        throw std::runtime_error(
            "packed prefill group token positions must follow segment chunk order");
      }

      token_locations.push_back(paged_cache->AppendTokenSlot(segment.sequence_id));
      attention_metadata.query_segment_ids.push_back(static_cast<std::int32_t>(segment_idx));
      attention_metadata.query_positions.push_back(packed_token_positions[packed_token_idx]);
      ++packed_token_idx;
    }

    const std::vector<std::int32_t> block_table =
        paged_cache->SequencePhysicalBlocks(segment.sequence_id);
    attention_metadata.segment_block_tables.insert(
        attention_metadata.segment_block_tables.end(),
        block_table.begin(),
        block_table.end());
    attention_metadata.segment_block_table_indptr.push_back(
        static_cast<std::int32_t>(attention_metadata.segment_block_tables.size()));
    segment_last_token_indices.push_back(static_cast<std::int32_t>(packed_token_idx - 1));
  }

  if (packed_token_idx != packed_token_ids.size()) {
    throw std::runtime_error(
        "packed prefill group token layout contains trailing tokens outside segment spans");
  }

  for (std::size_t layer_idx = 0; layer_idx < layers_.size(); ++layer_idx) {
    const auto& layer = layers_[layer_idx];
    layer.ForwardPrefillPagedPackedGroup(
        hidden_states,
        positions,
        token_locations,
        attention_metadata.view(),
        *paged_cache,
        static_cast<std::int32_t>(layer_idx),
        gemm_,
        input_workspace_,
        output_workspace_,
        compute_stream);
  }

  std::vector<float> final_hidden(hidden_states.size(), 0.0f);
  LaunchRmsNorm(
      MakeCpuTensor(hidden_states.data(), {packed_token_count, hidden_size}),
      MakeCpuTensor(final_norm_weight_.data(), {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCpuTensor(final_hidden.data(), {packed_token_count, hidden_size}));

  std::vector<float> last_token_hidden(
      static_cast<std::size_t>(segments.size()) * hidden_size,
      0.0f);
  for (std::size_t segment_idx = 0; segment_idx < segment_last_token_indices.size();
       ++segment_idx) {
    const std::int32_t last_token_idx = segment_last_token_indices[segment_idx];
    const auto hidden_begin =
        final_hidden.begin() + static_cast<std::ptrdiff_t>(last_token_idx) * hidden_size;
    const auto output_begin =
        last_token_hidden.begin() + static_cast<std::ptrdiff_t>(segment_idx) * hidden_size;
    std::copy(hidden_begin, hidden_begin + hidden_size, output_begin);
  }

  const std::vector<float> logits = RunLinearHost(
      last_token_hidden,
      static_cast<std::int32_t>(segments.size()),
      lm_head_,
      gemm_,
      input_workspace_,
      output_workspace_,
      compute_stream);

  std::vector<ModelStepOutput> outputs;
  outputs.reserve(segments.size());
  for (std::size_t segment_idx = 0; segment_idx < segments.size(); ++segment_idx) {
    const std::size_t row_offset = segment_idx * static_cast<std::size_t>(cfg_.vocab_size);
    const auto row_begin = logits.begin() + static_cast<std::ptrdiff_t>(row_offset);
    const auto row_end = row_begin + cfg_.vocab_size;
    const auto best_it = std::max_element(row_begin, row_end);

    const PackedPrefillSegmentForwardInput& segment = segments[segment_idx];
    ModelStepOutput output;
    output.argmax_token_id = static_cast<std::int32_t>(std::distance(row_begin, best_it));
    output.processed_tokens = segment.chunk_end;
    output.kv_cache_seq_len = paged_cache->SequenceSeqLen(segment.sequence_id);
    output.kv_cache_logical_block_count = paged_cache->LogicalBlockCount(segment.sequence_id);
    output.attention_backend = "paged_prefill";
    output.actual_decode_block_table = paged_cache->SequencePhysicalBlocks(segment.sequence_id);
    output.actual_decode_query_position = segment.chunk_end - 1;
    output.actual_decode_kv_seq_len = segment.chunk_end;
    output.has_actual_decode_metadata = true;
    outputs.push_back(std::move(output));
  }

  return outputs;
}

std::vector<ModelStepOutput> DecoderOnlyModelBase::ForwardPackedPrefillGroupArgmaxDevice(
    const std::vector<PackedPrefillSegmentForwardInput>& segments,
    const std::vector<std::int32_t>& packed_token_ids,
    const std::vector<std::int32_t>& packed_token_positions,
    PagedKVCache& paged_cache,
    cudaStream_t compute_stream,
    PackedPrefillCudaKernelMode cuda_kernel_mode,
    PackedPrefillDeviceTransferStats* device_transfer) {
  ValidatePackedPrefillForwardInputs(segments, packed_token_ids, packed_token_positions);
  const std::int32_t head_dim = cfg_.hidden_size / cfg_.num_attention_heads;
  if (cuda_kernel_mode == PackedPrefillCudaKernelMode::kSpecialized &&
      !PackedPrefillSpecializedKernelSupported(head_dim, DeviceType::kCUDA)) {
    throw std::runtime_error("packed prefill specialized kernel unsupported_head_dim");
  }

  const std::int32_t packed_token_count = static_cast<std::int32_t>(packed_token_ids.size());
  const std::int32_t segment_count = static_cast<std::int32_t>(segments.size());
  const std::int32_t hidden_size = cfg_.hidden_size;
  const std::int32_t vocab_size = cfg_.vocab_size;
  const std::size_t hidden_bytes =
      static_cast<std::size_t>(packed_token_count) * hidden_size * sizeof(float);
  const cudaStream_t device_stream = compute_stream;

  paged_cache.EnableDeviceMirror();

  DeviceBuffer hidden_states_device;
  hidden_states_device.AllocateBytes(hidden_bytes);
  LaunchEmbeddingGather(
      MakeCudaTensor(
          static_cast<const float*>(embedding_table_device_.data()),
          {cfg_.vocab_size, hidden_size}),
      packed_token_ids.data(),
      packed_token_count,
      MakeCudaTensor(
          static_cast<float*>(hidden_states_device.data()),
          {packed_token_count, hidden_size}),
      device_stream);

  std::vector<std::int32_t> positions = packed_token_positions;
  std::vector<TokenBlockLocation> token_locations;
  token_locations.reserve(packed_token_ids.size());

  OwnedPackedPrefillAttentionMetadata attention_metadata;
  attention_metadata.query_segment_ids.reserve(packed_token_ids.size());
  attention_metadata.query_positions.reserve(packed_token_positions.size());
  attention_metadata.segment_block_table_indptr.reserve(segments.size() + 1);
  attention_metadata.segment_block_table_indptr.push_back(0);

  std::vector<std::int32_t> segment_last_token_indices;
  segment_last_token_indices.reserve(segments.size());

  std::size_t packed_token_idx = 0;
  for (std::size_t segment_idx = 0; segment_idx < segments.size(); ++segment_idx) {
    const PackedPrefillSegmentForwardInput& segment = segments[segment_idx];
    if (paged_cache.num_layers() != cfg_.num_hidden_layers ||
        paged_cache.max_seq_len() < segment.chunk_end ||
        paged_cache.SequenceSeqLen(segment.sequence_id) != segment.chunk_start) {
      throw std::runtime_error("kv cache is not ready for packed paged prefill");
    }

    const std::int32_t segment_token_count = segment.chunk_end - segment.chunk_start;
    for (std::int32_t token_offset = 0; token_offset < segment_token_count; ++token_offset) {
      if (packed_token_idx >= packed_token_positions.size()) {
        throw std::runtime_error(
            "packed prefill group token layout terminated before covering all segment tokens");
      }
      const std::int32_t expected_position = segment.chunk_start + token_offset;
      if (packed_token_positions[packed_token_idx] != expected_position) {
        throw std::runtime_error(
            "packed prefill group token positions must follow segment chunk order");
      }

      token_locations.push_back(paged_cache.AppendTokenSlot(segment.sequence_id));
      attention_metadata.query_segment_ids.push_back(static_cast<std::int32_t>(segment_idx));
      attention_metadata.query_positions.push_back(packed_token_positions[packed_token_idx]);
      ++packed_token_idx;
    }

    const std::vector<std::int32_t> block_table =
        paged_cache.SequencePhysicalBlocks(segment.sequence_id);
    attention_metadata.segment_block_tables.insert(
        attention_metadata.segment_block_tables.end(),
        block_table.begin(),
        block_table.end());
    attention_metadata.segment_block_table_indptr.push_back(
        static_cast<std::int32_t>(attention_metadata.segment_block_tables.size()));
    segment_last_token_indices.push_back(static_cast<std::int32_t>(packed_token_idx - 1));
  }

  if (packed_token_idx != packed_token_ids.size()) {
    throw std::runtime_error(
        "packed prefill group token layout contains trailing tokens outside segment spans");
  }

  PackedPrefillCudaKernelVariant aggregated_variant =
      PackedPrefillCudaKernelVariant::kNotApplicable;
  std::string aggregated_reason;
  for (std::size_t layer_idx = 0; layer_idx < layers_.size(); ++layer_idx) {
    const auto& layer = layers_[layer_idx];
    PackedPrefillAttentionLaunchStats layer_launch_stats;
    layer.ForwardPrefillPagedPackedGroupDevice(
        static_cast<float*>(hidden_states_device.data()),
        positions,
        token_locations,
        attention_metadata.view(),
        cuda_kernel_mode,
        &layer_launch_stats,
        paged_cache,
        static_cast<std::int32_t>(layer_idx),
        gemm_,
        input_workspace_,
        output_workspace_,
        device_stream);
    if (layer_launch_stats.cuda_kernel_variant ==
        PackedPrefillCudaKernelVariant::kBaselineFallback) {
      aggregated_variant = PackedPrefillCudaKernelVariant::kBaselineFallback;
      if (aggregated_reason.empty() && layer_launch_stats.fallback_reason != nullptr) {
        aggregated_reason = layer_launch_stats.fallback_reason;
      }
    } else if (
        layer_launch_stats.cuda_kernel_variant ==
            PackedPrefillCudaKernelVariant::kSpecialized &&
        aggregated_variant != PackedPrefillCudaKernelVariant::kBaselineFallback) {
      aggregated_variant = PackedPrefillCudaKernelVariant::kSpecialized;
    } else if (aggregated_variant == PackedPrefillCudaKernelVariant::kNotApplicable) {
      aggregated_variant = layer_launch_stats.cuda_kernel_variant;
    }
  }
  if (device_transfer != nullptr) {
    device_transfer->packed_attention_cuda_kernel_variant = aggregated_variant;
    device_transfer->packed_attention_cuda_kernel_fallback_reason = aggregated_reason;
  }

  DeviceBuffer final_hidden_device;
  final_hidden_device.AllocateBytes(hidden_bytes);
  LaunchRmsNorm(
      MakeCudaTensor(
          static_cast<float*>(hidden_states_device.data()),
          {packed_token_count, hidden_size}),
      MakeCudaTensor(
          static_cast<const float*>(final_norm_weight_device_.data()),
          {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCudaTensor(
          static_cast<float*>(final_hidden_device.data()),
          {packed_token_count, hidden_size}),
      device_stream);

  DeviceBuffer segment_last_token_indices_device;
  segment_last_token_indices_device.AllocateBytes(
      static_cast<std::size_t>(segment_count) * sizeof(std::int32_t));
  if (device_stream == nullptr) {
    segment_last_token_indices_device.CopyFromHost(
        segment_last_token_indices.data(),
        static_cast<std::size_t>(segment_count) * sizeof(std::int32_t));
  } else {
    segment_last_token_indices_device.CopyFromHostAsync(
        segment_last_token_indices.data(),
        static_cast<std::size_t>(segment_count) * sizeof(std::int32_t),
        device_stream);
  }

  DeviceBuffer last_token_hidden_device;
  const std::size_t last_token_hidden_bytes =
      static_cast<std::size_t>(segment_count) * hidden_size * sizeof(float);
  last_token_hidden_device.AllocateBytes(last_token_hidden_bytes);
  LaunchEmbeddingGatherDeviceIds(
      MakeCudaTensor(
          static_cast<const float*>(final_hidden_device.data()),
          {packed_token_count, hidden_size}),
      static_cast<const std::int32_t*>(segment_last_token_indices_device.data()),
      segment_count,
      MakeCudaTensor(
          static_cast<float*>(last_token_hidden_device.data()),
          {segment_count, hidden_size}),
      device_stream);

  DeviceBuffer logits_device;
  RunLinearDevice(
      static_cast<const float*>(last_token_hidden_device.data()),
      segment_count,
      lm_head_,
      gemm_,
      logits_device,
      device_stream);

  DeviceBuffer argmax_token_ids_device;
  argmax_token_ids_device.AllocateBytes(
      static_cast<std::size_t>(segment_count) * sizeof(std::int32_t));
  for (std::int32_t segment_idx = 0; segment_idx < segment_count; ++segment_idx) {
    LaunchGreedyArgmax(
        static_cast<const float*>(logits_device.data()) +
            static_cast<std::size_t>(segment_idx) * vocab_size,
        vocab_size,
        device_stream,
        static_cast<std::int32_t*>(argmax_token_ids_device.data()) + segment_idx);
  }

  std::vector<std::int32_t> argmax_token_ids(static_cast<std::size_t>(segment_count), 0);
  if (device_stream == nullptr) {
    argmax_token_ids_device.CopyToHost(
        argmax_token_ids.data(),
        static_cast<std::size_t>(segment_count) * sizeof(std::int32_t));
  } else {
    argmax_token_ids_device.CopyToHostAsync(
        argmax_token_ids.data(),
        static_cast<std::size_t>(segment_count) * sizeof(std::int32_t),
        device_stream);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(device_stream));
  }

  std::vector<ModelStepOutput> outputs;
  outputs.reserve(segments.size());
  for (std::size_t segment_idx = 0; segment_idx < segments.size(); ++segment_idx) {
    const PackedPrefillSegmentForwardInput& segment = segments[segment_idx];
    ModelStepOutput output;
    output.argmax_token_id = argmax_token_ids[segment_idx];
    output.processed_tokens = segment.chunk_end;
    output.kv_cache_seq_len = paged_cache.SequenceSeqLen(segment.sequence_id);
    output.kv_cache_logical_block_count = paged_cache.LogicalBlockCount(segment.sequence_id);
    output.attention_backend = "paged_prefill";
    output.actual_decode_block_table = paged_cache.SequencePhysicalBlocks(segment.sequence_id);
    output.actual_decode_query_position = segment.chunk_end - 1;
    output.actual_decode_kv_seq_len = segment.chunk_end;
    output.has_actual_decode_metadata = true;
    outputs.push_back(std::move(output));
  }

  return outputs;
}

ModelStepOutput DecoderOnlyModelBase::ForwardDecodeArgmax(
    std::int32_t token_id,
    std::int32_t position,
    const DecodeAttentionMetadata& attention_metadata,
    KVCacheBackend& kv_cache,
    std::int32_t sequence_id) {
  return ForwardDecodeArgmax(
      token_id, position, attention_metadata, kv_cache, nullptr, sequence_id);
}

ModelStepOutput DecoderOnlyModelBase::ForwardDecodeArgmax(
    std::int32_t token_id,
    std::int32_t position,
    const DecodeAttentionMetadata& attention_metadata,
    KVCacheBackend& kv_cache,
    cudaStream_t compute_stream,
    std::int32_t sequence_id) {
  if (position < 0) {
    throw std::runtime_error("decode position must be non-negative");
  }

  const std::int32_t hidden_size = cfg_.hidden_size;
  std::vector<float> hidden_state(hidden_size, 0.0f);
  LaunchEmbeddingGather(
      MakeCpuTensor(embedding_table_host_.data(), {cfg_.vocab_size, hidden_size}),
      &token_id,
      1,
      MakeCpuTensor(hidden_state.data(), {1, hidden_size}));

  std::int32_t logical_block_count = 0;
  std::int32_t kv_cache_seq_len = 0;
  ModelStepOutput output;
  if (auto* continuous_cache = dynamic_cast<ContinuousKVCache*>(&kv_cache)) {
    if (continuous_cache->num_layers() != cfg_.num_hidden_layers ||
        continuous_cache->max_seq_len() < position + 1 ||
        continuous_cache->seq_len() != position) {
      throw std::runtime_error("kv cache is not ready for decode");
    }

    for (std::size_t layer_idx = 0; layer_idx < layers_.size(); ++layer_idx) {
      const auto& layer = layers_[layer_idx];
      layer.ForwardDecode(
          hidden_state,
          position,
          continuous_cache->Layer(static_cast<std::int32_t>(layer_idx)),
          gemm_,
          input_workspace_,
          output_workspace_);
    }
    continuous_cache->SetSeqLen(position + 1);
    kv_cache_seq_len = continuous_cache->seq_len();
  } else if (auto* paged_cache = dynamic_cast<PagedKVCache*>(&kv_cache)) {
    const std::int32_t paged_seq_len =
        sequence_id < 0 ? paged_cache->seq_len() : paged_cache->SequenceSeqLen(sequence_id);
    if (paged_cache->num_layers() != cfg_.num_hidden_layers ||
        paged_cache->max_seq_len() < position + 1 || paged_seq_len != position) {
      throw std::runtime_error("kv cache is not ready for decode");
    }
    if (attention_metadata.block_table == nullptr || attention_metadata.num_blocks <= 0 ||
        attention_metadata.query_position < 0 || attention_metadata.kv_seq_len <= 0) {
      throw std::runtime_error("paged decode requires valid attention metadata");
    }

    const TokenBlockLocation token_location =
        sequence_id < 0 ? paged_cache->AppendTokenSlot()
                        : paged_cache->AppendTokenSlot(sequence_id);
    for (std::size_t layer_idx = 0; layer_idx < layers_.size(); ++layer_idx) {
      const auto& layer = layers_[layer_idx];
      layer.ForwardDecodePaged(
          hidden_state,
          position,
          token_location,
          attention_metadata,
          *paged_cache,
          static_cast<std::int32_t>(layer_idx),
          gemm_,
          input_workspace_,
          output_workspace_,
          compute_stream);
    }
    logical_block_count = sequence_id < 0 ? paged_cache->logical_block_count()
                                          : paged_cache->LogicalBlockCount(sequence_id);
    kv_cache_seq_len = sequence_id < 0 ? paged_cache->seq_len()
                                       : paged_cache->SequenceSeqLen(sequence_id);

    const OwnedDecodeAttentionMetadata actual_metadata =
        BuildOwnedDecodeAttentionMetadata(*paged_cache, sequence_id, position, position + 1);
    output.actual_decode_block_table = actual_metadata.block_table_storage;
    output.actual_decode_query_position = actual_metadata.query_position;
    output.actual_decode_kv_seq_len = actual_metadata.kv_seq_len;
    output.has_actual_decode_metadata = true;
  } else {
    throw std::runtime_error("unsupported kv cache backend for decode");
  }

  std::vector<float> final_hidden(hidden_size, 0.0f);
  LaunchRmsNorm(
      MakeCpuTensor(hidden_state.data(), {1, hidden_size}),
      MakeCpuTensor(final_norm_weight_.data(), {hidden_size}),
      cfg_.rms_norm_eps,
      MakeCpuTensor(final_hidden.data(), {1, hidden_size}));

  const std::vector<float> logits = RunLinearHost(
      final_hidden,
      1,
      lm_head_,
      gemm_,
      input_workspace_,
      output_workspace_,
      compute_stream);

  const auto best_it = std::max_element(logits.begin(), logits.end());
  output.argmax_token_id = static_cast<std::int32_t>(std::distance(logits.begin(), best_it));
  output.processed_tokens = position + 1;
  output.kv_cache_seq_len = kv_cache_seq_len;
  output.kv_cache_logical_block_count = logical_block_count;
  output.attention_backend =
      dynamic_cast<PagedKVCache*>(&kv_cache) != nullptr ? "paged" : "dense";
  return output;
}

ModelStepOutput DecoderOnlyModelBase::ForwardDecodeArgmax(
    std::int32_t token_id,
    std::int32_t position,
    KVCacheBackend& kv_cache,
    std::int32_t sequence_id) {
  return ForwardDecodeArgmax(token_id, position, kv_cache, nullptr, sequence_id);
}

void DecoderOnlyModelBase::ForwardDecodeGraphEntry(
    const DecodeGraphBatchLayout& layout,
    const DecodeGraphBatchDeviceView& batch_view,
    std::int32_t entry_idx,
    PagedKVCache& kv_cache,
    cudaStream_t compute_stream,
    const DecodeGraphEntryResultView& result_view) {
  const std::int32_t hidden_size = cfg_.hidden_size;
  const std::int32_t vocab_size = cfg_.vocab_size;
  if (entry_idx < 0 || entry_idx + 1 >= layout.batch_size + 1 ||
      static_cast<std::size_t>(entry_idx + 1) >= layout.block_table_indptr.size()) {
    throw std::runtime_error("ForwardDecodeGraphEntry received an invalid entry index");
  }
  if (batch_view.token_ids == nullptr || batch_view.positions == nullptr ||
      batch_view.kv_seq_lens == nullptr || batch_view.block_tables == nullptr ||
      result_view.argmax_token_ids == nullptr) {
    throw std::runtime_error("ForwardDecodeGraphEntry received incomplete batch views");
  }
  if (result_view.kv_cache_logical_block_counts != nullptr &&
      batch_view.logical_block_counts == nullptr) {
    throw std::runtime_error(
        "ForwardDecodeGraphEntry requires logical block counts when result writeback is enabled");
  }

  kv_cache.EnableDeviceMirror();

  const std::size_t hidden_bytes = static_cast<std::size_t>(hidden_size) * sizeof(float);
  graph_hidden_state_device_.ReserveBytes(hidden_bytes);
  graph_final_hidden_device_.ReserveBytes(hidden_bytes);
  auto rethrow_with_context = [](const char* step, const std::exception& ex) {
    throw std::runtime_error(std::string("ForwardDecodeGraphEntry ") + step + ": " + ex.what());
  };

  try {
    LaunchEmbeddingGatherDeviceIds(
        MakeCudaTensor(
            static_cast<const float*>(embedding_table_device_.data()),
            {cfg_.vocab_size, hidden_size}),
        batch_view.token_ids + entry_idx,
        1,
        MakeCudaTensor(
            static_cast<float*>(graph_hidden_state_device_.data()),
            {1, hidden_size}),
        compute_stream);
  } catch (const std::exception& ex) {
    rethrow_with_context("embedding", ex);
  }

  const std::int32_t block_begin = layout.block_table_indptr[entry_idx];
  const std::int32_t block_end = layout.block_table_indptr[entry_idx + 1];
  const std::int32_t num_blocks = block_end - block_begin;
  try {
    for (std::size_t layer_idx = 0; layer_idx < layers_.size(); ++layer_idx) {
      layers_[layer_idx].ForwardDecodePagedDevice(
          static_cast<float*>(graph_hidden_state_device_.data()),
          batch_view.positions + entry_idx,
          batch_view.kv_seq_lens + entry_idx,
          batch_view.block_tables + block_begin,
          num_blocks,
          kv_cache,
          static_cast<std::int32_t>(layer_idx),
          gemm_,
          compute_stream);
    }
  } catch (const std::exception& ex) {
    rethrow_with_context("layers", ex);
  }

  try {
    LaunchRmsNorm(
        MakeCudaTensor(
            static_cast<float*>(graph_hidden_state_device_.data()),
            {1, hidden_size}),
        MakeCudaTensor(
            static_cast<const float*>(final_norm_weight_device_.data()),
            {hidden_size}),
        cfg_.rms_norm_eps,
        MakeCudaTensor(
            static_cast<float*>(graph_final_hidden_device_.data()),
            {1, hidden_size}),
        compute_stream);
    RunLinearDevice(
        static_cast<const float*>(graph_final_hidden_device_.data()),
        1,
        lm_head_,
        gemm_,
        graph_logits_device_,
        compute_stream);
    LaunchGreedyArgmax(
        static_cast<const float*>(graph_logits_device_.data()),
        vocab_size,
        compute_stream,
        result_view.argmax_token_ids + entry_idx);
    if (result_view.kv_cache_seq_lens != nullptr) {
      MYTRUE_CUDA_CHECK(cudaMemcpyAsync(
          result_view.kv_cache_seq_lens + entry_idx,
          batch_view.kv_seq_lens + entry_idx,
          sizeof(std::int32_t),
          cudaMemcpyDeviceToDevice,
          compute_stream));
    }
    if (result_view.kv_cache_logical_block_counts != nullptr) {
      MYTRUE_CUDA_CHECK(cudaMemcpyAsync(
          result_view.kv_cache_logical_block_counts + entry_idx,
          batch_view.logical_block_counts + entry_idx,
          sizeof(std::int32_t),
          cudaMemcpyDeviceToDevice,
          compute_stream));
    }
  } catch (const std::exception& ex) {
    rethrow_with_context("lm_head_argmax", ex);
  }
}

ModelStepOutput DecoderOnlyModelBase::ForwardDecodeArgmax(
    std::int32_t token_id,
    std::int32_t position,
    KVCacheBackend& kv_cache,
    cudaStream_t compute_stream,
    std::int32_t sequence_id) {
  if (auto* paged_cache = dynamic_cast<PagedKVCache*>(&kv_cache)) {
    const PredictedAppendResult prediction =
        sequence_id < 0 ? paged_cache->PredictAppendTokenSlot()
                        : paged_cache->PredictAppendTokenSlot(sequence_id);
    const OwnedDecodeAttentionMetadata attention_metadata =
        BuildOwnedDecodeAttentionMetadataFromBlockTable(
            prediction.predicted_block_table,
            prediction.query_position,
            prediction.kv_seq_len);
    return ForwardDecodeArgmax(
        token_id,
        position,
        attention_metadata.view(),
        kv_cache,
        compute_stream,
        sequence_id);
  }

  const DecodeAttentionMetadata attention_metadata;
  return ForwardDecodeArgmax(
      token_id, position, attention_metadata, kv_cache, compute_stream, sequence_id);
}

}  // namespace mytrue_vllm
