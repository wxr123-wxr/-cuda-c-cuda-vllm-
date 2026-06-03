#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "memory/kv_cache_backend.h"
#include "memory/paged_kv_cache.h"
#include "runtime/attention_metadata.h"
#include "runtime/model_runner.h"

namespace {

void AssertStepEquivalent(
    const mytrue_vllm::ModelStepOutput& actual,
    const mytrue_vllm::ModelStepOutput& expected,
    const char* label) {
  if (actual.argmax_token_id != expected.argmax_token_id) {
    throw std::runtime_error(std::string(label) + " argmax token id should match");
  }
  if (actual.processed_tokens != expected.processed_tokens) {
    throw std::runtime_error(std::string(label) + " processed token count should match");
  }
  if (actual.kv_cache_seq_len != expected.kv_cache_seq_len) {
    throw std::runtime_error(std::string(label) + " kv cache seq len should match");
  }
  if (actual.kv_cache_logical_block_count != expected.kv_cache_logical_block_count) {
    throw std::runtime_error(std::string(label) + " logical block count should match");
  }
  if (actual.attention_backend != expected.attention_backend) {
    throw std::runtime_error(std::string(label) + " attention backend should match");
  }
  if (actual.has_actual_decode_metadata != expected.has_actual_decode_metadata) {
    throw std::runtime_error(std::string(label) + " actual decode metadata flag should match");
  }
  if (actual.actual_decode_query_position != expected.actual_decode_query_position) {
    throw std::runtime_error(std::string(label) + " actual decode query position should match");
  }
  if (actual.actual_decode_kv_seq_len != expected.actual_decode_kv_seq_len) {
    throw std::runtime_error(std::string(label) + " actual decode kv seq len should match");
  }
}

void AssertChunkPrefillEquivalent(
    const mytrue_vllm::ModelStepOutput& actual,
    const mytrue_vllm::ModelStepOutput& baseline,
    const char* label) {
  if (actual.argmax_token_id != baseline.argmax_token_id) {
    throw std::runtime_error(std::string(label) + " argmax token id should match baseline");
  }
  if (actual.processed_tokens != baseline.processed_tokens) {
    throw std::runtime_error(std::string(label) + " processed token count should match baseline");
  }
  if (actual.kv_cache_seq_len != baseline.kv_cache_seq_len) {
    throw std::runtime_error(std::string(label) + " kv cache seq len should match baseline");
  }
  if (actual.kv_cache_logical_block_count != baseline.kv_cache_logical_block_count) {
    throw std::runtime_error(std::string(label) + " logical block count should match baseline");
  }
  if (actual.attention_backend != "paged_prefill") {
    throw std::runtime_error(std::string(label) + " should report paged_prefill backend");
  }
  if (actual.has_actual_decode_metadata != baseline.has_actual_decode_metadata) {
    throw std::runtime_error(
        std::string(label) + " actual decode metadata flag should match baseline");
  }
  if (actual.actual_decode_query_position != baseline.actual_decode_query_position) {
    throw std::runtime_error(
        std::string(label) + " actual decode query position should match baseline");
  }
  if (actual.actual_decode_kv_seq_len != baseline.actual_decode_kv_seq_len) {
    throw std::runtime_error(
        std::string(label) + " actual decode kv seq len should match baseline");
  }
}

void AssertPackedPrefillEquivalent(
    const mytrue_vllm::ModelStepOutput& actual,
    const mytrue_vllm::ModelStepOutput& baseline,
    const char* label) {
  if (actual.argmax_token_id != baseline.argmax_token_id) {
    throw std::runtime_error(std::string(label) + " argmax token id should match baseline");
  }
  if (actual.processed_tokens != baseline.processed_tokens) {
    throw std::runtime_error(std::string(label) + " processed token count should match baseline");
  }
  if (actual.kv_cache_seq_len != baseline.kv_cache_seq_len) {
    throw std::runtime_error(std::string(label) + " kv cache seq len should match baseline");
  }
  if (actual.kv_cache_logical_block_count != baseline.kv_cache_logical_block_count) {
    throw std::runtime_error(std::string(label) + " logical block count should match baseline");
  }
  if (actual.attention_backend != "paged_prefill") {
    throw std::runtime_error(std::string(label) + " should report paged_prefill backend");
  }
  if (actual.has_actual_decode_metadata != baseline.has_actual_decode_metadata) {
    throw std::runtime_error(
        std::string(label) + " actual decode metadata flag should match baseline");
  }
  if (actual.actual_decode_query_position != baseline.actual_decode_query_position) {
    throw std::runtime_error(
        std::string(label) + " actual decode query position should match baseline");
  }
  if (actual.actual_decode_kv_seq_len != baseline.actual_decode_kv_seq_len) {
    throw std::runtime_error(
        std::string(label) + " actual decode kv seq len should match baseline");
  }
}

void AssertPredictionEquivalent(
    const mytrue_vllm::PredictedAppendResult& actual,
    const mytrue_vllm::PredictedAppendResult& expected,
    const char* label) {
  if (actual.query_position != expected.query_position) {
    throw std::runtime_error(std::string(label) + " query position should match");
  }
  if (actual.kv_seq_len != expected.kv_seq_len) {
    throw std::runtime_error(std::string(label) + " kv seq len should match");
  }
  if (actual.reservation_added_block != expected.reservation_added_block) {
    throw std::runtime_error(std::string(label) + " reservation growth flag should match");
  }
  if (actual.current_block_table != expected.current_block_table) {
    throw std::runtime_error(std::string(label) + " current block table should match");
  }
  if (actual.predicted_block_table != expected.predicted_block_table) {
    throw std::runtime_error(std::string(label) + " predicted block table should match");
  }
}

mytrue_vllm::ModelStepOutput RunDecodeLoopBaseline(
    mytrue_vllm::ModelRunner& runner,
    const std::vector<std::int32_t>& prompt_token_ids,
    std::int32_t start,
    std::int32_t end,
    std::int32_t sequence_id) {
  mytrue_vllm::ModelStepOutput output;
  for (std::int32_t token_idx = start; token_idx < end; ++token_idx) {
    const mytrue_vllm::PredictedAppendResult prediction =
        runner.PredictAppendTokenSlot(sequence_id);
    const mytrue_vllm::OwnedDecodeAttentionMetadata attention_metadata =
        mytrue_vllm::BuildOwnedDecodeAttentionMetadataFromBlockTable(
            prediction.predicted_block_table,
            prediction.query_position,
            prediction.kv_seq_len);

    output = runner.RunDecodeStep(
        prompt_token_ids[static_cast<std::size_t>(token_idx)],
        token_idx,
        attention_metadata.view(),
        sequence_id);

    if (!output.has_actual_decode_metadata) {
      throw std::runtime_error("baseline decode loop should expose actual decode metadata");
    }
    if (output.actual_decode_query_position != prediction.query_position) {
      throw std::runtime_error("baseline decode loop should preserve query position");
    }
    if (output.actual_decode_kv_seq_len != prediction.kv_seq_len) {
      throw std::runtime_error("baseline decode loop should preserve kv seq len");
    }
    if (output.actual_decode_block_table != prediction.predicted_block_table) {
      throw std::runtime_error("baseline decode loop should preserve block table");
    }
  }
  return output;
}

void AssertPackedGroupEquivalent(
    const mytrue_vllm::PackedPrefillGroupExecutionOutput& actual,
    const std::vector<mytrue_vllm::ModelStepOutput>& expected_outputs,
    const mytrue_vllm::PackedPrefillGroupExecutionInput& expected_input,
    const char* label) {
  const std::vector<mytrue_vllm::PackedPrefillSegmentExecutionInput>& expected_segments =
      expected_input.segments;
  if (actual.segment_outputs.size() != expected_outputs.size()) {
    throw std::runtime_error(std::string(label) + " segment output count should match");
  }
  if (actual.executed_token_count <= 0) {
    throw std::runtime_error(std::string(label) + " should execute at least one packed token");
  }
  std::size_t packed_token_idx = 0;
  for (std::size_t idx = 0; idx < expected_outputs.size(); ++idx) {
    const mytrue_vllm::PackedPrefillSegmentExecutionOutput& segment_output =
        actual.segment_outputs[idx];
    if (segment_output.request_slot != expected_segments[idx].request_slot) {
      throw std::runtime_error(std::string(label) + " request slot should match");
    }
    if (segment_output.sequence_id != expected_segments[idx].sequence_id) {
      throw std::runtime_error(std::string(label) + " sequence id should match");
    }
    if (segment_output.chunk_start != expected_segments[idx].chunk_start ||
        segment_output.chunk_end != expected_segments[idx].chunk_end) {
      throw std::runtime_error(std::string(label) + " chunk span should match");
    }
    packed_token_idx += static_cast<std::size_t>(
        expected_segments[idx].chunk_end - expected_segments[idx].chunk_start);
    if (!segment_output.model_output.has_actual_decode_metadata) {
      throw std::runtime_error(std::string(label) + " segment should expose actual decode metadata");
    }
    if (segment_output.model_output.actual_decode_query_position !=
        expected_input.token_positions[packed_token_idx - 1]) {
      throw std::runtime_error(
          std::string(label) + " segment should use packed token_positions as the decode position source");
    }
    AssertPackedPrefillEquivalent(
        segment_output.model_output,
        expected_outputs[idx],
        (std::string(label) + " segment").c_str());
  }
}

void AssertPackedGroupOutputsEquivalent(
    const mytrue_vllm::PackedPrefillGroupExecutionOutput& actual,
    const mytrue_vllm::PackedPrefillGroupExecutionOutput& expected,
    const char* label) {
  if (actual.executed_token_count != expected.executed_token_count) {
    throw std::runtime_error(std::string(label) + " executed token count should match");
  }
  if (actual.segment_outputs.size() != expected.segment_outputs.size()) {
    throw std::runtime_error(std::string(label) + " segment output count should match");
  }
  for (std::size_t idx = 0; idx < actual.segment_outputs.size(); ++idx) {
    const auto& actual_segment = actual.segment_outputs[idx];
    const auto& expected_segment = expected.segment_outputs[idx];
    if (actual_segment.request_slot != expected_segment.request_slot) {
      throw std::runtime_error(std::string(label) + " request slot should match");
    }
    if (actual_segment.sequence_id != expected_segment.sequence_id) {
      throw std::runtime_error(std::string(label) + " sequence id should match");
    }
    if (actual_segment.chunk_start != expected_segment.chunk_start ||
        actual_segment.chunk_end != expected_segment.chunk_end) {
      throw std::runtime_error(std::string(label) + " chunk span should match");
    }
    AssertPackedPrefillEquivalent(
        actual_segment.model_output,
        expected_segment.model_output,
        (std::string(label) + " segment").c_str());
  }
}

}  // namespace

int main() {
  try {
    const std::int32_t prepared_max_seq_len = 128;

    mytrue_vllm::ModelRunner baseline_runner;
    baseline_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    baseline_runner.Prepare(prepared_max_seq_len, mytrue_vllm::KVCacheBackendType::kPaged);

    mytrue_vllm::ModelRunner stream_runner;
    stream_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    stream_runner.Prepare(prepared_max_seq_len, mytrue_vllm::KVCacheBackendType::kPaged);

    const std::vector<std::int32_t> prompt_token_ids{1, 2, 3, 4, 5};
    const std::int32_t chunk_start = 0;
    const std::int32_t chunk_end = 4;

    const std::int32_t baseline_sequence_id = baseline_runner.CreateSequence();
    const std::int32_t stream_sequence_id = stream_runner.CreateSequence();

    const mytrue_vllm::ModelStepOutput baseline_prefill = RunDecodeLoopBaseline(
        baseline_runner,
        prompt_token_ids,
        chunk_start,
        chunk_end,
        baseline_sequence_id);

    cudaStream_t compute_stream = nullptr;
    MYTRUE_CUDA_CHECK(cudaStreamCreate(&compute_stream));
    const mytrue_vllm::ModelStepOutput stream_prefill = stream_runner.RunPrefillChunk(
        prompt_token_ids,
        chunk_start,
        chunk_end,
        compute_stream,
        stream_sequence_id);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(compute_stream));

    AssertChunkPrefillEquivalent(stream_prefill, baseline_prefill, "prefill chunk");
    if (baseline_prefill.actual_decode_block_table !=
        baseline_runner.SequencePhysicalBlocks(baseline_sequence_id)) {
      throw std::runtime_error("baseline prefill chunk should expose actual block table");
    }
    if (stream_prefill.actual_decode_block_table !=
        stream_runner.SequencePhysicalBlocks(stream_sequence_id)) {
      throw std::runtime_error("stream prefill chunk should expose actual block table");
    }
    if (stream_prefill.actual_decode_block_table != baseline_prefill.actual_decode_block_table) {
      throw std::runtime_error("prefill chunk actual decode block table should match baseline");
    }

    const mytrue_vllm::PredictedAppendResult baseline_prediction =
        baseline_runner.PredictAppendTokenSlot(baseline_sequence_id);
    const mytrue_vllm::PredictedAppendResult stream_prediction =
        stream_runner.PredictAppendTokenSlot(stream_sequence_id);
    AssertPredictionEquivalent(stream_prediction, baseline_prediction, "post-prefill prediction");

    const mytrue_vllm::OwnedDecodeAttentionMetadata baseline_attention =
        mytrue_vllm::BuildOwnedDecodeAttentionMetadataFromBlockTable(
            baseline_prediction.predicted_block_table,
            baseline_prediction.query_position,
            baseline_prediction.kv_seq_len);
    const mytrue_vllm::OwnedDecodeAttentionMetadata stream_attention =
        mytrue_vllm::BuildOwnedDecodeAttentionMetadataFromBlockTable(
            stream_prediction.predicted_block_table,
            stream_prediction.query_position,
            stream_prediction.kv_seq_len);

    const mytrue_vllm::ModelStepOutput baseline_decode = baseline_runner.RunDecodeStep(
        baseline_prefill.argmax_token_id,
        baseline_prediction.query_position,
        baseline_attention.view(),
        baseline_sequence_id);
    const mytrue_vllm::ModelStepOutput stream_decode = stream_runner.RunDecodeStep(
        stream_prefill.argmax_token_id,
        stream_prediction.query_position,
        stream_attention.view(),
        compute_stream,
        stream_sequence_id);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    MYTRUE_CUDA_CHECK(cudaStreamDestroy(compute_stream));

    AssertStepEquivalent(stream_decode, baseline_decode, "post-prefill decode");
    if (baseline_decode.actual_decode_block_table !=
        baseline_prediction.predicted_block_table) {
      throw std::runtime_error("baseline post-prefill decode should preserve block table");
    }
    if (!stream_decode.has_actual_decode_metadata) {
      throw std::runtime_error("stream-aware post-prefill decode should expose actual metadata");
    }
    if (stream_decode.actual_decode_query_position != stream_prediction.query_position) {
      throw std::runtime_error("stream-aware post-prefill decode should preserve query position");
    }
    if (stream_decode.actual_decode_kv_seq_len != stream_prediction.kv_seq_len) {
      throw std::runtime_error("stream-aware post-prefill decode should preserve kv seq len");
    }
    if (stream_decode.actual_decode_block_table != stream_prediction.predicted_block_table) {
      throw std::runtime_error("stream-aware post-prefill decode should preserve block table");
    }
    if (stream_decode.actual_decode_block_table != baseline_decode.actual_decode_block_table) {
      throw std::runtime_error("post-prefill decode actual block table should match baseline");
    }

    mytrue_vllm::ModelRunner resumed_baseline_runner;
    resumed_baseline_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    resumed_baseline_runner.Prepare(
        prepared_max_seq_len,
        mytrue_vllm::KVCacheBackendType::kPaged);

    mytrue_vllm::ModelRunner resumed_stream_runner;
    resumed_stream_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    resumed_stream_runner.Prepare(prepared_max_seq_len, mytrue_vllm::KVCacheBackendType::kPaged);

    const std::int32_t resumed_baseline_sequence_id = resumed_baseline_runner.CreateSequence();
    const std::int32_t resumed_stream_sequence_id = resumed_stream_runner.CreateSequence();

    static_cast<void>(RunDecodeLoopBaseline(
        resumed_baseline_runner,
        prompt_token_ids,
        0,
        2,
        resumed_baseline_sequence_id));
    static_cast<void>(resumed_stream_runner.RunPrefillChunk(
        prompt_token_ids,
        0,
        2,
        resumed_stream_sequence_id));

    const mytrue_vllm::ModelStepOutput resumed_baseline_prefill = RunDecodeLoopBaseline(
        resumed_baseline_runner,
        prompt_token_ids,
        2,
        5,
        resumed_baseline_sequence_id);

    cudaStream_t resumed_compute_stream = nullptr;
    MYTRUE_CUDA_CHECK(cudaStreamCreate(&resumed_compute_stream));
    const mytrue_vllm::ModelStepOutput resumed_stream_prefill =
        resumed_stream_runner.RunPrefillChunk(
            prompt_token_ids,
            2,
            5,
            resumed_compute_stream,
            resumed_stream_sequence_id);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(resumed_compute_stream));
    MYTRUE_CUDA_CHECK(cudaStreamDestroy(resumed_compute_stream));

    AssertChunkPrefillEquivalent(
        resumed_stream_prefill,
        resumed_baseline_prefill,
        "resumed prefill chunk");
    if (resumed_stream_prefill.processed_tokens != 5) {
      throw std::runtime_error(
          "resumed prefill chunk should report the absolute chunk end as processed_tokens");
    }
    if (resumed_stream_prefill.actual_decode_block_table !=
        resumed_stream_runner.SequencePhysicalBlocks(resumed_stream_sequence_id)) {
      throw std::runtime_error(
          "resumed prefill chunk should expose the final physical block table");
    }

    mytrue_vllm::ModelRunner chunk_graph_baseline_runner;
    chunk_graph_baseline_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    chunk_graph_baseline_runner.Prepare(
        prepared_max_seq_len,
        mytrue_vllm::KVCacheBackendType::kPaged);

    mytrue_vllm::ModelRunner chunk_graph_runner;
    chunk_graph_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    chunk_graph_runner.Prepare(prepared_max_seq_len, mytrue_vllm::KVCacheBackendType::kPaged);

    const std::vector<std::int32_t> chunk_graph_prompt_a{1, 2, 3, 4, 5};
    const std::vector<std::int32_t> chunk_graph_prompt_b{11, 12, 13, 14};
    const std::int32_t chunk_graph_baseline_seq_a =
        chunk_graph_baseline_runner.CreateSequence();
    const std::int32_t chunk_graph_baseline_seq_b =
        chunk_graph_baseline_runner.CreateSequence();
    const std::int32_t chunk_graph_seq_a = chunk_graph_runner.CreateSequence();
    const std::int32_t chunk_graph_seq_b = chunk_graph_runner.CreateSequence();

    static_cast<void>(RunDecodeLoopBaseline(
        chunk_graph_baseline_runner,
        chunk_graph_prompt_a,
        0,
        2,
        chunk_graph_baseline_seq_a));
    static_cast<void>(RunDecodeLoopBaseline(
        chunk_graph_baseline_runner,
        chunk_graph_prompt_b,
        0,
        1,
        chunk_graph_baseline_seq_b));
    static_cast<void>(chunk_graph_runner.RunPrefillChunk(
        chunk_graph_prompt_a,
        0,
        2,
        chunk_graph_seq_a));
    static_cast<void>(chunk_graph_runner.RunPrefillChunk(
        chunk_graph_prompt_b,
        0,
        1,
        chunk_graph_seq_b));

    const mytrue_vllm::ModelStepOutput chunk_graph_baseline_output_a =
        RunDecodeLoopBaseline(
            chunk_graph_baseline_runner,
            chunk_graph_prompt_a,
            2,
            5,
            chunk_graph_baseline_seq_a);
    const mytrue_vllm::ModelStepOutput chunk_graph_baseline_output_b =
        RunDecodeLoopBaseline(
            chunk_graph_baseline_runner,
            chunk_graph_prompt_b,
            1,
            4,
            chunk_graph_baseline_seq_b);

    cudaStream_t chunk_graph_stream = nullptr;
    MYTRUE_CUDA_CHECK(cudaStreamCreate(&chunk_graph_stream));
    mytrue_vllm::PrefillGraphBatchHostInput chunk_host_input;
    chunk_host_input.token_ids = {3, 4, 5, 12, 13, 14};
    chunk_host_input.token_positions = {2, 3, 4, 1, 2, 3};
    chunk_host_input.entry_indptr = {0, 3, 6};
    chunk_host_input.request_slots = {10, 11};
    chunk_host_input.sequence_ids = {chunk_graph_seq_a, chunk_graph_seq_b};
    chunk_host_input.chunk_starts = {2, 1};
    chunk_host_input.chunk_ends = {5, 4};

    const std::vector<mytrue_vllm::ModelStepOutput> chunk_graph_outputs =
        chunk_graph_runner.RunPrefillGraphBatch(chunk_host_input, chunk_graph_stream);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(chunk_graph_stream));
    MYTRUE_CUDA_CHECK(cudaStreamDestroy(chunk_graph_stream));
    if (chunk_graph_outputs.size() != 2) {
      throw std::runtime_error("chunked prefill graph batch should preserve entry count");
    }

    AssertChunkPrefillEquivalent(
        chunk_graph_outputs[0],
        chunk_graph_baseline_output_a,
        "chunk prefill graph output a");
    AssertChunkPrefillEquivalent(
        chunk_graph_outputs[1],
        chunk_graph_baseline_output_b,
        "chunk prefill graph output b");
    if (chunk_graph_outputs[0].actual_decode_block_table !=
            chunk_graph_baseline_output_a.actual_decode_block_table ||
        chunk_graph_outputs[1].actual_decode_block_table !=
            chunk_graph_baseline_output_b.actual_decode_block_table) {
      throw std::runtime_error(
          "chunked prefill graph batch should preserve actual decode block tables");
    }

    const mytrue_vllm::PredictedAppendResult chunk_graph_baseline_prediction_a =
        chunk_graph_baseline_runner.PredictAppendTokenSlot(chunk_graph_baseline_seq_a);
    const mytrue_vllm::PredictedAppendResult chunk_graph_baseline_prediction_b =
        chunk_graph_baseline_runner.PredictAppendTokenSlot(chunk_graph_baseline_seq_b);
    const mytrue_vllm::PredictedAppendResult chunk_graph_prediction_a =
        chunk_graph_runner.PredictAppendTokenSlot(chunk_graph_seq_a);
    const mytrue_vllm::PredictedAppendResult chunk_graph_prediction_b =
        chunk_graph_runner.PredictAppendTokenSlot(chunk_graph_seq_b);
    AssertPredictionEquivalent(
        chunk_graph_prediction_a,
        chunk_graph_baseline_prediction_a,
        "chunk prefill graph prediction a");
    AssertPredictionEquivalent(
        chunk_graph_prediction_b,
        chunk_graph_baseline_prediction_b,
        "chunk prefill graph prediction b");

    chunk_graph_baseline_runner.ReleaseSequence(chunk_graph_baseline_seq_a);
    chunk_graph_baseline_runner.ReleaseSequence(chunk_graph_baseline_seq_b);
    chunk_graph_runner.ReleaseSequence(chunk_graph_seq_a);
    chunk_graph_runner.ReleaseSequence(chunk_graph_seq_b);

    mytrue_vllm::ModelRunner invalid_graph_input_runner;
    invalid_graph_input_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    invalid_graph_input_runner.Prepare(prepared_max_seq_len, mytrue_vllm::KVCacheBackendType::kPaged);
    const std::int32_t invalid_graph_sequence_id = invalid_graph_input_runner.CreateSequence();

    mytrue_vllm::PrefillGraphBatchHostInput invalid_graph_input;
    invalid_graph_input.token_ids = {1, 2, 3};
    invalid_graph_input.token_positions = {0, 2, 1};
    invalid_graph_input.entry_indptr = {0, 3};
    invalid_graph_input.request_slots = {0};
    invalid_graph_input.sequence_ids = {invalid_graph_sequence_id};
    invalid_graph_input.chunk_starts = {0};
    invalid_graph_input.chunk_ends = {3};

    bool saw_invalid_graph_input_error = false;
    try {
      (void)invalid_graph_input_runner.RunPrefillGraphBatch(invalid_graph_input, nullptr);
    } catch (const std::exception& ex) {
      saw_invalid_graph_input_error =
          std::string(ex.what()).find(
              "prefill graph batch token positions must match chunk spans") !=
          std::string::npos;
    }
    if (!saw_invalid_graph_input_error) {
      throw std::runtime_error(
          "prefill graph batch should reject token positions that do not match chunk spans");
    }
    invalid_graph_input_runner.ReleaseSequence(invalid_graph_sequence_id);

    mytrue_vllm::ModelRunner packed_baseline_runner;
    packed_baseline_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    packed_baseline_runner.Prepare(prepared_max_seq_len, mytrue_vllm::KVCacheBackendType::kPaged);

    mytrue_vllm::ModelRunner packed_runner;
    packed_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    packed_runner.Prepare(prepared_max_seq_len, mytrue_vllm::KVCacheBackendType::kPaged);

    mytrue_vllm::ModelRunner packed_serial_runner;
    packed_serial_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    packed_serial_runner.Prepare(prepared_max_seq_len, mytrue_vllm::KVCacheBackendType::kPaged);
    packed_serial_runner.SetPackedPrefillExecutionMode(
        mytrue_vllm::PackedPrefillExecutionMode::kSerialChunkReuse);

    mytrue_vllm::ModelRunner packed_cuda_runner;
    packed_cuda_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    packed_cuda_runner.Prepare(prepared_max_seq_len, mytrue_vllm::KVCacheBackendType::kPaged);
    packed_cuda_runner.SetPackedPrefillExecutionMode(
        mytrue_vllm::PackedPrefillExecutionMode::kGroupCudaBaseline);

    mytrue_vllm::ModelRunner packed_cuda_stream_runner;
    packed_cuda_stream_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    packed_cuda_stream_runner.Prepare(
        prepared_max_seq_len,
        mytrue_vllm::KVCacheBackendType::kPaged);
    packed_cuda_stream_runner.SetPackedPrefillExecutionMode(
        mytrue_vllm::PackedPrefillExecutionMode::kGroupCudaBaseline);

    mytrue_vllm::ModelRunner packed_auto_runner;
    packed_auto_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    packed_auto_runner.Prepare(prepared_max_seq_len, mytrue_vllm::KVCacheBackendType::kPaged);
    packed_auto_runner.SetPackedPrefillExecutionMode(
        mytrue_vllm::PackedPrefillExecutionMode::kGroupCudaBaseline);
    packed_auto_runner.SetPackedPrefillCudaKernelMode(
        mytrue_vllm::PackedPrefillCudaKernelMode::kAuto);
    if (packed_cuda_runner.packed_prefill_cuda_kernel_mode() !=
        mytrue_vllm::PackedPrefillCudaKernelMode::kBaseline) {
      throw std::runtime_error("packed cuda runner should default to the baseline kernel mode");
    }
    if (packed_auto_runner.packed_prefill_cuda_kernel_mode() !=
        mytrue_vllm::PackedPrefillCudaKernelMode::kAuto) {
      throw std::runtime_error("packed auto runner should expose the configured auto kernel mode");
    }

    const std::vector<std::int32_t> first_prompt_token_ids{6, 7, 8, 9, 10};
    const std::vector<std::int32_t> second_prompt_token_ids{11, 12, 13, 14};

    const std::int32_t packed_baseline_first_sequence_id =
        packed_baseline_runner.CreateSequence();
    const std::int32_t packed_baseline_second_sequence_id =
        packed_baseline_runner.CreateSequence();
    const std::int32_t packed_first_sequence_id = packed_runner.CreateSequence();
    const std::int32_t packed_second_sequence_id = packed_runner.CreateSequence();
    const std::int32_t packed_serial_first_sequence_id =
        packed_serial_runner.CreateSequence();
    const std::int32_t packed_serial_second_sequence_id =
        packed_serial_runner.CreateSequence();
    const std::int32_t packed_cuda_first_sequence_id = packed_cuda_runner.CreateSequence();
    const std::int32_t packed_cuda_second_sequence_id = packed_cuda_runner.CreateSequence();
    const std::int32_t packed_cuda_stream_first_sequence_id =
        packed_cuda_stream_runner.CreateSequence();
    const std::int32_t packed_cuda_stream_second_sequence_id =
        packed_cuda_stream_runner.CreateSequence();
    const std::int32_t packed_auto_first_sequence_id = packed_auto_runner.CreateSequence();
    const std::int32_t packed_auto_second_sequence_id = packed_auto_runner.CreateSequence();

    static_cast<void>(RunDecodeLoopBaseline(
        packed_baseline_runner,
        first_prompt_token_ids,
        0,
        2,
        packed_baseline_first_sequence_id));
    static_cast<void>(RunDecodeLoopBaseline(
        packed_baseline_runner,
        second_prompt_token_ids,
        0,
        1,
        packed_baseline_second_sequence_id));
    static_cast<void>(packed_runner.RunPrefillChunk(
        first_prompt_token_ids,
        0,
        2,
        packed_first_sequence_id));
    static_cast<void>(packed_runner.RunPrefillChunk(
        second_prompt_token_ids,
        0,
        1,
        packed_second_sequence_id));
    static_cast<void>(packed_serial_runner.RunPrefillChunk(
        first_prompt_token_ids,
        0,
        2,
        packed_serial_first_sequence_id));
    static_cast<void>(packed_serial_runner.RunPrefillChunk(
        second_prompt_token_ids,
        0,
        1,
        packed_serial_second_sequence_id));
    static_cast<void>(packed_cuda_runner.RunPrefillChunk(
        first_prompt_token_ids,
        0,
        2,
        packed_cuda_first_sequence_id));
    static_cast<void>(packed_cuda_runner.RunPrefillChunk(
        second_prompt_token_ids,
        0,
        1,
        packed_cuda_second_sequence_id));
    static_cast<void>(packed_cuda_stream_runner.RunPrefillChunk(
        first_prompt_token_ids,
        0,
        2,
        packed_cuda_stream_first_sequence_id));
    static_cast<void>(packed_cuda_stream_runner.RunPrefillChunk(
        second_prompt_token_ids,
        0,
        1,
        packed_cuda_stream_second_sequence_id));
    static_cast<void>(packed_auto_runner.RunPrefillChunk(
        first_prompt_token_ids,
        0,
        2,
        packed_auto_first_sequence_id));
    static_cast<void>(packed_auto_runner.RunPrefillChunk(
        second_prompt_token_ids,
        0,
        1,
        packed_auto_second_sequence_id));

    std::vector<mytrue_vllm::ModelStepOutput> packed_expected_outputs;
    packed_expected_outputs.push_back(RunDecodeLoopBaseline(
        packed_baseline_runner,
        first_prompt_token_ids,
        2,
        5,
        packed_baseline_first_sequence_id));
    packed_expected_outputs.push_back(RunDecodeLoopBaseline(
        packed_baseline_runner,
        second_prompt_token_ids,
        1,
        4,
        packed_baseline_second_sequence_id));

    mytrue_vllm::PackedPrefillGroupExecutionInput packed_group_input;
    mytrue_vllm::PackedPrefillSegmentExecutionInput first_segment;
    first_segment.request_slot = 7;
    first_segment.sequence_id = packed_first_sequence_id;
    first_segment.chunk_start = 2;
    first_segment.chunk_end = 5;
    packed_group_input.segments.push_back(first_segment);
    mytrue_vllm::PackedPrefillSegmentExecutionInput second_segment;
    second_segment.request_slot = 9;
    second_segment.sequence_id = packed_second_sequence_id;
    second_segment.chunk_start = 1;
    second_segment.chunk_end = 4;
    packed_group_input.segments.push_back(second_segment);
    packed_group_input.token_ids = {8, 9, 10, 12, 13, 14};
    packed_group_input.token_positions = {2, 3, 4, 1, 2, 3};

    mytrue_vllm::PackedPrefillGroupExecutionInput packed_serial_group_input =
        packed_group_input;
    packed_serial_group_input.segments[0].sequence_id = packed_serial_first_sequence_id;
    packed_serial_group_input.segments[1].sequence_id = packed_serial_second_sequence_id;

    mytrue_vllm::PackedPrefillGroupExecutionInput packed_cuda_group_input =
        packed_group_input;
    packed_cuda_group_input.segments[0].sequence_id = packed_cuda_first_sequence_id;
    packed_cuda_group_input.segments[1].sequence_id = packed_cuda_second_sequence_id;

    mytrue_vllm::PackedPrefillGroupExecutionInput packed_cuda_stream_group_input =
        packed_group_input;
    packed_cuda_stream_group_input.segments[0].sequence_id =
        packed_cuda_stream_first_sequence_id;
    packed_cuda_stream_group_input.segments[1].sequence_id =
        packed_cuda_stream_second_sequence_id;

    mytrue_vllm::PackedPrefillGroupExecutionInput packed_auto_group_input =
        packed_group_input;
    packed_auto_group_input.segments[0].sequence_id = packed_auto_first_sequence_id;
    packed_auto_group_input.segments[1].sequence_id = packed_auto_second_sequence_id;

    cudaStream_t packed_compute_stream = nullptr;
    MYTRUE_CUDA_CHECK(cudaStreamCreate(&packed_compute_stream));
    const mytrue_vllm::PackedPrefillGroupExecutionOutput packed_group_output =
        packed_runner.RunPackedPrefillGroup(
            packed_group_input,
            packed_compute_stream);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(packed_compute_stream));

    const mytrue_vllm::PackedPrefillGroupExecutionOutput packed_serial_group_output =
        packed_serial_runner.RunPackedPrefillGroup(
            packed_serial_group_input,
            packed_compute_stream);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(packed_compute_stream));

    const mytrue_vllm::PackedPrefillGroupExecutionOutput packed_cuda_stream_output =
        packed_cuda_stream_runner.RunPackedPrefillGroup(
            packed_cuda_stream_group_input,
            packed_compute_stream);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(packed_compute_stream));

    const mytrue_vllm::PackedPrefillGroupExecutionOutput packed_cuda_group_output =
        packed_cuda_runner.RunPackedPrefillGroup(packed_cuda_group_input);
    const mytrue_vllm::PackedPrefillGroupExecutionOutput packed_auto_group_output =
        packed_auto_runner.RunPackedPrefillGroup(packed_auto_group_input);
    MYTRUE_CUDA_CHECK(cudaStreamDestroy(packed_compute_stream));

    if (packed_group_output.execution_mode !=
        mytrue_vllm::PackedPrefillExecutionMode::kGroupPrefillMath) {
      throw std::runtime_error(
          "default packed prefill group execution should use the group-level math path");
    }
    if (packed_serial_group_output.execution_mode !=
        mytrue_vllm::PackedPrefillExecutionMode::kSerialChunkReuse) {
      throw std::runtime_error(
          "serial packed prefill group execution should expose the serial chunk reuse mode");
    }
    if (packed_cuda_group_output.execution_mode !=
        mytrue_vllm::PackedPrefillExecutionMode::kGroupCudaBaseline) {
      throw std::runtime_error(
          "cuda packed prefill group execution should expose the cuda baseline mode");
    }
    if (packed_cuda_stream_output.execution_mode !=
        mytrue_vllm::PackedPrefillExecutionMode::kGroupCudaBaseline) {
      throw std::runtime_error(
          "cuda baseline packed prefill should stay on the cuda baseline path with a non-null stream");
    }
    if (!packed_cuda_group_output.device_transfer.device_path_enabled) {
      throw std::runtime_error(
          "cuda packed prefill group execution should report the device path");
    }
    if (!packed_cuda_group_output.device_transfer.kv_cache_device_mirror_used) {
      throw std::runtime_error(
          "cuda packed prefill group execution should report paged kv device-mirror usage");
    }
    const std::size_t packed_token_count = packed_group_input.token_ids.size();
    const std::size_t num_segments = packed_cuda_group_output.segment_outputs.size();
    const std::size_t num_layers =
        static_cast<std::size_t>(packed_cuda_runner.config().num_hidden_layers);
    mytrue_vllm::PagedKVCache expected_mirror_geometry;
    expected_mirror_geometry.Allocate(packed_cuda_runner.config(), prepared_max_seq_len);
    const std::size_t mirror_seeding_h2d_bytes =
        2 * num_layers *
        static_cast<std::size_t>(expected_mirror_geometry.total_block_count()) *
        static_cast<std::size_t>(expected_mirror_geometry.num_key_value_heads()) *
        static_cast<std::size_t>(expected_mirror_geometry.block_tokens()) *
        static_cast<std::size_t>(expected_mirror_geometry.head_dim()) *
        sizeof(float);
    std::size_t total_block_table_entries = 0;
    for (const auto& segment_output : packed_cuda_group_output.segment_outputs) {
      total_block_table_entries +=
          segment_output.model_output.actual_decode_block_table.size();
    }
    const std::size_t packed_attention_metadata_bytes_per_layer =
        (packed_token_count + packed_token_count + total_block_table_entries + num_segments + 1) *
        sizeof(std::int32_t);
    const std::size_t expected_h2d_lower_bound =
        mirror_seeding_h2d_bytes +
        packed_token_count * sizeof(std::int32_t) +
        num_layers * packed_token_count * sizeof(std::int32_t) +
        num_layers * packed_attention_metadata_bytes_per_layer +
        num_segments * sizeof(std::int32_t);
    const std::size_t expected_d2h_lower_bound =
        num_segments * sizeof(std::int32_t);
    if (packed_cuda_group_output.device_transfer.h2d_bytes < expected_h2d_lower_bound) {
      throw std::runtime_error(
          "cuda packed prefill group execution should report a conservative H2D lower bound");
    }
    if (packed_cuda_group_output.device_transfer.d2h_bytes < expected_d2h_lower_bound) {
      throw std::runtime_error(
          "cuda packed prefill group execution should report a conservative D2H lower bound");
    }
    if (packed_cuda_group_output.device_transfer.packed_attention_cuda_kernel_variant !=
        mytrue_vllm::PackedPrefillCudaKernelVariant::kBaseline) {
      throw std::runtime_error(
          "baseline cuda packed prefill group execution should report the baseline kernel variant");
    }
    if (!packed_cuda_group_output.device_transfer
             .packed_attention_cuda_kernel_fallback_reason.empty()) {
      throw std::runtime_error(
          "baseline cuda packed prefill group execution should not report a fallback reason");
    }
    if (packed_auto_group_output.device_transfer.packed_attention_cuda_kernel_variant !=
        mytrue_vllm::PackedPrefillCudaKernelVariant::kSpecialized) {
      throw std::runtime_error(
          "auto cuda packed prefill group execution should report the specialized kernel variant");
    }
    if (!packed_auto_group_output.device_transfer
             .packed_attention_cuda_kernel_fallback_reason.empty()) {
      throw std::runtime_error(
          "auto cuda packed prefill group execution should not report a fallback reason");
    }

    AssertPackedGroupEquivalent(
        packed_group_output,
        packed_expected_outputs,
        packed_group_input,
        "packed prefill group");
    AssertPackedGroupEquivalent(
        packed_serial_group_output,
        packed_expected_outputs,
        packed_serial_group_input,
        "packed serial prefill group");
    AssertPackedGroupEquivalent(
        packed_cuda_group_output,
        packed_expected_outputs,
        packed_cuda_group_input,
        "packed cuda prefill group");
    AssertPackedGroupEquivalent(
        packed_cuda_stream_output,
        packed_expected_outputs,
        packed_cuda_stream_group_input,
        "packed cuda prefill group on stream");
    AssertPackedGroupEquivalent(
        packed_auto_group_output,
        packed_expected_outputs,
        packed_auto_group_input,
        "packed auto prefill group");
    AssertPackedGroupOutputsEquivalent(
        packed_group_output,
        packed_serial_group_output,
        "group and serial packed prefill outputs");
    AssertPackedGroupOutputsEquivalent(
        packed_cuda_stream_output,
        packed_cuda_group_output,
        "stream and default-stream packed cuda outputs");
    AssertPackedGroupOutputsEquivalent(
        packed_cuda_group_output,
        packed_group_output,
        "cuda and group packed prefill outputs");

    mytrue_vllm::ModelRunner unsupported_baseline_runner;
    unsupported_baseline_runner.Load(
        "mytrue_vllm/tests/fixtures/toy_qwen_unsupported_head_dim");
    unsupported_baseline_runner.Prepare(
        prepared_max_seq_len,
        mytrue_vllm::KVCacheBackendType::kPaged);

    mytrue_vllm::ModelRunner unsupported_group_runner;
    unsupported_group_runner.Load(
        "mytrue_vllm/tests/fixtures/toy_qwen_unsupported_head_dim");
    unsupported_group_runner.Prepare(
        prepared_max_seq_len,
        mytrue_vllm::KVCacheBackendType::kPaged);

    mytrue_vllm::ModelRunner unsupported_auto_runner;
    unsupported_auto_runner.Load(
        "mytrue_vllm/tests/fixtures/toy_qwen_unsupported_head_dim");
    unsupported_auto_runner.Prepare(
        prepared_max_seq_len,
        mytrue_vllm::KVCacheBackendType::kPaged);
    unsupported_auto_runner.SetPackedPrefillExecutionMode(
        mytrue_vllm::PackedPrefillExecutionMode::kGroupCudaBaseline);
    unsupported_auto_runner.SetPackedPrefillCudaKernelMode(
        mytrue_vllm::PackedPrefillCudaKernelMode::kAuto);

    mytrue_vllm::ModelRunner unsupported_specialized_runner;
    unsupported_specialized_runner.Load(
        "mytrue_vllm/tests/fixtures/toy_qwen_unsupported_head_dim");
    unsupported_specialized_runner.Prepare(
        prepared_max_seq_len,
        mytrue_vllm::KVCacheBackendType::kPaged);
    unsupported_specialized_runner.SetPackedPrefillExecutionMode(
        mytrue_vllm::PackedPrefillExecutionMode::kGroupCudaBaseline);
    unsupported_specialized_runner.SetPackedPrefillCudaKernelMode(
        mytrue_vllm::PackedPrefillCudaKernelMode::kSpecialized);

    const std::int32_t unsupported_baseline_first_sequence_id =
        unsupported_baseline_runner.CreateSequence();
    const std::int32_t unsupported_baseline_second_sequence_id =
        unsupported_baseline_runner.CreateSequence();
    const std::int32_t unsupported_group_first_sequence_id =
        unsupported_group_runner.CreateSequence();
    const std::int32_t unsupported_group_second_sequence_id =
        unsupported_group_runner.CreateSequence();
    const std::int32_t unsupported_auto_first_sequence_id =
        unsupported_auto_runner.CreateSequence();
    const std::int32_t unsupported_auto_second_sequence_id =
        unsupported_auto_runner.CreateSequence();
    const std::int32_t unsupported_specialized_first_sequence_id =
        unsupported_specialized_runner.CreateSequence();
    const std::int32_t unsupported_specialized_second_sequence_id =
        unsupported_specialized_runner.CreateSequence();

    static_cast<void>(RunDecodeLoopBaseline(
        unsupported_baseline_runner,
        first_prompt_token_ids,
        0,
        2,
        unsupported_baseline_first_sequence_id));
    static_cast<void>(RunDecodeLoopBaseline(
        unsupported_baseline_runner,
        second_prompt_token_ids,
        0,
        1,
        unsupported_baseline_second_sequence_id));
    static_cast<void>(unsupported_group_runner.RunPrefillChunk(
        first_prompt_token_ids,
        0,
        2,
        unsupported_group_first_sequence_id));
    static_cast<void>(unsupported_group_runner.RunPrefillChunk(
        second_prompt_token_ids,
        0,
        1,
        unsupported_group_second_sequence_id));
    static_cast<void>(unsupported_auto_runner.RunPrefillChunk(
        first_prompt_token_ids,
        0,
        2,
        unsupported_auto_first_sequence_id));
    static_cast<void>(unsupported_auto_runner.RunPrefillChunk(
        second_prompt_token_ids,
        0,
        1,
        unsupported_auto_second_sequence_id));
    static_cast<void>(unsupported_specialized_runner.RunPrefillChunk(
        first_prompt_token_ids,
        0,
        2,
        unsupported_specialized_first_sequence_id));
    static_cast<void>(unsupported_specialized_runner.RunPrefillChunk(
        second_prompt_token_ids,
        0,
        1,
        unsupported_specialized_second_sequence_id));

    std::vector<mytrue_vllm::ModelStepOutput> unsupported_expected_outputs;
    unsupported_expected_outputs.push_back(RunDecodeLoopBaseline(
        unsupported_baseline_runner,
        first_prompt_token_ids,
        2,
        5,
        unsupported_baseline_first_sequence_id));
    unsupported_expected_outputs.push_back(RunDecodeLoopBaseline(
        unsupported_baseline_runner,
        second_prompt_token_ids,
        1,
        4,
        unsupported_baseline_second_sequence_id));

    mytrue_vllm::PackedPrefillGroupExecutionInput unsupported_group_input =
        packed_group_input;
    unsupported_group_input.segments[0].sequence_id = unsupported_group_first_sequence_id;
    unsupported_group_input.segments[1].sequence_id = unsupported_group_second_sequence_id;

    mytrue_vllm::PackedPrefillGroupExecutionInput unsupported_auto_group_input =
        packed_group_input;
    unsupported_auto_group_input.segments[0].sequence_id = unsupported_auto_first_sequence_id;
    unsupported_auto_group_input.segments[1].sequence_id = unsupported_auto_second_sequence_id;

    mytrue_vllm::PackedPrefillGroupExecutionInput unsupported_specialized_group_input =
        packed_group_input;
    unsupported_specialized_group_input.segments[0].sequence_id =
        unsupported_specialized_first_sequence_id;
    unsupported_specialized_group_input.segments[1].sequence_id =
        unsupported_specialized_second_sequence_id;

    const mytrue_vllm::PackedPrefillGroupExecutionOutput unsupported_group_output =
        unsupported_group_runner.RunPackedPrefillGroup(unsupported_group_input);
    const mytrue_vllm::PackedPrefillGroupExecutionOutput unsupported_auto_group_output =
        unsupported_auto_runner.RunPackedPrefillGroup(unsupported_auto_group_input);

    if (!unsupported_auto_group_output.device_transfer.device_path_enabled) {
      throw std::runtime_error(
          "unsupported auto packed prefill should still report device path usage");
    }
    if (unsupported_auto_group_output.device_transfer.packed_attention_cuda_kernel_variant !=
        mytrue_vllm::PackedPrefillCudaKernelVariant::kBaselineFallback) {
      throw std::runtime_error(
          "unsupported auto packed prefill should report baseline fallback telemetry");
    }
    if (unsupported_auto_group_output.device_transfer
            .packed_attention_cuda_kernel_fallback_reason.find("unsupported_head_dim") ==
        std::string::npos) {
      throw std::runtime_error(
          "unsupported auto packed prefill should surface unsupported_head_dim fallback telemetry");
    }

    AssertPackedGroupEquivalent(
        unsupported_group_output,
        unsupported_expected_outputs,
        unsupported_group_input,
        "unsupported grouped prefill");
    AssertPackedGroupEquivalent(
        unsupported_auto_group_output,
        unsupported_expected_outputs,
        unsupported_auto_group_input,
        "unsupported auto prefill");
    AssertPackedGroupOutputsEquivalent(
        unsupported_auto_group_output,
        unsupported_group_output,
        "unsupported auto and group packed prefill outputs");

    bool unsupported_specialized_threw = false;
    std::string unsupported_specialized_error;
    const mytrue_vllm::PredictedAppendResult unsupported_specialized_prediction_before_first =
        unsupported_specialized_runner.PredictAppendTokenSlot(
            unsupported_specialized_first_sequence_id);
    const mytrue_vllm::PredictedAppendResult unsupported_specialized_prediction_before_second =
        unsupported_specialized_runner.PredictAppendTokenSlot(
            unsupported_specialized_second_sequence_id);
    try {
      static_cast<void>(unsupported_specialized_runner.RunPackedPrefillGroup(
          unsupported_specialized_group_input));
    } catch (const std::runtime_error& ex) {
      unsupported_specialized_threw = true;
      unsupported_specialized_error = ex.what();
    }
    if (!unsupported_specialized_threw) {
      throw std::runtime_error(
          "specialized packed prefill should fail closed on unsupported_head_dim");
    }
    if (unsupported_specialized_error.find("unsupported_head_dim") == std::string::npos) {
      throw std::runtime_error(
          "specialized packed prefill should report unsupported_head_dim");
    }
    const mytrue_vllm::PredictedAppendResult unsupported_specialized_prediction_after_first =
        unsupported_specialized_runner.PredictAppendTokenSlot(
            unsupported_specialized_first_sequence_id);
    const mytrue_vllm::PredictedAppendResult unsupported_specialized_prediction_after_second =
        unsupported_specialized_runner.PredictAppendTokenSlot(
            unsupported_specialized_second_sequence_id);
    if (unsupported_specialized_prediction_after_first.query_position !=
            unsupported_specialized_prediction_before_first.query_position ||
        unsupported_specialized_prediction_after_first.kv_seq_len !=
            unsupported_specialized_prediction_before_first.kv_seq_len ||
        unsupported_specialized_prediction_after_first.predicted_block_table !=
            unsupported_specialized_prediction_before_first.predicted_block_table ||
        unsupported_specialized_prediction_after_second.query_position !=
            unsupported_specialized_prediction_before_second.query_position ||
        unsupported_specialized_prediction_after_second.kv_seq_len !=
            unsupported_specialized_prediction_before_second.kv_seq_len ||
        unsupported_specialized_prediction_after_second.predicted_block_table !=
            unsupported_specialized_prediction_before_second.predicted_block_table) {
      throw std::runtime_error(
          "specialized packed prefill failure should not advance packed sequence predictions");
    }

    unsupported_specialized_runner.SetPackedPrefillExecutionMode(
        mytrue_vllm::PackedPrefillExecutionMode::kGroupPrefillMath);
    const mytrue_vllm::PackedPrefillGroupExecutionOutput unsupported_specialized_recovery_output =
        unsupported_specialized_runner.RunPackedPrefillGroup(
            unsupported_specialized_group_input);
    AssertPackedGroupEquivalent(
        unsupported_specialized_recovery_output,
        unsupported_expected_outputs,
        unsupported_specialized_group_input,
        "unsupported specialized recovery prefill");

    mytrue_vllm::PackedPrefillGroupExecutionInput malformed_positions_input =
        packed_group_input;
    malformed_positions_input.token_positions[0] += 1;
    bool threw = false;
    std::string packed_position_error;
    try {
      static_cast<void>(packed_runner.RunPackedPrefillGroup(malformed_positions_input));
    } catch (const std::runtime_error& ex) {
      threw = true;
      packed_position_error = ex.what();
    }
    if (!threw) {
      throw std::runtime_error(
          "packed prefill group should reject malformed token_positions instead of silently rebuilding positions");
    }
    if (packed_position_error.find("token position") == std::string::npos &&
        packed_position_error.find("token positions") == std::string::npos) {
      throw std::runtime_error(
          "packed prefill group should fail specifically on malformed token_positions");
    }

    const mytrue_vllm::PredictedAppendResult packed_first_prediction =
        packed_runner.PredictAppendTokenSlot(packed_first_sequence_id);
    const mytrue_vllm::PredictedAppendResult packed_first_baseline_prediction =
        packed_baseline_runner.PredictAppendTokenSlot(packed_baseline_first_sequence_id);
    const mytrue_vllm::PredictedAppendResult packed_second_prediction =
        packed_runner.PredictAppendTokenSlot(packed_second_sequence_id);
    const mytrue_vllm::PredictedAppendResult packed_second_baseline_prediction =
        packed_baseline_runner.PredictAppendTokenSlot(packed_baseline_second_sequence_id);
    AssertPredictionEquivalent(
        packed_first_prediction,
        packed_first_baseline_prediction,
        "packed first sequence prediction");
    AssertPredictionEquivalent(
        packed_second_prediction,
        packed_second_baseline_prediction,
        "packed second sequence prediction");

    baseline_runner.ReleaseSequence(baseline_sequence_id);
    stream_runner.ReleaseSequence(stream_sequence_id);
    packed_baseline_runner.ReleaseSequence(packed_baseline_first_sequence_id);
    packed_baseline_runner.ReleaseSequence(packed_baseline_second_sequence_id);
    packed_runner.ReleaseSequence(packed_first_sequence_id);
    packed_runner.ReleaseSequence(packed_second_sequence_id);
    packed_serial_runner.ReleaseSequence(packed_serial_first_sequence_id);
    packed_serial_runner.ReleaseSequence(packed_serial_second_sequence_id);
    packed_cuda_runner.ReleaseSequence(packed_cuda_first_sequence_id);
    packed_cuda_runner.ReleaseSequence(packed_cuda_second_sequence_id);
    packed_auto_runner.ReleaseSequence(packed_auto_first_sequence_id);
    packed_auto_runner.ReleaseSequence(packed_auto_second_sequence_id);
    unsupported_baseline_runner.ReleaseSequence(unsupported_baseline_first_sequence_id);
    unsupported_baseline_runner.ReleaseSequence(unsupported_baseline_second_sequence_id);
    unsupported_group_runner.ReleaseSequence(unsupported_group_first_sequence_id);
    unsupported_group_runner.ReleaseSequence(unsupported_group_second_sequence_id);
    unsupported_auto_runner.ReleaseSequence(unsupported_auto_first_sequence_id);
    unsupported_auto_runner.ReleaseSequence(unsupported_auto_second_sequence_id);
    unsupported_specialized_runner.ReleaseSequence(unsupported_specialized_first_sequence_id);
    unsupported_specialized_runner.ReleaseSequence(unsupported_specialized_second_sequence_id);
    resumed_baseline_runner.ReleaseSequence(resumed_baseline_sequence_id);
    resumed_stream_runner.ReleaseSequence(resumed_stream_sequence_id);
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
