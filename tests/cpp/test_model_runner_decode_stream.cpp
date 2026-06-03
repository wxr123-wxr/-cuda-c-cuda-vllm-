#include <cstdint>
#include <iostream>
#include <string>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "memory/kv_cache_backend.h"
#include "runtime/attention_metadata.h"
#include "runtime/model_runner.h"

int main() {
  try {
    mytrue_vllm::ModelRunner runner;
    runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    runner.Prepare(128, mytrue_vllm::KVCacheBackendType::kPaged);

    const std::int32_t sequence_id = runner.CreateSequence();
    const mytrue_vllm::ModelStepOutput prefill_output =
        runner.RunPrefill({1, 2, 3}, sequence_id);
    const mytrue_vllm::PredictedAppendResult prediction =
        runner.PredictAppendTokenSlot(sequence_id);
    const mytrue_vllm::OwnedDecodeAttentionMetadata attention_metadata =
        mytrue_vllm::BuildOwnedDecodeAttentionMetadataFromBlockTable(
            prediction.predicted_block_table,
            prediction.query_position,
            prediction.kv_seq_len);

    cudaStream_t compute_stream = nullptr;
    MYTRUE_CUDA_CHECK(cudaStreamCreate(&compute_stream));
    const mytrue_vllm::ModelStepOutput decode_output = runner.RunDecodeStep(
        prefill_output.argmax_token_id,
        prediction.query_position,
        attention_metadata.view(),
        compute_stream,
        sequence_id);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    MYTRUE_CUDA_CHECK(cudaStreamDestroy(compute_stream));

    if (!decode_output.has_actual_decode_metadata) {
      throw std::runtime_error("stream-aware decode should still return actual decode metadata");
    }
    if (decode_output.actual_decode_query_position != prediction.query_position) {
      throw std::runtime_error("stream-aware decode should preserve query position");
    }
    if (decode_output.actual_decode_kv_seq_len != prediction.kv_seq_len) {
      throw std::runtime_error("stream-aware decode should preserve kv seq len");
    }
    if (decode_output.actual_decode_block_table != prediction.predicted_block_table) {
      throw std::runtime_error("stream-aware decode should preserve paged block table");
    }

    {
      const std::int32_t graph_sequence_id = runner.CreateSequence();
      static_cast<void>(runner.RunPrefill({1, 2, 3}, graph_sequence_id));
      const mytrue_vllm::PredictedAppendResult graph_prediction =
          runner.PredictAppendTokenSlot(graph_sequence_id);
      const mytrue_vllm::OwnedDecodeAttentionMetadata graph_attention_metadata =
          mytrue_vllm::BuildOwnedDecodeAttentionMetadataFromBlockTable(
              graph_prediction.predicted_block_table,
              graph_prediction.query_position,
              graph_prediction.kv_seq_len);

      mytrue_vllm::DecodeGraphBatchHostInput batch;
      batch.token_ids = {5};
      batch.positions = {graph_prediction.query_position};
      batch.sequence_ids = {graph_sequence_id};
      batch.kv_seq_lens = {graph_prediction.kv_seq_len};
      batch.block_table_indptr = {
          0,
          static_cast<std::int32_t>(graph_prediction.predicted_block_table.size())};
      batch.block_tables = graph_prediction.predicted_block_table;

      const mytrue_vllm::ModelStepOutput eager_graph_output = runner.RunDecodeStep(
          5,
          graph_prediction.query_position,
          graph_attention_metadata.view(),
          graph_sequence_id);
      const mytrue_vllm::DecodeGraphEntryResult graph_output =
          runner.RunDecodeGraphEntryForTest(batch, 0);

      if (graph_output.argmax_token_id != eager_graph_output.argmax_token_id) {
        throw std::runtime_error(
            "graph-ready decode entry should preserve eager argmax");
      }
      if (graph_output.kv_cache_seq_len != eager_graph_output.kv_cache_seq_len) {
        throw std::runtime_error(
            "graph-ready decode entry should preserve kv seq len");
      }
      if (graph_output.kv_cache_logical_block_count !=
          eager_graph_output.kv_cache_logical_block_count) {
        throw std::runtime_error(
            "graph-ready decode entry should preserve logical block count");
      }

      runner.ReleaseSequence(graph_sequence_id);
    }

    {
      mytrue_vllm::ModelRunner fail_closed_runner;
      fail_closed_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
      fail_closed_runner.Prepare(128, mytrue_vllm::KVCacheBackendType::kPaged);

      const std::int32_t fail_closed_sequence_id = fail_closed_runner.CreateSequence();
      static_cast<void>(fail_closed_runner.RunPrefill({1, 2, 3}, fail_closed_sequence_id));
      const mytrue_vllm::PredictedAppendResult fail_closed_prediction_before =
          fail_closed_runner.PredictAppendTokenSlot(fail_closed_sequence_id);

      mytrue_vllm::DecodeGraphBatchHostInput malformed_batch;
      malformed_batch.token_ids = {5};
      malformed_batch.positions = {fail_closed_prediction_before.query_position};
      malformed_batch.sequence_ids = {fail_closed_sequence_id};
      malformed_batch.kv_seq_lens = {fail_closed_prediction_before.kv_seq_len};
      malformed_batch.block_table_indptr = {
          0,
          static_cast<std::int32_t>(fail_closed_prediction_before.predicted_block_table.size())};
      malformed_batch.block_tables = fail_closed_prediction_before.predicted_block_table;
      malformed_batch.block_tables.push_back(123456);

      bool malformed_batch_threw = false;
      std::string malformed_batch_error;
      try {
        static_cast<void>(fail_closed_runner.RunDecodeGraphBatch(malformed_batch, nullptr));
      } catch (const std::runtime_error& ex) {
        malformed_batch_threw = true;
        malformed_batch_error = ex.what();
      }
      if (!malformed_batch_threw) {
        throw std::runtime_error(
            "decode graph batch should reject malformed block_table_indptr before mutating sequences");
      }
      if (malformed_batch_error.find("block table indptr") == std::string::npos &&
          malformed_batch_error.find("block_table_indptr") == std::string::npos) {
        throw std::runtime_error(
            "decode graph batch malformed block_table_indptr should surface a specific error");
      }

      const mytrue_vllm::PredictedAppendResult fail_closed_prediction_after =
          fail_closed_runner.PredictAppendTokenSlot(fail_closed_sequence_id);
      if (fail_closed_prediction_after.query_position !=
              fail_closed_prediction_before.query_position ||
          fail_closed_prediction_after.kv_seq_len !=
              fail_closed_prediction_before.kv_seq_len ||
          fail_closed_prediction_after.predicted_block_table !=
              fail_closed_prediction_before.predicted_block_table) {
        throw std::runtime_error(
            "decode graph batch malformed block_table_indptr should fail closed without advancing kv state");
      }

      fail_closed_runner.ReleaseSequence(fail_closed_sequence_id);
    }

    {
      mytrue_vllm::ModelRunner eager_graph_runner;
      eager_graph_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
      eager_graph_runner.Prepare(128, mytrue_vllm::KVCacheBackendType::kPaged);

      mytrue_vllm::ModelRunner streamed_graph_runner;
      streamed_graph_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
      streamed_graph_runner.Prepare(128, mytrue_vllm::KVCacheBackendType::kPaged);

      const std::int32_t eager_sequence_id = eager_graph_runner.CreateSequence();
      const std::int32_t streamed_sequence_id = streamed_graph_runner.CreateSequence();
      static_cast<void>(eager_graph_runner.RunPrefill({1, 2, 3}, eager_sequence_id));
      static_cast<void>(streamed_graph_runner.RunPrefill({1, 2, 3}, streamed_sequence_id));

      const mytrue_vllm::PredictedAppendResult eager_prediction =
          eager_graph_runner.PredictAppendTokenSlot(eager_sequence_id);
      const mytrue_vllm::PredictedAppendResult streamed_prediction =
          streamed_graph_runner.PredictAppendTokenSlot(streamed_sequence_id);
      const mytrue_vllm::OwnedDecodeAttentionMetadata eager_attention_metadata =
          mytrue_vllm::BuildOwnedDecodeAttentionMetadataFromBlockTable(
              eager_prediction.predicted_block_table,
              eager_prediction.query_position,
              eager_prediction.kv_seq_len);

      const mytrue_vllm::ModelStepOutput eager_output = eager_graph_runner.RunDecodeStep(
          5,
          eager_prediction.query_position,
          eager_attention_metadata.view(),
          eager_sequence_id);

      mytrue_vllm::DecodeGraphBatchHostInput streamed_batch;
      streamed_batch.token_ids = {5};
      streamed_batch.positions = {streamed_prediction.query_position};
      streamed_batch.sequence_ids = {streamed_sequence_id};
      streamed_batch.kv_seq_lens = {streamed_prediction.kv_seq_len};
      streamed_batch.block_table_indptr = {
          0,
          static_cast<std::int32_t>(streamed_prediction.predicted_block_table.size())};
      streamed_batch.block_tables = streamed_prediction.predicted_block_table;

      cudaStream_t nonblocking_stream = nullptr;
      MYTRUE_CUDA_CHECK(
          cudaStreamCreateWithFlags(&nonblocking_stream, cudaStreamNonBlocking));
      const std::vector<mytrue_vllm::ModelStepOutput> streamed_outputs =
          streamed_graph_runner.RunDecodeGraphBatch(streamed_batch, nonblocking_stream);
      MYTRUE_CUDA_CHECK(cudaStreamSynchronize(nonblocking_stream));
      MYTRUE_CUDA_CHECK(cudaStreamDestroy(nonblocking_stream));

      if (streamed_outputs.size() != 1) {
        throw std::runtime_error(
            "decode graph batch on a non-blocking stream should return one output");
      }
      const mytrue_vllm::ModelStepOutput& streamed_output = streamed_outputs.front();
      if (!streamed_output.has_actual_decode_metadata) {
        throw std::runtime_error(
            "decode graph batch on a non-blocking stream should preserve actual decode metadata");
      }
      if (streamed_output.argmax_token_id != eager_output.argmax_token_id ||
          streamed_output.kv_cache_seq_len != eager_output.kv_cache_seq_len ||
          streamed_output.kv_cache_logical_block_count !=
              eager_output.kv_cache_logical_block_count ||
          streamed_output.actual_decode_query_position !=
              eager_output.actual_decode_query_position ||
          streamed_output.actual_decode_kv_seq_len !=
              eager_output.actual_decode_kv_seq_len ||
          streamed_output.actual_decode_block_table !=
              eager_output.actual_decode_block_table) {
        throw std::runtime_error(
            "decode graph batch on a non-blocking stream should preserve eager decode outputs");
      }

      eager_graph_runner.ReleaseSequence(eager_sequence_id);
      streamed_graph_runner.ReleaseSequence(streamed_sequence_id);
    }

    runner.ReleaseSequence(sequence_id);
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
