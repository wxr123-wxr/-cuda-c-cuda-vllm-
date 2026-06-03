#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "memory/kv_cache_backend.h"
#include "runtime/model_runner.h"

namespace {

struct ScopedCudaStream {
  cudaStream_t stream = nullptr;

  ScopedCudaStream() { MYTRUE_CUDA_CHECK(cudaStreamCreate(&stream)); }

  ~ScopedCudaStream() {
    if (stream != nullptr) {
      cudaStreamDestroy(stream);
    }
  }

  ScopedCudaStream(const ScopedCudaStream&) = delete;
  ScopedCudaStream& operator=(const ScopedCudaStream&) = delete;
};

void AssertPrefillEquivalent(
    const mytrue_vllm::ModelStepOutput& actual,
    const mytrue_vllm::ModelStepOutput& expected) {
  if (actual.argmax_token_id != expected.argmax_token_id) {
    throw std::runtime_error("argmax token id should match");
  }
  if (actual.processed_tokens != expected.processed_tokens) {
    throw std::runtime_error("processed token count should match");
  }
  if (actual.kv_cache_seq_len != expected.kv_cache_seq_len) {
    throw std::runtime_error("kv cache seq len should match");
  }
  if (actual.kv_cache_logical_block_count != expected.kv_cache_logical_block_count) {
    throw std::runtime_error("logical block count should match");
  }
  if (actual.attention_backend != expected.attention_backend) {
    throw std::runtime_error("attention backend should match");
  }
  if (actual.has_actual_decode_metadata != expected.has_actual_decode_metadata) {
    throw std::runtime_error("actual decode metadata flag should match");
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

void AssertDecodeEquivalent(
    const mytrue_vllm::ModelStepOutput& actual,
    const mytrue_vllm::ModelStepOutput& expected,
    const char* label) {
  AssertPrefillEquivalent(actual, expected);
  if (actual.actual_decode_query_position != expected.actual_decode_query_position) {
    throw std::runtime_error(std::string(label) + " actual decode query position should match");
  }
  if (actual.actual_decode_kv_seq_len != expected.actual_decode_kv_seq_len) {
    throw std::runtime_error(std::string(label) + " actual decode kv seq len should match");
  }
  if (actual.actual_decode_block_table != expected.actual_decode_block_table) {
    throw std::runtime_error(std::string(label) + " actual decode block table should match");
  }
}

}  // namespace

int main() {
  try {
    mytrue_vllm::ModelRunner baseline_runner;
    baseline_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    baseline_runner.Prepare(128, mytrue_vllm::KVCacheBackendType::kPaged);

    mytrue_vllm::ModelRunner owned_runner;
    owned_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    owned_runner.Prepare(128, mytrue_vllm::KVCacheBackendType::kPaged);

    mytrue_vllm::ModelRunner external_runner;
    external_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    external_runner.Prepare(128, mytrue_vllm::KVCacheBackendType::kPaged);

    const std::vector<std::int32_t> prompt_token_ids{1, 2, 3, 4, 5};
    const std::int32_t baseline_sequence_id = baseline_runner.CreateSequence();
    const std::int32_t owned_sequence_id = owned_runner.CreateSequence();
    const std::int32_t external_sequence_id = external_runner.CreateSequence();

    const mytrue_vllm::ModelStepOutput baseline_prefill =
        baseline_runner.RunPrefill(prompt_token_ids, nullptr, baseline_sequence_id);
    const mytrue_vllm::ModelStepOutput owned_prefill =
        owned_runner.RunPrefill(prompt_token_ids, owned_sequence_id);

    ScopedCudaStream compute_stream;
    const mytrue_vllm::ModelStepOutput external_prefill = external_runner.RunPrefill(
        prompt_token_ids, compute_stream.stream, external_sequence_id);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(compute_stream.stream));

    const mytrue_vllm::FullPrefillExecutionTrace& baseline_trace =
        baseline_runner.last_full_prefill_trace();
    if (baseline_trace.used_staged_prefill_metadata) {
      throw std::runtime_error(
          "explicit null-stream baseline should stay on direct full-prefill path");
    }
    if (baseline_trace.metadata_transfer.metadata_bytes != 0 ||
        baseline_trace.metadata_transfer.metadata_copy_count != 0 ||
        baseline_trace.metadata_transfer.device_buffer_resized) {
      throw std::runtime_error("direct baseline should not report staged metadata transfer");
    }

    const mytrue_vllm::FullPrefillExecutionTrace& owned_trace =
        owned_runner.last_full_prefill_trace();
    if (!owned_trace.used_staged_prefill_metadata) {
      throw std::runtime_error("default owned full prefill should use staged prefill metadata");
    }
    if (owned_trace.staged_entry_count != 1) {
      throw std::runtime_error("owned full prefill should materialize exactly one staged entry");
    }
    if (owned_trace.request_slot != 0) {
      throw std::runtime_error("owned full prefill should use request slot zero");
    }
    if (owned_trace.sequence_id != owned_sequence_id) {
      throw std::runtime_error("owned full prefill staged sequence id should match");
    }
    if (owned_trace.chunk_start != 0 ||
        owned_trace.chunk_end != static_cast<std::int32_t>(prompt_token_ids.size())) {
      throw std::runtime_error("owned full prefill staged span should cover the whole prompt");
    }
    if (owned_trace.metadata_transfer.metadata_bytes != 4 * sizeof(std::int32_t)) {
      throw std::runtime_error("owned full prefill should stage four int32 metadata arrays");
    }
    if (owned_trace.metadata_transfer.metadata_copy_count != 4) {
      throw std::runtime_error("owned full prefill should copy four metadata arrays");
    }
    if (!owned_trace.metadata_transfer.device_buffer_resized) {
      throw std::runtime_error(
          "first owned full prefill should grow the metadata arena buffers");
    }

    const mytrue_vllm::FullPrefillExecutionTrace& external_trace =
        external_runner.last_full_prefill_trace();
    if (external_trace.used_staged_prefill_metadata) {
      throw std::runtime_error(
          "explicit external-stream full prefill should stay on direct path");
    }
    if (external_trace.metadata_transfer.metadata_bytes != 0 ||
        external_trace.metadata_transfer.metadata_copy_count != 0 ||
        external_trace.metadata_transfer.device_buffer_resized) {
      throw std::runtime_error(
          "explicit external-stream path should not report staged metadata transfer");
    }

    mytrue_vllm::ModelRunner trace_reset_runner;
    trace_reset_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    trace_reset_runner.Prepare(128, mytrue_vllm::KVCacheBackendType::kPaged);
    const std::int32_t trace_owned_sequence_id = trace_reset_runner.CreateSequence();
    const std::int32_t trace_direct_sequence_id = trace_reset_runner.CreateSequence();
    const std::int32_t trace_second_owned_sequence_id = trace_reset_runner.CreateSequence();

    (void)trace_reset_runner.RunPrefill(prompt_token_ids, trace_owned_sequence_id);
    const mytrue_vllm::FullPrefillExecutionTrace& trace_after_owned =
        trace_reset_runner.last_full_prefill_trace();
    if (!trace_after_owned.used_staged_prefill_metadata) {
      throw std::runtime_error("owned trace reset baseline should start on staged path");
    }

    const std::vector<std::int32_t> shorter_prompt_token_ids{7, 8, 9};
    (void)trace_reset_runner.RunPrefill(
        shorter_prompt_token_ids,
        nullptr,
        trace_direct_sequence_id);
    const mytrue_vllm::FullPrefillExecutionTrace& trace_after_direct =
        trace_reset_runner.last_full_prefill_trace();
    if (trace_after_direct.used_staged_prefill_metadata) {
      throw std::runtime_error("direct-path full prefill should clear staged trace state");
    }
    if (trace_after_direct.metadata_transfer.metadata_bytes != 0 ||
        trace_after_direct.metadata_transfer.metadata_copy_count != 0 ||
        trace_after_direct.metadata_transfer.device_buffer_resized ||
        trace_after_direct.staged_entry_count != 0 ||
        trace_after_direct.request_slot != -1 ||
        trace_after_direct.sequence_id != -1 ||
        trace_after_direct.chunk_start != 0 ||
        trace_after_direct.chunk_end != 0) {
      throw std::runtime_error("direct-path full prefill should reset trace fields to defaults");
    }

    (void)trace_reset_runner.RunPrefill(shorter_prompt_token_ids, trace_second_owned_sequence_id);
    const mytrue_vllm::FullPrefillExecutionTrace& trace_after_second_owned =
        trace_reset_runner.last_full_prefill_trace();
    if (!trace_after_second_owned.used_staged_prefill_metadata) {
      throw std::runtime_error("second owned full prefill should restore staged trace state");
    }
    if (trace_after_second_owned.sequence_id != trace_second_owned_sequence_id ||
        trace_after_second_owned.request_slot != 0 ||
        trace_after_second_owned.chunk_start != 0 ||
        trace_after_second_owned.chunk_end !=
            static_cast<std::int32_t>(shorter_prompt_token_ids.size())) {
      throw std::runtime_error("second owned full prefill should overwrite trace fields");
    }

    trace_reset_runner.ReleaseSequence(trace_owned_sequence_id);
    trace_reset_runner.ReleaseSequence(trace_direct_sequence_id);
    trace_reset_runner.ReleaseSequence(trace_second_owned_sequence_id);

    mytrue_vllm::ModelRunner failure_trace_runner;
    failure_trace_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    failure_trace_runner.Prepare(128, mytrue_vllm::KVCacheBackendType::kPaged);
    const std::int32_t failure_sequence_id = failure_trace_runner.CreateSequence();
    const std::int32_t recovery_sequence_id = failure_trace_runner.CreateSequence();

    (void)failure_trace_runner.RunPrefill(prompt_token_ids, failure_sequence_id);

    bool saw_non_empty_sequence_error = false;
    try {
      (void)failure_trace_runner.RunPrefill(prompt_token_ids, failure_sequence_id);
    } catch (const std::exception& ex) {
      saw_non_empty_sequence_error =
          std::string(ex.what()).find("paged sequence is not empty for prefill") !=
          std::string::npos;
    }
    if (!saw_non_empty_sequence_error) {
      throw std::runtime_error(
          "repeated owned full prefill should fail on a non-empty paged sequence");
    }

    const mytrue_vllm::FullPrefillExecutionTrace& failure_trace =
        failure_trace_runner.last_full_prefill_trace();
    if (failure_trace.used_staged_prefill_metadata ||
        failure_trace.metadata_transfer.metadata_bytes != 0 ||
        failure_trace.metadata_transfer.metadata_copy_count != 0 ||
        failure_trace.metadata_transfer.device_buffer_resized ||
        failure_trace.staged_entry_count != 0 ||
        failure_trace.request_slot != -1 ||
        failure_trace.sequence_id != -1 ||
        failure_trace.chunk_start != 0 ||
        failure_trace.chunk_end != 0) {
      throw std::runtime_error(
          "failed owned full prefill should not publish partial staged trace state");
    }

    (void)failure_trace_runner.RunPrefill(shorter_prompt_token_ids, recovery_sequence_id);
    const mytrue_vllm::FullPrefillExecutionTrace& recovery_trace =
        failure_trace_runner.last_full_prefill_trace();
    if (!recovery_trace.used_staged_prefill_metadata ||
        recovery_trace.sequence_id != recovery_sequence_id ||
        recovery_trace.chunk_end != static_cast<std::int32_t>(shorter_prompt_token_ids.size())) {
      throw std::runtime_error(
          "runner should remain reusable after a failed owned full prefill");
    }

    failure_trace_runner.ReleaseSequence(failure_sequence_id);
    failure_trace_runner.ReleaseSequence(recovery_sequence_id);

    mytrue_vllm::ModelRunner full_graph_baseline_runner;
    full_graph_baseline_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    full_graph_baseline_runner.Prepare(128, mytrue_vllm::KVCacheBackendType::kPaged);

    mytrue_vllm::ModelRunner full_graph_runner;
    full_graph_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    full_graph_runner.Prepare(128, mytrue_vllm::KVCacheBackendType::kPaged);

    const std::vector<std::int32_t> full_graph_prompt_a{1, 2, 3, 4};
    const std::vector<std::int32_t> full_graph_prompt_b{6, 7, 8, 9};
    const std::int32_t full_graph_baseline_seq_a =
        full_graph_baseline_runner.CreateSequence();
    const std::int32_t full_graph_baseline_seq_b =
        full_graph_baseline_runner.CreateSequence();
    const std::int32_t full_graph_seq_a = full_graph_runner.CreateSequence();
    const std::int32_t full_graph_seq_b = full_graph_runner.CreateSequence();

    const mytrue_vllm::ModelStepOutput full_graph_baseline_output_a =
        full_graph_baseline_runner.RunPrefillChunk(
            full_graph_prompt_a,
            0,
            static_cast<std::int32_t>(full_graph_prompt_a.size()),
            full_graph_baseline_seq_a);
    const mytrue_vllm::ModelStepOutput full_graph_baseline_output_b =
        full_graph_baseline_runner.RunPrefillChunk(
            full_graph_prompt_b,
            0,
            static_cast<std::int32_t>(full_graph_prompt_b.size()),
            full_graph_baseline_seq_b);

    ScopedCudaStream full_graph_stream;
    mytrue_vllm::PrefillGraphBatchHostInput full_host_input;
    full_host_input.token_ids = {1, 2, 3, 4, 6, 7, 8, 9};
    full_host_input.token_positions = {0, 1, 2, 3, 0, 1, 2, 3};
    full_host_input.entry_indptr = {0, 4, 8};
    full_host_input.request_slots = {0, 1};
    full_host_input.sequence_ids = {full_graph_seq_a, full_graph_seq_b};
    full_host_input.chunk_starts = {0, 0};
    full_host_input.chunk_ends = {4, 4};

    const std::vector<mytrue_vllm::ModelStepOutput> full_graph_outputs =
        full_graph_runner.RunPrefillGraphBatch(full_host_input, full_graph_stream.stream);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(full_graph_stream.stream));
    if (full_graph_outputs.size() != 2) {
      throw std::runtime_error("prefill graph batch should return one output per entry");
    }

    AssertDecodeEquivalent(
        full_graph_outputs[0], full_graph_baseline_output_a, "full prefill graph output a");
    AssertDecodeEquivalent(
        full_graph_outputs[1], full_graph_baseline_output_b, "full prefill graph output b");

    const mytrue_vllm::PredictedAppendResult full_graph_baseline_prediction_a =
        full_graph_baseline_runner.PredictAppendTokenSlot(full_graph_baseline_seq_a);
    const mytrue_vllm::PredictedAppendResult full_graph_baseline_prediction_b =
        full_graph_baseline_runner.PredictAppendTokenSlot(full_graph_baseline_seq_b);
    const mytrue_vllm::PredictedAppendResult full_graph_prediction_a =
        full_graph_runner.PredictAppendTokenSlot(full_graph_seq_a);
    const mytrue_vllm::PredictedAppendResult full_graph_prediction_b =
        full_graph_runner.PredictAppendTokenSlot(full_graph_seq_b);
    AssertPredictionEquivalent(
        full_graph_prediction_a,
        full_graph_baseline_prediction_a,
        "full prefill graph prediction a");
    AssertPredictionEquivalent(
        full_graph_prediction_b,
        full_graph_baseline_prediction_b,
        "full prefill graph prediction b");

    full_graph_baseline_runner.ReleaseSequence(full_graph_baseline_seq_a);
    full_graph_baseline_runner.ReleaseSequence(full_graph_baseline_seq_b);
    full_graph_runner.ReleaseSequence(full_graph_seq_a);
    full_graph_runner.ReleaseSequence(full_graph_seq_b);

    mytrue_vllm::ModelRunner non_paged_graph_runner;
    non_paged_graph_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    non_paged_graph_runner.Prepare(128, mytrue_vllm::KVCacheBackendType::kContinuous);

    mytrue_vllm::PrefillGraphBatchHostInput non_paged_host_input;
    non_paged_host_input.token_ids = {1, 2, 3};
    non_paged_host_input.token_positions = {0, 1, 2};
    non_paged_host_input.entry_indptr = {0, 3};
    non_paged_host_input.request_slots = {0};
    non_paged_host_input.sequence_ids = {0};
    non_paged_host_input.chunk_starts = {0};
    non_paged_host_input.chunk_ends = {3};

    bool saw_non_paged_graph_error = false;
    try {
      (void)non_paged_graph_runner.RunPrefillGraphBatch(non_paged_host_input, nullptr);
    } catch (const std::exception& ex) {
      saw_non_paged_graph_error =
          std::string(ex.what()).find("prefill graph batch requires a paged kv cache backend") !=
          std::string::npos;
    }
    if (!saw_non_paged_graph_error) {
      throw std::runtime_error(
          "prefill graph batch should reject non-paged kv cache backends");
    }

    mytrue_vllm::ModelRunner duplicate_sequence_runner;
    duplicate_sequence_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    duplicate_sequence_runner.Prepare(128, mytrue_vllm::KVCacheBackendType::kPaged);
    const std::int32_t duplicate_sequence_id = duplicate_sequence_runner.CreateSequence();

    mytrue_vllm::PrefillGraphBatchHostInput duplicate_sequence_host_input;
    duplicate_sequence_host_input.token_ids = {1, 2, 3, 4};
    duplicate_sequence_host_input.token_positions = {0, 1, 2, 3};
    duplicate_sequence_host_input.entry_indptr = {0, 2, 4};
    duplicate_sequence_host_input.request_slots = {0, 1};
    duplicate_sequence_host_input.sequence_ids = {duplicate_sequence_id, duplicate_sequence_id};
    duplicate_sequence_host_input.chunk_starts = {0, 2};
    duplicate_sequence_host_input.chunk_ends = {2, 4};

    const mytrue_vllm::PredictedAppendResult duplicate_sequence_prediction_before =
        duplicate_sequence_runner.PredictAppendTokenSlot(duplicate_sequence_id);
    bool saw_duplicate_sequence_error = false;
    try {
      (void)duplicate_sequence_runner.RunPrefillGraphBatch(
          duplicate_sequence_host_input, nullptr);
    } catch (const std::exception& ex) {
      saw_duplicate_sequence_error =
          std::string(ex.what()).find("duplicate sequence ids") != std::string::npos;
    }
    if (!saw_duplicate_sequence_error) {
      throw std::runtime_error(
          "prefill graph batch should reject duplicate sequence ids");
    }
    const mytrue_vllm::PredictedAppendResult duplicate_sequence_prediction_after =
        duplicate_sequence_runner.PredictAppendTokenSlot(duplicate_sequence_id);
    AssertPredictionEquivalent(
        duplicate_sequence_prediction_after,
        duplicate_sequence_prediction_before,
        "duplicate sequence rejection");
    duplicate_sequence_runner.ReleaseSequence(duplicate_sequence_id);

    mytrue_vllm::ModelRunner fail_closed_graph_runner;
    fail_closed_graph_runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    fail_closed_graph_runner.Prepare(128, mytrue_vllm::KVCacheBackendType::kPaged);
    const std::int32_t fail_closed_seq_a = fail_closed_graph_runner.CreateSequence();
    const std::int32_t fail_closed_seq_b = fail_closed_graph_runner.CreateSequence();

    mytrue_vllm::PrefillGraphBatchHostInput fail_closed_host_input;
    fail_closed_host_input.token_ids = {1, 2, 3, 4, 6, 7};
    fail_closed_host_input.token_positions = {0, 1, 2, 3, 2, 3};
    fail_closed_host_input.entry_indptr = {0, 4, 6};
    fail_closed_host_input.request_slots = {0, 1};
    fail_closed_host_input.sequence_ids = {fail_closed_seq_a, fail_closed_seq_b};
    fail_closed_host_input.chunk_starts = {0, 2};
    fail_closed_host_input.chunk_ends = {4, 4};

    const mytrue_vllm::PredictedAppendResult fail_closed_prediction_before =
        fail_closed_graph_runner.PredictAppendTokenSlot(fail_closed_seq_a);
    bool saw_fail_closed_error = false;
    try {
      (void)fail_closed_graph_runner.RunPrefillGraphBatch(fail_closed_host_input, nullptr);
    } catch (const std::exception& ex) {
      saw_fail_closed_error =
          std::string(ex.what()).find("kv cache is not ready for paged chunk prefill") !=
          std::string::npos;
    }
    if (!saw_fail_closed_error) {
      throw std::runtime_error(
          "prefill graph batch should surface invalid later-entry chunk state");
    }
    const mytrue_vllm::PredictedAppendResult fail_closed_prediction_after =
        fail_closed_graph_runner.PredictAppendTokenSlot(fail_closed_seq_a);
    AssertPredictionEquivalent(
        fail_closed_prediction_after,
        fail_closed_prediction_before,
        "prefill graph batch fail-closed state");
    if (!fail_closed_graph_runner.SequencePhysicalBlocks(fail_closed_seq_a).empty()) {
      throw std::runtime_error(
          "prefill graph batch should not commit earlier entries after a later failure");
    }
    fail_closed_graph_runner.ReleaseSequence(fail_closed_seq_a);
    fail_closed_graph_runner.ReleaseSequence(fail_closed_seq_b);

    AssertPrefillEquivalent(owned_prefill, baseline_prefill);
    AssertPrefillEquivalent(external_prefill, baseline_prefill);
    if (baseline_runner.SequencePhysicalBlocks(baseline_sequence_id) !=
        owned_runner.SequencePhysicalBlocks(owned_sequence_id)) {
      throw std::runtime_error("owned full prefill should preserve paged block layout");
    }
    if (baseline_runner.SequencePhysicalBlocks(baseline_sequence_id) !=
        external_runner.SequencePhysicalBlocks(external_sequence_id)) {
      throw std::runtime_error("external full prefill should preserve paged block layout");
    }

    const mytrue_vllm::PredictedAppendResult baseline_prediction =
        baseline_runner.PredictAppendTokenSlot(baseline_sequence_id);
    const mytrue_vllm::PredictedAppendResult owned_prediction =
        owned_runner.PredictAppendTokenSlot(owned_sequence_id);
    const mytrue_vllm::PredictedAppendResult external_prediction =
        external_runner.PredictAppendTokenSlot(external_sequence_id);
    AssertPredictionEquivalent(
        owned_prediction, baseline_prediction, "owned post-prefill prediction");
    AssertPredictionEquivalent(
        external_prediction, baseline_prediction, "external post-prefill prediction");

    const mytrue_vllm::OwnedDecodeAttentionMetadata baseline_attention =
        mytrue_vllm::BuildOwnedDecodeAttentionMetadataFromBlockTable(
            baseline_prediction.predicted_block_table,
            baseline_prediction.query_position,
            baseline_prediction.kv_seq_len);
    const mytrue_vllm::OwnedDecodeAttentionMetadata owned_attention =
        mytrue_vllm::BuildOwnedDecodeAttentionMetadataFromBlockTable(
            owned_prediction.predicted_block_table,
            owned_prediction.query_position,
            owned_prediction.kv_seq_len);
    const mytrue_vllm::OwnedDecodeAttentionMetadata external_attention =
        mytrue_vllm::BuildOwnedDecodeAttentionMetadataFromBlockTable(
            external_prediction.predicted_block_table,
            external_prediction.query_position,
            external_prediction.kv_seq_len);

    const mytrue_vllm::ModelStepOutput baseline_decode = baseline_runner.RunDecodeStep(
        baseline_prefill.argmax_token_id,
        baseline_prediction.query_position,
        baseline_attention.view(),
        nullptr,
        baseline_sequence_id);
    const mytrue_vllm::ModelStepOutput owned_decode = owned_runner.RunDecodeStep(
        owned_prefill.argmax_token_id,
        owned_prediction.query_position,
        owned_attention.view(),
        owned_sequence_id);
    const mytrue_vllm::ModelStepOutput external_decode = external_runner.RunDecodeStep(
        external_prefill.argmax_token_id,
        external_prediction.query_position,
        external_attention.view(),
        compute_stream.stream,
        external_sequence_id);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(compute_stream.stream));

    AssertDecodeEquivalent(owned_decode, baseline_decode, "owned decode");
    AssertDecodeEquivalent(external_decode, baseline_decode, "external decode");
    if (baseline_decode.actual_decode_block_table != baseline_prediction.predicted_block_table) {
      throw std::runtime_error("baseline decode should preserve predicted block table");
    }
    if (owned_decode.actual_decode_block_table != owned_prediction.predicted_block_table) {
      throw std::runtime_error("owned decode should preserve predicted block table");
    }
    if (external_decode.actual_decode_block_table != external_prediction.predicted_block_table) {
      throw std::runtime_error("external decode should preserve predicted block table");
    }

    baseline_runner.ReleaseSequence(baseline_sequence_id);
    owned_runner.ReleaseSequence(owned_sequence_id);
    external_runner.ReleaseSequence(external_sequence_id);
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
