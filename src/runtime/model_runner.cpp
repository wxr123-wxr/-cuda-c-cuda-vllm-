#include "runtime/model_runner.h"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <unordered_set>
#include <utility>

#include "common/cuda_utils.h"
#include "memory/paged_kv_cache.h"
#include "model/llama_model.h"
#include "model/model_config.h"
#include "model/qwen_model.h"
#include "runtime/staged_prefill_metadata.h"

namespace mytrue_vllm {

namespace {

void BestEffortSynchronize(cudaStream_t stream) noexcept {
  if (stream != nullptr) {
    static_cast<void>(cudaStreamSynchronize(stream));
  }
}

std::vector<std::int32_t> CopyDeviceIntBufferToHost(
    const DeviceBuffer& buffer,
    std::size_t count) {
  std::vector<std::int32_t> host_values(count, -1);
  if (count == 0) {
    return host_values;
  }
  buffer.CopyToHost(host_values.data(), count * sizeof(std::int32_t));
  return host_values;
}

void ValidatePackedPrefillGroupInput(
    const PackedPrefillGroupExecutionInput& group_input) {
  if (group_input.segments.empty()) {
    throw std::runtime_error("packed prefill group must contain at least one segment");
  }
  if (group_input.token_ids.size() != group_input.token_positions.size()) {
    throw std::runtime_error(
        "packed prefill group token ids and positions must stay aligned");
  }

  std::size_t expected_token_count = 0;
  for (const PackedPrefillSegmentExecutionInput& segment : group_input.segments) {
    if (segment.request_slot < 0) {
      throw std::runtime_error("packed prefill segment request slot must be non-negative");
    }
    if (segment.sequence_id < 0) {
      throw std::runtime_error("packed prefill segment sequence id must be non-negative");
    }
    if (segment.chunk_start < 0 || segment.chunk_end <= segment.chunk_start) {
      throw std::runtime_error(
          "packed prefill segment chunk span must be positive and non-empty");
    }
    expected_token_count += static_cast<std::size_t>(
        segment.chunk_end - segment.chunk_start);
  }
  if (group_input.token_ids.size() != expected_token_count) {
    throw std::runtime_error(
        "packed prefill group token count must match covered segment chunk spans");
  }
}

void ValidatePrefillGraphBatchHostInput(const PrefillGraphBatchHostInput& host_input) {
  if (host_input.entry_indptr.size() < 2) {
    throw std::runtime_error("prefill graph batch must contain at least one entry");
  }
  if (host_input.token_ids.size() != host_input.token_positions.size()) {
    throw std::runtime_error(
        "prefill graph batch token ids and positions must stay aligned");
  }
  if (host_input.entry_indptr.front() != 0) {
    throw std::runtime_error("prefill graph batch entry_indptr must start at zero");
  }
  if (static_cast<std::size_t>(host_input.entry_indptr.back()) != host_input.token_ids.size()) {
    throw std::runtime_error(
        "prefill graph batch entry_indptr must terminate at token_ids size");
  }

  const std::size_t entry_count = host_input.entry_indptr.size() - 1;
  if (host_input.request_slots.size() != entry_count ||
      host_input.sequence_ids.size() != entry_count ||
      host_input.chunk_starts.size() != entry_count ||
      host_input.chunk_ends.size() != entry_count) {
    throw std::runtime_error(
        "prefill graph batch entry metadata vectors must stay entry-aligned");
  }

  std::unordered_set<std::int32_t> seen_sequence_ids;
  for (std::size_t entry_idx = 1; entry_idx < host_input.entry_indptr.size(); ++entry_idx) {
    if (host_input.entry_indptr[entry_idx - 1] > host_input.entry_indptr[entry_idx]) {
      throw std::runtime_error("prefill graph batch entry_indptr must be non-decreasing");
    }
  }

  for (std::size_t entry_idx = 0; entry_idx < entry_count; ++entry_idx) {
    if (host_input.request_slots[entry_idx] < 0) {
      throw std::runtime_error("prefill graph batch request slots must be non-negative");
    }
    if (host_input.sequence_ids[entry_idx] < 0) {
      throw std::runtime_error("prefill graph batch sequence ids must be non-negative");
    }
    if (!seen_sequence_ids.insert(host_input.sequence_ids[entry_idx]).second) {
      throw std::runtime_error("prefill graph batch does not allow duplicate sequence ids");
    }
    if (host_input.chunk_starts[entry_idx] < 0 ||
        host_input.chunk_ends[entry_idx] <= host_input.chunk_starts[entry_idx]) {
      throw std::runtime_error(
          "prefill graph batch chunk spans must be positive and non-empty");
    }

    const std::int32_t token_begin = host_input.entry_indptr[entry_idx];
    const std::int32_t token_end = host_input.entry_indptr[entry_idx + 1];
    if (token_begin < 0 || token_end < token_begin ||
        static_cast<std::size_t>(token_end) > host_input.token_ids.size()) {
      throw std::runtime_error("prefill graph batch token span is out of bounds");
    }
    if (token_end - token_begin !=
        host_input.chunk_ends[entry_idx] - host_input.chunk_starts[entry_idx]) {
      throw std::runtime_error(
          "prefill graph batch token spans must match chunk lengths");
    }
    for (std::int32_t token_idx = token_begin; token_idx < token_end; ++token_idx) {
      const std::int32_t expected_position =
          host_input.chunk_starts[entry_idx] + (token_idx - token_begin);
      if (host_input.token_positions[static_cast<std::size_t>(token_idx)] != expected_position) {
        throw std::runtime_error(
            "prefill graph batch token positions must match chunk spans");
      }
    }
  }
}

void ValidateDecodeGraphBatchHostInput(const DecodeGraphBatchHostInput& host_input) {
  const std::size_t batch_size = host_input.token_ids.size();
  if (host_input.positions.size() != batch_size ||
      host_input.sequence_ids.size() != batch_size ||
      host_input.kv_seq_lens.size() != batch_size) {
    throw std::runtime_error("decode graph host input vectors must stay batch-aligned");
  }
  if (host_input.block_table_indptr.size() != batch_size + 1) {
    throw std::runtime_error("decode graph block_table_indptr must be batch_size + 1");
  }
  if (host_input.block_table_indptr.empty() || host_input.block_table_indptr.front() != 0) {
    throw std::runtime_error("decode graph block_table_indptr must start at zero");
  }
  for (std::size_t idx = 1; idx < host_input.block_table_indptr.size(); ++idx) {
    if (host_input.block_table_indptr[idx - 1] > host_input.block_table_indptr[idx]) {
      throw std::runtime_error("decode graph block_table_indptr must be non-decreasing");
    }
  }
  if (static_cast<std::size_t>(host_input.block_table_indptr.back()) !=
      host_input.block_tables.size()) {
    throw std::runtime_error("decode graph block table indptr must end at block_tables size");
  }
  std::unordered_set<std::int32_t> seen_sequence_ids;
  for (const std::int32_t sequence_id : host_input.sequence_ids) {
    if (sequence_id < 0) {
      throw std::runtime_error("decode graph batch requires valid sequence ids");
    }
    if (!seen_sequence_ids.insert(sequence_id).second) {
      throw std::runtime_error("decode graph batch does not allow duplicate sequence ids");
    }
  }
}

std::int32_t LogicalBlockCountForSeqLen(
    std::int32_t seq_len,
    std::int32_t block_tokens) {
  if (seq_len <= 0) {
    return 0;
  }
  return 1 + ((seq_len - 1) / block_tokens);
}

void ValidatePrefillGraphBatchExecutionState(
    const PrefillGraphBatchHostInput& host_input,
    const PagedKVCache& paged_cache) {
  std::int32_t remaining_free_blocks = paged_cache.free_block_count();

  for (std::size_t entry_idx = 0; entry_idx + 1 < host_input.entry_indptr.size(); ++entry_idx) {
    const std::int32_t sequence_id = host_input.sequence_ids[entry_idx];
    const std::int32_t chunk_start = host_input.chunk_starts[entry_idx];
    const std::int32_t chunk_end = host_input.chunk_ends[entry_idx];
    const std::int32_t current_seq_len = paged_cache.SequenceSeqLen(sequence_id);

    if (current_seq_len != chunk_start || chunk_end > paged_cache.max_seq_len()) {
      throw std::runtime_error("kv cache is not ready for paged chunk prefill");
    }

    const std::int32_t current_block_count = paged_cache.LogicalBlockCount(sequence_id);
    const std::int32_t final_block_count =
        LogicalBlockCountForSeqLen(chunk_end, paged_cache.block_tokens());
    const std::int32_t additional_block_count = final_block_count - current_block_count;
    if (additional_block_count > remaining_free_blocks) {
      throw std::runtime_error(
          "prefill graph batch would exceed available paged kv cache blocks");
    }
    remaining_free_blocks -= additional_block_count;
  }
}

struct ValidatedPackedPrefillSegment {
  PackedPrefillSegmentExecutionInput input;
  std::size_t token_begin = 0;
  std::size_t token_count = 0;
};

std::unique_ptr<CausalLMModel> CreateModelForFamily(
    const ModelFamily family,
    const std::string& model_dir) {
  std::unique_ptr<CausalLMModel> model;
  switch (family) {
    case ModelFamily::kQwen:
      model = std::make_unique<QwenModel>();
      break;
    case ModelFamily::kLlama:
      model = std::make_unique<LlamaModel>();
      break;
    case ModelFamily::kUnknown:
      throw std::runtime_error(
          "ModelRunner::Load does not support model family 'unknown'");
  }

  model->Load(model_dir);
  return model;
}

}  // namespace

ModelRunner::ModelRunner() {
  try {
    MYTRUE_CUDA_CHECK(cudaStreamCreate(&metadata_stream_));
    MYTRUE_CUDA_CHECK(cudaStreamCreate(&compute_stream_));
    MYTRUE_CUDA_CHECK(
        cudaEventCreateWithFlags(&metadata_ready_event_, cudaEventDisableTiming));
  } catch (...) {
    if (metadata_ready_event_ != nullptr) {
      cudaEventDestroy(metadata_ready_event_);
      metadata_ready_event_ = nullptr;
    }
    if (compute_stream_ != nullptr) {
      cudaStreamDestroy(compute_stream_);
      compute_stream_ = nullptr;
    }
    if (metadata_stream_ != nullptr) {
      cudaStreamDestroy(metadata_stream_);
      metadata_stream_ = nullptr;
    }
    throw;
  }
}

ModelRunner::~ModelRunner() {
  if (metadata_ready_event_ != nullptr) {
    cudaEventDestroy(metadata_ready_event_);
  }
  if (compute_stream_ != nullptr) {
    cudaStreamDestroy(compute_stream_);
  }
  if (metadata_stream_ != nullptr) {
    cudaStreamDestroy(metadata_stream_);
  }
}

void ModelRunner::ResetFullPrefillTrace() {
  last_full_prefill_trace_ = {};
}

void ModelRunner::RecoverOwnedPrefillFailureNoThrow() noexcept {
  BestEffortSynchronize(compute_stream_);
  BestEffortSynchronize(metadata_stream_);
  static_cast<void>(cudaGetLastError());
  metadata_arena_ = ExecutionMetadataArena{};
  ResetFullPrefillTrace();
}

ModelStepOutput ModelRunner::RunPrefillDirect(
    const std::vector<std::int32_t>& prompt_token_ids,
    cudaStream_t compute_stream,
    std::int32_t sequence_id) {
  return GetModel().ForwardPrefillArgmax(
      prompt_token_ids,
      GetKVCacheBackend(),
      compute_stream,
      sequence_id);
}

ModelStepOutput ModelRunner::RunPrefillChunkDirect(
    const std::vector<std::int32_t>& prompt_token_ids,
    std::int32_t start,
    std::int32_t end,
    cudaStream_t compute_stream,
    std::int32_t sequence_id) {
  return GetModel().ForwardPrefillChunkArgmax(
      prompt_token_ids,
      start,
      end,
      GetKVCacheBackend(),
      compute_stream,
      sequence_id);
}

void ModelRunner::Load(const std::string& model_dir) {
  const ModelConfig config = LoadModelConfig(model_dir + "/config.json");
  model_ = CreateModelForFamily(config.family, model_dir);
}

void ModelRunner::Prepare(
    std::int32_t max_seq_len,
    KVCacheBackendType backend_type) {
  current_backend_type_ = backend_type;
  if (backend_type == KVCacheBackendType::kContinuous) {
    auto continuous_cache = std::make_unique<ContinuousKVCache>();
    continuous_cache->Allocate(GetModel().config(), max_seq_len);
    kv_cache_ = std::move(continuous_cache);
    return;
  }

  if (backend_type == KVCacheBackendType::kPaged) {
    auto paged_cache = std::make_unique<PagedKVCache>();
    paged_cache->Allocate(GetModel().config(), max_seq_len);
    kv_cache_ = std::move(paged_cache);
    return;
  }

  throw std::runtime_error("unsupported kv cache backend type");
}

ModelStepOutput ModelRunner::RunPrefill(
    const std::vector<std::int32_t>& prompt_token_ids,
    std::int32_t sequence_id) {
  ResetFullPrefillTrace();

  if (dynamic_cast<PagedKVCache*>(&GetKVCacheBackend()) == nullptr) {
    return RunPrefillDirect(prompt_token_ids, compute_stream_, sequence_id);
  }
  if (sequence_id < 0) {
    throw std::runtime_error(
        "owned staged full prefill requires a valid paged sequence id");
  }

  try {
    FullPrefillExecutionTrace trace;
    const SingleFullPrefillExecutionContext context =
        BuildSingleFullPrefillExecutionContext(prompt_token_ids, sequence_id, 0);
    trace.metadata_transfer = metadata_arena_.Stage(context, metadata_stream_);

    MYTRUE_CUDA_CHECK(cudaEventRecord(metadata_ready_event_, metadata_stream_));
    MYTRUE_CUDA_CHECK(
        cudaStreamWaitEvent(compute_stream_, metadata_ready_event_, 0));

    const StagedPrefillExecutionMetadataBatch staged_batch =
        MaterializeStagedPrefillMetadata(
            metadata_arena_.prefill_view(),
            1,
            compute_stream_);
    if (staged_batch.entries.size() != 1) {
      throw std::runtime_error(
          "owned staged full prefill should materialize exactly one entry");
    }

    const StagedPrefillExecutionMetadataEntry& staged = staged_batch.entries[0];
    if (staged.request_slot != context.request_slot ||
        staged.sequence_id != context.sequence_id ||
        staged.chunk_start != context.chunk_start ||
        staged.chunk_end != context.chunk_end) {
      throw std::runtime_error(
          "materialized staged full prefill entry does not match the built context");
    }

    trace.used_staged_prefill_metadata = true;
    trace.staged_entry_count = 1;
    trace.request_slot = staged.request_slot;
    trace.sequence_id = staged.sequence_id;
    trace.chunk_start = staged.chunk_start;
    trace.chunk_end = staged.chunk_end;

    ModelStepOutput output =
        RunPrefillDirect(prompt_token_ids, compute_stream_, sequence_id);
    last_full_prefill_trace_ = trace;
    return output;
  } catch (...) {
    RecoverOwnedPrefillFailureNoThrow();
    throw;
  }
}

ModelStepOutput ModelRunner::RunPrefill(
    const std::vector<std::int32_t>& prompt_token_ids,
    cudaStream_t compute_stream,
    std::int32_t sequence_id) {
  ResetFullPrefillTrace();
  return RunPrefillDirect(prompt_token_ids, compute_stream, sequence_id);
}

void ModelRunner::SetPackedPrefillExecutionMode(PackedPrefillExecutionMode mode) {
  packed_prefill_execution_mode_ = mode;
}

void ModelRunner::SetPackedPrefillCudaKernelMode(PackedPrefillCudaKernelMode mode) {
  packed_prefill_cuda_kernel_mode_ = mode;
}

void ModelRunner::EnsureDecodeGraphTestBuffersCapacity(
    const DecodeGraphBatchHostInput& host_input) {
  const std::size_t batch_size = host_input.token_ids.size();
  decode_graph_test_buffers_.token_ids.ReserveBytes(
      host_input.token_ids.size() * sizeof(std::int32_t));
  decode_graph_test_buffers_.positions.ReserveBytes(
      host_input.positions.size() * sizeof(std::int32_t));
  decode_graph_test_buffers_.sequence_ids.ReserveBytes(
      host_input.sequence_ids.size() * sizeof(std::int32_t));
  decode_graph_test_buffers_.kv_seq_lens.ReserveBytes(
      host_input.kv_seq_lens.size() * sizeof(std::int32_t));
  decode_graph_test_buffers_.logical_block_counts.ReserveBytes(
      batch_size * sizeof(std::int32_t));
  decode_graph_test_buffers_.block_tables.ReserveBytes(
      host_input.block_tables.size() * sizeof(std::int32_t));
  decode_graph_test_buffers_.argmax_token_ids.ReserveBytes(
      batch_size * sizeof(std::int32_t));
  decode_graph_test_buffers_.result_kv_cache_seq_lens.ReserveBytes(
      batch_size * sizeof(std::int32_t));
  decode_graph_test_buffers_.result_kv_cache_logical_block_counts.ReserveBytes(
      batch_size * sizeof(std::int32_t));
}

void ModelRunner::StageDecodeGraphHostInput(
    const DecodeGraphBatchHostInput& host_input,
    DecodeGraphTestBuffers& buffers) {
  const std::size_t batch_size = host_input.token_ids.size();
  ValidateDecodeGraphBatchHostInput(host_input);

  buffers.layout.block_table_indptr = host_input.block_table_indptr;
  buffers.layout.batch_size = static_cast<std::int32_t>(batch_size);
  buffers.logical_block_counts_host.resize(batch_size);
  for (std::size_t entry_idx = 0; entry_idx < batch_size; ++entry_idx) {
    buffers.logical_block_counts_host[entry_idx] =
        host_input.block_table_indptr[entry_idx + 1] -
        host_input.block_table_indptr[entry_idx];
  }

  if (!host_input.token_ids.empty()) {
    buffers.token_ids.CopyFromHost(
        host_input.token_ids.data(),
        host_input.token_ids.size() * sizeof(std::int32_t));
  }
  if (!host_input.positions.empty()) {
    buffers.positions.CopyFromHost(
        host_input.positions.data(),
        host_input.positions.size() * sizeof(std::int32_t));
  }
  if (!host_input.sequence_ids.empty()) {
    buffers.sequence_ids.CopyFromHost(
        host_input.sequence_ids.data(),
        host_input.sequence_ids.size() * sizeof(std::int32_t));
  }
  if (!host_input.kv_seq_lens.empty()) {
    buffers.kv_seq_lens.CopyFromHost(
        host_input.kv_seq_lens.data(),
        host_input.kv_seq_lens.size() * sizeof(std::int32_t));
  }
  if (!buffers.logical_block_counts_host.empty()) {
    buffers.logical_block_counts.CopyFromHost(
        buffers.logical_block_counts_host.data(),
        buffers.logical_block_counts_host.size() * sizeof(std::int32_t));
  }
  if (!host_input.block_tables.empty()) {
    buffers.block_tables.CopyFromHost(
        host_input.block_tables.data(),
        host_input.block_tables.size() * sizeof(std::int32_t));
  }

  if (batch_size > 0) {
    std::vector<std::int32_t> sentinel(batch_size, -1);
    buffers.argmax_token_ids.CopyFromHost(
        sentinel.data(),
        sentinel.size() * sizeof(std::int32_t));
    buffers.result_kv_cache_seq_lens.CopyFromHost(
        sentinel.data(),
        sentinel.size() * sizeof(std::int32_t));
    buffers.result_kv_cache_logical_block_counts.CopyFromHost(
        sentinel.data(),
        sentinel.size() * sizeof(std::int32_t));
  }

  buffers.device_view.token_ids = batch_size == 0
      ? nullptr
      : static_cast<const std::int32_t*>(buffers.token_ids.data());
  buffers.device_view.positions = batch_size == 0
      ? nullptr
      : static_cast<const std::int32_t*>(buffers.positions.data());
  buffers.device_view.sequence_ids = batch_size == 0
      ? nullptr
      : static_cast<const std::int32_t*>(buffers.sequence_ids.data());
  buffers.device_view.kv_seq_lens = batch_size == 0
      ? nullptr
      : static_cast<const std::int32_t*>(buffers.kv_seq_lens.data());
  buffers.device_view.logical_block_counts = batch_size == 0
      ? nullptr
      : static_cast<const std::int32_t*>(buffers.logical_block_counts.data());
  buffers.device_view.block_tables = host_input.block_tables.empty()
      ? nullptr
      : static_cast<const std::int32_t*>(buffers.block_tables.data());
  buffers.result_view.argmax_token_ids = batch_size == 0
      ? nullptr
      : static_cast<std::int32_t*>(buffers.argmax_token_ids.data());
  buffers.result_view.kv_cache_seq_lens = batch_size == 0
      ? nullptr
      : static_cast<std::int32_t*>(buffers.result_kv_cache_seq_lens.data());
  buffers.result_view.kv_cache_logical_block_counts = batch_size == 0
      ? nullptr
      : static_cast<std::int32_t*>(
            buffers.result_kv_cache_logical_block_counts.data());
}

DecodeGraphEntryResult ModelRunner::ReadBackDecodeGraphEntryResult(
    const DecodeGraphBatchHostInput& host_input,
    const DecodeGraphTestBuffers& buffers,
    std::int32_t entry_idx) {
  if (entry_idx < 0 ||
      entry_idx >= static_cast<std::int32_t>(host_input.token_ids.size())) {
    throw std::runtime_error("decode graph readback entry index is out of range");
  }

  const std::vector<std::int32_t> argmax_tokens = CopyDeviceIntBufferToHost(
      buffers.argmax_token_ids,
      host_input.token_ids.size());
  const std::vector<std::int32_t> kv_cache_seq_lens = CopyDeviceIntBufferToHost(
      buffers.result_kv_cache_seq_lens,
      host_input.token_ids.size());
  const std::vector<std::int32_t> kv_cache_logical_block_counts =
      CopyDeviceIntBufferToHost(
          buffers.result_kv_cache_logical_block_counts,
          host_input.token_ids.size());

  DecodeGraphEntryResult result;
  result.argmax_token_id = argmax_tokens[static_cast<std::size_t>(entry_idx)];
  result.kv_cache_seq_len =
      kv_cache_seq_lens[static_cast<std::size_t>(entry_idx)];
  result.kv_cache_logical_block_count =
      kv_cache_logical_block_counts[static_cast<std::size_t>(entry_idx)];
  return result;
}

ModelStepOutput ModelRunner::RunPrefillChunk(
    const std::vector<std::int32_t>& prompt_token_ids,
    std::int32_t start,
    std::int32_t end,
    std::int32_t sequence_id) {
  return RunPrefillChunk(
      prompt_token_ids,
      start,
      end,
      nullptr,
      sequence_id);
}

ModelStepOutput ModelRunner::RunPrefillChunk(
    const std::vector<std::int32_t>& prompt_token_ids,
    std::int32_t start,
    std::int32_t end,
    cudaStream_t compute_stream,
    std::int32_t sequence_id) {
  return RunPrefillChunkDirect(
      prompt_token_ids,
      start,
      end,
      compute_stream,
      sequence_id);
}

std::vector<ModelStepOutput> ModelRunner::RunPrefillGraphBatch(
    const PrefillGraphBatchHostInput& host_input,
    cudaStream_t compute_stream) {
  auto* paged_cache = dynamic_cast<PagedKVCache*>(&GetKVCacheBackend());
  if (paged_cache == nullptr) {
    throw std::runtime_error("prefill graph batch requires a paged kv cache backend");
  }

  ValidatePrefillGraphBatchHostInput(host_input);
  ValidatePrefillGraphBatchExecutionState(host_input, *paged_cache);
  return GetModel().ForwardPrefillGraphBatchArgmax(
      host_input,
      *paged_cache,
      compute_stream);
}

PackedPrefillGroupExecutionOutput ModelRunner::RunPackedPrefillGroup(
    const PackedPrefillGroupExecutionInput& group_input) {
  return RunPackedPrefillGroup(group_input, nullptr);
}

PackedPrefillGroupExecutionOutput ModelRunner::RunPackedPrefillGroup(
    const PackedPrefillGroupExecutionInput& group_input,
    cudaStream_t compute_stream) {
  ValidatePackedPrefillGroupInput(group_input);
  if (dynamic_cast<PagedKVCache*>(&GetKVCacheBackend()) == nullptr) {
    throw std::runtime_error("packed prefill execution requires a paged kv cache backend");
  }

  PackedPrefillGroupExecutionOutput group_output;
  group_output.execution_mode = packed_prefill_execution_mode_;

  std::vector<ValidatedPackedPrefillSegment> validated_segments;
  validated_segments.reserve(group_input.segments.size());
  std::size_t packed_token_idx = 0;
  for (const PackedPrefillSegmentExecutionInput& segment : group_input.segments) {
    const std::size_t segment_token_count = static_cast<std::size_t>(
        segment.chunk_end - segment.chunk_start);
    const std::size_t segment_token_begin = packed_token_idx;
    for (std::size_t segment_token_offset = 0;
         segment_token_offset < segment_token_count;
         ++segment_token_offset) {
      if (packed_token_idx >= group_input.token_ids.size()) {
        throw std::runtime_error(
            "packed prefill group token layout terminated before covering all segment tokens");
      }
      const std::int32_t token_position = group_input.token_positions[packed_token_idx];
      const std::int32_t expected_token_position =
          segment.chunk_start + static_cast<std::int32_t>(segment_token_offset);
      if (token_position != expected_token_position) {
        throw std::runtime_error(
            "packed prefill group token positions must follow segment chunk order");
      }
      ++packed_token_idx;
    }

    const PredictedAppendResult prediction = PredictAppendTokenSlot(segment.sequence_id);
    if (prediction.query_position != segment.chunk_start) {
      throw std::runtime_error(
          "packed prefill segment start does not match the predicted append slot");
    }
    validated_segments.push_back(ValidatedPackedPrefillSegment{
        segment,
        segment_token_begin,
        segment_token_count});
  }

  if (packed_token_idx != group_input.token_ids.size()) {
    throw std::runtime_error(
        "packed prefill group token layout contains trailing tokens outside segment spans");
  }
  group_output.executed_token_count = static_cast<std::int32_t>(packed_token_idx);
  group_output.segment_outputs.reserve(validated_segments.size());

  if (packed_prefill_execution_mode_ == PackedPrefillExecutionMode::kGroupPrefillMath ||
      packed_prefill_execution_mode_ == PackedPrefillExecutionMode::kGroupCudaBaseline) {
    std::vector<PackedPrefillSegmentForwardInput> model_segments;
    model_segments.reserve(validated_segments.size());
    for (const ValidatedPackedPrefillSegment& validated_segment : validated_segments) {
      PackedPrefillSegmentForwardInput model_segment;
      model_segment.sequence_id = validated_segment.input.sequence_id;
      model_segment.chunk_start = validated_segment.input.chunk_start;
      model_segment.chunk_end = validated_segment.input.chunk_end;
      model_segments.push_back(model_segment);
    }

    std::vector<ModelStepOutput> model_outputs;
    if (packed_prefill_execution_mode_ == PackedPrefillExecutionMode::kGroupCudaBaseline) {
      auto* paged_cache = dynamic_cast<PagedKVCache*>(&GetKVCacheBackend());
      if (paged_cache == nullptr) {
        throw std::runtime_error("packed prefill execution requires a paged kv cache backend");
      }
      const bool device_mirror_was_enabled = paged_cache->device_mirror_enabled();
      model_outputs = GetModel().ForwardPackedPrefillGroupArgmaxDevice(
          model_segments,
          group_input.token_ids,
          group_input.token_positions,
          *paged_cache,
          compute_stream,
          packed_prefill_cuda_kernel_mode_,
          &group_output.device_transfer);
      group_output.execution_mode = PackedPrefillExecutionMode::kGroupCudaBaseline;
      group_output.device_transfer.device_path_enabled = true;
      group_output.device_transfer.kv_cache_device_mirror_used =
          paged_cache->device_mirror_enabled();
      std::size_t total_block_table_entries = 0;
      for (const ModelStepOutput& model_output : model_outputs) {
        total_block_table_entries += model_output.actual_decode_block_table.size();
      }
      const std::size_t packed_token_count = group_input.token_ids.size();
      const std::size_t num_segments = validated_segments.size();
      const std::size_t num_layers =
          static_cast<std::size_t>(GetModel().config().num_hidden_layers);
      const std::size_t packed_attention_metadata_bytes_per_layer =
          (packed_token_count + packed_token_count + total_block_table_entries + num_segments + 1) *
          sizeof(std::int32_t);
      // Conservative per-invocation lower bounds for the Task 4 cuda-baseline path.
      group_output.device_transfer.h2d_bytes =
          packed_token_count * sizeof(std::int32_t) +
          num_layers * packed_token_count * sizeof(std::int32_t) +
          num_layers * packed_attention_metadata_bytes_per_layer +
          num_segments * sizeof(std::int32_t);
      if (!device_mirror_was_enabled) {
        group_output.device_transfer.h2d_bytes +=
            2 * num_layers *
            static_cast<std::size_t>(paged_cache->total_block_count()) *
            static_cast<std::size_t>(paged_cache->num_key_value_heads()) *
            static_cast<std::size_t>(paged_cache->block_tokens()) *
            static_cast<std::size_t>(paged_cache->head_dim()) *
            sizeof(float);
      }
      group_output.device_transfer.d2h_bytes = num_segments * sizeof(std::int32_t);
      group_output.device_transfer.bytes_are_lower_bounds = true;
    } else {
      model_outputs = GetModel().ForwardPackedPrefillGroupArgmax(
          model_segments,
          group_input.token_ids,
          group_input.token_positions,
          GetKVCacheBackend(),
          compute_stream);
    }
    if (model_outputs.size() != validated_segments.size()) {
      throw std::runtime_error(
          "packed prefill group model output count must match the validated segment count");
    }

    for (std::size_t idx = 0; idx < validated_segments.size(); ++idx) {
      PackedPrefillSegmentExecutionOutput segment_output;
      segment_output.request_slot = validated_segments[idx].input.request_slot;
      segment_output.sequence_id = validated_segments[idx].input.sequence_id;
      segment_output.chunk_start = validated_segments[idx].input.chunk_start;
      segment_output.chunk_end = validated_segments[idx].input.chunk_end;
      segment_output.model_output = model_outputs[idx];
      group_output.segment_outputs.push_back(std::move(segment_output));
    }
    return group_output;
  }

  for (const ValidatedPackedPrefillSegment& validated_segment : validated_segments) {
    PackedPrefillSegmentExecutionOutput segment_output;
    segment_output.request_slot = validated_segment.input.request_slot;
    segment_output.sequence_id = validated_segment.input.sequence_id;
    segment_output.chunk_start = validated_segment.input.chunk_start;
    segment_output.chunk_end = validated_segment.input.chunk_end;

    const auto segment_token_begin_it = group_input.token_ids.begin() +
        static_cast<std::ptrdiff_t>(validated_segment.token_begin);
    const auto segment_token_end_it =
        segment_token_begin_it + static_cast<std::ptrdiff_t>(validated_segment.token_count);
    const std::vector<std::int32_t> segment_token_ids(
        segment_token_begin_it,
        segment_token_end_it);
    segment_output.model_output = GetModel().ForwardPrefillChunkTokensArgmax(
        segment_token_ids,
        validated_segment.input.chunk_start,
        GetKVCacheBackend(),
        compute_stream,
        validated_segment.input.sequence_id);
    group_output.segment_outputs.push_back(std::move(segment_output));
  }

  return group_output;
}

std::int32_t ModelRunner::CreateSequence() {
  if (auto* paged_cache = dynamic_cast<PagedKVCache*>(&GetKVCacheBackend())) {
    return paged_cache->CreateSequence();
  }
  return -1;
}

void ModelRunner::ReleaseSequence(std::int32_t sequence_id) {
  if (sequence_id < 0) {
    return;
  }
  if (auto* paged_cache = dynamic_cast<PagedKVCache*>(&GetKVCacheBackend())) {
    paged_cache->ReleaseSequence(sequence_id);
  }
}

ModelStepOutput ModelRunner::RunDecodeStep(
    std::int32_t token_id,
    std::int32_t position,
    const DecodeAttentionMetadata& attention_metadata,
    std::int32_t sequence_id) {
  return RunDecodeStep(
      token_id,
      position,
      attention_metadata,
      nullptr,
      sequence_id);
}

ModelStepOutput ModelRunner::RunDecodeStep(
    std::int32_t token_id,
    std::int32_t position,
    const DecodeAttentionMetadata& attention_metadata,
    cudaStream_t compute_stream,
    std::int32_t sequence_id) {
  return GetModel().ForwardDecodeArgmax(
      token_id,
      position,
      attention_metadata,
      GetKVCacheBackend(),
      compute_stream,
      sequence_id);
}

ModelStepOutput ModelRunner::RunDecodeStep(
    std::int32_t token_id,
    std::int32_t position,
    std::int32_t sequence_id) {
  return GetModel().ForwardDecodeArgmax(
      token_id, position, GetKVCacheBackend(), sequence_id);
}

std::vector<ModelStepOutput> ModelRunner::RunDecodeGraphBatch(
    const DecodeGraphBatchHostInput& host_input,
    cudaStream_t compute_stream) {
  auto* paged_cache = dynamic_cast<PagedKVCache*>(&GetKVCacheBackend());
  if (paged_cache == nullptr) {
    throw std::runtime_error("decode graph batch requires paged kv cache backend");
  }
  if (host_input.token_ids.empty()) {
    return {};
  }

  struct DecodeGraphSequenceSnapshot {
    std::int32_t sequence_id = -1;
    std::int32_t seq_len = 0;
    std::vector<std::int32_t> logical_to_physical_block;
  };

  const std::size_t batch_size = host_input.token_ids.size();
  ValidateDecodeGraphBatchHostInput(host_input);
  std::vector<DecodeGraphSequenceSnapshot> snapshots;
  snapshots.reserve(batch_size);

  for (std::size_t entry_idx = 0; entry_idx < batch_size; ++entry_idx) {
    const std::int32_t sequence_id = host_input.sequence_ids[entry_idx];
    const PredictedAppendResult prediction = paged_cache->PredictAppendTokenSlot(sequence_id);
    const std::int32_t block_begin =
        host_input.block_table_indptr[entry_idx];
    const std::int32_t block_end =
        host_input.block_table_indptr[entry_idx + 1];
    const std::vector<std::int32_t> predicted_block_table(
        host_input.block_tables.begin() + block_begin,
        host_input.block_tables.begin() + block_end);
    if (prediction.query_position != host_input.positions[entry_idx] ||
        prediction.kv_seq_len != host_input.kv_seq_lens[entry_idx] ||
        prediction.predicted_block_table != predicted_block_table) {
      throw std::runtime_error(
          "decode graph batch host input does not match the current predicted append metadata");
    }
    DecodeGraphSequenceSnapshot snapshot;
    snapshot.sequence_id = sequence_id;
    snapshot.seq_len = prediction.query_position;
    snapshot.logical_to_physical_block = prediction.current_block_table;
    snapshots.push_back(std::move(snapshot));
  }

  auto restore_decode_graph_state = [&]() noexcept {
    BestEffortSynchronize(compute_stream);
    for (const DecodeGraphSequenceSnapshot& snapshot : snapshots) {
      try {
        paged_cache->RestoreSequenceState(
            snapshot.sequence_id,
            snapshot.seq_len,
            snapshot.logical_to_physical_block);
      } catch (...) {
      }
    }
  };

  try {
    for (std::size_t entry_idx = 0; entry_idx < batch_size; ++entry_idx) {
      static_cast<void>(paged_cache->AppendTokenSlot(host_input.sequence_ids[entry_idx]));
    }

    paged_cache->EnableDeviceMirror();
    EnsureDecodeGraphTestBuffersCapacity(host_input);
    StageDecodeGraphHostInput(host_input, decode_graph_test_buffers_);

    for (std::int32_t entry_idx = 0;
         entry_idx < static_cast<std::int32_t>(batch_size);
         ++entry_idx) {
      GetModel().ForwardDecodeGraphEntry(
          decode_graph_test_buffers_.layout,
          decode_graph_test_buffers_.device_view,
          entry_idx,
          *paged_cache,
          compute_stream,
          decode_graph_test_buffers_.result_view);
    }
    if (compute_stream == nullptr) {
      MYTRUE_CUDA_CHECK(cudaDeviceSynchronize());
    } else {
      MYTRUE_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    }
  } catch (...) {
    restore_decode_graph_state();
    throw;
  }

  const std::vector<std::int32_t> argmax_tokens = CopyDeviceIntBufferToHost(
      decode_graph_test_buffers_.argmax_token_ids,
      batch_size);
  const std::vector<std::int32_t> kv_cache_seq_lens = CopyDeviceIntBufferToHost(
      decode_graph_test_buffers_.result_kv_cache_seq_lens,
      batch_size);
  const std::vector<std::int32_t> kv_cache_logical_block_counts =
      CopyDeviceIntBufferToHost(
          decode_graph_test_buffers_.result_kv_cache_logical_block_counts,
          batch_size);

  std::vector<ModelStepOutput> outputs;
  outputs.reserve(batch_size);
  for (std::size_t entry_idx = 0; entry_idx < batch_size; ++entry_idx) {
    ModelStepOutput output;
    output.argmax_token_id = argmax_tokens[entry_idx];
    output.processed_tokens = host_input.positions[entry_idx] + 1;
    output.kv_cache_seq_len = kv_cache_seq_lens[entry_idx];
    output.kv_cache_logical_block_count =
        kv_cache_logical_block_counts[entry_idx];
    output.attention_backend = "paged";
    output.actual_decode_block_table =
        paged_cache->SequencePhysicalBlocks(host_input.sequence_ids[entry_idx]);
    output.actual_decode_query_position = host_input.positions[entry_idx];
    output.actual_decode_kv_seq_len =
        paged_cache->SequenceSeqLen(host_input.sequence_ids[entry_idx]);
    output.has_actual_decode_metadata = true;
    outputs.push_back(std::move(output));
  }

  return outputs;
}

CausalLMModel& ModelRunner::GetModel() {
  if (model_ == nullptr) {
    throw std::runtime_error("model is not loaded");
  }
  return *model_;
}

const CausalLMModel& ModelRunner::GetModel() const {
  if (model_ == nullptr) {
    throw std::runtime_error("model is not loaded");
  }
  return *model_;
}

PredictedAppendResult ModelRunner::PredictAppendTokenSlot(std::int32_t sequence_id) {
  if (auto* paged_cache = dynamic_cast<PagedKVCache*>(&GetKVCacheBackend())) {
    return sequence_id >= 0 ? paged_cache->PredictAppendTokenSlot(sequence_id)
                            : paged_cache->PredictAppendTokenSlot();
  }
  throw std::runtime_error("predict append is only available for the paged kv cache backend");
}

std::int32_t ModelRunner::paged_block_tokens() const {
  if (const auto* paged_cache = dynamic_cast<const PagedKVCache*>(&GetKVCacheBackend())) {
    return paged_cache->block_tokens();
  }
  throw std::runtime_error("paged block tokens are only available for the paged kv cache backend");
}

void ModelRunner::RestorePagedSequenceState(
    std::int32_t sequence_id,
    std::int32_t seq_len,
    const std::vector<std::int32_t>& logical_to_physical_block) {
  if (auto* paged_cache = dynamic_cast<PagedKVCache*>(&GetKVCacheBackend())) {
    paged_cache->RestoreSequenceState(sequence_id, seq_len, logical_to_physical_block);
    return;
  }
  throw std::runtime_error("restore sequence state is only available for the paged kv cache backend");
}

std::vector<std::int32_t> ModelRunner::SequencePhysicalBlocks(std::int32_t sequence_id) {
  if (auto* paged_cache = dynamic_cast<PagedKVCache*>(&GetKVCacheBackend())) {
    return paged_cache->SequencePhysicalBlocks(sequence_id);
  }
  return {};
}

std::vector<std::int32_t> ModelRunner::PhysicalBlocksForTokenRange(
    std::int32_t sequence_id,
    std::int32_t start,
    std::int32_t end) {
  if (auto* paged_cache = dynamic_cast<PagedKVCache*>(&GetKVCacheBackend())) {
    return paged_cache->PhysicalBlocksForTokenRange(sequence_id, start, end);
  }
  return {};
}

PagedKVRuntimeStats ModelRunner::PagedRuntimeStats() const {
  if (const auto* paged_cache = dynamic_cast<const PagedKVCache*>(&GetKVCacheBackend())) {
    return paged_cache->RuntimeStats();
  }
  return {};
}

DecodeGraphEntryResult ModelRunner::RunDecodeGraphEntryForTest(
    const DecodeGraphBatchHostInput& host_input,
    std::int32_t entry_idx) {
  auto* paged_cache = dynamic_cast<PagedKVCache*>(&GetKVCacheBackend());
  if (paged_cache == nullptr) {
    throw std::runtime_error("decode graph test wrapper requires paged kv cache backend");
  }
  if (entry_idx < 0 ||
      entry_idx >= static_cast<std::int32_t>(host_input.token_ids.size())) {
    throw std::runtime_error("decode graph test wrapper entry index is out of range");
  }

  for (const std::int32_t sequence_id : host_input.sequence_ids) {
    if (sequence_id < 0) {
      throw std::runtime_error("decode graph test wrapper requires valid sequence ids");
    }
    static_cast<void>(paged_cache->AppendTokenSlot(sequence_id));
  }
  paged_cache->EnableDeviceMirror();

  EnsureDecodeGraphTestBuffersCapacity(host_input);
  StageDecodeGraphHostInput(host_input, decode_graph_test_buffers_);
  GetModel().ForwardDecodeGraphEntry(
      decode_graph_test_buffers_.layout,
      decode_graph_test_buffers_.device_view,
      entry_idx,
      *paged_cache,
      nullptr,
      decode_graph_test_buffers_.result_view);
  MYTRUE_CUDA_CHECK(cudaDeviceSynchronize());
  return ReadBackDecodeGraphEntryResult(
      host_input,
      decode_graph_test_buffers_,
      entry_idx);
}

KVCacheBackend& ModelRunner::GetKVCacheBackend() {
  if (kv_cache_ == nullptr) {
    throw std::runtime_error("kv cache backend is not prepared");
  }
  return *kv_cache_;
}

const KVCacheBackend& ModelRunner::GetKVCacheBackend() const {
  if (kv_cache_ == nullptr) {
    throw std::runtime_error("kv cache backend is not prepared");
  }
  return *kv_cache_;
}

}  // namespace mytrue_vllm
