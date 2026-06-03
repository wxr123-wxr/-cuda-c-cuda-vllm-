#include "runtime/gpu_worker.h"

#include <stdexcept>
#include <string>
#include <utility>

#include "common/cuda_utils.h"
#include "runtime/attention_metadata.h"
#include "runtime/staged_decode_metadata.h"
#include "runtime/staged_prefill_metadata.h"

namespace mytrue_vllm {

namespace {

PackedPrefillCudaKernelVariant AggregatePackedPrefillCudaKernelVariant(
    PackedPrefillCudaKernelVariant current,
    PackedPrefillCudaKernelVariant update) {
  if (update == PackedPrefillCudaKernelVariant::kBaselineFallback) {
    return update;
  }
  if (current == PackedPrefillCudaKernelVariant::kBaselineFallback) {
    return current;
  }
  if (update == PackedPrefillCudaKernelVariant::kSpecialized) {
    return update;
  }
  if (current == PackedPrefillCudaKernelVariant::kSpecialized) {
    return current;
  }
  if (update == PackedPrefillCudaKernelVariant::kBaseline) {
    return update;
  }
  if (current == PackedPrefillCudaKernelVariant::kBaseline) {
    return current;
  }
  return PackedPrefillCudaKernelVariant::kNotApplicable;
}

void BestEffortSynchronize(cudaStream_t stream) noexcept {
  if (stream != nullptr) {
    static_cast<void>(cudaStreamSynchronize(stream));
  }
}

void ValidateStagedPrefillEntryIdentity(
    const PrefillExecutionEntry& entry,
    const StagedPrefillExecutionMetadataEntry& staged) {
  if (staged.request_slot != entry.request_slot) {
    throw std::runtime_error(
        "staged prefill request slot does not match prefill execution entry");
  }
  if (staged.sequence_id != entry.sequence_id) {
    throw std::runtime_error(
        "staged prefill sequence id does not match prefill execution entry");
  }
  if (staged.chunk_start != entry.chunk_start || staged.chunk_end != entry.chunk_end) {
    throw std::runtime_error(
        "staged prefill chunk span does not match prefill execution entry");
  }
}

void ValidateStagedDecodeEntryIdentity(
    const DecodeExecutionEntry& entry,
    const StagedDecodeExecutionMetadataEntry& staged) {
  if (staged.request_slot != entry.request_slot) {
    throw std::runtime_error(
        "staged decode request slot does not match decode execution entry");
  }
  if (staged.sequence_id != entry.sequence_id) {
    throw std::runtime_error(
        "staged decode sequence id does not match decode execution entry");
  }
}

DecodeGraphBatchHostInput BuildDecodeGraphBatchHostInput(
    const BatchExecutionContext& context,
    const StagedDecodeExecutionMetadataBatch& staged_decode_batch) {
  if (staged_decode_batch.entries.size() != context.decode_entries.size()) {
    throw std::runtime_error(
        "staged decode batch entry count does not match decode execution entries");
  }

  DecodeGraphBatchHostInput host_input;
  const std::size_t batch_size = context.decode_entries.size();
  host_input.token_ids.reserve(batch_size);
  host_input.positions.reserve(batch_size);
  host_input.sequence_ids.reserve(batch_size);
  host_input.kv_seq_lens.reserve(batch_size);
  host_input.block_table_indptr.reserve(batch_size + 1);
  host_input.block_table_indptr.push_back(0);

  std::int32_t running_block_count = 0;
  for (std::size_t decode_idx = 0; decode_idx < batch_size; ++decode_idx) {
    const DecodeExecutionEntry& entry = context.decode_entries[decode_idx];
    const StagedDecodeExecutionMetadataEntry& staged =
        staged_decode_batch.entries[decode_idx];
    ValidateStagedDecodeEntryIdentity(entry, staged);

    host_input.token_ids.push_back(entry.input_token_id);
    host_input.positions.push_back(staged.query_position);
    host_input.sequence_ids.push_back(staged.sequence_id);
    host_input.kv_seq_lens.push_back(staged.kv_seq_len);
    host_input.block_tables.insert(
        host_input.block_tables.end(),
        staged.block_table.begin(),
        staged.block_table.end());
    running_block_count += static_cast<std::int32_t>(staged.block_table.size());
    host_input.block_table_indptr.push_back(running_block_count);
  }

  return host_input;
}

bool IsGraphableDecodeOnlyIteration(
    const BatchExecutionContext& context,
    const ModelRunner& model_runner) {
  return context.batch_kind == BatchKind::kDecodeOnly &&
         !context.decode_entries.empty() &&
         context.prefill_entries.empty() &&
         context.packed_prefill_groups.empty() &&
         model_runner.backend_type() == KVCacheBackendType::kPaged;
}

bool IsGraphablePrefillOnlyIteration(
    const BatchExecutionContext& context,
    const ModelRunner& model_runner) {
  return context.batch_kind == BatchKind::kPrefillOnly &&
         context.decode_entries.empty() &&
         !context.prefill_entries.empty() &&
         context.packed_prefill_groups.empty() &&
         model_runner.backend_type() == KVCacheBackendType::kPaged;
}

std::int32_t LogicalBlockCountForSeqLen(
    std::int32_t seq_len,
    std::int32_t block_tokens) {
  if (seq_len <= 0) {
    return 0;
  }
  return 1 + ((seq_len - 1) / block_tokens);
}

bool IsGraphablePackedPrefillIteration(
    const BatchExecutionContext& context,
    const ModelRunner& model_runner) {
  const std::size_t covered_prefill_entries = context.packed_prefill_groups.empty()
      ? 0
      : static_cast<std::size_t>(context.packed_prefill_groups.back().entry_end);
  return context.batch_kind == BatchKind::kPrefillOnly &&
         context.decode_entries.empty() &&
         !context.prefill_entries.empty() &&
         !context.packed_prefill_groups.empty() &&
         covered_prefill_entries == context.prefill_entries.size() &&
         model_runner.backend_type() == KVCacheBackendType::kPaged &&
         model_runner.packed_prefill_execution_mode() ==
             PackedPrefillExecutionMode::kGroupCudaBaseline;
}

PrefillGraphShapeInput BuildPrefillGraphShapeInput(
    const BatchExecutionContext& context,
    const StagedPrefillExecutionMetadataBatch& staged_prefill_batch,
    GPUWorker& worker) {
  if (staged_prefill_batch.entries.size() != context.prefill_entries.size()) {
    throw std::runtime_error(
        "staged prefill batch entry count does not match prefill execution entries");
  }

  PrefillGraphShapeInput shape_input;
  shape_input.prefill_batch_size = static_cast<std::int32_t>(context.prefill_entries.size());
  shape_input.entry_indptr.reserve(context.prefill_entries.size() + 1);
  shape_input.block_table_indptr.reserve(context.prefill_entries.size() + 1);
  shape_input.entry_indptr.push_back(0);
  shape_input.block_table_indptr.push_back(0);

  std::int32_t running_token_count = 0;
  std::int32_t running_block_count = 0;
  for (std::size_t prefill_idx = 0; prefill_idx < context.prefill_entries.size(); ++prefill_idx) {
    const PrefillExecutionEntry& entry = context.prefill_entries[prefill_idx];
    const StagedPrefillExecutionMetadataEntry& staged =
        staged_prefill_batch.entries[prefill_idx];
    ValidateStagedPrefillEntryIdentity(entry, staged);

    running_token_count += staged.chunk_end - staged.chunk_start;
    running_block_count += static_cast<std::int32_t>(
        worker.SequencePhysicalBlocks(staged.sequence_id).size());
    shape_input.entry_indptr.push_back(running_token_count);
    shape_input.block_table_indptr.push_back(running_block_count);
  }

  return shape_input;
}

PrefillGraphBatchHostInput BuildPrefillGraphBatchHostInput(
    const BatchExecutionContext& context,
    const StagedPrefillExecutionMetadataBatch& staged_prefill_batch) {
  if (staged_prefill_batch.entries.size() != context.prefill_entries.size()) {
    throw std::runtime_error(
        "staged prefill batch entry count does not match prefill execution entries");
  }

  PrefillGraphBatchHostInput host_input;
  host_input.request_slots.reserve(context.prefill_entries.size());
  host_input.sequence_ids.reserve(context.prefill_entries.size());
  host_input.chunk_starts.reserve(context.prefill_entries.size());
  host_input.chunk_ends.reserve(context.prefill_entries.size());
  host_input.entry_indptr.reserve(context.prefill_entries.size() + 1);
  host_input.entry_indptr.push_back(0);

  std::int32_t running_token_count = 0;
  for (std::size_t prefill_idx = 0; prefill_idx < context.prefill_entries.size(); ++prefill_idx) {
    const PrefillExecutionEntry& entry = context.prefill_entries[prefill_idx];
    const StagedPrefillExecutionMetadataEntry& staged =
        staged_prefill_batch.entries[prefill_idx];
    ValidateStagedPrefillEntryIdentity(entry, staged);

    host_input.request_slots.push_back(staged.request_slot);
    host_input.sequence_ids.push_back(staged.sequence_id);
    host_input.chunk_starts.push_back(staged.chunk_start);
    host_input.chunk_ends.push_back(staged.chunk_end);
    for (std::int32_t token_position = staged.chunk_start;
         token_position < staged.chunk_end;
         ++token_position) {
      host_input.token_ids.push_back(
          entry.prompt_token_ids[static_cast<std::size_t>(token_position)]);
      host_input.token_positions.push_back(token_position);
    }
    running_token_count += staged.chunk_end - staged.chunk_start;
    host_input.entry_indptr.push_back(running_token_count);
  }

  return host_input;
}

PackedPrefillGroupExecutionInput BuildPackedPrefillGroupInput(
    const BatchExecutionContext& context,
    const PackedPrefillExecutionGroup& execution_group,
    const StagedPackedPrefillGroup& staged_group);

PackedPrefillGraphShapeInput BuildPackedPrefillGraphShapeInput(
    const BatchExecutionContext& context,
    const StagedPrefillExecutionMetadataBatch& staged_prefill_batch,
    std::int32_t block_tokens) {
  if (block_tokens <= 0) {
    throw std::runtime_error("packed prefill graph requires a positive paged block size");
  }
  if (staged_prefill_batch.packed_groups.size() != context.packed_prefill_groups.size()) {
    throw std::runtime_error(
        "staged packed prefill group count does not match packed prefill execution groups");
  }

  PackedPrefillGraphShapeInput shape_input;
  shape_input.packed_group_count =
      static_cast<std::int32_t>(context.packed_prefill_groups.size());
  shape_input.group_indptr = context.packed_prefill_host.group_indptr;
  shape_input.packed_token_indptr = context.packed_prefill_host.packed_token_indptr;
  shape_input.segment_block_table_indptr.reserve(context.prefill_entries.size() + 1);
  shape_input.segment_block_table_indptr.push_back(0);

  std::int32_t running_block_count = 0;
  for (std::size_t group_idx = 0; group_idx < context.packed_prefill_groups.size(); ++group_idx) {
    const PackedPrefillExecutionGroup& execution_group =
        context.packed_prefill_groups[group_idx];
    const StagedPackedPrefillGroup& staged_group = staged_prefill_batch.packed_groups[group_idx];
    static_cast<void>(BuildPackedPrefillGroupInput(context, execution_group, staged_group));

    for (std::int32_t entry_idx = execution_group.entry_begin;
         entry_idx < execution_group.entry_end;
         ++entry_idx) {
      const StagedPrefillExecutionMetadataEntry& staged_entry =
          staged_prefill_batch.entries[static_cast<std::size_t>(entry_idx)];
      running_block_count +=
          LogicalBlockCountForSeqLen(staged_entry.chunk_end, block_tokens);
      shape_input.segment_block_table_indptr.push_back(running_block_count);
    }
  }

  return shape_input;
}

PackedPrefillGroupExecutionInput BuildPackedPrefillGroupInput(
    const BatchExecutionContext& context,
    const PackedPrefillExecutionGroup& execution_group,
    const StagedPackedPrefillGroup& staged_group) {
  if (execution_group.entry_begin < 0 ||
      execution_group.entry_end < execution_group.entry_begin) {
    throw std::runtime_error("packed prefill execution group entry bounds are invalid");
  }
  const std::size_t expected_segment_count = static_cast<std::size_t>(
      execution_group.entry_end - execution_group.entry_begin);
  if (staged_group.request_slots.size() != expected_segment_count ||
      staged_group.sequence_ids.size() != expected_segment_count ||
      staged_group.chunk_starts.size() != expected_segment_count ||
      staged_group.chunk_ends.size() != expected_segment_count) {
    throw std::runtime_error(
        "materialized packed prefill segment metadata does not match execution group");
  }

  PackedPrefillGroupExecutionInput group_input;
  group_input.token_ids = staged_group.token_ids;
  group_input.token_positions = staged_group.token_positions;
  group_input.segments.reserve(expected_segment_count);

  std::size_t expected_token_count = 0;
  for (std::size_t segment_offset = 0;
       segment_offset < expected_segment_count;
       ++segment_offset) {
    const std::size_t entry_idx = static_cast<std::size_t>(
        execution_group.entry_begin + static_cast<std::int32_t>(segment_offset));
    const PrefillExecutionEntry& entry = context.prefill_entries[entry_idx];
    if (staged_group.request_slots[segment_offset] != entry.request_slot ||
        staged_group.sequence_ids[segment_offset] != entry.sequence_id ||
        staged_group.chunk_starts[segment_offset] != entry.chunk_start ||
        staged_group.chunk_ends[segment_offset] != entry.chunk_end) {
      throw std::runtime_error(
          "materialized packed prefill segment metadata does not match prefill execution entry");
    }

    PackedPrefillSegmentExecutionInput segment_input;
    segment_input.request_slot = staged_group.request_slots[segment_offset];
    segment_input.sequence_id = staged_group.sequence_ids[segment_offset];
    segment_input.chunk_start = staged_group.chunk_starts[segment_offset];
    segment_input.chunk_end = staged_group.chunk_ends[segment_offset];
    const std::size_t segment_token_count = static_cast<std::size_t>(
        segment_input.chunk_end - segment_input.chunk_start);
    const std::size_t segment_token_begin = expected_token_count;
    expected_token_count += segment_token_count;
    if (group_input.token_ids.size() < expected_token_count ||
        group_input.token_positions.size() < expected_token_count) {
      throw std::runtime_error(
          "materialized packed prefill token layout does not match group segment spans");
    }
    for (std::size_t token_offset = 0; token_offset < segment_token_count; ++token_offset) {
      const std::size_t packed_token_idx = segment_token_begin + token_offset;
      const std::int32_t expected_token_position =
          segment_input.chunk_start + static_cast<std::int32_t>(token_offset);
      if (group_input.token_positions[packed_token_idx] != expected_token_position) {
        throw std::runtime_error(
            "materialized packed prefill token positions do not match prefill execution entry prompt span");
      }
      if (group_input.token_ids[packed_token_idx] !=
          entry.prompt_token_ids[static_cast<std::size_t>(expected_token_position)]) {
        throw std::runtime_error(
            "materialized packed prefill token ids do not match prefill execution entry prompt span");
      }
    }
    group_input.segments.push_back(segment_input);
  }

  if (group_input.token_ids.size() != expected_token_count ||
      group_input.token_positions.size() != expected_token_count) {
    throw std::runtime_error(
        "materialized packed prefill token layout does not match group segment spans");
  }

  return group_input;
}

PrefillExecutionOutput BuildPrefillOutput(
    const PrefillExecutionEntry& entry,
    const StagedPrefillExecutionMetadataEntry& staged,
    ModelStepOutput model_output,
    GPUWorker& worker) {
  PrefillExecutionOutput output;
  output.request_id = entry.request_id;
  output.request_slot = staged.request_slot;
  output.sequence_id = staged.sequence_id;
  output.chunk_start = staged.chunk_start;
  output.chunk_end = staged.chunk_end;
  output.prefill_mode = entry.prefill_mode;
  output.model_output = std::move(model_output);
  output.physical_blocks = worker.PhysicalBlocksForTokenRange(
      staged.sequence_id,
      staged.chunk_start,
      staged.chunk_end);
  return output;
}

}  // namespace

GPUWorker::GPUWorker() {
  try {
    MYTRUE_CUDA_CHECK(cudaStreamCreate(&metadata_stream_));
    MYTRUE_CUDA_CHECK(cudaStreamCreate(&compute_stream_));
    MYTRUE_CUDA_CHECK(cudaEventCreateWithFlags(&metadata_ready_event_, cudaEventDisableTiming));
    MYTRUE_CUDA_CHECK(
        cudaEventCreateWithFlags(&packed_prefill_handoff_event_, cudaEventDisableTiming));
  } catch (...) {
    if (packed_prefill_handoff_event_ != nullptr) {
      cudaEventDestroy(packed_prefill_handoff_event_);
      packed_prefill_handoff_event_ = nullptr;
    }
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

GPUWorker::~GPUWorker() {
  if (packed_prefill_handoff_event_ != nullptr) {
    cudaEventDestroy(packed_prefill_handoff_event_);
  }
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

void GPUWorker::OnStagedPrefillBatchMaterialized(
    StagedPrefillExecutionMetadataBatch& batch) {
  static_cast<void>(batch);
}

void GPUWorker::LoadModel(const std::string& model_dir) {
  model_runner_.Load(model_dir);
}

void GPUWorker::Prepare(
    std::int32_t max_seq_len,
    KVCacheBackendType backend_type) {
  model_runner_.Prepare(max_seq_len, backend_type);
}

std::int32_t GPUWorker::CreateSequence() {
  return model_runner_.CreateSequence();
}

void GPUWorker::ReleaseSequence(std::int32_t sequence_id) {
  model_runner_.ReleaseSequence(sequence_id);
}

PredictedAppendResult GPUWorker::PredictAppendTokenSlot(std::int32_t sequence_id) {
  return model_runner_.PredictAppendTokenSlot(sequence_id);
}

std::vector<std::int32_t> GPUWorker::SequencePhysicalBlocks(std::int32_t sequence_id) {
  return model_runner_.SequencePhysicalBlocks(sequence_id);
}

std::vector<std::int32_t> GPUWorker::PhysicalBlocksForTokenRange(
    std::int32_t sequence_id,
    std::int32_t start,
    std::int32_t end) {
  return model_runner_.PhysicalBlocksForTokenRange(sequence_id, start, end);
}

void GPUWorker::SetPackedPrefillExecutionMode(PackedPrefillExecutionMode mode) {
  model_runner_.SetPackedPrefillExecutionMode(mode);
}

void GPUWorker::SetPackedPrefillCudaKernelMode(PackedPrefillCudaKernelMode mode) {
  model_runner_.SetPackedPrefillCudaKernelMode(mode);
}

void GPUWorker::SetDecodeCudaGraphMode(DecodeCudaGraphMode mode) {
  decode_cuda_graph_mode_ = mode;
}

PagedKVRuntimeStats GPUWorker::PagedRuntimeStats() const {
  return model_runner_.PagedRuntimeStats();
}

void GPUWorker::ExecuteDecodeEntriesEager(
    const BatchExecutionContext& context,
    const StagedDecodeExecutionMetadataBatch& staged_decode_batch,
    std::vector<DecodeExecutionOutput>* outputs) {
  if (outputs == nullptr) {
    throw std::runtime_error("decode outputs sink must not be null");
  }
  if (staged_decode_batch.entries.size() != context.decode_entries.size()) {
    throw std::runtime_error(
        "staged decode batch entry count does not match decode execution entries");
  }

  outputs->reserve(context.decode_entries.size());
  for (std::size_t decode_idx = 0; decode_idx < context.decode_entries.size(); ++decode_idx) {
    const DecodeExecutionEntry& entry = context.decode_entries[decode_idx];
    const StagedDecodeExecutionMetadataEntry& staged =
        staged_decode_batch.entries[decode_idx];
    ValidateStagedDecodeEntryIdentity(entry, staged);

    DecodeAttentionMetadata attention_metadata;
    attention_metadata.block_table = staged.block_table.data();
    attention_metadata.num_blocks = static_cast<std::int32_t>(staged.block_table.size());
    attention_metadata.query_position = staged.query_position;
    attention_metadata.kv_seq_len = staged.kv_seq_len;

    DecodeExecutionOutput decode_output;
    decode_output.request_id = entry.request_id;
    decode_output.request_slot = staged.request_slot;
    decode_output.sequence_id = staged.sequence_id;
    decode_output.reservation_added_block = entry.reservation_added_block;
    decode_output.model_output = model_runner_.RunDecodeStep(
        entry.input_token_id,
        staged.query_position,
        attention_metadata,
        compute_stream_,
        staged.sequence_id);
    outputs->push_back(std::move(decode_output));
  }
}

void GPUWorker::ExecutePrefillEntriesEager(
    const BatchExecutionContext& context,
    const StagedPrefillExecutionMetadataBatch& staged_prefill_batch,
    std::vector<PrefillExecutionOutput>* outputs) {
  if (outputs == nullptr) {
    throw std::runtime_error("prefill outputs sink must not be null");
  }
  if (staged_prefill_batch.entries.size() != context.prefill_entries.size()) {
    throw std::runtime_error(
        "staged prefill batch entry count does not match prefill execution entries");
  }

  outputs->reserve(context.prefill_entries.size());
  for (std::size_t prefill_idx = 0; prefill_idx < context.prefill_entries.size(); ++prefill_idx) {
    const PrefillExecutionEntry& entry = context.prefill_entries[prefill_idx];
    const StagedPrefillExecutionMetadataEntry& staged =
        staged_prefill_batch.entries[prefill_idx];
    ValidateStagedPrefillEntryIdentity(entry, staged);

    ModelStepOutput model_output;
    if (entry.prefill_mode == PrefillExecutionMode::kFullPrompt) {
      model_output = model_runner_.RunPrefill(
          entry.prompt_token_ids,
          compute_stream_,
          staged.sequence_id);
    } else {
      model_output = model_runner_.RunPrefillChunk(
          entry.prompt_token_ids,
          staged.chunk_start,
          staged.chunk_end,
          compute_stream_,
          staged.sequence_id);
    }
    outputs->push_back(BuildPrefillOutput(
        entry,
        staged,
        std::move(model_output),
        *this));
  }
}

IterationExecutionResult GPUWorker::ExecuteIteration(const BatchExecutionContext& context) {
  context.Validate();

  IterationExecutionResult result;
  result.batch_kind = context.batch_kind;
  result.packed_prefill_execution_mode = model_runner_.packed_prefill_execution_mode();
  result.decode_cuda_graph.mode = decode_cuda_graph_mode_;
  result.prefill_cuda_graph.mode = prefill_cuda_graph_mode_;
  result.packed_prefill_cuda_graph.mode = packed_prefill_cuda_graph_mode_;
  result.metadata_transfer = metadata_arena_.Stage(context, metadata_stream_);

  MYTRUE_CUDA_CHECK(cudaEventRecord(metadata_ready_event_, metadata_stream_));
  MYTRUE_CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, metadata_ready_event_, 0));

  const StagedDecodeExecutionMetadataBatch staged_decode_batch =
      MaterializeStagedDecodeMetadata(
          metadata_arena_.decode_view(),
          static_cast<std::int32_t>(context.decode_entries.size()),
          compute_stream_);
  if (staged_decode_batch.entries.size() != context.decode_entries.size()) {
    throw std::runtime_error(
        "staged decode batch entry count does not match decode execution entries");
  }

  const bool graphable_decode_only_iteration =
      IsGraphableDecodeOnlyIteration(context, model_runner_);
  if (decode_cuda_graph_mode_ == DecodeCudaGraphMode::kOff) {
    ExecuteDecodeEntriesEager(context, staged_decode_batch, &result.decode_results);
  } else if (!graphable_decode_only_iteration) {
    if (decode_cuda_graph_mode_ == DecodeCudaGraphMode::kForce) {
      throw std::runtime_error(
          "decode cuda graph force mode requires a paged decode-only iteration");
    }
    result.decode_cuda_graph.fallback_reason = "non_decode_only_iteration";
    ExecuteDecodeEntriesEager(context, staged_decode_batch, &result.decode_results);
  } else {
    const DecodeGraphPlannedRun plan =
        decode_graph_runner_.Plan(staged_decode_batch, decode_cuda_graph_mode_);
    result.decode_cuda_graph.key_repr = plan.decision.key_repr;

    if (!plan.decision.fallback_reason.empty()) {
      result.decode_cuda_graph.fallback_reason = plan.decision.fallback_reason;
      ExecuteDecodeEntriesEager(context, staged_decode_batch, &result.decode_results);
    } else {
      const DecodeGraphBatchHostInput host_input =
          BuildDecodeGraphBatchHostInput(context, staged_decode_batch);
      try {
        std::vector<ModelStepOutput> graph_outputs =
            model_runner_.RunDecodeGraphBatch(host_input, compute_stream_);
        if (graph_outputs.size() != context.decode_entries.size()) {
          throw std::runtime_error(
              "decode graph batch output count does not match decode execution entries");
        }

        result.decode_cuda_graph.used = true;
        result.decode_cuda_graph.cache_hit = plan.decision.cache_hit;
        result.decode_cuda_graph.captured = plan.decision.should_capture;
        result.decode_results.reserve(graph_outputs.size());
        for (std::size_t decode_idx = 0; decode_idx < graph_outputs.size(); ++decode_idx) {
          const DecodeExecutionEntry& entry = context.decode_entries[decode_idx];
          const StagedDecodeExecutionMetadataEntry& staged =
              staged_decode_batch.entries[decode_idx];
          ValidateStagedDecodeEntryIdentity(entry, staged);

          DecodeExecutionOutput decode_output;
          decode_output.request_id = entry.request_id;
          decode_output.request_slot = staged.request_slot;
          decode_output.sequence_id = staged.sequence_id;
          decode_output.reservation_added_block = entry.reservation_added_block;
          decode_output.model_output = std::move(graph_outputs[decode_idx]);
          result.decode_results.push_back(std::move(decode_output));
        }
        if (plan.decision.should_capture) {
          decode_graph_runner_.MarkCaptured(plan.key);
        }
      } catch (...) {
        decode_graph_runner_.Invalidate(plan.key);
        if (decode_cuda_graph_mode_ == DecodeCudaGraphMode::kForce) {
          throw;
        }
        result.decode_cuda_graph.used = false;
        result.decode_cuda_graph.cache_hit = false;
        result.decode_cuda_graph.captured = false;
        result.decode_cuda_graph.fallback_reason = "graph_execution_failed";
        result.decode_results.clear();
        ExecuteDecodeEntriesEager(context, staged_decode_batch, &result.decode_results);
      }
    }
  }

  StagedPrefillExecutionMetadataBatch staged_prefill_batch =
      MaterializeStagedPrefillMetadata(
          metadata_arena_.prefill_view(),
          static_cast<std::int32_t>(context.prefill_entries.size()),
          metadata_arena_.packed_prefill_view(),
          static_cast<std::int32_t>(context.packed_prefill_groups.size()),
          compute_stream_);
  if (staged_prefill_batch.entries.size() != context.prefill_entries.size()) {
    throw std::runtime_error(
        "staged prefill batch entry count does not match prefill execution entries");
  }
  OnStagedPrefillBatchMaterialized(staged_prefill_batch);

  if (staged_prefill_batch.packed_groups.size() != context.packed_prefill_groups.size()) {
    throw std::runtime_error(
        "staged packed prefill group count does not match packed prefill execution groups");
  }

  const bool graphable_prefill_only_iteration =
      IsGraphablePrefillOnlyIteration(context, model_runner_);
  const bool has_prefill_work = !context.prefill_entries.empty();
  if (prefill_cuda_graph_mode_ == PrefillCudaGraphMode::kForce &&
      has_prefill_work &&
      !graphable_prefill_only_iteration) {
    throw std::runtime_error(
        "prefill cuda graph force mode requires a paged prefill-only iteration without packed groups");
  }
  if (prefill_cuda_graph_mode_ != PrefillCudaGraphMode::kOff &&
      has_prefill_work &&
      !graphable_prefill_only_iteration) {
    result.prefill_cuda_graph.fallback_reason = context.packed_prefill_groups.empty()
        ? "non_prefill_only_iteration"
        : "has_packed_prefill_groups";
  }

  if (context.packed_prefill_groups.empty()) {
    if (prefill_cuda_graph_mode_ == PrefillCudaGraphMode::kOff) {
      ExecutePrefillEntriesEager(context, staged_prefill_batch, &result.prefill_results);
      return result;
    }
    if (!graphable_prefill_only_iteration) {
      ExecutePrefillEntriesEager(context, staged_prefill_batch, &result.prefill_results);
      return result;
    }

    const PrefillGraphShapeInput shape_input =
        BuildPrefillGraphShapeInput(context, staged_prefill_batch, *this);
    const PrefillGraphPlannedRun plan =
        prefill_graph_runner_.Plan(shape_input, prefill_cuda_graph_mode_);
    result.prefill_cuda_graph.key_repr = plan.decision.key_repr;

    if (!plan.decision.fallback_reason.empty()) {
      result.prefill_cuda_graph.fallback_reason = plan.decision.fallback_reason;
      ExecutePrefillEntriesEager(context, staged_prefill_batch, &result.prefill_results);
      return result;
    }

    const PrefillGraphBatchHostInput host_input =
        BuildPrefillGraphBatchHostInput(context, staged_prefill_batch);
    std::vector<ModelStepOutput> graph_outputs;
    try {
      graph_outputs = model_runner_.RunPrefillGraphBatch(host_input, compute_stream_);
    } catch (...) {
      prefill_graph_runner_.Invalidate(plan.key);
      result.prefill_cuda_graph.fallback_reason = "graph_execution_failed";
      throw;
    }
    try {
      if (graph_outputs.size() != context.prefill_entries.size()) {
        throw std::runtime_error(
            "prefill graph batch output count does not match prefill execution entries");
      }

      result.prefill_cuda_graph.used = true;
      result.prefill_cuda_graph.cache_hit = plan.decision.cache_hit;
      result.prefill_cuda_graph.captured = plan.decision.should_capture;
      result.prefill_results.reserve(graph_outputs.size());
      for (std::size_t prefill_idx = 0; prefill_idx < graph_outputs.size(); ++prefill_idx) {
        const PrefillExecutionEntry& entry = context.prefill_entries[prefill_idx];
        const StagedPrefillExecutionMetadataEntry& staged =
            staged_prefill_batch.entries[prefill_idx];
        ValidateStagedPrefillEntryIdentity(entry, staged);
        result.prefill_results.push_back(BuildPrefillOutput(
            entry,
            staged,
            std::move(graph_outputs[prefill_idx]),
            *this));
      }
      if (plan.decision.should_capture) {
        prefill_graph_runner_.MarkCaptured(plan.key);
      }
    } catch (...) {
      prefill_graph_runner_.Invalidate(plan.key);
      result.prefill_cuda_graph.fallback_reason = "graph_execution_failed";
      throw;
    }
    return result;
  }

  std::vector<PrefillExecutionOutput> ordered_prefill_results(
      context.prefill_entries.size());
  std::vector<bool> has_prefill_result(context.prefill_entries.size(), false);
  const std::size_t covered_prefill_entries = context.packed_prefill_groups.empty()
      ? 0
      : static_cast<std::size_t>(context.packed_prefill_groups.back().entry_end);
  const bool graphable_packed_prefill_iteration =
      IsGraphablePackedPrefillIteration(context, model_runner_);

  if (packed_prefill_cuda_graph_mode_ == PackedPrefillCudaGraphMode::kForce &&
      !graphable_packed_prefill_iteration) {
    throw std::runtime_error(
        "packed prefill cuda graph force mode requires a paged prefill-only iteration "
        "fully covered by packed-prefill groups on the cuda baseline path");
  }
  if (packed_prefill_cuda_graph_mode_ != PackedPrefillCudaGraphMode::kOff &&
      !graphable_packed_prefill_iteration) {
    if (context.batch_kind != BatchKind::kPrefillOnly || !context.decode_entries.empty()) {
      result.packed_prefill_cuda_graph.fallback_reason = "non_prefill_only_iteration";
    } else if (model_runner_.backend_type() != KVCacheBackendType::kPaged) {
      result.packed_prefill_cuda_graph.fallback_reason = "non_paged_backend";
    } else if (covered_prefill_entries != context.prefill_entries.size()) {
      result.packed_prefill_cuda_graph.fallback_reason =
          "unpacked_prefill_suffix_present";
    } else if (model_runner_.packed_prefill_execution_mode() !=
               PackedPrefillExecutionMode::kGroupCudaBaseline) {
      result.packed_prefill_cuda_graph.fallback_reason =
          "non_cuda_baseline_packed_prefill_mode";
    } else {
      result.packed_prefill_cuda_graph.fallback_reason = "non_prefill_only_iteration";
    }
  }

  auto finalize_prefill_results = [&]() {
    result.prefill_results.reserve(context.prefill_entries.size());
    for (std::size_t prefill_idx = 0;
         prefill_idx < ordered_prefill_results.size();
         ++prefill_idx) {
      if (!has_prefill_result[prefill_idx]) {
        throw std::runtime_error(
            "prefill execution did not produce a result for every prefill entry");
      }
      result.prefill_results.push_back(std::move(ordered_prefill_results[prefill_idx]));
    }
  };

  auto record_packed_prefill_group_output =
      [&](const PackedPrefillExecutionGroup& execution_group,
          const PackedPrefillGroupExecutionInput& group_input,
          const PackedPrefillGroupExecutionOutput& group_output) {
        if (group_output.segment_outputs.size() != group_input.segments.size()) {
          throw std::runtime_error(
              "packed prefill group execution output count does not match input segment count");
        }
        if (group_output.execution_mode != result.packed_prefill_execution_mode) {
          throw std::runtime_error(
              "packed prefill group execution mode does not match the configured model runner mode");
        }

        result.used_packed_prefill_execution = true;
        ++result.packed_prefill_group_execution_count;
        result.packed_prefill_device_path_enabled =
            result.packed_prefill_device_path_enabled ||
            group_output.device_transfer.device_path_enabled;
        result.kv_cache_device_mirror_used =
            result.kv_cache_device_mirror_used ||
            group_output.device_transfer.kv_cache_device_mirror_used;
        result.device_bytes_h2d += group_output.device_transfer.h2d_bytes;
        result.device_bytes_d2h += group_output.device_transfer.d2h_bytes;
        result.device_transfer_bytes_are_lower_bounds =
            result.device_transfer_bytes_are_lower_bounds ||
            group_output.device_transfer.bytes_are_lower_bounds;
        result.packed_prefill_cuda_kernel_variant =
            AggregatePackedPrefillCudaKernelVariant(
                result.packed_prefill_cuda_kernel_variant,
                group_output.device_transfer.packed_attention_cuda_kernel_variant);
        if (result.packed_prefill_cuda_kernel_fallback_reason.empty() &&
            !group_output.device_transfer.packed_attention_cuda_kernel_fallback_reason.empty()) {
          result.packed_prefill_cuda_kernel_fallback_reason =
              group_output.device_transfer.packed_attention_cuda_kernel_fallback_reason;
        }
        for (std::size_t segment_offset = 0;
             segment_offset < group_output.segment_outputs.size();
             ++segment_offset) {
          const std::size_t entry_idx = static_cast<std::size_t>(
              execution_group.entry_begin + static_cast<std::int32_t>(segment_offset));
          const PrefillExecutionEntry& entry = context.prefill_entries[entry_idx];
          const StagedPrefillExecutionMetadataEntry& staged =
              staged_prefill_batch.entries[entry_idx];
          ValidateStagedPrefillEntryIdentity(entry, staged);

          const PackedPrefillSegmentExecutionOutput& segment_output =
              group_output.segment_outputs[segment_offset];
          if (segment_output.request_slot != staged.request_slot ||
              segment_output.sequence_id != staged.sequence_id ||
              segment_output.chunk_start != staged.chunk_start ||
              segment_output.chunk_end != staged.chunk_end) {
            throw std::runtime_error(
                "packed prefill segment execution output does not match staged segment identity");
          }

          ordered_prefill_results[entry_idx] = BuildPrefillOutput(
              entry,
              staged,
              segment_output.model_output,
              *this);
          has_prefill_result[entry_idx] = true;
        }
      };

  if (graphable_packed_prefill_iteration &&
      packed_prefill_cuda_graph_mode_ != PackedPrefillCudaGraphMode::kOff) {
    const PackedPrefillGraphShapeInput shape_input = BuildPackedPrefillGraphShapeInput(
        context,
        staged_prefill_batch,
        model_runner_.paged_block_tokens());
    const PackedPrefillGraphPlannedRun plan =
        packed_prefill_graph_runner_.Plan(shape_input, packed_prefill_cuda_graph_mode_);
    result.packed_prefill_cuda_graph.key_repr = plan.decision.key_repr;

    if (!plan.decision.fallback_reason.empty()) {
      result.packed_prefill_cuda_graph.fallback_reason = plan.decision.fallback_reason;
    } else {
      struct PackedPrefillSequenceSnapshot {
        std::int32_t sequence_id = -1;
        std::int32_t seq_len = 0;
        std::vector<std::int32_t> logical_to_physical_block;
      };

      std::vector<PackedPrefillSequenceSnapshot> snapshots;
      for (const PackedPrefillExecutionGroup& execution_group :
           context.packed_prefill_groups) {
        for (std::int32_t entry_idx = execution_group.entry_begin;
             entry_idx < execution_group.entry_end;
             ++entry_idx) {
          const std::int32_t sequence_id =
              context.prefill_entries[static_cast<std::size_t>(entry_idx)].sequence_id;
          bool already_snapshotted = false;
          for (const PackedPrefillSequenceSnapshot& snapshot : snapshots) {
            if (snapshot.sequence_id == sequence_id) {
              already_snapshotted = true;
              break;
            }
          }
          if (already_snapshotted) {
            continue;
          }
          const PredictedAppendResult prediction =
              model_runner_.PredictAppendTokenSlot(sequence_id);
          PackedPrefillSequenceSnapshot snapshot;
          snapshot.sequence_id = sequence_id;
          snapshot.seq_len = prediction.query_position;
          snapshot.logical_to_physical_block = prediction.current_block_table;
          snapshots.push_back(std::move(snapshot));
        }
      }

      auto restore_packed_graph_state = [&]() noexcept {
        BestEffortSynchronize(compute_stream_);
        for (const PackedPrefillSequenceSnapshot& snapshot : snapshots) {
          try {
            model_runner_.RestorePagedSequenceState(
                snapshot.sequence_id,
                snapshot.seq_len,
                snapshot.logical_to_physical_block);
          } catch (...) {
          }
        }
      };

      try {
        for (std::size_t group_idx = 0; group_idx < context.packed_prefill_groups.size();
             ++group_idx) {
          const PackedPrefillExecutionGroup& execution_group =
              context.packed_prefill_groups[group_idx];
          const PackedPrefillGroupExecutionInput group_input = BuildPackedPrefillGroupInput(
              context,
              execution_group,
              staged_prefill_batch.packed_groups[group_idx]);
          const PackedPrefillGroupExecutionOutput group_output =
              model_runner_.RunPackedPrefillGroup(group_input, compute_stream_);
          record_packed_prefill_group_output(execution_group, group_input, group_output);
        }
        for (std::size_t prefill_idx = 0; prefill_idx < covered_prefill_entries; ++prefill_idx) {
          if (!has_prefill_result[prefill_idx]) {
            throw std::runtime_error(
                "packed prefill graph execution did not cover the promised prefill entry prefix");
          }
        }
        result.packed_prefill_cuda_graph.used = true;
        result.packed_prefill_cuda_graph.cache_hit = plan.decision.cache_hit;
        result.packed_prefill_cuda_graph.captured = plan.decision.should_capture;
        if (plan.decision.should_capture) {
          packed_prefill_graph_runner_.MarkCaptured(plan.key);
        }
        finalize_prefill_results();
        return result;
      } catch (...) {
        packed_prefill_graph_runner_.Invalidate(plan.key);
        restore_packed_graph_state();
        if (packed_prefill_cuda_graph_mode_ == PackedPrefillCudaGraphMode::kForce) {
          throw;
        }
        result.used_packed_prefill_execution = false;
        result.packed_prefill_group_execution_count = 0;
        result.packed_prefill_device_path_enabled = false;
        result.kv_cache_device_mirror_used = false;
        result.device_bytes_h2d = 0;
        result.device_bytes_d2h = 0;
        result.device_transfer_bytes_are_lower_bounds = false;
        result.packed_prefill_cuda_kernel_variant =
            PackedPrefillCudaKernelVariant::kNotApplicable;
        result.packed_prefill_cuda_kernel_fallback_reason.clear();
        ordered_prefill_results.assign(context.prefill_entries.size(), PrefillExecutionOutput{});
        has_prefill_result.assign(context.prefill_entries.size(), false);
        result.packed_prefill_cuda_graph.used = false;
        result.packed_prefill_cuda_graph.cache_hit = false;
        result.packed_prefill_cuda_graph.captured = false;
        result.packed_prefill_cuda_graph.fallback_reason = "graph_execution_failed";
      }
    }
  }

  const auto execute_packed_prefill_group =
      [&](const PackedPrefillGroupExecutionInput& group_input) {
        if (result.packed_prefill_execution_mode ==
            PackedPrefillExecutionMode::kGroupCudaBaseline) {
          // The eager fallback path still uses the historical default-stream
          // handoff. The packed-prefill cuda-graph path bypasses this helper
          // and runs directly on compute_stream_.
          MYTRUE_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
          PackedPrefillGroupExecutionOutput group_output =
              model_runner_.RunPackedPrefillGroup(group_input);
          // Hand work back explicitly before later compute_stream_ prefill in
          // the same iteration to avoid relying on implicit stream ordering.
          MYTRUE_CUDA_CHECK(cudaEventRecord(packed_prefill_handoff_event_, nullptr));
          MYTRUE_CUDA_CHECK(
              cudaStreamWaitEvent(compute_stream_, packed_prefill_handoff_event_, 0));
          return group_output;
        }
        return model_runner_.RunPackedPrefillGroup(group_input, compute_stream_);
      };

  for (std::size_t group_idx = 0; group_idx < context.packed_prefill_groups.size(); ++group_idx) {
    const PackedPrefillExecutionGroup& execution_group =
        context.packed_prefill_groups[group_idx];
    const PackedPrefillGroupExecutionInput group_input = BuildPackedPrefillGroupInput(
        context,
        execution_group,
        staged_prefill_batch.packed_groups[group_idx]);
    const PackedPrefillGroupExecutionOutput group_output =
        execute_packed_prefill_group(group_input);
    record_packed_prefill_group_output(execution_group, group_input, group_output);
  }

  for (std::size_t prefill_idx = 0; prefill_idx < covered_prefill_entries; ++prefill_idx) {
    if (!has_prefill_result[prefill_idx]) {
      throw std::runtime_error(
          "packed prefill execution did not cover the promised prefill entry prefix");
    }
  }

  for (std::size_t prefill_idx = covered_prefill_entries;
       prefill_idx < context.prefill_entries.size();
       ++prefill_idx) {
    const PrefillExecutionEntry& entry = context.prefill_entries[prefill_idx];
    const StagedPrefillExecutionMetadataEntry& staged =
        staged_prefill_batch.entries[prefill_idx];
    ValidateStagedPrefillEntryIdentity(entry, staged);

    ModelStepOutput model_output;
    if (entry.prefill_mode == PrefillExecutionMode::kFullPrompt) {
      model_output = model_runner_.RunPrefill(
          entry.prompt_token_ids,
          compute_stream_,
          staged.sequence_id);
    } else {
      model_output = model_runner_.RunPrefillChunk(
          entry.prompt_token_ids,
          staged.chunk_start,
          staged.chunk_end,
          compute_stream_,
          staged.sequence_id);
    }
    ordered_prefill_results[prefill_idx] = BuildPrefillOutput(
        entry,
        staged,
        std::move(model_output),
        *this);
    has_prefill_result[prefill_idx] = true;
  }

  finalize_prefill_results();
  return result;
}

}  // namespace mytrue_vllm
