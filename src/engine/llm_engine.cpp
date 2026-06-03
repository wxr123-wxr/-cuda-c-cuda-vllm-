#include "engine/llm_engine.h"

#include <algorithm>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <unordered_map>

#include "engine/request.h"
#include "engine/request_state.h"
#include "engine/scheduler.h"
#include "runtime/batch_metadata.h"
#include "runtime/model_runner.h"
#include "runtime/predicted_decode_metadata.h"

namespace mytrue_vllm {

namespace {

Request MakeRequest(
    const std::string& request_id,
    const std::vector<std::int32_t>& prompt_token_ids,
    std::int32_t max_new_tokens) {
  Request req;
  req.request_id = request_id;
  req.prompt_token_ids = prompt_token_ids;
  req.all_token_ids = prompt_token_ids;
  req.num_prompt_tokens = static_cast<std::int32_t>(prompt_token_ids.size());
  req.cur_seq_len = req.num_prompt_tokens;
  req.max_new_tokens = max_new_tokens;
  return req;
}

void AppendGenerationStep(
    std::vector<GenerationStep>& steps,
    const std::string& mode,
    const ModelStepOutput& output) {
  GenerationStep step;
  step.step = static_cast<std::int32_t>(steps.size());
  step.mode = mode;
  step.argmax_token_id = output.argmax_token_id;
  step.processed_tokens = output.processed_tokens;
  step.kv_cache_seq_len = output.kv_cache_seq_len;
  step.kv_cache_logical_block_count = output.kv_cache_logical_block_count;
  step.attention_backend = output.attention_backend;
  steps.push_back(step);
}

RequestState& RequestStateForSlot(
    std::vector<RequestState>& request_states,
    std::int32_t request_slot) {
  if (request_slot < 0 ||
      request_slot >= static_cast<std::int32_t>(request_states.size())) {
    throw std::runtime_error("execution referenced an invalid request slot");
  }
  return request_states[request_slot];
}

RequestGenerationResult& RequestResultForSlot(
    std::vector<RequestGenerationResult>& results,
    std::int32_t request_slot) {
  if (request_slot < 0 ||
      request_slot >= static_cast<std::int32_t>(results.size())) {
    throw std::runtime_error("execution referenced an invalid request result slot");
  }
  return results[request_slot];
}

std::int32_t TotalReservedTokens(const std::vector<BatchRequestInput>& requests) {
  std::int32_t total = 0;
  for (const auto& request : requests) {
    total += static_cast<std::int32_t>(request.prompt_token_ids.size()) + request.max_new_tokens;
  }
  return total;
}

std::int32_t PackedPrefillTokenCount(const IterationPlan& plan) {
  std::int32_t total = 0;
  for (const PackedPrefillGroup& group : plan.packed_prefill_groups) {
    total += group.packed_token_count;
  }
  return total;
}

bool RequestHasArrived(const RequestState& request_state, std::int32_t iteration) {
  return request_state.arrival_iteration <= iteration;
}

bool ShouldPreferOrdinaryPrefillGraphPlan(
    const IterationPlan& plan,
    const GenerationConfig& cfg) {
  return cfg.kv_cache_backend_type == KVCacheBackendType::kPaged &&
         cfg.prefill_cuda_graph_mode != PrefillCudaGraphMode::kOff &&
         cfg.packed_prefill_cuda_graph_mode == PackedPrefillCudaGraphMode::kOff &&
         plan.decode_request_ids.empty() &&
         !plan.prefill_chunks.empty();
}

std::string TracePrefillMode(PrefillExecutionMode mode) {
  switch (mode) {
    case PrefillExecutionMode::kFullPrompt:
      return "full";
    case PrefillExecutionMode::kChunked:
      return "chunked";
  }
  throw std::runtime_error("unknown prefill execution mode");
}

std::int64_t NowSteadyMicros() {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

std::int64_t NormalizeEndMicros(
    std::int64_t start_time_us,
    std::int64_t end_time_us) {
  return end_time_us > start_time_us ? end_time_us : start_time_us + 1;
}

}  // namespace

LLMEngine::~LLMEngine() = default;

void LLMEngine::EnsureGPUWorkerLoaded() {
  if (gpu_worker_ != nullptr) {
    return;
  }
  if (model_dir_.empty()) {
    throw std::runtime_error("model is not loaded");
  }

  // Only one heavyweight backend should be resident at a time.
  model_runner_.reset();
  gpu_worker_ = std::make_unique<GPUWorker>();
  gpu_worker_->LoadModel(model_dir_);
  model_config_ = gpu_worker_->config();
}

void LLMEngine::EnsureModelRunnerLoaded() {
  if (model_runner_ != nullptr) {
    return;
  }
  if (model_dir_.empty()) {
    throw std::runtime_error("model is not loaded");
  }

  // Only one heavyweight backend should be resident at a time.
  gpu_worker_.reset();
  model_runner_ = std::make_unique<ModelRunner>();
  model_runner_->Load(model_dir_);
  model_config_ = model_runner_->config();
}

void LLMEngine::LoadModel(const std::string& model_dir) {
  model_dir_ = model_dir;
  model_runner_.reset();
  gpu_worker_ = std::make_unique<GPUWorker>();
  gpu_worker_->LoadModel(model_dir);
  model_config_ = gpu_worker_->config();
}

BatchGenerationResult LLMEngine::GenerateBatch(
    const std::vector<BatchRequestInput>& requests,
    const GenerationConfig& cfg,
    std::int32_t max_running_requests,
    std::int32_t max_batch_tokens,
    BatchGenerationObserver* observer) {
  if (cfg.prefill_chunk_tokens < 0) {
    throw std::runtime_error("prefill_chunk_tokens must be non-negative");
  }
  EnsureGPUWorkerLoaded();
  if (max_running_requests <= 0) {
    throw std::runtime_error("max_running_requests must be positive");
  }
  if (max_batch_tokens <= 0) {
    throw std::runtime_error("max_batch_tokens must be positive");
  }
  if (cfg.kv_cache_backend_type != KVCacheBackendType::kPaged) {
    throw std::runtime_error("GenerateBatch currently requires the paged kv cache backend");
  }

  auto emit_request_event = [&](const RequestState& request_state,
                                const std::string& phase,
                                std::int32_t iteration_index,
                                std::int32_t emitted_token_id,
                                std::int32_t kv_cache_seq_len,
                                std::int64_t event_time_us) {
    if (observer == nullptr) {
      return;
    }
    BatchRequestEvent event;
    event.request_id = request_state.request.request_id;
    event.phase = phase;
    event.iteration = iteration_index;
    event.emitted_token_id = emitted_token_id;
    event.generated_token_count = request_state.request.num_generated_tokens;
    event.kv_cache_seq_len = kv_cache_seq_len;
    event.event_time_us = event_time_us;
    observer->OnRequestEvent(event);
  };

  BatchGenerationResult batch_result;
  batch_result.validation_summary.batch_start_time_us = NowSteadyMicros();
  if (requests.empty()) {
    batch_result.validation_summary.batch_end_time_us = NormalizeEndMicros(
        batch_result.validation_summary.batch_start_time_us,
        NowSteadyMicros());
    batch_result.validation_summary.batch_duration_us =
        batch_result.validation_summary.batch_end_time_us -
        batch_result.validation_summary.batch_start_time_us;
    return batch_result;
  }

  const std::int32_t effective_prefill_chunk_tokens =
      cfg.prefill_chunk_tokens > 0 ? cfg.prefill_chunk_tokens : max_batch_tokens;
  SchedulerConfig scheduler_cfg;
  scheduler_cfg.max_running_requests = max_running_requests;
  scheduler_cfg.max_batch_tokens = max_batch_tokens;
  scheduler_cfg.prefill_chunk_tokens = effective_prefill_chunk_tokens;
  Scheduler scheduler(scheduler_cfg);

  gpu_worker_->SetPackedPrefillExecutionMode(cfg.packed_prefill_execution_mode);
  gpu_worker_->SetPackedPrefillCudaKernelMode(cfg.packed_prefill_cuda_kernel_mode);
  gpu_worker_->SetDecodeCudaGraphMode(cfg.decode_cuda_graph_mode);
  gpu_worker_->SetPrefillCudaGraphMode(cfg.prefill_cuda_graph_mode);
  gpu_worker_->SetPackedPrefillCudaGraphMode(cfg.packed_prefill_cuda_graph_mode);
  gpu_worker_->Prepare(TotalReservedTokens(requests), cfg.kv_cache_backend_type);

  std::vector<RequestState> request_states;
  request_states.reserve(requests.size());
  batch_result.requests.reserve(requests.size());
  for (std::size_t request_idx = 0; request_idx < requests.size(); ++request_idx) {
    const auto& input = requests[request_idx];
    if (input.max_new_tokens < 0) {
      throw std::runtime_error("request max_new_tokens must be non-negative");
    }
    if (input.prompt_token_ids.empty()) {
      throw std::runtime_error("request prompt_token_ids must not be empty");
    }

    Request req = MakeRequest(input.request_id, input.prompt_token_ids, input.max_new_tokens);
    const std::int32_t sequence_id =
        input.max_new_tokens == 0 ? -1 : gpu_worker_->CreateSequence();
    RequestState request_state = RequestState::FromRequest(
        std::move(req),
        static_cast<std::int32_t>(request_idx),
        input.arrival_iteration,
        sequence_id);
    if (input.max_new_tokens == 0) {
      request_state.request.finished = true;
      request_state.scheduler_state = SchedulerState::kFinished;
    }
    request_states.push_back(std::move(request_state));

    RequestGenerationResult result;
    result.request_id = input.request_id;
    batch_result.requests.push_back(std::move(result));
  }

  auto record_released_blocks = [&](
      BatchIterationTrace& iteration_trace,
      const RequestState& request_state,
      const std::vector<std::int32_t>& physical_blocks) {
    BatchIterationTrace::ReleasedBlocksTrace trace;
    trace.request_id = request_state.request.request_id;
    trace.physical_blocks = physical_blocks;
    iteration_trace.released_blocks.push_back(std::move(trace));
  };

  auto finish_request = [&](
      RequestState& request_state,
      BatchIterationTrace& iteration_trace,
      std::vector<std::int32_t>& sequences_to_release,
      std::int32_t iteration_index) {
    std::vector<std::int32_t> physical_blocks;
    if (request_state.sequence_id >= 0) {
      physical_blocks = gpu_worker_->SequencePhysicalBlocks(request_state.sequence_id);
    }
    if (!physical_blocks.empty()) {
      record_released_blocks(iteration_trace, request_state, physical_blocks);
    }
    request_state.finish_time_us = NowSteadyMicros();
    request_state.request.finished = true;
    request_state.scheduler_state = SchedulerState::kFinished;
    emit_request_event(
        request_state,
        "finished",
        iteration_index,
        -1,
        request_state.request.cur_seq_len,
        request_state.finish_time_us);
    if (request_state.sequence_id >= 0) {
      sequences_to_release.push_back(request_state.sequence_id);
    }
  };

  auto mark_first_token_emitted = [&](RequestState& request_state, std::int64_t event_time_us) {
    if (!request_state.first_token_emitted) {
      request_state.first_token_emitted = true;
      request_state.first_token_time_us = event_time_us;
    }
  };

  std::int32_t iteration = 0;
  while (true) {
    bool all_finished = true;
    std::vector<RequestState*> active_requests;
    for (auto& request_state : request_states) {
      if (!request_state.IsFinished() && RequestHasArrived(request_state, iteration)) {
        all_finished = false;
        if (!request_state.admitted) {
          request_state.admitted = true;
          request_state.admission_time_us = NowSteadyMicros();
          emit_request_event(
              request_state,
              "admitted",
              iteration,
              -1,
              request_state.request.cur_seq_len,
              request_state.admission_time_us);
        }
        active_requests.push_back(&request_state);
      } else if (!request_state.IsFinished()) {
        all_finished = false;
      }
    }
    if (all_finished) {
      break;
    }
    if (active_requests.empty()) {
      ++iteration;
      continue;
    }

    IterationPlan plan = scheduler.BuildIterationPlan(active_requests);
    if (plan.total_token_count <= 0) {
      throw std::runtime_error("scheduler produced an empty iteration plan");
    }
    if (ShouldPreferOrdinaryPrefillGraphPlan(plan, cfg)) {
      plan.packed_prefill_groups.clear();
    }

    std::unordered_map<std::int32_t, std::vector<std::int32_t>> sequence_block_tables;
    for (RequestState* request_state : active_requests) {
      sequence_block_tables.emplace(
          request_state->sequence_id,
          gpu_worker_->SequencePhysicalBlocks(request_state->sequence_id));
    }
    BatchMetadata batch_metadata;
    batch_metadata.Build(plan, active_requests, sequence_block_tables);
    std::unordered_map<std::int32_t, PredictedAppendResult> decode_predictions;
    for (const auto& entry : batch_metadata.decode_entries()) {
      decode_predictions.emplace(
          entry.sequence_id,
          gpu_worker_->PredictAppendTokenSlot(entry.sequence_id));
    }
    PredictedDecodeBatchMetadata predicted_metadata;
    predicted_metadata.Build(batch_metadata, decode_predictions);
    const BatchExecutionContext execution_context = BuildBatchExecutionContext(
        plan,
        active_requests,
        batch_metadata,
        predicted_metadata);
    const std::int64_t iteration_execute_start_us = NowSteadyMicros();
    const IterationExecutionResult execution_result =
        gpu_worker_->ExecuteIteration(execution_context);
    const std::int64_t iteration_execute_end_us = NormalizeEndMicros(
        iteration_execute_start_us,
        NowSteadyMicros());
    const PagedKVRuntimeStats paged_runtime_stats = gpu_worker_->PagedRuntimeStats();

    BatchIterationTrace iteration_trace;
    iteration_trace.iteration = iteration;
    iteration_trace.batch_kind = ToString(execution_result.batch_kind);
    iteration_trace.decode_request_ids = plan.decode_request_ids;
    iteration_trace.iteration_execute_start_us = iteration_execute_start_us;
    iteration_trace.iteration_execute_end_us = iteration_execute_end_us;
    iteration_trace.iteration_execute_duration_us =
        iteration_execute_end_us - iteration_execute_start_us;
    iteration_trace.paged_kv_active_physical_block_count =
        paged_runtime_stats.active_physical_block_count;
    iteration_trace.paged_kv_active_block_capacity_tokens =
        paged_runtime_stats.active_block_capacity_tokens;
    iteration_trace.paged_kv_live_token_count =
        paged_runtime_stats.live_token_count;
    iteration_trace.paged_kv_slack_token_count =
        paged_runtime_stats.slack_token_count;
    iteration_trace.metadata_bytes =
        execution_result.metadata_transfer.metadata_bytes;
    iteration_trace.metadata_copy_count =
        execution_result.metadata_transfer.metadata_copy_count;
    iteration_trace.device_buffer_resized =
        execution_result.metadata_transfer.device_buffer_resized;
    iteration_trace.decode_request_count =
        static_cast<std::int32_t>(execution_result.decode_results.size());
    iteration_trace.prefill_chunk_count =
        static_cast<std::int32_t>(execution_result.prefill_results.size());
    iteration_trace.packed_prefill_execution_used =
        execution_result.used_packed_prefill_execution;
    iteration_trace.packed_prefill_group_execution_count =
        execution_result.packed_prefill_group_execution_count;
    iteration_trace.packed_prefill_execution_backend =
        PackedPrefillExecutionModeName(
            execution_result.packed_prefill_execution_mode);
    iteration_trace.packed_prefill_cuda_kernel_variant =
        PackedPrefillCudaKernelVariantName(
            execution_result.packed_prefill_cuda_kernel_variant);
    iteration_trace.packed_prefill_cuda_kernel_fallback_reason =
        execution_result.packed_prefill_cuda_kernel_fallback_reason;
    iteration_trace.packed_prefill_device_path_enabled =
        execution_result.packed_prefill_device_path_enabled;
    iteration_trace.kv_cache_device_mirror_used =
        execution_result.kv_cache_device_mirror_used;
    iteration_trace.device_bytes_h2d = execution_result.device_bytes_h2d;
    iteration_trace.device_bytes_d2h = execution_result.device_bytes_d2h;
    iteration_trace.device_transfer_bytes_are_lower_bounds =
        execution_result.device_transfer_bytes_are_lower_bounds;
    iteration_trace.packed_prefill_token_count = PackedPrefillTokenCount(plan);
    iteration_trace.decode_cuda_graph_mode =
        DecodeCudaGraphModeName(execution_result.decode_cuda_graph.mode);
    iteration_trace.decode_cuda_graph_used =
        execution_result.decode_cuda_graph.used;
    iteration_trace.decode_cuda_graph_cache_hit =
        execution_result.decode_cuda_graph.cache_hit;
    iteration_trace.decode_cuda_graph_captured =
        execution_result.decode_cuda_graph.captured;
    iteration_trace.decode_cuda_graph_fallback_reason =
        execution_result.decode_cuda_graph.fallback_reason;
    iteration_trace.decode_cuda_graph_key_repr =
        execution_result.decode_cuda_graph.key_repr;
    iteration_trace.prefill_cuda_graph_mode =
        PrefillCudaGraphModeName(execution_result.prefill_cuda_graph.mode);
    iteration_trace.prefill_cuda_graph_used =
        execution_result.prefill_cuda_graph.used;
    iteration_trace.prefill_cuda_graph_cache_hit =
        execution_result.prefill_cuda_graph.cache_hit;
    iteration_trace.prefill_cuda_graph_captured =
        execution_result.prefill_cuda_graph.captured;
    iteration_trace.prefill_cuda_graph_fallback_reason =
        execution_result.prefill_cuda_graph.fallback_reason;
    iteration_trace.prefill_cuda_graph_key_repr =
        execution_result.prefill_cuda_graph.key_repr;
    iteration_trace.packed_prefill_cuda_graph_mode =
        PackedPrefillCudaGraphModeName(
            execution_result.packed_prefill_cuda_graph.mode);
    iteration_trace.packed_prefill_cuda_graph_used =
        execution_result.packed_prefill_cuda_graph.used;
    iteration_trace.packed_prefill_cuda_graph_cache_hit =
        execution_result.packed_prefill_cuda_graph.cache_hit;
    iteration_trace.packed_prefill_cuda_graph_captured =
        execution_result.packed_prefill_cuda_graph.captured;
    iteration_trace.packed_prefill_cuda_graph_fallback_reason =
        execution_result.packed_prefill_cuda_graph.fallback_reason;
    iteration_trace.packed_prefill_cuda_graph_key_repr =
        execution_result.packed_prefill_cuda_graph.key_repr;
    iteration_trace.total_token_count = plan.total_token_count;
    for (const auto& chunk : plan.prefill_chunks) {
      BatchIterationTrace::PrefillChunkTrace trace;
      trace.request_id = chunk.request_id;
      trace.chunk_start = chunk.chunk_start;
      trace.chunk_end = chunk.chunk_end;
      iteration_trace.prefill_chunks.push_back(std::move(trace));
    }
    for (const auto& group : plan.packed_prefill_groups) {
      BatchIterationTrace::PackedPrefillGroupTrace group_trace;
      group_trace.packed_token_count = group.packed_token_count;
      for (const auto& segment : group.segments) {
        BatchIterationTrace::PackedPrefillSegmentTrace segment_trace;
        segment_trace.request_id = segment.request_id;
        segment_trace.chunk_start = segment.chunk_start;
        segment_trace.chunk_end = segment.chunk_end;
        segment_trace.packed_token_begin = segment.packed_token_begin;
        segment_trace.packed_token_end = segment.packed_token_end;
        group_trace.segments.push_back(std::move(segment_trace));
      }
      iteration_trace.packed_prefill_segment_count +=
          static_cast<std::int32_t>(group_trace.segments.size());
      iteration_trace.packed_prefill_groups.push_back(std::move(group_trace));
    }
    iteration_trace.packed_prefill_group_count =
        static_cast<std::int32_t>(iteration_trace.packed_prefill_groups.size());

    batch_result.validation_summary.block_tokens = paged_runtime_stats.block_tokens;
    batch_result.validation_summary.total_block_count =
        paged_runtime_stats.total_block_count;
    batch_result.validation_summary.runtime_block_allocation_count =
        paged_runtime_stats.runtime_block_allocation_count;
    batch_result.validation_summary.peak_active_physical_block_count = std::max(
        batch_result.validation_summary.peak_active_physical_block_count,
        paged_runtime_stats.active_physical_block_count);
    batch_result.validation_summary.peak_active_block_capacity_tokens = std::max(
        batch_result.validation_summary.peak_active_block_capacity_tokens,
        paged_runtime_stats.active_block_capacity_tokens);
    batch_result.validation_summary.peak_live_token_count = std::max(
        batch_result.validation_summary.peak_live_token_count,
        paged_runtime_stats.live_token_count);
    batch_result.validation_summary.peak_slack_token_count = std::max(
        batch_result.validation_summary.peak_slack_token_count,
        paged_runtime_stats.slack_token_count);

    if (execution_result.decode_results.size() !=
        execution_context.decode_entries.size()) {
      throw std::runtime_error("decode execution result size does not match planned entries");
    }
    if (execution_result.prefill_results.size() !=
        execution_context.prefill_entries.size()) {
      throw std::runtime_error("prefill execution result size does not match planned entries");
    }

    std::vector<std::int32_t> sequences_to_release;

    for (std::size_t decode_idx = 0;
         decode_idx < execution_result.decode_results.size();
         ++decode_idx) {
      const DecodeExecutionOutput& decode_output =
          execution_result.decode_results[decode_idx];
      const DecodeExecutionEntry& decode_entry =
          execution_context.decode_entries[decode_idx];
      RequestState& request_state =
          RequestStateForSlot(request_states, decode_output.request_slot);
      RequestGenerationResult& request_result = RequestResultForSlot(
          batch_result.requests,
          decode_output.request_slot);
      if (request_state.request.request_id != decode_output.request_id ||
          request_result.request_id != decode_output.request_id ||
          decode_entry.request_id != decode_output.request_id) {
        throw std::runtime_error("decode execution result request identity mismatch");
      }
      if (request_state.request.generated_token_ids.empty()) {
        throw std::runtime_error("decode request does not have a previous generated token");
      }
      if (!decode_output.model_output.has_actual_decode_metadata) {
        throw std::runtime_error("paged batch decode did not return actual decode metadata");
      }

      BatchIterationTrace::DecodeMetadataTrace trace;
      trace.request_id = decode_output.request_id;
      trace.predicted_query_position = decode_entry.query_position;
      trace.predicted_kv_seq_len = decode_entry.kv_seq_len;
      trace.predicted_block_table.assign(
          execution_context.decode_host.block_tables.begin() +
              decode_entry.block_table_begin,
          execution_context.decode_host.block_tables.begin() +
              decode_entry.block_table_end);
      trace.actual_query_position =
          decode_output.model_output.actual_decode_query_position;
      trace.actual_kv_seq_len = decode_output.model_output.actual_decode_kv_seq_len;
      trace.actual_block_table = decode_output.model_output.actual_decode_block_table;
      trace.reservation_added_block = decode_output.reservation_added_block;
      trace.prediction_matches_actual =
          trace.predicted_query_position == trace.actual_query_position &&
          trace.predicted_kv_seq_len == trace.actual_kv_seq_len &&
          trace.predicted_block_table == trace.actual_block_table;
      if (!trace.prediction_matches_actual) {
        throw std::runtime_error("predicted decode metadata does not match actual execution");
      }
      iteration_trace.decode_metadata_traces.push_back(std::move(trace));

      const std::int64_t decode_event_time_us = NowSteadyMicros();
      mark_first_token_emitted(request_state, decode_event_time_us);
      request_state.request.AppendGeneratedToken(decode_output.model_output.argmax_token_id);
      request_result.generated_token_ids.push_back(
          decode_output.model_output.argmax_token_id);
      AppendGenerationStep(request_result.steps, "decode", decode_output.model_output);
      emit_request_event(
          request_state,
          "decode",
          iteration,
          decode_output.model_output.argmax_token_id,
          decode_output.model_output.kv_cache_seq_len,
          decode_event_time_us);

      if ((cfg.eos_token_id >= 0 &&
           decode_output.model_output.argmax_token_id == cfg.eos_token_id) ||
          request_state.request.num_generated_tokens >=
              request_state.request.max_new_tokens) {
        finish_request(request_state, iteration_trace, sequences_to_release, iteration);
      } else {
        request_state.scheduler_state = SchedulerState::kReadyDecode;
      }
    }

    for (std::size_t prefill_idx = 0;
         prefill_idx < execution_result.prefill_results.size();
         ++prefill_idx) {
      const PrefillExecutionOutput& prefill_output =
          execution_result.prefill_results[prefill_idx];
      RequestState& request_state =
          RequestStateForSlot(request_states, prefill_output.request_slot);
      RequestGenerationResult& request_result = RequestResultForSlot(
          batch_result.requests,
          prefill_output.request_slot);
      BatchIterationTrace::PrefillChunkTrace& trace =
          iteration_trace.prefill_chunks[prefill_idx];
      if (request_state.request.request_id != prefill_output.request_id ||
          request_result.request_id != prefill_output.request_id ||
          trace.request_id != prefill_output.request_id) {
        throw std::runtime_error("prefill execution result request identity mismatch");
      }

      trace.physical_blocks = prefill_output.physical_blocks;
      trace.prefill_mode = TracePrefillMode(prefill_output.prefill_mode);
      if (prefill_output.prefill_mode == PrefillExecutionMode::kFullPrompt) {
        ++iteration_trace.full_prefill_count;
      } else {
        ++iteration_trace.chunked_prefill_count;
      }
      request_state.num_prompt_tokens_consumed = prefill_output.chunk_end;

      ModelStepOutput request_prefill_output = prefill_output.model_output;
      if (prefill_output.chunk_end < request_state.request.num_prompt_tokens) {
        request_prefill_output.argmax_token_id = -1;
        request_state.scheduler_state = SchedulerState::kRunningPrefill;
        AppendGenerationStep(request_result.steps, "prefill", request_prefill_output);
        continue;
      }

      const std::int64_t prefill_event_time_us = NowSteadyMicros();
      AppendGenerationStep(request_result.steps, "prefill", request_prefill_output);
      mark_first_token_emitted(request_state, prefill_event_time_us);
      request_state.request.AppendGeneratedToken(request_prefill_output.argmax_token_id);
      request_result.generated_token_ids.push_back(
          request_prefill_output.argmax_token_id);
      emit_request_event(
          request_state,
          "prefill",
          iteration,
          request_prefill_output.argmax_token_id,
          request_prefill_output.kv_cache_seq_len,
          prefill_event_time_us);

      if ((cfg.eos_token_id >= 0 &&
           request_prefill_output.argmax_token_id == cfg.eos_token_id) ||
          request_state.request.num_generated_tokens >=
              request_state.request.max_new_tokens) {
        finish_request(request_state, iteration_trace, sequences_to_release, iteration);
      } else {
        request_state.scheduler_state = SchedulerState::kReadyDecode;
      }
    }

    for (const std::int32_t sequence_id : sequences_to_release) {
      gpu_worker_->ReleaseSequence(sequence_id);
    }

    batch_result.iterations.push_back(std::move(iteration_trace));
    ++iteration;
  }

  const PagedKVRuntimeStats final_paged_runtime_stats = gpu_worker_->PagedRuntimeStats();
  batch_result.validation_summary.batch_end_time_us = NormalizeEndMicros(
      batch_result.validation_summary.batch_start_time_us,
      NowSteadyMicros());
  batch_result.validation_summary.batch_duration_us =
      batch_result.validation_summary.batch_end_time_us -
      batch_result.validation_summary.batch_start_time_us;
  batch_result.validation_summary.block_tokens = final_paged_runtime_stats.block_tokens;
  batch_result.validation_summary.total_block_count =
      final_paged_runtime_stats.total_block_count;
  batch_result.validation_summary.final_free_block_count =
      final_paged_runtime_stats.free_block_count;
  batch_result.validation_summary.runtime_block_allocation_count =
      final_paged_runtime_stats.runtime_block_allocation_count;

  for (std::size_t request_idx = 0; request_idx < request_states.size(); ++request_idx) {
    const RequestState& request_state = request_states[request_idx];
    RequestGenerationResult& request_result = batch_result.requests[request_idx];
    request_result.validation.admitted = request_state.admitted;
    request_result.validation.admission_time_us = request_state.admission_time_us;
    request_result.validation.first_token_time_us = request_state.first_token_time_us;
    request_result.validation.finish_time_us = request_state.finish_time_us;
    request_result.validation.generated_token_count = static_cast<std::int32_t>(
        request_result.generated_token_ids.size());
    request_result.validation.ttft_us = -1;
    if (request_result.validation.admission_time_us >= 0 &&
        request_result.validation.first_token_time_us >= 0) {
      request_result.validation.ttft_us =
          request_result.validation.first_token_time_us -
          request_result.validation.admission_time_us;
    }
    request_result.validation.tpot_us = 0;
    if (request_result.validation.finish_time_us >= 0 &&
        request_result.validation.first_token_time_us >= 0 &&
        request_result.validation.generated_token_count > 1) {
      request_result.validation.tpot_us =
          (request_result.validation.finish_time_us -
           request_result.validation.first_token_time_us) /
          (request_result.validation.generated_token_count - 1);
    }
  }

  return batch_result;
}

BatchGenerationResult LLMEngine::GenerateBatch(
    const std::vector<BatchRequestInput>& requests,
    const GenerationConfig& cfg,
    std::int32_t max_running_requests,
    std::int32_t max_batch_tokens) {
  return GenerateBatch(
      requests,
      cfg,
      max_running_requests,
      max_batch_tokens,
      nullptr);
}

GenerationResult LLMEngine::Generate(
    const std::vector<std::int32_t>& prompt_token_ids,
    const GenerationConfig& cfg) {
  if (cfg.max_new_tokens < 0) {
    throw std::runtime_error("max_new_tokens must be non-negative");
  }
  if (cfg.prefill_chunk_tokens < 0) {
    throw std::runtime_error("prefill_chunk_tokens must be non-negative");
  }
  if (cfg.prefill_cuda_graph_mode != PrefillCudaGraphMode::kAuto) {
    throw std::runtime_error(
        "prefill_cuda_graph_mode is currently supported only on the batch "
        "GenerateBatch path");
  }
  if (cfg.packed_prefill_cuda_graph_mode != PackedPrefillCudaGraphMode::kAuto) {
    throw std::runtime_error(
        "packed_prefill_cuda_graph_mode is currently supported only on the "
        "batch GenerateBatch path");
  }
  if (model_dir_.empty()) {
    throw std::runtime_error("model is not loaded");
  }

  GenerationResult result;
  if (cfg.max_new_tokens == 0) {
    return result;
  }

  EnsureModelRunnerLoaded();
  model_runner_->SetPackedPrefillExecutionMode(cfg.packed_prefill_execution_mode);
  model_runner_->SetPackedPrefillCudaKernelMode(cfg.packed_prefill_cuda_kernel_mode);

  Request req;
  req.request_id = "req-0";
  req.prompt_token_ids = prompt_token_ids;
  req.all_token_ids = prompt_token_ids;
  req.num_prompt_tokens = static_cast<std::int32_t>(prompt_token_ids.size());
  req.cur_seq_len = req.num_prompt_tokens;
  req.max_new_tokens = cfg.max_new_tokens;

  model_runner_->Prepare(req.cur_seq_len + cfg.max_new_tokens, cfg.kv_cache_backend_type);
  const bool use_paged_sequence =
      cfg.kv_cache_backend_type == KVCacheBackendType::kPaged;
  const std::int32_t sequence_id =
      use_paged_sequence ? model_runner_->CreateSequence() : -1;
  const bool use_chunked_prefill =
      use_paged_sequence && cfg.prefill_chunk_tokens > 0 &&
      cfg.prefill_chunk_tokens < req.num_prompt_tokens;

  auto append_step = [&](const std::string& mode, const ModelStepOutput& output) {
    AppendGenerationStep(result.steps, mode, output);
  };

  ModelStepOutput prefill_output;
  if (use_chunked_prefill) {
    for (std::int32_t chunk_start = 0; chunk_start < req.num_prompt_tokens;
         chunk_start += cfg.prefill_chunk_tokens) {
      const std::int32_t chunk_end =
          std::min(chunk_start + cfg.prefill_chunk_tokens, req.num_prompt_tokens);
      ModelStepOutput chunk_output = model_runner_->RunPrefillChunk(
          prompt_token_ids,
          chunk_start,
          chunk_end,
          sequence_id);
      if (chunk_end < req.num_prompt_tokens) {
        chunk_output.argmax_token_id = -1;
      }
      append_step("prefill", chunk_output);
      if (chunk_end == req.num_prompt_tokens) {
        prefill_output = chunk_output;
      }
    }
  } else {
    prefill_output = model_runner_->RunPrefill(prompt_token_ids, sequence_id);
    append_step("prefill", prefill_output);
  }

  req.AppendGeneratedToken(prefill_output.argmax_token_id);
  result.generated_token_ids.push_back(prefill_output.argmax_token_id);

  if (cfg.eos_token_id >= 0 && prefill_output.argmax_token_id == cfg.eos_token_id) {
    return result;
  }

  while (req.num_generated_tokens < cfg.max_new_tokens) {
    const ModelStepOutput decode_output = model_runner_->RunDecodeStep(
        req.generated_token_ids.back(),
        req.cur_seq_len - 1,
        sequence_id);
    req.AppendGeneratedToken(decode_output.argmax_token_id);
    result.generated_token_ids.push_back(decode_output.argmax_token_id);
    append_step("decode", decode_output);

    if (cfg.eos_token_id >= 0 && decode_output.argmax_token_id == cfg.eos_token_id) {
      break;
    }
  }

  return result;
}

}  // namespace mytrue_vllm
