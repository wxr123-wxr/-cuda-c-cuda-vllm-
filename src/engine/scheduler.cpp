#include "engine/scheduler.h"

#include <algorithm>
#include <stdexcept>

namespace mytrue_vllm {

namespace {

std::vector<PackedPrefillGroup> BuildPackedPrefillGroups(
    const std::vector<PrefillChunk>& prefill_chunks) {
  if (prefill_chunks.empty()) {
    return {};
  }

  PackedPrefillGroup group;
  std::int32_t packed_cursor = 0;
  for (const PrefillChunk& chunk : prefill_chunks) {
    const std::int32_t chunk_token_count = chunk.chunk_end - chunk.chunk_start;
    if (chunk_token_count <= 0) {
      continue;
    }

    PackedPrefillSegment segment;
    segment.request_id = chunk.request_id;
    segment.sequence_id = chunk.sequence_id;
    segment.chunk_start = chunk.chunk_start;
    segment.chunk_end = chunk.chunk_end;
    segment.packed_token_begin = packed_cursor;
    packed_cursor += chunk_token_count;
    segment.packed_token_end = packed_cursor;
    group.segments.push_back(segment);
  }

  group.packed_token_count = packed_cursor;
  if (group.segments.empty()) {
    return {};
  }
  return {group};
}

}  // namespace

Scheduler::Scheduler(SchedulerConfig cfg) : cfg_(cfg) {
  if (cfg_.max_running_requests <= 0) {
    throw std::runtime_error("max_running_requests must be positive");
  }
  if (cfg_.max_batch_tokens <= 0) {
    throw std::runtime_error("max_batch_tokens must be positive");
  }
  if (cfg_.prefill_chunk_tokens <= 0) {
    throw std::runtime_error("prefill_chunk_tokens must be positive");
  }
}

const SchedulerConfig& Scheduler::config() const {
  return cfg_;
}

IterationPlan Scheduler::BuildIterationPlan(
    const std::vector<RequestState*>& requests) const {
  std::vector<RequestState*> sorted_requests;
  sorted_requests.reserve(requests.size());
  for (RequestState* request_state : requests) {
    if (request_state != nullptr && !request_state->IsFinished()) {
      sorted_requests.push_back(request_state);
    }
  }

  std::sort(
      sorted_requests.begin(),
      sorted_requests.end(),
      [](const RequestState* lhs, const RequestState* rhs) {
        return lhs->arrival_order < rhs->arrival_order;
      });

  std::vector<RequestState*> decode_candidates;
  std::vector<RequestState*> running_prefill_candidates;
  std::vector<RequestState*> waiting_prefill_candidates;
  for (RequestState* request_state : sorted_requests) {
    if (request_state->IsDecodeReady()) {
      decode_candidates.push_back(request_state);
      continue;
    }
    if (!request_state->HasPendingPrefill()) {
      continue;
    }
    if (request_state->scheduler_state == SchedulerState::kRunningPrefill) {
      running_prefill_candidates.push_back(request_state);
    } else if (request_state->scheduler_state == SchedulerState::kWaitingPrefill) {
      waiting_prefill_candidates.push_back(request_state);
    }
  }

  std::vector<RequestState*> active_decode_requests;
  std::vector<RequestState*> active_prefill_requests;
  const std::int32_t decode_slots = std::min(
      cfg_.max_running_requests,
      static_cast<std::int32_t>(decode_candidates.size()));
  active_decode_requests.insert(
      active_decode_requests.end(),
      decode_candidates.begin(),
      decode_candidates.begin() + decode_slots);

  std::int32_t remaining_slots =
      cfg_.max_running_requests - static_cast<std::int32_t>(active_decode_requests.size());

  auto admit_prefill_requests = [&](const std::vector<RequestState*>& candidates) {
    for (RequestState* request_state : candidates) {
      if (remaining_slots <= 0) {
        break;
      }
      active_prefill_requests.push_back(request_state);
      --remaining_slots;
    }
  };

  admit_prefill_requests(running_prefill_candidates);
  admit_prefill_requests(waiting_prefill_candidates);

  IterationPlan plan;
  for (RequestState* request_state : active_decode_requests) {
    if (plan.total_token_count >= cfg_.max_batch_tokens) {
      break;
    }
    plan.decode_request_ids.push_back(request_state->request.request_id);
    ++plan.total_token_count;
  }

  for (RequestState* request_state : active_prefill_requests) {
    const std::int32_t remaining_budget = cfg_.max_batch_tokens - plan.total_token_count;
    if (remaining_budget <= 0) {
      break;
    }

    const std::int32_t chunk_start = request_state->num_prompt_tokens_consumed;
    const std::int32_t chunk_tokens = std::min(
        request_state->RemainingPromptTokens(),
        std::min(cfg_.prefill_chunk_tokens, remaining_budget));
    if (chunk_tokens <= 0) {
      continue;
    }

    PrefillChunk chunk;
    chunk.request_id = request_state->request.request_id;
    chunk.sequence_id = request_state->sequence_id;
    chunk.chunk_start = chunk_start;
    chunk.chunk_end = chunk_start + chunk_tokens;
    plan.prefill_chunks.push_back(chunk);
    plan.total_token_count += chunk_tokens;
  }

  plan.packed_prefill_groups = BuildPackedPrefillGroups(plan.prefill_chunks);
  return plan;
}

}  // namespace mytrue_vllm
