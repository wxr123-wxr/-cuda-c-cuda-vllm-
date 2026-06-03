#include "engine/request_state.h"

#include <algorithm>
#include <utility>

namespace mytrue_vllm {

RequestState RequestState::FromRequest(
    Request request,
    std::int32_t arrival_order,
    std::int32_t arrival_iteration,
    std::int32_t sequence_id) {
  RequestState state;
  state.request = std::move(request);
  state.arrival_order = arrival_order;
  state.arrival_iteration = arrival_iteration;
  state.sequence_id = sequence_id;
  state.admitted = false;
  state.first_token_emitted = false;
  state.admission_time_us = -1;
  state.first_token_time_us = -1;
  state.finish_time_us = -1;
  state.scheduler_state =
      state.request.num_prompt_tokens > 0 ? SchedulerState::kWaitingPrefill
                                          : SchedulerState::kReadyDecode;
  return state;
}

std::int32_t RequestState::RemainingPromptTokens() const {
  return std::max<std::int32_t>(0, request.num_prompt_tokens - num_prompt_tokens_consumed);
}

bool RequestState::HasPendingPrefill() const {
  return RemainingPromptTokens() > 0 &&
         (scheduler_state == SchedulerState::kWaitingPrefill ||
          scheduler_state == SchedulerState::kRunningPrefill);
}

bool RequestState::IsDecodeReady() const {
  return !IsFinished() && scheduler_state == SchedulerState::kReadyDecode;
}

bool RequestState::IsFinished() const {
  return request.finished || scheduler_state == SchedulerState::kFinished;
}

}  // namespace mytrue_vllm
