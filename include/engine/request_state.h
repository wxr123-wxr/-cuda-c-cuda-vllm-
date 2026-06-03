#pragma once

#include <cstdint>

#include "engine/request.h"

namespace mytrue_vllm {

enum class SchedulerState : std::int32_t {
  kWaitingPrefill = 0,
  kRunningPrefill = 1,
  kReadyDecode = 2,
  kFinished = 3,
};

struct RequestState {
  Request request;
  std::int32_t num_prompt_tokens_consumed = 0;
  SchedulerState scheduler_state = SchedulerState::kWaitingPrefill;
  std::int32_t arrival_order = 0;
  std::int32_t arrival_iteration = 0;
  std::int32_t sequence_id = -1;
  bool admitted = false;
  bool first_token_emitted = false;
  std::int64_t admission_time_us = -1;
  std::int64_t first_token_time_us = -1;
  std::int64_t finish_time_us = -1;

  static RequestState FromRequest(
      Request request,
      std::int32_t arrival_order,
      std::int32_t arrival_iteration,
      std::int32_t sequence_id);

  std::int32_t RemainingPromptTokens() const;
  bool HasPendingPrefill() const;
  bool IsDecodeReady() const;
  bool IsFinished() const;
};

}  // namespace mytrue_vllm
