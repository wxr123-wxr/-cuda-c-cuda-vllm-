#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "engine/request_state.h"

namespace mytrue_vllm {

struct SchedulerConfig {
  std::int32_t max_running_requests = 0;
  std::int32_t max_batch_tokens = 0;
  std::int32_t prefill_chunk_tokens = 0;
};

struct PrefillChunk {
  std::string request_id;
  std::int32_t sequence_id = -1;
  std::int32_t chunk_start = 0;
  std::int32_t chunk_end = 0;
};

struct PackedPrefillSegment {
  std::string request_id;
  std::int32_t sequence_id = -1;
  std::int32_t chunk_start = 0;
  std::int32_t chunk_end = 0;
  std::int32_t packed_token_begin = 0;
  std::int32_t packed_token_end = 0;
};

struct PackedPrefillGroup {
  std::vector<PackedPrefillSegment> segments;
  std::int32_t packed_token_count = 0;
};

struct IterationPlan {
  std::vector<std::string> decode_request_ids;
  std::vector<PrefillChunk> prefill_chunks;
  std::vector<PackedPrefillGroup> packed_prefill_groups;
  std::int32_t total_token_count = 0;
};

class Scheduler {
 public:
  explicit Scheduler(SchedulerConfig cfg);

  const SchedulerConfig& config() const;
  IterationPlan BuildIterationPlan(const std::vector<RequestState*>& requests) const;

 private:
  SchedulerConfig cfg_;
};

}  // namespace mytrue_vllm
