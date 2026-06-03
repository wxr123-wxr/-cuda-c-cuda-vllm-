#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mytrue_vllm {

struct FullPrefillHostMetadataBuffer {
  std::vector<std::int32_t> sequence_ids;
  std::vector<std::int32_t> chunk_starts;
  std::vector<std::int32_t> chunk_ends;
  std::vector<std::int32_t> request_slots;
};

struct SingleFullPrefillExecutionContext {
  std::int32_t request_slot = 0;
  std::int32_t sequence_id = -1;
  std::int32_t chunk_start = 0;
  std::int32_t chunk_end = 0;
  std::vector<std::int32_t> prompt_token_ids;
  FullPrefillHostMetadataBuffer prefill_host;

  void Validate() const;
  std::size_t SerializedMetadataBytes() const;
};

SingleFullPrefillExecutionContext BuildSingleFullPrefillExecutionContext(
    const std::vector<std::int32_t>& prompt_token_ids,
    std::int32_t sequence_id,
    std::int32_t request_slot = 0);

}  // namespace mytrue_vllm
