#include "runtime/full_prefill_execution_context.h"

#include <stdexcept>

namespace mytrue_vllm {

namespace {

std::size_t SerializedBytesForVector(const std::vector<std::int32_t>& values) {
  return values.size() * sizeof(std::int32_t);
}

}  // namespace

void SingleFullPrefillExecutionContext::Validate() const {
  if (sequence_id < 0) {
    throw std::runtime_error(
        "single full-prefill context requires a non-negative sequence id");
  }
  if (prompt_token_ids.empty()) {
    throw std::runtime_error(
        "single full-prefill context requires non-empty prompt tokens");
  }
  if (request_slot < 0) {
    throw std::runtime_error(
        "single full-prefill context requires a non-negative request slot");
  }
  if (chunk_start != 0) {
    throw std::runtime_error(
        "single full-prefill context must start at token zero");
  }
  if (chunk_end != static_cast<std::int32_t>(prompt_token_ids.size())) {
    throw std::runtime_error(
        "single full-prefill context must cover the whole prompt");
  }
  if (prefill_host.sequence_ids.size() != 1 ||
      prefill_host.chunk_starts.size() != 1 ||
      prefill_host.chunk_ends.size() != 1 ||
      prefill_host.request_slots.size() != 1) {
    throw std::runtime_error(
        "single full-prefill context must publish exactly one staged prefill "
        "entry");
  }
  if (prefill_host.sequence_ids[0] != sequence_id ||
      prefill_host.chunk_starts[0] != chunk_start ||
      prefill_host.chunk_ends[0] != chunk_end ||
      prefill_host.request_slots[0] != request_slot) {
    throw std::runtime_error(
        "single full-prefill host metadata must mirror the context fields");
  }
}

std::size_t SingleFullPrefillExecutionContext::SerializedMetadataBytes() const {
  return SerializedBytesForVector(prefill_host.sequence_ids) +
         SerializedBytesForVector(prefill_host.chunk_starts) +
         SerializedBytesForVector(prefill_host.chunk_ends) +
         SerializedBytesForVector(prefill_host.request_slots);
}

SingleFullPrefillExecutionContext BuildSingleFullPrefillExecutionContext(
    const std::vector<std::int32_t>& prompt_token_ids,
    std::int32_t sequence_id,
    std::int32_t request_slot) {
  SingleFullPrefillExecutionContext context;
  context.request_slot = request_slot;
  context.sequence_id = sequence_id;
  context.chunk_start = 0;
  context.chunk_end = static_cast<std::int32_t>(prompt_token_ids.size());
  context.prompt_token_ids = prompt_token_ids;
  context.prefill_host.sequence_ids = {sequence_id};
  context.prefill_host.chunk_starts = {0};
  context.prefill_host.chunk_ends = {context.chunk_end};
  context.prefill_host.request_slots = {request_slot};
  context.Validate();
  return context;
}

}  // namespace mytrue_vllm
