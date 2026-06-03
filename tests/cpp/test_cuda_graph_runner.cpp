#include <stdexcept>
#include <string>
#include <vector>

#include "runtime/cuda_graph_runner.h"

int main() {
  using mytrue_vllm::DecodeCudaGraphMode;
  using mytrue_vllm::DecodeGraphKey;
  using mytrue_vllm::DecodeGraphPlanDecision;
  using mytrue_vllm::DecodeGraphPlanner;

  DecodeGraphKey key_a;
  key_a.decode_batch_size = 2;
  key_a.block_table_indptr = {0, 2, 5};
  key_a.block_table_value_count = 5;

  DecodeGraphKey key_b = key_a;
  key_b.block_table_indptr = {0, 2, 6};
  key_b.block_table_value_count = 6;

  DecodeGraphPlanner planner(/*max_graph_entries=*/2);

  DecodeGraphPlanDecision first = planner.ObserveKey(key_a, DecodeCudaGraphMode::kAuto);
  if (first.cache_hit || first.should_capture || first.should_replay) {
    throw std::runtime_error("first sighting should be warmup-only");
  }
  if (first.fallback_reason != "warmup") {
    throw std::runtime_error("first sighting should report warmup fallback");
  }

  DecodeGraphPlanDecision second = planner.ObserveKey(key_a, DecodeCudaGraphMode::kAuto);
  if (!second.should_capture || second.cache_hit || second.should_replay) {
    throw std::runtime_error("second sighting should request capture");
  }

  planner.MarkCaptured(key_a);
  DecodeGraphPlanDecision third = planner.ObserveKey(key_a, DecodeCudaGraphMode::kAuto);
  if (!third.cache_hit || !third.should_replay || third.should_capture) {
    throw std::runtime_error("captured key should replay on later sightings");
  }

  DecodeGraphPlanDecision miss = planner.ObserveKey(key_b, DecodeCudaGraphMode::kAuto);
  if (miss.cache_hit || miss.should_capture || miss.should_replay) {
    throw std::runtime_error("different exact shape should not hit existing graph");
  }

  return 0;
}
