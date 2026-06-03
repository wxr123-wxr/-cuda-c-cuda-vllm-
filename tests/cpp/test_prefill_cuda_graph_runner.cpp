#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "runtime/prefill_cuda_graph_runner.h"

namespace {

using mytrue_vllm::PackedPrefillCudaGraphMode;
using mytrue_vllm::PackedPrefillCudaGraphRunner;
using mytrue_vllm::PackedPrefillGraphShapeInput;
using mytrue_vllm::PackedPrefillGraphKey;
using mytrue_vllm::PackedPrefillGraphPlanDecision;
using mytrue_vllm::PackedPrefillGraphPlanner;
using mytrue_vllm::PrefillCudaGraphMode;
using mytrue_vllm::PrefillCudaGraphRunner;
using mytrue_vllm::PrefillGraphShapeInput;
using mytrue_vllm::PrefillGraphKey;
using mytrue_vllm::PrefillGraphPlanDecision;
using mytrue_vllm::PrefillGraphPlanner;

PrefillGraphShapeInput MakePrefillShape(
    std::int32_t prefill_batch_size,
    std::vector<std::int32_t> entry_indptr,
    std::vector<std::int32_t> block_table_indptr) {
  PrefillGraphShapeInput shape;
  shape.prefill_batch_size = prefill_batch_size;
  shape.entry_indptr = std::move(entry_indptr);
  shape.block_table_indptr = std::move(block_table_indptr);
  return shape;
}

PackedPrefillGraphShapeInput MakePackedShape(
    std::int32_t packed_group_count,
    std::vector<std::int32_t> group_indptr,
    std::vector<std::int32_t> packed_token_indptr,
    std::vector<std::int32_t> segment_block_table_indptr) {
  PackedPrefillGraphShapeInput shape;
  shape.packed_group_count = packed_group_count;
  shape.group_indptr = std::move(group_indptr);
  shape.packed_token_indptr = std::move(packed_token_indptr);
  shape.segment_block_table_indptr = std::move(segment_block_table_indptr);
  return shape;
}

void ExpectWarmup(const PrefillGraphPlanDecision& decision, const std::string& context) {
  if (!decision.eligible || decision.cache_hit || decision.should_capture ||
      decision.should_replay || decision.fallback_reason != "warmup") {
    throw std::runtime_error(context);
  }
}

void ExpectWarmup(
    const PackedPrefillGraphPlanDecision& decision,
    const std::string& context) {
  if (!decision.eligible || decision.cache_hit || decision.should_capture ||
      decision.should_replay || decision.fallback_reason != "warmup") {
    throw std::runtime_error(context);
  }
}

void ExpectCapacityZero(
    const PrefillGraphPlanDecision& decision,
    const std::string& context) {
  if (decision.eligible || decision.cache_hit || decision.should_capture ||
      decision.should_replay || decision.fallback_reason != "capacity_zero") {
    throw std::runtime_error(context);
  }
}

void ExpectCapacityZero(
    const PackedPrefillGraphPlanDecision& decision,
    const std::string& context) {
  if (decision.eligible || decision.cache_hit || decision.should_capture ||
      decision.should_replay || decision.fallback_reason != "capacity_zero") {
    throw std::runtime_error(context);
  }
}

}  // namespace

int main() {
  try {
  {
    PrefillCudaGraphRunner runner(/*max_graph_entries=*/2);
    const auto shape = MakePrefillShape(2, {0, 4, 7}, {0, 2, 5});
    const auto other_shape = MakePrefillShape(2, {0, 4, 8}, {0, 2, 5});
    const auto same_tokens_other_block_tables =
        MakePrefillShape(2, {0, 4, 7}, {0, 3, 5});

    const auto first = runner.Plan(shape, PrefillCudaGraphMode::kAuto);
    ExpectWarmup(first.decision, "prefill first sighting should warm up");
    if (first.key.prefill_batch_size != 2 || first.key.total_token_count != 7 ||
        first.key.entry_indptr != std::vector<std::int32_t>({0, 4, 7}) ||
        first.key.block_table_indptr != std::vector<std::int32_t>({0, 2, 5})) {
      throw std::runtime_error("prefill BuildKey should encode exact entry shapes");
    }
    if (first.decision.key_repr.empty()) {
      throw std::runtime_error("prefill warmup decision should expose key_repr");
    }

    const auto second = runner.Plan(shape, PrefillCudaGraphMode::kAuto);
    if (!second.decision.eligible || second.decision.cache_hit ||
        !second.decision.should_capture || second.decision.should_replay ||
        !second.decision.fallback_reason.empty()) {
      throw std::runtime_error("prefill second sighting should request capture");
    }

    runner.MarkCaptured(second.key);
    const auto third = runner.Plan(shape, PrefillCudaGraphMode::kAuto);
    if (!third.decision.cache_hit || !third.decision.should_replay ||
        third.decision.should_capture) {
      throw std::runtime_error("prefill captured shape should replay");
    }

    const auto miss = runner.Plan(other_shape, PrefillCudaGraphMode::kAuto);
    ExpectWarmup(miss.decision, "different prefill exact shape should not hit");
    const auto block_table_miss =
        runner.Plan(same_tokens_other_block_tables, PrefillCudaGraphMode::kAuto);
    ExpectWarmup(
        block_table_miss.decision,
        "prefill block-table shape must participate in exact-shape matching");

    runner.Invalidate(second.key);
    const auto after_invalidate = runner.Plan(shape, PrefillCudaGraphMode::kAuto);
    ExpectWarmup(
        after_invalidate.decision,
        "prefill invalidated shape should return to warmup");
  }

  {
    PrefillGraphPlanner planner(/*max_graph_entries=*/2);
    PrefillGraphKey key_a{2, {0, 3, 6}, {0, 2, 5}, 6};
    PrefillGraphKey key_b{2, {0, 2, 5}, {0, 1, 3}, 5};
    PrefillGraphKey key_c{1, {0, 4}, {0, 2}, 4};
    PrefillGraphKey same_total_tokens_other_indptr{2, {0, 2, 6}, {0, 2, 5}, 6};
    PrefillGraphKey same_token_shape_other_block_table{2, {0, 3, 6}, {0, 1, 5}, 6};

    ExpectWarmup(
        planner.ObserveKey(key_a, PrefillCudaGraphMode::kAuto),
        "prefill planner should warm up first key");
    auto second_a = planner.ObserveKey(key_a, PrefillCudaGraphMode::kAuto);
    if (!second_a.should_capture) {
      throw std::runtime_error("prefill planner should capture on second sighting");
    }
    planner.MarkCaptured(key_a);
    if (!planner.ObserveKey(key_a, PrefillCudaGraphMode::kAuto).should_replay) {
      throw std::runtime_error("prefill planner should replay captured key");
    }

    ExpectWarmup(
        planner.ObserveKey(key_b, PrefillCudaGraphMode::kAuto),
        "prefill planner should warm up second shape");
    ExpectWarmup(
        planner.ObserveKey(key_c, PrefillCudaGraphMode::kAuto),
        "prefill planner should warm up third shape");
    ExpectWarmup(
        planner.ObserveKey(key_a, PrefillCudaGraphMode::kAuto),
        "prefill LRU eviction should drop least recently used shape");
    ExpectWarmup(
        planner.ObserveKey(same_total_tokens_other_indptr, PrefillCudaGraphMode::kAuto),
        "prefill same aggregate tokens but different entry indptr must miss");
    ExpectWarmup(
        planner.ObserveKey(
            same_token_shape_other_block_table,
            PrefillCudaGraphMode::kAuto),
        "prefill same token layout but different block-table shape must miss");
  }

  {
    PrefillGraphPlanner planner(/*max_graph_entries=*/2);
    const PrefillGraphKey unknown_key{2, {0, 4, 7}, {0, 2, 5}, 7};
    planner.MarkCaptured(unknown_key);
    const auto replay = planner.ObserveKey(unknown_key, PrefillCudaGraphMode::kAuto);
    if (!replay.cache_hit || !replay.should_replay || replay.should_capture) {
      throw std::runtime_error(
          "prefill unknown-key MarkCaptured should promote directly to replayable");
    }
  }

  {
    PackedPrefillCudaGraphRunner runner(/*max_graph_entries=*/2);
    const auto shape = MakePackedShape(2, {0, 2, 3}, {0, 5, 9}, {0, 2, 5, 9});
    const auto other_token_shape = MakePackedShape(2, {0, 2, 3}, {0, 6, 9}, {0, 2, 5, 9});
    const auto same_counts_other_group_shape =
        MakePackedShape(2, {0, 1, 3}, {0, 4, 9}, {0, 2, 5, 9});
    const auto same_token_segment_shape_other_block_tables =
        MakePackedShape(2, {0, 2, 3}, {0, 5, 9}, {0, 1, 5, 9});

    const auto first = runner.Plan(shape, PackedPrefillCudaGraphMode::kAuto);
    ExpectWarmup(first.decision, "packed prefill first sighting should warm up");
    if (first.key.packed_group_count != 2 || first.key.packed_token_count != 9 ||
        first.key.packed_segment_count != 3 ||
        first.key.group_indptr != std::vector<std::int32_t>({0, 2, 3}) ||
        first.key.packed_token_indptr != std::vector<std::int32_t>({0, 5, 9}) ||
        first.key.segment_block_table_indptr != std::vector<std::int32_t>({0, 2, 5, 9})) {
      throw std::runtime_error("packed BuildKey should encode exact packed shapes");
    }
    if (first.decision.key_repr.empty()) {
      throw std::runtime_error("packed warmup decision should expose key_repr");
    }

    const auto second = runner.Plan(shape, PackedPrefillCudaGraphMode::kAuto);
    if (!second.decision.eligible || second.decision.cache_hit ||
        !second.decision.should_capture || second.decision.should_replay ||
        !second.decision.fallback_reason.empty()) {
      throw std::runtime_error("packed prefill second sighting should request capture");
    }

    runner.MarkCaptured(second.key);
    const auto third = runner.Plan(shape, PackedPrefillCudaGraphMode::kAuto);
    if (!third.decision.cache_hit || !third.decision.should_replay ||
        third.decision.should_capture) {
      throw std::runtime_error("packed prefill captured shape should replay");
    }

    ExpectWarmup(
        runner.Plan(other_token_shape, PackedPrefillCudaGraphMode::kAuto).decision,
        "different packed token layout should not hit");
    ExpectWarmup(
        runner.Plan(same_counts_other_group_shape, PackedPrefillCudaGraphMode::kAuto).decision,
        "packed same aggregate counts but different group/token indptr must miss");
    ExpectWarmup(
        runner.Plan(
            same_token_segment_shape_other_block_tables,
            PackedPrefillCudaGraphMode::kAuto)
            .decision,
        "packed segment block-table shape must participate in exact-shape matching");

    runner.Invalidate(second.key);
    const auto after_invalidate = runner.Plan(shape, PackedPrefillCudaGraphMode::kAuto);
    ExpectWarmup(
        after_invalidate.decision,
        "packed invalidated shape should return to warmup");
  }

  {
    PackedPrefillGraphPlanner planner(/*max_graph_entries=*/2);
    PackedPrefillGraphKey key_a{2, {0, 1, 3}, {0, 2, 6}, {0, 1, 3, 6}, 6, 3};
    PackedPrefillGraphKey key_b{2, {0, 2, 3}, {0, 5, 7}, {0, 2, 5, 7}, 7, 3};
    PackedPrefillGraphKey key_c{1, {0, 2}, {0, 4}, {0, 2, 4}, 4, 2};
    PackedPrefillGraphKey same_counts_other_indptr{
        2, {0, 1, 3}, {0, 4, 7}, {0, 2, 5, 7}, 7, 3};
    PackedPrefillGraphKey same_token_shape_other_block_tables{
        2, {0, 2, 3}, {0, 5, 7}, {0, 1, 5, 7}, 7, 3};

    ExpectWarmup(
        planner.ObserveKey(key_a, PackedPrefillCudaGraphMode::kAuto),
        "packed planner should warm up first key");
    auto second_a = planner.ObserveKey(key_a, PackedPrefillCudaGraphMode::kAuto);
    if (!second_a.should_capture) {
      throw std::runtime_error("packed planner should capture on second sighting");
    }
    planner.MarkCaptured(key_a);
    if (!planner.ObserveKey(key_a, PackedPrefillCudaGraphMode::kAuto).should_replay) {
      throw std::runtime_error("packed planner should replay captured key");
    }

    ExpectWarmup(
        planner.ObserveKey(key_b, PackedPrefillCudaGraphMode::kAuto),
        "packed planner should warm up second shape");
    ExpectWarmup(
        planner.ObserveKey(key_c, PackedPrefillCudaGraphMode::kAuto),
        "packed planner should warm up third shape");
    ExpectWarmup(
        planner.ObserveKey(key_a, PackedPrefillCudaGraphMode::kAuto),
        "packed LRU eviction should drop least recently used shape");
    ExpectWarmup(
        planner.ObserveKey(same_counts_other_indptr, PackedPrefillCudaGraphMode::kAuto),
        "packed same aggregate counts but different indptr layout must miss");
    ExpectWarmup(
        planner.ObserveKey(
            same_token_shape_other_block_tables,
            PackedPrefillCudaGraphMode::kAuto),
        "packed same token/segment layout but different block-table shape must miss");
  }

  {
    PackedPrefillGraphPlanner planner(/*max_graph_entries=*/2);
    const PackedPrefillGraphKey unknown_key{
        2, {0, 2, 3}, {0, 5, 9}, {0, 2, 5, 9}, 9, 3};
    planner.MarkCaptured(unknown_key);
    const auto replay = planner.ObserveKey(unknown_key, PackedPrefillCudaGraphMode::kAuto);
    if (!replay.cache_hit || !replay.should_replay || replay.should_capture) {
      throw std::runtime_error(
          "packed unknown-key MarkCaptured should promote directly to replayable");
    }
  }

  {
    PrefillGraphPlanner prefill_off(/*max_graph_entries=*/4);
    const PrefillGraphPlanDecision off_decision =
        prefill_off.ObserveKey(
            PrefillGraphKey{1, {0, 4}, {0, 2}, 4},
            PrefillCudaGraphMode::kOff);
    if (off_decision.eligible || off_decision.fallback_reason != "mode_off" ||
        off_decision.cache_hit || off_decision.should_capture || off_decision.should_replay) {
      throw std::runtime_error("prefill off mode should force mode_off fallback");
    }

    PrefillGraphPlanner prefill_zero(/*max_graph_entries=*/0);
    const PrefillGraphKey zero_key{1, {0, 4}, {0, 2}, 4};
    const PrefillGraphPlanDecision zero_decision = prefill_zero.ObserveKey(
        zero_key,
        PrefillCudaGraphMode::kAuto);
    ExpectCapacityZero(
        zero_decision,
        "prefill zero-capacity planner should report capacity_zero");
    prefill_zero.MarkCaptured(zero_key);
    ExpectCapacityZero(
        prefill_zero.ObserveKey(zero_key, PrefillCudaGraphMode::kAuto),
        "prefill zero-capacity planner should ignore MarkCaptured");

    PackedPrefillGraphPlanner packed_off(/*max_graph_entries=*/4);
    const PackedPrefillGraphPlanDecision packed_off_decision = packed_off.ObserveKey(
        PackedPrefillGraphKey{1, {0, 2}, {0, 4}, {0, 2, 4}, 4, 2},
        PackedPrefillCudaGraphMode::kOff);
    if (packed_off_decision.eligible ||
        packed_off_decision.fallback_reason != "mode_off" ||
        packed_off_decision.cache_hit || packed_off_decision.should_capture ||
        packed_off_decision.should_replay) {
      throw std::runtime_error("packed off mode should force mode_off fallback");
    }

    PackedPrefillGraphPlanner packed_zero(/*max_graph_entries=*/0);
    const PackedPrefillGraphKey packed_zero_key{
        1, {0, 2}, {0, 4}, {0, 2, 4}, 4, 2};
    const PackedPrefillGraphPlanDecision packed_zero_decision = packed_zero.ObserveKey(
        packed_zero_key,
        PackedPrefillCudaGraphMode::kAuto);
    ExpectCapacityZero(
        packed_zero_decision,
        "packed zero-capacity planner should report capacity_zero");
    packed_zero.MarkCaptured(packed_zero_key);
    ExpectCapacityZero(
        packed_zero.ObserveKey(packed_zero_key, PackedPrefillCudaGraphMode::kAuto),
        "packed zero-capacity planner should ignore MarkCaptured");
  }

  {
    PrefillCudaGraphRunner runner;
    bool saw_invalid_entry_indptr = false;
    try {
      runner.BuildKey(MakePrefillShape(2, {0, 4}, {0, 2, 5}));
    } catch (const std::runtime_error&) {
      saw_invalid_entry_indptr = true;
    }
    if (!saw_invalid_entry_indptr) {
      throw std::runtime_error("prefill BuildKey should reject short entry_indptr");
    }

    bool saw_invalid_block_table_origin = false;
    try {
      runner.BuildKey(MakePrefillShape(2, {0, 4, 7}, {1, 2, 5}));
    } catch (const std::runtime_error&) {
      saw_invalid_block_table_origin = true;
    }
    if (!saw_invalid_block_table_origin) {
      throw std::runtime_error(
          "prefill BuildKey should reject block_table_indptr that does not start at zero");
    }

    bool saw_non_monotonic_block_table = false;
    try {
      runner.BuildKey(MakePrefillShape(2, {0, 4, 7}, {0, 3, 2}));
    } catch (const std::runtime_error&) {
      saw_non_monotonic_block_table = true;
    }
    if (!saw_non_monotonic_block_table) {
      throw std::runtime_error(
          "prefill BuildKey should reject non-monotonic block_table_indptr");
    }
  }

  {
    PackedPrefillCudaGraphRunner runner;
    bool saw_segment_block_table_size_mismatch = false;
    try {
      runner.BuildKey(MakePackedShape(2, {0, 2, 3}, {0, 5, 9}, {0, 2, 5}));
    } catch (const std::runtime_error&) {
      saw_segment_block_table_size_mismatch = true;
    }
    if (!saw_segment_block_table_size_mismatch) {
      throw std::runtime_error(
          "packed BuildKey should reject segment_block_table_indptr size mismatch");
    }

    bool saw_non_monotonic_group_indptr = false;
    try {
      runner.BuildKey(MakePackedShape(2, {0, 2, 1}, {0, 5, 9}, {0, 2}));
    } catch (const std::runtime_error&) {
      saw_non_monotonic_group_indptr = true;
    }
    if (!saw_non_monotonic_group_indptr) {
      throw std::runtime_error(
          "packed BuildKey should reject non-monotonic group_indptr");
    }
  }

  return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << std::endl;
    return 1;
  }
}
