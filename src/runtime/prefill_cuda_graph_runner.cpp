#include "runtime/prefill_cuda_graph_runner.h"

#include <functional>
#include <stdexcept>
#include <sstream>
#include <utility>

namespace mytrue_vllm {

namespace {

template <typename ValueT>
void HashCombine(std::size_t& seed, const ValueT& value) {
  seed ^= std::hash<ValueT>{}(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
}

template <typename DecisionT, typename ModeT>
DecisionT MakeModeOffDecision(const std::string& key_repr) {
  DecisionT decision;
  decision.key_repr = key_repr;
  decision.fallback_reason = "mode_off";
  return decision;
}

template <typename DecisionT>
DecisionT MakeCapacityZeroDecision(const std::string& key_repr) {
  DecisionT decision;
  decision.key_repr = key_repr;
  decision.fallback_reason = "capacity_zero";
  return decision;
}

std::string PrefillKeyToString(const PrefillGraphKey& key) {
  std::ostringstream oss;
  oss << "bs=" << key.prefill_batch_size << ";indptr=[";
  for (std::size_t idx = 0; idx < key.entry_indptr.size(); ++idx) {
    if (idx != 0) {
      oss << ",";
    }
    oss << key.entry_indptr[idx];
  }
  oss << "];block_indptr=[";
  for (std::size_t idx = 0; idx < key.block_table_indptr.size(); ++idx) {
    if (idx != 0) {
      oss << ",";
    }
    oss << key.block_table_indptr[idx];
  }
  oss << "];tokens=" << key.total_token_count;
  return oss.str();
}

std::string PackedPrefillKeyToString(const PackedPrefillGraphKey& key) {
  std::ostringstream oss;
  oss << "groups=" << key.packed_group_count << ";group_indptr=[";
  for (std::size_t idx = 0; idx < key.group_indptr.size(); ++idx) {
    if (idx != 0) {
      oss << ",";
    }
    oss << key.group_indptr[idx];
  }
  oss << "];token_indptr=[";
  for (std::size_t idx = 0; idx < key.packed_token_indptr.size(); ++idx) {
    if (idx != 0) {
      oss << ",";
    }
    oss << key.packed_token_indptr[idx];
  }
  oss << "];segment_block_indptr=[";
  for (std::size_t idx = 0; idx < key.segment_block_table_indptr.size(); ++idx) {
    if (idx != 0) {
      oss << ",";
    }
    oss << key.segment_block_table_indptr[idx];
  }
  oss << "];tokens=" << key.packed_token_count
      << ";segments=" << key.packed_segment_count;
  return oss.str();
}

void ValidatePrefillShapeInput(const PrefillGraphShapeInput& shape_input) {
  if (shape_input.prefill_batch_size < 0) {
    throw std::runtime_error("prefill batch size must be non-negative");
  }
  if (shape_input.entry_indptr.size() !=
      static_cast<std::size_t>(shape_input.prefill_batch_size) + 1) {
    throw std::runtime_error("prefill entry_indptr size must be batch_size + 1");
  }
  if (shape_input.block_table_indptr.size() !=
      static_cast<std::size_t>(shape_input.prefill_batch_size) + 1) {
    throw std::runtime_error(
        "prefill block_table_indptr size must be batch_size + 1");
  }
  if (shape_input.entry_indptr.empty() || shape_input.entry_indptr.front() != 0) {
    throw std::runtime_error("prefill entry_indptr must start at zero");
  }
  if (shape_input.block_table_indptr.empty() ||
      shape_input.block_table_indptr.front() != 0) {
    throw std::runtime_error("prefill block_table_indptr must start at zero");
  }
  for (std::size_t idx = 1; idx < shape_input.entry_indptr.size(); ++idx) {
    if (shape_input.entry_indptr[idx - 1] > shape_input.entry_indptr[idx]) {
      throw std::runtime_error("prefill entry_indptr must be non-decreasing");
    }
    if (shape_input.block_table_indptr[idx - 1] >
        shape_input.block_table_indptr[idx]) {
      throw std::runtime_error(
          "prefill block_table_indptr must be non-decreasing");
    }
  }
}

void ValidatePackedPrefillShapeInput(const PackedPrefillGraphShapeInput& shape_input) {
  if (shape_input.packed_group_count < 0) {
    throw std::runtime_error("packed group count must be non-negative");
  }
  if (shape_input.group_indptr.size() !=
      static_cast<std::size_t>(shape_input.packed_group_count) + 1) {
    throw std::runtime_error("packed group_indptr size must be group_count + 1");
  }
  if (shape_input.packed_token_indptr.size() !=
      static_cast<std::size_t>(shape_input.packed_group_count) + 1) {
    throw std::runtime_error(
        "packed packed_token_indptr size must be group_count + 1");
  }
  if (shape_input.group_indptr.empty() || shape_input.group_indptr.front() != 0) {
    throw std::runtime_error("packed group_indptr must start at zero");
  }
  if (shape_input.packed_token_indptr.empty() ||
      shape_input.packed_token_indptr.front() != 0) {
    throw std::runtime_error("packed packed_token_indptr must start at zero");
  }
  for (std::size_t idx = 1; idx < shape_input.group_indptr.size(); ++idx) {
    if (shape_input.group_indptr[idx - 1] > shape_input.group_indptr[idx]) {
      throw std::runtime_error("packed group_indptr must be non-decreasing");
    }
    if (shape_input.packed_token_indptr[idx - 1] >
        shape_input.packed_token_indptr[idx]) {
      throw std::runtime_error(
          "packed packed_token_indptr must be non-decreasing");
    }
  }
  const std::int32_t packed_segment_count = shape_input.group_indptr.back();
  if (packed_segment_count < 0) {
    throw std::runtime_error("packed segment count must be non-negative");
  }
  if (shape_input.segment_block_table_indptr.size() !=
      static_cast<std::size_t>(packed_segment_count) + 1) {
    throw std::runtime_error(
        "packed segment_block_table_indptr size must be packed_segment_count + 1");
  }
  if (shape_input.segment_block_table_indptr.empty() ||
      shape_input.segment_block_table_indptr.front() != 0) {
    throw std::runtime_error("packed segment_block_table_indptr must start at zero");
  }
  for (std::size_t idx = 1; idx < shape_input.segment_block_table_indptr.size(); ++idx) {
    if (shape_input.segment_block_table_indptr[idx - 1] >
        shape_input.segment_block_table_indptr[idx]) {
      throw std::runtime_error(
          "packed segment_block_table_indptr must be non-decreasing");
    }
  }
}

}  // namespace

std::size_t PrefillGraphKeyHasher::operator()(const PrefillGraphKey& key) const noexcept {
  std::size_t seed = std::hash<std::int32_t>{}(key.prefill_batch_size);
  HashCombine(seed, key.total_token_count);
  for (const std::int32_t value : key.entry_indptr) {
    HashCombine(seed, value);
  }
  for (const std::int32_t value : key.block_table_indptr) {
    HashCombine(seed, value);
  }
  return seed;
}

std::size_t PackedPrefillGraphKeyHasher::operator()(
    const PackedPrefillGraphKey& key) const noexcept {
  std::size_t seed = std::hash<std::int32_t>{}(key.packed_group_count);
  HashCombine(seed, key.packed_token_count);
  HashCombine(seed, key.packed_segment_count);
  for (const std::int32_t value : key.group_indptr) {
    HashCombine(seed, value);
  }
  for (const std::int32_t value : key.packed_token_indptr) {
    HashCombine(seed, value);
  }
  for (const std::int32_t value : key.segment_block_table_indptr) {
    HashCombine(seed, value);
  }
  return seed;
}

PrefillGraphPlanner::PrefillGraphPlanner(std::size_t max_graph_entries)
    : max_graph_entries_(max_graph_entries) {}

PrefillGraphPlanDecision PrefillGraphPlanner::ObserveKey(
    const PrefillGraphKey& key,
    PrefillCudaGraphMode mode) {
  const std::string key_repr = PrefillKeyToString(key);
  if (mode == PrefillCudaGraphMode::kOff) {
    return MakeModeOffDecision<PrefillGraphPlanDecision, PrefillCudaGraphMode>(key_repr);
  }
  if (max_graph_entries_ == 0) {
    return MakeCapacityZeroDecision<PrefillGraphPlanDecision>(key_repr);
  }

  PrefillGraphPlanDecision decision;
  decision.eligible = true;
  decision.key_repr = key_repr;

  auto it = entries_.find(key);
  if (it == entries_.end()) {
    RememberWarmup(key);
    decision.fallback_reason = "warmup";
    return decision;
  }

  TouchKey(key);
  if (!it->second.captured) {
    decision.should_capture = true;
    return decision;
  }

  decision.cache_hit = true;
  decision.should_replay = true;
  return decision;
}

void PrefillGraphPlanner::MarkCaptured(const PrefillGraphKey& key) {
  if (max_graph_entries_ == 0) {
    return;
  }
  auto it = entries_.find(key);
  if (it == entries_.end()) {
    RememberWarmup(key);
    it = entries_.find(key);
  }
  it->second.captured = true;
  TouchKey(key);
}

void PrefillGraphPlanner::Invalidate(const PrefillGraphKey& key) {
  RemoveKey(key);
}

void PrefillGraphPlanner::TouchKey(const PrefillGraphKey& key) {
  for (auto it = lru_keys_.begin(); it != lru_keys_.end(); ++it) {
    if (*it == key) {
      lru_keys_.erase(it);
      break;
    }
  }
  lru_keys_.push_front(key);
}

void PrefillGraphPlanner::RememberWarmup(const PrefillGraphKey& key) {
  RemoveKey(key);
  EvictIfNeeded();
  PrefillGraphCacheEntry entry;
  entries_.emplace(key, std::move(entry));
  lru_keys_.push_front(key);
}

void PrefillGraphPlanner::EvictIfNeeded() {
  while (max_graph_entries_ > 0 && entries_.size() >= max_graph_entries_ &&
         !lru_keys_.empty()) {
    const PrefillGraphKey key_to_remove = lru_keys_.back();
    lru_keys_.pop_back();
    entries_.erase(key_to_remove);
  }
}

void PrefillGraphPlanner::RemoveKey(const PrefillGraphKey& key) {
  entries_.erase(key);
  for (auto it = lru_keys_.begin(); it != lru_keys_.end(); ++it) {
    if (*it == key) {
      lru_keys_.erase(it);
      break;
    }
  }
}

PackedPrefillGraphPlanner::PackedPrefillGraphPlanner(std::size_t max_graph_entries)
    : max_graph_entries_(max_graph_entries) {}

PackedPrefillGraphPlanDecision PackedPrefillGraphPlanner::ObserveKey(
    const PackedPrefillGraphKey& key,
    PackedPrefillCudaGraphMode mode) {
  const std::string key_repr = PackedPrefillKeyToString(key);
  if (mode == PackedPrefillCudaGraphMode::kOff) {
    return MakeModeOffDecision<
        PackedPrefillGraphPlanDecision,
        PackedPrefillCudaGraphMode>(key_repr);
  }
  if (max_graph_entries_ == 0) {
    return MakeCapacityZeroDecision<PackedPrefillGraphPlanDecision>(key_repr);
  }

  PackedPrefillGraphPlanDecision decision;
  decision.eligible = true;
  decision.key_repr = key_repr;

  auto it = entries_.find(key);
  if (it == entries_.end()) {
    RememberWarmup(key);
    decision.fallback_reason = "warmup";
    return decision;
  }

  TouchKey(key);
  if (!it->second.captured) {
    decision.should_capture = true;
    return decision;
  }

  decision.cache_hit = true;
  decision.should_replay = true;
  return decision;
}

void PackedPrefillGraphPlanner::MarkCaptured(const PackedPrefillGraphKey& key) {
  if (max_graph_entries_ == 0) {
    return;
  }
  auto it = entries_.find(key);
  if (it == entries_.end()) {
    RememberWarmup(key);
    it = entries_.find(key);
  }
  it->second.captured = true;
  TouchKey(key);
}

void PackedPrefillGraphPlanner::Invalidate(const PackedPrefillGraphKey& key) {
  RemoveKey(key);
}

void PackedPrefillGraphPlanner::TouchKey(const PackedPrefillGraphKey& key) {
  for (auto it = lru_keys_.begin(); it != lru_keys_.end(); ++it) {
    if (*it == key) {
      lru_keys_.erase(it);
      break;
    }
  }
  lru_keys_.push_front(key);
}

void PackedPrefillGraphPlanner::RememberWarmup(const PackedPrefillGraphKey& key) {
  RemoveKey(key);
  EvictIfNeeded();
  PackedPrefillGraphCacheEntry entry;
  entries_.emplace(key, std::move(entry));
  lru_keys_.push_front(key);
}

void PackedPrefillGraphPlanner::EvictIfNeeded() {
  while (max_graph_entries_ > 0 && entries_.size() >= max_graph_entries_ &&
         !lru_keys_.empty()) {
    const PackedPrefillGraphKey key_to_remove = lru_keys_.back();
    lru_keys_.pop_back();
    entries_.erase(key_to_remove);
  }
}

void PackedPrefillGraphPlanner::RemoveKey(const PackedPrefillGraphKey& key) {
  entries_.erase(key);
  for (auto it = lru_keys_.begin(); it != lru_keys_.end(); ++it) {
    if (*it == key) {
      lru_keys_.erase(it);
      break;
    }
  }
}

PrefillCudaGraphRunner::PrefillCudaGraphRunner(std::size_t max_graph_entries)
    : planner_(max_graph_entries) {}

PrefillGraphKey PrefillCudaGraphRunner::BuildKey(
    const PrefillGraphShapeInput& shape_input) const {
  ValidatePrefillShapeInput(shape_input);

  PrefillGraphKey key;
  key.prefill_batch_size = shape_input.prefill_batch_size;
  key.entry_indptr = shape_input.entry_indptr;
  key.block_table_indptr = shape_input.block_table_indptr;
  key.total_token_count = shape_input.entry_indptr.back();
  return key;
}

PrefillGraphPlannedRun PrefillCudaGraphRunner::Plan(
    const PrefillGraphShapeInput& shape_input,
    PrefillCudaGraphMode mode) {
  return Plan(BuildKey(shape_input), mode);
}

PrefillGraphPlannedRun PrefillCudaGraphRunner::Plan(
    const PrefillGraphKey& key,
    PrefillCudaGraphMode mode) {
  PrefillGraphPlannedRun plan;
  plan.key = key;
  plan.decision = planner_.ObserveKey(plan.key, mode);
  return plan;
}

void PrefillCudaGraphRunner::MarkCaptured(const PrefillGraphKey& key) {
  planner_.MarkCaptured(key);
}

void PrefillCudaGraphRunner::Invalidate(const PrefillGraphKey& key) {
  planner_.Invalidate(key);
}

PackedPrefillCudaGraphRunner::PackedPrefillCudaGraphRunner(std::size_t max_graph_entries)
    : planner_(max_graph_entries) {}

PackedPrefillGraphKey PackedPrefillCudaGraphRunner::BuildKey(
    const PackedPrefillGraphShapeInput& shape_input) const {
  ValidatePackedPrefillShapeInput(shape_input);

  PackedPrefillGraphKey key;
  key.packed_group_count = shape_input.packed_group_count;
  key.group_indptr = shape_input.group_indptr;
  key.packed_token_indptr = shape_input.packed_token_indptr;
  key.segment_block_table_indptr = shape_input.segment_block_table_indptr;
  key.packed_segment_count = shape_input.group_indptr.back();
  key.packed_token_count = shape_input.packed_token_indptr.back();
  return key;
}

PackedPrefillGraphPlannedRun PackedPrefillCudaGraphRunner::Plan(
    const PackedPrefillGraphShapeInput& shape_input,
    PackedPrefillCudaGraphMode mode) {
  return Plan(BuildKey(shape_input), mode);
}

PackedPrefillGraphPlannedRun PackedPrefillCudaGraphRunner::Plan(
    const PackedPrefillGraphKey& key,
    PackedPrefillCudaGraphMode mode) {
  PackedPrefillGraphPlannedRun plan;
  plan.key = key;
  plan.decision = planner_.ObserveKey(plan.key, mode);
  return plan;
}

void PackedPrefillCudaGraphRunner::MarkCaptured(const PackedPrefillGraphKey& key) {
  planner_.MarkCaptured(key);
}

void PackedPrefillCudaGraphRunner::Invalidate(const PackedPrefillGraphKey& key) {
  planner_.Invalidate(key);
}

}  // namespace mytrue_vllm
