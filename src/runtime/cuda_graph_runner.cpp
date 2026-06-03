#include "runtime/cuda_graph_runner.h"

#include <functional>
#include <sstream>
#include <utility>

namespace mytrue_vllm {

namespace {

std::string KeyToString(const DecodeGraphKey& key) {
  std::ostringstream oss;
  oss << "bs=" << key.decode_batch_size
      << ";indptr=[";
  for (std::size_t idx = 0; idx < key.block_table_indptr.size(); ++idx) {
    if (idx != 0) {
      oss << ",";
    }
    oss << key.block_table_indptr[idx];
  }
  oss << "];nnz=" << key.block_table_value_count;
  return oss.str();
}

}  // namespace

std::size_t DecodeGraphKeyHasher::operator()(const DecodeGraphKey& key) const noexcept {
  std::size_t seed = std::hash<std::int32_t>{}(key.decode_batch_size);
  seed ^= std::hash<std::size_t>{}(key.block_table_value_count) + 0x9e3779b9U + (seed << 6U) +
      (seed >> 2U);
  for (const std::int32_t value : key.block_table_indptr) {
    seed ^= std::hash<std::int32_t>{}(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  }
  return seed;
}

DecodeGraphPlanner::DecodeGraphPlanner(std::size_t max_graph_entries)
    : max_graph_entries_(max_graph_entries) {}

DecodeGraphPlanDecision DecodeGraphPlanner::ObserveKey(
    const DecodeGraphKey& key,
    DecodeCudaGraphMode mode) {
  DecodeGraphPlanDecision decision;
  decision.eligible = (mode != DecodeCudaGraphMode::kOff);
  decision.key_repr = KeyToString(key);

  if (mode == DecodeCudaGraphMode::kOff) {
    decision.fallback_reason = "mode_off";
    return decision;
  }
  if (max_graph_entries_ == 0) {
    decision.eligible = false;
    decision.fallback_reason = "capacity_zero";
    return decision;
  }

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

void DecodeGraphPlanner::MarkCaptured(const DecodeGraphKey& key) {
  auto it = entries_.find(key);
  if (it == entries_.end()) {
    RememberWarmup(key);
    it = entries_.find(key);
  }
  it->second.warmup_seen = true;
  it->second.captured = true;
  TouchKey(key);
}

void DecodeGraphPlanner::Invalidate(const DecodeGraphKey& key) {
  RemoveKey(key);
}

void DecodeGraphPlanner::TouchKey(const DecodeGraphKey& key) {
  for (auto it = lru_keys_.begin(); it != lru_keys_.end(); ++it) {
    if (*it == key) {
      lru_keys_.erase(it);
      break;
    }
  }
  lru_keys_.push_front(key);
}

void DecodeGraphPlanner::RememberWarmup(const DecodeGraphKey& key) {
  RemoveKey(key);
  EvictIfNeeded();
  DecodeGraphCacheEntry entry;
  entry.warmup_seen = true;
  entries_.emplace(key, std::move(entry));
  lru_keys_.push_front(key);
}

void DecodeGraphPlanner::EvictIfNeeded() {
  while (max_graph_entries_ > 0 && entries_.size() >= max_graph_entries_ &&
         !lru_keys_.empty()) {
    const DecodeGraphKey key_to_remove = lru_keys_.back();
    lru_keys_.pop_back();
    entries_.erase(key_to_remove);
  }
}

void DecodeGraphPlanner::RemoveKey(const DecodeGraphKey& key) {
  entries_.erase(key);
  for (auto it = lru_keys_.begin(); it != lru_keys_.end(); ++it) {
    if (*it == key) {
      lru_keys_.erase(it);
      break;
    }
  }
}

CudaGraphRunner::CudaGraphRunner(std::size_t max_graph_entries)
    : planner_(max_graph_entries) {}

DecodeGraphPlannedRun CudaGraphRunner::Plan(
    const StagedDecodeExecutionMetadataBatch& staged_decode_batch,
    DecodeCudaGraphMode mode) {
  DecodeGraphPlannedRun plan;
  plan.key = BuildKey(staged_decode_batch);
  plan.decision = planner_.ObserveKey(plan.key, mode);
  return plan;
}

void CudaGraphRunner::MarkCaptured(const DecodeGraphKey& key) {
  planner_.MarkCaptured(key);
}

void CudaGraphRunner::Invalidate(const DecodeGraphKey& key) {
  planner_.Invalidate(key);
}

DecodeGraphKey CudaGraphRunner::BuildKey(
    const StagedDecodeExecutionMetadataBatch& staged_decode_batch) const {
  DecodeGraphKey key;
  key.decode_batch_size = static_cast<std::int32_t>(staged_decode_batch.entries.size());
  key.block_table_indptr.reserve(staged_decode_batch.entries.size() + 1);
  key.block_table_indptr.push_back(0);

  std::int32_t running_block_count = 0;
  for (const StagedDecodeExecutionMetadataEntry& entry : staged_decode_batch.entries) {
    running_block_count += static_cast<std::int32_t>(entry.block_table.size());
    key.block_table_indptr.push_back(running_block_count);
  }
  key.block_table_value_count = static_cast<std::size_t>(running_block_count);
  return key;
}

}  // namespace mytrue_vllm
