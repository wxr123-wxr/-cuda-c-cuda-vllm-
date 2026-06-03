#include "runtime/predicted_decode_metadata.h"

#include <stdexcept>
#include <utility>

namespace mytrue_vllm {

void PredictedDecodeBatchMetadata::Build(
    const BatchMetadata& batch_metadata,
    const std::unordered_map<std::int32_t, PredictedAppendResult>& predictions) {
  Reset();

  for (const auto& entry : batch_metadata.decode_entries()) {
    const auto prediction_it = predictions.find(entry.sequence_id);
    if (prediction_it == predictions.end()) {
      throw std::runtime_error("missing decode prediction for sequence");
    }

    const auto& prediction = prediction_it->second;
    if (prediction.predicted_block_table.empty()) {
      throw std::runtime_error("predicted decode block table must not be empty");
    }

    PredictedDecodeEntry out_entry;
    out_entry.request_id = entry.request_id;
    out_entry.sequence_id = entry.sequence_id;
    out_entry.query_position = prediction.query_position;
    out_entry.kv_seq_len = prediction.kv_seq_len;
    out_entry.block_table_begin = static_cast<std::int32_t>(block_tables_.size());
    block_tables_.insert(
        block_tables_.end(),
        prediction.predicted_block_table.begin(),
        prediction.predicted_block_table.end());
    out_entry.block_table_end = static_cast<std::int32_t>(block_tables_.size());
    out_entry.reservation_added_block = prediction.reservation_added_block;
    decode_entries_.push_back(std::move(out_entry));
  }
}

void PredictedDecodeBatchMetadata::Reset() {
  decode_entries_.clear();
  block_tables_.clear();
}

const std::vector<PredictedDecodeEntry>& PredictedDecodeBatchMetadata::decode_entries() const {
  return decode_entries_;
}

const std::vector<std::int32_t>& PredictedDecodeBatchMetadata::block_tables() const {
  return block_tables_;
}

DecodeAttentionMetadata MakePredictedDecodeAttentionMetadata(
    const PredictedDecodeBatchMetadata& metadata,
    std::size_t decode_entry_idx) {
  const auto& decode_entries = metadata.decode_entries();
  if (decode_entry_idx >= decode_entries.size()) {
    throw std::runtime_error("predicted decode metadata index is out of range");
  }

  const auto& entry = decode_entries[decode_entry_idx];
  DecodeAttentionMetadata attention_metadata;
  attention_metadata.block_table =
      metadata.block_tables().data() + entry.block_table_begin;
  attention_metadata.num_blocks = entry.block_table_end - entry.block_table_begin;
  attention_metadata.query_position = entry.query_position;
  attention_metadata.kv_seq_len = entry.kv_seq_len;
  return attention_metadata;
}

}  // namespace mytrue_vllm
