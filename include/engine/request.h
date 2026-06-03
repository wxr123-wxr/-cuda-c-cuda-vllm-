#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mytrue_vllm {

enum class FinishReason : std::int32_t {
  kNone = 0,
  kEos = 1,
  kMaxNewTokens = 2,
};

struct Request {
  std::string request_id;
  std::vector<std::int32_t> prompt_token_ids;
  std::vector<std::int32_t> generated_token_ids;
  std::vector<std::int32_t> all_token_ids;
  std::int32_t num_prompt_tokens = 0;
  std::int32_t num_generated_tokens = 0;
  std::int32_t cur_seq_len = 0;
  std::int32_t max_new_tokens = 0;
  bool finished = false;
  FinishReason finish_reason = FinishReason::kNone;

  void AppendGeneratedToken(std::int32_t token_id);
};

}  // namespace mytrue_vllm
