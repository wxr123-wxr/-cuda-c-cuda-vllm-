#include "engine/request.h"

namespace mytrue_vllm {

void Request::AppendGeneratedToken(std::int32_t token_id) {
  generated_token_ids.push_back(token_id);
  all_token_ids.push_back(token_id);
  ++num_generated_tokens;
  cur_seq_len = static_cast<std::int32_t>(all_token_ids.size());
}

}  // namespace mytrue_vllm
