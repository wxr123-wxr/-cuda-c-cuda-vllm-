#pragma once

#include <string>

#include "model/decoder_only_model_base.h"

namespace mytrue_vllm {

class LlamaModel final : public DecoderOnlyModelBase {
 public:
  void Load(const std::string& model_dir) override;
};

}  // namespace mytrue_vllm
