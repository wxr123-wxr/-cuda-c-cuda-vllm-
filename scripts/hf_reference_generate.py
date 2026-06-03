from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--tokens-json", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--eos-token-id", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = json.loads(Path(args.tokens_json).read_text(encoding="utf-8"))
    device_override = os.environ.get("MYTRUE_VLLM_HF_REFERENCE_DEVICE", "auto").strip().lower()
    if device_override not in {"auto", "cpu", "cuda"}:
        raise ValueError(
            "MYTRUE_VLLM_HF_REFERENCE_DEVICE must be one of: auto, cpu, cuda"
        )
    if device_override == "cpu":
        device = "cpu"
    elif device_override == "cuda":
        device = "cuda"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    input_ids = torch.tensor([payload["token_ids"]], dtype=torch.long, device=device)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype=dtype,
        trust_remote_code=True,
    ).eval().to(device)

    steps = []
    generated = input_ids
    eos_token_id = args.eos_token_id
    if eos_token_id is None and model.generation_config.eos_token_id is not None:
        config_eos = model.generation_config.eos_token_id
        if isinstance(config_eos, list):
            eos_token_id = int(config_eos[0])
        else:
            eos_token_id = int(config_eos)

    with torch.inference_mode():
        for step_idx in range(args.max_new_tokens):
            logits = model(generated).logits[:, -1, :]
            next_token = int(torch.argmax(logits, dim=-1).item())
            mode = "prefill" if step_idx == 0 else "decode"
            topk = torch.topk(logits, k=5, dim=-1).indices[0].tolist()
            steps.append(
                {
                    "step": step_idx,
                    "mode": mode,
                    "argmax_token_id": next_token,
                    "topk_token_ids": [int(v) for v in topk],
                }
            )
            generated = torch.cat(
                [generated, torch.tensor([[next_token]], device=generated.device)],
                dim=1,
            )
            if eos_token_id is not None and next_token == eos_token_id:
                break

    output = {
        "prompt": payload["prompt"],
        "input_token_ids": payload["token_ids"],
        "steps": steps,
    }
    Path(args.output_json).write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
