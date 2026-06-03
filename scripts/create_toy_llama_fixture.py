from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--hidden-size", type=int, default=16)
    parser.add_argument("--intermediate-size", type=int, default=32)
    parser.add_argument("--num-hidden-layers", type=int, default=2)
    parser.add_argument("--num-attention-heads", type=int, default=4)
    parser.add_argument("--num-key-value-heads", type=int, default=2)
    parser.add_argument("--vocab-size", type=int, default=64)
    parser.add_argument("--max-position-embeddings", type=int, default=128)
    parser.add_argument("--rope-theta", type=float, default=10000.0)
    parser.add_argument("--rms-norm-eps", type=float, default=1e-6)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.hidden_size <= 0:
        raise ValueError("hidden_size must be positive")
    if args.intermediate_size <= 0:
        raise ValueError("intermediate_size must be positive")
    if args.num_hidden_layers <= 0:
        raise ValueError("num_hidden_layers must be positive")
    if args.num_attention_heads <= 0:
        raise ValueError("num_attention_heads must be positive")
    if args.num_key_value_heads <= 0:
        raise ValueError("num_key_value_heads must be positive")
    if args.vocab_size <= 0:
        raise ValueError("vocab_size must be positive")
    if args.max_position_embeddings <= 0:
        raise ValueError("max_position_embeddings must be positive")
    if args.hidden_size % args.num_attention_heads != 0:
        raise ValueError("hidden_size must be divisible by num_attention_heads")
    if args.num_attention_heads % args.num_key_value_heads != 0:
        raise ValueError(
            "num_attention_heads must be divisible by num_key_value_heads"
        )


def build_config(args: argparse.Namespace) -> dict[str, object]:
    return {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": args.hidden_size,
        "intermediate_size": args.intermediate_size,
        "num_hidden_layers": args.num_hidden_layers,
        "num_attention_heads": args.num_attention_heads,
        "num_key_value_heads": args.num_key_value_heads,
        "vocab_size": args.vocab_size,
        "max_position_embeddings": args.max_position_embeddings,
        "rms_norm_eps": args.rms_norm_eps,
        "rope_theta": args.rope_theta,
    }


def build_tensors(args: argparse.Namespace) -> dict[str, torch.Tensor]:
    head_dim = args.hidden_size // args.num_attention_heads
    kv_hidden_size = args.num_key_value_heads * head_dim

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.arange(
            args.vocab_size * args.hidden_size, dtype=torch.float16
        ).reshape(args.vocab_size, args.hidden_size),
        "model.norm.weight": torch.ones(args.hidden_size, dtype=torch.float16),
        "lm_head.weight": torch.arange(
            args.vocab_size * args.hidden_size, dtype=torch.float16
        ).reshape(args.vocab_size, args.hidden_size),
    }
    for layer_idx in range(args.num_hidden_layers):
        prefix = f"model.layers.{layer_idx}"
        tensors[f"{prefix}.input_layernorm.weight"] = torch.ones(
            args.hidden_size, dtype=torch.float16
        )
        tensors[f"{prefix}.self_attn.q_proj.weight"] = torch.ones(
            (args.hidden_size, args.hidden_size), dtype=torch.float16
        )
        tensors[f"{prefix}.self_attn.k_proj.weight"] = torch.ones(
            (kv_hidden_size, args.hidden_size), dtype=torch.float16
        )
        tensors[f"{prefix}.self_attn.v_proj.weight"] = torch.ones(
            (kv_hidden_size, args.hidden_size), dtype=torch.float16
        )
        tensors[f"{prefix}.self_attn.o_proj.weight"] = torch.ones(
            (args.hidden_size, args.hidden_size), dtype=torch.float16
        )
        tensors[f"{prefix}.post_attention_layernorm.weight"] = torch.ones(
            args.hidden_size, dtype=torch.float16
        )
        tensors[f"{prefix}.mlp.gate_proj.weight"] = torch.ones(
            (args.intermediate_size, args.hidden_size), dtype=torch.float16
        )
        tensors[f"{prefix}.mlp.up_proj.weight"] = torch.ones(
            (args.intermediate_size, args.hidden_size), dtype=torch.float16
        )
        tensors[f"{prefix}.mlp.down_proj.weight"] = torch.ones(
            (args.hidden_size, args.intermediate_size), dtype=torch.float16
        )
    return tensors


def main() -> None:
    args = parse_args()
    validate_args(args)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = build_config(args)
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    save_file(build_tensors(args), str(output_dir / "model.safetensors"))


if __name__ == "__main__":
    main()
