from __future__ import annotations

import argparse
import math
from pathlib import Path

from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--prompt-file", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--block-tokens", type=int, default=16)
    return parser.parse_args()


def logical_block_count(seq_len: int, block_tokens: int) -> int:
    if seq_len <= 0:
        return 0
    return math.ceil(seq_len / block_tokens)


def build_block_table(total_blocks: int, used_blocks: int) -> list[int]:
    return [total_blocks - 1 - idx for idx in range(used_blocks)]


def print_layout(label: str, seq_len: int, block_tokens: int, total_blocks: int) -> None:
    used_blocks = logical_block_count(seq_len, block_tokens)
    block_table = build_block_table(total_blocks, used_blocks)

    print(f"{label}:")
    print(f"  kv_cache_seq_len: {seq_len}")
    print(f"  logical_block_count: {used_blocks}")
    if not block_table:
        print("  block_table: <empty>")
        return
    print("  block_table:")
    for logical_idx, physical_idx in enumerate(block_table):
        print(f"    logical {logical_idx} -> physical {physical_idx}")


def main() -> None:
    args = parse_args()
    if args.max_new_tokens < 0:
        raise ValueError("--max-new-tokens must be non-negative")
    if args.block_tokens <= 0:
        raise ValueError("--block-tokens must be positive")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    token_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    prompt_len = len(token_ids)
    reserved_seq_len = prompt_len + args.max_new_tokens
    total_blocks = logical_block_count(reserved_seq_len, args.block_tokens)

    print(f"Prompt file: {Path(args.prompt_file).resolve()}")
    print(f"Prompt token length: {prompt_len}")
    print(f"Configured max_new_tokens: {args.max_new_tokens}")
    print(f"Configured block_tokens: {args.block_tokens}")
    print(f"Reserved max_seq_len: {reserved_seq_len}")
    print(f"Reserved physical block capacity: {total_blocks}")
    print()

    if args.max_new_tokens == 0:
        print("No generation steps requested.")
        return

    print_layout("Prefill", prompt_len, args.block_tokens, total_blocks)
    for decode_idx in range(1, args.max_new_tokens):
        print()
        print_layout(
            f"Decode step {decode_idx}",
            prompt_len + decode_idx,
            args.block_tokens,
            total_blocks,
        )


if __name__ == "__main__":
    main()
