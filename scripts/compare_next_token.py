from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected", required=True)
    parser.add_argument("--actual", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    expected = json.loads(Path(args.expected).read_text(encoding="utf-8"))
    actual = json.loads(Path(args.actual).read_text(encoding="utf-8"))

    for exp_step, act_step in zip(expected["steps"], actual["steps"]):
        if exp_step["argmax_token_id"] != act_step["argmax_token_id"]:
            print(
                f"step={exp_step['step']} "
                f"expected={exp_step['argmax_token_id']} "
                f"actual={act_step['argmax_token_id']}"
            )
            raise SystemExit(1)

    if len(expected["steps"]) != len(actual["steps"]):
        print(
            f"length mismatch expected={len(expected['steps'])} "
            f"actual={len(actual['steps'])}"
        )
        raise SystemExit(1)

    print("all argmax tokens match")


if __name__ == "__main__":
    main()
