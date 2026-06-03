from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument(
        "--qwen-infer-bin",
        default=str((Path("mytrue_vllm/build/Release/qwen_infer.exe")).resolve()),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-batch-size", type=int, default=8)
    parser.add_argument("--max-wait-ms", type=int, default=5)
    parser.add_argument("--max-running-requests", type=int, default=8)
    parser.add_argument("--max-batch-tokens", type=int, default=256)
    parser.add_argument("--prefill-chunk-tokens", type=int, default=128)
    parser.add_argument("--request-timeout-s", type=float, default=120.0)
    parser.add_argument("--queue-timeout-s", type=float, default=30.0)
    parser.add_argument("--max-service-requests", type=int, default=256)
    parser.add_argument("--max-prompt-tokens", type=int, default=4096)
    parser.add_argument(
        "--service-engine-mode",
        choices=("oneshot", "resident"),
        default="oneshot",
    )
    parser.add_argument(
        "--work-dir",
        default=str((Path("mytrue_vllm/reports/service_runs")).resolve()),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import uvicorn

    from mytrue_vllm.service.api import InferenceService, create_app

    service = InferenceService(
        model_dir=Path(args.model_dir).resolve(),
        qwen_infer_bin=Path(args.qwen_infer_bin).resolve(),
        max_batch_size=args.max_batch_size,
        max_wait_ms=args.max_wait_ms,
        max_running_requests=args.max_running_requests,
        max_batch_tokens=args.max_batch_tokens,
        prefill_chunk_tokens=args.prefill_chunk_tokens,
        request_timeout_s=args.request_timeout_s,
        queue_timeout_s=args.queue_timeout_s,
        max_service_requests=args.max_service_requests,
        max_prompt_tokens=args.max_prompt_tokens,
        service_engine_mode=args.service_engine_mode,
        work_dir=Path(args.work_dir).resolve(),
    )
    app = create_app(service=service)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
