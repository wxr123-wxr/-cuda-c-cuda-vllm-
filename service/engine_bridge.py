from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from mytrue_vllm.service.request_store import ServiceEventRecord, ServiceRequestContext
from mytrue_vllm.service.tokenizer_runtime import encode_prompt


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def now_us() -> int:
    return time.time_ns() // 1000


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def tokenize_prompt(model_dir: Path, prompt: str) -> list[int]:
    return encode_prompt(model_dir, prompt)


def build_requests_payload(contexts: list[ServiceRequestContext]) -> dict:
    return {
        "requests": [
            {
                "request_id": ctx.request_id,
                "token_ids": list(ctx.prompt_token_ids),
                "max_new_tokens": ctx.max_new_tokens,
                "arrival_iteration": 0,
            }
            for ctx in contexts
        ]
    }


def parse_event_record_payload(payload: dict) -> ServiceEventRecord:
    return ServiceEventRecord(
        request_id=str(payload["request_id"]),
        phase=str(payload["phase"]),
        emitted_token_id=payload.get("emitted_token_id"),
        generated_token_count=int(payload.get("generated_token_count", 0)),
        event_time_us=int(payload.get("event_time_us", 0)),
        iteration=payload.get("iteration"),
        kv_cache_seq_len=int(payload.get("kv_cache_seq_len", 0)),
    )


def run_batch_and_stream_events(
    *,
    contexts: list[ServiceRequestContext],
    model_dir: Path,
    qwen_infer_bin: Path,
    requests_json: Path,
    output_json: Path,
    max_running_requests: int,
    max_batch_tokens: int,
    prefill_chunk_tokens: int,
) -> None:
    payload = build_requests_payload(contexts)
    write_json(requests_json, payload)

    command = [
        str(qwen_infer_bin),
        "--model-dir",
        str(model_dir),
        "--requests-json",
        str(requests_json),
        "--kv-cache-backend",
        "paged",
        "--max-running-requests",
        str(max_running_requests),
        "--max-batch-tokens",
        str(max_batch_tokens),
        "--prefill-chunk-tokens",
        str(prefill_chunk_tokens),
        "--stream-events-jsonl",
        "-",
        "--dump-steps-json",
        str(output_json),
    ]
    context_by_id = {ctx.request_id: ctx for ctx in contexts}
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )

    try:
        stdout_iter = process.stdout if process.stdout is not None else ()
        for raw_line in stdout_iter:
            line = raw_line.strip()
            if not line:
                continue
            record = _parse_event_record(line)
            ctx = context_by_id.get(record.request_id)
            if ctx is None:
                continue
            apply_event_to_context(ctx, record, now_us())

        return_code = process.wait()
        stderr_text = ""
        stderr_stream = getattr(process, "stderr", None)
        if stderr_stream is not None and hasattr(stderr_stream, "read"):
            stderr_text = stderr_stream.read()
        if return_code != 0:
            message = stderr_text.strip() or f"qwen_infer exited with code {return_code}"
            for ctx in contexts:
                if ctx.state not in {"finished", "failed"}:
                    ctx.mark_failed(now_us(), message)
                    ctx.append_event(
                        ServiceEventRecord(
                            request_id=ctx.request_id,
                            phase="failed",
                            event_time_us=ctx.finish_time_us or now_us(),
                        )
                    )
            raise RuntimeError(message)

        merge_batch_results(contexts, read_json(output_json))
    finally:
        if getattr(process, "stdout", None) is not None and hasattr(process.stdout, "close"):
            process.stdout.close()
        if getattr(process, "stderr", None) is not None and hasattr(process.stderr, "close"):
            process.stderr.close()


def _parse_event_record(line: str) -> ServiceEventRecord:
    payload = json.loads(line)
    return parse_event_record_payload(payload)


def apply_event_to_context(
    ctx: ServiceRequestContext,
    record: ServiceEventRecord,
    local_event_time_us: int,
) -> None:
    if record.phase == "admitted":
        ctx.mark_admitted(local_event_time_us)
        ctx.append_event(record, local_time_us=local_event_time_us)
        return
    if record.phase in {"prefill", "decode"}:
        ctx.mark_running_phase(record.phase, local_event_time_us)
        ctx.append_event(record, local_time_us=local_event_time_us)
        return
    if record.phase == "finished":
        ctx.mark_finished(local_event_time_us, finish_reason="completed")
        ctx.append_event(record, local_time_us=local_event_time_us)
        return
    ctx.append_event(record, local_time_us=local_event_time_us)


def merge_batch_results(
    contexts: list[ServiceRequestContext], payload: dict
) -> None:
    result_by_id = {
        str(request["request_id"]): request for request in payload.get("requests", [])
    }
    for ctx in contexts:
        request_payload = result_by_id.get(ctx.request_id)
        if request_payload is None:
            if ctx.state not in {"finished", "failed"}:
                ctx.mark_failed(now_us(), "missing request result in engine output")
                ctx.append_event(
                    ServiceEventRecord(
                        request_id=ctx.request_id,
                        phase="failed",
                        event_time_us=ctx.finish_time_us or now_us(),
                    )
                )
            continue

        ctx.result_payload = request_payload
        generated_token_ids = request_payload.get("generated_token_ids", [])
        ctx.generated_token_ids = list(generated_token_ids)

        validation = request_payload.get("validation", {})
        if ctx.ttft_us is None and validation.get("ttft_us") not in (None, -1):
            ctx.ttft_us = int(validation["ttft_us"])
        if ctx.tpot_us is None and validation.get("tpot_us") is not None:
            ctx.tpot_us = int(validation["tpot_us"])

        if ctx.state != "finished":
            resolved_finish_time_us = now_us()
            ctx.mark_finished(resolved_finish_time_us, finish_reason="completed")
            ctx.append_event(
                ServiceEventRecord(
                    request_id=ctx.request_id,
                    phase="finished",
                    generated_token_count=len(ctx.generated_token_ids),
                    event_time_us=resolved_finish_time_us,
                ),
                local_time_us=resolved_finish_time_us,
            )
