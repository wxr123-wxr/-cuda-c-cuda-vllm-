from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def command_exists(name: str) -> bool:
    return shutil.which(name) is not None


def run_checked(command: list[str]) -> None:
    subprocess.run(command, check=True)


def _normalize_token_ids(value: Any) -> list[int]:
    if not isinstance(value, list):
        raise ValueError("token_ids must be a list")
    return [int(token_id) for token_id in value]


def _materialize_prompt_file_tokens(
    *,
    model_dir: str,
    prompt_file: str,
    tokenize_script: Path,
) -> list[int]:
    with NamedTemporaryFile(
        mode="w",
        suffix=".json",
        delete=False,
        encoding="utf-8",
    ) as handle:
        output_json = Path(handle.name)

    try:
        run_checked(
            [
                "uv",
                "run",
                "--no-project",
                "--with",
                "transformers",
                "python",
                str(tokenize_script),
                "--model-dir",
                model_dir,
                "--prompt-file",
                prompt_file,
                "--output-json",
                str(output_json),
            ]
        )
        payload = read_json(output_json)
        return _normalize_token_ids(payload.get("token_ids"))
    finally:
        output_json.unlink(missing_ok=True)


def materialize_request_tokens(
    *,
    model_dir: str,
    requests_json: Path,
    tokenize_script: Path,
) -> Path:
    payload = read_json(requests_json)
    requests = payload.get("requests")
    if not isinstance(requests, list):
        raise ValueError("requests JSON must contain a top-level 'requests' list")

    normalized_requests: list[dict[str, Any]] = []
    for index, request in enumerate(requests):
        if not isinstance(request, dict):
            raise ValueError(f"request at index {index} must be an object")

        if "token_ids" in request:
            token_ids = _normalize_token_ids(request["token_ids"])
        elif "prompt_file" in request:
            token_ids = _materialize_prompt_file_tokens(
                model_dir=model_dir,
                prompt_file=str(request["prompt_file"]),
                tokenize_script=tokenize_script,
            )
        else:
            raise ValueError(
                f"request at index {index} must include token_ids or prompt_file"
            )

        normalized_request = {
            "request_id": str(request.get("request_id", f"request-{index}")),
            "token_ids": token_ids,
            "max_new_tokens": int(request.get("max_new_tokens", 0)),
        }
        if "arrival_iteration" in request:
            normalized_request["arrival_iteration"] = int(request["arrival_iteration"])
        normalized_requests.append(normalized_request)

    output_path = requests_json.with_name("normalized_requests.json")
    write_json(output_path, {"requests": normalized_requests})
    return output_path
