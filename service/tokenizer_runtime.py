from __future__ import annotations

import threading
from pathlib import Path
from typing import Any


class ServiceTokenizerRuntime:
    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._lock = threading.RLock()

    def encode_prompt(self, prompt: str) -> list[int]:
        with self._lock:
            payload = self._tokenizer(prompt, add_special_tokens=False)
        return list(payload["input_ids"])

    def decode_token_ids(self, token_ids: list[int]) -> str:
        with self._lock:
            return str(
                self._tokenizer.decode(
                    token_ids,
                    skip_special_tokens=True,
                )
            )


_RUNTIME_CACHE_LOCK = threading.Lock()
_RUNTIME_CACHE: dict[str, ServiceTokenizerRuntime] = {}


def _normalize_model_dir(model_dir: Path | str) -> str:
    return str(Path(model_dir).resolve())


def _load_hf_tokenizer(model_dir: Path):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "transformers is required for service tokenizer runtime"
        ) from exc
    return AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)


def get_tokenizer_runtime(model_dir: Path | str) -> ServiceTokenizerRuntime:
    normalized_model_dir = _normalize_model_dir(model_dir)
    with _RUNTIME_CACHE_LOCK:
        runtime = _RUNTIME_CACHE.get(normalized_model_dir)
        if runtime is None:
            runtime = ServiceTokenizerRuntime(
                _load_hf_tokenizer(Path(normalized_model_dir))
            )
            _RUNTIME_CACHE[normalized_model_dir] = runtime
        return runtime


def encode_prompt(model_dir: Path | str, prompt: str) -> list[int]:
    return get_tokenizer_runtime(model_dir).encode_prompt(prompt)


def decode_token_ids(model_dir: Path | str, token_ids: list[int]) -> str:
    if not token_ids:
        return ""
    return get_tokenizer_runtime(model_dir).decode_token_ids(list(token_ids))


def clear_tokenizer_runtime_cache() -> None:
    with _RUNTIME_CACHE_LOCK:
        _RUNTIME_CACHE.clear()
