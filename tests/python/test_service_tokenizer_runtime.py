from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_service_tokenizer_runtime_module():
    module_path = Path("mytrue_vllm/service/tokenizer_runtime.py").resolve()
    spec = importlib.util.spec_from_file_location(
        "service_tokenizer_runtime_test_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_encode_and_decode_reuse_single_cached_tokenizer(
    monkeypatch,
    tmp_path: Path,
) -> None:
    module = _load_service_tokenizer_runtime_module()
    load_calls: list[str] = []
    encode_calls: list[str] = []
    decode_calls: list[list[int]] = []

    class FakeTokenizer:
        def __call__(self, prompt: str, *, add_special_tokens: bool = False):
            encode_calls.append(prompt)
            assert add_special_tokens is False
            return {"input_ids": [len(prompt), len(prompt) + 1]}

        def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True):
            decode_calls.append(list(token_ids))
            assert skip_special_tokens is True
            return "decoded:" + ",".join(str(token) for token in token_ids)

    def fake_load_hf_tokenizer(model_dir: Path):
        load_calls.append(str(model_dir))
        return FakeTokenizer()

    monkeypatch.setattr(module, "_load_hf_tokenizer", fake_load_hf_tokenizer)
    module.clear_tokenizer_runtime_cache()

    model_dir = tmp_path / "model-a"
    tokens_a = module.encode_prompt(model_dir, "hello")
    tokens_b = module.encode_prompt(model_dir, "world")
    text = module.decode_token_ids(model_dir, [11, 12, 13])

    assert tokens_a == [5, 6]
    assert tokens_b == [5, 6]
    assert text == "decoded:11,12,13"
    assert len(load_calls) == 1
    assert encode_calls == ["hello", "world"]
    assert decode_calls == [[11, 12, 13]]


def test_different_model_dirs_get_distinct_cached_tokenizers(
    monkeypatch,
    tmp_path: Path,
) -> None:
    module = _load_service_tokenizer_runtime_module()
    load_calls: list[str] = []

    class FakeTokenizer:
        def __init__(self, label: str) -> None:
            self.label = label

        def __call__(self, prompt: str, *, add_special_tokens: bool = False):
            return {"input_ids": [1]}

        def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True):
            return self.label

    def fake_load_hf_tokenizer(model_dir: Path):
        load_calls.append(str(model_dir))
        return FakeTokenizer(model_dir.name)

    monkeypatch.setattr(module, "_load_hf_tokenizer", fake_load_hf_tokenizer)
    module.clear_tokenizer_runtime_cache()

    model_dir_a = tmp_path / "model-a"
    model_dir_b = tmp_path / "model-b"
    assert module.decode_token_ids(model_dir_a, [1]) == "model-a"
    assert module.decode_token_ids(model_dir_b, [1]) == "model-b"
    assert len(load_calls) == 2
