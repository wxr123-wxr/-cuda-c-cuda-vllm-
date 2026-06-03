from __future__ import annotations

__all__ = ["InferenceService", "create_app"]


def __getattr__(name: str):
    if name in {"InferenceService", "create_app"}:
        from mytrue_vllm.service.api import InferenceService, create_app

        exported = {
            "InferenceService": InferenceService,
            "create_app": create_app,
        }
        return exported[name]
    raise AttributeError(name)
