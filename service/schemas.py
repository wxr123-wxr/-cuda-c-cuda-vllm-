from __future__ import annotations

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int
    temperature: float = 0.0
    top_p: float = 1.0
    stream: bool = False
    request_id: str | None = None


class GenerateResponse(BaseModel):
    request_id: str
    text: str
    generated_token_ids: list[int]
    ttft_ms: float
    tpot_ms: float
    total_latency_ms: float


class ServiceEvent(BaseModel):
    request_id: str
    phase: str
    emitted_token_id: int | None = None
    generated_token_count: int = 0
    event_time_us: int = Field(default=0)
    iteration: int | None = None
    kv_cache_seq_len: int = 0


class RequestStatusResponse(BaseModel):
    request_id: str
    state: str
    finish_reason: str | None = None
    error_message: str | None = None
    generated_token_ids: list[int]
    queue_wait_ms: float | None = None
    ttft_ms: float | None = None
    total_latency_ms: float | None = None


class CancelRequestResponse(BaseModel):
    request_id: str
    accepted: bool
    state: str
    detail: str
