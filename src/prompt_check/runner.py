from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from .config import Config
from .suite import PromptCase, Suite


@dataclass
class PromptResult:
    case: PromptCase
    status: str  # "ok" | "error"
    response: str | None
    error: str | None
    input_tokens: int
    output_tokens: int
    latency_ms: int


@dataclass
class RunResult:
    suite: Suite
    model: str
    results: list[PromptResult] = field(default_factory=list)

    @property
    def total_input_tokens(self) -> int:
        return sum(r.input_tokens for r in self.results)

    @property
    def total_output_tokens(self) -> int:
        return sum(r.output_tokens for r in self.results)


class LLMClient:
    """Minimal OpenAI-compatible chat completions client."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        headers = {"Content-Type": "application/json"}
        if cfg.api_key:
            headers["Authorization"] = f"Bearer {cfg.api_key}"
        self._client = httpx.AsyncClient(
            base_url=cfg.api_base_url,
            headers=headers,
            timeout=cfg.request_timeout,
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def complete(self, model: str, case: PromptCase) -> PromptResult:
        messages: list[dict[str, str]] = []
        if case.system:
            messages.append({"role": "system", "content": case.system})
        messages.append({"role": "user", "content": case.prompt})
        payload: dict[str, Any] = {"model": model, "messages": messages}
        if case.max_tokens is not None:
            payload["max_tokens"] = case.max_tokens
        if case.temperature is not None:
            payload["temperature"] = case.temperature

        last_error: str | None = None
        for attempt in range(2):
            start = time.perf_counter()
            try:
                resp = await self._client.post("/chat/completions", json=payload)
                latency_ms = int((time.perf_counter() - start) * 1000)
                if resp.status_code >= 400:
                    last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                        await asyncio.sleep(1.5)
                        continue
                    return PromptResult(
                        case=case,
                        status="error",
                        response=None,
                        error=last_error,
                        input_tokens=0,
                        output_tokens=0,
                        latency_ms=latency_ms,
                    )
                data = resp.json()
                choice = (data.get("choices") or [{}])[0]
                message = choice.get("message") or {}
                content = message.get("content") or ""
                usage = data.get("usage") or {}
                return PromptResult(
                    case=case,
                    status="ok",
                    response=content,
                    error=None,
                    input_tokens=int(usage.get("prompt_tokens", 0)),
                    output_tokens=int(usage.get("completion_tokens", 0)),
                    latency_ms=latency_ms,
                )
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last_error = f"{type(e).__name__}: {e}"
                if attempt == 0:
                    await asyncio.sleep(1.5)
                    continue
                return PromptResult(
                    case=case,
                    status="error",
                    response=None,
                    error=last_error,
                    input_tokens=0,
                    output_tokens=0,
                    latency_ms=int((time.perf_counter() - start) * 1000),
                )
        return PromptResult(
            case=case,
            status="error",
            response=None,
            error=last_error or "unknown",
            input_tokens=0,
            output_tokens=0,
            latency_ms=0,
        )


async def run_suite_async(
    suite: Suite,
    cases: list[PromptCase],
    model: str,
    cfg: Config,
) -> RunResult:
    client = LLMClient(cfg)
    sem = asyncio.Semaphore(max(1, cfg.concurrency))

    async def worker(case: PromptCase) -> PromptResult:
        async with sem:
            return await client.complete(model, case)

    try:
        tasks = [asyncio.create_task(worker(c)) for c in cases]
        results = await asyncio.gather(*tasks)
    finally:
        await client.close()
    return RunResult(suite=suite, model=model, results=list(results))


def run_suite(
    suite: Suite,
    cases: list[PromptCase],
    model: str,
    cfg: Config,
) -> RunResult:
    return asyncio.run(run_suite_async(suite, cases, model, cfg))
