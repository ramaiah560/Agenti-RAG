"""Per-query latency, token and cost accounting (works for every pipeline)."""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field

from langchain_core.callbacks import get_usage_metadata_callback

# USD per 1M tokens (input, output). Keep in sync with your provider's price page.
PRICES: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.15, 0.75),
    "openai/gpt-oss-20b": (0.10, 0.50),
    "qwen/qwen3.8-27b": (0.20, 0.60),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
}
# Non-LLM per-call costs (USD) - adjust to your plan.
FLAT = {"tavily_search": 0.008, "cohere_rerank": 0.002}


def _price(model: str) -> tuple[float, float]:
    for key in sorted(PRICES, key=len, reverse=True):
        if key in model:
            return PRICES[key]
    return (0.0, 0.0)


@dataclass
class Usage:
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    by_model: dict = field(default_factory=dict)

    def add_flat(self, kind: str, n: int = 1) -> None:
        self.cost_usd += FLAT.get(kind, 0.0) * n


@contextmanager
def track():
    usage = Usage()
    t0 = time.perf_counter()
    with get_usage_metadata_callback() as cb:
        yield usage
    usage.latency_s = time.perf_counter() - t0
    for model, md in cb.usage_metadata.items():
        i, o = md.get("input_tokens", 0), md.get("output_tokens", 0)
        pi, po = _price(model)
        usage.input_tokens += i
        usage.output_tokens += o
        usage.cost_usd += i / 1e6 * pi + o / 1e6 * po
        usage.by_model[model] = md
