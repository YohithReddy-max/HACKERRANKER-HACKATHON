"""Configuration and pricing metadata for the Campaign Budget Agent and Evaluator."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
TRACES_DIR = CODE_DIR / "traces"
EVAL_DIR = CODE_DIR / "evaluation"
CACHE_DIR = CODE_DIR / ".cache"

# Load .env from code/ or repo root if present (without overriding explicit shell env vars)
load_dotenv(CODE_DIR / ".env", override=False)
load_dotenv(REPO_ROOT / ".env", override=False)

# Per-1M-token USD pricing estimates for usage_report.md (input_usd_per_1m, output_usd_per_1m)
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.1-flash-lite-preview": (0.25, 1.50),
    "gemini-flash-lite-latest": (0.30, 2.50),
    "gemini-flash-latest": (0.50, 3.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
}


@dataclass(frozen=True)
class RuntimeConfig:
    """Runtime settings resolved from environment variables and CLI flags."""

    provider: str
    llm_model: str
    llm_model_pool: tuple[str, ...]
    vlm_model: str
    eval_model: str
    concurrency: int
    max_agent_steps: int
    temperature: float
    rpm_limit: int
    eval_batch_size: int
    thinking_budget: int
    dataset_dir: Path
    output_csv_path: Path
    traces_dir: Path
    eval_dir: Path
    cache_dir: Path


def get_config(
    provider: str | None = None,
    llm_model: str | None = None,
    vlm_model: str | None = None,
    eval_model: str | None = None,
    concurrency: int | None = None,
    output_csv_path: Path | None = None,
) -> RuntimeConfig:
    """Build runtime configuration with environment defaults."""
    resolved_provider = (provider or os.getenv("LLM_PROVIDER") or "gemini").strip().lower()

    default_model_by_provider = {
        "gemini": "gemini-3.5-flash-lite",
        "openai": "gpt-4.1-mini",
        "anthropic": "claude-haiku-4-5",
    }
    default_vlm_by_provider = {
        "gemini": "gemini-3.1-flash-lite",
        "openai": "gpt-4.1-mini",
        "anthropic": "claude-haiku-4-5",
    }
    default_eval_by_provider = {
        "gemini": "gemini-flash-lite-latest",
        "openai": "gpt-4.1-mini",
        "anthropic": "claude-haiku-4-5",
    }
    default_model = default_model_by_provider.get(resolved_provider, "gemini-3.5-flash-lite")
    resolved_llm = (llm_model or os.getenv("LLM_MODEL") or default_model).strip()
    pool_raw = os.getenv("LLM_MODEL_POOL", "").strip()
    if pool_raw and not llm_model:
        resolved_pool = tuple(x.strip() for x in pool_raw.split(",") if x.strip())
    else:
        resolved_pool = (resolved_llm,)
    resolved_vlm = (
        vlm_model
        or os.getenv("VLM_MODEL")
        or default_vlm_by_provider.get(resolved_provider, resolved_llm)
    ).strip()
    resolved_eval = (
        eval_model
        or os.getenv("EVAL_MODEL")
        or default_eval_by_provider.get(resolved_provider, resolved_llm)
    ).strip()
    default_rpm = 12 if resolved_provider == "gemini" else 0

    return RuntimeConfig(
        provider=resolved_provider,
        llm_model=resolved_llm,
        llm_model_pool=resolved_pool,
        vlm_model=resolved_vlm,
        eval_model=resolved_eval,
        concurrency=concurrency or int(os.getenv("CONCURRENCY", "4")),
        max_agent_steps=int(os.getenv("MAX_AGENT_STEPS", "10")),
        temperature=float(os.getenv("TEMPERATURE", "0.1")),
        rpm_limit=int(os.getenv("RPM_LIMIT", str(default_rpm))),
        eval_batch_size=int(os.getenv("EVAL_BATCH_SIZE", "5")),
        thinking_budget=int(os.getenv("THINKING_BUDGET", "512")),
        dataset_dir=DATASET_DIR,
        output_csv_path=output_csv_path or (REPO_ROOT / "output.csv"),
        traces_dir=TRACES_DIR,
        eval_dir=EVAL_DIR,
        cache_dir=CACHE_DIR,
    )


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a model call from published token pricing."""
    # Match exact or prefix
    pricing = MODEL_PRICING_USD_PER_1M.get(model)
    if pricing is None:
        for known, pair in MODEL_PRICING_USD_PER_1M.items():
            if model.startswith(known):
                pricing = pair
                break
    if pricing is None:
        pricing = (0.50, 2.00)  # conservative fallback if custom model name
    in_rate, out_rate = pricing
    return (input_tokens / 1_000_000.0) * in_rate + (output_tokens / 1_000_000.0) * out_rate
