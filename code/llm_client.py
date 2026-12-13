"""Unified multi-provider LLM & VLM client with token/cost tracking and tool-calling loops."""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any, Callable

from config import RuntimeConfig, estimate_cost_usd


class TransientModelError(RuntimeError):
    """Retryable transient API or rate-limit failure."""


class ModelRateLimiter:
    """Thread-safe per-model sliding-window RPM rate limiter."""

    def __init__(self, rpm_limit: int) -> None:
        self.rpm_limit = rpm_limit
        self._lock = threading.Lock()
        self._timestamps: dict[str, deque[float]] = {}

    def acquire(self, model: str) -> None:
        if self.rpm_limit <= 0:
            return
        while True:
            wait_s = 0.0
            with self._lock:
                dq = self._timestamps.setdefault(model, deque())
                now = time.monotonic()
                while dq and now - dq[0] >= 61.0:
                    dq.popleft()
                if len(dq) < self.rpm_limit:
                    dq.append(now)
                    return
                wait_s = max(0.2, 61.0 - (now - dq[0]))
            time.sleep(min(wait_s, 15.0))


@dataclass
class UsageRecord:
    purpose: str  # "agent" | "media_vlm" | "evaluator"
    provider: str
    model: str
    case_id: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    latency_ms: int
    estimated_cost_usd: float


class UsageTracker:
    """Thread-safe accumulator for model calls, tokens, and costs."""

    def __init__(self, log_path: Any = None) -> None:
        self._lock = threading.Lock()
        self._records: list[UsageRecord] = []
        self._log_path = log_path

    def load_record(self, rec_dict: dict[str, Any]) -> None:
        rec = UsageRecord(**rec_dict)
        with self._lock:
            self._records.append(rec)

    def add(
        self,
        *,
        purpose: str,
        provider: str,
        model: str,
        case_id: str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
        latency_ms: int = 0,
    ) -> UsageRecord:
        cost = estimate_cost_usd(model, input_tokens, output_tokens)
        rec = UsageRecord(
            purpose=purpose,
            provider=provider,
            model=model,
            case_id=case_id,
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
            cached_tokens=int(cached_tokens),
            latency_ms=int(latency_ms),
            estimated_cost_usd=cost,
        )
        with self._lock:
            self._records.append(rec)
            if self._log_path is not None:
                with self._log_path.open("a", encoding="utf-8", newline="\n") as uf:
                    uf.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
        return rec

    def records(self) -> list[dict[str, Any]]:
        with self._lock:
            return [asdict(r) for r in self._records]

    def summary(self, num_requests: int) -> dict[str, Any]:
        with self._lock:
            recs = list(self._records)
        by_model: dict[tuple[str, str], dict[str, Any]] = {}
        by_purpose: dict[str, dict[str, Any]] = {}
        total_calls = len(recs)
        total_in = 0
        total_out = 0
        total_cached = 0
        total_cost = 0.0

        for r in recs:
            total_in += r.input_tokens
            total_out += r.output_tokens
            total_cached += r.cached_tokens
            total_cost += r.estimated_cost_usd

            mk = (r.provider, r.model)
            m_entry = by_model.setdefault(
                mk,
                {
                    "provider": r.provider,
                    "model": r.model,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cached_tokens": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                },
            )
            m_entry["calls"] += 1
            m_entry["input_tokens"] += r.input_tokens
            m_entry["output_tokens"] += r.output_tokens
            m_entry["cached_tokens"] += r.cached_tokens
            m_entry["total_tokens"] += r.input_tokens + r.output_tokens
            m_entry["estimated_cost_usd"] += r.estimated_cost_usd

            p_entry = by_purpose.setdefault(
                r.purpose,
                {
                    "purpose": r.purpose,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                },
            )
            p_entry["calls"] += 1
            p_entry["input_tokens"] += r.input_tokens
            p_entry["output_tokens"] += r.output_tokens
            p_entry["total_tokens"] += r.input_tokens + r.output_tokens
            p_entry["estimated_cost_usd"] += r.estimated_cost_usd

        denom = max(num_requests, 1)
        total_tokens = total_in + total_out
        return {
            "num_requests": num_requests,
            "total_calls": total_calls,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_cached_tokens": total_cached,
            "total_tokens": total_tokens,
            "avg_tokens_per_request": round(total_tokens / denom, 2),
            "estimated_total_cost_usd": round(total_cost, 6),
            "estimated_cost_per_request_usd": round(total_cost / denom, 6),
            "by_model": sorted(by_model.values(), key=lambda x: (x["provider"], x["model"])),
            "by_purpose": sorted(by_purpose.values(), key=lambda x: x["purpose"]),
        }


def _strip_json_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    if not s.startswith("{") and "{" in s and "}" in s:
        start = s.find("{")
        end = s.rfind("}")
        if end > start:
            s = s[start : end + 1]
    return s


def _is_retryable_exc(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "429",
            "rate limit",
            "quota",
            "resource exhausted",
            "timeout",
            "timed out",
            "503",
            "502",
            "500",
            "temporarily unavailable",
            "connection",
        )
    )


def _extract_retry_delay_seconds(exc: Exception) -> float | None:
    msg = str(exc)
    m = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
    if m:
        return float(m.group(1)) + 1.5
    m2 = re.search(r"retryDelay['\"]?:\s*['\"]?(\d+)s", msg)
    if m2:
        return float(m2.group(1)) + 1.5
    return None


class LLMClient:
    """Unified wrapper over Gemini, OpenAI, and Anthropic SDKs."""

    GEMINI_FALLBACK_ORDER = [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite-preview",
        "gemini-3.1-flash-lite",
        "gemini-flash-lite-latest",
        "gemini-3-flash-preview",
        "gemini-4-hydrogen",
        "gemini-flash-latest",
    ]

    def __init__(self, cfg: RuntimeConfig, tracker: UsageTracker) -> None:
        self.cfg = cfg
        self.tracker = tracker
        self.provider = cfg.provider
        self.rate_limiter = ModelRateLimiter(cfg.rpm_limit)
        self._exhausted_models: set[str] = set()
        self._gemini_client = None
        self._openai_client = None
        self._anthropic_client = None

    def _get_gemini(self):
        if self._gemini_client is None:
            from google import genai

            api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is not set. Add GEMINI_API_KEY to code/.env or your environment."
                )
            self._gemini_client = genai.Client(api_key=api_key, http_options={"timeout": 60000})
        return self._gemini_client

    def _get_openai(self):
        if self._openai_client is None:
            from openai import OpenAI

            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "OPENAI_API_KEY is not set. Add OPENAI_API_KEY to code/.env or your environment."
                )
            base_url = os.getenv("OPENAI_BASE_URL") or None
            self._openai_client = OpenAI(api_key=api_key, base_url=base_url)
        return self._openai_client

    def _get_anthropic(self):
        if self._anthropic_client is None:
            import anthropic

            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "ANTHROPIC_API_KEY is not set. Add ANTHROPIC_API_KEY to code/.env or your environment."
                )
            self._anthropic_client = anthropic.Anthropic(api_key=api_key)
        return self._anthropic_client

    def _resolve_active_model(self, requested: str) -> str:
        if self.provider != "gemini" or requested not in self._exhausted_models:
            return requested
        for cand in self.GEMINI_FALLBACK_ORDER:
            if cand not in self._exhausted_models:
                return cand
        return requested

    def _run_with_retry(self, model: str, fn_factory: Callable[[str], Any]) -> tuple[str, Any]:
        max_attempts = 12
        active_model = self._resolve_active_model(model)
        for attempt in range(1, max_attempts + 1):
            active_model = self._resolve_active_model(active_model)
            self.rate_limiter.acquire(active_model)
            try:
                return active_model, fn_factory(active_model)
            except Exception as exc:
                msg = str(exc)
                if "PerDay" in msg:
                    self._exhausted_models.add(active_model)
                    next_model = self._resolve_active_model(active_model)
                    if next_model != active_model:
                        active_model = next_model
                        continue
                    raise
                if not _is_retryable_exc(exc) or attempt == max_attempts:
                    raise
                delay = _extract_retry_delay_seconds(exc)
                if delay is None:
                    delay = min(30.0, 2.0 * (1.6 ** (attempt - 1)))
                time.sleep(delay)
        raise RuntimeError(f"Exhausted retries for model {active_model}")

    def _call_gemini(
        self,
        *,
        model: str,
        contents: Any,
        system_instruction: str,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        temperature: float = 0.1,
    ) -> tuple[str, Any]:
        from google.genai import types

        client = self._get_gemini()
        tool_objs = None
        if tools:
            decls = [
                types.FunctionDeclaration(
                    name=t["name"],
                    description=t["description"],
                    parameters_json_schema=t["parameters"],
                )
                for t in tools
            ]
            tool_objs = [types.Tool(function_declarations=decls)]

        t_cfg = None
        tb = getattr(self.cfg, "thinking_budget", None)
        if tb is not None and tb >= 0 and (
            model.startswith("gemini-3") or model.startswith("gemini-4") or "flash-latest" in model
        ) and "lite" not in model:
            t_cfg = types.ThinkingConfig(thinking_budget=tb)

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            tools=tool_objs,
            response_mime_type="application/json" if json_mode else None,
            thinking_config=t_cfg,
        )
        return self._run_with_retry(
            model, lambda m: client.models.generate_content(model=m, contents=contents, config=config)
        )

    def _call_openai(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        temperature: float = 0.1,
    ) -> Any:
        client = self._get_openai()
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["parameters"],
                    },
                }
                for t in tools
            ]
            kwargs["tool_choice"] = "auto"
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        _, res = self._run_with_retry(model, lambda m: client.chat.completions.create(**{**kwargs, "model": m}))
        return res

    def _call_anthropic(
        self,
        *,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.1,
    ) -> Any:
        client = self._get_anthropic()
        kwargs: dict[str, Any] = {
            "model": model,
            "system": system,
            "messages": messages,
            "max_tokens": 4096,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = [
                {
                    "name": t["name"],
                    "description": t["description"],
                    "input_schema": t["parameters"],
                }
                for t in tools
            ]
        _, res = self._run_with_retry(model, lambda m: client.messages.create(**{**kwargs, "model": m}))
        return res

    def generate_multimodal_text(
        self,
        *,
        prompt: str,
        system_instruction: str,
        media_parts: list[tuple[bytes, str]],
        case_id: str,
        purpose: str = "media_vlm",
        model: str | None = None,
    ) -> str:
        """Run a multimodal vision/video understanding query and track tokens."""
        target_model = model or self.cfg.vlm_model
        t0 = time.perf_counter()

        if self.provider == "gemini":
            from google.genai import types

            parts = [types.Part.from_bytes(data=b, mime_type=m) for b, m in media_parts]
            parts.append(types.Part.from_text(text=prompt))
            target_model, resp = self._call_gemini(
                model=target_model,
                contents=[types.Content(role="user", parts=parts)],
                system_instruction=system_instruction,
                temperature=self.cfg.temperature,
            )
            usage = getattr(resp, "usage_metadata", None)
            in_tok = getattr(usage, "prompt_token_count", 0) or 0
            out_tok = (getattr(usage, "candidates_token_count", 0) or 0) + (
                getattr(usage, "thoughts_token_count", 0) or 0
            )
            cached_tok = getattr(usage, "cached_content_token_count", 0) or 0
            text = resp.text or ""

        elif self.provider == "openai":
            content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            for b, m in media_parts:
                if m.startswith("image/"):
                    b64 = base64.b64encode(b).decode("ascii")
                    content.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{m};base64,{b64}", "detail": "high"},
                        }
                    )
            resp = self._call_openai(
                model=target_model,
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": content},
                ],
                temperature=self.cfg.temperature,
            )
            usage = resp.usage
            in_tok = getattr(usage, "prompt_tokens", 0) or 0
            out_tok = getattr(usage, "completion_tokens", 0) or 0
            cached_tok = 0
            text = resp.choices[0].message.content or ""

        elif self.provider == "anthropic":
            content = []
            for b, m in media_parts:
                if m.startswith("image/"):
                    b64 = base64.b64encode(b).decode("ascii")
                    content.append(
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": m, "data": b64},
                        }
                    )
            content.append({"type": "text", "text": prompt})
            resp = self._call_anthropic(
                model=target_model,
                system=system_instruction,
                messages=[{"role": "user", "content": content}],
                temperature=self.cfg.temperature,
            )
            in_tok = getattr(resp.usage, "input_tokens", 0) or 0
            out_tok = getattr(resp.usage, "output_tokens", 0) or 0
            cached_tok = 0
            text = "".join(
                blk.text for blk in resp.content if getattr(blk, "type", "") == "text"
            )
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

        latency_ms = int((time.perf_counter() - t0) * 1000)
        self.tracker.add(
            purpose=purpose,
            provider=self.provider,
            model=target_model,
            case_id=case_id,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_tokens=cached_tok,
            latency_ms=latency_ms,
        )
        return text

    def generate_json(
        self,
        *,
        prompt: str,
        system_instruction: str,
        case_id: str,
        purpose: str = "evaluator",
        model: str | None = None,
    ) -> dict[str, Any]:
        """Run a single-turn structured JSON generation call."""
        target_model = model or self.cfg.eval_model
        t0 = time.perf_counter()

        if self.provider == "gemini":
            from google.genai import types

            target_model, resp = self._call_gemini(
                model=target_model,
                contents=[
                    types.Content(
                        role="user", parts=[types.Part.from_text(text=prompt)]
                    )
                ],
                system_instruction=system_instruction,
                json_mode=True,
                temperature=0.0,
            )
            usage = getattr(resp, "usage_metadata", None)
            in_tok = getattr(usage, "prompt_token_count", 0) or 0
            out_tok = (getattr(usage, "candidates_token_count", 0) or 0) + (
                getattr(usage, "thoughts_token_count", 0) or 0
            )
            cached_tok = getattr(usage, "cached_content_token_count", 0) or 0
            raw = resp.text or "{}"

        elif self.provider == "openai":
            resp = self._call_openai(
                model=target_model,
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": prompt},
                ],
                json_mode=True,
                temperature=0.0,
            )
            usage = resp.usage
            in_tok = getattr(usage, "prompt_tokens", 0) or 0
            out_tok = getattr(usage, "completion_tokens", 0) or 0
            cached_tok = 0
            raw = resp.choices[0].message.content or "{}"

        elif self.provider == "anthropic":
            resp = self._call_anthropic(
                model=target_model,
                system=system_instruction + "\nRespond with valid JSON only.",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            in_tok = getattr(resp.usage, "input_tokens", 0) or 0
            out_tok = getattr(resp.usage, "output_tokens", 0) or 0
            cached_tok = 0
            raw = "".join(
                blk.text for blk in resp.content if getattr(blk, "type", "") == "text"
            )
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

        latency_ms = int((time.perf_counter() - t0) * 1000)
        self.tracker.add(
            purpose=purpose,
            provider=self.provider,
            model=target_model,
            case_id=case_id,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_tokens=cached_tok,
            latency_ms=latency_ms,
        )
        return json.loads(_strip_json_fences(raw))

    def run_tool_loop(
        self,
        *,
        case_id: str,
        system_instruction: str,
        user_prompt: str,
        tools: list[dict[str, Any]],
        tool_executor: Callable[[str, dict[str, Any]], dict[str, Any]],
        max_steps: int | None = None,
        model: str | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Execute a multi-turn tool-calling loop until final JSON output is returned."""
        target_model = model or self.cfg.llm_model
        steps_limit = max_steps or self.cfg.max_agent_steps
        trace_steps: list[dict[str, Any]] = []

        if self.provider == "gemini":
            return self._loop_gemini(
                case_id=case_id,
                model=target_model,
                system_instruction=system_instruction,
                user_prompt=user_prompt,
                tools=tools,
                tool_executor=tool_executor,
                max_steps=steps_limit,
                trace_steps=trace_steps,
            )
        if self.provider == "openai":
            return self._loop_openai(
                case_id=case_id,
                model=target_model,
                system_instruction=system_instruction,
                user_prompt=user_prompt,
                tools=tools,
                tool_executor=tool_executor,
                max_steps=steps_limit,
                trace_steps=trace_steps,
            )
        if self.provider == "anthropic":
            return self._loop_anthropic(
                case_id=case_id,
                model=target_model,
                system_instruction=system_instruction,
                user_prompt=user_prompt,
                tools=tools,
                tool_executor=tool_executor,
                max_steps=steps_limit,
                trace_steps=trace_steps,
            )
        raise ValueError(f"Unsupported provider: {self.provider}")

    def _loop_gemini(
        self,
        *,
        case_id: str,
        model: str,
        system_instruction: str,
        user_prompt: str,
        tools: list[dict[str, Any]],
        tool_executor: Callable[[str, dict[str, Any]], dict[str, Any]],
        max_steps: int,
        trace_steps: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        from google.genai import types

        contents: list[types.Content] = [
            types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)])
        ]

        for step_idx in range(1, max_steps + 1):
            t0 = time.perf_counter()
            force_final = step_idx >= max_steps - 1
            used_model, resp = self._call_gemini(
                model=model,
                contents=contents,
                system_instruction=system_instruction,
                tools=None if force_final else tools,
                json_mode=force_final,
                temperature=self.cfg.temperature,
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)
            usage = getattr(resp, "usage_metadata", None)
            in_tok = getattr(usage, "prompt_token_count", 0) or 0
            out_tok = (getattr(usage, "candidates_token_count", 0) or 0) + (
                getattr(usage, "thoughts_token_count", 0) or 0
            )
            cached_tok = getattr(usage, "cached_content_token_count", 0) or 0
            self.tracker.add(
                purpose="agent",
                provider="gemini",
                model=used_model,
                case_id=case_id,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cached_tokens=cached_tok,
                latency_ms=latency_ms,
            )

            cand = resp.candidates[0]
            contents.append(cand.content)
            fn_calls = [
                p.function_call
                for p in (cand.content.parts or [])
                if getattr(p, "function_call", None) is not None
            ]
            if not fn_calls:
                raw_text = resp.text or ""
                try:
                    parsed = json.loads(_strip_json_fences(raw_text))
                    trace_steps.append(
                        {"step": step_idx, "type": "final_output", "tokens": {"in": in_tok, "out": out_tok}}
                    )
                    return parsed, trace_steps
                except json.JSONDecodeError as exc:
                    trace_steps.append(
                        {"step": step_idx, "type": "json_retry", "error": str(exc)}
                    )
                    contents.append(
                        types.Content(
                            role="user",
                            parts=[
                                types.Part.from_text(
                                    text=f"Your response was not valid JSON ({exc}). Return ONLY the final JSON object."
                                )
                            ],
                        )
                    )
                    continue

            resp_parts = []
            step_calls = []
            for fc in fn_calls:
                args = dict(fc.args or {})
                result = tool_executor(fc.name, args)
                step_calls.append({"tool": fc.name, "args": args, "ok": "error" not in result})
                resp_parts.append(
                    types.Part.from_function_response(name=fc.name, response=result)
                )
            trace_steps.append(
                {
                    "step": step_idx,
                    "type": "tool_calls",
                    "calls": step_calls,
                    "tokens": {"in": in_tok, "out": out_tok},
                }
            )
            contents.append(types.Content(role="user", parts=resp_parts))

        # Final JSON-only recovery if tool calls consumed all max_steps
        return self.generate_json(
            prompt=(
                "Tool step budget exhausted. Based strictly on the conversation and tool results above, "
                "return ONLY the final CampaignPlan JSON object."
            ),
            system_instruction=system_instruction,
            case_id=case_id,
            purpose="agent",
            model=model,
        ), trace_steps

    def _loop_openai(
        self,
        *,
        case_id: str,
        model: str,
        system_instruction: str,
        user_prompt: str,
        tools: list[dict[str, Any]],
        tool_executor: Callable[[str, dict[str, Any]], dict[str, Any]],
        max_steps: int,
        trace_steps: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_prompt},
        ]

        for step_idx in range(1, max_steps + 1):
            t0 = time.perf_counter()
            force_final = step_idx == max_steps
            resp = self._call_openai(
                model=model,
                messages=messages,
                tools=None if force_final else tools,
                json_mode=force_final,
                temperature=self.cfg.temperature,
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)
            in_tok = getattr(resp.usage, "prompt_tokens", 0) or 0
            out_tok = getattr(resp.usage, "completion_tokens", 0) or 0
            self.tracker.add(
                purpose="agent",
                provider="openai",
                model=model,
                case_id=case_id,
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_ms=latency_ms,
            )
            msg = resp.choices[0].message
            tcalls = getattr(msg, "tool_calls", None) or []
            if not tcalls:
                raw_text = msg.content or ""
                try:
                    parsed = json.loads(_strip_json_fences(raw_text))
                    trace_steps.append(
                        {"step": step_idx, "type": "final_output", "tokens": {"in": in_tok, "out": out_tok}}
                    )
                    return parsed, trace_steps
                except json.JSONDecodeError as exc:
                    trace_steps.append({"step": step_idx, "type": "json_retry", "error": str(exc)})
                    messages.append({"role": "assistant", "content": raw_text})
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Invalid JSON ({exc}). Return ONLY the final JSON object.",
                        }
                    )
                    continue

            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tcalls
                    ],
                }
            )
            step_calls = []
            for tc in tcalls:
                args = json.loads(tc.function.arguments or "{}")
                result = tool_executor(tc.function.name, args)
                step_calls.append({"tool": tc.function.name, "args": args, "ok": "error" not in result})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
            trace_steps.append(
                {
                    "step": step_idx,
                    "type": "tool_calls",
                    "calls": step_calls,
                    "tokens": {"in": in_tok, "out": out_tok},
                }
            )

        raise RuntimeError(f"Agent exceeded max_steps ({max_steps}) without valid JSON for {case_id}")

    def _loop_anthropic(
        self,
        *,
        case_id: str,
        model: str,
        system_instruction: str,
        user_prompt: str,
        tools: list[dict[str, Any]],
        tool_executor: Callable[[str, dict[str, Any]], dict[str, Any]],
        max_steps: int,
        trace_steps: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]

        for step_idx in range(1, max_steps + 1):
            t0 = time.perf_counter()
            force_final = step_idx == max_steps
            resp = self._call_anthropic(
                model=model,
                system=system_instruction,
                messages=messages,
                tools=None if force_final else tools,
                temperature=self.cfg.temperature,
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)
            in_tok = getattr(resp.usage, "input_tokens", 0) or 0
            out_tok = getattr(resp.usage, "output_tokens", 0) or 0
            self.tracker.add(
                purpose="agent",
                provider="anthropic",
                model=model,
                case_id=case_id,
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_ms=latency_ms,
            )
            tool_uses = [b for b in resp.content if getattr(b, "type", "") == "tool_use"]
            if not tool_uses:
                raw_text = "".join(
                    b.text for b in resp.content if getattr(b, "type", "") == "text"
                )
                try:
                    parsed = json.loads(_strip_json_fences(raw_text))
                    trace_steps.append(
                        {"step": step_idx, "type": "final_output", "tokens": {"in": in_tok, "out": out_tok}}
                    )
                    return parsed, trace_steps
                except json.JSONDecodeError as exc:
                    trace_steps.append({"step": step_idx, "type": "json_retry", "error": str(exc)})
                    messages.append({"role": "assistant", "content": raw_text})
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Invalid JSON ({exc}). Return ONLY the final JSON object.",
                        }
                    )
                    continue

            messages.append({"role": "assistant", "content": resp.content})
            tool_results = []
            step_calls = []
            for tu in tool_uses:
                args = dict(tu.input or {})
                result = tool_executor(tu.name, args)
                step_calls.append({"tool": tu.name, "args": args, "ok": "error" not in result})
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tu.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
            trace_steps.append(
                {
                    "step": step_idx,
                    "type": "tool_calls",
                    "calls": step_calls,
                    "tokens": {"in": in_tok, "out": out_tok},
                }
            )
            messages.append({"role": "user", "content": tool_results})

        raise RuntimeError(f"Agent exceeded max_steps ({max_steps}) without valid JSON for {case_id}")
