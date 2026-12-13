"""Markdown report generators for evaluation/evaluation.md and evaluation/usage_report.md."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluation.evaluator import CaseEvalResult


def write_evaluation_md(
    path: Path,
    results: list[CaseEvalResult],
    sample_comparison: dict[str, Any] | None = None,
) -> None:
    """Write evaluation/evaluation.md with overall stats and one verdict per case_id."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    counts = Counter(r.verdict for r in results)
    ev_counts = Counter(r.evidence_status for r in results)
    rs_counts = Counter(r.reasoning_status for r in results)
    dec_counts = Counter(r.decision_status for r in results)
    total = len(results)

    lines = [
        "# Campaign Agent Evaluation Report",
        "",
        f"Generated: `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "## Summary",
        "",
        f"- **Total cases evaluated:** {total}",
        f"- **Overall Verdicts:** PASS={counts.get('PASS', 0)}, WARN={counts.get('WARN', 0)}, FAIL={counts.get('FAIL', 0)}",
        f"- **Evidence Pillar:** PASS={ev_counts.get('PASS', 0)}, WARN={ev_counts.get('WARN', 0)}, FAIL={ev_counts.get('FAIL', 0)}",
        f"- **Reasoning Pillar:** PASS={rs_counts.get('PASS', 0)}, WARN={rs_counts.get('WARN', 0)}, FAIL={rs_counts.get('FAIL', 0)}",
        f"- **Decision Pillar:** PASS={dec_counts.get('PASS', 0)}, WARN={dec_counts.get('WARN', 0)}, FAIL={dec_counts.get('FAIL', 0)}",
        "",
    ]

    if sample_comparison:
        lines.extend(
            [
                "## Sample Benchmark Alignment",
                "",
                f"- **Sample cases checked:** {sample_comparison['total']}",
                f"- **Exact allocation match:** {sample_comparison['exact_alloc_match']}/{sample_comparison['total']}",
                f"- **Exact unallocated budget match:** {sample_comparison['exact_unalloc_match']}/{sample_comparison['total']}",
                "",
            ]
        )

    lines.extend(
        [
            "## Per-Case Verdicts",
            "",
            "| case_id | Verdict | Evidence | Reasoning | Decision | Trace Steps | Reason |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    for r in results:
        safe_reason = r.reason.replace("|", "\\|").replace("\n", " ")
        safe_steps = r.trace_steps_summary.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {r.case_id} | {r.verdict} | {r.evidence_status} | {r.reasoning_status} | "
            f"{r.decision_status} | `{safe_steps}` | {safe_reason} |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def write_usage_report_md(path: Path, summary: dict[str, Any]) -> None:
    """Write evaluation/usage_report.md detailing providers, models, calls, tokens, and costs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Token Usage and Cost Analysis",
        "",
        f"Generated: `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "## Overall Totals",
        "",
        f"- **Requests in run:** {summary['num_requests']}",
        f"- **Total model calls:** {summary['total_calls']}",
        f"- **Total input tokens:** {summary['total_input_tokens']:,}",
        f"- **Total output tokens:** {summary['total_output_tokens']:,}",
        f"- **Total cached tokens:** {summary['total_cached_tokens']:,}",
        f"- **Total tokens:** {summary['total_tokens']:,}",
        f"- **Average tokens per request:** {summary['avg_tokens_per_request']:,.2f}",
        f"- **Estimated total cost (USD):** ${summary['estimated_total_cost_usd']:.6f}",
        f"- **Estimated cost per request (USD):** ${summary['estimated_cost_per_request_usd']:.6f}",
        "",
        "## Breakdown by Provider & Model",
        "",
        "| Provider | Model | Model Calls | Input Tokens | Output Tokens | Cached Tokens | Total Tokens | Est. Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for m in summary["by_model"]:
        lines.append(
            f"| {m['provider']} | `{m['model']}` | {m['calls']} | {m['input_tokens']:,} | "
            f"{m['output_tokens']:,} | {m['cached_tokens']:,} | {m['total_tokens']:,} | "
            f"${m['estimated_cost_usd']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Breakdown by Role",
            "",
            "| Role | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for p in summary["by_purpose"]:
        lines.append(
            f"| {p['purpose']} | {p['calls']} | {p['input_tokens']:,} | "
            f"{p['output_tokens']:,} | {p['total_tokens']:,} | ${p['estimated_cost_usd']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Pricing Notes",
            "",
            "Costs are computed from `code/config.py` `MODEL_PRICING_USD_PER_1M` using exact API token usage metadata returned by the provider SDK for every agent, VLM creative inspection, and evaluator call.",
        ]
    )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
