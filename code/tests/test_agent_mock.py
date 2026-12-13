"""End-to-end mock agent + CSV + evaluation integration test without requiring live API keys."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Callable

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.campaign_agent import CampaignAgent
from config import DATASET_DIR, RuntimeConfig
from csv_writer import OUTPUT_COLUMNS, write_output_csv
from evaluation.evaluator import HybridEvaluator
from evaluation.report_generator import write_evaluation_md, write_usage_report_md
from llm_client import UsageTracker
from tools.data_store import MarketingDataStore


class FakeMediaInspector:
    def inspect_ad(self, *, ad: dict[str, Any], focus_question: str = "", case_id: str = "global"):
        return {
            "ad_id": ad["ad_id"],
            "ad_copy": ad.get("ad_copy"),
            "cta": ad.get("cta"),
            "visual_and_creative_analysis": "Mocked VLM description of phone order-ahead shot at 00:03-00:04.",
        }


class FakeLLMClient:
    provider = "mock"

    def __init__(self, tracker: UsageTracker):
        self.tracker = tracker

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
        tool_executor("get_case_brief_and_scopes", {})
        tool_executor("get_ab_tests", {})
        tool_executor("get_video_segments", {})
        tool_executor("inspect_ad_creative", {"ad_id": "ad_13", "focus_question": "Check opener"})
        allocs = [
            {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55},
            {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"}, "allocation_usd": 110},
        ]
        ver = tool_executor(
            "verify_budget_and_constraints",
            {"allocations": allocs, "unallocated_budget_usd": 15},
        )
        assert ver["valid"] is True
        self.tracker.add(
            purpose="agent",
            provider="mock",
            model="mock-vlm-1",
            case_id=case_id,
            input_tokens=1000,
            output_tokens=250,
        )
        plan = {
            "case_id": case_id,
            "allocations_json": allocs,
            "unallocated_budget_usd": 15,
            "decision_metrics_json": [
                {
                    "ad_variant_id": "ad_12",
                    "scope": {"scope_id": "scope_110"},
                    "spend_usd": 72,
                    "qualifying_outcomes": 8,
                    "primary": {"name": "cost_per_outcome", "value": 9.0, "unit": "USD", "status": "confirmed"},
                    "secondary": {
                        "name": "seven_day_uninstall_rate",
                        "value": 4.0,
                        "numerator": 1,
                        "denominator": 25,
                        "unit": "percent",
                        "status": "confirmed",
                        "operator": "<=",
                        "limit": 10.0,
                        "meets_limit": True,
                    },
                },
                {
                    "ad_variant_id": "ad_13",
                    "scope": {"scope_id": "scope_110"},
                    "spend_usd": 72,
                    "qualifying_outcomes": 12,
                    "primary": {"name": "cost_per_outcome", "value": 6.0, "unit": "USD", "status": "confirmed"},
                    "secondary": {
                        "name": "seven_day_uninstall_rate",
                        "value": 12.0,
                        "numerator": 3,
                        "denominator": 25,
                        "unit": "percent",
                        "status": "confirmed",
                        "operator": "<=",
                        "limit": 10.0,
                        "meets_limit": False,
                    },
                },
                {
                    "ad_variant_id": "ad_13",
                    "scope": {"scope_id": "scope_29"},
                    "spend_usd": 90,
                    "qualifying_outcomes": 15,
                    "primary": {"name": "cost_per_outcome", "value": 6.0, "unit": "USD", "status": "confirmed"},
                    "secondary": {
                        "name": "seven_day_uninstall_rate",
                        "value": 3.33,
                        "numerator": 1,
                        "denominator": 30,
                        "unit": "percent",
                        "status": "confirmed",
                        "operator": "<=",
                        "limit": 10.0,
                        "meets_limit": True,
                    },
                },
                {
                    "ad_variant_id": "ad_12",
                    "scope": {"scope_id": "scope_29"},
                    "spend_usd": 90,
                    "qualifying_outcomes": 9,
                    "primary": {"name": "cost_per_outcome", "value": 10.0, "unit": "USD", "status": "confirmed"},
                    "secondary": {
                        "name": "seven_day_uninstall_rate",
                        "value": None,
                        "unit": "percent",
                        "status": "pending",
                        "operator": "<=",
                        "limit": 10.0,
                        "meets_limit": None,
                    },
                },
            ],
            "creative_recommendations_json": [
                {
                    "ad_variant_id": "ad_13",
                    "element": "video opening",
                    "reference": "00:03–00:04",
                    "proposed_change": "Open with order ahead phone shot.",
                    "source_id": "video-segment_02",
                }
            ],
            "comparisons_json": [
                {
                    "status": "analyzed",
                    "comparison_id": "ab-test_01",
                    "arms": ["arm_01", "arm_02"],
                    "varied": ["video attached vs text only"],
                    "held_fixed": ["copy", "CTA", "offer", "audience", "placement", "spend"],
                    "finding": "Video had $6 CPO but failed 10% uninstalls at 12%; text passed at 4% and $9 CPO.",
                }
            ],
            "evidence_refs_json": [
                {"source_id": "case_01", "detail": "$180 budget and 10% uninstall ceiling."},
                {"source_id": "ab-test_01", "detail": "Boston video vs text comparison."},
            ],
            "rationale": "Fund Boston text up to $55 cap and Seattle video up to $110 cap; leave $15 unallocated.",
        }
        trace_steps = [
            {
                "step": 1,
                "type": "tool_calls",
                "calls": [
                    {"tool": "get_case_brief_and_scopes", "ok": True},
                    {"tool": "get_ab_tests", "ok": True},
                    {"tool": "get_video_segments", "ok": True},
                    {"tool": "inspect_ad_creative", "ok": True},
                    {"tool": "verify_budget_and_constraints", "ok": True},
                ],
            }
        ]
        return plan, trace_steps


def test_end_to_end_pipeline_with_mock_llm(tmp_path: Path):
    cfg = RuntimeConfig(
        provider="mock",
        llm_model="mock-vlm-1",
        llm_model_pool=("mock-vlm-1",),
        vlm_model="mock-vlm-1",
        eval_model="mock-vlm-1",
        concurrency=1,
        max_agent_steps=6,
        temperature=0.0,
        rpm_limit=0,
        eval_batch_size=5,
        thinking_budget=0,
        dataset_dir=DATASET_DIR,
        output_csv_path=tmp_path / "output.csv",
        traces_dir=tmp_path / "traces",
        eval_dir=tmp_path / "evaluation",
        cache_dir=tmp_path / ".cache",
    )
    store = MarketingDataStore(DATASET_DIR)
    tracker = UsageTracker()
    llm = FakeLLMClient(tracker)
    agent = CampaignAgent(cfg, store, llm, FakeMediaInspector())  # type: ignore[arg-type]

    req = store.requests_by_id["case_01"]
    plan, trace = agent.run_case(req)

    written = write_output_csv(cfg.output_csv_path, [plan])
    assert written == 1

    with cfg.output_csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == OUTPUT_COLUMNS
        rows = list(reader)
        assert len(rows) == 1
        assert rows[0]["case_id"] == "case_01"
        assert json.loads(rows[0]["allocations_json"])[0]["allocation_usd"] == 55

    evaluator = HybridEvaluator(store=store, llm=None)
    eval_res = evaluator.evaluate_case(request=req, plan=plan, trace=trace, use_llm_judge=False)
    assert eval_res.verdict == "PASS"

    eval_md = cfg.eval_dir / "evaluation.md"
    usage_md = cfg.eval_dir / "usage_report.md"
    write_evaluation_md(eval_md, [eval_res])
    write_usage_report_md(usage_md, tracker.summary(1))
    assert "case_01 | PASS" in eval_md.read_text(encoding="utf-8")
    assert "mock-vlm-1" in usage_md.read_text(encoding="utf-8")
