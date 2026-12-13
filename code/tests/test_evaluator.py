"""Tests confirming HybridEvaluator catches constraint, cutoff, and trace violations."""

from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import DATASET_DIR
from evaluation.evaluator import HybridEvaluator
from schemas import CampaignPlan
from tools.data_store import MarketingDataStore


def test_evaluator_catches_bad_budget_and_missing_trace():
    store = MarketingDataStore(DATASET_DIR)
    evaluator = HybridEvaluator(store=store, llm=None)
    req = store.requests_by_id["case_01"]

    bad_plan = CampaignPlan(
        case_id="case_01",
        allocations_json=[
            {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55}
        ],
        unallocated_budget_usd=100,  # 55 + 100 != 180, plus ad_13 fails 10% limit in scope_110 (12%)
        decision_metrics_json=[],
        creative_recommendations_json=[],
        comparisons_json=[],
        evidence_refs_json=[{"source_id": "nonexistent_999", "detail": "fake"}],
        rationale="Invalid test plan.",
    )
    fake_trace = {
        "case_id": "case_01",
        "retrieved_source_ids": ["case_01"],
        "steps": [],  # Did not call get_case_brief_and_scopes or get_ab_tests
    }
    res = evaluator.evaluate_case(request=req, plan=bad_plan, trace=fake_trace, use_llm_judge=False)
    assert res.verdict == "FAIL"
    assert res.evidence_status == "FAIL"
    assert res.decision_status == "FAIL"
    assert any("Budget reconciliation failed" in e for e in res.deterministic_errors)
    assert any("FAILS secondary limit" in e for e in res.deterministic_errors)
    assert any("Unknown evidence source_id" in e for e in res.deterministic_errors)


def test_evaluator_catches_comparison_budget_inconsistencies():
    store = MarketingDataStore(DATASET_DIR)
    evaluator = HybridEvaluator(store=store, llm=None)
    req = store.requests_by_id["case_01"]

    bad_comp_plan = CampaignPlan(
        case_id="case_01",
        allocations_json=[
            {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55},
            {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"}, "allocation_usd": 110},
        ],
        unallocated_budget_usd=15,
        decision_metrics_json=[],
        creative_recommendations_json=[],
        comparisons_json=[
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["a", "b"],
                "varied": ["hook"],
                "held_fixed": ["copy"],
                "decision_rule": "switch if lower cpo",
                "estimated_cost_usd": 50,
                "available_for_test_usd": 180,  # Wrong: unallocated is 15
                "fits_budget": True,  # Wrong: 15 < 50
            },
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["a", "b"],
                "varied": ["hook"],
                "held_fixed": ["copy"],
                "decision_rule": "switch if lower cpo",
                "estimated_cost_usd": 0,  # Wrong: 0 placeholder
            },
        ],
        evidence_refs_json=[{"source_id": "case_01", "detail": "request"}],
        rationale="Comp check.",
    )
    trace = {
        "case_id": "case_01",
        "retrieved_source_ids": ["case_01"],
        "steps": [
            {
                "type": "tool_calls",
                "calls": [
                    {"tool": "get_case_brief_and_scopes", "ok": True},
                    {"tool": "get_ab_tests", "ok": True},
                    {"tool": "verify_budget_and_constraints", "ok": True},
                ],
            }
        ],
    }
    res = evaluator.evaluate_case(request=req, plan=bad_comp_plan, trace=trace, use_llm_judge=False)
    assert res.verdict == "FAIL"
    assert res.reasoning_status == "FAIL"
    assert any("available_for_test_usd" in e for e in res.deterministic_errors)
    assert any("estimated_cost_usd must be omitted" in e for e in res.deterministic_errors)
