"""Tests verifying metric calculations, schema, and all 37 sample_output ground truth plans."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import DATASET_DIR
from evaluation.evaluator import HybridEvaluator
from schemas import CampaignPlan
from tools.data_store import MarketingDataStore
from tools.metrics_engine import (
    compute_primary_metric,
    max_tolerable_failures,
    project_block_booking,
    simulate_additional_failure,
)


def test_metric_calculators():
    sim = simulate_additional_failure(numerator=1, denominator=21, add_failures=1, operator="<=", limit_pct=9.0)
    assert sim["new_rate_pct"] == 9.52
    assert sim["meets_limit"] is False

    tol = max_tolerable_failures(denominator=24, limit_pct=6.0)
    assert tol["max_failures"] == 1

    proj = project_block_booking(
        quoted_budget_usd=135,
        historical_spend_usd=36,
        historical_outcomes=18,
        contribution_per_outcome_usd=4.0,
        incentive_per_outcome_usd=0.55,
    )
    assert proj["floored_projected_outcomes"] == 67
    assert proj["projected_net_value_usd"] == round(67 * (4.0 - 0.55) - 135, 2)

    # Negative net value block check (e.g. reservation costs more than net contribution)
    neg_proj = project_block_booking(
        quoted_budget_usd=135,
        historical_spend_usd=988.47,
        historical_outcomes=108,
        contribution_per_outcome_usd=7.10,
        incentive_per_outcome_usd=0.60,
    )
    assert neg_proj["floored_projected_outcomes"] == 14
    assert neg_proj["projected_net_value_usd"] == -44.0

    nv = compute_primary_metric("net_value", spend_usd=73.0, qualifying_outcomes=16, outcome_value_usd=26.0, incentive_cost_usd=0.0)
    assert nv["value"] == 343.0


def test_all_37_sample_outputs_pass_schema_and_evaluator():
    store = MarketingDataStore(DATASET_DIR)
    evaluator = HybridEvaluator(store=store, llm=None)

    sample_out_path = DATASET_DIR / "sample_output.csv"
    with sample_out_path.open("r", encoding="utf-8", newline="") as f:
        rows = {r["case_id"]: r for r in csv.DictReader(f)}

    assert len(rows) == 37
    for req in store.sample_requests:
        cid = req["case_id"]
        raw = rows[cid]
        plan = CampaignPlan(
            case_id=cid,
            allocations_json=json.loads(raw["allocations_json"]),
            unallocated_budget_usd=float(raw["unallocated_budget_usd"]),
            decision_metrics_json=json.loads(raw["decision_metrics_json"]),
            creative_recommendations_json=json.loads(raw["creative_recommendations_json"]),
            comparisons_json=json.loads(raw["comparisons_json"]),
            evidence_refs_json=json.loads(raw["evidence_refs_json"]),
            rationale=raw["rationale"],
        )
        # Ensure CSV serialization round-trips cleanly
        csv_row = plan.to_csv_row()
        assert csv_row["case_id"] == cid

        res = evaluator.evaluate_case(request=req, plan=plan, trace=None, use_llm_judge=False)
        assert res.decision_status == "PASS", f"{cid} failed decision: {res.deterministic_errors}"
        assert res.reasoning_status == "PASS", f"{cid} failed reasoning: {res.deterministic_errors}"
        assert res.evidence_status == "PASS", f"{cid} failed evidence: {res.deterministic_errors}"
