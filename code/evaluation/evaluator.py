"""Whole-agent hybrid evaluator checking Evidence, Reasoning, and Decision."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from llm_client import LLMClient
from schemas import CampaignPlan
from tools.data_store import MarketingDataStore
from tools.metrics_engine import (
    audit_comparisons,
    audit_evidence_refs,
    compute_primary_metric,
    evaluate_secondary_limit,
    verify_plan_constraints,
)


EVAL_JUDGE_SYSTEM_PROMPT = """You are an independent marketing audit evaluator grading a campaign agent's decision and trace.
Review the client's request, the cutoff-filtered database facts, the agent's retrieved tool trace, and the agent's final output.
Evaluate two dimensions:
1. "evidence_audit": Did the agent retrieve the relevant brief, scopes, A/B tests, video segments, and creative media needed for this request without relying on post-as_of or ineligible evidence?
2. "reasoning_audit": Do the reported creative claims, A/B comparison findings (including isolation vs confounding and pooling validity), proposed test designs (arms, varied, held_fixed, decision_rule, cost/timing feasibility), and rationale follow strictly from the retrieved evidence and answer every part of the client's question?

Return ONLY a JSON object with:
{
  "evidence_ok": true/false,
  "reasoning_ok": true/false,
  "decision_ok_semantic": true/false,
  "issues": ["concise issue string if any, else empty list"],
  "verdict_note": "1-2 sentence audit summary explaining why the case passed or failed."
}"""


EVAL_BATCH_JUDGE_SYSTEM_PROMPT = """You are an independent marketing audit evaluator grading a batch of campaign agent decisions and traces.
For EACH case in the input list, review the client's request, scopes, available A/B and video evidence, the agent's retrieved tool trace, and the agent's final output.
Return ONLY a JSON object with key "results", containing one entry per case_id in the batch:
{
  "results": [
    {
      "case_id": "<case_id>",
      "evidence_ok": true,
      "reasoning_ok": true,
      "decision_ok_semantic": true,
      "issues": [],
      "verdict_note": "1 sentence audit summary for this case."
    }
  ]
}"""


@dataclass
class CaseEvalResult:
    case_id: str
    verdict: str  # PASS | WARN | FAIL
    evidence_status: str
    reasoning_status: str
    decision_status: str
    trace_steps_summary: str
    reason: str
    deterministic_errors: list[str]
    deterministic_warnings: list[str]
    judge_issues: list[str]


class HybridEvaluator:
    """Evaluates agent traces and outputs with deterministic checks + optional LLM judge."""

    def __init__(self, store: MarketingDataStore, llm: LLMClient | None = None) -> None:
        self.store = store
        self.llm = llm

    def _deterministic_audit(
        self,
        request: dict[str, Any],
        plan: CampaignPlan,
        trace: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        case_id = request["case_id"]
        as_of = request["as_of"]
        ev_errors: list[str] = []
        ev_warnings: list[str] = []
        rs_errors: list[str] = []
        rs_warnings: list[str] = []
        dec_errors: list[str] = []

        tools_used: list[str] = []
        retrieved_ids: set[str] = set()
        if trace:
            for st in trace.get("steps", []):
                if st.get("type") == "tool_calls":
                    for c in st.get("calls", []):
                        tools_used.append(c["tool"])
            retrieved_ids = set(trace.get("retrieved_source_ids", []))
            if "get_case_brief_and_scopes" not in tools_used:
                ev_errors.append("Agent did not call get_case_brief_and_scopes.")
            if "verify_budget_and_constraints" not in tools_used:
                ev_warnings.append("Agent skipped explicit verify_budget_and_constraints tool call.")

        ab_tests = self.store.get_ab_tests_for_case(case_id, as_of)
        if trace and ab_tests and "get_ab_tests" not in tools_used:
            ev_errors.append("Case has completed A/B tests by as_of but agent did not call get_ab_tests.")

        scopes = self.store.get_case_scopes(case_id)
        has_vsm = any(
            self.store.get_video_segments(d["delivery_id"], as_of)
            for s in scopes
            for d in self.store.get_deliveries_for_scope(s["scope_id"], as_of)
        )
        if trace and has_vsm and "get_video_segments" not in tools_used:
            ev_warnings.append("Case has video segment metrics but agent did not call get_video_segments.")

        ref_ev_errors, ref_ev_warnings = audit_evidence_refs(
            self.store,
            as_of,
            plan.evidence_refs_json,
            retrieved_ids=retrieved_ids if trace else None,
        )
        ev_errors.extend(ref_ev_errors)
        ev_warnings.extend(ref_ev_warnings)

        scopes_by_id = {s["scope_id"]: s for s in scopes}
        active_limits: dict[tuple[str, str], dict[str, Any] | None] = {}
        deliveries_by_scope_ad: dict[tuple[str, str], list[dict[str, Any]]] = {}
        secondary_by_delivery: dict[str, dict[str, dict[str, Any]]] = {}

        for s in scopes:
            for d in self.store.get_deliveries_for_scope(s["scope_id"], as_of):
                key = (s["scope_id"], d["ad_id"])
                deliveries_by_scope_ad.setdefault(key, []).append(d)
                secondary_by_delivery[d["delivery_id"]] = self.store.get_latest_secondary_reports(
                    d["delivery_id"], as_of
                )
                if key not in active_limits:
                    active_limits[key] = self.store.get_ad_limits_for_scope_ad(
                        s["scope_id"], d["ad_id"], as_of
                    )["active_limit"]

        ver = verify_plan_constraints(
            request=request,
            scopes_by_id=scopes_by_id,
            active_limits_by_scope_ad=active_limits,
            deliveries_by_scope_ad=deliveries_by_scope_ad,
            secondary_by_delivery=secondary_by_delivery,
            allocations=[a.model_dump() for a in plan.allocations_json],
            unallocated_budget_usd=float(plan.unallocated_budget_usd),
        )
        dec_errors.extend(ver["errors"])

        eligible_pairs = {
            (d["ad_id"], s["scope_id"])
            for s in scopes
            if s["eligible"] == 1
            for d in self.store.get_deliveries_for_scope(s["scope_id"], as_of)
        }
        dm_pairs = {(m.ad_variant_id, m.scope.scope_id) for m in plan.decision_metrics_json}
        missing_dm = eligible_pairs - dm_pairs
        if missing_dm:
            rs_warnings.append(f"decision_metrics_json omits eligible delivery pair(s): {sorted(missing_dm)}")

        sec_metric = request["secondary_metric"]
        sec_op = request["secondary_operator"]
        sec_limit = float(request["secondary_limit_pct"])
        for dm in plan.decision_metrics_json:
            key = (dm.scope.scope_id, dm.ad_variant_id)
            dels = deliveries_by_scope_ad.get(key, [])
            if len(dels) == 1:
                did = dels[0]["delivery_id"]
                sec_rep = secondary_by_delivery.get(did, {}).get(sec_metric)
                if sec_rep:
                    exp_val, exp_meets = evaluate_secondary_limit(
                        sec_rep["numerator"], sec_rep["denominator"], sec_op, sec_limit
                    )
                    if exp_val is not None and dm.secondary.value is not None:
                        if abs(float(dm.secondary.value) - exp_val) > 0.05:
                            rs_errors.append(
                                f"Secondary rate mismatch for ({dm.ad_variant_id}, {dm.scope.scope_id}): "
                                f"got {dm.secondary.value}, expected {exp_val}."
                            )
                    if exp_meets != dm.secondary.meets_limit:
                        rs_errors.append(
                            f"Secondary meets_limit mismatch for ({dm.ad_variant_id}, {dm.scope.scope_id}): "
                            f"got {dm.secondary.meets_limit}, expected {exp_meets}."
                        )

        rs_errors.extend(
            audit_comparisons(
                self.store,
                as_of,
                plan.comparisons_json,
                float(plan.unallocated_budget_usd),
            )
        )

        return {
            "case_id": case_id,
            "tools_used": tools_used,
            "scopes": scopes,
            "ab_tests_count": len(ab_tests),
            "has_vsm": has_vsm,
            "ev_errors": ev_errors,
            "ev_warnings": ev_warnings,
            "rs_errors": rs_errors,
            "rs_warnings": rs_warnings,
            "dec_errors": dec_errors,
        }

    def _finalize_result(
        self,
        audit: dict[str, Any],
        jres: dict[str, Any] | None = None,
        judge_error: str | None = None,
    ) -> CaseEvalResult:
        ev_errors = list(audit["ev_errors"])
        ev_warnings = list(audit["ev_warnings"])
        rs_errors = list(audit["rs_errors"])
        rs_warnings = list(audit["rs_warnings"])
        dec_errors = list(audit["dec_errors"])
        judge_issues: list[str] = []
        judge_note = ""

        if judge_error:
            rs_warnings.append(judge_error)
        elif jres:
            judge_issues = list(jres.get("issues") or [])
            judge_note = str(jres.get("verdict_note") or "").strip()
            if jres.get("evidence_ok") is False:
                ev_errors.extend([i for i in judge_issues if i] or ["LLM judge flagged evidence gap."])
            if jres.get("reasoning_ok") is False:
                rs_errors.extend([i for i in judge_issues if i] or ["LLM judge flagged reasoning gap."])
            if jres.get("decision_ok_semantic") is False:
                dec_errors.extend([i for i in judge_issues if i] or ["LLM judge flagged decision issue."])

        ev_status = "FAIL" if ev_errors else ("WARN" if ev_warnings else "PASS")
        rs_status = "FAIL" if rs_errors else ("WARN" if rs_warnings else "PASS")
        dec_status = "FAIL" if dec_errors else "PASS"

        all_errors = ev_errors + rs_errors + dec_errors
        all_warns = ev_warnings + rs_warnings
        verdict = "FAIL" if all_errors else ("WARN" if (all_warns or judge_issues) else "PASS")

        steps_summary = " -> ".join(audit["tools_used"]) if audit["tools_used"] else "direct/untraced"
        if all_errors:
            reason = "; ".join(all_errors[:3])
        elif judge_note:
            reason = judge_note
        elif all_warns:
            reason = "; ".join(all_warns[:3])
        else:
            reason = "Retrieved cutoff-compliant evidence, verified calculations, and produced a constraint-valid plan."

        return CaseEvalResult(
            case_id=audit["case_id"],
            verdict=verdict,
            evidence_status=ev_status,
            reasoning_status=rs_status,
            decision_status=dec_status,
            trace_steps_summary=steps_summary,
            reason=reason,
            deterministic_errors=all_errors,
            deterministic_warnings=all_warns,
            judge_issues=judge_issues,
        )

    def evaluate_case(
        self,
        request: dict[str, Any],
        plan: CampaignPlan,
        trace: dict[str, Any] | None = None,
        use_llm_judge: bool = True,
    ) -> CaseEvalResult:
        audit = self._deterministic_audit(request, plan, trace)
        jres = None
        judge_error = None
        if use_llm_judge and self.llm is not None:
            judge_payload = {
                "request": request,
                "eligible_scopes": [
                    {
                        "scope_id": s["scope_id"],
                        "region": s["region"],
                        "eligible": s["eligible"],
                        "max_spend_usd": s["max_spend_usd"],
                    }
                    for s in audit["scopes"]
                ],
                "ab_tests_available": audit["ab_tests_count"],
                "video_segments_available": audit["has_vsm"],
                "trace_tools_called": audit["tools_used"],
                "agent_output": plan.model_dump(),
                "deterministic_checks": {
                    "evidence_errors": audit["ev_errors"],
                    "reasoning_errors": audit["rs_errors"],
                    "decision_errors": audit["dec_errors"],
                },
            }
            try:
                jres = self.llm.generate_json(
                    prompt=json.dumps(judge_payload, ensure_ascii=False),
                    system_instruction=EVAL_JUDGE_SYSTEM_PROMPT,
                    case_id=request["case_id"],
                    purpose="evaluator",
                )
            except Exception as exc:
                judge_error = f"LLM judge skipped due to error: {exc}"
        return self._finalize_result(audit, jres=jres, judge_error=judge_error)

    def evaluate_batch(
        self,
        items: list[tuple[dict[str, Any], CampaignPlan, dict[str, Any] | None]],
        use_llm_judge: bool = True,
    ) -> list[CaseEvalResult]:
        """Evaluate a batch of cases in one LLM-judge call while running per-case deterministic checks."""
        if not items:
            return []
        if not use_llm_judge or self.llm is None or len(items) == 1:
            return [
                self.evaluate_case(req, plan, trace, use_llm_judge=use_llm_judge)
                for req, plan, trace in items
            ]

        audits = [self._deterministic_audit(req, plan, trace) for req, plan, trace in items]
        batch_payload = []
        for (req, plan, _), audit in zip(items, audits):
            batch_payload.append(
                {
                    "case_id": req["case_id"],
                    "question": req["question"],
                    "as_of": req["as_of"],
                    "budget_usd": req["budget_usd"],
                    "objective": req["objective"],
                    "secondary_metric": req["secondary_metric"],
                    "secondary_operator": req["secondary_operator"],
                    "secondary_limit_pct": req["secondary_limit_pct"],
                    "eligible_scopes": [
                        {
                            "scope_id": s["scope_id"],
                            "region": s["region"],
                            "eligible": s["eligible"],
                            "max_spend_usd": s["max_spend_usd"],
                        }
                        for s in audit["scopes"]
                    ],
                    "ab_tests_available": audit["ab_tests_count"],
                    "video_segments_available": audit["has_vsm"],
                    "trace_tools_called": audit["tools_used"],
                    "agent_output": {
                        "allocations_json": [a.model_dump() for a in plan.allocations_json],
                        "unallocated_budget_usd": plan.unallocated_budget_usd,
                        "creative_recommendations_json": [c.model_dump() for c in plan.creative_recommendations_json],
                        "comparisons_json": [c.model_dump() for c in plan.comparisons_json],
                        "evidence_refs_count": len(plan.evidence_refs_json),
                        "rationale": plan.rationale,
                    },
                    "deterministic_checks": {
                        "evidence_errors": audit["ev_errors"],
                        "reasoning_errors": audit["rs_errors"],
                        "decision_errors": audit["dec_errors"],
                    },
                }
            )

        judge_map: dict[str, dict[str, Any]] = {}
        batch_err: str | None = None
        batch_id = f"{items[0][0]['case_id']}..{items[-1][0]['case_id']}"
        try:
            raw = self.llm.generate_json(
                prompt=json.dumps({"cases": batch_payload}, ensure_ascii=False),
                system_instruction=EVAL_BATCH_JUDGE_SYSTEM_PROMPT,
                case_id=batch_id,
                purpose="evaluator",
            )
            for entry in raw.get("results", []):
                if isinstance(entry, dict) and entry.get("case_id"):
                    judge_map[entry["case_id"]] = entry
        except Exception as exc:
            batch_err = f"LLM batch judge error: {exc}"

        results: list[CaseEvalResult] = []
        for audit in audits:
            cid = audit["case_id"]
            jres = judge_map.get(cid)
            err = batch_err if (batch_err and jres is None) else None
            results.append(self._finalize_result(audit, jres=jres, judge_error=err))
        return results
