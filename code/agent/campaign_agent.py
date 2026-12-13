"""Campaign Budget Agent executing pre-retrieval, tool-calling reasoning, and deterministic verification."""

from __future__ import annotations

import json
import re
import threading
import time
from typing import Any

from agent.prompts import AGENT_SYSTEM_PROMPT
from config import RuntimeConfig
from llm_client import LLMClient
from schemas import CampaignPlan
from tools.agent_tools import TOOL_DECLARATIONS, CaseToolExecutor
from tools.data_store import MarketingDataStore
from tools.media_inspector import MediaInspector
from tools.metrics_engine import audit_comparisons, audit_evidence_refs


def _audit_plan_outputs(
    store: MarketingDataStore,
    as_of: str,
    executor: CaseToolExecutor,
    plan: CampaignPlan,
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Run deterministic decision, evidence-citation, and comparison arithmetic checks."""
    verification = executor._verify_budget_and_constraints(
        [a.model_dump() for a in plan.allocations_json],
        float(plan.unallocated_budget_usd),
    )
    ev_errors, _ = audit_evidence_refs(store, as_of, plan.evidence_refs_json)
    comp_errors = audit_comparisons(
        store, as_of, plan.comparisons_json, float(plan.unallocated_budget_usd)
    )
    return verification, ev_errors, comp_errors


def _build_base_decision_metrics(brief_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Build deterministic decision_metrics_json entries for all eligible scopes."""
    items: list[dict[str, Any]] = []
    for scope in brief_data.get("scopes", []):
        if not scope.get("eligible"):
            continue
        sid = scope["scope_id"]
        for d in scope.get("deliveries", []):
            out_rep = d.get("qualifying_outcome_report")
            q_out = out_rep.get("count") if out_rep else None
            prim = dict(d["primary_metric"])
            sec_raw = dict(d["secondary_metric"])
            sec = {
                "name": sec_raw["name"],
                "value": sec_raw["value"],
                "unit": sec_raw["unit"],
                "status": sec_raw["status"],
                "operator": sec_raw["operator"],
                "limit": sec_raw["limit"],
                "meets_limit": sec_raw["meets_limit"],
                "numerator": sec_raw.get("numerator"),
                "denominator": sec_raw.get("denominator"),
            }
            items.append(
                {
                    "ad_variant_id": d["ad_id"],
                    "scope": {"scope_id": sid},
                    "spend_usd": d["spend_usd"],
                    "qualifying_outcomes": q_out,
                    "primary": prim,
                    "secondary": sec,
                }
            )
    return items


def _merge_decision_metrics(
    base_items: list[dict[str, Any]], llm_items: list[dict[str, Any]] | None
) -> list[dict[str, Any]]:
    """Preserve exact deterministic metrics while applying valid LLM overrides/additions."""
    if not llm_items:
        return base_items
    by_key: dict[tuple[str, str], dict[str, Any]] = {
        (x["ad_variant_id"], x["scope"]["scope_id"]): x for x in base_items
    }
    order: list[tuple[str, str]] = list(by_key.keys())
    for item in llm_items:
        ad_id = item.get("ad_variant_id")
        sid = (item.get("scope") or {}).get("scope_id")
        if not ad_id or not sid:
            continue
        k = (ad_id, sid)
        if k not in by_key:
            by_key[k] = item
            order.append(k)
        else:
            # Allow override when base was unavailable/projected or LLM updated primary (e.g. signed net_value terms)
            base_entry = by_key[k]
            if (
                base_entry["primary"]["status"] == "unavailable"
                or item.get("primary", {}).get("status") == "projected"
                or (
                    base_entry["primary"]["name"] == "net_value"
                    and item.get("primary", {}).get("value") is not None
                )
            ):
                merged = dict(base_entry)
                merged["primary"] = item["primary"]
                if item.get("qualifying_outcomes") is not None:
                    merged["qualifying_outcomes"] = item["qualifying_outcomes"]
                if item.get("spend_usd") is not None:
                    merged["spend_usd"] = item["spend_usd"]
                by_key[k] = merged
    return [by_key[k] for k in order]


def _build_user_prompt(
    request: dict[str, Any],
    retrieved_context: dict[str, Any],
    base_decision_metrics: list[dict[str, Any]],
) -> str:
    return (
        "Analyze the following marketing budget request using the retrieved evidence below and "
        "call any needed tools (`inspect_ad_creative`, `run_metric_calculator`, `verify_budget_and_constraints`) "
        "before producing the final JSON CampaignPlan.\n\n"
        f"Request Record:\n{json.dumps(request, indent=2, ensure_ascii=False)}\n\n"
        f"Retrieved Database & Brief Evidence (filtered <= as_of={request['as_of']}):\n"
        f"{json.dumps(retrieved_context, ensure_ascii=False)}\n\n"
        f"Precomputed `base_decision_metrics` (for eligible scopes; auto-merged unless overridden):\n"
        f"{json.dumps(base_decision_metrics, ensure_ascii=False)}\n\n"
        "Checklist before final JSON:\n"
        "1. If the question touches creative copy, images, carousels, video timestamps, placement rules, "
        "language, peer creatives, or proposes a creative edit/test, call `inspect_ad_creative`.\n"
        "2. Use `run_metric_calculator` for any stress test, tolerance count, block projection, per-ad net_value, or delivery pooling.\n"
        "3. Call `verify_budget_and_constraints` BEFORE final JSON for multi-scope splits, shared caps, "
        "block reservations, or fixed/bundle booking options; ensure sum(allocation_usd) + unallocated_budget_usd == budget_usd, "
        "exact DB `source_id`s only (never 'campaign_brief' or 'eligible_qualifying_candidates_ranked'), "
        "and if proposing a priced test, set `available_for_test_usd == unallocated_budget_usd` and exact `fits_budget`."
    )


class CampaignAgent:
    """Runs the multimodal tool-using marketing strategist agent on one case."""

    def __init__(
        self,
        cfg: RuntimeConfig,
        store: MarketingDataStore,
        llm: LLMClient,
        media_inspector: MediaInspector,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.llm = llm
        self.media_inspector = media_inspector
        self._rr_lock = threading.Lock()
        self._rr_idx = 0

    def _pick_case_model(self) -> str:
        pool = getattr(self.cfg, "llm_model_pool", None) or (self.cfg.llm_model,)
        with self._rr_lock:
            m = pool[self._rr_idx % len(pool)]
            self._rr_idx += 1
            return m

    def run_case(self, request: dict[str, Any]) -> tuple[CampaignPlan, dict[str, Any]]:
        """Execute pre-retrieval + LLM tool loop for one marketing request and return (CampaignPlan, trace)."""
        case_id = request["case_id"]
        case_model = self._pick_case_model()
        t0 = time.perf_counter()
        executor = CaseToolExecutor(
            store=self.store,
            media_inspector=self.media_inspector,
            request=request,
        )

        # Step 0: Deterministic tool pre-retrieval (logged in trace)
        pre_calls: list[dict[str, Any]] = []
        brief_data = executor.execute("get_case_brief_and_scopes", {})
        pre_calls.append({"tool": "get_case_brief_and_scopes", "args": {}, "ok": True})

        has_ab = any(
            d.get("has_ab_tests")
            for s in brief_data.get("scopes", [])
            for d in s.get("deliveries", [])
        )
        ab_data: dict[str, Any] | None = None
        if has_ab:
            ab_data = executor.execute("get_ab_tests", {})
            pre_calls.append({"tool": "get_ab_tests", "args": {}, "ok": True})

        has_vsm = any(
            d.get("has_video_segments")
            for s in brief_data.get("scopes", [])
            for d in s.get("deliveries", [])
        )
        vsm_data: dict[str, Any] | None = None
        if has_vsm:
            vsm_data = executor.execute("get_video_segments", {})
            pre_calls.append({"tool": "get_video_segments", "args": {}, "ok": True})

        ref_deliveries: list[dict[str, Any]] = []
        for did in sorted(set(re.findall(r"delivery_\d+", request["question"]))):
            d_det = executor.execute("inspect_delivery_by_id", {"delivery_id": did})
            pre_calls.append({"tool": "inspect_delivery_by_id", "args": {"delivery_id": did}, "ok": "error" not in d_det})
            ref_deliveries.append(d_det)

        retrieved_context: dict[str, Any] = {
            "campaign_brief": brief_data.get("campaign_brief"),
            "scopes": brief_data.get("scopes"),
            "eligible_qualifying_candidates_ranked": brief_data.get(
                "eligible_qualifying_candidates_ranked", []
            ),
            "campaign_and_peer_ads": brief_data.get("campaign_and_peer_ads"),
        }
        if ab_data is not None:
            retrieved_context["ab_tests"] = ab_data.get("ab_tests")
        if vsm_data is not None:
            retrieved_context["video_segment_reports"] = vsm_data.get("video_segment_reports")
        if ref_deliveries:
            retrieved_context["referenced_deliveries"] = ref_deliveries

        base_dm = _build_base_decision_metrics(brief_data)
        user_prompt = _build_user_prompt(request, retrieved_context, base_dm)

        # Expose targeted tools during LLM loop (excluding already-retrieved bulk brief to avoid duplicate turns)
        live_tools = [t for t in TOOL_DECLARATIONS if t["name"] != "get_case_brief_and_scopes"]

        raw_json, llm_steps = self.llm.run_tool_loop(
            case_id=case_id,
            system_instruction=AGENT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            tools=live_tools,
            tool_executor=executor.execute,
            max_steps=self.cfg.max_agent_steps,
            model=case_model,
        )

        trace_steps: list[dict[str, Any]] = [
            {"step": 0, "type": "tool_calls", "calls": pre_calls, "tokens": {"in": 0, "out": 0}}
        ] + llm_steps

        # Merge deterministic base decision metrics + validate schema
        raw_json["case_id"] = case_id
        raw_json["decision_metrics_json"] = _merge_decision_metrics(
            base_dm, raw_json.get("decision_metrics_json")
        )
        try:
            plan = CampaignPlan.model_validate(raw_json)
        except Exception as exc:
            repair_prompt = (
                f"The previous JSON failed schema validation:\n{exc}\n\n"
                f"Previous JSON:\n{json.dumps(raw_json, ensure_ascii=False)}\n\n"
                "Return ONLY the corrected valid JSON matching the exact CampaignPlan schema."
            )
            repaired = self.llm.generate_json(
                prompt=repair_prompt,
                system_instruction=AGENT_SYSTEM_PROMPT,
                case_id=case_id,
                purpose="agent",
                model=case_model,
            )
            repaired["case_id"] = case_id
            repaired["decision_metrics_json"] = _merge_decision_metrics(
                base_dm, repaired.get("decision_metrics_json")
            )
            plan = CampaignPlan.model_validate(repaired)
            trace_steps.append({"step": "schema_repair", "ok": True})

        # Post-loop deterministic verification (always recorded in trace_steps if not already called)
        verification, ev_errors, comp_errors = _audit_plan_outputs(
            self.store, request["as_of"], executor, plan
        )
        already_verified = any(
            c.get("tool") == "verify_budget_and_constraints"
            for st in trace_steps
            if st.get("type") == "tool_calls"
            for c in st.get("calls", [])
        )
        if not already_verified:
            trace_steps.append(
                {
                    "step": "post_verify",
                    "type": "tool_calls",
                    "calls": [
                        {
                            "tool": "verify_budget_and_constraints",
                            "args": {
                                "allocations": [a.model_dump() for a in plan.allocations_json],
                                "unallocated_budget_usd": plan.unallocated_budget_usd,
                            },
                            "ok": verification["valid"],
                        }
                    ],
                    "tokens": {"in": 0, "out": 0},
                }
            )
        all_post_errors = list(verification["errors"]) + ev_errors + comp_errors
        if all_post_errors:
            audit_payload = {
                "decision_errors": verification["errors"],
                "evidence_errors": ev_errors,
                "comparison_errors": comp_errors,
                "verification": verification,
            }
            fix_prompt = (
                "Your plan failed deterministic post-verification checks:\n"
                f"{json.dumps(audit_payload, indent=2)}\n\n"
                f"Original request:\n{json.dumps(request, indent=2, ensure_ascii=False)}\n\n"
                f"Previous plan:\n{plan.model_dump_json()}\n\n"
                "Fix EVERY reported error across allocations, unallocated_budget_usd, comparisons_json "
                "(e.g., available_for_test_usd must strictly equal unallocated_budget_usd, omit zero/unrequested "
                "test pricing fields), evidence_refs_json (exact record source_ids only), and rationale, "
                "and return ONLY the complete corrected JSON CampaignPlan."
            )
            fixed_raw = self.llm.generate_json(
                prompt=fix_prompt,
                system_instruction=AGENT_SYSTEM_PROMPT,
                case_id=case_id,
                purpose="agent",
                model=case_model,
            )
            fixed_raw["case_id"] = case_id
            fixed_raw["decision_metrics_json"] = _merge_decision_metrics(
                base_dm, fixed_raw.get("decision_metrics_json")
            )
            fixed_plan = CampaignPlan.model_validate(fixed_raw)
            fixed_ver, fixed_ev, fixed_comp = _audit_plan_outputs(
                self.store, request["as_of"], executor, fixed_plan
            )
            fixed_all_errors = list(fixed_ver["errors"]) + fixed_ev + fixed_comp
            trace_steps.append(
                {
                    "step": "constraint_repair",
                    "before": {**verification, "evidence_errors": ev_errors, "comparison_errors": comp_errors},
                    "after": {**fixed_ver, "evidence_errors": fixed_ev, "comparison_errors": fixed_comp},
                }
            )
            if len(fixed_all_errors) == 0 or len(fixed_all_errors) < len(all_post_errors):
                plan = fixed_plan
                verification = fixed_ver
                all_post_errors = fixed_all_errors
        if all_post_errors:
            verification = {**verification, "post_audit_errors": all_post_errors}

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        trace = {
            "case_id": case_id,
            "campaign_id": request["campaign_id"],
            "as_of": request["as_of"],
            "elapsed_ms": elapsed_ms,
            "retrieved_source_ids": sorted(executor.retrieved_source_ids),
            "steps": trace_steps,
            "verification": verification,
            "output": plan.model_dump(),
        }
        return plan, trace
