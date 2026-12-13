"""Agent-callable tool definitions and dispatcher bound to a specific case and cutoff."""

from __future__ import annotations

from typing import Any

from tools.data_store import MarketingDataStore
from tools.media_inspector import MediaInspector
from tools.metrics_engine import (
    compute_primary_metric,
    evaluate_secondary_limit,
    max_tolerable_failures,
    project_block_booking,
    simulate_additional_failure,
    verify_plan_constraints,
)


def _format_delivery_snapshot(
    store: MarketingDataStore,
    request: dict[str, Any],
    delivery: dict[str, Any],
) -> dict[str, Any]:
    """Build a complete cutoff-filtered metric snapshot for one delivery."""
    as_of = request["as_of"]
    did = delivery["delivery_id"]
    scope_id = delivery["scope_id"]
    ad_id = delivery["ad_id"]
    ad = store.ads_by_id.get(ad_id, {})

    outcomes = store.get_latest_outcome_reports(did, as_of)
    secondaries = store.get_latest_secondary_reports(did, as_of)
    limits = store.get_ad_limits_for_scope_ad(scope_id, ad_id, as_of)
    vsm = store.get_video_segments(did, as_of)

    success_event = request["success_event"]
    sec_metric = request["secondary_metric"]
    sec_op = request["secondary_operator"]
    sec_limit = float(request["secondary_limit_pct"])

    out_rep = outcomes.get(success_event)
    qualifying_outcomes = out_rep["count"] if out_rep else None
    out_status = out_rep["status"] if out_rep else "unavailable"

    out_val = float(request["outcome_value_usd"]) if request.get("outcome_value_usd") else None
    inc_cost = float(request["incentive_cost_usd"]) if request.get("incentive_cost_usd") else 0.0

    primary = compute_primary_metric(
        objective=request["objective"],
        spend_usd=float(delivery["spend_usd"]),
        qualifying_outcomes=qualifying_outcomes,
        outcome_value_usd=out_val,
        incentive_cost_usd=inc_cost,
    )
    if out_status in ("pending", "partial_window", "unavailable") and primary["status"] == "confirmed":
        primary["status"] = out_status
    elif out_rep is None:
        primary["status"] = "unavailable"

    sec_rep = secondaries.get(sec_metric)
    if sec_rep is None:
        secondary = {
            "report_id": None,
            "name": sec_metric,
            "value": None,
            "numerator": None,
            "denominator": None,
            "unit": "percent",
            "status": "unavailable",
            "operator": sec_op,
            "limit": sec_limit,
            "meets_limit": None,
            "settles_on": None,
            "window_days": None,
        }
    else:
        rate, meets = evaluate_secondary_limit(
            sec_rep["numerator"], sec_rep["denominator"], sec_op, sec_limit
        )
        secondary = {
            "report_id": sec_rep["report_id"],
            "name": sec_metric,
            "value": rate,
            "numerator": sec_rep["numerator"],
            "denominator": sec_rep["denominator"],
            "unit": "percent",
            "status": sec_rep["status"],
            "operator": sec_op,
            "limit": sec_limit,
            "meets_limit": meets,
            "reported_on": sec_rep["reported_on"],
            "settles_on": sec_rep["settles_on"],
            "window_days": sec_rep["window_days"],
        }

    funnel_reports = [
        {
            "report_id": r["report_id"],
            "event": r["event"],
            "count": r["count"],
            "status": r["status"],
            "reported_on": r["reported_on"],
            "measurement_definition": r["measurement_definition"],
        }
        for r in outcomes.values()
        if r["stage"] == "funnel"
    ]

    scope = store.scope_by_id.get(scope_id, {})
    scope_cap = scope.get("max_spend_usd") if scope.get("eligible") == 1 else 0.0
    ad_cap = limits["active_limit"]["max_spend_usd"] if limits["active_limit"] else None
    caps = [c for c in (scope_cap, ad_cap, float(request["budget_usd"])) if c is not None]
    eff_cap = min(caps) if caps else float(request["budget_usd"])

    return {
        "delivery_id": did,
        "ad_id": ad_id,
        "ad_source": ad.get("ad_source"),
        "brand": ad.get("brand"),
        "has_creative_media": len(ad.get("media_paths") or []) > 0,
        "delivery_date": delivery["delivery_date"],
        "historical_spend_usd": delivery["spend_usd"],
        "spend_usd": delivery["spend_usd"],
        "effective_max_allocation_usd": eff_cap,
        "impressions": delivery["impressions"],
        "clicks": delivery["clicks"],
        "interactions": delivery["interactions"],
        "video_starts": delivery["video_starts"],
        "qualifying_outcome_report": {
            "report_id": out_rep["report_id"],
            "event": out_rep["event"],
            "count": out_rep["count"],
            "status": out_rep["status"],
            "reported_on": out_rep["reported_on"],
            "settles_on": out_rep["settles_on"],
            "measurement_definition": out_rep["measurement_definition"],
        }
        if out_rep
        else None,
        "funnel_reports": funnel_reports,
        "primary_metric": primary,
        "secondary_metric": secondary,
        "active_ad_limit": limits["active_limit"],
        "upcoming_ad_limits": limits["upcoming_limits"],
        "has_video_segments": len(vsm) > 0,
        "has_ab_tests": len(store.ab_comps_by_delivery.get(did, set())) > 0,
    }


TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "name": "get_case_brief_and_scopes",
        "description": (
            "Retrieve the campaign brief, all scopes for this case (eligible and ineligible), "
            "all cutoff-filtered deliveries (delivery_date <= as_of), outcome/funnel/secondary reports, "
            "active and upcoming ad spend limits, and campaign/peer creative metadata."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "inspect_delivery_by_id",
        "description": (
            "Retrieve full details for a specific delivery_id (including peer or archive deliveries "
            "referenced in the prompt), its scope attributes, ad copy/CTA/media paths, "
            "and cutoff-filtered funnel, outcome, secondary, and video segment reports."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "delivery_id": {
                    "type": "string",
                    "description": "Exact delivery ID, e.g. 'delivery_1963'.",
                }
            },
            "required": ["delivery_id"],
        },
    },
    {
        "name": "get_ab_tests",
        "description": (
            "Retrieve all A/B comparisons linked to this case's deliveries reported on or before as_of, "
            "including assignment_method, changed_element, held_fixed, per-arm deliveries, and metrics."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "get_video_segments",
        "description": (
            "Retrieve timestamped video segment metrics (playbacks_at_start, playbacks_at_end, cta_clicks, "
            "cta_clicks_per_100_starts, formatted MM:SS-MM:SS range) reported on or before as_of."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "delivery_id": {
                    "type": "string",
                    "description": "Optional delivery_id. If omitted, returns segments for all video deliveries in the case.",
                }
            },
            "required": [],
        },
    },
    {
        "name": "inspect_ad_creative",
        "description": (
            "Visually inspect an ad's actual image(s), multi-image carousel, or video file via multimodal VLM "
            "alongside its ad_copy and CTA. Always call this when visual content, timestamps, framing, "
            "cup counts, on-screen text, storefront details, placement rules, or creative edits matter."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "ad_id": {
                    "type": "string",
                    "description": "The ad_id to inspect, e.g. 'ad_13' or 'ad_91'.",
                },
                "focus_question": {
                    "type": "string",
                    "description": "Specific visual/copy detail or question to check in the media (optional).",
                },
            },
            "required": ["ad_id"],
        },
    },
    {
        "name": "run_metric_calculator",
        "description": (
            "Run exact arithmetic calculations: "
            "'simulate_additional_failure' (numerator, denominator, add_failures, add_denominator, operator, limit_pct), "
            "'max_tolerable_failures' (denominator, limit_pct), "
            "'project_block_booking' (quoted_budget_usd, historical_spend_usd, historical_outcomes, contribution_per_outcome_usd, incentive_per_outcome_usd), "
            "'compute_net_value' (spend_usd, qualifying_outcomes, outcome_value_usd, incentive_cost_usd), "
            "'pool_deliveries' (delivery_ids list, optional outcome_value_usd, incentive_cost_usd)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "calc_type": {
                    "type": "string",
                    "enum": [
                        "simulate_additional_failure",
                        "max_tolerable_failures",
                        "project_block_booking",
                        "compute_net_value",
                        "pool_deliveries",
                    ],
                },
                "spend_usd": {"type": "number"},
                "qualifying_outcomes": {"type": "integer"},
                "numerator": {"type": "integer"},
                "denominator": {"type": "integer"},
                "add_failures": {"type": "integer"},
                "add_denominator": {"type": "integer"},
                "operator": {"type": "string"},
                "limit_pct": {"type": "number"},
                "quoted_budget_usd": {"type": "number"},
                "historical_spend_usd": {"type": "number"},
                "historical_outcomes": {"type": "integer"},
                "contribution_per_outcome_usd": {"type": "number"},
                "incentive_per_outcome_usd": {"type": "number"},
                "delivery_ids": {"type": "array", "items": {"type": "string"}},
                "outcome_value_usd": {"type": "number"},
                "incentive_cost_usd": {"type": "number"},
            },
            "required": ["calc_type"],
        },
    },
    {
        "name": "verify_budget_and_constraints",
        "description": (
            "Verify candidate allocations and unallocated_budget_usd against eligible scopes, "
            "total budget, scope caps, active ad limits, and secondary limits BEFORE finalizing output."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "allocations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "ad_variant_id": {"type": "string"},
                            "scope": {
                                "type": "object",
                                "properties": {"scope_id": {"type": "string"}},
                                "required": ["scope_id"],
                            },
                            "allocation_usd": {"type": "number"},
                        },
                        "required": ["ad_variant_id", "scope", "allocation_usd"],
                    },
                },
                "unallocated_budget_usd": {"type": "number"},
            },
            "required": ["allocations", "unallocated_budget_usd"],
        },
    },
]


class CaseToolExecutor:
    """Binds agent tools to one marketing request and tracks retrieved source IDs."""

    def __init__(
        self,
        store: MarketingDataStore,
        media_inspector: MediaInspector,
        request: dict[str, Any],
    ) -> None:
        self.store = store
        self.media_inspector = media_inspector
        self.request = request
        self.case_id = request["case_id"]
        self.as_of = request["as_of"]
        self.retrieved_source_ids: set[str] = {self.case_id, self.request["campaign_id"]}

    def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a tool call by name and record retrieved source IDs."""
        try:
            if name == "get_case_brief_and_scopes":
                return self._get_case_brief_and_scopes()
            if name == "inspect_delivery_by_id":
                return self._inspect_delivery_by_id(str(args.get("delivery_id", "")))
            if name == "get_ab_tests":
                return self._get_ab_tests()
            if name == "get_video_segments":
                return self._get_video_segments(args.get("delivery_id"))
            if name == "inspect_ad_creative":
                return self._inspect_ad_creative(str(args.get("ad_id", "")), str(args.get("focus_question", "")))
            if name == "run_metric_calculator":
                return self._run_metric_calculator(args)
            if name == "verify_budget_and_constraints":
                return self._verify_budget_and_constraints(
                    args.get("allocations", []),
                    float(args.get("unallocated_budget_usd", 0.0)),
                )
            return {"error": f"Unknown tool: {name}"}
        except Exception as exc:
            return {"error": f"Tool {name} invalid arguments or execution error: {exc}"}

    def _get_case_brief_and_scopes(self) -> dict[str, Any]:
        brief = self.store.get_campaign_brief(self.request["campaign_id"])
        scopes = self.store.get_case_scopes(self.case_id)
        scope_entries = []
        for s in scopes:
            self.retrieved_source_ids.add(s["scope_id"])
            dels = self.store.get_deliveries_for_scope(s["scope_id"], self.as_of)
            del_snaps = []
            for d in dels:
                self.retrieved_source_ids.add(d["delivery_id"])
                self.retrieved_source_ids.add(d["ad_id"])
                snap = _format_delivery_snapshot(self.store, self.request, d)
                if snap["qualifying_outcome_report"]:
                    self.retrieved_source_ids.add(snap["qualifying_outcome_report"]["report_id"])
                for f in snap["funnel_reports"]:
                    self.retrieved_source_ids.add(f["report_id"])
                if snap["secondary_metric"]["report_id"]:
                    self.retrieved_source_ids.add(snap["secondary_metric"]["report_id"])
                if snap["active_ad_limit"]:
                    self.retrieved_source_ids.add(snap["active_ad_limit"]["limit_id"])
                for u in snap["upcoming_ad_limits"]:
                    self.retrieved_source_ids.add(u["limit_id"])
                del_snaps.append(snap)

            # Check ad_limits on scope even if no delivery exists
            for lim in self.store.limits_by_scope.get(s["scope_id"], []):
                if lim["reported_on"] <= self.as_of:
                    self.retrieved_source_ids.add(lim["limit_id"])

            scope_entries.append(
                {
                    "scope_id": s["scope_id"],
                    "country": s["country"],
                    "region": s["region"],
                    "audience": s["audience"],
                    "platform": s["platform"],
                    "channel": s["channel"],
                    "device": s["device"],
                    "os": s["os"],
                    "language": s["language"],
                    "age_band": s["age_band"],
                    "eligible": bool(s["eligible"] == 1),
                    "max_spend_usd": s["max_spend_usd"],
                    "deliveries": del_snaps,
                }
            )

        ads = self.store.get_ads_for_campaign(self.request["campaign_id"])
        for a in ads:
            self.retrieved_source_ids.add(a["ad_id"])
            if hasattr(self.media_inspector, "get_cached_baseline"):
                cached_desc = self.media_inspector.get_cached_baseline(
                    a["ad_id"], a.get("media_paths") or []
                )
                if cached_desc:
                    a["cached_vlm_creative_summary"] = cached_desc

        # Build deterministically ranked list of qualifying eligible placements to avoid arithmetic/comparison mistakes
        qualifying_candidates = []
        for sc in scope_entries:
            if not sc["eligible"]:
                continue
            for d in sc["deliveries"]:
                prim = d["primary_metric"]
                sec = d["secondary_metric"]
                if (
                    prim["status"] == "confirmed"
                    and prim["value"] is not None
                    and sec["status"] == "confirmed"
                    and sec["meets_limit"] is True
                    and (d["effective_max_allocation_usd"] or 0) > 0
                ):
                    sp = float(d["spend_usd"] or 0.0)
                    qualifying_candidates.append(
                        {
                            "ad_id": d["ad_id"],
                            "scope_id": sc["scope_id"],
                            "region": sc["region"],
                            "delivery_id": d["delivery_id"],
                            "primary_name": prim["name"],
                            "primary_value": prim["value"],
                            "net_value_per_spend_usd": round(prim["value"] / sp, 4)
                            if (prim["name"] == "net_value" and sp > 0)
                            else None,
                            "qualifying_outcomes": (d["qualifying_outcome_report"] or {}).get("count"),
                            "historical_spend_usd": d["spend_usd"],
                            "secondary_rate_pct": sec["value"],
                            "secondary_limit_pct": sec["limit"],
                            "scope_cap_usd": sc["max_spend_usd"],
                            "active_ad_limit_usd": (d["active_ad_limit"] or {}).get("max_spend_usd"),
                            "effective_max_allocation_usd": d["effective_max_allocation_usd"],
                        }
                    )

        obj = self.request["objective"]
        if obj == "cost_per_outcome":
            qualifying_candidates.sort(key=lambda x: (x["primary_value"], x["scope_id"], x["ad_id"]))
        elif obj == "net_value":
            qualifying_candidates.sort(
                key=lambda x: (-(x["net_value_per_spend_usd"] or x["primary_value"]), x["scope_id"], x["ad_id"])
            )
        elif obj == "max_confirmed_outcomes":
            qualifying_candidates.sort(key=lambda x: (-x["primary_value"], x["scope_id"], x["ad_id"]))
        for idx, cand in enumerate(qualifying_candidates, start=1):
            cand["rank"] = idx

        return {
            "request": self.request,
            "campaign_brief": brief,
            "scopes": scope_entries,
            "eligible_qualifying_candidates_ranked": qualifying_candidates,
            "campaign_and_peer_ads": ads,
        }

    def _inspect_delivery_by_id(self, delivery_id: str) -> dict[str, Any]:
        det = self.store.get_delivery_details(delivery_id, self.as_of)
        if not det:
            return {"error": f"Delivery '{delivery_id}' not found or after cutoff {self.as_of}."}
        self.retrieved_source_ids.add(delivery_id)
        if det["scope"]:
            self.retrieved_source_ids.add(det["scope"]["scope_id"])
        if det["ad"]:
            self.retrieved_source_ids.add(det["ad"]["ad_id"])
        for o in det["outcome_reports"].values():
            self.retrieved_source_ids.add(o["report_id"])
        for s in det["secondary_reports"].values():
            self.retrieved_source_ids.add(s["report_id"])
        for v in det["video_segments"]:
            self.retrieved_source_ids.add(v["segment_report_id"])
        if det["ad_limits"]["active_limit"]:
            self.retrieved_source_ids.add(det["ad_limits"]["active_limit"]["limit_id"])
        return det

    def _get_ab_tests(self) -> dict[str, Any]:
        tests = self.store.get_ab_tests_for_case(self.case_id, self.as_of)
        out_val = float(self.request["outcome_value_usd"]) if self.request.get("outcome_value_usd") else None
        inc_cost = float(self.request["incentive_cost_usd"]) if self.request.get("incentive_cost_usd") else 0.0
        success_ev = self.request["success_event"]
        sec_metric = self.request["secondary_metric"]
        sec_op = self.request["secondary_operator"]
        sec_limit = float(self.request["secondary_limit_pct"])

        enriched = []
        for t in tests:
            self.retrieved_source_ids.add(t["comparison_id"])
            arm_summaries = []
            for arm in t["arms"]:
                deliv_summaries = []
                total_spend = 0.0
                total_outcomes = 0
                outcomes_complete = True
                sec_num = 0
                sec_den = 0
                sec_complete = True
                all_eligible = True
                for item in arm["deliveries"]:
                    did = item["delivery_id"]
                    self.retrieved_source_ids.add(did)
                    det = item["delivery_details"]
                    if not det:
                        continue
                    d = det["delivery"]
                    sc = det["scope"] or {}
                    elig = sc.get("eligible") == 1
                    if not elig:
                        all_eligible = False
                    if sc.get("scope_id"):
                        self.retrieved_source_ids.add(sc["scope_id"])
                    self.retrieved_source_ids.add(d["ad_id"])
                    out_rep = det["outcome_reports"].get(success_ev)
                    sec_rep = det["secondary_reports"].get(sec_metric)
                    if out_rep:
                        self.retrieved_source_ids.add(out_rep["report_id"])
                    if sec_rep:
                        self.retrieved_source_ids.add(sec_rep["report_id"])

                    total_spend += float(d["spend_usd"])
                    if out_rep and out_rep["count"] is not None:
                        total_outcomes += int(out_rep["count"])
                    else:
                        outcomes_complete = False

                    if sec_rep and sec_rep["numerator"] is not None and sec_rep["denominator"]:
                        sec_num += int(sec_rep["numerator"])
                        sec_den += int(sec_rep["denominator"])
                    else:
                        sec_complete = False

                    prim = compute_primary_metric(
                        self.request["objective"],
                        float(d["spend_usd"]),
                        out_rep["count"] if out_rep else None,
                        out_val,
                        inc_cost,
                    )
                    sec_rate, sec_meets = (
                        evaluate_secondary_limit(
                            sec_rep["numerator"], sec_rep["denominator"], sec_op, sec_limit
                        )
                        if sec_rep
                        else (None, None)
                    )
                    deliv_summaries.append(
                        {
                            "delivery_id": did,
                            "ad_id": d["ad_id"],
                            "scope_id": sc.get("scope_id"),
                            "scope_eligible": elig,
                            "region": sc.get("region"),
                            "audience": sc.get("audience"),
                            "language": sc.get("language"),
                            "spend_usd": d["spend_usd"],
                            "impressions": d["impressions"],
                            "clicks": d["clicks"],
                            "assignment_method": item["assignment_method"],
                            "changed_element": item["changed_element"],
                            "held_fixed": item["held_fixed"],
                            "outcome_report": out_rep,
                            "funnel_reports": [
                                r for r in det["outcome_reports"].values() if r["stage"] == "funnel"
                            ],
                            "primary_metric": prim,
                            "secondary_report": sec_rep,
                            "secondary_rate_pct": sec_rate,
                            "secondary_meets_limit": sec_meets,
                        }
                    )

                pooled_preview = None
                if len(deliv_summaries) > 1:
                    p_prim = compute_primary_metric(
                        self.request["objective"],
                        total_spend,
                        total_outcomes if outcomes_complete else None,
                        out_val,
                        inc_cost,
                    )
                    p_rate, p_meets = (
                        evaluate_secondary_limit(sec_num, sec_den, sec_op, sec_limit)
                        if sec_complete and sec_den > 0
                        else (None, None)
                    )
                    pooled_preview = {
                        "note": "Check assignment_method and scope_eligible before deciding whether pooling is valid!",
                        "all_deliveries_eligible_scope": all_eligible,
                        "total_spend_usd": round(total_spend, 2),
                        "total_qualifying_outcomes": total_outcomes if outcomes_complete else None,
                        "pooled_primary": p_prim,
                        "pooled_secondary_numerator": sec_num if sec_complete else None,
                        "pooled_secondary_denominator": sec_den if sec_complete else None,
                        "pooled_secondary_rate_pct": p_rate,
                        "pooled_secondary_meets_limit": p_meets,
                    }

                arm_summaries.append(
                    {
                        "arm_id": arm["arm_id"],
                        "deliveries": deliv_summaries,
                        "pooled_preview": pooled_preview,
                    }
                )
            enriched.append(
                {
                    "comparison_id": t["comparison_id"],
                    "reported_on": t["reported_on"],
                    "arms": arm_summaries,
                }
            )
        return {"ab_tests": enriched}

    def _get_video_segments(self, delivery_id: str | None) -> dict[str, Any]:
        deliveries_to_check: list[str] = []
        if delivery_id:
            deliveries_to_check = [delivery_id]
        else:
            for s in self.store.get_case_scopes(self.case_id):
                for d in self.store.get_deliveries_for_scope(s["scope_id"], self.as_of):
                    deliveries_to_check.append(d["delivery_id"])

        results = []
        for did in deliveries_to_check:
            segs = self.store.get_video_segments(did, self.as_of)
            if segs:
                d = self.store.delivery_by_id.get(did, {})
                for seg in segs:
                    self.retrieved_source_ids.add(seg["segment_report_id"])
                results.append(
                    {
                        "delivery_id": did,
                        "ad_id": d.get("ad_id"),
                        "scope_id": d.get("scope_id"),
                        "segments": segs,
                    }
                )
        return {"video_segment_reports": results}

    def _inspect_ad_creative(self, ad_id: str, focus_question: str) -> dict[str, Any]:
        ad = self.store.ads_by_id.get(ad_id)
        if not ad:
            return {"error": f"Unknown ad_id '{ad_id}'."}
        self.retrieved_source_ids.add(ad_id)
        return self.media_inspector.inspect_ad(
            ad=ad,
            focus_question=focus_question,
            case_id=self.case_id,
        )

    def _run_metric_calculator(self, args: dict[str, Any]) -> dict[str, Any]:
        ctype = args["calc_type"]
        if ctype == "simulate_additional_failure":
            return simulate_additional_failure(
                numerator=int(args["numerator"]),
                denominator=int(args["denominator"]),
                add_failures=int(args.get("add_failures", 1)),
                add_denominator=int(args.get("add_denominator", 0)),
                operator=str(args.get("operator", self.request["secondary_operator"])),
                limit_pct=float(args.get("limit_pct", self.request["secondary_limit_pct"])),
            )
        if ctype == "max_tolerable_failures":
            return max_tolerable_failures(
                denominator=int(args["denominator"]),
                limit_pct=float(args.get("limit_pct", self.request["secondary_limit_pct"])),
            )
        if ctype == "project_block_booking":
            return project_block_booking(
                quoted_budget_usd=float(args["quoted_budget_usd"]),
                historical_spend_usd=float(args["historical_spend_usd"]),
                historical_outcomes=int(args["historical_outcomes"]),
                contribution_per_outcome_usd=args.get("contribution_per_outcome_usd"),
                incentive_per_outcome_usd=float(args.get("incentive_per_outcome_usd", 0.0)),
            )
        if ctype == "compute_net_value":
            sp = float(args["spend_usd"])
            outcomes = int(args["qualifying_outcomes"])
            ov = float(args["outcome_value_usd"])
            ic = float(args.get("incentive_cost_usd", 0.0))
            prim = compute_primary_metric("net_value", sp, outcomes, ov, ic)
            prim["spend_usd"] = sp
            prim["qualifying_outcomes"] = outcomes
            prim["net_value_per_spend_usd"] = round(prim["value"] / sp, 4) if sp > 0 else None
            return prim
        if ctype == "pool_deliveries":
            dids = args.get("delivery_ids", [])
            tot_spend = 0.0
            tot_out = 0
            out_ok = True
            tot_num = 0
            tot_den = 0
            sec_ok = True
            for did in dids:
                det = self.store.get_delivery_details(did, self.as_of)
                if not det:
                    return {"error": f"Delivery '{did}' not available as of {self.as_of}."}
                tot_spend += float(det["delivery"]["spend_usd"])
                o = det["outcome_reports"].get(self.request["success_event"])
                if o and o["count"] is not None:
                    tot_out += int(o["count"])
                else:
                    out_ok = False
                s = det["secondary_reports"].get(self.request["secondary_metric"])
                if s and s["numerator"] is not None and s["denominator"]:
                    tot_num += int(s["numerator"])
                    tot_den += int(s["denominator"])
                else:
                    sec_ok = False

            ov = args.get("outcome_value_usd")
            if ov is None and self.request.get("outcome_value_usd"):
                ov = float(self.request["outcome_value_usd"])
            ic = args.get("incentive_cost_usd")
            if ic is None:
                ic = float(self.request["incentive_cost_usd"]) if self.request.get("incentive_cost_usd") else 0.0

            prim = compute_primary_metric(
                self.request["objective"],
                tot_spend,
                tot_out if out_ok else None,
                ov,
                ic,
            )
            rate, meets = (
                evaluate_secondary_limit(
                    tot_num,
                    tot_den,
                    self.request["secondary_operator"],
                    float(self.request["secondary_limit_pct"]),
                )
                if sec_ok and tot_den > 0
                else (None, None)
            )
            return {
                "delivery_ids": dids,
                "total_spend_usd": round(tot_spend, 2),
                "total_qualifying_outcomes": tot_out if out_ok else None,
                "pooled_primary": prim,
                "pooled_secondary_numerator": tot_num if sec_ok else None,
                "pooled_secondary_denominator": tot_den if sec_ok else None,
                "pooled_secondary_rate_pct": rate,
                "pooled_secondary_meets_limit": meets,
            }
        return {"error": f"Unsupported calc_type: {ctype}"}

    def _verify_budget_and_constraints(
        self, allocations: list[dict[str, Any]], unallocated_budget_usd: float
    ) -> dict[str, Any]:
        scopes_by_id = {s["scope_id"]: s for s in self.store.get_case_scopes(self.case_id)}
        active_limits: dict[tuple[str, str], dict[str, Any] | None] = {}
        deliveries_by_scope_ad: dict[tuple[str, str], list[dict[str, Any]]] = {}
        secondary_by_delivery: dict[str, dict[str, dict[str, Any]]] = {}

        for s in scopes_by_id.values():
            for d in self.store.get_deliveries_for_scope(s["scope_id"], self.as_of):
                key = (s["scope_id"], d["ad_id"])
                deliveries_by_scope_ad.setdefault(key, []).append(d)
                secondary_by_delivery[d["delivery_id"]] = self.store.get_latest_secondary_reports(
                    d["delivery_id"], self.as_of
                )
                if key not in active_limits:
                    active_limits[key] = self.store.get_ad_limits_for_scope_ad(
                        s["scope_id"], d["ad_id"], self.as_of
                    )["active_limit"]

        return verify_plan_constraints(
            request=self.request,
            scopes_by_id=scopes_by_id,
            active_limits_by_scope_ad=active_limits,
            deliveries_by_scope_ad=deliveries_by_scope_ad,
            secondary_by_delivery=secondary_by_delivery,
            allocations=allocations,
            unallocated_budget_usd=unallocated_budget_usd,
        )
