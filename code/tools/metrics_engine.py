"""Deterministic metric calculations, sensitivity checks, and constraint verification."""

from __future__ import annotations

import math
from typing import Any

from schemas import clean_num


def evaluate_secondary_limit(
    numerator: int | None,
    denominator: int | None,
    operator: str,
    limit_pct: float,
) -> tuple[float | None, bool | None]:
    """Compute exact percentage rate and check whether it satisfies operator + limit_pct."""
    if numerator is None or denominator is None or denominator == 0:
        return None, None
    exact_rate = (numerator / denominator) * 100.0
    rounded_rate = round(exact_rate, 2)
    if operator == "<=":
        passes = exact_rate <= float(limit_pct) + 1e-9
    elif operator == ">=":
        passes = exact_rate >= float(limit_pct) - 1e-9
    else:
        raise ValueError(f"Unsupported secondary operator: {operator}")
    return rounded_rate, bool(passes)


def compute_primary_metric(
    objective: str,
    spend_usd: float,
    qualifying_outcomes: int | None,
    outcome_value_usd: float | None = None,
    incentive_cost_usd: float = 0.0,
) -> dict[str, Any]:
    """Compute primary metric dictionary matching the output_json schema."""
    if objective == "cost_per_outcome":
        if qualifying_outcomes is None:
            return {"name": "cost_per_outcome", "value": None, "unit": "USD", "status": "pending"}
        if qualifying_outcomes <= 0:
            return {"name": "cost_per_outcome", "value": None, "unit": "USD", "status": "unavailable"}
        return {
            "name": "cost_per_outcome",
            "value": round(spend_usd / qualifying_outcomes, 2),
            "unit": "USD",
            "status": "confirmed",
        }

    if objective == "max_confirmed_outcomes":
        if qualifying_outcomes is None:
            return {"name": "max_confirmed_outcomes", "value": None, "unit": "count", "status": "pending"}
        return {
            "name": "max_confirmed_outcomes",
            "value": int(qualifying_outcomes),
            "unit": "count",
            "status": "confirmed",
        }

    if objective == "net_value":
        if qualifying_outcomes is None:
            return {"name": "net_value", "value": None, "unit": "USD", "status": "pending"}
        if outcome_value_usd is None:
            return {"name": "net_value", "value": None, "unit": "USD", "status": "unavailable"}
        net_val = qualifying_outcomes * (float(outcome_value_usd) - float(incentive_cost_usd)) - float(spend_usd)
        return {
            "name": "net_value",
            "value": round(net_val, 2),
            "unit": "USD",
            "status": "confirmed",
        }

    raise ValueError(f"Unsupported objective: {objective}")


def simulate_additional_failure(
    numerator: int,
    denominator: int,
    add_failures: int = 1,
    add_denominator: int = 0,
    operator: str = "<=",
    limit_pct: float = 10.0,
) -> dict[str, Any]:
    """Stress-test a secondary rate cohort by adding failure/success delta."""
    new_num = numerator + add_failures
    new_den = denominator + add_denominator
    rate, passes = evaluate_secondary_limit(new_num, new_den, operator, limit_pct)
    return {
        "original_numerator": numerator,
        "original_denominator": denominator,
        "original_rate_pct": round((numerator / denominator) * 100.0, 2) if denominator else None,
        "new_numerator": new_num,
        "new_denominator": new_den,
        "new_rate_pct": rate,
        "operator": operator,
        "limit_pct": limit_pct,
        "meets_limit": passes,
    }


def max_tolerable_failures(denominator: int, limit_pct: float) -> dict[str, Any]:
    """Compute the largest integer failure count such that count / denominator * 100 <= limit_pct."""
    if denominator <= 0:
        return {"denominator": denominator, "max_failures": 0, "rate_at_max_pct": None}
    max_k = int(math.floor((float(limit_pct) / 100.0) * denominator + 1e-9))
    return {
        "denominator": denominator,
        "limit_pct": limit_pct,
        "max_failures": max_k,
        "rate_at_max_pct": round((max_k / denominator) * 100.0, 2),
        "rate_at_next_pct": round(((max_k + 1) / denominator) * 100.0, 2),
    }


def project_block_booking(
    quoted_budget_usd: float,
    historical_spend_usd: float,
    historical_outcomes: int,
    contribution_per_outcome_usd: float | None = None,
    incentive_per_outcome_usd: float = 0.0,
) -> dict[str, Any]:
    """Project whole qualifying outcomes and net value for a fixed media block quote."""
    if historical_spend_usd <= 0:
        return {"error": "historical_spend_usd must be > 0"}
    raw_projected = quoted_budget_usd * (historical_outcomes / historical_spend_usd)
    floored_outcomes = int(math.floor(raw_projected + 1e-9))
    res: dict[str, Any] = {
        "quoted_budget_usd": quoted_budget_usd,
        "historical_spend_usd": historical_spend_usd,
        "historical_outcomes": historical_outcomes,
        "raw_projected_outcomes": round(raw_projected, 4),
        "floored_projected_outcomes": floored_outcomes,
    }
    if contribution_per_outcome_usd is not None:
        net_per_unit = float(contribution_per_outcome_usd) - float(incentive_per_outcome_usd)
        gross_contrib = floored_outcomes * net_per_unit
        net_value = gross_contrib - float(quoted_budget_usd)
        res["net_contribution_per_outcome_usd"] = round(net_per_unit, 2)
        res["projected_total_contribution_usd"] = round(gross_contrib, 2)
        res["projected_net_value_usd"] = round(net_value, 2)
    return res


def verify_plan_constraints(
    request: dict[str, Any],
    scopes_by_id: dict[str, dict[str, Any]],
    active_limits_by_scope_ad: dict[tuple[str, str], dict[str, Any] | None],
    deliveries_by_scope_ad: dict[tuple[str, str], list[dict[str, Any]]],
    secondary_by_delivery: dict[str, dict[str, dict[str, Any]]],
    allocations: list[dict[str, Any]],
    unallocated_budget_usd: float,
) -> dict[str, Any]:
    """Verify hard budget, scope eligibility, cap, and secondary-limit invariants."""
    errors: list[str] = []
    warnings: list[str] = []
    budget = float(request["budget_usd"])
    sec_metric = request["secondary_metric"]
    sec_op = request["secondary_operator"]
    sec_limit = float(request["secondary_limit_pct"])

    if unallocated_budget_usd < -1e-6:
        errors.append(f"unallocated_budget_usd cannot be negative ({unallocated_budget_usd}).")

    total_alloc = 0.0
    spend_by_scope: dict[str, float] = {}
    spend_by_scope_ad: dict[tuple[str, str], float] = {}

    for item in allocations:
        ad_id = item.get("ad_variant_id")
        scope_obj = item.get("scope") or {}
        scope_id = scope_obj.get("scope_id")
        if not ad_id or not scope_id:
            errors.append(
                f"Malformed allocation entry {item}: must include 'ad_variant_id' and 'scope': {{'scope_id': ...}}."
            )
            continue
        amt = float(item.get("allocation_usd", 0.0))

        if amt < 0:
            errors.append(f"Negative allocation_usd ({amt}) for ({ad_id}, {scope_id}).")
        if amt == 0:
            warnings.append(f"Zero allocation_usd entry for ({ad_id}, {scope_id}); omit $0 allocations.")

        total_alloc += amt
        scope = scopes_by_id.get(scope_id)
        if not scope:
            errors.append(f"Unknown scope_id '{scope_id}'.")
            continue
        if scope.get("case_id") != request["case_id"]:
            errors.append(f"Scope '{scope_id}' belongs to '{scope.get('case_id')}', not '{request['case_id']}'.")
        if scope.get("eligible") != 1:
            errors.append(f"Scope '{scope_id}' is NOT eligible (eligible={scope.get('eligible')}).")

        spend_by_scope[scope_id] = spend_by_scope.get(scope_id, 0.0) + amt
        spend_by_scope_ad[(scope_id, ad_id)] = spend_by_scope_ad.get((scope_id, ad_id), 0.0) + amt

        # Check secondary status for deliveries of (scope_id, ad_id)
        dels = deliveries_by_scope_ad.get((scope_id, ad_id), [])
        if not dels:
            errors.append(f"No historical delivery found for funded pair ({ad_id}, {scope_id}).")
        else:
            # Check if at least one delivery (or pooled) passes secondary limit and isn't pending
            any_settled_pass = False
            any_fail = False
            all_pending = True
            for d in dels:
                sec = secondary_by_delivery.get(d["delivery_id"], {}).get(sec_metric)
                if sec and sec["status"] == "confirmed":
                    all_pending = False
                    _, meets = evaluate_secondary_limit(
                        sec["numerator"], sec["denominator"], sec_op, sec_limit
                    )
                    if meets:
                        any_settled_pass = True
                    else:
                        any_fail = True
            if all_pending:
                errors.append(
                    f"Funded pair ({ad_id}, {scope_id}) has only PENDING/missing secondary metric '{sec_metric}'."
                )
            elif any_fail and not any_settled_pass:
                errors.append(
                    f"Funded pair ({ad_id}, {scope_id}) FAILS secondary limit ({sec_metric} {sec_op} {sec_limit}%)."
                )

    if abs((total_alloc + float(unallocated_budget_usd)) - budget) > 0.02:
        errors.append(
            f"Budget reconciliation failed: sum(allocations)={total_alloc} + unallocated={unallocated_budget_usd} != budget={budget}."
        )

    for scope_id, sp in spend_by_scope.items():
        scope = scopes_by_id.get(scope_id)
        if scope and scope.get("max_spend_usd") is not None:
            cap = float(scope["max_spend_usd"])
            if sp > cap + 1e-6:
                errors.append(f"Scope '{scope_id}' spend {sp} exceeds scope cap {cap}.")

    for (scope_id, ad_id), sp in spend_by_scope_ad.items():
        lim = active_limits_by_scope_ad.get((scope_id, ad_id))
        if lim and lim.get("max_spend_usd") is not None:
            cap = float(lim["max_spend_usd"])
            if sp > cap + 1e-6:
                errors.append(
                    f"Ad limit '{lim['limit_id']}' for ({ad_id}, {scope_id}) cap {cap} exceeded by {sp}."
                )

    advisory_notes: list[str] = []
    if unallocated_budget_usd > 0.01:
        for item in allocations:
            scope_obj = item.get("scope") or {}
            sid = scope_obj.get("scope_id")
            aid = item.get("ad_variant_id")
            if not sid or not aid:
                continue
            sc = scopes_by_id.get(sid)
            if not sc or sc.get("eligible") != 1:
                continue
            sc_rem = (float(sc["max_spend_usd"]) - spend_by_scope.get(sid, 0.0)) if sc.get("max_spend_usd") is not None else float(unallocated_budget_usd)
            lim = active_limits_by_scope_ad.get((sid, aid))
            ad_rem = (float(lim["max_spend_usd"]) - spend_by_scope_ad.get((sid, aid), 0.0)) if (lim and lim.get("max_spend_usd") is not None) else float(unallocated_budget_usd)
            room = min(sc_rem, ad_rem, float(unallocated_budget_usd))
            if room > 0.01:
                advisory_notes.append(
                    f"Funded pair ({aid}, {sid}) still has ${round(room, 2)} of unused cap/budget room "
                    f"(allocated ${spend_by_scope_ad.get((sid, aid), 0.0)} vs scope cap ${sc.get('max_spend_usd')}); "
                    "increase allocation up to cap unless a shared cap, block rule, or question constraint forbids it."
                )

        # Also check unfunded qualifying deliveries in open eligible scopes with remaining room
        for (sid, aid), dels in deliveries_by_scope_ad.items():
            if spend_by_scope_ad.get((sid, aid), 0.0) > 0:
                continue
            sc = scopes_by_id.get(sid)
            if not sc or sc.get("eligible") != 1:
                continue
            sc_rem = (float(sc["max_spend_usd"]) - spend_by_scope.get(sid, 0.0)) if sc.get("max_spend_usd") is not None else float(unallocated_budget_usd)
            if sc_rem <= 0.01:
                continue
            lim = active_limits_by_scope_ad.get((sid, aid))
            ad_rem = float(lim["max_spend_usd"]) if (lim and lim.get("max_spend_usd") is not None) else float(unallocated_budget_usd)
            if ad_rem <= 0.01:
                continue
            any_pass = any(
                (sec := secondary_by_delivery.get(d["delivery_id"], {}).get(sec_metric)) is not None
                and sec.get("status") == "confirmed"
                and evaluate_secondary_limit(sec.get("numerator"), sec.get("denominator"), sec_op, sec_limit)[1] is True
                for d in dels
            )
            if any_pass:
                room = min(sc_rem, ad_rem, float(unallocated_budget_usd))
                advisory_notes.append(
                    f"Unfunded qualifying pair ({aid}, {sid}) has ${round(room, 2)} of available scope/ad cap room "
                    f"(scope remaining=${round(sc_rem, 2)}, unallocated=${round(unallocated_budget_usd, 2)}); "
                    "consider funding it unless excluded by a question constraint, shared cap, creative rule, or negative net value."
                )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "advisory_notes": advisory_notes,
        "total_allocated_usd": clean_num(total_alloc),
        "unallocated_budget_usd": clean_num(unallocated_budget_usd),
        "budget_usd": clean_num(budget),
    }


def audit_evidence_refs(
    store: Any,
    as_of: str,
    evidence_refs: list[Any],
    retrieved_ids: set[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Validate evidence source IDs against known IDs, cutoff dates, and retrieved trace IDs."""
    errors: list[str] = []
    warnings: list[str] = []
    for ref in evidence_refs:
        sid = getattr(ref, "source_id", None) if not isinstance(ref, dict) else ref.get("source_id")
        if sid not in store.all_valid_source_ids:
            errors.append(
                f"Unknown evidence source_id '{sid}'. Use exact IDs (case_XX, campaign_XX, scope_XX, "
                "delivery_XX, ad_XX, outcome-report_XX, secondary-report_XX, ad-limit_XX, ab-test_XX, video-segment_XX)."
            )
            continue
        if sid in store.outcome_by_id and store.outcome_by_id[sid]["reported_on"] > as_of:
            errors.append(f"Post-cutoff outcome citation '{sid}' > {as_of}.")
        elif sid in store.secondary_by_id and store.secondary_by_id[sid]["reported_on"] > as_of:
            errors.append(f"Post-cutoff secondary citation '{sid}' > {as_of}.")
        elif sid in store.limit_by_id and store.limit_by_id[sid]["reported_on"] > as_of:
            errors.append(f"Post-cutoff ad_limit citation '{sid}' > {as_of}.")
        elif sid in store.ab_rows_by_comp and all(
            r["reported_on"] > as_of for r in store.ab_rows_by_comp[sid]
        ):
            errors.append(f"Post-cutoff ab_test citation '{sid}' > {as_of}.")
        if retrieved_ids and sid not in retrieved_ids:
            warnings.append(f"Cited source_id '{sid}' was not logged in retrieved tool outputs.")
    return errors, warnings


def audit_comparisons(
    store: Any,
    as_of: str,
    comparisons: list[Any],
    unallocated_budget_usd: float,
) -> list[str]:
    """Validate A/B comparison IDs and proposed-test budget arithmetic consistency."""
    errors: list[str] = []
    unalloc = float(unallocated_budget_usd)
    for comp in comparisons:
        status = getattr(comp, "status", None) if not isinstance(comp, dict) else comp.get("status")
        comp_id = getattr(comp, "comparison_id", None) if not isinstance(comp, dict) else comp.get("comparison_id")
        est_cost = getattr(comp, "estimated_cost_usd", None) if not isinstance(comp, dict) else comp.get("estimated_cost_usd")
        avail_usd = getattr(comp, "available_for_test_usd", None) if not isinstance(comp, dict) else comp.get("available_for_test_usd")
        fits_budget = getattr(comp, "fits_budget", None) if not isinstance(comp, dict) else comp.get("fits_budget")

        if status == "analyzed" and comp_id:
            rows = store.ab_rows_by_comp.get(comp_id)
            if not rows:
                errors.append(f"Unknown comparison_id '{comp_id}'.")
            elif all(r["reported_on"] > as_of for r in rows):
                errors.append(f"Post-cutoff comparison_id '{comp_id}' > {as_of}.")
        if status == "proposed":
            if avail_usd is not None and abs(float(avail_usd) - unalloc) > 0.05:
                errors.append(
                    f"available_for_test_usd ({avail_usd}) != unallocated_budget_usd ({unallocated_budget_usd}). "
                    "Set available_for_test_usd strictly equal to unallocated_budget_usd, NOT budget_usd or brief testing allowance."
                )
            if est_cost is not None and float(est_cost) <= 0:
                errors.append(
                    "estimated_cost_usd must be omitted (null) when the question specifies no positive test price; do not emit 0."
                )
            if est_cost is not None and avail_usd is not None and fits_budget is not None:
                exp_fits = float(avail_usd) + 1e-6 >= float(est_cost)
                if bool(fits_budget) != exp_fits:
                    errors.append(
                        f"fits_budget ({fits_budget}) inconsistent with cost={est_cost}, avail={avail_usd}."
                    )
    return errors
