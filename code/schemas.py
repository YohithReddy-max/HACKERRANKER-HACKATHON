"""Pydantic schemas enforcing the output.csv JSON contract."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


def clean_num(val: float | int | None) -> float | int | None:
    """Convert whole-number floats like 15.0 to int 15 for clean JSON output."""
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val
    rounded = round(float(val), 2)
    if abs(rounded - round(rounded)) < 1e-9:
        return int(round(rounded))
    return rounded


class ScopeRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scope_id: str


class AllocationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float | int = Field(ge=0)


class PrimaryMetric(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    value: float | int | None
    unit: str
    status: MetricStatus


class SecondaryMetric(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    value: float | int | None
    unit: str
    status: MetricStatus
    operator: Literal["<=", ">="]
    limit: float | int
    meets_limit: bool | None
    numerator: int | None = None
    denominator: int | None = None


class DecisionMetricItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ad_variant_id: str
    scope: ScopeRef
    spend_usd: float | int | None = None
    qualifying_outcomes: int | None = None
    primary: PrimaryMetric
    secondary: SecondaryMetric


class CreativeRecommendationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ad_variant_id: str | None = None
    element: str
    proposed_change: str
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None


class ComparisonItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["analyzed", "proposed"]
    comparison_id: str | None = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | int | None = None
    available_for_test_usd: float | int | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None


class EvidenceRefItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_id: str
    detail: str


class CampaignPlan(BaseModel):
    """Complete structured decision output for a single marketing request row."""

    model_config = ConfigDict(extra="forbid")
    case_id: str
    allocations_json: list[AllocationItem]
    unallocated_budget_usd: float | int = Field(ge=0)
    decision_metrics_json: list[DecisionMetricItem]
    creative_recommendations_json: list[CreativeRecommendationItem] = Field(default_factory=list)
    comparisons_json: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs_json: list[EvidenceRefItem] = Field(default_factory=list)
    rationale: str

    def to_csv_row(self) -> dict[str, str]:
        """Serialize into the exact compact JSON CSV columns required by output.csv."""
        import json

        def dump_list(items: list[BaseModel]) -> str:
            raw = [item.model_dump(exclude_none=False) for item in items]
            # Strip optional null keys that should stay absent when unset unless explicitly meaningful
            cleaned = []
            for obj in raw:
                cleaned_obj = {}
                for k, v in obj.items():
                    if (v is None or v == "") and k in {
                        "reference",
                        "reason",
                        "source_id",
                        "finding",
                        "decision_rule",
                        "estimated_cost_usd",
                        "available_for_test_usd",
                        "fits_budget",
                        "fits_deadline",
                        "numerator",
                        "denominator",
                        "spend_usd",
                        "qualifying_outcomes",
                    }:
                        continue
                    cleaned_obj[k] = v
                cleaned.append(cleaned_obj)
            return json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))

        unalloc = clean_num(self.unallocated_budget_usd)
        return {
            "case_id": self.case_id,
            "allocations_json": dump_list(self.allocations_json),
            "unallocated_budget_usd": str(unalloc),
            "decision_metrics_json": dump_list(self.decision_metrics_json),
            "creative_recommendations_json": dump_list(self.creative_recommendations_json),
            "comparisons_json": dump_list(self.comparisons_json),
            "evidence_refs_json": dump_list(self.evidence_refs_json),
            "rationale": " ".join(self.rationale.split()),
        }
