"""Strict UTF-8 LF CSV writer matching the required output.csv contract."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

from schemas import CampaignPlan

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def write_output_csv(path: Path, plans: Iterable[CampaignPlan]) -> int:
    """Write validated CampaignPlan records to UTF-8 CSV with LF line endings."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=OUTPUT_COLUMNS,
            lineterminator="\n",
            quoting=csv.QUOTE_MINIMAL,
        )
        writer.writeheader()
        for plan in plans:
            writer.writerow(plan.to_csv_row())
            count += 1
    return count
