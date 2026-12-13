"""Read-only dataset repository with strict as_of temporal cutoff enforcement."""

from __future__ import annotations

import csv
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any


def format_ms_range(start_ms: int, end_ms: int) -> str:
    """Format millisecond bounds as MM:SS–MM:SS (preserving fractional seconds when non-integer)."""
    def fmt_one(ms: int) -> str:
        total_sec = ms / 1000.0
        mins = int(total_sec // 60)
        rem = total_sec - mins * 60
        if abs(rem - round(rem)) < 1e-6:
            return f"{mins:02d}:{int(round(rem)):02d}"
        # Keep minimal decimal like 07.8
        sec_str = f"{rem:04.1f}"
        if rem < 10:
            sec_str = f"0{rem:.1f}"
        return f"{mins:02d}:{sec_str}"

    return f"{fmt_one(start_ms)}–{fmt_one(end_ms)}"


class MarketingDataStore:
    """Thread-safe read-only loader over all campaign briefs, CSVs, and SQLite tables."""

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.briefs_by_campaign = self._load_campaign_briefs()
        self.scored_requests = self._load_csv("marketing_requests.csv")
        self.sample_requests = self._load_csv("sample_marketing_requests.csv")
        self.requests_by_id: dict[str, dict[str, Any]] = {
            r["case_id"]: r for r in (self.scored_requests + self.sample_requests)
        }

        self.ads_by_id: dict[str, dict[str, Any]] = {}
        self.ads_by_campaign: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self._query_sqlite("ads.sqlite", "SELECT * FROM ads"):
            media_paths = [p.strip() for p in (row.get("media_path") or "").splitlines() if p.strip()]
            row["media_paths"] = media_paths
            self.ads_by_id[row["ad_id"]] = row
            self.ads_by_campaign[row["campaign_id"]].append(row)

        self.scope_by_id: dict[str, dict[str, Any]] = {}
        self.scopes_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self._query_sqlite("case_scopes.sqlite", "SELECT * FROM case_scopes"):
            self.scope_by_id[row["scope_id"]] = row
            if row.get("case_id"):
                self.scopes_by_case[row["case_id"]].append(row)

        self.delivery_by_id: dict[str, dict[str, Any]] = {}
        self.deliveries_by_scope: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self._query_sqlite("delivery_report.sqlite", "SELECT * FROM delivery_report"):
            self.delivery_by_id[row["delivery_id"]] = row
            self.deliveries_by_scope[row["scope_id"]].append(row)

        self.outcomes_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.outcome_by_id: dict[str, dict[str, Any]] = {}
        for row in self._query_sqlite("outcome_reports.sqlite", "SELECT * FROM outcome_reports"):
            self.outcome_by_id[row["report_id"]] = row
            self.outcomes_by_delivery[row["delivery_id"]].append(row)

        self.secondary_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.secondary_by_id: dict[str, dict[str, Any]] = {}
        for row in self._query_sqlite("secondary_reports.sqlite", "SELECT * FROM secondary_reports"):
            self.secondary_by_id[row["report_id"]] = row
            self.secondary_by_delivery[row["delivery_id"]].append(row)

        self.limits_by_scope_ad: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self.limits_by_scope: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.limit_by_id: dict[str, dict[str, Any]] = {}
        for row in self._query_sqlite("ad_limits.sqlite", "SELECT * FROM ad_limits"):
            self.limit_by_id[row["limit_id"]] = row
            self.limits_by_scope_ad[(row["scope_id"], row["ad_id"])].append(row)
            self.limits_by_scope[row["scope_id"]].append(row)

        self.ab_rows_by_comp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.ab_comps_by_delivery: dict[str, set[str]] = defaultdict(set)
        for row in self._query_sqlite("ab_tests.sqlite", "SELECT * FROM ab_tests"):
            self.ab_rows_by_comp[row["comparison_id"]].append(row)
            self.ab_comps_by_delivery[row["delivery_id"]].add(row["comparison_id"])

        self.vsm_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.vsm_by_id: dict[str, dict[str, Any]] = {}
        for row in self._query_sqlite("video_segment_metrics.sqlite", "SELECT * FROM video_segment_metrics"):
            self.vsm_by_id[row["segment_report_id"]] = row
            self.vsm_by_delivery[row["delivery_id"]].append(row)

        # Build set of all valid source IDs for citation checks
        self.all_valid_source_ids: set[str] = (
            set(self.requests_by_id.keys())
            | set(self.briefs_by_campaign.keys())
            | set(self.ads_by_id.keys())
            | set(self.scope_by_id.keys())
            | set(self.delivery_by_id.keys())
            | set(self.outcome_by_id.keys())
            | set(self.secondary_by_id.keys())
            | set(self.limit_by_id.keys())
            | set(self.ab_rows_by_comp.keys())
            | set(self.vsm_by_id.keys())
        )

    def _load_csv(self, filename: str) -> list[dict[str, Any]]:
        path = self.dataset_dir / filename
        with path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def _query_sqlite(self, db_name: str, sql: str) -> list[dict[str, Any]]:
        db_path = self.dataset_dir / db_name
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in conn.execute(sql).fetchall()]
        finally:
            conn.close()

    def _load_campaign_briefs(self) -> dict[str, dict[str, str]]:
        briefs: dict[str, dict[str, str]] = {}
        brief_dir = self.dataset_dir / "campaign_briefs"
        for md_path in sorted(brief_dir.glob("*.md")):
            text = md_path.read_text(encoding="utf-8")
            m = re.search(r"`(campaign_\d+)`", text)
            if m:
                briefs[m.group(1)] = {
                    "campaign_id": m.group(1),
                    "file": md_path.name,
                    "content": text,
                }
        return briefs

    def get_campaign_brief(self, campaign_id: str) -> dict[str, str]:
        """Return the markdown brief for a campaign_id."""
        return self.briefs_by_campaign.get(
            campaign_id, {"campaign_id": campaign_id, "file": "", "content": ""}
        )

    def get_case_scopes(self, case_id: str) -> list[dict[str, Any]]:
        """Return all scopes belonging to case_id sorted deterministically."""
        return sorted(self.scopes_by_case.get(case_id, []), key=lambda s: s["scope_id"])

    def get_latest_outcome_reports(
        self, delivery_id: str, as_of: str
    ) -> dict[str, dict[str, Any]]:
        """Return the latest report per event with reported_on <= as_of."""
        candidates = [
            r
            for r in self.outcomes_by_delivery.get(delivery_id, [])
            if r["reported_on"] <= as_of
        ]
        by_event: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in candidates:
            by_event[r["event"]].append(r)

        latest: dict[str, dict[str, Any]] = {}
        for event, rows in by_event.items():
            rows_sorted = sorted(
                rows, key=lambda x: (x["reported_on"], x["report_id"]), reverse=True
            )
            chosen = dict(rows_sorted[0])
            # Determine status
            mdef = (chosen.get("measurement_definition") or "").lower()
            if chosen["count"] is None:
                chosen["status"] = "pending"
            elif any(tok in mdef for tok in ("partial export", "incomplete", "partial window")):
                chosen["status"] = "partial_window"
            else:
                chosen["status"] = "confirmed"
            latest[event] = chosen
        return latest

    def get_latest_secondary_reports(
        self, delivery_id: str, as_of: str
    ) -> dict[str, dict[str, Any]]:
        """Return the latest secondary report per metric with reported_on <= as_of."""
        candidates = [
            r
            for r in self.secondary_by_delivery.get(delivery_id, [])
            if r["reported_on"] <= as_of
        ]
        by_metric: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in candidates:
            by_metric[r["metric"]].append(r)

        latest: dict[str, dict[str, Any]] = {}
        for metric, rows in by_metric.items():
            rows_sorted = sorted(
                rows, key=lambda x: (x["reported_on"], x["report_id"]), reverse=True
            )
            chosen = dict(rows_sorted[0])
            num = chosen["numerator"]
            den = chosen["denominator"]
            if num is None:
                chosen["status"] = "pending"
                chosen["rate_pct"] = None
            elif den is None or den == 0:
                chosen["status"] = "unavailable"
                chosen["rate_pct"] = None
            else:
                chosen["status"] = "confirmed"
                chosen["rate_pct"] = round((num / den) * 100.0, 2)
            latest[metric] = chosen
        return latest

    def get_ad_limits_for_scope_ad(
        self, scope_id: str, ad_id: str, as_of: str
    ) -> dict[str, Any]:
        """Return active limits (reported_on <= as_of and effective_on <= as_of) and upcoming limits."""
        all_rows = [
            r
            for r in self.limits_by_scope_ad.get((scope_id, ad_id), [])
            if r["reported_on"] <= as_of
        ]
        active_rows = sorted(
            [r for r in all_rows if r["effective_on"] <= as_of],
            key=lambda x: (x["effective_on"], x["reported_on"], x["limit_id"]),
            reverse=True,
        )
        future_rows = sorted(
            [r for r in all_rows if r["effective_on"] > as_of],
            key=lambda x: (x["effective_on"], x["reported_on"], x["limit_id"]),
        )
        return {
            "active_limit": dict(active_rows[0]) if active_rows else None,
            "all_active_history": [dict(r) for r in active_rows],
            "upcoming_limits": [dict(r) for r in future_rows],
        }

    def get_deliveries_for_scope(self, scope_id: str, as_of: str) -> list[dict[str, Any]]:
        """Return all deliveries for a scope with delivery_date <= as_of."""
        return sorted(
            [
                dict(d)
                for d in self.deliveries_by_scope.get(scope_id, [])
                if d["delivery_date"] <= as_of
            ],
            key=lambda d: d["delivery_id"],
        )

    def get_delivery_details(
        self, delivery_id: str, as_of: str
    ) -> dict[str, Any] | None:
        """Return full delivery, scope, ad metadata, outcome reports, secondary reports, and video segments as of cutoff."""
        d = self.delivery_by_id.get(delivery_id)
        if not d or d["delivery_date"] > as_of:
            return None
        scope = self.scope_by_id.get(d["scope_id"], {})
        ad = self.ads_by_id.get(d["ad_id"], {})
        outcomes = self.get_latest_outcome_reports(delivery_id, as_of)
        secondaries = self.get_latest_secondary_reports(delivery_id, as_of)
        vsm = self.get_video_segments(delivery_id, as_of)
        limits = self.get_ad_limits_for_scope_ad(d["scope_id"], d["ad_id"], as_of)
        return {
            "delivery": dict(d),
            "scope": dict(scope) if scope else None,
            "ad": {
                "ad_id": ad.get("ad_id"),
                "campaign_id": ad.get("campaign_id"),
                "ad_source": ad.get("ad_source"),
                "brand": ad.get("brand"),
                "ad_copy": ad.get("ad_copy"),
                "cta": ad.get("cta"),
                "media_paths": ad.get("media_paths", []),
            }
            if ad
            else None,
            "outcome_reports": outcomes,
            "secondary_reports": secondaries,
            "ad_limits": limits,
            "video_segments": vsm,
        }

    def get_video_segments(self, delivery_id: str, as_of: str) -> list[dict[str, Any]]:
        """Return video segment metrics with reported_on <= as_of."""
        rows = [
            r
            for r in self.vsm_by_delivery.get(delivery_id, [])
            if r["reported_on"] <= as_of
        ]
        rows.sort(key=lambda x: (x["segment_start_ms"], x["segment_end_ms"]))
        result = []
        for r in rows:
            item = dict(r)
            item["timestamp_range"] = format_ms_range(
                r["segment_start_ms"], r["segment_end_ms"]
            )
            starts = r["playbacks_at_start"]
            ends = r["playbacks_at_end"]
            clicks = r["cta_clicks"]
            item["completion_rate_pct"] = (
                round((ends / starts) * 100.0, 2) if starts > 0 else None
            )
            item["cta_clicks_per_100_starts"] = (
                round((clicks / starts) * 100.0, 2)
                if (starts > 0 and clicks is not None)
                else None
            )
            result.append(item)
        return result

    def get_ab_tests_for_case(self, case_id: str, as_of: str) -> list[dict[str, Any]]:
        """Return all A/B comparisons linked to case_id's scopes with reported_on <= as_of."""
        comp_ids: set[str] = set()
        for scope in self.get_case_scopes(case_id):
            for d in self.get_deliveries_for_scope(scope["scope_id"], as_of):
                comp_ids.update(self.ab_comps_by_delivery.get(d["delivery_id"], set()))

        results = []
        for comp_id in sorted(comp_ids):
            rows = [
                r
                for r in self.ab_rows_by_comp.get(comp_id, [])
                if r["reported_on"] <= as_of
            ]
            if not rows:
                continue
            arms_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in rows:
                arms_map[r["arm_id"]].append(r)

            arms_detail = []
            for arm_id in sorted(arms_map.keys()):
                arm_rows = sorted(arms_map[arm_id], key=lambda x: x["delivery_id"])
                deliveries_detail = []
                for ar in arm_rows:
                    det = self.get_delivery_details(ar["delivery_id"], as_of)
                    deliveries_detail.append(
                        {
                            "delivery_id": ar["delivery_id"],
                            "assignment_method": ar["assignment_method"],
                            "changed_element": ar["changed_element"],
                            "held_fixed": ar["held_fixed"],
                            "reported_on": ar["reported_on"],
                            "delivery_details": det,
                        }
                    )
                arms_detail.append({"arm_id": arm_id, "deliveries": deliveries_detail})

            results.append(
                {
                    "comparison_id": comp_id,
                    "reported_on": rows[0]["reported_on"],
                    "arms": arms_detail,
                }
            )
        return results

    def get_ads_for_campaign(self, campaign_id: str) -> list[dict[str, Any]]:
        """Return all campaign and peer ads associated with campaign_id."""
        ads = self.ads_by_campaign.get(campaign_id, [])
        return sorted(
            [
                {
                    "ad_id": a["ad_id"],
                    "campaign_id": a["campaign_id"],
                    "ad_source": a["ad_source"],
                    "brand": a["brand"],
                    "ad_copy": a["ad_copy"],
                    "cta": a["cta"],
                    "media_paths": a["media_paths"],
                }
                for a in ads
            ],
            key=lambda x: (0 if x["ad_source"] == "campaign" else 1, x["ad_id"]),
        )
