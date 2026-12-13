"""Unit tests for temporal cutoffs, data loading, and carousel/segment formatting."""

from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import DATASET_DIR
from tools.data_store import MarketingDataStore, format_ms_range


def test_format_ms_range():
    assert format_ms_range(3000, 4000) == "00:03–00:04"
    assert format_ms_range(4000, 7800) == "00:04–00:07.8"
    assert format_ms_range(0, 3000) == "00:00–00:03"


def test_dataset_counts_and_requests():
    store = MarketingDataStore(DATASET_DIR)
    assert len(store.scored_requests) == 500
    assert len(store.sample_requests) == 37
    assert len(store.briefs_by_campaign) == 30


def test_outcome_cutoff_prevents_future_leakage():
    store = MarketingDataStore(DATASET_DIR)
    # case_58 has as_of=2026-08-28; delivery_698 settles on 2026-09-01
    out_at_cutoff = store.get_latest_outcome_reports("delivery_698", "2026-08-28")
    ev = out_at_cutoff["verified_first_sandbox_campaign_published"]
    assert ev["count"] is None
    assert ev["status"] == "pending"
    assert ev["settles_on"] == "2026-09-01"

    # After 2026-09-01, the reconciled count is visible
    out_after = store.get_latest_outcome_reports("delivery_698", "2026-09-01")
    ev_after = out_after["verified_first_sandbox_campaign_published"]
    assert ev_after["count"] == 17
    assert ev_after["status"] == "confirmed"


def test_ad_limits_separates_active_and_future():
    store = MarketingDataStore(DATASET_DIR)
    # case_82 has as_of=2026-10-06; ad-limit_492 is reported 2026-10-06 but effective 2026-10-10
    lims = store.get_ad_limits_for_scope_ad("scope_1381", "ad_135", "2026-10-06")
    assert lims["active_limit"] is not None
    assert lims["active_limit"]["limit_id"] == "ad-limit_490"
    assert lims["active_limit"]["max_spend_usd"] == 72.0
    assert len(lims["upcoming_limits"]) == 1
    assert lims["upcoming_limits"][0]["limit_id"] == "ad-limit_492"


def test_carousel_media_paths_split_cleanly():
    store = MarketingDataStore(DATASET_DIR)
    ad = store.ads_by_id["ad_103"]
    assert len(ad["media_paths"]) == 3
    for rel in ad["media_paths"]:
        assert (DATASET_DIR / rel).exists()
