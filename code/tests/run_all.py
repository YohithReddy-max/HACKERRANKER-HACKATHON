"""Zero-dependency test runner executing all tests under code/tests/."""

from __future__ import annotations

import pathlib
import sys
import tempfile

TESTS_DIR = pathlib.Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import test_agent_mock
import test_data_store
import test_evaluator
import test_metrics_and_schema


def main() -> None:
    tests = [
        ("test_format_ms_range", test_data_store.test_format_ms_range),
        ("test_dataset_counts_and_requests", test_data_store.test_dataset_counts_and_requests),
        ("test_outcome_cutoff_prevents_future_leakage", test_data_store.test_outcome_cutoff_prevents_future_leakage),
        ("test_ad_limits_separates_active_and_future", test_data_store.test_ad_limits_separates_active_and_future),
        ("test_carousel_media_paths_split_cleanly", test_data_store.test_carousel_media_paths_split_cleanly),
        ("test_metric_calculators", test_metrics_and_schema.test_metric_calculators),
        ("test_all_37_sample_outputs_pass_schema_and_evaluator", test_metrics_and_schema.test_all_37_sample_outputs_pass_schema_and_evaluator),
        ("test_evaluator_catches_bad_budget_and_missing_trace", test_evaluator.test_evaluator_catches_bad_budget_and_missing_trace),
        ("test_evaluator_catches_comparison_budget_inconsistencies", test_evaluator.test_evaluator_catches_comparison_budget_inconsistencies),
        ("test_end_to_end_pipeline_with_mock_llm", lambda: test_agent_mock.test_end_to_end_pipeline_with_mock_llm(pathlib.Path(tempfile.mkdtemp()))),
    ]
    for name, fn in tests:
        fn()
        print(f"PASS: {name}")
    print(f"\nAll {len(tests)} tests passed.")


if __name__ == "__main__":
    main()
