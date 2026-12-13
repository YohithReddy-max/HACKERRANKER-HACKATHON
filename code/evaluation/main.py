"""Standalone CLI to evaluate an existing output.csv and scored traces JSONL."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import get_config
from evaluation.evaluator import HybridEvaluator
from evaluation.report_generator import write_evaluation_md
from llm_client import LLMClient, UsageTracker
from schemas import CampaignPlan
from tools.data_store import MarketingDataStore


def load_plans_from_csv(csv_path: Path) -> dict[str, CampaignPlan]:
    plans: dict[str, CampaignPlan] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            plans[row["case_id"]] = CampaignPlan(
                case_id=row["case_id"],
                allocations_json=json.loads(row["allocations_json"]),
                unallocated_budget_usd=float(row["unallocated_budget_usd"]),
                decision_metrics_json=json.loads(row["decision_metrics_json"]),
                creative_recommendations_json=json.loads(row["creative_recommendations_json"]),
                comparisons_json=json.loads(row["comparisons_json"]),
                evidence_refs_json=json.loads(row["evidence_refs_json"]),
                rationale=row["rationale"],
            )
    return plans


def load_traces(traces_path: Path) -> dict[str, dict]:
    traces: dict[str, dict] = {}
    if not traces_path.exists():
        return traces
    with traces_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            traces[obj["case_id"]] = obj
    return traces


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone evaluation over output.csv and traces.")
    parser.add_argument("--mode", choices=["scored", "sample"], default="scored")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--traces", type=Path, default=None)
    parser.add_argument("--skip-llm-judge", action="store_true")
    parser.add_argument("--provider", type=str, default=None)
    parser.add_argument("--eval-model", type=str, default=None)
    args = parser.parse_args()

    cfg = get_config(provider=args.provider, eval_model=args.eval_model)
    store = MarketingDataStore(cfg.dataset_dir)
    requests = store.scored_requests if args.mode == "scored" else store.sample_requests

    csv_path = args.output or (cfg.output_csv_path if args.mode == "scored" else CODE_DIR / "sample_run_output.csv")
    traces_path = args.traces or (cfg.traces_dir / f"{args.mode}_traces.jsonl")
    plans = load_plans_from_csv(csv_path)
    traces = load_traces(traces_path)

    tracker = UsageTracker()
    llm = None if args.skip_llm_judge else LLMClient(cfg, tracker)
    evaluator = HybridEvaluator(store=store, llm=llm)

    results = []
    for req in requests:
        cid = req["case_id"]
        if cid not in plans:
            continue
        results.append(
            evaluator.evaluate_case(
                request=req,
                plan=plans[cid],
                trace=traces.get(cid),
                use_llm_judge=not args.skip_llm_judge,
            )
        )

    out_md = cfg.eval_dir / ("evaluation.md" if args.mode == "scored" else "sample_evaluation.md")
    write_evaluation_md(out_md, results)
    print(f"Evaluated {len(results)} cases -> {out_md}")


if __name__ == "__main__":
    main()
