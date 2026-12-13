"""Main runner for the Marketing Budget Agent, Hybrid Evaluator, and Reports."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import sys
import threading
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.campaign_agent import CampaignAgent
from config import RuntimeConfig, get_config
from csv_writer import write_output_csv
from evaluation.evaluator import CaseEvalResult, HybridEvaluator
from evaluation.report_generator import write_evaluation_md, write_usage_report_md
from llm_client import LLMClient, UsageTracker
from schemas import CampaignPlan
from tools.data_store import MarketingDataStore
from tools.media_inspector import MediaInspector


def _compare_against_sample(
    store: MarketingDataStore, plans: dict[str, CampaignPlan]
) -> dict[str, Any]:
    sample_out_path = store.dataset_dir / "sample_output.csv"
    with sample_out_path.open("r", encoding="utf-8", newline="") as f:
        expected = {r["case_id"]: r for r in csv.DictReader(f)}

    exact_alloc = 0
    exact_unalloc = 0
    total = 0
    mismatches: list[dict[str, Any]] = []

    for cid, exp in expected.items():
        if cid not in plans:
            continue
        total += 1
        got = plans[cid]
        exp_alloc = {
            (a["ad_variant_id"], a["scope"]["scope_id"]): round(float(a["allocation_usd"]), 2)
            for a in json.loads(exp["allocations_json"])
        }
        got_alloc = {
            (a.ad_variant_id, a.scope.scope_id): round(float(a.allocation_usd), 2)
            for a in got.allocations_json
        }
        exp_unalloc = round(float(exp["unallocated_budget_usd"]), 2)
        got_unalloc = round(float(got.unallocated_budget_usd), 2)

        if exp_alloc == got_alloc:
            exact_alloc += 1
        else:
            mismatches.append({"case_id": cid, "expected_alloc": exp_alloc, "got_alloc": got_alloc})
        if abs(exp_unalloc - got_unalloc) < 0.02:
            exact_unalloc += 1

    return {
        "total": total,
        "exact_alloc_match": exact_alloc,
        "exact_unalloc_match": exact_unalloc,
        "mismatches": mismatches,
    }


def _load_existing_traces(trace_file: Path) -> tuple[dict[str, CampaignPlan], dict[str, dict[str, Any]]]:
    plans: dict[str, CampaignPlan] = {}
    traces: dict[str, dict[str, Any]] = {}
    if not trace_file.exists():
        return plans, traces
    with trace_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tr = json.loads(line)
            cid = tr["case_id"]
            if "output" in tr:
                plans[cid] = CampaignPlan.model_validate(tr["output"])
                traces[cid] = tr
    return plans, traces


def run_pipeline(
    cfg: RuntimeConfig,
    mode: str = "scored",
    limit: int | None = None,
    resume: bool = False,
    skip_llm_judge: bool = False,
) -> None:
    store = MarketingDataStore(cfg.dataset_dir)
    requests = store.scored_requests if mode == "scored" else store.sample_requests
    if limit is not None:
        requests = requests[:limit]

    cfg.traces_dir.mkdir(parents=True, exist_ok=True)
    cfg.eval_dir.mkdir(parents=True, exist_ok=True)
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)

    trace_file = cfg.traces_dir / f"{mode}_traces.jsonl"
    usage_file = cfg.traces_dir / f"{mode}_usage.jsonl"
    out_csv = cfg.output_csv_path if mode == "scored" else (CODE_DIR / "sample_run_output.csv")
    eval_md = cfg.eval_dir / ("evaluation.md" if mode == "scored" else "sample_evaluation.md")
    usage_md = cfg.eval_dir / ("usage_report.md" if mode == "scored" else "sample_usage_report.md")

    if not resume:
        trace_file.write_text("", encoding="utf-8")
        usage_file.write_text("", encoding="utf-8")

    tracker = UsageTracker(log_path=usage_file)
    llm = LLMClient(cfg, tracker)
    media_inspector = MediaInspector(cfg.dataset_dir, cfg.cache_dir, llm)
    agent = CampaignAgent(cfg, store, llm, media_inspector)
    evaluator = HybridEvaluator(store, llm=None if skip_llm_judge else llm)

    plans_by_id: dict[str, CampaignPlan] = {}
    traces_by_id: dict[str, dict[str, Any]] = {}
    if resume:
        plans_by_id, traces_by_id = _load_existing_traces(trace_file)
        if usage_file.exists():
            with usage_file.open("r", encoding="utf-8") as uf:
                for line in uf:
                    line = line.strip()
                    if line:
                        tracker.load_record(json.loads(line))
        print(f"Resuming: loaded {len(plans_by_id)} completed cases from {trace_file}")

    pending_reqs = [r for r in requests if r["case_id"] not in plans_by_id]
    write_lock = threading.Lock()

    def process_one(req: dict[str, Any]) -> tuple[str, CampaignPlan, dict[str, Any]]:
        last_err: Exception | None = None
        for attempt in range(2):
            try:
                plan, trace = agent.run_case(req)
                with write_lock:
                    with trace_file.open("a", encoding="utf-8", newline="\n") as tf:
                        tf.write(json.dumps(trace, ensure_ascii=False) + "\n")
                return req["case_id"], plan, trace
            except Exception as exc:
                last_err = exc
                if "PerDay" in str(exc):
                    raise
        assert last_err is not None
        raise last_err

    if pending_reqs:
        print(
            f"Running {len(pending_reqs)} {mode} requests using {cfg.provider}/{cfg.llm_model_pool} "
            f"(VLM={cfg.vlm_model}, eval={cfg.eval_model}, concurrency={cfg.concurrency})..."
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
            futs = [pool.submit(process_one, r) for r in pending_reqs]
            done_cnt = 0
            for fut in concurrent.futures.as_completed(futs):
                cid, plan, trace = fut.result()
                plans_by_id[cid] = plan
                traces_by_id[cid] = trace
                done_cnt += 1
                if done_cnt % 10 == 0 or done_cnt == len(pending_reqs):
                    print(f"  Completed {done_cnt}/{len(pending_reqs)} requests (last={cid})")

    # Write CSV in exact request order
    ordered_plans = [plans_by_id[r["case_id"]] for r in requests if r["case_id"] in plans_by_id]
    written = write_output_csv(out_csv, ordered_plans)
    print(f"Wrote {written} rows to {out_csv}")

    # Evaluate all cases (deterministic + batched optional LLM judge)
    print(f"Running evaluator on {len(ordered_plans)} cases (llm_judge={not skip_llm_judge}, batch={cfg.eval_batch_size})...")
    reqs_to_eval = [r for r in requests if r["case_id"] in plans_by_id]
    eval_items = [
        (r, plans_by_id[r["case_id"]], traces_by_id.get(r["case_id"])) for r in reqs_to_eval
    ]
    if skip_llm_judge:
        eval_results = [
            evaluator.evaluate_case(req, plan, trace, use_llm_judge=False)
            for req, plan, trace in eval_items
        ]
    else:
        bsize = max(1, cfg.eval_batch_size)
        batches = [eval_items[i : i + bsize] for i in range(0, len(eval_items), bsize)]
        eval_map: dict[str, CaseEvalResult] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
            futs = [pool.submit(evaluator.evaluate_batch, batch, True) for batch in batches]
            for fut in concurrent.futures.as_completed(futs):
                for res in fut.result():
                    eval_map[res.case_id] = res
        eval_results = [eval_map[r["case_id"]] for r in reqs_to_eval]

    sample_comp = _compare_against_sample(store, plans_by_id) if mode == "sample" else None
    write_evaluation_md(eval_md, eval_results, sample_comparison=sample_comp)
    print(f"Wrote evaluation report to {eval_md}")

    usage_summary = tracker.summary(num_requests=len(ordered_plans))
    write_usage_report_md(usage_md, usage_summary)
    print(f"Wrote usage report to {usage_md}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Marketing Budget Agent & Evaluator.")
    parser.add_argument("--mode", choices=["scored", "sample"], default="scored")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of requests for testing.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing traces JSONL.")
    parser.add_argument("--skip-llm-judge", action="store_true", help="Run deterministic checks only during eval.")
    parser.add_argument("--provider", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--vlm-model", type=str, default=None)
    parser.add_argument("--eval-model", type=str, default=None)
    parser.add_argument("--concurrency", type=int, default=None)
    args = parser.parse_args()

    cfg = get_config(
        provider=args.provider,
        llm_model=args.model,
        vlm_model=args.vlm_model,
        eval_model=args.eval_model,
        concurrency=args.concurrency,
    )
    run_pipeline(
        cfg=cfg,
        mode=args.mode,
        limit=args.limit,
        resume=args.resume,
        skip_llm_judge=args.skip_llm_judge,
    )


if __name__ == "__main__":
    main()
