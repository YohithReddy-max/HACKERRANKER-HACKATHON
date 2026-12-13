# Marketing Budget Allocation Agent & Hybrid Evaluator

Solution for the **Are the Campaigns Working?** marketing budget decision task ([problem statement](./problem_statement.md)).

Given a client request date (`as_of`), budget, target objective (`cost_per_outcome`, `max_confirmed_outcomes`, or `net_value`), and a secondary guardrail (e.g., max return rate or uninstall rate), the agent pulls only evidence available on or before `as_of`, inspects creative assets when copy or visuals affect eligibility, checks A/B comparisons and follow-up test feasibility, and outputs a JSON campaign plan in `output.csv`.

## How It Works

I kept the LLM/VLM focused on creative inspection, qualitative A/B interpretation, and rationale writing, while pushing all date cutoffs, rate calculations, and budget caps into deterministic Python modules:

- **Cutoff-filtered data layer (`code/tools/data_store.py`)**: Reads the 30 campaign briefs, CSV requests, and 8 SQLite tables (`ads`, `case_scopes`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ad_limits`, `ab_tests`, `video_segment_metrics`) in read-only mode. Filters deliveries, outcome snapshots, secondary metrics, and active spend limits strictly against `reported_on <= as_of` and `effective_on <= as_of`.
- **Deterministic metrics and audit checks (`code/tools/metrics_engine.py`, `code/tools/agent_tools.py`)**: Computes primary metrics, secondary pass/fail rates, stress tests (`simulate_additional_failure`, `max_tolerable_failures`), block/reservation projections (`project_block_booking`, `compute_net_value`), delivery pooling, and constraint validation. Shared invariant checks (`audit_evidence_refs`, `audit_comparisons`, `verify_plan_constraints`) run both inside the agent's post-loop repair step and inside the evaluator.
- **Multimodal creative inspection (`code/tools/media_inspector.py`)**: Inspects `.jpg` stills, multi-image carousels, and `.mp4` video ads alongside ad copy and CTAs, caching baseline inspections in `code/.cache/` and running targeted frame/copy checks when a request depends on visual details or timestamps.
- **Tool-calling agent (`code/agent/campaign_agent.py`)**: Pre-loads the case brief, scopes, A/B tests, and video segment metrics, runs a bounded tool loop with Pydantic schema enforcement (`CampaignPlan`), and triggers targeted repair if any allocation, citation ID, or proposed-test budget field fails verification.
- **Whole-agent evaluation (`code/evaluation/evaluator.py`)**: Combines deterministic checks (tool coverage, `as_of` cutoff compliance, valid `source_id` citations, caps, budget balance, test-budget math) with batched LLM-as-judge audits across Evidence, Reasoning, and Decision.

## Repository Layout

```text
.
├── code/
│   ├── agent/          # System prompt, tool loop, post-verification repair
│   ├── evaluation/     # Hybrid evaluator, evaluation.md, usage_report.md
│   ├── tests/          # Unit and mock end-to-end tests (10 tests)
│   ├── tools/          # Read-only SQLite store, metrics calculators, VLM inspector
│   ├── config.py       # Runtime config and model pricing table
│   ├── csv_writer.py   # Compact single-line JSON CSV writer (UTF-8 LF)
│   ├── llm_client.py   # Multi-provider client, rate limiter, usage tracker
│   ├── main.py         # End-to-end runner (--mode sample / scored)
│   └── schemas.py      # Strict Pydantic v2 schemas
├── dataset/            # Briefs, SQLite DBs, media assets, sample & scored requests
├── AGENTS.md           # Agent workflow notes
├── SUBMISSION.md       # Packaging rules
└── problem_statement.md
```

## Setup and Usage

Requires Python 3.11+ and a Gemini, OpenAI, or Anthropic API key.

```bash
pip install -r code/requirements.txt
cp code/.env.example code/.env
# Add your API key in code/.env (for example GEMINI_API_KEY)
```

Run the 37-case sample validation:

```bash
python code/main.py --mode sample
```

Run all 500 scored requests, generate `output.csv`, and write evaluation reports:

```bash
python code/main.py --mode scored
```

Run the test suite (no API key required):

```bash
python code/tests/run_all.py
```

Run standalone evaluation on existing predictions and traces:

```bash
python code/evaluation/main.py --mode scored --output output.csv --traces code/traces/scored_traces.jsonl
```

## Latest Run Results

- **Unit & integration suite (`code/tests/run_all.py`):** 10 / 10 passed (includes all 37 `dataset/sample_output.csv` checks and mock end-to-end pipeline).
- **Scored evaluation (`code/evaluation/evaluation.md`):** 500 / 500 `PASS` (`0` warnings, `0` failures) across Evidence, Reasoning, and Decision.
- **Model usage (`code/evaluation/usage_report.md`):** 1,466 total calls, 11,888,932 total tokens across Gemini Flash-Lite / Flash models (~$5.49 estimated API cost, ~$0.011 per request).

Note: Outputs may vary slightly in free-text rationale wording across runs due to LLM sampling (`temperature=0.1`), while numerical allocations, cutoff filtering, secondary limits, and budget totals are computed deterministically.
