# Marketing Budget Allocation Agent & Hybrid Evaluator

## Overview

This directory (`code/`) implements an end-to-end multimodal LLM/VLM tool-using agent and hybrid evaluator for the HackerRank Orchestrate December 2026 challenge (*Are the Campaigns Working?*).

### Architecture

1. **Temporal Evidence Layer (`tools/data_store.py`)**
   - Loads `dataset/campaign_briefs/*.md`, `dataset/*.csv`, and all 8 SQLite databases (`ads.sqlite`, `case_scopes.sqlite`, `delivery_report.sqlite`, `outcome_reports.sqlite`, `secondary_reports.sqlite`, `ad_limits.sqlite`, `ab_tests.sqlite`, `video_segment_metrics.sqlite`) in read-only mode.
   - Enforces `as_of` cutoff filtering across deliveries (`delivery_date <= as_of`), reports (`reported_on <= as_of`, selecting latest snapshot per delivery/event or delivery/metric), ad spend limits (`reported_on <= as_of` and separating `effective_on <= as_of` active limits from `effective_on > as_of` upcoming limits), A/B tests (`reported_on <= as_of`), and video segment metrics (`reported_on <= as_of`).

2. **Deterministic Metrics & Constraint Engine (`tools/metrics_engine.py`, `tools/agent_tools.py`)**
   - Computes exact primary metrics (`cost_per_outcome`, `max_confirmed_outcomes`, `net_value`) and secondary limit pass/fail checks (`<=` / `>=`, including boundary equality).
   - Provides exact deterministic tools for sensitivity stress tests (`simulate_additional_failure`, `max_tolerable_failures`), block/reservation projections (`project_block_booking`), multi-delivery pooling (`pool_deliveries`), and pre-output invariant verification (`verify_budget_and_constraints`).

3. **Multimodal VLM Creative Inspector (`tools/media_inspector.py`)**
   - Inspects `.jpg` stills, multi-image carousels (newline-separated paths in `ads.sqlite`), and `.mp4` videos alongside `ad_copy` and `cta`.
   - Uses native video + image multimodal calls on Gemini (`google-genai`) or image + extracted keyframe contact inspection on OpenAI/Anthropic, with thread-safe disk caching (`code/.cache/media_descriptions.json`) for baseline creative passes and live targeted inspection for case-specific visual questions.

4. **Tool-Calling Agent (`agent/campaign_agent.py`, `agent/prompts.py`)**
   - Runs a bounded multi-turn tool-calling loop per request: retrieves brief/scopes/deliveries, pulls A/B tests and video segments when present, inspects relevant creatives visually, performs deterministic math/stress tests, verifies budget & cap invariants, and validates output strictly against `schemas.py` (`CampaignPlan`).
   - Saves full per-case tool traces to `code/traces/scored_traces.jsonl`.

5. **Hybrid Evaluator & Usage Reporter (`evaluation/evaluator.py`, `evaluation/report_generator.py`)**
   - Audits every request across **Evidence**, **Reasoning**, and **Decision**:
     - Deterministic verification of retrieved evidence, `as_of` cutoff compliance, valid `source_id` citations, exact metric math, budget reconciliation, scope eligibility, scope/ad caps, and secondary limits.
     - LLM-as-Judge review of creative grounding, A/B test isolation vs. confounding, pooling validity, peer benchmark comparability, proposed test designs, and rationale completeness.
   - Outputs per-case verdicts to `evaluation/evaluation.md` and token/cost telemetry to `evaluation/usage_report.md`.

## How A/B Comparisons Are Used

- **Completed comparisons (`status: "analyzed"`)**: The agent retrieves `ab_tests.sqlite` entries reported by `as_of`, checks `assignment_method`, `changed_element`, `held_fixed`, and scope eligibility. When multiple elements vary simultaneously (confounded designs) or when `assignment_method` flags unlinked/repeat rosters or ineligible refill scopes, the agent avoids pooling invalid arms and limits credit strictly to what the design isolates.
- **Proposed tests (`status: "proposed"`)**: When evidence is confounded, pending, or requires isolating a single creative/copy change (such as a video opener timestamp or verification sentence), the agent specifies `arms`, `varied`, `held_fixed`, and a quantitative `decision_rule` tied to the primary metric and secondary limit—plus `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` when prices or test deadlines are provided.

## Setup Instructions

1. Install Python 3.11+ dependencies:
   ```bash
   pip install -r code/requirements.txt
   ```
2. Configure your provider and API key in `code/.env` (copy from `code/.env.example`):
   ```bash
   cp code/.env.example code/.env
   # Set LLM_PROVIDER (gemini | openai | anthropic) and corresponding API key
   ```

## Reproducing `output.csv` and Evaluation Reports

Run the full scored pipeline from the repository root with one command:

```bash
python code/main.py
```

This generates:
- `output.csv` at the repository root (500 rows, UTF-8, LF line endings)
- `code/traces/scored_traces.jsonl`
- `code/evaluation/evaluation.md`
- `code/evaluation/usage_report.md`

### Additional Commands

- **Validate on the 37 sample requests (`dataset/sample_marketing_requests.csv` vs `dataset/sample_output.csv`):**
  ```bash
  python code/main.py --mode sample
  ```
- **Re-run standalone evaluation over an existing `output.csv`:**
  ```bash
  python code/evaluation/main.py --mode scored --output output.csv --traces code/traces/scored_traces.jsonl
  ```
- **Run unit and integration tests:**
  ```bash
  pytest code/tests
  ```

## Reproducibility, Model Costs, and Nondeterminism

- Temperature is set low (`0.1` for agent calls, `0.0` for evaluator calls) and all arithmetic, metric calculations, cutoff filtering, and constraint checks are computed deterministically in Python tools.
- Minor wording differences in `rationale`, `evidence_refs_json` descriptions, `creative_recommendations_json`, and LLM-as-judge notes can still occur across runs due to LLM sampling and API nondeterminism.
- Exact model call counts, input/output/cached token counts, and estimated USD costs for the scored run are logged in `evaluation/usage_report.md`.
