# Marketing Intelligence & Budget Allocation Agent

Production-quality, modular, evidence-driven agent and evaluation pipeline for the **HackerRank Orchestrate December 2026** challenge (*"Are the Campaigns Working?"*).

---

## Architecture Overview

```text
code/
├── main.py                       # CLI entry point generating output.csv + traces + usage JSON
├── config.py                     # Paths, Groq model settings, and .env loader (secrets masked)
├── requirements.txt              # Runtime dependencies (pydantic, python-dotenv, httpx, numpy)
├── .env.example                  # Configuration template (copy to repo root .env)
├── ingestion/
│   ├── schema_validator.py       # Frozen Pydantic v2 models for requests, briefs, and 8 SQLite tables
│   ├── file_registry.py          # Path-traversal-safe brief & multi-asset media resolver
│   └── data_loader.py            # Loads CSV, SQLite, and Markdown briefs into indexed DatasetCorpus
├── retrieval/
│   ├── brief_retriever.py        # Retrieves campaign brief + parses explicit question constraints
│   ├── performance_retriever.py  # Cutoff-safe (as_of) snapshot & time-versioned ad_limits queries
│   └── creative_retriever.py     # Retrieves campaign/peer ads, media paths, and video segments
├── analysis/
│   ├── metric_analyzer.py        # Deterministic primary (cost_per_outcome, net_value, max_confirmed_outcomes) & secondary rates
│   ├── uncertainty_analyzer.py   # Pending windows, zero denominators, small-N gates, +/-1 sensitivity
│   ├── comparison_engine.py      # Comparability checks, A/B arm pooling/confounders, peer & video-segment analysis
│   └── creative_analyzer.py      # Copy/CTA/segment analysis + disk-cached Groq Vision + ffmpeg keyframe inspection
├── agent/
│   ├── budget_allocator.py       # Deterministic constrained optimizer (waterfall + indivisible blocks)
│   ├── decision_engine.py        # Grounded Groq JSON reasoning + ID sanitization + deterministic fallback
│   ├── recommendation_generator.py # Formats compact UTF-8 LF CSV rows matching dataset/output_json.md
│   └── orchestrator.py           # End-to-end per-case pipeline, trace persistence, and token accounting
├── evaluation/
│   ├── main.py                   # CLI generating evaluation.md and usage_report.md
│   ├── evidence_evaluator.py     # Audits cutoff compliance, trace accuracy, and citation grounding
│   ├── constraint_evaluator.py   # Audits schema, budget reconciliation, caps, and unsupported spend
│   ├── decision_evaluator.py     # Audits objective alignment, A/B coverage, and creative claims
│   └── evaluator.py              # Orchestrates per-case verdicts and Markdown report generation
├── utils/
│   ├── logging_config.py         # Structured logging under marketing_agent namespace
│   └── helpers.py                # ISO dates, compact JSON, carousel path splitting, rate-limit parser
└── tests/                        # Independent unit, adversarial, and integration tests (unittest)
```

---

## Setup & Reproduction

### 1. Environment & Dependencies

Requires Python 3.11+ (tested on Python 3.14.2) and `ffmpeg` on `PATH` for video keyframe extraction.

```bash
pip install -r code/requirements.txt
cp code/.env.example .env
# Edit .env and set GROQ_API_KEY=...
```

### 2. Run Unit, Adversarial, & Integration Tests

```bash
python -m unittest discover -s code/tests -p "test_*.py" -v
```

### 3. Reproduce `output.csv` (500 Scored Requests)

From the repository root:

```bash
python code/main.py --requests marketing_requests.csv --inspect-media
```

Outputs:
- `output.csv` at the repository root (500 rows, UTF-8, LF line endings, compact single-line JSON)
- `code/evaluation/traces/<case_id>.json` (per-case audit traces)
- `code/.cache/last_run_usage.json` (token and call accounting)

(Pass `--no-llm` for a 100% deterministic offline run without Groq API calls.)

### 4. Reproduce Evaluation & Usage Reports

```bash
python code/evaluation/main.py --requests marketing_requests.csv
```

Outputs:
- `code/evaluation/evaluation.md` (one `PASS`/`WARN`/`FAIL` verdict per scored `case_id`)
- `code/evaluation/usage_report.md` (per-model calls, token counts, averages, and estimated USD cost)

---

## How Comparisons & Peer Benchmarks Are Used

1. **Completed A/B Tests (`ab_tests.sqlite`):** `PerformanceRetriever` joins comparisons reported on or before `as_of`. `ComparisonEngine` inspects `assignment_method`, `changed_element`, and `held_fixed` for non-randomized refills or audience-expansion confounders (`ab-test_219` vs. clean `ab-test_107`), pools multi-delivery arms only when homogeneous and unconfounded, and checks whether a single creative change was isolated.
2. **Proposed Future Tests:** When evidence is pending, sample size is small, or a creative edit (e.g., high-CTR video segment timestamp) should be validated, `DecisionEngine` proposes a controlled `status: "proposed"` test holding audience, offer, and placement fixed, checking test pricing and reporting timelines when specified in `question` or `ad_limits.reason`.
3. **Peer & Archive Benchmarks:** `ComparisonEngine.evaluate_peer_benchmark()` checks metric definitions, audience/channel parity, and `eligible` status so peer creatives can inspire creative tests without fabricating invalid performance benchmarks.

---

## How the Evaluator Reviews Decisions

1. **`EvidenceEvaluator`:** Verifies retrieved scopes/deliveries/A/B tests match `as_of`, checks `traces/` for post-cutoff or cross-case leakage, and verifies every `source_id` in `evidence_refs_json` resolves to real case/campaign evidence.
2. **`ConstraintEvaluator`:** Checks exact 8-column schema, JSON array validity, budget conservation (`allocated + unallocated == budget_usd`), scope eligibility, scope `max_spend_usd`, time-versioned `ad_limits`, indivisible whole-block rules, and flags any spending on pending, zero-outcome, small-sample, or secondary-failing placements as `unsupported_spend_usd`.
3. **`DecisionEvaluator`:** Verifies allocations match the objective-optimal constrained plan, checks that every completed A/B test by `as_of` is analyzed, validates test budget feasibility flags, and verifies creative recommendation IDs.

---

## Model Costs & Nondeterminism

- **Deterministic Financial & Constraint Core:** All primary/secondary metrics, `as_of` snapshot filtering, sensitivity margins, and USD allocations are computed deterministically in Python (`MetricAnalyzer`, `BudgetAllocator`). Financial allocations have **zero** LLM nondeterminism.
- **LLM Reasoning & Multimodal Inspection:** Uses Groq `openai/gpt-oss-20b` (`$0.075` / `$0.30` per 1M input/output tokens) for structured JSON reasoning (`temperature=0.1`) and `qwen/qwen3.8-27b` (`$0.80` / `$4.00` per 1M input/output tokens) for cached media inspection (`code/.cache/creative_vision_cache.json`). Minor wording differences in `rationale`, `creative_recommendations_json`, and `comparisons_json` phrasing can occur across live LLM runs, while all IDs are strictly grounded against retrieved evidence and financial allocations remain invariant.
