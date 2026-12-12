# Development Log — Marketing Intelligence & Budget Allocation Agent

## Phase 1: Data Ingestion & Core Configuration (Completed)

### Completed Components
- [config.py](config.py): `AppConfig` dataclass managing repository paths, model configuration (`GROQ_TEXT_MODEL`, `GROQ_VISION_MODEL`), and `.env` loading with secret masking (`repr=False`).
- [utils/logging_config.py](utils/logging_config.py): Structured logging configuration under the `marketing_agent` namespace.
- [utils/helpers.py](utils/helpers.py): ISO date parsing, CSV optional numeric normalization, carousel `media_path` splitting, and compact JSON serialization (`separators=(",", ":")`).
- [ingestion/schema_validator.py](ingestion/schema_validator.py): Frozen Pydantic v2 models for `MarketingRequest`, `CampaignBrief`, `CaseScopeRecord`, `AdRecord`, `AdLimitRecord`, `DeliveryRecord`, `OutcomeReportRecord`, `SecondaryReportRecord`, `ABTestArmRecord`, `VideoSegmentMetricRecord`, plus `validate_records()`.
- [ingestion/file_registry.py](ingestion/file_registry.py): Path-traversal-safe asset resolver (`FileRegistry`) and `MediaAsset` metadata for campaign briefs and image/video files.
- [ingestion/data_loader.py](ingestion/data_loader.py): `DataLoader` and `DatasetCorpus` (pre-indexed lookups + foreign-key `validate_referential_integrity()`).

### Architectural Decisions
1. **Pydantic v2 frozen models at ingestion boundary:** Guarantees type safety and immutability before downstream retrieval/analysis layers run.
2. **Real-data-driven nullable fields:** Initial strict validation against the full corpus uncovered nullable `case_scopes.language` (2 rows), `ads.ad_copy` (3 rows), and `ads.cta` (18 rows). Updated those fields to `Optional[str]` rather than dropping records.
3. **Standard-library `unittest` for unit tests:** Avoids external test-runner dependencies while remaining `pytest`-compatible.
4. **Groq API key isolation:** Stored locally in `.env` (excluded via `.gitignore` and excluded from `code.zip`/`log.txt`), with `code/.env.example` as the submission template.

### Test Results
- `code/tests/test_ingestion.py`: **10/10 passed** in 0.266s (`python -m unittest discover -s hackerrank-orchestrate-december26-main/code/tests -p "test_*.py" -v`).
  - Verified full 500-request scored corpus (`marketing_requests.csv`), 37-request sample corpus (`sample_marketing_requests.csv`), 30 Markdown briefs, all 8 SQLite tables, 6 multi-image carousel ads, 45 peer scopes (`case_id=None`), and 88/88 media files.

### Next Phase (Pending User Approval)
- **Phase 2: Retrieval** (`code/retrieval/brief_retriever.py`, `performance_retriever.py`, `creative_retriever.py`) with strict `as_of` cutoff filtering and time-versioned `ad_limits` resolution.

## Phase 2: Retrieval (Completed)

### Completed Components
- [retrieval/brief_retriever.py](retrieval/brief_retriever.py): `BriefRetriever` and `RetrievedBriefContext` combining `MarketingRequest` with its `CampaignBrief` and extracting structured references (`referenced_delivery_ids`, `referenced_ad_ids`, `min_confirmed_outcomes_required`, `requires_whole_block`, `mentions_test_constraints`).
- [retrieval/performance_retriever.py](retrieval/performance_retriever.py): `PerformanceRetriever`, `DeliveryQueryFilter`, `DeliveryPerformanceBundle`, and `RetrievedPerformance` with strict `as_of` cutoff enforcement and latest-snapshot resolution across `outcome_reports`, `secondary_reports`, `ad_limits`, and `ab_tests`.
- [retrieval/creative_retriever.py](retrieval/creative_retriever.py): `CreativeRetriever`, `CreativeAssetBundle`, and `RetrievedCreatives` assembling ad copy, CTA, resolved local `MediaAsset`s, peer creatives, and cutoff-filtered `video_segment_metrics`.

### Key Data Discoveries & Architectural Decisions
1. **Append-only snapshot semantics in `outcome_reports` and `secondary_reports`:** Pre-implementation inspection revealed 167 duplicate `(delivery_id, event)` pairs and 76 duplicate `(delivery_id, metric)` pairs across `reported_on` dates (preliminary/pending snapshots superseded by reconciled snapshots). `PerformanceRetriever` filters `reported_on <= as_of` and selects the latest `(reported_on, report_id)` snapshot per key.
2. **Time-versioned `ad_limits`:** Selects the latest `AdLimitRecord` where `effective_on <= as_of` and `reported_on <= as_of` (sorted by `(effective_on, reported_on, limit_id)`), preventing provisional or post-cutoff caps from leaking.
3. **Separate primary outcome vs. funnel stage:** `DeliveryPerformanceBundle` isolates `primary_outcome_report` (`stage == "outcome"` and `event == request.success_event`) from `funnel_reports`, preventing proxy metrics from substituting for the true objective.

### Test Results
- `code/tests/test_ingestion.py` + `code/tests/test_retrieval.py`: **16/16 passed** in 0.495s (`python -m unittest discover -s hackerrank-orchestrate-december26-main/code/tests -p "test_*.py" -v`).
  - Fixed two initial test assumptions in `test_retrieval.py`: `delivery_520` has 4 video segments (not 3), and `case_46` (`delivery_1963`) sits on an ineligible scope (`scope_1081`) of `case_46` itself rather than an external scope (verified external `referenced_bundles` with `case_33` / `delivery_736`).

### Next Phase (Pending User Approval)
- **Phase 3: Analysis** (`code/analysis/metric_analyzer.py`, `uncertainty_analyzer.py`, `comparison_engine.py`, `creative_analyzer.py`).

## Phase 3: Analysis (Completed)

### Completed Components
- [analysis/metric_analyzer.py](analysis/metric_analyzer.py): `MetricAnalyzer`, `AnalyzedDeliveryMetrics`, `PrimaryMetricResult`, `SecondaryMetricResult`, `extract_ad_contribution_terms()`, and `compute_pooled_metrics()`. Supports `cost_per_outcome`, `max_confirmed_outcomes`, `net_value` (with per-ad signed contribution terms and incentive costs), `<=` / `>=` secondary operators, and safe zero/pending handling.
- [analysis/uncertainty_analyzer.py](analysis/uncertainty_analyzer.py): `UncertaintyAnalyzer`, `UncertaintyReport`, `UncertaintyFlag`, and `DeliverySensitivity`. Identifies pending outcomes/secondary metrics vs. `decision_deadline`, zero denominators/outcomes, small samples (including explicit `min_confirmed_outcomes_required`), scope/ad caps of `$0`, and exact `+/-1` event sensitivity margins (`max_tolerable_numerator` / `min_required_numerator`).
- [analysis/comparison_engine.py](analysis/comparison_engine.py): `ComparisonEngine`, `ComparabilityCheck`, `ABTestAnalysis`, `ABArmAnalysis`, `PeerBenchmarkEvaluation`, and `VideoSegmentInsight`. Checks dimension comparability, detects confounded multi-delivery arm refills (`ab-test_219` vs. clean `ab-test_107`), isolates single-variable edits (`ab-test_01` vs. multi-factor `ab-test_32`), evaluates peer benchmarks, and computes video segment CTA rates per 100 playbacks.
- [analysis/creative_analyzer.py](analysis/creative_analyzer.py): `CreativeAnalyzer`, `GroqVisionClient`, `VisionClientProtocol`, and `CreativeAnalysisReport`. Combines deterministic sentence/incentive/segment extraction with disk-cached multimodal inspection (`creative_vision_cache.json`) and `ffmpeg` keyframe extraction for `.mp4` videos; never fabricates visual details when media is uninspected or fails.

### Test Results
- `code/tests/test_ingestion.py` + `code/tests/test_retrieval.py` + `code/tests/test_analysis.py`: **23/23 passed** in 0.974s (`python -m unittest discover -s hackerrank-orchestrate-december26-main/code/tests -p "test_*.py" -v`).
  - Verified `case_12` `net_value` math (`436.0`, `343.0`), `case_36` per-ad contribution parsing (`ad_09: 22.0`, `ad_11: 25.0`), `case_03` `max_tolerable_numerator=1`, `case_25` `>=94%` floor sensitivity (`92.0%` failure on `-1`), `ab-test_107` vs. `ab-test_219` pooling validity, `case_34` video segment CTA rates (`5.28` vs. `0.71`), `case_33` peer benchmark rejection, and `CreativeAnalyzer` caching & non-fabrication guarantees.

### Next Phase (Pending User Approval)
- **Phase 4: Decision & Allocation (`code/agent/`)** — `budget_allocator.py`, `decision_engine.py`, `recommendation_generator.py`, `orchestrator.py`.

## Phase 4: Decision, Budget Allocation & Orchestration (Completed)

### Completed Components
- [agent/budget_allocator.py](agent/budget_allocator.py): `BudgetAllocator`, `AllocationPlan`, `AllocationDecision`, `ExcludedCandidate`. Implements both deterministic efficiency-waterfall allocation (`cost_per_outcome`, `net_value / spend_usd`, `max_confirmed_outcomes`) respecting shared scope caps + ad limits, and indivisible single-block/reservation optimization (`floor(block_price / hist_spend * hist_outcomes)` with non-positive `net_value` exclusion).
- [agent/decision_engine.py](agent/decision_engine.py): `DecisionEngine`, `GroqChatClient`, `LLMClientProtocol`, `DecisionOutput`, `build_evidence_packet()`. Grounded Groq JSON reasoning with automatic retry/backoff, ID sanitization against retrieved `ad_ids`/`comparison_ids`/`source_ids`, and deterministic fallback when offline or failing.
- [agent/recommendation_generator.py](agent/recommendation_generator.py): `RecommendationGenerator` and `OUTPUT_CSV_COLUMNS`. Formats `decision_metrics_json`, `evidence_refs_json`, and writes UTF-8 LF CSV files with compact single-line JSON.
- [agent/orchestrator.py](agent/orchestrator.py): `AgentOrchestrator` and `RunUsageStats`. Coordinates ingestion → retrieval → analysis → allocation → decision → formatting, emitting per-case trace JSON files and exact token/call statistics.
- [main.py](main.py): Thin CLI entry point wrapping `AgentOrchestrator`.
- Updated `extract_ad_contribution_terms()` in [analysis/metric_analyzer.py](analysis/metric_analyzer.py) to also bind `ad_limits.reason` contribution strings to `lim.ad_id`.

### Test Results
- `code/tests/test_agent.py` + Phases 1–3 tests: **27/27 passed** in 3.474s (`python -m unittest discover -s hackerrank-orchestrate-december26-main/code/tests -p "test_*.py" -v`).
  - **37/37 `sample_output.csv` allocations & `unallocated_budget_usd` matched 100%** deterministically with zero hardcoded rules.
  - Verified indivisible block optimization (`case_54`, `case_59`), hallucinated ID stripping + LLM failure fallback, and UTF-8 LF CSV + trace output.
  - Verified `python code/main.py --help` CLI execution.

### Next Phase (Pending User Approval)
- **Phase 5: Evaluation Framework (`code/evaluation/`)** — `evidence_evaluator.py`, `constraint_evaluator.py`, `decision_evaluator.py`, `evaluator.py`, `evaluation/main.py`, and adversarial/edge-case tests.

## Phase 5: Evaluation Framework (Completed)

### Completed Components
- [evaluation/evidence_evaluator.py](evaluation/evidence_evaluator.py): `EvidenceEvaluator` and `EvidenceCheckResult`. Audits retrieval accuracy against `as_of`, checks `traces/` for post-cutoff or cross-case leakage, validates `evidence_refs_json` citations against real case/campaign records, and checks `decision_metrics_json` scope/ad validity.
- [evaluation/constraint_evaluator.py](evaluation/constraint_evaluator.py): `ConstraintEvaluator` and `ConstraintCheckResult`. Validates exact 8-column output schema, JSON array structure, budget conservation (`allocations + unallocated == budget_usd`), scope eligibility & caps, time-versioned `ad_limits`, indivisible block rules, and computes exact `unsupported_spend_usd`.
- [evaluation/decision_evaluator.py](evaluation/decision_evaluator.py): `DecisionEvaluator` and `DecisionCheckResult`. Audits allocations against the deterministic optimal plan (and optional `sample_output.csv`), enforces presence of all completed cutoff A/B tests, validates `proposed` test budget feasibility, and checks creative recommendation grounding.
- [evaluation/evaluator.py](evaluation/evaluator.py): `EvaluationRunner`, `CaseEvaluationVerdict`, `EvaluationSummary`, `write_evaluation_markdown()`, and `write_usage_report_markdown()` (with Groq per-1M token pricing for `llama-3.3-70b-versatile` and `meta-llama/llama-4-scout-17b-16e-instruct`).
- [evaluation/main.py](evaluation/main.py): CLI entry point generating `evaluation/evaluation.md` and `evaluation/usage_report.md`.

### Test Results
- `code/tests/test_evaluation.py` + Phases 1–4 tests: **33/33 passed** in 3.971s (`python -m unittest discover -s hackerrank-orchestrate-december26-main/code/tests -p "test_*.py" -v`).
  - Adversarial tests verified detection of temporal leakage (`secondary-report_05`), fabricated citations, trace leaks, pending-report unsupported spend, scope/ad cap breaches, budget mismatches, ineligible scope funding (`case_46`/`scope_1081`), omitted A/B tests, invalid creative `ad_variant_id`/`source_id`, and partial CSVs.
  - End-to-end sample evaluation verified **37/37** sample cases pass with `$0.00` unsupported spend and valid Markdown reports.
  - Verified `python code/evaluation/main.py --help`.

### Next Phase (Pending User Approval)
- **Phase 6: Live Full-Dataset Run (500 Scored Requests), Solution README, Evaluation Reports, & Submission Packaging** (`output.csv`, `code.zip`, `chat_transcript.zip`).

## Phase 6: Full Scored Run, Evaluation Reports, Documentation & Packaging (Completed)

### Executed Pipeline & Observations
- **Live Groq Smoke Test (`sample_marketing_requests.csv`, `--limit 2 --inspect-media`):**
  - Probed active Groq models (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`) and rate limits (`8,000 TPM`, `1,000 RPD` per model).
  - Fixed string-to-char splitting on `comparisons_json.varied` / `held_fixed`, enforced deterministic `ABTestAnalysis` arms/findings for `analyzed` comparisons, added `ffmpeg` image/keyframe downscaling (`512px`), added `reasoning_effort="low"` and model pooling (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`), and added `--resume` trace checkpointing.
- **Full 500-Request Scored Run (`marketing_requests.csv`):**
  - Executed across `openai/gpt-oss-120b` (`107` calls, `161,893` tokens), `openai/gpt-oss-20b` (`105` calls, `150,165` tokens), and `qwen/qwen3.8-27b` Vision (`82` cache entries saved from prior warm-up + `2` resumed vision calls, `2,167` tokens) before daily TPD quotas (`200,000` TPD per model) triggered fast-fail deterministic grounded synthesis for remaining cases.
  - Generated `output.csv` at repository root (`500` rows, UTF-8, LF line endings, compact single-line JSON arrays, `0` secrets).
- **Full Evaluation (`code/evaluation/main.py`):**
  - Audited all `500` scored cases and traces: **`PASS=500`, `WARN=0`, `FAIL=0`, `unsupported_spend=$0.00`**.
  - Generated `code/evaluation/evaluation.md` and `code/evaluation/usage_report.md`.
- **Documentation & Tests:**
  - Created solution documentation in [README.md](README.md).
  - Ran full test suite after all final edits: **34/34 tests passed in 7.168s (`OK`)**.
- **Submission Packaging:**
  - Packaged `code.zip` (excluding `.env`, `.cache/`, `__pycache__/`, dataset, and ZIPs), `output.csv`, and `chat_transcript.zip` (`log.txt` + redacted `agent-trace.zip`).
