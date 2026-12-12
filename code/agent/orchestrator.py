"""End-to-end per-case orchestration, trace recording, and token/cost accounting."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from analysis.comparison_engine import ComparisonEngine
from analysis.creative_analyzer import CreativeAnalyzer
from analysis.metric_analyzer import MetricAnalyzer
from analysis.uncertainty_analyzer import UncertaintyAnalyzer
from config import AppConfig
from ingestion.data_loader import DataLoader, DatasetCorpus
from ingestion.schema_validator import MarketingRequest
from retrieval.brief_retriever import BriefRetriever
from retrieval.creative_retriever import CreativeRetriever
from retrieval.performance_retriever import PerformanceRetriever
from utils.logging_config import get_logger

from .budget_allocator import BudgetAllocator
from .decision_engine import DecisionEngine
from .recommendation_generator import RecommendationGenerator
from .recommendation_generator import OUTPUT_CSV_COLUMNS

logger = get_logger("agent.orchestrator")


@dataclass
class RunUsageStats:
    """Tracks model invocations, token counts, and runtime across a batch run."""

    requests_filename: str
    cases_processed: int = 0
    text_model: Optional[str] = None
    text_calls: int = 0
    text_prompt_tokens: int = 0
    text_completion_tokens: int = 0
    vision_model: Optional[str] = None
    vision_calls: int = 0
    vision_prompt_tokens: int = 0
    vision_completion_tokens: int = 0
    elapsed_seconds: float = 0.0
    by_model: dict[str, dict[str, Any]] = field(default_factory=dict)

    def record_model_usage(
        self,
        model: str,
        role: str,
        calls: int,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        """Accumulate exact call and token usage keyed by model name."""
        if not model or calls <= 0:
            return
        entry = self.by_model.setdefault(
            model,
            {
                "provider": "Groq",
                "model": model,
                "role": role,
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
            },
        )
        entry["calls"] += calls
        entry["input_tokens"] += prompt_tokens
        entry["output_tokens"] += completion_tokens

    @property
    def total_tokens(self) -> int:
        return (
            self.text_prompt_tokens
            + self.text_completion_tokens
            + self.vision_prompt_tokens
            + self.vision_completion_tokens
        )


@dataclass(frozen=True)
class CaseExecutionResult:
    """Single-case execution artifact containing the output row and full trace."""

    output_row: dict[str, Any]
    trace: dict[str, Any]


class AgentOrchestrator:
    """Coordinates retrieval, analysis, budget optimization, LLM reasoning, and tracing."""

    def __init__(
        self,
        config: AppConfig,
        corpus: DatasetCorpus,
        creative_analyzer: Optional[CreativeAnalyzer] = None,
        decision_engine: Optional[DecisionEngine] = None,
        budget_allocator: Optional[BudgetAllocator] = None,
        recommendation_generator: Optional[RecommendationGenerator] = None,
    ) -> None:
        self._config = config
        self._corpus = corpus
        self._brief_retriever = BriefRetriever(corpus)
        self._performance_retriever = PerformanceRetriever(corpus)
        self._creative_retriever = CreativeRetriever(corpus)
        self._metric_analyzer = MetricAnalyzer()
        self._uncertainty_analyzer = UncertaintyAnalyzer()
        self._comparison_engine = ComparisonEngine(self._metric_analyzer)
        self._creative_analyzer = creative_analyzer or CreativeAnalyzer.from_config(config)
        self._decision_engine = decision_engine or DecisionEngine.from_config(config)
        self._budget_allocator = budget_allocator or BudgetAllocator()
        self._recommendation_generator = recommendation_generator or RecommendationGenerator()

    @classmethod
    def from_config(
        cls,
        config: AppConfig,
        requests_filename: str = "marketing_requests.csv",
        use_llm: bool = True,
        inspect_media: bool = False,
    ) -> "AgentOrchestrator":
        """Load dataset corpus and initialize a ready-to-run ``AgentOrchestrator``."""
        corpus = DataLoader(config).load_corpus(requests_filename=requests_filename)
        return cls(
            config=config,
            corpus=corpus,
            creative_analyzer=CreativeAnalyzer.from_config(config, enable_vision=inspect_media),
            decision_engine=DecisionEngine.from_config(config, use_llm=use_llm),
        )

    def process_request(
        self,
        request: MarketingRequest,
        inspect_media: bool = False,
    ) -> CaseExecutionResult:
        """Execute the full pipeline for one ``MarketingRequest``."""
        brief_ctx = self._brief_retriever.retrieve_for_request(request)
        performance = self._performance_retriever.retrieve_for_case(
            request=request,
            referenced_delivery_ids=brief_ctx.referenced_delivery_ids,
        )

        relevant_del_ids = {
            *(b.delivery.delivery_id for b in performance.delivery_bundles),
            *(b.delivery.delivery_id for b in performance.referenced_bundles),
            *performance.ab_test_delivery_bundles.keys(),
        }
        extra_ad_ids = set(brief_ctx.referenced_ad_ids) | {
            b.ad.ad_id for b in performance.referenced_bundles
        }
        creatives = self._creative_retriever.retrieve_for_case(
            campaign_id=request.campaign_id,
            as_of=request.as_of,
            relevant_delivery_ids=relevant_del_ids,
            extra_ad_ids=extra_ad_ids,
        )

        analyzed_metrics = self._metric_analyzer.analyze_all(
            performance.delivery_bundles, request
        )
        uncertainty_report = self._uncertainty_analyzer.analyze(
            brief_ctx=brief_ctx,
            bundles=performance.delivery_bundles,
            analyzed_metrics=analyzed_metrics,
        )

        ab_analyses = [
            self._comparison_engine.analyze_ab_test(
                comparison_id=comp_id,
                arm_records=arms,
                bundles_by_delivery_id=performance.ab_test_delivery_bundles,
                request=request,
            )
            for comp_id, arms in performance.ab_tests.items()
        ]
        peer_evaluations = [
            self._comparison_engine.evaluate_peer_benchmark(
                peer_bundle=ref_bundle,
                client_bundles=performance.delivery_bundles,
                request=request,
            )
            for ref_bundle in performance.referenced_bundles
        ]

        creative_reports = self._creative_analyzer.analyze_case_creatives(
            creatives=creatives,
            inspect_media=inspect_media,
        )

        allocation_plan = self._budget_allocator.allocate(
            brief_ctx=brief_ctx,
            bundles=performance.delivery_bundles,
            analyzed_metrics=analyzed_metrics,
            uncertainty_report=uncertainty_report,
        )

        decision_output = self._decision_engine.decide(
            brief_ctx=brief_ctx,
            performance=performance,
            analyzed_metrics=analyzed_metrics,
            uncertainty_report=uncertainty_report,
            ab_analyses=ab_analyses,
            peer_evaluations=peer_evaluations,
            creative_reports=creative_reports,
            allocation_plan=allocation_plan,
        )

        output_row = self._recommendation_generator.build_row(
            brief_ctx=brief_ctx,
            performance=performance,
            analyzed_metrics=analyzed_metrics,
            allocation_plan=allocation_plan,
            decision_output=decision_output,
        )

        trace = {
            "case_id": request.case_id,
            "campaign_id": request.campaign_id,
            "as_of": str(request.as_of),
            "decision_deadline": str(request.decision_deadline),
            "retrieved": {
                "scope_ids": [s.scope_id for s in performance.scopes],
                "delivery_ids": [b.delivery.delivery_id for b in performance.delivery_bundles],
                "referenced_delivery_ids": [
                    b.delivery.delivery_id for b in performance.referenced_bundles
                ],
                "ab_test_ids": list(performance.ab_tests.keys()),
                "ad_ids": list(creatives.creatives_by_id.keys()),
            },
            "allocation_mode": allocation_plan.allocation_mode,
            "allocations": [asdict(a) for a in allocation_plan.allocations],
            "unallocated_budget_usd": allocation_plan.unallocated_budget_usd,
            "uncertainty_flags": [asdict(f) for f in uncertainty_report.flags],
            "llm": {
                "used_llm": decision_output.used_llm,
                "model_used": decision_output.model_used,
                "prompt_tokens": decision_output.prompt_tokens,
                "completion_tokens": decision_output.completion_tokens,
            },
            "output_row": output_row,
        }
        return CaseExecutionResult(output_row=output_row, trace=trace)

    def run_all(
        self,
        output_path: Optional[Path] = None,
        traces_dir: Optional[Path] = None,
        inspect_media: bool = False,
        limit: Optional[int] = None,
        requests_filename: str = "marketing_requests.csv",
        resume: bool = False,
    ) -> tuple[list[dict[str, Any]], RunUsageStats]:
        """Run the pipeline across all loaded requests, writing CSV and trace artifacts."""
        start_time = time.monotonic()
        requests = self._corpus.requests[:limit] if limit is not None else self._corpus.requests

        prev_vision_calls = self._creative_analyzer.total_vision_calls
        prev_vision_pt = self._creative_analyzer.total_prompt_tokens
        prev_vision_ct = self._creative_analyzer.total_completion_tokens

        stats = RunUsageStats(
            requests_filename=requests_filename,
            text_model=self._config.groq_text_model,
            vision_model=self._config.groq_vision_model,
        )

        rows: list[dict[str, Any]] = []
        if traces_dir is not None:
            traces_dir.mkdir(parents=True, exist_ok=True)

        for idx, req in enumerate(requests, start=1):
            trace_file = (traces_dir / f"{req.case_id}.json") if traces_dir is not None else None
            reused_trace: Optional[dict[str, Any]] = None
            if resume and trace_file is not None and trace_file.is_file():
                try:
                    candidate_trace = json.loads(trace_file.read_text(encoding="utf-8"))
                    candidate_row = candidate_trace.get("output_row")
                    candidate_llm = candidate_trace.get("llm")
                    # Reuse only a complete trace produced for this exact request.
                    # Case ID alone is insufficient when input data changes in place.
                    if (
                        isinstance(candidate_trace, dict)
                        and candidate_trace.get("case_id") == req.case_id
                        and candidate_trace.get("campaign_id") == req.campaign_id
                        and candidate_trace.get("as_of") == str(req.as_of)
                        and candidate_trace.get("decision_deadline") == str(req.decision_deadline)
                        and isinstance(candidate_row, dict)
                        and candidate_row.get("case_id") == req.case_id
                        and all(column in candidate_row for column in OUTPUT_CSV_COLUMNS)
                        and isinstance(candidate_llm, dict)
                        and candidate_llm.get("used_llm") is True
                    ):
                        reused_trace = candidate_trace
                except (OSError, json.JSONDecodeError):
                    reused_trace = None

            if reused_trace is not None:
                output_row = reused_trace["output_row"]
                llm_info = reused_trace["llm"]
            else:
                result = self.process_request(req, inspect_media=inspect_media)
                output_row = result.output_row
                llm_info = result.trace["llm"]
                if trace_file is not None:
                    trace_file.write_text(
                        json.dumps(result.trace, indent=2, ensure_ascii=False, default=str),
                        encoding="utf-8",
                    )

            rows.append(output_row)
            stats.cases_processed += 1

            if llm_info.get("used_llm"):
                pt = int(llm_info.get("prompt_tokens", 0))
                ct = int(llm_info.get("completion_tokens", 0))
                m_used = str(llm_info.get("model_used") or self._config.groq_text_model)
                stats.text_calls += 1
                stats.text_prompt_tokens += pt
                stats.text_completion_tokens += ct
                stats.text_model = m_used
                stats.record_model_usage(m_used, "Structured Decision Reasoning", 1, pt, ct)

            if idx % 25 == 0 or idx == len(requests):
                logger.info(
                    "Processed %d / %d requests (text_calls=%d, total_tokens=%d)",
                    idx,
                    len(requests),
                    stats.text_calls,
                    stats.total_tokens,
                )

        stats.vision_calls = self._creative_analyzer.total_vision_calls - prev_vision_calls
        stats.vision_prompt_tokens = self._creative_analyzer.total_prompt_tokens - prev_vision_pt
        stats.vision_completion_tokens = (
            self._creative_analyzer.total_completion_tokens - prev_vision_ct
        )
        if stats.vision_calls > 0:
            stats.record_model_usage(
                self._config.groq_vision_model,
                "Multimodal Creative Inspection",
                stats.vision_calls,
                stats.vision_prompt_tokens,
                stats.vision_completion_tokens,
            )
        stats.elapsed_seconds = round(time.monotonic() - start_time, 2)

        if output_path is not None:
            self._recommendation_generator.write_csv(rows, output_path)

        return rows, stats
