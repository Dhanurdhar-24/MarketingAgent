"""Evaluator for decision optimality, A/B comparison validity, and creative claims."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Optional

from agent.budget_allocator import BudgetAllocator
from analysis.comparison_engine import ComparisonEngine
from analysis.metric_analyzer import MetricAnalyzer
from analysis.uncertainty_analyzer import UncertaintyAnalyzer
from ingestion.data_loader import DatasetCorpus
from ingestion.schema_validator import MarketingRequest
from retrieval.brief_retriever import BriefRetriever
from retrieval.creative_retriever import CreativeRetriever
from retrieval.performance_retriever import PerformanceRetriever


@dataclass(frozen=True)
class DecisionCheckResult:
    """Audit outcome for objective alignment, comparisons, and creative claims."""

    passed: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    matches_reference_allocations: bool
    matches_expected_output: Optional[bool] = None


class DecisionEvaluator:
    """Verifies objective alignment, comparison structure, and creative grounding."""

    def __init__(self, corpus: DatasetCorpus) -> None:
        self._corpus = corpus
        self._brief_retriever = BriefRetriever(corpus)
        self._perf_retriever = PerformanceRetriever(corpus)
        self._creative_retriever = CreativeRetriever(corpus)
        self._metric_analyzer = MetricAnalyzer()
        self._uncertainty_analyzer = UncertaintyAnalyzer()
        self._comparison_engine = ComparisonEngine(self._metric_analyzer)
        self._allocator = BudgetAllocator()

    def evaluate(
        self,
        request: MarketingRequest,
        output_row: dict[str, str],
        valid_source_ids: frozenset[str],
        expected_row: Optional[dict[str, str]] = None,
    ) -> DecisionCheckResult:
        """Evaluate allocation optimality, comparison validity, and creative claims."""
        errors: list[str] = []
        warnings: list[str] = []

        brief_ctx = self._brief_retriever.retrieve_for_request(request)
        perf = self._perf_retriever.retrieve_for_case(
            request=request,
            referenced_delivery_ids=brief_ctx.referenced_delivery_ids,
        )
        analyzed = self._metric_analyzer.analyze_all(perf.delivery_bundles, request)
        uncertainty = self._uncertainty_analyzer.analyze(
            brief_ctx, perf.delivery_bundles, analyzed
        )
        ref_plan = self._allocator.allocate(
            brief_ctx, perf.delivery_bundles, analyzed, uncertainty
        )

        # 1. Compare allocations against deterministic reference optimum
        try:
            got_allocs = json.loads(output_row.get("allocations_json", "[]"))
        except json.JSONDecodeError:
            got_allocs = []

        got_map = {
            (a.get("ad_variant_id"), (a.get("scope") or {}).get("scope_id")): float(
                a.get("allocation_usd", 0.0)
            )
            for a in got_allocs
            if isinstance(a, dict)
        }
        ref_map = {
            (a.ad_variant_id, a.scope_id): float(a.allocation_usd)
            for a in ref_plan.allocations
        }
        matches_ref = got_map == ref_map
        if not matches_ref:
            errors.append(
                f"Allocation differs from objective-optimal constrained plan: "
                f"got={got_map}, reference={ref_map}."
            )

        # Optional comparison against expected worked output (e.g., sample_output.csv)
        matches_expected: Optional[bool] = None
        if expected_row is not None:
            try:
                exp_allocs = json.loads(expected_row.get("allocations_json", "[]"))
                exp_map = {
                    (a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"])
                    for a in exp_allocs
                }
                matches_expected = (
                    got_map == exp_map
                    and abs(
                        float(output_row.get("unallocated_budget_usd", 0.0))
                        - float(expected_row.get("unallocated_budget_usd", 0.0))
                    )
                    < 1e-3
                )
                if not matches_expected:
                    warnings.append(
                        f"Differs from expected sample_output allocations: {exp_map}."
                    )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                matches_expected = False

        # 2. Check completed A/B comparisons & proposed test structure
        try:
            comps = json.loads(output_row.get("comparisons_json", "[]"))
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid comparisons_json: {exc}")
            comps = []

        analyzed_ids_present: set[str] = set()
        if isinstance(comps, list):
            for idx, comp in enumerate(comps):
                if not isinstance(comp, dict):
                    continue
                status = comp.get("status")
                if status not in ("analyzed", "proposed"):
                    errors.append(f"comparisons_json[{idx}] invalid status {status!r}.")
                    continue

                for list_key in ("arms", "varied", "held_fixed"):
                    val = comp.get(list_key)
                    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                        errors.append(
                            f"comparisons_json[{idx}].{list_key} must be a list of strings."
                        )

                if status == "analyzed":
                    cid = comp.get("comparison_id")
                    if cid not in perf.ab_tests:
                        errors.append(
                            f"comparisons_json[{idx}] cites unknown or post-cutoff comparison_id {cid!r}."
                        )
                    else:
                        analyzed_ids_present.add(cid)
                    if not str(comp.get("finding", "")).strip():
                        errors.append(f"comparisons_json[{idx}] analyzed comparison lacks finding.")
                else:
                    if comp.get("comparison_id") is not None:
                        errors.append(
                            f"comparisons_json[{idx}] proposed comparison must have comparison_id=null."
                        )
                    if not str(comp.get("decision_rule", "")).strip():
                        errors.append(
                            f"comparisons_json[{idx}] proposed comparison lacks decision_rule."
                        )
                    est = comp.get("estimated_cost_usd")
                    avail = comp.get("available_for_test_usd")
                    fits = comp.get("fits_budget")
                    if est is not None and avail is not None and fits is not None:
                        expected_fits = float(avail) >= float(est)
                        if bool(fits) != expected_fits:
                            errors.append(
                                f"comparisons_json[{idx}] fits_budget={fits} contradicts "
                                f"available={avail} vs estimated={est}."
                            )

        missing_ab = set(perf.ab_tests.keys()) - analyzed_ids_present
        if missing_ab:
            errors.append(
                f"Completed A/B test(s) available by cutoff were omitted from comparisons_json: {sorted(missing_ab)}."
            )

        # 3. Validate creative recommendations grounding
        try:
            creative_recs = json.loads(output_row.get("creative_recommendations_json", "[]"))
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid creative_recommendations_json: {exc}")
            creative_recs = []

        campaign_ad_ids = {
            a.ad_id for a in self._corpus.ads_by_campaign.get(request.campaign_id, ())
        }
        if isinstance(creative_recs, list):
            for idx, rec in enumerate(creative_recs):
                if not isinstance(rec, dict):
                    continue
                ad_id = rec.get("ad_variant_id")
                if ad_id is not None and ad_id not in campaign_ad_ids and ad_id not in valid_source_ids:
                    errors.append(
                        f"creative_recommendations_json[{idx}] references invalid ad_variant_id {ad_id!r}."
                    )
                if not str(rec.get("element", "")).strip() or not str(
                    rec.get("proposed_change", "")
                ).strip():
                    errors.append(
                        f"creative_recommendations_json[{idx}] missing element or proposed_change."
                    )
                src_id = rec.get("source_id")
                if src_id is not None and src_id not in valid_source_ids:
                    errors.append(
                        f"creative_recommendations_json[{idx}] cites unknown source_id {src_id!r}."
                    )

        return DecisionCheckResult(
            passed=(len(errors) == 0),
            errors=tuple(errors),
            warnings=tuple(warnings),
            matches_reference_allocations=matches_ref,
            matches_expected_output=matches_expected,
        )
