"""Evaluator for schema validity, budget reconciliation, caps, and unsupported spend."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from agent.recommendation_generator import OUTPUT_CSV_COLUMNS
from analysis.metric_analyzer import MetricAnalyzer
from analysis.uncertainty_analyzer import UncertaintyAnalyzer
from ingestion.data_loader import DatasetCorpus
from ingestion.schema_validator import MarketingRequest
from retrieval.brief_retriever import BriefRetriever
from retrieval.performance_retriever import PerformanceRetriever


@dataclass(frozen=True)
class ConstraintCheckResult:
    """Audit outcome for budget, eligibility, cap, secondary limit, and schema checks."""

    passed: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    unsupported_spend_usd: float


class ConstraintEvaluator:
    """Checks output schema validity, budget math, caps, and evidence sufficiency gates."""

    def __init__(self, corpus: DatasetCorpus) -> None:
        self._corpus = corpus
        self._brief_retriever = BriefRetriever(corpus)
        self._perf_retriever = PerformanceRetriever(corpus)
        self._metric_analyzer = MetricAnalyzer()
        self._uncertainty_analyzer = UncertaintyAnalyzer()

    def evaluate(
        self,
        request: MarketingRequest,
        output_row: dict[str, Any],
    ) -> ConstraintCheckResult:
        """Validate schema, budget reconciliation, eligibility, caps, and secondary limits."""
        errors: list[str] = []
        warnings: list[str] = []
        unsupported_spend = 0.0

        # 1. Output schema check
        for col in OUTPUT_CSV_COLUMNS:
            if col not in output_row:
                errors.append(f"Missing required column {col!r}.")

        if str(output_row.get("case_id", "")).strip() != request.case_id:
            errors.append(
                f"Row case_id {output_row.get('case_id')!r} != expected {request.case_id!r}."
            )

        if not str(output_row.get("rationale", "")).strip():
            errors.append("rationale must be non-empty.")

        json_fields: dict[str, list[Any]] = {}
        for col in OUTPUT_CSV_COLUMNS:
            if not col.endswith("_json"):
                continue
            raw = output_row.get(col, "")
            try:
                parsed = json.loads(raw) if isinstance(raw, str) else raw
            except json.JSONDecodeError as exc:
                errors.append(f"Invalid JSON in {col}: {exc}")
                parsed = []
            if not isinstance(parsed, list):
                errors.append(f"{col} must be a JSON array, got {type(parsed).__name__}.")
                parsed = []
            elif not all(isinstance(item, dict) for item in parsed):
                errors.append(f"All elements in {col} must be JSON objects.")
            json_fields[col] = parsed

        try:
            unallocated = float(output_row.get("unallocated_budget_usd", ""))
            if unallocated < -1e-6:
                errors.append(f"Negative unallocated_budget_usd: {unallocated}.")
        except (TypeError, ValueError):
            errors.append(
                f"Invalid numeric unallocated_budget_usd: {output_row.get('unallocated_budget_usd')!r}."
            )
            unallocated = 0.0

        # 2. Retrieve ground-truth evidence at cutoff
        brief_ctx = self._brief_retriever.retrieve_for_request(request)
        perf = self._perf_retriever.retrieve_for_case(
            request=request,
            referenced_delivery_ids=brief_ctx.referenced_delivery_ids,
        )
        analyzed = self._metric_analyzer.analyze_all(perf.delivery_bundles, request)
        uncertainty = self._uncertainty_analyzer.analyze(
            brief_ctx, perf.delivery_bundles, analyzed
        )

        scopes_by_id = {s.scope_id: s for s in perf.scopes}
        bundles_by_pair: dict[tuple[str, str], list[Any]] = defaultdict(list)
        for b in perf.delivery_bundles:
            bundles_by_pair[(b.ad.ad_id, b.scope.scope_id)].append(b)
        metrics_by_pair: dict[tuple[str, str], list[Any]] = defaultdict(list)
        for m in analyzed:
            metrics_by_pair[(m.ad_id, m.scope_id)].append(m)
        blocking_by_del = {
            f.delivery_id: f for f in uncertainty.flags if f.severity == "blocking"
        }

        # 3. Validate allocations, caps, and unsupported spending
        allocs = json_fields.get("allocations_json", [])
        total_allocated = 0.0
        spend_by_scope: dict[str, float] = defaultdict(float)
        seen_pairs: set[tuple[str, str]] = set()

        for idx, alloc in enumerate(allocs):
            if not isinstance(alloc, dict):
                continue
            ad_id = alloc.get("ad_variant_id")
            scope_obj = alloc.get("scope")
            scope_id = scope_obj.get("scope_id") if isinstance(scope_obj, dict) else None
            amt_raw = alloc.get("allocation_usd")

            if not ad_id or not scope_id:
                errors.append(f"allocations_json[{idx}] missing ad_variant_id or scope.scope_id.")
                continue

            try:
                amt = float(amt_raw)
            except (TypeError, ValueError):
                errors.append(f"allocations_json[{idx}] has non-numeric allocation_usd: {amt_raw!r}.")
                continue

            if amt <= 0.0:
                errors.append(
                    f"allocations_json[{idx}] ({ad_id}, {scope_id}) has non-positive allocation {amt}."
                )
                continue

            pair = (ad_id, scope_id)
            if pair in seen_pairs:
                warnings.append(f"Duplicate allocation pair {pair} in allocations_json.")
            seen_pairs.add(pair)

            total_allocated += amt
            spend_by_scope[scope_id] += amt

            scope_rec = scopes_by_id.get(scope_id)
            if scope_rec is None:
                errors.append(f"Allocation {pair} uses scope outside case {request.case_id}.")
                unsupported_spend += amt
                continue

            if scope_rec.eligible is not True:
                errors.append(
                    f"Unsupported spend ${amt:g} on ineligible scope {scope_id} ({ad_id})."
                )
                unsupported_spend += amt
                continue

            # Ad limit check at cutoff
            ad_limit = self._perf_retriever.get_effective_ad_limit(scope_id, ad_id, request.as_of)
            if ad_limit is not None and amt > ad_limit.max_spend_usd + 1e-4:
                errors.append(
                    f"Allocation ${amt:g} for ({ad_id}, {scope_id}) exceeds ad limit "
                    f"${ad_limit.max_spend_usd:g} ({ad_limit.limit_id})."
                )

            pair_metrics = metrics_by_pair.get(pair, [])
            if not pair_metrics:
                errors.append(
                    f"Unsupported spend ${amt:g} on ({ad_id}, {scope_id}) with no delivery evidence by {request.as_of}."
                )
                unsupported_spend += amt
                continue

            # Must have at least one actionable delivery meeting primary, secondary, and sample rules
            actionable = [
                m
                for m in pair_metrics
                if m.is_actionable and m.delivery_id not in blocking_by_del
            ]
            if not actionable:
                reasons = [
                    blocking_by_del[m.delivery_id].message
                    if m.delivery_id in blocking_by_del
                    else f"primary={m.primary.status}, secondary_meets={m.secondary.meets_limit}, outcomes={m.qualifying_outcomes}"
                    for m in pair_metrics
                ]
                errors.append(
                    f"Unsupported spend ${amt:g} on ({ad_id}, {scope_id}): {'; '.join(reasons)}."
                )
                unsupported_spend += amt

        # Scope cap checks
        for sc_id, sc_spend in spend_by_scope.items():
            sc = scopes_by_id.get(sc_id)
            if sc is not None and sc.max_spend_usd is not None:
                if sc_spend > sc.max_spend_usd + 1e-4:
                    errors.append(
                        f"Scope {sc_id} total spend ${sc_spend:g} exceeds cap ${sc.max_spend_usd:g}."
                    )

        # Budget reconciliation
        if abs((total_allocated + unallocated) - request.budget_usd) > 1e-3:
            errors.append(
                f"Budget mismatch: allocated (${total_allocated:g}) + unallocated (${unallocated:g}) "
                f"!= budget (${request.budget_usd:g})."
            )

        # Indivisible block constraint check
        if brief_ctx.requires_whole_block and len(allocs) > 1:
            errors.append(
                f"Case {request.case_id} requires at most one whole block, but funded {len(allocs)}."
            )

        return ConstraintCheckResult(
            passed=(len(errors) == 0),
            errors=tuple(errors),
            warnings=tuple(warnings),
            unsupported_spend_usd=round(unsupported_spend, 2),
        )
