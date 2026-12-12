"""Formats verified allocations, metrics, and reasoning into output.csv records."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from analysis.metric_analyzer import AnalyzedDeliveryMetrics
from retrieval.brief_retriever import RetrievedBriefContext
from retrieval.performance_retriever import RetrievedPerformance
from utils.helpers import to_compact_json
from utils.logging_config import get_logger

from .budget_allocator import AllocationPlan
from .decision_engine import DecisionOutput

logger = get_logger("agent.recommendation_generator")

OUTPUT_CSV_COLUMNS: tuple[str, ...] = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)


def _clean_number(value: float) -> int | float:
    """Return ``int`` when ``value`` is exact integer USD, else rounded ``float``."""
    rounded = round(float(value), 2)
    if abs(rounded - round(rounded)) < 1e-9:
        return int(round(rounded))
    return rounded


class RecommendationGenerator:
    """Builds schema-compliant ``output.csv`` rows and writes compact UTF-8 LF CSV files."""

    def build_row(
        self,
        brief_ctx: RetrievedBriefContext,
        performance: RetrievedPerformance,
        analyzed_metrics: list[AnalyzedDeliveryMetrics],
        allocation_plan: AllocationPlan,
        decision_output: DecisionOutput,
    ) -> dict[str, Any]:
        """Build one complete output dictionary matching the required ``output.csv`` columns."""
        req = brief_ctx.request

        allocations_list = [
            {
                "ad_variant_id": a.ad_variant_id,
                "scope": {"scope_id": a.scope_id},
                "allocation_usd": _clean_number(a.allocation_usd),
            }
            for a in allocation_plan.allocations
        ]

        decision_metrics_list = [
            self._format_decision_metric(m) for m in analyzed_metrics
        ]

        evidence_refs = self._build_evidence_refs(
            brief_ctx=brief_ctx,
            performance=performance,
            allocation_plan=allocation_plan,
            extra_refs=decision_output.extra_evidence_refs,
        )

        rationale = " ".join(decision_output.rationale.split())

        return {
            "case_id": req.case_id,
            "allocations_json": to_compact_json(allocations_list),
            "unallocated_budget_usd": _clean_number(allocation_plan.unallocated_budget_usd),
            "decision_metrics_json": to_compact_json(decision_metrics_list),
            "creative_recommendations_json": to_compact_json(
                decision_output.creative_recommendations
            ),
            "comparisons_json": to_compact_json(decision_output.comparisons),
            "evidence_refs_json": to_compact_json(evidence_refs),
            "rationale": rationale,
        }

    @staticmethod
    def _format_decision_metric(m: AnalyzedDeliveryMetrics) -> dict[str, Any]:
        return {
            "ad_variant_id": m.ad_id,
            "scope": {"scope_id": m.scope_id},
            "spend_usd": _clean_number(m.spend_usd),
            "qualifying_outcomes": m.qualifying_outcomes,
            "primary": {
                "name": m.primary.name,
                "value": m.primary.value,
                "unit": m.primary.unit,
                "status": m.primary.status,
            },
            "secondary": {
                "name": m.secondary.name,
                "value": m.secondary.value,
                "unit": m.secondary.unit,
                "numerator": m.secondary.numerator,
                "denominator": m.secondary.denominator,
                "status": m.secondary.status,
                "operator": m.secondary.operator,
                "limit": _clean_number(m.secondary.limit),
                "meets_limit": m.secondary.meets_limit,
            },
        }

    @staticmethod
    def _build_evidence_refs(
        brief_ctx: RetrievedBriefContext,
        performance: RetrievedPerformance,
        allocation_plan: AllocationPlan,
        extra_refs: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        req = brief_ctx.request
        refs: dict[str, str] = {
            req.case_id: (
                f"Objective {req.objective} on {req.success_event}; budget ${req.budget_usd:g}; "
                f"cutoff {req.as_of}; secondary {req.secondary_metric} "
                f"{req.secondary_operator} {req.secondary_limit_pct:g}%."
            )
        }

        for scope in performance.scopes:
            cap_str = (
                f"${scope.max_spend_usd:g}" if scope.max_spend_usd is not None else "uncapped"
            )
            elig_str = "Eligible" if scope.eligible else "Ineligible"
            refs[scope.scope_id] = f"{elig_str} placement in {scope.region}. Spend cap {cap_str}."

        funded_pairs = {(a.ad_variant_id, a.scope_id) for a in allocation_plan.allocations}

        for b in performance.delivery_bundles:
            if b.primary_outcome_report is not None:
                o = b.primary_outcome_report
                count_str = str(o.count) if o.count is not None else "pending"
                refs[o.report_id] = (
                    f"{b.scope.region} outcome report for {b.ad.ad_id}: "
                    f"{count_str} ({o.event})."
                )
            if b.secondary_report is not None:
                s = b.secondary_report
                if s.numerator is None:
                    refs[s.report_id] = (
                        f"{s.metric} is pending (expected {s.settles_on})."
                    )
                else:
                    refs[s.report_id] = (
                        f"{s.metric} was {s.numerator} of {s.denominator} over {s.window_days} days."
                    )
            if b.effective_ad_limit is not None:
                lim = b.effective_ad_limit
                refs[lim.limit_id] = f"Ad limit ${lim.max_spend_usd:g}: {lim.reason}"
            if (b.ad.ad_id, b.scope.scope_id) in funded_pairs:
                refs[b.delivery.delivery_id] = (
                    f"{b.ad.ad_id} ran in {b.scope.region} on {b.delivery.delivery_date} "
                    f"and spent ${b.delivery.spend_usd:g}."
                )

        for comp_id in performance.ab_tests:
            refs[comp_id] = f"Completed comparison {comp_id} retrieved at cutoff {req.as_of}."

        for ref_bundle in performance.referenced_bundles:
            refs[ref_bundle.delivery.delivery_id] = (
                f"Referenced delivery {ref_bundle.delivery.delivery_id} ({ref_bundle.ad.ad_id}, "
                f"{ref_bundle.ad.ad_source}, {ref_bundle.scope.region})."
            )

        for extra in extra_refs:
            sid = extra["source_id"]
            if sid not in refs:
                refs[sid] = extra["detail"]

        return [{"source_id": sid, "detail": detail} for sid, detail in refs.items()]

    @staticmethod
    def write_csv(rows: list[dict[str, Any]], output_path: Path) -> Path:
        """Write output rows to UTF-8 CSV with LF line endings and exact column order."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=list(OUTPUT_CSV_COLUMNS),
                lineterminator="\n",
            )
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        logger.info("Wrote %d rows to %s", len(rows), output_path)
        return output_path
