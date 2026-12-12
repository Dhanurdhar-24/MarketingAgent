"""Uncertainty, incomplete-window, sample-size, and sensitivity analysis."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional

from retrieval.brief_retriever import RetrievedBriefContext
from retrieval.performance_retriever import DeliveryPerformanceBundle
from utils.logging_config import get_logger

from .metric_analyzer import AnalyzedDeliveryMetrics, evaluate_threshold

logger = get_logger("analysis.uncertainty_analyzer")

Severity = Literal["blocking", "warning", "info"]


@dataclass(frozen=True)
class UncertaintyFlag:
    """Explicitly recorded data gap, pending window, or decision risk."""

    category: Literal[
        "pending_outcome",
        "pending_secondary",
        "unavailable_metric",
        "zero_outcomes",
        "small_sample",
        "near_limit",
        "ineligible_scope",
        "zero_cap",
    ]
    severity: Severity
    delivery_id: str
    ad_id: str
    scope_id: str
    source_id: str
    message: str
    settles_before_deadline: Optional[bool] = None


@dataclass(frozen=True)
class DeliverySensitivity:
    """Margin and +/-1 event stress-test calculations for a confirmed secondary metric."""

    delivery_id: str
    ad_id: str
    scope_id: str
    margin_pct: Optional[float]
    perturbed_rate_pct: Optional[float]
    perturbed_meets_limit: Optional[bool]
    max_tolerable_numerator: Optional[int]
    min_required_numerator: Optional[int]


@dataclass(frozen=True)
class UncertaintyReport:
    """Aggregated uncertainty flags and sensitivity checks for a marketing request."""

    case_id: str
    flags: tuple[UncertaintyFlag, ...]
    sensitivities: dict[str, DeliverySensitivity]
    has_blocking_uncertainty_on_candidates: bool


class UncertaintyAnalyzer:
    """Identifies incomplete reporting windows, small samples, and threshold sensitivity."""

    def __init__(self, low_outcome_threshold: int = 10, low_denominator_threshold: int = 15) -> None:
        self._low_outcome_threshold = low_outcome_threshold
        self._low_denominator_threshold = low_denominator_threshold

    def analyze(
        self,
        brief_ctx: RetrievedBriefContext,
        bundles: tuple[DeliveryPerformanceBundle, ...],
        analyzed_metrics: list[AnalyzedDeliveryMetrics],
    ) -> UncertaintyReport:
        """Evaluate uncertainty and sensitivity across all deliveries of a case."""
        request = brief_ctx.request
        min_required_outcomes = brief_ctx.min_confirmed_outcomes_required
        bundles_by_id = {b.delivery.delivery_id: b for b in bundles}

        flags: list[UncertaintyFlag] = []
        sensitivities: dict[str, DeliverySensitivity] = {}

        for m in analyzed_metrics:
            bundle = bundles_by_id[m.delivery_id]

            # 1. Scope / cap eligibility blocks
            if m.eligible is False:
                flags.append(
                    UncertaintyFlag(
                        category="ineligible_scope",
                        severity="blocking",
                        delivery_id=m.delivery_id,
                        ad_id=m.ad_id,
                        scope_id=m.scope_id,
                        source_id=m.scope_id,
                        message=f"Scope {m.scope_id} ({bundle.scope.region}) is marked ineligible.",
                    )
                )
            elif m.eligible is None:
                flags.append(
                    UncertaintyFlag(
                        category="ineligible_scope",
                        severity="blocking",
                        delivery_id=m.delivery_id,
                        ad_id=m.ad_id,
                        scope_id=m.scope_id,
                        source_id=m.scope_id,
                        message=f"Scope {m.scope_id} has null eligibility (archive/peer scope).",
                    )
                )

            if m.effective_scope_cap_usd is not None and m.effective_scope_cap_usd == 0.0:
                flags.append(
                    UncertaintyFlag(
                        category="zero_cap",
                        severity="blocking",
                        delivery_id=m.delivery_id,
                        ad_id=m.ad_id,
                        scope_id=m.scope_id,
                        source_id=m.scope_id,
                        message=f"Scope {m.scope_id} has a $0 spend cap.",
                    )
                )

            if bundle.effective_ad_limit is not None and bundle.effective_ad_limit.max_spend_usd == 0.0:
                flags.append(
                    UncertaintyFlag(
                        category="zero_cap",
                        severity="blocking",
                        delivery_id=m.delivery_id,
                        ad_id=m.ad_id,
                        scope_id=m.scope_id,
                        source_id=bundle.effective_ad_limit.limit_id,
                        message=(
                            f"Ad {m.ad_id} in {m.scope_id} has $0 cap: "
                            f"{bundle.effective_ad_limit.reason}"
                        ),
                    )
                )

            # 2. Primary outcome pending / zero / unavailable
            out_rep = bundle.primary_outcome_report
            if m.primary.status == "pending":
                settles_on = out_rep.settles_on if out_rep else None
                in_time = (settles_on <= request.decision_deadline) if settles_on else None
                flags.append(
                    UncertaintyFlag(
                        category="pending_outcome",
                        severity="blocking",
                        delivery_id=m.delivery_id,
                        ad_id=m.ad_id,
                        scope_id=m.scope_id,
                        source_id=out_rep.report_id if out_rep else m.delivery_id,
                        message=(
                            f"Primary outcome for {m.ad_id} in {m.scope_id} is pending "
                            f"(expected {settles_on})."
                        ),
                        settles_before_deadline=in_time,
                    )
                )
            elif m.qualifying_outcomes == 0:
                flags.append(
                    UncertaintyFlag(
                        category="zero_outcomes",
                        severity="blocking",
                        delivery_id=m.delivery_id,
                        ad_id=m.ad_id,
                        scope_id=m.scope_id,
                        source_id=out_rep.report_id if out_rep else m.delivery_id,
                        message=f"{m.ad_id} in {m.scope_id} recorded 0 confirmed qualifying outcomes.",
                    )
                )
            elif m.primary.status == "unavailable":
                flags.append(
                    UncertaintyFlag(
                        category="unavailable_metric",
                        severity="blocking",
                        delivery_id=m.delivery_id,
                        ad_id=m.ad_id,
                        scope_id=m.scope_id,
                        source_id=out_rep.report_id if out_rep else m.delivery_id,
                        message=f"Primary metric is unavailable for {m.ad_id} in {m.scope_id}.",
                    )
                )

            # 3. Secondary report pending / unavailable
            sec_rep = bundle.secondary_report
            if m.secondary.status == "pending":
                settles_on = m.secondary.settles_on
                in_time = (settles_on <= request.decision_deadline) if settles_on else None
                flags.append(
                    UncertaintyFlag(
                        category="pending_secondary",
                        severity="blocking",
                        delivery_id=m.delivery_id,
                        ad_id=m.ad_id,
                        scope_id=m.scope_id,
                        source_id=sec_rep.report_id if sec_rep else m.delivery_id,
                        message=(
                            f"Secondary metric {m.secondary.name} for {m.ad_id} in {m.scope_id} "
                            f"is pending (expected {settles_on}, deadline {request.decision_deadline})."
                        ),
                        settles_before_deadline=in_time,
                    )
                )
            elif m.secondary.status == "unavailable":
                flags.append(
                    UncertaintyFlag(
                        category="unavailable_metric",
                        severity="blocking",
                        delivery_id=m.delivery_id,
                        ad_id=m.ad_id,
                        scope_id=m.scope_id,
                        source_id=sec_rep.report_id if sec_rep else m.delivery_id,
                        message=f"Secondary metric {m.secondary.name} is unavailable for {m.ad_id}.",
                    )
                )

            # 4. Sample size checks
            if m.qualifying_outcomes is not None and m.qualifying_outcomes > 0:
                if (
                    min_required_outcomes is not None
                    and m.qualifying_outcomes < min_required_outcomes
                ):
                    flags.append(
                        UncertaintyFlag(
                            category="small_sample",
                            severity="blocking",
                            delivery_id=m.delivery_id,
                            ad_id=m.ad_id,
                            scope_id=m.scope_id,
                            source_id=out_rep.report_id if out_rep else m.delivery_id,
                            message=(
                                f"{m.ad_id} in {m.scope_id} has {m.qualifying_outcomes} confirmed "
                                f"outcomes, below required minimum {min_required_outcomes}."
                            ),
                        )
                    )
                elif m.qualifying_outcomes < self._low_outcome_threshold:
                    flags.append(
                        UncertaintyFlag(
                            category="small_sample",
                            severity="warning",
                            delivery_id=m.delivery_id,
                            ad_id=m.ad_id,
                            scope_id=m.scope_id,
                            source_id=out_rep.report_id if out_rep else m.delivery_id,
                            message=(
                                f"{m.ad_id} in {m.scope_id} has a small outcome sample "
                                f"({m.qualifying_outcomes} outcomes)."
                            ),
                        )
                    )

            if (
                m.secondary.status == "confirmed"
                and 0 < m.secondary.denominator < self._low_denominator_threshold
            ):
                flags.append(
                    UncertaintyFlag(
                        category="small_sample",
                        severity="warning",
                        delivery_id=m.delivery_id,
                        ad_id=m.ad_id,
                        scope_id=m.scope_id,
                        source_id=sec_rep.report_id if sec_rep else m.delivery_id,
                        message=(
                            f"Secondary cohort for {m.ad_id} in {m.scope_id} has small denominator "
                            f"({m.secondary.denominator} reviewed)."
                        ),
                    )
                )

            # 5. Sensitivity calculation for confirmed secondary metrics
            sens = self._compute_sensitivity(m)
            sensitivities[m.delivery_id] = sens
            if sens.perturbed_meets_limit is False and m.secondary.meets_limit is True:
                flags.append(
                    UncertaintyFlag(
                        category="near_limit",
                        severity="info",
                        delivery_id=m.delivery_id,
                        ad_id=m.ad_id,
                        scope_id=m.scope_id,
                        source_id=sec_rep.report_id if sec_rep else m.delivery_id,
                        message=(
                            f"{m.ad_id} in {m.scope_id} passes at {m.secondary.value}% "
                            f"({m.secondary.numerator}/{m.secondary.denominator}), but a 1-event "
                            f"shift moves it to {sens.perturbed_rate_pct}% (breaches {m.secondary.limit}%)."
                        ),
                    )
                )

        has_blocking_on_eligible = any(
            f.severity == "blocking"
            and f.category in ("pending_outcome", "pending_secondary", "zero_outcomes", "small_sample")
            and bundles_by_id[f.delivery_id].scope.eligible is True
            for f in flags
        )

        return UncertaintyReport(
            case_id=request.case_id,
            flags=tuple(flags),
            sensitivities=sensitivities,
            has_blocking_uncertainty_on_candidates=has_blocking_on_eligible,
        )

    @staticmethod
    def _compute_sensitivity(m: AnalyzedDeliveryMetrics) -> DeliverySensitivity:
        sec = m.secondary
        if sec.status != "confirmed" or sec.value is None or sec.numerator is None or sec.denominator <= 0:
            return DeliverySensitivity(
                delivery_id=m.delivery_id,
                ad_id=m.ad_id,
                scope_id=m.scope_id,
                margin_pct=None,
                perturbed_rate_pct=None,
                perturbed_meets_limit=None,
                max_tolerable_numerator=None,
                min_required_numerator=None,
            )

        if sec.operator == "<=":
            margin = round(sec.limit - sec.value, 2)
            perturbed_num = min(sec.denominator, sec.numerator + 1)
            perturbed_rate = round((perturbed_num / sec.denominator) * 100.0, 2)
            perturbed_meets = evaluate_threshold(perturbed_rate, sec.operator, sec.limit)
            max_tolerable = math.floor((sec.limit / 100.0) * sec.denominator + 1e-9)
            return DeliverySensitivity(
                delivery_id=m.delivery_id,
                ad_id=m.ad_id,
                scope_id=m.scope_id,
                margin_pct=margin,
                perturbed_rate_pct=perturbed_rate,
                perturbed_meets_limit=perturbed_meets,
                max_tolerable_numerator=max_tolerable,
                min_required_numerator=None,
            )

        # operator == ">="
        margin = round(sec.value - sec.limit, 2)
        perturbed_num = max(0, sec.numerator - 1)
        perturbed_rate = round((perturbed_num / sec.denominator) * 100.0, 2)
        perturbed_meets = evaluate_threshold(perturbed_rate, sec.operator, sec.limit)
        min_required = math.ceil((sec.limit / 100.0) * sec.denominator - 1e-9)
        return DeliverySensitivity(
            delivery_id=m.delivery_id,
            ad_id=m.ad_id,
            scope_id=m.scope_id,
            margin_pct=margin,
            perturbed_rate_pct=perturbed_rate,
            perturbed_meets_limit=perturbed_meets,
            max_tolerable_numerator=None,
            min_required_numerator=min_required,
        )
