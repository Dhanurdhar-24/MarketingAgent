"""Deterministic calculation of primary objectives and secondary constraint metrics."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Iterable, Literal, Optional

from ingestion.schema_validator import AdLimitRecord, MarketingRequest
from retrieval.performance_retriever import DeliveryPerformanceBundle
from utils.logging_config import get_logger

logger = get_logger("analysis.metric_analyzer")

MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


@dataclass(frozen=True)
class PrimaryMetricResult:
    """Computed primary optimization metric for a delivery or pooled cohort."""

    name: str
    value: Optional[float]
    unit: Literal["USD", "count"]
    status: MetricStatus
    net_value_per_spend_dollar: Optional[float] = None


@dataclass(frozen=True)
class SecondaryMetricResult:
    """Computed secondary guardrail metric and threshold evaluation."""

    name: str
    value: Optional[float]
    unit: Literal["percent"]
    status: MetricStatus
    numerator: Optional[int]
    denominator: int
    operator: Literal["<=", ">="]
    limit: float
    meets_limit: Optional[bool]
    window_days: Optional[int] = None
    settles_on: Optional[date] = None


@dataclass(frozen=True)
class AnalyzedDeliveryMetrics:
    """Complete deterministic metric summary for a single delivery bundle."""

    delivery_id: str
    ad_id: str
    scope_id: str
    eligible: Optional[bool]
    spend_usd: float
    impressions: int
    clicks: int
    ctr_pct: Optional[float]
    qualifying_outcomes: Optional[int]
    funnel_counts: dict[str, Optional[int]]
    primary: PrimaryMetricResult
    secondary: SecondaryMetricResult
    effective_scope_cap_usd: Optional[float]
    effective_ad_cap_usd: Optional[float]
    is_actionable: bool


def extract_ad_contribution_terms(
    question: str,
    ad_limits: Iterable[AdLimitRecord] = (),
) -> dict[str, float]:
    """Extract per-ad signed contribution USD values from request text or ad limits.

    Supports patterns such as ``"$22 per qualifying unit for ad_09 and $25 for ad_11"``
    or ``ad_limits.reason`` phrasing like ``"Contribution is $9.20 per qualifying order"``.
    """
    terms: dict[str, float] = {}
    limits_list = list(ad_limits)
    sources = [question, *(lim.reason for lim in limits_list if lim.reason)]
    patterns = (
        r"\$(\d+(?:\.\d+)?)\s+(?:per\s+[a-z\s]+\s+)?for\s+(ad_\d+)\b",
        r"\b(ad_\d+)\s+(?:has|at|is|=|:)\s*\$(\d+(?:\.\d+)?)",
    )
    for text in sources:
        for amount_str, ad_id in re.findall(patterns[0], text, flags=re.IGNORECASE):
            terms.setdefault(ad_id, float(amount_str))
        for ad_id, amount_str in re.findall(patterns[1], text, flags=re.IGNORECASE):
            terms.setdefault(ad_id, float(amount_str))

    # Also bind ad-specific contribution terms in ad_limits.reason to lim.ad_id
    for lim in limits_list:
        if not lim.reason or lim.ad_id in terms:
            continue
        m = re.search(
            r"contribution\s+(?:is\s+)?\$(\d+(?:\.\d+)?)\s+per\s+qualifying",
            lim.reason,
            flags=re.IGNORECASE,
        )
        if m:
            terms[lim.ad_id] = float(m.group(1))
    return terms


def evaluate_threshold(
    value: float,
    operator: Literal["<=", ">="],
    limit: float,
) -> bool:
    """Evaluate a percentage metric against ``<=`` or ``>=`` limit."""
    if operator == "<=":
        return value <= limit
    if operator == ">=":
        return value >= limit
    raise ValueError(f"Unsupported secondary operator: {operator!r}")


class MetricAnalyzer:
    """Calculates primary and secondary metrics directly from observed counts and spend."""

    def analyze_bundle(
        self,
        bundle: DeliveryPerformanceBundle,
        request: MarketingRequest,
        ad_contribution_overrides: Optional[dict[str, float]] = None,
    ) -> AnalyzedDeliveryMetrics:
        """Analyze one ``DeliveryPerformanceBundle`` for ``request``."""
        d = bundle.delivery
        ctr_pct = round((d.clicks / d.impressions) * 100.0, 2) if d.impressions > 0 else None

        funnel_counts = {f.event: f.count for f in bundle.funnel_reports}
        outcome_rep = bundle.primary_outcome_report
        qualifying_outcomes = outcome_rep.count if outcome_rep is not None else None

        unit_value = (
            ad_contribution_overrides.get(d.ad_id)
            if ad_contribution_overrides and d.ad_id in ad_contribution_overrides
            else request.outcome_value_usd
        )
        incentive_cost = request.incentive_cost_usd or 0.0

        primary = self._compute_primary(
            objective=request.objective,
            spend_usd=d.spend_usd,
            qualifying_outcomes=qualifying_outcomes,
            outcome_settles_on=outcome_rep.settles_on if outcome_rep else None,
            as_of=request.as_of,
            unit_value_usd=unit_value,
            incentive_cost_usd=incentive_cost,
        )
        secondary = self._compute_secondary(bundle=bundle, request=request)

        scope_cap = bundle.scope.max_spend_usd
        ad_cap = bundle.effective_ad_limit.max_spend_usd if bundle.effective_ad_limit else None

        is_actionable = (
            bundle.scope.eligible is True
            and (scope_cap is None or scope_cap > 0.0)
            and (ad_cap is None or ad_cap > 0.0)
            and primary.status == "confirmed"
            and primary.value is not None
            and secondary.status == "confirmed"
            and secondary.meets_limit is True
            and (qualifying_outcomes is not None and qualifying_outcomes > 0)
            and (request.objective != "net_value" or primary.value > 0.0)
        )

        return AnalyzedDeliveryMetrics(
            delivery_id=d.delivery_id,
            ad_id=d.ad_id,
            scope_id=d.scope_id,
            eligible=bundle.scope.eligible,
            spend_usd=d.spend_usd,
            impressions=d.impressions,
            clicks=d.clicks,
            ctr_pct=ctr_pct,
            qualifying_outcomes=qualifying_outcomes,
            funnel_counts=funnel_counts,
            primary=primary,
            secondary=secondary,
            effective_scope_cap_usd=scope_cap,
            effective_ad_cap_usd=ad_cap,
            is_actionable=is_actionable,
        )

    def analyze_all(
        self,
        bundles: Iterable[DeliveryPerformanceBundle],
        request: MarketingRequest,
    ) -> list[AnalyzedDeliveryMetrics]:
        """Analyze a collection of delivery bundles for a request."""
        bundle_list = list(bundles)
        limits = [b.effective_ad_limit for b in bundle_list if b.effective_ad_limit is not None]
        ad_terms = extract_ad_contribution_terms(request.question, limits)
        return [
            self.analyze_bundle(b, request, ad_contribution_overrides=ad_terms)
            for b in bundle_list
        ]

    def compute_pooled_metrics(
        self,
        bundles: Iterable[DeliveryPerformanceBundle],
        request: MarketingRequest,
    ) -> dict[str, object]:
        """Pool raw spend, outcomes, and secondary numerators/denominators across deliveries."""
        bundle_list = list(bundles)
        total_spend = round(sum(b.delivery.spend_usd for b in bundle_list), 2)

        outcome_reps = [b.primary_outcome_report for b in bundle_list]
        if not bundle_list or any(r is None for r in outcome_reps):
            total_outcomes: Optional[int] = None
            outcome_status: MetricStatus = "unavailable"
        elif any(r.count is None for r in outcome_reps if r is not None):
            total_outcomes = None
            outcome_status = "pending"
        else:
            total_outcomes = sum(r.count for r in outcome_reps if r is not None and r.count is not None)
            outcome_status = "confirmed"

        sec_reps = [b.secondary_report for b in bundle_list]
        if not bundle_list or any(s is None for s in sec_reps):
            sec_num: Optional[int] = None
            sec_den = 0
            sec_status: MetricStatus = "unavailable"
        elif any(s.numerator is None for s in sec_reps if s is not None):
            sec_num = None
            sec_den = sum(s.denominator for s in sec_reps if s is not None)
            sec_status = "pending"
        else:
            sec_num = sum(s.numerator for s in sec_reps if s is not None and s.numerator is not None)
            sec_den = sum(s.denominator for s in sec_reps if s is not None)
            sec_status = "confirmed" if sec_den > 0 else "unavailable"

        sec_rate = (
            round((sec_num / sec_den) * 100.0, 2)
            if sec_status == "confirmed" and sec_num is not None and sec_den > 0
            else None
        )
        meets_limit = (
            evaluate_threshold(sec_rate, request.secondary_operator, request.secondary_limit_pct)
            if sec_rate is not None
            else None
        )

        primary_val: Optional[float] = None
        if outcome_status == "confirmed" and total_outcomes is not None:
            if request.objective == "cost_per_outcome" and total_outcomes > 0:
                primary_val = round(total_spend / total_outcomes, 2)
            elif request.objective == "max_confirmed_outcomes":
                primary_val = float(total_outcomes)
            elif request.objective == "net_value" and request.outcome_value_usd is not None:
                net_unit = request.outcome_value_usd - (request.incentive_cost_usd or 0.0)
                primary_val = round(net_unit * total_outcomes - total_spend, 2)

        return {
            "delivery_ids": [b.delivery.delivery_id for b in bundle_list],
            "spend_usd": total_spend,
            "qualifying_outcomes": total_outcomes,
            "outcome_status": outcome_status,
            "primary_value": primary_val,
            "secondary_numerator": sec_num,
            "secondary_denominator": sec_den,
            "secondary_rate_pct": sec_rate,
            "secondary_status": sec_status,
            "meets_limit": meets_limit,
        }

    @staticmethod
    def _compute_primary(
        objective: Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"],
        spend_usd: float,
        qualifying_outcomes: Optional[int],
        outcome_settles_on: Optional[date],
        as_of: date,
        unit_value_usd: Optional[float],
        incentive_cost_usd: float,
    ) -> PrimaryMetricResult:
        unit: Literal["USD", "count"] = (
            "count" if objective == "max_confirmed_outcomes" else "USD"
        )
        if qualifying_outcomes is None:
            status: MetricStatus = (
                "pending" if (outcome_settles_on and outcome_settles_on > as_of) else "unavailable"
            )
            return PrimaryMetricResult(name=objective, value=None, unit=unit, status=status)

        if objective == "cost_per_outcome":
            if qualifying_outcomes == 0:
                return PrimaryMetricResult(
                    name=objective, value=None, unit="USD", status="unavailable"
                )
            return PrimaryMetricResult(
                name=objective,
                value=round(spend_usd / qualifying_outcomes, 2),
                unit="USD",
                status="confirmed",
            )

        if objective == "max_confirmed_outcomes":
            return PrimaryMetricResult(
                name=objective,
                value=float(qualifying_outcomes),
                unit="count",
                status="confirmed",
            )

        # net_value objective
        if unit_value_usd is None:
            return PrimaryMetricResult(
                name=objective, value=None, unit="USD", status="unavailable"
            )
        net_val = round((unit_value_usd - incentive_cost_usd) * qualifying_outcomes - spend_usd, 2)
        net_per_dollar = round(net_val / spend_usd, 4) if spend_usd > 0 else None
        return PrimaryMetricResult(
            name=objective,
            value=net_val,
            unit="USD",
            status="confirmed",
            net_value_per_spend_dollar=net_per_dollar,
        )

    @staticmethod
    def _compute_secondary(
        bundle: DeliveryPerformanceBundle,
        request: MarketingRequest,
    ) -> SecondaryMetricResult:
        srep = bundle.secondary_report
        if srep is None:
            return SecondaryMetricResult(
                name=request.secondary_metric,
                value=None,
                unit="percent",
                status="unavailable",
                numerator=None,
                denominator=0,
                operator=request.secondary_operator,
                limit=request.secondary_limit_pct,
                meets_limit=None,
            )

        if srep.numerator is None:
            status: MetricStatus = (
                "pending"
                if (srep.settles_on and srep.settles_on > request.as_of) or srep.settles_on is not None
                else "unavailable"
            )
            return SecondaryMetricResult(
                name=request.secondary_metric,
                value=None,
                unit="percent",
                status=status,
                numerator=None,
                denominator=srep.denominator,
                operator=request.secondary_operator,
                limit=request.secondary_limit_pct,
                meets_limit=None,
                window_days=srep.window_days,
                settles_on=srep.settles_on,
            )

        if srep.denominator == 0:
            return SecondaryMetricResult(
                name=request.secondary_metric,
                value=None,
                unit="percent",
                status="unavailable",
                numerator=srep.numerator,
                denominator=0,
                operator=request.secondary_operator,
                limit=request.secondary_limit_pct,
                meets_limit=None,
                window_days=srep.window_days,
                settles_on=srep.settles_on,
            )

        rate = round((srep.numerator / srep.denominator) * 100.0, 2)
        meets = evaluate_threshold(rate, request.secondary_operator, request.secondary_limit_pct)
        return SecondaryMetricResult(
            name=request.secondary_metric,
            value=rate,
            unit="percent",
            status="confirmed",
            numerator=srep.numerator,
            denominator=srep.denominator,
            operator=request.secondary_operator,
            limit=request.secondary_limit_pct,
            meets_limit=meets,
            window_days=srep.window_days,
            settles_on=srep.settles_on,
        )
