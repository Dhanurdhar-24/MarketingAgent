"""Cutoff-aware retrieval for deliveries, outcomes, secondary metrics, limits, and A/B tests."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal, Optional

from ingestion.data_loader import DatasetCorpus
from ingestion.schema_validator import (
    ABTestArmRecord,
    AdLimitRecord,
    AdRecord,
    CaseScopeRecord,
    DeliveryRecord,
    MarketingRequest,
    OutcomeReportRecord,
    SecondaryReportRecord,
)
from utils.logging_config import get_logger

from .brief_retriever import RetrievalError

logger = get_logger("retrieval.performance_retriever")


@dataclass(frozen=True)
class DeliveryQueryFilter:
    """Reusable filter specification for querying historical ad deliveries."""

    as_of: date
    case_id: Optional[str] = None
    campaign_id: Optional[str] = None
    scope_id: Optional[str] = None
    ad_id: Optional[str] = None
    ad_source: Optional[Literal["campaign", "peer"]] = None
    market_region: Optional[str] = None
    date_from: Optional[date] = None
    date_to: Optional[date] = None
    eligible_only: bool = False
    require_outcome_event: Optional[str] = None
    require_secondary_metric: Optional[str] = None


@dataclass(frozen=True)
class DeliveryPerformanceBundle:
    """All cutoff-compliant evidence associated with a single ``DeliveryRecord``."""

    delivery: DeliveryRecord
    scope: CaseScopeRecord
    ad: AdRecord
    primary_outcome_report: Optional[OutcomeReportRecord]
    funnel_reports: tuple[OutcomeReportRecord, ...]
    other_outcome_reports: tuple[OutcomeReportRecord, ...]
    secondary_report: Optional[SecondaryReportRecord]
    all_secondary_reports: tuple[SecondaryReportRecord, ...]
    effective_ad_limit: Optional[AdLimitRecord]


@dataclass(frozen=True)
class RetrievedPerformance:
    """Complete cutoff-filtered performance dataset retrieved for one request."""

    case_id: str
    as_of: date
    scopes: tuple[CaseScopeRecord, ...]
    delivery_bundles: tuple[DeliveryPerformanceBundle, ...]
    referenced_bundles: tuple[DeliveryPerformanceBundle, ...]
    ab_tests: dict[str, tuple[ABTestArmRecord, ...]]
    ab_test_delivery_bundles: dict[str, DeliveryPerformanceBundle]


class PerformanceRetriever:
    """Queries and joins cutoff-filtered performance evidence from ``DatasetCorpus``."""

    def __init__(self, corpus: DatasetCorpus) -> None:
        self._corpus = corpus

    def query_deliveries(self, flt: DeliveryQueryFilter) -> list[DeliveryRecord]:
        """Filter deliveries across campaign, case, ad, market, date, and metric dimensions."""
        candidates: list[DeliveryRecord]
        if flt.scope_id is not None:
            candidates = list(self._corpus.deliveries_by_scope.get(flt.scope_id, ()))
        elif flt.case_id is not None:
            case_scopes = self._corpus.scopes_by_case.get(flt.case_id, ())
            candidates = [
                d
                for sc in case_scopes
                for d in self._corpus.deliveries_by_scope.get(sc.scope_id, ())
            ]
        else:
            candidates = list(self._corpus.deliveries)

        matched: list[DeliveryRecord] = []
        region_needle = flt.market_region.strip().lower() if flt.market_region else None

        for d in candidates:
            if d.delivery_date > flt.as_of:
                continue
            if flt.date_from is not None and d.delivery_date < flt.date_from:
                continue
            if flt.date_to is not None and d.delivery_date > flt.date_to:
                continue
            if flt.ad_id is not None and d.ad_id != flt.ad_id:
                continue

            scope = self._corpus.scopes_by_id[d.scope_id]
            ad = self._corpus.ads_by_id[d.ad_id]

            if flt.eligible_only and scope.eligible is not True:
                continue
            if flt.campaign_id is not None and ad.campaign_id != flt.campaign_id:
                continue
            if flt.ad_source is not None and ad.ad_source != flt.ad_source:
                continue
            if region_needle is not None and region_needle not in scope.region.lower():
                continue

            if flt.require_outcome_event is not None:
                outcomes = self.get_latest_outcome_reports(d.delivery_id, flt.as_of)
                if not any(
                    o.stage == "outcome" and o.event == flt.require_outcome_event
                    for o in outcomes
                ):
                    continue

            if flt.require_secondary_metric is not None:
                secs = self.get_latest_secondary_reports(d.delivery_id, flt.as_of)
                if not any(s.metric == flt.require_secondary_metric for s in secs):
                    continue

            matched.append(d)

        return sorted(matched, key=lambda d: (d.delivery_date, d.delivery_id))

    def get_latest_outcome_reports(
        self,
        delivery_id: str,
        as_of: date,
    ) -> list[OutcomeReportRecord]:
        """Return latest snapshot per ``(stage, event)`` for ``delivery_id`` on or before ``as_of``."""
        raw = [
            o
            for o in self._corpus.outcomes_by_delivery.get(delivery_id, ())
            if o.reported_on <= as_of
        ]
        latest_by_key: dict[tuple[str, str], OutcomeReportRecord] = {}
        for rec in sorted(raw, key=lambda r: (r.reported_on, r.report_id)):
            latest_by_key[(rec.stage, rec.event)] = rec
        return sorted(latest_by_key.values(), key=lambda r: (r.stage, r.event, r.report_id))

    def get_latest_secondary_reports(
        self,
        delivery_id: str,
        as_of: date,
    ) -> list[SecondaryReportRecord]:
        """Return latest snapshot per ``metric`` for ``delivery_id`` on or before ``as_of``."""
        raw = [
            s
            for s in self._corpus.secondary_by_delivery.get(delivery_id, ())
            if s.reported_on <= as_of
        ]
        latest_by_metric: dict[str, SecondaryReportRecord] = {}
        for rec in sorted(raw, key=lambda r: (r.reported_on, r.report_id)):
            latest_by_metric[rec.metric] = rec
        return sorted(latest_by_metric.values(), key=lambda r: (r.metric, r.report_id))

    def get_effective_ad_limit(
        self,
        scope_id: str,
        ad_id: str,
        as_of: date,
    ) -> Optional[AdLimitRecord]:
        """Return the latest ``AdLimitRecord`` effective and reported on or before ``as_of``."""
        candidates = [
            lim
            for lim in self._corpus.limits_by_scope_ad.get((scope_id, ad_id), ())
            if lim.effective_on <= as_of and lim.reported_on <= as_of
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda lim: (lim.effective_on, lim.reported_on, lim.limit_id))

    def build_delivery_bundle(
        self,
        delivery: DeliveryRecord,
        as_of: date,
        success_event: Optional[str] = None,
        secondary_metric: Optional[str] = None,
    ) -> DeliveryPerformanceBundle:
        """Assemble all cutoff-compliant reports and limits for one ``DeliveryRecord``."""
        scope = self._corpus.scopes_by_id[delivery.scope_id]
        ad = self._corpus.ads_by_id[delivery.ad_id]
        outcomes = self.get_latest_outcome_reports(delivery.delivery_id, as_of)
        secondaries = self.get_latest_secondary_reports(delivery.delivery_id, as_of)
        ad_limit = self.get_effective_ad_limit(delivery.scope_id, delivery.ad_id, as_of)

        primary_outcome: Optional[OutcomeReportRecord] = None
        funnel: list[OutcomeReportRecord] = []
        other_outcomes: list[OutcomeReportRecord] = []

        for rep in outcomes:
            if rep.stage == "funnel":
                funnel.append(rep)
            elif success_event is not None and rep.event == success_event:
                primary_outcome = rep
            else:
                other_outcomes.append(rep)

        matching_secondary: Optional[SecondaryReportRecord] = None
        if secondary_metric is not None:
            for srep in secondaries:
                if srep.metric == secondary_metric:
                    matching_secondary = srep
                    break

        return DeliveryPerformanceBundle(
            delivery=delivery,
            scope=scope,
            ad=ad,
            primary_outcome_report=primary_outcome,
            funnel_reports=tuple(funnel),
            other_outcome_reports=tuple(other_outcomes),
            secondary_report=matching_secondary,
            all_secondary_reports=tuple(secondaries),
            effective_ad_limit=ad_limit,
        )

    def retrieve_for_case(
        self,
        request: MarketingRequest,
        referenced_delivery_ids: tuple[str, ...] = (),
    ) -> RetrievedPerformance:
        """Retrieve all cutoff-compliant scopes, deliveries, reports, and A/B tests for a request."""
        case_scopes = self._corpus.scopes_by_case.get(request.case_id)
        if not case_scopes:
            raise RetrievalError(f"No scopes found for case_id={request.case_id!r}")

        deliveries = self.query_deliveries(
            DeliveryQueryFilter(as_of=request.as_of, case_id=request.case_id)
        )
        bundles = [
            self.build_delivery_bundle(
                delivery=d,
                as_of=request.as_of,
                success_event=request.success_event,
                secondary_metric=request.secondary_metric,
            )
            for d in deliveries
        ]
        bundles_by_del_id = {b.delivery.delivery_id: b for b in bundles}

        # Include explicitly referenced peer/archive deliveries if reported by as_of
        ref_bundles: list[DeliveryPerformanceBundle] = []
        for ref_id in referenced_delivery_ids:
            if ref_id in bundles_by_del_id:
                continue
            ref_del = self._corpus.deliveries_by_id.get(ref_id)
            if ref_del is None:
                logger.warning("Referenced %s in %s does not exist in delivery_report", ref_id, request.case_id)
                continue
            if ref_del.delivery_date > request.as_of:
                logger.warning("Referenced %s in %s postdates as_of=%s", ref_id, request.case_id, request.as_of)
                continue
            ref_bundles.append(
                self.build_delivery_bundle(
                    delivery=ref_del,
                    as_of=request.as_of,
                    success_event=request.success_event,
                    secondary_metric=request.secondary_metric,
                )
            )

        # Gather completed A/B comparisons touching any case delivery or referenced delivery
        touch_ids = set(bundles_by_del_id.keys()) | {b.delivery.delivery_id for b in ref_bundles}
        matched_comp_ids: set[str] = set()
        for did in touch_ids:
            for arm in self._corpus.ab_tests_by_delivery.get(did, ()):
                if arm.reported_on <= request.as_of:
                    matched_comp_ids.add(arm.comparison_id)

        ab_tests: dict[str, tuple[ABTestArmRecord, ...]] = {}
        ab_extra_bundles: dict[str, DeliveryPerformanceBundle] = {}

        for comp_id in sorted(matched_comp_ids):
            arms = sorted(
                (a for a in self._corpus.ab_tests_by_id[comp_id] if a.reported_on <= request.as_of),
                key=lambda a: (a.arm_id, a.delivery_id),
            )
            if not arms:
                continue
            ab_tests[comp_id] = tuple(arms)
            for arm in arms:
                did = arm.delivery_id
                if did in bundles_by_del_id:
                    ab_extra_bundles[did] = bundles_by_del_id[did]
                elif did not in ab_extra_bundles:
                    arm_del = self._corpus.deliveries_by_id[did]
                    if arm_del.delivery_date <= request.as_of:
                        ab_extra_bundles[did] = self.build_delivery_bundle(
                            delivery=arm_del,
                            as_of=request.as_of,
                            success_event=request.success_event,
                            secondary_metric=request.secondary_metric,
                        )

        logger.debug(
            "Retrieved performance for %s: %d scopes, %d deliveries, %d ref_deliveries, %d ab_tests",
            request.case_id,
            len(case_scopes),
            len(bundles),
            len(ref_bundles),
            len(ab_tests),
        )

        return RetrievedPerformance(
            case_id=request.case_id,
            as_of=request.as_of,
            scopes=tuple(sorted(case_scopes, key=lambda s: s.scope_id)),
            delivery_bundles=tuple(bundles),
            referenced_bundles=tuple(ref_bundles),
            ab_tests=ab_tests,
            ab_test_delivery_bundles=ab_extra_bundles,
        )
