"""Comparison engine for A/B tests, cross-delivery comparability, peers, and video segments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

from ingestion.schema_validator import ABTestArmRecord, MarketingRequest, VideoSegmentMetricRecord
from retrieval.creative_retriever import CreativeAssetBundle
from retrieval.performance_retriever import DeliveryPerformanceBundle
from utils.logging_config import get_logger

from .metric_analyzer import MetricAnalyzer, MetricStatus

logger = get_logger("analysis.comparison_engine")

_CONFOUNDING_PATTERNS: tuple[str, ...] = (
    "audience expansion",
    "replenish",
    "never used",
    "not randomized",
    "non-random",
    "duplicate",
    "overlap",
    "paced to",
    "different offer",
    "separate flight",
    "unmatched",
    "mismatched",
)


@dataclass(frozen=True)
class ComparabilityCheck:
    """Result of checking whether two deliveries are fair to compare directly."""

    delivery_a_id: str
    delivery_b_id: str
    is_comparable: bool
    held_fixed: tuple[str, ...]
    differences: tuple[str, ...]


@dataclass(frozen=True)
class ABArmAnalysis:
    """Aggregated quantitative metrics and pooling validity for one A/B test arm."""

    arm_id: str
    ad_ids: tuple[str, ...]
    delivery_ids: tuple[str, ...]
    can_pool: bool
    pooling_notes: tuple[str, ...]
    spend_usd: float
    qualifying_outcomes: Optional[int]
    outcome_status: MetricStatus
    primary_value: Optional[float]
    secondary_numerator: Optional[int]
    secondary_denominator: int
    secondary_rate_pct: Optional[float]
    secondary_status: MetricStatus
    meets_limit: Optional[bool]
    assignment_methods: tuple[str, ...]
    changed_elements: tuple[str, ...]


@dataclass(frozen=True)
class ABTestAnalysis:
    """Complete analytical assessment of a completed A/B comparison."""

    comparison_id: str
    arms: tuple[ABArmAnalysis, ...]
    held_fixed_notes: tuple[str, ...]
    is_clean_comparison: bool
    isolates_single_change: bool
    validity_issues: tuple[str, ...]


@dataclass(frozen=True)
class PeerBenchmarkEvaluation:
    """Assessment of whether a peer or historical delivery is a valid performance benchmark."""

    delivery_id: str
    ad_id: str
    ad_source: str
    is_valid_benchmark: bool
    reasons: tuple[str, ...]
    spend_usd: float
    qualifying_outcomes: Optional[int]
    primary_value: Optional[float]
    secondary_rate_pct: Optional[float]


@dataclass(frozen=True)
class VideoSegmentInsight:
    """Engagement rates for one timestamp range of a video delivery."""

    segment_report_id: str
    delivery_id: str
    ad_id: str
    timestamp_label: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int
    cta_clicks_per_100_starts: Optional[float]
    completion_rate_pct: Optional[float]


def format_ms_timestamp(ms: int) -> str:
    """Format milliseconds into ``MM:SS`` or ``MM:SS.d`` (e.g., ``7800 -> '00:07.8'``)."""
    total_seconds = ms / 1000.0
    minutes = int(total_seconds // 60)
    rem_seconds = total_seconds - (minutes * 60)
    if abs(rem_seconds - round(rem_seconds)) < 1e-6:
        return f"{minutes:02d}:{int(round(rem_seconds)):02d}"
    return f"{minutes:02d}:{rem_seconds:04.1f}"


class ComparisonEngine:
    """Evaluates comparability, A/B tests, peer benchmarks, and video segment performance."""

    def __init__(self, metric_analyzer: Optional[MetricAnalyzer] = None) -> None:
        self._metric_analyzer = metric_analyzer or MetricAnalyzer()

    @staticmethod
    def check_comparability(
        bundle_a: DeliveryPerformanceBundle,
        bundle_b: DeliveryPerformanceBundle,
    ) -> ComparabilityCheck:
        """Compare delivery dimensions, spend parity, and source type between two deliveries."""
        held_fixed: list[str] = []
        differences: list[str] = []

        sa, sb = bundle_a.scope, bundle_b.scope
        da, db = bundle_a.delivery, bundle_b.delivery

        dim_pairs = [
            ("country", sa.country, sb.country),
            ("region", sa.region, sb.region),
            ("audience", sa.audience, sb.audience),
            ("platform", sa.platform, sb.platform),
            ("channel", sa.channel, sb.channel),
            ("device", sa.device, sb.device),
            ("os", sa.os, sb.os),
            ("language", sa.language, sb.language),
            ("age_band", sa.age_band, sb.age_band),
        ]
        for label, va, vb in dim_pairs:
            if va == vb:
                held_fixed.append(label)
            else:
                differences.append(f"{label}: {va!r} vs {vb!r}")

        if da.delivery_date == db.delivery_date:
            held_fixed.append("delivery_date")
        else:
            differences.append(f"delivery_date: {da.delivery_date} vs {db.delivery_date}")

        max_spend = max(da.spend_usd, db.spend_usd)
        if max_spend > 0 and abs(da.spend_usd - db.spend_usd) / max_spend <= 0.10:
            held_fixed.append("spend")
        else:
            differences.append(f"spend_usd: {da.spend_usd} vs {db.spend_usd}")

        if bundle_a.ad.ad_source != bundle_b.ad.ad_source:
            differences.append(
                f"ad_source: {bundle_a.ad.ad_source} vs {bundle_b.ad.ad_source}"
            )

        critical_diffs = [
            d
            for d in differences
            if d.startswith(("country:", "region:", "audience:", "channel:", "os:", "ad_source:"))
        ]
        return ComparabilityCheck(
            delivery_a_id=da.delivery_id,
            delivery_b_id=db.delivery_id,
            is_comparable=(len(critical_diffs) == 0),
            held_fixed=tuple(held_fixed),
            differences=tuple(differences),
        )

    def analyze_ab_test(
        self,
        comparison_id: str,
        arm_records: tuple[ABTestArmRecord, ...],
        bundles_by_delivery_id: dict[str, DeliveryPerformanceBundle],
        request: MarketingRequest,
    ) -> ABTestAnalysis:
        """Analyze one completed A/B comparison, checking arm pooling validity and confounders."""
        arms_by_id: dict[str, list[ABTestArmRecord]] = {}
        for rec in arm_records:
            arms_by_id.setdefault(rec.arm_id, []).append(rec)

        arm_analyses: list[ABArmAnalysis] = []
        validity_issues: list[str] = []
        held_fixed_notes = tuple(dict.fromkeys(r.held_fixed for r in arm_records))

        for arm_id in sorted(arms_by_id.keys()):
            recs = sorted(arms_by_id[arm_id], key=lambda r: r.delivery_id)
            del_ids = tuple(r.delivery_id for r in recs)
            arm_bundles = [
                bundles_by_delivery_id[did]
                for did in del_ids
                if did in bundles_by_delivery_id
            ]

            pooling_notes: list[str] = []
            can_pool = True

            if len(arm_bundles) != len(del_ids):
                can_pool = False
                pooling_notes.append("One or more deliveries in this arm are missing or postdate as_of.")

            if len(arm_bundles) > 1:
                ad_ids_set = {b.ad.ad_id for b in arm_bundles}
                scopes_set = {
                    (b.scope.region, b.scope.audience, b.scope.channel, b.scope.os)
                    for b in arm_bundles
                }
                if len(ad_ids_set) > 1:
                    can_pool = False
                    pooling_notes.append(f"Arm mixes multiple ad IDs: {sorted(ad_ids_set)}.")
                if len(scopes_set) > 1:
                    can_pool = False
                    pooling_notes.append("Arm deliveries span different audiences, regions, or channels.")

            # Check assignment text for confounding / non-random replenishment
            for rec in recs:
                combined = f"{rec.assignment_method} {rec.held_fixed}".lower()
                for pattern in _CONFOUNDING_PATTERNS:
                    if pattern in combined:
                        can_pool = False
                        pooling_notes.append(
                            f"Potential confounder in {arm_id} ({rec.delivery_id}): matched {pattern!r}."
                        )
                        break

            if arm_bundles:
                pooled = self._metric_analyzer.compute_pooled_metrics(arm_bundles, request)
                ad_ids = tuple(dict.fromkeys(b.ad.ad_id for b in arm_bundles))
                arm_analyses.append(
                    ABArmAnalysis(
                        arm_id=arm_id,
                        ad_ids=ad_ids,
                        delivery_ids=del_ids,
                        can_pool=can_pool,
                        pooling_notes=tuple(dict.fromkeys(pooling_notes)),
                        spend_usd=float(pooled["spend_usd"]),  # type: ignore[arg-type]
                        qualifying_outcomes=pooled["qualifying_outcomes"],  # type: ignore[arg-type]
                        outcome_status=pooled["outcome_status"],  # type: ignore[arg-type]
                        primary_value=pooled["primary_value"],  # type: ignore[arg-type]
                        secondary_numerator=pooled["secondary_numerator"],  # type: ignore[arg-type]
                        secondary_denominator=int(pooled["secondary_denominator"]),  # type: ignore[arg-type]
                        secondary_rate_pct=pooled["secondary_rate_pct"],  # type: ignore[arg-type]
                        secondary_status=pooled["secondary_status"],  # type: ignore[arg-type]
                        meets_limit=pooled["meets_limit"],  # type: ignore[arg-type]
                        assignment_methods=tuple(dict.fromkeys(r.assignment_method for r in recs)),
                        changed_elements=tuple(dict.fromkeys(r.changed_element for r in recs)),
                    )
                )

            if not can_pool:
                validity_issues.extend(pooling_notes)

        # Cross-arm comparability check for 1-to-1 single-delivery arms
        if len(arm_analyses) >= 2:
            first_del = arm_analyses[0].delivery_ids[0] if arm_analyses[0].delivery_ids else None
            for other in arm_analyses[1:]:
                other_del = other.delivery_ids[0] if other.delivery_ids else None
                if first_del in bundles_by_delivery_id and other_del in bundles_by_delivery_id:
                    comp = self.check_comparability(
                        bundles_by_delivery_id[first_del],
                        bundles_by_delivery_id[other_del],
                    )
                    if not comp.is_comparable:
                        validity_issues.append(
                            f"Cross-arm scope difference: {', '.join(comp.differences)}"
                        )

        changed_text = " ".join(r.changed_element.lower() for r in arm_records)
        isolates_single = not any(
            kw in changed_text for kw in ("both ", "multiple ", "and also ", "flavor and")
        )

        is_clean = len(validity_issues) == 0 and all(a.can_pool for a in arm_analyses)

        return ABTestAnalysis(
            comparison_id=comparison_id,
            arms=tuple(arm_analyses),
            held_fixed_notes=held_fixed_notes,
            is_clean_comparison=is_clean,
            isolates_single_change=isolates_single,
            validity_issues=tuple(dict.fromkeys(validity_issues)),
        )

    def evaluate_peer_benchmark(
        self,
        peer_bundle: DeliveryPerformanceBundle,
        client_bundles: Iterable[DeliveryPerformanceBundle],
        request: MarketingRequest,
    ) -> PeerBenchmarkEvaluation:
        """Assess whether a referenced peer or archive delivery is a valid benchmark."""
        reasons: list[str] = []
        analyzed = self._metric_analyzer.analyze_bundle(peer_bundle, request)

        if peer_bundle.ad.ad_source == "peer":
            reasons.append(
                f"Ad {peer_bundle.ad.ad_id} is a peer creative ({peer_bundle.ad.brand}), not a client ad."
            )
        if peer_bundle.scope.eligible is not True:
            reasons.append(
                f"Scope {peer_bundle.scope.scope_id} has eligible={peer_bundle.scope.eligible}."
            )

        if peer_bundle.primary_outcome_report is None:
            reasons.append(
                f"Missing client success_event {request.success_event!r}; cannot compare outcomes directly."
            )
        elif peer_bundle.primary_outcome_report.measurement_definition:
            reasons.append(
                f"Outcome definition note: {peer_bundle.primary_outcome_report.measurement_definition}"
            )

        if peer_bundle.secondary_report is None:
            reasons.append(
                f"Missing client secondary metric {request.secondary_metric!r}."
            )

        # Check comparability against eligible client deliveries
        eligible_clients = [b for b in client_bundles if b.scope.eligible is True]
        if eligible_clients:
            comparable_any = False
            sample_diffs: list[str] = []
            for cb in eligible_clients:
                chk = self.check_comparability(peer_bundle, cb)
                if chk.is_comparable:
                    comparable_any = True
                    break
                sample_diffs = list(chk.differences)
            if not comparable_any and sample_diffs:
                reasons.append(f"Differs from eligible client scopes on: {', '.join(sample_diffs)}.")

        is_valid = (
            peer_bundle.primary_outcome_report is not None
            and peer_bundle.secondary_report is not None
            and analyzed.primary.status == "confirmed"
            and analyzed.secondary.status == "confirmed"
            and peer_bundle.ad.ad_source != "peer"
            and peer_bundle.scope.eligible is True
        )

        return PeerBenchmarkEvaluation(
            delivery_id=peer_bundle.delivery.delivery_id,
            ad_id=peer_bundle.ad.ad_id,
            ad_source=peer_bundle.ad.ad_source,
            is_valid_benchmark=is_valid,
            reasons=tuple(reasons),
            spend_usd=analyzed.spend_usd,
            qualifying_outcomes=analyzed.qualifying_outcomes,
            primary_value=analyzed.primary.value,
            secondary_rate_pct=analyzed.secondary.value,
        )

    @staticmethod
    def analyze_video_segments(
        creative_bundle: CreativeAssetBundle,
    ) -> dict[str, tuple[VideoSegmentInsight, ...]]:
        """Compute CTA-click rates and retention per timestamp window for video deliveries."""
        results: dict[str, tuple[VideoSegmentInsight, ...]] = {}
        for del_id, segments in creative_bundle.video_segments_by_delivery.items():
            insights: list[VideoSegmentInsight] = []
            for seg in segments:
                cta_rate = (
                    round((seg.cta_clicks / seg.playbacks_at_start) * 100.0, 2)
                    if seg.playbacks_at_start > 0
                    else None
                )
                retention = (
                    round((seg.playbacks_at_end / seg.playbacks_at_start) * 100.0, 2)
                    if seg.playbacks_at_start > 0
                    else None
                )
                label = (
                    f"{format_ms_timestamp(seg.segment_start_ms)}–"
                    f"{format_ms_timestamp(seg.segment_end_ms)}"
                )
                insights.append(
                    VideoSegmentInsight(
                        segment_report_id=seg.segment_report_id,
                        delivery_id=del_id,
                        ad_id=creative_bundle.ad.ad_id,
                        timestamp_label=label,
                        segment_start_ms=seg.segment_start_ms,
                        segment_end_ms=seg.segment_end_ms,
                        playbacks_at_start=seg.playbacks_at_start,
                        playbacks_at_end=seg.playbacks_at_end,
                        cta_clicks=seg.cta_clicks,
                        cta_clicks_per_100_starts=cta_rate,
                        completion_rate_pct=retention,
                    )
                )
            results[del_id] = tuple(insights)
        return results
