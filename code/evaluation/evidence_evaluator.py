"""Evaluator for retrieval accuracy, cutoff compliance, and citation grounding."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Optional

from ingestion.data_loader import DatasetCorpus
from ingestion.schema_validator import MarketingRequest
from retrieval.brief_retriever import BriefRetriever
from retrieval.performance_retriever import PerformanceRetriever, RetrievedPerformance
from utils.logging_config import get_logger

logger = get_logger("evaluation.evidence_evaluator")


@dataclass(frozen=True)
class EvidenceCheckResult:
    """Audit outcome for evidence retrieval, temporal cutoffs, and citations."""

    passed: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    valid_source_ids: frozenset[str]


class EvidenceEvaluator:
    """Verifies that a plan retrieved the right scope/reports by ``as_of`` without hallucinating IDs."""

    def __init__(self, corpus: DatasetCorpus) -> None:
        self._corpus = corpus
        self._brief_retriever = BriefRetriever(corpus)
        self._perf_retriever = PerformanceRetriever(corpus)

    def evaluate(
        self,
        request: MarketingRequest,
        output_row: dict[str, str],
        trace: Optional[dict[str, Any]] = None,
    ) -> EvidenceCheckResult:
        """Evaluate retrieval accuracy, cutoff enforcement, and citation validity."""
        errors: list[str] = []
        warnings: list[str] = []

        brief_ctx = self._brief_retriever.retrieve_for_request(request)
        perf = self._perf_retriever.retrieve_for_case(
            request=request,
            referenced_delivery_ids=brief_ctx.referenced_delivery_ids,
        )

        allowed_source_ids = self._collect_allowed_source_ids(request, perf, brief_ctx)

        # 1. Check trace retrieval accuracy and cutoff compliance when trace is provided
        if trace is not None:
            retrieved = trace.get("retrieved") or {}
            expected_scopes = {s.scope_id for s in perf.scopes}
            got_scopes = set(retrieved.get("scope_ids") or ())
            if got_scopes != expected_scopes:
                errors.append(
                    f"Trace scopes mismatch: expected {sorted(expected_scopes)}, got {sorted(got_scopes)}."
                )

            expected_dels = {b.delivery.delivery_id for b in perf.delivery_bundles}
            got_dels = set(retrieved.get("delivery_ids") or ())
            leaked_dels = got_dels - expected_dels
            if leaked_dels:
                errors.append(
                    f"Trace leaked deliveries outside case/cutoff: {sorted(leaked_dels)}."
                )
            missing_dels = expected_dels - got_dels
            if missing_dels:
                errors.append(
                    f"Trace missed expected cutoff deliveries: {sorted(missing_dels)}."
                )

            expected_ab = set(perf.ab_tests.keys())
            got_ab = set(retrieved.get("ab_test_ids") or ())
            if got_ab - expected_ab:
                errors.append(
                    f"Trace leaked A/B tests past cutoff: {sorted(got_ab - expected_ab)}."
                )

        # 2. Validate evidence_refs_json citations and check for post-cutoff leakage
        try:
            refs = json.loads(output_row.get("evidence_refs_json", "[]"))
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid evidence_refs_json: {exc}")
            refs = []

        if not isinstance(refs, list):
            errors.append("evidence_refs_json must be a JSON array.")
            refs = []
        elif len(refs) == 0:
            errors.append("evidence_refs_json is empty; every plan must cite supporting evidence.")

        cited_ids: set[str] = set()
        for idx, ref in enumerate(refs):
            if not isinstance(ref, dict):
                errors.append(f"evidence_refs_json[{idx}] is not an object.")
                continue
            sid = str(ref.get("source_id", "")).strip()
            detail = str(ref.get("detail", "")).strip()
            if not sid or not detail:
                errors.append(f"evidence_refs_json[{idx}] missing non-empty source_id or detail.")
                continue
            cited_ids.add(sid)

            # Check temporal leakage on known report/limit/test IDs
            leak_reason = self._check_source_cutoff_leak(sid, request)
            if leak_reason:
                errors.append(leak_reason)
                continue

            if sid not in allowed_source_ids:
                errors.append(
                    f"Citation {sid!r} in evidence_refs_json does not match any retrieved case/campaign record."
                )

        if request.case_id not in cited_ids:
            warnings.append(f"evidence_refs_json omits primary request citation {request.case_id!r}.")

        # 3. Validate decision_metrics_json references real ads/scopes & covers active bundles
        try:
            dm_list = json.loads(output_row.get("decision_metrics_json", "[]"))
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid decision_metrics_json: {exc}")
            dm_list = []

        if not isinstance(dm_list, list):
            errors.append("decision_metrics_json must be a JSON array.")
        else:
            case_scope_ids = {s.scope_id for s in perf.scopes}
            campaign_ad_ids = {
                a.ad_id for a in self._corpus.ads_by_campaign.get(request.campaign_id, ())
            }
            for idx, item in enumerate(dm_list):
                if not isinstance(item, dict):
                    errors.append(f"decision_metrics_json[{idx}] is not an object.")
                    continue
                ad_id = item.get("ad_variant_id")
                sc_id = (item.get("scope") or {}).get("scope_id") if isinstance(item.get("scope"), dict) else None
                if ad_id not in campaign_ad_ids and ad_id not in allowed_source_ids:
                    errors.append(f"decision_metrics_json[{idx}] references unknown ad {ad_id!r}.")
                if sc_id not in case_scope_ids:
                    errors.append(f"decision_metrics_json[{idx}] references non-case scope {sc_id!r}.")

        return EvidenceCheckResult(
            passed=(len(errors) == 0),
            errors=tuple(errors),
            warnings=tuple(warnings),
            valid_source_ids=frozenset(allowed_source_ids),
        )

    def _collect_allowed_source_ids(
        self,
        request: MarketingRequest,
        perf: RetrievedPerformance,
        brief_ctx: Any,
    ) -> set[str]:
        allowed: set[str] = {request.case_id, request.campaign_id}
        for sc in perf.scopes:
            allowed.add(sc.scope_id)

        for ad in self._corpus.ads_by_campaign.get(request.campaign_id, ()):
            allowed.add(ad.ad_id)
            for segs in self._corpus.video_segments_by_delivery.values():
                for seg in segs:
                    del_rec = self._corpus.deliveries_by_id.get(seg.delivery_id)
                    if del_rec and del_rec.ad_id == ad.ad_id and seg.reported_on <= request.as_of:
                        allowed.add(seg.segment_report_id)

        for b in [
            *perf.delivery_bundles,
            *perf.referenced_bundles,
            *perf.ab_test_delivery_bundles.values(),
        ]:
            allowed.add(b.delivery.delivery_id)
            allowed.add(b.ad.ad_id)
            allowed.add(b.scope.scope_id)
            if b.primary_outcome_report:
                allowed.add(b.primary_outcome_report.report_id)
            for f in b.funnel_reports:
                allowed.add(f.report_id)
            for o in b.other_outcome_reports:
                allowed.add(o.report_id)
            for s in b.all_secondary_reports:
                allowed.add(s.report_id)
            if b.effective_ad_limit:
                allowed.add(b.effective_ad_limit.limit_id)

        for comp_id in perf.ab_tests:
            allowed.add(comp_id)

        return allowed

    def _check_source_cutoff_leak(self, source_id: str, request: MarketingRequest) -> Optional[str]:
        if source_id.startswith("outcome-report_"):
            for o in self._corpus.outcome_reports:
                if o.report_id == source_id:
                    if o.reported_on > request.as_of:
                        return f"Temporal leak: {source_id} reported on {o.reported_on} > as_of {request.as_of}."
                    return None
        elif source_id.startswith("secondary-report_"):
            for s in self._corpus.secondary_reports:
                if s.report_id == source_id:
                    if s.reported_on > request.as_of:
                        return f"Temporal leak: {source_id} reported on {s.reported_on} > as_of {request.as_of}."
                    return None
        elif source_id.startswith("ad-limit_"):
            for lim in self._corpus.ad_limits:
                if lim.limit_id == source_id:
                    if lim.effective_on > request.as_of or lim.reported_on > request.as_of:
                        return f"Temporal leak: {source_id} effective/reported after as_of {request.as_of}."
                    return None
        elif source_id.startswith("ab-test_"):
            arms = self._corpus.ab_tests_by_id.get(source_id)
            if arms and any(a.reported_on > request.as_of for a in arms):
                return f"Temporal leak: {source_id} reported after as_of {request.as_of}."
        elif source_id.startswith("delivery_"):
            d = self._corpus.deliveries_by_id.get(source_id)
            if d and d.delivery_date > request.as_of:
                return f"Temporal leak: {source_id} ran on {d.delivery_date} > as_of {request.as_of}."
        elif source_id.startswith("video-segment_"):
            for seg in self._corpus.video_segments:
                if seg.segment_report_id == source_id and seg.reported_on > request.as_of:
                    return f"Temporal leak: {source_id} reported on {seg.reported_on} > as_of {request.as_of}."
        return None
