"""Structured LLM reasoning engine grounded strictly in retrieved evidence."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Optional, Protocol

import httpx

from analysis.comparison_engine import ABTestAnalysis, ComparisonEngine, PeerBenchmarkEvaluation
from analysis.creative_analyzer import CreativeAnalysisReport
from analysis.metric_analyzer import AnalyzedDeliveryMetrics
from analysis.uncertainty_analyzer import UncertaintyReport
from config import AppConfig
from retrieval.brief_retriever import RetrievedBriefContext
from retrieval.performance_retriever import RetrievedPerformance
from utils.logging_config import get_logger

from .budget_allocator import AllocationPlan

logger = get_logger("agent.decision_engine")


@dataclass(frozen=True)
class LLMCallResult:
    """Raw JSON text and token usage from one LLM reasoning call."""

    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int


class LLMClientProtocol(Protocol):
    """Protocol allowing offline mocking of structured LLM reasoning."""

    @property
    def model(self) -> str:
        """Model identifier string."""
        ...

    def generate_json(self, system_prompt: str, user_prompt: str) -> LLMCallResult:
        """Execute a structured JSON completion request."""
        ...


class GroqChatClient:
    """Groq OpenAI-compatible chat completions client with retry and token tracking."""

    API_URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(
        self,
        api_key: str,
        model: str = "llama-3.3-70b-versatile",
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        if not api_key:
            raise ValueError("Groq API key must be non-empty")
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_seconds
        self._max_retries = max_retries

    @property
    def model(self) -> str:
        return self._model

    def generate_json(self, system_prompt: str, user_prompt: str) -> LLMCallResult:
        """Send a JSON-mode chat completion request with exponential backoff on 429/5xx."""
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.1,
            "max_tokens": 1400,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        last_exc: Optional[Exception] = None
        for attempt in range(self._max_retries):
            try:
                with httpx.Client(timeout=self._timeout) as client:
                    resp = client.post(self.API_URL, json=payload, headers=headers)
                    if resp.status_code in (429, 500, 502, 503, 504):
                        retry_after = float(resp.headers.get("retry-after", 2 ** attempt))
                        logger.warning(
                            "Groq API HTTP %d on attempt %d; retrying in %.1fs",
                            resp.status_code,
                            attempt + 1,
                            retry_after,
                        )
                        time.sleep(min(retry_after, 15.0))
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    choices = data.get("choices") or []
                    content = choices[0]["message"]["content"] if choices else "{}"
                    usage = data.get("usage") or {}
                    return LLMCallResult(
                        content=content,
                        model=data.get("model", self._model),
                        prompt_tokens=int(usage.get("prompt_tokens", 0)),
                        completion_tokens=int(usage.get("completion_tokens", 0)),
                    )
            except (httpx.HTTPError, ValueError) as exc:
                last_exc = exc
                if attempt + 1 < self._max_retries:
                    time.sleep(1.5 * (attempt + 1))

        raise RuntimeError(f"Groq API call failed after {self._max_retries} attempts: {last_exc}")


@dataclass(frozen=True)
class DecisionOutput:
    """Grounded qualitative reasoning, creative ideas, comparisons, and rationale."""

    creative_recommendations: list[dict[str, Any]]
    comparisons: list[dict[str, Any]]
    extra_evidence_refs: list[dict[str, str]]
    rationale: str
    used_llm: bool
    model_used: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0


SYSTEM_PROMPT = """You are a rigorous marketing analytics decision assistant.
You receive pre-computed, verified metrics, uncertainty flags, A/B test analyses, creative copy/visual summaries, and a fixed budget allocation plan.

STRICT RULES:
1. NEVER invent or alter metric numbers, dates, spend caps, ad_ids, scope_ids, comparison_ids, or source_ids.
2. NEVER change the provided allocations or unallocated_budget_usd.
3. Only describe visual attributes if media_summary.status == "inspected" and visual_description is present. If status is "not_inspected", "text_only", or "failed", cite ONLY ad_copy, CTA, and video_segments.
4. For every completed A/B test in ab_tests, emit one entry in "comparisons" with status="analyzed", the exact comparison_id, arms, varied, held_fixed, and a concise finding citing exact arm spend, outcomes, and secondary limit checks.
5. Propose a future A/B test (status="proposed", comparison_id=null) ONLY when the client question asks for a creative/follow-up test or when pending/insufficient evidence warrants testing. If test pricing/dates appear in question or ad_limit.reason, include estimated_cost_usd, available_for_test_usd, fits_budget, and fits_deadline (if a deadline for the test result is given).
6. Output valid JSON matching this exact top-level schema:
{
  "creative_recommendations": [
    {"ad_variant_id": "ad_XX or null", "element": "...", "proposed_change": "...", "reference": "optional exact quote or MM:SS-MM:SS", "reason": "...", "source_id": "valid source_id"}
  ],
  "comparisons": [
    {"status": "analyzed|proposed", "comparison_id": "ab-test_XX or null", "arms": ["..."], "varied": ["..."], "held_fixed": ["..."], "finding": "for analyzed", "decision_rule": "for proposed"}
  ],
  "extra_evidence_refs": [
    {"source_id": "valid source_id", "detail": "concise factual claim"}
  ],
  "rationale": "Concise 2-4 sentence explanation covering budget allocation, secondary guardrail, any requested sensitivity/benchmark/test answer, and what additional evidence would change the plan."
}"""


class DecisionEngine:
    """Synthesizes grounded recommendations, comparisons, and rationale from evidence."""

    def __init__(
        self,
        llm_client: Optional[LLMClientProtocol] = None,
        use_llm: bool = True,
    ) -> None:
        self._llm_client = llm_client
        self._use_llm = use_llm

    @classmethod
    def from_config(cls, config: AppConfig, use_llm: bool = True) -> "DecisionEngine":
        """Create a ``DecisionEngine`` wired to ``GroqChatClient`` when configured."""
        client: Optional[LLMClientProtocol] = None
        if use_llm and config.groq_api_key:
            client = GroqChatClient(
                api_key=config.groq_api_key,
                model=config.groq_text_model,
            )
        return cls(llm_client=client, use_llm=use_llm)

    def decide(
        self,
        brief_ctx: RetrievedBriefContext,
        performance: RetrievedPerformance,
        analyzed_metrics: list[AnalyzedDeliveryMetrics],
        uncertainty_report: UncertaintyReport,
        ab_analyses: list[ABTestAnalysis],
        peer_evaluations: list[PeerBenchmarkEvaluation],
        creative_reports: dict[str, CreativeAnalysisReport],
        allocation_plan: AllocationPlan,
    ) -> DecisionOutput:
        """Generate grounded creative recommendations, comparisons, and rationale."""
        valid_ids = _collect_valid_ids(
            brief_ctx, performance, creative_reports
        )
        evidence_packet = build_evidence_packet(
            brief_ctx=brief_ctx,
            performance=performance,
            analyzed_metrics=analyzed_metrics,
            uncertainty_report=uncertainty_report,
            ab_analyses=ab_analyses,
            peer_evaluations=peer_evaluations,
            creative_reports=creative_reports,
            allocation_plan=allocation_plan,
        )

        if self._use_llm and self._llm_client is not None:
            try:
                user_prompt = (
                    "Analyze the following verified marketing evidence packet and return JSON:\n\n"
                    + json.dumps(evidence_packet, ensure_ascii=False, separators=(",", ":"))
                )
                res = self._llm_client.generate_json(SYSTEM_PROMPT, user_prompt)
                parsed = json.loads(res.content)
                sanitized = _sanitize_llm_output(
                    parsed=parsed,
                    valid_ids=valid_ids,
                    ab_analyses=ab_analyses,
                    allocation_plan=allocation_plan,
                    brief_ctx=brief_ctx,
                    analyzed_metrics=analyzed_metrics,
                    uncertainty_report=uncertainty_report,
                    creative_reports=creative_reports,
                )
                return DecisionOutput(
                    creative_recommendations=sanitized["creative_recommendations"],
                    comparisons=sanitized["comparisons"],
                    extra_evidence_refs=sanitized["extra_evidence_refs"],
                    rationale=sanitized["rationale"],
                    used_llm=True,
                    model_used=res.model,
                    prompt_tokens=res.prompt_tokens,
                    completion_tokens=res.completion_tokens,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "LLM reasoning failed for %s (%s); falling back to deterministic synthesis.",
                    brief_ctx.request.case_id,
                    exc,
                )

        fallback = _build_deterministic_fallback(
            brief_ctx=brief_ctx,
            allocation_plan=allocation_plan,
            analyzed_metrics=analyzed_metrics,
            uncertainty_report=uncertainty_report,
            ab_analyses=ab_analyses,
            creative_reports=creative_reports,
        )
        return DecisionOutput(
            creative_recommendations=fallback["creative_recommendations"],
            comparisons=fallback["comparisons"],
            extra_evidence_refs=[],
            rationale=fallback["rationale"],
            used_llm=False,
        )


def build_evidence_packet(
    brief_ctx: RetrievedBriefContext,
    performance: RetrievedPerformance,
    analyzed_metrics: list[AnalyzedDeliveryMetrics],
    uncertainty_report: UncertaintyReport,
    ab_analyses: list[ABTestAnalysis],
    peer_evaluations: list[PeerBenchmarkEvaluation],
    creative_reports: dict[str, CreativeAnalysisReport],
    allocation_plan: AllocationPlan,
) -> dict[str, Any]:
    """Build a compact, strictly verified evidence dictionary for LLM consumption."""
    req = brief_ctx.request
    bundles_by_del = {b.delivery.delivery_id: b for b in performance.delivery_bundles}
    comp_engine = ComparisonEngine()

    deliveries_payload = []
    for m in analyzed_metrics:
        b = bundles_by_del[m.delivery_id]
        sens = uncertainty_report.sensitivities.get(m.delivery_id)
        deliveries_payload.append(
            {
                "delivery_id": m.delivery_id,
                "ad_id": m.ad_id,
                "scope_id": m.scope_id,
                "region": b.scope.region,
                "audience": b.scope.audience,
                "channel": b.scope.channel,
                "eligible": m.eligible,
                "scope_cap_usd": m.effective_scope_cap_usd,
                "ad_limit": (
                    {
                        "limit_id": b.effective_ad_limit.limit_id,
                        "max_spend_usd": b.effective_ad_limit.max_spend_usd,
                        "reason": b.effective_ad_limit.reason,
                    }
                    if b.effective_ad_limit
                    else None
                ),
                "spend_usd": m.spend_usd,
                "qualifying_outcomes": m.qualifying_outcomes,
                "funnel_counts": m.funnel_counts,
                "primary": {
                    "name": m.primary.name,
                    "value": m.primary.value,
                    "unit": m.primary.unit,
                    "status": m.primary.status,
                },
                "secondary": {
                    "name": m.secondary.name,
                    "value": m.secondary.value,
                    "numerator": m.secondary.numerator,
                    "denominator": m.secondary.denominator,
                    "status": m.secondary.status,
                    "operator": m.secondary.operator,
                    "limit": m.secondary.limit,
                    "meets_limit": m.secondary.meets_limit,
                    "settles_on": str(m.secondary.settles_on) if m.secondary.settles_on else None,
                },
                "sensitivity": (
                    {
                        "margin_pct": sens.margin_pct,
                        "perturbed_rate_pct": sens.perturbed_rate_pct,
                        "perturbed_meets_limit": sens.perturbed_meets_limit,
                        "max_tolerable_numerator": sens.max_tolerable_numerator,
                    }
                    if sens
                    else None
                ),
            }
        )

    ab_payload = [
        {
            "comparison_id": ab.comparison_id,
            "is_clean_comparison": ab.is_clean_comparison,
            "isolates_single_change": ab.isolates_single_change,
            "validity_issues": list(ab.validity_issues),
            "held_fixed_notes": list(ab.held_fixed_notes),
            "arms": [
                {
                    "arm_id": arm.arm_id,
                    "ad_ids": list(arm.ad_ids),
                    "delivery_ids": list(arm.delivery_ids),
                    "can_pool": arm.can_pool,
                    "spend_usd": arm.spend_usd,
                    "qualifying_outcomes": arm.qualifying_outcomes,
                    "primary_value": arm.primary_value,
                    "secondary_numerator": arm.secondary_numerator,
                    "secondary_denominator": arm.secondary_denominator,
                    "secondary_rate_pct": arm.secondary_rate_pct,
                    "secondary_status": arm.secondary_status,
                    "meets_limit": arm.meets_limit,
                    "changed_elements": list(arm.changed_elements),
                }
                for arm in ab.arms
            ],
        }
        for ab in ab_analyses
    ]

    creatives_payload = []
    for ad_id, rep in creative_reports.items():
        seg_summary = []
        for del_id, segs in rep.video_segments.items():
            for s in segs:
                seg_summary.append(
                    {
                        "segment_report_id": s.segment_report_id,
                        "delivery_id": del_id,
                        "window": s.timestamp_label,
                        "starts": s.playbacks_at_start,
                        "ends": s.playbacks_at_end,
                        "cta_clicks": s.cta_clicks,
                        "cta_per_100": s.cta_clicks_per_100_starts,
                    }
                )
        creatives_payload.append(
            {
                "ad_id": ad_id,
                "ad_source": rep.ad_source,
                "brand": rep.brand,
                "ad_copy": rep.ad_copy,
                "cta": rep.cta,
                "incentives": list(rep.detected_incentives),
                "media_status": rep.media_summary.status,
                "visual_description": rep.media_summary.visual_description,
                "video_segments": seg_summary,
            }
        )

    return {
        "case_id": req.case_id,
        "campaign_id": req.campaign_id,
        "question": req.question,
        "as_of": str(req.as_of),
        "decision_deadline": str(req.decision_deadline),
        "budget_usd": req.budget_usd,
        "objective": req.objective,
        "success_event": req.success_event,
        "secondary_limit": f"{req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%",
        "brief_qualifying_outcome": brief_ctx.brief.qualifying_outcome,
        "fixed_allocations": [
            {
                "ad_variant_id": a.ad_variant_id,
                "scope_id": a.scope_id,
                "allocation_usd": a.allocation_usd,
            }
            for a in allocation_plan.allocations
        ],
        "unallocated_budget_usd": allocation_plan.unallocated_budget_usd,
        "deliveries": deliveries_payload,
        "uncertainty_flags": [
            {"category": f.category, "severity": f.severity, "source_id": f.source_id, "message": f.message}
            for f in uncertainty_report.flags
        ],
        "ab_tests": ab_payload,
        "peer_evaluations": [
            {
                "delivery_id": p.delivery_id,
                "ad_id": p.ad_id,
                "is_valid_benchmark": p.is_valid_benchmark,
                "reasons": list(p.reasons),
            }
            for p in peer_evaluations
        ],
        "creatives": creatives_payload,
    }


def _collect_valid_ids(
    brief_ctx: RetrievedBriefContext,
    performance: RetrievedPerformance,
    creative_reports: dict[str, CreativeAnalysisReport],
) -> dict[str, set[str]]:
    source_ids: set[str] = {brief_ctx.request.case_id}
    for s in performance.scopes:
        source_ids.add(s.scope_id)
    for b in [*performance.delivery_bundles, *performance.referenced_bundles, *performance.ab_test_delivery_bundles.values()]:
        source_ids.add(b.delivery.delivery_id)
        source_ids.add(b.ad.ad_id)
        if b.primary_outcome_report:
            source_ids.add(b.primary_outcome_report.report_id)
        for f in b.funnel_reports:
            source_ids.add(f.report_id)
        for o in b.other_outcome_reports:
            source_ids.add(o.report_id)
        if b.secondary_report:
            source_ids.add(b.secondary_report.report_id)
        if b.effective_ad_limit:
            source_ids.add(b.effective_ad_limit.limit_id)
    for comp_id in performance.ab_tests:
        source_ids.add(comp_id)
    for rep in creative_reports.values():
        source_ids.add(rep.ad_id)
        for segs in rep.video_segments.values():
            for seg in segs:
                source_ids.add(seg.segment_report_id)

    return {
        "ad_ids": set(creative_reports.keys()),
        "comparison_ids": set(performance.ab_tests.keys()),
        "source_ids": source_ids,
    }


def _sanitize_llm_output(
    parsed: dict[str, Any],
    valid_ids: dict[str, set[str]],
    ab_analyses: list[ABTestAnalysis],
    allocation_plan: AllocationPlan,
    brief_ctx: RetrievedBriefContext,
    analyzed_metrics: list[AnalyzedDeliveryMetrics],
    uncertainty_report: UncertaintyReport,
    creative_reports: dict[str, CreativeAnalysisReport],
) -> dict[str, Any]:
    """Ground LLM JSON outputs strictly to retrieved identifiers and fallback cleanly if empty."""
    fallback = _build_deterministic_fallback(
        brief_ctx=brief_ctx,
        allocation_plan=allocation_plan,
        analyzed_metrics=analyzed_metrics,
        uncertainty_report=uncertainty_report,
        ab_analyses=ab_analyses,
        creative_reports=creative_reports,
    )

    creative_recs: list[dict[str, Any]] = []
    for item in parsed.get("creative_recommendations") or []:
        if not isinstance(item, dict):
            continue
        ad_id = item.get("ad_variant_id")
        if ad_id is not None and ad_id not in valid_ids["ad_ids"]:
            continue
        src_id = item.get("source_id")
        rec: dict[str, Any] = {
            "ad_variant_id": ad_id,
            "element": str(item.get("element", "copy")).strip() or "copy",
            "proposed_change": str(item.get("proposed_change", "")).strip(),
        }
        if not rec["proposed_change"]:
            continue
        if item.get("reference"):
            rec["reference"] = str(item["reference"]).strip()
        if item.get("reason"):
            rec["reason"] = str(item["reason"]).strip()
        if src_id and src_id in valid_ids["source_ids"]:
            rec["source_id"] = src_id
        creative_recs.append(rec)

    comparisons: list[dict[str, Any]] = []
    seen_analyzed_ids: set[str] = set()
    for comp in parsed.get("comparisons") or []:
        if not isinstance(comp, dict):
            continue
        status = comp.get("status")
        if status not in ("analyzed", "proposed"):
            continue
        comp_id = comp.get("comparison_id")
        if status == "analyzed":
            if comp_id not in valid_ids["comparison_ids"]:
                continue
            seen_analyzed_ids.add(comp_id)
        else:
            comp_id = None

        cleaned: dict[str, Any] = {
            "status": status,
            "comparison_id": comp_id,
            "arms": [str(x) for x in (comp.get("arms") or [])],
            "varied": [str(x) for x in (comp.get("varied") or [])],
            "held_fixed": [str(x) for x in (comp.get("held_fixed") or [])],
        }
        if status == "analyzed" and comp.get("finding"):
            cleaned["finding"] = str(comp["finding"]).strip()
        elif status == "proposed" and comp.get("decision_rule"):
            cleaned["decision_rule"] = str(comp["decision_rule"]).strip()

        for opt_key in (
            "estimated_cost_usd",
            "available_for_test_usd",
            "fits_budget",
            "fits_deadline",
        ):
            if opt_key in comp and comp[opt_key] is not None:
                cleaned[opt_key] = comp[opt_key]
        comparisons.append(cleaned)

    # Guarantee every retrieved A/B test is reported even if LLM skipped it
    for fb_comp in fallback["comparisons"]:
        if fb_comp["status"] == "analyzed" and fb_comp["comparison_id"] not in seen_analyzed_ids:
            comparisons.insert(0, fb_comp)

    extra_refs: list[dict[str, str]] = []
    for ref in parsed.get("extra_evidence_refs") or []:
        if not isinstance(ref, dict):
            continue
        sid = str(ref.get("source_id", "")).strip()
        detail = str(ref.get("detail", "")).strip()
        if sid in valid_ids["source_ids"] and detail:
            extra_refs.append({"source_id": sid, "detail": detail})

    rationale = str(parsed.get("rationale") or "").strip() or fallback["rationale"]

    return {
        "creative_recommendations": creative_recs,
        "comparisons": comparisons,
        "extra_evidence_refs": extra_refs,
        "rationale": rationale,
    }


def _build_deterministic_fallback(
    brief_ctx: RetrievedBriefContext,
    allocation_plan: AllocationPlan,
    analyzed_metrics: list[AnalyzedDeliveryMetrics],
    uncertainty_report: UncertaintyReport,
    ab_analyses: list[ABTestAnalysis],
    creative_reports: dict[str, CreativeAnalysisReport],
) -> dict[str, Any]:
    """Deterministic grounded fallback when LLM reasoning is disabled or unavailable."""
    comparisons: list[dict[str, Any]] = []
    for ab in ab_analyses:
        arm_summaries = []
        for arm in ab.arms:
            sec_str = (
                f"{arm.secondary_rate_pct}% ({arm.secondary_numerator}/{arm.secondary_denominator})"
                if arm.secondary_rate_pct is not None
                else arm.secondary_status
            )
            arm_summaries.append(
                f"{arm.arm_id} (${arm.spend_usd:.0f}, outcomes={arm.qualifying_outcomes}, "
                f"primary={arm.primary_value}, secondary={sec_str}, meets_limit={arm.meets_limit})"
            )
        issue_note = f" Validity notes: {'; '.join(ab.validity_issues)}" if ab.validity_issues else ""
        comparisons.append(
            {
                "status": "analyzed",
                "comparison_id": ab.comparison_id,
                "arms": [a.arm_id for a in ab.arms],
                "varied": list(dict.fromkeys(el for a in ab.arms for el in a.changed_elements))[:2]
                or ["creative variant"],
                "held_fixed": list(ab.held_fixed_notes)[:2] or ["audience and placement"],
                "finding": "; ".join(arm_summaries) + "." + issue_note,
            }
        )

    creative_recs: list[dict[str, Any]] = []
    if brief_ctx.mentions_test_constraints:
        for rep in creative_reports.values():
            if rep.top_cta_segment is not None and rep.top_cta_segment.segment_start_ms > 0:
                seg = rep.top_cta_segment
                creative_recs.append(
                    {
                        "ad_variant_id": rep.ad_id,
                        "element": "video opening",
                        "reference": seg.timestamp_label,
                        "proposed_change": (
                            f"Test opening with the {seg.timestamp_label} segment, which achieved "
                            f"{seg.cta_clicks_per_100_starts} CTA clicks per 100 starts "
                            f"({seg.cta_clicks}/{seg.playbacks_at_start})."
                        ),
                        "source_id": seg.segment_report_id,
                    }
                )
                break

    if allocation_plan.allocations:
        alloc_desc = ", ".join(
            f"{a.ad_variant_id} in {a.scope_id} (${a.allocation_usd:g})"
            for a in allocation_plan.allocations
        )
        rationale_parts = [
            f"Allocated budget to eligible passing placements: {alloc_desc}."
        ]
    else:
        rationale_parts = [
            "No eligible placement satisfied all primary, secondary, and sample constraints by cutoff."
        ]

    if allocation_plan.unallocated_budget_usd > 0:
        rationale_parts.append(
            f"Left ${allocation_plan.unallocated_budget_usd:g} unallocated due to caps or unconfirmed evidence."
        )

    pending_flags = [
        f.message for f in uncertainty_report.flags if f.category in ("pending_outcome", "pending_secondary")
    ]
    if pending_flags:
        rationale_parts.append(f"Pending evidence that could alter the plan: {pending_flags[0]}")

    return {
        "creative_recommendations": creative_recs,
        "comparisons": comparisons,
        "rationale": " ".join(rationale_parts),
    }
