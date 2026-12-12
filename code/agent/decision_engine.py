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
from utils.helpers import parse_rate_limit_reset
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
        model: str = "openai/gpt-oss-120b",
        timeout_seconds: float = 60.0,
        max_retries: int = 10,
        pool_models: tuple[str, ...] = (
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
        ),
    ) -> None:
        if not api_key:
            raise ValueError("Groq API key must be non-empty")
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_seconds
        self._max_retries = max_retries
        ordered = [model, *(m for m in pool_models if m != model)]
        self._models = tuple(ordered)
        self._call_index = 0
        self._cooldown_until: dict[str, float] = {}
        self._tpd_exhausted: set[str] = set()

    @property
    def model(self) -> str:
        return self._model

    def generate_json(self, system_prompt: str, user_prompt: str) -> LLMCallResult:
        """Send a JSON-mode chat completion request across pooled Groq models with pacing."""
        if len(self._tpd_exhausted) >= len(self._models):
            raise RuntimeError("All Groq models in pool reached daily token limit (TPD).")

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        last_exc: Optional[Exception] = None
        num_models = len(self._models)
        start_idx = self._call_index % num_models
        self._call_index += 1

        for attempt in range(self._max_retries):
            available = [m for m in self._models if m not in self._tpd_exhausted]
            if not available:
                raise RuntimeError("All Groq models in pool reached daily token limit (TPD).")

            model_name = self._models[(start_idx + attempt) % num_models]
            if model_name in self._tpd_exhausted:
                model_name = available[0]

            now = time.monotonic()
            cool_until = self._cooldown_until.get(model_name, 0.0)
            if cool_until > now:
                alt_found = False
                for cand in available:
                    if self._cooldown_until.get(cand, 0.0) <= now:
                        model_name = cand
                        alt_found = True
                        break
                if not alt_found:
                    time.sleep(min(cool_until - now, 25.0))

            payload: dict[str, Any] = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.1,
                "max_tokens": 950,
                "response_format": {"type": "json_object"},
            }
            if model_name.startswith("openai/gpt-oss"):
                payload["reasoning_effort"] = "low"

            try:
                with httpx.Client(timeout=self._timeout) as client:
                    resp = client.post(self.API_URL, json=payload, headers=headers)
                    if resp.status_code in (429, 500, 502, 503, 504):
                        body_lower = resp.text.lower()
                        if resp.status_code == 429 and (
                            "tokens per day" in body_lower or "tpd" in body_lower
                        ):
                            self._tpd_exhausted.add(model_name)
                            self._cooldown_until[model_name] = time.monotonic() + 3600.0
                            logger.warning("Groq model %s hit TPD limit; disabling for this run.", model_name)
                            continue
                        retry_after = float(resp.headers.get("retry-after", 0.0))
                        reset_wait = parse_rate_limit_reset(
                            resp.headers.get("x-ratelimit-reset-tokens"),
                            default_seconds=2.5 * (attempt + 1),
                        )
                        wait_s = min(max(retry_after, reset_wait, 1.5), 35.0)
                        self._cooldown_until[model_name] = time.monotonic() + wait_s
                        logger.warning(
                            "Groq API HTTP %d on %s (attempt %d); cooldown %.1fs",
                            resp.status_code,
                            model_name,
                            attempt + 1,
                            wait_s,
                        )
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    rem_tok = resp.headers.get("x-ratelimit-remaining-tokens")
                    if rem_tok is not None and int(rem_tok) < 1400:
                        pace_s = parse_rate_limit_reset(
                            resp.headers.get("x-ratelimit-reset-tokens"),
                            default_seconds=2.0,
                        )
                        self._cooldown_until[model_name] = time.monotonic() + min(pace_s + 0.3, 25.0)
                    choices = data.get("choices") or []
                    content = choices[0]["message"]["content"] if choices else "{}"
                    usage = data.get("usage") or {}
                    return LLMCallResult(
                        content=content,
                        model=data.get("model", model_name),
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


SYSTEM_PROMPT = """You are a grounded marketing analyst. Receive verified metrics, uncertainty flags, A/B tests, creatives, and fixed allocations.
RULES:
1. NEVER alter numbers, allocations, unallocated_budget_usd, or invent IDs.
2. Only cite visual details if med_st=="inspected" and vis exists.
3. For every test in ab, output status="analyzed", comparison_id, arms, varied, held_fixed, and concise finding.
4. Output status="proposed" (comparison_id=null, arms, varied, held_fixed, decision_rule) ONLY when the question asks for a creative/follow-up test or pending/low-N evidence calls for one. Include estimated_cost_usd, available_for_test_usd, fits_budget, and fits_deadline if test pricing/dates appear.
5. Return compact JSON with keys: creative_recommendations (array), comparisons (array), extra_evidence_refs (array of {source_id,detail} ONLY for extra ad/segment IDs not already in dels), rationale (2-3 crisp sentences answering the question, constraints, and what evidence would change the plan)."""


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
                if not isinstance(parsed, dict):
                    raise ValueError(f"Expected JSON object from LLM, got {type(parsed).__name__}")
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
    q_lower = req.question.lower()
    bundles_by_del = {b.delivery.delivery_id: b for b in performance.delivery_bundles}

    include_funnel = any(
        kw in q_lower for kw in ("funnel", "start", "click", "install", "signup", "scheduled", "form")
    )
    include_sens = any(
        kw in q_lower
        for kw in ("tolerate", "additional", "reversal", "reversed", "cushion", "margin", "room", "drop", "second")
    )
    include_creatives = (
        brief_ctx.mentions_test_constraints
        or len(ab_analyses) > 0
        or len(peer_evaluations) > 0
        or any(
            kw in q_lower
            for kw in ("creative", "copy", "video", "image", "still", "opening", "caption", "message", "parlour", "peer", "framing", "scene", "clip", "artwork", "cta")
        )
    )

    deliveries_payload = []
    ineligible_summary = []
    for m in analyzed_metrics:
        b = bundles_by_del[m.delivery_id]
        if m.eligible is not True and not include_creatives and not include_funnel:
            ineligible_summary.append(
                f"{m.delivery_id}:{m.ad_id}@{m.scope_id}({b.scope.region},elig={m.eligible},out={m.qualifying_outcomes},p={m.primary.value})"
            )
            continue
        entry: dict[str, Any] = {
            "del": m.delivery_id,
            "ad": m.ad_id,
            "sc": m.scope_id,
            "reg": b.scope.region,
            "elig": m.eligible,
            "sc_cap": m.effective_scope_cap_usd,
            "spend": m.spend_usd,
            "out": m.qualifying_outcomes,
            "p": m.primary.value,
            "p_st": m.primary.status,
            "s": m.secondary.value,
            "s_nd": f"{m.secondary.numerator}/{m.secondary.denominator}",
            "s_st": m.secondary.status,
            "s_ok": m.secondary.meets_limit,
        }
        if m.secondary.settles_on:
            entry["s_set"] = str(m.secondary.settles_on)
        if b.effective_ad_limit:
            entry["ad_lim"] = {
                "id": b.effective_ad_limit.limit_id,
                "cap": b.effective_ad_limit.max_spend_usd,
                "why": b.effective_ad_limit.reason,
            }
        if include_funnel and m.funnel_counts:
            entry["fun"] = m.funnel_counts
        if include_sens:
            sens = uncertainty_report.sensitivities.get(m.delivery_id)
            if sens and sens.margin_pct is not None:
                entry["sens"] = {
                    "margin": sens.margin_pct,
                    "pert": sens.perturbed_rate_pct,
                    "pert_ok": sens.perturbed_meets_limit,
                    "max_num": sens.max_tolerable_numerator,
                }
        deliveries_payload.append(entry)

    ab_payload = [
        {
            "id": ab.comparison_id,
            "clean": ab.is_clean_comparison,
            "single": ab.isolates_single_change,
            "issues": list(ab.validity_issues),
            "fixed": list(ab.held_fixed_notes),
            "arms": [
                {
                    "arm": arm.arm_id,
                    "ads": list(arm.ad_ids),
                    "dels": list(arm.delivery_ids),
                    "pool": arm.can_pool,
                    "spend": arm.spend_usd,
                    "out": arm.qualifying_outcomes,
                    "p": arm.primary_value,
                    "s": f"{arm.secondary_rate_pct}% ({arm.secondary_numerator}/{arm.secondary_denominator})",
                    "s_ok": arm.meets_limit,
                    "chg": list(arm.changed_elements),
                }
                for arm in ab.arms
            ],
        }
        for ab in ab_analyses
    ]

    creatives_payload = []
    if include_creatives:
        focus_ads = (
            {a.ad_variant_id for a in allocation_plan.allocations}
            | set(brief_ctx.referenced_ad_ids)
            | {ad_id for ab in ab_analyses for arm in ab.arms for ad_id in arm.ad_ids}
            | {p.ad_id for p in peer_evaluations}
        )
        for ad_id, rep in creative_reports.items():
            seg_summary = [
                {
                    "id": s.segment_report_id,
                    "del": del_id,
                    "win": s.timestamp_label,
                    "st": s.playbacks_at_start,
                    "cta": s.cta_clicks,
                    "per100": s.cta_clicks_per_100_starts,
                }
                for del_id, segs in rep.video_segments.items()
                for s in segs
            ]
            if focus_ads and ad_id not in focus_ads and not seg_summary and rep.ad_source != "peer":
                continue
            c_entry: dict[str, Any] = {
                "ad": ad_id,
                "src": rep.ad_source,
                "copy": rep.ad_copy,
                "cta": rep.cta,
                "med_st": rep.media_summary.status,
            }
            if rep.media_summary.visual_description:
                c_entry["vis"] = rep.media_summary.visual_description
            if seg_summary:
                c_entry["segs"] = seg_summary
            creatives_payload.append(c_entry)

    important_flags = [
        {"cat": f.category, "src": f.source_id, "msg": f.message}
        for f in uncertainty_report.flags
        if f.category in ("pending_outcome", "pending_secondary", "zero_outcomes", "small_sample", "near_limit")
        and f.severity in ("blocking", "info")
    ]

    payload: dict[str, Any] = {
        "case": req.case_id,
        "q": req.question,
        "as_of": str(req.as_of),
        "deadline": str(req.decision_deadline),
        "budget": req.budget_usd,
        "obj": req.objective,
        "sec_lim": f"{req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%",
        "alloc": [
            {"ad": a.ad_variant_id, "sc": a.scope_id, "usd": a.allocation_usd}
            for a in allocation_plan.allocations
        ],
        "unalloc": allocation_plan.unallocated_budget_usd,
        "dels": deliveries_payload,
        "flags": important_flags,
    }
    if ineligible_summary:
        payload["inelig_dels"] = ineligible_summary
    if ab_payload:
        payload["ab"] = ab_payload
    if peer_evaluations:
        payload["peers"] = [
            {
                "del": p.delivery_id,
                "ad": p.ad_id,
                "valid": p.is_valid_benchmark,
                "why": list(p.reasons),
            }
            for p in peer_evaluations
        ]
    if creatives_payload:
        payload["creatives"] = creatives_payload
    return payload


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

    def _as_str_list(val: Any) -> list[str]:
        if isinstance(val, str):
            return [val.strip()] if val.strip() else []
        if isinstance(val, list):
            return [str(x).strip() for x in val if str(x).strip()]
        return []

    fb_analyzed_by_id = {
        c["comparison_id"]: c for c in fallback["comparisons"] if c["status"] == "analyzed"
    }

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
            # Enforce deterministic arms & exact numeric finding from ABTestAnalysis
            fb_ab = fb_analyzed_by_id.get(comp_id)
            arms_list = fb_ab["arms"] if fb_ab else _as_str_list(comp.get("arms"))
            varied_list = _as_str_list(comp.get("varied")) or (fb_ab["varied"] if fb_ab else [])
            fixed_list = _as_str_list(comp.get("held_fixed")) or (fb_ab["held_fixed"] if fb_ab else [])
            finding_str = fb_ab["finding"] if fb_ab else str(comp.get("finding", "")).strip()
            cleaned = {
                "status": "analyzed",
                "comparison_id": comp_id,
                "arms": arms_list,
                "varied": varied_list,
                "held_fixed": fixed_list,
                "finding": finding_str,
            }
            comparisons.append(cleaned)
            continue

        cleaned = {
            "status": "proposed",
            "comparison_id": None,
            "arms": _as_str_list(comp.get("arms")),
            "varied": _as_str_list(comp.get("varied")),
            "held_fixed": _as_str_list(comp.get("held_fixed")),
        }
        if comp.get("decision_rule"):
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
