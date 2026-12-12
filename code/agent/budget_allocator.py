"""Deterministic, constraint-aware budget allocation engine."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from analysis.metric_analyzer import AnalyzedDeliveryMetrics, extract_ad_contribution_terms
from analysis.uncertainty_analyzer import UncertaintyReport
from retrieval.brief_retriever import RetrievedBriefContext
from retrieval.performance_retriever import DeliveryPerformanceBundle
from utils.logging_config import get_logger

logger = get_logger("agent.budget_allocator")


@dataclass(frozen=True)
class AllocationDecision:
    """Single funded placement allocation."""

    ad_variant_id: str
    scope_id: str
    allocation_usd: float
    rationale_note: str


@dataclass(frozen=True)
class ExcludedCandidate:
    """Candidate placement rejected from funding with explicit reason."""

    ad_variant_id: str
    scope_id: str
    reason: str


@dataclass(frozen=True)
class AllocationPlan:
    """Complete deterministic allocation plan reconciled to the client budget."""

    case_id: str
    budget_usd: float
    allocations: tuple[AllocationDecision, ...]
    unallocated_budget_usd: float
    excluded_candidates: tuple[ExcludedCandidate, ...]
    allocation_mode: str


class BudgetAllocator:
    """Allocates campaign budget deterministically under eligibility, cap, and metric rules."""

    def allocate(
        self,
        brief_ctx: RetrievedBriefContext,
        bundles: tuple[DeliveryPerformanceBundle, ...],
        analyzed_metrics: list[AnalyzedDeliveryMetrics],
        uncertainty_report: UncertaintyReport,
    ) -> AllocationPlan:
        """Compute optimal constraint-satisfying allocations from analyzed evidence."""
        request = brief_ctx.request
        budget = round(request.budget_usd, 2)
        if budget <= 0.0:
            return AllocationPlan(
                case_id=request.case_id,
                budget_usd=budget,
                allocations=(),
                unallocated_budget_usd=0.0,
                excluded_candidates=tuple(
                    ExcludedCandidate(m.ad_id, m.scope_id, "Zero remaining campaign budget.")
                    for m in analyzed_metrics
                ),
                allocation_mode="zero_budget",
            )

        bundles_by_del = {b.delivery.delivery_id: b for b in bundles}
        blocking_by_del = {
            f.delivery_id: f.message
            for f in uncertainty_report.flags
            if f.severity == "blocking"
        }

        eligible_candidates: list[AnalyzedDeliveryMetrics] = []
        excluded: list[ExcludedCandidate] = []

        for m in analyzed_metrics:
            if m.delivery_id in blocking_by_del:
                excluded.append(
                    ExcludedCandidate(m.ad_id, m.scope_id, blocking_by_del[m.delivery_id])
                )
                continue
            if not m.is_actionable:
                reason = _explain_non_actionable(m)
                excluded.append(ExcludedCandidate(m.ad_id, m.scope_id, reason))
                continue
            eligible_candidates.append(m)

        if not eligible_candidates:
            return AllocationPlan(
                case_id=request.case_id,
                budget_usd=budget,
                allocations=(),
                unallocated_budget_usd=budget,
                excluded_candidates=tuple(excluded),
                allocation_mode="no_supported_candidates",
            )

        # Detect indivisible block / full-budget reservation requests
        is_indivisible = brief_ctx.requires_whole_block or any(
            b.effective_ad_limit is not None
            and (
                "indivisible booking" in b.effective_ad_limit.reason.lower()
                or "no partial placement" in b.effective_ad_limit.reason.lower()
                or "full $" in b.effective_ad_limit.reason.lower()
            )
            for b in bundles
        )

        if is_indivisible:
            return self._allocate_single_block(
                brief_ctx=brief_ctx,
                candidates=eligible_candidates,
                bundles_by_del=bundles_by_del,
                excluded=excluded,
            )

        return self._allocate_waterfall(
            brief_ctx=brief_ctx,
            candidates=eligible_candidates,
            bundles_by_del=bundles_by_del,
            excluded=excluded,
        )

    def _allocate_single_block(
        self,
        brief_ctx: RetrievedBriefContext,
        candidates: list[AnalyzedDeliveryMetrics],
        bundles_by_del: dict[str, DeliveryPerformanceBundle],
        excluded: list[ExcludedCandidate],
    ) -> AllocationPlan:
        """Select at most one indivisible block / reservation maximizing projected value."""
        request = brief_ctx.request
        budget = round(request.budget_usd, 2)
        limits = [
            b.effective_ad_limit
            for b in bundles_by_del.values()
            if b.effective_ad_limit is not None
        ]
        ad_terms = extract_ad_contribution_terms(request.question, limits)
        incentive = request.incentive_cost_usd or 0.0

        best_score: Optional[tuple[float, float]] = None
        best_alloc: Optional[AllocationDecision] = None

        for m in candidates:
            bundle = bundles_by_del[m.delivery_id]
            block_price = (
                bundle.effective_ad_limit.max_spend_usd
                if bundle.effective_ad_limit is not None
                else (m.effective_scope_cap_usd if m.effective_scope_cap_usd is not None else budget)
            )
            if block_price <= 0.0 or block_price > budget:
                excluded.append(
                    ExcludedCandidate(
                        m.ad_id,
                        m.scope_id,
                        f"Block price ${block_price:.2f} exceeds budget ${budget:.2f}.",
                    )
                )
                continue
            if m.effective_scope_cap_usd is not None and block_price > m.effective_scope_cap_usd:
                excluded.append(
                    ExcludedCandidate(
                        m.ad_id,
                        m.scope_id,
                        f"Block price ${block_price:.2f} exceeds scope cap ${m.effective_scope_cap_usd:.2f}.",
                    )
                )
                continue
            if m.spend_usd <= 0.0 or m.qualifying_outcomes is None:
                continue

            proj_outcomes = math.floor((block_price / m.spend_usd) * m.qualifying_outcomes)
            if request.objective == "net_value":
                unit_val = ad_terms.get(m.ad_id, request.outcome_value_usd)
                if unit_val is None:
                    continue
                proj_net = round((unit_val - incentive) * proj_outcomes - block_price, 2)
                if proj_net <= 0.0:
                    excluded.append(
                        ExcludedCandidate(
                            m.ad_id,
                            m.scope_id,
                            f"Projected net value ${proj_net:.2f} is non-positive.",
                        )
                    )
                    continue
                score = (proj_net, float(proj_outcomes))
                note = (
                    f"Whole-block booking at ${block_price:.2f}: projects {proj_outcomes} "
                    f"outcomes and ${proj_net:.2f} net value."
                )
            else:
                if proj_outcomes <= 0:
                    continue
                score = (float(proj_outcomes), -block_price)
                note = (
                    f"Whole-block booking at ${block_price:.2f}: projects {proj_outcomes} "
                    f"confirmed outcomes."
                )

            if best_score is None or score > best_score:
                best_score = score
                best_alloc = AllocationDecision(
                    ad_variant_id=m.ad_id,
                    scope_id=m.scope_id,
                    allocation_usd=round(block_price, 2),
                    rationale_note=note,
                )

        if best_alloc is None:
            return AllocationPlan(
                case_id=request.case_id,
                budget_usd=budget,
                allocations=(),
                unallocated_budget_usd=budget,
                excluded_candidates=tuple(excluded),
                allocation_mode="indivisible_block_none_viable",
            )

        unallocated = round(budget - best_alloc.allocation_usd, 2)
        return AllocationPlan(
            case_id=request.case_id,
            budget_usd=budget,
            allocations=(best_alloc,),
            unallocated_budget_usd=unallocated,
            excluded_candidates=tuple(excluded),
            allocation_mode="indivisible_block",
        )

    def _allocate_waterfall(
        self,
        brief_ctx: RetrievedBriefContext,
        candidates: list[AnalyzedDeliveryMetrics],
        bundles_by_del: dict[str, DeliveryPerformanceBundle],
        excluded: list[ExcludedCandidate],
    ) -> AllocationPlan:
        """Greedily allocate budget in objective-efficiency order under scope and ad caps."""
        request = brief_ctx.request
        budget_remaining = round(request.budget_usd, 2)

        # Deduplicate to best candidate per (ad_id, scope_id)
        ranked = sorted(candidates, key=lambda m: _efficiency_sort_key(m, request.objective))
        best_by_pair: dict[tuple[str, str], AnalyzedDeliveryMetrics] = {}
        for m in ranked:
            best_by_pair.setdefault((m.ad_id, m.scope_id), m)
        ordered = sorted(
            best_by_pair.values(),
            key=lambda m: _efficiency_sort_key(m, request.objective),
        )

        scope_remaining: dict[str, float] = {}
        for b in bundles_by_del.values():
            sid = b.scope.scope_id
            if sid not in scope_remaining:
                scope_remaining[sid] = (
                    b.scope.max_spend_usd if b.scope.max_spend_usd is not None else budget_remaining
                )

        ad_scope_remaining: dict[tuple[str, str], float] = {}
        for m in ordered:
            ad_scope_remaining[(m.ad_id, m.scope_id)] = (
                m.effective_ad_cap_usd if m.effective_ad_cap_usd is not None else budget_remaining
            )

        allocations: list[AllocationDecision] = []
        for m in ordered:
            if budget_remaining <= 1e-9:
                break
            sc_rem = scope_remaining.get(m.scope_id, 0.0)
            ad_rem = ad_scope_remaining.get((m.ad_id, m.scope_id), 0.0)
            alloc_amt = round(min(budget_remaining, sc_rem, ad_rem), 2)
            if alloc_amt <= 0.0:
                continue

            budget_remaining = round(budget_remaining - alloc_amt, 2)
            scope_remaining[m.scope_id] = round(sc_rem - alloc_amt, 2)
            ad_scope_remaining[(m.ad_id, m.scope_id)] = round(ad_rem - alloc_amt, 2)

            allocations.append(
                AllocationDecision(
                    ad_variant_id=m.ad_id,
                    scope_id=m.scope_id,
                    allocation_usd=alloc_amt,
                    rationale_note=(
                        f"Ranked eligible placement ({request.objective}={m.primary.value}, "
                        f"secondary={m.secondary.value}% {m.secondary.operator} {m.secondary.limit}%)."
                    ),
                )
            )

        return AllocationPlan(
            case_id=request.case_id,
            budget_usd=round(request.budget_usd, 2),
            allocations=tuple(allocations),
            unallocated_budget_usd=round(max(0.0, budget_remaining), 2),
            excluded_candidates=tuple(excluded),
            allocation_mode="efficiency_waterfall",
        )


def _efficiency_sort_key(
    m: AnalyzedDeliveryMetrics,
    objective: str,
) -> tuple[float, float, float, str, str]:
    """Deterministic ranking key aligned with each client's optimization objective."""
    sec_val = m.secondary.value if m.secondary.value is not None else 100.0
    if objective == "cost_per_outcome":
        primary_val = m.primary.value if m.primary.value is not None else float("inf")
        return (primary_val, sec_val, -float(m.qualifying_outcomes or 0), m.ad_id, m.scope_id)

    if objective == "net_value":
        per_dollar = (
            m.primary.net_value_per_spend_dollar
            if m.primary.net_value_per_spend_dollar is not None
            else -float("inf")
        )
        total_net = m.primary.value if m.primary.value is not None else -float("inf")
        return (-per_dollar, -total_net, sec_val, m.ad_id, m.scope_id)

    # max_confirmed_outcomes
    outcomes = float(m.qualifying_outcomes or 0)
    cpo = round(m.spend_usd / outcomes, 4) if outcomes > 0 else float("inf")
    return (-outcomes, cpo, sec_val, m.ad_id, m.scope_id)


def _explain_non_actionable(m: AnalyzedDeliveryMetrics) -> str:
    if m.eligible is not True:
        return f"Scope {m.scope_id} is not eligible."
    if m.primary.status != "confirmed":
        return f"Primary metric status is {m.primary.status}."
    if m.secondary.status != "confirmed":
        return f"Secondary metric status is {m.secondary.status}."
    if m.secondary.meets_limit is False:
        return (
            f"Failed secondary limit: {m.secondary.name}={m.secondary.value}% "
            f"(requires {m.secondary.operator} {m.secondary.limit}%)."
        )
    if m.qualifying_outcomes is None or m.qualifying_outcomes <= 0:
        return "No confirmed qualifying outcomes."
    if m.primary.value is not None and m.primary.value <= 0:
        return f"Non-positive primary net value ({m.primary.value})."
    return "Failed placement eligibility constraints."
