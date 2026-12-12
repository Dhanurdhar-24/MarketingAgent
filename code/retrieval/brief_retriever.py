"""Client brief and structured request requirements retrieval."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from ingestion.data_loader import DatasetCorpus
from ingestion.schema_validator import CampaignBrief, MarketingRequest
from utils.logging_config import get_logger

logger = get_logger("retrieval.brief_retriever")


class RetrievalError(LookupError):
    """Raised when required case, campaign, or evidence records cannot be retrieved."""


@dataclass(frozen=True)
class RetrievedBriefContext:
    """Structured client requirements combined with campaign brief metadata."""

    request: MarketingRequest
    brief: CampaignBrief
    referenced_delivery_ids: tuple[str, ...]
    referenced_ad_ids: tuple[str, ...]
    min_confirmed_outcomes_required: Optional[int]
    requires_whole_block: bool
    mentions_test_constraints: bool


class BriefRetriever:
    """Retrieves campaign briefs and parses explicit operational constraints from requests."""

    def __init__(self, corpus: DatasetCorpus) -> None:
        self._corpus = corpus

    def retrieve(self, case_id: str) -> RetrievedBriefContext:
        """Retrieve brief and structured request context for a ``case_id``."""
        if not case_id or not case_id.strip():
            raise ValueError("case_id must be a non-empty string")
        request = self._corpus.requests_by_id.get(case_id)
        if request is None:
            raise RetrievalError(f"Unknown case_id: {case_id!r}")
        return self.retrieve_for_request(request)

    def retrieve_for_request(self, request: MarketingRequest) -> RetrievedBriefContext:
        """Retrieve the campaign brief and parsed constraints for a ``MarketingRequest``."""
        brief = self._corpus.briefs_by_campaign.get(request.campaign_id)
        if brief is None:
            raise RetrievalError(
                f"Campaign brief not found for {request.campaign_id!r} (case {request.case_id})"
            )

        question = request.question
        referenced_deliveries = tuple(dict.fromkeys(re.findall(r"\bdelivery_\d+\b", question)))
        referenced_ads = tuple(dict.fromkeys(re.findall(r"\bad_\d+\b", question)))

        min_outcomes = _extract_min_confirmed_outcomes(question)
        q_lower = question.lower()
        requires_whole_block = (
            "no partial blocks" in q_lower
            or "at most one complete block" in q_lower
            or "full-budget alternatives" in q_lower
            or "book at most one" in q_lower
        )
        mentions_test_constraints = any(
            kw in q_lower
            for kw in ("test", "a/b", "arm", "quote", "split", "compare", "experiment")
        )

        logger.debug(
            "Retrieved brief for %s (%s): objective=%s, budget=%.2f, refs=%s",
            request.case_id,
            request.campaign_id,
            request.objective,
            request.budget_usd,
            referenced_deliveries,
        )

        return RetrievedBriefContext(
            request=request,
            brief=brief,
            referenced_delivery_ids=referenced_deliveries,
            referenced_ad_ids=referenced_ads,
            min_confirmed_outcomes_required=min_outcomes,
            requires_whole_block=requires_whole_block,
            mentions_test_constraints=mentions_test_constraints,
        )


def _extract_min_confirmed_outcomes(question: str) -> Optional[int]:
    """Extract explicit minimum confirmed outcome sample threshold from question text."""
    match = re.search(
        r"require\s+at\s+least\s+(\d+)\s+confirmed\s+outcomes?",
        question,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    return int(match.group(1))
