"""Unified data loader for CSV requests, SQLite databases, and Markdown briefs."""

from __future__ import annotations

import csv
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, TypeVar

from pydantic import BaseModel

from config import AppConfig
from utils.logging_config import get_logger

from .file_registry import FileRegistry, MediaAsset
from .schema_validator import (
    ABTestArmRecord,
    AdLimitRecord,
    AdRecord,
    CampaignBrief,
    CaseScopeRecord,
    DeliveryRecord,
    MarketingRequest,
    OutcomeReportRecord,
    SchemaValidationError,
    SecondaryReportRecord,
    VideoSegmentMetricRecord,
    validate_records,
)

logger = get_logger("ingestion.data_loader")
TModel = TypeVar("TModel", bound=BaseModel)

EXPECTED_REQUEST_COLUMNS: tuple[str, ...] = (
    "case_id",
    "campaign_id",
    "question",
    "as_of",
    "decision_deadline",
    "budget_usd",
    "objective",
    "success_event",
    "outcome_value_usd",
    "incentive_cost_usd",
    "secondary_metric",
    "secondary_operator",
    "secondary_limit_pct",
)


class DataLoadError(RuntimeError):
    """Raised when required dataset files, tables, or integrity constraints fail."""


@dataclass
class DatasetCorpus:
    """In-memory validated and indexed representation of the challenge dataset."""

    requests: list[MarketingRequest]
    briefs: list[CampaignBrief]
    scopes: list[CaseScopeRecord]
    ads: list[AdRecord]
    ad_limits: list[AdLimitRecord]
    deliveries: list[DeliveryRecord]
    outcome_reports: list[OutcomeReportRecord]
    secondary_reports: list[SecondaryReportRecord]
    ab_test_arms: list[ABTestArmRecord]
    video_segments: list[VideoSegmentMetricRecord]
    ad_media: dict[str, list[MediaAsset]]
    file_registry: FileRegistry

    # Indexed lookup tables built in __post_init__
    requests_by_id: dict[str, MarketingRequest] = None  # type: ignore[assignment]
    briefs_by_campaign: dict[str, CampaignBrief] = None  # type: ignore[assignment]
    scopes_by_id: dict[str, CaseScopeRecord] = None  # type: ignore[assignment]
    scopes_by_case: dict[str, list[CaseScopeRecord]] = None  # type: ignore[assignment]
    ads_by_id: dict[str, AdRecord] = None  # type: ignore[assignment]
    ads_by_campaign: dict[str, list[AdRecord]] = None  # type: ignore[assignment]
    limits_by_scope_ad: dict[tuple[str, str], list[AdLimitRecord]] = None  # type: ignore[assignment]
    deliveries_by_id: dict[str, DeliveryRecord] = None  # type: ignore[assignment]
    deliveries_by_scope: dict[str, list[DeliveryRecord]] = None  # type: ignore[assignment]
    outcomes_by_delivery: dict[str, list[OutcomeReportRecord]] = None  # type: ignore[assignment]
    secondary_by_delivery: dict[str, list[SecondaryReportRecord]] = None  # type: ignore[assignment]
    ab_tests_by_id: dict[str, list[ABTestArmRecord]] = None  # type: ignore[assignment]
    ab_tests_by_delivery: dict[str, list[ABTestArmRecord]] = None  # type: ignore[assignment]
    video_segments_by_delivery: dict[str, list[VideoSegmentMetricRecord]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.requests_by_id = {r.case_id: r for r in self.requests}
        self.briefs_by_campaign = {b.campaign_id: b for b in self.briefs}
        self.scopes_by_id = {s.scope_id: s for s in self.scopes}

        scopes_by_case: dict[str, list[CaseScopeRecord]] = defaultdict(list)
        for s in self.scopes:
            if s.case_id is not None:
                scopes_by_case[s.case_id].append(s)
        self.scopes_by_case = dict(scopes_by_case)

        self.ads_by_id = {a.ad_id: a for a in self.ads}
        ads_by_campaign: dict[str, list[AdRecord]] = defaultdict(list)
        for a in self.ads:
            ads_by_campaign[a.campaign_id].append(a)
        self.ads_by_campaign = dict(ads_by_campaign)

        limits_by_scope_ad: dict[tuple[str, str], list[AdLimitRecord]] = defaultdict(list)
        for lim in self.ad_limits:
            limits_by_scope_ad[(lim.scope_id, lim.ad_id)].append(lim)
        self.limits_by_scope_ad = dict(limits_by_scope_ad)

        self.deliveries_by_id = {d.delivery_id: d for d in self.deliveries}
        deliveries_by_scope: dict[str, list[DeliveryRecord]] = defaultdict(list)
        for d in self.deliveries:
            deliveries_by_scope[d.scope_id].append(d)
        self.deliveries_by_scope = dict(deliveries_by_scope)

        outcomes_by_delivery: dict[str, list[OutcomeReportRecord]] = defaultdict(list)
        for o in self.outcome_reports:
            outcomes_by_delivery[o.delivery_id].append(o)
        self.outcomes_by_delivery = dict(outcomes_by_delivery)

        secondary_by_delivery: dict[str, list[SecondaryReportRecord]] = defaultdict(list)
        for sr in self.secondary_reports:
            secondary_by_delivery[sr.delivery_id].append(sr)
        self.secondary_by_delivery = dict(secondary_by_delivery)

        ab_tests_by_id: dict[str, list[ABTestArmRecord]] = defaultdict(list)
        ab_tests_by_delivery: dict[str, list[ABTestArmRecord]] = defaultdict(list)
        for arm in self.ab_test_arms:
            ab_tests_by_id[arm.comparison_id].append(arm)
            ab_tests_by_delivery[arm.delivery_id].append(arm)
        self.ab_tests_by_id = dict(ab_tests_by_id)
        self.ab_tests_by_delivery = dict(ab_tests_by_delivery)

        video_by_delivery: dict[str, list[VideoSegmentMetricRecord]] = defaultdict(list)
        for seg in self.video_segments:
            video_by_delivery[seg.delivery_id].append(seg)
        self.video_segments_by_delivery = dict(video_by_delivery)


class DataLoader:
    """Loads, validates, and cross-checks all dataset inputs into a ``DatasetCorpus``."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._dataset_dir = config.dataset_dir
        self._registry = FileRegistry(self._dataset_dir)

    def load_requests(self, requests_filename: str = "marketing_requests.csv") -> list[MarketingRequest]:
        """Load and validate marketing requests from ``dataset/<requests_filename>``."""
        # Request inputs are intentionally limited to direct children of dataset/.
        # Besides preventing traversal, this avoids accidentally loading arbitrary
        # files through the CLI's --requests option.
        requested_path = Path(requests_filename)
        if requested_path.is_absolute() or len(requested_path.parts) != 1 or requested_path.name in (".", ".."):
            raise DataLoadError("Requests filename must be a single file inside dataset/.")
        csv_path = (self._dataset_dir / requested_path.name).resolve()
        if not csv_path.is_relative_to(self._dataset_dir):
            raise DataLoadError("Requests file resolves outside dataset/.")
        if not csv_path.is_file():
            raise FileNotFoundError(f"Requests CSV not found: {csv_path}")

        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise DataLoadError(f"Requests CSV has no header: {csv_path}")
            missing_cols = set(EXPECTED_REQUEST_COLUMNS) - set(reader.fieldnames)
            if missing_cols:
                raise DataLoadError(
                    f"Requests CSV {csv_path.name} missing columns: {sorted(missing_cols)}"
                )
            rows = list(reader)

        validated = validate_records(MarketingRequest, rows, csv_path.name)
        logger.info("Loaded %d requests from %s", len(validated), csv_path.name)
        return validated

    def load_sqlite_table(
        self,
        db_filename: str,
        table_name: str,
        model_cls: type[TModel],
    ) -> list[TModel]:
        """Load and validate all rows from a SQLite table."""
        db_path = self._dataset_dir / db_filename
        if not db_path.is_file():
            raise FileNotFoundError(f"SQLite database not found: {db_path}")

        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        try:
            cursor = conn.cursor()
            exists = cursor.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                (table_name,),
            ).fetchone()
            if not exists:
                raise DataLoadError(f"Table {table_name!r} not found in {db_filename}")

            raw_rows = [dict(row) for row in cursor.execute(f"SELECT * FROM [{table_name}]").fetchall()]
        finally:
            conn.close()

        # Normalize ads.media_path -> media_paths for AdRecord validation
        if model_cls is AdRecord:
            for row in raw_rows:
                row["media_paths"] = row.pop("media_path", None)

        validated = validate_records(model_cls, raw_rows, f"{db_filename}:{table_name}")
        logger.info("Loaded %d rows from %s:%s", len(validated), db_filename, table_name)
        return validated

    @staticmethod
    def parse_campaign_brief(brief_path: Path) -> CampaignBrief:
        """Parse a Markdown campaign brief into a validated ``CampaignBrief`` model."""
        if not brief_path.is_file():
            raise FileNotFoundError(f"Campaign brief not found: {brief_path}")

        text = brief_path.read_text(encoding="utf-8")

        title_match = re.search(r"^#\s+(.+)$", text, flags=re.MULTILINE)
        cid_match = re.search(r"\*\*Campaign ID\*\*\s+`([^`]+)`", text)
        overview_match = re.search(
            r"##\s+What the campaign is about\s*\n+(.+?)(?=\n##\s+|\Z)",
            text,
            flags=re.DOTALL,
        )
        primary_match = re.search(r"\*\*Primary metric\*\*\s+(.+)", text)
        qualifying_match = re.search(r"\*\*Qualifying outcome\*\*\s+(.+)", text)
        total_budget_match = re.search(r"\*\*Total budget\*\*\s+(.+)", text)
        testing_match = re.search(r"\*\*Testing allowance\*\*\s+(.+)", text)
        deadline_match = re.search(r"\*\*Decision deadline\*\*\s+(.+)", text)

        if not all([title_match, cid_match, overview_match, primary_match, qualifying_match, total_budget_match, testing_match, deadline_match]):
            raise SchemaValidationError(
                f"Campaign brief {brief_path.name} is missing required Markdown sections"
            )

        total_budget_text = total_budget_match.group(1).strip()  # type: ignore[union-attr]
        testing_text = testing_match.group(1).strip()  # type: ignore[union-attr]

        return CampaignBrief(
            campaign_id=cid_match.group(1).strip(),  # type: ignore[union-attr]
            title=title_match.group(1).strip(),  # type: ignore[union-attr]
            overview=" ".join(overview_match.group(1).strip().split()),  # type: ignore[union-attr]
            primary_metric=primary_match.group(1).strip(),  # type: ignore[union-attr]
            qualifying_outcome=qualifying_match.group(1).strip(),  # type: ignore[union-attr]
            total_budget_text=total_budget_text,
            total_budget_usd=_extract_usd_amount(total_budget_text),
            testing_allowance_text=testing_text,
            testing_allowance_usd=_extract_usd_amount(testing_text),
            decision_deadline_note=deadline_match.group(1).strip(),  # type: ignore[union-attr]
            source_filename=brief_path.name,
        )

    def load_campaign_briefs(self) -> list[CampaignBrief]:
        """Load and validate all Markdown briefs from ``dataset/campaign_briefs/``."""
        briefs = [self.parse_campaign_brief(path) for path in self._registry.list_brief_paths()]
        logger.info("Loaded %d campaign briefs", len(briefs))
        return briefs

    def load_corpus(
        self,
        requests_filename: str = "marketing_requests.csv",
        strict_media: bool = True,
        strict_integrity: bool = True,
    ) -> DatasetCorpus:
        """Load all requests, briefs, SQLite tables, and media assets into a ``DatasetCorpus``."""
        requests = self.load_requests(requests_filename=requests_filename)
        briefs = self.load_campaign_briefs()
        scopes = self.load_sqlite_table("case_scopes.sqlite", "case_scopes", CaseScopeRecord)
        ads = self.load_sqlite_table("ads.sqlite", "ads", AdRecord)
        ad_limits = self.load_sqlite_table("ad_limits.sqlite", "ad_limits", AdLimitRecord)
        deliveries = self.load_sqlite_table("delivery_report.sqlite", "delivery_report", DeliveryRecord)
        outcome_reports = self.load_sqlite_table(
            "outcome_reports.sqlite", "outcome_reports", OutcomeReportRecord
        )
        secondary_reports = self.load_sqlite_table(
            "secondary_reports.sqlite", "secondary_reports", SecondaryReportRecord
        )
        ab_test_arms = self.load_sqlite_table("ab_tests.sqlite", "ab_tests", ABTestArmRecord)
        video_segments = self.load_sqlite_table(
            "video_segment_metrics.sqlite", "video_segment_metrics", VideoSegmentMetricRecord
        )

        ad_media = self._registry.register_ads_media(ads, strict=strict_media)

        corpus = DatasetCorpus(
            requests=requests,
            briefs=briefs,
            scopes=scopes,
            ads=ads,
            ad_limits=ad_limits,
            deliveries=deliveries,
            outcome_reports=outcome_reports,
            secondary_reports=secondary_reports,
            ab_test_arms=ab_test_arms,
            video_segments=video_segments,
            ad_media=ad_media,
            file_registry=self._registry,
        )
        self.validate_referential_integrity(corpus, strict=strict_integrity)
        return corpus

    @staticmethod
    def validate_referential_integrity(corpus: DatasetCorpus, strict: bool = True) -> list[str]:
        """Verify foreign-key relationships across CSVs, briefs, and SQLite tables.

        Returns:
            List of integrity error descriptions (empty when clean).
        """
        errors: list[str] = []

        for req in corpus.requests:
            if req.campaign_id not in corpus.briefs_by_campaign:
                errors.append(f"Request {req.case_id} references unknown campaign {req.campaign_id}")
            if req.case_id not in corpus.scopes_by_case:
                errors.append(f"Request {req.case_id} has no rows in case_scopes")

        for lim in corpus.ad_limits:
            if lim.scope_id not in corpus.scopes_by_id:
                errors.append(f"AdLimit {lim.limit_id} references unknown scope {lim.scope_id}")
            if lim.ad_id not in corpus.ads_by_id:
                errors.append(f"AdLimit {lim.limit_id} references unknown ad {lim.ad_id}")

        for d in corpus.deliveries:
            if d.scope_id not in corpus.scopes_by_id:
                errors.append(f"Delivery {d.delivery_id} references unknown scope {d.scope_id}")
            if d.ad_id not in corpus.ads_by_id:
                errors.append(f"Delivery {d.delivery_id} references unknown ad {d.ad_id}")

        for o in corpus.outcome_reports:
            if o.delivery_id not in corpus.deliveries_by_id:
                errors.append(f"OutcomeReport {o.report_id} references unknown delivery {o.delivery_id}")

        for sr in corpus.secondary_reports:
            if sr.delivery_id not in corpus.deliveries_by_id:
                errors.append(f"SecondaryReport {sr.report_id} references unknown delivery {sr.delivery_id}")

        for arm in corpus.ab_test_arms:
            if arm.delivery_id not in corpus.deliveries_by_id:
                errors.append(
                    f"ABTest {arm.comparison_id}:{arm.arm_id} references unknown delivery {arm.delivery_id}"
                )

        for seg in corpus.video_segments:
            if seg.delivery_id not in corpus.deliveries_by_id:
                errors.append(
                    f"VideoSegment {seg.segment_report_id} references unknown delivery {seg.delivery_id}"
                )

        if errors:
            msg = f"Referential integrity check found {len(errors)} issue(s): {errors[:5]}"
            if strict:
                raise DataLoadError(msg)
            logger.warning(msg)
        else:
            logger.info("Referential integrity verified with 0 errors across all tables.")
        return errors


def _extract_usd_amount(text: str) -> Optional[float]:
    """Extract numeric USD amount from strings like ``USD 580.`` or ``Up to USD 280 of the total.``."""
    match = re.search(r"USD\s+([0-9]+(?:\.[0-9]+)?)", text)
    if not match:
        return None
    return float(match.group(1))
