"""Data ingestion package for loading and validating the challenge corpus."""

from .data_loader import DataLoader, DatasetCorpus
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
)

__all__ = [
    "ABTestArmRecord",
    "AdLimitRecord",
    "AdRecord",
    "CampaignBrief",
    "CaseScopeRecord",
    "DataLoader",
    "DatasetCorpus",
    "DeliveryRecord",
    "FileRegistry",
    "MarketingRequest",
    "MediaAsset",
    "OutcomeReportRecord",
    "SchemaValidationError",
    "SecondaryReportRecord",
    "VideoSegmentMetricRecord",
]
