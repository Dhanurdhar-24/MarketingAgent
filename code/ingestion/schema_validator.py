"""Pydantic schemas and validation helpers for all ingested dataset tables."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal, Optional, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from utils.helpers import clean_optional_float, clean_optional_int, parse_iso_date, split_media_paths


TModel = TypeVar("TModel", bound=BaseModel)


class SchemaValidationError(ValueError):
    """Raised when one or more ingested records fail schema validation."""


class MarketingRequest(BaseModel):
    """Validated row from ``marketing_requests.csv`` or ``sample_marketing_requests.csv``."""

    model_config = ConfigDict(frozen=True)

    case_id: str = Field(min_length=1)
    campaign_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    as_of: date
    decision_deadline: date
    budget_usd: float = Field(ge=0.0)
    objective: Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"]
    success_event: str = Field(min_length=1)
    outcome_value_usd: Optional[float] = Field(default=None, ge=0.0)
    incentive_cost_usd: Optional[float] = Field(default=None, ge=0.0)
    secondary_metric: str = Field(min_length=1)
    secondary_operator: Literal["<=", ">="]
    secondary_limit_pct: float = Field(ge=0.0, le=100.0)

    @field_validator("as_of", "decision_deadline", mode="before")
    @classmethod
    def _parse_dates(cls, v: Any) -> date:
        parsed = parse_iso_date(v)
        if parsed is None:
            raise ValueError("Date field is required")
        return parsed

    @field_validator("outcome_value_usd", "incentive_cost_usd", mode="before")
    @classmethod
    def _parse_opt_floats(cls, v: Any) -> Optional[float]:
        return clean_optional_float(v)

    @model_validator(mode="after")
    def _check_deadline_order(self) -> "MarketingRequest":
        if self.decision_deadline < self.as_of:
            raise ValueError(
                f"decision_deadline ({self.decision_deadline}) precedes as_of ({self.as_of})"
            )
        return self


class CampaignBrief(BaseModel):
    """Validated structured representation of a Markdown brief in ``campaign_briefs/``."""

    model_config = ConfigDict(frozen=True)

    campaign_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    overview: str = Field(min_length=1)
    primary_metric: str = Field(min_length=1)
    qualifying_outcome: str = Field(min_length=1)
    total_budget_text: str = Field(min_length=1)
    total_budget_usd: Optional[float] = Field(default=None, ge=0.0)
    testing_allowance_text: str = Field(min_length=1)
    testing_allowance_usd: Optional[float] = Field(default=None, ge=0.0)
    decision_deadline_note: str = Field(min_length=1)
    source_filename: str = Field(min_length=1)


class CaseScopeRecord(BaseModel):
    """Validated row from ``case_scopes.sqlite``."""

    model_config = ConfigDict(frozen=True)

    scope_id: str = Field(min_length=1)
    case_id: Optional[str] = None
    country: str = Field(min_length=1)
    region: str = Field(min_length=1)
    audience: str = Field(min_length=1)
    platform: str = Field(min_length=1)
    channel: str = Field(min_length=1)
    device: str = Field(min_length=1)
    os: str = Field(min_length=1)
    language: Optional[str] = None
    age_band: str = Field(min_length=1)
    eligible: Optional[bool] = None
    max_spend_usd: Optional[float] = Field(default=None, ge=0.0)

    @field_validator("eligible", mode="before")
    @classmethod
    def _parse_eligible(cls, v: Any) -> Optional[bool]:
        if v is None:
            return None
        if isinstance(v, bool):
            return v
        if isinstance(v, int) and v in (0, 1):
            return bool(v)
        raise ValueError(f"Unexpected eligible flag: {v!r}")


class AdRecord(BaseModel):
    """Validated row from ``ads.sqlite`` with normalized ``media_paths``."""

    model_config = ConfigDict(frozen=True)

    ad_id: str = Field(min_length=1)
    campaign_id: str = Field(min_length=1)
    ad_copy: Optional[str] = None
    cta: Optional[str] = None
    media_paths: list[str] = Field(default_factory=list)
    ad_source: Literal["campaign", "peer"]
    brand: str = Field(min_length=1)

    @field_validator("ad_copy", "cta", mode="before")
    @classmethod
    def _clean_optional_text(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        cleaned = str(v).strip()
        return cleaned if cleaned else None

    @field_validator("media_paths", mode="before")
    @classmethod
    def _normalize_media_paths(cls, v: Any) -> list[str]:
        if isinstance(v, list):
            return [str(item).strip() for item in v if str(item).strip()]
        return split_media_paths(v)


class AdLimitRecord(BaseModel):
    """Validated time-versioned row from ``ad_limits.sqlite``."""

    model_config = ConfigDict(frozen=True)

    limit_id: str = Field(min_length=1)
    scope_id: str = Field(min_length=1)
    ad_id: str = Field(min_length=1)
    max_spend_usd: float = Field(ge=0.0)
    remaining_capacity: Optional[int] = Field(default=None, ge=0)
    effective_on: date
    reported_on: date
    reason: str = Field(min_length=1)

    @field_validator("effective_on", "reported_on", mode="before")
    @classmethod
    def _parse_dates(cls, v: Any) -> date:
        parsed = parse_iso_date(v)
        if parsed is None:
            raise ValueError("Date field is required")
        return parsed


class DeliveryRecord(BaseModel):
    """Validated row from ``delivery_report.sqlite``."""

    model_config = ConfigDict(frozen=True)

    delivery_id: str = Field(min_length=1)
    scope_id: str = Field(min_length=1)
    delivery_date: date
    impressions: int = Field(ge=0)
    clicks: int = Field(ge=0)
    interactions: int = Field(ge=0)
    video_starts: Optional[int] = Field(default=None, ge=0)
    spend_usd: float = Field(ge=0.0)
    ad_id: str = Field(min_length=1)

    @field_validator("delivery_date", mode="before")
    @classmethod
    def _parse_delivery_date(cls, v: Any) -> date:
        parsed = parse_iso_date(v)
        if parsed is None:
            raise ValueError("delivery_date is required")
        return parsed

    @field_validator("video_starts", mode="before")
    @classmethod
    def _parse_video_starts(cls, v: Any) -> Optional[int]:
        return clean_optional_int(v)


class OutcomeReportRecord(BaseModel):
    """Validated row from ``outcome_reports.sqlite``."""

    model_config = ConfigDict(frozen=True)

    report_id: str = Field(min_length=1)
    delivery_id: str = Field(min_length=1)
    event: str = Field(min_length=1)
    stage: Literal["funnel", "outcome"]
    count: Optional[int] = Field(default=None, ge=0)
    reported_on: date
    settles_on: Optional[date] = None
    measurement_definition: Optional[str] = None

    @field_validator("reported_on", mode="before")
    @classmethod
    def _parse_reported_on(cls, v: Any) -> date:
        parsed = parse_iso_date(v)
        if parsed is None:
            raise ValueError("reported_on is required")
        return parsed

    @field_validator("settles_on", mode="before")
    @classmethod
    def _parse_settles_on(cls, v: Any) -> Optional[date]:
        return parse_iso_date(v)


class SecondaryReportRecord(BaseModel):
    """Validated row from ``secondary_reports.sqlite``."""

    model_config = ConfigDict(frozen=True)

    report_id: str = Field(min_length=1)
    delivery_id: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    numerator: Optional[int] = Field(default=None, ge=0)
    denominator: int = Field(ge=0)
    window_days: int = Field(gt=0)
    reported_on: date
    settles_on: Optional[date] = None

    @field_validator("reported_on", mode="before")
    @classmethod
    def _parse_reported_on(cls, v: Any) -> date:
        parsed = parse_iso_date(v)
        if parsed is None:
            raise ValueError("reported_on is required")
        return parsed

    @field_validator("settles_on", mode="before")
    @classmethod
    def _parse_settles_on(cls, v: Any) -> Optional[date]:
        return parse_iso_date(v)


class ABTestArmRecord(BaseModel):
    """Validated row from ``ab_tests.sqlite``."""

    model_config = ConfigDict(frozen=True)

    comparison_id: str = Field(min_length=1)
    arm_id: str = Field(min_length=1)
    delivery_id: str = Field(min_length=1)
    assignment_method: str = Field(min_length=1)
    changed_element: str = Field(min_length=1)
    held_fixed: str = Field(min_length=1)
    reported_on: date

    @field_validator("reported_on", mode="before")
    @classmethod
    def _parse_reported_on(cls, v: Any) -> date:
        parsed = parse_iso_date(v)
        if parsed is None:
            raise ValueError("reported_on is required")
        return parsed


class VideoSegmentMetricRecord(BaseModel):
    """Validated row from ``video_segment_metrics.sqlite``."""

    model_config = ConfigDict(frozen=True)

    segment_report_id: str = Field(min_length=1)
    delivery_id: str = Field(min_length=1)
    segment_start_ms: int = Field(ge=0)
    segment_end_ms: int = Field(gt=0)
    playbacks_at_start: int = Field(ge=0)
    playbacks_at_end: int = Field(ge=0)
    cta_clicks: int = Field(ge=0)
    reported_on: date

    @field_validator("reported_on", mode="before")
    @classmethod
    def _parse_reported_on(cls, v: Any) -> date:
        parsed = parse_iso_date(v)
        if parsed is None:
            raise ValueError("reported_on is required")
        return parsed

    @model_validator(mode="after")
    def _check_segment_bounds(self) -> "VideoSegmentMetricRecord":
        if self.segment_end_ms <= self.segment_start_ms:
            raise ValueError(
                f"segment_end_ms ({self.segment_end_ms}) must exceed segment_start_ms ({self.segment_start_ms})"
            )
        return self


def validate_records(
    model_cls: type[TModel],
    rows: list[dict[str, Any]],
    source_name: str,
) -> list[TModel]:
    """Validate a sequence of row dictionaries into typed Pydantic models.

    Args:
        model_cls: Target Pydantic model class.
        rows: List of raw dictionary records.
        source_name: Human-readable dataset source label for error diagnostics.

    Returns:
        Validated list of ``model_cls`` instances.

    Raises:
        SchemaValidationError: If any record fails validation.
    """
    validated: list[TModel] = []
    for idx, row in enumerate(rows):
        try:
            validated.append(model_cls.model_validate(row))
        except ValidationError as exc:
            raise SchemaValidationError(
                f"Validation failed in {source_name} at row {idx}: {exc}"
            ) from exc
    return validated
