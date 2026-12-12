"""Reusable helper functions for date parsing, CSV normalization, and JSON output."""

from __future__ import annotations

import json
from datetime import date
from typing import Any, Optional


def parse_iso_date(value: str | date | None) -> Optional[date]:
    """Parse an ISO-8601 ``YYYY-MM-DD`` date string or return ``None`` if blank.

    Args:
        value: Input string, ``date`` instance, or ``None``.

    Returns:
        Parsed ``datetime.date`` or ``None`` when empty/null.

    Raises:
        ValueError: If ``value`` is non-empty and not a valid ISO date.
    """
    if value is None:
        return None
    if isinstance(value, date):
        return value
    cleaned = str(value).strip()
    if not cleaned:
        return None
    return date.fromisoformat(cleaned)


def clean_optional_float(value: Any) -> Optional[float]:
    """Convert numeric or non-empty string values to ``float``, else ``None``."""
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    cleaned = str(value).strip()
    if not cleaned:
        return None
    return float(cleaned)


def clean_optional_int(value: Any) -> Optional[int]:
    """Convert integer or non-empty string values to ``int``, else ``None``."""
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    cleaned = str(value).strip()
    if not cleaned:
        return None
    return int(cleaned)


def split_media_paths(raw_path: Optional[str]) -> list[str]:
    """Split newline-delimited ``media_path`` strings into clean relative paths.

    Carousel ads in ``ads.sqlite`` store multiple asset paths separated by ``\\n``.
    """
    if raw_path is None:
        return []
    return [line.strip() for line in str(raw_path).splitlines() if line.strip()]


def to_compact_json(data: Any) -> str:
    """Serialize data into compact single-line UTF-8 JSON for ``output.csv``."""
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))
