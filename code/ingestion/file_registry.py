"""Registry for discovering and resolving campaign briefs and creative media files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

from utils.logging_config import get_logger

from .schema_validator import AdRecord

logger = get_logger("ingestion.file_registry")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}


@dataclass(frozen=True)
class MediaAsset:
    """Resolved local creative asset metadata."""

    relative_path: str
    absolute_path: Path
    media_type: Literal["image", "video", "other"]
    extension: str
    size_bytes: int
    exists: bool


class FileRegistry:
    """Resolves campaign brief paths and local creative media assets safely.

    Ensures path traversal cannot escape ``dataset_dir``, verifies file existence,
    and indexes multi-asset (carousel) ads uniformly.
    """

    def __init__(self, dataset_dir: Path) -> None:
        self._dataset_dir = dataset_dir.resolve()
        self._briefs_dir = self._dataset_dir / "campaign_briefs"
        self._media_dir = self._dataset_dir / "media"
        self._media_cache: dict[str, MediaAsset] = {}

    @property
    def dataset_dir(self) -> Path:
        """Return the resolved dataset root directory."""
        return self._dataset_dir

    def list_brief_paths(self) -> list[Path]:
        """Return sorted Markdown brief paths in ``dataset/campaign_briefs/``."""
        if not self._briefs_dir.is_dir():
            raise FileNotFoundError(f"Campaign briefs directory not found: {self._briefs_dir}")
        return sorted(self._briefs_dir.glob("*.md"))

    def list_disk_media_files(self) -> list[Path]:
        """Return all media file paths found on disk under ``dataset/media/``."""
        if not self._media_dir.is_dir():
            raise FileNotFoundError(f"Media directory not found: {self._media_dir}")
        return sorted(p for p in self._media_dir.rglob("*") if p.is_file())

    def resolve_media_path(self, relative_path: str) -> MediaAsset:
        """Resolve a single relative media path (e.g., ``media/brand/file.jpg``).

        Args:
            relative_path: Path relative to ``dataset_dir``.

        Returns:
            ``MediaAsset`` describing existence, type, and size.

        Raises:
            ValueError: If ``relative_path`` attempts to escape ``dataset_dir``.
        """
        normalized = relative_path.strip().replace("\\", "/")
        if not normalized.startswith("media/"):
            raise ValueError(f"Media path must be inside dataset/media/: {relative_path!r}")
        if normalized in self._media_cache:
            return self._media_cache[normalized]

        media_root = self._media_dir.resolve()
        candidate = (self._dataset_dir / normalized).resolve()
        if (
            not media_root.is_relative_to(self._dataset_dir)
            or not candidate.is_relative_to(media_root)
        ):
            raise ValueError(f"Media path escapes dataset/media/: {relative_path!r}")

        ext = candidate.suffix.lower()
        if ext in IMAGE_EXTENSIONS:
            media_type: Literal["image", "video", "other"] = "image"
        elif ext in VIDEO_EXTENSIONS:
            media_type = "video"
        else:
            media_type = "other"

        exists = candidate.is_file()
        size_bytes = candidate.stat().st_size if exists else 0

        asset = MediaAsset(
            relative_path=normalized,
            absolute_path=candidate,
            media_type=media_type,
            extension=ext,
            size_bytes=size_bytes,
            exists=exists,
        )
        self._media_cache[normalized] = asset
        return asset

    def register_ads_media(
        self,
        ads: list[AdRecord],
        strict: bool = True,
    ) -> dict[str, list[MediaAsset]]:
        """Resolve and optionally verify all media assets referenced by ``ads``.

        Args:
            ads: Validated ad records.
            strict: If ``True``, raises ``FileNotFoundError`` if any referenced asset
                is missing on disk.

        Returns:
            Mapping of ``ad_id`` to resolved ``MediaAsset`` objects.
        """
        ad_media: dict[str, list[MediaAsset]] = {}
        missing: list[tuple[str, str]] = []

        for ad in ads:
            resolved_assets: list[MediaAsset] = []
            for rel_path in ad.media_paths:
                asset = self.resolve_media_path(rel_path)
                resolved_assets.append(asset)
                if not asset.exists:
                    missing.append((ad.ad_id, rel_path))
            ad_media[ad.ad_id] = resolved_assets

        if missing:
            sample = ", ".join(f"{ad_id}:{path}" for ad_id, path in missing[:5])
            msg = f"Missing {len(missing)} referenced media asset(s): {sample}"
            if strict:
                raise FileNotFoundError(msg)
            logger.warning(msg)

        logger.info(
            "Registered media for %d ads (%d unique asset paths)",
            len(ad_media),
            len(self._media_cache),
        )
        return ad_media

    def get_ad_media(self, ad: AdRecord) -> list[MediaAsset]:
        """Return resolved ``MediaAsset`` entries for a single ``AdRecord``."""
        return [self.resolve_media_path(p) for p in ad.media_paths]
