"""Central configuration for the Marketing Intelligence and Budget Allocation Agent."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


def _default_repo_root() -> Path:
    """Return the repository root derived from ``code/config.py``."""
    return Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime configuration for paths, models, and execution settings.

    Attributes:
        repo_root: Root directory containing ``code/``, ``dataset/``, and ``output.csv``.
        dataset_dir: Directory holding CSV requests, SQLite databases, briefs, and media.
        campaign_briefs_dir: Directory containing the Markdown campaign briefs.
        media_dir: Directory containing creative image and video assets.
        output_csv_path: Target path for the generated ``output.csv`` file.
        evaluation_dir: Directory where evaluation reports are written.
        cache_dir: Directory for cached multimodal analyses and run artifacts.
        groq_api_key: Groq API key loaded from environment (hidden from ``repr``).
        groq_text_model: Default Groq model identifier for text reasoning.
        groq_vision_model: Default Groq model identifier for multimodal inspection.
        log_level: Logging verbosity level (e.g., ``INFO``, ``DEBUG``).
    """

    repo_root: Path = field(default_factory=_default_repo_root)
    dataset_dir: Path = field(init=False)
    campaign_briefs_dir: Path = field(init=False)
    media_dir: Path = field(init=False)
    output_csv_path: Path = field(init=False)
    evaluation_dir: Path = field(init=False)
    cache_dir: Path = field(init=False)
    groq_api_key: Optional[str] = field(default=None, repr=False)
    groq_text_model: str = "llama-3.3-70b-versatile"
    groq_vision_model: str = "meta-llama/llama-4-scout-17b-16e-instruct"
    log_level: str = "INFO"

    SQLITE_TABLES: tuple[str, ...] = (
        "case_scopes",
        "ads",
        "ad_limits",
        "delivery_report",
        "outcome_reports",
        "secondary_reports",
        "ab_tests",
        "video_segment_metrics",
    )

    def __post_init__(self) -> None:
        resolved_root = self.repo_root.resolve()
        object.__setattr__(self, "repo_root", resolved_root)
        object.__setattr__(self, "dataset_dir", resolved_root / "dataset")
        object.__setattr__(self, "campaign_briefs_dir", resolved_root / "dataset" / "campaign_briefs")
        object.__setattr__(self, "media_dir", resolved_root / "dataset" / "media")
        object.__setattr__(self, "output_csv_path", resolved_root / "output.csv")
        object.__setattr__(self, "evaluation_dir", resolved_root / "code" / "evaluation")
        object.__setattr__(self, "cache_dir", resolved_root / "code" / ".cache")

    @classmethod
    def from_env(
        cls,
        repo_root: Optional[Path] = None,
        env_file: Optional[Path] = None,
    ) -> "AppConfig":
        """Load configuration from ``.env`` and process environment variables.

        Args:
            repo_root: Optional override for the repository root path.
            env_file: Optional path to a ``.env`` file. Defaults to ``<repo_root>/.env``.

        Returns:
            A populated ``AppConfig`` instance.
        """
        root = (repo_root or _default_repo_root()).resolve()
        dotenv_path = env_file or (root / ".env")
        if dotenv_path.exists():
            load_dotenv(dotenv_path=dotenv_path, override=False)

        return cls(
            repo_root=root,
            groq_api_key=os.getenv("GROQ_API_KEY") or None,
            groq_text_model=os.getenv("GROQ_TEXT_MODEL", "llama-3.3-70b-versatile"),
            groq_vision_model=os.getenv(
                "GROQ_VISION_MODEL",
                "meta-llama/llama-4-scout-17b-16e-instruct",
            ),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        )
