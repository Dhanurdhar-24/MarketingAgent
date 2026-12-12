"""Creative copy, video segment, and cached multimodal media analysis."""

from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Optional, Protocol

import httpx

from config import AppConfig
from ingestion.file_registry import MediaAsset
from retrieval.creative_retriever import CreativeAssetBundle, RetrievedCreatives
from utils.helpers import parse_rate_limit_reset
from utils.logging_config import get_logger

from .comparison_engine import ComparisonEngine, VideoSegmentInsight

logger = get_logger("analysis.creative_analyzer")

MediaInspectionStatus = Literal["inspected", "text_only", "not_inspected", "failed"]


@dataclass(frozen=True)
class VisionCallResult:
    """Structured response and token accounting from a multimodal inspection call."""

    summary_text: str
    model: str
    prompt_tokens: int
    completion_tokens: int


class VisionClientProtocol(Protocol):
    """Protocol allowing deterministic mocking of multimodal vision inspection in tests."""

    def inspect_images(
        self,
        image_paths: list[Path],
        prompt: str,
    ) -> VisionCallResult:
        """Inspect one or more image files and return a grounded visual description."""
        ...


class GroqVisionClient:
    """Groq OpenAI-compatible vision client over ``httpx`` (no extra SDK dependency)."""

    API_URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(
        self,
        api_key: str,
        model: str = "qwen/qwen3.8-27b",
        timeout_seconds: float = 45.0,
        max_retries: int = 6,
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

    def inspect_images(
        self,
        image_paths: list[Path],
        prompt: str,
    ) -> VisionCallResult:
        """Send up to 5 local JPEG/PNG images as base64 data URLs to Groq Vision."""
        if not image_paths:
            raise ValueError("At least one image path is required for vision inspection")

        content_parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for img_path in image_paths[:5]:
            mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
            b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            content_parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64}"},
                }
            )

        payload = {
            "model": self._model,
            "messages": [{"role": "user", "content": content_parts}],
            "temperature": 0.1,
            "max_tokens": 350,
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
                        body_lower = resp.text.lower()
                        if resp.status_code == 429 and (
                            "tokens per day" in body_lower or "tpd" in body_lower
                        ):
                            raise RuntimeError(f"Groq Vision daily quota (TPD) reached: {resp.text[:200]}")
                        retry_after = float(resp.headers.get("retry-after", 0.0))
                        reset_wait = parse_rate_limit_reset(
                            resp.headers.get("x-ratelimit-reset-tokens"),
                            default_seconds=2.0 * (attempt + 1),
                        )
                        wait_s = min(max(retry_after, reset_wait, 1.5), 30.0)
                        logger.warning(
                            "Groq Vision HTTP %d on attempt %d; waiting %.1fs",
                            resp.status_code,
                            attempt + 1,
                            wait_s,
                        )
                        time.sleep(wait_s)
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    rem_tok = resp.headers.get("x-ratelimit-remaining-tokens")
                    if rem_tok is not None and int(rem_tok) < 1500:
                        pace_s = parse_rate_limit_reset(
                            resp.headers.get("x-ratelimit-reset-tokens"),
                            default_seconds=3.0,
                        )
                        time.sleep(min(pace_s + 0.3, 20.0))
                    choices = data.get("choices") or []
                    text = choices[0]["message"]["content"].strip() if choices else ""
                    usage = data.get("usage") or {}
                    return VisionCallResult(
                        summary_text=text,
                        model=data.get("model", self._model),
                        prompt_tokens=int(usage.get("prompt_tokens", 0)),
                        completion_tokens=int(usage.get("completion_tokens", 0)),
                    )
            except (httpx.HTTPError, ValueError) as exc:
                last_exc = exc
                if attempt + 1 < self._max_retries:
                    time.sleep(1.5 * (attempt + 1))

        raise RuntimeError(f"Groq Vision API call failed after {self._max_retries} attempts: {last_exc}")


@dataclass(frozen=True)
class MediaVisualSummary:
    """Cached multimodal summary for an ad's visual assets."""

    ad_id: str
    status: MediaInspectionStatus
    media_types: tuple[str, ...]
    visual_description: Optional[str]
    model: Optional[str] = None
    error: Optional[str] = None


@dataclass(frozen=True)
class CreativeAnalysisReport:
    """Combined deterministic copy/segment analysis and visual inspection for an ad."""

    ad_id: str
    ad_source: str
    brand: str
    ad_copy: Optional[str]
    copy_sentences: tuple[str, ...]
    cta: Optional[str]
    detected_incentives: tuple[str, ...]
    media_summary: MediaVisualSummary
    video_segments: dict[str, tuple[VideoSegmentInsight, ...]]
    top_cta_segment: Optional[VideoSegmentInsight]


class CreativeAnalyzer:
    """Analyzes ad copy, video segment engagement, and visual assets with caching."""

    def __init__(
        self,
        cache_path: Optional[Path] = None,
        vision_client: Optional[VisionClientProtocol] = None,
        enable_vision: bool = True,
    ) -> None:
        self._cache_path = cache_path
        self._vision_client = vision_client
        self._enable_vision = enable_vision
        self._cache: dict[str, dict[str, Any]] = self._load_cache()
        self.total_vision_calls = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self._vision_quota_exhausted = False

    @classmethod
    def from_config(
        cls,
        config: AppConfig,
        enable_vision: bool = True,
    ) -> "CreativeAnalyzer":
        """Construct a ``CreativeAnalyzer`` configured with ``GroqVisionClient`` if keyed."""
        cache_path = config.cache_dir / "creative_vision_cache.json"
        client: Optional[VisionClientProtocol] = None
        if enable_vision and config.groq_api_key:
            client = GroqVisionClient(
                api_key=config.groq_api_key,
                model=config.groq_vision_model,
            )
        return cls(
            cache_path=cache_path,
            vision_client=client,
            enable_vision=enable_vision,
        )

    def analyze_creative(
        self,
        bundle: CreativeAssetBundle,
        inspect_media: bool = False,
    ) -> CreativeAnalysisReport:
        """Analyze copy, CTA, video segments, and optionally visual media for one ad."""
        ad = bundle.ad
        sentences = _split_sentences(ad.ad_copy)
        incentives = _extract_incentives(ad.ad_copy)
        segments = ComparisonEngine.analyze_video_segments(bundle)

        top_seg: Optional[VideoSegmentInsight] = None
        all_segs = [s for seg_list in segments.values() for s in seg_list]
        if all_segs:
            rated = [s for s in all_segs if s.cta_clicks_per_100_starts is not None]
            if rated:
                top_seg = max(
                    rated,
                    key=lambda s: (s.cta_clicks_per_100_starts or 0.0, s.cta_clicks),
                )

        media_summary = self._inspect_ad_media(
            ad_id=ad.ad_id,
            ad_copy=ad.ad_copy,
            media_assets=bundle.media_assets,
            segment_insights=all_segs,
            inspect_media=inspect_media,
        )

        return CreativeAnalysisReport(
            ad_id=ad.ad_id,
            ad_source=ad.ad_source,
            brand=ad.brand,
            ad_copy=ad.ad_copy,
            copy_sentences=sentences,
            cta=ad.cta,
            detected_incentives=incentives,
            media_summary=media_summary,
            video_segments=segments,
            top_cta_segment=top_seg,
        )

    def analyze_case_creatives(
        self,
        creatives: RetrievedCreatives,
        inspect_media: bool = False,
    ) -> dict[str, CreativeAnalysisReport]:
        """Analyze all campaign and peer creatives retrieved for a case."""
        reports: dict[str, CreativeAnalysisReport] = {}
        for ad_id, bundle in creatives.creatives_by_id.items():
            reports[ad_id] = self.analyze_creative(bundle, inspect_media=inspect_media)
        return reports

    def _inspect_ad_media(
        self,
        ad_id: str,
        ad_copy: Optional[str],
        media_assets: tuple[MediaAsset, ...],
        segment_insights: list[VideoSegmentInsight],
        inspect_media: bool,
    ) -> MediaVisualSummary:
        if not media_assets:
            return MediaVisualSummary(
                ad_id=ad_id,
                status="text_only",
                media_types=(),
                visual_description=None,
            )

        media_types = tuple(dict.fromkeys(m.media_type for m in media_assets))
        media_key = "|".join(m.relative_path for m in media_assets)
        cached = self._cache.get(media_key) or self._cache.get(ad_id)
        if cached and cached.get("status") == "inspected":
            return MediaVisualSummary(
                ad_id=ad_id,
                status="inspected",
                media_types=tuple(cached.get("media_types", media_types)),
                visual_description=cached.get("visual_description"),
                model=cached.get("model"),
            )

        if (
            not inspect_media
            or not self._enable_vision
            or self._vision_client is None
            or self._vision_quota_exhausted
        ):
            return MediaVisualSummary(
                ad_id=ad_id,
                status="not_inspected",
                media_types=media_types,
                visual_description=None,
            )

        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                frame_paths = _prepare_images_for_vision(
                    media_assets=media_assets,
                    segment_insights=segment_insights,
                    tmp_dir=Path(tmp_dir),
                )
                if not frame_paths:
                    return MediaVisualSummary(
                        ad_id=ad_id,
                        status="not_inspected",
                        media_types=media_types,
                        visual_description=None,
                        error="No inspectable image frames could be extracted.",
                    )

                prompt = _build_vision_prompt(ad_id, ad_copy, media_assets, segment_insights)
                res = self._vision_client.inspect_images(frame_paths, prompt)
                self.total_vision_calls += 1
                self.total_prompt_tokens += res.prompt_tokens
                self.total_completion_tokens += res.completion_tokens

                summary = MediaVisualSummary(
                    ad_id=ad_id,
                    status="inspected",
                    media_types=media_types,
                    visual_description=res.summary_text,
                    model=res.model,
                )
                self._cache[media_key] = asdict(summary)
                self._cache[ad_id] = asdict(summary)
                self._save_cache()
                return summary
        except Exception as exc:  # noqa: BLE001
            err_str = str(exc)
            if "daily quota" in err_str.lower() or "tokens per day" in err_str.lower():
                self._vision_quota_exhausted = True
            logger.warning("Vision inspection failed for %s: %s", ad_id, exc)
            return MediaVisualSummary(
                ad_id=ad_id,
                status="failed",
                media_types=media_types,
                visual_description=None,
                error=str(exc),
            )

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if self._cache_path is None or not self._cache_path.is_file():
            return {}
        try:
            data = json.loads(self._cache_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to load creative cache %s: %s", self._cache_path, exc)
            return {}

    def _save_cache(self) -> None:
        if self._cache_path is None:
            return
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache_path.write_text(
            json.dumps(self._cache, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def _split_sentences(text: Optional[str]) -> tuple[str, ...]:
    if not text:
        return ()
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    return tuple(parts)


def _extract_incentives(text: Optional[str]) -> tuple[str, ...]:
    if not text:
        return ()
    patterns = (
        r"\bfree\s+[a-z0-9\s-]{2,30}",
        r"\b\d+%\s*off\b",
        r"\$\d+(?:\.\d+)?\s*off\b",
        r"\bfirst[- ]order\s+[a-z0-9\s-]{2,25}",
        r"\bno\s+delivery\s+fee\b",
    )
    found: list[str] = []
    for pat in patterns:
        for m in re.findall(pat, text, flags=re.IGNORECASE):
            cleaned = " ".join(m.split())
            if cleaned not in found:
                found.append(cleaned)
    return tuple(found)


def _build_vision_prompt(
    ad_id: str,
    ad_copy: Optional[str],
    media_assets: tuple[MediaAsset, ...],
    segment_insights: list[VideoSegmentInsight],
) -> str:
    asset_desc = ", ".join(f"{a.media_type}({Path(a.relative_path).name})" for a in media_assets)
    seg_note = ""
    if segment_insights:
        seg_labels = ", ".join(s.timestamp_label for s in segment_insights[:5])
        seg_note = f" Video segments tracked: {seg_labels}."
    return (
        f"Describe strictly what is visibly shown in this ad creative ({ad_id}: {asset_desc}). "
        f"Note key subjects, product shots, on-screen text/UI elements, cup/item counts, "
        f"and scene transitions in order.{seg_note} "
        f"Ad copy for reference only: {ad_copy or 'None'}. "
        f"Do not invent unseen details; be concise (3-5 bullet points)."
    )


def _prepare_images_for_vision(
    media_assets: tuple[MediaAsset, ...],
    segment_insights: list[VideoSegmentInsight],
    tmp_dir: Path,
) -> list[Path]:
    """Collect downscaled image assets or extract keyframes from video assets via ffmpeg."""
    images: list[Path] = []
    for asset in media_assets:
        if not asset.exists:
            continue
        if asset.media_type == "image":
            images.append(_downscale_image(asset.absolute_path, tmp_dir))
        elif asset.media_type == "video":
            images.extend(_extract_video_keyframes(asset.absolute_path, segment_insights, tmp_dir))
        if len(images) >= 4:
            break
    return images[:4]


def _downscale_image(image_path: Path, tmp_dir: Path) -> Path:
    """Resize large images to max 512px width via ffmpeg to keep vision token usage low."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return image_path
    out_img = tmp_dir / f"{image_path.stem}_512.jpg"
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(image_path),
            "-vf",
            "scale='min(512,iw)':-2",
            "-q:v",
            "4",
            str(out_img),
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode == 0 and out_img.is_file() and out_img.stat().st_size > 0:
        return out_img
    return image_path


def _extract_video_keyframes(
    video_path: Path,
    segment_insights: list[VideoSegmentInsight],
    tmp_dir: Path,
) -> list[Path]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return []

    # Align up to 3 keyframes to segment midpoints when available, else sample 0.5s, 3.5s, 7.0s
    timestamps_sec: list[float] = []
    if segment_insights:
        for seg in segment_insights[:3]:
            mid = (seg.segment_start_ms + seg.segment_end_ms) / 2000.0
            timestamps_sec.append(round(mid, 2))
    else:
        timestamps_sec = [0.5, 3.5, 7.0]

    extracted: list[Path] = []
    for idx, ts in enumerate(timestamps_sec):
        out_img = tmp_dir / f"{video_path.stem}_frame_{idx}.jpg"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-ss",
            str(ts),
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            "scale=512:-2",
            "-q:v",
            "4",
            str(out_img),
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode == 0 and out_img.is_file() and out_img.stat().st_size > 0:
            extracted.append(out_img)
    return extracted
