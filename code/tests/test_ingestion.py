"""Independent unit and integration tests for Phase 1: Data Ingestion."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

# Ensure code/ is importable regardless of test runner working directory
CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import AppConfig
from ingestion.data_loader import DataLoader, DataLoadError
from ingestion.file_registry import FileRegistry
from ingestion.schema_validator import (
    AdRecord,
    MarketingRequest,
    SchemaValidationError,
    VideoSegmentMetricRecord,
    validate_records,
)
from utils.helpers import split_media_paths, to_compact_json


class TestHelpersAndValidators(unittest.TestCase):
    """Unit tests for normalization helpers and Pydantic schema validation."""

    def test_split_media_paths_handles_null_single_and_carousel(self) -> None:
        self.assertEqual(split_media_paths(None), [])
        self.assertEqual(split_media_paths("   "), [])
        self.assertEqual(split_media_paths("media/apple/a.jpg"), ["media/apple/a.jpg"])
        carousel = "media/chagee/1.jpg\nmedia/chagee/2.jpg\r\nmedia/chagee/3.jpg"
        self.assertEqual(
            split_media_paths(carousel),
            ["media/chagee/1.jpg", "media/chagee/2.jpg", "media/chagee/3.jpg"],
        )

    def test_to_compact_json_matches_submission_rules(self) -> None:
        payload = [{"ad_variant_id": "ad_12", "value": None, "zero": 0}]
        self.assertEqual(
            to_compact_json(payload),
            '[{"ad_variant_id":"ad_12","value":null,"zero":0}]',
        )

    def test_marketing_request_rejects_invalid_dates_and_objectives(self) -> None:
        base = {
            "case_id": "case_999",
            "campaign_id": "campaign_01",
            "question": "Test question?",
            "as_of": "2026-05-10",
            "decision_deadline": "2026-05-09",  # Before as_of
            "budget_usd": "100",
            "objective": "cost_per_outcome",
            "success_event": "order",
            "outcome_value_usd": "",
            "incentive_cost_usd": "",
            "secondary_metric": "return_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": "10",
        }
        with self.assertRaises(SchemaValidationError):
            validate_records(MarketingRequest, [base], "test.csv")

        bad_obj = {**base, "decision_deadline": "2026-05-12", "objective": "clicks"}
        with self.assertRaises(SchemaValidationError):
            validate_records(MarketingRequest, [bad_obj], "test.csv")

    def test_video_segment_rejects_non_positive_duration(self) -> None:
        bad_seg = {
            "segment_report_id": "vs_1",
            "delivery_id": "d_1",
            "segment_start_ms": 3000,
            "segment_end_ms": 3000,
            "playbacks_at_start": 100,
            "playbacks_at_end": 80,
            "cta_clicks": 5,
            "reported_on": "2026-05-01",
        }
        with self.assertRaises(SchemaValidationError):
            validate_records(VideoSegmentMetricRecord, [bad_seg], "video_segment_metrics")


class TestFileRegistry(unittest.TestCase):
    """Unit tests for media path resolution and path-traversal protection."""

    def test_file_registry_blocks_traversal_and_resolves_media(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            dataset_dir = tmp_path / "dataset"
            (dataset_dir / "media" / "brand").mkdir(parents=True)
            img_path = dataset_dir / "media" / "brand" / "hero.jpg"
            img_path.write_bytes(b"fake-jpg-bytes")
            vid_path = dataset_dir / "media" / "brand" / "clip.mp4"
            vid_path.write_bytes(b"fake-mp4-bytes")

            registry = FileRegistry(dataset_dir)

            with self.assertRaisesRegex(ValueError, "inside dataset/media|escapes dataset/media"):
                registry.resolve_media_path("../outside.txt")
            with self.assertRaisesRegex(ValueError, "inside dataset/media"):
                registry.resolve_media_path("campaign_briefs/secret.md")

            ads = [
                AdRecord(
                    ad_id="ad_1",
                    campaign_id="c_1",
                    ad_copy="Copy",
                    cta="Shop",
                    media_paths=["media/brand/hero.jpg", "media/brand/clip.mp4"],
                    ad_source="campaign",
                    brand="Brand",
                )
            ]
            resolved = registry.register_ads_media(ads, strict=True)
            self.assertEqual(len(resolved["ad_1"]), 2)
            self.assertEqual(resolved["ad_1"][0].media_type, "image")
            self.assertEqual(resolved["ad_1"][1].media_type, "video")
            self.assertEqual(resolved["ad_1"][0].size_bytes, len(b"fake-jpg-bytes"))

            missing_ad = [
                AdRecord(
                    ad_id="ad_2",
                    campaign_id="c_1",
                    ad_copy="Copy",
                    cta="Shop",
                    media_paths=["media/brand/missing.jpg"],
                    ad_source="campaign",
                    brand="Brand",
                )
            ]
            with self.assertRaisesRegex(FileNotFoundError, "Missing 1 referenced media"):
                registry.register_ads_media(missing_ad, strict=True)


class TestDataLoader(unittest.TestCase):
    """Unit and real-corpus integration tests for DataLoader."""

    def test_data_loader_detects_missing_csv_columns_and_sqlite_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            dataset_dir = tmp_path / "dataset"
            (dataset_dir / "campaign_briefs").mkdir(parents=True)
            (dataset_dir / "media").mkdir(parents=True)
            bad_csv = dataset_dir / "marketing_requests.csv"
            bad_csv.write_text("case_id,campaign_id\ncase_1,c_1\n", encoding="utf-8")

            db_path = dataset_dir / "ads.sqlite"
            conn = sqlite3.connect(str(db_path))
            conn.execute("CREATE TABLE wrong_name (id TEXT)")
            conn.close()

            cfg = AppConfig(repo_root=tmp_path)
            loader = DataLoader(cfg)

            with self.assertRaisesRegex(DataLoadError, "missing columns"):
                loader.load_requests("marketing_requests.csv")

            with self.assertRaisesRegex(DataLoadError, "single file inside dataset"):
                loader.load_requests("../outside.csv")

            with self.assertRaisesRegex(DataLoadError, "not found in ads.sqlite"):
                loader.load_sqlite_table("ads.sqlite", "ads", AdRecord)

    def test_data_loader_brief_parser_rejects_incomplete_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            brief_path = Path(tmp_dir) / "broken.md"
            brief_path.write_text("# Broken\n\nNo campaign metadata here.\n", encoding="utf-8")
            with self.assertRaisesRegex(SchemaValidationError, "missing required Markdown sections"):
                DataLoader.parse_campaign_brief(brief_path)

    def test_config_masks_api_key_in_repr(self) -> None:
        cfg = AppConfig(groq_api_key="test_key_value_never_secret")
        self.assertNotIn("test_key_value_never_secret", repr(cfg))

    def test_load_full_scored_corpus(self) -> None:
        cfg = AppConfig.from_env()
        loader = DataLoader(cfg)
        corpus = loader.load_corpus(
            requests_filename="marketing_requests.csv",
            strict_media=True,
            strict_integrity=True,
        )

        self.assertEqual(len(corpus.requests), 500)
        self.assertEqual(len(corpus.briefs), 30)
        self.assertEqual(len(corpus.scopes), 1239)
        self.assertEqual(len(corpus.ads), 221)
        self.assertEqual(len(corpus.ad_limits), 792)
        self.assertEqual(len(corpus.deliveries), 2155)
        self.assertEqual(len(corpus.outcome_reports), 4571)
        self.assertEqual(len(corpus.secondary_reports), 2193)
        self.assertEqual(len(corpus.ab_test_arms), 210)
        self.assertEqual(len(corpus.video_segments), 594)

        carousel_ads = [a for a in corpus.ads if len(a.media_paths) > 1]
        self.assertEqual(len(carousel_ads), 6)
        peer_scopes = [s for s in corpus.scopes if s.case_id is None]
        self.assertEqual(len(peer_scopes), 45)

    def test_load_sample_requests_corpus(self) -> None:
        cfg = AppConfig.from_env()
        loader = DataLoader(cfg)
        sample_requests = loader.load_requests("sample_marketing_requests.csv")
        self.assertEqual(len(sample_requests), 37)


if __name__ == "__main__":
    unittest.main()
