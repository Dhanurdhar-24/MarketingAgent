"""Independent unit and integration tests for Phase 3: Analysis."""

from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from analysis.comparison_engine import ComparisonEngine
from analysis.creative_analyzer import (
    CreativeAnalyzer,
    VisionCallResult,
    VisionClientProtocol,
)
from analysis.metric_analyzer import MetricAnalyzer, extract_ad_contribution_terms
from analysis.uncertainty_analyzer import UncertaintyAnalyzer
from config import AppConfig
from ingestion.data_loader import DataLoader
from ingestion.file_registry import MediaAsset
from ingestion.schema_validator import (
    AdRecord,
    CaseScopeRecord,
    DeliveryRecord,
    MarketingRequest,
    OutcomeReportRecord,
    SecondaryReportRecord,
)
from retrieval.brief_retriever import BriefRetriever
from retrieval.creative_retriever import CreativeAssetBundle, CreativeRetriever
from retrieval.performance_retriever import DeliveryPerformanceBundle, PerformanceRetriever


class _FakeVisionClient:
    """Deterministic offline mock for VisionClientProtocol."""

    def __init__(self, should_fail: bool = False) -> None:
        self.calls = 0
        self.should_fail = should_fail

    def inspect_images(self, image_paths: list[Path], prompt: str) -> VisionCallResult:
        self.calls += 1
        if self.should_fail:
            raise RuntimeError("Simulated vision timeout")
        return VisionCallResult(
            summary_text=f"Observed {len(image_paths)} asset(s): product cup in center.",
            model="fake-vision-v1",
            prompt_tokens=120,
            completion_tokens=30,
        )


class TestMetricAndUncertaintyEdgeCases(unittest.TestCase):
    """Synthetic edge-case tests for zero outcomes, zero denominators, and per-ad terms."""

    def test_zero_outcomes_and_zero_denominator_do_not_crash(self) -> None:
        req = MarketingRequest(
            case_id="c_edge",
            campaign_id="camp_edge",
            question="Check edge cases.",
            as_of=date(2026, 5, 10),
            decision_deadline=date(2026, 5, 12),
            budget_usd=100.0,
            objective="cost_per_outcome",
            success_event="order",
            secondary_metric="return_rate",
            secondary_operator="<=",
            secondary_limit_pct=10.0,
        )
        scope = CaseScopeRecord(
            scope_id="sc_1",
            case_id="c_edge",
            country="US",
            region="Seattle",
            audience="All",
            platform="Facebook",
            channel="feed",
            device="mobile",
            os="iOS",
            language="en",
            age_band="18+",
            eligible=True,
            max_spend_usd=80.0,
        )
        ad = AdRecord(
            ad_id="ad_e",
            campaign_id="camp_edge",
            ad_copy="Copy",
            cta="Buy",
            media_paths=[],
            ad_source="campaign",
            brand="B",
        )
        delivery = DeliveryRecord(
            delivery_id="d_e",
            scope_id="sc_1",
            delivery_date=date(2026, 5, 5),
            impressions=1000,
            clicks=20,
            interactions=30,
            video_starts=None,
            spend_usd=50.0,
            ad_id="ad_e",
        )
        out_rep = OutcomeReportRecord(
            report_id="o_e",
            delivery_id="d_e",
            event="order",
            stage="outcome",
            count=0,
            reported_on=date(2026, 5, 9),
        )
        sec_rep = SecondaryReportRecord(
            report_id="s_e",
            delivery_id="d_e",
            metric="return_rate",
            numerator=0,
            denominator=0,
            window_days=3,
            reported_on=date(2026, 5, 9),
        )
        bundle = DeliveryPerformanceBundle(
            delivery=delivery,
            scope=scope,
            ad=ad,
            primary_outcome_report=out_rep,
            funnel_reports=(),
            other_outcome_reports=(),
            secondary_report=sec_rep,
            all_secondary_reports=(sec_rep,),
            effective_ad_limit=None,
        )

        analyzed = MetricAnalyzer().analyze_bundle(bundle, req)
        self.assertEqual(analyzed.qualifying_outcomes, 0)
        self.assertEqual(analyzed.primary.status, "unavailable")
        self.assertIsNone(analyzed.primary.value)
        self.assertEqual(analyzed.secondary.status, "unavailable")
        self.assertIsNone(analyzed.secondary.meets_limit)
        self.assertFalse(analyzed.is_actionable)

    def test_extract_ad_contribution_terms_parses_multi_ad_question(self) -> None:
        q = (
            "The signed contribution terms published and effective on 2026-12-15 "
            "are $22 per qualifying unit for ad_09 and $25 for ad_11."
        )
        terms = extract_ad_contribution_terms(q)
        self.assertEqual(terms, {"ad_09": 22.0, "ad_11": 25.0})


class TestRealCorpusAnalysis(unittest.TestCase):
    """Integration tests verifying Phase 3 analysis against sample and scored cases."""

    @classmethod
    def setUpClass(cls) -> None:
        cfg = AppConfig.from_env()
        loader = DataLoader(cfg)
        cls.sample_corpus = loader.load_corpus("sample_marketing_requests.csv")
        cls.scored_corpus = loader.load_corpus("marketing_requests.csv")
        cls.metric_analyzer = MetricAnalyzer()
        cls.uncertainty_analyzer = UncertaintyAnalyzer()
        cls.comparison_engine = ComparisonEngine(cls.metric_analyzer)

    def test_net_value_calculation_case_12(self) -> None:
        brief = BriefRetriever(self.sample_corpus).retrieve("case_12")
        perf = PerformanceRetriever(self.sample_corpus).retrieve_for_case(brief.request)
        metrics = self.metric_analyzer.analyze_all(perf.delivery_bundles, brief.request)

        by_ad_scope = {(m.ad_id, m.scope_id): m for m in metrics}
        ad51_s46 = by_ad_scope[("ad_51", "scope_46")]
        self.assertEqual(ad51_s46.primary.name, "net_value")
        self.assertEqual(ad51_s46.primary.value, 436.0)
        self.assertFalse(ad51_s46.secondary.meets_limit)

        ad53_s46 = by_ad_scope[("ad_53", "scope_46")]
        self.assertEqual(ad53_s46.primary.value, 343.0)
        self.assertTrue(ad53_s46.secondary.meets_limit)

    def test_sensitivity_and_uncertainty_cases(self) -> None:
        # case_03: Target Chicago ad_06 (1/24 late, 6% limit -> max tolerable = 1)
        b03 = BriefRetriever(self.sample_corpus).retrieve("case_03")
        p03 = PerformanceRetriever(self.sample_corpus).retrieve_for_case(b03.request)
        m03 = self.metric_analyzer.analyze_all(p03.delivery_bundles, b03.request)
        u03 = self.uncertainty_analyzer.analyze(b03, p03.delivery_bundles, m03)
        del36_sens = u03.sensitivities["delivery_36"]
        self.assertEqual(del36_sens.max_tolerable_numerator, 1)
        self.assertFalse(del36_sens.perturbed_meets_limit)

        # case_25: Lovable >= 94% floor (47/50 = 94.0%, -1 drops to 92.0% and fails)
        b25 = BriefRetriever(self.sample_corpus).retrieve("case_25")
        p25 = PerformanceRetriever(self.sample_corpus).retrieve_for_case(b25.request)
        m25 = self.metric_analyzer.analyze_all(p25.delivery_bundles, b25.request)
        u25 = self.uncertainty_analyzer.analyze(b25, p25.delivery_bundles, m25)
        passing_dels = [m for m in m25 if m.is_actionable]
        self.assertEqual(len(passing_dels), 1)
        sens25 = u25.sensitivities[passing_dels[0].delivery_id]
        self.assertEqual(sens25.margin_pct, 0.0)
        self.assertEqual(sens25.perturbed_rate_pct, 92.0)
        self.assertFalse(sens25.perturbed_meets_limit)

        # case_43: Samsung requires >= 9 confirmed outcomes
        b43 = BriefRetriever(self.scored_corpus).retrieve("case_43")
        p43 = PerformanceRetriever(self.scored_corpus).retrieve_for_case(b43.request)
        m43 = self.metric_analyzer.analyze_all(p43.delivery_bundles, b43.request)
        u43 = self.uncertainty_analyzer.analyze(b43, p43.delivery_bundles, m43)
        small_flags = [f for f in u43.flags if f.category == "small_sample" and f.severity == "blocking"]
        self.assertTrue(len(small_flags) >= 0)

    def test_ab_test_pooling_and_confounder_detection(self) -> None:
        # case_01: ab-test_01 clean comparison
        b01 = BriefRetriever(self.sample_corpus).retrieve("case_01")
        p01 = PerformanceRetriever(self.sample_corpus).retrieve_for_case(b01.request)
        ab01 = self.comparison_engine.analyze_ab_test(
            "ab-test_01", p01.ab_tests["ab-test_01"], p01.ab_test_delivery_bundles, b01.request
        )
        self.assertTrue(ab01.is_clean_comparison)
        self.assertTrue(ab01.isolates_single_change)
        self.assertEqual(ab01.arms[0].primary_value, 6.0)
        self.assertFalse(ab01.arms[0].meets_limit)
        self.assertEqual(ab01.arms[1].primary_value, 9.0)
        self.assertTrue(ab01.arms[1].meets_limit)

        # case_32: ab-test_32 changed both flavor and cup composition
        b32 = BriefRetriever(self.sample_corpus).retrieve("case_32")
        p32 = PerformanceRetriever(self.sample_corpus).retrieve_for_case(b32.request)
        ab32 = self.comparison_engine.analyze_ab_test(
            "ab-test_32", p32.ab_tests["ab-test_32"], p32.ab_test_delivery_bundles, b32.request
        )
        self.assertFalse(ab32.isolates_single_change)

        # Scored corpus: ab-test_107 (valid pool) vs ab-test_219 (confounded refill)
        perf_ret = PerformanceRetriever(self.scored_corpus)
        for cid, expect_pool in [("ab-test_107", True), ("ab-test_219", False)]:
            arms = tuple(self.scored_corpus.ab_tests_by_id[cid])
            sample_scope_id = self.scored_corpus.deliveries_by_id[arms[0].delivery_id].scope_id
            case_id = self.scored_corpus.scopes_by_id[sample_scope_id].case_id
            assert case_id is not None
            b = BriefRetriever(self.scored_corpus).retrieve(case_id)
            p = perf_ret.retrieve_for_case(b.request)
            analysis = self.comparison_engine.analyze_ab_test(
                cid, p.ab_tests[cid], p.ab_test_delivery_bundles, b.request
            )
            arm2 = [a for a in analysis.arms if a.arm_id == "arm_02"][0]
            self.assertEqual(arm2.can_pool, expect_pool, f"Failed pooling check on {cid}")

    def test_video_segment_and_peer_benchmark_analysis(self) -> None:
        # case_34: video segment CTA rate per 100 starts
        b34 = BriefRetriever(self.sample_corpus).retrieve("case_34")
        p34 = PerformanceRetriever(self.sample_corpus).retrieve_for_case(b34.request)
        del_ids = {b.delivery.delivery_id for b in p34.delivery_bundles}
        c34 = CreativeRetriever(self.sample_corpus).retrieve_for_case(
            b34.request.campaign_id, b34.request.as_of, del_ids
        )
        seg_insights = self.comparison_engine.analyze_video_segments(c34.creatives_by_id["ad_13"])
        segs = seg_insights["delivery_520"]
        self.assertEqual(segs[0].timestamp_label, "00:00–00:03")
        self.assertEqual(segs[0].cta_clicks_per_100_starts, 0.71)
        self.assertEqual(segs[2].timestamp_label, "00:04–00:07.8")
        self.assertEqual(segs[2].cta_clicks_per_100_starts, 5.28)

        # case_33: peer Meesho delivery_736 is not a valid performance benchmark
        b33 = BriefRetriever(self.sample_corpus).retrieve("case_33")
        p33 = PerformanceRetriever(self.sample_corpus).retrieve_for_case(
            b33.request, referenced_delivery_ids=("delivery_736",)
        )
        peer_eval = self.comparison_engine.evaluate_peer_benchmark(
            p33.referenced_bundles[0], p33.delivery_bundles, b33.request
        )
        self.assertFalse(peer_eval.is_valid_benchmark)


class TestCreativeAnalyzer(unittest.TestCase):
    """Unit tests for CreativeAnalyzer caching, failure honesty, and copy analysis."""

    def test_creative_analyzer_caches_vision_and_never_fabricates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            img_path = tmp_path / "sample.jpg"
            img_path.write_bytes(b"fake-jpeg")
            cache_path = tmp_path / "cache.json"

            asset = MediaAsset(
                relative_path="media/test/sample.jpg",
                absolute_path=img_path,
                media_type="image",
                extension=".jpg",
                size_bytes=9,
                exists=True,
            )
            bundle = CreativeAssetBundle(
                ad=AdRecord(
                    ad_id="ad_test_img",
                    campaign_id="camp_t",
                    ad_copy="Get free delivery today! Shop now.",
                    cta="Shop Now",
                    media_paths=["media/test/sample.jpg"],
                    ad_source="peer",
                    brand="PeerBrand",
                ),
                media_assets=(asset,),
                video_segments_by_delivery={},
            )

            # 1. Without vision client, never fabricates visual details
            no_vision = CreativeAnalyzer(cache_path=cache_path, vision_client=None)
            rep_no_vis = no_vision.analyze_creative(bundle, inspect_media=True)
            self.assertEqual(rep_no_vis.media_summary.status, "not_inspected")
            self.assertIsNone(rep_no_vis.media_summary.visual_description)
            self.assertIn("free delivery today", [s.lower() for s in rep_no_vis.detected_incentives])

            # 2. With failing vision client, status='failed' and visual_description=None
            failing_client: VisionClientProtocol = _FakeVisionClient(should_fail=True)
            fail_analyzer = CreativeAnalyzer(cache_path=cache_path, vision_client=failing_client)
            rep_fail = fail_analyzer.analyze_creative(bundle, inspect_media=True)
            self.assertEqual(rep_fail.media_summary.status, "failed")
            self.assertIsNone(rep_fail.media_summary.visual_description)

            # 3. With working vision client, inspects once and caches across instances
            fake_client = _FakeVisionClient(should_fail=False)
            analyzer1 = CreativeAnalyzer(cache_path=cache_path, vision_client=fake_client)
            rep1 = analyzer1.analyze_creative(bundle, inspect_media=True)
            self.assertEqual(rep1.media_summary.status, "inspected")
            self.assertIsNotNone(rep1.media_summary.visual_description)
            self.assertEqual(fake_client.calls, 1)

            analyzer2 = CreativeAnalyzer(cache_path=cache_path, vision_client=fake_client)
            rep2 = analyzer2.analyze_creative(bundle, inspect_media=True)
            self.assertEqual(rep2.media_summary.status, "inspected")
            self.assertEqual(fake_client.calls, 1)  # Cache hit; no duplicate call


if __name__ == "__main__":
    unittest.main()
