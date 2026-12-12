"""Independent unit and integration tests for Phase 2: Retrieval."""

from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import AppConfig
from ingestion.data_loader import DataLoader, DatasetCorpus
from ingestion.file_registry import FileRegistry
from ingestion.schema_validator import (
    AdLimitRecord,
    AdRecord,
    CampaignBrief,
    CaseScopeRecord,
    DeliveryRecord,
    MarketingRequest,
    OutcomeReportRecord,
    SecondaryReportRecord,
)
from retrieval.brief_retriever import BriefRetriever, RetrievalError
from retrieval.creative_retriever import CreativeRetriever
from retrieval.performance_retriever import DeliveryQueryFilter, PerformanceRetriever


def _build_synthetic_corpus(tmp_dir: Path) -> DatasetCorpus:
    """Create a minimal synthetic corpus to test cutoff and snapshot versioning."""
    registry = FileRegistry(tmp_dir)
    req = MarketingRequest(
        case_id="case_syn",
        campaign_id="camp_syn",
        question="Compare delivery_900 benchmark and require at least 9 confirmed outcomes.",
        as_of=date(2026, 6, 5),
        decision_deadline=date(2026, 6, 7),
        budget_usd=100.0,
        objective="cost_per_outcome",
        success_event="fulfilled_order",
        secondary_metric="uninstall_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )
    brief = CampaignBrief(
        campaign_id="camp_syn",
        title="Synthetic Brief",
        overview="Test campaign overview.",
        primary_metric="Cost per order",
        qualifying_outcome="One fulfilled order.",
        total_budget_text="USD 200.",
        total_budget_usd=200.0,
        testing_allowance_text="Up to USD 100.",
        testing_allowance_usd=100.0,
        decision_deadline_note="Within 48 hours.",
        source_filename="syn.md",
    )
    scope = CaseScopeRecord(
        scope_id="scope_syn",
        case_id="case_syn",
        country="US",
        region="Seattle",
        audience="Adults",
        platform="Facebook",
        channel="facebook_feed",
        device="mobile",
        os="iOS",
        language="en-US",
        age_band="25-44",
        eligible=True,
        max_spend_usd=80.0,
    )
    ad = AdRecord(
        ad_id="ad_syn",
        campaign_id="camp_syn",
        ad_copy="Buy now",
        cta="Install",
        media_paths=[],
        ad_source="campaign",
        brand="Brand",
    )
    limits = [
        AdLimitRecord(
            limit_id="lim_1",
            scope_id="scope_syn",
            ad_id="ad_syn",
            max_spend_usd=90.0,
            remaining_capacity=None,
            effective_on=date(2026, 6, 1),
            reported_on=date(2026, 6, 1),
            reason="Provisional limit",
        ),
        AdLimitRecord(
            limit_id="lim_2",
            scope_id="scope_syn",
            ad_id="ad_syn",
            max_spend_usd=50.0,
            remaining_capacity=10,
            effective_on=date(2026, 6, 4),
            reported_on=date(2026, 6, 4),
            reason="Signed limit before cutoff",
        ),
        AdLimitRecord(
            limit_id="lim_3",
            scope_id="scope_syn",
            ad_id="ad_syn",
            max_spend_usd=10.0,
            remaining_capacity=2,
            effective_on=date(2026, 6, 6),  # Future relative to as_of
            reported_on=date(2026, 6, 6),
            reason="Post-cutoff limit",
        ),
    ]
    deliveries = [
        DeliveryRecord(
            delivery_id="del_before",
            scope_id="scope_syn",
            delivery_date=date(2026, 6, 1),
            impressions=1000,
            clicks=50,
            interactions=60,
            video_starts=None,
            spend_usd=40.0,
            ad_id="ad_syn",
        ),
        DeliveryRecord(
            delivery_id="del_after",
            scope_id="scope_syn",
            delivery_date=date(2026, 6, 6),  # Future delivery
            impressions=500,
            clicks=20,
            interactions=25,
            video_starts=None,
            spend_usd=20.0,
            ad_id="ad_syn",
        ),
    ]
    outcomes = [
        OutcomeReportRecord(
            report_id="out_1",
            delivery_id="del_before",
            event="clicks_proxy",
            stage="funnel",
            count=50,
            reported_on=date(2026, 6, 2),
        ),
        OutcomeReportRecord(
            report_id="out_2",
            delivery_id="del_before",
            event="fulfilled_order",
            stage="outcome",
            count=8,
            reported_on=date(2026, 6, 3),
        ),
        OutcomeReportRecord(
            report_id="out_3",
            delivery_id="del_before",
            event="fulfilled_order",
            stage="outcome",
            count=10,
            reported_on=date(2026, 6, 8),  # Future revision
        ),
    ]
    secondaries = [
        SecondaryReportRecord(
            report_id="sec_1",
            delivery_id="del_before",
            metric="uninstall_rate",
            numerator=None,
            denominator=20,
            window_days=7,
            reported_on=date(2026, 6, 5),
            settles_on=date(2026, 6, 8),
        ),
        SecondaryReportRecord(
            report_id="sec_2",
            delivery_id="del_before",
            metric="uninstall_rate",
            numerator=1,
            denominator=20,
            window_days=7,
            reported_on=date(2026, 6, 8),  # Future settlement
            settles_on=None,
        ),
    ]
    return DatasetCorpus(
        requests=[req],
        briefs=[brief],
        scopes=[scope],
        ads=[ad],
        ad_limits=limits,
        deliveries=deliveries,
        outcome_reports=outcomes,
        secondary_reports=secondaries,
        ab_test_arms=[],
        video_segments=[],
        ad_media={"ad_syn": []},
        file_registry=registry,
    )


class TestSyntheticRetrievalCutoff(unittest.TestCase):
    """Unit tests verifying strict as_of cutoff and latest-snapshot resolution."""

    def test_cutoff_excludes_future_deliveries_reports_and_limits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            corpus = _build_synthetic_corpus(Path(tmp_dir))
            perf = PerformanceRetriever(corpus)
            req = corpus.requests[0]

            retrieved = perf.retrieve_for_case(req)
            self.assertEqual(len(retrieved.delivery_bundles), 1)
            bundle = retrieved.delivery_bundles[0]
            self.assertEqual(bundle.delivery.delivery_id, "del_before")
            self.assertIsNotNone(bundle.primary_outcome_report)
            self.assertEqual(bundle.primary_outcome_report.report_id, "out_2")
            self.assertEqual(bundle.primary_outcome_report.count, 8)
            self.assertIsNotNone(bundle.secondary_report)
            self.assertEqual(bundle.secondary_report.report_id, "sec_1")
            self.assertIsNone(bundle.secondary_report.numerator)
            self.assertIsNotNone(bundle.effective_ad_limit)
            self.assertEqual(bundle.effective_ad_limit.limit_id, "lim_2")
            self.assertEqual(bundle.effective_ad_limit.max_spend_usd, 50.0)

            # Moving cutoff forward picks up future delivery, settled reports, and lim_3
            later_req = req.model_copy(
                update={"as_of": date(2026, 6, 10), "decision_deadline": date(2026, 6, 12)}
            )
            later = perf.retrieve_for_case(later_req)
            self.assertEqual(len(later.delivery_bundles), 2)
            later_bundle = [b for b in later.delivery_bundles if b.delivery.delivery_id == "del_before"][0]
            self.assertEqual(later_bundle.primary_outcome_report.count, 10)
            self.assertEqual(later_bundle.secondary_report.numerator, 1)
            self.assertEqual(later_bundle.effective_ad_limit.limit_id, "lim_3")


class TestRealCorpusRetrieval(unittest.TestCase):
    """Integration tests against real sample and scored requests."""

    @classmethod
    def setUpClass(cls) -> None:
        cfg = AppConfig.from_env()
        loader = DataLoader(cfg)
        cls.scored_corpus = loader.load_corpus("marketing_requests.csv")
        cls.sample_corpus = loader.load_corpus("sample_marketing_requests.csv")

    def test_brief_retriever_extracts_constraints_and_validates_errors(self) -> None:
        brief_ret = BriefRetriever(self.scored_corpus)
        with self.assertRaises(ValueError):
            brief_ret.retrieve("  ")
        with self.assertRaises(RetrievalError):
            brief_ret.retrieve("case_does_not_exist")

        ctx_43 = brief_ret.retrieve("case_43")
        self.assertEqual(ctx_43.min_confirmed_outcomes_required, 9)

        ctx_46 = brief_ret.retrieve("case_46")
        self.assertEqual(ctx_46.referenced_delivery_ids, ("delivery_1963",))

        ctx_54 = brief_ret.retrieve("case_54")
        self.assertTrue(ctx_54.requires_whole_block)

    def test_sample_case_01_cutoff_and_ab_test_retrieval(self) -> None:
        brief = BriefRetriever(self.sample_corpus).retrieve("case_01")
        perf = PerformanceRetriever(self.sample_corpus).retrieve_for_case(
            brief.request, brief.referenced_delivery_ids
        )
        self.assertIn("ab-test_01", perf.ab_tests)
        self.assertEqual(len(perf.ab_tests["ab-test_01"]), 2)

        # Seattle ad_12 (delivery_04) must have pending secondary_report_04 at as_of=2026-06-05
        del04 = [b for b in perf.delivery_bundles if b.delivery.delivery_id == "delivery_04"][0]
        self.assertIsNotNone(del04.secondary_report)
        self.assertEqual(del04.secondary_report.report_id, "secondary-report_04")
        self.assertIsNone(del04.secondary_report.numerator)

        # Boston ad_12 (delivery_02) must have ad-limit_01 ($55)
        del02 = [b for b in perf.delivery_bundles if b.delivery.delivery_id == "delivery_02"][0]
        self.assertIsNotNone(del02.effective_ad_limit)
        self.assertEqual(del02.effective_ad_limit.limit_id, "ad-limit_01")
        self.assertEqual(del02.effective_ad_limit.max_spend_usd, 55.0)

    def test_scored_case_50_ad_limit_versioning_and_case_46_peer_ref(self) -> None:
        perf_ret = PerformanceRetriever(self.scored_corpus)

        # case_50: ad_01 on scope_287 has provisional ad-limit_09 ($91) and signed ad-limit_10 ($47)
        lim = perf_ret.get_effective_ad_limit("scope_287", "ad_01", date(2026, 1, 27))
        self.assertIsNotNone(lim)
        self.assertEqual(lim.limit_id, "ad-limit_10")
        self.assertEqual(lim.max_spend_usd, 47.0)

        # case_46: referenced delivery_1963 is on an ineligible scope (scope_1081) of case_46
        brief_46 = BriefRetriever(self.scored_corpus).retrieve("case_46")
        perf_46 = perf_ret.retrieve_for_case(brief_46.request, brief_46.referenced_delivery_ids)
        del_1963 = [b for b in perf_46.delivery_bundles if b.delivery.delivery_id == "delivery_1963"]
        self.assertEqual(len(del_1963), 1)
        self.assertIs(del_1963[0].scope.eligible, False)

        # case_33 (sample): Meesho peer delivery_736 is external and retrieved into referenced_bundles
        sample_perf_ret = PerformanceRetriever(self.sample_corpus)
        brief_33 = BriefRetriever(self.sample_corpus).retrieve("case_33")
        perf_33 = sample_perf_ret.retrieve_for_case(
            brief_33.request,
            referenced_delivery_ids=("delivery_736",),
        )
        self.assertEqual(len(perf_33.referenced_bundles), 1)
        self.assertEqual(perf_33.referenced_bundles[0].delivery.delivery_id, "delivery_736")
        self.assertEqual(perf_33.referenced_bundles[0].ad.ad_source, "peer")

    def test_query_deliveries_filters_work_reusably(self) -> None:
        perf_ret = PerformanceRetriever(self.sample_corpus)
        seattle_eligible = perf_ret.query_deliveries(
            DeliveryQueryFilter(
                as_of=date(2026, 6, 5),
                case_id="case_01",
                market_region="Seattle",
                eligible_only=True,
                require_outcome_event="first_fulfilled_attributed_app_order",
            )
        )
        self.assertTrue(len(seattle_eligible) > 0)
        for d in seattle_eligible:
            self.assertEqual(self.sample_corpus.scopes_by_id[d.scope_id].region, "Seattle")

    def test_creative_retriever_loads_media_and_video_segments(self) -> None:
        creative_ret = CreativeRetriever(self.sample_corpus)
        brief_34 = BriefRetriever(self.sample_corpus).retrieve("case_34")
        perf_34 = PerformanceRetriever(self.sample_corpus).retrieve_for_case(brief_34.request)
        del_ids = {b.delivery.delivery_id for b in perf_34.delivery_bundles}

        creatives = creative_ret.retrieve_for_case(
            campaign_id=brief_34.request.campaign_id,
            as_of=brief_34.request.as_of,
            relevant_delivery_ids=del_ids,
        )
        ad_13_bundle = creatives.creatives_by_id["ad_13"]
        self.assertEqual(len(ad_13_bundle.media_assets), 1)
        self.assertEqual(ad_13_bundle.media_assets[0].media_type, "video")
        self.assertIn("delivery_520", ad_13_bundle.video_segments_by_delivery)
        self.assertEqual(len(ad_13_bundle.video_segments_by_delivery["delivery_520"]), 4)

        text_only = creative_ret.filter_creatives(campaign_id="campaign_03", media_type="text_only")
        self.assertIn("ad_12", {a.ad_id for a in text_only})


if __name__ == "__main__":
    unittest.main()
