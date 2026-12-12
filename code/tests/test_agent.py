"""Independent unit and integration tests for Phase 4: Agent & Allocation."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.budget_allocator import BudgetAllocator
from agent.decision_engine import DecisionEngine, LLMCallResult, LLMClientProtocol
from agent.orchestrator import AgentOrchestrator
from agent.recommendation_generator import OUTPUT_CSV_COLUMNS, RecommendationGenerator
from analysis.metric_analyzer import MetricAnalyzer
from analysis.uncertainty_analyzer import UncertaintyAnalyzer
from config import AppConfig
from ingestion.data_loader import DataLoader
from retrieval.brief_retriever import BriefRetriever
from retrieval.performance_retriever import PerformanceRetriever


class _MockLLMClient:
    """Offline mock LLM returning mixed valid and hallucinated IDs to test sanitization."""

    model = "mock-groq-70b"

    def __init__(self, should_fail: bool = False) -> None:
        self.should_fail = should_fail
        self.calls = 0

    def generate_json(self, system_prompt: str, user_prompt: str) -> LLMCallResult:
        self.calls += 1
        if self.should_fail:
            raise RuntimeError("Simulated LLM outage")
        payload = {
            "creative_recommendations": [
                {
                    "ad_variant_id": "ad_13",
                    "element": "video opening",
                    "reference": "00:03–00:04",
                    "proposed_change": "Open with the phone shot.",
                    "source_id": "video-segment_02",
                },
                {
                    "ad_variant_id": "ad_999_invented",
                    "element": "headline",
                    "proposed_change": "Should be stripped by grounding.",
                    "source_id": "fake_source",
                },
            ],
            "comparisons": [
                {
                    "status": "analyzed",
                    "comparison_id": "ab-test_01",
                    "arms": ["arm_01", "arm_02"],
                    "varied": ["video vs text"],
                    "held_fixed": ["copy", "audience"],
                    "finding": "Video $6 failed 10% limit at 12%; text $9 passed at 4%.",
                },
                {
                    "status": "analyzed",
                    "comparison_id": "ab-test_999_fake",
                    "arms": ["a", "b"],
                    "varied": ["x"],
                    "held_fixed": ["y"],
                    "finding": "Should be stripped.",
                },
            ],
            "extra_evidence_refs": [
                {"source_id": "ad_13", "detail": "Seattle video ad copy and asset."},
                {"source_id": "invented_ref_999", "detail": "Must be stripped."},
            ],
            "rationale": "Fund Boston text (ad_12, $55) and Seattle video (ad_13, $110); leave $15 unallocated.",
        }
        return LLMCallResult(
            content=json.dumps(payload),
            model=self.model,
            prompt_tokens=800,
            completion_tokens=200,
        )


class TestAgentComponents(unittest.TestCase):
    """Unit and integration tests for BudgetAllocator, DecisionEngine, and Orchestrator."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = AppConfig.from_env()
        cls.sample_corpus = DataLoader(cls.cfg).load_corpus("sample_marketing_requests.csv")
        cls.scored_corpus = DataLoader(cls.cfg).load_corpus("marketing_requests.csv")
        with (cls.cfg.dataset_dir / "sample_output.csv").open("r", encoding="utf-8") as f:
            cls.sample_expected = {r["case_id"]: r for r in csv.DictReader(f)}

    def test_sample_37_allocations_match_worked_plans(self) -> None:
        """Verify BudgetAllocator reproduces the exact allocations across all 37 sample cases."""
        orchestrator = AgentOrchestrator(
            config=self.cfg,
            corpus=self.sample_corpus,
            decision_engine=DecisionEngine(llm_client=None, use_llm=False),
        )
        mismatches: list[str] = []
        for req in self.sample_corpus.requests:
            res = orchestrator.process_request(req, inspect_media=False)
            row = res.output_row
            exp = self.sample_expected[req.case_id]

            got_alloc = {
                (a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"])
                for a in json.loads(row["allocations_json"])
            }
            exp_alloc = {
                (a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"])
                for a in json.loads(exp["allocations_json"])
            }
            if got_alloc != exp_alloc or float(row["unallocated_budget_usd"]) != float(
                exp["unallocated_budget_usd"]
            ):
                mismatches.append(
                    f"{req.case_id}: got={got_alloc} unalloc={row['unallocated_budget_usd']} "
                    f"vs exp={exp_alloc} unalloc={exp['unallocated_budget_usd']}"
                )

        self.assertEqual(mismatches, [], "Mismatches:\n" + "\n".join(mismatches))

    def test_indivisible_block_and_negative_net_value_reservations(self) -> None:
        allocator = BudgetAllocator()
        ma = MetricAnalyzer()
        ua = UncertaintyAnalyzer()
        br = BriefRetriever(self.scored_corpus)
        pr = PerformanceRetriever(self.scored_corpus)

        # case_54: Samsung indivisible California block (ad_41=$150 vs ad_42=$71)
        b54 = br.retrieve("case_54")
        p54 = pr.retrieve_for_case(b54.request)
        m54 = ma.analyze_all(p54.delivery_bundles, b54.request)
        u54 = ua.analyze(b54, p54.delivery_bundles, m54)
        plan54 = allocator.allocate(b54, p54.delivery_bundles, m54, u54)
        self.assertEqual(plan54.allocation_mode, "indivisible_block")
        self.assertEqual(len(plan54.allocations), 1)
        self.assertEqual(
            round(plan54.allocations[0].allocation_usd + plan54.unallocated_budget_usd, 2),
            160.0,
        )

        # case_59: CHAGEE net_value reservation (budget 135)
        b59 = br.retrieve("case_59")
        p59 = pr.retrieve_for_case(b59.request)
        m59 = ma.analyze_all(p59.delivery_bundles, b59.request)
        u59 = ua.analyze(b59, p59.delivery_bundles, m59)
        plan59 = allocator.allocate(b59, p59.delivery_bundles, m59, u59)
        self.assertIn(plan59.allocation_mode, ("indivisible_block", "indivisible_block_none_viable"))
        total_alloc = sum(a.allocation_usd for a in plan59.allocations)
        self.assertEqual(round(total_alloc + plan59.unallocated_budget_usd, 2), 135.0)

    def test_decision_engine_sanitizes_hallucinations_and_handles_failure(self) -> None:
        mock_llm: LLMClientProtocol = _MockLLMClient(should_fail=False)
        orch = AgentOrchestrator(
            config=self.cfg,
            corpus=self.sample_corpus,
            decision_engine=DecisionEngine(llm_client=mock_llm, use_llm=True),
        )
        res = orch.process_request(self.sample_corpus.requests_by_id["case_01"])
        row = res.output_row

        creative_recs = json.loads(row["creative_recommendations_json"])
        self.assertEqual(len(creative_recs), 1)
        self.assertEqual(creative_recs[0]["ad_variant_id"], "ad_13")

        comps = json.loads(row["comparisons_json"])
        self.assertEqual([c["comparison_id"] for c in comps], ["ab-test_01"])

        refs = json.loads(row["evidence_refs_json"])
        ref_ids = {r["source_id"] for r in refs}
        self.assertIn("ad_13", ref_ids)
        self.assertNotIn("invented_ref_999", ref_ids)

        # Failing LLM falls back cleanly to deterministic synthesis
        fail_orch = AgentOrchestrator(
            config=self.cfg,
            corpus=self.sample_corpus,
            decision_engine=DecisionEngine(llm_client=_MockLLMClient(should_fail=True), use_llm=True),
        )
        fail_res = fail_orch.process_request(self.sample_corpus.requests_by_id["case_01"])
        self.assertFalse(fail_res.trace["llm"]["used_llm"])
        self.assertTrue(len(fail_res.output_row["rationale"]) > 0)

    def test_orchestrator_run_all_writes_valid_lf_csv_and_traces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            out_csv = tmp / "output.csv"
            traces_dir = tmp / "traces"
            orch = AgentOrchestrator(
                config=self.cfg,
                corpus=self.sample_corpus,
                decision_engine=DecisionEngine(llm_client=_MockLLMClient(), use_llm=True),
            )
            rows, stats = orch.run_all(
                output_path=out_csv,
                traces_dir=traces_dir,
                inspect_media=False,
                limit=5,
                requests_filename="sample_marketing_requests.csv",
            )
            self.assertEqual(len(rows), 5)
            self.assertEqual(stats.cases_processed, 5)
            self.assertEqual(stats.text_calls, 5)
            self.assertEqual(stats.total_tokens, 5000)
            self.assertTrue((traces_dir / "case_01.json").is_file())

            raw_bytes = out_csv.read_bytes()
            self.assertNotIn(b"\r\n", raw_bytes)

            with out_csv.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                self.assertEqual(tuple(reader.fieldnames or ()), OUTPUT_CSV_COLUMNS)
                parsed_rows = list(reader)
                self.assertEqual(len(parsed_rows), 5)
                for r in parsed_rows:
                    for col in OUTPUT_CSV_COLUMNS:
                        if col.endswith("_json"):
                            parsed = json.loads(r[col])
                            self.assertIsInstance(parsed, list)

    def test_resume_rejects_trace_from_a_different_request_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            traces_dir = tmp / "traces"
            first = AgentOrchestrator(
                config=self.cfg,
                corpus=self.sample_corpus,
                decision_engine=DecisionEngine(llm_client=_MockLLMClient(), use_llm=True),
            )
            first.run_all(traces_dir=traces_dir, limit=1)

            trace_path = traces_dir / "case_01.json"
            trace = json.loads(trace_path.read_text(encoding="utf-8"))
            trace["as_of"] = "1900-01-01"
            trace_path.write_text(json.dumps(trace), encoding="utf-8")

            second_client = _MockLLMClient()
            second = AgentOrchestrator(
                config=self.cfg,
                corpus=self.sample_corpus,
                decision_engine=DecisionEngine(llm_client=second_client, use_llm=True),
            )
            second.run_all(traces_dir=traces_dir, limit=1, resume=True)
            self.assertEqual(second_client.calls, 1)


if __name__ == "__main__":
    unittest.main()
