"""Independent unit, adversarial, and integration tests for Phase 5: Evaluation."""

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

from agent.decision_engine import DecisionEngine
from agent.orchestrator import AgentOrchestrator
from config import AppConfig
from evaluation.constraint_evaluator import ConstraintEvaluator
from evaluation.decision_evaluator import DecisionEvaluator
from evaluation.evaluator import (
    EvaluationRunner,
    write_evaluation_markdown,
    write_usage_report_markdown,
)
from evaluation.evidence_evaluator import EvidenceEvaluator
from ingestion.data_loader import DataLoader


class TestAdversarialEvaluation(unittest.TestCase):
    """Adversarial tests ensuring evaluators catch all constraint, cutoff, and schema violations."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = AppConfig.from_env()
        cls.sample_corpus = DataLoader(cls.cfg).load_corpus("sample_marketing_requests.csv")
        cls.scored_corpus = DataLoader(cls.cfg).load_corpus("marketing_requests.csv")
        with (cls.cfg.dataset_dir / "sample_output.csv").open("r", encoding="utf-8") as f:
            cls.sample_rows = {r["case_id"]: r for r in csv.DictReader(f)}

    def test_evidence_evaluator_catches_temporal_leak_and_fabricated_citation(self) -> None:
        ev = EvidenceEvaluator(self.sample_corpus)
        req_01 = self.sample_corpus.requests_by_id["case_01"]

        # Inject post-cutoff secondary-report_05 (reported 2026-06-08 > as_of 2026-06-05) and fake ID
        bad_row = dict(self.sample_rows["case_01"])
        refs = json.loads(bad_row["evidence_refs_json"])
        refs.append({"source_id": "secondary-report_05", "detail": "Leaked post-cutoff report"})
        refs.append({"source_id": "invented-source_999", "detail": "Fabricated citation"})
        bad_row["evidence_refs_json"] = json.dumps(refs)

        res = ev.evaluate(req_01, bad_row)
        self.assertFalse(res.passed)
        joined = " | ".join(res.errors)
        self.assertIn("Temporal leak: secondary-report_05", joined)
        self.assertIn("invented-source_999", joined)

        # Inject trace leaking a delivery from outside case_01
        bad_trace = {
            "retrieved": {
                "scope_ids": ["scope_110", "scope_29"],
                "delivery_ids": ["delivery_01", "delivery_02", "delivery_03", "delivery_04", "delivery_999"],
                "ab_test_ids": ["ab-test_01"],
            }
        }
        trace_res = ev.evaluate(req_01, self.sample_rows["case_01"], trace=bad_trace)
        self.assertFalse(trace_res.passed)
        self.assertIn("delivery_999", " | ".join(trace_res.errors))

    def test_constraint_evaluator_catches_pending_unsupported_spend_and_cap_violations(self) -> None:
        con = ConstraintEvaluator(self.sample_corpus)
        req_01 = self.sample_corpus.requests_by_id["case_01"]

        # 1. Fund Seattle text ad_12 whose secondary report is PENDING at as_of, and violate $55 Boston cap
        bad_row = dict(self.sample_rows["case_01"])
        bad_row["allocations_json"] = json.dumps(
            [
                {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 70},
                {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_29"}, "allocation_usd": 110},
            ]
        )
        bad_row["unallocated_budget_usd"] = "0"
        res = con.evaluate(req_01, bad_row)
        self.assertFalse(res.passed)
        self.assertGreater(res.unsupported_spend_usd, 0.0)
        joined = " | ".join(res.errors)
        self.assertIn("exceeds ad limit", joined)

        # 2. Budget mismatch & malformed JSON schema
        bad_schema = dict(self.sample_rows["case_01"])
        bad_schema["unallocated_budget_usd"] = "999"
        bad_schema["creative_recommendations_json"] = '{"not": "an array"}'
        res_schema = con.evaluate(req_01, bad_schema)
        self.assertFalse(res_schema.passed)
        self.assertIn("Budget mismatch", " | ".join(res_schema.errors))
        self.assertIn("must be a JSON array", " | ".join(res_schema.errors))

    def test_constraint_evaluator_catches_ineligible_scope_and_zero_conversion_spend(self) -> None:
        con = ConstraintEvaluator(self.scored_corpus)
        # case_46 has ineligible scope_1081 (delivery_1963)
        req_46 = self.scored_corpus.requests_by_id["case_46"]
        bad_row = {
            "case_id": "case_46",
            "allocations_json": json.dumps(
                [{"ad_variant_id": "ad_58", "scope": {"scope_id": "scope_1081"}, "allocation_usd": 50}]
            ),
            "unallocated_budget_usd": str(req_46.budget_usd - 50),
            "decision_metrics_json": "[]",
            "creative_recommendations_json": "[]",
            "comparisons_json": "[]",
            "evidence_refs_json": json.dumps([{"source_id": "case_46", "detail": "Test"}]),
            "rationale": "Funded ineligible scope.",
        }
        res = con.evaluate(req_46, bad_row)
        self.assertFalse(res.passed)
        self.assertEqual(res.unsupported_spend_usd, 50.0)
        self.assertIn("ineligible scope", " | ".join(res.errors))

    def test_decision_evaluator_catches_omitted_ab_test_and_invalid_creative_source(self) -> None:
        ev = EvidenceEvaluator(self.sample_corpus)
        dec = DecisionEvaluator(self.sample_corpus)
        req_01 = self.sample_corpus.requests_by_id["case_01"]
        ev_res = ev.evaluate(req_01, self.sample_rows["case_01"])

        bad_row = dict(self.sample_rows["case_01"])
        bad_row["comparisons_json"] = "[]"  # Omit ab-test_01
        bad_row["creative_recommendations_json"] = json.dumps(
            [
                {
                    "ad_variant_id": "ad_999",
                    "element": "headline",
                    "proposed_change": "Bad edit",
                    "source_id": "fake_src",
                }
            ]
        )
        dec_res = dec.evaluate(req_01, bad_row, valid_source_ids=ev_res.valid_source_ids)
        self.assertFalse(dec_res.passed)
        joined = " | ".join(dec_res.errors)
        self.assertIn("ab-test_01", joined)
        self.assertIn("ad_999", joined)
        self.assertIn("fake_src", joined)


class TestEndToEndEvaluationPipeline(unittest.TestCase):
    """Integration tests running EvaluationRunner across sample requests and report writers."""

    def test_agent_offline_run_on_37_sample_requests_passes_evaluator(self) -> None:
        cfg = AppConfig.from_env()
        sample_corpus = DataLoader(cfg).load_corpus("sample_marketing_requests.csv")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            out_csv = tmp / "sample_agent_out.csv"
            traces_dir = tmp / "traces"
            eval_md = tmp / "evaluation.md"
            usage_md = tmp / "usage_report.md"

            orch = AgentOrchestrator(
                config=cfg,
                corpus=sample_corpus,
                decision_engine=DecisionEngine(llm_client=None, use_llm=False),
            )
            _, stats = orch.run_all(
                output_path=out_csv,
                traces_dir=traces_dir,
                inspect_media=False,
                requests_filename="sample_marketing_requests.csv",
            )

            runner = EvaluationRunner(sample_corpus)
            summary = runner.evaluate_csv(
                output_csv_path=out_csv,
                traces_dir=traces_dir,
                expected_csv_path=cfg.dataset_dir / "sample_output.csv",
                requests_filename="sample_marketing_requests.csv",
            )
            self.assertEqual(summary.total_cases, 37)
            self.assertEqual(summary.failed_count, 0, f"Failures: {[v for v in summary.verdicts if v.verdict == 'FAIL']}")
            self.assertEqual(summary.total_unsupported_spend_usd, 0.0)

            write_evaluation_markdown(summary, eval_md)
            md_text = eval_md.read_text(encoding="utf-8")
            self.assertIn("# Evaluation Report", md_text)
            self.assertIn("| case_01 |", md_text)
            self.assertIn("| case_637 |", md_text)

            usage_dict = {
                "requests_filename": "sample_marketing_requests.csv",
                "cases_processed": stats.cases_processed,
                "text_model": "llama-3.3-70b-versatile",
                "text_calls": 37,
                "text_prompt_tokens": 37000,
                "text_completion_tokens": 7400,
                "vision_model": "meta-llama/llama-4-scout-17b-16e-instruct",
                "vision_calls": 10,
                "vision_prompt_tokens": 5000,
                "vision_completion_tokens": 1200,
                "elapsed_seconds": 12.5,
            }
            write_usage_report_markdown(usage_dict, usage_md)
            usage_text = usage_md.read_text(encoding="utf-8")
            self.assertIn("llama-3.3-70b-versatile", usage_text)
            self.assertIn("meta-llama/llama-4-scout-17b-16e-instruct", usage_text)
            self.assertIn("Estimated total cost", usage_text)
            self.assertNotIn("gsk_", usage_text)

    def test_evaluation_runner_detects_missing_case_row(self) -> None:
        cfg = AppConfig.from_env()
        sample_corpus = DataLoader(cfg).load_corpus("sample_marketing_requests.csv")
        with tempfile.TemporaryDirectory() as tmp_dir:
            partial_csv = Path(tmp_dir) / "partial.csv"
            with (cfg.dataset_dir / "sample_output.csv").open("r", encoding="utf-8") as src:
                lines = src.readlines()[:10]  # Only header + 9 rows
            partial_csv.write_text("".join(lines), encoding="utf-8")

            summary = EvaluationRunner(sample_corpus).evaluate_csv(
                output_csv_path=partial_csv,
                requests_filename="sample_marketing_requests.csv",
            )
            self.assertEqual(summary.total_cases, 37)
            self.assertGreater(summary.failed_count, 0)


if __name__ == "__main__":
    unittest.main()
