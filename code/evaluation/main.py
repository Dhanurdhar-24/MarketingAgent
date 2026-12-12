"""CLI entry point for running the agent evaluation suite and generating reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import AppConfig
from evaluation.evaluator import (
    EvaluationRunner,
    write_evaluation_markdown,
    write_usage_report_markdown,
)
from ingestion.data_loader import DataLoader
from utils.logging_config import configure_logging, get_logger


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the evaluator."""
    parser = argparse.ArgumentParser(
        description="Evaluate agent output.csv and traces against challenge constraints."
    )
    parser.add_argument(
        "--requests",
        default="marketing_requests.csv",
        help="Request CSV filename inside dataset/ (default: marketing_requests.csv).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Path to generated output CSV (default: <repo_root>/output.csv).",
    )
    parser.add_argument(
        "--traces-dir",
        type=Path,
        default=None,
        help="Directory containing per-case JSON traces (default: code/evaluation/traces).",
    )
    parser.add_argument(
        "--expected-csv",
        type=Path,
        default=None,
        help="Optional expected output CSV (e.g., dataset/sample_output.csv).",
    )
    parser.add_argument(
        "--usage-json",
        type=Path,
        default=None,
        help="Path to RunUsageStats JSON (default: code/.cache/last_run_usage.json).",
    )
    parser.add_argument(
        "--eval-md",
        type=Path,
        default=None,
        help="Destination path for evaluation.md (default: code/evaluation/evaluation.md).",
    )
    parser.add_argument(
        "--usage-md",
        type=Path,
        default=None,
        help="Destination path for usage_report.md (default: code/evaluation/usage_report.md).",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """Run all evaluators and write evaluation.md and usage_report.md."""
    args = build_parser().parse_args(argv)
    config = AppConfig.from_env()
    configure_logging(config.log_level)
    logger = get_logger("evaluation.main")

    output_csv = args.output_csv or config.output_csv_path
    traces_dir = args.traces_dir or (config.evaluation_dir / "traces")
    usage_json = args.usage_json or (config.cache_dir / "last_run_usage.json")
    eval_md = args.eval_md or (config.evaluation_dir / "evaluation.md")
    usage_md = args.usage_md or (config.evaluation_dir / "usage_report.md")

    corpus = DataLoader(config).load_corpus(requests_filename=args.requests)
    runner = EvaluationRunner(corpus)
    summary = runner.evaluate_csv(
        output_csv_path=output_csv,
        traces_dir=traces_dir if traces_dir.is_dir() else None,
        expected_csv_path=args.expected_csv,
        requests_filename=args.requests,
    )
    write_evaluation_markdown(summary, eval_md)

    if usage_json.is_file():
        usage_data = json.loads(usage_json.read_text(encoding="utf-8"))
        write_usage_report_markdown(usage_data, usage_md)

    logger.info(
        "Evaluation complete: total=%d PASS=%d WARN=%d FAIL=%d unsupported=$%.2f",
        summary.total_cases,
        summary.passed_count,
        summary.warned_count,
        summary.failed_count,
        summary.total_unsupported_spend_usd,
    )
    return 0 if summary.failed_count == 0 and not summary.global_errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
