"""CLI entry point for running the Marketing Intelligence and Budget Allocation Agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.orchestrator import AgentOrchestrator
from config import AppConfig
from utils.logging_config import configure_logging, get_logger


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for agent execution."""
    parser = argparse.ArgumentParser(
        description="Run the Marketing Intelligence and Budget Allocation Agent."
    )
    parser.add_argument(
        "--requests",
        default="marketing_requests.csv",
        help="CSV filename inside dataset/ to process (default: marketing_requests.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path (default: <repo_root>/output.csv).",
    )
    parser.add_argument(
        "--traces-dir",
        type=Path,
        default=None,
        help="Directory to write per-case JSON traces (default: code/evaluation/traces).",
    )
    parser.add_argument(
        "--usage-json",
        type=Path,
        default=None,
        help="Optional path to save RunUsageStats JSON for evaluation/usage_report.md.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N requests (useful for smoke runs).",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable Groq text LLM calls and use deterministic fallback synthesis.",
    )
    parser.add_argument(
        "--inspect-media",
        action="store_true",
        help="Enable cached multimodal Groq Vision inspection for creative media assets.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed LLM trace JSONs already present in --traces-dir.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """Execute the agent pipeline and write output CSV + trace artifacts."""
    args = build_parser().parse_args(argv)
    config = AppConfig.from_env()
    configure_logging(config.log_level)
    logger = get_logger("main")

    output_path = args.output or config.output_csv_path
    traces_dir = args.traces_dir or (config.evaluation_dir / "traces")
    usage_json_path = args.usage_json or (config.cache_dir / "last_run_usage.json")

    use_llm = not args.no_llm
    if use_llm and not config.groq_api_key:
        logger.warning(
            "GROQ_API_KEY is not set; falling back to deterministic text synthesis."
        )
        use_llm = False

    orchestrator = AgentOrchestrator.from_config(
        config=config,
        requests_filename=args.requests,
        use_llm=use_llm,
        inspect_media=args.inspect_media,
    )
    rows, stats = orchestrator.run_all(
        output_path=output_path,
        traces_dir=traces_dir,
        inspect_media=args.inspect_media,
        limit=args.limit,
        requests_filename=args.requests,
        resume=args.resume,
    )

    usage_json_path.parent.mkdir(parents=True, exist_ok=True)
    usage_payload = {
        "requests_filename": stats.requests_filename,
        "cases_processed": stats.cases_processed,
        "text_model": stats.text_model,
        "text_calls": stats.text_calls,
        "text_prompt_tokens": stats.text_prompt_tokens,
        "text_completion_tokens": stats.text_completion_tokens,
        "vision_model": stats.vision_model,
        "vision_calls": stats.vision_calls,
        "vision_prompt_tokens": stats.vision_prompt_tokens,
        "vision_completion_tokens": stats.vision_completion_tokens,
        "by_model": stats.by_model,
        "total_tokens": stats.total_tokens,
        "elapsed_seconds": stats.elapsed_seconds,
    }
    usage_json_path.write_text(
        json.dumps(usage_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info(
        "Completed %d cases in %.2fs | text_calls=%d | vision_calls=%d | total_tokens=%d | output=%s",
        len(rows),
        stats.elapsed_seconds,
        stats.text_calls,
        stats.vision_calls,
        stats.total_tokens,
        output_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
