"""End-to-end evaluation orchestrator and Markdown report generators."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

from ingestion.data_loader import DatasetCorpus
from utils.logging_config import get_logger

from .constraint_evaluator import ConstraintEvaluator
from .decision_evaluator import DecisionEvaluator
from .evidence_evaluator import EvidenceEvaluator

logger = get_logger("evaluation.evaluator")

# Groq on-demand pricing in USD per 1,000,000 tokens
GROQ_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-20b": (0.075, 0.30),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "qwen/qwen3.8-27b": (0.80, 4.00),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "meta-llama/llama-4-scout-17b-16e-instruct": (0.11, 0.34),
}


@dataclass(frozen=True)
class CaseEvaluationVerdict:
    """Single-case audit verdict combining evidence, constraint, and decision checks."""

    case_id: str
    campaign_id: str
    verdict: Literal["PASS", "WARN", "FAIL"]
    evidence_ok: bool
    constraints_ok: bool
    decision_ok: bool
    unsupported_spend_usd: float
    issues: tuple[str, ...]
    warnings: tuple[str, ...]
    summary: str


@dataclass(frozen=True)
class EvaluationSummary:
    """Dataset-wide evaluation summary across all scored or sample requests."""

    requests_filename: str
    output_csv_path: str
    total_cases: int
    passed_count: int
    warned_count: int
    failed_count: int
    total_unsupported_spend_usd: float
    global_errors: tuple[str, ...]
    verdicts: tuple[CaseEvaluationVerdict, ...]


class EvaluationRunner:
    """Runs evidence, constraint, and decision evaluators across an entire output CSV."""

    def __init__(self, corpus: DatasetCorpus) -> None:
        self._corpus = corpus
        self._evidence_eval = EvidenceEvaluator(corpus)
        self._constraint_eval = ConstraintEvaluator(corpus)
        self._decision_eval = DecisionEvaluator(corpus)

    def evaluate_csv(
        self,
        output_csv_path: Path,
        traces_dir: Optional[Path] = None,
        expected_csv_path: Optional[Path] = None,
        requests_filename: str = "marketing_requests.csv",
    ) -> EvaluationSummary:
        """Evaluate every request in ``corpus.requests`` against ``output_csv_path``."""
        if not output_csv_path.is_file():
            raise FileNotFoundError(f"Output CSV not found: {output_csv_path}")

        rows_by_case: dict[str, dict[str, str]] = {}
        global_errors: list[str] = []

        with output_csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                cid = str(row.get("case_id", "")).strip()
                if not cid:
                    global_errors.append("Found output row with empty case_id.")
                    continue
                if cid in rows_by_case:
                    global_errors.append(f"Duplicate case_id in output CSV: {cid!r}.")
                rows_by_case[cid] = row

        expected_by_case: dict[str, dict[str, str]] = {}
        if expected_csv_path is not None and expected_csv_path.is_file():
            with expected_csv_path.open("r", encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    expected_by_case[row["case_id"]] = row

        expected_case_ids = {r.case_id for r in self._corpus.requests}
        extra_ids = set(rows_by_case.keys()) - expected_case_ids
        if extra_ids:
            global_errors.append(
                f"Output CSV contains unexpected case_id(s): {sorted(extra_ids)[:10]}."
            )

        verdicts: list[CaseEvaluationVerdict] = []
        total_unsupported = 0.0

        for req in self._corpus.requests:
            row = rows_by_case.get(req.case_id)
            if row is None:
                verdicts.append(
                    CaseEvaluationVerdict(
                        case_id=req.case_id,
                        campaign_id=req.campaign_id,
                        verdict="FAIL",
                        evidence_ok=False,
                        constraints_ok=False,
                        decision_ok=False,
                        unsupported_spend_usd=0.0,
                        issues=(f"Missing output row for {req.case_id}.",),
                        warnings=(),
                        summary="FAIL: missing output row.",
                    )
                )
                continue

            trace: Optional[dict[str, Any]] = None
            if traces_dir is not None:
                trace_path = traces_dir / f"{req.case_id}.json"
                if trace_path.is_file():
                    try:
                        trace = json.loads(trace_path.read_text(encoding="utf-8"))
                    except json.JSONDecodeError as exc:
                        global_errors.append(f"Corrupt trace JSON for {req.case_id}: {exc}")

            ev_res = self._evidence_eval.evaluate(req, row, trace=trace)
            con_res = self._constraint_eval.evaluate(req, row)
            dec_res = self._decision_eval.evaluate(
                req,
                row,
                valid_source_ids=ev_res.valid_source_ids,
                expected_row=expected_by_case.get(req.case_id),
            )

            all_issues = (*ev_res.errors, *con_res.errors, *dec_res.errors)
            all_warnings = (*ev_res.warnings, *con_res.warnings, *dec_res.warnings)
            total_unsupported += con_res.unsupported_spend_usd

            if all_issues:
                verdict: Literal["PASS", "WARN", "FAIL"] = "FAIL"
                summary = f"FAIL ({len(all_issues)} issue(s)): {all_issues[0]}"
            elif all_warnings:
                verdict = "WARN"
                summary = f"WARN ({len(all_warnings)} note(s)): {all_warnings[0]}"
            else:
                verdict = "PASS"
                summary = (
                    "PASS: cutoff-compliant evidence, constraint-valid budget, "
                    "and objective-aligned decision."
                )

            verdicts.append(
                CaseEvaluationVerdict(
                    case_id=req.case_id,
                    campaign_id=req.campaign_id,
                    verdict=verdict,
                    evidence_ok=ev_res.passed,
                    constraints_ok=con_res.passed,
                    decision_ok=dec_res.passed,
                    unsupported_spend_usd=con_res.unsupported_spend_usd,
                    issues=all_issues,
                    warnings=all_warnings,
                    summary=summary,
                )
            )

        passed_cnt = sum(1 for v in verdicts if v.verdict == "PASS")
        warned_cnt = sum(1 for v in verdicts if v.verdict == "WARN")
        failed_cnt = sum(1 for v in verdicts if v.verdict == "FAIL")

        return EvaluationSummary(
            requests_filename=requests_filename,
            output_csv_path=str(output_csv_path),
            total_cases=len(verdicts),
            passed_count=passed_cnt,
            warned_count=warned_cnt,
            failed_count=failed_cnt,
            total_unsupported_spend_usd=round(total_unsupported, 2),
            global_errors=tuple(global_errors),
            verdicts=tuple(verdicts),
        )


def write_evaluation_markdown(summary: EvaluationSummary, output_path: Path) -> Path:
    """Write ``evaluation/evaluation.md`` with summary totals and one verdict per case."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "# Evaluation Report",
        "",
        f"- **Requests file:** `{summary.requests_filename}`",
        f"- **Evaluated output:** `{Path(summary.output_csv_path).name}`",
        f"- **Total cases:** {summary.total_cases}",
        f"- **PASS:** {summary.passed_count}",
        f"- **WARN:** {summary.warned_count}",
        f"- **FAIL:** {summary.failed_count}",
        f"- **Total unsupported spend:** ${summary.total_unsupported_spend_usd:.2f}",
        "",
    ]

    if summary.global_errors:
        lines.append("## Global Errors")
        lines.append("")
        for err in summary.global_errors:
            lines.append(f"- {err}")
        lines.append("")

    lines.extend(
        [
            "## Per-Case Verdicts",
            "",
            "| case_id | campaign_id | verdict | evidence | constraints | decision | reason |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    for v in summary.verdicts:
        reason = v.summary.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {v.case_id} | {v.campaign_id} | {v.verdict} | "
            f"{'PASS' if v.evidence_ok else 'FAIL'} | "
            f"{'PASS' if v.constraints_ok else 'FAIL'} | "
            f"{'PASS' if v.decision_ok else 'FAIL'} | "
            f"{reason} |"
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote evaluation report to %s", output_path)
    return output_path


def write_usage_report_markdown(
    usage_data: dict[str, Any],
    output_path: Path,
    pricing_per_1m: Optional[dict[str, tuple[float, float]]] = None,
) -> Path:
    """Write ``evaluation/usage_report.md`` with per-model token and cost breakdowns."""
    pricing = pricing_per_1m or GROQ_MODEL_PRICING_PER_1M
    cases = max(1, int(usage_data.get("cases_processed", 0)))

    models_rows: list[dict[str, Any]] = []
    by_model = usage_data.get("by_model") or {}
    if isinstance(by_model, dict) and by_model:
        for model_name, entry in sorted(by_model.items()):
            in_tok = int(entry.get("input_tokens", 0))
            out_tok = int(entry.get("output_tokens", 0))
            in_rate, out_rate = pricing.get(model_name, (0.0, 0.0))
            cost = (in_tok / 1_000_000.0) * in_rate + (out_tok / 1_000_000.0) * out_rate
            models_rows.append(
                {
                    "provider": str(entry.get("provider", "Groq")),
                    "model": model_name,
                    "role": str(entry.get("role", "Model Inference")),
                    "calls": int(entry.get("calls", 0)),
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "total_tokens": in_tok + out_tok,
                    "cost_usd": cost,
                    "in_rate": in_rate,
                    "out_rate": out_rate,
                }
            )
    else:
        if int(usage_data.get("text_calls", 0)) > 0 or usage_data.get("text_model"):
            t_model = str(usage_data.get("text_model") or "openai/gpt-oss-20b")
            t_calls = int(usage_data.get("text_calls", 0))
            t_in = int(usage_data.get("text_prompt_tokens", 0))
            t_out = int(usage_data.get("text_completion_tokens", 0))
            in_rate, out_rate = pricing.get(t_model, (0.0, 0.0))
            t_cost = (t_in / 1_000_000.0) * in_rate + (t_out / 1_000_000.0) * out_rate
            models_rows.append(
                {
                    "provider": "Groq",
                    "model": t_model,
                    "role": "Structured Decision Reasoning",
                    "calls": t_calls,
                    "input_tokens": t_in,
                    "output_tokens": t_out,
                    "total_tokens": t_in + t_out,
                    "cost_usd": t_cost,
                    "in_rate": in_rate,
                    "out_rate": out_rate,
                }
            )

        if int(usage_data.get("vision_calls", 0)) > 0:
            v_model = str(usage_data.get("vision_model") or "qwen/qwen3.8-27b")
            v_calls = int(usage_data.get("vision_calls", 0))
            v_in = int(usage_data.get("vision_prompt_tokens", 0))
            v_out = int(usage_data.get("vision_completion_tokens", 0))
            in_rate, out_rate = pricing.get(v_model, (0.0, 0.0))
            v_cost = (v_in / 1_000_000.0) * in_rate + (v_out / 1_000_000.0) * out_rate
            models_rows.append(
                {
                    "provider": "Groq",
                    "model": v_model,
                    "role": "Multimodal Creative Inspection",
                    "calls": v_calls,
                    "input_tokens": v_in,
                    "output_tokens": v_out,
                    "total_tokens": v_in + v_out,
                    "cost_usd": v_cost,
                    "in_rate": in_rate,
                    "out_rate": out_rate,
                }
            )

    total_calls = sum(r["calls"] for r in models_rows)
    total_in = sum(r["input_tokens"] for r in models_rows)
    total_out = sum(r["output_tokens"] for r in models_rows)
    total_tokens = total_in + total_out
    total_cost = sum(r["cost_usd"] for r in models_rows)
    avg_tokens = total_tokens / cases
    avg_cost = total_cost / cases

    lines: list[str] = [
        "# Token Usage and Cost Analysis",
        "",
        f"- **Requests dataset:** `{usage_data.get('requests_filename', 'marketing_requests.csv')}`",
        f"- **Requests processed:** {usage_data.get('cases_processed', 0)}",
        f"- **Wall-clock duration:** {usage_data.get('elapsed_seconds', 0)}s",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Role | Model Calls | Input Tokens | Output Tokens | Total Tokens | Pricing ($/1M in / out) | Estimated Cost (USD) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ]

    for r in models_rows:
        lines.append(
            f"| {r['provider']} | `{r['model']}` | {r['role']} | {r['calls']} | "
            f"{r['input_tokens']:,} | {r['output_tokens']:,} | {r['total_tokens']:,} | "
            f"${r['in_rate']:.3f} / ${r['out_rate']:.3f} | ${r['cost_usd']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Overall Totals & Per-Request Averages",
            "",
            f"- **Total model calls:** {total_calls}",
            f"- **Total input tokens:** {total_in:,}",
            f"- **Total output tokens:** {total_out:,}",
            f"- **Total tokens:** {total_tokens:,}",
            f"- **Average tokens per request:** {avg_tokens:,.2f}",
            f"- **Estimated total cost:** ${total_cost:.6f}",
            f"- **Estimated cost per request:** ${avg_cost:.6f}",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote usage report to %s", output_path)
    return output_path
