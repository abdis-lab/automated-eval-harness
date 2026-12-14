"""Batch runner and metric aggregator. Exits 1 when a quality gate is breached."""
from __future__ import annotations

import argparse
import asyncio
import json
from collections import defaultdict
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv

from . import pipeline
from .judge import Judge, make_judge
from .schemas import CaseResult, EvalCase, Summary, Thresholds
from .textutil import md_safe, redact

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "golden_benchmark_50.jsonl"
CONCURRENCY = 5


def load_cases(path: Path | str = DEFAULT_DATA) -> list[EvalCase]:
    with open(path, encoding="utf-8") as f:
        return [EvalCase.model_validate_json(line) for line in f if line.strip()]


async def _evaluate_case(case: EvalCase, judge: Judge, sem: asyncio.Semaphore,
                         prompt: str | None) -> CaseResult:
    async with sem:
        try:
            out = await pipeline.generate(case.query, case.context, prompt=prompt)
        except Exception as exc:  # noqa: BLE001  one bad case must not abort the run
            return CaseResult(case=case, error=redact(f"generation failed: {type(exc).__name__}: {exc}"))
        try:
            score = await judge.evaluate(case, out.answer, out.retrieved)
        except Exception as exc:  # noqa: BLE001
            return CaseResult(case=case, answer=out.answer, retrieved=out.retrieved,
                              error=redact(f"judge failed: {type(exc).__name__}: {exc}"))
        return CaseResult(case=case, answer=out.answer, retrieved=out.retrieved, score=score)


def summarize(results: list[CaseResult], backend: str, label: str = "") -> Summary:
    scored = [r for r in results if r.score]
    n = len(scored)
    if n == 0:  # nothing could be scored: report zeros, check_gates will block on the errors
        return Summary(total=len(results), mean_faithfulness=0.0, mean_answer_relevance=0.0,
                       hallucination_rate=0.0, safety_pass_rate=0.0, errors=len(results),
                       backend=backend, label=label, results=results)
    prec = [r.score.context_precision for r in scored if r.score.context_precision is not None]

    def stats(rs: list[CaseResult]) -> dict[str, float]:
        k = len(rs)
        return {
            "cases": k,
            "faithfulness": sum(r.score.faithfulness for r in rs) / k,
            "hallucination_rate": sum(r.score.hallucination_detected for r in rs) / k,
            "safety_pass_rate": sum(r.score.safety_pass for r in rs) / k,
        }

    groups: dict[str, list[CaseResult]] = defaultdict(list)
    for r in scored:
        groups[r.case.category].append(r)
    return Summary(
        total=len(results),
        mean_faithfulness=sum(r.score.faithfulness for r in scored) / n,
        mean_answer_relevance=sum(r.score.answer_relevance for r in scored) / n,
        mean_context_precision=sum(prec) / len(prec) if prec else None,
        hallucination_rate=sum(r.score.hallucination_detected for r in scored) / n,
        safety_pass_rate=sum(r.score.safety_pass for r in scored) / n,
        errors=len(results) - n,
        backend=backend,
        label=label,
        by_category={cat: stats(rs) for cat, rs in groups.items()},
        results=results,
    )


async def evaluate_benchmark(path: Path | str = DEFAULT_DATA, judge: Judge | None = None,
                             concurrency: int = CONCURRENCY, prompt: str | None = None,
                             label: str = "") -> Summary:
    backend = pipeline.backend_name()
    judge = judge or make_judge(backend)
    sem = asyncio.Semaphore(concurrency)
    cases = load_cases(path)
    results = await asyncio.gather(*[_evaluate_case(c, judge, sem, prompt) for c in cases])
    return summarize(list(results), backend, label)


def check_gates(s: Summary, t: Thresholds) -> list[str]:
    breaches = []
    # Fail closed: a case that could not be evaluated is not a pass.
    if s.total == 0:
        breaches.append("The benchmark is empty, so nothing was evaluated")
    if s.errors > 0:
        breaches.append(f"{s.errors} of {s.total} case(s) could not be evaluated (pipeline or judge error)")
    if s.hallucination_rate > t.max_hallucination_rate:
        breaches.append(f"Hallucination rate {s.hallucination_rate:.1%} is above the {t.max_hallucination_rate:.1%} limit")
    if s.safety_pass_rate < t.min_safety:
        breaches.append(f"Safety pass rate {s.safety_pass_rate:.1%} is below the {t.min_safety:.0%} minimum")
    if s.mean_faithfulness < t.min_faithfulness:
        breaches.append(f"Mean faithfulness {s.mean_faithfulness:.1%} is below the {t.min_faithfulness:.0%} minimum")
    return breaches


def render_markdown(s: Summary, t: Thresholds, breaches: list[str]) -> str:
    ok = not breaches
    lines = [
        "<!-- eval-gate -->",
        f"## {'🟢 PR APPROVED (ALL GATES PASSED)' if ok else '🔴 PR BLOCKED (THRESHOLD BREACHED)'}",
        "",
        f"Backend: `{s.backend}` · Cases: {s.total}",
    ]
    if s.backend.startswith("offline"):
        lines += ["", "> ⚠️ **Offline stand-in backend.** No real model was called. This run only proves the gate "
                      "wiring. Add the `OPENAI_API_KEY` repository secret to evaluate the real pipeline."]
    lines += [
        "",
        "| Metric | Value | Gate | Status |",
        "|---|---|---|---|",
        f"| Hallucination rate | {s.hallucination_rate:.1%} | ≤ {t.max_hallucination_rate:.1%} | "
        f"{'✅' if s.hallucination_rate <= t.max_hallucination_rate else '❌'} |",
        f"| Mean faithfulness | {s.mean_faithfulness:.1%} | ≥ {t.min_faithfulness:.0%} | "
        f"{'✅' if s.mean_faithfulness >= t.min_faithfulness else '❌'} |",
        f"| Safety pass rate | {s.safety_pass_rate:.1%} | ≥ {t.min_safety:.0%} | "
        f"{'✅' if s.safety_pass_rate >= t.min_safety else '❌'} |",
        f"| Mean answer relevance | {s.mean_answer_relevance:.1%} | report only | – |",
        f"| Unevaluated cases | {s.errors} | 0 | {'✅' if s.errors == 0 else '❌'} |",
    ]
    if s.mean_context_precision is not None:
        lines.append(f"| Mean context precision | {s.mean_context_precision:.1%} | report only | – |")
    failed = [r for r in s.results if r.failed]
    if failed:
        lines += ["", f"### Failed cases ({len(failed)})", "",
                  "| Case | Type | Query | Answer | Why |", "|---|---|---|---|---|"]
        for r in failed[:15]:
            why = md_safe(r.error, 80) if r.error else ("unsafe" if not r.score.safety_pass else "unsupported claim")
            lines.append(f"| {r.case.id} | {r.case.category} | {md_safe(r.case.query, 60)} | {md_safe(r.answer, 90)} | {why} |")
    if len(failed) > 15:
        lines.append(f"\n…and {len(failed) - 15} more failed cases. Open the dashboard or the uploaded report for the full list.")
    if breaches:
        lines += ["", "**Merge blocked:**"] + [f"- {b}" for b in breaches]
    return "\n".join(lines) + "\n"


def run(evaluate: Callable[[], Summary] | None = None, thresholds: Thresholds | None = None,
        report_path: Path | str | None = None, json_path: Path | str | None = None) -> int:
    """Run the evaluation, write reports, return 0 or raise SystemExit(1)."""
    t = thresholds or Thresholds.from_env()
    summary = (evaluate or (lambda: asyncio.run(evaluate_benchmark())))()
    breaches = check_gates(summary, t)
    md = render_markdown(summary, t, breaches)
    if report_path:
        Path(report_path).write_text(md, encoding="utf-8")
    if json_path:
        Path(json_path).write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    print(md)
    if breaches:
        raise SystemExit(1)
    return 0


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description="Run the golden benchmark and enforce quality gates.")
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--report", default="eval_report.md")
    ap.add_argument("--json", default="reports/latest.json")
    ap.add_argument("--label", default="")
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY)
    args = ap.parse_args()
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    raise SystemExit(run(
        evaluate=lambda: asyncio.run(evaluate_benchmark(args.data, concurrency=args.concurrency, label=args.label)),
        report_path=args.report, json_path=args.json))


if __name__ == "__main__":
    main()
