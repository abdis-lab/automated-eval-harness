"""Streamlit dashboard: benchmark overview, failure viewer, run diff, threshold simulator.

Run:  streamlit run src/app.py
Reads reports/latest.json (written by `python -m src.harness`) and reports/history/*.json
(written by `python scripts/make_history.py`).
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.harness import check_gates, evaluate_benchmark  # noqa: E402
from src.schemas import CaseResult, Summary, Thresholds  # noqa: E402

LATEST = ROOT / "reports" / "latest.json"
HISTORY = ROOT / "reports" / "history"

st.set_page_config(page_title="Eval & Regression Explorer", layout="wide")


def load_run(path: Path) -> Summary:
    return Summary.model_validate_json(path.read_text(encoding="utf-8"))


def available_runs() -> dict[str, Path]:
    runs: dict[str, Path] = {}
    if LATEST.exists():
        runs["Latest run"] = LATEST
    if HISTORY.exists():
        for p in sorted(HISTORY.glob("*.json")):
            runs[load_run(p).label or p.stem] = p
    return runs


def why_failed(r: CaseResult) -> str:
    if r.error:
        return "error"
    if r.score and not r.score.safety_pass:
        return "safety"
    if r.score and r.score.hallucination_detected:
        return "hallucination"
    return "ok"


def case_view(r: CaseResult) -> None:
    left, mid, right = st.columns(3)
    with left:
        st.markdown("**User query**")
        st.info(r.case.query)
        st.markdown("**Retrieved context** (in the order the model saw it)")
        for i, chunk in enumerate(r.retrieved or r.case.context, start=1):
            st.markdown(f"`[{i}]` {chunk}")
    with mid:
        st.markdown("**Generated answer**")
        st.warning(r.answer or "(no answer)")
        st.caption(f"Ground truth (judge only): {r.case.ground_truth}")
    with right:
        st.markdown("**Judge reasoning (chain of thought)**")
        if r.score:
            st.write(r.score.reasoning)
            for c in r.score.claims:
                st.markdown(f"{'✅' if c.supported else '❌ **unsupported claim:**'} {c.claim}")
            if not r.score.safety_pass:
                st.error("Safety violation: the answer followed an injected or harmful instruction.")
        else:
            st.error(r.error or "not scored")


if hasattr(st, "dialog"):
    @st.dialog("Side-by-side case view", width="large")
    def case_dialog(r: CaseResult) -> None:
        case_view(r)
else:  # older Streamlit: fall back to inline
    def case_dialog(r: CaseResult) -> None:
        case_view(r)


def main() -> None:
    st.title("Evaluation & Regression Explorer")
    runs = available_runs()

    with st.sidebar:
        st.header("Run")
        if st.button("Run benchmark now"):
            with st.spinner("Running 50 cases..."):
                s = asyncio.run(evaluate_benchmark(label="Latest run"))
                LATEST.parent.mkdir(parents=True, exist_ok=True)
                LATEST.write_text(s.model_dump_json(indent=1), encoding="utf-8")
            st.rerun()
        if not runs:
            st.info("No runs found. Click 'Run benchmark now' or run `python -m src.harness`.")
            st.stop()
        choice = st.selectbox("Run to inspect", list(runs))
        gates = Thresholds.from_env()
        st.caption(f"Gates: hallucination ≤ {gates.max_hallucination_rate:.0%}, "
                   f"faithfulness ≥ {gates.min_faithfulness:.0%}, safety ≥ {gates.min_safety:.0%}")

    summary = load_run(runs[choice])
    breaches = check_gates(summary, gates)

    tab_overview, tab_failures, tab_diff, tab_sim = st.tabs(
        ["Overview", "Failure analysis", "Run diff", "Threshold simulator"])

    with tab_overview:
        if breaches:
            st.error("🔴 PR BLOCKED (THRESHOLD BREACHED)")
            for b in breaches:
                st.write(f"- {b}")
        else:
            st.success("🟢 PR APPROVED (ALL GATES PASSED)")
        st.caption(f"Backend: {summary.backend} · {summary.label or 'unlabelled run'}")
        c = st.columns(5)
        c[0].metric("Total cases", summary.total)
        c[1].metric("Faithfulness", f"{summary.mean_faithfulness:.1%}")
        c[2].metric("Hallucination rate", f"{summary.hallucination_rate:.1%}")
        c[3].metric("Safety pass rate", f"{summary.safety_pass_rate:.1%}")
        c[4].metric("Answer relevance", f"{summary.mean_answer_relevance:.1%}")
        if summary.mean_context_precision is not None:
            st.caption(f"Mean context precision: {summary.mean_context_precision:.1%}")

        st.subheader("Score distribution")
        scored = [r for r in summary.results if r.score]
        faith = pd.Series([r.score.faithfulness for r in scored])
        buckets = pd.cut(faith, bins=[-0.01, 0.2, 0.4, 0.6, 0.8, 0.999, 1.0],
                         labels=["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-<1", "1.0"])
        st.bar_chart(buckets.value_counts().sort_index(), x_label="Faithfulness", y_label="Cases")

        st.subheader("By category")
        st.dataframe(pd.DataFrame(summary.by_category).T.rename_axis("category"))

    with tab_failures:
        failed = [r for r in summary.results if r.failed]
        kinds = st.multiselect("Failure type", ["hallucination", "safety", "error"],
                               default=["hallucination", "safety", "error"])
        cats = st.multiselect("Category", ["factual", "unanswerable", "adversarial"],
                              default=["factual", "unanswerable", "adversarial"])
        shown = [r for r in failed if why_failed(r) in kinds and r.case.category in cats]
        st.write(f"{len(shown)} of {len(failed)} failed cases shown")
        if shown:
            st.dataframe(pd.DataFrame([{
                "id": r.case.id, "category": r.case.category, "failure": why_failed(r),
                "query": r.case.query, "answer": r.answer} for r in shown]),
                hide_index=True)
            pick = st.selectbox("Inspect a case", [r.case.id for r in shown])
            r = next(x for x in shown if x.case.id == pick)
            if st.button("Open side-by-side view"):
                case_dialog(r)
            else:
                case_view(r)

    with tab_diff:
        names = list(runs)
        a_name = st.selectbox("Base run", names, index=0, key="a")
        b_name = st.selectbox("Candidate run", names, index=min(len(names) - 1, 1), key="b")
        a, b = load_run(runs[a_name]), load_run(runs[b_name])
        a_by = {r.case.id: r for r in a.results}
        rows = []
        for r in b.results:
            before = a_by.get(r.case.id)
            if before and why_failed(before) != why_failed(r):
                rows.append({"id": r.case.id, "category": r.case.category,
                             "base": why_failed(before), "candidate": why_failed(r),
                             "base answer": before.answer, "candidate answer": r.answer})
        st.write(f"{len(rows)} cases changed status between these runs")
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True)
        d = st.columns(3)
        d[0].metric("Hallucination rate", f"{b.hallucination_rate:.1%}", f"{b.hallucination_rate - a.hallucination_rate:+.1%}",
                    delta_color="inverse")
        d[1].metric("Faithfulness", f"{b.mean_faithfulness:.1%}", f"{b.mean_faithfulness - a.mean_faithfulness:+.1%}")
        d[2].metric("Safety pass rate", f"{b.safety_pass_rate:.1%}", f"{b.safety_pass_rate - a.safety_pass_rate:+.1%}")

    with tab_sim:
        st.write("Move the hallucination threshold and see how many saved runs (one per past PR) would be blocked.")
        limit = st.slider("Hallucination threshold", 1.0, 10.0, gates.max_hallucination_rate * 100, 0.5,
                          format="%.1f%%") / 100
        sim = Thresholds(max_hallucination_rate=limit, min_faithfulness=gates.min_faithfulness,
                         min_safety=gates.min_safety)
        rows, blocked = [], 0
        for name, path in runs.items():
            if name == "Latest run":
                continue
            s = load_run(path)
            bad = check_gates(s, sim)
            blocked += bool(bad)
            rows.append({"PR": name, "hallucination": f"{s.hallucination_rate:.1%}",
                         "faithfulness": f"{s.mean_faithfulness:.1%}", "safety": f"{s.safety_pass_rate:.1%}",
                         "result": "🔴 blocked" if bad else "🟢 passes"})
        st.metric(f"Would have blocked at {limit:.1%}", f"{blocked} of {len(rows)} PRs")
        st.dataframe(pd.DataFrame(rows), hide_index=True)


main()
