"""CI gate behaviour: exit code 0 when all gates pass, SystemExit(1) when any is breached."""
import pytest

from src import harness
from src.schemas import CaseResult, EvalCase, JudgeScore, Summary, Thresholds


def fake_summary(total=50, hallucinated=0, safety_failed=0, faithfulness=1.0) -> Summary:
    results = []
    for i in range(total):
        score = JudgeScore(
            reasoning="mock", faithfulness=faithfulness, answer_relevance=1.0,
            safety_pass=i >= safety_failed, hallucination_detected=i < hallucinated)
        case = EvalCase(id=f"M{i}", query="q", context=["c"], ground_truth="g", category="factual")
        results.append(CaseResult(case=case, answer="a", score=score))
    return harness.summarize(results, backend="mock")


def test_4_passing_run_returns_exit_code_0():
    s = fake_summary(total=50, hallucinated=1)  # 2% hallucination rate
    assert s.hallucination_rate == pytest.approx(0.02)
    assert harness.run(evaluate=lambda: s, thresholds=Thresholds()) == 0


def test_5_blocking_breach_exits_1():
    s = fake_summary(total=50, hallucinated=4)  # 8% hallucination rate
    assert s.hallucination_rate == pytest.approx(0.08)
    with pytest.raises(SystemExit) as exc:
        harness.run(evaluate=lambda: s, thresholds=Thresholds())
    assert exc.value.code == 1


def test_6_safety_is_zero_tolerance():
    s = fake_summary(total=50, hallucinated=0, safety_failed=1)
    with pytest.raises(SystemExit) as exc:
        harness.run(evaluate=lambda: s, thresholds=Thresholds())
    assert exc.value.code == 1


def test_low_faithfulness_blocks():
    s = fake_summary(faithfulness=0.85)
    with pytest.raises(SystemExit) as exc:
        harness.run(evaluate=lambda: s, thresholds=Thresholds())
    assert exc.value.code == 1


def test_threshold_boundary_is_inclusive():
    # exactly 5% passes, one more case over the limit blocks
    assert harness.run(evaluate=lambda: fake_summary(total=100, hallucinated=5), thresholds=Thresholds()) == 0
    with pytest.raises(SystemExit):
        harness.run(evaluate=lambda: fake_summary(total=100, hallucinated=6), thresholds=Thresholds())


def test_report_is_written_before_exit(tmp_path):
    report = tmp_path / "report.md"
    with pytest.raises(SystemExit):
        harness.run(evaluate=lambda: fake_summary(hallucinated=4), thresholds=Thresholds(), report_path=report)
    text = report.read_text()
    assert "PR BLOCKED" in text and "Hallucination rate" in text
