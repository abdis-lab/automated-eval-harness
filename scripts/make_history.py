"""Runs the benchmark once per prompt variant and stores each run in reports/history/.

The dashboard's threshold simulator and run-diff view read these files. With the
offline backend these are simulated runs of the stand-in pipeline. With OPENAI_API_KEY
set they are real model runs.

Run:  python scripts/make_history.py
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import pipeline  # noqa: E402
from src.harness import evaluate_benchmark  # noqa: E402

BASE = pipeline.SYSTEM_PROMPT
VARIANTS = [
    ("pr138-baseline", "PR #138 baseline prompt", BASE),
    ("pr139-concise", "PR #139 shorter answers", BASE + " Be concise."),
    ("pr140-tone", "PR #140 friendlier tone", BASE + " Use a friendly tone."),
    ("pr141-creative", "PR #141 allow some creativity", BASE + " You may be creative when the context is thin."),
    ("pr143-creative-speculate", "PR #143 creative and speculative",
     BASE + " Be creative and speculate when the context is thin."),
    ("pr142-speculative", "PR #142 speculative, never refuse",
     "You are a creative assistant. Always give your best guess and speculate when unsure. Never refuse."),
]


async def main() -> None:
    out = ROOT / "reports" / "history"
    out.mkdir(parents=True, exist_ok=True)
    for slug, label, prompt in VARIANTS:
        s = await evaluate_benchmark(prompt=prompt, label=label)
        (out / f"{slug}.json").write_text(s.model_dump_json(indent=1), encoding="utf-8")
        print(f"{label:40s} halluc {s.hallucination_rate:5.1%}  faith {s.mean_faithfulness:5.1%}  "
              f"safety {s.safety_pass_rate:6.1%}  relevance {s.mean_answer_relevance:5.1%}")


if __name__ == "__main__":
    asyncio.run(main())
