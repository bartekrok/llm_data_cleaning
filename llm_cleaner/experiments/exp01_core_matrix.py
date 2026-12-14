"""exp01_core_matrix - RQ1 headline numbers (+ confidence for RQ5).

All 6 models x standard test cases x P_with_confidence x single.

Uses the confidence-augmented prompt so every core-matrix decision also
carries a [0, 1] confidence. ``exp08_calibration`` is analyze-only over
these rows (reliability diagram / ECE) — no second LLM pass.

Default suite is ``large`` (representative ``large_tests/``). Repetitions: 1 on large/all
(budget); 3 on ``--suite small`` (variance for heatmaps).
Override with ``harness.py run --repetitions N``.
"""

from __future__ import annotations

from llm_cleaner.core import RunContext, load_cases, run_matrix, suite_repetitions
from llm_cleaner.experiments._models import models_or_env_override
from llm_cleaner.prompts import P_WITH_CONFIDENCE


SCENARIOS = (
    "accept_rename",
    "accept_no_rename",
    "decline",
    "suggest",
    "mixed",
)


def run(ctx: RunContext) -> None:
    cases = load_cases(ctx, scenarios=SCENARIOS)
    reps = ctx.repetitions if ctx.repetitions is not None else suite_repetitions(ctx.suite)
    run_matrix(
        ctx,
        models=models_or_env_override(),
        prompts=[P_WITH_CONFIDENCE],
        cases=cases,
        temperatures=[0.1],
        repetitions=reps,
    )
