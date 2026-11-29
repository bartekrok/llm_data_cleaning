"""exp07_baselines - RQ4 non-LLM comparison.

Same case pool as ``exp01_core_matrix`` (accept_rename / accept_no_rename /
decline / suggest / mixed) so LLM vs local baselines are apple-to-apple.
Default suite is large → ``large_tests/``.

Runs rapidfuzz + sentence-transformers only (no OpenRouter). Single
repetition — they are deterministic.
"""

from __future__ import annotations

from llm_cleaner.core import BASELINE_EMBED, BASELINE_FUZZY, RunContext, load_cases, run_matrix
from llm_cleaner.prompts import P0_BASELINE


# Keep in lockstep with exp01_core_matrix.SCENARIOS.
SCENARIOS = (
    "accept_rename",
    "accept_no_rename",
    "decline",
    "suggest",
    "mixed",
)


def run(ctx: RunContext) -> None:
    cases = load_cases(ctx, scenarios=SCENARIOS)
    reps = ctx.repetitions if ctx.repetitions is not None else 1
    run_matrix(
        ctx,
        models=[BASELINE_FUZZY, BASELINE_EMBED],
        prompts=[P0_BASELINE],  # ignored by baselines but the runner expects a value
        cases=cases,
        temperatures=[0.0],
        repetitions=reps,
    )
