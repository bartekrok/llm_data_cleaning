"""exp02_prompt_ablation - RQ2 prompt vs model.

All 6 models x ~24 representative cases x all 5 prompts x single.

Case selection: take up to ``PER_SCENARIO`` cases from each not-mixed
scenario (accept_rename / accept_no_rename / decline / suggest) so the
prompt comparison is balanced across decision types — not a flat
``cases[:24]`` slice (which collapses to one scenario under large_tests/).

Repetitions: 3 on ``--suite small``; 1 on large/all (budget). Override
with ``harness.py run --repetitions N``. ``--limit N`` caps the total
and spreads N as evenly as possible across the four scenarios.
"""

from __future__ import annotations

from llm_cleaner.core import (
    SUITE_PREFIXES,
    RunContext,
    run_matrix,
    suite_repetitions,
)
from llm_cleaner.etl import fetch_test_cases
from llm_cleaner.experiments._models import models_or_env_override
from llm_cleaner.experiments._sampling import CORE_SCENARIOS, balanced_cases
from llm_cleaner.prompts import (
    P0_BASELINE,
    P1_FEW_SHOT,
    P2_COT,
    P3_STRICT_SCHEMA,
    P4_MINIMAL,
)


# Re-export names used by QA contracts / callers.
REPRESENTATIVE_SCENARIOS = CORE_SCENARIOS
PER_SCENARIO = 6


def run(ctx: RunContext) -> None:
    # Fetch the full scenario pool without ctx.limit truncating first
    # (a flat [:N] would again bias toward whichever scenario has the
    # lowest DB ids — decline on large_tests/).
    prefixes = SUITE_PREFIXES.get(ctx.suite, SUITE_PREFIXES["small"])
    pool = fetch_test_cases(
        ctx.conn,
        scenarios=list(REPRESENTATIVE_SCENARIOS),
        name_prefixes=prefixes,
    )
    cases = balanced_cases(
        pool,
        REPRESENTATIVE_SCENARIOS,
        per_scenario=PER_SCENARIO,
        total_limit=ctx.limit,
    )
    reps = ctx.repetitions if ctx.repetitions is not None else suite_repetitions(ctx.suite)
    run_matrix(
        ctx,
        models=models_or_env_override(),
        prompts=[P0_BASELINE, P1_FEW_SHOT, P2_COT, P3_STRICT_SCHEMA, P4_MINIMAL],
        cases=cases,
        temperatures=[0.1],
        repetitions=reps,
    )
