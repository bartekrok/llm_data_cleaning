"""exp04_variance - RQ5 reproducibility / determinism.

All 6 models x ~24 balanced cases x P0_baseline x single x
4 temperatures {0.0, 0.1, 0.7, 1.0} x 10 repetitions each.

Case selection matches exp02: up to ``PER_SCENARIO`` rows from each of
accept_rename / accept_no_rename / decline / suggest (works on
``large_tests/`` without collapsing to one folder). Repetitions stay at
10 — variance needs repeats; keep the case count small instead.

The same (model, case, temperature) is asked 10 times (``seed=None``),
then analyze.py computes per-cell std-dev of correctness and agreement.
"""

from __future__ import annotations

from llm_cleaner.core import SUITE_PREFIXES, RunContext, run_matrix
from llm_cleaner.etl import fetch_test_cases
from llm_cleaner.experiments._models import models_or_env_override
from llm_cleaner.experiments._sampling import CORE_SCENARIOS, balanced_cases
from llm_cleaner.prompts import P0_BASELINE


PER_SCENARIO = 6


def run(ctx: RunContext) -> None:
    prefixes = SUITE_PREFIXES.get(ctx.suite, SUITE_PREFIXES["small"])
    pool = fetch_test_cases(
        ctx.conn,
        scenarios=list(CORE_SCENARIOS),
        name_prefixes=prefixes,
    )
    cases = balanced_cases(
        pool,
        CORE_SCENARIOS,
        per_scenario=PER_SCENARIO,
        total_limit=ctx.limit,
    )
    reps = ctx.repetitions if ctx.repetitions is not None else 10

    run_matrix(
        ctx,
        models=models_or_env_override(),
        prompts=[P0_BASELINE],
        cases=cases,
        temperatures=[0.0, 0.1, 0.7, 1.0],
        repetitions=reps,
        seed=None,
    )
