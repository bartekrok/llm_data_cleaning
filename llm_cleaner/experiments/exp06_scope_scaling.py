"""exp06_scope_scaling - RQ3b context shape.

All 6 models x scope_scaling fixtures (scopes 100/150/200/250, 100 shared
inputs each) x P0_baseline x single.

Each scope-size folder shares the same anchor inputs and nested scopes
(cities_100 ⊂ … ⊂ cities_250), so acceptance golds stay valid as
scope grows. Built from the GeoNames city pool by ``generate_data.py``.
``analyze.py`` draws the accuracy-vs-scope-size curve.

Repetitions: 1 on large/all (budget); 3 on ``--suite small``.
Override with ``harness.py run --repetitions N``.
"""

from __future__ import annotations

from llm_cleaner.core import RunContext, load_cases, run_matrix, suite_repetitions
from llm_cleaner.experiments._models import models_or_env_override
from llm_cleaner.prompts import P0_BASELINE

# Nested scope sizes under large_tests/scope_scaling/cities_{n}/
SCOPE_SIZES = (100, 150, 200, 250)
INPUT_COUNT = 100


def run(ctx: RunContext) -> None:
    cases = load_cases(
        ctx,
        scenarios=["scope_scaling"],
        name_prefixes=("large_tests/",),
    )
    reps = ctx.repetitions if ctx.repetitions is not None else suite_repetitions(ctx.suite)
    run_matrix(
        ctx,
        models=models_or_env_override(),
        prompts=[P0_BASELINE],
        cases=cases,
        temperatures=[0.1],
        repetitions=reps,
    )
