"""exp06_scope_scaling - RQ3b context shape.

All 6 models x scope_scaling fixtures (scopes 100/150/200/250, 100 shared
inputs each) x P0_baseline x single.

Each scope-size folder shares the same anchor inputs and nested scopes
(countries_100 ⊂ … ⊂ countries_250), so acceptance golds stay valid as
scope grows. ``analyze.py`` draws the accuracy-vs-scope-size curve.

Repetitions: 1 on large/all (budget); 3 on ``--suite small``.
Override with ``harness.py run --repetitions N``.
"""

from __future__ import annotations

from llm_cleaner.core import RunContext, load_cases, run_matrix, suite_repetitions
from llm_cleaner.experiments._models import models_or_env_override
from llm_cleaner.prompts import P0_BASELINE

# Nested scope sizes under tests_data/scope_scaling/countries_{n}/
SCOPE_SIZES = (100, 150, 200, 250)
INPUT_COUNT = 100


def run(ctx: RunContext) -> None:
    # Scope-scaling cases live only under tests_data/; pin the prefix so
    # --suite large (the default) still finds them.
    cases = load_cases(
        ctx,
        scenarios=["scope_scaling"],
        name_prefixes=("tests_data/",),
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
