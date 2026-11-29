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

from collections import defaultdict
from typing import Optional, Sequence

from llm_cleaner.core import (
    SUITE_PREFIXES,
    RunContext,
    run_matrix,
    suite_repetitions,
)
from llm_cleaner.etl import TestCaseRow, fetch_test_cases
from llm_cleaner.experiments._models import models_or_env_override
from llm_cleaner.prompts import (
    P0_BASELINE,
    P1_FEW_SHOT,
    P2_COT,
    P3_STRICT_SCHEMA,
    P4_MINIMAL,
)


REPRESENTATIVE_SCENARIOS = (
    "accept_rename",
    "accept_no_rename",
    "decline",
    "suggest",
)

PER_SCENARIO = 6


def balanced_cases(
    cases: Sequence[TestCaseRow],
    scenarios: Sequence[str] = REPRESENTATIVE_SCENARIOS,
    *,
    per_scenario: int = PER_SCENARIO,
    total_limit: Optional[int] = None,
) -> list[TestCaseRow]:
    """Take the first ``per_scenario`` rows of each scenario (by given order).

    When ``total_limit`` is set (``--limit``), distribute that many slots
    across ``scenarios`` as evenly as possible instead of using
    ``per_scenario``.
    """
    by_scenario: dict[str, list[TestCaseRow]] = defaultdict(list)
    for case in cases:
        if case.scenario in scenarios:
            by_scenario[case.scenario].append(case)

    if total_limit is not None and total_limit > 0:
        n = len(scenarios)
        base, rem = divmod(total_limit, n)
        quotas = {s: base + (1 if i < rem else 0) for i, s in enumerate(scenarios)}
    else:
        quotas = {s: per_scenario for s in scenarios}

    out: list[TestCaseRow] = []
    for scenario in scenarios:
        out.extend(by_scenario[scenario][: quotas[scenario]])
    return out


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
    cases = balanced_cases(pool, total_limit=ctx.limit)
    reps = ctx.repetitions if ctx.repetitions is not None else suite_repetitions(ctx.suite)
    run_matrix(
        ctx,
        models=models_or_env_override(),
        prompts=[P0_BASELINE, P1_FEW_SHOT, P2_COT, P3_STRICT_SCHEMA, P4_MINIMAL],
        cases=cases,
        temperatures=[0.1],
        repetitions=reps,
    )
