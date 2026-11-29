"""Shared case-sampling helpers for experiments that need a balanced slice."""

from __future__ import annotations

from collections import defaultdict
from typing import Optional, Sequence

from llm_cleaner.etl import TestCaseRow

CORE_SCENARIOS = (
    "accept_rename",
    "accept_no_rename",
    "decline",
    "suggest",
)


def balanced_cases(
    cases: Sequence[TestCaseRow],
    scenarios: Sequence[str] = CORE_SCENARIOS,
    *,
    per_scenario: int = 6,
    total_limit: Optional[int] = None,
) -> list[TestCaseRow]:
    """Take the first ``per_scenario`` rows of each scenario (stable order).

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
