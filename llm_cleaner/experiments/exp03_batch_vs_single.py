"""exp03_batch_vs_single - RQ3a context shape / order bias.

Same case pool as exp01 (accept_rename / accept_no_rename / decline /
suggest / mixed), batched by folder (shared scope). No single-mode
baseline — that is already exp01.

For each folder batch we run three conditions (P0, all 6 models):
  1. batch_ordered         — original input order + original scope order
  2. batch_input_shuffle1  — shuffled inputs + original scope
  3. batch_scope_shuffle1  — original inputs + shuffled scope list

Repetitions: 3 on ``--suite small``; 1 on large/all (budget). Override
with ``harness.py run --repetitions N``.
"""

from __future__ import annotations

from collections import defaultdict

from llm_cleaner.core import (
    RunContext,
    load_cases,
    run_batch_matrix,
    suite_repetitions,
)
from llm_cleaner.experiments._models import models_or_env_override
from llm_cleaner.prompts import P0_BASELINE


# Same scenarios as exp01_core_matrix for apple-to-apple case pools.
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

    # Group by parent folder (everything before ':<idx>') so each batch
    # shares one scope — same grouping rule as before, now over all
    # exp01 scenarios / large_tests domain folders.
    groups: dict[str, list] = defaultdict(list)
    for c in cases:
        key = c.test_name.rsplit(":", 1)[0]
        groups[key].append(c)

    batches = [(name, sorted(items, key=lambda c: c.test_name)) for name, items in groups.items()]

    run_batch_matrix(
        ctx,
        models=models_or_env_override(),
        prompts=[P0_BASELINE],
        batches=batches,
        temperatures=[0.1],
        repetitions=reps,
        input_shuffles=1,
        scope_shuffles=1,
        seed=42,
        mode_label="batch",
    )
