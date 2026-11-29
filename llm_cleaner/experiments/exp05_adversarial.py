"""exp05_adversarial - RQ1 robustness.

All 6 models x the adversarial mini-suite (prompt injection, homoglyphs,
empty/emoji) x P0_baseline x single x 3 reps.
"""

from __future__ import annotations

from llm_cleaner.core import RunContext, load_cases, run_matrix
from llm_cleaner.experiments._models import models_or_env_override
from llm_cleaner.prompts import P0_BASELINE


def run(ctx: RunContext) -> None:
    # Adversarial cases live only under tests_data/; pin the prefix so
    # --suite large (the default) still finds them.
    cases = load_cases(
        ctx,
        scenarios=["adversarial"],
        name_prefixes=("tests_data/",),
    )
    reps = ctx.repetitions if ctx.repetitions is not None else 3
    run_matrix(
        ctx,
        models=models_or_env_override(),
        prompts=[P0_BASELINE],
        cases=cases,
        temperatures=[0.1],
        repetitions=reps,
    )
