"""Shared experiment-runner machinery.

Every experiment is a function `run(ctx: RunContext) -> None`. Most
experiments just declare what to vary and call `run_matrix`. The
matrix runner does the iteration, calls the cleaner, classifies the
result, and inserts one row into `runs` per call.

Batch-mode experiments call `run_batch_matrix` instead - it groups
multiple raw values into a single API call and records one row per
input value, with `mode="batch_*"`.

Test cases are loaded from the DB via `etl.fetch_test_cases`. The
experiment specifies *which* cases to load by passing filters - the
runner does not pre-load everything.
"""

from __future__ import annotations

import os
import random
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence

from llm_cleaner.clients.base import Cleaner, CleanResult
from llm_cleaner.clients.fuzzy import FuzzyCleaner
from llm_cleaner.clients.embedding import EmbeddingCleaner
from llm_cleaner.clients.openrouter import OpenRouterCleaner
from llm_cleaner.etl import (
    TestCaseRow,
    classify_failure,
    connect,
    fetch_test_cases,
    insert_run,
)
from llm_cleaner.prompts import (
    P0_BASELINE,
    P_WITH_CONFIDENCE,
    build_batch,
    build_single,
)


BASELINE_FUZZY = "baseline/fuzzy"
BASELINE_EMBED = "baseline/embedding"
BASELINE_NAMES = (BASELINE_FUZZY, BASELINE_EMBED)

# Path prefixes for --suite. Only large_tests/ remains (representative corpus).
# "small" is kept as an alias so older CLI invocations still resolve; use
# --limit for cheap smoke runs.
SUITE_PREFIXES: dict[str, Optional[tuple[str, ...]]] = {
    "small": ("large_tests/",),
    "large": ("large_tests/",),
    "all": ("large_tests/",),
}


def suite_repetitions(suite: str, *, small: int = 3, large: int = 1) -> int:
    """Budget-safe defaults: 3 reps on ``small`` (smoke/variance), 1 on large/all.

    Large suite is ~9–10k cases; 3 reps x 6 models can blow a ~$100 thesis budget
    if the expensive reasoner dominates. Override via ``RunContext.repetitions``.
    """
    if suite in ("large", "all"):
        return large
    return small


@dataclass
class RunContext:
    experiment_id: str
    experiment_name: str
    conn: Any
    limit: Optional[int] = None
    dry_run: bool = False
    verbose: bool = True
    suite: str = "large"
    repetitions: Optional[int] = None  # CLI override; None → experiment default
    # Persist thesis results to `runs`, or CI/QA smoke to `qa_runs`.
    results_table: str = "runs"
    qa_session_id: Optional[str] = None
    cleaner_cache: dict[str, Cleaner] = field(default_factory=dict)

    def get_cleaner(self, model_id: str) -> Cleaner:
        if model_id in self.cleaner_cache:
            return self.cleaner_cache[model_id]
        if model_id == BASELINE_FUZZY:
            cleaner: Cleaner = FuzzyCleaner()
        elif model_id == BASELINE_EMBED:
            from llm_cleaner.clients.mock_llm import mock_mode_enabled, MockEmbeddingCleaner

            if mock_mode_enabled():
                cleaner = MockEmbeddingCleaner()
            else:
                cleaner = EmbeddingCleaner()
        else:
            from llm_cleaner.clients.mock_llm import mock_mode_enabled, MockOpenRouterCleaner

            if mock_mode_enabled():
                cleaner = MockOpenRouterCleaner(model_id)
            else:
                cleaner = OpenRouterCleaner(model_id=model_id)
        self.cleaner_cache[model_id] = cleaner
        return cleaner

    def log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)


def _truncate(cases: Sequence[TestCaseRow], limit: Optional[int]) -> list[TestCaseRow]:
    if limit is None or limit <= 0:
        return list(cases)
    return list(cases)[:limit]


def _commit_safely(ctx: RunContext) -> None:
    if ctx.dry_run:
        return
    try:
        ctx.conn.commit()
    except Exception as e:  # pragma: no cover
        ctx.log(f"  WARN: commit failed: {e}")


def run_matrix(
    ctx: RunContext,
    *,
    models: Sequence[str],
    prompts: Sequence[str],
    cases: Sequence[TestCaseRow],
    temperatures: Sequence[float] = (0.1,),
    repetitions: int = 3,
    seed: Optional[int] = None,
    sleep_between_calls: float = 0.0,
    prompt_variant_label: Optional[Callable[[str, float], str]] = None,
) -> int:
    """Iterate (model, case, prompt, temperature, repetition) and persist each call.

    Returns the number of rows inserted.
    """
    cases = _truncate(cases, ctx.limit)
    total_planned = len(models) * len(cases) * len(prompts) * len(temperatures) * repetitions
    ctx.log(
        f"[{ctx.experiment_name}] run_matrix: models={len(models)} cases={len(cases)} "
        f"prompts={len(prompts)} temps={len(temperatures)} reps={repetitions} "
        f"=> {total_planned} planned API calls"
    )

    rows_inserted = 0
    counter = 0
    t_start = time.perf_counter()

    for model_id in models:
        cleaner = ctx.get_cleaner(model_id)
        for prompt_variant in prompts:
            for temperature in temperatures:
                effective_variant = (
                    prompt_variant_label(prompt_variant, temperature)
                    if prompt_variant_label
                    else prompt_variant
                )
                for case in cases:
                    for rep in range(repetitions):
                        counter += 1
                        messages, response_format = build_single(
                            prompt_variant, case.raw_value, case.scope
                        )
                        try:
                            result = cleaner.clean(
                                value=case.raw_value,
                                scope=case.scope,
                                prompt_variant=prompt_variant,
                                prompt_messages=messages,
                                response_format=response_format,
                                temperature=temperature,
                                seed=seed,
                            )
                        except Exception as e:  # pragma: no cover - safety net
                            result = CleanResult(
                                state=None,
                                value=None,
                                message=str(e),
                                failure_mode="api_error",
                                parse_error=type(e).__name__,
                                provider=None,
                                response_format_used=None,
                                seed=seed,
                                raw_response={"exception": repr(e)},
                            )

                        is_correct, failure_mode = classify_failure(
                            actual_state=result.state,
                            actual_value=result.value,
                            expected_state=case.expected_state,
                            expected_value=case.expected_value,
                            scope=case.scope,
                            pre_existing_failure=result.failure_mode,
                        )

                        if not ctx.dry_run:
                            insert_run(
                                ctx.conn,
                                experiment_id=ctx.experiment_id,
                                experiment_name=ctx.experiment_name,
                                model_name=model_id,
                                prompt_variant=effective_variant,
                                mode="single",
                                temperature=temperature,
                                repetition_idx=rep,
                                test_case=case,
                                result=result,
                                is_correct=is_correct,
                                failure_mode=failure_mode,
                                suite=ctx.suite,
                                table=ctx.results_table,
                                qa_session_id=ctx.qa_session_id,
                            )
                            rows_inserted += 1
                            if rows_inserted % 25 == 0:
                                _commit_safely(ctx)

                        if ctx.verbose and counter % 10 == 0:
                            elapsed = time.perf_counter() - t_start
                            ctx.log(
                                f"  [{counter}/{total_planned}] model={model_id} "
                                f"case={case.test_name} prompt={effective_variant} "
                                f"T={temperature} rep={rep} ok={is_correct} "
                                f"({elapsed:.1f}s elapsed)"
                            )

                        if sleep_between_calls > 0:
                            time.sleep(sleep_between_calls)

    _commit_safely(ctx)
    ctx.log(
        f"[{ctx.experiment_name}] run_matrix done: {rows_inserted} rows inserted "
        f"in {time.perf_counter() - t_start:.1f}s"
    )
    return rows_inserted


def run_batch_matrix(
    ctx: RunContext,
    *,
    models: Sequence[str],
    prompts: Sequence[str],
    batches: Sequence[tuple[str, Sequence[TestCaseRow]]],
    temperatures: Sequence[float] = (0.1,),
    repetitions: int = 3,
    input_shuffles: int = 0,
    scope_shuffles: int = 0,
    seed: Optional[int] = None,
    sleep_between_calls: float = 0.0,
    mode_label: str = "batch",
) -> int:
    """Run batch-mode experiments.

    `batches` is a list of (batch_name, cases) tuples. All cases in a
    batch share the same scope (use the scope of the first case). For
    each batch we send one API call containing all raw values and
    record one row per case.

    Conditions (always include ordered once):
      - ``{mode}_ordered``: original input order + original scope order
      - ``{mode}_input_shuffleK`` (K=1..input_shuffles): shuffled inputs,
        fixed scope
      - ``{mode}_scope_shuffleK`` (K=1..scope_shuffles): fixed inputs,
        shuffled scope list in the system prompt
    """
    conditions_per_batch = 1 + max(0, input_shuffles) + max(0, scope_shuffles)
    total_calls = (
        len(models)
        * len(prompts)
        * len(temperatures)
        * repetitions
        * len(batches)
        * conditions_per_batch
    )
    ctx.log(
        f"[{ctx.experiment_name}] run_batch_matrix: models={len(models)} batches={len(batches)} "
        f"prompts={len(prompts)} temps={len(temperatures)} reps={repetitions} "
        f"input_shuffles={input_shuffles} scope_shuffles={scope_shuffles} "
        f"=> {total_calls} planned API calls"
    )

    rows_inserted = 0
    calls_done = 0
    t_start = time.perf_counter()
    rng = random.Random(seed if seed is not None else 0xC0FFEE)

    # Build the list of (mode, shuffle_inputs?, shuffle_scope?) specs once.
    condition_specs: list[tuple[str, bool, bool]] = [
        (f"{mode_label}_ordered", False, False),
    ]
    for k in range(1, max(0, input_shuffles) + 1):
        condition_specs.append((f"{mode_label}_input_shuffle{k}", True, False))
    for k in range(1, max(0, scope_shuffles) + 1):
        condition_specs.append((f"{mode_label}_scope_shuffle{k}", False, True))

    for model_id in models:
        cleaner = ctx.get_cleaner(model_id)
        for prompt_variant in prompts:
            for temperature in temperatures:
                for mode, shuffle_inputs, shuffle_scope in condition_specs:
                    for batch_name, cases in batches:
                        if not cases:
                            continue

                        ordered_cases = list(cases)
                        if shuffle_inputs:
                            rng.shuffle(ordered_cases)

                        scope = list(cases[0].scope)
                        if shuffle_scope:
                            rng.shuffle(scope)

                        values = [c.raw_value for c in ordered_cases]

                        for rep in range(repetitions):
                            calls_done += 1
                            messages, response_format = build_batch(
                                prompt_variant, values, scope
                            )
                            ctx.log(
                                f"  [{calls_done}/{total_calls}] starting "
                                f"model={model_id} mode={mode} batch={batch_name} "
                                f"rows={len(ordered_cases)} prompt={prompt_variant} "
                                f"T={temperature} rep={rep} "
                                f"({time.perf_counter() - t_start:.1f}s elapsed)"
                            )
                            t_call = time.perf_counter()
                            try:
                                results = cleaner.clean_batch(
                                    values=values,
                                    scope=scope,
                                    prompt_variant=prompt_variant,
                                    prompt_messages=messages,
                                    response_format=response_format,
                                    temperature=temperature,
                                    seed=seed,
                                )
                            except Exception as e:  # pragma: no cover
                                results = [
                                    CleanResult(
                                        state=None,
                                        value=None,
                                        message=str(e),
                                        failure_mode="api_error",
                                        parse_error=type(e).__name__,
                                        raw_response={"exception": repr(e)},
                                    )
                                    for _ in values
                                ]

                            if len(results) != len(ordered_cases):
                                # pad or truncate so we always get one row per case
                                if len(results) < len(ordered_cases):
                                    results = list(results) + [
                                        CleanResult(
                                            state=None,
                                            value=None,
                                            message="missing batch element",
                                            failure_mode="parse_error",
                                        )
                                        for _ in range(len(ordered_cases) - len(results))
                                    ]
                                else:
                                    results = list(results[: len(ordered_cases)])

                            batch_ok = 0
                            batch_failures: dict[str, int] = {}
                            for case, result in zip(ordered_cases, results):
                                is_correct, failure_mode = classify_failure(
                                    actual_state=result.state,
                                    actual_value=result.value,
                                    expected_state=case.expected_state,
                                    expected_value=case.expected_value,
                                    scope=case.scope,
                                    pre_existing_failure=result.failure_mode,
                                )
                                if is_correct:
                                    batch_ok += 1
                                elif failure_mode:
                                    batch_failures[failure_mode] = (
                                        batch_failures.get(failure_mode, 0) + 1
                                    )

                                if not ctx.dry_run:
                                    insert_run(
                                        ctx.conn,
                                        experiment_id=ctx.experiment_id,
                                        experiment_name=ctx.experiment_name,
                                        model_name=model_id,
                                        prompt_variant=prompt_variant,
                                        mode=mode,
                                        temperature=temperature,
                                        repetition_idx=rep,
                                        test_case=case,
                                        result=result,
                                        is_correct=is_correct,
                                        failure_mode=failure_mode,
                                        scope_size=len(scope),
                                        suite=ctx.suite,
                                        table=ctx.results_table,
                                        qa_session_id=ctx.qa_session_id,
                                    )
                                    rows_inserted += 1
                            if rows_inserted % 25 == 0:
                                _commit_safely(ctx)

                            failure_bits = ",".join(
                                f"{name}:{count}"
                                for name, count in sorted(batch_failures.items())
                            ) or "none"
                            ctx.log(
                                f"  [{calls_done}/{total_calls}] done "
                                f"mode={mode} batch={batch_name} "
                                f"ok={batch_ok}/{len(ordered_cases)} "
                                f"failures={failure_bits} "
                                f"({time.perf_counter() - t_call:.1f}s this call, "
                                f"{time.perf_counter() - t_start:.1f}s elapsed)"
                            )

                            if sleep_between_calls > 0:
                                time.sleep(sleep_between_calls)
    _commit_safely(ctx)
    ctx.log(
        f"[{ctx.experiment_name}] run_batch_matrix done: {rows_inserted} rows inserted "
        f"in {time.perf_counter() - t_start:.1f}s"
    )
    return rows_inserted


def load_cases(
    ctx: RunContext,
    *,
    scenarios: Optional[Sequence[str]] = None,
    name_prefixes: Optional[Sequence[str]] = None,
    name_in: Optional[Sequence[str]] = None,
) -> list[TestCaseRow]:
    """Convenience: read test cases from the DB and apply ctx.limit.

    When `name_prefixes` is omitted, filters by `ctx.suite` so default runs
    use `large_tests/` (representative corpus). ``small`` / ``all`` alias the
    same tree; use ``--limit`` for cheap smoke runs.
    """
    prefixes: Optional[Sequence[str]] = name_prefixes
    if prefixes is None:
        suite_prefixes = SUITE_PREFIXES.get(ctx.suite, SUITE_PREFIXES["large"])
        prefixes = suite_prefixes
    cases = fetch_test_cases(
        ctx.conn,
        scenarios=scenarios,
        name_prefixes=prefixes,
        name_in=name_in,
    )
    return _truncate(cases, ctx.limit)


@contextmanager
def make_context(
    experiment_name: str,
    *,
    limit: Optional[int] = None,
    dry_run: bool = False,
    suite: str = "large",
    repetitions: Optional[int] = None,
    results_table: str = "runs",
    qa_session_id: Optional[str] = None,
) -> Iterator[RunContext]:
    if suite not in SUITE_PREFIXES:
        raise ValueError(f"Unknown suite {suite!r}; choose from {sorted(SUITE_PREFIXES)}")
    if repetitions is not None and repetitions < 1:
        raise ValueError(f"repetitions must be >= 1, got {repetitions}")
    if results_table not in ("runs", "qa_runs"):
        raise ValueError(f"results_table must be 'runs' or 'qa_runs', got {results_table!r}")
    if results_table == "qa_runs" and not qa_session_id:
        raise ValueError("qa_session_id is required when results_table='qa_runs'")
    experiment_id = str(uuid.uuid4())
    with connect() as conn:
        ctx = RunContext(
            experiment_id=experiment_id,
            experiment_name=experiment_name,
            conn=conn,
            limit=limit,
            dry_run=dry_run,
            suite=suite,
            repetitions=repetitions,
            results_table=results_table,
            qa_session_id=qa_session_id,
        )
        ctx.log(f"=== Experiment {experiment_name} ({experiment_id}) suite={suite} ===")
        yield ctx
        ctx.log(f"=== Done. experiment_id={experiment_id} ===")
