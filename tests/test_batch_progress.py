"""Batch runs must print per-call progress, not only the opening plan line."""

from __future__ import annotations

from typing import Any, Optional, Sequence

from llm_cleaner.clients.base import CleanResult
from llm_cleaner.core import RunContext, run_batch_matrix
from llm_cleaner.etl import TestCaseRow as CaseRow
from llm_cleaner.prompts import P0_BASELINE


class _FakeBatchCleaner:
    name = "fake/batch"

    def clean_batch(
        self,
        values: Sequence[str],
        scope: Sequence[str],
        *,
        prompt_variant: str,
        prompt_messages: Optional[list[dict[str, Any]]] = None,
        response_format: Optional[dict[str, Any]] = None,
        temperature: float = 0.1,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> list[CleanResult]:
        return [
            CleanResult(state="acceptance", value=value, message="ok")
            for value in values
        ]


def _case(name: str, value: str) -> CaseRow:
    return CaseRow(
        id=1,
        test_name=name,
        scenario="accept_rename",
        raw_value=value,
        scope=["Red", "Blue"],
        expected_state="acceptance",
        expected_value=value,
    )


def test_batch_matrix_logs_start_and_finish_for_each_call(capsys):
    ctx = RunContext(
        experiment_id="test-exp",
        experiment_name="exp03_batch_vs_single",
        conn=None,
        dry_run=True,
        verbose=True,
    )
    ctx.cleaner_cache["fake/batch"] = _FakeBatchCleaner()

    batches = [
        ("large_tests/colors", [_case("large_tests/colors:0", "Red")]),
        ("large_tests/cities", [_case("large_tests/cities:0", "Blue")]),
    ]
    rows = run_batch_matrix(
        ctx,
        models=["fake/batch"],
        prompts=[P0_BASELINE],
        batches=batches,
        temperatures=[0.1],
        repetitions=1,
        input_shuffles=1,
        scope_shuffles=0,
    )

    assert rows == 0  # dry_run skips inserts
    out = capsys.readouterr().out
    assert "=> 4 planned API calls" in out
    assert "[1/4] starting" in out
    assert "batch=large_tests/colors" in out
    assert "[1/4] done" in out
    assert "[4/4] starting" in out
    assert "[4/4] done" in out
    assert "ok=1/1" in out
