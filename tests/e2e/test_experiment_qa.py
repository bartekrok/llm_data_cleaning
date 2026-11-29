"""Per-experiment QA on every PR (mock LLM, real Postgres → qa_runs).

Skipped when Postgres is unreachable so unit CI without a DB still passes.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

os.environ["LLM_MOCK"] = "1"
os.environ.setdefault("OPENROUTER_API_KEY", "mock-qa-no-spend")


def _postgres_ready() -> bool:
    try:
        from llm_cleaner.etl import connect

        with connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        return True
    except Exception:
        return False


@pytest.fixture(scope="module")
def qa_session_mock():
    if not _postgres_ready():
        pytest.skip("Postgres not available")
    from llm_cleaner.experiments import EXPERIMENT_NAMES
    from llm_cleaner.qa import run_qa_session

    result = run_qa_session(
        experiments=list(EXPERIMENT_NAMES),
        limit=2,
        suite="small",
        trigger_source="ci_mock",
        model_mode="mock",
        reseed=True,
        fail_on_drift=True,
    )
    return result


@pytest.mark.skipif(not _postgres_ready(), reason="Postgres not available")
def test_contract_source_matches_code():
    """Fail early if experiment source drifted from contracts without an update."""
    from llm_cleaner.qa import contract_drift_warnings

    warnings = contract_drift_warnings()
    assert not warnings, "Experiment contract drift:\n" + "\n\n".join(warnings)


@pytest.mark.skipif(not _postgres_ready(), reason="Postgres not available")
def test_all_experiments_qa_session_passes(qa_session_mock):
    assert qa_session_mock.ok, _format_failures(qa_session_mock)
    assert qa_session_mock.session_id


@pytest.mark.skipif(not _postgres_ready(), reason="Postgres not available")
@pytest.mark.parametrize(
    "name",
    [
        "exp01_core_matrix",
        "exp02_prompt_ablation",
        "exp03_batch_vs_single",
        "exp04_variance",
        "exp06_scope_scaling",
        "exp07_baselines",
        "exp08_calibration",
        "exp09_smoke",
    ],
)
def test_each_experiment_qa_ok(qa_session_mock, name: str):
    by_name = {r.name: r for r in qa_session_mock.results}
    assert name in by_name, f"{name} missing from QA session"
    result = by_name[name]
    assert result.ok, f"{name} failures: {result.failures}\n{result.error or ''}"
    if not result.stats.get("analyze_only"):
        assert result.stats.get("n", 0) > 0


@pytest.mark.skipif(not _postgres_ready(), reason="Postgres not available")
def test_qa_runs_isolated_from_thesis_runs(qa_session_mock):
    """QA must not pollute the thesis `runs` table."""
    from llm_cleaner.etl import connect

    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM qa_runs WHERE qa_session_id = %s",
                (qa_session_mock.session_id,),
            )
            n_qa = cur.fetchone()[0]
            cur.execute(
                """
                SELECT COUNT(*) FROM runs
                WHERE experiment_id = ANY(%s)
                """,
                ([r.experiment_id for r in qa_session_mock.results if r.experiment_id],),
            )
            n_thesis = cur.fetchone()[0]
    assert n_qa > 0
    assert n_thesis == 0


def _format_failures(session) -> str:
    parts = []
    for w in session.drift_warnings:
        parts.append(f"DRIFT: {w}")
    for r in session.results:
        if not r.ok:
            parts.append(f"{r.name}: {r.failures}")
            if r.error:
                parts.append(r.error)
    return "\n".join(parts) or "QA session failed"
