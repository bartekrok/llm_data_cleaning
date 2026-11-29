"""Optional live free-model QA (OpenRouter ``:free`` model).

Skipped unless:
  - Postgres is up
  - OPENROUTER_API_KEY is set
  - RUN_FREE_MODEL_QA=1 (explicit opt-in; CI free-model job sets this)

Writes to ``qa_sessions`` / ``qa_runs`` only — never ``runs``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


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


def _free_model_enabled() -> bool:
    return bool(os.getenv("OPENROUTER_API_KEY")) and os.getenv("RUN_FREE_MODEL_QA", "").lower() in {
        "1",
        "true",
        "yes",
    }


pytestmark = [
    pytest.mark.skipif(not _postgres_ready(), reason="Postgres not available"),
    pytest.mark.skipif(
        not _free_model_enabled(),
        reason="Set RUN_FREE_MODEL_QA=1 and OPENROUTER_API_KEY to enable free-model QA",
    ),
]


def test_free_model_qa_per_experiment():
    from llm_cleaner.qa import QA_FREE_MODEL, run_qa_session
    from llm_cleaner.qa.runner import FREE_MODEL_SKIP

    # Clear mock flag if a previous test set it.
    os.environ.pop("LLM_MOCK", None)
    os.environ["LLM_MODELS"] = QA_FREE_MODEL

    result = run_qa_session(
        limit=1,
        suite="small",
        trigger_source="ci_free_model",
        model_mode="free_model",
        reseed=False,
        fail_on_drift=True,
    )
    assert result.ok, (
        "Free-model QA failed:\n"
        + "\n".join(
            [f"DRIFT: {w}" for w in result.drift_warnings]
            + [f"{r.name}: {r.failures}" for r in result.results if not r.ok]
        )
    )
    ran = {r.name for r in result.results}
    assert not (ran & FREE_MODEL_SKIP), f"free-model QA should skip {FREE_MODEL_SKIP}"
    assert ran, "expected at least one experiment in free-model QA"
