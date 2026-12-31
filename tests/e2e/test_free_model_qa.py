"""Optional live cheap-model QA (paid OpenRouter model).

Skipped unless:
  - Postgres is up
  - OPENROUTER_API_KEY is set
  - RUN_FREE_MODEL_QA=1 or RUN_CHEAP_MODEL_QA=1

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


def _live_qa_enabled() -> bool:
    flag = (
        os.getenv("RUN_CHEAP_MODEL_QA", "") or os.getenv("RUN_FREE_MODEL_QA", "")
    ).lower()
    return bool(os.getenv("OPENROUTER_API_KEY")) and flag in {"1", "true", "yes"}


pytestmark = [
    pytest.mark.skipif(not _postgres_ready(), reason="Postgres not available"),
    pytest.mark.skipif(
        not _live_qa_enabled(),
        reason="Set RUN_CHEAP_MODEL_QA=1 and OPENROUTER_API_KEY to enable cheap-model QA",
    ),
]


def test_free_model_qa_per_experiment():
    from llm_cleaner.qa import QA_CHEAP_MODEL, run_qa_session
    from llm_cleaner.qa.runner import FREE_MODEL_SKIP

    # Clear mock flag if a previous test set it.
    os.environ.pop("LLM_MOCK", None)
    os.environ["LLM_MODELS"] = QA_CHEAP_MODEL

    result = run_qa_session(
        limit=1,
        suite="small",
        trigger_source="ci_cheap_model",
        model_mode="cheap_model",
        reseed=False,
        fail_on_drift=True,
    )
    assert result.ok, (
        "Cheap-model QA failed:\n"
        + "\n".join(
            [f"DRIFT: {w}" for w in result.drift_warnings]
            + [f"{r.name}: {r.failures}" for r in result.results if not r.ok]
        )
    )
    ran = {r.name for r in result.results}
    assert not (ran & FREE_MODEL_SKIP), f"cheap-model QA should skip {FREE_MODEL_SKIP}"
    assert ran, "expected at least one experiment in cheap-model QA"
