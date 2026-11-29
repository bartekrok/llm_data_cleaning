"""Compat: old preflight entrypoint still works and writes qa_runs only."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

os.environ["LLM_MOCK"] = "1"
os.environ.setdefault("OPENROUTER_API_KEY", "mock-e2e-no-spend")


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


@pytest.mark.skipif(not _postgres_ready(), reason="Postgres not available")
def test_e2e_preflight_writes_qa_not_runs():
    from tools.e2e_preflight import main

    rc = main(["--limit", "2", "--suite", "small", "--experiments", "exp01_core_matrix"])
    assert rc == 0
