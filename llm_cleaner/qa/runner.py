"""Run per-experiment QA sessions; persist only to ``qa_sessions`` / ``qa_runs``."""

from __future__ import annotations

import os
import subprocess
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from llm_cleaner.core import make_context
from llm_cleaner.etl import (
    connect,
    ensure_schema,
    finish_qa_session,
    start_qa_session,
    upsert_test_case,
)
from llm_cleaner.experiments import EXPERIMENT_NAMES, get_experiment
from llm_cleaner.qa.contracts import (
    EXPERIMENT_CONTRACTS,
    QA_FREE_MODEL,
    assert_contract,
    contract_drift_warnings,
)
from llm_cleaner.seed import iter_test_cases

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = REPO_ROOT / "db" / "init" / "01_schema.sql"

# These experiments hardcode model IDs and ignore LLM_MODELS — skip in free-model QA.
FREE_MODEL_SKIP = frozenset(
    {
        "exp06_scope_scaling",
        "exp09_smoke",
    }
)


@dataclass
class ExperimentQaResult:
    name: str
    experiment_id: Optional[str]
    ok: bool
    failures: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class QaSessionResult:
    session_id: str
    ok: bool
    results: list[ExperimentQaResult]
    drift_warnings: list[str] = field(default_factory=list)


def _git_sha() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or None
    except Exception:
        return None


def prepare_db(*, reseed: bool = True) -> int:
    with connect() as conn:
        ensure_schema(conn, str(SCHEMA))
        conn.commit()
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM test_cases")
            n = cur.fetchone()[0]
    if reseed or n == 0:
        inserted = 0
        with connect() as conn:
            ensure_schema(conn, str(SCHEMA))
            for case in iter_test_cases(REPO_ROOT):
                if case.expected_state in (None, "unknown"):
                    continue
                upsert_test_case(conn, case)
                inserted += 1
            conn.commit()
        return inserted
    return int(n)


def _fetch_qa_stats(conn, experiment_id: str) -> dict[str, Any]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                COUNT(*) AS n,
                COUNT(*) FILTER (WHERE actual_confidence IS NOT NULL) AS n_with_conf,
                COUNT(*) FILTER (WHERE failure_mode = 'api_error') AS n_api_errors,
                ARRAY_AGG(DISTINCT model_name ORDER BY model_name) AS models,
                ARRAY_AGG(DISTINCT prompt_variant ORDER BY prompt_variant) AS prompts,
                ARRAY_AGG(DISTINCT mode ORDER BY mode) AS modes,
                ARRAY_AGG(DISTINCT temperature ORDER BY temperature) AS temps
            FROM qa_runs
            WHERE experiment_id = %s
            """,
            (experiment_id,),
        )
        row = cur.fetchone()
    return {
        "n": row[0],
        "n_with_conf": row[1],
        "n_api_errors": row[2],
        "models": set(row[3] or []),
        "prompts": set(row[4] or []),
        "modes": set(row[5] or []),
        "temps": {float(t) for t in (row[6] or [])},
    }


def run_one_experiment(
    name: str,
    *,
    session_id: str,
    limit: int,
    suite: str,
) -> ExperimentQaResult:
    from llm_cleaner.qa.contracts import EXPERIMENT_CONTRACTS

    fn = get_experiment(name)
    contract = EXPERIMENT_CONTRACTS.get(name)
    try:
        with make_context(
            name,
            limit=limit,
            dry_run=False,
            suite=suite,
            repetitions=1,
            results_table="qa_runs",
            qa_session_id=session_id,
        ) as ctx:
            ctx.verbose = False
            # Analyze-only experiments need a temp out dir and prior exp01 rows.
            if contract and contract.analyze_only:
                import tempfile

                tmp = tempfile.mkdtemp(prefix="qa_exp08_")
                os.environ["CALIBRATION_OUT"] = tmp
            fn(ctx)
            eid = ctx.experiment_id

        if contract and contract.analyze_only:
            out = Path(os.environ.get("CALIBRATION_OUT", "reports/exp08_calibration"))
            bins = list(out.rglob("reliability_bins.csv"))
            failures: list[str] = []
            if not bins:
                failures.append(
                    f"{name}: expected reliability_bins.csv under {out} "
                    "(did exp01 write confidence?)"
                )
            return ExperimentQaResult(
                name=name,
                experiment_id=eid,
                ok=not failures,
                failures=failures,
                stats={"n": 0, "analyze_only": True, "artifacts": [str(p) for p in bins]},
            )

        with connect() as conn:
            stats = _fetch_qa_stats(conn, eid)
        failures = assert_contract(
            name,
            modes=stats["modes"],
            prompts=stats["prompts"],
            models=stats["models"],
            temperatures=stats["temps"],
            n_rows=stats["n"],
            n_with_confidence=stats["n_with_conf"],
            n_api_errors=stats["n_api_errors"],
        )
        return ExperimentQaResult(
            name=name,
            experiment_id=eid,
            ok=not failures,
            failures=failures,
            stats=stats,
        )
    except Exception:
        return ExperimentQaResult(
            name=name,
            experiment_id=None,
            ok=False,
            failures=[f"{name}: crashed"],
            error=traceback.format_exc(),
        )


def run_qa_session(
    *,
    experiments: Optional[Sequence[str]] = None,
    limit: int = 2,
    suite: str = "small",
    trigger_source: str = "local",
    model_mode: str = "mock",
    reseed: bool = True,
    fail_on_drift: bool = True,
) -> QaSessionResult:
    """Execute QA for each experiment; write only to qa_* tables.

    ``model_mode``:
      - ``mock``: requires ``LLM_MOCK=1`` (CI default, $0)
      - ``free_model``: sets ``LLM_MODELS`` to ``QA_FREE_MODEL`` when unset
    """
    names = list(experiments) if experiments is not None else list(EXPERIMENT_NAMES)
    unknown = [n for n in names if n not in EXPERIMENT_NAMES]
    if unknown:
        raise ValueError(f"Unknown experiments: {unknown}")

    if model_mode == "mock":
        os.environ["LLM_MOCK"] = "1"
        os.environ.setdefault("OPENROUTER_API_KEY", "mock-qa-no-spend")
    elif model_mode == "free_model":
        os.environ.pop("LLM_MOCK", None)
        if not os.getenv("LLM_MODELS"):
            os.environ["LLM_MODELS"] = QA_FREE_MODEL
        if not os.getenv("OPENROUTER_API_KEY"):
            raise RuntimeError(
                "OPENROUTER_API_KEY required for free_model QA "
                f"(model={QA_FREE_MODEL})"
            )
        # Avoid accidental paid calls from experiments that ignore LLM_MODELS.
        names = [n for n in names if n not in FREE_MODEL_SKIP]
    else:
        raise ValueError(f"Unknown model_mode {model_mode!r}")

    prepare_db(reseed=reseed)
    drift = contract_drift_warnings(names)
    session_id = str(uuid.uuid4())

    with connect() as conn:
        start_qa_session(
            conn,
            session_id=session_id,
            trigger_source=trigger_source,
            model_mode=model_mode,
            suite=suite,
            case_limit=limit,
            git_sha=_git_sha(),
        )
        conn.commit()

    results: list[ExperimentQaResult] = []
    for name in names:
        results.append(
            run_one_experiment(name, session_id=session_id, limit=limit, suite=suite)
        )

    ok = all(r.ok for r in results) and not (fail_on_drift and drift)
    summary = {
        "experiments": [
            {
                "name": r.name,
                "ok": r.ok,
                "experiment_id": r.experiment_id,
                "n": r.stats.get("n"),
                "failures": r.failures,
            }
            for r in results
        ],
        "drift_warnings": drift,
        "model_mode": model_mode,
        "contracts": sorted(EXPERIMENT_CONTRACTS),
    }
    with connect() as conn:
        finish_qa_session(
            conn,
            session_id=session_id,
            status="passed" if ok else "failed",
            summary=summary,
        )
        conn.commit()

    return QaSessionResult(
        session_id=session_id,
        ok=ok,
        results=results,
        drift_warnings=drift,
    )
