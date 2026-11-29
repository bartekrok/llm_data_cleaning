"""exp08_calibration - RQ5 confidence calibration (analyze-only).

Does **not** call any LLM. Reads existing ``exp01_core_matrix`` runs
(which already collect ``actual_confidence`` via P_with_confidence) and
writes reliability diagrams + ECE via ``analyze.py``.

Source selection:
  1. ``CALIBRATION_SOURCE_EXPERIMENT_ID`` env override, else
  2. most recent ``exp01_core_matrix`` experiment_id in the results table
     (``runs`` for thesis, ``qa_runs`` during QA).

Output directory: ``CALIBRATION_OUT`` env or ``reports/exp08_calibration``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from llm_cleaner.analyze import analyze_experiment
from llm_cleaner.core import RunContext

SOURCE_EXPERIMENT_NAME = "exp01_core_matrix"


def _latest_exp01_id(conn, *, table: str) -> Optional[str]:
    if table not in ("runs", "qa_runs"):
        raise ValueError(f"Unknown table {table!r}")
    sql = f"""
        SELECT experiment_id
        FROM {table}
        WHERE experiment_name = %s
        ORDER BY ts DESC
        LIMIT 1
    """
    with conn.cursor() as cur:
        cur.execute(sql, (SOURCE_EXPERIMENT_NAME,))
        row = cur.fetchone()
    return row[0] if row else None


def run(ctx: RunContext) -> None:
    table = ctx.results_table
    source_id = os.getenv("CALIBRATION_SOURCE_EXPERIMENT_ID") or _latest_exp01_id(
        ctx.conn, table=table
    )
    if not source_id:
        raise RuntimeError(
            "exp08_calibration is analyze-only and needs prior exp01_core_matrix "
            f"rows in `{table}`. Run exp01 first, or set "
            "CALIBRATION_SOURCE_EXPERIMENT_ID=<uuid>."
        )

    out_root = Path(os.getenv("CALIBRATION_OUT", "reports/exp08_calibration"))
    out_root.mkdir(parents=True, exist_ok=True)
    ctx.log(
        f"[exp08_calibration] analyzing source experiment_id={source_id} "
        f"from table={table} → {out_root}"
    )
    analyze_experiment(
        experiment_id=source_id,
        experiment_name=None,
        out_dir=out_root,
        table=table,
    )
    # Point readers at the analyze subfolder naming convention.
    ctx.log(
        f"[exp08_calibration] done. Artifacts under {out_root / source_id} "
        "(reliability_*.png, reliability_bins.csv when confidence present)."
    )
