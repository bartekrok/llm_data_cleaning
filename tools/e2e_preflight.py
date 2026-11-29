#!/usr/bin/env python3
"""Zero-cost end-to-end preflight (compat wrapper).

Delegates to ``llm_cleaner.qa.run_qa_session`` so results land in
``qa_sessions`` / ``qa_runs`` — never the thesis ``runs`` table.

    python tools/e2e_preflight.py
    python harness.py qa --model-mode mock
    pytest tests/e2e/test_experiment_qa.py -q
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["LLM_MOCK"] = "1"
os.environ.setdefault("OPENROUTER_API_KEY", "mock-e2e-no-spend")

from dotenv import load_dotenv

load_dotenv(ROOT / ".env", override=False)

from llm_cleaner.experiments import EXPERIMENT_NAMES
from llm_cleaner.qa import run_qa_session


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--suite", default="small", choices=("small", "large", "all"))
    parser.add_argument("--skip-seed", action="store_true")
    parser.add_argument("--keep-runs", action="store_true", help="Ignored (qa_runs append-only)")
    parser.add_argument("--experiments", default=None)
    parser.add_argument("--out", default="reports/e2e_preflight", help="Ignored (compat)")
    args = parser.parse_args(argv)

    experiments = None
    if args.experiments:
        experiments = [n.strip() for n in args.experiments.split(",") if n.strip()]
        unknown = [n for n in experiments if n not in EXPERIMENT_NAMES]
        if unknown:
            print(f"Unknown experiments: {unknown}", file=sys.stderr)
            return 2

    print("=== e2e preflight → qa_runs (LLM_MOCK=1) ===")
    try:
        result = run_qa_session(
            experiments=experiments,
            limit=args.limit,
            suite=args.suite,
            trigger_source="e2e_preflight",
            model_mode="mock",
            reseed=not args.skip_seed,
            fail_on_drift=True,
        )
    except Exception as e:
        print(f"FAIL: {e}", file=sys.stderr)
        print(
            "Start Postgres (docker compose up -d postgres) and set POSTGRES_* in .env.",
            file=sys.stderr,
        )
        return 2

    print(f"qa_session_id={result.session_id}")
    for w in result.drift_warnings:
        print(f"DRIFT: {w}")
    for r in result.results:
        mark = "OK" if r.ok else "FAIL"
        print(f"  [{mark}] {r.name} rows={r.stats.get('n', 0)}")
        for f in r.failures:
            print(f"       - {f}")

    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
