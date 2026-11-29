"""harness.py - single entry point for the LLM-data-cleaning experiments.

Subcommands:
    seed         Walk tests data folders and upsert into the `test_cases` table.
    run          Execute one experiment by name (writes to the `runs` table).
    analyze      Compute metrics and write CSVs/PNGs for one experiment_id.
    list         List registered experiments and known scenarios.
    qa           Per-experiment QA → ``qa_sessions`` / ``qa_runs`` (not ``runs``).
    e2e          Alias for ``qa --model-mode mock`` (zero-cost preflight).

Examples:
    python harness.py seed
    python harness.py e2e                      # run before spending API budget
    python harness.py run --experiment exp09_smoke
    python harness.py run --experiment exp01_core_matrix --limit 10
    python harness.py run --experiment exp01_core_matrix --suite small
    python harness.py run --experiment exp07_baselines --suite small --limit 20
    python harness.py analyze --experiment-id <uuid> --out reports/
    python harness.py list
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

load_dotenv(REPO_ROOT / ".env")


def cmd_seed(args: argparse.Namespace) -> int:
    from llm_cleaner.etl import connect, ensure_schema, upsert_test_case
    from llm_cleaner.seed import iter_test_cases

    schema_path = REPO_ROOT / "db" / "init" / "01_schema.sql"
    inserted = 0
    skipped = 0
    needs_review: list[str] = []

    with connect() as conn:
        ensure_schema(conn, str(schema_path))
        for case in iter_test_cases(REPO_ROOT):
            if case.expected_state in (None, "unknown"):
                needs_review.append(f"{case.test_name} (no expected_state)")
                skipped += 1
                continue
            try:
                upsert_test_case(conn, case)
                inserted += 1
            except Exception as e:
                print(f"  ERROR upserting {case.test_name}: {e}", file=sys.stderr)
                skipped += 1
        conn.commit()

    print(f"Seeded {inserted} test cases ({skipped} skipped).")
    if needs_review:
        print("Cases needing review:")
        for n in needs_review:
            print(f"  - {n}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from llm_cleaner.core import make_context
    from llm_cleaner.experiments import get_experiment

    experiment_fn = get_experiment(args.experiment)
    with make_context(
        args.experiment,
        limit=args.limit,
        dry_run=args.dry_run,
        suite=args.suite,
        repetitions=args.repetitions,
    ) as ctx:
        experiment_fn(ctx)
        print(f"\nDone. experiment_id={ctx.experiment_id}")
        if not args.dry_run:
            print(
                f"Analyze with: python harness.py analyze --experiment-id {ctx.experiment_id} --out reports/"
            )
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    from llm_cleaner.analyze import analyze_experiment

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    analyze_experiment(
        experiment_id=args.experiment_id,
        experiment_name=args.experiment_name,
        out_dir=out_dir,
    )
    print(f"Wrote analysis to {out_dir}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    from llm_cleaner.experiments import EXPERIMENT_NAMES

    print("Registered experiments:")
    for name in EXPERIMENT_NAMES:
        print(f"  - {name}")

    print("\nKnown test-case scenarios:")
    for s in (
        "accept_rename",
        "accept_no_rename",
        "decline",
        "suggest",
        "mixed",
        "adversarial",
        "scope_scaling",
        "ambiguous",
    ):
        print(f"  - {s}")
    return 0


def cmd_qa(args: argparse.Namespace) -> int:
    """Run per-experiment QA; logs go to qa_runs only."""
    from llm_cleaner.qa import run_qa_session

    experiments = None
    if args.experiments:
        experiments = [n.strip() for n in args.experiments.split(",") if n.strip()]
    result = run_qa_session(
        experiments=experiments,
        limit=args.limit,
        suite=args.suite,
        trigger_source=args.trigger,
        model_mode=args.model_mode,
        reseed=not args.skip_seed,
        fail_on_drift=not args.allow_drift,
    )
    print(f"qa_session_id={result.session_id} status={'passed' if result.ok else 'failed'}")
    for w in result.drift_warnings:
        print(f"DRIFT: {w}")
    for r in result.results:
        mark = "OK" if r.ok else "FAIL"
        n = r.stats.get("n", 0)
        print(f"  [{mark}] {r.name} rows={n}")
        for f in r.failures:
            print(f"       - {f}")
        if r.error:
            print(r.error)
    return 0 if result.ok else 1


def cmd_e2e(args: argparse.Namespace) -> int:
    """Zero-cost mock QA (writes qa_runs, not thesis runs)."""
    args.model_mode = "mock"
    args.trigger = "e2e_mock"
    args.allow_drift = False
    return cmd_qa(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="harness.py", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_seed = sub.add_parser("seed", help="Seed the test_cases table from CSVs")
    p_seed.set_defaults(func=cmd_seed)

    p_run = sub.add_parser("run", help="Run a registered experiment")
    p_run.add_argument("--experiment", required=True, help="Experiment name, e.g. exp01_core_matrix")
    p_run.add_argument("--limit", type=int, default=None, help="Truncate test cases to N for dev runs")
    p_run.add_argument(
        "--suite",
        choices=("small", "large", "all"),
        default="large",
        help="Which test folders to include: large_tests/ (default), small curated, or all",
    )
    p_run.add_argument("--dry-run", action="store_true", help="Compute but do not insert runs")
    p_run.add_argument(
        "--repetitions",
        type=int,
        default=None,
        help="Override per-experiment repetition count (exp01 uses 1 on large/all by default)",
    )
    p_run.set_defaults(func=cmd_run)

    p_analyze = sub.add_parser("analyze", help="Analyze runs for an experiment_id")
    p_analyze.add_argument("--experiment-id", required=False, help="UUID from a previous run")
    p_analyze.add_argument("--experiment-name", required=False, help="Or aggregate by experiment_name")
    p_analyze.add_argument("--out", default="reports", help="Output directory for CSVs/PNGs")
    p_analyze.set_defaults(func=cmd_analyze)

    p_list = sub.add_parser("list", help="List registered experiments")
    p_list.set_defaults(func=cmd_list)

    p_qa = sub.add_parser(
        "qa",
        help="Per-experiment QA into qa_sessions/qa_runs (mock or free model)",
    )
    p_qa.add_argument("--limit", type=int, default=2, help="Cases per experiment (default 2)")
    p_qa.add_argument("--suite", choices=("small", "large", "all"), default="small")
    p_qa.add_argument("--skip-seed", action="store_true")
    p_qa.add_argument("--experiments", default=None, help="Comma-separated subset")
    p_qa.add_argument(
        "--model-mode",
        choices=("mock", "free_model"),
        default="mock",
        help="mock=$0 CI path; free_model=OpenRouter :free model",
    )
    p_qa.add_argument(
        "--trigger",
        default="local",
        help="Stored on qa_sessions.trigger_source (e.g. local, ci_mock)",
    )
    p_qa.add_argument(
        "--allow-drift",
        action="store_true",
        help="Do not fail when experiment source drifts from contracts",
    )
    p_qa.set_defaults(func=cmd_qa)

    p_e2e = sub.add_parser(
        "e2e",
        help="Zero-cost mock QA alias (writes qa_runs, not thesis runs)",
    )
    p_e2e.add_argument("--limit", type=int, default=2, help="Cases per experiment (default 2)")
    p_e2e.add_argument("--suite", choices=("small", "large", "all"), default="small")
    p_e2e.add_argument("--skip-seed", action="store_true")
    p_e2e.add_argument("--keep-runs", action="store_true", help="Ignored (qa_runs are append-only)")
    p_e2e.add_argument("--experiments", default=None, help="Comma-separated subset")
    p_e2e.add_argument("--out", default="reports/e2e_preflight", help="Ignored (kept for compat)")
    p_e2e.set_defaults(func=cmd_e2e)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
