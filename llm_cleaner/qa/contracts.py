"""Per-experiment QA contracts.

When you change an experiment's models / prompts / modes / scenarios, update
the matching contract here. ``contract_drift_warnings()`` compares these
declarations to a few importable experiment attributes and returns human
warnings when they disagree — use that in CI so stale tests surface early.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence


# Extremely cheap paid model used for optional live QA.
# The matching :free endpoint is frequently rate-limited upstream.
QA_CHEAP_MODEL = "google/gemma-4-31b-it"
# Kept so older imports and --model-mode free_model still resolve.
QA_FREE_MODEL = QA_CHEAP_MODEL


@dataclass(frozen=True)
class ExperimentContract:
    name: str
    # Substrings or exact mode names that must appear in written qa_runs.
    required_modes: tuple[str, ...] = ()
    forbidden_modes: tuple[str, ...] = ()
    required_prompts: tuple[str, ...] = ()
    # If set, every written model must be in this set (after env override).
    model_allowlist: Optional[tuple[str, ...]] = None
    # If set, these models must all appear (baselines / smoke).
    required_models: tuple[str, ...] = ()
    required_temperatures: tuple[float, ...] = ()
    require_confidence: bool = False
    # Analyze-only experiments (no LLM / no new qa_runs rows).
    analyze_only: bool = False
    # Documented design notes — shown when drift is detected.
    notes: str = ""
    # Optional import path checks: ("module.attr", expected_value_or_None)
    # expected can be a tuple/list to compare as a sequence.
    source_checks: tuple[tuple[str, Any], ...] = field(default_factory=tuple)


def _load_attr(path: str) -> Any:
    """Import ``pkg.mod.ATTR`` and return ATTR."""
    mod_path, _, attr = path.rpartition(".")
    import importlib

    mod = importlib.import_module(mod_path)
    return getattr(mod, attr)


EXPERIMENT_CONTRACTS: dict[str, ExperimentContract] = {
    "exp01_core_matrix": ExperimentContract(
        name="exp01_core_matrix",
        required_modes=("single",),
        required_prompts=("P_with_confidence",),
        require_confidence=True,
        notes="RQ1 headline + confidence; feeds exp08 analyze-only.",
        source_checks=(
            (
                "llm_cleaner.experiments.exp01_core_matrix.SCENARIOS",
                ("accept_rename", "accept_no_rename", "decline", "suggest", "mixed"),
            ),
        ),
    ),
    "exp02_prompt_ablation": ExperimentContract(
        name="exp02_prompt_ablation",
        required_modes=("single",),
        required_prompts=(
            "P0_baseline",
            "P1_few_shot",
            "P2_cot",
            "P3_strict_schema",
            "P4_minimal",
        ),
        notes="RQ2; balanced 6×4 scenarios; 5 prompt variants.",
        source_checks=(
            (
                "llm_cleaner.experiments.exp02_prompt_ablation.REPRESENTATIVE_SCENARIOS",
                ("accept_rename", "accept_no_rename", "decline", "suggest"),
            ),
            ("llm_cleaner.experiments.exp02_prompt_ablation.PER_SCENARIO", 6),
        ),
    ),
    "exp03_batch_vs_single": ExperimentContract(
        name="exp03_batch_vs_single",
        required_modes=("batch_ordered", "batch_input_shuffle", "batch_scope_shuffle"),
        forbidden_modes=("single",),
        required_prompts=("P0_baseline",),
        notes="RQ3a; same scenarios as exp01; no single; input+scope shuffle.",
        source_checks=(
            (
                "llm_cleaner.experiments.exp03_batch_vs_single.SCENARIOS",
                ("accept_rename", "accept_no_rename", "decline", "suggest", "mixed"),
            ),
        ),
    ),
    "exp04_variance": ExperimentContract(
        name="exp04_variance",
        required_modes=("single",),
        required_prompts=("P0_baseline",),
        required_temperatures=(0.0, 0.1, 0.7, 1.0),
        notes="RQ5: all 6 models; balanced 6×4 cases; 4 temps × 10 reps.",
        source_checks=(
            ("llm_cleaner.experiments.exp04_variance.PER_SCENARIO", 6),
        ),
    ),
    "exp06_scope_scaling": ExperimentContract(
        name="exp06_scope_scaling",
        required_modes=("single",),
        required_prompts=("P0_baseline",),
        notes="RQ3b: all 6 models; 100 inputs × scopes 100/150/200/250.",
        source_checks=(
            ("llm_cleaner.experiments.exp06_scope_scaling.SCOPE_SIZES", (100, 150, 200, 250)),
            ("llm_cleaner.experiments.exp06_scope_scaling.INPUT_COUNT", 100),
        ),
    ),
    "exp07_baselines": ExperimentContract(
        name="exp07_baselines",
        required_modes=("single",),
        required_models=("baseline/fuzzy", "baseline/embedding"),
        notes="Non-LLM baselines; same scenarios as exp01; deterministic.",
        source_checks=(
            (
                "llm_cleaner.experiments.exp07_baselines.SCENARIOS",
                ("accept_rename", "accept_no_rename", "decline", "suggest", "mixed"),
            ),
        ),
    ),
    "exp08_calibration": ExperimentContract(
        name="exp08_calibration",
        analyze_only=True,
        notes="Analyze-only over exp01 runs (reliability / ECE); no LLM calls.",
    ),
}


def contract_drift_warnings(
    names: Optional[Sequence[str]] = None,
) -> list[str]:
    """Return warnings when experiment source no longer matches the contract.

    Call this from CI. Non-empty means: update the contract (or revert the
    experiment change) before trusting the QA assertions.
    """
    warnings: list[str] = []
    selected = list(names) if names is not None else list(EXPERIMENT_CONTRACTS)
    for name in selected:
        contract = EXPERIMENT_CONTRACTS.get(name)
        if contract is None:
            warnings.append(f"{name}: no ExperimentContract registered — add one or drop the experiment")
            continue
        for attr_path, expected in contract.source_checks:
            try:
                actual = _load_attr(attr_path)
            except Exception as e:  # pragma: no cover
                warnings.append(f"{name}: cannot import {attr_path}: {e}")
                continue
            if isinstance(expected, (list, tuple)):
                if tuple(actual) != tuple(expected):
                    warnings.append(
                        f"{name}: {attr_path} changed.\n"
                        f"  contract expects: {tuple(expected)}\n"
                        f"  code has:        {tuple(actual)}\n"
                        f"  notes: {contract.notes}\n"
                        f"  → update llm_cleaner/qa/contracts.py (and this test) if intentional."
                    )
            elif actual != expected:
                warnings.append(
                    f"{name}: {attr_path}={actual!r} but contract expects {expected!r}. "
                    f"notes: {contract.notes}"
                )
    return warnings


def assert_contract(
    name: str,
    *,
    modes: set[str],
    prompts: set[str],
    models: set[str],
    temperatures: set[float],
    n_rows: int,
    n_with_confidence: int,
    n_api_errors: int,
) -> list[str]:
    """Return assertion failure messages for one experiment's QA stats."""
    failures: list[str] = []
    contract = EXPERIMENT_CONTRACTS.get(name)
    if contract is None:
        return [f"{name}: no ExperimentContract registered"]

    if n_rows <= 0:
        failures.append(f"{name}: expected >0 qa_runs, got 0")
    if n_api_errors:
        failures.append(f"{name}: unexpected api_error rows: {n_api_errors}")

    for needle in contract.required_modes:
        if not any(needle == m or m.startswith(needle) for m in modes):
            failures.append(f"{name}: missing mode matching {needle!r}, got {sorted(modes)}")

    for bad in contract.forbidden_modes:
        if any(bad == m or m.startswith(bad) for m in modes):
            failures.append(f"{name}: forbidden mode {bad!r} present in {sorted(modes)}")

    for p in contract.required_prompts:
        if p not in prompts:
            failures.append(f"{name}: missing prompt {p!r}, got {sorted(prompts)}")

    for m in contract.required_models:
        if m not in models:
            failures.append(f"{name}: missing model {m!r}, got {sorted(models)}")

    for t in contract.required_temperatures:
        if t not in temperatures:
            failures.append(f"{name}: missing temperature {t}, got {sorted(temperatures)}")

    if contract.require_confidence and n_with_confidence != n_rows:
        failures.append(
            f"{name}: expected confidence on all rows ({n_with_confidence}/{n_rows})"
        )

    return failures
