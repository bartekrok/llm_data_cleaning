"""Offline contract drift checks (no Postgres required)."""

from __future__ import annotations

from llm_cleaner.experiments import EXPERIMENT_NAMES
from llm_cleaner.qa import EXPERIMENT_CONTRACTS, contract_drift_warnings


def test_every_registered_experiment_has_a_contract():
    missing = [n for n in EXPERIMENT_NAMES if n not in EXPERIMENT_CONTRACTS]
    assert not missing, f"Add ExperimentContract for: {missing}"


def test_no_orphan_contracts():
    orphans = [n for n in EXPERIMENT_CONTRACTS if n not in EXPERIMENT_NAMES]
    assert not orphans, f"Remove stale contracts: {orphans}"


def test_source_checks_match_code():
    warnings = contract_drift_warnings()
    assert not warnings, "\n\n".join(warnings)
