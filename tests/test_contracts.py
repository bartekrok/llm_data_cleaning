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


def test_live_qa_uses_cheap_paid_model():
    from llm_cleaner.experiments._models import ALL_MODELS
    from llm_cleaner.qa import QA_CHEAP_MODEL

    assert QA_CHEAP_MODEL == "google/gemma-4-31b-it"
    assert not QA_CHEAP_MODEL.endswith(":free")
    assert QA_CHEAP_MODEL in ALL_MODELS
    assert not any(model.endswith(":free") for model in ALL_MODELS)
