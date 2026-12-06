"""Smoke tests for the representative data_sources pipeline."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data_sources" / "processed"


def test_processed_index_lists_eight_domains():
    index = json.loads((PROCESSED / "index.json").read_text(encoding="utf-8"))
    domains = index["domains"]
    assert set(domains) >= {
        "countries",
        "cities",
        "currencies",
        "colors",
        "chemical_elements",
        "fruits_vegetables",
        "job_titles",
        "programming_languages",
    }
    for name, meta in domains.items():
        path = PROCESSED / meta["path"]
        assert path.exists(), name
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert len(payload["canonicals"]) >= 50, name


def test_noise_artifacts_exist():
    for name in (
        "decline_baselines.json",
        "empirical_typos.json",
        "nlpaug_typo_ladders.json",
    ):
        path = PROCESSED / "noise" / name
        assert path.exists(), name
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert "sources" in payload


def test_load_pools_and_enrich():
    from tools.representative_data.load_pools import (
        enrich_aliases_with_noise,
        load_decline_baselines,
        load_domain_pool,
    )

    cans, aliases, suggest, decline = load_domain_pool("countries")
    assert "Afghanistan" in cans or any(c.lower() == "afghanistan" for c in cans)
    enriched = enrich_aliases_with_noise(aliases, cans)
    assert isinstance(enriched, dict)
    na, prompts = load_decline_baselines()
    assert "N/A" in na or "NA" in na
    assert prompts
