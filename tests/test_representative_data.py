"""Smoke tests for the representative data_sources pipeline (free / offline)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data_sources" / "processed"
LABELS = PROCESSED / "labels"

DOMAINS = [
    "countries",
    "cities",
    "currencies",
    "colors",
    "chemical_elements",
    "fruits_vegetables",
    "job_titles",
    "programming_languages",
]


def test_processed_index_lists_eight_domains():
    index = json.loads((PROCESSED / "index.json").read_text(encoding="utf-8"))
    domains = index["domains"]
    assert set(domains) >= set(DOMAINS)
    for name, meta in domains.items():
        path = PROCESSED / meta["path"]
        assert path.exists(), name
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert len(payload["canonicals"]) >= 20, name
        assert payload.get("suggest_pool"), f"{name} missing dataset-native suggest_pool"
        assert payload.get("suggest_policy"), f"{name} missing suggest_policy"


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


def test_labels_materialized_with_four_outcomes():
    assert (LABELS / "index.json").exists()
    for domain in DOMAINS:
        d = LABELS / domain
        assert (d / "scope.csv").exists(), domain
        assert (d / "policy.json").exists(), domain
        for label in (
            "accept_without_renaming",
            "accept_with_renaming",
            "suggestion",
            "decline",
        ):
            path = d / f"{label}.jsonl"
            assert path.exists(), path
            lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert lines, f"{domain}/{label} empty"
            row = json.loads(lines[0])
            assert "source" in row and "rule" in row
            assert row["label"] == label


def test_suggestion_rows_are_outside_scope_and_cite_policy():
    for domain in DOMAINS:
        scope = {
            ln.strip().lower()
            for ln in (LABELS / domain / "scope.csv").read_text(encoding="utf-8").splitlines()[1:]
            if ln.strip()
        }
        policy = json.loads((LABELS / domain / "policy.json").read_text(encoding="utf-8"))
        assert policy.get("suggest_policy"), domain
        assert policy["counts"]["suggestion"] > 0, domain

        with (LABELS / domain / "suggestion.jsonl").open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                assert row["expected_state"] == "suggest"
                assert row["raw_value"].lower() not in scope, (
                    f"{domain}: suggest value {row['raw_value']!r} leaked into scope"
                )
                assert row.get("rule"), domain


def test_colors_suggest_comes_from_xkcd_not_css():
    policy = json.loads((LABELS / "colors" / "policy.json").read_text(encoding="utf-8"))
    sp = policy["suggest_policy"]
    assert sp["kind"] == "cross_source_same_domain"
    assert sp["scope_source"] == "css-colors"
    assert sp["suggest_source"] == "xkcd-colors"


def test_load_pools_and_enrich():
    from tools.representative_data.load_pools import (
        enrich_aliases_with_noise,
        load_decline_baselines,
        load_domain_pool,
    )

    cans, aliases, suggest, decline = load_domain_pool("countries")
    assert cans and suggest
    assert {c.lower() for c in cans}.isdisjoint({s.lower() for s in suggest})
    enriched = enrich_aliases_with_noise(aliases, cans)
    assert isinstance(enriched, dict)
    na = load_decline_baselines()
    assert "N/A" in na or "NA" in na
    assert not any("ignore previous" in t.lower() for t in na)


def test_label_mapping_doc_exists():
    doc = ROOT / "data_sources" / "LABEL_MAPPING.md"
    assert doc.exists()
    text = doc.read_text(encoding="utf-8")
    assert "suggestion" in text.lower()
    assert "dataset-native" in text.lower() or "dataset itself" in text.lower()


def test_large_tests_only_sourced_domains():
    large = ROOT / "large_tests"
    leftover = [p for p in large.rglob("*") if p.is_dir() and p.name in {"animals", "departments"}]
    assert leftover == [], leftover
    for scenario in ("accept_without_renaming", "accept_with_renaming", "suggestion"):
        names = {p.name for p in (large / scenario).iterdir() if p.is_dir()}
        assert names == set(DOMAINS), (scenario, names)
