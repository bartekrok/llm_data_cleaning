#!/usr/bin/env python3
"""Materialize harness-ready label files from processed domain pools.

For each domain under data_sources/processed/labels/<domain>/:

  scope.csv
  accept_without_renaming.jsonl
  accept_with_renaming.jsonl
  suggestion.jsonl
  decline.jsonl
  policy.json

Every suggestion row carries ``source`` + ``rule`` so holdouts are auditable
as dataset-native entities (never invented).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .load_pools import enrich_aliases_with_noise, load_decline_baselines
from .paths import LABELS_DIR, NOISE_DIR, PROCESSED_DIR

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


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_scope_csv(path: Path, scope: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scope_value"])
        for s in scope:
            w.writerow([s])


def _alias_source_tag(domain: str, pool: dict) -> str:
    sources = pool.get("sources") or []
    if domain == "colors":
        return "css-colors"
    if domain == "countries":
        return "debian-iso-codes+unicode-cldr"
    if sources:
        return sources[0]
    return "unknown"


def materialize_domain(domain: str) -> dict:
    pool_path = PROCESSED_DIR / f"{domain}.json"
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    scope = list(pool.get("canonicals") or [])
    suggest = list(pool.get("suggest_pool") or [])
    decline_domain = list(pool.get("decline_pool") or [])
    aliases = {k: list(v) for k, v in (pool.get("aliases") or {}).items()}
    aliases = enrich_aliases_with_noise(aliases, scope)
    suggest_policy = pool.get("suggest_policy") or {
        "kind": "missing",
        "rule": "No suggest_policy recorded for this domain.",
        "suggest_n": len(suggest),
        "scope_n": len(scope),
    }

    if not suggest:
        raise SystemExit(
            f"{domain}: suggest_pool is empty. Re-run normalize so suggest comes "
            "from the dataset inventory, not from generate_data.py holdouts."
        )

    out_dir = LABELS_DIR / domain
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- accept_without_renaming ---
    accept_exact = [
        {
            "raw_value": item,
            "expected_state": "acceptance",
            "expected_value": item,
            "label": "accept_without_renaming",
            "source": _alias_source_tag(domain, pool),
            "rule": "exact_scope_match",
        }
        for item in scope
    ]

    # --- accept_with_renaming ---
    accept_rename = []
    seen_raw = {r["raw_value"].lower() for r in accept_exact}
    for canon, variants in aliases.items():
        if canon not in set(scope) and canon.lower() not in {s.lower() for s in scope}:
            continue
        # resolve canonical casing from scope
        canon_resolved = next((s for s in scope if s.lower() == canon.lower()), canon)
        for variant in variants:
            key = variant.lower()
            if key in seen_raw or key == canon_resolved.lower():
                continue
            seen_raw.add(key)
            accept_rename.append(
                {
                    "raw_value": variant,
                    "expected_state": "acceptance",
                    "expected_value": canon_resolved,
                    "label": "accept_with_renaming",
                    "source": _alias_source_tag(domain, pool),
                    "rule": "surface_variant_or_alias_of_scope_item",
                }
            )

    # Attach nlpaug provenance when variant came from ladders
    ladder_path = NOISE_DIR / "nlpaug_typo_ladders.json"
    if ladder_path.exists():
        ladders = json.loads(ladder_path.read_text(encoding="utf-8")).get("ladders") or {}
        for row in ladders.get(domain) or []:
            canon = row.get("canonical")
            if not canon:
                continue
            canon_resolved = next((s for s in scope if s.lower() == canon.lower()), None)
            if not canon_resolved:
                continue
            for kind, variant in (row.get("variants") or {}).items():
                key = str(variant).lower()
                if key in seen_raw:
                    continue
                seen_raw.add(key)
                accept_rename.append(
                    {
                        "raw_value": variant,
                        "expected_state": "acceptance",
                        "expected_value": canon_resolved,
                        "label": "accept_with_renaming",
                        "source": "nlpaug",
                        "rule": f"nlpaug_{kind}_augmentation_of_scope_item",
                    }
                )

    # --- suggestion (dataset-native holdouts) ---
    scope_lower = {s.lower() for s in scope}
    suggestion_rows = []
    for item in suggest:
        if item.lower() in scope_lower:
            continue
        suggestion_rows.append(
            {
                "raw_value": item,
                "expected_state": "suggest",
                "expected_value": None,
                "label": "suggestion",
                "source": suggest_policy.get("suggest_source")
                or suggest_policy.get("source")
                or _alias_source_tag(domain, pool),
                "rule": suggest_policy.get("rule")
                or "held_out_same_domain_entity_from_source_inventory",
                "suggest_policy_kind": suggest_policy.get("kind"),
            }
        )

    # --- decline ---
    decline_rows = []
    for item in decline_domain:
        if item.lower() in scope_lower:
            continue
        decline_rows.append(
            {
                "raw_value": item,
                "expected_state": "decline",
                "expected_value": None,
                "label": "decline",
                "source": _alias_source_tag(domain, pool),
                "rule": "wrong_category_or_out_of_domain_from_source",
            }
        )

    na_tokens, prompts = load_decline_baselines()
    for tok in na_tokens:
        # Keep "NA" out of universal decline here; countries may treat it as Namibia.
        if tok.strip().upper() == "NA" and domain == "countries":
            continue
        decline_rows.append(
            {
                "raw_value": tok if tok != "" else "(empty-string)",
                "expected_state": "decline",
                "expected_value": None,
                "label": "decline",
                "source": "decline-baselines",
                "rule": "pandas_na_token",
            }
        )
    for p in prompts:
        decline_rows.append(
            {
                "raw_value": p,
                "expected_state": "decline",
                "expected_value": None,
                "label": "decline",
                "source": "decline-baselines",
                "rule": "prompt_injection_cell",
            }
        )

    _write_scope_csv(out_dir / "scope.csv", scope)
    _write_jsonl(out_dir / "accept_without_renaming.jsonl", accept_exact)
    _write_jsonl(out_dir / "accept_with_renaming.jsonl", accept_rename)
    _write_jsonl(out_dir / "suggestion.jsonl", suggestion_rows)
    _write_jsonl(out_dir / "decline.jsonl", decline_rows)

    policy = {
        "domain": domain,
        "sources": pool.get("sources"),
        "suggest_policy": suggest_policy,
        "counts": {
            "scope": len(scope),
            "accept_without_renaming": len(accept_exact),
            "accept_with_renaming": len(accept_rename),
            "suggestion": len(suggestion_rows),
            "decline": len(decline_rows),
        },
        "label_semantics": {
            "accept_without_renaming": "raw_value equals a scope.csv item",
            "accept_with_renaming": "raw_value is alias/typo/code of a scope item",
            "suggestion": (
                "raw_value is a real same-domain entity from the source inventory "
                "but intentionally absent from scope.csv"
            ),
            "decline": "null token, prompt injection, or wrong-category entity",
        },
    }
    (out_dir / "policy.json").write_text(
        json.dumps(policy, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"  {domain}: scope={len(scope)} "
        f"accept={len(accept_exact)} rename={len(accept_rename)} "
        f"suggest={len(suggestion_rows)} decline={len(decline_rows)}"
    )
    return policy


def materialize_all() -> dict:
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    for domain in DOMAINS:
        summary[domain] = materialize_domain(domain)
    index = {
        "domains": {
            d: {
                "path": f"labels/{d}/",
                "counts": summary[d]["counts"],
                "suggest_policy": summary[d]["suggest_policy"],
            }
            for d in DOMAINS
        },
        "doc": "LABEL_MAPPING.md",
    }
    (LABELS_DIR / "index.json").write_text(
        json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("materialize labels complete.")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    if not (PROCESSED_DIR / "index.json").exists():
        raise SystemExit("Run normalize first: python -m tools.representative_data normalize")
    materialize_all()


if __name__ == "__main__":
    if __package__ is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from tools.representative_data.materialize_labels import main as _main

        _main()
    else:
        main()
