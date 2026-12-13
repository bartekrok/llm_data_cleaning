"""Load processed/*.json into generate_data-compatible structures."""

from __future__ import annotations

import json
from pathlib import Path

from .paths import LABELS_DIR, NOISE_DIR, PROCESSED_DIR


def load_domain_pool(domain: str) -> tuple[list[str], dict[str, list[str]], list[str], list[str]]:
    """Return (canonicals/scope, aliases, suggest_pool, decline_pool).

    ``suggest_pool`` is required to be dataset-native (see LABEL_MAPPING.md).
    """
    path = PROCESSED_DIR / f"{domain}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: python -m tools.representative_data build"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    canonicals = list(data.get("canonicals") or [])
    aliases = {k: list(v) for k, v in (data.get("aliases") or {}).items()}
    suggest = list(data.get("suggest_pool") or [])
    decline = list(data.get("decline_pool") or [])
    if not suggest:
        raise ValueError(
            f"{domain}: empty suggest_pool — refuse opaque holdouts. "
            "Re-run normalize/materialize (see data_sources/LABEL_MAPPING.md)."
        )
    return canonicals, aliases, suggest, decline


def labels_ready(domain: str | None = None) -> bool:
    if domain:
        return (LABELS_DIR / domain / "suggestion.jsonl").exists()
    return (LABELS_DIR / "index.json").exists()


def enrich_aliases_with_noise(
    aliases: dict[str, list[str]],
    canonicals: list[str] | None = None,
) -> dict[str, list[str]]:
    """Merge empirical typo corpus + nlpaug ladders into alias maps."""
    out = {k: list(v) for k, v in aliases.items()}
    for c in canonicals or []:
        out.setdefault(c, [])
    by_lower = {k.lower(): k for k in out}

    def _attach(target: str, variant: str) -> None:
        if not target or not variant or target.lower() == variant.lower():
            return
        key = by_lower.get(target.lower())
        if key is None:
            # Only attach typos for targets already in this domain's alias/canon set
            return
        if variant not in out[key]:
            out[key].append(variant)

    emp_path = NOISE_DIR / "empirical_typos.json"
    if emp_path.exists():
        emp = json.loads(emp_path.read_text(encoding="utf-8"))
        for target, typos in (emp.get("typos_by_target") or {}).items():
            for t in typos:
                _attach(target, t)

    ladder_path = NOISE_DIR / "nlpaug_typo_ladders.json"
    if ladder_path.exists():
        ladders = json.loads(ladder_path.read_text(encoding="utf-8")).get("ladders") or {}
        for _domain, rows in ladders.items():
            for row in rows:
                canon = row.get("canonical") or ""
                key = by_lower.get(canon.lower())
                if key is None and canon:
                    out.setdefault(canon, [])
                    by_lower[canon.lower()] = canon
                    key = canon
                if not key:
                    continue
                for variant in (row.get("variants") or {}).values():
                    _attach(key, str(variant))
    return out


def load_decline_baselines() -> list[str]:
    """Return pandas-style NA / missing tokens for decline rows."""
    path = NOISE_DIR / "decline_baselines.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("na_tokens") or [])


def processed_ready() -> bool:
    return (PROCESSED_DIR / "index.json").exists() and labels_ready()
