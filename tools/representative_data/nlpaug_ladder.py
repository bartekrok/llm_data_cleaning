"""Seeded nlpaug typo ladders over processed domain canonicals."""

from __future__ import annotations

import random


def build_typo_ladders(
    domain_pools: dict[str, dict],
    seed: int = 42,
    per_domain: int = 40,
) -> dict[str, list[dict]]:
    import nlpaug.augmenter.char as nac
    import nlpaug.augmenter.word as naw

    rng = random.Random(seed)
    keyboard = nac.KeyboardAug(aug_char_min=1, aug_char_max=2, aug_word_max=1)
    ocr = nac.OcrAug(aug_char_min=1, aug_char_max=2, aug_word_max=1)
    split = naw.SplitAug(min_char=4)

    out: dict[str, list[dict]] = {}
    for domain, pool in domain_pools.items():
        cans = [c for c in pool.get("canonicals", []) if len(c) >= 4]
        if not cans:
            continue
        sample = cans if len(cans) <= per_domain else rng.sample(cans, per_domain)
        rows = []
        for text in sample:
            entry = {"canonical": text, "variants": {}}
            for name, aug in (("keyboard", keyboard), ("ocr", ocr), ("split", split)):
                try:
                    variant = aug.augment(text)
                    if isinstance(variant, list):
                        variant = variant[0] if variant else None
                    if variant and str(variant).strip() and str(variant).lower() != text.lower():
                        entry["variants"][name] = str(variant)
                except Exception:  # noqa: BLE001
                    continue
            if entry["variants"]:
                rows.append(entry)
        out[domain] = rows
    return out
