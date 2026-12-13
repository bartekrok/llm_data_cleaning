#!/usr/bin/env python3
"""Normalize raw downloads into processed domain pools + noise artifacts."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml

from .css_colors import CSS_NAMED_COLORS
from .decline_baselines import NA_TOKENS, PROMPT_INJECTIONS
from .partition import cross_source_suggest_policy, partition_same_source_inventory
from .paths import NOISE_DIR, PROCESSED_DIR, RAW_DIR

# Produce-ish FDC category substrings
PRODUCE_CAT = re.compile(
    r"fruit|vegetable|legume|bean|pea|nut|seed|herb|spice|mushroom",
    re.I,
)
NON_PRODUCE_HINT = re.compile(
    r"\b(juice|drink|beverage|sauce|soup|baby|infant|frozen meal|candy)\b",
    re.I,
)


def _title_color(name: str) -> str:
    # CSS names are lowercase single tokens; present as Title Case for scope style
    # except keep well-known single words readable: "Aliceblue" -> "Aliceblue"
    return name[:1].upper() + name[1:] if name else name


def _write_pool(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    n = len(payload.get("canonicals", []))
    print(f"  wrote {path.relative_to(path.parents[2])} ({n} canonicals)")


def normalize_countries() -> dict:
    iso = json.loads((RAW_DIR / "iso_3166-1.json").read_text(encoding="utf-8"))
    # Debian iso_3166-1.json is usually {"3166-1": [ {...}, ... ]}
    rows = iso.get("3166-1", iso if isinstance(iso, list) else [])
    canonicals = []
    aliases: dict[str, list[str]] = {}
    for row in rows:
        name = (row.get("name") or row.get("official_name") or "").strip()
        if not name:
            continue
        # Skip formerly-used / numeric-only oddities if flagged
        if row.get("alpha_2") in {"", None}:
            continue
        canonicals.append(name)
        als = []
        for key in ("alpha_2", "alpha_3", "official_name", "common_name"):
            val = (row.get(key) or "").strip()
            if val and val.lower() != name.lower() and val not in als:
                als.append(val)
        if als:
            aliases[name] = als

    # CLDR multilingual territory aliases (alpha-2 keys)
    alpha_to_name = {}
    for row in rows:
        a2 = (row.get("alpha_2") or "").strip()
        name = (row.get("name") or "").strip()
        if a2 and name:
            alpha_to_name[a2] = name

    for loc in ("de", "fr", "pl"):
        path = RAW_DIR / f"cldr_territories_{loc}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        territories = data.get("main", {}).get(loc, {}).get("localeDisplayNames", {}).get(
            "territories", {}
        )
        for code, label in territories.items():
            if len(code) != 2 or code not in alpha_to_name:
                continue
            canon = alpha_to_name[code]
            label = label.strip()
            if not label or label.lower() == canon.lower():
                continue
            aliases.setdefault(canon, [])
            if label not in aliases[canon]:
                aliases[canon].append(label)

    # Prefer common short names where CLDR English differs (e.g. US -> United States)
    en_path = RAW_DIR / "cldr_territories_en.json"
    if en_path.exists():
        data = json.loads(en_path.read_text(encoding="utf-8"))
        territories = (
            data.get("main", {})
            .get("en", {})
            .get("localeDisplayNames", {})
            .get("territories", {})
        )
        for code, label in territories.items():
            if len(code) != 2 or code not in alpha_to_name:
                continue
            canon = alpha_to_name[code]
            label = label.strip()
            if label and label.lower() != canon.lower():
                aliases.setdefault(canon, [])
                if label not in aliases[canon]:
                    aliases[canon].append(label)

    inventory = _dedupe_preserve(canonicals)
    scope, suggest, suggest_policy = partition_same_source_inventory(
        inventory,
        scope_n=min(80, max(20, len(inventory) // 3)),
        source="debian-iso-codes",
        rule=(
            "Scope = first N alphabetically from Debian iso_3166-1 English names; "
            "suggest = remaining names from the same ISO 3166-1 inventory "
            "(same dataset, held out of scope)."
        ),
    )
    scope_set = set(scope)
    payload = {
        "domain": "countries",
        "sources": ["debian-iso-codes", "unicode-cldr"],
        "canonicals": scope,
        "aliases": {k: v for k, v in aliases.items() if k in scope_set},
        "suggest_pool": suggest,
        "suggest_policy": suggest_policy,
        "inventory": inventory,
        "meta": {
            "n_canonicals": len(scope),
            "n_suggest": len(suggest),
            "n_inventory": len(inventory),
        },
    }
    _write_pool(PROCESSED_DIR / "countries.json", payload)
    return payload


def normalize_currencies() -> dict:
    path = RAW_DIR / "cldr_currencies_en.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    currencies = (
        data.get("main", {}).get("en", {}).get("numbers", {}).get("currencies", {})
    )
    canonicals = []
    aliases: dict[str, list[str]] = {}
    for code, info in currencies.items():
        if not re.fullmatch(r"[A-Z]{3}", code):
            continue
        name = (info.get("displayName") or "").strip()
        if not name or name.lower() == code.lower():
            continue
        # Skip narrow/fund weirdness with digits in name rarely; keep metals as decline later
        if name[0].isdigit():
            continue
        # Title-case display names for consistency with existing pools
        display = name[:1].upper() + name[1:] if name.islower() else name
        if display in canonicals:
            # merge code alias onto existing
            aliases.setdefault(display, [])
            if code not in aliases[display]:
                aliases[display].append(code)
            continue
        canonicals.append(display)
        als = [code]
        symbol = (info.get("symbol") or "").strip()
        if symbol and symbol not in als and symbol.lower() != display.lower():
            als.append(symbol)
        aliases[display] = als

    inventory = _dedupe_preserve(canonicals)
    scope, suggest, suggest_policy = partition_same_source_inventory(
        inventory,
        scope_n=min(80, max(20, len(inventory) // 3)),
        source="unicode-cldr",
        rule=(
            "Scope = first N alphabetically from CLDR English currency display names; "
            "suggest = remaining currencies from the same CLDR currencies.json."
        ),
    )
    scope_set = set(scope)
    payload = {
        "domain": "currencies",
        "sources": ["unicode-cldr"],
        "canonicals": scope,
        "aliases": {k: v for k, v in aliases.items() if k in scope_set},
        "suggest_pool": suggest,
        "suggest_policy": suggest_policy,
        "inventory": inventory,
        "meta": {
            "n_canonicals": len(scope),
            "n_suggest": len(suggest),
            "n_inventory": len(inventory),
        },
    }
    _write_pool(PROCESSED_DIR / "currencies.json", payload)
    return payload


def normalize_cities() -> dict:
    cities_path = RAW_DIR / "cities15000.txt"
    # GeoNames cities15000 columns:
    # 0 id, 1 name, 2 asciiname, 3 alt names, 4 lat, 5 lon, 6 feature class, 7 feature code,
    # 8 country, 14 population
    by_name: dict[str, dict] = {}
    with cities_path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 15:
                continue
            name = parts[1].strip()
            ascii_name = parts[2].strip()
            try:
                pop = int(parts[14] or "0")
            except ValueError:
                pop = 0
            if not name or pop < 15000:
                continue
            key = name.lower()
            prev = by_name.get(key)
            if prev is None or pop > prev["pop"]:
                als = []
                if ascii_name and ascii_name.lower() != name.lower():
                    als.append(ascii_name)
                by_name[key] = {"name": name, "pop": pop, "aliases": als}

    # Keep top population cities for a manageable committed pool
    ranked = sorted(by_name.values(), key=lambda r: -r["pop"])
    top = ranked[:400]
    holdout_candidates = [r["name"] for r in ranked[400:800]]

    canonicals = [r["name"] for r in top]
    aliases = {r["name"]: r["aliases"] for r in top if r["aliases"]}

    decline = []
    admin_path = RAW_DIR / "admin1CodesASCII.txt"
    if admin_path.exists():
        with admin_path.open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= 300:
                    break
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2:
                    region = parts[1].strip()
                    if region and region.lower() not in {c.lower() for c in canonicals}:
                        decline.append(region)

    suggest_policy = cross_source_suggest_policy(
        scope_source="geonames:cities15000",
        suggest_source="geonames:cities15000",
        rule=(
            "Scope = top 400 cities by population from cities15000; "
            "suggest = next 400 cities from the same GeoNames dump "
            "(same category, explicitly held out of scope)."
        ),
        scope_n=len(canonicals),
        suggest_n=len(holdout_candidates),
    )
    # Override kind: same file, population-rank holdout (not alphabetical).
    suggest_policy["kind"] = "same_source_rank_holdout"
    suggest_policy["ordering"] = "population_descending"
    payload = {
        "domain": "cities",
        "sources": ["geonames"],
        "canonicals": canonicals,
        "aliases": aliases,
        "suggest_pool": holdout_candidates,
        "suggest_policy": suggest_policy,
        "decline_pool": _dedupe_preserve(decline)[:200],
        "meta": {
            "n_canonicals": len(canonicals),
            "n_suggest": len(holdout_candidates),
            "population_min": 15000,
            "kept_top_n": 400,
        },
    }
    _write_pool(PROCESSED_DIR / "cities.json", payload)
    return payload


def normalize_colors() -> dict:
    css = [_title_color(c) for c in CSS_NAMED_COLORS]
    css_lower = {c.lower() for c in CSS_NAMED_COLORS}

    # Acceptance: casing / spacing variants of CSS names
    aliases: dict[str, list[str]] = {}
    for c in CSS_NAMED_COLORS:
        titled = _title_color(c)
        als = []
        if c != titled:
            als.append(c)  # lowercase css form
        # spaced camel: darkblue -> dark blue / Dark Blue
        spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", titled)
        # for already-lower concatenated names, insert spaces before known suffixes poorly;
        # instead split common compound prefixes
        spaced2 = _soft_space_color(c)
        for v in (spaced, spaced2, c.upper()):
            if v and v.lower() != titled.lower() and v not in als:
                als.append(v)
        if als:
            aliases[titled] = als

    xkcd_suggest = []
    xkcd_path = RAW_DIR / "xkcd_rgb.txt"
    if xkcd_path.exists():
        for line in xkcd_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # format: "name\t#rrggbb" or "name #rrggbb"
            m = re.match(r"^(.+?)\s+#?[0-9a-fA-F]{6}$", line)
            if not m:
                continue
            name = m.group(1).strip()
            if not name or name.lower() in css_lower:
                continue
            xkcd_suggest.append(name)

    suggest = _dedupe_preserve(xkcd_suggest)[:500]
    suggest_policy = cross_source_suggest_policy(
        scope_source="css-colors",
        suggest_source="xkcd-colors",
        rule=(
            "Scope = W3C CSS named colors; suggest = xkcd survey color names that are "
            "NOT in the CSS named set (same domain=colors, different dataset rows)."
        ),
        scope_n=len(css),
        suggest_n=len(suggest),
    )
    payload = {
        "domain": "colors",
        "sources": ["css-colors", "xkcd-colors"],
        "canonicals": css,
        "aliases": aliases,
        "suggest_pool": suggest,
        "suggest_policy": suggest_policy,
        "meta": {
            "n_css": len(css),
            "n_xkcd_suggest": len(suggest),
        },
    }
    _write_pool(PROCESSED_DIR / "colors.json", payload)
    return payload


def _soft_space_color(css_name: str) -> str | None:
    """Insert spaces into compound CSS names: lightgoldenrodyellow -> light goldenrod yellow."""
    parts = [
        "light", "dark", "medium", "pale", "deep", "dim", "royal", "slate",
        "spring", "blanched", "floral", "forest", "ghost", "hot", "indian",
        "lawn", "lemon", "lime", "midnight", "mint", "misty", "navajo", "old",
        "olive", "orange", "pale", "papaya", "peach", "powder", "rebecca",
        "rosy", "saddle", "sandy", "sea", "sky", "steel", "white", "yellow",
        "green", "blue", "red", "gray", "grey", "violet", "turquoise",
        "magenta", "cyan", "brown", "orchid", "salmon", "khaki", "coral",
    ]
    s = css_name.lower()
    out = []
    while s:
        matched = False
        for p in sorted(parts, key=len, reverse=True):
            if s.startswith(p) and (len(s) == len(p) or True):
                # only split if remainder starts with another known part or end
                rest = s[len(p):]
                if rest == "" or any(rest.startswith(q) for q in parts):
                    out.append(p)
                    s = rest
                    matched = True
                    break
        if not matched:
            return None
    if len(out) <= 1:
        return None
    return " ".join(out)


def normalize_elements() -> dict:
    data = json.loads((RAW_DIR / "pubchem_periodictable.json").read_text(encoding="utf-8"))
    table = data.get("Table", {})
    columns = table.get("Columns", {}).get("Column", [])
    rows = table.get("Row", [])
    # Find name / symbol indices
    try:
        i_name = columns.index("Name")
        i_sym = columns.index("Symbol")
    except ValueError:
        i_name, i_sym = 0, 1

    canonicals = []
    aliases: dict[str, list[str]] = {}
    for row in rows:
        cells = row.get("Cell", row if isinstance(row, list) else [])
        if len(cells) <= max(i_name, i_sym):
            continue
        name = str(cells[i_name]).strip()
        sym = str(cells[i_sym]).strip()
        if not name:
            continue
        canonicals.append(name)
        als = []
        if sym and sym.lower() != name.lower():
            als.append(sym)
        # UK/US spelling variants
        if name.endswith("ium") and name.lower() == "aluminum":
            als.append("Aluminium")
        if name == "Aluminum":
            als.append("Aluminium")
        if name == "Cesium":
            als.append("Caesium")
        if name == "Sulfur":
            als.append("Sulphur")
        if als:
            aliases[name] = als

    inventory = _dedupe_preserve(canonicals)
    # Keep aliases for full inventory; scope filter applied below.
    scope, suggest, suggest_policy = partition_same_source_inventory(
        inventory,
        scope_n=min(40, max(18, len(inventory) // 3)),
        source="pubchem-elements",
        rule=(
            "Scope = first N alphabetically from PubChem periodic-table element names; "
            "suggest = remaining real elements from the same PubChem table."
        ),
    )
    scope_set = set(scope)
    payload = {
        "domain": "chemical_elements",
        "sources": ["pubchem-elements"],
        "canonicals": scope,
        "aliases": {k: v for k, v in aliases.items() if k in scope_set},
        "suggest_pool": suggest,
        "suggest_policy": suggest_policy,
        "inventory": inventory,
        "meta": {
            "n_canonicals": len(scope),
            "n_suggest": len(suggest),
            "n_inventory": len(inventory),
        },
    }
    _write_pool(PROCESSED_DIR / "chemical_elements.json", payload)
    return payload


def normalize_programming_languages() -> dict:
    data = yaml.safe_load((RAW_DIR / "languages.yml").read_text(encoding="utf-8"))
    prog = []
    aliases: dict[str, list[str]] = {}
    decline = []
    for name, meta in data.items():
        if not isinstance(meta, dict):
            continue
        typ = (meta.get("type") or "").lower()
        if typ == "programming":
            prog.append(name)
            als = []
            for a in meta.get("aliases") or []:
                if a and a.lower() != name.lower():
                    als.append(str(a))
            for ext in (meta.get("extensions") or [])[:5]:
                ext = str(ext).lstrip(".")
                if ext and ext.lower() != name.lower():
                    als.append(ext)
            for interp in (meta.get("interpreters") or [])[:3]:
                if interp and str(interp).lower() != name.lower():
                    als.append(str(interp))
            if als:
                aliases[name] = _dedupe_preserve(als)
        elif typ in {"data", "markup", "prose"}:
            decline.append(name)

    inventory = _dedupe_preserve(prog)
    scope, suggest, suggest_policy = partition_same_source_inventory(
        inventory,
        scope_n=min(100, max(40, len(inventory) // 5)),
        source="github-linguist",
        rule=(
            "Scope = first N alphabetically of Linguist entries with type:programming; "
            "suggest = remaining type:programming languages from the same languages.yml."
        ),
    )
    scope_set = set(scope)
    payload = {
        "domain": "programming_languages",
        "sources": ["github-linguist"],
        "canonicals": scope,
        "aliases": {k: v for k, v in aliases.items() if k in scope_set},
        "suggest_pool": suggest,
        "suggest_policy": suggest_policy,
        "inventory": inventory,
        "decline_pool": _dedupe_preserve(decline)[:200],
        "meta": {
            "n_canonicals": len(scope),
            "n_suggest": len(suggest),
            "n_inventory": len(inventory),
            "n_decline": min(200, len(decline)),
        },
    }
    _write_pool(PROCESSED_DIR / "programming_languages.json", payload)
    return payload


def normalize_job_titles() -> dict:
    occ_path = RAW_DIR / "onet_occupation_data.txt"
    jt_path = RAW_DIR / "onet_job_titles.txt"

    # Occupation Data: O*NET-SOC Code, Title, Description
    code_to_title: dict[str, str] = {}
    with occ_path.open(encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            code = (row.get("O*NET-SOC Code") or "").strip()
            title = (row.get("Title") or "").strip()
            if code and title:
                code_to_title[code] = title

    aliases: dict[str, list[str]] = defaultdict(list)
    with jt_path.open(encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            code = (row.get("O*NET-SOC Code") or "").strip()
            job = (row.get("Job Title") or "").strip()
            short = (row.get("Short Title") or "").strip()
            title = code_to_title.get(code)
            if not title or not job:
                continue
            if job.lower() != title.lower():
                aliases[title].append(job)
            if short and short.lower() not in {"n/a", "na"} and short.lower() != title.lower():
                aliases[title].append(short)

    # Cap aliases per title for committed size
    aliases_out = {
        t: _dedupe_preserve(v)[:12]
        for t, v in aliases.items()
        if t in set(code_to_title.values())
    }
    inventory = _dedupe_preserve(list(code_to_title.values()))
    scope, suggest, suggest_policy = partition_same_source_inventory(
        inventory,
        scope_n=min(150, max(50, len(inventory) // 6)),
        source="onet-job-titles",
        rule=(
            "Scope = first N alphabetically of O*NET Occupation Data titles; "
            "suggest = remaining occupation titles from the same O*NET release."
        ),
    )
    scope_set = set(scope)
    payload = {
        "domain": "job_titles",
        "sources": ["onet-job-titles"],
        "canonicals": scope,
        "aliases": {k: v for k, v in aliases_out.items() if k in scope_set},
        "suggest_pool": suggest,
        "suggest_policy": suggest_policy,
        "inventory": inventory,
        "meta": {
            "n_canonicals": len(scope),
            "n_suggest": len(suggest),
            "n_inventory": len(inventory),
            "n_with_aliases": sum(1 for k in scope_set if k in aliases_out),
        },
    }
    _write_pool(PROCESSED_DIR / "job_titles.json", payload)
    return payload


_PRODUCE_SEEDS = {
    "apple", "apples", "apricot", "apricots", "avocado", "avocadoes", "avocados",
    "banana", "bananas", "blackberry", "blackberries", "blueberry", "blueberries",
    "broccoli", "cabbage", "carrot", "carrots", "cauliflower", "celery", "cherry",
    "cherries", "corn", "cucumber", "cucumbers", "eggplant", "fig", "figs",
    "garlic", "grape", "grapes", "grapefruit", "kale", "kiwi", "kiwifruit",
    "lemon", "lemons", "lettuce", "lime", "limes", "mango", "mangoes", "mangos",
    "mushroom", "mushrooms", "onion", "onions", "orange", "oranges", "papaya",
    "peach", "peaches", "pear", "pears", "peas", "pepper", "peppers", "pineapple",
    "plum", "plums", "potato", "potatoes", "pumpkin", "radish", "radishes",
    "raspberry", "raspberries", "spinach", "squash", "strawberry", "strawberries",
    "sweet potato", "tomato", "tomatoes", "watermelon", "zucchini", "asparagus",
    "beet", "beets", "brussels sprouts", "cantaloupe", "cranberry", "cranberries",
    "dates", "fennel", "ginger", "guava", "honeydew", "leek", "leeks", "nectarine",
    "okra", "parsley", "pomegranate", "rhubarb", "rutabaga", "shallot", "shallots",
    "turnip", "yam", "yams", "artichoke", "arugula", "basil", "bean", "beans",
    "bok choy", "chard", "cilantro", "collard", "collards", "cress", "dill",
    "endive", "jicama", "kohlrabi", "lentil", "lentils", "mint", "mustard greens",
    "okra", "oregano", "parsnip", "parsnips", "plantain", "plantains", "pummelo",
    "quince", "romaine", "rosemary", "sage", "scallion", "scallions", "thyme",
    "tomatillo", "watercress", "yuca", "cassava", "chickpea", "chickpeas",
    "edamame", "soybean", "soybeans", "tangerine", "clementine", "persimmon",
    "dragon fruit", "passion fruit", "starfruit", "lychee", "coconut",
}


def _singularize_produce(token: str) -> str:
    t = token.lower().strip()
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith("oes") and len(t) > 4:
        return t[:-2]
    if t.endswith("ses") and len(t) > 4:
        return t[:-2]
    if t.endswith("s") and not t.endswith("ss") and len(t) > 3:
        return t[:-1]
    return t


def _is_produce_desc(desc: str) -> bool:
    if NON_PRODUCE_HINT.search(desc):
        return False
    head = desc.split(",")[0].strip().lower()
    if head in _PRODUCE_SEEDS or _singularize_produce(head) in _PRODUCE_SEEDS:
        return True
    # multiword heads: "Sweet potatoes" / "Brussels sprouts"
    if head in _PRODUCE_SEEDS:
        return True
    parts = head.split()
    if parts and (_singularize_produce(parts[0]) in _PRODUCE_SEEDS or parts[0] in _PRODUCE_SEEDS):
        return True
    if PRODUCE_CAT.search(desc) and not re.search(
        r"\b(flour|butter|milk|juice|oil|sauce|bread|cheese|yogurt)\b", desc, re.I
    ):
        return True
    return False


def normalize_fruits_vegetables() -> dict:
    path = RAW_DIR / "fdc_foundation_foods.json"
    foods = json.loads(path.read_text(encoding="utf-8"))
    produce_canon: dict[str, list[str]] = {}
    decline = []

    for food in foods:
        desc = (food.get("description") or food.get("lowercaseDescription") or "").strip()
        if not desc:
            continue

        if not _is_produce_desc(desc):
            decline.append(desc)
            continue

        head = desc.split(",")[0].strip()
        head = re.sub(r"\s+", " ", head)
        if len(head) < 2:
            continue
        # Collapse plural heads to a readable singular display form when possible
        singular = _singularize_produce(head)
        if singular in _PRODUCE_SEEDS:
            canon = singular.title() if " " not in singular else singular[:1].upper() + singular[1:]
            # Prefer conventional casing for known seeds
            for seed in _PRODUCE_SEEDS:
                if seed == singular:
                    canon = seed.title() if seed not in {"bok choy"} else "Bok choy"
                    break
        else:
            canon = head[:1].upper() + head[1:] if head.islower() else head

        produce_canon.setdefault(canon, [])
        if desc != canon and desc not in produce_canon[canon]:
            produce_canon[canon].append(desc)
        if head != canon and head not in produce_canon[canon]:
            produce_canon[canon].append(head)

    # Ensure seed coverage even when FDC page is thin / rate-limited
    for seed in sorted(_PRODUCE_SEEDS):
        if " " not in seed and seed.endswith("s") and _singularize_produce(seed) != seed:
            continue  # skip plural seed forms
        canon = seed.title() if seed not in {"bok choy"} else "Bok choy"
        produce_canon.setdefault(canon, [])

    canonicals = _dedupe_preserve(list(produce_canon.keys()))
    canonicals = [c for c in canonicals if len(c) <= 40][:300]
    aliases = {
        c: produce_canon.get(c, [])[:8]
        for c in canonicals
        if produce_canon.get(c)
    }

    inventory = _dedupe_preserve(canonicals)
    scope_n = min(60, max(25, len(inventory) // 2)) if len(inventory) >= 40 else max(
        10, len(inventory) // 2
    )
    if len(inventory) < 20:
        # Thin FDC slice: keep all as scope; suggest stays empty until rebuild has more rows.
        scope, suggest, suggest_policy = inventory, [], {
            "kind": "same_source_holdout",
            "source": "usda-fdc",
            "rule": "Inventory too small to hold out suggest rows; all produce kept in scope.",
            "scope_n": len(inventory),
            "suggest_n": 0,
            "inventory_n": len(inventory),
        }
    else:
        scope, suggest, suggest_policy = partition_same_source_inventory(
            inventory,
            scope_n=scope_n,
            source="usda-fdc",
            rule=(
                "Scope = first N alphabetically of USDA FDC produce names; "
                "suggest = remaining produce from the same FDC extract "
                "(non-produce foods go to decline_pool)."
            ),
        )
    scope_set = set(scope)
    payload = {
        "domain": "fruits_vegetables",
        "sources": ["usda-fdc"],
        "canonicals": scope,
        "aliases": {k: v for k, v in aliases.items() if k in scope_set},
        "suggest_pool": suggest,
        "suggest_policy": suggest_policy,
        "inventory": inventory,
        "decline_pool": _dedupe_preserve(decline)[:150],
        "meta": {
            "n_canonicals": len(scope),
            "n_suggest": len(suggest),
            "n_inventory": len(inventory),
            "n_fdc_rows": len(foods),
        },
    }
    _write_pool(PROCESSED_DIR / "fruits_vegetables.json", payload)
    return payload


def normalize_noise(domain_pools: dict[str, dict]) -> None:
    NOISE_DIR.mkdir(parents=True, exist_ok=True)

    # pandas NA + prompt injections
    _write_pool(
        NOISE_DIR / "decline_baselines.json",
        {
            "domain": "*",
            "sources": ["decline-baselines"],
            "na_tokens": NA_TOKENS,
            "prompt_injections": PROMPT_INJECTIONS,
            "canonicals": [],
            "meta": {
                "n_na": len(NA_TOKENS),
                "n_prompt_injections": len(PROMPT_INJECTIONS),
            },
        },
    )

    # Empirical typos joined to scope + inventory vocabulary
    vocab = set()
    for pool in domain_pools.values():
        for key in ("canonicals", "inventory", "suggest_pool"):
            for c in pool.get(key) or []:
                vocab.add(str(c).lower())
        for als in pool.get("aliases", {}).values():
            for a in als:
                vocab.add(str(a).lower())

    typo_map: dict[str, list[str]] = defaultdict(list)
    typo_sources_used: list[str] = []
    typo_gz = RAW_DIR / "github-typo-corpus.v1.0.0.jsonl.gz"
    if typo_gz.exists():
        print("  scanning GitHub Typo Corpus for scope overlaps...")
        n_lines = 0
        with gzip.open(typo_gz, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                n_lines += 1
                if n_lines > 2_000_000:
                    break
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                edits = obj.get("edits") or []
                if not isinstance(edits, list):
                    continue
                for ed in edits:
                    if not isinstance(ed, dict) or not ed.get("is_typo"):
                        continue
                    src_obj = ed.get("src") or {}
                    tgt_obj = ed.get("tgt") or {}
                    src = (src_obj.get("text") if isinstance(src_obj, dict) else src_obj) or ""
                    tgt = (tgt_obj.get("text") if isinstance(tgt_obj, dict) else tgt_obj) or ""
                    src, tgt = str(src).strip(), str(tgt).strip()
                    if not src or not tgt or " " in tgt:
                        continue
                    if tgt.lower() in vocab and src.lower() != tgt.lower() and " " not in src:
                        typo_map[tgt].append(src)
        print(f"  scanned {n_lines:,} typo-corpus lines; {len(typo_map)} targets hit")
        typo_sources_used.append("github-typo-corpus")
    else:
        print("  GitHub Typo Corpus dump missing; using Norvig + Wikipedia fallbacks")

    norvig = RAW_DIR / "norvig_spell_errors.txt"
    if norvig.exists():
        for line in norvig.read_text(encoding="utf-8", errors="replace").splitlines():
            if ":" not in line:
                continue
            correct, rest = line.split(":", 1)
            correct = correct.strip()
            if not correct or correct.lower() not in vocab:
                continue
            for miss in rest.split(","):
                miss = miss.strip()
                if miss and miss.lower() != correct.lower():
                    typo_map[correct].append(miss)
        typo_sources_used.append("norvig-spell-errors")

    wiki_html = RAW_DIR / "wikipedia_common_misspellings.html"
    if wiki_html.exists():
        text = wiki_html.read_text(encoding="utf-8", errors="replace")
        pres = re.findall(r"<pre[^>]*>(.*?)</pre>", text, flags=re.I | re.S)
        blob = "\n".join(pres) if pres else text
        blob = blob.replace("&gt;", ">").replace("&lt;", "<").replace("&amp;", "&")
        for miss, correct in re.findall(
            r"(?m)^([A-Za-z][A-Za-z0-9'\-]*)\s*->\s*([A-Za-z][A-Za-z0-9'\-, ]+)$",
            blob,
        ):
            for c in correct.split(","):
                c = c.strip()
                if " " in c:
                    continue
                if c.lower() in vocab and miss.lower() != c.lower():
                    typo_map[c].append(miss)
        typo_sources_used.append("wikipedia-common-misspellings")

    # Drop tiny / ambiguous targets (e.g. "And", "Dr") that collide with scope aliases.
    empirical = {
        k: _dedupe_preserve(v)[:20]
        for k, v in sorted(typo_map.items())
        if v and len(k) >= 4 and " " not in k
    }
    _write_pool(
        NOISE_DIR / "empirical_typos.json",
        {
            "domain": "*",
            "sources": typo_sources_used or ["github-typo-corpus"],
            "typos_by_target": empirical,
            "canonicals": [],
            "meta": {
                "n_targets": len(empirical),
                "note": (
                    "Upstream GitHub Typo Corpus S3 dump returned 404 at build time; "
                    "Norvig/Wikipedia used as empirical fallback overlapping scope vocab."
                    if "github-typo-corpus" not in typo_sources_used
                    else "Joined GitHub Typo Corpus is_typo edits to scope vocabulary."
                ),
            },
        },
    )

    # nlpaug-generated ladder samples for a few domains (seeded, small, committed)
    try:
        from .nlpaug_ladder import build_typo_ladders

        ladders = build_typo_ladders(domain_pools, seed=42, per_domain=40)
        _write_pool(
            NOISE_DIR / "nlpaug_typo_ladders.json",
            {
                "domain": "*",
                "sources": ["nlpaug"],
                "ladders": ladders,
                "canonicals": [],
                "meta": {"seed": 42, "per_domain": 40},
            },
        )
    except Exception as e:  # noqa: BLE001 — keep normalize robust offline
        print(f"  WARN: nlpaug ladders failed: {e}")


def _dedupe_preserve(items: list[str]) -> list[str]:
    seen = set()
    out = []
    for x in items:
        x = (x or "").strip()
        if not x:
            continue
        key = x.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(x)
    return out


def normalize_all() -> None:
    if not (RAW_DIR / "_fetch_stamp.json").exists() and not (RAW_DIR / "iso_3166-1.json").exists():
        raise SystemExit("No raw data found. Run: python -m tools.representative_data.fetch")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    pools = {}
    print("== countries ==")
    pools["countries"] = normalize_countries()
    print("== currencies ==")
    pools["currencies"] = normalize_currencies()
    print("== cities ==")
    pools["cities"] = normalize_cities()
    print("== colors ==")
    pools["colors"] = normalize_colors()
    print("== chemical_elements ==")
    pools["chemical_elements"] = normalize_elements()
    print("== programming_languages ==")
    pools["programming_languages"] = normalize_programming_languages()
    print("== job_titles ==")
    pools["job_titles"] = normalize_job_titles()
    print("== fruits_vegetables ==")
    pools["fruits_vegetables"] = normalize_fruits_vegetables()
    print("== noise ==")
    normalize_noise(pools)

    index = {
        "domains": {
            k: {
                "path": f"{k}.json",
                "n_canonicals": len(v.get("canonicals", [])),
                "n_suggest": len(v.get("suggest_pool") or []),
                "suggest_policy": v.get("suggest_policy"),
                "sources": v.get("sources", []),
            }
            for k, v in pools.items()
        },
        "noise": [
            "noise/decline_baselines.json",
            "noise/empirical_typos.json",
            "noise/nlpaug_typo_ladders.json",
        ],
        "labels": "labels/",
        "curated_fallback_domains": ["animals", "departments"],
    }
    (PROCESSED_DIR / "index.json").write_text(
        json.dumps(index, indent=2) + "\n", encoding="utf-8"
    )
    print("normalize complete.")

    from .materialize_labels import materialize_all

    print("== materialize labels ==")
    materialize_all()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    normalize_all()


if __name__ == "__main__":
    if __package__ is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from tools.representative_data.normalize import main as _main
        _main()
    else:
        main()
