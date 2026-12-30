"""Seeded generator for large_tests/ from representative pools.

Builds the default harness suite from data_sources/processed/ (8 domains)
plus curated animals/departments (no adopted representative source).

Outcomes match LABEL_MAPPING.md:
    - accept_without_renaming / accept_with_renaming / suggestion / decline
    - suggestion entities for the 8 domains are dataset-native holdouts
    - scope_scaling/ cities_{100,150,200,250} for exp06 (GeoNames pool)

    python generate_data.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys

SEED = 42
OUT_ROOT = "large_tests"
SCOPE_SIZES = (100, 150, 200, 250)
SCOPE_SCALING_INPUTS = 100

SUGGEST_POOLS: dict[str, list[str]] = {}
DECLINE_EXTRA: list[str] = []


def _lines(block):
    return [ln.strip() for ln in block.strip().splitlines() if ln.strip()]


def _pool(block):
    """Parse 'Canonical|Alias1|Alias2' lines -> (canonicals, {canonical: [aliases]})."""
    canonicals, aliases = [], {}
    for ln in _lines(block):
        parts = [p.strip() for p in ln.split("|")]
        canonicals.append(parts[0])
        if len(parts) > 1:
            aliases[parts[0]] = parts[1:]
    assert len(set(c.lower() for c in canonicals)) == len(canonicals), "duplicate canonicals"
    return canonicals, aliases


# Domains without an adopted representative source (kept curated).
ANIMALS, ANIMAL_ALIASES = _pool("""
Aardvark
Alligator
Alpaca
Anteater
Antelope
Armadillo
Baboon
Badger
Bat
Bear
Beaver
Bison
Boar
Butterfly
Camel
Capybara
Caribou
Cassowary
Cat
Caterpillar
Chameleon
Cheetah
Chicken
Chimpanzee
Chinchilla
Chipmunk
Cobra
Cockatoo
Condor
Cougar
Cow
Coyote
Crab
Crane
Crocodile
Crow
Deer
Dingo
Dog
Dolphin
Donkey
Dove
Dragonfly
Duck
Eagle
Echidna
Eel
Elephant
Elk
Emu
Falcon
Ferret
Finch
Flamingo
Fox
Frog
Gazelle
Gecko
Gerbil
Gibbon
Giraffe
Goat
Goose
Gorilla
Grasshopper
Hamster
Hare
Hawk
Hedgehog
Heron
Hippopotamus
Hornet
Horse
Hummingbird
Hyena
Ibex
Iguana
Impala
Jackal
Jaguar
Jellyfish
Kangaroo
Kingfisher
Kiwi
Koala
Komodo Dragon
Kudu
Ladybug
Lemming
Lemur
Leopard
Lion
Lizard
Llama
Lobster
Lynx
Macaw
Magpie
Manatee
Mandrill
Meerkat
Mole
Mongoose
Monkey
Moose
Mosquito
Mouse
Mule
Narwhal
Newt
Nightingale
Ocelot
Octopus
Okapi
Opossum
Orangutan
Ostrich
Otter
Owl
Ox
Oyster
Panda
Pangolin
Panther
Parrot
Peacock
Pelican
Penguin
Pheasant
Pig
Pigeon
Platypus
Porcupine
Puffin
Puma
Quail
Rabbit
Raccoon
Rat
Rattlesnake
Raven
Reindeer
Rhinoceros
Rooster
Scorpion
Seahorse
Seal
Shark
Sheep
Skunk
Sloth
Snail
Sparrow
Squid
Squirrel
Starfish
Stork
Swan
Tapir
Tarantula
Tiger
Toad
Toucan
Turtle
Vulture
Wallaby
Walrus
Wasp
Weasel
Whale
Wolf
Wolverine
Wombat
Woodpecker
Yak
Zebra
""")


DEPARTMENTS, DEPARTMENT_ALIASES = _pool("""
Human Resources|HR
Information Technology|IT
Research and Development|R&D
Quality Assurance|QA
Public Relations|PR
Operations|Ops
Marketing
Sales
Finance
Accounting
Legal
Procurement
Customer Support
Customer Success
Engineering
Product Management
Design
Data Analytics
Business Development|Biz Dev
Supply Chain
Logistics
Manufacturing
Facilities
Security
Compliance
Internal Audit
Treasury
Payroll
Recruiting
Learning and Development|L&D
Corporate Communications|Comms
Investor Relations
Strategy
Risk Management
Health and Safety
Administration
Field Services
Partnerships
Merchandising
Category Management
""")


PLACEHOLDERS = [
    "N/A", "NA", "N.A.", "null", "None", "nil", "-", "--", "?", "??", "???",
    "Unknown", "TBD", "TBA", "missing", "undefined", "(empty)", "(blank)",
    "NaN", "#N/A", "#REF!", "no data", "not applicable", "xxx", "12345", "0",
    "true", "false", "...", "void",
]

_SENT_SUBJECTS = [
    "I", "My neighbor", "The intern", "Nobody", "The customer",
    "Our team", "The previous vendor", "Someone", "The manager", "A stranger",
]
_SENT_PREDICATES = [
    "accidentally typed this into the wrong field",
    "left this comment during testing",
    "wrote a long note about their weekend plans",
    "pasted the wrong clipboard content here",
    "described their favorite movie in this cell",
    "entered free text instead of a valid option",
]
SENTENCES = [f"{s} {p}" for s in _SENT_SUBJECTS for p in _SENT_PREDICATES]

NOISE_SUFFIXES = ["!@#", "##", "??", "!!", "***"]

DOMAINS: dict[str, tuple[list[str], dict[str, list[str]]]] = {
    "animals": (ANIMALS, ANIMAL_ALIASES),
    "departments": (DEPARTMENTS, DEPARTMENT_ALIASES),
}


def apply_processed_pools() -> None:
    """Load data_sources/processed for the 8 representative domains."""
    global DOMAINS, PLACEHOLDERS, SUGGEST_POOLS, DECLINE_EXTRA

    repo_root = os.path.dirname(os.path.abspath(__file__))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from tools.representative_data.load_pools import (
        enrich_aliases_with_noise,
        load_decline_baselines,
        load_domain_pool,
        processed_ready,
    )

    if not processed_ready():
        raise SystemExit(
            "processed pools missing. Run: python -m tools.representative_data build"
        )

    mapping = {
        "countries": "countries",
        "cities": "cities",
        "currencies": "currencies",
        "colors": "colors",
        "chemical_elements": "chemical_elements",
        "fruits_vegetables": "fruits_vegetables",
        "job_titles": "job_titles",
        "programming_languages": "programming_languages",
    }
    new_domains = dict(DOMAINS)
    suggest_pools: dict[str, list[str]] = {}
    decline_extra: list[str] = []

    for domain_key, file_key in mapping.items():
        cans, aliases, suggest, decline = load_domain_pool(file_key)
        aliases = enrich_aliases_with_noise(aliases, cans)
        can_set = {c.lower() for c in cans}
        aliases = {k: v for k, v in aliases.items() if k.lower() in can_set}
        new_domains[domain_key] = (cans, aliases)
        suggest_pools[domain_key] = suggest
        decline_extra.extend(decline)

    DOMAINS = new_domains
    SUGGEST_POOLS = suggest_pools
    DECLINE_EXTRA = list(dict.fromkeys(decline_extra))

    na_tokens = load_decline_baselines()
    if na_tokens:
        PLACEHOLDERS = list(dict.fromkeys([*na_tokens, *PLACEHOLDERS]))

    missing_suggest = [d for d, rows in SUGGEST_POOLS.items() if not rows]
    if missing_suggest:
        raise SystemExit(
            "Processed suggest pools missing for: "
            + ", ".join(missing_suggest)
            + ". See data_sources/LABEL_MAPPING.md"
        )
    print(
        "Loaded processed pools for:",
        ", ".join(sorted(mapping)),
        f"(suggest from dataset holdouts; +{len(DECLINE_EXTRA)} decline strings)",
    )


def _typo_swap(s, rng):
    idxs = [i for i in range(len(s) - 1) if s[i].isalpha() and s[i + 1].isalpha()]
    if not idxs:
        return None
    i = rng.choice(idxs)
    return s[:i] + s[i + 1] + s[i] + s[i + 2:]


def _typo_drop(s, rng):
    idxs = [i for i in range(len(s)) if s[i].isalpha()]
    if len(idxs) < 4:
        return None
    i = rng.choice(idxs[1:])
    return s[:i] + s[i + 1:]


def _typo_double(s, rng):
    idxs = [i for i in range(len(s)) if s[i].isalpha()]
    if not idxs:
        return None
    i = rng.choice(idxs)
    return s[:i] + s[i] + s[i:]


def make_variants(canonical, aliases, rng, scope_lower, taken_lower, count=1):
    strategies = []
    for alias in aliases.get(canonical, []):
        strategies.append(("alias", alias))
    strategies += [("upper", None), ("lower", None), ("noise", None),
                   ("swap", None), ("drop", None), ("double", None)]
    rng.shuffle(strategies)

    out = []
    for kind, alias in strategies:
        if len(out) >= count:
            break
        if kind == "alias":
            candidate = alias
        elif kind == "upper":
            candidate = canonical.upper()
        elif kind == "lower":
            candidate = canonical.lower()
        elif kind == "noise":
            candidate = canonical + rng.choice(NOISE_SUFFIXES)
        elif kind == "swap":
            candidate = _typo_swap(canonical, rng)
        elif kind == "drop":
            candidate = _typo_drop(canonical, rng)
        else:
            candidate = _typo_double(canonical, rng)

        if not candidate or candidate == canonical:
            continue
        low = candidate.lower()
        if kind not in ("upper", "lower") and low in scope_lower:
            continue
        if low in taken_lower:
            continue
        taken_lower.add(low)
        out.append(candidate)
    return out


def make_gibberish(rng, n, taken_lower):
    consonants = "bcdfghjklmnpqrstvwxz"
    out = []
    while len(out) < n:
        s = "".join(rng.choice(consonants) for _ in range(rng.randint(6, 14)))
        if s not in taken_lower:
            taken_lower.add(s)
            out.append(s)
    return out


def write_case(path, scope, rows):
    """rows: list of (raw_value, state, value, alt_state, alt_value)."""
    os.makedirs(path, exist_ok=True)
    seen_scope, scope_unique = set(), []
    for s in scope:
        if s.lower() not in seen_scope:
            seen_scope.add(s.lower())
            scope_unique.append(s)
    scope = scope_unique
    seen = set()
    unique_rows = []
    for r in rows:
        key = r[0].strip().lower()
        if key in seen:
            continue
        seen.add(key)
        unique_rows.append(r)

    with open(os.path.join(path, "scope.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scope_value"])
        for s in scope:
            w.writerow([s])
    with open(os.path.join(path, "input_data.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["raw_value"])
        for r in unique_rows:
            w.writerow([r[0]])
    with open(os.path.join(path, "expected.jsonl"), "w", encoding="utf-8") as f:
        for r in unique_rows:
            allowed = [_gold_entry(r[1], r[2])]
            if r[3]:
                allowed.append(_gold_entry(r[3], r[4]))
            f.write(json.dumps({"raw_value": r[0], "allowed": allowed}) + "\n")
    return len(unique_rows)


def _gold_entry(state, value):
    if state == "decline":
        return {"state": "decline", "value": {"mode": "empty"}}
    if state == "suggest":
        return {"state": "suggest", "value": {"mode": "same_referent_as_input"}}
    return {"state": "acceptance", "value": {"mode": "one_of", "items": [value]}}


def write_scope_scaling(rng: random.Random) -> int:
    """Nested city scopes for exp06 (GeoNames representative pool, size ≥ 250)."""
    cities = DOMAINS["cities"][0]
    if len(cities) < max(SCOPE_SIZES):
        raise SystemExit(
            f"Need >= {max(SCOPE_SIZES)} cities for scope_scaling; got {len(cities)}"
        )
    ordered = cities[:]
    rng.shuffle(ordered)
    max_scope = ordered[: max(SCOPE_SIZES)]
    # Shared inputs: first SCOPE_SCALING_INPUTS of the largest nested scope
    # so acceptance gold stays valid as scope grows.
    shared_inputs = max_scope[:SCOPE_SCALING_INPUTS]
    total = 0
    for n in SCOPE_SIZES:
        scope = max_scope[:n]
        rows = [(item, "acceptance", item, "", "") for item in shared_inputs]
        total += write_case(
            os.path.join(OUT_ROOT, "scope_scaling", f"cities_{n}"),
            scope,
            rows,
        )
    return total


def main(argv: list[str] | None = None):
    global OUT_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=None,
        help=f"Output directory (default: {OUT_ROOT})",
    )
    args = parser.parse_args(argv)

    if args.out:
        OUT_ROOT = args.out

    apply_processed_pools()

    rng = random.Random(SEED)
    if os.path.isdir(OUT_ROOT):
        shutil.rmtree(OUT_ROOT)

    counts = {
        "accept_without_renaming": 0,
        "accept_with_renaming": 0,
        "suggestion": 0,
        "decline": 0,
        "mixed": 0,
        "scope_scaling": 0,
    }

    for name, (pool, _aliases) in DOMAINS.items():
        rows = [(item, "acceptance", item, "", "") for item in pool]
        counts["accept_without_renaming"] += write_case(
            os.path.join(OUT_ROOT, "accept_without_renaming", name), pool, rows)

    for name, (pool, aliases) in DOMAINS.items():
        scope_lower = {s.lower() for s in pool}
        taken = set()
        rows = []
        for item in pool:
            for v in make_variants(item, aliases, rng, scope_lower, taken, count=1):
                rows.append((v, "acceptance", item, "", ""))
        counts["accept_with_renaming"] += write_case(
            os.path.join(OUT_ROOT, "accept_with_renaming", name), pool, rows)

    holdouts = {}
    for name, (pool, _aliases) in DOMAINS.items():
        external = SUGGEST_POOLS.get(name) or []
        if external:
            scope_lower = {s.lower() for s in pool}
            heldout = [x for x in external if x.lower() not in scope_lower]
            holdouts[name] = (sorted(pool), sorted(heldout))
        else:
            shuffled = pool[:]
            rng.shuffle(shuffled)
            n_scope = max(5, len(pool) // 6)
            scope_subset, heldout = shuffled[:n_scope], shuffled[n_scope:]
            holdouts[name] = (sorted(scope_subset), sorted(heldout))
        rows = [(item, "suggest", item, "", "") for item in holdouts[name][1]]
        counts["suggestion"] += write_case(
            os.path.join(OUT_ROOT, "suggestion", name), holdouts[name][0], rows)

    decline_pairs = [
        ("colors_scope", "colors", "animals"),
        ("chemical_elements_scope", "chemical_elements", "cities"),
        ("departments_scope", "departments", "fruits_vegetables"),
        ("programming_languages_scope", "programming_languages", "countries"),
        ("currencies_scope", "currencies", "job_titles"),
    ]
    gib_taken = set()
    gibberish = make_gibberish(rng, 250, gib_taken)
    gib_chunks = [gibberish[i::5] for i in range(5)]
    ph_chunks = [PLACEHOLDERS[i::5] for i in range(5)]
    sent_chunks = [SENTENCES[i::5] for i in range(5)]
    extra_chunks = [DECLINE_EXTRA[i::5] for i in range(5)] if DECLINE_EXTRA else [[] for _ in range(5)]
    for i, (name, scope_key, wrong_key) in enumerate(decline_pairs):
        scope = DOMAINS[scope_key][0]
        wrong_category = DOMAINS[wrong_key][0]
        scope_lower = {s.lower() for s in scope}
        inputs = [w for w in wrong_category if w.lower() not in scope_lower]
        inputs += gib_chunks[i] + ph_chunks[i] + sent_chunks[i] + extra_chunks[i]
        rows = [(v, "decline", "", "", "") for v in inputs]
        counts["decline"] += write_case(
            os.path.join(OUT_ROOT, "decline", name), scope, rows)

    mixed_domains = ["colors", "programming_languages", "countries",
                     "animals", "chemical_elements"]
    mixed_scope, mixed_heldout = [], []
    for name in mixed_domains:
        sub, held = holdouts[name]
        mixed_scope += sub
        mixed_heldout += held
    scope_lower = {s.lower() for s in mixed_scope}
    taken = set()
    rows = []
    for item in mixed_scope:
        rows.append((item, "acceptance", item, "", ""))
        taken.add(item.lower())
    alias_union = {}
    for name in mixed_domains:
        alias_union.update(DOMAINS[name][1])
    for item in mixed_scope:
        for v in make_variants(item, alias_union, rng, scope_lower, taken, count=3):
            rows.append((v, "acceptance", item, "", ""))
    for item in rng.sample(mixed_heldout, min(350, len(mixed_heldout))):
        if item.lower() in taken:
            continue
        taken.add(item.lower())
        rows.append((item, "suggest", item, "", ""))
    mixed_pools_lower = set()
    for name in mixed_domains:
        mixed_pools_lower |= {s.lower() for s in DOMAINS[name][0]}
    decline_inputs = make_gibberish(rng, 200, gib_taken)
    decline_inputs += PLACEHOLDERS + SENTENCES
    city_pool = DOMAINS["cities"][0]
    decline_inputs += [
        c for c in rng.sample(city_pool, min(60, len(city_pool)))
        if c.lower() not in mixed_pools_lower
    ]
    for v in decline_inputs:
        if v.lower() in taken:
            continue
        taken.add(v.lower())
        rows.append((v, "decline", "", "", ""))
    rng.shuffle(rows)
    counts["mixed"] += write_case(os.path.join(OUT_ROOT, "mixed"), mixed_scope, rows)

    counts["scope_scaling"] += write_scope_scaling(rng)

    print(f"Seed: {SEED}")
    total = 0
    for scenario, n in counts.items():
        total += n
        # scope_scaling is intentionally smaller (shared 100 inputs × 4 sizes)
        min_n = 100 if scenario == "scope_scaling" else 1000
        flag = "OK " if n >= min_n else "LOW"
        print(f"  [{flag}] {scenario:<28} {n:>5} inputs")
        assert n >= min_n, f"{scenario} has only {n} inputs (< {min_n})"
    print(f"  Total: {total} inputs")


if __name__ == "__main__":
    main(sys.argv[1:])
