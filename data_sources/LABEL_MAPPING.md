# Source → label mapping (acceptance / suggestion / decline)

This document is the contract for how the 12 representative sources become
usable gold for the thesis harness. The four outcomes match
`generate_data.py` / `large_tests/`:

| Label folder / scenario | Meaning |
|-------------------------|---------|
| `accept_without_renaming` | Input is **byte-identical** to a `scope.csv` item |
| `accept_with_renaming` | Input is a **surface variant** of a scope item (alias, code, typo, casing) |
| `suggestion` | Input is a **real same-domain entity** that is **not** in scope |
| `decline` | Null / junk / adversarial / **wrong category** |

Materialized files live under:

```text
data_sources/processed/labels/<domain>/
  scope.csv
  accept_without_renaming.jsonl
  accept_with_renaming.jsonl
  suggestion.jsonl
  decline.jsonl
  policy.json
```

Every JSONL row includes `source` and `rule` so you can audit provenance.
**Suggestion rows always come from the dataset inventory itself** (held out of
scope), never from inventing fake entities in the generator.

Rebuild:

```bash
python -m tools.representative_data normalize   # also materializes labels/
# or
python -m tools.representative_data materialize
```

---

## Suggest is dataset-native (read this first)

For every domain, `suggestion.jsonl` is built only from entities that:

1. Appear in the upstream source extract, and  
2. Are deliberately **excluded** from that domain’s `scope.csv`, and  
3. Carry a `suggest_policy` explaining the holdout rule.

There are two holdout kinds:

| Kind | Meaning | Example |
|------|---------|---------|
| `same_source_holdout` | Same file/list split into scope vs remainder | ISO 3166-1 countries A… vs remaining names |
| `same_source_rank_holdout` | Same dump, ranked split | GeoNames top-400 cities vs next-400 |
| `cross_source_same_domain` | Scope from source A, suggest from source B, same domain | CSS named colors vs xkcd colloquial colors |

If `suggest_pool` were empty, materialization **fails** on purpose so we never
silently fall back to opaque random holdouts inside `generate_data.py`.

---

## Per-domain mapping

### countries — Debian iso-codes + Unicode CLDR

| Label | How it is produced |
|-------|--------------------|
| **accept_without_renaming** | Scope country names from Debian `iso_3166-1.json` (first N alphabetically). |
| **accept_with_renaming** | ISO alpha-2 / alpha-3 codes; CLDR localized territory labels (de/fr/pl/en variants); empirical/nlpaug typos of scope names. |
| **suggestion** | **Remaining ISO 3166-1 English names** from the same Debian inventory after the alphabetical scope cut. |
| **decline** | Shared NA / missing-value tokens (plus cross-domain use elsewhere). |

**Suggest policy:** `same_source_holdout` on `debian-iso-codes`.

---

### cities — GeoNames

| Label | How it is produced |
|-------|--------------------|
| **accept_without_renaming** | Top 400 cities by population (`cities15000`). |
| **accept_with_renaming** | ASCII name variants from GeoNames; nlpaug/empirical typos. |
| **suggestion** | **Next 400 cities** from the same `cities15000` dump (ranks 401–800). |
| **decline** | Admin1 region names from `admin1CodesASCII.txt` (wrong category for a city scope) + NA tokens. |

**Suggest policy:** `same_source_rank_holdout` on `geonames:cities15000`.

---

### currencies — Unicode CLDR

| Label | How it is produced |
|-------|--------------------|
| **accept_without_renaming** | First N CLDR English currency display names (alphabetical scope). |
| **accept_with_renaming** | Alphabetic codes / symbols from CLDR; typos. |
| **suggestion** | **Remaining CLDR currencies** from the same `currencies.json`. |
| **decline** | NA / missing-value tokens. |

**Suggest policy:** `same_source_holdout` on `unicode-cldr`.

---

### colors — CSS Color Module 4 + xkcd

| Label | How it is produced |
|-------|--------------------|
| **accept_without_renaming** | CSS named colors in scope. |
| **accept_with_renaming** | Lowercase / UPPERCASE / soft-spaced CSS forms; typos. |
| **suggestion** | **xkcd survey names that are not CSS named colors** (e.g. `blurple`, `dust`). |
| **decline** | NA / missing-value tokens. |

**Suggest policy:** `cross_source_same_domain` — scope=`css-colors`, suggest=`xkcd-colors`.  
This is the clearest suggest case: suggest entities are literally another dataset’s rows in the same domain.

---

### chemical_elements — PubChem

| Label | How it is produced |
|-------|--------------------|
| **accept_without_renaming** | First N PubChem element names (alphabetical scope). |
| **accept_with_renaming** | Element symbols; US/UK spelling pairs; typos. |
| **suggestion** | **Remaining PubChem elements** from the same periodic-table JSON. |
| **decline** | NA / missing-value tokens. |

**Suggest policy:** `same_source_holdout` on `pubchem-elements`.

---

### fruits_vegetables — USDA FDC

| Label | How it is produced |
|-------|--------------------|
| **accept_without_renaming** | First N produce names from the FDC Foundation extract. |
| **accept_with_renaming** | Noisy FDC descriptors (e.g. `Apples, fuji, with skin, raw`); typos. |
| **suggestion** | **Remaining produce names** from the same FDC extract. |
| **decline** | Non-produce FDC foods (fish, dairy, etc.) + NA tokens. |

**Suggest policy:** `same_source_holdout` on `usda-fdc`.

---

### job_titles — O\*NET

| Label | How it is produced |
|-------|--------------------|
| **accept_without_renaming** | First N O\*NET Occupation Data titles. |
| **accept_with_renaming** | O\*NET Job Title / Short Title alternates for those occupations; typos. |
| **suggestion** | **Remaining O\*NET occupation titles** from the same release. |
| **decline** | NA / missing-value tokens. |

**Suggest policy:** `same_source_holdout` on `onet-job-titles`.

---

### programming_languages — GitHub Linguist

| Label | How it is produced |
|-------|--------------------|
| **accept_without_renaming** | First N Linguist `type: programming` names. |
| **accept_with_renaming** | Linguist aliases / extensions / interpreters; typos. |
| **suggestion** | **Remaining `type: programming` languages** from the same `languages.yml`. |
| **decline** | Linguist `type: data|markup|prose` entries (wrong category) + NA tokens. |

**Suggest policy:** `same_source_holdout` on `github-linguist`.

---

## Cross-cutting sources (not domain inventories)

These do **not** define scope; they only feed rename/decline rows.

### nlpaug
- **accept_with_renaming only** — seeded Keyboard/OCR/Split augmentations of scope strings.
- Not used for suggestion (would blur “real entity” vs “noisy form”).

### Empirical typos (GitHub Typo Corpus / Norvig / Wikipedia fallback)
- **accept_with_renaming only** — misspellings whose correction overlaps scope vocabulary.
- Upstream GTC S3 dump may 404; Norvig + Wikipedia are documented fallbacks.

### decline-baselines (pandas NA tokens)
- **decline only** (with one optional trap: `NA` can be acceptance for Namibia in countries when configured separately).
- Prompt-injection / jailbreak strings are **not** included (out of thesis scope).

---

## Domains still curated in `generate_data.py`

| Domain | Why |
|--------|-----|
| `animals` | No adopted open vernacular inventory among the 12 sources. |
| `departments` | Corporate departments ≠ NAICS/ISIC industries. |

---

## How this plugs into generation

```bash
python generate_data.py                 # default path
python generate_data.py --legacy-curated  # old hard-coded pools only
```

`generate_data.py` loads `canonicals` as scope and **`suggest_pool` from the
processed JSON** (the same lists materialized into `labels/*/suggestion.jsonl`).
The generator must not invent suggest entities for these eight domains.

Check a domain quickly:

```bash
python - <<'PY'
import json
from pathlib import Path
p = Path("data_sources/processed/labels/colors/policy.json")
print(json.dumps(json.loads(p.read_text()), indent=2)[:1200])
PY
```
