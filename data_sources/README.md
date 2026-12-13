# Representative external data sources

Twelve sources wired for the thesis harness. They build compact
`processed/*.json` pools that `generate_data.py` can load for
`scope.csv` / acceptance aliases / suggest holdouts / decline traps.

## The 12 sources

| # | ID | Feeds | License |
|---|----|-------|---------|
| 1 | `debian-iso-codes` | countries | LGPL-2.1 |
| 2 | `unicode-cldr` | countries aliases, currencies | Unicode-3.0 |
| 3 | `geonames` | cities (+ admin1 decline) | CC BY 4.0 |
| 4 | `css-colors` | colors scope | W3C open standard |
| 5 | `xkcd-colors` | colors suggest | CC0-1.0 |
| 6 | `usda-fdc` | fruits_vegetables | CC0-1.0 |
| 7 | `pubchem-elements` | chemical_elements | Public domain |
| 8 | `onet-job-titles` | job_titles | CC BY 4.0 |
| 9 | `github-linguist` | programming_languages | MIT |
| 10 | `nlpaug` | acceptance typo ladders | MIT |
| 11 | `github-typo-corpus` (+ Norvig/Wikipedia if S3 404) | empirical acceptance typos | permissive-repo mix / public list / CC BY-SA |
| 12 | `decline-baselines` | NA tokens + prompt-injection decline | pandas / Apache-2.0 / MIT |

`animals` and `departments` stay on the curated pools inside
`generate_data.py` (no good open taxonomy among the 12).

## Build

```bash
# from repo root, with deps installed (see requirements.txt)
python -m tools.representative_data build
```

Or step-wise:

```bash
python -m tools.representative_data fetch
python -m tools.representative_data normalize      # also materializes labels/
python -m tools.representative_data materialize   # labels only
```

- `raw/` — downloaded dumps (gitignored)
- `processed/*.json` — domain pools with **dataset-native `suggest_pool`**
- `processed/labels/<domain>/` — explicit 4-outcome files + `policy.json`
- `LABEL_MAPPING.md` — **how each source maps to accept / suggest / decline**
- `manifest.json` — machine-readable source registry

## Use in gold generation

```bash
python generate_data.py --from-processed
```

Without the flag, `generate_data.py` keeps the legacy hard-coded pools
(bit-identical to prior runs at `SEED=42`).

## Attribution

See `ATTRIBUTION.md`. Give GeoNames / O*NET / CLDR / iso-codes credit
when redistributing derived gold.
