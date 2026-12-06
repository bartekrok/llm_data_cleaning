# Attribution for representative data sources

This project redistributes **derived, compact** pools under `data_sources/processed/`,
not full upstream dumps. Upstream licenses still apply to those derivatives.

| Source | Attribution / notice |
|--------|----------------------|
| Debian iso-codes | © iso-codes contributors; LGPL-2.1 |
| Unicode CLDR | © Unicode, Inc. Unicode License v3 |
| GeoNames | Data © GeoNames; CC BY 4.0 — https://www.geonames.org |
| W3C CSS Color Module Level 4 | © W3C; named colors from the open standard |
| xkcd Color Survey | CC0 1.0 — https://xkcd.com/color/rgb/ |
| USDA FoodData Central | U.S. government work / CC0 |
| PubChem Periodic Table | U.S. Government / NIH / NCBI public domain |
| O*NET | U.S. Department of Labor / ETA; CC BY 4.0 — https://www.onetcenter.org |
| GitHub Linguist `languages.yml` | MIT — https://github.com/github-linguist/linguist |
| nlpaug | MIT — https://github.com/makcedward/nlpaug |
| GitHub Typo Corpus | Hagiwara / LREC 2020; collected from permissively licensed repos (S3 dump may be offline) |
| Norvig spell-errors | https://norvig.com/ngrams/spell-errors.txt (empirical typo fallback) |
| Wikipedia common misspellings | CC BY-SA — https://en.wikipedia.org/wiki/Wikipedia:Lists_of_common_misspellings/For_machines |
| pandas NA tokens | Documented defaults from pandas `read_csv` |
| Prompt-injection baselines | Short patterns in the spirit of deepset (Apache-2.0) / Lakera corpora |

Raw downloads under `data_sources/raw/` are gitignored and must be re-fetched
with `python -m tools.representative_data fetch`.
