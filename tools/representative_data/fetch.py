#!/usr/bin/env python3
"""Download raw artifacts for the 12 representative sources."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from .paths import MANIFEST_PATH, RAW_DIR

USER_AGENT = "llm-data-cleaning-representative-data/1.0 (academic thesis harness)"


def _download(url: str, dest: Path, timeout: int = 120) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  skip (exists): {dest.name}")
        return
    print(f"  GET {url}")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
    except urllib.error.HTTPError as e:
        raise SystemExit(f"HTTP {e.code} for {url}") from e
    except urllib.error.URLError as e:
        raise SystemExit(f"URL error for {url}: {e}") from e
    dest.write_bytes(data)
    print(f"  wrote {dest} ({len(data):,} bytes)")


def _unzip(zip_path: Path, member: str | None, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  skip unzip (exists): {dest.name}")
        return
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        if member is None:
            member = names[0]
        if member not in names:
            raise SystemExit(f"{member} not in {zip_path}; have {names[:5]}")
        dest.write_bytes(zf.read(member))
        print(f"  extracted {member} -> {dest}")


def fetch_all(force: bool = False) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    if force:
        for p in RAW_DIR.rglob("*"):
            if p.is_file():
                p.unlink()

    print("== debian-iso-codes ==")
    _download(
        "https://salsa.debian.org/iso-codes-team/iso-codes/-/raw/main/data/iso_3166-1.json",
        RAW_DIR / "iso_3166-1.json",
    )

    print("== unicode-cldr ==")
    cldr = {
        "cldr_territories_en.json": (
            "https://raw.githubusercontent.com/unicode-org/cldr-json/main/"
            "cldr-json/cldr-localenames-full/main/en/territories.json"
        ),
        "cldr_currencies_en.json": (
            "https://raw.githubusercontent.com/unicode-org/cldr-json/main/"
            "cldr-json/cldr-numbers-full/main/en/currencies.json"
        ),
        "cldr_territories_de.json": (
            "https://raw.githubusercontent.com/unicode-org/cldr-json/main/"
            "cldr-json/cldr-localenames-full/main/de/territories.json"
        ),
        "cldr_territories_fr.json": (
            "https://raw.githubusercontent.com/unicode-org/cldr-json/main/"
            "cldr-json/cldr-localenames-full/main/fr/territories.json"
        ),
        "cldr_territories_pl.json": (
            "https://raw.githubusercontent.com/unicode-org/cldr-json/main/"
            "cldr-json/cldr-localenames-full/main/pl/territories.json"
        ),
    }
    for name, url in cldr.items():
        _download(url, RAW_DIR / name)

    print("== geonames ==")
    cities_zip = RAW_DIR / "cities15000.zip"
    _download(
        "https://download.geonames.org/export/dump/cities15000.zip",
        cities_zip,
    )
    _unzip(cities_zip, "cities15000.txt", RAW_DIR / "cities15000.txt")
    _download(
        "https://download.geonames.org/export/dump/admin1CodesASCII.txt",
        RAW_DIR / "admin1CodesASCII.txt",
    )

    print("== xkcd-colors ==")
    _download("https://xkcd.com/color/rgb.txt", RAW_DIR / "xkcd_rgb.txt")

    print("== pubchem-elements ==")
    _download(
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/periodictable/JSON",
        RAW_DIR / "pubchem_periodictable.json",
    )

    print("== onet-job-titles ==")
    _download(
        "https://www.onetcenter.org/dl_files/database/db_30_3_text/Occupation%20Data.txt",
        RAW_DIR / "onet_occupation_data.txt",
    )
    _download(
        "https://www.onetcenter.org/dl_files/database/db_30_3_text/Job%20Titles.txt",
        RAW_DIR / "onet_job_titles.txt",
    )

    print("== github-linguist ==")
    _download(
        "https://raw.githubusercontent.com/github-linguist/linguist/main/lib/linguist/languages.yml",
        RAW_DIR / "languages.yml",
    )

    print("== github-typo-corpus / empirical typo fallbacks ==")
    typo_url = (
        "https://github-typo-corpus.s3.amazonaws.com/data/github-typo-corpus.v1.0.0.jsonl.gz"
    )
    typo_dest = RAW_DIR / "github-typo-corpus.v1.0.0.jsonl.gz"
    try:
        _download(typo_url, typo_dest, timeout=300)
    except SystemExit as e:
        print(f"  WARN: typo corpus dump unavailable ({e})")
        print("  falling back to Norvig spell-errors + Wikipedia common misspellings")
        _download(
            "https://norvig.com/ngrams/spell-errors.txt",
            RAW_DIR / "norvig_spell_errors.txt",
        )
        _download(
            "https://en.wikipedia.org/wiki/Wikipedia:Lists_of_common_misspellings/For_machines",
            RAW_DIR / "wikipedia_common_misspellings.html",
        )

    print("== usda-fdc (API sample of Foundation Foods) ==")
    # FDC full ZIP is multi-GB branded; use the public list API for Foundation foods.
    # Paginate a usable produce-oriented slice without redistributing the full dump.
    _fetch_fdc_foundation(RAW_DIR / "fdc_foundation_foods.json")

    print("== embedded sources (css-colors, decline-baselines, nlpaug) ==")
    print("  no download needed")

    # Touch a stamp so normalize knows fetch ran.
    stamp = {
        "sources": [s["id"] for s in manifest["sources"]],
        "raw_files": sorted(p.name for p in RAW_DIR.iterdir() if p.is_file()),
    }
    (RAW_DIR / "_fetch_stamp.json").write_text(
        json.dumps(stamp, indent=2) + "\n", encoding="utf-8"
    )
    print("fetch complete.")


def _fetch_fdc_foundation(dest: Path, pages: int = 20, page_size: int = 200) -> None:
    """Pull Foundation Foods via FDC API (no key required for modest volume)."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  skip (exists): {dest.name}")
        return
    foods: list[dict] = []
    for page in range(1, pages + 1):
        url = (
            "https://api.nal.usda.gov/fdc/v1/foods/list"
            f"?dataType=Foundation&pageSize={page_size}&pageNumber={page}"
            "&api_key=DEMO_KEY"
        )
        print(f"  GET FDC Foundation page {page}")
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                chunk = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (403, 429) and foods:
                print(f"  WARN: FDC stopped at page {page} ({e.code}); using {len(foods)} rows")
                break
            # Fallback: curated produce list baked for offline builds.
            print(f"  WARN: FDC API unavailable ({e.code}); writing fallback produce list")
            dest.write_text(
                json.dumps(_fdc_fallback(), indent=2) + "\n", encoding="utf-8"
            )
            return
        if not isinstance(chunk, list) or not chunk:
            break
        foods.extend(chunk)
        if len(chunk) < page_size:
            break
    if not foods:
        dest.write_text(json.dumps(_fdc_fallback(), indent=2) + "\n", encoding="utf-8")
        print("  wrote FDC fallback produce list")
        return
    dest.write_text(json.dumps(foods, indent=2) + "\n", encoding="utf-8")
    print(f"  wrote {dest} ({len(foods)} foods)")


def _fdc_fallback() -> list[dict]:
    """Minimal Foundation-style produce descriptors if API is rate-limited."""
    produce = [
        "Apple", "Apricot", "Avocado", "Banana", "Blackberry", "Blueberry",
        "Broccoli", "Cabbage", "Carrot", "Cauliflower", "Celery", "Cherry",
        "Corn", "Cucumber", "Eggplant", "Fig", "Garlic", "Grape", "Grapefruit",
        "Kale", "Kiwi", "Lemon", "Lettuce", "Lime", "Mango", "Mushroom",
        "Onion", "Orange", "Papaya", "Peach", "Pear", "Peas", "Pepper",
        "Pineapple", "Plum", "Potato", "Pumpkin", "Radish", "Raspberry",
        "Spinach", "Squash", "Strawberry", "Sweet potato", "Tomato",
        "Watermelon", "Zucchini", "Asparagus", "Beet", "Brussels sprouts",
        "Cantaloupe", "Cranberry", "Dates", "Fennel", "Ginger", "Guava",
        "Honeydew", "Leek", "Nectarine", "Okra", "Parsley", "Pomegranate",
        "Rhubarb", "Rutabaga", "Shallot", "Turnip", "Yam",
    ]
    out = []
    for name in produce:
        out.append({
            "description": name,
            "dataType": "Foundation",
            "foodCategory": "Fruits and Fruit Juices" if name.lower() in {
                "apple", "apricot", "avocado", "banana", "blackberry", "blueberry",
                "cherry", "fig", "grape", "grapefruit", "kiwi", "lemon", "lime",
                "mango", "orange", "papaya", "peach", "pear", "pineapple", "plum",
                "raspberry", "strawberry", "watermelon", "cantaloupe", "cranberry",
                "dates", "guava", "honeydew", "nectarine", "pomegranate", "rhubarb",
            } else "Vegetables and Vegetable Products",
        })
        out.append({
            "description": f"{name}, raw",
            "dataType": "Foundation",
            "foodCategory": out[-1]["foodCategory"],
        })
    # Non-produce decline bait
    for name in ["Cheddar cheese", "Chicken breast", "White bread", "Olive oil",
                 "Whole milk", "Brown rice", "Salmon", "Eggs"]:
        out.append({
            "description": name,
            "dataType": "Foundation",
            "foodCategory": "Other",
        })
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-download everything")
    args = parser.parse_args(argv)
    fetch_all(force=args.force)


if __name__ == "__main__":
    # Allow `python tools/representative_data/fetch.py`
    if __package__ is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from tools.representative_data.fetch import main as _main
        _main()
    else:
        main()
