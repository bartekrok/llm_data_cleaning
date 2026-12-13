"""Shared paths for representative data tooling."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data_sources"
RAW_DIR = DATA_ROOT / "raw"
PROCESSED_DIR = DATA_ROOT / "processed"
NOISE_DIR = PROCESSED_DIR / "noise"
LABELS_DIR = PROCESSED_DIR / "labels"
MANIFEST_PATH = DATA_ROOT / "manifest.json"
