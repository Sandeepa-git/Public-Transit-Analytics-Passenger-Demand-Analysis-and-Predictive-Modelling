"""Shared project paths."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "dataset"
RAW_DATA_DIR = DATASET_DIR / "raw"
REFERENCE_DATA_DIR = DATASET_DIR / "reference"
SAMPLE_DATA_DIR = DATASET_DIR / "samples"
RESULTS_DIR = PROJECT_ROOT / "results"
