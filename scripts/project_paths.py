from pathlib import Path


# Project directories
ROOT = Path(__file__).resolve().parents[1]

SCRIPTS_DIR = ROOT / "scripts"
FIRMWARE_DIR = ROOT / "firmware"
DATASET_DIR = ROOT / "dataset"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"


# Dataset directories
RAW_DIR = DATASET_DIR / "raw"
PROCESSED_DIR = DATASET_DIR / "processed"
FEATURES_DIR = DATASET_DIR / "features"
NORMALIZED_DIR = DATASET_DIR / "normalized"