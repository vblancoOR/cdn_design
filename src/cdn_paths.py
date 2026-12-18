"""Folders of the project. Every script and notebook takes its paths from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Data
INSTANCES_DIR = ROOT / "data" / "instances"
RAW_CAIDA_DIR = ROOT / "data" / "raw_caida"

# Results
RAW_RESULTS_DIR = ROOT / "results" / "raw"
MERGED_DIR = ROOT / "results" / "merged"
SOLUTIONS_DIR = ROOT / "results" / "solutions"
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"
