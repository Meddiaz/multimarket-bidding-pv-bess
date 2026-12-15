"""Repository paths. Everything the app and the runner read or write lives under ROOT."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
MARKET = DATA / "market"
CATALOG = DATA / "catalog.yaml"
MODELS = ROOT / "models"
RUNS = ROOT / "runs"
STUDIES = ROOT / "studies"
CACHE = ROOT / ".cache"  # git-ignored: scenario-lab previews etc.
