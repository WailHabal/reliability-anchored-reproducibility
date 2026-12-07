from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_validation.schemas import validate_synthetic_manifest

def test_synthetic_manifest_if_present():
    manifest = ROOT / "examples" / "synthetic" / "synthetic_manifest.csv"
    if manifest.exists():
        df = pd.read_csv(manifest)
        assert validate_synthetic_manifest(df) is True

def test_no_restricted_binaries_outside_synthetic():
    forbidden = {".pt", ".pth", ".npz", ".npy"}
    bad = []
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix.lower() in forbidden:
            bad.append(str(p.relative_to(ROOT)))
    assert not bad
