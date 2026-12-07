from __future__ import annotations

import argparse
from pathlib import Path
import sys
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_validation.schemas import validate_synthetic_manifest
from src.evaluation.metrics import mae, rmse, pearson_r, calibration_slope_intercept

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="examples/synthetic")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    manifest = data_dir / "synthetic_manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError(f"Missing synthetic manifest: {manifest}. Run scripts/generate_synthetic_fixture.py first.")

    df = pd.read_csv(manifest)
    validate_synthetic_manifest(df)

    # Tiny deterministic smoke predictor: train-fold mean.
    train_mean = df.loc[df["split"] == "train", "synthetic_masi_total"].mean()
    y = df["synthetic_masi_total"].to_numpy(float)
    pred = np.repeat(train_mean, len(df))
    out = {
        "mae": mae(y, pred),
        "rmse": rmse(y, pred),
        "pearson_r": pearson_r(y, pred),
    }
    slope, intercept = calibration_slope_intercept(y, pred)
    out.update({"calibration_slope": slope, "calibration_intercept": intercept})

    if not np.isfinite(out["mae"]) or not np.isfinite(out["rmse"]):
        raise RuntimeError("Smoke metrics are not finite.")
    print("Synthetic smoke test passed.")
    print(out)

if __name__ == "__main__":
    main()
