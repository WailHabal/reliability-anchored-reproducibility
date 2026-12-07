# Sanitised historical scientific/deposition script.
# Local paths and identifiers were redacted for public deposition.
# Exact numerical reproduction requires the restricted institutional archive.

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
R08D / Supplementary Figure S6 - export embeddings for corrected 08c v2 folds.

Invoke this Python file from a shell or SLURM batch script.
It does NOT depend on the bundle slurm scripts.

Typical array usage:
  python R08D_S6_export_embeddings_ONE_TASK.py --registry-index ${SLURM_ARRAY_TASK_ID}

Quick test for the first fold only:
  python R08D_S6_export_embeddings_ONE_TASK.py --registry-index 0

Sequential fallback, slower, one job exports all 15 folds:
  python R08D_S6_export_embeddings_ONE_TASK.py --all-sequential

Assumes the S6 bundle is already unzipped at:
  <REDACTED_HPC_SCRIPT_PATH>
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

# =========================
# Fixed project paths
# =========================
BUNDLE_DIR = Path("<REDACTED_HPC_SCRIPT_PATH>")
CV_ROOT = Path("<REDACTED_HPC_OUTPUT_PATH>")
OUTPUT_ROOT = Path("<REDACTED_HPC_OUTPUT_PATH>")
REGISTRY_CSV = OUTPUT_ROOT / "00_registry" / "s6_run_registry.csv"
EMBEDDINGS_ROOT = OUTPUT_ROOT / "01_embeddings"
REDACTED_SALT_REFERENCE_FILE = OUTPUT_ROOT / "restricted" / "REDACTED_SALT_REFERENCE.txt"

SCRIPTS_DIR = BUNDLE_DIR / "scripts"
MAKE_REGISTRY_PY = SCRIPTS_DIR / "s6_make_registry.py"
EXPORT_PY = SCRIPTS_DIR / "s6_export_embeddings.py"

DEFAULT_BATCH_SIZE = 16
DEFAULT_NUM_WORKERS = 4
DEFAULT_DEVICE = "cuda"


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print("\n+ " + " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True, cwd=str(cwd) if cwd else None)


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")


def repair_checkpoint_links() -> None:
    """The corrected 08c folder may store best_model.pt at fold_XX/best_model.pt,
    while the S6 registry expects best_model.pt inside the nested completed run folder.
    This creates safe symlinks, falling back to copying if symlinks are unavailable.
    """
    if not CV_ROOT.exists():
        raise FileNotFoundError(f"CV_ROOT not found: {CV_ROOT}")

    made = 0
    skipped = 0
    missing = []
    for fold_dir in sorted((CV_ROOT / "runs").glob("repeat_*/fold_*")):
        fold_ckpt = fold_dir / "best_model.pt"
        run_dirs = [p for p in fold_dir.iterdir() if p.is_dir() and (p / "summary.json").exists()]
        if len(run_dirs) != 1:
            missing.append(f"{fold_dir}: expected 1 nested run dir with summary.json, found {len(run_dirs)}")
            continue
        run_dir = run_dirs[0]
        nested_ckpt = run_dir / "best_model.pt"
        if nested_ckpt.exists():
            skipped += 1
            continue
        if not fold_ckpt.exists():
            missing.append(f"{fold_dir}: missing {fold_ckpt}")
            continue
        try:
            if nested_ckpt.is_symlink() or nested_ckpt.exists():
                nested_ckpt.unlink()
            os.symlink(str(fold_ckpt), str(nested_ckpt))
            made += 1
        except Exception:
            shutil.copy2(str(fold_ckpt), str(nested_ckpt))
            made += 1

    print(f"[checkpoint link repair] made={made}, already_ok={skipped}", flush=True)
    if missing:
        print("[checkpoint link repair] warnings:", flush=True)
        for m in missing[:20]:
            print("  - " + m, flush=True)
        if len(missing) > 20:
            print(f"  ... plus {len(missing)-20} more", flush=True)


def make_registry(python_bin: str, image_root_override: str = "") -> pd.DataFrame:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / "00_registry").mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / "restricted").mkdir(parents=True, exist_ok=True)
    EMBEDDINGS_ROOT.mkdir(parents=True, exist_ok=True)

    require_file(MAKE_REGISTRY_PY, "S6 registry script")

    cmd = [
        python_bin,
        str(MAKE_REGISTRY_PY),
        "--cv-root", str(CV_ROOT),
        "--output", str(REGISTRY_CSV),
    ]
    if image_root_override:
        cmd.extend(["--image-root-override", image_root_override])
    run_cmd(cmd, cwd=BUNDLE_DIR)

    reg = pd.read_csv(REGISTRY_CSV)
    print("\n[registry summary]", flush=True)
    print(reg[["registry_index", "repeat", "fold", "checkpoint_exists", "sample_image_paths_exist"]].to_string(index=False), flush=True)

    if len(reg) != 15:
        raise RuntimeError(f"Expected 15 registry rows, found {len(reg)}")
    if not bool(reg["checkpoint_exists"].all()):
        bad = reg.loc[~reg["checkpoint_exists"], ["registry_index", "repeat", "fold", "checkpoint_path"]]
        raise RuntimeError("Some checkpoints are still missing:\n" + bad.to_string(index=False))
    if not bool(reg["sample_image_paths_exist"].all()):
        bad = reg.loc[~reg["sample_image_paths_exist"], ["registry_index", "repeat", "fold"]]
        raise RuntimeError("Some sample image paths are missing:\n" + bad.to_string(index=False))
    return reg


def export_one(
    python_bin: str,
    registry_index: int,
    batch_size: int,
    num_workers: int,
    device: str,
    image_root_override: str,
    overwrite: bool,
) -> None:
    require_file(EXPORT_PY, "S6 export script")
    require_file(REGISTRY_CSV, "S6 registry CSV")

    cmd = [
        python_bin,
        str(EXPORT_PY),
        "--registry-csv", str(REGISTRY_CSV),
        "--registry-index", str(int(registry_index)),
        "--output-root", str(EMBEDDINGS_ROOT),
        "--deid-salt-file", str(REDACTED_SALT_REFERENCE_FILE),
        "--batch-size", str(int(batch_size)),
        "--num-workers", str(int(num_workers)),
        "--device", str(device),
    ]
    if image_root_override:
        cmd.extend(["--image-root-override", image_root_override])
    if overwrite:
        cmd.append("--overwrite")
    run_cmd(cmd, cwd=BUNDLE_DIR)


def infer_registry_index_from_env() -> int | None:
    for key in ["SLURM_ARRAY_TASK_ID", "PBS_ARRAY_INDEX", "SGE_TASK_ID"]:
        val = os.environ.get(key)
        if val is not None and str(val).strip() != "":
            return int(val)
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Export S6 embeddings for one corrected 08c fold or all folds.")
    ap.add_argument("--registry-index", type=int, default=None, help="0-14. If omitted, uses SLURM_ARRAY_TASK_ID if present.")
    ap.add_argument("--all-sequential", action="store_true", help="Export all 15 registry rows sequentially in this one job.")
    ap.add_argument("--make-registry-only", action="store_true", help="Only repair links and build/validate registry; do not export embeddings.")
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    ap.add_argument("--image-root-override", default="")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite an existing export directory for this fold.")
    args = ap.parse_args()

    python_bin = sys.executable
    print(f"[python] {python_bin}", flush=True)
    print(f"[bundle] {BUNDLE_DIR}", flush=True)
    print(f"[cv_root] {CV_ROOT}", flush=True)
    print(f"[output_root] {OUTPUT_ROOT}", flush=True)

    require_file(EXPORT_PY, "S6 export script")
    repair_checkpoint_links()
    make_registry(python_bin=python_bin, image_root_override=args.image_root_override)

    if args.make_registry_only:
        print("[done] registry created/validated only.", flush=True)
        return

    if args.all_sequential:
        for idx in range(15):
            print(f"\n===== EXPORT registry_index={idx} =====", flush=True)
            export_one(
                python_bin=python_bin,
                registry_index=idx,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                device=args.device,
                image_root_override=args.image_root_override,
                overwrite=args.overwrite,
            )
        print("[done] all 15 exports complete.", flush=True)
        return

    registry_index = args.registry_index
    if registry_index is None:
        registry_index = infer_registry_index_from_env()
    if registry_index is None:
        raise ValueError("No --registry-index provided and no SLURM_ARRAY_TASK_ID found. Use --registry-index 0 for a test run.")
    if not (0 <= int(registry_index) <= 14):
        raise ValueError(f"registry-index must be 0..14, got {registry_index}")

    export_one(
        python_bin=python_bin,
        registry_index=int(registry_index),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
        image_root_override=args.image_root_override,
        overwrite=args.overwrite,
    )
    print(f"[done] export complete for registry_index={registry_index}", flush=True)


if __name__ == "__main__":
    main()
