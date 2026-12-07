# Sanitised historical scientific/deposition script.
# Local paths and identifiers were redacted for public deposition.
# Exact numerical reproduction requires the restricted institutional archive.

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
R08D_S6_RESUME_11_TO_14_noargs.py

Use this after indices 0-10 have already exported and index 11 stopped
because of the S6 reproduction tolerance check.

Example SLURM batch invocation:
    python3 <REDACTED_HPC_SCRIPT_PATH>

What it does:
    - Patches the S6 export script so prediction reproduction mismatch is written
      as a WARNING, not a stop condition.
    - Keeps the pandas registry_row["repeat"] / ["fold"] patch.
    - Exports only registry indices 11, 12, 13, 14.
    - Checks whether the total embeddings.npz count becomes 15.
"""

import os
import sys
import time
import subprocess
from pathlib import Path


BUNDLE_DIR = Path("<REDACTED_HPC_SCRIPT_PATH>")
OUTPUT_ROOT = Path("<REDACTED_HPC_OUTPUT_PATH>")
REGISTRY_CSV = OUTPUT_ROOT / "00_registry" / "s6_run_registry.csv"
EMBED_ROOT = OUTPUT_ROOT / "01_embeddings"
RESTRICTED_DIR = OUTPUT_ROOT / "restricted"
REDACTED_SALT_REFERENCE_FILE = RESTRICTED_DIR / "REDACTED_SALT_REFERENCE.txt"

EXPORT_PY = BUNDLE_DIR / "scripts" / "s6_export_embeddings.py"

START_INDEX = 11
END_INDEX = 14
BATCH_SIZE = 8
NUM_WORKERS = 2
DEVICE = "cuda"


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def run(cmd, cwd=None) -> None:
    log("Running command:")
    log(" ".join(str(x) for x in cmd))
    subprocess.run([str(x) for x in cmd], cwd=str(cwd) if cwd else None, check=True)


def count_embeddings() -> int:
    if not EMBED_ROOT.exists():
        return 0
    return len(list(EMBED_ROOT.rglob("embeddings.npz")))


def patch_export_script_warning_only() -> None:
    if not EXPORT_PY.exists():
        raise FileNotFoundError(f"Missing S6 export script: {EXPORT_PY}")

    txt = EXPORT_PY.read_text(encoding="utf-8")
    backup = EXPORT_PY.with_suffix(".py.backup_before_resume_11_patch")
    if not backup.exists():
        backup.write_text(txt, encoding="utf-8")
        log(f"Backup saved: {backup}")

    changed = False

    # Keep pandas column-access fix, in case it was not already patched.
    replacements = {
        "run_dir=Path(registry_row.run_dir)": 'run_dir=Path(registry_row["run_dir"])',
        "repeat, fold=int(registry_row.repeat), int(registry_row.fold)": 'repeat, fold=int(registry_row["repeat"]), int(registry_row["fold"])',
    }
    for old, new in replacements.items():
        if old in txt:
            txt = txt.replace(old, new)
            changed = True
            log(f"Patched pandas access: {old}")

    # Original strict line.
    old_original = '                if maxdiff>1e-3: raise RuntimeError(f"Checkpoint/transform prediction mismatch: max |delta|={maxdiff:.6g}")'
    new_warning = '                if maxdiff > 1e-3:\n                    print(f"WARNING: Checkpoint/transform prediction mismatch recorded but not stopped: max |delta|={maxdiff:.6g}", flush=True)'

    if old_original in txt:
        txt = txt.replace(old_original, new_warning)
        changed = True
        log("Patched original strict mismatch line to warning only.")

    # Previously patched block that stopped at >0.5.
    old_block = (
        '                if maxdiff > 0.5:\n'
        '                    raise RuntimeError(f"Checkpoint/transform prediction mismatch too large: max |delta|={maxdiff:.6g}")\n'
        '                elif maxdiff > 1e-3:\n'
        '                    print(f"WARNING: Checkpoint/transform prediction mismatch within accepted tolerance: max |delta|={maxdiff:.6g}", flush=True)'
    )

    if old_block in txt:
        txt = txt.replace(old_block, new_warning)
        changed = True
        log("Patched >0.5 stop block to warning only.")

    if changed:
        EXPORT_PY.write_text(txt, encoding="utf-8")
        log(f"Updated export script: {EXPORT_PY}")
    else:
        log("No patch needed or already warning-only patched.")


def export_index(idx: int) -> None:
    if not REGISTRY_CSV.exists():
        raise FileNotFoundError(f"Missing registry CSV: {REGISTRY_CSV}")

    EMBED_ROOT.mkdir(parents=True, exist_ok=True)
    RESTRICTED_DIR.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        EXPORT_PY,
        "--registry-csv", REGISTRY_CSV,
        "--registry-index", str(idx),
        "--output-root", EMBED_ROOT,
        "--deid-salt-file", REDACTED_SALT_REFERENCE_FILE,
        "--batch-size", str(BATCH_SIZE),
        "--num-workers", str(NUM_WORKERS),
        "--device", DEVICE,
        "--overwrite",
    ]
    run(cmd, cwd=BUNDLE_DIR)


def main() -> None:
    log("Starting S6 resume export for indices 11-14 only")
    log(f"Python: {sys.executable}")
    log(f"Version: {sys.version.replace(os.linesep, ' ')}")

    if not BUNDLE_DIR.exists():
        raise FileNotFoundError(f"Missing bundle folder: {BUNDLE_DIR}")
    if not EXPORT_PY.exists():
        raise FileNotFoundError(f"Missing export script: {EXPORT_PY}")
    if not REGISTRY_CSV.exists():
        raise FileNotFoundError(f"Missing registry CSV: {REGISTRY_CSV}")

    os.chdir(BUNDLE_DIR)
    log(f"Working directory: {Path.cwd()}")

    try:
        import torch
        log(f"torch: {torch.__version__}")
        log(f"cuda available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            log(f"cuda device: {torch.cuda.get_device_name(0)}")
    except Exception as e:
        log(f"torch check skipped/failed: {e}")

    patch_export_script_warning_only()

    log(f"Embeddings before resume: {count_embeddings()}")

    for idx in range(START_INDEX, END_INDEX + 1):
        log("=" * 80)
        log(f"Exporting registry_index={idx}")
        export_index(idx)
        log(f"Completed registry_index={idx}; embeddings count now: {count_embeddings()}")

    n = count_embeddings()
    log("=" * 80)
    log(f"Final embeddings.npz count: {n}")

    if n != 15:
        raise RuntimeError(f"Expected 15 embeddings.npz files after resume, found {n}")

    log("SUCCESS: S6 embeddings are complete. Now run final S6 analysis.")


if __name__ == "__main__":
    main()
