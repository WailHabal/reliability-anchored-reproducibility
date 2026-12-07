# Sanitised historical scientific/deposition script.
# Local paths and identifiers were redacted for public deposition.
# Exact numerical reproduction requires the restricted institutional archive.

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
R08D / Supplementary Figure S6 - run validation, probes, and figure creation.

Run this only AFTER all 15 embedding export jobs have completed.

Usage:
  python R08D_S6_run_final_analysis.py
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

BUNDLE_DIR = Path("<REDACTED_HPC_SCRIPT_PATH>")
OUTPUT_ROOT = Path("<REDACTED_HPC_OUTPUT_PATH>")
CONFIG_JSON = BUNDLE_DIR / "config" / "s6_config.json"
RUN_ANALYSIS_PY = BUNDLE_DIR / "scripts" / "s6_run_analysis.py"
EMBEDDINGS_ROOT = OUTPUT_ROOT / "01_embeddings"


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print("\n+ " + " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True, cwd=str(cwd) if cwd else None)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run final S6 analysis after embeddings are exported.")
    ap.add_argument("--allow-less-than-15", action="store_true", help="Do not fail if fewer than 15 embedding folders are found.")
    args = ap.parse_args()

    if not RUN_ANALYSIS_PY.exists():
        raise FileNotFoundError(f"Missing S6 analysis script: {RUN_ANALYSIS_PY}")
    if not CONFIG_JSON.exists():
        raise FileNotFoundError(f"Missing S6 config: {CONFIG_JSON}")
    if not EMBEDDINGS_ROOT.exists():
        raise FileNotFoundError(f"Missing embeddings root: {EMBEDDINGS_ROOT}")

    fold_exports = sorted(EMBEDDINGS_ROOT.glob("repeat_*/fold_*/embeddings.npz"))
    print(f"[embedding exports found] {len(fold_exports)}", flush=True)
    for p in fold_exports[:20]:
        print("  " + str(p), flush=True)
    if len(fold_exports) != 15 and not args.allow_less_than_15:
        raise RuntimeError(f"Expected 15 embedding exports before analysis, found {len(fold_exports)}. Do not run final analysis yet.")

    run_cmd([sys.executable, str(RUN_ANALYSIS_PY), "--config", str(CONFIG_JSON)], cwd=BUNDLE_DIR)
    print("[done] S6 analysis finished.", flush=True)
    print(f"Output folder: {OUTPUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
