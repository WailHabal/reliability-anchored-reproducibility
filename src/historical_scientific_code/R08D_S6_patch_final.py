# Sanitised historical scientific/deposition script.
# Local paths and identifiers were redacted for public deposition.
# Exact numerical reproduction requires the restricted institutional archive.

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import time
import json
import subprocess
from pathlib import Path

print("[START] R08D_S6_PATCH_JSON_AND_RUN_FINAL_noargs.py is running", flush=True)

BUNDLE_DIR = Path("<REDACTED_HPC_SCRIPT_PATH>")
CONFIG_JSON = BUNDLE_DIR / "config" / "s6_config.json"
S6_COMMON_PY = BUNDLE_DIR / "scripts" / "s6_common.py"
RUN_ANALYSIS_PY = BUNDLE_DIR / "scripts" / "s6_run_analysis.py"

OUTPUT_ROOT = Path(
    "<REDACTED_HPC_OUTPUT_PATH>"
    "08d_embedding_resolution_audit"
)
EMBED_ROOT = OUTPUT_ROOT / "01_embeddings"


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def count_embeddings():
    if not EMBED_ROOT.exists():
        return 0
    return len(list(EMBED_ROOT.rglob("embeddings.npz")))


def run_cmd(cmd, cwd=None):
    cmd = [str(x) for x in cmd]
    log("Running command:")
    log(" ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def patch_s6_common_json():
    if not S6_COMMON_PY.exists():
        raise FileNotFoundError(f"Missing s6_common.py: {S6_COMMON_PY}")

    txt = S6_COMMON_PY.read_text(encoding="utf-8")

    backup = S6_COMMON_PY.with_suffix(".py.backup_before_json_patch")
    if not backup.exists():
        backup.write_text(txt, encoding="utf-8")
        log(f"Backup saved: {backup}")

    if "_json_default_for_wail_patch" in txt:
        log("s6_common.py is already JSON-patched.")
        return

    # Ensure needed imports exist.
    if "import numpy as np" not in txt:
        txt = "import numpy as np\n" + txt
    if "from pathlib import Path" not in txt:
        txt = "from pathlib import Path\n" + txt

    helper = '''
def _json_default_for_wail_patch(obj):
    # Convert numpy/Python objects to JSON-safe values.
    try:
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except Exception:
        pass

    if isinstance(obj, Path):
        return str(obj)

    try:
        return obj.item()
    except Exception:
        pass

    return str(obj)

'''

    # Insert helper before write_json.
    if "def write_json" in txt:
        txt = txt.replace("def write_json", helper + "def write_json", 1)
    else:
        txt += "\n\n" + helper

    # Patch the exact json.dumps pattern used by the S6 bundle.
    txt = txt.replace(
        "json.dumps(obj, indent=2, ensure_ascii=False)",
        "json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default_for_wail_patch)"
    )

    # If pattern was unusual, append a safe replacement write_json.
    if "default=_json_default_for_wail_patch" not in txt:
        txt += '''
def write_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default_for_wail_patch),
        encoding="utf-8"
    )
'''

    S6_COMMON_PY.write_text(txt, encoding="utf-8")
    log(f"Patched JSON serialization in: {S6_COMMON_PY}")


def main():
    log("Starting S6 JSON patch + final analysis")
    log(f"Python executable: {sys.executable}")
    log(f"Python version: {sys.version.replace(os.linesep, ' ')}")

    for p, name in [
        (BUNDLE_DIR, "S6 bundle directory"),
        (CONFIG_JSON, "S6 config JSON"),
        (S6_COMMON_PY, "s6_common.py"),
        (RUN_ANALYSIS_PY, "s6_run_analysis.py"),
    ]:
        if not p.exists():
            raise FileNotFoundError(f"Missing {name}: {p}")

    n = count_embeddings()
    log(f"embeddings.npz count: {n}")
    if n != 15:
        raise RuntimeError(f"Expected 15 embeddings.npz files, found {n}. Do not continue.")

    patch_s6_common_json()

    run_cmd([sys.executable, "-m", "py_compile", S6_COMMON_PY])
    run_cmd([sys.executable, "-m", "py_compile", RUN_ANALYSIS_PY])

    os.chdir(BUNDLE_DIR)
    log(f"Working directory: {Path.cwd()}")

    run_cmd([sys.executable, RUN_ANALYSIS_PY, "--config", CONFIG_JSON], cwd=BUNDLE_DIR)

    log("=" * 80)
    log("Final S6 analysis finished.")
    log("Files currently present under S6 output root:")
    for p in sorted(OUTPUT_ROOT.glob("*")):
        log(str(p))


if __name__ == "__main__":
    main()
