# R09 v3 Jupyter launcher for local Windows run
# Run this first in Jupyter, then run:
# %run R09_generate_restricted_supplement_data_audit_JUPYTER_SAFE_v3.py

import os
from pathlib import Path

os.environ["MELASMA_SPLIT_DIR"] = r"<RESTRICTED_R09_PATH_01>"
os.environ["MELASMA_IMAGE_ROOT"] = r"<RESTRICTED_R09_PATH_02>"
os.environ["MELASMA_SOURCE_ROOTS"] = (
    r"<RESTRICTED_R09_PATH_03>;"
    r"<RESTRICTED_R09_PATH_04>"
)
os.environ["MELASMA_AUDIT_OUT"] = r"<RESTRICTED_R09_PATH_05>"

Path(os.environ["MELASMA_AUDIT_OUT"]).mkdir(parents=True, exist_ok=True)

print("R09 v3 paths set:")
for key in ["MELASMA_SPLIT_DIR", "MELASMA_IMAGE_ROOT", "MELASMA_SOURCE_ROOTS", "MELASMA_AUDIT_OUT"]:
    print(key, "=", os.environ[key])

print("\nPath checks:")
for p in [
    os.environ["MELASMA_SPLIT_DIR"],
    os.environ["MELASMA_IMAGE_ROOT"],
    os.environ["MELASMA_AUDIT_OUT"],
]:
    print(p, "exists:", Path(p).exists())

print("\nNow run:")
print("%run R09_generate_restricted_supplement_data_audit_JUPYTER_SAFE_v3.py")
