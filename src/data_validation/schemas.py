from __future__ import annotations
import numpy as np

COMPONENTS = ("AF", "DF", "HF", "ARM", "DRM", "HRM", "ALM", "DLM", "HLM", "AC", "DC", "HC")
SYNTHETIC_MANIFEST_REQUIRED_COLUMNS = [
    "synthetic_patient_id", "synthetic_visit_id", "synthetic_visit_index", "split",
    "front_image", "left_image", "right_image", "synthetic_masi_total", "synthetic_masi_std",
    *[f"synthetic_{c}" for c in COMPONENTS],
]
ALLOWED_SPLITS = {"train", "tuning", "test"}

def validate_synthetic_manifest(df):
    missing = [c for c in SYNTHETIC_MANIFEST_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if set(df["split"]) != ALLOWED_SPLITS:
        raise ValueError("Expected all three artificial roles and no other roles.")
    if not df["synthetic_patient_id"].astype(str).str.fullmatch(r"SYN_P\d{3}").all():
        raise ValueError("Invalid artificial patient identifier.")
    if not df["synthetic_visit_id"].astype(str).str.fullmatch(r"SYN_V\d{4}").all() or not df["synthetic_visit_id"].is_unique:
        raise ValueError("Invalid or duplicate artificial visit identifier.")
    if (df.groupby("synthetic_patient_id")["split"].nunique() > 1).any():
        raise ValueError("Synthetic split is not patient-disjoint.")
    if df.duplicated(["synthetic_patient_id", "synthetic_visit_index"]).any():
        raise ValueError("Duplicate artificial visit order.")
    if not all(list(sorted(g["synthetic_visit_index"])) == list(range(1, len(g)+1)) for _,g in df.groupby("synthetic_patient_id")):
        raise ValueError("Non-consecutive artificial visit order.")
    for col, bound in [("synthetic_masi_total",48),("synthetic_masi_std",48), *[(f"synthetic_{c}",6 if c.startswith("A") else 4) for c in COMPONENTS]]:
        v = df[col].to_numpy(dtype=float)
        if not np.isfinite(v).all() or (v<0).any() or (v>bound).any():
            raise ValueError(f"Invalid artificial score: {col}")
    y=df["synthetic_masi_total"].to_numpy(float)
    a=df[[f"synthetic_{c}" for c in COMPONENTS]].to_numpy(float)
    reconstructed=sum(w*a[:,i]*(a[:,i+1]+a[:,i+2]) for w,i in [(0.3,0),(0.3,3),(0.3,6),(0.1,9)])
    if not np.allclose(y,reconstructed,atol=1e-8,rtol=0):
        raise ValueError("Artificial component total is inconsistent.")
    for role,g in df.groupby("split"):
        y=g["synthetic_masi_total"]
        if not ((y<=10).any() and ((y>10)&(y<=20)).any() and (y>20).any()):
            raise ValueError(f"Artificial severity coverage missing in {role}")
        if not (g.groupby("synthetic_patient_id").size()>1).any():
            raise ValueError(f"No repeated artificial visits in {role}")
    return True
