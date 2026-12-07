# Sanitised historical scientific/deposition script.
# Local paths and identifiers were redacted for public deposition.
# Exact numerical reproduction requires the restricted institutional archive.

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Checkpoint 1 clean split and audit for Melasma project.

This script creates a new patient-wise severity-aware split using the clean
3-view manifest:

    <REDACTED_HPC_SCRIPT_PATH>

It does NOT train the model.

Outputs:
- split_train.csv
- split_val.csv
- split_test.csv
- patient_table.csv
- split_summary.csv
- split_report.json
- image_path_audit.json
- target_inconsistency.json
- top_target_discrepancies.csv
- patient_overlap_details.json
- patient_overlap_counts.json
- severity_distribution_by_split.png
- masi_distribution_by_split.png
- high_masi_visits_by_split.png

Recommended next step:
Set the A model script to:
    SPLIT_DIR = "<REDACTED_HPC_SCRIPT_PATH>"
    MIN_VIEWS = 3
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# USER CONFIG
# =============================================================================

MANIFEST_CSV = "<REDACTED_HPC_SCRIPT_PATH>"
IMAGE_ROOT = "<REDACTED_LOCAL_IMAGE_PATH>"

# Use a new folder first. Do not overwrite the old checkpoint_1 until verified.
OUTPUT_DIR = "<REDACTED_HPC_SCRIPT_PATH>"

GROUP_COL = "patient_group_id"
TOTAL_COL = "MASI_total_mean"

SEED = 42
TEST_FRAC = 0.15
VAL_FRAC = 0.15

SEV_CUT_LOW = 10.0
SEV_CUT_HIGH = 20.0

EARLYSTOP_PATIENCE = 12
CHECKPOINT_RULE = "Save best checkpoint by minimum validation RMSE; early stopping on validation RMSE."

IMG_COLS = ["img_path_1", "img_path_2", "img_path_3"]

RAW_COMP = ["A_F", "D_F", "H_F",
            "A_R", "D_R", "H_R",
            "A_L", "D_L", "H_L",
            "A_C", "D_C", "H_C"]

CLIP_COMP = [f"{c}_clipped" for c in RAW_COMP]

COMP_CANON = ["AF", "DF", "HF",
              "ARM", "DRM", "HRM",
              "ALM", "DLM", "HLM",
              "AC", "DC", "HC"]


# =============================================================================
# Helpers
# =============================================================================

def severity_bin(x: float) -> str:
    if pd.isna(x):
        return "unknown"
    x = float(x)
    if x < SEV_CUT_LOW:
        return "low"
    if x < SEV_CUT_HIGH:
        return "medium"
    return "high"


def resolve_path(p: str, image_root: Path) -> Path | None:
    if p is None:
        return None
    s = str(p).strip()
    if not s:
        return None
    pp = Path(s)
    return pp if pp.is_absolute() else image_root / pp


def pearsonr_np(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 2:
        return float("nan")
    x = x - x.mean()
    y = y - y.mean()
    denom = np.sqrt((x * x).sum()) * np.sqrt((y * y).sum())
    if denom <= 1e-12:
        return 0.0
    return float((x * y).sum() / denom)


def reconstructed_total(frame: pd.DataFrame, cols: List[str]) -> pd.Series:
    AF, DF, HF, AR, DR, HR, AL, DL, HL, AC, DC, HC = [
        pd.to_numeric(frame[c], errors="coerce") for c in cols
    ]
    return (
        0.3 * AF * (DF + HF)
        + 0.3 * AR * (DR + HR)
        + 0.3 * AL * (DL + HL)
        + 0.1 * AC * (DC + HC)
    )


def choose_component_sources(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Create canonical component columns required by downstream scripts:
    AF, DF, HF, ARM, DRM, HRM, ALM, DLM, HLM, AC, DC, HC.
    Prefer clipped columns when available.
    """
    df = df.copy()
    mapping: Dict[str, str] = {}

    for canon, raw, clipped in zip(COMP_CANON, RAW_COMP, CLIP_COMP):
        if clipped in df.columns:
            source = clipped
        elif raw in df.columns:
            source = raw
        elif canon in df.columns:
            source = canon
        else:
            raise ValueError(f"Missing component for {canon}: expected {clipped}, {raw}, or {canon}")

        df[canon] = pd.to_numeric(df[source], errors="coerce")
        mapping[canon] = source

    return df, mapping


def audit_image_paths(df: pd.DataFrame, image_root: Path, out: Path) -> pd.DataFrame:
    df = df.copy()

    for c in IMG_COLS:
        if c not in df.columns:
            raise ValueError(f"Missing required image path column: {c}")
        df[c] = df[c].fillna("").astype(str)

    resolved_cols = []
    exists_cols = []

    for c in IMG_COLS:
        rc = f"{c}_resolved"
        ec = f"{c}_exists"
        resolved_cols.append(rc)
        exists_cols.append(ec)

        resolved = df[c].map(lambda x: resolve_path(x, image_root))
        df[rc] = resolved.map(lambda x: "" if x is None else str(x))
        df[ec] = resolved.map(lambda x: bool(x is not None and x.exists()))

    df["n_paths_nonblank"] = (df[IMG_COLS].apply(lambda s: s.str.strip() != "")).sum(axis=1).astype(int)
    df["n_paths_exist"] = df[exists_cols].sum(axis=1).astype(int)

    blank_bad = df[df["n_paths_nonblank"] < 3].copy()
    exist_bad = df[df["n_paths_exist"] < 3].copy()

    if len(blank_bad) > 0:
        blank_bad.to_csv(out / "manifest_blank_image_paths.csv", index=False, encoding="utf-8-sig")

    if len(exist_bad) > 0:
        exist_bad.to_csv(out / "manifest_missing_existing_files.csv", index=False, encoding="utf-8-sig")

    audit = {
        "n_rows": int(len(df)),
        "n_blank_path_rows": int(len(blank_bad)),
        "n_missing_existing_file_rows": int(len(exist_bad)),
        "n_paths_nonblank_counts": {str(k): int(v) for k, v in df["n_paths_nonblank"].value_counts().sort_index().to_dict().items()},
        "n_paths_exist_counts": {str(k): int(v) for k, v in df["n_paths_exist"].value_counts().sort_index().to_dict().items()},
        "image_root": str(image_root),
    }
    (out / "image_path_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    return df


def save_target_inconsistency(df: pd.DataFrame, out: Path, comp_source_mapping: Dict[str, str]) -> None:
    rec = pd.to_numeric(df[TOTAL_COL], errors="coerce")
    recon = reconstructed_total(df, COMP_CANON)
    diff = recon - rec

    inconsistency = {
        "n": int(diff.notna().sum()),
        "mae": float(np.nanmean(np.abs(diff))),
        "rmse": float(np.sqrt(np.nanmean(diff ** 2))),
        "pearson": pearsonr_np(rec.to_numpy(), recon.to_numpy()),
        "diff_mean": float(np.nanmean(diff)),
        "diff_std": float(np.nanstd(diff)),
        "primary_target_recommendation": "Use MASI_total_mean as main target; use components as auxiliary/diagnostic.",
        "component_source_mapping": comp_source_mapping,
    }

    (out / "target_inconsistency.json").write_text(json.dumps(inconsistency, indent=2, ensure_ascii=False), encoding="utf-8")

    td = df.copy()
    td["reconstructed_total"] = recon
    td["discrepancy"] = diff
    td["abs_discrepancy"] = np.abs(diff)
    td.sort_values("abs_discrepancy", ascending=False).head(30).to_csv(
        out / "top_target_discrepancies.csv",
        index=False,
        encoding="utf-8-sig"
    )

    plt.figure(figsize=(10, 5), facecolor="white")
    dd = diff.dropna().to_numpy()
    if len(dd):
        plt.hist(dd, bins=30)
    plt.xlabel("Reconstructed total - MASI_total_mean")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out / "target_inconsistency_hist.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


def make_patient_wise_severity_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pt = (
        df.groupby(GROUP_COL)[TOTAL_COL]
        .agg(["max", "median", "mean", "count"])
        .reset_index()
        .rename(columns={
            "max": "patient_max_masi",
            "median": "patient_median_masi",
            "mean": "patient_mean_masi",
            "count": "n_visits",
        })
    )

    pt["sev_bin"] = pt["patient_max_masi"].apply(severity_bin)
    pt = pt.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    rng = np.random.RandomState(SEED)

    test_groups = set()
    for b in ["low", "medium", "high"]:
        g = pt.loc[pt["sev_bin"] == b, GROUP_COL].astype(str).tolist()
        rng.shuffle(g)
        n_test = max(1, int(round(len(g) * TEST_FRAC))) if len(g) else 0
        test_groups.update(g[:n_test])

    remaining = pt.loc[~pt[GROUP_COL].astype(str).isin(test_groups)].copy()

    val_groups = set()
    for b in ["low", "medium", "high"]:
        g = remaining.loc[remaining["sev_bin"] == b, GROUP_COL].astype(str).tolist()
        rng.shuffle(g)
        n_val = max(1, int(round(len(g) * VAL_FRAC / max(1e-9, 1 - TEST_FRAC)))) if len(g) else 0
        val_groups.update(g[:n_val])

    df = df.copy()
    df["split"] = np.where(
        df[GROUP_COL].astype(str).isin(test_groups), "test",
        np.where(df[GROUP_COL].astype(str).isin(val_groups), "val", "train")
    )

    pt["split"] = np.where(
        pt[GROUP_COL].astype(str).isin(test_groups), "test",
        np.where(pt[GROUP_COL].astype(str).isin(val_groups), "val", "train")
    )

    return (
        df[df["split"] == "train"].copy(),
        df[df["split"] == "val"].copy(),
        df[df["split"] == "test"].copy(),
        pt,
    )


def save_patient_overlap_audit(df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame, out: Path) -> None:
    tr = set(df_train[GROUP_COL].astype(str))
    va = set(df_val[GROUP_COL].astype(str))
    te = set(df_test[GROUP_COL].astype(str))

    overlaps = {
        "train_val": sorted(tr & va),
        "train_test": sorted(tr & te),
        "val_test": sorted(va & te),
    }
    counts = {k: len(v) for k, v in overlaps.items()}

    (out / "patient_overlap_details.json").write_text(json.dumps(overlaps, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "patient_overlap_counts.json").write_text(json.dumps(counts, indent=2, ensure_ascii=False), encoding="utf-8")

    if any(counts.values()):
        raise RuntimeError(f"Patient leakage detected across splits: {counts}")


def split_summary_table(df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame, pt: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for split_name, d in [("train", df_train), ("val", df_val), ("test", df_test)]:
        p = pt[pt["split"] == split_name].copy()
        rows.append({
            "split": split_name,
            "n_patients": int(p[GROUP_COL].nunique()),
            "n_visits": int(len(d)),
            "patient_low": int((p["sev_bin"] == "low").sum()),
            "patient_medium": int((p["sev_bin"] == "medium").sum()),
            "patient_high": int((p["sev_bin"] == "high").sum()),
            "visit_masi_mean": float(d[TOTAL_COL].mean()) if len(d) else float("nan"),
            "visit_masi_std": float(d[TOTAL_COL].std()) if len(d) else float("nan"),
            "visit_masi_median": float(d[TOTAL_COL].median()) if len(d) else float("nan"),
            "visit_masi_min": float(d[TOTAL_COL].min()) if len(d) else float("nan"),
            "visit_masi_max": float(d[TOTAL_COL].max()) if len(d) else float("nan"),
            "severe_visits_gt20": int((d[TOTAL_COL] > SEV_CUT_HIGH).sum()),
            "severe_visits_ge20": int((d[TOTAL_COL] >= SEV_CUT_HIGH).sum()),
            "severe_patients_gt20": int((p["patient_max_masi"] > SEV_CUT_HIGH).sum()),
            "severe_patients_ge20": int((p["patient_max_masi"] >= SEV_CUT_HIGH).sum()),
            "n_paths_exist_min": int(d["n_paths_exist"].min()) if "n_paths_exist" in d.columns and len(d) else -1,
            "n_paths_exist_max": int(d["n_paths_exist"].max()) if "n_paths_exist" in d.columns and len(d) else -1,
        })

    return pd.DataFrame(rows)


def save_split_figures(summary: pd.DataFrame, pt: pd.DataFrame,
                       df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame,
                       out: Path) -> None:
    sev_counts = (
        pt.groupby(["split", "sev_bin"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=["train", "val", "test"], columns=["low", "medium", "high"], fill_value=0)
    )

    ax = sev_counts.plot(kind="bar", figsize=(8, 5), rot=0)
    ax.set_ylabel("Patients")
    ax.set_xlabel("Split")
    plt.tight_layout()
    plt.savefig(out / "severity_distribution_by_split.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()

    plt.figure(figsize=(10, 6), facecolor="white")
    all_masi = pd.concat([df_train[TOTAL_COL], df_val[TOTAL_COL], df_test[TOTAL_COL]], axis=0)
    bins = np.linspace(float(all_masi.min()), float(all_masi.max()), 16)
    plt.hist(df_train[TOTAL_COL].values, bins=bins, alpha=0.55, label="Train")
    plt.hist(df_val[TOTAL_COL].values, bins=bins, alpha=0.55, label="Val")
    plt.hist(df_test[TOTAL_COL].values, bins=bins, alpha=0.55, label="Test")
    plt.axvline(SEV_CUT_LOW, linestyle="--", linewidth=1)
    plt.axvline(SEV_CUT_HIGH, linestyle="--", linewidth=1)
    plt.xlabel("MASI_total_mean")
    plt.ylabel("Visits")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "masi_distribution_by_split.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()

    plt.figure(figsize=(7, 5), facecolor="white")
    plt.bar(summary["split"], summary["severe_visits_gt20"])
    plt.ylabel("Visits with MASI_total_mean > 20")
    plt.xlabel("Split")
    plt.tight_layout()
    plt.savefig(out / "high_masi_visits_by_split.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    out = Path(OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    manifest_path = Path(MANIFEST_CSV)
    image_root = Path(IMAGE_ROOT)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")
    if not image_root.exists():
        raise FileNotFoundError(f"Image root not found: {image_root}")

    df = pd.read_csv(manifest_path, dtype=str, encoding="utf-8-sig").fillna("")
    df.columns = [c.strip() for c in df.columns]

    if GROUP_COL not in df.columns:
        raise ValueError(f"Missing group column: {GROUP_COL}")
    if TOTAL_COL not in df.columns:
        raise ValueError(f"Missing total target column: {TOTAL_COL}")

    # Convert numeric target/components
    numeric_cols = [TOTAL_COL, "MASI_total_std"] + RAW_COMP + CLIP_COMP + COMP_CANON
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    before_target = len(df)
    df = df.dropna(subset=[TOTAL_COL]).copy()
    after_target = len(df)

    df, comp_source_mapping = choose_component_sources(df)

    # Strict image-path audit
    df = audit_image_paths(df, image_root=image_root, out=out)

    incomplete = df[df["n_paths_nonblank"] < 3].copy()
    missing_files = df[df["n_paths_exist"] < 3].copy()

    if len(incomplete) > 0:
        raise RuntimeError(
            f"Manifest contains {len(incomplete)} rows with blank image-path fields. "
            f"See {out / 'manifest_blank_image_paths.csv'}"
        )

    if len(missing_files) > 0:
        raise RuntimeError(
            f"Manifest contains {len(missing_files)} rows where one or more image files do not exist on HPC. "
            f"See {out / 'manifest_missing_existing_files.csv'}"
        )

    df["n_images"] = 3
    df["n_views_present"] = 3

    if "visit_id" in df.columns:
        dup = df[df["visit_id"].duplicated(keep=False)].copy()
        if len(dup) > 0:
            dup.to_csv(out / "duplicate_visit_ids.csv", index=False, encoding="utf-8-sig")
            raise RuntimeError(f"Duplicate visit_id values found. See {out / 'duplicate_visit_ids.csv'}")

    save_target_inconsistency(df, out, comp_source_mapping)

    df_train, df_val, df_test, pt = make_patient_wise_severity_split(df)

    save_patient_overlap_audit(df_train, df_val, df_test, out)

    df_train.to_csv(out / "split_train.csv", index=False, encoding="utf-8-sig")
    df_val.to_csv(out / "split_val.csv", index=False, encoding="utf-8-sig")
    df_test.to_csv(out / "split_test.csv", index=False, encoding="utf-8-sig")
    pt.to_csv(out / "patient_table.csv", index=False, encoding="utf-8-sig")

    summary = split_summary_table(df_train, df_val, df_test, pt)
    summary.to_csv(out / "split_summary.csv", index=False, encoding="utf-8-sig")

    save_split_figures(summary, pt, df_train, df_val, df_test, out)

    report = {
        "script": Path(__file__).name,
        "manifest_csv": str(manifest_path),
        "image_root": str(image_root),
        "output_dir": str(out.resolve()),
        "seed": SEED,
        "n_rows_original": int(before_target),
        "n_rows_after_target_filter": int(after_target),
        "n_rows_final": int(len(df)),
        "n_patients_final": int(df[GROUP_COL].nunique()),
        "strict_three_view_required": True,
        "group_col": GROUP_COL,
        "total_col": TOTAL_COL,
        "stratification_variable": "patient_max_masi",
        "severity_bins": {
            "low": f"< {SEV_CUT_LOW}",
            "medium": f">= {SEV_CUT_LOW} and < {SEV_CUT_HIGH}",
            "high": f">= {SEV_CUT_HIGH}",
        },
        "test_frac": TEST_FRAC,
        "val_frac": VAL_FRAC,
        "checkpoint_rule": CHECKPOINT_RULE,
        "earlystop_patience": EARLYSTOP_PATIENCE,
        "primary_target_note": "MASI_total_mean is the main target. Components are auxiliary/diagnostic.",
        "component_source_mapping": comp_source_mapping,
        "split_summary": summary.to_dict(orient="records"),
    }

    (out / "split_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    (out / "selection_rule.txt").write_text(
        CHECKPOINT_RULE + f" Patience={EARLYSTOP_PATIENCE}\n",
        encoding="utf-8"
    )

    (out / "primary_target_note.txt").write_text(
        "Primary target: MASI_total_mean. Components are auxiliary/diagnostic.\n",
        encoding="utf-8"
    )

    (out / "component_source_mapping.json").write_text(
        json.dumps(comp_source_mapping, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("=" * 80)
    print("[DONE] Clean Checkpoint 1 artifacts written to:")
    print(out.resolve())
    print("\n[SUMMARY]")
    print(summary.to_string(index=False))
    print("\n[NEXT STEP]")
    print("Update the A model script:")
    print(f'  SPLIT_DIR = "{out.resolve()}"')
    print("  MIN_VIEWS = 3")
    print("=" * 80)


if __name__ == "__main__":
    main()
