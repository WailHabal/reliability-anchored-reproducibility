# Sanitised historical scientific/deposition script.
# Local paths and identifiers were redacted for public deposition.
# Exact numerical reproduction requires the restricted institutional archive.

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
R203_E1_region_guided_tailaware_seed42.py
Single-file HPC script for the Melasma E1 region-guided tail-aware model.

IMPORTANT PROTOCOL RULE
-----------------------
E1 training must only be run after ROI overlay panels are inspected and signed off.
This script therefore has two modes:

1) Generate ROI overlays only, using train + validation split only:
   python3 R203_E1_region_guided_tailaware_seed42.py --mode overlays

2) Train E1 after ROI sign-off:
   python3 R203_E1_region_guided_tailaware_seed42.py --mode train --roi-signoff-confirmed

Default paths are redacted for release; provide authorised input and output paths through the CLI.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from torchvision import transforms

try:
    import timm
    import timm.data
except ModuleNotFoundError as exc:
    raise RuntimeError(
        "timm is required in the same environment used to run E1. "
        "Install with: python3 -m pip install --user -U timm safetensors huggingface_hub"
    ) from exc


# =============================================================================
# USER-EDITABLE DEFAULTS
# =============================================================================
RUN_TAG = "R203_E1_region_guided_tailaware_seed42"
SEED = 42

SPLIT_DIR = "<REDACTED_HPC_SCRIPT_PATH>"
IMAGE_ROOT = "<REDACTED_LOCAL_IMAGE_PATH>"
OUTPUT_ROOT = "<REDACTED_HPC_OUTPUT_PATH>"

# E1 uses 6 ROI crops per visit, so batch 8 is safer than 16. If your GPU has enough
# memory, run with --batch-size 16 to match the protocol preference.
DEFAULT_BATCH_SIZE = 8
MAX_EPOCHS = 250
NUM_WORKERS = 4

BACKBONE = "convnextv2_base.fcmae"
IMAGE_SIZE = 320
DROPOUT = 0.2

LR_BACKBONE = 5e-5
LR_HEADS = 1e-3
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
EARLYSTOP_PATIENCE_COMPOSITE = 20
MIN_DELTA_SCORE = 1e-4

# Losses
HUBER_BETA = 1.0
LAMBDA_REGION = 0.3
LAMBDA_RISK = 0.3
HIGH20_POS_WEIGHT = 5.0
RELIABILITY_S0 = 4.0
RELIABILITY_CLIP = (0.5, 1.5)
FINAL_WEIGHT_CLIP = (0.5, 6.0)

# Severity cutoffs
LOW_CUT = 10.0
HIGH_CUT = 20.0
CEILING_PRED_THRESHOLD = 18.0

# Locked canonical split counts after strict three-view filtering.
CANONICAL_EXPECTED = {
    "train": {"patients": 93, "visits": 261, "masi_gt20_visits": 13},
    "val": {"patients": 20, "visits": 61, "masi_gt20_visits": 4},
    "test": {"patients": 19, "visits": 39, "masi_gt20_visits": 3},
}

# View order inherited from E0/Piece 4 protocol: img_path_1 = front, img_path_2 = left, img_path_3 = right.
IMG_COLS = ["img_path_1", "img_path_2", "img_path_3"]
ALT_IMG_COLS = [("img_path_1", "img_path1"), ("img_path_2", "img_path2"), ("img_path_3", "img_path3")]

# E1 initial ROI boxes. These MUST be visually inspected before training.
# Coordinates are fractional: [x1, y1, x2, y2].
ROI_BOXES = {
    "F_front":  [0.12, 0.02, 0.88, 0.30],
    "RM_front": [0.50, 0.22, 0.92, 0.74],
    "RM_right": [0.12, 0.23, 0.88, 0.76],
    "LM_front": [0.08, 0.22, 0.50, 0.74],
    "LM_left":  [0.12, 0.23, 0.88, 0.76],
    "C_front":  [0.30, 0.66, 0.70, 0.94],
}
ROI_ORDER = ["F_front", "RM_front", "RM_right", "LM_front", "LM_left", "C_front"]
REGION_ORDER = ["F", "RM", "LM", "C"]


# =============================================================================
# Utility functions
# =============================================================================
def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))


def safe_tag(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(s)) or "run"


def write_json(obj: Any, path: str | Path) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def read_csv_any(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"CSV not found: {p}")
    df = pd.read_csv(p, dtype=str, encoding="utf-8-sig").fillna("")
    df.columns = [c.strip() for c in df.columns]
    return df


def safe_float(x: Any, default: float = float("nan")) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except Exception:
        return default


def severity_bin(v: float) -> str:
    v = float(v)
    if v <= LOW_CUT:
        return "low"
    if v <= HIGH_CUT:
        return "medium"
    return "high"


def infer_group_col(df: pd.DataFrame, preferred: str = "patient_group_id") -> str:
    if preferred in df.columns:
        return preferred
    for c in ["patient_group_id", "patient_code", "patient_no", "patient_id", "patient_global_id"]:
        if c in df.columns:
            return c
    raise ValueError("No patient/group column found in split files.")


def get_img_cols(df: pd.DataFrame) -> List[str]:
    cols = set(df.columns)
    out = []
    for canonical, alt in ALT_IMG_COLS:
        if canonical in cols:
            out.append(canonical)
        elif alt in cols:
            out.append(alt)
        else:
            out.append("")
    return out


def resolve_path(path_value: str, image_root: str | Path) -> Optional[Path]:
    path_value = str(path_value or "").strip()
    if not path_value:
        return None
    p = Path(path_value)
    if p.is_absolute():
        return p
    return Path(image_root) / p


def ensure_numeric_targets(df: pd.DataFrame, total_col: str = "MASI_total_mean") -> pd.DataFrame:
    df = df.copy()
    if total_col not in df.columns:
        raise ValueError(f"Missing required target column: {total_col}")
    df[total_col] = pd.to_numeric(df[total_col], errors="coerce")
    df = df.dropna(subset=[total_col]).copy()
    if "MASI_total_std" in df.columns:
        df["MASI_total_std"] = pd.to_numeric(df["MASI_total_std"], errors="coerce")
    return df


def add_view_counts(df: pd.DataFrame, image_root: str | Path) -> pd.DataFrame:
    df = df.copy()
    img_cols = get_img_cols(df)
    counts = []
    for _, row in df.iterrows():
        n = 0
        for c in img_cols:
            if not c:
                continue
            p = resolve_path(row.get(c, ""), image_root)
            if p is not None and p.exists():
                n += 1
        counts.append(n)
    df["n_views_present"] = counts
    return df


def load_fixed_splits(split_dir: str | Path, image_root: str | Path, total_col: str = "MASI_total_mean") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    split_dir = Path(split_dir)
    train = ensure_numeric_targets(read_csv_any(split_dir / "split_train.csv"), total_col)
    val = ensure_numeric_targets(read_csv_any(split_dir / "split_val.csv"), total_col)
    test = ensure_numeric_targets(read_csv_any(split_dir / "split_test.csv"), total_col)
    group_col = infer_group_col(train)

    # patient-disjoint audit
    groups = {"train": set(train[group_col].astype(str)), "val": set(val[group_col].astype(str)), "test": set(test[group_col].astype(str))}
    overlap = {
        "train_val": groups["train"] & groups["val"],
        "train_test": groups["train"] & groups["test"],
        "val_test": groups["val"] & groups["test"],
    }
    if any(len(v) for v in overlap.values()):
        raise RuntimeError(f"Split is not patient-disjoint: { {k: len(v) for k, v in overlap.items()} }")

    train = add_view_counts(train, image_root)
    val = add_view_counts(val, image_root)
    test = add_view_counts(test, image_root)
    train = train[train["n_views_present"] >= 3].copy()
    val = val[val["n_views_present"] >= 3].copy()
    test = test[test["n_views_present"] >= 3].copy()
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True), group_col


def split_stats(df: pd.DataFrame, group_col: str, total_col: str) -> Dict[str, Any]:
    y = pd.to_numeric(df[total_col], errors="coerce")
    return {
        "patients": int(df[group_col].nunique()),
        "visits": int(len(df)),
        "severe_visits_masi_gt20": int((y > HIGH_CUT).sum()),
        "masi_min": float(y.min()),
        "masi_max": float(y.max()),
        "masi_mean": float(y.mean()),
        "n_views_present_min": int(df["n_views_present"].min()),
        "n_views_present_max": int(df["n_views_present"].max()),
    }


def assert_canonical_split(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, group_col: str, total_col: str) -> Dict[str, Any]:
    report = {
        "train": split_stats(train, group_col, total_col),
        "val": split_stats(val, group_col, total_col),
        "test": split_stats(test, group_col, total_col),
    }
    mismatches = []
    for split, expected in CANONICAL_EXPECTED.items():
        got = report[split]
        if got["patients"] != expected["patients"]:
            mismatches.append((split, "patients", expected["patients"], got["patients"]))
        if got["visits"] != expected["visits"]:
            mismatches.append((split, "visits", expected["visits"], got["visits"]))
        if got["severe_visits_masi_gt20"] != expected["masi_gt20_visits"]:
            mismatches.append((split, "masi_gt20_visits", expected["masi_gt20_visits"], got["severe_visits_masi_gt20"]))
    if mismatches:
        raise RuntimeError(f"Canonical split lock failed: {mismatches}")
    print("[CANONICAL SPLIT LOCKED] checkpoint_1_clean_361 confirmed: train 93/261/13, val 20/61/4, test 19/39/3.", flush=True)
    return report


def copy_split_files(split_dir: str | Path, run_dir: Path) -> None:
    split_dir = Path(split_dir)
    for name in ["split_train.csv", "split_val.csv", "split_test.csv"]:
        src = split_dir / name
        if src.exists():
            shutil.copy2(src, run_dir / name)


# =============================================================================
# Regional target inference
# =============================================================================
def first_existing(row: pd.Series, names: Sequence[str]) -> Optional[float]:
    for n in names:
        if n in row.index:
            v = safe_float(row.get(n), default=float("nan"))
            if np.isfinite(v):
                return float(v)
    return None


def infer_component(row: pd.Series, canonical: str) -> Optional[float]:
    # flexible aliases for future-proofing
    aliases = {
        "AF": ["AF", "A_F", "area_F", "forehead_area", "F_A"],
        "DF": ["DF", "D_F", "darkness_F", "forehead_darkness", "F_D"],
        "HF": ["HF", "H_F", "homogeneity_F", "forehead_homogeneity", "F_H"],
        "ARM": ["ARM", "A_RM", "area_RM", "right_malar_area", "RM_A"],
        "DRM": ["DRM", "D_RM", "darkness_RM", "right_malar_darkness", "RM_D"],
        "HRM": ["HRM", "H_RM", "homogeneity_RM", "right_malar_homogeneity", "RM_H"],
        "ALM": ["ALM", "A_LM", "area_LM", "left_malar_area", "LM_A"],
        "DLM": ["DLM", "D_LM", "darkness_LM", "left_malar_darkness", "LM_D"],
        "HLM": ["HLM", "H_LM", "homogeneity_LM", "left_malar_homogeneity", "LM_H"],
        "AC": ["AC", "A_C", "area_C", "chin_area", "C_A"],
        "DC": ["DC", "D_C", "darkness_C", "chin_darkness", "C_D"],
        "HC": ["HC", "H_C", "homogeneity_C", "chin_homogeneity", "C_H"],
    }
    return first_existing(row, aliases.get(canonical, [canonical]))


def compute_region_targets_for_row(row: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    """Return regional target contributions [F, RM, LM, C] and mask.

    Priority:
      1. Direct regional contribution columns, if present.
      2. MASI component formula from A/D/H columns:
         F=0.3*AF*(DF+HF), RM=0.3*ARM*(DRM+HRM), LM=0.3*ALM*(DLM+HLM), C=0.1*AC*(DC+HC)
      3. If unavailable, return zero targets and zero mask, disabling region loss for this row.
    """
    direct_aliases = {
        "F": ["F", "region_F", "true_F", "F_true", "MASI_F", "F_contribution", "forehead_contribution"],
        "RM": ["RM", "region_RM", "true_RM", "RM_true", "MASI_RM", "RM_contribution", "right_malar_contribution"],
        "LM": ["LM", "region_LM", "true_LM", "LM_true", "MASI_LM", "LM_contribution", "left_malar_contribution"],
        "C": ["C", "region_C", "true_C", "C_true", "MASI_C", "C_contribution", "chin_contribution"],
    }
    vals = []
    direct_ok = True
    for r in REGION_ORDER:
        v = first_existing(row, direct_aliases[r])
        if v is None:
            direct_ok = False
            break
        vals.append(float(v))
    if direct_ok:
        arr = np.asarray(vals, dtype=np.float32)
        return arr, np.ones(4, dtype=np.float32)

    comps = {k: infer_component(row, k) for k in ["AF", "DF", "HF", "ARM", "DRM", "HRM", "ALM", "DLM", "HLM", "AC", "DC", "HC"]}
    needed = [["AF", "DF", "HF"], ["ARM", "DRM", "HRM"], ["ALM", "DLM", "HLM"], ["AC", "DC", "HC"]]
    if all(comps[k] is not None for group in needed for k in group):
        Fv = 0.3 * comps["AF"] * (comps["DF"] + comps["HF"])
        RMv = 0.3 * comps["ARM"] * (comps["DRM"] + comps["HRM"])
        LMv = 0.3 * comps["ALM"] * (comps["DLM"] + comps["HLM"])
        Cv = 0.1 * comps["AC"] * (comps["DC"] + comps["HC"])
        return np.asarray([Fv, RMv, LMv, Cv], dtype=np.float32), np.ones(4, dtype=np.float32)

    return np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.float32)


def add_region_target_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    regions = []
    masks = []
    for _, row in df.iterrows():
        r, m = compute_region_targets_for_row(row)
        regions.append(r)
        masks.append(m)
    reg = np.vstack(regions) if regions else np.zeros((0, 4), dtype=np.float32)
    msk = np.vstack(masks) if masks else np.zeros((0, 4), dtype=np.float32)
    for i, name in enumerate(REGION_ORDER):
        df[f"true_region_{name}"] = reg[:, i]
        df[f"true_region_{name}_mask"] = msk[:, i]
    df["region_target_available"] = msk.sum(axis=1) == 4
    return df


# =============================================================================
# Metrics
# =============================================================================
def mae_np(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    y = np.asarray(y_true, dtype=np.float64); p = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(y - p))) if len(y) else float("nan")


def rmse_np(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    y = np.asarray(y_true, dtype=np.float64); p = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y - p) ** 2))) if len(y) else float("nan")


def pearsonr_np(x: Sequence[float], y: Sequence[float], eps: float = 1e-12) -> float:
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        return float("nan")
    x = x - x.mean(); y = y - y.mean()
    denom = float(np.sqrt((x * x).sum()) * np.sqrt((y * y).sum()))
    if denom <= eps:
        return 0.0
    return float((x * y).sum() / denom)


def calibration_slope_intercept(y_true: Sequence[float], y_pred: Sequence[float]) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=np.float64); p = np.asarray(y_pred, dtype=np.float64)
    if len(y) < 2 or np.std(p) < 1e-12:
        return {"calibration_slope_true_on_pred": float("nan"), "calibration_intercept_true_on_pred": float("nan")}
    slope, intercept = np.polyfit(p, y, 1)
    return {"calibration_slope_true_on_pred": float(slope), "calibration_intercept_true_on_pred": float(intercept)}


def tail_mask_from_y(y_true: Sequence[float], gt_threshold: float = 15.0) -> Tuple[np.ndarray, str]:
    y = np.asarray(y_true, dtype=np.float64)
    if len(y) == 0:
        return np.zeros(0, dtype=bool), "empty"
    mask_gt = y > gt_threshold
    q75 = float(np.quantile(y, 0.75))
    mask_q = y >= q75
    if mask_gt.sum() >= mask_q.sum():
        return mask_gt, f"MASI > {gt_threshold:g}"
    return mask_q, f"upper quartile (MASI >= {q75:.3f})"


def classification_counts(y_true_bin: np.ndarray, y_pred_bin: np.ndarray) -> Dict[str, int]:
    t = np.asarray(y_true_bin).astype(bool); p = np.asarray(y_pred_bin).astype(bool)
    return {
        "tp": int(np.sum(t & p)),
        "fp": int(np.sum(~t & p)),
        "tn": int(np.sum(~t & ~p)),
        "fn": int(np.sum(t & ~p)),
    }


def rates_from_counts(c: Dict[str, int]) -> Dict[str, float]:
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    return {
        "sensitivity": float(tp / max(1, tp + fn)),
        "specificity": float(tn / max(1, tn + fp)),
        "ppv": float(tp / max(1, tp + fp)),
        "npv": float(tn / max(1, tn + fn)),
    }


def simple_auroc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    y = np.asarray(y_true).astype(int); s = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(y)) < 2:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    vals, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    for k, cnt in enumerate(counts):
        if cnt > 1:
            idx = np.where(inv == k)[0]
            ranks[idx] = ranks[idx].mean()
    n_pos = int(y.sum()); n_neg = int(len(y) - n_pos)
    rank_sum_pos = float(ranks[y == 1].sum())
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / max(1, n_pos * n_neg))


def simple_average_precision(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    y = np.asarray(y_true).astype(int); s = np.asarray(y_score, dtype=np.float64)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-s)
    y_sorted = y[order]
    tp_cum = np.cumsum(y_sorted == 1)
    fp_cum = np.cumsum(y_sorted == 0)
    precision = tp_cum / np.maximum(1, tp_cum + fp_cum)
    return float((precision * (y_sorted == 1)).sum() / max(1, y.sum()))


def select_threshold_by_fbeta(y_true: Sequence[int], y_prob: Sequence[float], beta: float = 2.0) -> Dict[str, float]:
    y = np.asarray(y_true).astype(int); p = np.asarray(y_prob, dtype=np.float64)
    if len(y) == 0:
        return {"threshold": 0.5, "f_beta": float("nan")}
    candidates = np.unique(np.concatenate([np.linspace(0.05, 0.95, 19), p]))
    best = {"threshold": 0.5, "f_beta": -1.0, "sensitivity": 0.0, "specificity": 0.0, "ppv": 0.0}
    beta2 = beta * beta
    for t in candidates:
        c = classification_counts(y == 1, p >= t)
        r = rates_from_counts(c)
        prec = r["ppv"]; rec = r["sensitivity"]
        f = (1 + beta2) * prec * rec / max(1e-12, beta2 * prec + rec)
        cand = {"threshold": float(t), "f_beta": float(f), **r, **{k: float(v) for k, v in c.items()}}
        if (
            cand["f_beta"] > best["f_beta"] + 1e-12
            or (abs(cand["f_beta"] - best["f_beta"]) <= 1e-12 and cand["sensitivity"] > best.get("sensitivity", 0.0) + 1e-12)
            or (abs(cand["f_beta"] - best["f_beta"]) <= 1e-12 and abs(cand["sensitivity"] - best.get("sensitivity", 0.0)) <= 1e-12 and cand["specificity"] > best.get("specificity", 0.0) + 1e-12)
        ):
            best = cand
    return best


def regression_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> Dict[str, Any]:
    y = np.asarray(y_true, dtype=np.float64); p = np.asarray(y_pred, dtype=np.float64)
    out = {
        "mae": mae_np(y, p),
        "rmse": rmse_np(y, p),
        "pearson": pearsonr_np(y, p),
        "pred_std": float(np.std(p)) if len(p) else float("nan"),
        "pred_min": float(np.min(p)) if len(p) else float("nan"),
        "pred_max": float(np.max(p)) if len(p) else float("nan"),
        "true_min": float(np.min(y)) if len(y) else float("nan"),
        "true_max": float(np.max(y)) if len(y) else float("nan"),
        "high_true_n": int(np.sum(y > HIGH_CUT)) if len(y) else 0,
        "high_pred_n_gt20": int(np.sum(p > HIGH_CUT)) if len(p) else 0,
    }
    mask, desc = tail_mask_from_y(y, gt_threshold=15.0)
    out["tail_mae"] = mae_np(y[mask], p[mask]) if mask.sum() else float("nan")
    out["tail_rmse"] = rmse_np(y[mask], p[mask]) if mask.sum() else float("nan")
    out["tail_n"] = int(mask.sum())
    out["tail_definition_actual"] = desc
    true_high = y > HIGH_CUT
    for thr in [18.0, 20.0]:
        c = classification_counts(true_high, p > thr)
        r = rates_from_counts(c)
        out[f"reg_gt{int(thr)}_sensitivity_high20"] = r["sensitivity"]
        out[f"reg_gt{int(thr)}_specificity_high20"] = r["specificity"]
        out[f"reg_gt{int(thr)}_ppv_high20"] = r["ppv"]
        out[f"reg_gt{int(thr)}_false_high_count"] = c["fp"]
        out[f"reg_gt{int(thr)}_false_low_severe_count"] = c["fn"]
    out.update(calibration_slope_intercept(y, p))
    return out


def risk_metrics(y_true: Sequence[float], risk_prob: Sequence[float], threshold: Optional[float] = None) -> Dict[str, Any]:
    y = (np.asarray(y_true, dtype=np.float64) > HIGH_CUT).astype(int)
    p = np.asarray(risk_prob, dtype=np.float64)
    out = {
        "risk_auroc": simple_auroc(y, p),
        "risk_auprc": simple_average_precision(y, p),
        "risk_positive_n": int(y.sum()),
        "risk_negative_n": int(len(y) - y.sum()),
    }
    if threshold is None:
        sel = select_threshold_by_fbeta(y, p, beta=2.0)
        threshold = float(sel["threshold"])
        out["risk_threshold_source"] = "selected_on_validation_or_split"
        out["risk_threshold_f2"] = float(sel.get("f_beta", float("nan")))
    else:
        out["risk_threshold_source"] = "external_validation_threshold"
        out["risk_threshold_f2"] = float("nan")
    c = classification_counts(y == 1, p >= threshold)
    r = rates_from_counts(c)
    out.update({f"risk_{k}": float(v) for k, v in r.items()})
    out.update({f"risk_{k}": int(v) for k, v in c.items()})
    out["risk_threshold"] = float(threshold)
    return out


def severity_metrics_df(y_true: Sequence[float], y_pred: Sequence[float]) -> pd.DataFrame:
    y = np.asarray(y_true, dtype=np.float64); p = np.asarray(y_pred, dtype=np.float64)
    bins = np.array([severity_bin(v) for v in y], dtype=object)
    rows = []
    for sev in ["low", "medium", "high"]:
        m = bins == sev
        yy = y[m]; pp = p[m]
        rows.append({
            "sev": sev,
            "n": int(m.sum()),
            "mean_true": float(np.mean(yy)) if len(yy) else float("nan"),
            "mean_pred": float(np.mean(pp)) if len(pp) else float("nan"),
            "bias_pred_minus_true": float(np.mean(pp - yy)) if len(yy) else float("nan"),
            "mae": mae_np(yy, pp),
            "rmse": rmse_np(yy, pp),
        })
    return pd.DataFrame(rows)


def region_metrics_df(y_true_regions: np.ndarray, pred_regions: np.ndarray, mask_regions: np.ndarray) -> pd.DataFrame:
    rows = []
    for i, name in enumerate(REGION_ORDER):
        m = mask_regions[:, i] > 0.5
        y = y_true_regions[m, i]
        p = pred_regions[m, i]
        rows.append({
            "region": name,
            "n": int(m.sum()),
            "mae": mae_np(y, p),
            "rmse": rmse_np(y, p),
            "pearson": pearsonr_np(y, p),
            "mean_true": float(np.mean(y)) if len(y) else float("nan"),
            "mean_pred": float(np.mean(p)) if len(p) else float("nan"),
            "bias_pred_minus_true": float(np.mean(p - y)) if len(y) else float("nan"),
            "true_min": float(np.min(y)) if len(y) else float("nan"),
            "true_max": float(np.max(y)) if len(y) else float("nan"),
            "pred_min": float(np.min(p)) if len(p) else float("nan"),
            "pred_max": float(np.max(p)) if len(p) else float("nan"),
        })
    return pd.DataFrame(rows)


# =============================================================================
# Dataset and sampler
# =============================================================================
def crop_fractional(im: Image.Image, box: Sequence[float]) -> Image.Image:
    w, h = im.size
    x1, y1, x2, y2 = box
    px = [int(round(x1 * w)), int(round(y1 * h)), int(round(x2 * w)), int(round(y2 * h))]
    px[0] = max(0, min(w - 1, px[0])); px[1] = max(0, min(h - 1, px[1]))
    px[2] = max(px[0] + 1, min(w, px[2])); px[3] = max(px[1] + 1, min(h, px[3]))
    return im.crop(tuple(px))


class MelasmaE1ROIDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_root: str | Path, tf, total_col: str = "MASI_total_mean"):
        self.df = df.reset_index(drop=True)
        self.image_root = Path(image_root)
        self.tf = tf
        self.total_col = total_col
        self.img_cols = get_img_cols(self.df)
        if not all(self.img_cols):
            raise ValueError(f"Expected three image columns; found {self.img_cols}")

    def __len__(self) -> int:
        return len(self.df)

    def _load_pil(self, path_value: str) -> Image.Image:
        p = resolve_path(path_value, self.image_root)
        if p is None or not p.exists():
            raise FileNotFoundError(f"Image missing: {path_value}")
        return Image.open(p).convert("RGB")

    def __getitem__(self, idx: int):
        row = self.df.iloc[int(idx)]
        front = self._load_pil(row[self.img_cols[0]])
        left = self._load_pil(row[self.img_cols[1]])
        right = self._load_pil(row[self.img_cols[2]])
        crops = [
            crop_fractional(front, ROI_BOXES["F_front"]),
            crop_fractional(front, ROI_BOXES["RM_front"]),
            crop_fractional(right, ROI_BOXES["RM_right"]),
            crop_fractional(front, ROI_BOXES["LM_front"]),
            crop_fractional(left, ROI_BOXES["LM_left"]),
            crop_fractional(front, ROI_BOXES["C_front"]),
        ]
        x = torch.stack([self.tf(c) for c in crops], dim=0)  # [6,C,H,W]
        y = torch.tensor([float(row[self.total_col])], dtype=torch.float32)
        std = safe_float(row.get("MASI_total_std", np.nan), default=np.nan)
        y_std = torch.tensor([0.0 if not np.isfinite(std) else std], dtype=torch.float32)
        std_mask = torch.tensor([1.0 if np.isfinite(std) else 0.0], dtype=torch.float32)
        y_high20 = torch.tensor([1.0 if float(row[self.total_col]) > HIGH_CUT else 0.0], dtype=torch.float32)
        y_reg = torch.tensor([float(row[f"true_region_{r}"]) for r in REGION_ORDER], dtype=torch.float32)
        reg_mask = torch.tensor([float(row[f"true_region_{r}_mask"]) for r in REGION_ORDER], dtype=torch.float32)
        group = str(row.get("patient_group_id", row.get("patient_code", "")))
        vid = str(row.get("visit_id", row.get("visit_yyyymmdd", str(idx))))
        return x, y, y_std, std_mask, y_high20, y_reg, reg_mask, group, vid


class PatientSeverityBalancedSampler(Sampler[int]):
    def __init__(self, df: pd.DataFrame, group_col: str, total_col: str, epoch_length: Optional[int] = None, seed: int = 42):
        self.df = df.reset_index(drop=True)
        self.group_col = group_col
        self.total_col = total_col
        self.epoch_length = int(epoch_length or len(self.df))
        self.rng = np.random.RandomState(int(seed))
        self.patient_to_indices: Dict[str, List[int]] = {}
        self.bin_to_patients: Dict[str, List[str]] = {"low": [], "medium": [], "high": []}
        for g, sub in self.df.groupby(group_col, dropna=False):
            gid = str(g)
            self.patient_to_indices[gid] = sub.index.astype(int).tolist()
            patient_max = float(pd.to_numeric(sub[total_col], errors="coerce").max())
            self.bin_to_patients[severity_bin(patient_max)].append(gid)
        self.available_bins = [b for b in ["low", "medium", "high"] if self.bin_to_patients[b]]
        p = np.ones(len(self.available_bins), dtype=np.float64) / max(1, len(self.available_bins))
        self.available_probs = p
        self.last_bins: List[str] = []
        self.last_patients: List[str] = []

    def __len__(self) -> int:
        return self.epoch_length

    def __iter__(self) -> Iterator[int]:
        idxs = []
        bins = []
        patients = []
        for _ in range(self.epoch_length):
            b = str(self.rng.choice(self.available_bins, p=self.available_probs))
            p = str(self.rng.choice(self.bin_to_patients[b]))
            idx = int(self.rng.choice(self.patient_to_indices[p]))
            idxs.append(idx); bins.append(b); patients.append(p)
        self.last_bins = bins; self.last_patients = patients
        return iter(idxs)

    def last_epoch_summary(self) -> Dict[str, Any]:
        bins = pd.Series(self.last_bins, dtype=object)
        patients = pd.Series(self.last_patients, dtype=object)
        return {
            "sampled_low": int((bins == "low").sum()),
            "sampled_medium": int((bins == "medium").sum()),
            "sampled_high": int((bins == "high").sum()),
            "unique_patients_sampled": int(patients.nunique()) if len(patients) else 0,
            "unique_high_patients_sampled": int(patients[bins == "high"].nunique()) if len(patients) else 0,
        }


def build_patient_severity_table(df: pd.DataFrame, group_col: str, total_col: str) -> pd.DataFrame:
    pt = df.groupby(group_col, dropna=False)[total_col].agg(patient_max="max", patient_median="median", n_visits="size").reset_index()
    pt["severity_bin"] = pt["patient_max"].astype(float).map(severity_bin)
    return pt


# =============================================================================
# Model
# =============================================================================
def build_transforms(backbone: str, image_size: int, pretrained: bool = True):
    tmp = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
    cfg = timm.data.resolve_model_data_config(tmp)
    mean = cfg.get("mean", (0.485, 0.456, 0.406))
    std = cfg.get("std", (0.229, 0.224, 0.225))
    del tmp
    train_tf = transforms.Compose([
        transforms.Resize(int(image_size * 1.08)),
        transforms.RandomRotation(degrees=3),
        transforms.CenterCrop(image_size),
        transforms.RandomApply([transforms.ColorJitter(brightness=0.05, contrast=0.05, saturation=0.02, hue=0.0)], p=0.4),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(int(image_size * 1.08)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return train_tf, val_tf, list(mean), list(std)


class ConvNeXtFeature(nn.Module):
    def __init__(self, backbone: str, pretrained: bool = True):
        super().__init__()
        self.model = timm.create_model(backbone, pretrained=pretrained, num_classes=0, global_pool="avg")
        self.feat_dim = getattr(self.model, "num_features", None)
        if self.feat_dim is None:
            with torch.no_grad():
                out = self.model(torch.zeros(1, 3, 224, 224))
                self.feat_dim = int(out.shape[-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class E1RegionGuidedModel(nn.Module):
    def __init__(self, backbone: str = BACKBONE, pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        self.encoder = ConvNeXtFeature(backbone, pretrained=pretrained)
        Fdim = int(self.encoder.feat_dim)
        def region_head():
            return nn.Sequential(nn.Linear(Fdim, 256), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(256, 1))
        self.head_F = region_head()
        self.head_RM = region_head()
        self.head_LM = region_head()
        self.head_C = region_head()
        self.risk_head = nn.Sequential(nn.Linear(Fdim * 4, 512), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(512, 1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [B,6,C,H,W] = Ffront, RMfront, RMright, LMfront, LMleft, Cfront
        B, R, C, H, W = x.shape
        feats = self.encoder(x.view(B * R, C, H, W)).view(B, R, -1)
        F_feat = feats[:, 0]
        RM_feat = 0.5 * (feats[:, 1] + feats[:, 2])
        LM_feat = 0.5 * (feats[:, 3] + feats[:, 4])
        C_feat = feats[:, 5]
        pred_F = F.softplus(self.head_F(F_feat))
        pred_RM = F.softplus(self.head_RM(RM_feat))
        pred_LM = F.softplus(self.head_LM(LM_feat))
        pred_C = F.softplus(self.head_C(C_feat))
        pred_regions = torch.cat([pred_F, pred_RM, pred_LM, pred_C], dim=1)
        pred_total = pred_regions.sum(dim=1, keepdim=True)
        risk_logit = self.risk_head(torch.cat([F_feat, RM_feat, LM_feat, C_feat], dim=1))
        return pred_regions, pred_total, risk_logit


# =============================================================================
# Loss/eval helpers
# =============================================================================
def compute_reliability_median(train_df: pd.DataFrame) -> float:
    if "MASI_total_std" not in train_df.columns:
        return 1.0
    std = pd.to_numeric(train_df["MASI_total_std"], errors="coerce").to_numpy(dtype=float)
    raw = 1.0 / (std ** 2 + RELIABILITY_S0 ** 2)
    raw = raw[np.isfinite(raw)]
    return float(np.median(raw)) if len(raw) else 1.0


def regression_weights(y: torch.Tensor, y_std: torch.Tensor, std_mask: torch.Tensor, reliability_median: float) -> torch.Tensor:
    sev = torch.ones_like(y)
    sev = torch.where(y > LOW_CUT, torch.full_like(sev, 1.5), sev)
    sev = torch.where(y > HIGH_CUT, torch.full_like(sev, 3.0), sev)
    raw = 1.0 / (y_std ** 2 + RELIABILITY_S0 ** 2)
    rel = raw / max(1e-12, float(reliability_median))
    rel = torch.where(std_mask > 0.5, rel, torch.ones_like(rel))
    rel = rel.clamp(RELIABILITY_CLIP[0], RELIABILITY_CLIP[1])
    return (sev * rel).clamp(FINAL_WEIGHT_CLIP[0], FINAL_WEIGHT_CLIP[1])


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device, amp_enabled: bool = True, ac_dtype=torch.float16) -> Dict[str, Any]:
    model.eval()
    ys, ps, logits, groups, vids = [], [], [], [], []
    pred_regs, true_regs, reg_masks = [], [], []
    for x, y, _ystd, _stdmask, _yh, y_reg, reg_mask, g, vid in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=ac_dtype, enabled=(device.type == "cuda" and amp_enabled)):
            pr, pt, logit = model(x)
        ys.extend(y.squeeze(1).detach().cpu().numpy().astype(float).tolist())
        ps.extend(pt.squeeze(1).detach().float().cpu().numpy().astype(float).tolist())
        logits.extend(logit.squeeze(1).detach().float().cpu().numpy().astype(float).tolist())
        pred_regs.append(pr.detach().float().cpu().numpy().astype(float))
        true_regs.append(y_reg.detach().cpu().numpy().astype(float))
        reg_masks.append(reg_mask.detach().cpu().numpy().astype(float))
        groups.extend([str(v) for v in g])
        vids.extend([str(v) for v in vid])
    logit_arr = np.asarray(logits, dtype=np.float64)
    prob = 1.0 / (1.0 + np.exp(-logit_arr))
    return {
        "y_true": np.asarray(ys, dtype=np.float64),
        "y_pred": np.asarray(ps, dtype=np.float64),
        "risk_logit": logit_arr,
        "risk_prob": prob,
        "pred_regions": np.vstack(pred_regs) if pred_regs else np.zeros((0, 4)),
        "true_regions": np.vstack(true_regs) if true_regs else np.zeros((0, 4)),
        "region_masks": np.vstack(reg_masks) if reg_masks else np.zeros((0, 4)),
        "group": np.asarray(groups, dtype=object),
        "visit_id": np.asarray(vids, dtype=object),
    }


def summarise_outputs(out: Dict[str, Any], risk_threshold: Optional[float] = None) -> Dict[str, Any]:
    summ = regression_metrics(out["y_true"], out["y_pred"])
    summ.update(risk_metrics(out["y_true"], out["risk_prob"], threshold=risk_threshold))
    summ["checkpoint_score_rmse_plus_0p3_tail_mae"] = float(summ["rmse"] + 0.3 * summ["tail_mae"])
    return summ


def save_predictions(df: pd.DataFrame, out: Dict[str, Any], path: str | Path, risk_threshold: float) -> None:
    res = df.copy().reset_index(drop=True)
    res["y_true_total"] = out["y_true"]
    res["y_pred_total_region_sum"] = out["y_pred"]
    res["residual_region_sum"] = res["y_pred_total_region_sum"] - res["y_true_total"]
    for i, r in enumerate(REGION_ORDER):
        res[f"true_region_{r}_used"] = out["true_regions"][:, i]
        res[f"pred_region_{r}"] = out["pred_regions"][:, i]
        res[f"region_{r}_target_mask"] = out["region_masks"][:, i]
    res["risk_logit_high20"] = out["risk_logit"]
    res["risk_prob_high20"] = out["risk_prob"]
    res["risk_pred_high20"] = (out["risk_prob"] >= float(risk_threshold)).astype(int)
    res["reg_pred_gt18"] = (out["y_pred"] > 18.0).astype(int)
    res["reg_pred_gt20"] = (out["y_pred"] > 20.0).astype(int)
    res["true_high20"] = (out["y_true"] > HIGH_CUT).astype(int)
    res["abs_error_region_sum"] = np.abs(res["residual_region_sum"])
    res.to_csv(path, index=False, encoding="utf-8-sig")


def save_metric_tables(split_outputs: Dict[str, Dict[str, Any]], out_dir: Path, val_risk_threshold: float) -> pd.DataFrame:
    rows = []
    for split, out in split_outputs.items():
        summ = summarise_outputs(out, risk_threshold=val_risk_threshold)
        rows.append({"split": split, "n": int(len(out["y_true"])), **summ})
        severity_metrics_df(out["y_true"], out["y_pred"]).to_csv(out_dir / f"severity_metrics_{split}.csv", index=False, encoding="utf-8-sig")
        region_metrics_df(out["true_regions"], out["pred_regions"], out["region_masks"]).to_csv(out_dir / f"region_metrics_{split}.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame([risk_metrics(out["y_true"], out["risk_prob"], threshold=val_risk_threshold)]).to_csv(out_dir / f"risk_metrics_{split}.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame([calibration_slope_intercept(out["y_true"], out["y_pred"])]).to_csv(out_dir / f"calibration_metrics_{split}.csv", index=False, encoding="utf-8-sig")
    overall = pd.DataFrame(rows)
    overall.to_csv(out_dir / "prediction_metrics_overall.csv", index=False, encoding="utf-8-sig")
    return overall


def plot_training_curves(history: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def _plot(cols, filename, ylabel):
        plt.figure(figsize=(12, 6), facecolor="white")
        for c in cols:
            if c in history.columns:
                plt.plot(history["epoch"], history[c], label=c)
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / filename, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()

    _plot(["train_rmse", "val_rmse"], "curves_rmse.png", "RMSE")
    _plot(["train_mae", "val_mae", "val_tail_mae"], "curves_mae_tail.png", "MAE")
    _plot(["val_pred_std", "val_pred_max"], "curves_prediction_spread.png", "Prediction spread / max")
    _plot(["val_reg_gt18_sensitivity_high20", "val_risk_sensitivity"], "curves_high20_sensitivity.png", "Sensitivity")
    _plot(["val_checkpoint_score"], "curves_checkpoint_score.png", "Composite score")


def plot_scatter_residual_hist(y_true, y_pred, out_dir: Path, prefix: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y = np.asarray(y_true, dtype=float); p = np.asarray(y_pred, dtype=float)
    if len(y) == 0:
        return
    resid = p - y
    plt.figure(figsize=(7, 7), facecolor="white")
    plt.scatter(y, p, s=24, alpha=0.65)
    mn = float(min(y.min(), p.min())); mx = float(max(y.max(), p.max()))
    plt.plot([mn, mx], [mn, mx], linestyle="--")
    plt.xlabel("True MASI_total_mean"); plt.ylabel("Predicted MASI_total_mean")
    plt.tight_layout(); plt.savefig(out_dir / f"{prefix}_scatter.png", dpi=300, bbox_inches="tight", facecolor="white"); plt.close()
    plt.figure(figsize=(8, 5), facecolor="white")
    plt.scatter(y, resid, s=24, alpha=0.65)
    plt.axhline(0, linestyle="--")
    plt.xlabel("True MASI_total_mean"); plt.ylabel("Residual (pred - true)")
    plt.tight_layout(); plt.savefig(out_dir / f"{prefix}_residuals.png", dpi=300, bbox_inches="tight", facecolor="white"); plt.close()
    plt.figure(figsize=(8, 5), facecolor="white")
    plt.hist(p, bins=20)
    plt.xlabel("Predicted MASI_total_mean"); plt.ylabel("Count")
    plt.tight_layout(); plt.savefig(out_dir / f"{prefix}_prediction_histogram.png", dpi=300, bbox_inches="tight", facecolor="white"); plt.close()


# =============================================================================
# ROI overlay generation
# =============================================================================
def draw_box(draw: ImageDraw.ImageDraw, im: Image.Image, box: Sequence[float], label: str, color: Tuple[int, int, int]) -> None:
    w, h = im.size
    x1, y1, x2, y2 = box
    xy = [int(x1*w), int(y1*h), int(x2*w), int(y2*h)]
    draw.rectangle(xy, outline=color, width=4)
    draw.text((xy[0] + 4, xy[1] + 4), label, fill=color)


def make_roi_overlay_panels(train: pd.DataFrame, val: pd.DataFrame, image_root: str | Path, run_dir: Path, n_per_bin: int = 8) -> None:
    out_dir = run_dir / "roi_overlay_panels_train_val_only"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.concat([train.assign(split="train"), val.assign(split="val")], ignore_index=True)
    df["sev_bin"] = df["MASI_total_mean"].astype(float).map(severity_bin)
    sampled = []
    rng = np.random.RandomState(SEED)
    for sev in ["low", "medium", "high"]:
        sub = df[df["sev_bin"] == sev]
        if len(sub) == 0:
            continue
        sampled.append(sub.sample(n=min(n_per_bin, len(sub)), random_state=int(rng.randint(0, 999999))))
    samp = pd.concat(sampled, ignore_index=True) if sampled else df.head(0)
    checklist_rows = []
    img_cols = get_img_cols(samp)
    for i, row in samp.iterrows():
        front = Image.open(resolve_path(row[img_cols[0]], image_root)).convert("RGB")
        left = Image.open(resolve_path(row[img_cols[1]], image_root)).convert("RGB")
        right = Image.open(resolve_path(row[img_cols[2]], image_root)).convert("RGB")
        # Resize copies for a compact panel.
        max_w = 380
        def resize_keep(im):
            w, h = im.size
            scale = max_w / float(w)
            return im.resize((max_w, int(h * scale)))
        front_r, left_r, right_r = resize_keep(front), resize_keep(left), resize_keep(right)
        for im, view in [(front_r, "front"), (left_r, "left"), (right_r, "right")]:
            dr = ImageDraw.Draw(im)
            if view == "front":
                draw_box(dr, im, ROI_BOXES["F_front"], "F", (255, 0, 0))
                draw_box(dr, im, ROI_BOXES["RM_front"], "RM_front", (0, 180, 0))
                draw_box(dr, im, ROI_BOXES["LM_front"], "LM_front", (0, 0, 255))
                draw_box(dr, im, ROI_BOXES["C_front"], "C", (255, 128, 0))
            elif view == "left":
                draw_box(dr, im, ROI_BOXES["LM_left"], "LM_left", (0, 0, 255))
            elif view == "right":
                draw_box(dr, im, ROI_BOXES["RM_right"], "RM_right", (0, 180, 0))
        header_h = 90
        H = max(front_r.height, left_r.height, right_r.height)
        W = front_r.width + left_r.width + right_r.width
        canvas = Image.new("RGB", (W, H + header_h), (255, 255, 255))
        canvas.paste(front_r, (0, header_h)); canvas.paste(left_r, (front_r.width, header_h)); canvas.paste(right_r, (front_r.width + left_r.width, header_h))
        dr = ImageDraw.Draw(canvas)
        label = f"{row.get('split','')} | {row.get('visit_id', row.get('visit_yyyymmdd',''))} | patient={row.get('patient_group_id', row.get('patient_code',''))} | MASI={float(row['MASI_total_mean']):.2f} | {row['sev_bin']}"
        dr.text((8, 8), label, fill=(0, 0, 0))
        fname = f"{i+1:03d}_{safe_tag(str(row.get('split','')))}_{safe_tag(str(row.get('visit_id', row.get('visit_yyyymmdd', i))))}.png"
        canvas.save(out_dir / fname)
        checklist_rows.append({
            "panel_file": fname,
            "split": row.get("split", ""),
            "patient_group_id": row.get("patient_group_id", row.get("patient_code", "")),
            "visit_id": row.get("visit_id", row.get("visit_yyyymmdd", "")),
            "MASI_total_mean": float(row["MASI_total_mean"]),
            "severity_bin": row["sev_bin"],
            "F_front_pass": "",
            "RM_front_pass": "",
            "RM_right_pass": "",
            "LM_front_pass": "",
            "LM_left_pass": "",
            "C_front_pass": "",
            "notes": "",
        })
    pd.DataFrame(checklist_rows).to_csv(run_dir / "roi_signoff_checklist.csv", index=False, encoding="utf-8-sig")
    write_json({"roi_boxes": ROI_BOXES, "roi_order": ROI_ORDER, "note": "Panels generated from train+validation only. Test not used for ROI decisions."}, run_dir / "roi_template_description.json")
    print(f"[ROI OVERLAYS SAVED] {out_dir}", flush=True)


# =============================================================================
# Training functions
# =============================================================================
def make_run_dir(output_root: str | Path, run_tag: str, seed: int, mode: str) -> Path:
    root = Path(output_root); root.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = root / f"{safe_tag(run_tag)}_{mode}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def build_loaders(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, image_root: str | Path, batch_size: int, seed: int):
    train_tf, val_tf, mean, std = build_transforms(BACKBONE, IMAGE_SIZE, pretrained=True)
    ds_train = MelasmaE1ROIDataset(train, image_root, train_tf)
    ds_train_eval = MelasmaE1ROIDataset(train, image_root, val_tf)
    ds_val = MelasmaE1ROIDataset(val, image_root, val_tf)
    ds_test = MelasmaE1ROIDataset(test, image_root, val_tf)
    sampler = PatientSeverityBalancedSampler(train, group_col="patient_group_id", total_col="MASI_total_mean", epoch_length=len(train), seed=seed)
    pin = torch.cuda.is_available()
    dl_train = DataLoader(ds_train, batch_size=batch_size, sampler=sampler, shuffle=False, num_workers=NUM_WORKERS, pin_memory=pin)
    dl_train_eval = DataLoader(ds_train_eval, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS, pin_memory=pin)
    dl_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS, pin_memory=pin)
    dl_test = DataLoader(ds_test, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS, pin_memory=pin)
    return dl_train, dl_train_eval, dl_val, dl_test, sampler, {"mean": mean, "std": std}


def save_checkpoint(path: Path, model: nn.Module, optimizer, epoch: int, config: Dict[str, Any], metrics: Dict[str, Any], risk_threshold: float) -> None:
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": int(epoch), "config": config, "metrics": metrics, "risk_threshold": float(risk_threshold)}, path)


def load_checkpoint_model(path: Path, device: torch.device) -> E1RegionGuidedModel:
    model = E1RegionGuidedModel(BACKBONE, pretrained=True, dropout=DROPOUT).to(device)
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt.get("model", ckpt), strict=True)
    model.eval()
    return model


def train_e1(args, train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, group_col: str, split_report: Dict[str, Any], run_dir: Path) -> None:
    config = {
        "run_tag": RUN_TAG,
        "seed": args.seed,
        "model": {
            "architecture": "E1_region_guided_multiview_tailaware",
            "backbone": BACKBONE,
            "image_size": IMAGE_SIZE,
            "roi_boxes": ROI_BOXES,
            "region_heads": "region_specific",
            "regional_output": "softplus_nonnegative",
            "final_regression_output": "region_sum",
            "high20_risk_head": True,
        },
        "training": {
            "batch_size": args.batch_size,
            "max_epochs": args.max_epochs,
            "optimizer": "AdamW",
            "lr_backbone": LR_BACKBONE,
            "lr_heads": LR_HEADS,
            "weight_decay": WEIGHT_DECAY,
            "grad_clip": GRAD_CLIP,
            "earlystop_patience_composite": EARLYSTOP_PATIENCE_COMPOSITE,
            "amp": True,
            "compute_note": "Default batch size is 8 because E1 encodes 6 ROI crops per visit; use --batch-size 16 if memory permits.",
        },
        "loss": {
            "total_regression": "weighted_huber",
            "huber_beta": HUBER_BETA,
            "lambda_region": LAMBDA_REGION,
            "risk_loss": "BCEWithLogitsLoss",
            "high20_pos_weight": HIGH20_POS_WEIGHT,
            "lambda_risk": LAMBDA_RISK,
            "reliability_s0": RELIABILITY_S0,
            "reliability_clip": RELIABILITY_CLIP,
            "final_weight_clip": FINAL_WEIGHT_CLIP,
        },
        "checkpointing": {
            "primary_score": "val_rmse + 0.3 * val_tail_mae",
            "selected_for_test": "best_composite",
            "test_set_role": "locked holdout confirmation only; not used for checkpoint/threshold/lambda/ROI decisions",
            "save": ["best_rmse", "best_tail_mae", "best_composite", "best_high_recall", "last"],
        },
        "split_report": split_report,
        "roi_signoff_confirmed": bool(args.roi_signoff_confirmed),
    }
    write_json(config, run_dir / "config.json")
    write_json({"roi_boxes": ROI_BOXES, "roi_order": ROI_ORDER, "view_order": {"img_path_1": "front", "img_path_2": "left", "img_path_3": "right"}}, run_dir / "roi_template_description.json")
    (run_dir / "selection_rule.txt").write_text("Primary checkpoint score: validation_RMSE + 0.3 * validation_tail_MAE. Test set locked; validation-only checkpoint and threshold selection.\n", encoding="utf-8")
    (run_dir / "rerun_command.txt").write_text(f"python3 {Path(__file__).name} --mode train --roi-signoff-confirmed --seed {args.seed} --batch-size {args.batch_size}\n", encoding="utf-8")

    # Save target availability report.
    region_avail = {
        "train_region_targets_available_rows": int(train["region_target_available"].sum()),
        "val_region_targets_available_rows": int(val["region_target_available"].sum()),
        "test_region_targets_available_rows": int(test["region_target_available"].sum()),
        "train_total_rows": int(len(train)),
        "val_total_rows": int(len(val)),
        "test_total_rows": int(len(test)),
        "note": "If region targets are unavailable, lambda_region effectively contributes zero for those rows.",
    }
    write_json(region_avail, run_dir / "region_target_availability.json")
    if region_avail["train_region_targets_available_rows"] == 0:
        print("[WARNING] No regional component targets found. Region loss will be disabled; E1 still trains region-sum total but regional supervision is absent.", flush=True)

    patient_table = build_patient_severity_table(train, group_col, "MASI_total_mean")
    patient_table.to_csv(run_dir / "patient_severity_table.csv", index=False, encoding="utf-8-sig")

    dl_train, dl_train_eval, dl_val, dl_test, sampler, data_cfg = build_loaders(train, val, test, args.image_root, args.batch_size, args.seed)
    write_json(data_cfg, run_dir / "data_config.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[RUN_DIR] {run_dir}", flush=True)
    print(f"[DEVICE] {device}", flush=True)
    if device.type == "cuda":
        try:
            print(f"[GPU] {torch.cuda.get_device_name(0)}", flush=True)
        except Exception:
            pass

    model = E1RegionGuidedModel(BACKBONE, pretrained=True, dropout=DROPOUT).to(device)
    backbone_params = list(model.encoder.parameters())
    head_params = list(model.head_F.parameters()) + list(model.head_RM.parameters()) + list(model.head_LM.parameters()) + list(model.head_C.parameters()) + list(model.risk_head.parameters())
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": LR_BACKBONE},
        {"params": head_params, "lr": LR_HEADS},
    ], weight_decay=WEIGHT_DECAY)

    huber_none = nn.SmoothL1Loss(beta=HUBER_BETA, reduction="none")
    pos_weight = torch.tensor([HIGH20_POS_WEIGHT], dtype=torch.float32, device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="mean")
    reliability_median = compute_reliability_median(train)
    write_json({"reliability_median_raw": reliability_median}, run_dir / "reliability_reference.json")

    amp_enabled = bool(device.type == "cuda")
    try:
        use_bf16 = bool(torch.cuda.is_bf16_supported())
    except Exception:
        use_bf16 = False
    ac_dtype = torch.bfloat16 if (amp_enabled and use_bf16) else torch.float16
    use_scaler = bool(amp_enabled and ac_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    ckpt_paths = {
        "best_rmse": run_dir / "best_rmse.pt",
        "best_tail_mae": run_dir / "best_tail_mae.pt",
        "best_composite": run_dir / "best_composite.pt",
        "best_high_recall": run_dir / "best_high_recall.pt",
        "last": run_dir / "last.pt",
    }
    best_rmse = float("inf")
    best_tail = float("inf")
    best_comp = float("inf")
    best_high_tuple = (-1.0, -1e9, -1e9)
    epochs_without_improve = 0
    history_rows = []

    for epoch in range(1, int(args.max_epochs) + 1):
        model.train()
        loss_sum = 0.0; n_loss = 0
        for x, y, y_std, std_mask, y_high20, y_reg, reg_mask, _g, _vid in dl_train:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            y_std = y_std.to(device, non_blocking=True)
            std_mask = std_mask.to(device, non_blocking=True)
            y_high20 = y_high20.to(device, non_blocking=True)
            y_reg = y_reg.to(device, non_blocking=True)
            reg_mask = reg_mask.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=ac_dtype, enabled=(device.type == "cuda" and amp_enabled)):
                pred_reg, pred_total, risk_logit = model(x)
                w = regression_weights(y, y_std, std_mask, reliability_median)
                loss_total = (huber_none(pred_total, y) * w).mean()
                region_element = huber_none(pred_reg, y_reg) * reg_mask
                denom = reg_mask.sum(dim=1).clamp(min=1.0)
                region_per_sample = region_element.sum(dim=1, keepdim=True) / denom.unsqueeze(1)
                has_region = (reg_mask.sum(dim=1, keepdim=True) > 0).float()
                loss_region = ((region_per_sample * w) * has_region).sum() / has_region.sum().clamp(min=1.0)
                loss_risk = bce(risk_logit, y_high20)
                loss = loss_total + LAMBDA_REGION * loss_region + LAMBDA_RISK * loss_risk
            if not torch.isfinite(loss).all():
                raise RuntimeError(f"Non-finite loss at epoch {epoch}")
            if use_scaler and scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if GRAD_CLIP > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                scaler.step(optimizer); scaler.update()
            else:
                loss.backward()
                if GRAD_CLIP > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()
            loss_sum += float(loss.detach().cpu().item()) * int(y.numel())
            n_loss += int(y.numel())

        train_out = evaluate_model(model, dl_train_eval, device, amp_enabled=amp_enabled, ac_dtype=ac_dtype)
        val_out = evaluate_model(model, dl_val, device, amp_enabled=amp_enabled, ac_dtype=ac_dtype)
        val_thr_info = risk_metrics(val_out["y_true"], val_out["risk_prob"], threshold=None)
        val_thr = float(val_thr_info["risk_threshold"])
        train_summary = summarise_outputs(train_out, risk_threshold=val_thr)
        val_summary = summarise_outputs(val_out, risk_threshold=val_thr)
        sampler_summary = sampler.last_epoch_summary()
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(1, n_loss),
            "train_rmse": train_summary["rmse"],
            "train_mae": train_summary["mae"],
            "train_pred_std": train_summary["pred_std"],
            "train_pred_max": train_summary["pred_max"],
            "val_rmse": val_summary["rmse"],
            "val_mae": val_summary["mae"],
            "val_pearson": val_summary["pearson"],
            "val_tail_mae": val_summary["tail_mae"],
            "val_tail_rmse": val_summary["tail_rmse"],
            "val_tail_n": val_summary["tail_n"],
            "val_pred_std": val_summary["pred_std"],
            "val_pred_min": val_summary["pred_min"],
            "val_pred_max": val_summary["pred_max"],
            "val_reg_gt18_sensitivity_high20": val_summary["reg_gt18_sensitivity_high20"],
            "val_reg_gt18_false_high_count": val_summary["reg_gt18_false_high_count"],
            "val_reg_gt20_sensitivity_high20": val_summary["reg_gt20_sensitivity_high20"],
            "val_reg_gt20_false_high_count": val_summary["reg_gt20_false_high_count"],
            "val_risk_threshold": val_thr,
            "val_risk_sensitivity": val_summary["risk_sensitivity"],
            "val_risk_specificity": val_summary["risk_specificity"],
            "val_risk_ppv": val_summary["risk_ppv"],
            "val_risk_fp": val_summary["risk_fp"],
            "val_risk_fn": val_summary["risk_fn"],
            "val_risk_auroc": val_summary["risk_auroc"],
            "val_risk_auprc": val_summary["risk_auprc"],
            "val_checkpoint_score": val_summary["checkpoint_score_rmse_plus_0p3_tail_mae"],
            "lr_backbone": float(optimizer.param_groups[0]["lr"]),
            "lr_heads": float(optimizer.param_groups[1]["lr"]),
            **sampler_summary,
        }
        history_rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

        ckpt_metrics = {"train": train_summary, "val": val_summary, "row": row}
        if val_summary["rmse"] < best_rmse:
            best_rmse = float(val_summary["rmse"])
            save_checkpoint(ckpt_paths["best_rmse"], model, optimizer, epoch, config, ckpt_metrics, val_thr)
        if val_summary["tail_mae"] < best_tail:
            best_tail = float(val_summary["tail_mae"])
            save_checkpoint(ckpt_paths["best_tail_mae"], model, optimizer, epoch, config, ckpt_metrics, val_thr)
        comp = float(val_summary["checkpoint_score_rmse_plus_0p3_tail_mae"])
        if comp < best_comp - MIN_DELTA_SCORE:
            best_comp = comp
            epochs_without_improve = 0
            save_checkpoint(ckpt_paths["best_composite"], model, optimizer, epoch, config, ckpt_metrics, val_thr)
        else:
            epochs_without_improve += 1
        high_tuple = (float(val_summary["reg_gt18_sensitivity_high20"]), -float(val_summary["reg_gt18_false_high_count"]), -float(val_summary["rmse"]))
        if high_tuple > best_high_tuple:
            best_high_tuple = high_tuple
            save_checkpoint(ckpt_paths["best_high_recall"], model, optimizer, epoch, config, ckpt_metrics, val_thr)
        save_checkpoint(ckpt_paths["last"], model, optimizer, epoch, config, ckpt_metrics, val_thr)

        if epochs_without_improve >= EARLYSTOP_PATIENCE_COMPOSITE:
            print(f"[EARLYSTOP] epoch={epoch} best_composite={best_comp:.6f} patience={EARLYSTOP_PATIENCE_COMPOSITE}", flush=True)
            break

    hist = pd.DataFrame(history_rows)
    hist.to_csv(run_dir / "metrics_history.csv", index=False, encoding="utf-8-sig")
    plot_training_curves(hist, run_dir)

    # Validation checkpoint comparison table.
    comparison_rows = []
    for label, path in ckpt_paths.items():
        if not path.exists():
            continue
        m = load_checkpoint_model(path, device)
        val_out = evaluate_model(m, dl_val, device, amp_enabled=amp_enabled, ac_dtype=ac_dtype)
        thr_info = risk_metrics(val_out["y_true"], val_out["risk_prob"], threshold=None)
        thr = float(thr_info["risk_threshold"])
        summ = summarise_outputs(val_out, risk_threshold=thr)
        ckpt = torch.load(path, map_location="cpu")
        comparison_rows.append({"checkpoint": label, "path": str(path), "epoch": int(ckpt.get("epoch", -1)), **summ})
    pd.DataFrame(comparison_rows).to_csv(run_dir / "checkpoint_selection_table.csv", index=False, encoding="utf-8-sig")

    selected_name = "best_composite"
    selected_path = ckpt_paths[selected_name]
    selected_model = load_checkpoint_model(selected_path, device)
    selected_ckpt = torch.load(selected_path, map_location="cpu")
    selected_thr = float(selected_ckpt.get("risk_threshold", 0.5))

    split_outputs = {
        "train": evaluate_model(selected_model, dl_train_eval, device, amp_enabled=amp_enabled, ac_dtype=ac_dtype),
        "val": evaluate_model(selected_model, dl_val, device, amp_enabled=amp_enabled, ac_dtype=ac_dtype),
        "test": evaluate_model(selected_model, dl_test, device, amp_enabled=amp_enabled, ac_dtype=ac_dtype),
    }
    save_predictions(train, split_outputs["train"], run_dir / "predictions_train.csv", selected_thr)
    save_predictions(val, split_outputs["val"], run_dir / "predictions_val.csv", selected_thr)
    save_predictions(test, split_outputs["test"], run_dir / "predictions_test.csv", selected_thr)
    save_metric_tables(split_outputs, run_dir, selected_thr)
    for split in ["train", "val", "test"]:
        plot_scatter_residual_hist(split_outputs[split]["y_true"], split_outputs[split]["y_pred"], run_dir, split)

    val_summary = summarise_outputs(split_outputs["val"], risk_threshold=selected_thr)
    test_summary = summarise_outputs(split_outputs["test"], risk_threshold=selected_thr)
    ceiling_pass_core = bool(val_summary["pred_max"] > CEILING_PRED_THRESHOLD and val_summary["reg_gt18_sensitivity_high20"] > 0.0)
    risk_fpr = 1.0 - float(val_summary["risk_specificity"])
    risk_functional = bool(val_summary["risk_sensitivity"] > 0.0 and risk_fpr < 0.5)
    summary = {
        "run_tag": RUN_TAG,
        "seed": int(args.seed),
        "selected_checkpoint": selected_name,
        "selected_checkpoint_path": str(selected_path),
        "selected_checkpoint_epoch": int(selected_ckpt.get("epoch", -1)),
        "selected_validation_risk_threshold": selected_thr,
        "selection_rule": "best_composite = lowest validation_RMSE + 0.3 * validation_tail_MAE; test locked holdout",
        "e1_ceiling_pass_core_without_spread_reference": ceiling_pass_core,
        "risk_head_functional_on_validation_rule": risk_functional,
        "validation_metrics_selected": val_summary,
        "test_metrics_selected": test_summary,
        "split_report": split_report,
        "region_target_availability": region_avail,
    }
    write_json(summary, run_dir / "summary.json")
    print("[DONE] E1 run saved to:", run_dir, flush=True)


# =============================================================================
# Main
# =============================================================================
def parse_args():
    ap = argparse.ArgumentParser(description="R203 E1 region-guided tail-aware model for Melasma.")
    ap.add_argument("--mode", choices=["overlays", "train"], default="overlays", help="overlays first; train only after ROI sign-off")
    ap.add_argument("--roi-signoff-confirmed", action="store_true", help="Required for --mode train")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--split-dir", default=SPLIT_DIR)
    ap.add_argument("--image-root", default=IMAGE_ROOT)
    ap.add_argument("--output-root", default=OUTPUT_ROOT)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--n-overlays-per-bin", type=int, default=8)
    return ap.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    run_dir = make_run_dir(args.output_root, RUN_TAG, args.seed, args.mode)

    train, val, test, group_col = load_fixed_splits(args.split_dir, args.image_root, total_col="MASI_total_mean")
    # Standardise group column name for sampler/dataset saving if needed.
    if group_col != "patient_group_id":
        for df in (train, val, test):
            df["patient_group_id"] = df[group_col].astype(str)
        group_col = "patient_group_id"
    split_report = assert_canonical_split(train, val, test, group_col, "MASI_total_mean")
    write_json(split_report, run_dir / "split_report.json")
    copy_split_files(args.split_dir, run_dir)

    # Add regional targets after split is locked.
    train = add_region_target_columns(train)
    val = add_region_target_columns(val)
    test = add_region_target_columns(test)

    if args.mode == "overlays":
        write_json({"mode": "overlays", "note": "ROI panels generated from train+validation only; test not used for ROI decisions."}, run_dir / "run_mode.json")
        make_roi_overlay_panels(train, val, args.image_root, run_dir, n_per_bin=int(args.n_overlays_per_bin))
        print("[STOP] Overlay mode complete. Inspect ROI panels before E1 training.", flush=True)
        return

    if args.mode == "train" and not args.roi_signoff_confirmed:
        raise RuntimeError(
            "E1 training is blocked until ROI overlays are inspected and signed off. "
            "Run overlay mode first, inspect panels, then rerun with --mode train --roi-signoff-confirmed."
        )

    train_e1(args, train, val, test, group_col, split_report, run_dir)


if __name__ == "__main__":
    main()
