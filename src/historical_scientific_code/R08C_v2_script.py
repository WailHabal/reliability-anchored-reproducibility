# Sanitised historical scientific/deposition script.
# Local paths and identifiers were redacted for public deposition.
# Exact numerical reproduction requires the restricted institutional archive.

# Analysis programme: 08 modelling workflow
# 08c mild-to-moderate patient-level repeated CV.
# This file is intentionally based on the validated Run A direct-regression script.
# It combines the clean 361-visit manifest and creates patient-level CV folds.
# Main output: out-of-fold predictions and mild/moderate performance summaries.

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
R110_A_total_only_seed42 — Checkpoint 2 fixed-split objective comparison (seed42)

Purpose:
1) Use the already-created severity-aware fixed split CSVs (no new split generation in this script)
2) Prove checkpoint selection is by validation RMSE
3) Prove early stopping is based on validation RMSE
4) Export the required training-control package:
   - metrics_history.csv
   - curves_rmse.png (chosen checkpoint marked)
   - curves_mae.png
   - best_model.pt
   - selection_rule.txt
   - summary.json
   - test_predictions.csv + scatter/residual plots
   - split_train.csv / split_val.csv / split_test.csv copied into the run folder

This script intentionally does NOT perform severe-strategy comparison or backbone comparison.
It runs a single objective arm on the fixed split for fair A/B/C comparison.
It is a clean Checkpoint 2 objective-ablation run using the total-only objective.

Requires: torch, torchvision, timm, pandas, numpy, matplotlib, pillow
"""

import json, time, math
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from torchvision import transforms

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import timm
    import timm.data
except ModuleNotFoundError as e:
    raise RuntimeError(
        "timm is required. Install once in the SAME module environment used by sbatch:\n"
        "  python3 -m pip install --user -U timm safetensors huggingface_hub\n"
    ) from e

try:
    from sklearn.model_selection import StratifiedGroupKFold
except Exception as e:
    raise RuntimeError(
        "scikit-learn is required for patient-level stratified CV. Install in the sbatch environment:\n"
        "  python3 -m pip install --user -U scikit-learn\n"
    ) from e


# =========================
# USER CONFIG
# =========================
IMAGE_ROOT   = "<REDACTED_LOCAL_IMAGE_PATH>"
OUTPUT_ROOT  = "<REDACTED_HPC_OUTPUT_PATH>"

# Use the fixed severity-aware split created in Checkpoint 1
SPLIT_DIR       = "<REDACTED_HPC_SCRIPT_PATH>"
SPLIT_TRAIN_CSV = f"{SPLIT_DIR}/split_train.csv"
SPLIT_VAL_CSV   = f"{SPLIT_DIR}/split_val.csv"
SPLIT_TEST_CSV  = f"{SPLIT_DIR}/split_test.csv"

RUN_TAG      = "R08C_v2_RunA_fullrange_patient_CV_nested_roles_seed42"
SEED         = 42
ABLATION     = "A_total_only"   # Checkpoint 2 objective arm
SEV_STRATEGY = "none"           # Keep severity strategy fixed to none for clean Checkpoint 2 comparison

GROUP_COL    = "patient_group_id"   # fallback: patient_code/patient_no
TOTAL_COL    = "MASI_total_mean"

# Canonical components and alternative columns
COMP_CANON = ["AF","DF","HF","ARM","DRM","HRM","ALM","DLM","HLM","AC","DC","HC"]
COMP_ALT_RAW = ["A_F","D_F","H_F","A_R","D_R","H_R","A_L","D_L","H_L","A_C","D_C","H_C"]
COMP_ALT_CLIPPED = [f"{c}_clipped" for c in COMP_ALT_RAW]

# Bounds for scaling component predictions (A in [0,6], D/H in [0,4])
COMP_MAX = torch.tensor([6,4,4, 6,4,4, 6,4,4, 6,4,4], dtype=torch.float32)

# Severity bins (fixed across experiments)
SEV_CUT_LOW  = 10.0
SEV_CUT_HIGH = 20.0

# Split sizes kept only for reference; this script reads fixed split files.
TEST_FRAC = 0.15
VAL_FRAC  = 0.15

# Backbone / input / training
BACKBONE     = "convnextv2_base.fcmae"
PRETRAINED   = True
IMAGE_SIZE   = 320
BATCH_SIZE   = 16
MAX_EPOCHS   = 250

# Optimizer
LR_HEAD      = 1e-3
LR_BACKBONE  = 5e-5
WEIGHT_DECAY = 1e-4

# Loss config
HUBER_BETA   = 1.0

# C (multitask) weights
C_DIRECT_TOTAL_W    = 1.0
C_DERIVED_TOTAL_W   = 1.0
C_COMP_SUP_W        = 0.3
C_CONSISTENCY_W     = 0.05

# B (components-only) weights
B_COMP_SUP_W        = 1.0
B_DERIVED_TOTAL_W   = 1.0

# Early stopping / selection (val RMSE)
EARLYSTOP_PATIENCE = 25
MIN_DELTA_RMSE     = 1e-4

# DataLoader
NUM_WORKERS = 4
USE_HFLIP   = False
TTA_N_TEST  = 1

# 08c repeated patient-level CV
CV_N_SPLITS   = 5
CV_N_REPEATS  = 3
CV_BASE_SEED  = 4200
CV_INTERNAL_VAL_FRAC_APPROX = 0.20
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 20260609

# For CV runs, avoid exporting patient-image thumbnail folders for every fold.
# This keeps the 08c output compact and avoids unnecessary image duplication.
SAVE_FOLD_TEST_PLOTS_AND_THUMBS = False

# Robustness
MIN_VIEWS   = 3
GRAD_CLIP   = 1.0

# Plots
DPI = 600

# Kept for compatibility with helper functions; only one strategy is run here.
SEV_STRATEGIES = [SEV_STRATEGY]


# =========================
# Utilities
# =========================
def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def safe_tag(s: str) -> str:
    s = (s or "").strip()
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in s) or "run"

def mae_np(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(y_true - y_pred))) if len(y_true) else float("nan")

def rmse_np(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2))) if len(y_true) else float("nan")

def pearsonr_np(x, y, eps=1e-12) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        return float("nan")
    x = x - x.mean()
    y = y - y.mean()
    denom = float(np.sqrt((x*x).sum()) * np.sqrt((y*y).sum()))
    if denom <= eps:
        return 0.0
    return float((x*y).sum() / denom)

def metrics_np(y_true, y_pred) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return {
        "mae": mae_np(y_true, y_pred),
        "rmse": rmse_np(y_true, y_pred),
        "pearson": pearsonr_np(y_true, y_pred),
        "bias": float(np.mean(y_pred - y_true)) if len(y_true) else float("nan"),
        "pred_std": float(np.std(y_pred)) if len(y_pred) else float("nan"),
        "pred_min": float(np.min(y_pred)) if len(y_pred) else float("nan"),
        "pred_max": float(np.max(y_pred)) if len(y_pred) else float("nan"),
        "true_min": float(np.min(y_true)) if len(y_true) else float("nan"),
        "true_max": float(np.max(y_true)) if len(y_true) else float("nan"),
    }


def severity_bin(v: float) -> str:
    if v <= SEV_CUT_LOW:
        return "low"
    if v <= SEV_CUT_HIGH:
        return "medium"
    return "high"


# =========================
# View coverage helpers
# =========================
def _resolve_path(p: str, image_root: Path):
    p = "" if p is None else str(p).strip()
    if not p:
        return None
    pp = Path(p)
    if pp.is_absolute():
        return pp
    return image_root / pp

def add_view_counts(df: pd.DataFrame, image_root: Path) -> pd.DataFrame:
    df = df.copy()
    cols = [c.strip() for c in df.columns]
    col1 = "img_path_1" if "img_path_1" in cols else ("img_path1" if "img_path1" in cols else None)
    col2 = "img_path_2" if "img_path_2" in cols else ("img_path2" if "img_path2" in cols else None)
    col3 = "img_path_3" if "img_path_3" in cols else ("img_path3" if "img_path3" in cols else None)

    def row_count(r):
        n = 0
        for c in (col1, col2, col3):
            if not c:
                continue
            pth = _resolve_path(r.get(c, ""), image_root)
            if pth is not None and pth.exists():
                n += 1
        return n

    df["n_views_present"] = df.apply(row_count, axis=1).astype(int)
    return df


# =========================
# Robust component label source selection
# =========================
def _series_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")

def _score_source(series: pd.Series, expected_max: float) -> Dict[str, float]:
    x = _series_numeric(series)
    n = int(x.notna().sum())
    if n == 0:
        return {"n": 0, "nuniq": 0, "p0": 1.0, "inrange": 0.0, "max": float("nan"), "min": float("nan")}
    nuniq = int(x.dropna().nunique())
    p0 = float((x.fillna(0) == 0).sum() / len(x))
    xmax = float(np.nanmax(x.to_numpy()))
    xmin = float(np.nanmin(x.to_numpy()))
    eps = 1e-6
    inrange = float(((x >= -eps) & (x <= expected_max + eps)).sum() / n)
    return {"n": n, "nuniq": nuniq, "p0": p0, "inrange": inrange, "max": xmax, "min": xmin}

def select_component_sources(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str], Dict[str, dict]]:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    colset = set(df.columns)

    mapping: Dict[str, str] = {}
    diag: Dict[str, dict] = {}

    exp_max = COMP_MAX.cpu().numpy().tolist()

    for i, canon in enumerate(COMP_CANON):
        candidates: List[Tuple[str, str]] = []
        if canon in colset:
            candidates.append(("canon", canon))
        altc = COMP_ALT_CLIPPED[i]
        if altc in colset:
            candidates.append(("clipped", altc))
        altr = COMP_ALT_RAW[i]
        if altr in colset:
            candidates.append(("raw", altr))

        scores = []
        for kind, col in candidates:
            sc = _score_source(df[col], expected_max=float(exp_max[i]))
            sc["kind"] = kind
            sc["col"] = col
            scores.append(sc)

        def key(sc):
            return (sc["n"], sc["nuniq"], sc["inrange"], -sc["p0"])

        best = None
        if scores:
            best = sorted(scores, key=key, reverse=True)[0]

        if best is None or best["n"] == 0:
            df[canon] = np.nan
            mapping[canon] = ""
            diag[canon] = {"chosen": "", "candidates": scores}
        else:
            src = best["col"]
            df[canon] = df[src]
            mapping[canon] = src
            diag[canon] = {"chosen": src, "chosen_kind": best["kind"], "chosen_stats": best, "candidates": scores}

    for c in COMP_CANON:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df, mapping, diag


def compute_reconstructed_total(df: pd.DataFrame) -> pd.Series:
    AF, DF, HF, ARM, DRM, HRM, ALM, DLM, HLM, AC, DC, HC = [df[c] for c in COMP_CANON]
    F_score  = 0.3 * AF  * (DF  + HF)
    RM_score = 0.3 * ARM * (DRM + HRM)
    LM_score = 0.3 * ALM * (DLM + HLM)
    C_score  = 0.1 * AC  * (DC  + HC)
    return F_score + RM_score + LM_score + C_score


def quantify_target_inconsistency(df: pd.DataFrame, out_dir: Path):
    recon = compute_reconstructed_total(df)
    rec = df[TOTAL_COL]
    diff = recon - rec
    m = {
        "n": int(diff.notna().sum()),
        "mae": float(np.nanmean(np.abs(diff))),
        "rmse": float(np.sqrt(np.nanmean(diff**2))),
        "pearson": pearsonr_np(rec.to_numpy(), recon.to_numpy()),
        "diff_mean": float(np.nanmean(diff)),
        "diff_std": float(np.nanstd(diff)),
    }
    (out_dir / "target_inconsistency.json").write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")

    plt.figure(figsize=(10, 5), facecolor="white")
    dd = diff.dropna().to_numpy()
    if len(dd):
        plt.hist(dd, bins=30)
    plt.xlabel("Reconstructed_total - Recorded_total")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_dir / "target_inconsistency_hist.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()


# =========================
# Severity-aware patient-wise split
# =========================
def make_severity_stratified_split(df: pd.DataFrame, seed: int):
    pt = df.groupby(GROUP_COL)[TOTAL_COL].agg(["max", "median", "mean", "count"]).reset_index()
    pt.rename(columns={"max":"patient_max","median":"patient_median","mean":"patient_mean","count":"n_visits"}, inplace=True)
    pt["sev_bin"] = pt["patient_max"].apply(severity_bin)

    rng = np.random.RandomState(seed)
    pt = pt.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    test_groups = set()
    val_groups = set()

    for b in ["low", "medium", "high"]:
        sub = pt[pt["sev_bin"] == b]
        g = sub[GROUP_COL].astype(str).tolist()
        rng.shuffle(g)
        n = len(g)
        n_test = max(1, int(round(n * TEST_FRAC))) if n > 0 else 0
        test_groups |= set(g[:n_test])

    remaining = pt[~pt[GROUP_COL].astype(str).isin(test_groups)].copy()

    for b in ["low", "medium", "high"]:
        sub = remaining[remaining["sev_bin"] == b]
        g = sub[GROUP_COL].astype(str).tolist()
        rng.shuffle(g)
        n = len(g)
        n_val = max(1, int(round(n * VAL_FRAC / max(1e-9, (1 - TEST_FRAC))))) if n > 0 else 0
        val_groups |= set(g[:n_val])

    train_groups = set(remaining[GROUP_COL].astype(str).tolist()) - val_groups

    df_train = df[df[GROUP_COL].astype(str).isin(train_groups)].copy()
    df_val   = df[df[GROUP_COL].astype(str).isin(val_groups)].copy()
    df_test  = df[df[GROUP_COL].astype(str).isin(test_groups)].copy()

    return df_train, df_val, df_test, pt


def export_split_report(df_train, df_val, df_test, pt: pd.DataFrame, out_dir: Path):
    def split_stats(df_split: pd.DataFrame) -> Dict[str, float]:
        patients = int(df_split[GROUP_COL].nunique())
        visits = int(len(df_split))
        severe = int((df_split[TOTAL_COL] > SEV_CUT_HIGH).sum())
        return {
            "patients": patients,
            "visits": visits,
            "severe_visits": severe,
            "masi_min": float(df_split[TOTAL_COL].min()) if visits else float("nan"),
            "masi_max": float(df_split[TOTAL_COL].max()) if visits else float("nan"),
            "masi_mean": float(df_split[TOTAL_COL].mean()) if visits else float("nan"),
        }

    report = {
        "train": split_stats(df_train),
        "val": split_stats(df_val),
        "test": split_stats(df_test),
        "severity_bins_patients": pt["sev_bin"].value_counts().to_dict(),
        "cutoffs": {"low": SEV_CUT_LOW, "high": SEV_CUT_HIGH},
        "seed": SEED,
    }
    (out_dir / "split_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    plt.figure(figsize=(12, 6), facecolor="white")
    lo = float(min(df_train[TOTAL_COL].min(), df_val[TOTAL_COL].min(), df_test[TOTAL_COL].min()))
    hi = float(max(df_train[TOTAL_COL].max(), df_val[TOTAL_COL].max(), df_test[TOTAL_COL].max()))
    bins = np.linspace(lo, hi, 16)
    plt.hist(df_train[TOTAL_COL].values, bins=bins, alpha=0.6, label="Train")
    plt.hist(df_val[TOTAL_COL].values, bins=bins, alpha=0.6, label="Val")
    plt.hist(df_test[TOTAL_COL].values, bins=bins, alpha=0.6, label="Test")
    plt.xlabel("MASI_total_mean"); plt.ylabel("Count"); plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "masi_distribution_splits.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()

    plt.figure(figsize=(8, 5), facecolor="white")
    labels = ["train", "val", "test"]
    counts = [
        int((df_train[TOTAL_COL] > SEV_CUT_HIGH).sum()),
        int((df_val[TOTAL_COL] > SEV_CUT_HIGH).sum()),
        int((df_test[TOTAL_COL] > SEV_CUT_HIGH).sum()),
    ]
    plt.bar(labels, counts)
    plt.ylabel(f"# severe visits (MASI > {SEV_CUT_HIGH})")
    plt.tight_layout()
    plt.savefig(out_dir / "severe_counts_splits.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()


# =========================
# Transforms
# =========================
def build_transforms_for_backbone(backbone: str, image_size: int, use_hflip: bool):
    tmp = timm.create_model(backbone, pretrained=PRETRAINED, num_classes=0)
    cfg = timm.data.resolve_model_data_config(tmp)
    mean = cfg.get("mean", (0.485, 0.456, 0.406))
    std  = cfg.get("std",  (0.229, 0.224, 0.225))
    del tmp
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.9, 1.0), ratio=(0.95, 1.05)),
        transforms.RandomApply([transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.05, hue=0.01)], p=0.5),
        transforms.RandomApply([transforms.RandomAffine(degrees=0, translate=(0.01, 0.01), scale=(0.99, 1.01))], p=0.4),
        transforms.RandomHorizontalFlip(p=0.5) if use_hflip else transforms.Lambda(lambda x: x),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(int(image_size * 1.1)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    tta_tf = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.9, 1.0), ratio=(0.95, 1.05)),
        transforms.RandomHorizontalFlip(p=0.5) if use_hflip else transforms.Lambda(lambda x: x),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return train_tf, val_tf, tta_tf, mean, std


# =========================
# Dataset (3 views)
# =========================
class Melasma3ViewDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_root: str, image_size: int,
                 tf, tta_tf=None, tta_n=1,
                 total_col: str = TOTAL_COL,
                 comp_cols: Optional[List[str]] = None):
        from PIL import Image
        self.Image = Image
        self.df = df.reset_index(drop=True)
        self.image_root = Path(image_root)
        self.image_size = int(image_size)
        self.tf = tf
        self.tta_tf = tta_tf
        self.tta_n = int(tta_n)
        self.total_col = total_col
        self.comp_cols = comp_cols or []

        cols = [c.strip() for c in self.df.columns]
        self.col1 = "img_path_1" if "img_path_1" in cols else ("img_path1" if "img_path1" in cols else None)
        self.col2 = "img_path_2" if "img_path_2" in cols else ("img_path2" if "img_path2" in cols else None)
        self.col3 = "img_path_3" if "img_path_3" in cols else ("img_path3" if "img_path3" in cols else None)

    def _resolve(self, p: str):
        p = "" if p is None else str(p).strip()
        if not p:
            return None
        pp = Path(p)
        if pp.is_absolute():
            return pp
        return self.image_root / pp

    def _blank_pil(self):
        arr = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        return self.Image.fromarray(arr)

    def _load_pil_or_blank(self, path):
        # Strict mode for the clean 3-view canonical split.
        # The previous script silently replaced missing views with black images,
        # which can hide path problems and distort training/testing.
        if path is None or (not Path(path).exists()):
            raise FileNotFoundError(f"Image path not found: {path}")
        img = self.Image.open(path).convert("RGB")
        return img, 1.0

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        p1 = self._resolve(r.get(self.col1, "") if self.col1 else "")
        p2 = self._resolve(r.get(self.col2, "") if self.col2 else "")
        p3 = self._resolve(r.get(self.col3, "") if self.col3 else "")

        im1, m1 = self._load_pil_or_blank(p1)
        im2, m2 = self._load_pil_or_blank(p2)
        im3, m3 = self._load_pil_or_blank(p3)

        y_total = torch.tensor([float(r[self.total_col])], dtype=torch.float32)

        y_comp = []
        m_comp = []
        for c in self.comp_cols:
            v = r.get(c, np.nan)
            try:
                fv = float(v)
                if np.isfinite(fv):
                    y_comp.append(fv); m_comp.append(1.0)
                else:
                    y_comp.append(0.0); m_comp.append(0.0)
            except Exception:
                y_comp.append(0.0); m_comp.append(0.0)

        y_comp = torch.tensor(y_comp, dtype=torch.float32) if self.comp_cols else torch.zeros(12, dtype=torch.float32)
        m_comp = torch.tensor(m_comp, dtype=torch.float32) if self.comp_cols else torch.zeros(12, dtype=torch.float32)

        group = str(r.get(GROUP_COL, ""))
        vid = str(r.get("visit_id", r.get("visit_yyyymmdd", "")))

        if self.tta_n <= 1 or self.tta_tf is None:
            x = torch.stack([self.tf(im1), self.tf(im2), self.tf(im3)], dim=0)
            vm = torch.tensor([m1, m2, m3], dtype=torch.float32)
            return x, vm, y_total, y_comp, m_comp, group, vid

        xs, ms = [], []
        for _ in range(self.tta_n):
            xs.append(torch.stack([self.tta_tf(im1), self.tta_tf(im2), self.tta_tf(im3)], dim=0))
            ms.append(torch.tensor([m1, m2, m3], dtype=torch.float32))
        x = torch.stack(xs, dim=0)
        vm = torch.stack(ms, dim=0)
        return x, vm, y_total, y_comp, m_comp, group, vid


# =========================
# Models
# =========================
class ConvNeXtV2Feature(nn.Module):
    def __init__(self, name: str, pretrained: bool = True):
        super().__init__()
        self.model = timm.create_model(str(name), pretrained=bool(pretrained), num_classes=0, global_pool="avg")
        self.feat_dim = getattr(self.model, "num_features", None)
        if self.feat_dim is None:
            with torch.no_grad():
                out = self.model(torch.zeros(1, 3, 224, 224))
                self.feat_dim = int(out.shape[-1])
    def forward(self, x):
        return self.model(x)

class TotalOnlyModel(nn.Module):
    def __init__(self, backbone: str, pretrained: bool = True):
        super().__init__()
        self.backbone = ConvNeXtV2Feature(backbone, pretrained=pretrained)
        F = self.backbone.feat_dim
        self.head_total = nn.Sequential(
            nn.Linear(F, 512), nn.ReLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(512, 1)
        )
    def forward(self, x, vm):
        B, V, C, H, W = x.shape
        f = self.backbone(x.view(B*V, C, H, W)).view(B, V, -1)
        m = vm.unsqueeze(-1)
        fused = (f * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        total = torch.nn.functional.softplus(self.head_total(fused))
        return total

class ComponentsOnlyModel(nn.Module):
    def __init__(self, backbone: str, pretrained: bool = True):
        super().__init__()
        self.backbone = ConvNeXtV2Feature(backbone, pretrained=pretrained)
        F = self.backbone.feat_dim
        self.head_comp = nn.Sequential(
            nn.Linear(F, 512), nn.ReLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(512, 12)
        )
    def forward(self, x, vm):
        B, V, C, H, W = x.shape
        f = self.backbone(x.view(B*V, C, H, W)).view(B, V, -1)
        m = vm.unsqueeze(-1)
        fused = (f * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        raw_comp = self.head_comp(fused)
        comp = torch.sigmoid(raw_comp) * COMP_MAX.to(raw_comp.device).unsqueeze(0)
        return comp

class MultiTaskModel(nn.Module):
    def __init__(self, backbone: str, pretrained: bool = True):
        super().__init__()
        self.backbone = ConvNeXtV2Feature(backbone, pretrained=pretrained)
        F = self.backbone.feat_dim
        self.head_comp = nn.Sequential(
            nn.Linear(F, 512), nn.ReLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(512, 12)
        )
        self.head_total = nn.Sequential(
            nn.Linear(F, 512), nn.ReLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(512, 1)
        )
    def forward(self, x, vm):
        B, V, C, H, W = x.shape
        f = self.backbone(x.view(B*V, C, H, W)).view(B, V, -1)
        m = vm.unsqueeze(-1)
        fused = (f * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)

        raw_comp = self.head_comp(fused)
        comp = torch.sigmoid(raw_comp) * COMP_MAX.to(raw_comp.device).unsqueeze(0)

        total = torch.nn.functional.softplus(self.head_total(fused))
        return comp, total

def derived_total_from_comp(comp: torch.Tensor) -> torch.Tensor:
    AF, DF, HF, ARM, DRM, HRM, ALM, DLM, HLM, AC, DC, HC = [comp[:, i] for i in range(12)]
    F_score  = 0.3 * AF  * (DF  + HF)
    RM_score = 0.3 * ARM * (DRM + HRM)
    LM_score = 0.3 * ALM * (DLM + HLM)
    C_score  = 0.1 * AC  * (DC  + HC)
    return (F_score + RM_score + LM_score + C_score).unsqueeze(1)


# =========================
# Severe emphasis strategies
# =========================
def sample_weight_from_y(y: torch.Tensor) -> torch.Tensor:
    w = torch.ones_like(y)
    w = torch.where(y > SEV_CUT_LOW, torch.full_like(w, 2.0), w)
    w = torch.where(y > SEV_CUT_HIGH, torch.full_like(w, 6.0), w)
    return w

def make_patient_sampler(df_train: pd.DataFrame):
    pt = df_train.groupby(GROUP_COL)[TOTAL_COL].max().reset_index().rename(columns={TOTAL_COL:"patient_max"})
    def pw(v):
        if v > SEV_CUT_HIGH:
            return 6.0
        if v > SEV_CUT_LOW:
            return 2.0
        return 1.0
    pt["w"] = pt["patient_max"].astype(float).apply(pw)
    w_map = dict(zip(pt[GROUP_COL].astype(str), pt["w"].astype(float)))
    weights = df_train[GROUP_COL].astype(str).map(lambda g: w_map.get(g, 1.0)).astype(float).to_numpy()
    weights = torch.tensor(weights, dtype=torch.double)
    return torch.utils.data.WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

def log1p_loss(pred: torch.Tensor, true: torch.Tensor, base_loss_none: nn.SmoothL1Loss) -> torch.Tensor:
    p = torch.log1p(torch.clamp(pred, min=0.0))
    t = torch.log1p(torch.clamp(true, min=0.0))
    return base_loss_none(p, t)


# =========================
# Early stopping
# =========================
@dataclass
class EarlyStopper:
    patience: int
    min_delta: float
    best: float = float("inf")
    best_epoch: int = -1
    counter: int = 0

    def step(self, value: float, epoch: int) -> bool:
        if value < self.best - self.min_delta:
            self.best = value
            self.best_epoch = epoch
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


# =========================
# Evaluation helpers
# =========================
@torch.no_grad()
def eval_outputs(model, loader, device, amp_enabled=True, ac_dtype=torch.float16, ablation="C_multitask_revised"):
    model.eval()
    y_true = []
    pred_direct = []
    pred_derived = []
    groups = []
    vids = []
    views_present = []

    for x, vm, yt, yc, cm, g, vid in loader:
        yt = yt.to(device, non_blocking=True)
        x = x.to(device, non_blocking=True)
        vm = vm.to(device, non_blocking=True)

        with torch.autocast(device_type="cuda", dtype=ac_dtype, enabled=(device.type=="cuda" and amp_enabled)):
            if ablation == "A_total_only":
                pt = model(x, vm)
                dt = None
            elif ablation == "B_components_only":
                pc = model(x, vm)
                pt = None
                dt = derived_total_from_comp(pc)
            else:
                pc, pt = model(x, vm)
                dt = derived_total_from_comp(pc)

        y_true.extend(yt.squeeze(1).detach().cpu().numpy().astype(np.float64).tolist())
        if pt is not None:
            pred_direct.extend(pt.squeeze(1).detach().cpu().numpy().astype(np.float64).tolist())
        if dt is not None:
            pred_derived.extend(dt.squeeze(1).detach().cpu().numpy().astype(np.float64).tolist())
        groups.extend(g)
        vids.extend(vid)
        views_present.extend(vm.detach().cpu().sum(dim=1).numpy().tolist())

    y_true = np.array(y_true, dtype=np.float64)
    out = {
        "y_true": y_true,
        "pred_direct": np.array(pred_direct, dtype=np.float64) if len(pred_direct) else None,
        "pred_derived": np.array(pred_derived, dtype=np.float64) if len(pred_derived) else None,
        "group": np.array(groups, dtype=object),
        "visit_id": np.array(vids, dtype=object),
        "views_present": np.array(views_present, dtype=np.float64),
    }

    def met(p):
        return {
            "mae": mae_np(y_true, p),
            "rmse": rmse_np(y_true, p),
            "pearson": pearsonr_np(y_true, p),
            "pred_std": float(np.std(p)) if len(p) else float("nan"),
            "pred_min": float(np.min(p)) if len(p) else float("nan"),
            "pred_max": float(np.max(p)) if len(p) else float("nan"),
        }

    md = met(out["pred_direct"]) if out["pred_direct"] is not None else None
    mr = met(out["pred_derived"]) if out["pred_derived"] is not None else None
    return md, mr, out


def severity_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    bins = [severity_bin(float(v)) for v in y_true]
    df = pd.DataFrame({"sev": bins, "y_true": y_true, "y_pred": y_pred})
    rows = []
    for sev in ["low", "medium", "high"]:
        sub = df[df["sev"] == sev]
        if len(sub) == 0:
            rows.append({"sev": sev, "n": 0, "mae": np.nan, "rmse": np.nan, "mean_true": np.nan, "mean_pred": np.nan})
        else:
            rows.append({
                "sev": sev,
                "n": int(len(sub)),
                "mae": float(np.mean(np.abs(sub["y_true"] - sub["y_pred"]))),
                "rmse": float(np.sqrt(np.mean((sub["y_true"] - sub["y_pred"])**2))),
                "mean_true": float(sub["y_true"].mean()),
                "mean_pred": float(sub["y_pred"].mean()),
            })
    return pd.DataFrame(rows)


# =========================
# Plots / failure analysis
# =========================
def plot_curves(history: pd.DataFrame, out_dir: Path, best_epoch: int):
    plt.figure(figsize=(14, 7), facecolor="white")
    plt.plot(history["epoch"], history["train_rmse"], label="Train RMSE")
    plt.plot(history["epoch"], history["val_rmse"], label="Val RMSE")
    if best_epoch is not None and best_epoch > 0:
        be = history[history["epoch"] == best_epoch]
        if len(be) == 1:
            plt.scatter([best_epoch], [float(be["val_rmse"].iloc[0])], s=80, marker="x", label=f"Best (epoch {best_epoch})")
            plt.axvline(best_epoch, linestyle="--", linewidth=1)
    plt.xlabel("Epoch"); plt.ylabel("RMSE"); plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(out_dir / "curves_rmse.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()

    plt.figure(figsize=(14, 7), facecolor="white")
    plt.plot(history["epoch"], history["train_mae"], label="Train MAE")
    plt.plot(history["epoch"], history["val_mae"], label="Val MAE")
    if best_epoch is not None and best_epoch > 0:
        plt.axvline(best_epoch, linestyle="--", linewidth=1)
    plt.xlabel("Epoch"); plt.ylabel("MAE"); plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(out_dir / "curves_mae.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()


def plot_scatter_and_resid(y_true, y_pred, out_dir: Path, prefix: str):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    resid = y_pred - y_true

    plt.figure(figsize=(8, 8), facecolor="white")
    plt.scatter(y_true, y_pred, s=10, alpha=0.6)
    mn = float(min(y_true.min(), y_pred.min()))
    mx = float(max(y_true.max(), y_pred.max()))
    plt.plot([mn, mx], [mn, mx], linestyle="--")
    plt.xlabel("True MASI_total"); plt.ylabel("Predicted MASI_total")
    plt.tight_layout()
    plt.savefig(out_dir / f"{prefix}_scatter.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()

    plt.figure(figsize=(10, 6), facecolor="white")
    plt.scatter(y_true, resid, s=10, alpha=0.6)
    plt.axhline(0.0, linestyle="--")
    plt.xlabel("True MASI_total"); plt.ylabel("Residual (Pred - True)")
    plt.tight_layout()
    plt.savefig(out_dir / f"{prefix}_residuals.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()


def save_top_failures(df_test: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray, out_dir: Path, prefix: str):
    from PIL import Image

    abs_err = np.abs(y_pred - y_true)
    idx = np.argsort(-abs_err)[:20]

    std_col = "MASI_total_std" if "MASI_total_std" in df_test.columns else None

    thumb_dir = out_dir / f"{prefix}_top20_thumbs"
    thumb_dir.mkdir(parents=True, exist_ok=True)

    cols = [c.strip() for c in df_test.columns]
    col1 = "img_path_1" if "img_path_1" in cols else ("img_path1" if "img_path1" in cols else None)
    col2 = "img_path_2" if "img_path_2" in cols else ("img_path2" if "img_path2" in cols else None)
    col3 = "img_path_3" if "img_path_3" in cols else ("img_path3" if "img_path3" in cols else None)

    def resolve(p):
        p = "" if p is None else str(p).strip()
        if not p:
            return None
        pp = Path(p)
        if pp.is_absolute():
            return pp
        return Path(IMAGE_ROOT) / pp

    def load_or_blank(path):
        if path is None or (not Path(path).exists()):
            return Image.new("RGB", (256, 256), (0, 0, 0))
        try:
            return Image.open(path).convert("RGB")
        except Exception:
            return Image.new("RGB", (256, 256), (0, 0, 0))

    rows = []
    for rank, j in enumerate(idx, start=1):
        r = df_test.iloc[int(j)]
        yt = float(y_true[j])
        yp = float(y_pred[j])
        ae = float(abs_err[j])
        stdv = float(r.get(std_col)) if std_col else float("nan")
        vid = str(r.get("visit_id", r.get("visit_yyyymmdd", "")))
        g = str(r.get(GROUP_COL, ""))

        if np.isfinite(stdv) and stdv >= 2.0:
            cause = "label_noise"
        elif yt > SEV_CUT_HIGH:
            cause = "severe_edge_case"
        else:
            cause = "needs_review"

        p1 = resolve(r.get(col1, "") if col1 else "")
        p2 = resolve(r.get(col2, "") if col2 else "")
        p3 = resolve(r.get(col3, "") if col3 else "")

        im1 = load_or_blank(p1).resize((256, 256))
        im2 = load_or_blank(p2).resize((256, 256))
        im3 = load_or_blank(p3).resize((256, 256))
        canvas = Image.new("RGB", (256*3, 256))
        canvas.paste(im1, (0, 0)); canvas.paste(im2, (256, 0)); canvas.paste(im3, (512, 0))
        fname = f"{rank:02d}_{vid}.png".replace("/", "_")
        canvas.save(thumb_dir / fname)

        rows.append({
            "rank": rank,
            "visit_id": vid,
            "patient_group_id": g,
            "y_true": yt,
            "y_pred": yp,
            "abs_error": ae,
            "MASI_total_std": stdv,
            "cause_tag": cause,
            "thumb_file": fname,
        })

    pd.DataFrame(rows).to_csv(out_dir / f"{prefix}_top20_failures.csv", index=False, encoding="utf-8-sig")


# =========================
# Training loop (one strategy)
# =========================
def train_one_strategy(ablation: str, sev_strategy: str, df_train, df_val, df_test, pt, out_root: Path):
    run_name = f"{safe_tag(RUN_TAG)}_{ablation}_{sev_strategy}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = out_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save split artifacts
    df_train.to_csv(run_dir / "split_train.csv", index=False, encoding="utf-8-sig")
    df_val.to_csv(run_dir / "split_val.csv", index=False, encoding="utf-8-sig")
    df_test.to_csv(run_dir / "split_test.csv", index=False, encoding="utf-8-sig")
    pt.to_csv(run_dir / "patient_table.csv", index=False, encoding="utf-8-sig")

    export_split_report(df_train, df_val, df_test, pt, run_dir)
    quantify_target_inconsistency(pd.concat([df_train, df_val, df_test], axis=0, ignore_index=True), run_dir)

    (run_dir / "selection_rule.txt").write_text("Checkpoint selection: MIN validation RMSE (early stop on val RMSE)\n", encoding="utf-8")
    (run_dir / "rerun_command.txt").write_text(f"python3 {Path(__file__).name}\n", encoding="utf-8")

    config = {
        "run_tag": RUN_TAG,
        "seed": SEED,
        "ablation": ablation,
        "severity_strategy": sev_strategy,
        "split_dir": SPLIT_DIR,
        "min_views": MIN_VIEWS,
        "backbone": BACKBONE,
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "lr_head": LR_HEAD,
        "lr_backbone": LR_BACKBONE,
        "weight_decay": WEIGHT_DECAY,
        "huber_beta": HUBER_BETA,
        "earlystop_patience": EARLYSTOP_PATIENCE,
        "min_delta_rmse": MIN_DELTA_RMSE,
        "save_fold_test_plots_and_thumbs": SAVE_FOLD_TEST_PLOTS_AND_THUMBS,
        "sev_cut_low": SEV_CUT_LOW,
        "sev_cut_high": SEV_CUT_HIGH,
        "loss_weights": {
            "B_comp_sup_w": B_COMP_SUP_W,
            "B_derived_total_w": B_DERIVED_TOTAL_W,
            "C_direct_total_w": C_DIRECT_TOTAL_W,
            "C_derived_total_w": C_DERIVED_TOTAL_W,
            "C_comp_sup_w": C_COMP_SUP_W,
            "C_consistency_w": C_CONSISTENCY_W,
        }
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    # Transforms
    train_tf, val_tf, tta_tf, mean, std = build_transforms_for_backbone(BACKBONE, IMAGE_SIZE, USE_HFLIP)
    (run_dir / "data_config.json").write_text(json.dumps({"mean": list(mean), "std": list(std)}, indent=2, ensure_ascii=False), encoding="utf-8")

    # Datasets / loaders
    ds_tr = Melasma3ViewDataset(df_train, IMAGE_ROOT, IMAGE_SIZE, tf=train_tf, tta_tf=None, tta_n=1, total_col=TOTAL_COL, comp_cols=COMP_CANON)
    ds_va = Melasma3ViewDataset(df_val,   IMAGE_ROOT, IMAGE_SIZE, tf=val_tf,   tta_tf=None, tta_n=1, total_col=TOTAL_COL, comp_cols=COMP_CANON)
    ds_te = Melasma3ViewDataset(df_test,  IMAGE_ROOT, IMAGE_SIZE, tf=val_tf,   tta_tf=tta_tf, tta_n=max(1, int(TTA_N_TEST)), total_col=TOTAL_COL, comp_cols=COMP_CANON)

    sampler = None
    if sev_strategy == "oversample":
        sampler = make_patient_sampler(df_train)

    dl_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=(sampler is None), sampler=sampler, num_workers=NUM_WORKERS, pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    dl_te = DataLoader(ds_te, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[RUN]", run_name, "Device:", device, flush=True)

    amp_enabled = (device.type == "cuda")
    try:
        use_bf16 = bool(torch.cuda.is_bf16_supported())
    except Exception:
        use_bf16 = False
    ac_dtype = torch.bfloat16 if (amp_enabled and use_bf16) else torch.float16
    use_scaler = bool(amp_enabled and ac_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    # Model
    if ablation == "A_total_only":
        model = TotalOnlyModel(BACKBONE, pretrained=PRETRAINED).to(device)
        head_params = list(model.head_total.parameters())
        backbone_params = list(model.backbone.parameters())
    elif ablation == "B_components_only":
        model = ComponentsOnlyModel(BACKBONE, pretrained=PRETRAINED).to(device)
        head_params = list(model.head_comp.parameters())
        backbone_params = list(model.backbone.parameters())
    else:
        model = MultiTaskModel(BACKBONE, pretrained=PRETRAINED).to(device)
        head_params = list(model.head_comp.parameters()) + list(model.head_total.parameters())
        backbone_params = list(model.backbone.parameters())

    optim = torch.optim.AdamW(
        [{"params": backbone_params, "lr": float(LR_BACKBONE)},
         {"params": head_params, "lr": float(LR_HEAD)}],
        weight_decay=float(WEIGHT_DECAY),
    )

    huber_none = nn.SmoothL1Loss(beta=float(HUBER_BETA), reduction="none")
    huber_mean = nn.SmoothL1Loss(beta=float(HUBER_BETA), reduction="mean")

    def masked_comp_loss(pred_c, true_c, mask_c):
        l = huber_none(pred_c, true_c) * mask_c
        denom = mask_c.sum().clamp(min=1.0)
        return l.sum() / denom

    def loss_total(pred, true):
        if sev_strategy == "strong_weight":
            w = sample_weight_from_y(true)
            return (huber_none(pred, true) * w).mean()
        if sev_strategy == "log_target":
            return log1p_loss(pred, true, huber_none).mean()
        return huber_mean(pred, true)

    early = EarlyStopper(patience=int(EARLYSTOP_PATIENCE), min_delta=float(MIN_DELTA_RMSE))
    best_path = run_dir / "best_model.pt"
    history_rows = []

    for epoch in range(1, int(MAX_EPOCHS) + 1):
        model.train()
        tr_abs = 0.0
        tr_sq = 0.0
        tr_n = 0

        for x, vm, yt, yc, cm, _, _ in dl_tr:
            x = x.to(device, non_blocking=True)
            vm = vm.to(device, non_blocking=True)
            yt = yt.to(device, non_blocking=True)
            yc = yc.to(device, non_blocking=True)
            cm = cm.to(device, non_blocking=True)

            optim.zero_grad(set_to_none=True)

            with torch.autocast(device_type="cuda", dtype=ac_dtype, enabled=(device.type=="cuda" and amp_enabled)):
                if ablation == "A_total_only":
                    pt = model(x, vm)
                    loss = loss_total(pt, yt)
                    pred_primary = pt
                elif ablation == "B_components_only":
                    pc = model(x, vm)
                    dt = derived_total_from_comp(pc)
                    loss_dt = loss_total(dt, yt)
                    loss_c  = masked_comp_loss(pc, yc, cm) if float(B_COMP_SUP_W) > 0 else 0.0
                    loss = float(B_DERIVED_TOTAL_W) * loss_dt + float(B_COMP_SUP_W) * loss_c
                    pred_primary = dt
                else:
                    pc, pt = model(x, vm)
                    dt = derived_total_from_comp(pc)
                    loss_pt = loss_total(pt, yt)
                    loss_dt = loss_total(dt, yt)
                    loss_c  = masked_comp_loss(pc, yc, cm) if float(C_COMP_SUP_W) > 0 else 0.0
                    loss_cons = huber_mean(dt, pt.detach()) if float(C_CONSISTENCY_W) > 0 else 0.0
                    loss = (float(C_DIRECT_TOTAL_W) * loss_pt +
                            float(C_DERIVED_TOTAL_W) * loss_dt +
                            float(C_COMP_SUP_W) * loss_c +
                            float(C_CONSISTENCY_W) * loss_cons)
                    pred_primary = dt  # select by derived in C

            if not torch.isfinite(loss).all():
                print(f"[ABORT] Non-finite loss at epoch {epoch}", flush=True)
                break

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                if float(GRAD_CLIP) > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(GRAD_CLIP))
                scaler.step(optim)
                scaler.update()
            else:
                loss.backward()
                if float(GRAD_CLIP) > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(GRAD_CLIP))
                optim.step()

            with torch.no_grad():
                err = pred_primary.detach().float() - yt.detach().float()
                tr_abs += err.abs().sum().item()
                tr_sq += (err * err).sum().item()
                tr_n += yt.numel()

        train_mae = tr_abs / max(1, tr_n)
        train_rmse = math.sqrt(tr_sq / max(1, tr_n))

        md, mr, _ = eval_outputs(model, dl_va, device, amp_enabled=amp_enabled, ac_dtype=ac_dtype, ablation=ablation)
        if ablation == "A_total_only":
            val_rmse = float(md["rmse"]); val_mae = float(md["mae"])
        elif ablation == "B_components_only":
            val_rmse = float(mr["rmse"]); val_mae = float(mr["mae"])
        else:
            val_rmse = float(mr["rmse"]); val_mae = float(mr["mae"])

        row = {"epoch": epoch, "train_rmse": train_rmse, "val_rmse": val_rmse, "train_mae": train_mae, "val_mae": val_mae,
               "lr_backbone": float(optim.param_groups[0]["lr"]), "lr_head": float(optim.param_groups[1]["lr"])}
        history_rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

        if val_rmse < early.best - early.min_delta:
            torch.save({"model": model.state_dict(), "epoch": epoch, "ablation": ablation, "seed": SEED, "sev_strategy": sev_strategy}, best_path)

        if early.step(val_rmse, epoch):
            print(f"[EARLYSTOP] epoch={epoch} best_epoch={early.best_epoch} best_val_rmse={early.best}", flush=True)
            break

    hist = pd.DataFrame(history_rows)
    hist.to_csv(run_dir / "metrics_history.csv", index=False, encoding="utf-8-sig")

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    best_epoch = int(ckpt.get("epoch", early.best_epoch if early.best_epoch > 0 else -1))

    # 08 addendum export: explicit checkpoint-selection table.
    checkpoint_table = hist.copy()
    checkpoint_table["selected_checkpoint"] = checkpoint_table["epoch"].astype(int).eq(int(best_epoch))
    checkpoint_table["checkpoint_path"] = ""
    checkpoint_table.loc[checkpoint_table["selected_checkpoint"], "checkpoint_path"] = str(best_path)
    checkpoint_table.to_csv(run_dir / "checkpoint_selection_table.csv", index=False, encoding="utf-8-sig")

    plot_curves(hist, run_dir, best_epoch=best_epoch)

    def _export_predictions(split_name, df_split, dl_split, plot_prefix=None):
        md_s, mr_s, out_s = eval_outputs(model, dl_split, device, amp_enabled=amp_enabled, ac_dtype=ac_dtype, ablation=ablation)
        pred_df = df_split.copy().reset_index(drop=True)
        pred_df["y_true_total"] = out_s["y_true"]
        if out_s["pred_direct"] is not None:
            pred_df["y_pred_total_direct"] = out_s["pred_direct"]
            pred_df["residual_direct"] = pred_df["y_pred_total_direct"] - pred_df["y_true_total"]
            severity_metrics(out_s["y_true"], out_s["pred_direct"]).to_csv(run_dir / f"severity_metrics_{split_name}_direct.csv", index=False, encoding="utf-8-sig")
            if plot_prefix is not None:
                plot_scatter_and_resid(out_s["y_true"], out_s["pred_direct"], run_dir, prefix=plot_prefix)
                save_top_failures(df_split.reset_index(drop=True), out_s["y_true"], out_s["pred_direct"], run_dir, prefix=plot_prefix)
        if out_s["pred_derived"] is not None:
            pred_df["y_pred_total_derived"] = out_s["pred_derived"]
            pred_df["residual_derived"] = pred_df["y_pred_total_derived"] - pred_df["y_true_total"]
            severity_metrics(out_s["y_true"], out_s["pred_derived"]).to_csv(run_dir / f"severity_metrics_{split_name}_derived.csv", index=False, encoding="utf-8-sig")
            if plot_prefix is not None:
                plot_scatter_and_resid(out_s["y_true"], out_s["pred_derived"], run_dir, prefix=plot_prefix.replace("direct", "derived"))
                save_top_failures(df_split.reset_index(drop=True), out_s["y_true"], out_s["pred_derived"], run_dir, prefix=plot_prefix.replace("direct", "derived"))
        pred_df.to_csv(run_dir / f"predictions_{split_name}.csv", index=False, encoding="utf-8-sig")
        return md_s, mr_s, out_s

    md_val, mr_val, out_val = _export_predictions("val", df_val, dl_va, plot_prefix=None)
    md, mr, out = _export_predictions("test", df_test, dl_te, plot_prefix=("direct_total" if SAVE_FOLD_TEST_PLOTS_AND_THUMBS else None))

    # Backward-compatible filename used by older runs.
    (run_dir / "predictions_test.csv").replace(run_dir / "test_predictions.csv")
    pd.read_csv(run_dir / "test_predictions.csv", encoding="utf-8-sig").to_csv(run_dir / "predictions_test.csv", index=False, encoding="utf-8-sig")

    # 08 addendum export: compact overall metrics table for validation and test.
    overall_rows = []
    if md_val is not None:
        overall_rows.append({"split": "val", "output": "direct", **md_val})
    if mr_val is not None:
        overall_rows.append({"split": "val", "output": "derived", **mr_val})
    if md is not None:
        overall_rows.append({"split": "test", "output": "direct", **md})
    if mr is not None:
        overall_rows.append({"split": "test", "output": "derived", **mr})
    pd.DataFrame(overall_rows).to_csv(run_dir / "prediction_metrics_overall.csv", index=False, encoding="utf-8-sig")

    summary = {
        "ablation": ablation,
        "seed": SEED,
        "severity_strategy": sev_strategy,
        "best_checkpoint_path": str(best_path),
        "best_epoch": best_epoch,
        "selection_rule": "min validation RMSE (A: direct total). Early stop on val RMSE. Clean 361 split, strict 3 views.",
        "val_best_rmse": float(early.best),
        "val_metrics_direct": md_val,
        "val_metrics_derived": mr_val,
        "test_metrics_direct": md,
        "test_metrics_derived": mr,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[DONE]", run_name, "best_epoch=", best_epoch, "best_val_rmse=", early.best, flush=True)
    return run_dir






# =========================
# 08c v2 corrected repeated patient-level CV loader / validator
# =========================
def _read_split_csv(path_str: str) -> pd.DataFrame:
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"Split file not found: {p}")
    df = pd.read_csv(p, dtype=str, encoding="utf-8-sig").fillna("")
    df.columns = [c.strip() for c in df.columns]
    return df


def _ensure_numeric_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if TOTAL_COL not in df.columns:
        raise ValueError(f"Missing target column {TOTAL_COL} in split file.")
    df[TOTAL_COL] = pd.to_numeric(df[TOTAL_COL], errors="coerce")
    df = df.dropna(subset=[TOTAL_COL]).copy()
    for c in ["MASI_total_std"] + COMP_ALT_RAW + COMP_ALT_CLIPPED + COMP_CANON:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _role_dirs(root: Path) -> Dict[str, Path]:
    dirs = {
        "root": root,
        "fold_splits": root / "fold_splits",
        "generated_scripts": root / "generated_scripts",
        "collected": root / "collected",
        "bootstrap": root / "bootstrap",
        "runs": root / "runs",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def load_all_clean361_for_cv(image_root: Path):
    """Load the three canonical split CSVs, combine them, and use them as the 08c CV source dataset.

    The fixed train/val/test split is NOT used for model selection in 08c. It is used only as the
    clean 361-visit manifest source. A new repeated patient-level CV is created below.
    """
    df_train = _ensure_numeric_targets(_read_split_csv(SPLIT_TRAIN_CSV)).assign(source_fixed_split="train")
    df_val   = _ensure_numeric_targets(_read_split_csv(SPLIT_VAL_CSV)).assign(source_fixed_split="val")
    df_test  = _ensure_numeric_targets(_read_split_csv(SPLIT_TEST_CSV)).assign(source_fixed_split="test")
    df_all = pd.concat([df_train, df_val, df_test], axis=0, ignore_index=True)

    global GROUP_COL
    if GROUP_COL not in df_all.columns:
        for alt in ["patient_group_id", "patient_code", "patient_no"]:
            if alt in df_all.columns:
                GROUP_COL = alt
                break
    if GROUP_COL not in df_all.columns:
        raise ValueError("No valid patient/group column found in split files.")

    df_all = df_all.reset_index(drop=True)
    df_all[GROUP_COL] = df_all[GROUP_COL].astype(str)
    df_all["cv_row_id"] = np.arange(len(df_all), dtype=int)

    df_all = add_view_counts(df_all, image_root)
    vc = df_all["n_views_present"].value_counts().sort_index().to_dict()
    print(f"[08c v2 VIEW AUDIT] all clean361 rows: {vc}", flush=True)
    bad = df_all[df_all["n_views_present"] != 3].copy()
    if len(bad) > 0:
        audit_dir = Path(OUTPUT_ROOT) / "view_audit_failed"
        audit_dir.mkdir(parents=True, exist_ok=True)
        bad.to_csv(audit_dir / "cv_rows_not_3_views.csv", index=False, encoding="utf-8-sig")
        raise RuntimeError(f"CV source contains {len(bad)} rows with n_views_present != 3. Audit saved to {audit_dir}")

    df_all, comp_map, _ = select_component_sources(df_all)
    patient_table = (df_all.groupby(GROUP_COL, dropna=False)[TOTAL_COL]
                     .agg(patient_max="max", patient_median="median", n_visits="size")
                     .reset_index())
    patient_table["severity_bin"] = patient_table["patient_max"].astype(float).apply(severity_bin)
    patient_table["sev_bin"] = patient_table["severity_bin"]
    return df_all, patient_table


def _assign_outer_and_internal_roles(df_all: pd.DataFrame, patient_table: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Create corrected 08c v2 assignments with train / internal validation / held-out test roles.

    For each repeat/fold:
      - outer held-out test patients are produced by StratifiedGroupKFold.
      - internal validation patients are selected only from outer-training patients.
      - remaining outer-training patients are used for fitting.
    The held-out test role is never used for checkpoint selection.
    """
    df_all = df_all.copy().reset_index(drop=True)
    patient_to_bin = dict(zip(patient_table[GROUP_COL].astype(str), patient_table["severity_bin"].astype(str)))
    df_all["patient_cv_bin"] = df_all[GROUP_COL].astype(str).map(patient_to_bin).fillna("unknown")

    role_rows = []
    patient_role_rows = []
    summary = {
        "cv_n_splits": int(CV_N_SPLITS),
        "cv_n_repeats": int(CV_N_REPEATS),
        "outer_splitter": "StratifiedGroupKFold on patient-level max MASI bin",
        "internal_validation": "patient-level split from the outer-training patients only",
        "roles": ["train", "val", "test"],
        "test_role_use": "OOF prediction only; not used for checkpoint selection, stopping, threshold selection, or model decision",
        "source_dataset_visits": int(len(df_all)),
        "source_dataset_patients": int(df_all[GROUP_COL].nunique()),
    }

    for rep in range(1, int(CV_N_REPEATS) + 1):
        outer = StratifiedGroupKFold(n_splits=int(CV_N_SPLITS), shuffle=True, random_state=int(CV_BASE_SEED + rep - 1))
        y = df_all["patient_cv_bin"].astype(str).values
        groups = df_all[GROUP_COL].astype(str).values
        for fold, (outer_trainval_idx, outer_test_idx) in enumerate(outer.split(df_all, y, groups=groups), start=1):
            df_outer_trainval = df_all.iloc[outer_trainval_idx].copy()
            df_outer_test = df_all.iloc[outer_test_idx].copy()

            # Internal validation from the outer-training pool only.
            # Use 5 internal splits where possible (~20% val). Fallback handles rare edge cases.
            trainval_patients = df_outer_trainval[[GROUP_COL, "patient_cv_bin"]].drop_duplicates().reset_index(drop=True)
            n_pat = int(len(trainval_patients))
            n_internal_splits = min(5, max(2, n_pat))
            try:
                inner = StratifiedGroupKFold(n_splits=n_internal_splits, shuffle=True,
                                             random_state=int(CV_BASE_SEED + 1000 * rep + fold))
                inner_y = df_outer_trainval["patient_cv_bin"].astype(str).values
                inner_groups = df_outer_trainval[GROUP_COL].astype(str).values
                inner_splits = list(inner.split(df_outer_trainval, inner_y, groups=inner_groups))
                chosen = (fold + rep - 2) % len(inner_splits)
                fit_idx_rel, val_idx_rel = inner_splits[chosen]
                val_patients = set(df_outer_trainval.iloc[val_idx_rel][GROUP_COL].astype(str))
            except Exception:
                rng = np.random.default_rng(int(CV_BASE_SEED + 1000 * rep + fold))
                val_patients = set()
                for _, g in trainval_patients.groupby("patient_cv_bin"):
                    pats = list(g[GROUP_COL].astype(str))
                    rng.shuffle(pats)
                    k = max(1, int(round(len(pats) * float(CV_INTERNAL_VAL_FRAC_APPROX))))
                    val_patients.update(pats[:k])
                # keep at least one fit patient
                if len(val_patients) >= n_pat:
                    val_patients = set(list(val_patients)[:-1])

            test_patients = set(df_outer_test[GROUP_COL].astype(str))
            trainval_pat_set = set(df_outer_trainval[GROUP_COL].astype(str))
            val_patients = set([p for p in val_patients if p in trainval_pat_set])
            train_patients = trainval_pat_set - val_patients

            if train_patients & val_patients or train_patients & test_patients or val_patients & test_patients:
                raise RuntimeError(f"Patient role leakage in repeat={rep}, fold={fold}")
            if len(train_patients) == 0 or len(val_patients) == 0 or len(test_patients) == 0:
                raise RuntimeError(f"Empty CV role in repeat={rep}, fold={fold}: train={len(train_patients)}, val={len(val_patients)}, test={len(test_patients)}")

            role_map = {}
            for p in train_patients:
                role_map[p] = "train"
            for p in val_patients:
                role_map[p] = "val"
            for p in test_patients:
                role_map[p] = "test"

            for _, r in df_all.iterrows():
                p = str(r[GROUP_COL])
                role = role_map.get(p, None)
                if role is None:
                    continue
                role_rows.append({
                    "repeat": int(rep),
                    "fold": int(fold),
                    "cv_role": role,
                    "cv_row_id": int(r["cv_row_id"]),
                    "visit_id": str(r.get("visit_id", "")),
                    GROUP_COL: p,
                    TOTAL_COL: float(r[TOTAL_COL]),
                    "severity_bin_visit": severity_bin(float(r[TOTAL_COL])),
                    "patient_cv_bin": str(r.get("patient_cv_bin", "")),
                    "source_fixed_split": str(r.get("source_fixed_split", "")),
                })

            for p, role in role_map.items():
                ptab = patient_table[patient_table[GROUP_COL].astype(str) == p].iloc[0]
                patient_role_rows.append({
                    "repeat": int(rep),
                    "fold": int(fold),
                    "cv_role": role,
                    GROUP_COL: p,
                    "patient_max": float(ptab["patient_max"]),
                    "patient_median": float(ptab["patient_median"]),
                    "n_visits": int(ptab["n_visits"]),
                    "patient_severity_bin": str(ptab["severity_bin"]),
                })

    assign_df = pd.DataFrame(role_rows)
    patient_roles = pd.DataFrame(patient_role_rows)
    return assign_df, patient_roles, summary


def _validate_cv_assignments(assign_df: pd.DataFrame, patient_roles: pd.DataFrame, df_all: pd.DataFrame) -> pd.DataFrame:
    rows = []
    expected_rows_per_rep_fold = len(df_all)
    for (rep, fold), g in assign_df.groupby(["repeat", "fold"]):
        role_counts_visits = g["cv_role"].value_counts().to_dict()
        role_counts_patients = g.groupby("cv_role")[GROUP_COL].nunique().to_dict()
        leakage_pairs = []
        pats_by_role = {role: set(x[GROUP_COL].astype(str)) for role, x in g.groupby("cv_role")}
        for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
            overlap = pats_by_role.get(a, set()) & pats_by_role.get(b, set())
            if overlap:
                leakage_pairs.append(f"{a}-{b}:{len(overlap)}")
        test_rows = g[g["cv_role"] == "test"]
        rows.append({
            "repeat": int(rep),
            "fold": int(fold),
            "total_assignment_rows": int(len(g)),
            "expected_rows": int(expected_rows_per_rep_fold),
            "complete_all_source_rows_once": bool(len(g) == expected_rows_per_rep_fold),
            "train_visits": int(role_counts_visits.get("train", 0)),
            "val_visits": int(role_counts_visits.get("val", 0)),
            "test_visits": int(role_counts_visits.get("test", 0)),
            "train_patients": int(role_counts_patients.get("train", 0)),
            "val_patients": int(role_counts_patients.get("val", 0)),
            "test_patients": int(role_counts_patients.get("test", 0)),
            "test_low_visits": int((test_rows[TOTAL_COL].astype(float) <= SEV_CUT_LOW).sum()),
            "test_medium_visits": int(((test_rows[TOTAL_COL].astype(float) > SEV_CUT_LOW) & (test_rows[TOTAL_COL].astype(float) <= SEV_CUT_HIGH)).sum()),
            "test_high_visits": int((test_rows[TOTAL_COL].astype(float) > SEV_CUT_HIGH).sum()),
            "patient_leakage_zero": bool(len(leakage_pairs) == 0),
            "leakage_pairs": ";".join(leakage_pairs),
        })
    return pd.DataFrame(rows)


def _metric_row(df: pd.DataFrame, pred_col: str, group_name: str, method: str, repeat=None, fold=None) -> Dict:
    y = df["y_true_total"].astype(float).values
    p = df[pred_col].astype(float).values
    out = {"method": method, "group": group_name, "n_visits": int(len(df)), "n_patients": int(df[GROUP_COL].nunique())}
    if repeat is not None: out["repeat"] = int(repeat)
    if fold is not None: out["fold"] = int(fold)
    out.update(metrics_np(y, p))
    return out


def _group_masks(df: pd.DataFrame) -> List[Tuple[str, np.ndarray]]:
    y = df["y_true_total"].astype(float).values
    return [
        ("all", np.ones(len(df), dtype=bool)),
        ("MASI_le20_primary_positive_use", y <= SEV_CUT_HIGH),
        ("low_MASI_le10", y <= SEV_CUT_LOW),
        ("medium_MASI_gt10_le20", (y > SEV_CUT_LOW) & (y <= SEV_CUT_HIGH)),
        ("high_MASI_gt20_safety_review", y > SEV_CUT_HIGH),
    ]


def _summarize_collected(oof: pd.DataFrame, collected_dir: Path, bootstrap_dir: Path):
    pred_col = "y_pred_total_direct" if "y_pred_total_direct" in oof.columns else "y_pred_total"
    oof = oof.copy()
    oof["model_pred"] = oof[pred_col].astype(float)
    oof["severity_bin"] = [severity_bin(v) for v in oof["y_true_total"].astype(float).values]

    # Baseline predictions file: one row per OOF prediction with fold-wise mean/median from that fold's training patients.
    baseline_cols = [
        "repeat", "fold", "cv_row_id", "visit_id", GROUP_COL, "y_true_total",
        "model_pred", "baseline_train_mean_pred", "baseline_train_median_pred",
        "train_mean_masi", "train_median_masi", "severity_bin"
    ]
    oof[[c for c in baseline_cols if c in oof.columns]].to_csv(collected_dir / "cv_baseline_predictions.csv", index=False, encoding="utf-8-sig")

    # Full OOF metrics and MASI<=20 primary metric set.
    overall_rows = []
    for group_name, mask in _group_masks(oof):
        sub = oof.loc[mask].copy()
        if len(sub) == 0: continue
        overall_rows.append(_metric_row(sub, "model_pred", group_name, "model"))
    pd.DataFrame(overall_rows).to_csv(collected_dir / "cv_metrics_overall_and_masi_le20.csv", index=False, encoding="utf-8-sig")

    # By severity bin, model only.
    sev_rows = []
    for sev, sub in oof.groupby("severity_bin"):
        sev_rows.append(_metric_row(sub, "model_pred", str(sev), "model"))
    pd.DataFrame(sev_rows).to_csv(collected_dir / "cv_metrics_by_severity_bin.csv", index=False, encoding="utf-8-sig")

    # Fold metrics for model + baselines.
    fold_rows = []
    for (rep, fold), g in oof.groupby(["repeat", "fold"]):
        for group_name, mask in _group_masks(g):
            sub = g.loc[mask].copy()
            if len(sub) == 0: continue
            for method, col in [
                ("model", "model_pred"),
                ("fold_train_mean_baseline", "baseline_train_mean_pred"),
                ("fold_train_median_baseline", "baseline_train_median_pred"),
            ]:
                fold_rows.append(_metric_row(sub, col, group_name, method, repeat=rep, fold=fold))
    pd.DataFrame(fold_rows).to_csv(collected_dir / "cv_fold_metrics.csv", index=False, encoding="utf-8-sig")

    # Model versus baseline summary.
    mvb_rows = []
    for group_name, mask in _group_masks(oof):
        sub = oof.loc[mask].copy()
        if len(sub) == 0: continue
        base = {"group": group_name, "n_visits": int(len(sub)), "n_patients": int(sub[GROUP_COL].nunique())}
        m_model = metrics_np(sub["y_true_total"], sub["model_pred"])
        m_mean = metrics_np(sub["y_true_total"], sub["baseline_train_mean_pred"])
        m_median = metrics_np(sub["y_true_total"], sub["baseline_train_median_pred"])
        mvb_rows.append({
            **base,
            "model_mae": m_model["mae"], "mean_baseline_mae": m_mean["mae"], "median_baseline_mae": m_median["mae"],
            "model_rmse": m_model["rmse"], "mean_baseline_rmse": m_mean["rmse"], "median_baseline_rmse": m_median["rmse"],
            "model_pearson": m_model["pearson"], "mean_baseline_pearson": m_mean["pearson"], "median_baseline_pearson": m_median["pearson"],
            "delta_mae_model_minus_mean": m_model["mae"] - m_mean["mae"],
            "delta_mae_model_minus_median": m_model["mae"] - m_median["mae"],
            "delta_rmse_model_minus_mean": m_model["rmse"] - m_mean["rmse"],
            "delta_rmse_model_minus_median": m_model["rmse"] - m_median["rmse"],
        })
    pd.DataFrame(mvb_rows).to_csv(collected_dir / "cv_model_vs_baseline_metrics.csv", index=False, encoding="utf-8-sig")

    # Visit-averaged predictions across repeats.
    id_cols = [c for c in ["cv_row_id", "visit_id", GROUP_COL, "source_fixed_split"] if c in oof.columns]
    agg = (oof.groupby(id_cols, dropna=False)
           .agg(y_true_total=("y_true_total", "first"),
                n_repeats=("repeat", "nunique"),
                model_pred=("model_pred", "mean"),
                baseline_train_mean_pred=("baseline_train_mean_pred", "mean"),
                baseline_train_median_pred=("baseline_train_median_pred", "mean"))
           .reset_index())
    agg["severity_bin"] = [severity_bin(v) for v in agg["y_true_total"].astype(float).values]
    agg.to_csv(collected_dir / "cv_out_of_fold_predictions_visit_averaged.csv", index=False, encoding="utf-8-sig")

    # Bootstrap CIs using visit-averaged rows and patient-level clusters.
    _bootstrap_ci_outputs(agg, bootstrap_dir)


def _bootstrap_metrics_for_group(df: pd.DataFrame, group_name: str, rng: np.random.Generator, n_boot: int = 2000) -> List[Dict]:
    if len(df) == 0:
        return []
    patients = np.array(sorted(df[GROUP_COL].astype(str).unique()))
    records = []
    pred_methods = [
        ("model", "model_pred"),
        ("fold_train_mean_baseline", "baseline_train_mean_pred"),
        ("fold_train_median_baseline", "baseline_train_median_pred"),
    ]
    for b in range(int(n_boot)):
        sampled = rng.choice(patients, size=len(patients), replace=True)
        parts = []
        for j, pid in enumerate(sampled):
            part = df[df[GROUP_COL].astype(str) == str(pid)].copy()
            # duplicate patient rows if sampled more than once
            part["_bootstrap_draw"] = j
            parts.append(part)
        boot = pd.concat(parts, axis=0, ignore_index=True)
        for method, col in pred_methods:
            m = metrics_np(boot["y_true_total"], boot[col])
            records.append({"bootstrap_iter": b, "group": group_name, "method": method, "mae": m["mae"], "rmse": m["rmse"], "pearson": m["pearson"], "bias": m["bias"]})
    return records


def _ci_from_boot(df_boot: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = ["mae", "rmse", "pearson", "bias"]
    for (group, method), g in df_boot.groupby(["group", "method"]):
        row = {"group": group, "method": method, "n_bootstrap": int(g["bootstrap_iter"].nunique())}
        for m in metrics:
            vals = pd.to_numeric(g[m], errors="coerce").dropna().values
            if len(vals) == 0:
                row[f"{m}_ci_low"] = np.nan
                row[f"{m}_ci_high"] = np.nan
                row[f"{m}_bootstrap_mean"] = np.nan
            else:
                row[f"{m}_ci_low"] = float(np.percentile(vals, 2.5))
                row[f"{m}_ci_high"] = float(np.percentile(vals, 97.5))
                row[f"{m}_bootstrap_mean"] = float(np.mean(vals))
        rows.append(row)
    return pd.DataFrame(rows)


def _bootstrap_ci_outputs(visit_avg: pd.DataFrame, bootstrap_dir: Path):
    rng = np.random.default_rng(int(BOOTSTRAP_SEED))
    boot_records = []
    for group_name, mask in _group_masks(visit_avg):
        sub = visit_avg.loc[mask].copy()
        if len(sub) == 0: continue
        boot_records.extend(_bootstrap_metrics_for_group(sub, group_name, rng, n_boot=int(BOOTSTRAP_N)))
    boot = pd.DataFrame(boot_records)
    # Do not save every bootstrap replicate by default to keep package compact.
    ci = _ci_from_boot(boot)
    ci.to_csv(bootstrap_dir / "bootstrap_ci_summary.csv", index=False, encoding="utf-8-sig")

    # Bootstrap CI for model-vs-baseline deltas.
    delta_rows = []
    if len(boot) > 0:
        pivot = boot.pivot_table(index=["bootstrap_iter", "group"], columns="method", values=["mae", "rmse"], aggfunc="first")
        pivot.columns = [f"{a}_{b}" for a, b in pivot.columns]
        pivot = pivot.reset_index()
        for group, g in pivot.groupby("group"):
            row = {"group": group, "n_bootstrap": int(g["bootstrap_iter"].nunique())}
            for metric in ["mae", "rmse"]:
                for base in ["fold_train_mean_baseline", "fold_train_median_baseline"]:
                    col_model = f"{metric}_model"
                    col_base = f"{metric}_{base}"
                    if col_model in g.columns and col_base in g.columns:
                        vals = (g[col_model] - g[col_base]).dropna().values
                        row[f"delta_{metric}_model_minus_{base}_ci_low"] = float(np.percentile(vals, 2.5)) if len(vals) else np.nan
                        row[f"delta_{metric}_model_minus_{base}_ci_high"] = float(np.percentile(vals, 97.5)) if len(vals) else np.nan
                        row[f"delta_{metric}_model_minus_{base}_bootstrap_mean"] = float(np.mean(vals)) if len(vals) else np.nan
            delta_rows.append(row)
    pd.DataFrame(delta_rows).to_csv(bootstrap_dir / "bootstrap_model_vs_baseline_ci.csv", index=False, encoding="utf-8-sig")


def _write_generated_scripts(generated_dir: Path):
    # Registry rows are filled incrementally in main; this writes command/template helpers.
    (generated_dir / "cv_run_commands.txt").write_text(
        f"python3 {Path(__file__).name}\n\n"
        "This corrected script runs all 5 folds x 3 repeats sequentially.\n"
        "Each repeat/fold has three patient-level roles: train, internal validation and held-out test.\n"
        "The held-out test role is used only for OOF prediction after checkpoint selection.\n",
        encoding="utf-8"
    )
    (generated_dir / "slurm_array_template.sh").write_text(
        "#!/bin/bash\n"
        "#SBATCH --job-name=R08C_v2\n"
        "#SBATCH --partition=k2-gpu-h1\n"
        "#SBATCH --gres=gpu:1\n"
        "#SBATCH --cpus-per-task=16\n"
        "#SBATCH --mem=64G\n"
        "#SBATCH --time=72:00:00\n\n"
        "module purge\n"
        "# load your usual Python/CUDA modules here\n"
        f"python3 {Path(__file__).name}\n",
        encoding="utf-8"
    )


def main():
    set_seed(SEED)
    img_root = Path(IMAGE_ROOT)
    out_root = Path(OUTPUT_ROOT)
    dirs = _role_dirs(out_root)
    if not img_root.exists():
        raise FileNotFoundError(f"Image root not found: {img_root}")

    _write_generated_scripts(dirs["generated_scripts"])

    (out_root / "README_08c_CV_corrected.txt").write_text(
        "08c corrected v2 patient-level repeated CV.\n\n"
        "This run follows the updated v2 instruction: it is NOT a severe-excluded model and NOT a model-search step.\n"
        "The Run A-style direct total-MASI regressor is trained on the full available training range within each CV fold, including MASI >20 cases.\n"
        "Each repeat/fold has three separate patient-level roles: train, internal validation and held-out test.\n"
        "The internal validation role is used for checkpoint selection and early stopping only.\n"
        "The held-out test role is used only for out-of-fold prediction after checkpoint selection.\n"
        "The primary positive-use metric set is restricted to OOF visits with MASI <=20; severe OOF visits remain in the full export for safety/out-of-range review.\n",
        encoding="utf-8"
    )
    (out_root / "selection_rule.txt").write_text(
        "08c corrected v2: checkpoint selection uses only the internal validation patients within each repeat/fold. "
        "Held-out test patients are used only for OOF prediction after checkpoint selection.\n",
        encoding="utf-8"
    )
    (out_root / "rerun_command.txt").write_text(f"python3 {Path(__file__).name}\n", encoding="utf-8")
    (out_root / "config_08c_corrected.json").write_text(json.dumps({
        "run_tag": RUN_TAG,
        "image_root": IMAGE_ROOT,
        "split_dir_source_manifest": SPLIT_DIR,
        "output_root": OUTPUT_ROOT,
        "cv_n_splits": int(CV_N_SPLITS),
        "cv_n_repeats": int(CV_N_REPEATS),
        "cv_base_seed": int(CV_BASE_SEED),
        "internal_validation_approx_frac": float(CV_INTERNAL_VAL_FRAC_APPROX),
        "group_col": GROUP_COL,
        "target_col": TOTAL_COL,
        "primary_positive_use_group": "MASI <= 20",
        "low_group": "MASI <= 10",
        "medium_group": "MASI > 10 and <= 20",
        "severe_cases": "included in training and full OOF export; excluded from primary MASI<=20 metric set",
        "architecture": "Run A direct total-MASI regressor only",
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "earlystop_patience": EARLYSTOP_PATIENCE,
        "max_epochs": MAX_EPOCHS,
        "bootstrap_n": int(BOOTSTRAP_N),
        "bootstrap_seed": int(BOOTSTRAP_SEED),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    df_all, patient_table = load_all_clean361_for_cv(img_root)
    print("[08c v2 SOURCE] visits/patients =", len(df_all), df_all[GROUP_COL].nunique(), flush=True)
    patient_table.to_csv(dirs["fold_splits"] / "cv_patient_table.csv", index=False, encoding="utf-8-sig")

    assign_df, patient_roles, fold_summary_json = _assign_outer_and_internal_roles(df_all, patient_table)
    assign_df.to_csv(dirs["fold_splits"] / "cv_fold_assignments.csv", index=False, encoding="utf-8-sig")
    patient_roles.to_csv(dirs["fold_splits"] / "cv_patient_table_roles.csv", index=False, encoding="utf-8-sig")
    (dirs["fold_splits"] / "cv_fold_summary.json").write_text(json.dumps(fold_summary_json, indent=2, ensure_ascii=False), encoding="utf-8")

    validation_report = _validate_cv_assignments(assign_df, patient_roles, df_all)
    validation_report.to_csv(out_root / "cv_validation_report.csv", index=False, encoding="utf-8-sig")
    if not bool(validation_report["patient_leakage_zero"].all()):
        raise RuntimeError("CV validation report detected patient leakage between roles.")
    if not bool(validation_report["complete_all_source_rows_once"].all()):
        raise RuntimeError("CV validation report detected incomplete role assignment.")

    oof_frames = []
    registry_rows = []

    for rep in range(1, int(CV_N_REPEATS) + 1):
        for fold in range(1, int(CV_N_SPLITS) + 1):
            g = assign_df[(assign_df["repeat"] == rep) & (assign_df["fold"] == fold)].copy()
            train_ids = g[g["cv_role"] == "train"]["cv_row_id"].astype(int).tolist()
            val_ids   = g[g["cv_role"] == "val"]["cv_row_id"].astype(int).tolist()
            test_ids  = g[g["cv_role"] == "test"]["cv_row_id"].astype(int).tolist()

            df_train = df_all.iloc[train_ids].copy().reset_index(drop=True)
            df_val   = df_all.iloc[val_ids].copy().reset_index(drop=True)
            df_test  = df_all.iloc[test_ids].copy().reset_index(drop=True)

            train_mean = float(df_train[TOTAL_COL].astype(float).mean())
            train_median = float(df_train[TOTAL_COL].astype(float).median())

            fold_out_root = dirs["runs"] / f"repeat_{rep:02d}" / f"fold_{fold:02d}"
            fold_out_root.mkdir(parents=True, exist_ok=True)
            print(
                f"[08c v2 RUN] repeat={rep}/{CV_N_REPEATS} fold={fold}/{CV_N_SPLITS} "
                f"train={len(df_train)} visits/{df_train[GROUP_COL].nunique()} patients; "
                f"val={len(df_val)} visits/{df_val[GROUP_COL].nunique()} patients; "
                f"test={len(df_test)} visits/{df_test[GROUP_COL].nunique()} patients",
                flush=True
            )

            run_dir = train_one_strategy(
                ablation=ABLATION,
                sev_strategy=SEV_STRATEGY,
                df_train=df_train,
                df_val=df_val,
                df_test=df_test,
                pt=patient_table,
                out_root=fold_out_root,
            )

            pred_path = Path(run_dir) / "predictions_test.csv"
            if not pred_path.exists():
                pred_path = Path(run_dir) / "test_predictions.csv"
            if not pred_path.exists():
                raise FileNotFoundError(f"Missing held-out test predictions for OOF export: {pred_path}")
            pred = pd.read_csv(pred_path, encoding="utf-8-sig")
            pred["repeat"] = int(rep)
            pred["fold"] = int(fold)
            pred["cv_role"] = "test"
            pred["run_dir"] = str(run_dir)
            pred["train_mean_masi"] = train_mean
            pred["train_median_masi"] = train_median
            pred["baseline_train_mean_pred"] = train_mean
            pred["baseline_train_median_pred"] = train_median
            if "cv_row_id" not in pred.columns:
                # preserve row id from df_test order if the original prediction export lacks it.
                pred["cv_row_id"] = df_test["cv_row_id"].values
            oof_frames.append(pred)

            registry_rows.append({
                "repeat": int(rep),
                "fold": int(fold),
                "run_dir": str(run_dir),
                "train_visits": int(len(df_train)),
                "val_visits": int(len(df_val)),
                "test_visits": int(len(df_test)),
                "train_patients": int(df_train[GROUP_COL].nunique()),
                "val_patients": int(df_val[GROUP_COL].nunique()),
                "test_patients": int(df_test[GROUP_COL].nunique()),
                "train_mean_masi": train_mean,
                "train_median_masi": train_median,
                "test_high_visits": int((df_test[TOTAL_COL].astype(float) > SEV_CUT_HIGH).sum()),
                "command": f"python3 {Path(__file__).name}",
            })
            pd.DataFrame(registry_rows).to_csv(dirs["generated_scripts"] / "cv_run_registry.csv", index=False, encoding="utf-8-sig")

            # continuous partial OOF export for safety if a long job stops late
            partial = pd.concat(oof_frames, axis=0, ignore_index=True)
            partial.to_csv(dirs["collected"] / "cv_out_of_fold_predictions_partial.csv", index=False, encoding="utf-8-sig")

    oof = pd.concat(oof_frames, axis=0, ignore_index=True) if oof_frames else pd.DataFrame()
    oof.to_csv(dirs["collected"] / "cv_out_of_fold_predictions.csv", index=False, encoding="utf-8-sig")
    _summarize_collected(oof, dirs["collected"], dirs["bootstrap"])

    # Final compact json summary.
    final_summary = {
        "status": "complete",
        "run_tag": RUN_TAG,
        "cv_n_splits": int(CV_N_SPLITS),
        "cv_n_repeats": int(CV_N_REPEATS),
        "source_visits": int(len(df_all)),
        "source_patients": int(df_all[GROUP_COL].nunique()),
        "oof_rows": int(len(oof)),
        "expected_oof_rows": int(len(df_all) * CV_N_REPEATS),
        "heldout_test_role_use": "OOF prediction only",
        "internal_validation_role_use": "checkpoint selection and early stopping only",
        "primary_positive_use_metrics": "MASI <= 20",
        "severe_cases": "kept in full OOF export for safety/out-of-range review",
    }
    (out_root / "summary_08c_CV_corrected.json").write_text(json.dumps(final_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[08c v2 DONE] Corrected outputs saved to", out_root, flush=True)


if __name__ == "__main__":
    main()
