#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
R113_B_components_only_fixed2_seed42 — Checkpoint 2 fixed-split objective comparison (seed42)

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
It is a clean Checkpoint 2 objective-ablation run using the components-only objective.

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


# =========================
# USER CONFIG
# =========================
IMAGE_ROOT   = "<RESTRICTED_IMAGE_ROOT>"
OUTPUT_ROOT  = "<RESTRICTED_OUTPUT_ROOT>"

# Use the fixed severity-aware split created in Checkpoint 1
SPLIT_DIR       = "<RESTRICTED_HISTORICAL_SPLIT_DIR>"
SPLIT_TRAIN_CSV = f"{SPLIT_DIR}/split_train.csv"
SPLIT_VAL_CSV   = f"{SPLIT_DIR}/split_val.csv"
SPLIT_TEST_CSV  = f"{SPLIT_DIR}/split_test.csv"

RUN_TAG      = "R113_B_components_only_fixed2_seed42"
SEED         = 42
ABLATION     = "B_components_only"   # Checkpoint 2 objective arm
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
EARLYSTOP_PATIENCE = 12
MIN_DELTA_RMSE     = 1e-4

# DataLoader
NUM_WORKERS = 4
USE_HFLIP   = False
TTA_N_TEST  = 1

# Robustness
MIN_VIEWS   = 1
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
        if path is None or (not Path(path).exists()):
            return self._blank_pil(), 0.0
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




def compute_train_target_means(df_train: pd.DataFrame) -> Tuple[np.ndarray, float]:
    comp_means = []
    for c in COMP_CANON:
        vals = pd.to_numeric(df_train[c], errors="coerce")
        v = float(vals.mean()) if vals.notna().any() else 0.0
        comp_means.append(v)
    total_vals = pd.to_numeric(df_train[TOTAL_COL], errors="coerce")
    total_mean = float(total_vals.mean()) if total_vals.notna().any() else 0.0
    return np.asarray(comp_means, dtype=np.float32), float(total_mean)


def _logit_np(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _inv_softplus_scalar(y: float, eps: float = 1e-6) -> float:
    y = max(float(y), eps)
    return float(np.log(np.expm1(y)))


def init_component_head_from_train_mean(model: nn.Module, comp_means: np.ndarray) -> None:
    """
    Initialise only the final component-head bias from the training-set component means.

    Important: we intentionally do NOT zero final.weight. Zeroing the final weights
    makes all images start with identical component predictions and can trap the
    components-only model in a constant-prediction solution.
    """
    comp_max = COMP_MAX.cpu().numpy().astype(np.float32)
    p = comp_means.astype(np.float32) / comp_max
    bias = _logit_np(p)
    final = model.head_comp[-1]
    with torch.no_grad():
        final.bias.copy_(torch.tensor(bias, dtype=final.bias.dtype, device=final.bias.device))


def init_total_head_from_train_mean(model: nn.Module, total_mean: float) -> None:
    final = model.head_total[-1]
    bias = _inv_softplus_scalar(total_mean)
    with torch.no_grad():
        final.weight.zero_()
        final.bias.fill_(float(bias))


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
    pred_comp = []
    true_comp = []
    groups = []
    vids = []
    views_present = []

    for x, vm, yt, yc, cm, g, vid in loader:
        yt = yt.to(device, non_blocking=True)
        x = x.to(device, non_blocking=True)
        vm = vm.to(device, non_blocking=True)
        pc = None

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
        if pc is not None:
            pred_comp.extend(pc.detach().cpu().numpy().astype(np.float64).tolist())
            true_comp.extend(yc.detach().cpu().numpy().astype(np.float64).tolist())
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
        "pred_comp": np.array(pred_comp, dtype=np.float64) if len(pred_comp) else None,
        "true_comp": np.array(true_comp, dtype=np.float64) if len(true_comp) else None,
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


def component_metrics(true_comp: np.ndarray, pred_comp: np.ndarray) -> pd.DataFrame:
    rows = []
    if true_comp is None or pred_comp is None:
        return pd.DataFrame(rows)
    true_comp = np.asarray(true_comp, dtype=np.float64)
    pred_comp = np.asarray(pred_comp, dtype=np.float64)
    for j, c in enumerate(COMP_CANON):
        yt = true_comp[:, j]
        yp = pred_comp[:, j]
        rows.append({
            "component": c,
            "n": int(len(yt)),
            "mae": mae_np(yt, yp),
            "rmse": rmse_np(yt, yp),
            "pearson": pearsonr_np(yt, yp),
            "true_mean": float(np.mean(yt)),
            "pred_mean": float(np.mean(yp)),
            "pred_std": float(np.std(yp)),
            "pred_min": float(np.min(yp)),
            "pred_max": float(np.max(yp)),
        })
    return pd.DataFrame(rows)


def collapse_warning(metrics: Optional[dict], label: str, out_dir: Path, threshold: float = 0.5):
    if metrics is None:
        return None
    pred_std = float(metrics.get("pred_std", float("nan")))
    if np.isfinite(pred_std) and pred_std < float(threshold):
        msg = f"[WARNING] {label} prediction collapse detected: pred_std={pred_std:.6f} < {threshold}"
        print(msg, flush=True)
        with open(out_dir / "collapse_warning.txt", "a", encoding="utf-8") as f:
            f.write(msg + "\n")
        return msg
    return None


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
        "sev_cut_low": SEV_CUT_LOW,
        "sev_cut_high": SEV_CUT_HIGH,
        "head_init": "component bias = train component means; final weights NOT zeroed",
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
    train_comp_means, train_total_mean = compute_train_target_means(df_train)

    if ablation == "A_total_only":
        model = TotalOnlyModel(BACKBONE, pretrained=PRETRAINED).to(device)
        init_total_head_from_train_mean(model, train_total_mean)
        head_params = list(model.head_total.parameters())
        backbone_params = list(model.backbone.parameters())
    elif ablation == "B_components_only":
        model = ComponentsOnlyModel(BACKBONE, pretrained=PRETRAINED).to(device)
        init_component_head_from_train_mean(model, train_comp_means)
        head_params = list(model.head_comp.parameters())
        backbone_params = list(model.backbone.parameters())
    else:
        model = MultiTaskModel(BACKBONE, pretrained=PRETRAINED).to(device)
        init_component_head_from_train_mean(model, train_comp_means)
        init_total_head_from_train_mean(model, train_total_mean)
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

    plot_curves(hist, run_dir, best_epoch=best_epoch)

    md, mr, out = eval_outputs(model, dl_te, device, amp_enabled=amp_enabled, ac_dtype=ac_dtype, ablation=ablation)

    test_df = df_test.copy().reset_index(drop=True)
    test_df["y_true_total"] = out["y_true"]

    if out["pred_direct"] is not None:
        test_df["y_pred_total_direct"] = out["pred_direct"]
        test_df["residual_direct"] = test_df["y_pred_total_direct"] - test_df["y_true_total"]
        plot_scatter_and_resid(out["y_true"], out["pred_direct"], run_dir, prefix="direct_total")
        sev = severity_metrics(out["y_true"], out["pred_direct"])
        sev.to_csv(run_dir / "severity_metrics_direct.csv", index=False, encoding="utf-8-sig")
        save_top_failures(df_test.reset_index(drop=True), out["y_true"], out["pred_direct"], run_dir, prefix="direct_total")

    if out["pred_derived"] is not None:
        test_df["y_pred_total_derived"] = out["pred_derived"]
        test_df["residual_derived"] = test_df["y_pred_total_derived"] - test_df["y_true_total"]
        plot_scatter_and_resid(out["y_true"], out["pred_derived"], run_dir, prefix="derived_total")
        sev = severity_metrics(out["y_true"], out["pred_derived"])
        sev.to_csv(run_dir / "severity_metrics_derived.csv", index=False, encoding="utf-8-sig")
        save_top_failures(df_test.reset_index(drop=True), out["y_true"], out["pred_derived"], run_dir, prefix="derived_total")

    test_df.to_csv(run_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")

    if out.get("pred_comp") is not None:
        pred_comp = np.asarray(out["pred_comp"], dtype=np.float64)
        true_comp = np.asarray(out["true_comp"], dtype=np.float64)
        for j, c in enumerate(COMP_CANON):
            test_df[f"true_{c}"] = true_comp[:, j]
            test_df[f"pred_{c}"] = pred_comp[:, j]
            test_df[f"residual_{c}"] = pred_comp[:, j] - true_comp[:, j]
        component_metrics(true_comp, pred_comp).to_csv(run_dir / "component_metrics_test.csv", index=False, encoding="utf-8-sig")
        test_df.to_csv(run_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")

    collapse_warning(md, "direct_total", run_dir)
    collapse_warning(mr, "derived_total", run_dir)

    summary = {
        "ablation": ablation,
        "seed": SEED,
        "severity_strategy": sev_strategy,
        "best_checkpoint_path": str(best_path),
        "best_epoch": best_epoch,
        "selection_rule": "min validation RMSE (A: direct total, B: derived total, C: derived total). Early stop on val RMSE.",
        "val_best_rmse": float(early.best),
        "test_metrics_direct": md,
        "test_metrics_derived": mr,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[DONE]", run_name, "best_epoch=", best_epoch, "best_val_rmse=", early.best, flush=True)




# =========================
# Fixed split loader / validator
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

def load_fixed_splits(image_root: Path):
    df_train = _ensure_numeric_targets(_read_split_csv(SPLIT_TRAIN_CSV))
    df_val   = _ensure_numeric_targets(_read_split_csv(SPLIT_VAL_CSV))
    df_test  = _ensure_numeric_targets(_read_split_csv(SPLIT_TEST_CSV))

    global GROUP_COL
    if GROUP_COL not in df_train.columns:
        for alt in ["patient_group_id", "patient_code", "patient_no"]:
            if alt in df_train.columns:
                GROUP_COL = alt
                break
    if GROUP_COL not in df_train.columns:
        raise ValueError("No valid group column found in fixed split files.")

    for name, df in [("train", df_train), ("val", df_val), ("test", df_test)]:
        if TOTAL_COL not in df.columns:
            raise ValueError(f"{name} split missing {TOTAL_COL}")

    # Verify patient disjointness across splits
    tr_g = set(df_train[GROUP_COL].astype(str))
    va_g = set(df_val[GROUP_COL].astype(str))
    te_g = set(df_test[GROUP_COL].astype(str))
    overlap = {
        "train_val": sorted(tr_g & va_g),
        "train_test": sorted(tr_g & te_g),
        "val_test": sorted(va_g & te_g),
    }
    if any(len(v) for v in overlap.values()):
        raise ValueError(f"Fixed split files are not patient-disjoint: { {k: len(v) for k,v in overlap.items()} }")

    # Add view counts and optionally filter by minimum views
    df_train = add_view_counts(df_train, image_root)
    df_val   = add_view_counts(df_val, image_root)
    df_test  = add_view_counts(df_test, image_root)
    if int(MIN_VIEWS) > 0:
        df_train = df_train[df_train["n_views_present"] >= int(MIN_VIEWS)].copy()
        df_val   = df_val[df_val["n_views_present"] >= int(MIN_VIEWS)].copy()
        df_test  = df_test[df_test["n_views_present"] >= int(MIN_VIEWS)].copy()

    # Canonicalize component columns for compatibility; harmless for total-only runs
    df_train, comp_map_train, _ = select_component_sources(df_train)
    df_val, comp_map_val, _     = select_component_sources(df_val)
    df_test, comp_map_test, _   = select_component_sources(df_test)

    # Patient table only for audit export in run folder
    all_df = pd.concat([df_train.assign(_split="train"), df_val.assign(_split="val"), df_test.assign(_split="test")], axis=0, ignore_index=True)
    patient_table = (all_df.groupby(GROUP_COL, dropna=False)[TOTAL_COL]
                     .agg(patient_max="max", patient_median="median", n_visits="size")
                     .reset_index())
    patient_table["severity_bin"] = patient_table["patient_max"].astype(float).apply(severity_bin)
    patient_table["sev_bin"] = patient_table["severity_bin"]
    return df_train, df_val, df_test, patient_table

def main():
    set_seed(SEED)

    img_root = Path(IMAGE_ROOT)
    out_root = Path(OUTPUT_ROOT)
    out_root.mkdir(parents=True, exist_ok=True)

    if not img_root.exists():
        raise FileNotFoundError(f"Image root not found: {img_root}")

    df_train, df_val, df_test, pt = load_fixed_splits(img_root)
    print("[FIXED SPLIT] train/val/test visits =", len(df_train), len(df_val), len(df_test), flush=True)
    print("[FIXED SPLIT] unique patients =",
          df_train[GROUP_COL].nunique(), df_val[GROUP_COL].nunique(), df_test[GROUP_COL].nunique(), flush=True)
    print("[CHECKPOINT 1] selection rule = MIN validation RMSE; early stop on validation RMSE", flush=True)

    train_one_strategy(ablation=ABLATION, sev_strategy=SEV_STRATEGY,
                       df_train=df_train, df_val=df_val, df_test=df_test, pt=pt,
                       out_root=out_root)


if __name__ == "__main__":
    main()
