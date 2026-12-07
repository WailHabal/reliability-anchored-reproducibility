# Sanitised historical scientific/deposition script.
# Local paths and identifiers were redacted for public deposition.
# Exact numerical reproduction requires the restricted institutional archive.

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
R201_E_region_guided_masi_structured_seed42

Model E: region-guided MASI-structured melasma severity model.

Purpose
-------
This run is the next model after Phase 1 diagnostics. It keeps the same clean
Checkpoint 1 split and ConvNeXtV2 backbone logic used for Model A, but changes
how the image information is used.

Instead of giving the model the whole three-view image set and asking for one
MASI_total_mean directly, Model E uses fixed anatomical ROI crops:
    - Forehead ROI from the frontal view
    - Right malar ROI from the right-side view
    - Left malar ROI from the left-side view
    - Chin ROI from the frontal view

The model predicts four regional MASI contribution scores:
    MASI_F, MASI_R, MASI_L, MASI_C
and sums them to produce:
    MASI_total_pred = MASI_F_pred + MASI_R_pred + MASI_L_pred + MASI_C_pred

This is different from Ablation B:
    - B predicted 12 components and reconstructed MASI from components.
    - E predicts 4 regional MASI contributions from anatomically guided crops.

This script intentionally does NOT perform severity weighting or oversampling.
It tests whether explicit regional guidance improves the baseline behaviour.

Requires: torch, torchvision, timm, pandas, numpy, matplotlib, pillow
"""

import json
import time
import math
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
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
        "timm is required in the SAME module/environment used by sbatch.\n"
        "Example after loading the correct modules:\n"
        "  python3 -m pip install --user -U timm safetensors huggingface_hub\n"
    ) from e


# =========================
# USER CONFIG
# =========================
IMAGE_ROOT   = "<REDACTED_LOCAL_IMAGE_PATH>"
OUTPUT_ROOT  = "<REDACTED_HPC_OUTPUT_PATH>"

# Clean Checkpoint 1 split generated from 8_4_TRAIN_MANIFEST_HPC_BCDEBUG_MODERATE_THR4.csv
SPLIT_DIR       = "<REDACTED_HPC_SCRIPT_PATH>"
SPLIT_TRAIN_CSV = f"{SPLIT_DIR}/split_train.csv"
SPLIT_VAL_CSV   = f"{SPLIT_DIR}/split_val.csv"
SPLIT_TEST_CSV  = f"{SPLIT_DIR}/split_test.csv"

RUN_TAG      = "R201_E_region_guided_masi_structured_seed42"
SEED         = 42
MODEL_NAME   = "E_region_guided_masi_structured"

GROUP_COL    = "patient_group_id"
TOTAL_COL    = "MASI_total_mean"

# Canonical components and alternative columns
COMP_CANON = ["AF","DF","HF","ARM","DRM","HRM","ALM","DLM","HLM","AC","DC","HC"]
COMP_ALT_RAW = ["A_F","D_F","H_F","A_R","D_R","H_R","A_L","D_L","H_L","A_C","D_C","H_C"]
COMP_ALT_CLIPPED = [f"{c}_clipped" for c in COMP_ALT_RAW]

# Regional MASI contribution names and theoretical maximums
REGION_NAMES = ["F", "RM", "LM", "C"]
REGION_MAX = torch.tensor([14.4, 14.4, 14.4, 4.8], dtype=torch.float32)

# Severity bins
SEV_CUT_LOW  = 10.0
SEV_CUT_HIGH = 20.0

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
REGION_LOSS_W = 0.5   # auxiliary regional MASI contribution supervision
TOTAL_LOSS_W  = 1.0   # main loss on summed regional prediction vs MASI_total_mean

# Early stopping / selection
EARLYSTOP_PATIENCE = 12
MIN_DELTA_RMSE     = 1e-4

# DataLoader
NUM_WORKERS = 4
USE_HFLIP   = False   # Important: keep false unless left/right ROI mapping is also swapped correctly
TTA_N_TEST  = 1

# Robustness
MIN_VIEWS   = 3      # strict: all visits must have all three views
GRAD_CLIP   = 1.0

# Plots
DPI = 600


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
# Component and regional targets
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
    comp_max = [6,4,4, 6,4,4, 6,4,4, 6,4,4]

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
            sc = _score_source(df[col], expected_max=float(comp_max[i]))
            sc["kind"] = kind
            sc["col"] = col
            scores.append(sc)

        def key(sc):
            return (sc["n"], sc["nuniq"], sc["inrange"], -sc["p0"])

        best = sorted(scores, key=key, reverse=True)[0] if scores else None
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


def add_region_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    AF, DF, HF, ARM, DRM, HRM, ALM, DLM, HLM, AC, DC, HC = [df[c].astype(float) for c in COMP_CANON]
    df["true_region_F"]  = 0.3 * AF  * (DF  + HF)
    df["true_region_RM"] = 0.3 * ARM * (DRM + HRM)
    df["true_region_LM"] = 0.3 * ALM * (DLM + HLM)
    df["true_region_C"]  = 0.1 * AC  * (DC  + HC)
    df["true_total_reconstructed_regions"] = df[["true_region_F", "true_region_RM", "true_region_LM", "true_region_C"]].sum(axis=1)
    return df


def quantify_target_inconsistency(df: pd.DataFrame, out_dir: Path):
    recon = df["true_total_reconstructed_regions"].astype(float)
    rec = df[TOTAL_COL].astype(float)
    diff = recon - rec
    m = {
        "n": int(diff.notna().sum()),
        "mae": float(np.nanmean(np.abs(diff))),
        "rmse": float(np.sqrt(np.nanmean(diff**2))),
        "pearson": pearsonr_np(rec.to_numpy(), recon.to_numpy()),
        "diff_mean": float(np.nanmean(diff)),
        "diff_std": float(np.nanstd(diff)),
        "note": "Reconstructed regional total is used as auxiliary region supervision. Main target remains MASI_total_mean."
    }
    (out_dir / "target_inconsistency.json").write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")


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
    return train_tf, val_tf, mean, std


# =========================
# Dataset
# =========================
class Melasma3ViewRegionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_root: str, image_size: int, tf, total_col: str = TOTAL_COL):
        from PIL import Image
        self.Image = Image
        self.df = df.reset_index(drop=True)
        self.image_root = Path(image_root)
        self.image_size = int(image_size)
        self.tf = tf
        self.total_col = total_col

        cols = [c.strip() for c in self.df.columns]
        self.col1 = "img_path_1" if "img_path_1" in cols else ("img_path1" if "img_path1" in cols else None)
        self.col2 = "img_path_2" if "img_path_2" in cols else ("img_path2" if "img_path2" in cols else None)
        self.col3 = "img_path_3" if "img_path_3" in cols else ("img_path3" if "img_path3" in cols else None)
        if not (self.col1 and self.col2 and self.col3):
            raise ValueError("Dataset requires img_path_1/img_path_2/img_path_3 columns.")

    def _resolve(self, p: str):
        p = "" if p is None else str(p).strip()
        if not p:
            return None
        pp = Path(p)
        if pp.is_absolute():
            return pp
        return self.image_root / pp

    def _load_pil_strict(self, path):
        if path is None or not Path(path).exists():
            raise FileNotFoundError(f"Image path not found: {path}")
        return self.Image.open(path).convert("RGB")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        p1 = self._resolve(r.get(self.col1, ""))
        p2 = self._resolve(r.get(self.col2, ""))
        p3 = self._resolve(r.get(self.col3, ""))

        im1 = self._load_pil_strict(p1)  # frontal
        im2 = self._load_pil_strict(p2)  # left-side view
        im3 = self._load_pil_strict(p3)  # right-side view

        x = torch.stack([self.tf(im1), self.tf(im2), self.tf(im3)], dim=0)
        y_total = torch.tensor([float(r[self.total_col])], dtype=torch.float32)
        y_regions = torch.tensor([
            float(r["true_region_F"]),
            float(r["true_region_RM"]),
            float(r["true_region_LM"]),
            float(r["true_region_C"]),
        ], dtype=torch.float32)
        group = str(r.get(GROUP_COL, ""))
        vid = str(r.get("visit_id", r.get("visit_yyyymmdd", "")))
        return x, y_total, y_regions, group, vid


# =========================
# Region-guided model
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


class RegionGuidedMasiModel(nn.Module):
    """
    Input: x with shape [B, 3, C, H, W]
      view0 = frontal, view1 = left-side, view2 = right-side

    ROI mapping used in this pilot:
      F  = forehead crop from frontal view
      RM = cheek/malar crop from right-side view
      LM = cheek/malar crop from left-side view
      C  = chin crop from frontal view

    The boxes are fixed proportional templates. They should be inspected in the
    saved roi_template_description.json and diagnostic outputs.
    """
    def __init__(self, backbone: str, pretrained: bool = True, image_size: int = 320):
        super().__init__()
        self.backbone = ConvNeXtV2Feature(backbone, pretrained=pretrained)
        self.image_size = int(image_size)
        Fdim = self.backbone.feat_dim
        self.region_head = nn.Sequential(
            nn.Linear(Fdim, 256), nn.ReLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(256, 1)
        )

    @staticmethod
    def _crop_resize(imgs: torch.Tensor, box: Tuple[float, float, float, float], out_size: int) -> torch.Tensor:
        # imgs: [B, C, H, W]
        B, C, H, W = imgs.shape
        x1, y1, x2, y2 = box
        ix1 = max(0, min(W - 1, int(round(x1 * W))))
        iy1 = max(0, min(H - 1, int(round(y1 * H))))
        ix2 = max(ix1 + 1, min(W, int(round(x2 * W))))
        iy2 = max(iy1 + 1, min(H, int(round(y2 * H))))
        crop = imgs[:, :, iy1:iy2, ix1:ix2]
        crop = F.interpolate(crop, size=(out_size, out_size), mode="bilinear", align_corners=False)
        return crop

    def forward(self, x: torch.Tensor):
        # x: [B, 3, C, H, W]
        front = x[:, 0]
        left  = x[:, 1]
        right = x[:, 2]

        # Proportional ROI boxes: (x1, y1, x2, y2)
        forehead_box = (0.12, 0.02, 0.88, 0.30)
        side_malar_box = (0.12, 0.23, 0.88, 0.76)
        chin_box = (0.30, 0.66, 0.70, 0.94)

        roi_F  = self._crop_resize(front, forehead_box, self.image_size)
        roi_RM = self._crop_resize(right, side_malar_box, self.image_size)
        roi_LM = self._crop_resize(left, side_malar_box, self.image_size)
        roi_C  = self._crop_resize(front, chin_box, self.image_size)

        rois = torch.stack([roi_F, roi_RM, roi_LM, roi_C], dim=1)  # [B, 4, C, H, W]
        B, R, C, H, W = rois.shape
        feats = self.backbone(rois.view(B * R, C, H, W))
        raw = self.region_head(feats).view(B, R)

        region_max = REGION_MAX.to(raw.device).unsqueeze(0)
        pred_regions = torch.sigmoid(raw) * region_max
        pred_total = pred_regions.sum(dim=1, keepdim=True)
        return pred_regions, pred_total


# =========================
# Metrics and plots
# =========================
def met_dict(y_true, y_pred) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return {
        "mae": mae_np(y_true, y_pred),
        "rmse": rmse_np(y_true, y_pred),
        "pearson": pearsonr_np(y_true, y_pred),
        "pred_std": float(np.std(y_pred)) if len(y_pred) else float("nan"),
        "pred_min": float(np.min(y_pred)) if len(y_pred) else float("nan"),
        "pred_max": float(np.max(y_pred)) if len(y_pred) else float("nan"),
        "true_min": float(np.min(y_true)) if len(y_true) else float("nan"),
        "true_max": float(np.max(y_true)) if len(y_true) else float("nan"),
        "high_true_n": int(np.sum(y_true > SEV_CUT_HIGH)) if len(y_true) else 0,
        "high_pred_n": int(np.sum(y_pred > SEV_CUT_HIGH)) if len(y_pred) else 0,
    }


def severity_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    bins = [severity_bin(float(v)) for v in y_true]
    df = pd.DataFrame({"sev": bins, "y_true": y_true, "y_pred": y_pred})
    rows = []
    for sev in ["low", "medium", "high"]:
        sub = df[df["sev"] == sev]
        if len(sub) == 0:
            rows.append({"sev": sev, "n": 0, "mean_true": np.nan, "mean_pred": np.nan, "bias_pred_minus_true": np.nan, "mae": np.nan, "rmse": np.nan})
        else:
            rows.append({
                "sev": sev,
                "n": int(len(sub)),
                "mean_true": float(sub["y_true"].mean()),
                "mean_pred": float(sub["y_pred"].mean()),
                "bias_pred_minus_true": float((sub["y_pred"] - sub["y_true"]).mean()),
                "mae": float(np.mean(np.abs(sub["y_true"] - sub["y_pred"]))),
                "rmse": float(np.sqrt(np.mean((sub["y_true"] - sub["y_pred"])**2))),
            })
    return pd.DataFrame(rows)


def region_metrics(true_regions: np.ndarray, pred_regions: np.ndarray) -> pd.DataFrame:
    rows = []
    for i, name in enumerate(REGION_NAMES):
        yt = true_regions[:, i]
        yp = pred_regions[:, i]
        rows.append({
            "region": name,
            "n": int(len(yt)),
            "mae": mae_np(yt, yp),
            "rmse": rmse_np(yt, yp),
            "pearson": pearsonr_np(yt, yp),
            "mean_true": float(np.mean(yt)),
            "mean_pred": float(np.mean(yp)),
            "bias_pred_minus_true": float(np.mean(yp - yt)),
        })
    return pd.DataFrame(rows)


def plot_curves(history: pd.DataFrame, out_dir: Path, best_epoch: int):
    plt.figure(figsize=(14, 7), facecolor="white")
    plt.plot(history["epoch"], history["train_rmse"], label="Train RMSE")
    plt.plot(history["epoch"], history["val_rmse"], label="Val RMSE")
    if best_epoch > 0 and best_epoch in set(history["epoch"]):
        be = history[history["epoch"] == best_epoch].iloc[0]
        plt.scatter([best_epoch], [float(be["val_rmse"])], s=80, marker="x", label=f"Best epoch {best_epoch}")
        plt.axvline(best_epoch, linestyle="--", linewidth=1)
    plt.xlabel("Epoch"); plt.ylabel("RMSE"); plt.legend(); plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(out_dir / "curves_rmse.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()

    plt.figure(figsize=(14, 7), facecolor="white")
    plt.plot(history["epoch"], history["train_mae"], label="Train MAE")
    plt.plot(history["epoch"], history["val_mae"], label="Val MAE")
    if best_epoch > 0:
        plt.axvline(best_epoch, linestyle="--", linewidth=1)
    plt.xlabel("Epoch"); plt.ylabel("MAE"); plt.legend(); plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(out_dir / "curves_mae.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()


def plot_scatter_and_resid(y_true, y_pred, out_dir: Path, prefix: str):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    resid = y_pred - y_true

    plt.figure(figsize=(8, 8), facecolor="white")
    plt.scatter(y_true, y_pred, s=20, alpha=0.65)
    mn = float(min(y_true.min(), y_pred.min()))
    mx = float(max(y_true.max(), y_pred.max()))
    plt.plot([mn, mx], [mn, mx], linestyle="--")
    plt.xlabel("True MASI_total_mean"); plt.ylabel("Predicted MASI_total")
    plt.tight_layout()
    plt.savefig(out_dir / f"{prefix}_scatter.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()

    plt.figure(figsize=(10, 6), facecolor="white")
    plt.scatter(y_true, resid, s=20, alpha=0.65)
    plt.axhline(0.0, linestyle="--")
    plt.xlabel("True MASI_total_mean"); plt.ylabel("Residual (Pred - True)")
    plt.tight_layout()
    plt.savefig(out_dir / f"{prefix}_residuals.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()


# =========================
# Evaluation
# =========================
@torch.no_grad()
def eval_region_model(model, loader, device, amp_enabled=True, ac_dtype=torch.float16):
    model.eval()
    y_true, y_pred = [], []
    true_regions, pred_regions = [], []
    groups, vids = [], []

    for x, yt, yr, g, vid in loader:
        x = x.to(device, non_blocking=True)
        yt = yt.to(device, non_blocking=True)
        yr = yr.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=ac_dtype, enabled=(device.type == "cuda" and amp_enabled)):
            pr, pt = model(x)
        y_true.extend(yt.squeeze(1).detach().cpu().numpy().astype(np.float64).tolist())
        y_pred.extend(pt.squeeze(1).detach().cpu().numpy().astype(np.float64).tolist())
        true_regions.append(yr.detach().cpu().numpy().astype(np.float64))
        pred_regions.append(pr.detach().cpu().numpy().astype(np.float64))
        groups.extend(g)
        vids.extend(vid)

    y_true = np.array(y_true, dtype=np.float64)
    y_pred = np.array(y_pred, dtype=np.float64)
    true_regions = np.concatenate(true_regions, axis=0) if true_regions else np.zeros((0, 4), dtype=np.float64)
    pred_regions = np.concatenate(pred_regions, axis=0) if pred_regions else np.zeros((0, 4), dtype=np.float64)
    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "true_regions": true_regions,
        "pred_regions": pred_regions,
        "group": np.array(groups, dtype=object),
        "visit_id": np.array(vids, dtype=object),
        "metrics": met_dict(y_true, y_pred),
    }


# =========================
# Split loader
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

    # Verify patient disjointness
    tr_g = set(df_train[GROUP_COL].astype(str))
    va_g = set(df_val[GROUP_COL].astype(str))
    te_g = set(df_test[GROUP_COL].astype(str))
    overlap = {
        "train_val": sorted(tr_g & va_g),
        "train_test": sorted(tr_g & te_g),
        "val_test": sorted(va_g & te_g),
    }
    if any(len(v) for v in overlap.values()):
        raise ValueError(f"Fixed split files are not patient-disjoint: { {k: len(v) for k, v in overlap.items()} }")

    # Strict view count
    df_train = add_view_counts(df_train, image_root)
    df_val   = add_view_counts(df_val, image_root)
    df_test  = add_view_counts(df_test, image_root)
    print("[VIEW AUDIT BEFORE FILTER] train:", df_train["n_views_present"].value_counts().sort_index().to_dict(), flush=True)
    print("[VIEW AUDIT BEFORE FILTER] val:", df_val["n_views_present"].value_counts().sort_index().to_dict(), flush=True)
    print("[VIEW AUDIT BEFORE FILTER] test:", df_test["n_views_present"].value_counts().sort_index().to_dict(), flush=True)

    if int(MIN_VIEWS) > 0:
        df_train = df_train[df_train["n_views_present"] >= int(MIN_VIEWS)].copy()
        df_val   = df_val[df_val["n_views_present"] >= int(MIN_VIEWS)].copy()
        df_test  = df_test[df_test["n_views_present"] >= int(MIN_VIEWS)].copy()

    if len(df_train) == 0 or len(df_val) == 0 or len(df_test) == 0:
        raise RuntimeError("One split became empty after MIN_VIEWS filtering.")

    # Component source and regional targets
    df_train, comp_map_train, _ = select_component_sources(df_train)
    df_val, comp_map_val, _     = select_component_sources(df_val)
    df_test, comp_map_test, _   = select_component_sources(df_test)

    df_train = add_region_targets(df_train)
    df_val   = add_region_targets(df_val)
    df_test  = add_region_targets(df_test)

    all_df = pd.concat([df_train.assign(_split="train"), df_val.assign(_split="val"), df_test.assign(_split="test")], axis=0, ignore_index=True)
    patient_table = (all_df.groupby(GROUP_COL, dropna=False)[TOTAL_COL]
                     .agg(patient_max="max", patient_median="median", n_visits="size")
                     .reset_index())
    patient_table["severity_bin"] = patient_table["patient_max"].astype(float).apply(severity_bin)
    patient_table["sev_bin"] = patient_table["severity_bin"]

    comp_maps = {"train": comp_map_train, "val": comp_map_val, "test": comp_map_test}
    return df_train, df_val, df_test, patient_table, comp_maps


# =========================
# Training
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


def export_split_report(df_train, df_val, df_test, pt: pd.DataFrame, out_dir: Path):
    def split_stats(df_split: pd.DataFrame) -> Dict[str, float]:
        visits = int(len(df_split))
        return {
            "patients": int(df_split[GROUP_COL].nunique()),
            "visits": visits,
            "severe_visits_masi_gt20": int((df_split[TOTAL_COL] > SEV_CUT_HIGH).sum()),
            "masi_min": float(df_split[TOTAL_COL].min()) if visits else float("nan"),
            "masi_max": float(df_split[TOTAL_COL].max()) if visits else float("nan"),
            "masi_mean": float(df_split[TOTAL_COL].mean()) if visits else float("nan"),
            "n_views_present_min": int(df_split["n_views_present"].min()) if visits else -1,
            "n_views_present_max": int(df_split["n_views_present"].max()) if visits else -1,
        }
    report = {
        "train": split_stats(df_train),
        "val": split_stats(df_val),
        "test": split_stats(df_test),
        "patient_severity_bins": pt["sev_bin"].value_counts().to_dict(),
        "cutoffs": {"low": SEV_CUT_LOW, "high": SEV_CUT_HIGH},
        "seed": SEED,
    }
    (out_dir / "split_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def train_model(df_train, df_val, df_test, pt, comp_maps, out_root: Path):
    run_name = f"{safe_tag(RUN_TAG)}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = out_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save split artifacts
    df_train.to_csv(run_dir / "split_train.csv", index=False, encoding="utf-8-sig")
    df_val.to_csv(run_dir / "split_val.csv", index=False, encoding="utf-8-sig")
    df_test.to_csv(run_dir / "split_test.csv", index=False, encoding="utf-8-sig")
    pt.to_csv(run_dir / "patient_table.csv", index=False, encoding="utf-8-sig")
    (run_dir / "component_source_maps.json").write_text(json.dumps(comp_maps, indent=2, ensure_ascii=False), encoding="utf-8")
    export_split_report(df_train, df_val, df_test, pt, run_dir)
    quantify_target_inconsistency(pd.concat([df_train, df_val, df_test], axis=0, ignore_index=True), run_dir)

    roi_desc = {
        "view_order": {"img_path_1": "front", "img_path_2": "left", "img_path_3": "right"},
        "roi_mapping": {
            "F": "forehead crop from front view",
            "RM": "malar crop from right-side view",
            "LM": "malar crop from left-side view",
            "C": "chin crop from front view",
        },
        "boxes_fractional": {
            "forehead_front": [0.12, 0.02, 0.88, 0.30],
            "side_malar": [0.12, 0.23, 0.88, 0.76],
            "chin_front": [0.30, 0.66, 0.70, 0.94],
        },
        "note": "Fixed proportional ROI boxes are a first-pass region-guided pilot and should be visually inspected."
    }
    (run_dir / "roi_template_description.json").write_text(json.dumps(roi_desc, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "selection_rule.txt").write_text("Checkpoint selection: MIN validation RMSE on summed regional MASI prediction. Early stop on validation RMSE.\n", encoding="utf-8")

    config = {
        "run_tag": RUN_TAG,
        "model_name": MODEL_NAME,
        "seed": SEED,
        "split_dir": SPLIT_DIR,
        "image_root": IMAGE_ROOT,
        "backbone": BACKBONE,
        "pretrained": PRETRAINED,
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "lr_head": LR_HEAD,
        "lr_backbone": LR_BACKBONE,
        "weight_decay": WEIGHT_DECAY,
        "huber_beta": HUBER_BETA,
        "total_loss_w": TOTAL_LOSS_W,
        "region_loss_w": REGION_LOSS_W,
        "earlystop_patience": EARLYSTOP_PATIENCE,
        "min_delta_rmse": MIN_DELTA_RMSE,
        "min_views": MIN_VIEWS,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    train_tf, val_tf, mean, std = build_transforms_for_backbone(BACKBONE, IMAGE_SIZE, USE_HFLIP)
    (run_dir / "data_config.json").write_text(json.dumps({"mean": list(mean), "std": list(std)}, indent=2), encoding="utf-8")

    ds_tr = Melasma3ViewRegionDataset(df_train, IMAGE_ROOT, IMAGE_SIZE, train_tf)
    ds_va = Melasma3ViewRegionDataset(df_val, IMAGE_ROOT, IMAGE_SIZE, val_tf)
    ds_te = Melasma3ViewRegionDataset(df_test, IMAGE_ROOT, IMAGE_SIZE, val_tf)

    dl_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    dl_te = DataLoader(ds_te, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[RUN]", run_name, "Device:", device, flush=True)
    if device.type == "cuda":
        try:
            print("[GPU]", torch.cuda.get_device_name(0), flush=True)
        except Exception:
            pass

    amp_enabled = (device.type == "cuda")
    try:
        use_bf16 = bool(torch.cuda.is_bf16_supported())
    except Exception:
        use_bf16 = False
    ac_dtype = torch.bfloat16 if (amp_enabled and use_bf16) else torch.float16
    use_scaler = bool(amp_enabled and ac_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    model = RegionGuidedMasiModel(BACKBONE, pretrained=PRETRAINED, image_size=IMAGE_SIZE).to(device)
    head_params = list(model.region_head.parameters())
    backbone_params = list(model.backbone.parameters())
    optim = torch.optim.AdamW(
        [{"params": backbone_params, "lr": float(LR_BACKBONE)},
         {"params": head_params, "lr": float(LR_HEAD)}],
        weight_decay=float(WEIGHT_DECAY),
    )

    huber_mean = nn.SmoothL1Loss(beta=float(HUBER_BETA), reduction="mean")
    early = EarlyStopper(patience=int(EARLYSTOP_PATIENCE), min_delta=float(MIN_DELTA_RMSE))
    best_path = run_dir / "best_model.pt"
    history_rows = []

    for epoch in range(1, int(MAX_EPOCHS) + 1):
        model.train()
        tr_abs = 0.0
        tr_sq = 0.0
        tr_n = 0

        for x, yt, yr, _, _ in dl_tr:
            x = x.to(device, non_blocking=True)
            yt = yt.to(device, non_blocking=True)
            yr = yr.to(device, non_blocking=True)
            optim.zero_grad(set_to_none=True)

            with torch.autocast(device_type="cuda", dtype=ac_dtype, enabled=(device.type == "cuda" and amp_enabled)):
                pr, pt = model(x)
                loss_total = huber_mean(pt, yt)
                loss_region = huber_mean(pr, yr)
                loss = float(TOTAL_LOSS_W) * loss_total + float(REGION_LOSS_W) * loss_region

            if not torch.isfinite(loss).all():
                raise RuntimeError(f"Non-finite loss at epoch {epoch}")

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
                err = pt.detach().float() - yt.detach().float()
                tr_abs += err.abs().sum().item()
                tr_sq += (err * err).sum().item()
                tr_n += yt.numel()

        train_mae = tr_abs / max(1, tr_n)
        train_rmse = math.sqrt(tr_sq / max(1, tr_n))
        va = eval_region_model(model, dl_va, device, amp_enabled=amp_enabled, ac_dtype=ac_dtype)
        val_mae = float(va["metrics"]["mae"])
        val_rmse = float(va["metrics"]["rmse"])

        row = {
            "epoch": epoch,
            "train_rmse": train_rmse,
            "val_rmse": val_rmse,
            "train_mae": train_mae,
            "val_mae": val_mae,
            "val_pearson": float(va["metrics"]["pearson"]),
            "val_pred_std": float(va["metrics"]["pred_std"]),
            "val_pred_min": float(va["metrics"]["pred_min"]),
            "val_pred_max": float(va["metrics"]["pred_max"]),
            "lr_backbone": float(optim.param_groups[0]["lr"]),
            "lr_head": float(optim.param_groups[1]["lr"]),
        }
        history_rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

        if val_rmse < early.best - early.min_delta:
            torch.save({"model": model.state_dict(), "epoch": epoch, "seed": SEED, "model_name": MODEL_NAME}, best_path)

        if early.step(val_rmse, epoch):
            print(f"[EARLYSTOP] epoch={epoch} best_epoch={early.best_epoch} best_val_rmse={early.best}", flush=True)
            break

    hist = pd.DataFrame(history_rows)
    hist.to_csv(run_dir / "metrics_history.csv", index=False, encoding="utf-8-sig")

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    best_epoch = int(ckpt.get("epoch", early.best_epoch if early.best_epoch > 0 else -1))

    plot_curves(hist, run_dir, best_epoch=best_epoch)

    outputs = {}
    for split_name, dfx, loader in [("train", df_train, dl_tr), ("val", df_val, dl_va), ("test", df_test, dl_te)]:
        out = eval_region_model(model, loader, device, amp_enabled=amp_enabled, ac_dtype=ac_dtype)
        outputs[split_name] = out
        pred_df = dfx.copy().reset_index(drop=True)
        pred_df["y_true_total"] = out["y_true"]
        pred_df["y_pred_total_region_sum"] = out["y_pred"]
        pred_df["residual_region_sum"] = pred_df["y_pred_total_region_sum"] - pred_df["y_true_total"]
        for i, rn in enumerate(REGION_NAMES):
            pred_df[f"true_region_{rn}_target"] = out["true_regions"][:, i]
            pred_df[f"pred_region_{rn}"] = out["pred_regions"][:, i]
            pred_df[f"residual_region_{rn}"] = pred_df[f"pred_region_{rn}"] - pred_df[f"true_region_{rn}_target"]
        pred_df.to_csv(run_dir / f"predictions_{split_name}.csv", index=False, encoding="utf-8-sig")

        severity_metrics(out["y_true"], out["y_pred"]).to_csv(run_dir / f"severity_metrics_{split_name}.csv", index=False, encoding="utf-8-sig")
        region_metrics(out["true_regions"], out["pred_regions"]).to_csv(run_dir / f"region_metrics_{split_name}.csv", index=False, encoding="utf-8-sig")

    # Model A-compatible names for test outputs
    test_out = outputs["test"]
    test_pred_compat = pd.read_csv(run_dir / "predictions_test.csv", encoding="utf-8-sig")
    test_pred_compat["y_pred_total_direct"] = test_pred_compat["y_pred_total_region_sum"]
    test_pred_compat["residual_direct"] = test_pred_compat["residual_region_sum"]
    test_pred_compat.to_csv(run_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    severity_metrics(test_out["y_true"], test_out["y_pred"]).to_csv(run_dir / "severity_metrics_direct.csv", index=False, encoding="utf-8-sig")

    plot_scatter_and_resid(test_out["y_true"], test_out["y_pred"], run_dir, prefix="region_sum_total")

    overall_rows = []
    for split_name in ["train", "val", "test"]:
        row = {"split": split_name, "n": int(len(outputs[split_name]["y_true"]))}
        row.update(outputs[split_name]["metrics"])
        overall_rows.append(row)
    pd.DataFrame(overall_rows).to_csv(run_dir / "prediction_metrics_overall.csv", index=False, encoding="utf-8-sig")

    summary = {
        "model_name": MODEL_NAME,
        "seed": SEED,
        "best_checkpoint_path": str(best_path),
        "best_epoch": best_epoch,
        "selection_rule": "minimum validation RMSE on summed regional MASI prediction; early stop on validation RMSE",
        "val_best_rmse": float(early.best),
        "test_metrics": test_out["metrics"],
        "interpretation_note": "Model E tests region-guided MASI-structured prediction. Final MASI is the sum of four predicted regional MASI contributions.",
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[DONE]", run_name, "best_epoch=", best_epoch, "best_val_rmse=", early.best, flush=True)


# =========================
# Main
# =========================
def main():
    set_seed(SEED)
    img_root = Path(IMAGE_ROOT)
    out_root = Path(OUTPUT_ROOT)
    out_root.mkdir(parents=True, exist_ok=True)
    if not img_root.exists():
        raise FileNotFoundError(f"Image root not found: {img_root}")

    df_train, df_val, df_test, pt, comp_maps = load_fixed_splits(img_root)
    print("[FIXED SPLIT] train/val/test visits =", len(df_train), len(df_val), len(df_test), flush=True)
    print("[FIXED SPLIT] unique patients =", df_train[GROUP_COL].nunique(), df_val[GROUP_COL].nunique(), df_test[GROUP_COL].nunique(), flush=True)
    print("[MODEL E] Region-guided MASI-structured model. Final prediction = sum of 4 regional MASI predictions.", flush=True)
    train_model(df_train, df_val, df_test, pt, comp_maps, out_root)


if __name__ == "__main__":
    main()
