# Sanitised historical scientific/deposition script.
# Local paths and identifiers were redacted for public deposition.
# Exact numerical reproduction requires the restricted institutional archive.

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
R118_Phase1_RunA_Diagnostics_VERIFIED

Purpose
-------
Phase 0/1 diagnostic workflow for the Melasma project.
This script DOES NOT train a new model. It loads an already trained Run A checkpoint and performs:

1) Phase 0 canonical split/manifest audit
2) Run A prediction audit on train/val/test splits
3) Per-view GradCAM on selected diagnostic cases
4) Coordinated multi-view ROI ablation
5) ROI faithfulness scoring
6) Cross-view attribution consistency from GradCAM maps
7) Label-noise audit using MASI_total_std when available
8) Longitudinal viability count
9) Decision-gate summary for Run D / Run E / Run L

Expected inputs
---------------
- A trained A_total_only checkpoint: best_model.pt
- Split CSV files used by the same run: split_train.csv, split_val.csv, split_test.csv
- Optional canonical manifest CSV for Phase 0 audit
- Original image root

Important notes
---------------
- ROI boxes are proportional template boxes. Inspect saved ROI overlay images before trusting ROI-ablation results.
- GradCAM target layer is auto-detected by default; you can set TARGET_LAYER_NAME manually if needed.
- This script is designed for the Run A architecture used in R110_A_total_only_seed42.py.

Requirements
------------
torch, torchvision, timm, pandas, numpy, matplotlib, pillow
Optional but useful: scipy (for Spearman p-values). If unavailable, pandas correlation is used.
"""

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from torchvision import transforms

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

try:
    import timm
    import timm.data
except ModuleNotFoundError as e:
    raise RuntimeError(
        "timm is required. Install in the same environment used by this script:\n"
        "  python3 -m pip install --user -U timm safetensors huggingface_hub\n"
    ) from e

try:
    from scipy.stats import spearmanr
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False


# =============================================================================
# USER CONFIG - EDIT THESE PATHS
# =============================================================================

# Same directories used by the original Model A script.
IMAGE_ROOT = "<REDACTED_LOCAL_IMAGE_PATH>"
OUTPUT_ROOT = "<REDACTED_HPC_OUTPUT_PATH>"

# Completed Run A folder containing best_model.pt.
RUN_A_DIR = "<REDACTED_HPC_OUTPUT_PATH>"
RUN_A_CHECKPOINT = "<REDACTED_HPC_OUTPUT_PATH>"

# Same fixed severity-aware split directory used by Model A.
SPLIT_DIR = "<REDACTED_HPC_SCRIPT_PATH>"
SPLIT_TRAIN_CSV = f"{SPLIT_DIR}/split_train.csv"
SPLIT_VAL_CSV   = f"{SPLIT_DIR}/split_val.csv"
SPLIT_TEST_CSV  = f"{SPLIT_DIR}/split_test.csv"

# Optional canonical manifest for Phase 0 audit. Leave empty unless you want to audit
# the Run A split rows against a specific manifest file.
CANONICAL_MANIFEST_CSV = ""

# Diagnostics will be saved under OUTPUT_ROOT/R118_Phase1_RunA_Diagnostics_<timestamp>.
DIAGNOSTIC_OUTPUT_PREFIX = "A_Run_15_5_2026_Diagnostics"

# Model settings must match Run A.
RUN_TAG = "A_Run_15_5_2026_Diagnostics"
SEED = 42
BACKBONE = "convnextv2_base.fcmae"
PRETRAINED = True
IMAGE_SIZE = 320
BATCH_SIZE = 8
NUM_WORKERS = 4
TOTAL_COL = "MASI_total_mean"
GROUP_COL = "patient_group_id"
SEV_CUT_LOW = 10.0
SEV_CUT_HIGH = 20.0
MIN_VIEWS = 1

# GradCAM settings
MAX_GRADCAM_CASES = 16
TARGET_LAYER_NAME = ""  # leave empty for auto-detection
SAVE_GRADCAM_OVERLAYS = True

# ROI ablation settings
ROI_MASK_MODE = "mean_fill"  # options: mean_fill, blur, zero
RUN_ROI_ON_SPLIT = "test"    # usually test; options: train, val, test
MAX_ROI_CASES = 0            # 0 means all cases in selected split

# Plots
DPI = 300

# Component columns
COMP_CANON = ["AF","DF","HF","ARM","DRM","HRM","ALM","DLM","HLM","AC","DC","HC"]
COMP_ALT_RAW = ["A_F","D_F","H_F","A_R","D_R","H_R","A_L","D_L","H_L","A_C","D_C","H_C"]
COMP_ALT_CLIPPED = [f"{c}_clipped" for c in COMP_ALT_RAW]
COMP_MAX = torch.tensor([6,4,4, 6,4,4, 6,4,4, 6,4,4], dtype=torch.float32)

REGIONS = ["forehead", "right_malar", "left_malar", "chin"]


# =============================================================================
# General utilities
# =============================================================================

def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def safe_float(x, default=np.nan) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except Exception:
        return default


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


def spearman_corr(x, y) -> Dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 3:
        return {"rho": float("nan"), "p": float("nan"), "n": int(len(x))}
    if SCIPY_AVAILABLE:
        r, p = spearmanr(x, y)
        return {"rho": float(r), "p": float(p), "n": int(len(x))}
    return {"rho": float(pd.Series(x).corr(pd.Series(y), method="spearman")), "p": float("nan"), "n": int(len(x))}


def severity_bin(v: float) -> str:
    v = float(v)
    if v <= SEV_CUT_LOW:
        return "low"
    if v <= SEV_CUT_HIGH:
        return "medium"
    return "high"


def read_csv_any(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    df = pd.read_csv(p, dtype=str, encoding="utf-8-sig").fillna("")
    df.columns = [c.strip() for c in df.columns]
    return df


def resolve_default_paths() -> Dict[str, Path]:
    run_dir = Path(RUN_A_DIR)
    ckpt = Path(RUN_A_CHECKPOINT) if RUN_A_CHECKPOINT else run_dir / "best_model.pt"
    tr = Path(SPLIT_TRAIN_CSV) if SPLIT_TRAIN_CSV else run_dir / "split_train.csv"
    va = Path(SPLIT_VAL_CSV) if SPLIT_VAL_CSV else run_dir / "split_val.csv"
    te = Path(SPLIT_TEST_CSV) if SPLIT_TEST_CSV else run_dir / "split_test.csv"
    if OUTPUT_ROOT:
        out = Path(OUTPUT_ROOT) / f"{DIAGNOSTIC_OUTPUT_PREFIX}_{time.strftime('%Y%m%d_%H%M%S')}"
    else:
        out = run_dir / f"phase1_diagnostics_{time.strftime('%Y%m%d_%H%M%S')}"
    return {"run_dir": run_dir, "checkpoint": ckpt, "train": tr, "val": va, "test": te, "out": out}


def make_key_df(df: pd.DataFrame) -> pd.Series:
    if "visit_id" in df.columns:
        return df["visit_id"].astype(str)
    if "patient_group_id" in df.columns and "visit_yyyymmdd" in df.columns:
        return df["patient_group_id"].astype(str) + "__" + df["visit_yyyymmdd"].astype(str)
    if "patient_code" in df.columns and "visit_yyyymmdd" in df.columns:
        return df["patient_code"].astype(str) + "__" + df["visit_yyyymmdd"].astype(str)
    return pd.Series([str(i) for i in range(len(df))], index=df.index)


# =============================================================================
# Component handling and MASI regional contributions
# =============================================================================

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

        best = sorted(scores, key=key, reverse=True)[0] if scores else None
        if best is None or best["n"] == 0:
            df[canon] = np.nan
            mapping[canon] = ""
            diag[canon] = {"chosen": "", "candidates": scores}
        else:
            src = best["col"]
            df[canon] = pd.to_numeric(df[src], errors="coerce")
            mapping[canon] = src
            diag[canon] = {"chosen": src, "chosen_kind": best["kind"], "chosen_stats": best, "candidates": scores}

    for c in COMP_CANON:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df, mapping, diag


def add_regional_contributions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in COMP_CANON:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["contrib_forehead"] = 0.3 * df["AF"]  * (df["DF"]  + df["HF"])
    df["contrib_right_malar"] = 0.3 * df["ARM"] * (df["DRM"] + df["HRM"])
    df["contrib_left_malar"] = 0.3 * df["ALM"] * (df["DLM"] + df["HLM"])
    df["contrib_chin"] = 0.1 * df["AC"]  * (df["DC"]  + df["HC"])
    df["reconstructed_total"] = (
        df["contrib_forehead"] + df["contrib_right_malar"] +
        df["contrib_left_malar"] + df["contrib_chin"]
    )
    return df


# =============================================================================
# Paths, view detection and image transforms
# =============================================================================

def resolve_image_path(p: str, image_root: Path) -> Optional[Path]:
    p = "" if p is None else str(p).strip()
    if not p:
        return None
    pp = Path(p)
    if pp.is_absolute():
        return pp
    return image_root / pp


def get_img_cols(df: pd.DataFrame) -> List[str]:
    cols = [c.strip() for c in df.columns]
    out = []
    for a, b in [("img_path_1", "img_path1"), ("img_path_2", "img_path2"), ("img_path_3", "img_path3")]:
        if a in cols:
            out.append(a)
        elif b in cols:
            out.append(b)
        else:
            out.append("")
    return out


def detect_plane(path_or_text: str, fallback_index: int) -> str:
    s = str(path_or_text)
    if "正面" in s or "front" in s.lower() or "frontal" in s.lower():
        return "front"
    if "右侧" in s or "right" in s.lower():
        return "right"
    if "左侧" in s or "left" in s.lower():
        return "left"
    # Fallback assumption only if plane text is unavailable.
    return ["front", "right", "left"][min(max(fallback_index, 0), 2)]


def add_view_counts(df: pd.DataFrame, image_root: Path) -> pd.DataFrame:
    df = df.copy()
    img_cols = get_img_cols(df)
    counts = []
    for _, r in df.iterrows():
        n = 0
        for c in img_cols:
            if not c:
                continue
            p = resolve_image_path(r.get(c, ""), image_root)
            if p is not None and p.exists():
                n += 1
        counts.append(n)
    df["n_views_present"] = counts
    return df


def build_transforms_for_backbone(backbone: str, image_size: int):
    tmp = timm.create_model(backbone, pretrained=PRETRAINED, num_classes=0)
    cfg = timm.data.resolve_model_data_config(tmp)
    mean = cfg.get("mean", (0.485, 0.456, 0.406))
    std  = cfg.get("std",  (0.229, 0.224, 0.225))
    del tmp
    val_tf = transforms.Compose([
        transforms.Resize(int(image_size * 1.1)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return val_tf, list(mean), list(std)


# =============================================================================
# Dataset and model matching Run A
# =============================================================================

class Melasma3ViewDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_root: str, image_size: int, tf, total_col: str = TOTAL_COL):
        self.df = df.reset_index(drop=True)
        self.image_root = Path(image_root)
        self.image_size = int(image_size)
        self.tf = tf
        self.total_col = total_col
        self.img_cols = get_img_cols(self.df)

    def _blank_pil(self):
        arr = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        return Image.fromarray(arr)

    def _load_pil_or_blank(self, path: Optional[Path]):
        if path is None or (not Path(path).exists()):
            return self._blank_pil(), 0.0
        try:
            img = Image.open(path).convert("RGB")
            return img, 1.0
        except Exception:
            return self._blank_pil(), 0.0

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        imgs = []
        masks = []
        paths = []
        planes = []
        for idx, c in enumerate(self.img_cols):
            p = resolve_image_path(r.get(c, "") if c else "", self.image_root)
            img, m = self._load_pil_or_blank(p)
            imgs.append(self.tf(img))
            masks.append(m)
            paths.append(str(p) if p is not None else "")
            planes.append(detect_plane(str(p), idx))
        x = torch.stack(imgs, dim=0)
        vm = torch.tensor(masks, dtype=torch.float32)
        y = torch.tensor([float(r[self.total_col])], dtype=torch.float32)
        group = str(r.get(GROUP_COL, r.get("patient_code", "")))
        vid = str(r.get("visit_id", r.get("visit_yyyymmdd", str(i))))
        return x, vm, y, group, vid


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


def load_model(checkpoint_path: Path, device: torch.device) -> TotalOnlyModel:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    model = TotalOnlyModel(BACKBONE, pretrained=PRETRAINED).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get("model", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print("[WARN] load_state_dict strict=False")
        print("[WARN] missing keys:", missing)
        print("[WARN] unexpected keys:", unexpected)
    model.eval()
    return model


# =============================================================================
# Evaluation
# =============================================================================

@torch.no_grad()
def evaluate_split(model: nn.Module, df: pd.DataFrame, split_name: str, tf, device: torch.device, out_dir: Path) -> pd.DataFrame:
    ds = Melasma3ViewDataset(df, IMAGE_ROOT, IMAGE_SIZE, tf=tf, total_col=TOTAL_COL)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"))
    y_true, y_pred, groups, vids = [], [], [], []
    views_present = []
    for x, vm, y, g, vid in dl:
        x = x.to(device, non_blocking=True)
        vm = vm.to(device, non_blocking=True)
        pred = model(x, vm)
        y_true.extend(y.squeeze(1).cpu().numpy().astype(float).tolist())
        y_pred.extend(pred.squeeze(1).detach().cpu().numpy().astype(float).tolist())
        groups.extend(g)
        vids.extend(vid)
        views_present.extend(vm.sum(dim=1).detach().cpu().numpy().astype(float).tolist())
    res = df.copy().reset_index(drop=True)
    res["split"] = split_name
    res["y_true_total"] = np.asarray(y_true, dtype=float)
    res["y_pred_total_direct"] = np.asarray(y_pred, dtype=float)
    res["residual_direct"] = res["y_pred_total_direct"] - res["y_true_total"]
    res["abs_error_direct"] = np.abs(res["residual_direct"])
    res["pred_severity_bin"] = res["y_pred_total_direct"].map(severity_bin)
    res["true_severity_bin"] = res["y_true_total"].map(severity_bin)
    res["views_present_eval"] = views_present
    res.to_csv(out_dir / f"predictions_{split_name}.csv", index=False, encoding="utf-8-sig")
    return res


def compute_metric_summary(preds: Dict[str, pd.DataFrame], out_dir: Path) -> Dict[str, Any]:
    summary = {}
    rows = []
    sev_rows = []
    for split, df in preds.items():
        y = df["y_true_total"].to_numpy(dtype=float)
        p = df["y_pred_total_direct"].to_numpy(dtype=float)
        met = {
            "split": split,
            "n": int(len(df)),
            "mae": mae_np(y, p),
            "rmse": rmse_np(y, p),
            "pearson": pearsonr_np(y, p),
            "pred_std": float(np.std(p)) if len(p) else float("nan"),
            "pred_min": float(np.min(p)) if len(p) else float("nan"),
            "pred_max": float(np.max(p)) if len(p) else float("nan"),
            "true_min": float(np.min(y)) if len(y) else float("nan"),
            "true_max": float(np.max(y)) if len(y) else float("nan"),
            "high_true_n": int((y > SEV_CUT_HIGH).sum()),
            "high_pred_n": int((p > SEV_CUT_HIGH).sum()),
        }
        summary[split] = met
        rows.append(met)
        for sev in ["low", "medium", "high"]:
            sub = df[df["true_severity_bin"] == sev]
            yy = sub["y_true_total"].to_numpy(dtype=float)
            pp = sub["y_pred_total_direct"].to_numpy(dtype=float)
            sev_rows.append({
                "split": split, "sev": sev, "n": int(len(sub)),
                "mean_true": float(np.mean(yy)) if len(yy) else float("nan"),
                "mean_pred": float(np.mean(pp)) if len(pp) else float("nan"),
                "bias_pred_minus_true": float(np.mean(pp - yy)) if len(yy) else float("nan"),
                "mae": mae_np(yy, pp), "rmse": rmse_np(yy, pp),
            })
    pd.DataFrame(rows).to_csv(out_dir / "phase1_prediction_metrics_overall.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(sev_rows).to_csv(out_dir / "phase1_prediction_metrics_by_severity.csv", index=False, encoding="utf-8-sig")
    (out_dir / "phase1_prediction_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def save_prediction_plots(test_pred: pd.DataFrame, out_dir: Path) -> None:
    y = test_pred["y_true_total"].to_numpy(dtype=float)
    p = test_pred["y_pred_total_direct"].to_numpy(dtype=float)
    resid = p - y
    plt.figure(figsize=(7, 7), facecolor="white")
    plt.scatter(y, p, s=25, alpha=0.65)
    mn = float(min(np.min(y), np.min(p)))
    mx = float(max(np.max(y), np.max(p)))
    plt.plot([mn, mx], [mn, mx], linestyle="--")
    plt.xlabel("True MASI_total_mean")
    plt.ylabel("Predicted MASI_total_mean")
    plt.tight_layout()
    plt.savefig(out_dir / "test_scatter_true_vs_pred.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()

    plt.figure(figsize=(8, 5), facecolor="white")
    plt.scatter(y, resid, s=25, alpha=0.65)
    plt.axhline(0, linestyle="--")
    plt.xlabel("True MASI_total_mean")
    plt.ylabel("Residual (Pred - True)")
    plt.tight_layout()
    plt.savefig(out_dir / "test_residuals_vs_true.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()


# =============================================================================
# Phase 0 audits
# =============================================================================

def phase0_audit(manifest_path: str, splits: Dict[str, pd.DataFrame], out_dir: Path) -> Dict[str, Any]:
    audit: Dict[str, Any] = {}
    all_split = pd.concat([df.assign(_split=name) for name, df in splits.items()], axis=0, ignore_index=True)
    all_split_key = make_key_df(all_split)

    # patient overlap
    overlap = {}
    for a in splits:
        for b in splits:
            if a >= b:
                continue
            if GROUP_COL in splits[a].columns and GROUP_COL in splits[b].columns:
                sa = set(splits[a][GROUP_COL].astype(str))
                sb = set(splits[b][GROUP_COL].astype(str))
                overlap[f"{a}_{b}"] = sorted(sa & sb)
    audit["patient_overlap_counts"] = {k: len(v) for k, v in overlap.items()}
    (out_dir / "phase0_patient_overlap_details.json").write_text(json.dumps(overlap, indent=2, ensure_ascii=False), encoding="utf-8")

    # split counts
    split_counts = {}
    for name, df in splits.items():
        split_counts[name] = {
            "visits": int(len(df)),
            "patients": int(df[GROUP_COL].nunique()) if GROUP_COL in df.columns else None,
            "masi_gt20_visits": int((pd.to_numeric(df[TOTAL_COL], errors="coerce") > SEV_CUT_HIGH).sum()) if TOTAL_COL in df.columns else None,
            "n_views_present_min": int(pd.to_numeric(df.get("n_views_present", pd.Series([])), errors="coerce").min()) if "n_views_present" in df.columns and len(df) else None,
        }
    audit["split_counts"] = split_counts

    if manifest_path:
        mp = Path(manifest_path)
        if mp.exists():
            man = read_csv_any(str(mp))
            man_key = make_key_df(man)
            split_key_set = set(all_split_key.astype(str))
            man_key_set = set(man_key.astype(str))
            missing_split_rows = all_split[~all_split_key.astype(str).isin(man_key_set)].copy()
            extra_manifest_rows = man[~man_key.astype(str).isin(split_key_set)].copy()
            missing_split_rows.to_csv(out_dir / "phase0_split_rows_missing_from_manifest.csv", index=False, encoding="utf-8-sig")
            extra_manifest_rows.to_csv(out_dir / "phase0_manifest_rows_not_in_splits.csv", index=False, encoding="utf-8-sig")
            audit["manifest_path"] = str(mp)
            audit["manifest_rows"] = int(len(man))
            audit["split_rows_total"] = int(len(all_split))
            audit["split_rows_missing_from_manifest"] = int(len(missing_split_rows))
            audit["manifest_rows_not_in_splits"] = int(len(extra_manifest_rows))
        else:
            audit["manifest_path"] = str(mp)
            audit["manifest_error"] = "manifest path does not exist"
    else:
        audit["manifest_path"] = ""
        audit["manifest_note"] = "No canonical manifest path supplied. Audit used split files only."

    (out_dir / "phase0_manifest_split_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit


# =============================================================================
# ROI template boxes and masking
# =============================================================================

# Coordinates are proportional x1,y1,x2,y2. They are a pilot template only.
ROI_BOXES = {
    "front": {
        "forehead":    (0.25, 0.06, 0.75, 0.28),
        "right_malar": (0.10, 0.30, 0.45, 0.62),  # patient's right side in frontal view may be image-left
        "left_malar":  (0.55, 0.30, 0.90, 0.62),
        "chin":        (0.33, 0.65, 0.67, 0.90),
    },
    "right": {
        "forehead":    (0.20, 0.06, 0.75, 0.28),
        "right_malar": (0.25, 0.28, 0.82, 0.65),
        "chin":        (0.25, 0.65, 0.80, 0.90),
    },
    "left": {
        "forehead":    (0.25, 0.06, 0.80, 0.28),
        "left_malar":  (0.18, 0.28, 0.75, 0.65),
        "chin":        (0.20, 0.65, 0.75, 0.90),
    },
}


def box_to_pixels(box, w: int, h: int) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return int(x1*w), int(y1*h), int(x2*w), int(y2*h)


def mask_roi(img: Image.Image, plane: str, region: str, mode: str = ROI_MASK_MODE) -> Image.Image:
    if plane not in ROI_BOXES or region not in ROI_BOXES[plane]:
        return img.copy()
    im = img.convert("RGB").copy()
    w, h = im.size
    x1, y1, x2, y2 = box_to_pixels(ROI_BOXES[plane][region], w, h)
    arr = np.array(im)
    if x2 <= x1 or y2 <= y1:
        return im
    if mode == "zero":
        arr[y1:y2, x1:x2, :] = 0
        return Image.fromarray(arr)
    if mode == "mean_fill":
        mean_val = np.mean(arr.reshape(-1, 3), axis=0).astype(np.uint8)
        arr[y1:y2, x1:x2, :] = mean_val
        return Image.fromarray(arr)
    if mode == "blur":
        from PIL import ImageFilter
        blurred = im.filter(ImageFilter.GaussianBlur(radius=max(6, int(min(w, h) * 0.03))))
        im.paste(blurred.crop((x1, y1, x2, y2)), (x1, y1))
        return im
    raise ValueError(f"Unknown mask mode: {mode}")


def draw_roi_overlay(row: pd.Series, image_root: Path, out_path: Path) -> None:
    img_cols = get_img_cols(pd.DataFrame([row]))
    panels = []
    for idx, c in enumerate(img_cols):
        p = resolve_image_path(row.get(c, "") if c else "", image_root)
        if p is not None and p.exists():
            try:
                img = Image.open(p).convert("RGB")
            except Exception:
                img = Image.new("RGB", (320, 320), (0, 0, 0))
        else:
            img = Image.new("RGB", (320, 320), (0, 0, 0))
        img = img.resize((320, 320))
        plane = detect_plane(str(p), idx)
        d = ImageDraw.Draw(img)
        for region, box in ROI_BOXES.get(plane, {}).items():
            x1, y1, x2, y2 = box_to_pixels(box, 320, 320)
            d.rectangle([x1, y1, x2, y2], outline=(255, 255, 255), width=2)
            d.text((x1+3, y1+3), f"{plane}:{region}", fill=(255, 255, 255))
        panels.append(img)
    canvas = Image.new("RGB", (320*3, 320), (0, 0, 0))
    for i, im in enumerate(panels):
        canvas.paste(im, (i*320, 0))
    canvas.save(out_path)


def predict_row_with_optional_mask(model, row: pd.Series, tf, device, image_root: Path, mask_region: Optional[str] = None) -> float:
    img_cols = get_img_cols(pd.DataFrame([row]))
    imgs, ms = [], []
    for idx, c in enumerate(img_cols):
        p = resolve_image_path(row.get(c, "") if c else "", image_root)
        if p is not None and p.exists():
            try:
                img = Image.open(p).convert("RGB")
                m = 1.0
            except Exception:
                img = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (0, 0, 0))
                m = 0.0
        else:
            img = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (0, 0, 0))
            m = 0.0
        plane = detect_plane(str(p), idx)
        if mask_region is not None:
            img = mask_roi(img, plane, mask_region, mode=ROI_MASK_MODE)
        imgs.append(tf(img))
        ms.append(m)
    x = torch.stack(imgs, dim=0).unsqueeze(0).to(device)
    vm = torch.tensor(ms, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model(x, vm)
    return float(pred.squeeze().detach().cpu().item())


def run_roi_ablation(model, df: pd.DataFrame, tf, device, out_dir: Path, split_name: str) -> Dict[str, Any]:
    image_root = Path(IMAGE_ROOT)
    roi_dir = out_dir / "roi_ablation"
    roi_dir.mkdir(parents=True, exist_ok=True)
    df = df.copy().reset_index(drop=True)
    if MAX_ROI_CASES and MAX_ROI_CASES > 0:
        # include high-MASI and high-error cases first if prediction columns exist
        if "abs_error_direct" in df.columns:
            df = df.sort_values(["y_true_total", "abs_error_direct"], ascending=[False, False]).head(MAX_ROI_CASES).copy()
        else:
            df = df.head(MAX_ROI_CASES).copy()
    rows = []
    for i, r in df.iterrows():
        vid = str(r.get("visit_id", r.get("visit_yyyymmdd", i)))
        group = str(r.get(GROUP_COL, ""))
        y_true = safe_float(r.get(TOTAL_COL, r.get("y_true_total", np.nan)))
        baseline = predict_row_with_optional_mask(model, r, tf, device, image_root, mask_region=None)
        if i < 10:
            draw_roi_overlay(r, image_root, roi_dir / f"roi_overlay_{i:03d}_{vid}.png".replace("/", "_"))
        for region in REGIONS:
            masked = predict_row_with_optional_mask(model, r, tf, device, image_root, mask_region=region)
            contrib = safe_float(r.get(f"contrib_{region}", np.nan))
            rows.append({
                "split": split_name,
                "row_index": int(i),
                "visit_id": vid,
                "patient_group_id": group,
                "region": region,
                "y_true_total": y_true,
                "baseline_pred": baseline,
                "masked_pred": masked,
                "drop_pred_minus_masked": baseline - masked,
                "true_regional_contribution": contrib,
                "mask_mode": ROI_MASK_MODE,
            })
    out = pd.DataFrame(rows)
    out.to_csv(roi_dir / "roi_ablation_results.csv", index=False, encoding="utf-8-sig")

    faith_all = spearman_corr(out["drop_pred_minus_masked"], out["true_regional_contribution"])
    region_stats = []
    for region in REGIONS:
        sub = out[out["region"] == region]
        sc = spearman_corr(sub["drop_pred_minus_masked"], sub["true_regional_contribution"])
        region_stats.append({"region": region, **sc,
                             "mean_drop": float(sub["drop_pred_minus_masked"].mean()) if len(sub) else float("nan"),
                             "mean_true_contrib": float(sub["true_regional_contribution"].mean()) if len(sub) else float("nan")})
    pd.DataFrame(region_stats).to_csv(roi_dir / "roi_faithfulness_by_region.csv", index=False, encoding="utf-8-sig")

    summary = {"overall_roi_faithfulness_spearman": faith_all, "n_rows": int(len(out)), "split": split_name, "mask_mode": ROI_MASK_MODE}
    (roi_dir / "roi_faithfulness_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # plot
    plt.figure(figsize=(7, 5), facecolor="white")
    plt.scatter(out["true_regional_contribution"], out["drop_pred_minus_masked"], s=25, alpha=0.65)
    plt.xlabel("True regional MASI contribution")
    plt.ylabel("Prediction drop after region masking")
    plt.tight_layout()
    plt.savefig(roi_dir / "roi_faithfulness_scatter.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    return summary


# =============================================================================
# GradCAM
# =============================================================================

class GradCAMHelper:
    def __init__(self, model: TotalOnlyModel, target_layer_name: str = ""):
        self.model = model
        self.target_layer_name = target_layer_name
        self.activations = None
        self.gradients = None
        self.handle_fwd = None
        self.handle_bwd = None
        self.actual_layer_name = ""
        self.target_layer = None

    def _find_layer_by_name(self, name: str):
        for n, m in self.model.backbone.model.named_modules():
            if n == name:
                return n, m
        return None, None

    def _auto_find_last_spatial_layer(self, device: torch.device):
        candidates = []
        hooks = []
        def make_hook(n):
            def hook(module, inp, out):
                if isinstance(out, torch.Tensor) and out.ndim == 4 and out.shape[-1] > 1 and out.shape[-2] > 1:
                    candidates.append((n, module, tuple(out.shape)))
            return hook
        for n, m in self.model.backbone.model.named_modules():
            hooks.append(m.register_forward_hook(make_hook(n)))
        self.model.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
            _ = self.model.backbone.model(dummy)
        for h in hooks:
            h.remove()
        if not candidates:
            raise RuntimeError("Could not auto-detect a spatial layer for GradCAM. Set TARGET_LAYER_NAME manually.")
        # Last spatial tensor in execution order.
        n, m, shp = candidates[-1]
        print(f"[GradCAM] Auto-selected target layer: {n}, output shape={shp}")
        return n, m

    def register(self, device: torch.device):
        if self.target_layer_name:
            n, m = self._find_layer_by_name(self.target_layer_name)
            if m is None:
                raise ValueError(f"TARGET_LAYER_NAME not found: {self.target_layer_name}")
            self.actual_layer_name = n
            self.target_layer = m
        else:
            n, m = self._auto_find_last_spatial_layer(device)
            self.actual_layer_name = n
            self.target_layer = m

        def fwd_hook(module, inp, out):
            self.activations = out

        def bwd_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        self.handle_fwd = self.target_layer.register_forward_hook(fwd_hook)
        self.handle_bwd = self.target_layer.register_full_backward_hook(bwd_hook)

    def close(self):
        if self.handle_fwd is not None:
            self.handle_fwd.remove()
        if self.handle_bwd is not None:
            self.handle_bwd.remove()

    def cam_for_visit(self, x: torch.Tensor, vm: torch.Tensor) -> Tuple[np.ndarray, float]:
        self.model.zero_grad(set_to_none=True)
        pred = self.model(x, vm)
        target = pred.squeeze()
        target.backward()
        act = self.activations
        grad = self.gradients
        if act is None or grad is None:
            raise RuntimeError("GradCAM activations/gradients missing.")
        # act/grad shape should be [B*V, C, h, w]
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = (weights * act).sum(dim=1)
        cam = torch.relu(cam)
        cam_np = cam.detach().cpu().numpy()
        # normalize each view
        normed = []
        for c in cam_np:
            c = c.astype(np.float32)
            if np.max(c) > np.min(c):
                c = (c - np.min(c)) / (np.max(c) - np.min(c) + 1e-8)
            else:
                c = np.zeros_like(c)
            normed.append(c)
        return np.stack(normed, axis=0), float(pred.squeeze().detach().cpu().item())


def resize_heatmap_to_image(cam: np.ndarray, size: Tuple[int, int]) -> Image.Image:
    c = np.uint8(np.clip(cam, 0, 1) * 255)
    return Image.fromarray(c).resize(size, resample=Image.BILINEAR)


def overlay_heatmap(img: Image.Image, heat: Image.Image, alpha: float = 0.45) -> Image.Image:
    img = img.convert("RGB")
    heat_arr = np.array(heat)
    # simple red/yellow heatmap without requiring cv2
    rgba = np.zeros((heat_arr.shape[0], heat_arr.shape[1], 3), dtype=np.uint8)
    rgba[..., 0] = heat_arr
    rgba[..., 1] = (heat_arr * 0.35).astype(np.uint8)
    overlay = Image.fromarray(rgba).convert("RGB")
    return Image.blend(img, overlay, alpha=alpha)


def roi_attribution_scores(cam: np.ndarray, plane: str) -> Dict[str, float]:
    h, w = cam.shape
    scores = {}
    for region, box in ROI_BOXES.get(plane, {}).items():
        x1, y1, x2, y2 = box_to_pixels(box, w, h)
        if x2 > x1 and y2 > y1:
            scores[region] = float(np.mean(cam[y1:y2, x1:x2]))
    return scores


def run_gradcam(model: TotalOnlyModel, pred_test: pd.DataFrame, tf, device: torch.device, out_dir: Path) -> Dict[str, Any]:
    grad_dir = out_dir / "gradcam"
    grad_dir.mkdir(parents=True, exist_ok=True)
    image_root = Path(IMAGE_ROOT)

    # select cases: high-MASI misses, high errors, and a few typical cases
    df = pred_test.copy().reset_index(drop=True)
    high = df[df["y_true_total"] > SEV_CUT_HIGH].copy()
    high = high.sort_values("abs_error_direct", ascending=False)
    rest = df.sort_values("abs_error_direct", ascending=False)
    selected = pd.concat([high, rest], axis=0).drop_duplicates(subset=["visit_id"] if "visit_id" in df.columns else None).head(MAX_GRADCAM_CASES)
    selected.to_csv(grad_dir / "gradcam_selected_cases.csv", index=False, encoding="utf-8-sig")

    helper = GradCAMHelper(model, TARGET_LAYER_NAME)
    helper.register(device)

    rows = []
    try:
        img_cols = get_img_cols(df)
        for j, (_, r) in enumerate(selected.iterrows()):
            imgs_pil, tensors, masks, paths, planes = [], [], [], [], []
            for idx, c in enumerate(img_cols):
                p = resolve_image_path(r.get(c, "") if c else "", image_root)
                if p is not None and p.exists():
                    try:
                        img = Image.open(p).convert("RGB")
                        m = 1.0
                    except Exception:
                        img = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (0, 0, 0))
                        m = 0.0
                else:
                    img = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (0, 0, 0))
                    m = 0.0
                plane = detect_plane(str(p), idx)
                imgs_pil.append(img)
                tensors.append(tf(img))
                masks.append(m)
                paths.append(str(p) if p is not None else "")
                planes.append(plane)
            x = torch.stack(tensors, dim=0).unsqueeze(0).to(device)
            vm = torch.tensor(masks, dtype=torch.float32).unsqueeze(0).to(device)
            cams, pred = helper.cam_for_visit(x, vm)
            vid = str(r.get("visit_id", r.get("visit_yyyymmdd", j)))
            group = str(r.get(GROUP_COL, ""))
            for v in range(min(3, cams.shape[0])):
                img = imgs_pil[v].resize((IMAGE_SIZE, IMAGE_SIZE))
                heat = resize_heatmap_to_image(cams[v], img.size)
                if SAVE_GRADCAM_OVERLAYS:
                    over = overlay_heatmap(img, heat)
                    over.save(grad_dir / f"gradcam_{j:03d}_{vid}_view{v}_{planes[v]}.png".replace("/", "_"))
                scores = roi_attribution_scores(np.array(heat).astype(float) / 255.0, planes[v])
                for region, score in scores.items():
                    rows.append({
                        "case_index": int(j), "visit_id": vid, "patient_group_id": group,
                        "view_index": int(v), "plane": planes[v], "region": region,
                        "roi_attribution_mean": score,
                        "y_true_total": float(r["y_true_total"]),
                        "y_pred_total_direct": pred,
                        "abs_error_direct": float(r["abs_error_direct"]),
                        "target_layer": helper.actual_layer_name,
                        "image_path": paths[v],
                    })
    finally:
        helper.close()

    attr = pd.DataFrame(rows)
    attr.to_csv(grad_dir / "gradcam_roi_attribution_scores.csv", index=False, encoding="utf-8-sig")

    # Cross-view consistency for same region in same case where >=2 views have that region
    consistency_rows = []
    if len(attr):
        for (vid, region), sub in attr.groupby(["visit_id", "region"]):
            if len(sub) >= 2:
                vals = sub["roi_attribution_mean"].to_numpy(dtype=float)
                consistency_rows.append({
                    "visit_id": vid,
                    "region": region,
                    "n_views": int(len(sub)),
                    "mean_attr": float(np.mean(vals)),
                    "std_attr": float(np.std(vals)),
                    "cv_attr": float(np.std(vals) / (np.mean(vals) + 1e-8)),
                    "planes": ";".join(sub["plane"].astype(str).tolist()),
                })
    cons = pd.DataFrame(consistency_rows)
    cons.to_csv(grad_dir / "gradcam_cross_view_consistency.csv", index=False, encoding="utf-8-sig")
    summary = {
        "target_layer": helper.actual_layer_name,
        "n_cases": int(len(selected)),
        "n_roi_attr_rows": int(len(attr)),
        "n_cross_view_rows": int(len(cons)),
        "mean_cross_view_cv": float(cons["cv_attr"].mean()) if len(cons) else float("nan"),
    }
    (grad_dir / "gradcam_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


# =============================================================================
# Label-noise audit and longitudinal viability
# =============================================================================

def run_label_noise_audit(preds: Dict[str, pd.DataFrame], out_dir: Path) -> Dict[str, Any]:
    noise_dir = out_dir / "label_noise"
    noise_dir.mkdir(parents=True, exist_ok=True)
    allp = pd.concat(preds.values(), axis=0, ignore_index=True)
    summary = {}
    if "MASI_total_std" not in allp.columns:
        summary["status"] = "MASI_total_std not available"
        (noise_dir / "label_noise_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    allp["MASI_total_std_num"] = pd.to_numeric(allp["MASI_total_std"], errors="coerce")
    allp["abs_error_direct"] = pd.to_numeric(allp["abs_error_direct"], errors="coerce")
    allp.to_csv(noise_dir / "label_noise_prediction_table.csv", index=False, encoding="utf-8-sig")
    sc_all = spearman_corr(allp["MASI_total_std_num"], allp["abs_error_direct"])
    summary["abs_error_vs_MASI_total_std_spearman_all"] = sc_all
    split_rows = []
    for split, sub in allp.groupby("split"):
        sc = spearman_corr(sub["MASI_total_std_num"], sub["abs_error_direct"])
        split_rows.append({"split": split, **sc,
                           "mean_std": float(sub["MASI_total_std_num"].mean()),
                           "mean_abs_error": float(sub["abs_error_direct"].mean())})
    pd.DataFrame(split_rows).to_csv(noise_dir / "label_noise_by_split.csv", index=False, encoding="utf-8-sig")

    plt.figure(figsize=(7, 5), facecolor="white")
    plt.scatter(allp["MASI_total_std_num"], allp["abs_error_direct"], s=25, alpha=0.65)
    plt.xlabel("MASI_total_std")
    plt.ylabel("Absolute prediction error")
    plt.tight_layout()
    plt.savefig(noise_dir / "abs_error_vs_MASI_total_std.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    (noise_dir / "label_noise_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def parse_visit_date(row: pd.Series) -> pd.Timestamp:
    for c in ["visit_yyyymmdd", "visit_date", "date"]:
        if c in row.index:
            s = str(row.get(c, ""))
            if s:
                try:
                    return pd.to_datetime(s, errors="coerce")
                except Exception:
                    pass
    # Try extracting 8-digit date from visit_id
    s = str(row.get("visit_id", ""))
    import re
    m = re.search(r"(20\d{6})", s)
    if m:
        return pd.to_datetime(m.group(1), format="%Y%m%d", errors="coerce")
    return pd.NaT


def run_longitudinal_viability(splits: Dict[str, pd.DataFrame], out_dir: Path) -> Dict[str, Any]:
    long_dir = out_dir / "longitudinal_viability"
    long_dir.mkdir(parents=True, exist_ok=True)
    all_df = pd.concat([df.assign(split=name) for name, df in splits.items()], axis=0, ignore_index=True)
    if GROUP_COL not in all_df.columns:
        summary = {"status": f"Group column {GROUP_COL} not available"}
        (long_dir / "longitudinal_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    all_df["visit_date_parsed"] = all_df.apply(parse_visit_date, axis=1)
    all_df[TOTAL_COL] = pd.to_numeric(all_df[TOTAL_COL], errors="coerce")
    pair_rows = []
    for g, sub in all_df.groupby(GROUP_COL):
        sub = sub.dropna(subset=["visit_date_parsed", TOTAL_COL]).sort_values("visit_date_parsed")
        if len(sub) < 2:
            continue
        for i in range(len(sub) - 1):
            r1 = sub.iloc[i]
            r2 = sub.iloc[i+1]
            y1 = float(r1[TOTAL_COL])
            y2 = float(r2[TOTAL_COL])
            delta = y2 - y1
            pair_rows.append({
                "patient_group_id": str(g),
                "visit1": str(r1.get("visit_id", r1.get("visit_yyyymmdd", ""))),
                "visit2": str(r2.get("visit_id", r2.get("visit_yyyymmdd", ""))),
                "date1": str(r1["visit_date_parsed"].date()),
                "date2": str(r2["visit_date_parsed"].date()),
                "days_between": int((r2["visit_date_parsed"] - r1["visit_date_parsed"]).days),
                "MASI1": y1, "MASI2": y2,
                "delta_MASI": delta,
                "abs_delta_MASI": abs(delta),
                "crosses_gt20": bool((y1 <= SEV_CUT_HIGH and y2 > SEV_CUT_HIGH) or (y1 > SEV_CUT_HIGH and y2 <= SEV_CUT_HIGH)),
                "direction_5": "improved" if delta <= -5 else ("worsened" if delta >= 5 else "stable"),
                "direction_8": "improved" if delta <= -8 else ("worsened" if delta >= 8 else "stable"),
                "direction_10": "improved" if delta <= -10 else ("worsened" if delta >= 10 else "stable"),
            })
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(long_dir / "longitudinal_adjacent_pairs.csv", index=False, encoding="utf-8-sig")
    summary = {
        "patients_total": int(all_df[GROUP_COL].nunique()),
        "patients_with_2plus_visits": int((all_df.groupby(GROUP_COL).size() >= 2).sum()),
        "adjacent_pairs": int(len(pairs)),
        "pairs_abs_delta_ge5": int((pairs["abs_delta_MASI"] >= 5).sum()) if len(pairs) else 0,
        "pairs_abs_delta_ge8": int((pairs["abs_delta_MASI"] >= 8).sum()) if len(pairs) else 0,
        "pairs_abs_delta_ge10": int((pairs["abs_delta_MASI"] >= 10).sum()) if len(pairs) else 0,
        "pairs_crossing_MASI_gt20": int(pairs["crosses_gt20"].sum()) if len(pairs) else 0,
        "run_L_viable_by_ge5_pairs": bool(len(pairs) and (pairs["abs_delta_MASI"] >= 5).sum() >= 15),
    }
    (long_dir / "longitudinal_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


# =============================================================================
# Decision gate
# =============================================================================

def build_decision_gate(pred_summary: Dict[str, Any], roi_summary: Dict[str, Any], noise_summary: Dict[str, Any], long_summary: Dict[str, Any], grad_summary: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    rho = roi_summary.get("overall_roi_faithfulness_spearman", {}).get("rho", float("nan"))
    test = pred_summary.get("test", {})
    high_n = test.get("high_true_n", 0)
    pred_max = test.get("pred_max", float("nan"))
    pred_std = test.get("pred_std", float("nan"))

    if np.isfinite(rho) and rho >= 0.4:
        roi_decision = "ROI faithfulness is plausible; if high-MASI misses persist, prioritise Run D."
        next_primary = "Run D candidate"
    elif np.isfinite(rho) and rho < 0.2:
        roi_decision = "ROI faithfulness is weak; prioritise Run E or improve anatomical grounding."
        next_primary = "Run E candidate"
    else:
        roi_decision = "ROI faithfulness is ambiguous; D and E should only be compared on the same canonical setup."
        next_primary = "D/E comparison candidate"

    severe_tail_flag = bool(high_n and np.isfinite(pred_max) and pred_max <= SEV_CUT_HIGH)
    compression_flag = bool(np.isfinite(pred_std) and pred_std < 2.0)
    l_viable = bool(long_summary.get("pairs_abs_delta_ge5", 0) >= 15)

    gate = {
        "roi_faithfulness_rho": rho,
        "roi_decision": roi_decision,
        "primary_next_model_path": next_primary,
        "test_high_true_n": high_n,
        "test_pred_max": pred_max,
        "test_pred_std": pred_std,
        "severe_tail_flag_pred_max_not_high": severe_tail_flag,
        "prediction_compression_flag_pred_std_lt2": compression_flag,
        "label_noise_summary": noise_summary,
        "gradcam_summary": grad_summary,
        "longitudinal_summary": long_summary,
        "run_L_viability": "viable_as_secondary_track" if l_viable else "defer_or_descriptive_only",
        "recommended_statement": (
            "Use this as Phase 1 diagnostic evidence, not final clinical validation. "
            "If ROI faithfulness is good but high-MASI predictions remain low, proceed to severity-aware Run D. "
            "If ROI faithfulness is poor, proceed to region-guided Run E."
        ),
    }
    (out_dir / "phase1_decision_gate_summary.json").write_text(json.dumps(gate, indent=2, ensure_ascii=False), encoding="utf-8")
    return gate


# =============================================================================
# Main
# =============================================================================

def main():
    set_seed(SEED)
    paths = resolve_default_paths()
    out_dir = paths["out"]
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[PATHS]", json.dumps({k: str(v) for k, v in paths.items()}, indent=2), flush=True)

    image_root = Path(IMAGE_ROOT)
    if not image_root.exists():
        raise FileNotFoundError(f"IMAGE_ROOT not found: {image_root}")

    # Load splits
    df_train = read_csv_any(str(paths["train"]))
    df_val = read_csv_any(str(paths["val"]))
    df_test = read_csv_any(str(paths["test"]))

    global GROUP_COL
    if GROUP_COL not in df_train.columns:
        for alt in ["patient_group_id", "patient_code", "patient_no", "patient_id", "patient_global_id"]:
            if alt in df_train.columns:
                GROUP_COL = alt
                break
    if GROUP_COL not in df_train.columns:
        raise ValueError("No valid patient/group column found in split files.")

    # Numeric and components
    splits = {"train": df_train, "val": df_val, "test": df_test}
    comp_maps = {}
    comp_diags = {}
    for name in list(splits.keys()):
        df = splits[name].copy()
        if TOTAL_COL not in df.columns:
            raise ValueError(f"{name} split missing {TOTAL_COL}")
        df[TOTAL_COL] = pd.to_numeric(df[TOTAL_COL], errors="coerce")
        df = df.dropna(subset=[TOTAL_COL]).copy()
        df = add_view_counts(df, image_root)
        if MIN_VIEWS > 0:
            df = df[df["n_views_present"] >= MIN_VIEWS].copy()
        df, cmap, cdiag = select_component_sources(df)
        df = add_regional_contributions(df)
        splits[name] = df
        comp_maps[name] = cmap
        comp_diags[name] = cdiag

    (out_dir / "component_source_maps.json").write_text(json.dumps(comp_maps, indent=2, ensure_ascii=False), encoding="utf-8")

    # Phase 0 audit
    phase0 = phase0_audit(CANONICAL_MANIFEST_CSV, splits, out_dir)
    print("[PHASE0]", json.dumps(phase0, indent=2, ensure_ascii=False), flush=True)

    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[DEVICE]", device, flush=True)
    model = load_model(paths["checkpoint"], device)
    tf, mean, std = build_transforms_for_backbone(BACKBONE, IMAGE_SIZE)
    (out_dir / "diagnostic_config.json").write_text(json.dumps({
        "run_tag": RUN_TAG,
        "run_a_dir": str(paths["run_dir"]),
        "checkpoint": str(paths["checkpoint"]),
        "image_root": IMAGE_ROOT,
        "canonical_manifest_csv": CANONICAL_MANIFEST_CSV,
        "backbone": BACKBONE,
        "image_size": IMAGE_SIZE,
        "mean": mean,
        "std": std,
        "roi_mask_mode": ROI_MASK_MODE,
        "target_layer_name_requested": TARGET_LAYER_NAME,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    # Prediction audit
    pred_train = evaluate_split(model, splits["train"], "train", tf, device, out_dir)
    pred_val = evaluate_split(model, splits["val"], "val", tf, device, out_dir)
    pred_test = evaluate_split(model, splits["test"], "test", tf, device, out_dir)
    preds = {"train": pred_train, "val": pred_val, "test": pred_test}
    pred_summary = compute_metric_summary(preds, out_dir)
    save_prediction_plots(pred_test, out_dir)

    # GradCAM
    grad_summary = run_gradcam(model, pred_test, tf, device, out_dir)

    # ROI ablation on selected split. Use prediction dataframe so errors are included.
    roi_source = {"train": pred_train, "val": pred_val, "test": pred_test}.get(RUN_ROI_ON_SPLIT, pred_test)
    # Ensure contribution columns are present in prediction df
    for region in REGIONS:
        col = f"contrib_{region}"
        if col not in roi_source.columns and col in splits[RUN_ROI_ON_SPLIT].columns:
            roi_source[col] = splits[RUN_ROI_ON_SPLIT][col].values[:len(roi_source)]
    roi_summary = run_roi_ablation(model, roi_source, tf, device, out_dir, RUN_ROI_ON_SPLIT)

    # Label noise and longitudinal audits
    noise_summary = run_label_noise_audit(preds, out_dir)
    long_summary = run_longitudinal_viability(splits, out_dir)

    # Decision gate
    gate = build_decision_gate(pred_summary, roi_summary, noise_summary, long_summary, grad_summary, out_dir)
    print("[DECISION GATE]", json.dumps(gate, indent=2, ensure_ascii=False), flush=True)
    print("[DONE] Phase 1 diagnostics saved to:", out_dir, flush=True)


if __name__ == "__main__":
    main()
