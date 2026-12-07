# Sanitised historical scientific/deposition script.
# Local paths and identifiers were redacted for public deposition.
# Exact numerical reproduction requires the restricted institutional archive.

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared utilities for Piece 3: D-lite global tail-aware control.

This module intentionally keeps the implementation close to the Run A global
three-view architecture, while adding the D-lite protocol elements:
  - patient-level severity-balanced sampling;
  - reliability-moderated regression weights;
  - cost-sensitive high-MASI risk head support;
  - tail-aware metrics and checkpoint helpers;
  - non-shuffled evaluation/prediction export utilities.
"""

from __future__ import annotations

import json
import math
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler, DataLoader
from torchvision import transforms

try:
    import timm
    import timm.data
except ModuleNotFoundError as exc:  # pragma: no cover - environment check
    raise RuntimeError(
        "timm is required in the same environment used to run D-lite. "
        "Install with: python3 -m pip install --user -U timm safetensors huggingface_hub"
    ) from exc


# -----------------------------------------------------------------------------
# Constants and simple utilities
# -----------------------------------------------------------------------------

SEV_CUT_LOW = 10.0
SEV_CUT_HIGH = 20.0

DEFAULT_IMG_COLS = ["img_path_1", "img_path_2", "img_path_3"]
ALT_IMG_COLS = [("img_path_1", "img_path1"), ("img_path_2", "img_path2"), ("img_path_3", "img_path3")]


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))


def safe_tag(s: str) -> str:
    s = (s or "").strip()
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in s) or "run"


def severity_bin(v: float) -> str:
    v = float(v)
    if v <= SEV_CUT_LOW:
        return "low"
    if v <= SEV_CUT_HIGH:
        return "medium"
    return "high"


def safe_float(x: Any, default: float = float("nan")) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except Exception:
        return default


def read_json(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(obj: Any, path: str | Path) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def read_csv_any(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"CSV not found: {p}")
    df = pd.read_csv(p, dtype=str, encoding="utf-8-sig").fillna("")
    df.columns = [c.strip() for c in df.columns]
    return df


def resolve_path(p: str, image_root: str | Path) -> Optional[Path]:
    p = "" if p is None else str(p).strip()
    if not p:
        return None
    pp = Path(p)
    if pp.is_absolute():
        return pp
    return Path(image_root) / pp


def get_img_cols(df: pd.DataFrame) -> List[str]:
    cols = set(c.strip() for c in df.columns)
    out: List[str] = []
    for canonical, alt in ALT_IMG_COLS:
        if canonical in cols:
            out.append(canonical)
        elif alt in cols:
            out.append(alt)
        else:
            out.append("")
    return out


def add_view_counts(df: pd.DataFrame, image_root: str | Path) -> pd.DataFrame:
    df = df.copy()
    img_cols = get_img_cols(df)
    counts: List[int] = []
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


def ensure_numeric_targets(df: pd.DataFrame, total_col: str = "MASI_total_mean") -> pd.DataFrame:
    df = df.copy()
    if total_col not in df.columns:
        raise ValueError(f"Missing required target column: {total_col}")
    df[total_col] = pd.to_numeric(df[total_col], errors="coerce")
    df = df.dropna(subset=[total_col]).copy()
    if "MASI_total_std" in df.columns:
        df["MASI_total_std"] = pd.to_numeric(df["MASI_total_std"], errors="coerce")
    return df


def load_fixed_splits(config: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    split_dir = Path(config["paths"]["split_dir"])
    image_root = Path(config["paths"]["image_root"])
    total_col = config["data"].get("total_col", "MASI_total_mean")
    min_views = int(config["data"].get("min_views", 1))

    train = ensure_numeric_targets(read_csv_any(split_dir / "split_train.csv"), total_col)
    val = ensure_numeric_targets(read_csv_any(split_dir / "split_val.csv"), total_col)
    test = ensure_numeric_targets(read_csv_any(split_dir / "split_test.csv"), total_col)

    group_col = infer_group_col(train, config["data"].get("group_col", "patient_group_id"))
    config["data"]["group_col"] = group_col

    # Patient-disjointness check.
    groups = {
        "train": set(train[group_col].astype(str)),
        "val": set(val[group_col].astype(str)),
        "test": set(test[group_col].astype(str)),
    }
    overlap = {
        "train_val": sorted(groups["train"] & groups["val"]),
        "train_test": sorted(groups["train"] & groups["test"]),
        "val_test": sorted(groups["val"] & groups["test"]),
    }
    if any(len(v) for v in overlap.values()):
        raise ValueError(f"Split files are not patient-disjoint: { {k: len(v) for k, v in overlap.items()} }")

    train = add_view_counts(train, image_root)
    val = add_view_counts(val, image_root)
    test = add_view_counts(test, image_root)
    if min_views > 0:
        train = train[train["n_views_present"] >= min_views].copy()
        val = val[val["n_views_present"] >= min_views].copy()
        test = test[test["n_views_present"] >= min_views].copy()
    if len(train) == 0 or len(val) == 0 or len(test) == 0:
        raise RuntimeError("A split became empty after MIN_VIEWS filtering.")
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def infer_group_col(df: pd.DataFrame, preferred: str = "patient_group_id") -> str:
    if preferred in df.columns:
        return preferred
    for alt in ["patient_group_id", "patient_code", "patient_no", "patient_id", "patient_global_id"]:
        if alt in df.columns:
            return alt
    raise ValueError("No patient/group column found in split files.")


def copy_split_files(config: Dict[str, Any], out_dir: Path) -> None:
    split_dir = Path(config["paths"]["split_dir"])
    for name in ["split_train.csv", "split_val.csv", "split_test.csv"]:
        src = split_dir / name
        if src.exists():
            shutil.copy2(src, out_dir / name)


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------


def mae_np(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if len(y_true) == 0:
        return float("nan")
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse_np(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if len(y_true) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def pearsonr_np(x: Sequence[float], y: Sequence[float], eps: float = 1e-12) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        return float("nan")
    x = x - x.mean()
    y = y - y.mean()
    denom = float(np.sqrt((x * x).sum()) * np.sqrt((y * y).sum()))
    if denom <= eps:
        return 0.0
    return float((x * y).sum() / denom)


def calibration_slope_intercept(y_true: Sequence[float], y_pred: Sequence[float]) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if len(y_true) < 2 or np.std(y_pred) < 1e-12:
        return {"calibration_slope_true_on_pred": float("nan"), "calibration_intercept_true_on_pred": float("nan")}
    slope, intercept = np.polyfit(y_pred, y_true, 1)
    return {"calibration_slope_true_on_pred": float(slope), "calibration_intercept_true_on_pred": float(intercept)}


def tail_mask_from_y(y_true: Sequence[float], gt_threshold: float = 15.0) -> Tuple[np.ndarray, str]:
    y = np.asarray(y_true, dtype=np.float64)
    if len(y) == 0:
        return np.zeros(0, dtype=bool), "empty"
    mask_gt = y > float(gt_threshold)
    q75 = float(np.quantile(y, 0.75))
    mask_q = y >= q75
    if mask_gt.sum() >= mask_q.sum():
        return mask_gt, f"MASI > {gt_threshold:g}"
    return mask_q, f"upper quartile (MASI >= {q75:.3f})"


def classification_counts(y_true_bin: np.ndarray, y_score_bin: np.ndarray) -> Dict[str, int]:
    y_true_bin = np.asarray(y_true_bin).astype(bool)
    y_score_bin = np.asarray(y_score_bin).astype(bool)
    tp = int(np.sum(y_true_bin & y_score_bin))
    fp = int(np.sum(~y_true_bin & y_score_bin))
    tn = int(np.sum(~y_true_bin & ~y_score_bin))
    fn = int(np.sum(y_true_bin & ~y_score_bin))
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def rates_from_counts(c: Dict[str, int]) -> Dict[str, float]:
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    sens = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    ppv = tp / max(1, tp + fp)
    npv = tn / max(1, tn + fn)
    return {"sensitivity": float(sens), "specificity": float(spec), "ppv": float(ppv), "npv": float(npv)}


def simple_auroc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(y)) < 2:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    # Tie correction: assign average ranks within ties.
    vals, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    for k, cnt in enumerate(counts):
        if cnt > 1:
            idx = np.where(inv == k)[0]
            ranks[idx] = ranks[idx].mean()
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    rank_sum_pos = float(ranks[y == 1].sum())
    auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / max(1, n_pos * n_neg)
    return float(auc)


def simple_average_precision(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(y_score, dtype=np.float64)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-s)
    y_sorted = y[order]
    tp_cum = np.cumsum(y_sorted == 1)
    fp_cum = np.cumsum(y_sorted == 0)
    precision = tp_cum / np.maximum(1, tp_cum + fp_cum)
    ap = float((precision * (y_sorted == 1)).sum() / max(1, y.sum()))
    return ap


def select_threshold_by_fbeta(y_true: Sequence[int], y_prob: Sequence[float], beta: float = 2.0) -> Dict[str, float]:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_prob, dtype=np.float64)
    if len(y) == 0:
        return {"threshold": 0.5, "f_beta": float("nan")}
    candidates = np.unique(np.concatenate([np.linspace(0.05, 0.95, 19), p]))
    best: Dict[str, float] = {"threshold": 0.5, "f_beta": -1.0, "sensitivity": 0.0, "specificity": 0.0, "ppv": 0.0}
    beta2 = beta * beta
    for t in candidates:
        c = classification_counts(y == 1, p >= t)
        r = rates_from_counts(c)
        prec = r["ppv"]
        rec = r["sensitivity"]
        f = (1 + beta2) * prec * rec / max(1e-12, beta2 * prec + rec)
        # Tie-break: higher recall, then specificity, then lower threshold.
        cand = {"threshold": float(t), "f_beta": float(f), **r, **{k: float(v) for k, v in c.items()}}
        if (
            cand["f_beta"] > best["f_beta"] + 1e-12
            or (abs(cand["f_beta"] - best["f_beta"]) <= 1e-12 and cand["sensitivity"] > best.get("sensitivity", 0.0) + 1e-12)
            or (abs(cand["f_beta"] - best["f_beta"]) <= 1e-12 and abs(cand["sensitivity"] - best.get("sensitivity", 0.0)) <= 1e-12 and cand["specificity"] > best.get("specificity", 0.0) + 1e-12)
        ):
            best = cand
    return best


def regression_metrics(y_true: Sequence[float], y_pred: Sequence[float], prefix: str = "") -> Dict[str, float]:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    out: Dict[str, float] = {
        f"{prefix}mae": mae_np(y, p),
        f"{prefix}rmse": rmse_np(y, p),
        f"{prefix}pearson": pearsonr_np(y, p),
        f"{prefix}pred_std": float(np.std(p)) if len(p) else float("nan"),
        f"{prefix}pred_min": float(np.min(p)) if len(p) else float("nan"),
        f"{prefix}pred_max": float(np.max(p)) if len(p) else float("nan"),
        f"{prefix}true_min": float(np.min(y)) if len(y) else float("nan"),
        f"{prefix}true_max": float(np.max(y)) if len(y) else float("nan"),
        f"{prefix}high_true_n": int(np.sum(y > SEV_CUT_HIGH)) if len(y) else 0,
        f"{prefix}high_pred_n_gt20": int(np.sum(p > SEV_CUT_HIGH)) if len(p) else 0,
    }
    tail_mask, tail_desc = tail_mask_from_y(y, gt_threshold=15.0)
    out[f"{prefix}tail_mae"] = mae_np(y[tail_mask], p[tail_mask]) if tail_mask.sum() else float("nan")
    out[f"{prefix}tail_n"] = int(tail_mask.sum())
    # Store as plain string only in non-prefixed row outputs; callers may add separately.
    true_high = y > SEV_CUT_HIGH
    for thr in [18.0, 20.0]:
        c = classification_counts(true_high, p > thr)
        r = rates_from_counts(c)
        out[f"{prefix}reg_gt{int(thr)}_sensitivity_high20"] = r["sensitivity"]
        out[f"{prefix}reg_gt{int(thr)}_specificity_high20"] = r["specificity"]
        out[f"{prefix}reg_gt{int(thr)}_ppv_high20"] = r["ppv"]
        out[f"{prefix}reg_gt{int(thr)}_false_high_count"] = c["fp"]
        out[f"{prefix}reg_gt{int(thr)}_false_low_severe_count"] = c["fn"]
    out.update(calibration_slope_intercept(y, p))
    return out


def risk_metrics(y_true: Sequence[float], risk_prob: Sequence[float], threshold: Optional[float] = None) -> Dict[str, float]:
    y = (np.asarray(y_true, dtype=np.float64) > SEV_CUT_HIGH).astype(int)
    p = np.asarray(risk_prob, dtype=np.float64)
    out: Dict[str, float] = {
        "risk_auroc": simple_auroc(y, p),
        "risk_auprc": simple_average_precision(y, p),
        "risk_positive_n": int(y.sum()),
        "risk_negative_n": int(len(y) - y.sum()),
    }
    if threshold is None:
        sel = select_threshold_by_fbeta(y, p, beta=2.0)
        threshold = float(sel["threshold"])
        out["risk_threshold_source"] = 1.0  # 1 means selected on this split/validation.
        out["risk_threshold_f2"] = float(sel.get("f_beta", float("nan")))
    else:
        out["risk_threshold_source"] = 0.0  # 0 means externally supplied.
        out["risk_threshold_f2"] = float("nan")
    c = classification_counts(y == 1, p >= threshold)
    r = rates_from_counts(c)
    out.update({f"risk_{k}": float(v) for k, v in r.items()})
    out.update({f"risk_{k}": int(v) for k, v in c.items()})
    out["risk_threshold"] = float(threshold)
    return out


def severity_metrics_df(y_true: Sequence[float], y_pred: Sequence[float]) -> pd.DataFrame:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    bins = np.array([severity_bin(v) for v in y], dtype=object)
    rows: List[Dict[str, Any]] = []
    for sev in ["low", "medium", "high"]:
        mask = bins == sev
        yy = y[mask]
        pp = p[mask]
        rows.append({
            "sev": sev,
            "n": int(mask.sum()),
            "mean_true": float(np.mean(yy)) if len(yy) else float("nan"),
            "mean_pred": float(np.mean(pp)) if len(pp) else float("nan"),
            "bias_pred_minus_true": float(np.mean(pp - yy)) if len(yy) else float("nan"),
            "mae": mae_np(yy, pp),
            "rmse": rmse_np(yy, pp),
        })
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Dataset and sampler
# -----------------------------------------------------------------------------


class Melasma3ViewDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_root: str | Path, image_size: int, tf, total_col: str = "MASI_total_mean"):
        self.df = df.reset_index(drop=True)
        self.image_root = Path(image_root)
        self.image_size = int(image_size)
        self.tf = tf
        self.total_col = total_col
        self.img_cols = get_img_cols(self.df)
        if not any(self.img_cols):
            raise ValueError("No image path columns found.")

    def __len__(self) -> int:
        return len(self.df)

    def _blank_pil(self) -> Image.Image:
        return Image.fromarray(np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8))

    def _load_pil_or_blank(self, p: Optional[Path]) -> Tuple[Image.Image, float]:
        if p is None or not Path(p).exists():
            return self._blank_pil(), 0.0
        try:
            return Image.open(p).convert("RGB"), 1.0
        except Exception:
            return self._blank_pil(), 0.0

    def __getitem__(self, idx: int):
        row = self.df.iloc[int(idx)]
        imgs: List[torch.Tensor] = []
        masks: List[float] = []
        for c in self.img_cols:
            p = resolve_path(row.get(c, "") if c else "", self.image_root)
            im, m = self._load_pil_or_blank(p)
            imgs.append(self.tf(im))
            masks.append(m)
        x = torch.stack(imgs, dim=0)
        vm = torch.tensor(masks, dtype=torch.float32)
        y = torch.tensor([float(row[self.total_col])], dtype=torch.float32)
        std = safe_float(row.get("MASI_total_std", np.nan), default=np.nan)
        y_std = torch.tensor([0.0 if not np.isfinite(std) else std], dtype=torch.float32)
        std_mask = torch.tensor([1.0 if np.isfinite(std) else 0.0], dtype=torch.float32)
        y_high20 = torch.tensor([1.0 if float(row[self.total_col]) > SEV_CUT_HIGH else 0.0], dtype=torch.float32)
        group = str(row.get("patient_group_id", row.get("patient_code", "")))
        vid = str(row.get("visit_id", row.get("visit_yyyymmdd", str(idx))))
        return x, vm, y, y_std, std_mask, y_high20, group, vid


class PatientSeverityBalancedSampler(Sampler[int]):
    """Samples severity bin -> patient -> visit, with replacement.

    This avoids the visit-level oversampling bug where multi-visit patients dominate.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        group_col: str,
        total_col: str,
        epoch_length: Optional[int] = None,
        bin_probabilities: Optional[Dict[str, float]] = None,
        seed: int = 42,
    ):
        self.df = df.reset_index(drop=True)
        self.group_col = group_col
        self.total_col = total_col
        self.epoch_length = int(epoch_length or len(self.df))
        self.rng = np.random.RandomState(int(seed))
        bin_probabilities = bin_probabilities or {"low": 1/3, "medium": 1/3, "high": 1/3}
        self.bin_probabilities = {k: float(v) for k, v in bin_probabilities.items()}
        self.patient_to_indices: Dict[str, List[int]] = {}
        self.bin_to_patients: Dict[str, List[str]] = {"low": [], "medium": [], "high": []}

        for g, sub in self.df.groupby(self.group_col, dropna=False):
            gid = str(g)
            idxs = sub.index.astype(int).tolist()
            self.patient_to_indices[gid] = idxs
            patient_max = float(pd.to_numeric(sub[self.total_col], errors="coerce").max())
            self.bin_to_patients[severity_bin(patient_max)].append(gid)

        self.available_bins = [b for b in ["low", "medium", "high"] if self.bin_to_patients[b]]
        probs = np.array([self.bin_probabilities.get(b, 0.0) for b in self.available_bins], dtype=np.float64)
        if probs.sum() <= 0:
            probs = np.ones(len(self.available_bins), dtype=np.float64)
        self.available_probs = probs / probs.sum()
        self.last_sampled_bins: List[str] = []
        self.last_sampled_patients: List[str] = []

    def __len__(self) -> int:
        return self.epoch_length

    def __iter__(self) -> Iterator[int]:
        indices: List[int] = []
        bins: List[str] = []
        patients: List[str] = []
        for _ in range(self.epoch_length):
            b = str(self.rng.choice(self.available_bins, p=self.available_probs))
            p = str(self.rng.choice(self.bin_to_patients[b]))
            idx = int(self.rng.choice(self.patient_to_indices[p]))
            indices.append(idx)
            bins.append(b)
            patients.append(p)
        self.last_sampled_bins = bins
        self.last_sampled_patients = patients
        return iter(indices)

    def last_epoch_summary(self) -> Dict[str, Any]:
        bins = pd.Series(self.last_sampled_bins, dtype=object)
        patients = pd.Series(self.last_sampled_patients, dtype=object)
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


# -----------------------------------------------------------------------------
# Transforms and model
# -----------------------------------------------------------------------------


def build_transforms_for_backbone(backbone: str, image_size: int, pretrained: bool = True, use_hflip: bool = False):
    tmp = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
    cfg = timm.data.resolve_model_data_config(tmp)
    mean = cfg.get("mean", (0.485, 0.456, 0.406))
    std = cfg.get("std", (0.229, 0.224, 0.225))
    del tmp
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.90, 1.0), ratio=(0.95, 1.05)),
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
    return train_tf, val_tf, list(mean), list(std)


class ConvNeXtV2Feature(nn.Module):
    def __init__(self, name: str, pretrained: bool = True):
        super().__init__()
        self.model = timm.create_model(str(name), pretrained=bool(pretrained), num_classes=0, global_pool="avg")
        self.feat_dim = getattr(self.model, "num_features", None)
        if self.feat_dim is None:
            with torch.no_grad():
                out = self.model(torch.zeros(1, 3, 224, 224))
                self.feat_dim = int(out.shape[-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class DLiteGlobalModel(nn.Module):
    def __init__(self, backbone: str, pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        self.backbone = ConvNeXtV2Feature(backbone, pretrained=pretrained)
        feat_dim = int(self.backbone.feat_dim)
        self.head_total = nn.Sequential(
            nn.Linear(feat_dim, 512), nn.ReLU(inplace=True), nn.Dropout(float(dropout)), nn.Linear(512, 1)
        )
        self.head_high20 = nn.Sequential(
            nn.Linear(feat_dim, 256), nn.ReLU(inplace=True), nn.Dropout(float(dropout)), nn.Linear(256, 1)
        )

    def forward(self, x: torch.Tensor, vm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [B, V, C, H, W]; vm: [B, V]
        B, V, C, H, W = x.shape
        feats = self.backbone(x.view(B * V, C, H, W)).view(B, V, -1)
        m = vm.unsqueeze(-1)
        fused = (feats * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        masi = F.softplus(self.head_total(fused))
        risk_logit = self.head_high20(fused)
        return masi, risk_logit


# -----------------------------------------------------------------------------
# Training/evaluation helpers
# -----------------------------------------------------------------------------


def compute_reliability_median(train_df: pd.DataFrame, s0: float = 4.0) -> float:
    if "MASI_total_std" not in train_df.columns:
        return 1.0
    std = pd.to_numeric(train_df["MASI_total_std"], errors="coerce").to_numpy(dtype=float)
    raw = 1.0 / (std ** 2 + float(s0) ** 2)
    raw = raw[np.isfinite(raw)]
    if len(raw) == 0:
        return 1.0
    return float(np.median(raw))


def regression_weights(
    y: torch.Tensor,
    y_std: torch.Tensor,
    std_mask: torch.Tensor,
    reliability_median: float,
    config: Dict[str, Any],
) -> torch.Tensor:
    loss_cfg = config["loss"]
    y = y.detach()
    sev_w = torch.ones_like(y)
    sev_w = torch.where(y > SEV_CUT_LOW, torch.full_like(sev_w, float(loss_cfg["severity_weights"].get("medium", 1.5))), sev_w)
    sev_w = torch.where(y > SEV_CUT_HIGH, torch.full_like(sev_w, float(loss_cfg["severity_weights"].get("high", 3.0))), sev_w)
    # low is implicit; allow override for completeness
    sev_w = torch.where(y <= SEV_CUT_LOW, torch.full_like(sev_w, float(loss_cfg["severity_weights"].get("low", 1.0))), sev_w)

    s0 = float(loss_cfg.get("reliability_s0", 4.0))
    raw = 1.0 / (y_std ** 2 + s0 ** 2)
    rel = raw / max(1e-12, float(reliability_median))
    rel = torch.where(std_mask > 0.5, rel, torch.ones_like(rel))
    rel_clip = loss_cfg.get("reliability_clip", [0.5, 1.5])
    rel = rel.clamp(min=float(rel_clip[0]), max=float(rel_clip[1]))
    final = sev_w * rel
    fw_clip = loss_cfg.get("final_weight_clip", [0.5, 6.0])
    return final.clamp(min=float(fw_clip[0]), max=float(fw_clip[1]))


@torch.no_grad()
def evaluate_model(model: nn.Module, loader, device: torch.device, amp_enabled: bool = True, ac_dtype=torch.float16) -> Dict[str, Any]:
    model.eval()
    ys: List[float] = []
    ps: List[float] = []
    logits: List[float] = []
    groups: List[str] = []
    vids: List[str] = []
    views: List[float] = []
    for x, vm, y, _ystd, _stdmask, _yh, g, vid in loader:
        x = x.to(device, non_blocking=True)
        vm = vm.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=ac_dtype, enabled=(device.type == "cuda" and amp_enabled)):
            pred, logit = model(x, vm)
        ys.extend(y.squeeze(1).detach().cpu().numpy().astype(float).tolist())
        ps.extend(pred.squeeze(1).detach().float().cpu().numpy().astype(float).tolist())
        logits.extend(logit.squeeze(1).detach().float().cpu().numpy().astype(float).tolist())
        groups.extend([str(v) for v in g])
        vids.extend([str(v) for v in vid])
        views.extend(vm.sum(dim=1).detach().cpu().numpy().astype(float).tolist())
    y_arr = np.asarray(ys, dtype=np.float64)
    p_arr = np.asarray(ps, dtype=np.float64)
    logit_arr = np.asarray(logits, dtype=np.float64)
    prob = 1.0 / (1.0 + np.exp(-logit_arr))
    return {
        "y_true": y_arr,
        "y_pred": p_arr,
        "risk_logit": logit_arr,
        "risk_prob": prob,
        "group": np.asarray(groups, dtype=object),
        "visit_id": np.asarray(vids, dtype=object),
        "views_present": np.asarray(views, dtype=np.float64),
    }


def summarise_outputs(out: Dict[str, Any], risk_threshold: Optional[float] = None) -> Dict[str, Any]:
    y = out["y_true"]
    p = out["y_pred"]
    prob = out["risk_prob"]
    summary: Dict[str, Any] = regression_metrics(y, p)
    mask, tail_desc = tail_mask_from_y(y, gt_threshold=15.0)
    summary["tail_definition_actual"] = tail_desc
    summary.update(risk_metrics(y, prob, threshold=risk_threshold))
    score = summary["rmse"] + 0.3 * summary["tail_mae"]
    summary["checkpoint_score_rmse_plus_0p3_tail_mae"] = float(score)
    return summary


def save_predictions(df: pd.DataFrame, out: Dict[str, Any], path: str | Path, risk_threshold: float) -> None:
    res = df.copy().reset_index(drop=True)
    res["y_true_total"] = out["y_true"]
    res["y_pred_total_direct"] = out["y_pred"]
    res["residual_direct"] = res["y_pred_total_direct"] - res["y_true_total"]
    res["risk_logit_high20"] = out["risk_logit"]
    res["risk_prob_high20"] = out["risk_prob"]
    res["risk_pred_high20"] = (res["risk_prob_high20"] >= float(risk_threshold)).astype(int)
    res["reg_pred_gt18"] = (res["y_pred_total_direct"] > 18.0).astype(int)
    res["reg_pred_gt20"] = (res["y_pred_total_direct"] > 20.0).astype(int)
    res["true_high20"] = (res["y_true_total"] > SEV_CUT_HIGH).astype(int)
    res["abs_error_direct"] = np.abs(res["residual_direct"])
    res.to_csv(path, index=False, encoding="utf-8-sig")


def save_metric_tables(split_outputs: Dict[str, Dict[str, Any]], out_dir: Path, val_risk_threshold: float) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for split, out in split_outputs.items():
        summ = summarise_outputs(out, risk_threshold=val_risk_threshold)
        rows.append({"split": split, "n": int(len(out["y_true"])), **summ})
        severity_metrics_df(out["y_true"], out["y_pred"]).to_csv(out_dir / f"severity_metrics_{split}.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame([risk_metrics(out["y_true"], out["risk_prob"], threshold=val_risk_threshold)]).to_csv(out_dir / f"risk_metrics_{split}.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame([calibration_slope_intercept(out["y_true"], out["y_pred"])]).to_csv(out_dir / f"calibration_metrics_{split}.csv", index=False, encoding="utf-8-sig")
    overall = pd.DataFrame(rows)
    overall.to_csv(out_dir / "prediction_metrics_overall.csv", index=False, encoding="utf-8-sig")
    return overall


# -----------------------------------------------------------------------------
# Plot and case-panel helpers
# -----------------------------------------------------------------------------


def plot_training_curves(history: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def _plot(cols: List[str], filename: str, ylabel: str) -> None:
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


def plot_scatter_residual_hist(y_true: Sequence[float], y_pred: Sequence[float], out_dir: Path, prefix: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    resid = p - y
    if len(y) == 0:
        return
    plt.figure(figsize=(7, 7), facecolor="white")
    plt.scatter(y, p, s=24, alpha=0.65)
    mn = float(min(y.min(), p.min()))
    mx = float(max(y.max(), p.max()))
    plt.plot([mn, mx], [mn, mx], linestyle="--")
    plt.xlabel("True MASI_total_mean")
    plt.ylabel("Predicted MASI_total_mean")
    plt.tight_layout()
    plt.savefig(out_dir / f"{prefix}_scatter.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()

    plt.figure(figsize=(8, 5), facecolor="white")
    plt.scatter(y, resid, s=24, alpha=0.65)
    plt.axhline(0, linestyle="--")
    plt.xlabel("True MASI_total_mean")
    plt.ylabel("Residual (pred - true)")
    plt.tight_layout()
    plt.savefig(out_dir / f"{prefix}_residuals.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()

    plt.figure(figsize=(8, 5), facecolor="white")
    plt.hist(p, bins=20)
    plt.xlabel("Predicted MASI_total_mean")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_dir / f"{prefix}_prediction_histogram.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


def make_case_panels(pred_csv: str | Path, image_root: str | Path, out_dir: str | Path, split_name: str, max_cases: int = 20) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(pred_csv, encoding="utf-8-sig")
    if len(df) == 0:
        return
    img_cols = get_img_cols(df)
    # Severe true cases first, then false highs, then high errors.
    severe = df[df.get("true_high20", 0) == 1].copy()
    false_high = df[(df.get("true_high20", 0) == 0) & ((df.get("reg_pred_gt18", 0) == 1) | (df.get("risk_pred_high20", 0) == 1))].copy()
    high_error = df.sort_values("abs_error_direct", ascending=False).head(max_cases).copy()
    groups = [("severe_true", severe), ("false_high", false_high), ("high_error", high_error)]

    def load_thumb(path_value: str, size: int = 220) -> Image.Image:
        p = resolve_path(path_value, image_root)
        if p is None or not p.exists():
            return Image.new("RGB", (size, size), (0, 0, 0))
        try:
            return Image.open(p).convert("RGB").resize((size, size))
        except Exception:
            return Image.new("RGB", (size, size), (0, 0, 0))

    for group_name, sub in groups:
        if len(sub) == 0:
            continue
        sub = sub.head(max_cases)
        gdir = out_dir / f"{split_name}_{group_name}_panels"
        gdir.mkdir(parents=True, exist_ok=True)
        for rank, (_, row) in enumerate(sub.iterrows(), start=1):
            thumbs = [load_thumb(row.get(c, "")) if c else Image.new("RGB", (220, 220), (0, 0, 0)) for c in img_cols]
            text_h = 90
            canvas = Image.new("RGB", (220 * 3, 220 + text_h), (255, 255, 255))
            for i, im in enumerate(thumbs):
                canvas.paste(im, (i * 220, 0))
            draw = ImageDraw.Draw(canvas)
            label = (
                f"{split_name} {group_name} rank={rank}\n"
                f"visit={row.get('visit_id', '')} patient={row.get('patient_group_id', '')}\n"
                f"true={safe_float(row.get('y_true_total')):.2f} pred={safe_float(row.get('y_pred_total_direct')):.2f} "
                f"risk={safe_float(row.get('risk_prob_high20')):.3f} err={safe_float(row.get('abs_error_direct')):.2f}"
            )
            draw.text((6, 224), label, fill=(0, 0, 0))
            fname = f"{rank:02d}_{str(row.get('visit_id', rank)).replace('/', '_')}.png"
            canvas.save(gdir / fname)


def make_patient_split_report(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, group_col: str, total_col: str) -> Dict[str, Any]:
    def stats(df: pd.DataFrame) -> Dict[str, Any]:
        y = pd.to_numeric(df[total_col], errors="coerce")
        return {
            "patients": int(df[group_col].nunique()),
            "visits": int(len(df)),
            "severe_visits_masi_gt20": int((y > SEV_CUT_HIGH).sum()),
            "masi_min": float(y.min()),
            "masi_max": float(y.max()),
            "masi_mean": float(y.mean()),
            "n_views_present_min": int(df["n_views_present"].min()) if "n_views_present" in df.columns else None,
            "n_views_present_max": int(df["n_views_present"].max()) if "n_views_present" in df.columns else None,
        }
    all_df = pd.concat([train, val, test], axis=0, ignore_index=True)
    pt = build_patient_severity_table(all_df, group_col, total_col)
    return {
        "train": stats(train),
        "val": stats(val),
        "test": stats(test),
        "patient_severity_bins": pt["severity_bin"].value_counts().to_dict(),
        "cutoffs": {"low": SEV_CUT_LOW, "high": SEV_CUT_HIGH},
    }


# =============================================================================
# USER-EDITABLE DEFAULT CONFIGURATION
# =============================================================================
# Upload this single file to HPC, edit these paths if needed, then run:
#   python3 R202_D_lite_global_tailaware_seed42_SINGLE_SCRIPT.py
# Optional overrides:
#   python3 R202_D_lite_global_tailaware_seed42_SINGLE_SCRIPT.py --seed 43
#   python3 R202_D_lite_global_tailaware_seed42_SINGLE_SCRIPT.py --split-dir /path/to/checkpoint_1_clean_361

import argparse
import time

DEFAULT_CONFIG = {'run': {'run_tag': 'R202_D_lite_global_tailaware_seed42',
         'seed': 42,
         'document_reference': 'Piece 2 - D-lite Detailed Instruction Document',
         'protocol_status': 'locked unless amended before training'},
 'paths': {'image_root': '<REDACTED_LOCAL_IMAGE_PATH>',
           'output_root': '<REDACTED_HPC_OUTPUT_PATH>',
           'split_dir': '<REDACTED_HPC_SCRIPT_PATH>'},
 'data': {'group_col': 'patient_group_id',
          'total_col': 'MASI_total_mean',
          'std_col': 'MASI_total_std',
          'min_views': 3,
          'high_masi_threshold': 20.0,
          'ceiling_prediction_threshold': 18.0,
          'strict_canonical_split': True,
          'canonical_expected_counts': {'train': {'patients': 93, 'visits': 261, 'masi_gt20_visits': 13},
                                        'val': {'patients': 20, 'visits': 61, 'masi_gt20_visits': 4},
                                        'test': {'patients': 19, 'visits': 39, 'masi_gt20_visits': 3}}},
 'model': {'architecture': 'global_three_view_late_fusion_with_high20_risk_head',
           'backbone': 'convnextv2_base.fcmae',
           'pretrained': True,
           'image_size': 320,
           'dropout': 0.2},
 'sampler': {'type': 'patient_level_severity_balanced',
             'bin_probabilities': {'low': 0.3333333, 'medium': 0.3333333, 'high': 0.3333333},
             'epoch_length': None},
 'loss': {'regression': 'weighted_huber',
          'huber_beta': 1.0,
          'severity_weights': {'low': 1.0, 'medium': 1.5, 'high': 3.0},
          'reliability_s0': 4.0,
          'reliability_clip': [0.5, 1.5],
          'final_weight_clip': [0.5, 6.0],
          'risk_loss': 'BCEWithLogitsLoss',
          'high20_pos_weight': 5.0,
          'lambda_risk': 0.3},
 'checkpointing': {'primary_score': 'val_rmse + 0.3 * val_tail_mae',
                   'tail_definition': 'MASI > 15 or upper-quartile validation MASI, whichever gives larger evaluable '
                                      'subset',
                   'lambda_tail': 0.3,
                   'selected_for_test': 'best_composite',
                   'save': ['best_rmse', 'best_tail_mae', 'best_composite', 'best_high_recall', 'last'],
                   'guardrails_to_report': ['val_pred_max',
                                            'val_pred_std',
                                            'val_reg_gt18_sensitivity_high20',
                                            'val_reg_gt18_false_high_count']},
 'training': {'batch_size': 16,
              'max_epochs': 250,
              'optimizer': 'AdamW',
              'lr_backbone': 5e-05,
              'lr_heads': 0.001,
              'weight_decay': 0.0001,
              'grad_clip': 1.0,
              'earlystop_patience_composite': 20,
              'min_delta_score': 0.0001,
              'num_workers': 4,
              'amp': True,
              'use_hflip': False},
 'success_criteria': {'d_lite_regression_ceiling_pass': ['validation prediction max > 18',
                                                         'at least one true validation MASI > 20 case predicted > 18',
                                                         'validation prediction spread not collapsed relative to E0 '
                                                         'and Run A references'],
                      'global_rmse_improvement_alone_is_success': False,
                      'test_set_role': 'locked holdout confirmation only'}}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run single-file D-lite global tail-aware training.")
    ap.add_argument("--config", default="", help="Optional external JSON config. If omitted, DEFAULT_CONFIG in this file is used.")
    ap.add_argument("--seed", type=int, default=None, help="Optional seed override, e.g. 42, 43, 44.")
    ap.add_argument("--split-dir", default="", help="Optional override for checkpoint_1_clean_361 split directory.")
    ap.add_argument("--image-root", default="", help="Optional override for image root directory.")
    ap.add_argument("--output-root", default="", help="Optional override for output root directory.")
    return ap.parse_args()

def make_run_dir(config: Dict[str, Any]) -> Path:
    out_root = Path(config["paths"]["output_root"])
    out_root.mkdir(parents=True, exist_ok=True)
    run_tag = safe_tag(config["run"].get("run_tag", "R202_D_lite_global_tailaware"))
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = out_root / f"{run_tag}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir



def assert_canonical_split_locked(split_report: Dict[str, Any], config: Dict[str, Any]) -> None:
    """Hard-stop if the loaded/filtered split is not the locked checkpoint_1_clean_361 split."""
    data_cfg = config.get("data", {})
    if not bool(data_cfg.get("strict_canonical_split", True)):
        print("[WARNING] strict_canonical_split is disabled. This should only happen via written protocol amendment.", flush=True)
        return
    expected = data_cfg.get("canonical_expected_counts", {
        "train": {"patients": 93, "visits": 261, "masi_gt20_visits": 13},
        "val":   {"patients": 20, "visits": 61,  "masi_gt20_visits": 4},
        "test":  {"patients": 19, "visits": 39,  "masi_gt20_visits": 3},
    })
    mismatches = []
    key_map = {"patients": "patients", "visits": "visits", "masi_gt20_visits": "severe_visits_masi_gt20"}
    for split_name, exp in expected.items():
        got = split_report.get(split_name, {})
        for exp_key, got_key in key_map.items():
            if int(got.get(got_key, -999999)) != int(exp.get(exp_key, -1)):
                mismatches.append({
                    "split": split_name,
                    "field": exp_key,
                    "expected": int(exp.get(exp_key, -1)),
                    "got": int(got.get(got_key, -999999)),
                })
    if mismatches:
        raise RuntimeError(
            "Canonical split lock failed after loading/filtering. "
            "Expected checkpoint_1_clean_361 counts: "
            "train 93/261/13, val 20/61/4, test 19/39/3 for patients/visits/MASI>20. "
            f"Mismatches: {mismatches}. Do not train until paths/min_views/splits are corrected."
        )
    print("[CANONICAL SPLIT LOCKED] checkpoint_1_clean_361 counts confirmed: "
          "train 93/261/13, val 20/61/4, test 19/39/3.", flush=True)


def build_loaders(config: Dict[str, Any], train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    model_cfg = config["model"]
    train_cfg = config["training"]
    data_cfg = config["data"]
    sampler_cfg = config["sampler"]

    train_tf, val_tf, mean, std = build_transforms_for_backbone(
        model_cfg["backbone"],
        int(model_cfg.get("image_size", 320)),
        pretrained=bool(model_cfg.get("pretrained", True)),
        use_hflip=bool(train_cfg.get("use_hflip", False)),
    )
    image_root = config["paths"]["image_root"]
    total_col = data_cfg.get("total_col", "MASI_total_mean")
    group_col = data_cfg.get("group_col", "patient_group_id")

    ds_train = Melasma3ViewDataset(train, image_root, int(model_cfg.get("image_size", 320)), train_tf, total_col=total_col)
    ds_train_eval = Melasma3ViewDataset(train, image_root, int(model_cfg.get("image_size", 320)), val_tf, total_col=total_col)
    ds_val = Melasma3ViewDataset(val, image_root, int(model_cfg.get("image_size", 320)), val_tf, total_col=total_col)
    ds_test = Melasma3ViewDataset(test, image_root, int(model_cfg.get("image_size", 320)), val_tf, total_col=total_col)

    sampler = PatientSeverityBalancedSampler(
        train,
        group_col=group_col,
        total_col=total_col,
        epoch_length=int(sampler_cfg.get("epoch_length", len(train))) if sampler_cfg.get("epoch_length") else len(train),
        bin_probabilities=sampler_cfg.get("bin_probabilities", {"low": 1/3, "medium": 1/3, "high": 1/3}),
        seed=int(config["run"].get("seed", 42)),
    )
    num_workers = int(train_cfg.get("num_workers", 4))
    batch_size = int(train_cfg.get("batch_size", 16))
    pin = torch.cuda.is_available()
    dl_train = DataLoader(ds_train, batch_size=batch_size, sampler=sampler, shuffle=False, num_workers=num_workers, pin_memory=pin)
    dl_train_eval = DataLoader(ds_train_eval, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    dl_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    dl_test = DataLoader(ds_test, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    data_config = {"mean": mean, "std": std, "train_transform_note": "Conservative D-lite transform; no HFlip unless explicitly enabled."}
    return dl_train, dl_train_eval, dl_val, dl_test, sampler, data_config


def save_checkpoint(path: Path, model: torch.nn.Module, optimizer, epoch: int, config: Dict[str, Any], metrics: Dict[str, Any], risk_threshold: float) -> None:
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": int(epoch),
        "config": config,
        "metrics": metrics,
        "risk_threshold": float(risk_threshold),
    }, path)


def load_checkpoint_model(path: Path, config: Dict[str, Any], device: torch.device) -> DLiteGlobalModel:
    model_cfg = config["model"]
    model = DLiteGlobalModel(model_cfg["backbone"], pretrained=bool(model_cfg.get("pretrained", True)), dropout=float(model_cfg.get("dropout", 0.2))).to(device)
    ckpt = torch.load(path, map_location=device)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    config = read_json(args.config) if args.config else json.loads(json.dumps(DEFAULT_CONFIG))
    if args.seed is not None:
        config["run"]["seed"] = int(args.seed)
        config["run"]["run_tag"] = f"R202_D_lite_global_tailaware_seed{int(args.seed)}"
    if args.split_dir:
        config["paths"]["split_dir"] = args.split_dir
    if args.image_root:
        config["paths"]["image_root"] = args.image_root
    if args.output_root:
        config["paths"]["output_root"] = args.output_root
    set_seed(int(config["run"].get("seed", 42)))
    run_dir = make_run_dir(config)

    # Save protocol identity immediately.
    write_json(config, run_dir / "config.json")
    (run_dir / "rerun_command.txt").write_text(f"python3 {Path(__file__).name} --seed {config['run'].get('seed', 42)}\n", encoding="utf-8")
    (run_dir / "selection_rule.txt").write_text(
        "Primary checkpoint score: validation_RMSE + 0.3 * validation_tail_MAE. "
        "Tail is MASI >15 or upper-quartile validation MASI, whichever gives the larger evaluable subset. "
        "The test set is locked and is not used for checkpoint selection.\n",
        encoding="utf-8",
    )

    train, val, test = load_fixed_splits(config)
    group_col = config["data"].get("group_col", "patient_group_id")
    total_col = config["data"].get("total_col", "MASI_total_mean")
    copy_split_files(config, run_dir)
    split_report = make_patient_split_report(train, val, test, group_col, total_col)
    assert_canonical_split_locked(split_report, config)
    write_json(split_report, run_dir / "split_report.json")
    patient_table = build_patient_severity_table(train, group_col, total_col)
    patient_table.to_csv(run_dir / "patient_severity_table.csv", index=False, encoding="utf-8-sig")

    dl_train, dl_train_eval, dl_val, dl_test, sampler, data_config = build_loaders(config, train, val, test)
    write_json(data_config, run_dir / "data_config.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[RUN_DIR] {run_dir}", flush=True)
    print(f"[DEVICE] {device}", flush=True)
    if device.type == "cuda":
        try:
            print(f"[GPU] {torch.cuda.get_device_name(0)}", flush=True)
        except Exception:
            pass

    model_cfg = config["model"]
    train_cfg = config["training"]
    loss_cfg = config["loss"]
    model = DLiteGlobalModel(model_cfg["backbone"], pretrained=bool(model_cfg.get("pretrained", True)), dropout=float(model_cfg.get("dropout", 0.2))).to(device)
    head_params = list(model.head_total.parameters()) + list(model.head_high20.parameters())
    backbone_params = list(model.backbone.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": float(train_cfg.get("lr_backbone", 5e-5))},
            {"params": head_params, "lr": float(train_cfg.get("lr_heads", 1e-3))},
        ],
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )

    huber_none = nn.SmoothL1Loss(beta=float(loss_cfg.get("huber_beta", 1.0)), reduction="none")
    pos_weight = torch.tensor([float(loss_cfg.get("high20_pos_weight", 5.0))], dtype=torch.float32, device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="mean")
    lambda_risk = float(loss_cfg.get("lambda_risk", 0.3))
    reliability_median = compute_reliability_median(train, s0=float(loss_cfg.get("reliability_s0", 4.0)))
    write_json({"reliability_median_raw": reliability_median}, run_dir / "reliability_reference.json")

    amp_enabled = bool(device.type == "cuda" and train_cfg.get("amp", True))
    try:
        use_bf16 = bool(torch.cuda.is_bf16_supported())
    except Exception:
        use_bf16 = False
    ac_dtype = torch.bfloat16 if (amp_enabled and use_bf16) else torch.float16
    use_scaler = bool(amp_enabled and ac_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    max_epochs = int(train_cfg.get("max_epochs", 250))
    patience = int(train_cfg.get("earlystop_patience_composite", 20))
    min_delta = float(train_cfg.get("min_delta_score", 1e-4))
    best_composite_value = float("inf")
    best_rmse_value = float("inf")
    best_tail_value = float("inf")
    best_high_tuple: Tuple[float, float, float] = (-1.0, -1e9, -1e9)
    epochs_without_improve = 0
    history_rows: List[Dict[str, Any]] = []

    ckpt_paths = {
        "best_rmse": run_dir / "best_rmse.pt",
        "best_tail_mae": run_dir / "best_tail_mae.pt",
        "best_composite": run_dir / "best_composite.pt",
        "best_high_recall": run_dir / "best_high_recall.pt",
        "last": run_dir / "last.pt",
    }

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_loss_n = 0
        for x, vm, y, y_std, std_mask, y_high20, _g, _vid in dl_train:
            x = x.to(device, non_blocking=True)
            vm = vm.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            y_std = y_std.to(device, non_blocking=True)
            std_mask = std_mask.to(device, non_blocking=True)
            y_high20 = y_high20.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=ac_dtype, enabled=(device.type == "cuda" and amp_enabled)):
                pred, logit = model(x, vm)
                w = regression_weights(y, y_std, std_mask, reliability_median, config)
                loss_reg = (huber_none(pred, y) * w).mean()
                loss_risk = bce(logit, y_high20)
                loss = loss_reg + lambda_risk * loss_risk
            if not torch.isfinite(loss).all():
                raise RuntimeError(f"Non-finite loss at epoch {epoch}")
            if use_scaler and scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if float(train_cfg.get("grad_clip", 1.0)) > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg.get("grad_clip", 1.0)))
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if float(train_cfg.get("grad_clip", 1.0)) > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg.get("grad_clip", 1.0)))
                optimizer.step()
            train_loss_sum += float(loss.detach().cpu().item()) * y.numel()
            train_loss_n += int(y.numel())

        # Non-shuffled train and validation evaluation every epoch. Dataset is small; audit value is high.
        train_out = evaluate_model(model, dl_train_eval, device, amp_enabled=amp_enabled, ac_dtype=ac_dtype)
        val_out = evaluate_model(model, dl_val, device, amp_enabled=amp_enabled, ac_dtype=ac_dtype)
        # Validation risk threshold selected on validation only for logging and checkpoint metadata.
        val_risk_for_threshold = risk_metrics(val_out["y_true"], val_out["risk_prob"], threshold=None)
        val_threshold = float(val_risk_for_threshold["risk_threshold"])
        train_summary = summarise_outputs(train_out, risk_threshold=val_threshold)
        val_summary = summarise_outputs(val_out, risk_threshold=val_threshold)
        sampler_summary = sampler.last_epoch_summary()
        row = {
            "epoch": epoch,
            "train_loss": train_loss_sum / max(1, train_loss_n),
            "train_rmse": train_summary["rmse"],
            "train_mae": train_summary["mae"],
            "train_pred_std": train_summary["pred_std"],
            "train_pred_max": train_summary["pred_max"],
            "val_rmse": val_summary["rmse"],
            "val_mae": val_summary["mae"],
            "val_pearson": val_summary["pearson"],
            "val_tail_mae": val_summary["tail_mae"],
            "val_tail_n": val_summary["tail_n"],
            "val_pred_std": val_summary["pred_std"],
            "val_pred_min": val_summary["pred_min"],
            "val_pred_max": val_summary["pred_max"],
            "val_reg_gt18_sensitivity_high20": val_summary["reg_gt18_sensitivity_high20"],
            "val_reg_gt18_false_high_count": val_summary["reg_gt18_false_high_count"],
            "val_reg_gt20_sensitivity_high20": val_summary["reg_gt20_sensitivity_high20"],
            "val_reg_gt20_false_high_count": val_summary["reg_gt20_false_high_count"],
            "val_risk_threshold": val_threshold,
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

        # Checkpoint updates.
        ckpt_metrics = {"train": train_summary, "val": val_summary, "row": row}
        if val_summary["rmse"] < best_rmse_value:
            best_rmse_value = float(val_summary["rmse"])
            save_checkpoint(ckpt_paths["best_rmse"], model, optimizer, epoch, config, ckpt_metrics, val_threshold)
        if val_summary["tail_mae"] < best_tail_value:
            best_tail_value = float(val_summary["tail_mae"])
            save_checkpoint(ckpt_paths["best_tail_mae"], model, optimizer, epoch, config, ckpt_metrics, val_threshold)
        composite = float(val_summary["checkpoint_score_rmse_plus_0p3_tail_mae"])
        if composite < best_composite_value - min_delta:
            best_composite_value = composite
            epochs_without_improve = 0
            save_checkpoint(ckpt_paths["best_composite"], model, optimizer, epoch, config, ckpt_metrics, val_threshold)
        else:
            epochs_without_improve += 1
        high_tuple = (
            float(val_summary["reg_gt18_sensitivity_high20"]),
            -float(val_summary["reg_gt18_false_high_count"]),
            -float(val_summary["rmse"]),
        )
        if high_tuple > best_high_tuple:
            best_high_tuple = high_tuple
            save_checkpoint(ckpt_paths["best_high_recall"], model, optimizer, epoch, config, ckpt_metrics, val_threshold)
        save_checkpoint(ckpt_paths["last"], model, optimizer, epoch, config, ckpt_metrics, val_threshold)

        if epochs_without_improve >= patience:
            print(f"[EARLYSTOP] epoch={epoch} best_composite={best_composite_value:.6f} patience={patience}", flush=True)
            break

    hist = pd.DataFrame(history_rows)
    hist.to_csv(run_dir / "metrics_history.csv", index=False, encoding="utf-8-sig")
    plot_training_curves(hist, run_dir)

    # Build validation checkpoint comparison table.
    comparison_rows: List[Dict[str, Any]] = []
    for label, path in ckpt_paths.items():
        if not path.exists():
            continue
        m = load_checkpoint_model(path, config, device)
        val_out = evaluate_model(m, dl_val, device, amp_enabled=amp_enabled, ac_dtype=ac_dtype)
        val_risk_self = risk_metrics(val_out["y_true"], val_out["risk_prob"], threshold=None)
        thr = float(val_risk_self["risk_threshold"])
        summ = summarise_outputs(val_out, risk_threshold=thr)
        ckpt = torch.load(path, map_location="cpu")
        comparison_rows.append({"checkpoint": label, "path": str(path), "epoch": int(ckpt.get("epoch", -1)), **summ})
    cmp_df = pd.DataFrame(comparison_rows)
    cmp_df.to_csv(run_dir / "checkpoint_selection_table.csv", index=False, encoding="utf-8-sig")

    # Locked rule: evaluate best_composite on test. The table allows validation review before test use.
    selected_name = config.get("checkpointing", {}).get("selected_for_test", "best_composite")
    selected_path = ckpt_paths[selected_name]
    selected_model = load_checkpoint_model(selected_path, config, device)
    selected_ckpt = torch.load(selected_path, map_location="cpu")
    selected_val_threshold = float(selected_ckpt.get("risk_threshold", 0.5))

    split_outputs = {
        "train": evaluate_model(selected_model, dl_train_eval, device, amp_enabled=amp_enabled, ac_dtype=ac_dtype),
        "val": evaluate_model(selected_model, dl_val, device, amp_enabled=amp_enabled, ac_dtype=ac_dtype),
        "test": evaluate_model(selected_model, dl_test, device, amp_enabled=amp_enabled, ac_dtype=ac_dtype),
    }
    save_predictions(train, split_outputs["train"], run_dir / "predictions_train.csv", selected_val_threshold)
    save_predictions(val, split_outputs["val"], run_dir / "predictions_val.csv", selected_val_threshold)
    save_predictions(test, split_outputs["test"], run_dir / "predictions_test.csv", selected_val_threshold)
    overall = save_metric_tables(split_outputs, run_dir, selected_val_threshold)
    for split in ["train", "val", "test"]:
        plot_scatter_residual_hist(split_outputs[split]["y_true"], split_outputs[split]["y_pred"], run_dir, prefix=split)
        make_case_panels(run_dir / f"predictions_{split}.csv", config["paths"]["image_root"], run_dir / "case_panels", split_name=split, max_cases=20)

    # Pass/fail summary on validation, using selected checkpoint.
    val_summary_final = summarise_outputs(split_outputs["val"], risk_threshold=selected_val_threshold)
    # "not collapsed" cannot be computed without references; record protocol fields for comparison with Run A/E0 references.
    ceiling_pass_core = bool(
        val_summary_final["pred_max"] > 18.0
        and val_summary_final["reg_gt18_sensitivity_high20"] > 0.0
    )
    summary = {
        "run_tag": config["run"].get("run_tag"),
        "seed": int(config["run"].get("seed", 42)),
        "selected_checkpoint": selected_name,
        "selected_checkpoint_path": str(selected_path),
        "selected_checkpoint_epoch": int(selected_ckpt.get("epoch", -1)),
        "selected_validation_risk_threshold": selected_val_threshold,
        "selection_rule": "best_composite = lowest validation_RMSE + 0.3 * validation_tail_MAE; test is locked holdout",
        "d_lite_ceiling_pass_core_without_spread_reference": ceiling_pass_core,
        "d_lite_ceiling_criterion_note": "Full pass also requires prediction spread not collapsed relative to E0/Run A validation reference.",
        "validation_metrics_selected": val_summary_final,
        "test_metrics_selected": summarise_outputs(split_outputs["test"], risk_threshold=selected_val_threshold),
        "split_report": split_report,
    }
    write_json(summary, run_dir / "summary.json")
    print("[DONE] D-lite run saved to:", run_dir, flush=True)


if __name__ == "__main__":
    main()
