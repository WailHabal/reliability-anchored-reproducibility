# Sanitised historical scientific/deposition script.
# Local paths and identifiers were redacted for public deposition.
# Exact numerical reproduction requires the restricted institutional archive.

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
R205 post-hoc diagnostics for Melasma D-lite and E1.

Purpose
-------
Run the post-hoc diagnostic workflow:
  1) GradCAM panels
  2) coordinated ROI ablation
  3) ROI faithfulness Spearman correlation
  4) cross-view consistency tables
  5) severe-miss / false-high / typical-case panels

This script does NOT retrain or tune the model. It uses the already saved
checkpoints on HPC, normally best_composite.pt, and writes diagnostics inside
new subfolders under each run directory.

Expected default HPC paths
--------------------------
D-lite run:
  <REDACTED_HPC_OUTPUT_PATH>
E1 run:
  <REDACTED_HPC_OUTPUT_PATH>

Run example
-----------
python3 <REDACTED_HPC_SCRIPT_PATH>
  --dlite-run-dir <REDACTED_HPC_OUTPUT_PATH>
  --e1-run-dir <REDACTED_HPC_OUTPUT_PATH>
  --checkpoint best_composite.pt

Notes
-----
- Test is used only for post-hoc locked-checkpoint reporting, not for tuning.
- ROI boxes are read from E1/ROI template where possible; otherwise defaults
  are the signed-off E1 template values.
- Machine-readable JSON is written with standard JSON only: NaN/Inf -> null.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


# =============================================================================
# Defaults
# =============================================================================
DEFAULT_DLITE_RUN_DIR = "<REDACTED_HPC_OUTPUT_PATH>"
DEFAULT_E1_RUN_DIR = "<REDACTED_HPC_OUTPUT_PATH>"
DEFAULT_DLITE_SCRIPT_CANDIDATES = [
    "<REDACTED_HPC_SCRIPT_PATH>",
    "<REDACTED_HPC_SCRIPT_PATH>",
]
DEFAULT_E1_SCRIPT_CANDIDATES = [
    "<REDACTED_HPC_SCRIPT_PATH>",
]
REGION_ORDER = ["F", "RM", "LM", "C"]
ROI_BOXES_DEFAULT = {
    "F_front":  [0.12, 0.02, 0.88, 0.30],
    "RM_front": [0.50, 0.22, 0.92, 0.74],
    "RM_right": [0.12, 0.23, 0.88, 0.76],
    "LM_front": [0.08, 0.22, 0.50, 0.74],
    "LM_left":  [0.12, 0.23, 0.88, 0.76],
    "C_front":  [0.30, 0.66, 0.70, 0.94],
}


# =============================================================================
# JSON and import utilities
# =============================================================================
def first_existing(paths: Sequence[str]) -> str:
    for p in paths:
        if p and Path(p).exists():
            return str(p)
    raise FileNotFoundError("None of these paths exist: " + ", ".join(paths))


def import_from_path(path: str | Path, name: str):
    path = str(path)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def read_json(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def json_sanitize(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): json_sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_sanitize(v) for v in x]
    if isinstance(x, np.ndarray):
        return json_sanitize(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        if not math.isfinite(v):
            return None
        return v
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    return x


def write_json(obj: Any, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(json_sanitize(obj), f, indent=2, ensure_ascii=False, allow_nan=False)


# =============================================================================
# Metric utilities
# =============================================================================
def spearman_np(x: Sequence[float], y: Sequence[float]) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    xr = pd.Series(x).rank(method="average").to_numpy(dtype=float)
    yr = pd.Series(y).rank(method="average").to_numpy(dtype=float)
    return float(np.corrcoef(xr, yr)[0, 1])


def pearson_np(x: Sequence[float], y: Sequence[float]) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def infer_pred_col(df: pd.DataFrame) -> str:
    for c in ["y_pred_total_region_sum", "y_pred_total_direct", "y_pred_total", "pred", "prediction"]:
        if c in df.columns:
            return c
    raise ValueError("Could not infer prediction column in predictions CSV.")


def infer_abs_error_col(df: pd.DataFrame) -> str:
    for c in ["abs_error_region_sum", "abs_error_direct", "abs_error"]:
        if c in df.columns:
            return c
    pred_col = infer_pred_col(df)
    if "y_true_total" in df.columns:
        df["_abs_error_auto"] = np.abs(pd.to_numeric(df[pred_col], errors="coerce") - pd.to_numeric(df["y_true_total"], errors="coerce"))
        return "_abs_error_auto"
    raise ValueError("Could not infer absolute error column.")


# =============================================================================
# Visual utilities
# =============================================================================
def denormalize_tensor_img(t: torch.Tensor, mean: Sequence[float], std: Sequence[float]) -> np.ndarray:
    """Return H,W,3 float image in [0,1] from normalized C,H,W tensor."""
    arr = t.detach().float().cpu().clone()
    mean_t = torch.tensor(mean, dtype=arr.dtype).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=arr.dtype).view(3, 1, 1)
    arr = arr * std_t + mean_t
    arr = arr.clamp(0, 1).permute(1, 2, 0).numpy()
    return arr


def heatmap_overlay(img: np.ndarray, cam: np.ndarray, alpha: float = 0.42) -> Image.Image:
    """Create a red/yellow-ish heatmap overlay without requiring cv2."""
    cam = np.asarray(cam, dtype=np.float32)
    cam = cam - np.nanmin(cam)
    cam = cam / (np.nanmax(cam) + 1e-8)
    try:
        import matplotlib.cm as cm
        hm = cm.get_cmap("jet")(cam)[..., :3]
    except Exception:
        hm = np.zeros_like(img)
        hm[..., 0] = cam
        hm[..., 1] = 0.5 * cam
    out = (1 - alpha) * img + alpha * hm
    out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def make_contact_sheet(images: List[Image.Image], labels: List[str], title: str, out_path: str | Path) -> None:
    if not images:
        return
    thumb_w, thumb_h = images[0].size
    label_h = 42
    title_h = 46
    cols = min(3, len(images))
    rows = int(math.ceil(len(images) / cols))
    canvas = Image.new("RGB", (cols * thumb_w, title_h + rows * (thumb_h + label_h)), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), title[:180], fill=(0, 0, 0))
    for i, im in enumerate(images):
        r = i // cols
        c = i % cols
        x0 = c * thumb_w
        y0 = title_h + r * (thumb_h + label_h)
        canvas.paste(im, (x0, y0))
        draw.text((x0 + 4, y0 + thumb_h + 4), labels[i][:70], fill=(0, 0, 0))
    canvas.save(out_path)


# =============================================================================
# ROI masking utilities
# =============================================================================
def mask_fraction_box(img: torch.Tensor, box: Sequence[float], value: float = 0.0) -> torch.Tensor:
    """Mask a fractional box in a normalized C,H,W tensor."""
    out = img.clone()
    _, h, w = out.shape
    x1, y1, x2, y2 = [float(v) for v in box]
    ix1 = max(0, min(w, int(round(x1 * w))))
    ix2 = max(0, min(w, int(round(x2 * w))))
    iy1 = max(0, min(h, int(round(y1 * h))))
    iy2 = max(0, min(h, int(round(y2 * h))))
    if ix2 > ix1 and iy2 > iy1:
        out[:, iy1:iy2, ix1:ix2] = float(value)
    return out


def mask_dlite_region(x: torch.Tensor, region: str, roi_boxes: Dict[str, Sequence[float]]) -> torch.Tensor:
    """x shape [1,3,C,H,W], view order front,left,right."""
    z = x.clone()
    if region == "F":
        z[0, 0] = mask_fraction_box(z[0, 0], roi_boxes["F_front"])
    elif region == "RM":
        z[0, 0] = mask_fraction_box(z[0, 0], roi_boxes["RM_front"])
        z[0, 2] = mask_fraction_box(z[0, 2], roi_boxes["RM_right"])
    elif region == "LM":
        z[0, 0] = mask_fraction_box(z[0, 0], roi_boxes["LM_front"])
        z[0, 1] = mask_fraction_box(z[0, 1], roi_boxes["LM_left"])
    elif region == "C":
        z[0, 0] = mask_fraction_box(z[0, 0], roi_boxes["C_front"])
    return z


def mask_dlite_source(x: torch.Tensor, source: str, roi_boxes: Dict[str, Sequence[float]]) -> torch.Tensor:
    z = x.clone()
    src_to_view = {"F_front": 0, "RM_front": 0, "RM_right": 2, "LM_front": 0, "LM_left": 1, "C_front": 0}
    z[0, src_to_view[source]] = mask_fraction_box(z[0, src_to_view[source]], roi_boxes[source])
    return z


def mask_e1_region(x: torch.Tensor, region: str) -> torch.Tensor:
    """x shape [1,6,C,H,W]."""
    z = x.clone()
    if region == "F":
        z[0, 0] = 0.0
    elif region == "RM":
        z[0, 1] = 0.0; z[0, 2] = 0.0
    elif region == "LM":
        z[0, 3] = 0.0; z[0, 4] = 0.0
    elif region == "C":
        z[0, 5] = 0.0
    return z


def mask_e1_source(x: torch.Tensor, source: str) -> torch.Tensor:
    src_to_idx = {"F_front": 0, "RM_front": 1, "RM_right": 2, "LM_front": 3, "LM_left": 4, "C_front": 5}
    z = x.clone()
    z[0, src_to_idx[source]] = 0.0
    return z


# =============================================================================
# GradCAM
# =============================================================================
def find_last_conv2d(module: nn.Module) -> Tuple[str, nn.Module]:
    found: Optional[Tuple[str, nn.Module]] = None
    for name, m in module.named_modules():
        if isinstance(m, nn.Conv2d):
            found = (name, m)
    if found is None:
        raise RuntimeError("Could not find Conv2d target layer for GradCAM.")
    return found


class GradCAMRunner:
    def __init__(self, model: nn.Module, backbone_module: nn.Module):
        self.model = model
        self.model.eval()
        self.activations = None
        self.gradients = None
        self.layer_name, self.target_layer = find_last_conv2d(backbone_module)
        self.fh = self.target_layer.register_forward_hook(self._forward_hook)
        # full backward hook is preferred in new torch
        self.bh = self.target_layer.register_full_backward_hook(self._backward_hook)

    def close(self) -> None:
        try:
            self.fh.remove(); self.bh.remove()
        except Exception:
            pass

    def _forward_hook(self, module, inp, out):
        self.activations = out

    def _backward_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0]

    @staticmethod
    def _to_nchw(t: torch.Tensor) -> torch.Tensor:
        if t.ndim != 4:
            raise RuntimeError(f"Expected 4D activations, got {tuple(t.shape)}")
        # Heuristic: if second dim looks spatial and last dim looks channel, convert NHWC -> NCHW.
        if t.shape[1] < t.shape[-1] and t.shape[-1] > 32:
            t = t.permute(0, 3, 1, 2).contiguous()
        return t

    def run(self, kind: str, x: torch.Tensor, vm: Optional[torch.Tensor] = None, target: str = "regression") -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        self.activations = None; self.gradients = None
        if kind == "dlite":
            pred, logit = self.model(x, vm)
            score = pred.sum() if target == "regression" else logit.sum()
        elif kind == "e1":
            _preg, pred, logit = self.model(x)
            score = pred.sum() if target == "regression" else logit.sum()
        else:
            raise ValueError(kind)
        score.backward(retain_graph=False)
        if self.activations is None or self.gradients is None:
            raise RuntimeError("GradCAM hooks did not capture activations/gradients.")
        A = self._to_nchw(self.activations.detach())
        G = self._to_nchw(self.gradients.detach())
        weights = G.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * A).sum(dim=1))  # [N,h,w]
        cam_np = cam.float().cpu().numpy()
        # Normalize per item
        out = []
        for c in cam_np:
            c = c - np.nanmin(c)
            c = c / (np.nanmax(c) + 1e-8)
            out.append(c)
        return np.stack(out, axis=0)


# =============================================================================
# Loading runs
# =============================================================================
def load_roi_boxes(e1_run_dir: Optional[Path] = None) -> Dict[str, Sequence[float]]:
    candidates = []
    if e1_run_dir is not None:
        candidates += [e1_run_dir / "roi_template_description.json", e1_run_dir / "config.json"]
    candidates += [Path("<REDACTED_HPC_SCRIPT_PATH>"), Path("<REDACTED_HPC_OUTPUT_PATH>")]
    for p in candidates:
        if p.exists():
            try:
                obj = read_json(p)
                if "roi_boxes" in obj:
                    return obj["roi_boxes"]
                if "model" in obj and "roi_boxes" in obj["model"]:
                    return obj["model"]["roi_boxes"]
            except Exception:
                continue
    return ROI_BOXES_DEFAULT


def load_dlite_context(run_dir: Path, script_path: str):
    m = import_from_path(script_path, "dlite_mod")
    cfg = read_json(run_dir / "config.json")
    train, val, test = m.load_fixed_splits(cfg)
    # Add regional target columns using E1 helper if available later; if not, the caller will attach them.
    image_size = int(cfg.get("model", {}).get("image_size", 320))
    backbone = cfg.get("model", {}).get("backbone", "convnextv2_base.fcmae")
    _train_tf, val_tf, mean, std = m.build_transforms_for_backbone(backbone, image_size, pretrained=False, use_hflip=False)
    ds_val = m.Melasma3ViewDataset(val, cfg["paths"]["image_root"], image_size, val_tf, total_col=cfg["data"].get("total_col", "MASI_total_mean"))
    ds_test = m.Melasma3ViewDataset(test, cfg["paths"]["image_root"], image_size, val_tf, total_col=cfg["data"].get("total_col", "MASI_total_mean"))
    model = m.DLiteGlobalModel(backbone, pretrained=False, dropout=float(cfg.get("model", {}).get("dropout", 0.2)))
    return m, cfg, {"val": val, "test": test}, {"val": ds_val, "test": ds_test}, model, mean, std


def load_e1_context(run_dir: Path, script_path: str):
    m = import_from_path(script_path, "e1_mod")
    cfg = read_json(run_dir / "config.json")
    image_root = cfg.get("paths", {}).get("image_root", "<REDACTED_LOCAL_IMAGE_PATH>")
    split_dir = cfg.get("paths", {}).get("split_dir", "<REDACTED_HPC_SCRIPT_PATH>")
    backbone = cfg.get("model", {}).get("backbone", "convnextv2_base.fcmae")
    image_size = int(cfg.get("model", {}).get("image_size", 320))
    train, val, test, group_col = m.load_fixed_splits(split_dir, image_root, total_col="MASI_total_mean")
    # E1 training added region targets after split lock; do same here.
    val = m.add_region_target_columns(val)
    test = m.add_region_target_columns(test)
    _train_tf, val_tf, mean, std = m.build_transforms(backbone, image_size, pretrained=False)
    ds_val = m.MelasmaE1ROIDataset(val, image_root, val_tf, total_col="MASI_total_mean")
    ds_test = m.MelasmaE1ROIDataset(test, image_root, val_tf, total_col="MASI_total_mean")
    model = m.E1RegionGuidedModel(backbone=backbone, pretrained=False, dropout=0.2)
    return m, cfg, {"val": val, "test": test}, {"val": ds_val, "test": ds_test}, model, mean, std


def load_checkpoint_into_model(model: nn.Module, ckpt_path: Path, device: torch.device) -> Dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return ckpt


# =============================================================================
# Prediction / ablation core
# =============================================================================
@torch.no_grad()
def predict_one(kind: str, model: nn.Module, x: torch.Tensor, vm: Optional[torch.Tensor], device: torch.device) -> Tuple[float, float]:
    x = x.to(device)
    if kind == "dlite":
        assert vm is not None
        vm = vm.to(device)
        pred, logit = model(x, vm)
        return float(pred.detach().float().cpu().view(-1)[0]), float(torch.sigmoid(logit.detach().float()).cpu().view(-1)[0])
    else:
        _pr, pred, logit = model(x)
        return float(pred.detach().float().cpu().view(-1)[0]), float(torch.sigmoid(logit.detach().float()).cpu().view(-1)[0])


def get_sample_from_dataset(kind: str, ds, idx: int):
    item = ds[int(idx)]
    if kind == "dlite":
        x, vm, y, _ystd, _stdmask, _yh, group, vid = item
        return x.unsqueeze(0), vm.unsqueeze(0), float(y.view(-1)[0]), str(group), str(vid)
    else:
        x, y, _ystd, _stdmask, _yh, _yreg, _regmask, group, vid = item
        return x.unsqueeze(0), None, float(y.view(-1)[0]), str(group), str(vid)


def add_region_targets_if_possible(df: pd.DataFrame, e1_mod) -> pd.DataFrame:
    try:
        return e1_mod.add_region_target_columns(df.copy())
    except Exception:
        # Use columns if already present.
        return df.copy()


def true_region_values(row: pd.Series) -> Dict[str, float]:
    out = {}
    for r in REGION_ORDER:
        out[r] = float(pd.to_numeric(pd.Series([row.get(f"true_region_{r}", np.nan)]), errors="coerce").iloc[0])
    return out


def run_roi_ablation(kind: str, model: nn.Module, ds, df: pd.DataFrame, device: torch.device, roi_boxes: Dict[str, Sequence[float]], out_csv: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    model.eval()
    for idx in range(len(ds)):
        x, vm, y, group, vid = get_sample_from_dataset(kind, ds, idx)
        pred0, risk0 = predict_one(kind, model, x, vm, device)
        row = df.iloc[idx]
        tr = true_region_values(row)
        base = {
            "index": idx,
            "visit_id": vid,
            "patient_group_id": group,
            "y_true_total": y,
            "pred_original": pred0,
            "risk_prob_original": risk0,
            "true_high20": int(y > 20.0),
        }
        for region in REGION_ORDER:
            if kind == "dlite":
                xa = mask_dlite_region(x, region, roi_boxes)
            else:
                xa = mask_e1_region(x, region)
            pred_a, _risk_a = predict_one(kind, model, xa, vm, device)
            rows.append({**base, "region": region, "pred_ablated": pred_a, "prediction_drop": pred0 - pred_a, "true_region_contribution": tr.get(region, np.nan)})
    out = pd.DataFrame(rows)
    out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return out


def run_cross_view(kind: str, model: nn.Module, ds, df: pd.DataFrame, device: torch.device, roi_boxes: Dict[str, Sequence[float]], out_csv: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    model.eval()
    source_pairs = [("RM", "RM_front", "RM_right"), ("LM", "LM_front", "LM_left")]
    for idx in range(len(ds)):
        x, vm, y, group, vid = get_sample_from_dataset(kind, ds, idx)
        pred0, risk0 = predict_one(kind, model, x, vm, device)
        for region, src1, src2 in source_pairs:
            if kind == "dlite":
                x1 = mask_dlite_source(x, src1, roi_boxes)
                x2 = mask_dlite_source(x, src2, roi_boxes)
            else:
                x1 = mask_e1_source(x, src1)
                x2 = mask_e1_source(x, src2)
            p1, _ = predict_one(kind, model, x1, vm, device)
            p2, _ = predict_one(kind, model, x2, vm, device)
            d1 = pred0 - p1
            d2 = pred0 - p2
            denom = max(1e-8, (abs(d1) + abs(d2)) / 2.0)
            rows.append({
                "index": idx,
                "visit_id": vid,
                "patient_group_id": group,
                "region": region,
                "source_front_or_support": src1,
                "source_side": src2,
                "drop_front_or_support": d1,
                "drop_side": d2,
                "abs_difference": abs(d1 - d2),
                "relative_abs_difference": abs(d1 - d2) / denom,
                "mean_abs_drop": (abs(d1) + abs(d2)) / 2.0,
                "y_true_total": y,
                "pred_original": pred0,
                "risk_prob_original": risk0,
                "true_high20": int(y > 20.0),
            })
    out = pd.DataFrame(rows)
    out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return out


def summarize_ablation(ablation: pd.DataFrame, cross: pd.DataFrame, run_name: str, split: str) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"run": run_name, "split": split, "n_ablation_rows": int(len(ablation))}
    summary["roi_faithfulness_spearman_all_regions"] = spearman_np(ablation["prediction_drop"], ablation["true_region_contribution"])
    summary["roi_faithfulness_pearson_all_regions"] = pearson_np(ablation["prediction_drop"], ablation["true_region_contribution"])
    reg_rows = []
    for r in REGION_ORDER:
        sub = ablation[ablation["region"] == r]
        reg_rows.append({
            "region": r,
            "n": int(len(sub)),
            "mean_prediction_drop": float(np.nanmean(sub["prediction_drop"])) if len(sub) else None,
            "mean_true_contribution": float(np.nanmean(sub["true_region_contribution"])) if len(sub) else None,
            "spearman": spearman_np(sub["prediction_drop"], sub["true_region_contribution"]) if len(sub) else float("nan"),
            "pearson": pearson_np(sub["prediction_drop"], sub["true_region_contribution"]) if len(sub) else float("nan"),
        })
    summary["per_region"] = reg_rows
    if len(cross):
        summary["cross_view_rows"] = int(len(cross))
        summary["cross_view_mean_relative_abs_difference"] = float(np.nanmean(cross["relative_abs_difference"]))
        summary["cross_view_front_side_drop_pearson"] = pearson_np(cross["drop_front_or_support"], cross["drop_side"])
        summary["cross_view_front_side_drop_spearman"] = spearman_np(cross["drop_front_or_support"], cross["drop_side"])
    return summary


# =============================================================================
# GradCAM case selection and rendering
# =============================================================================
def select_gradcam_indices(pred_csv: Path, max_cases: int) -> pd.DataFrame:
    pred = pd.read_csv(pred_csv, encoding="utf-8-sig")
    pred = pred.reset_index().rename(columns={"index": "row_index"})
    pred_col = infer_pred_col(pred)
    abs_col = infer_abs_error_col(pred)
    pred["_pred"] = pd.to_numeric(pred[pred_col], errors="coerce")
    pred["_true"] = pd.to_numeric(pred.get("y_true_total", pred.get("MASI_total_mean")), errors="coerce")
    pred["_abs"] = pd.to_numeric(pred[abs_col], errors="coerce")
    if "true_high20" not in pred.columns:
        pred["true_high20"] = (pred["_true"] > 20).astype(int)
    if "risk_pred_high20" not in pred.columns:
        pred["risk_pred_high20"] = 0
    if "reg_pred_gt18" not in pred.columns:
        pred["reg_pred_gt18"] = (pred["_pred"] > 18).astype(int)

    picks = []
    def add(sub: pd.DataFrame, label: str, n: int):
        for _, r in sub.head(n).iterrows():
            d = r.to_dict(); d["case_type"] = label; picks.append(d)

    add(pred[pred["true_high20"] == 1].sort_values("_abs", ascending=False), "severe_true_or_miss", max(2, max_cases // 4))
    add(pred[(pred["true_high20"] == 0) & ((pred["reg_pred_gt18"] == 1) | (pred["risk_pred_high20"] == 1))].sort_values("_abs", ascending=False), "false_high_or_risk_flag", max(2, max_cases // 4))
    add(pred[(pred["_true"] <= 10)].sort_values("_abs", ascending=True), "typical_low", max(2, max_cases // 4))
    add(pred[(pred["_true"] > 10) & (pred["_true"] <= 20)].sort_values("_abs", ascending=True), "typical_medium", max(2, max_cases // 4))

    out = pd.DataFrame(picks)
    if len(out) == 0:
        out = pred.head(max_cases).copy(); out["case_type"] = "fallback_first_cases"
    out = out.drop_duplicates(subset=["row_index"]).head(max_cases).copy()
    return out


def resize_cam_to_img(cam: np.ndarray, h: int, w: int) -> np.ndarray:
    im = Image.fromarray(np.uint8(np.clip(cam, 0, 1) * 255), mode="L").resize((w, h), resample=Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def render_gradcam_cases(kind: str, model: nn.Module, backbone_module: nn.Module, ds, pred_csv: Path, mean: Sequence[float], std: Sequence[float], device: torch.device, out_dir: Path, max_cases: int) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = select_gradcam_indices(pred_csv, max_cases=max_cases)
    selected.to_csv(out_dir / "gradcam_case_selection.csv", index=False, encoding="utf-8-sig")
    gcam = GradCAMRunner(model, backbone_module)
    labels_dlite = ["front", "left", "right"]
    labels_e1 = ["F_front", "RM_front", "RM_right", "LM_front", "LM_left", "C_front"]
    records = []
    try:
        for _, r in selected.iterrows():
            idx = int(r["row_index"])
            x, vm, y, group, vid = get_sample_from_dataset(kind, ds, idx)
            x = x.to(device)
            if vm is not None:
                vm = vm.to(device)
            cams = gcam.run(kind, x, vm, target="regression")
            x_cpu = x.detach().cpu()[0]
            n = x_cpu.shape[0]
            images, labels = [], []
            for j in range(n):
                img = denormalize_tensor_img(x_cpu[j], mean, std)
                cam_j = cams[j] if j < len(cams) else np.zeros((8, 8), dtype=float)
                cam_j = resize_cam_to_img(cam_j, img.shape[0], img.shape[1])
                images.append(heatmap_overlay(img, cam_j))
                labels.append((labels_dlite if kind == "dlite" else labels_e1)[j])
            title = f"{kind} | {r.get('case_type','case')} | idx={idx} | visit={vid} | true={float(y):.2f}"
            safe_vid = ''.join(ch if ch.isalnum() or ch in ('-', '_') else '_' for ch in str(vid))[:80]
            out_path = out_dir / f"gradcam_{idx:03d}_{safe_vid}.png"
            make_contact_sheet(images, labels, title, out_path)
            records.append({"index": idx, "visit_id": vid, "patient_group_id": group, "case_type": r.get("case_type", ""), "true_masi": y, "gradcam_file": str(out_path), "target_layer": gcam.layer_name})
    finally:
        gcam.close()
    df = pd.DataFrame(records)
    df.to_csv(out_dir / "gradcam_generated_files.csv", index=False, encoding="utf-8-sig")
    return df


# =============================================================================
# Run one model diagnostics
# =============================================================================
def run_one(kind: str, run_dir: Path, script_path: str, checkpoint_name: str, e1_mod_for_region_targets, args) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    out_dir = run_dir / f"posthoc_diagnostics_{checkpoint_name.replace('.pt','')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    roi_boxes = load_roi_boxes(Path(args.e1_run_dir) if args.e1_run_dir else None)

    if kind == "dlite":
        mod, cfg, dfs, dsets, model, mean, std = load_dlite_context(run_dir, script_path)
        # Attach regional target columns for ROI-faithfulness using E1 component rules.
        for sp in ["val", "test"]:
            dfs[sp] = add_region_targets_if_possible(dfs[sp], e1_mod_for_region_targets)
        backbone_module = model.backbone.model
    else:
        mod, cfg, dfs, dsets, model, mean, std = load_e1_context(run_dir, script_path)
        backbone_module = model.encoder.model

    ckpt_path = run_dir / checkpoint_name
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = load_checkpoint_into_model(model, ckpt_path, device)

    print(f"[{kind.upper()}] run_dir={run_dir}", flush=True)
    print(f"[{kind.upper()}] checkpoint={ckpt_path} epoch={ckpt.get('epoch', 'NA')}", flush=True)
    print(f"[{kind.upper()}] diagnostics_out={out_dir}", flush=True)

    split_summaries: Dict[str, Any] = {}
    for split in args.splits:
        if split not in dsets:
            continue
        print(f"[{kind.upper()}] ROI ablation split={split}", flush=True)
        abl = run_roi_ablation(kind, model, dsets[split], dfs[split], device, roi_boxes, out_dir / f"roi_ablation_{split}.csv")
        cross = run_cross_view(kind, model, dsets[split], dfs[split], device, roi_boxes, out_dir / f"cross_view_consistency_{split}.csv")
        split_summaries[split] = summarize_ablation(abl, cross, kind, split)
        pd.DataFrame(split_summaries[split].get("per_region", [])).to_csv(out_dir / f"roi_faithfulness_by_region_{split}.csv", index=False, encoding="utf-8-sig")

        pred_csv = run_dir / f"predictions_{split}.csv"
        if pred_csv.exists() and args.gradcam:
            print(f"[{kind.upper()}] GradCAM split={split}", flush=True)
            gradcam_dir = out_dir / "gradcam" / split
            gdf = render_gradcam_cases(kind, model, backbone_module, dsets[split], pred_csv, mean, std, device, gradcam_dir, max_cases=args.max_gradcam_cases)
            split_summaries[split]["gradcam_files_n"] = int(len(gdf))
        elif not pred_csv.exists():
            print(f"[{kind.upper()}] WARNING predictions CSV not found for GradCAM case selection: {pred_csv}", flush=True)

    summary = {
        "run_kind": kind,
        "run_dir": str(run_dir),
        "checkpoint": checkpoint_name,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_epoch": int(ckpt.get("epoch", -1)) if isinstance(ckpt, dict) else None,
        "diagnostics_out": str(out_dir),
        "splits": split_summaries,
        "roi_boxes_used": roi_boxes,
        "test_set_note": "Diagnostics use locked trained checkpoints. Test diagnostics are post-hoc reporting only and were not used to tune checkpoints, thresholds, ROI boxes, lambda values, or architecture.",
    }
    write_json(summary, out_dir / "posthoc_diagnostic_summary.json")
    return summary


# =============================================================================
# Main
# =============================================================================
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Post-hoc GradCAM/ROI ablation diagnostics for D-lite and E1.")
    ap.add_argument("--dlite-run-dir", default=DEFAULT_DLITE_RUN_DIR)
    ap.add_argument("--e1-run-dir", default=DEFAULT_E1_RUN_DIR)
    ap.add_argument("--dlite-script", default="", help="Path to D-lite training script. If omitted, common defaults are tried.")
    ap.add_argument("--e1-script", default="", help="Path to E1 training script. If omitted, common defaults are tried.")
    ap.add_argument("--checkpoint", default="best_composite.pt")
    ap.add_argument("--which", default="both", choices=["both", "dlite", "e1"])
    ap.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    ap.add_argument("--max-gradcam-cases", type=int, default=16)
    ap.add_argument("--no-gradcam", dest="gradcam", action="store_false")
    ap.add_argument("--cpu", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    dlite_script = args.dlite_script or first_existing(DEFAULT_DLITE_SCRIPT_CANDIDATES)
    e1_script = args.e1_script or first_existing(DEFAULT_E1_SCRIPT_CANDIDATES)
    # Import E1 once for regional target computation, even for D-lite.
    e1_mod_for_region_targets = import_from_path(e1_script, "e1_region_target_mod")

    all_summaries = {}
    if args.which in ["both", "dlite"]:
        all_summaries["dlite"] = run_one("dlite", Path(args.dlite_run_dir), dlite_script, args.checkpoint, e1_mod_for_region_targets, args)
    if args.which in ["both", "e1"]:
        all_summaries["e1"] = run_one("e1", Path(args.e1_run_dir), e1_script, args.checkpoint, e1_mod_for_region_targets, args)

    combined_out = Path(args.e1_run_dir).parent / "R205_posthoc_diagnostics_combined_summary.json"
    write_json(all_summaries, combined_out)
    print("[DONE] Combined diagnostic summary:", combined_out, flush=True)


if __name__ == "__main__":
    main()
