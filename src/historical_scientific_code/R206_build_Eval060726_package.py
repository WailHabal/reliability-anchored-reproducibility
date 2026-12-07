# Sanitised historical scientific/deposition script.
# Local paths and identifiers were redacted for public deposition.
# Exact numerical reproduction requires the restricted institutional archive.

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build a compact Eval060726 diagnostic audit package for restricted internal use.

Creates:
  <REDACTED_HPC_OUTPUT_PATH>
      Eval060726_small_files.zip
      Visual audit/
      Eval060726_visual_audit.zip
      package_manifest.csv
      missing_files.txt

This script intentionally excludes .pt checkpoints and very large image dumps.
It collects small audit files and creates a selected visual audit subset only.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

# =============================================================================
# Fixed HPC paths for the current Melasma D-lite/E1 audit
# =============================================================================
OUTPUT_ROOT = Path("<REDACTED_HPC_OUTPUT_PATH>")
SCRIPT_ROOT = Path("<REDACTED_HPC_SCRIPT_PATH>")
EVAL_ROOT = OUTPUT_ROOT / "Eval060726"
SMALL_DIR = EVAL_ROOT / "small_files"
VISUAL_DIR = EVAL_ROOT / "Visual audit"

RUNS = {
    "D_lite": {
        "run_dir": OUTPUT_ROOT / "R202_D_lite_global_tailaware_seed42_20260517_230705",
        "label": "R202_D_lite_global_tailaware_seed42",
        "preferred_pred_cols": ["y_pred_total_direct", "y_pred_total", "pred", "prediction"],
    },
    "E1": {
        "run_dir": OUTPUT_ROOT / "R203_E1_region_guided_tailaware_seed42_train_20260518_034005",
        "label": "R203_E1_region_guided_tailaware_seed42",
        "preferred_pred_cols": ["y_pred_total_region_sum", "y_pred_total_direct", "y_pred_total", "pred", "prediction"],
    },
}

# Scripts to include if present. Missing ones are logged, not fatal.
SCRIPT_CANDIDATES = [
    SCRIPT_ROOT / "R202_D_lite_global_tailaware_seed42.py",
    SCRIPT_ROOT / "R202_D_lite_global_tailaware_seed42_FIXED.py",
    SCRIPT_ROOT / "R202_D_lite_global_tailaware_seed42_FIXED_v2.py",
    SCRIPT_ROOT / "R203_E1_region_guided_tailaware_seed42.py",
    SCRIPT_ROOT / "R205_posthoc_diagnostics_Dlite_E1.py",
    SCRIPT_ROOT / "R205_posthoc_diagnostics_Dlite_E1_NOARGS.py",
    SCRIPT_ROOT / "R204_simple_total_only_baseline_seed42.py",
    Path(__file__),
]

SMALL_FILE_PATTERNS = [
    "config.json", "summary.json", "summary_clean.json", "rerun_command.txt", "selection_rule.txt",
    "split_train.csv", "split_val.csv", "split_test.csv", "patient_severity_table.csv",
    "metrics_history.csv", "checkpoint_selection_table.csv",
    "predictions_train.csv", "predictions_val.csv", "predictions_test.csv",
    "prediction_metrics_overall.csv",
    "severity_metrics_*.csv", "risk_metrics_*.csv", "region_metrics_*.csv", "calibration_metrics_*.csv",
    "region_target_availability.json", "split_report.json", "reliability_reference.json",
]

DIAGNOSTIC_DIR_NAME = "posthoc_diagnostics_best_composite"
DIAGNOSTIC_SMALL_FILES = [
    "posthoc_diagnostic_summary.json", "diagnostic_case_selection.csv",
    "roi_ablation_results.csv", "roi_faithfulness_summary.json", "cross_view_consistency.csv",
]

# ROI boxes used for the overlay review and E1. Test images are not used to revise them.
ROI_BOXES = {
    "F_front":  (0.12, 0.02, 0.88, 0.30),
    "RM_front": (0.50, 0.22, 0.92, 0.74),
    "LM_front": (0.08, 0.22, 0.50, 0.74),
    "C_front":  (0.30, 0.66, 0.70, 0.94),
    "LM_left":  (0.12, 0.23, 0.88, 0.76),
    "RM_right": (0.12, 0.23, 0.88, 0.76),
}

FPR_LIMITS = [0.50, 0.30, 0.20, 0.10]

# =============================================================================
# Utility functions
# =============================================================================

def reset_dir(p: Path) -> None:
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def scrub_json_value(x: Any) -> Any:
    """Convert non-standard JSON values NaN/Inf to None recursively."""
    if isinstance(x, dict):
        return {str(k): scrub_json_value(v) for k, v in x.items()}
    if isinstance(x, list):
        return [scrub_json_value(v) for v in x]
    if isinstance(x, tuple):
        return [scrub_json_value(v) for v in x]
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return None
        return x
    if isinstance(x, (np.floating,)):
        xf = float(x)
        if math.isnan(xf) or math.isinf(xf):
            return None
        return xf
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def write_json_clean(obj: Any, path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(scrub_json_value(obj), f, indent=2, ensure_ascii=False, allow_nan=False)


def try_read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        text = path.read_text(encoding="utf-8")
        # tolerate old NaN-containing JSON-like files
        text = re.sub(r"\bNaN\b", "null", text)
        text = re.sub(r"\bInfinity\b", "null", text)
        text = re.sub(r"\b-Infinity\b", "null", text)
        return json.loads(text)
    except Exception:
        return None


def copy_file(src: Path, dst: Path, manifest: List[Dict[str, str]], missing: List[str], required: bool = False) -> bool:
    if src.exists() and src.is_file():
        ensure_dir(dst.parent)
        shutil.copy2(src, dst)
        manifest.append({"source": str(src), "destination": str(dst), "status": "copied"})
        return True
    msg = f"MISSING{' REQUIRED' if required else ''}: {src}"
    missing.append(msg)
    manifest.append({"source": str(src), "destination": str(dst), "status": "missing"})
    return False


def zip_dir(source_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in source_dir.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(source_dir.parent))


def detect_col(df: pd.DataFrame, candidates: List[str], required: bool = True) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise KeyError(f"None of these columns found: {candidates}. Available: {list(df.columns)}")
    return None


def safe_tag(s: Any, max_len: int = 80) -> str:
    s = "" if s is None else str(s)
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_")
    return (s[:max_len] or "case")


def resolve_image_path(value: Any, image_root: Optional[Path]) -> Optional[Path]:
    if value is None:
        return None
    s = str(value).strip()
    if not s or s.lower() == "nan":
        return None
    p = Path(s)
    if p.exists():
        return p
    if image_root is not None and not p.is_absolute():
        p2 = image_root / p
        if p2.exists():
            return p2
    return p


def get_image_root(run_dir: Path) -> Optional[Path]:
    cfg = try_read_json(run_dir / "config.json")
    if cfg is None:
        return None
    # D-lite config has paths.image_root; E1 may not, but scripts usually use <REDACTED_DATASET_ROOT>.
    if "paths" in cfg and isinstance(cfg["paths"], dict) and cfg["paths"].get("image_root"):
        return Path(cfg["paths"]["image_root"])
    return Path("<REDACTED_LOCAL_IMAGE_PATH>")


def open_or_placeholder(path: Optional[Path], size: Tuple[int, int] = (260, 260)) -> Image.Image:
    try:
        if path is not None and Path(path).exists():
            im = Image.open(path).convert("RGB")
            im.thumbnail(size, Image.LANCZOS)
            canvas = Image.new("RGB", size, (255, 255, 255))
            canvas.paste(im, ((size[0] - im.width)//2, (size[1] - im.height)//2))
            return canvas
    except Exception:
        pass
    im = Image.new("RGB", size, (245, 245, 245))
    draw = ImageDraw.Draw(im)
    draw.text((10, size[1]//2 - 10), "missing image", fill=(0, 0, 0))
    return im


def draw_roi(im: Image.Image, boxes: Dict[str, Tuple[float, float, float, float]], labels: Dict[str, str]) -> Image.Image:
    out = im.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    for key, box in boxes.items():
        x1, y1, x2, y2 = box
        xy = (int(x1*w), int(y1*h), int(x2*w), int(y2*h))
        draw.rectangle(xy, outline=(255, 0, 0), width=3)
        draw.text((xy[0] + 4, xy[1] + 4), labels.get(key, key), fill=(255, 0, 0))
    return out


def make_triplet(row: pd.Series, image_root: Optional[Path], out_path: Path, overlay: bool = False) -> None:
    cols = [c for c in ["img_path_1", "img_path_2", "img_path_3", "img_path1", "img_path2", "img_path3"] if c in row.index]
    # prefer canonical order if available
    if all(c in row.index for c in ["img_path_1", "img_path_2", "img_path_3"]):
        cols = ["img_path_1", "img_path_2", "img_path_3"]
    elif all(c in row.index for c in ["img_path1", "img_path2", "img_path3"]):
        cols = ["img_path1", "img_path2", "img_path3"]
    else:
        cols = cols[:3]
    while len(cols) < 3:
        cols.append("")
    views = []
    for idx, c in enumerate(cols[:3]):
        p = resolve_image_path(row.get(c, ""), image_root) if c else None
        im = open_or_placeholder(p, size=(260, 260))
        if overlay:
            if idx == 0:  # front
                boxes = {k: ROI_BOXES[k] for k in ["F_front", "RM_front", "LM_front", "C_front"]}
                labels = {"F_front":"F", "RM_front":"RM", "LM_front":"LM", "C_front":"C"}
            elif idx == 1:  # left
                boxes = {"LM_left": ROI_BOXES["LM_left"]}
                labels = {"LM_left":"LM"}
            else:  # right
                boxes = {"RM_right": ROI_BOXES["RM_right"]}
                labels = {"RM_right":"RM"}
            im = draw_roi(im, boxes, labels)
        views.append(im)
    header_h = 55
    canvas = Image.new("RGB", (260*3, 260+header_h), (255,255,255))
    for i, im in enumerate(views):
        canvas.paste(im, (i*260, header_h))
    draw = ImageDraw.Draw(canvas)
    title = f"visit={row.get('visit_id', row.get('visit_yyyymmdd', ''))} | patient={row.get('patient_group_id', row.get('patient_code', ''))}"
    draw.text((8, 8), title[:150], fill=(0,0,0))
    draw.text((8, 28), "front | left | right", fill=(0,0,0))
    ensure_dir(out_path.parent)
    canvas.save(out_path)


def classification_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> Dict[str, Any]:
    pred = prob >= threshold
    pos = y_true == 1
    tp = int(np.sum(pos & pred))
    fp = int(np.sum(~pos & pred))
    tn = int(np.sum(~pos & ~pred))
    fn = int(np.sum(pos & ~pred))
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    ppv = tp / (tp + fp) if (tp + fp) else np.nan
    npv = tn / (tn + fn) if (tn + fn) else np.nan
    fpr = fp / (fp + tn) if (fp + tn) else np.nan
    beta2 = 4.0
    f2 = (1+beta2)*ppv*sens/(beta2*ppv+sens) if np.isfinite(ppv) and np.isfinite(sens) and (beta2*ppv+sens)>0 else 0.0
    return {"threshold": threshold, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "sensitivity": sens, "specificity": spec, "ppv": ppv, "npv": npv, "fpr": fpr, "f2": f2}


def risk_threshold_tables(model_key: str, run_dir: Path, dest_dir: Path) -> None:
    pred_val = run_dir / "predictions_val.csv"
    pred_test = run_dir / "predictions_test.csv"
    if not (pred_val.exists() and pred_test.exists()):
        return
    val = pd.read_csv(pred_val, encoding="utf-8-sig")
    test = pd.read_csv(pred_test, encoding="utf-8-sig")
    y_col = detect_col(val, ["true_high20", "y_true_high20"], required=False)
    if y_col is None:
        total_col = detect_col(val, ["y_true_total", "MASI_total_mean", "y_true"], required=True)
        val_y = (pd.to_numeric(val[total_col], errors="coerce").fillna(-999).to_numpy() > 20).astype(int)
        test_total_col = detect_col(test, ["y_true_total", "MASI_total_mean", "y_true"], required=True)
        test_y = (pd.to_numeric(test[test_total_col], errors="coerce").fillna(-999).to_numpy() > 20).astype(int)
    else:
        val_y = pd.to_numeric(val[y_col], errors="coerce").fillna(0).astype(int).to_numpy()
        test_y = pd.to_numeric(test[y_col], errors="coerce").fillna(0).astype(int).to_numpy()
    prob_col = detect_col(val, ["risk_prob_high20", "risk_prob", "high20_prob"], required=True)
    val_prob = pd.to_numeric(val[prob_col], errors="coerce").fillna(0).to_numpy(dtype=float)
    test_prob = pd.to_numeric(test[prob_col], errors="coerce").fillna(0).to_numpy(dtype=float)
    thresholds = np.unique(np.concatenate([np.linspace(0, 1, 201), val_prob]))
    sweep_rows = []
    for t in thresholds:
        row = {"model": model_key, "split": "val", **classification_metrics(val_y, val_prob, float(t))}
        sweep_rows.append(row)
    sweep = pd.DataFrame(sweep_rows).sort_values("threshold")
    sweep.to_csv(dest_dir / "risk_threshold_sweep_table.csv", index=False, encoding="utf-8-sig")

    # F2-selected threshold on validation only.
    best = sweep.sort_values(["f2", "sensitivity", "specificity"], ascending=[False, False, False]).iloc[0].to_dict()
    f2_thr = float(best["threshold"])
    rows = []
    for split_name, y, p in [("val", val_y, val_prob), ("test", test_y, test_prob)]:
        rows.append({"model": model_key, "threshold_rule": "F2_selected_on_validation", "split": split_name,
                     **classification_metrics(y, p, f2_thr)})
    pd.DataFrame(rows).to_csv(dest_dir / "F2_selected_threshold_table.csv", index=False, encoding="utf-8-sig")

    # Constrained FPR selected on validation only, then applied to test.
    crows = []
    for limit in FPR_LIMITS:
        allowed = sweep[sweep["fpr"] <= limit].copy()
        if len(allowed) == 0:
            # fallback: strictest threshold available
            chosen = sweep.sort_values("fpr", ascending=True).iloc[0].to_dict()
        else:
            # choose highest sensitivity, then F2, then lower FPR, then higher threshold
            chosen = allowed.sort_values(["sensitivity", "f2", "fpr", "threshold"], ascending=[False, False, True, False]).iloc[0].to_dict()
        thr = float(chosen["threshold"])
        for split_name, y, p in [("val", val_y, val_prob), ("test", test_y, test_prob)]:
            crows.append({"model": model_key, "threshold_rule": f"validation_FPR_le_{limit:.2f}", "split": split_name,
                          "validation_fpr_limit": limit, **classification_metrics(y, p, thr)})
    pd.DataFrame(crows).to_csv(dest_dir / "constrained_FPR_threshold_table.csv", index=False, encoding="utf-8-sig")


def copy_small_files(manifest: List[Dict[str, str]], missing: List[str]) -> None:
    reset_dir(SMALL_DIR)
    # Per-model files
    for model_key, info in RUNS.items():
        run_dir = info["run_dir"]
        dest = SMALL_DIR / model_key
        ensure_dir(dest)
        if not run_dir.exists():
            missing.append(f"MISSING RUN DIR: {run_dir}")
            continue
        for pat in SMALL_FILE_PATTERNS:
            matches = sorted(run_dir.glob(pat))
            if not matches:
                missing.append(f"MISSING {model_key}: {run_dir / pat}")
            for src in matches:
                if src.suffix == ".pt":
                    continue
                copy_file(src, dest / src.name, manifest, missing)
                # Add NaN-free copy for JSON if needed.
                if src.suffix.lower() == ".json":
                    obj = try_read_json(src)
                    if obj is not None:
                        write_json_clean(obj, dest / f"{src.stem}_clean.json")
        # Diagnostic files
        diag = run_dir / DIAGNOSTIC_DIR_NAME
        diag_dest = dest / "posthoc_diagnostics_best_composite"
        for name in DIAGNOSTIC_SMALL_FILES:
            copy_file(diag / name, diag_dest / name, manifest, missing)
        # Generate threshold tables from predictions.
        try:
            risk_threshold_tables(model_key, run_dir, dest)
        except Exception as e:
            missing.append(f"FAILED risk threshold tables for {model_key}: {e}")
    # Scripts
    scripts_dest = SMALL_DIR / "scripts"
    ensure_dir(scripts_dest)
    for sp in SCRIPT_CANDIDATES:
        copy_file(sp, scripts_dest / sp.name, manifest, missing)


def find_matching_pngs(diag_dir: Path, visit_id: str, patient_id: str = "", limit: int = 8) -> List[Path]:
    if not diag_dir.exists():
        return []
    tags = [safe_tag(visit_id), safe_tag(patient_id)]
    tags = [t for t in tags if t and t != "case"]
    all_png = list(diag_dir.rglob("*.png")) + list(diag_dir.rglob("*.jpg")) + list(diag_dir.rglob("*.jpeg"))
    out = []
    for p in all_png:
        name = p.name
        if any(t in name for t in tags):
            out.append(p)
    # Prefer GradCAM-related names first.
    out = sorted(out, key=lambda p: (0 if "grad" in p.name.lower() or "cam" in p.name.lower() else 1, str(p)))
    return out[:limit]


def create_summary_table(row: pd.Series, pred_col: str, out_path: Path, model_key: str, category: str) -> None:
    wanted = [
        "split", "patient_group_id", "patient_code", "visit_id", "visit_yyyymmdd",
        "MASI_total_mean", "y_true_total", pred_col, "residual_direct", "residual_region_sum",
        "abs_error_direct", "abs_error_region_sum", "risk_prob_high20", "risk_pred_high20", "true_high20",
        "pred_region_F", "pred_region_RM", "pred_region_LM", "pred_region_C",
        "reg_pred_gt18", "reg_pred_gt20"
    ]
    data = {"model": model_key, "audit_category": category}
    for c in wanted:
        if c in row.index:
            v = row.get(c)
            if isinstance(v, (np.floating, float)) and (np.isnan(v) or np.isinf(v)):
                v = None
            data[c] = v
    ensure_dir(out_path.parent)
    pd.DataFrame([data]).to_csv(out_path.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    write_json_clean(data, out_path.with_suffix(".json"))


def load_predictions_combined(run_dir: Path) -> Optional[pd.DataFrame]:
    dfs = []
    for split in ["train", "val", "test"]:
        p = run_dir / f"predictions_{split}.csv"
        if p.exists():
            df = pd.read_csv(p, encoding="utf-8-sig")
            df["split"] = split
            dfs.append(df)
    if not dfs:
        return None
    return pd.concat(dfs, ignore_index=True)


def select_cases(df: pd.DataFrame, pred_col: str) -> Dict[str, pd.DataFrame]:
    true_col = detect_col(df, ["y_true_total", "MASI_total_mean", "y_true"], required=True)
    df = df.copy()
    df[true_col] = pd.to_numeric(df[true_col], errors="coerce")
    df[pred_col] = pd.to_numeric(df[pred_col], errors="coerce")
    if "risk_prob_high20" in df.columns:
        df["risk_prob_high20"] = pd.to_numeric(df["risk_prob_high20"], errors="coerce").fillna(0)
    else:
        df["risk_prob_high20"] = 0.0
    # prefer existing abs error; otherwise compute
    err_col = detect_col(df, ["abs_error_region_sum", "abs_error_direct", "abs_error"], required=False)
    if err_col is None:
        df["_abs_error"] = (df[pred_col] - df[true_col]).abs()
        err_col = "_abs_error"
    else:
        df[err_col] = pd.to_numeric(df[err_col], errors="coerce")
    # Select from val/test where possible for visual audit; train only if insufficient.
    vt = df[df["split"].isin(["val", "test"])].copy()
    selected: Dict[str, pd.DataFrame] = {}
    selected["low_MASI_5"] = vt[vt[true_col] <= 10].sort_values(true_col).head(5)
    selected["medium_MASI_5"] = vt[(vt[true_col] > 10) & (vt[true_col] <= 20)].sort_values(true_col).head(5)
    selected["all_val_test_MASI_gt20"] = vt[vt[true_col] > 20].sort_values(["split", true_col], ascending=[True, False])
    false_high = vt[(vt[true_col] <= 20) & ((vt.get("risk_pred_high20", 0) == 1) | (vt["risk_prob_high20"] >= vt["risk_prob_high20"].quantile(0.80)))]
    selected["top10_false_high_risk"] = false_high.sort_values("risk_prob_high20", ascending=False).head(10)
    selected["top10_high_error"] = vt.sort_values(err_col, ascending=False).head(10)
    selected["typical_correct_mild_moderate_5"] = vt[(vt[true_col] <= 20)].sort_values(err_col, ascending=True).head(5)
    return selected


def create_case_visuals(model_key: str, row: pd.Series, category: str, rank: int, pred_col: str, run_dir: Path, out_base: Path) -> None:
    image_root = get_image_root(run_dir)
    visit_id = str(row.get("visit_id", row.get("visit_yyyymmdd", f"case{rank}")))
    patient_id = str(row.get("patient_group_id", row.get("patient_code", "")))
    case_dir = out_base / model_key / category / f"{rank:02d}_{safe_tag(row.get('split',''))}_{safe_tag(visit_id)}"
    ensure_dir(case_dir)
    make_triplet(row, image_root, case_dir / "original_three_view_triplet.png", overlay=False)
    make_triplet(row, image_root, case_dir / "ROI_overlay_triplet.png", overlay=True)
    create_summary_table(row, pred_col, case_dir / "prediction_risk_summary", model_key, category)
    # Copy matching GradCAM / diagnostic panels if present.
    diag = run_dir / DIAGNOSTIC_DIR_NAME
    matches = find_matching_pngs(diag, visit_id, patient_id, limit=10)
    if matches:
        for src in matches:
            copy_file(src, case_dir / f"diagnostic_{src.name}", [], [])
    else:
        (case_dir / "NO_MATCHING_GRADCAM_PANEL_FOUND.txt").write_text(
            "No matching GradCAM/diagnostic PNG was found by visit_id/patient_id. "
            "Check the full posthoc diagnostics folder if needed.\n", encoding="utf-8")
    # Per-case ROI ablation row if available.
    ab = diag / "roi_ablation_results.csv"
    if ab.exists():
        try:
            abdf = pd.read_csv(ab, encoding="utf-8-sig")
            mask = pd.Series([False] * len(abdf))
            for c in ["visit_id", "visit_yyyymmdd", "patient_group_id", "patient_code"]:
                if c in abdf.columns:
                    targets = [visit_id, patient_id]
                    mask = mask | abdf[c].astype(str).isin(targets)
            sub = abdf[mask]
            if len(sub):
                sub.to_csv(case_dir / "roi_ablation_summary_rows.csv", index=False, encoding="utf-8-sig")
            else:
                (case_dir / "NO_ROI_ABLATION_ROW_FOUND.txt").write_text("No matching row in roi_ablation_results.csv.\n", encoding="utf-8")
        except Exception as e:
            (case_dir / "ROI_ABLATION_ROW_ERROR.txt").write_text(str(e), encoding="utf-8")


def build_visual_audit(missing: List[str]) -> None:
    reset_dir(VISUAL_DIR)
    for model_key, info in RUNS.items():
        run_dir = info["run_dir"]
        df = load_predictions_combined(run_dir)
        if df is None:
            missing.append(f"No predictions found for visual audit: {model_key}")
            continue
        pred_col = detect_col(df, info["preferred_pred_cols"], required=False)
        if pred_col is None:
            # Try any y_pred column.
            ypreds = [c for c in df.columns if c.startswith("y_pred")]
            if not ypreds:
                missing.append(f"No prediction column found for visual audit: {model_key}")
                continue
            pred_col = ypreds[0]
        selections = select_cases(df, pred_col)
        summary_rows = []
        for category, sub in selections.items():
            if len(sub) == 0:
                missing.append(f"No cases selected for {model_key}/{category}")
                continue
            for rank, (_, row) in enumerate(sub.iterrows(), start=1):
                create_case_visuals(model_key, row, category, rank, pred_col, run_dir, VISUAL_DIR)
                summary_rows.append({
                    "model": model_key, "category": category, "rank": rank,
                    "split": row.get("split", ""),
                    "visit_id": row.get("visit_id", row.get("visit_yyyymmdd", "")),
                    "patient_group_id": row.get("patient_group_id", row.get("patient_code", "")),
                    "prediction_column": pred_col,
                })
        if summary_rows:
            pd.DataFrame(summary_rows).to_csv(VISUAL_DIR / model_key / "visual_audit_case_index.csv", index=False, encoding="utf-8-sig")


def write_checkpoint_inventory(manifest: List[Dict[str, str]], missing: List[str]) -> None:
    rows = []
    for model_key, info in RUNS.items():
        run_dir = info["run_dir"]
        for p in sorted(run_dir.glob("*.pt")):
            rows.append({"model": model_key, "checkpoint": p.name, "path": str(p), "size_MB": round(p.stat().st_size / (1024*1024), 2)})
    inv_path = SMALL_DIR / "checkpoint_file_inventory.csv"
    pd.DataFrame(rows).to_csv(inv_path, index=False, encoding="utf-8-sig")
    txt = ["Checkpoint .pt files are present on HPC but intentionally excluded from Eval060726_small_files.zip due to size.", ""]
    for r in rows:
        txt.append(f"{r['model']}\t{r['checkpoint']}\t{r['size_MB']} MB\t{r['path']}")
    (SMALL_DIR / "checkpoint_file_inventory.txt").write_text("\n".join(txt) + "\n", encoding="utf-8")


def main() -> None:
    reset_dir(EVAL_ROOT)
    ensure_dir(SMALL_DIR)
    ensure_dir(VISUAL_DIR)
    manifest: List[Dict[str, str]] = []
    missing: List[str] = []

    copy_small_files(manifest, missing)
    write_checkpoint_inventory(manifest, missing)
    build_visual_audit(missing)

    # Write manifest and missing log.
    pd.DataFrame(manifest).to_csv(EVAL_ROOT / "package_manifest.csv", index=False, encoding="utf-8-sig")
    (EVAL_ROOT / "missing_files.txt").write_text("\n".join(missing) + ("\n" if missing else ""), encoding="utf-8")

    # Summary memo.
    memo = f"""Eval060726 compact audit package created.

Contents:
- Eval060726_small_files.zip: CSV/JSON/TXT/scripts and generated risk-threshold tables, no .pt checkpoints.
- Visual audit/: selected case folders for low/medium/high MASI, false-high risk, high-error, and typical mild/moderate cases.
- Eval060726_visual_audit.zip: zipped copy of the selected visual audit folder.
- package_manifest.csv: copied-file inventory.
- missing_files.txt: missing optional/required items to review.

D-lite run folder: {RUNS['D_lite']['run_dir']}
E1 run folder: {RUNS['E1']['run_dir']}

The test set was not used to choose ROI boxes or thresholds; threshold tables select thresholds on validation and then apply them to test.
"""
    (EVAL_ROOT / "README_Eval060726.txt").write_text(memo, encoding="utf-8")

    # Zip small files and visual audit.
    zip_dir(SMALL_DIR, EVAL_ROOT / "Eval060726_small_files.zip")
    zip_dir(VISUAL_DIR, EVAL_ROOT / "Eval060726_visual_audit.zip")

    print("[DONE] Eval060726 package created:", EVAL_ROOT)
    print("[ZIP]", EVAL_ROOT / "Eval060726_small_files.zip")
    print("[ZIP]", EVAL_ROOT / "Eval060726_visual_audit.zip")
    print("[CHECK] Missing file list:", EVAL_ROOT / "missing_files.txt")


if __name__ == "__main__":
    main()
