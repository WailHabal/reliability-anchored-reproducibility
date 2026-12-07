#!/usr/bin/env python3
"""Shared utilities for the Supplementary Figure S6 embedding-resolution audit."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, roc_auc_score

FORBIDDEN_SHAREABLE_COLUMNS = {
    "patient_name", "patient_id", "patient_group_id", "patient_global_id",
    "patient_code", "patient_no", "name_key", "_namekey", "patient_norm",
    "visit_date", "visit_yyyymmdd", "img_path_1", "img_path_2", "img_path_3",
    "img_path_1_resolved", "img_path_2_resolved", "img_path_3_resolved",
}


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))



def _json_default_for_wail_patch(obj):
    # Convert numpy/Python objects to JSON-safe values.
    try:
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except Exception:
        pass

    if isinstance(obj, Path):
        return str(obj)

    try:
        return obj.item()
    except Exception:
        pass

    return str(obj)

def write_json(obj: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default_for_wail_patch), encoding="utf-8")


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_hash(value: str, salt: str, prefix: str) -> str:
    digest = hashlib.sha256((salt + "|" + str(value)).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def load_or_create_salt(path: str | Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        value = path.read_text(encoding="utf-8").strip()
        if len(value) < 16:
            raise ValueError(f"De-identification salt is too short: {path}")
        return value
    value = hashlib.sha256(np.random.bytes(64)).hexdigest()
    path.write_text(value + "\n", encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        pass
    return value


def ensure_no_forbidden_columns(df: pd.DataFrame) -> None:
    bad = sorted(set(df.columns) & FORBIDDEN_SHAREABLE_COLUMNS)
    if bad:
        raise ValueError(f"Shareable metadata contains forbidden identifiers: {bad}")


def pearson_safe(y: Sequence[float], p: Sequence[float]) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    if len(y) < 3 or np.std(y) == 0 or np.std(p) == 0:
        return float("nan")
    return float(np.corrcoef(y, p)[0, 1])


def regression_slope(y: Sequence[float], p: Sequence[float]) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    if len(y) < 3 or np.var(y) == 0:
        return float("nan")
    return float(np.cov(y, p, ddof=0)[0, 1] / np.var(y))


def binary_metrics(y: Sequence[int], score: Sequence[float]) -> dict:
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    mask = np.isfinite(score)
    y, score = y[mask], score[mask]
    if len(np.unique(y)) < 2:
        return {"n": len(y), "n_pos": int(y.sum()), "n_neg": int((1-y).sum()), "auroc": np.nan, "auprc": np.nan}
    return {
        "n": int(len(y)), "n_pos": int(y.sum()), "n_neg": int((1-y).sum()),
        "auroc": float(roc_auc_score(y, score)),
        "auprc": float(average_precision_score(y, score)),
    }


def regression_metrics(y: Sequence[float], p: Sequence[float]) -> dict:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    if len(y) == 0:
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "pearson": np.nan, "slope": np.nan, "bias": np.nan}
    return {
        "n": int(len(y)),
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(math.sqrt(mean_squared_error(y, p))),
        "pearson": pearson_safe(y, p),
        "slope": regression_slope(y, p),
        "bias": float(np.mean(p-y)),
    }


def percentile_ci(values: Iterable[float], alpha: float = 0.05) -> tuple[float, float]:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return np.nan, np.nan
    return float(np.quantile(arr, alpha/2)), float(np.quantile(arr, 1-alpha/2))


def get_repeat_fold_from_path(path: str | Path) -> tuple[int, int]:
    path = Path(path)
    rep = next((int(x.name.split("_")[-1]) for x in path.parents if x.name.startswith("repeat_")), None)
    fold = next((int(x.name.split("_")[-1]) for x in path.parents if x.name.startswith("fold_")), None)
    if rep is None or fold is None:
        raise ValueError(f"Could not infer repeat/fold from {path}")
    return rep, fold


def load_export_dir(path: str | Path) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict]:
    path = Path(path)
    meta = pd.read_csv(path / "metadata_deidentified.csv")
    ensure_no_forbidden_columns(meta)
    arrays = dict(np.load(path / "embeddings.npz", allow_pickle=False))
    prov = read_json(path / "provenance.json")
    n = len(meta)
    for k, arr in arrays.items():
        if arr.shape[0] != n:
            raise ValueError(f"Row mismatch in {path}: {k} has {arr.shape[0]}, metadata has {n}")
    return meta, arrays, prov


def discover_export_dirs(root: str | Path) -> list[Path]:
    root = Path(root)
    dirs = sorted({p.parent for p in root.glob("repeat_*/fold_*/metadata_deidentified.csv")})
    if not dirs:
        raise FileNotFoundError(f"No embedding export directories found below {root}")
    return dirs


def choose_date_column(df: pd.DataFrame) -> str:
    for c in ["visit_yyyymmdd", "visit_date"]:
        if c in df.columns:
            return c
    raise ValueError("No visit date column found")


def add_visit_order(df: pd.DataFrame, patient_col: str = "patient_group_id") -> pd.DataFrame:
    out = df.copy()
    date_col = choose_date_column(out)
    dt = pd.to_datetime(out[date_col].astype(str), errors="coerce")
    if dt.isna().any():
        raise ValueError(f"Could not parse {int(dt.isna().sum())} visit dates in {date_col}")
    out["_date_internal"] = dt
    out = out.sort_values([patient_col, "_date_internal", "visit_id"]).copy()
    out["visit_order"] = out.groupby(patient_col).cumcount() + 1
    out["days_since_first"] = out.groupby(patient_col)["_date_internal"].transform(lambda s: (s-s.min()).dt.days)
    return out


def patient_cluster_bootstrap(df: pd.DataFrame, patient_col: str, n_boot: int, seed: int):
    """Yield bootstrap samples retaining all rows/repeats for sampled patients."""
    rng = np.random.default_rng(seed)
    patients = np.asarray(sorted(df[patient_col].astype(str).unique()))
    groups = {p: df[df[patient_col].astype(str) == p] for p in patients}
    for _ in range(int(n_boot)):
        sampled = rng.choice(patients, size=len(patients), replace=True)
        parts = []
        for i, p in enumerate(sampled):
            part = groups[p].copy()
            part["_boot_instance"] = i
            parts.append(part)
        yield pd.concat(parts, ignore_index=True)
