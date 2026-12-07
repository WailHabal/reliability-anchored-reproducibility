#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
R09 restricted source-data and image-metadata audit for the Melasma/JAMIA Supplement.

Purpose
-------
Generate aggregate-only deliverables for Supplementary sections S1-S3:

A. Supplement_Data_Audit_Summary.docx
B. Supplement_Data_Audit_Aggregates.xlsx
C. Supplement_Data_Audit_Provenance.txt

This script does NOT train, modify, load, or rerun ML models.
It only reads restricted source manifests/tables and final analytic image files.

Important governance rule
-------------------------
Do not put participant-level outputs, identifiers, raw dates, raw filenames, raw paths, clinical records,
or images into public GitHub/Zenodo. This script writes aggregate summaries only.

How to run
----------
Run from the restricted machine/HPC environment that has:
  1) the final checkpoint_1_clean_361 split/manifest CSVs;
  2) the restricted source tables if available;
  3) the final analytic image files.

No command-line arguments are needed.

Optional environment variables:
  MELASMA_SPLIT_DIR     Override final checkpoint_1_clean_361 directory.
  MELASMA_IMAGE_ROOT    Override image root used to resolve relative/absolute paths.
  MELASMA_SOURCE_ROOTS  Semicolon-separated list of folders to scan for source manifests/audit tables.
  MELASMA_AUDIT_OUT     Output directory.
"""

from __future__ import annotations

import os
import re
import sys
import math
import json
import hashlib
import platform
import traceback
from pathlib import Path
from datetime import datetime
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from PIL import Image, ExifTags
except Exception as e:
    Image = None
    ExifTags = None

try:
    from docx import Document
    from docx.shared import Inches, Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH
except Exception:
    Document = None

try:
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Border, Side, Alignment
    from openpyxl.utils import get_column_letter
except Exception:
    openpyxl = None


# =============================================================================
# Configuration
# =============================================================================

CANDIDATE_SPLIT_DIRS = [
    Path(os.environ.get("MELASMA_SPLIT_DIR", "")) if os.environ.get("MELASMA_SPLIT_DIR") else None,
    Path("<RESTRICTED_R09_PATH_06>"),
    Path("<RESTRICTED_R09_PATH_07>"),
    Path("<RESTRICTED_R09_PATH_08>"),
    Path(r"<RESTRICTED_R09_PATH_09>"),
    Path(r"<RESTRICTED_R09_PATH_10>"),
]

CANDIDATE_IMAGE_ROOTS = [
    Path(os.environ.get("MELASMA_IMAGE_ROOT", "")) if os.environ.get("MELASMA_IMAGE_ROOT") else None,
    Path("<RESTRICTED_R09_PATH_11>"),
    Path("<RESTRICTED_R09_PATH_12>"),
    Path(r"<RESTRICTED_R09_PATH_02>"),
    Path(r"<RESTRICTED_R09_PATH_13>"),
]

if os.environ.get("MELASMA_SOURCE_ROOTS"):
    CANDIDATE_SOURCE_ROOTS = [Path(p) for p in os.environ["MELASMA_SOURCE_ROOTS"].split(";") if p.strip()]
else:
    CANDIDATE_SOURCE_ROOTS = [
        Path("<RESTRICTED_R09_PATH_14>"),
        Path("<RESTRICTED_R09_PATH_15>"),
        Path("<RESTRICTED_R09_PATH_16>"),
        Path(r"<RESTRICTED_R09_PATH_04>"),
        Path(r"<RESTRICTED_R09_PATH_17>"),
    ]

DEFAULT_OUT_DIRS = [
    Path(os.environ.get("MELASMA_AUDIT_OUT", "")) if os.environ.get("MELASMA_AUDIT_OUT") else None,
    Path("<RESTRICTED_R09_PATH_18>"),
    Path(r"<RESTRICTED_R09_PATH_19>"),
    Path.cwd() / "09_restricted_supplement_data_audit",
]

EXPECTED_FINAL_PATIENTS = 132
EXPECTED_FINAL_VISITS = 361
EXPECTED_VIEWS = {"frontal", "left", "right"}

MAX_TABLE_FILE_MB = 250
MAX_EXCEL_SHEETS_PER_FILE = 30
MAX_SOURCE_SCAN_FILES = 400

IMAGE_EXTS = {".jpg", ".jpeg", ".JPG", ".JPEG"}
TABLE_EXTS = {".csv", ".tsv", ".xlsx", ".xls"}
TEXT_EXTS = {".py", ".txt", ".md", ".sh", ".json", ".yaml", ".yml", ".csv", ".out", ".err", ".log"}


# =============================================================================
# General utilities
# =============================================================================

def first_existing(paths: Iterable[Optional[Path]], kind: str) -> Optional[Path]:
    for p in paths:
        if p and str(p) and p.exists():
            print(f"[FOUND] {kind}: {p}", flush=True)
            return p
    print(f"[WARN] No existing {kind} found among configured candidates.", flush=True)
    return None


def safe_mkdir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_table(path: Path, sheet: Optional[str] = None, nrows: Optional[int] = None) -> Optional[pd.DataFrame]:
    try:
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path, dtype=str, low_memory=False, nrows=nrows)
        if path.suffix.lower() == ".tsv":
            return pd.read_csv(path, sep="\t", dtype=str, low_memory=False, nrows=nrows)
        if path.suffix.lower() in {".xlsx", ".xls"}:
            return pd.read_excel(path, sheet_name=sheet if sheet is not None else 0, dtype=str, nrows=nrows)
    except Exception as e:
        print(f"[WARN] Could not read {path} sheet={sheet}: {e}", flush=True)
        return None
    return None


def list_candidate_tables(root_dirs: Iterable[Path]) -> List[Path]:
    paths = []
    seen = set()
    for root in root_dirs:
        if not root or not root.exists():
            continue
        try:
            for p in root.rglob("*"):
                if len(paths) >= MAX_SOURCE_SCAN_FILES:
                    break
                if p.is_file() and p.suffix.lower() in TABLE_EXTS:
                    try:
                        if p.stat().st_size > MAX_TABLE_FILE_MB * 1024 * 1024:
                            continue
                    except Exception:
                        pass
                    key = str(p.resolve()) if p.exists() else str(p)
                    if key not in seen:
                        seen.add(key)
                        paths.append(p)
        except Exception as e:
            print(f"[WARN] Could not scan {root}: {e}", flush=True)
    return paths


def norm_col(c: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")


def pick_col(columns: Iterable[str], candidates: List[str], contains: Optional[List[str]] = None) -> Optional[str]:
    cols = list(columns)
    norm_map = {norm_col(c): c for c in cols}
    for cand in candidates:
        if norm_col(cand) in norm_map:
            return norm_map[norm_col(cand)]
    if contains:
        for c in cols:
            lc = str(c).lower()
            if any(tok.lower() in lc for tok in contains):
                return c
    return None

def pick_age_col(columns: Iterable[str]) -> Optional[str]:
    """Pick a genuine age field. Deliberately excludes n_images/image/stage fields."""
    cols = list(columns)
    exact = {
        "age", "patient_age", "age_years", "age_yrs", "age_at_visit",
        "age_at_visit_years", "first_visit_age", "age_first_visit",
        "年齡", "年龄"
    }
    bad_tokens = ["image", "images", "img", "n_images", "stage", "usage", "package", "message"]
    for c in cols:
        n = norm_col(c)
        if n in exact and not any(b in n for b in bad_tokens):
            return c
    for c in cols:
        n = norm_col(c)
        raw = str(c)
        if any(b in n for b in bad_tokens):
            continue
        if re.search(r"(^|_)age($|_years$|_yrs$|_at_visit$|_first_visit$)", n) or raw in {"年齡", "年龄"}:
            return c
    return None


def pick_sex_col(columns: Iterable[str]) -> Optional[str]:
    cols = list(columns)
    exact = {"sex", "gender", "patient_sex", "patient_gender", "性別", "性别"}
    for c in cols:
        n = norm_col(c)
        if n in exact or str(c) in {"性別", "性别"}:
            return c
    for c in cols:
        n = norm_col(c)
        if re.search(r"(^|_)(sex|gender)($|_)", n):
            return c
    return None


def source_priority_score(path: str, sheet: str = "") -> int:
    """Lower is better. Prefer raw/source/manifest/patient files over outputs/predictions."""
    s = (str(path) + " " + str(sheet)).lower()
    score = 100
    for tok in ["raw", "source", "original", "clinic", "clinical", "patient", "demographic", "metadata", "manifest", "label", "masi"]:
        if tok in s:
            score -= 5
    for tok in ["output", "predictions", "prediction", "oof", "out_of_fold", "metrics", "bootstrap", "figure", "figures", "08c", "08d", "run_", "checkpoint_selection"]:
        if tok in s:
            score += 30
    return score


def recover_patient_values_from_sources(
    final_df: pd.DataFrame,
    patient_col: str,
    source_tables: List[Dict[str, Any]],
    col_picker,
    value_name: str,
    final_first_df: Optional[pd.DataFrame] = None,
) -> Tuple[Optional[pd.Series], Dict[str, Any]]:
    """Recover one patient-level variable from linkable source tables without writing identifiers."""
    final_patient_set = set(final_df[patient_col].astype(str))
    denom = len(final_patient_set)
    candidates = []
    for item in source_tables:
        df = item.get("df")
        if df is None or df.empty:
            continue
        target_col = col_picker(df.columns)
        if not target_col:
            continue
        src_patient_col = pick_col(
            df.columns,
            ["patient_group_id", "patient_id", "patient_global_id", "patient_code", "name_key", "patient_name", "group_id"],
            contains=["patient"]
        )
        if not src_patient_col:
            continue
        overlap = final_patient_set & set(df[src_patient_col].astype(str))
        if len(overlap) >= max(10, int(0.50 * denom)):
            candidates.append((source_priority_score(item["source"], item.get("sheet", "")), item, df, src_patient_col, target_col, len(overlap)))
    if not candidates:
        return None, {"recoverability": f"No linkable source table found for {value_name}."}

    candidates.sort(key=lambda x: (x[0], -x[5]))
    _, item, df, src_patient_col, target_col, overlap_n = candidates[0]
    sub = df[df[src_patient_col].astype(str).isin(final_patient_set)].copy()

    # If source has a visit/date column and final_first_df is available, approximate first eligible source record by date.
    src_date_col = pick_col(sub.columns, ["visit_yyyymmdd", "visit_date", "date", "capture_date"], contains=["date", "yyyymmdd"])
    if src_date_col:
        sub["__date_for_sort"] = parse_date_series(sub[src_date_col])
        sub = sub.sort_values([src_patient_col, "__date_for_sort"], na_position="last")
    values = sub.groupby(src_patient_col)[target_col].first()
    values.index = values.index.astype(str)

    # Align to all final patients without exposing IDs.
    aligned = pd.Series(index=sorted(final_patient_set), dtype=object)
    aligned.loc[values.index.intersection(aligned.index)] = values.loc[values.index.intersection(aligned.index)]
    meta = {
        "recoverability": "Recovered from explicit linkable source field.",
        "source": str(item["source"]),
        "sheet": str(item.get("sheet", "")),
        "patient_field": src_patient_col,
        "value_field": target_col,
        "overlapping_final_patients": int(overlap_n),
        "source_date_field_used_for_ordering": src_date_col or "",
    }
    return aligned, meta


def is_derived_modelling_output(path: str) -> bool:
    s = str(path).lower().replace("\\", "/")
    derived_terms = [
        "oof", "out_of_fold", "prediction", "predictions", "metrics", "bootstrap",
        "figure", "figures", "08c", "08d", "08b", "08a", "output", "checkpoint_selection",
        "severity_metrics", "risk", "embedding", "probe"
    ]
    basename = Path(path).name.lower()
    if basename.startswith("split_"):
        return True
    return any(t in s for t in derived_terms)



def to_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.extract(r"(-?\d+(?:\.\d+)?)", expand=False), errors="coerce")


def parse_date_series(s: pd.Series) -> pd.Series:
    ss = s.astype(str).str.strip()
    # Prefer YYYYMMDD when present.
    extracted = ss.str.extract(r"(\d{8})", expand=False)
    out = pd.to_datetime(extracted, format="%Y%m%d", errors="coerce")
    mask = out.isna()
    if mask.any():
        out.loc[mask] = pd.to_datetime(ss.loc[mask], errors="coerce", dayfirst=False)
    return out


def fmt_n_pct(n: int, denom: int) -> str:
    pct = 100 * n / denom if denom else np.nan
    return f"{n} ({pct:.1f}%)" if denom else f"{n}"


def q1_q3(values: pd.Series) -> Tuple[float, float]:
    vals = pd.to_numeric(values, errors="coerce").dropna()
    if len(vals) == 0:
        return (np.nan, np.nan)
    return (float(vals.quantile(0.25)), float(vals.quantile(0.75)))


def describe_numeric(values: pd.Series) -> Dict[str, Any]:
    vals = pd.to_numeric(values, errors="coerce").dropna()
    out = {
        "available": int(vals.shape[0]),
        "missing": int(values.shape[0] - vals.shape[0]),
        "mean": np.nan,
        "sd": np.nan,
        "median": np.nan,
        "q1": np.nan,
        "q3": np.nan,
        "min": np.nan,
        "max": np.nan,
    }
    if len(vals) > 0:
        out.update({
            "mean": float(vals.mean()),
            "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "median": float(vals.median()),
            "q1": float(vals.quantile(0.25)),
            "q3": float(vals.quantile(0.75)),
            "min": float(vals.min()),
            "max": float(vals.max()),
        })
    return out


def fmt_mean_sd(d: Dict[str, Any]) -> str:
    if pd.isna(d.get("mean")):
        return "not available"
    return f"{d['mean']:.1f} ± {d['sd']:.1f}"


def fmt_median_iqr(d: Dict[str, Any]) -> str:
    if pd.isna(d.get("median")):
        return "not available"
    return f"{d['median']:.1f} [{d['q1']:.1f}-{d['q3']:.1f}]"


def fmt_range(d: Dict[str, Any], decimals: int = 1) -> str:
    if pd.isna(d.get("min")):
        return "not available"
    return f"{d['min']:.{decimals}f}-{d['max']:.{decimals}f}"


def sanitize_for_public_text(x: Any) -> str:
    """Remove patient/path-like material from snippets before writing aggregate outputs."""
    text = str(x)
    text = re.sub(r"/users/[^,\s]+", "<REDACTED_PATH>", text)
    text = re.sub(r"[A-Za-z]:\\[^,\n\r]+", "<REDACTED_PATH>", text)
    text = re.sub(r"P\d{3}_NO\.[^/\\,\s]+", "<REDACTED_PATIENT_FOLDER>", text)
    return text


# =============================================================================
# Load final checkpoint_1_clean_361 cohort
# =============================================================================

def find_split_files(split_dir: Path) -> Dict[str, Path]:
    files = {}
    if not split_dir or not split_dir.exists():
        return files
    for p in split_dir.glob("*.csv"):
        name = p.name.lower()
        if ("train" in name) and ("val" not in name) and ("test" not in name):
            files["train"] = p
        elif ("val" in name or "valid" in name or "tuning" in name) and ("train" not in name):
            files["tuning"] = p
        elif "test" in name:
            files["test"] = p
    return files


def load_final_cohort(split_dir: Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    split_files = find_split_files(split_dir)
    provenance = {"split_dir": str(split_dir), "split_files": {k: str(v) for k, v in split_files.items()}}

    dfs = []
    if split_files:
        for role, p in split_files.items():
            df = read_table(p)
            if df is not None:
                df["__cv_role_final_split"] = role
                df["__source_file"] = p.name
                dfs.append(df)
    else:
        # Fallback: a single manifest with a split/role column.
        for p in split_dir.glob("*.csv"):
            df = read_table(p, nrows=None)
            if df is not None:
                split_col = pick_col(df.columns, ["split", "role", "cv_role", "partition"], contains=["split", "role", "partition"])
                if split_col:
                    df["__cv_role_final_split"] = df[split_col]
                    df["__source_file"] = p.name
                    dfs.append(df)
                    provenance["single_manifest"] = str(p)
                    break

    if not dfs:
        raise RuntimeError(
            "Could not find final split CSVs. Set MELASMA_SPLIT_DIR to the checkpoint_1_clean_361 folder."
        )

    final_df = pd.concat(dfs, ignore_index=True, sort=False)
    final_df.columns = [str(c) for c in final_df.columns]

    visit_col = pick_col(
        final_df.columns,
        ["visit_id", "visit_global_id", "row_id", "record_id", "case_id", "image_id"],
        contains=["visit"]
    )
    patient_col = pick_col(
        final_df.columns,
        ["patient_group_id", "patient_id", "patient_global_id", "patient_code", "name_key", "patient_name"],
        contains=["patient"]
    )

    if not patient_col:
        raise RuntimeError("No patient identifier/grouping column found in final cohort files.")
    if not visit_col:
        print("[WARN] No explicit visit column found; row-level records will be treated as visits.", flush=True)
        final_df["__visit_row_index"] = np.arange(len(final_df))
        visit_col = "__visit_row_index"

    # Drop duplicated visits across files if any.
    before = len(final_df)
    final_df = final_df.drop_duplicates(subset=[visit_col]).copy()
    after = len(final_df)
    provenance["deduplicated_visits_removed"] = before - after
    provenance["patient_col"] = patient_col
    provenance["visit_col"] = visit_col

    return final_df, provenance


# =============================================================================
# Demographics and visit dates
# =============================================================================

AGE_COL_CANDIDATES = [
    "age", "Age", "AGE", "patient_age", "age_years", "Age_years", "age_at_visit",
    "age_at_visit_years", "年齡", "年龄"
]
SEX_COL_CANDIDATES = ["sex", "Sex", "SEX", "gender", "Gender", "性別", "性别"]
PHOTOTYPE_PATTERNS = ["fitz", "phototype", "skin_type", "skin type", "phototype", "膚色", "肤色"]
DEMOGRAPHIC_NAME_PATTERNS = [
    "age", "sex", "gender", "fitz", "phototype", "skin_type", "ethnic", "race",
    "nationality", "smoking", "menopause", "pregnan", "occupation"
]


def normalize_sex_value(x: Any) -> str:
    if pd.isna(x):
        return "Missing/unknown"
    s = str(x).strip()
    if s == "" or s.lower() in {"nan", "none", "unknown", "missing", "na", "n/a", "unk"}:
        return "Missing/unknown"
    sl = s.lower()
    if sl in {"f", "female", "woman", "women", "0"} or "女" in s:
        return "Female"
    if sl in {"m", "male", "man", "men", "1"} or "男" in s:
        return "Male"
    return s


def normalize_phototype_value(x: Any) -> str:
    if pd.isna(x):
        return "Missing/unknown"
    s = str(x).strip()
    if s == "" or s.lower() in {"nan", "none", "unknown", "missing", "na", "n/a", "unk"}:
        return "Missing/unknown"
    up = s.upper().replace("TYPE", "").replace("FITZPATRICK", "").strip(" :_-")
    roman_map = {"1": "I", "2": "II", "3": "III", "4": "IV", "5": "V", "6": "VI"}
    if up in roman_map:
        return roman_map[up]
    # Look for roman or Arabic numeral tokens.
    m = re.search(r"\b(III|IV|II|VI|V|I)\b", up)
    if m:
        return m.group(1)
    m = re.search(r"\b([1-6])\b", up)
    if m:
        return roman_map[m.group(1)]
    return s


def patient_first_rows(final_df: pd.DataFrame, patient_col: str, date_col: Optional[str]) -> pd.DataFrame:
    df = final_df.copy()
    if date_col:
        df["__visit_date_parsed"] = parse_date_series(df[date_col])
        df = df.sort_values([patient_col, "__visit_date_parsed"], na_position="last")
    else:
        df["__visit_order_fallback"] = np.arange(len(df))
        df = df.sort_values([patient_col, "__visit_order_fallback"])
    return df.groupby(patient_col, as_index=False).first()


def summarize_demographics(final_df: pd.DataFrame, patient_col: str, source_tables: List[Dict[str, Any]]) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any], List[str]]:
    unresolved = []
    prov = {}

    date_col = pick_col(final_df.columns, ["visit_yyyymmdd", "visit_date", "date", "capture_date"], contains=["date"])
    age_col = pick_age_col(final_df.columns)
    sex_col = pick_sex_col(final_df.columns)

    first_df = patient_first_rows(final_df, patient_col, date_col)

    # Age at first eligible visit
    age_rows = []
    if age_col:
        ages = to_numeric(first_df[age_col])
        age_desc = describe_numeric(ages)
        prov["age_definition"] = (
            f"Patient-level age from explicit final-cohort column {age_col!r} on the first eligible visit, "
            f"where first visit was determined by {date_col!r} when parseable, otherwise row order. "
            "Image-count fields such as n_images were excluded from age detection."
        )
    else:
        src_age, src_age_meta = recover_patient_values_from_sources(final_df, patient_col, source_tables, pick_age_col, "age", first_df)
        if src_age is not None:
            ages = to_numeric(src_age)
            age_desc = describe_numeric(ages)
            prov["age_definition"] = (
                f"Patient-level age recovered from explicit linkable source field {src_age_meta['value_field']!r} "
                f"in {src_age_meta['source']} sheet {src_age_meta['sheet']!r}; "
                f"linked by {src_age_meta['patient_field']!r}. "
                "If this is a patient-level field without a source visit date, it is treated as the recorded patient age in that source, not inferred from images."
            )
        else:
            age_desc = describe_numeric(pd.Series([np.nan] * first_df[patient_col].nunique()))
            unresolved.append("Age at first eligible visit: no explicit, genuine age column was found in the final analytic cohort or linkable source tables. Fields such as n_images were excluded and not treated as age.")
            prov["age_definition"] = "No explicit genuine age field found in final analytic cohort or linkable source tables; n_images/image fields excluded."

    age_rows.append({
        "Characteristic": "Age at first eligible visit, years",
        "Available patients": age_desc["available"],
        "Missing patients": age_desc["missing"],
        "Mean ± SD": fmt_mean_sd(age_desc),
        "Median [IQR]": fmt_median_iqr(age_desc),
        "Range": fmt_range(age_desc),
        "Source field": age_col or "not found",
    })
    age_table = pd.DataFrame(age_rows)

    # Sex patient-level
    sex_rows = []
    denom = first_df[patient_col].nunique()
    if sex_col:
        sex_values = first_df[sex_col].map(normalize_sex_value)
        counts = sex_values.value_counts(dropna=False).to_dict()
        for cat, n in counts.items():
            sex_rows.append({
                "Recorded sex category": cat,
                "Patients": int(n),
                "Percentage": round(100 * int(n) / denom, 1) if denom else np.nan,
                "Source field": sex_col,
            })
        prov["sex_definition"] = f"Patient-level recorded sex from explicit final-cohort column {sex_col!r}; first eligible visit record per patient."
    else:
        src_sex, src_sex_meta = recover_patient_values_from_sources(final_df, patient_col, source_tables, pick_sex_col, "sex", first_df)
        if src_sex is not None:
            sex_values = src_sex.map(normalize_sex_value)
            counts = sex_values.value_counts(dropna=False).to_dict()
            for cat, n in counts.items():
                sex_rows.append({
                    "Recorded sex category": cat,
                    "Patients": int(n),
                    "Percentage": round(100 * int(n) / denom, 1) if denom else np.nan,
                    "Source field": src_sex_meta["value_field"],
                })
            prov["sex_definition"] = (
                f"Patient-level recorded sex recovered from explicit linkable source field {src_sex_meta['value_field']!r} "
                f"in {src_sex_meta['source']} sheet {src_sex_meta['sheet']!r}; linked by {src_sex_meta['patient_field']!r}."
            )
        else:
            sex_rows.append({"Recorded sex category": "Missing/unknown", "Patients": int(first_df[patient_col].nunique()), "Percentage": 100.0, "Source field": "not found"})
            unresolved.append("Sex: no explicit sex/gender column was found in the final analytic cohort or linkable source tables.")
            prov["sex_definition"] = "No explicit sex/gender field found in final analytic cohort or linkable source tables."
    sex_table = pd.DataFrame(sex_rows)

    # Fitzpatrick phototype: search final and source tables.
    photo_table, photo_prov, photo_unresolved = recover_phototype(final_df, patient_col, first_df, source_tables)
    prov.update(photo_prov)
    unresolved.extend(photo_unresolved)

    # Other structured demographics in final analytic source.
    other_rows = []
    for col in final_df.columns:
        cl = norm_col(col)
        if col.startswith("__"):
            continue
        if any(tok in cl for tok in DEMOGRAPHIC_NAME_PATTERNS):
            values = final_df[col]
            missing = int(values.isna().sum() + values.astype(str).str.strip().isin(["", "nan", "None", "NA", "N/A", "unknown", "Unknown"]).sum())
            other_rows.append({
                "Field": col,
                "Rows assessed": int(len(final_df)),
                "Missing/blank rows": int(min(missing, len(final_df))),
                "Non-missing rows": int(len(final_df) - min(missing, len(final_df))),
                "Distinct non-missing values": int(values.dropna().astype(str).str.strip().replace("", np.nan).dropna().nunique()),
                "Comment": "Structured candidate field present in final analytic table; no subgroup analysis performed.",
            })
    if not other_rows:
        other_rows.append({
            "Field": "None identified",
            "Rows assessed": int(len(final_df)),
            "Missing/blank rows": "",
            "Non-missing rows": "",
            "Distinct non-missing values": "",
            "Comment": "No additional structured demographic candidate fields were detected in the final analytic table.",
        })
    other_demo_table = pd.DataFrame(other_rows)

    # Visit dates and follow-up span
    visit_date_table = summarize_visit_dates(final_df, patient_col, date_col, unresolved, prov)

    tables = {
        "age_at_first_visit": age_table,
        "sex": sex_table,
        "phototype": photo_table,
        "other_structured_demographics": other_demo_table,
        "visit_dates_followup": visit_date_table,
    }
    return tables, prov, unresolved


def recover_phototype(final_df: pd.DataFrame, patient_col: str, first_df: pd.DataFrame, source_tables: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, Dict[str, Any], List[str]]:
    prov = {}
    unresolved = []
    denom = first_df[patient_col].nunique()

    def phototype_cols(df: pd.DataFrame) -> List[str]:
        return [c for c in df.columns if any(p in str(c).lower() for p in PHOTOTYPE_PATTERNS)]

    cols = phototype_cols(final_df)
    if cols:
        col = cols[0]
        values = first_df[col].map(normalize_phototype_value)
        counts = values.value_counts(dropna=False)
        table = pd.DataFrame([{
            "Fitzpatrick phototype": cat,
            "Patients": int(n),
            "Percentage": round(100 * int(n) / denom, 1) if denom else np.nan,
            "Source field": col,
            "Recoverability": "explicit variable in final analytic cohort",
        } for cat, n in counts.items()])
        prov["phototype_definition"] = f"Explicit phototype column {col!r} in final analytic cohort; patient-level value from first eligible visit."
        return table, prov, unresolved

    # Search source tables for explicit phototype fields and linkable patient column.
    found_unlinked = []
    final_patient_set = set(final_df[patient_col].astype(str))
    for item in source_tables:
        df = item.get("df")
        if df is None or df.empty:
            continue
        pcols = phototype_cols(df)
        if not pcols:
            continue
        found_unlinked.append(f"{Path(item['source']).name}:{item.get('sheet','')}; fields={pcols}")
        src_patient_col = pick_col(df.columns, ["patient_group_id", "patient_id", "patient_global_id", "patient_code", "name_key", "patient_name"], contains=["patient"])
        if not src_patient_col:
            continue
        src_patients = set(df[src_patient_col].astype(str))
        overlap = final_patient_set & src_patients
        if len(overlap) >= max(10, int(0.5 * len(final_patient_set))):
            sub = df[df[src_patient_col].astype(str).isin(final_patient_set)].copy()
            # One value per patient: first nonmissing.
            col = pcols[0]
            sub["__photo_norm"] = sub[col].map(normalize_phototype_value)
            first = sub.sort_values(src_patient_col).groupby(src_patient_col)["__photo_norm"].first()
            # Add missing for final patients not represented.
            vals = list(first.values) + ["Missing/unknown"] * (denom - len(first))
            counts = pd.Series(vals).value_counts(dropna=False)
            table = pd.DataFrame([{
                "Fitzpatrick phototype": cat,
                "Patients": int(n),
                "Percentage": round(100 * int(n) / denom, 1) if denom else np.nan,
                "Source field": col,
                "Recoverability": f"explicit source variable linkable from {Path(item['source']).name}",
            } for cat, n in counts.items()])
            prov["phototype_definition"] = f"Explicit phototype column {col!r} from source file {item['source']} linked via {src_patient_col!r} to final patient column {patient_col!r}."
            return table, prov, unresolved

    if found_unlinked:
        table = pd.DataFrame([{
            "Fitzpatrick phototype": "Not recoverable as patient-level III/IV counts",
            "Patients": "",
            "Percentage": "",
            "Source field": "; ".join(found_unlinked[:5]),
            "Recoverability": "explicit phototype-like field(s) detected, but no reliable patient-level linkage to the final 132-patient cohort was established by this script",
        }])
        unresolved.append("Fitzpatrick III/IV counts: explicit phototype-like field(s) were detected in source tables, but could not be linked reliably to the final analytic cohort.")
        prov["phototype_definition"] = "Phototype-like fields detected but not linkable to final cohort."
    else:
        table = pd.DataFrame([{
            "Fitzpatrick phototype": "Not separately recoverable",
            "Patients": "",
            "Percentage": "",
            "Source field": "none detected",
            "Recoverability": "source files searched; no explicit III/IV variable detected by field-name scan; phototype was not inferred from images",
        }])
        unresolved.append("Fitzpatrick III/IV counts: no explicit phototype field was detected in searched source files; separate III/IV categories are not recoverable from these files. Phototype was not inferred from images.")
        prov["phototype_definition"] = "No explicit phototype field detected; no image-based inference performed."
    return table, prov, unresolved


def summarize_visit_dates(final_df: pd.DataFrame, patient_col: str, date_col: Optional[str], unresolved: List[str], prov: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    if not date_col:
        unresolved.append("Visit dates: no explicit visit date column was found in the final analytic cohort files.")
        prov["visit_date_definition"] = "No explicit visit date field found."
        return pd.DataFrame([{"Quantity": "Eligible visit date range", "Value": "not recoverable", "Source field": "not found", "Comment": ""}])

    dates = parse_date_series(final_df[date_col])
    valid = dates.dropna()
    if valid.empty:
        unresolved.append(f"Visit dates: field {date_col!r} was found but could not be parsed as dates.")
        prov["visit_date_definition"] = f"Field {date_col!r} found but parse failed."
        return pd.DataFrame([{"Quantity": "Eligible visit date range", "Value": "not recoverable", "Source field": date_col, "Comment": "Date parsing failed."}])

    rows.append({
        "Quantity": "Earliest eligible visit date",
        "Value": valid.min().date().isoformat(),
        "Source field": date_col,
        "Comment": "Raw calendar date; use in Supplement only if approved for disclosure.",
    })
    rows.append({
        "Quantity": "Latest eligible visit date",
        "Value": valid.max().date().isoformat(),
        "Source field": date_col,
        "Comment": "Raw calendar date; use in Supplement only if approved for disclosure.",
    })

    tmp = final_df[[patient_col]].copy()
    tmp["__date"] = dates
    tmp = tmp.dropna(subset=["__date"])
    spans = tmp.groupby(patient_col)["__date"].agg(["min", "max", "nunique"]).reset_index()
    spans = spans[spans["nunique"] >= 2].copy()
    if not spans.empty:
        spans["span_days"] = (spans["max"] - spans["min"]).dt.days
        desc = describe_numeric(spans["span_days"])
        rows.append({
            "Quantity": "Patients with repeated eligible dated visits",
            "Value": str(len(spans)),
            "Source field": date_col,
            "Comment": "Descriptive only.",
        })
        rows.append({
            "Quantity": "Time from first to last eligible visit, days",
            "Value": f"{fmt_median_iqr(desc)}; range {fmt_range(desc, decimals=0)}",
            "Source field": date_col,
            "Comment": "Patient-level span among patients with at least two dated eligible visits; descriptive only.",
        })
        prov["followup_span_definition"] = "For each patient with >=2 parseable eligible visit dates, max(date)-min(date), reported in days."
    else:
        rows.append({
            "Quantity": "Time from first to last eligible visit, days",
            "Value": "not recoverable / not applicable",
            "Source field": date_col,
            "Comment": "No patients with >=2 parseable eligible dates.",
        })
    prov["visit_date_definition"] = f"Parsed dates from final analytic field {date_col!r}; YYYYMMDD substrings used when present."
    return pd.DataFrame(rows)


# =============================================================================
# Source table discovery
# =============================================================================

def load_source_tables(candidate_paths: List[Path]) -> List[Dict[str, Any]]:
    loaded = []
    for i, p in enumerate(candidate_paths[:MAX_SOURCE_SCAN_FILES]):
        try:
            if p.suffix.lower() in {".csv", ".tsv"}:
                df = read_table(p, nrows=None)
                if df is not None:
                    loaded.append({"source": str(p), "sheet": "", "df": df})
            elif p.suffix.lower() in {".xlsx", ".xls"}:
                try:
                    xl = pd.ExcelFile(p)
                    for sheet in xl.sheet_names[:MAX_EXCEL_SHEETS_PER_FILE]:
                        df = read_table(p, sheet=sheet, nrows=None)
                        if df is not None:
                            loaded.append({"source": str(p), "sheet": sheet, "df": df})
                except Exception as e:
                    print(f"[WARN] Could not inspect workbook {p}: {e}", flush=True)
        except Exception as e:
            print(f"[WARN] Source loading failed for {p}: {e}", flush=True)
    return loaded


def source_table_inventory(source_tables: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for item in source_tables:
        df = item["df"]
        rows.append({
            "Source file": Path(item["source"]).name,
            "Sheet": item.get("sheet", ""),
            "Rows": int(len(df)),
            "Columns": int(len(df.columns)),
            "Patient-like field": pick_col(df.columns, ["patient_group_id", "patient_id", "patient_global_id", "patient_name"], contains=["patient"]) or "",
            "Visit-like field": pick_col(df.columns, ["visit_id", "visit_yyyymmdd", "visit_date", "row_id"], contains=["visit"]) or "",
            "MASI-like fields": ", ".join([c for c in df.columns if "masi" in str(c).lower()][:10]),
            "Image/path-like fields": ", ".join([c for c in df.columns if ("path" in str(c).lower() or "img" in str(c).lower() or "image" in str(c).lower())][:10]),
        })
    return pd.DataFrame(rows)


# =============================================================================
# Treatment information
# =============================================================================

TREATMENT_FIELD_PATTERNS = [
    "treatment", "intervention", "therapy", "therap", "medication", "drug", "tx",
    "laser", "peel", "topical", "oral", "hydroquinone", "tranexamic", "azelaic",
    "retinoid", "steroid", "治療", "治疗", "用藥", "用药", "藥", "药", "激光"
]

NO_TREATMENT_VALUES = {
    "", "nan", "none", "no", "n", "0", "false", "missing", "unknown", "unk", "na", "n/a",
    "not recorded", "not_recorded", "nil", "negative"
}

BROAD_CLASS_TERMS = {
    "Topical": ["topical", "cream", "ointment", "hydroquinone", "azelaic", "retinoid", "tretinoin", "steroid"],
    "Oral/systemic": ["oral", "tablet", "capsule", "tranexamic", "systemic"],
    "Laser/light/procedure": ["laser", "ipl", "light", "q-switched", "picosecond", "fractional"],
    "Chemical peel": ["peel", "glycolic", "chemical peel"],
    "Photoprotection": ["sunscreen", "spf", "photoprotection", "sunblock"],
}


def is_treatment_field(col: str) -> bool:
    cl = str(col).lower()
    return any(tok.lower() in cl for tok in TREATMENT_FIELD_PATTERNS)


def treatment_summary(final_df: pd.DataFrame, patient_col: str, source_tables: List[Dict[str, Any]]) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any], List[str]]:
    unresolved = []
    prov = {}
    final_patient_set = set(final_df[patient_col].astype(str))
    denom = len(final_patient_set)

    candidate_sources = []

    # Prioritise final_df, then linkable source tables.
    treatment_cols = [c for c in final_df.columns if is_treatment_field(c)]
    if treatment_cols:
        candidate_sources.append({"label": "final analytic cohort", "df": final_df, "patient_col": patient_col, "cols": treatment_cols})

    for item in source_tables:
        df = item["df"]
        cols = [c for c in df.columns if is_treatment_field(c)]
        if not cols:
            continue
        src_patient_col = pick_col(df.columns, ["patient_group_id", "patient_id", "patient_global_id", "patient_code", "patient_name"], contains=["patient"])
        if not src_patient_col:
            continue
        overlap = final_patient_set & set(df[src_patient_col].astype(str))
        if len(overlap) >= max(10, int(0.5 * denom)):
            candidate_sources.append({"label": f"{Path(item['source']).name}:{item.get('sheet','')}", "df": df[df[src_patient_col].astype(str).isin(final_patient_set)].copy(), "patient_col": src_patient_col, "cols": cols})

    if not candidate_sources:
        unresolved.append("Treatment information: no structured, linkable treatment/intervention field was detected. Treatment exposure cannot be recovered from the available source tables without collaborator input.")
        summary = pd.DataFrame([{
            "Category": "Treatment information",
            "Patients": "",
            "Percentage": "",
            "Definition": "not recoverable from structured linkable fields",
        }])
        classes = pd.DataFrame([{
            "Broad class": "Not recoverable",
            "Patients": "",
            "Percentage": "",
            "Definition": "No explicit structured treatment-class field was detected.",
            "Overlap note": "",
        }])
        prov["treatment_definition"] = "No structured treatment fields detected in linkable final/source tables. No free-text treatment inference performed."
        return {"treatment_summary": summary, "treatment_classes": classes}, prov, unresolved

    # Use the first detected linkable source; report if multiple.
    src = candidate_sources[0]
    df = src["df"].copy()
    pcol = src["patient_col"]
    cols = src["cols"]
    prov["treatment_definition"] = (
        f"Structured treatment scan used {src['label']} with patient column {pcol!r} and treatment candidate fields {cols!r}. "
        "No treatment-effect analysis performed. Patients can contribute to multiple class counts."
    )
    if len(candidate_sources) > 1:
        prov["additional_treatment_candidate_sources"] = [s["label"] for s in candidate_sources[1:5]]

    # Patient-level any/none/missing.
    patient_status = {}
    class_patient_sets = defaultdict(set)

    for pid, g in df.groupby(pcol):
        values = []
        for c in cols:
            values.extend(g[c].dropna().astype(str).str.strip().tolist())
        cleaned = [v for v in values if v.strip().lower() not in NO_TREATMENT_VALUES]
        explicit_no = len(values) > 0 and len(cleaned) == 0
        if cleaned:
            patient_status[str(pid)] = "Any recorded treatment"
        elif explicit_no:
            patient_status[str(pid)] = "No recorded treatment"
        else:
            patient_status[str(pid)] = "Missing/indeterminate"

        joined = " | ".join(cleaned).lower()
        for class_name, terms in BROAD_CLASS_TERMS.items():
            # Reproducible broad mapping from explicit structured field name/value terms.
            # This is a conservative mapping; if the field is free text, the exact terms are still auditable
            # because the class terms are defined in this script and provenance.
            if any(t in joined for t in terms) or any(any(t in str(c).lower() for t in terms) for c in cols):
                if cleaned:
                    class_patient_sets[class_name].add(str(pid))

    # Add final patients absent from treatment source as missing.
    for pid in final_patient_set:
        patient_status.setdefault(str(pid), "Missing/indeterminate")

    counts = Counter(patient_status.values())
    rows = []
    for cat in ["Any recorded treatment", "No recorded treatment", "Missing/indeterminate"]:
        n = counts.get(cat, 0)
        rows.append({"Category": cat, "Patients": n, "Percentage": round(100*n/denom, 1), "Definition": f"Patient-level across observation period; source={src['label']}"})
    summary = pd.DataFrame(rows)

    class_rows = []
    for class_name, pset in sorted(class_patient_sets.items()):
        n = len(pset)
        class_rows.append({
            "Broad class": class_name,
            "Patients": n,
            "Percentage": round(100*n/denom, 1) if denom else np.nan,
            "Definition": "Class mapped only from explicit structured field names/values by fixed terms in script.",
            "Overlap note": "Patients may appear in more than one class.",
        })
    if not class_rows:
        class_rows.append({
            "Broad class": "No broad classes reproducibly mapped",
            "Patients": "",
            "Percentage": "",
            "Definition": "Treatment fields were detected but did not map cleanly to predefined broad classes.",
            "Overlap note": "",
        })
        unresolved.append("Treatment classes: treatment fields were detected, but broad classes could not be mapped reproducibly from the structured values/field names.")

    return {"treatment_summary": summary, "treatment_classes": pd.DataFrame(class_rows)}, prov, unresolved


# =============================================================================
# Participant flow
# =============================================================================

EXCLUSION_REASON_FIELDS = ["exclusion_reason", "exclude_reason", "reason", "issue", "issues", "_issues", "status", "filter_reason"]
FLOW_NAME_HINTS = ["manifest", "flow", "exclude", "exclusion", "audit", "unmatched", "invalid", "quality", "qa", "candidate"]


def plausible_flow_source(item: Dict[str, Any]) -> bool:
    src_name = Path(item["source"]).name.lower()
    sheet = str(item.get("sheet", "")).lower()

    # Do not use modelling outputs, OOF predictions, CV exports, split files,
    # or metric tables as upstream participant-flow denominators.
    if is_derived_modelling_output(item["source"]):
        return False

    if any(h in src_name or h in sheet for h in FLOW_NAME_HINTS):
        return True
    df = item["df"]
    cols = [str(c).lower() for c in df.columns]
    if any("masi" in c for c in cols) and any(("path" in c or "img" in c or "image" in c) for c in cols):
        return True
    return False


def summarize_flow(final_df: pd.DataFrame, patient_col: str, visit_col: str, source_tables: List[Dict[str, Any]]) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any], List[str]]:
    unresolved = []
    prov = {}

    final_patients = final_df[patient_col].nunique()
    final_visits = final_df[visit_col].nunique()

    candidates = []
    for item in source_tables:
        if not plausible_flow_source(item):
            continue
        df = item["df"]
        pcol = pick_col(df.columns, ["patient_group_id", "patient_id", "patient_global_id", "patient_code", "patient_name"], contains=["patient"])
        vcol = pick_col(df.columns, ["visit_id", "visit_global_id", "visit_yyyymmdd", "visit_date", "row_id", "record_id"], contains=["visit"])
        reason_cols = [c for c in df.columns if norm_col(c) in [norm_col(x) for x in EXCLUSION_REASON_FIELDS] or any(x in str(c).lower() for x in ["issue", "reason", "status", "exclude"])]
        path_cols = [c for c in df.columns if ("path" in str(c).lower() or "img" in str(c).lower() or "image" in str(c).lower())]
        masi_cols = [c for c in df.columns if "masi" in str(c).lower()]
        candidates.append({
            "source": item["source"],
            "sheet": item.get("sheet", ""),
            "rows": len(df),
            "pcol": pcol or "",
            "vcol": vcol or "",
            "n_patients": int(df[pcol].nunique()) if pcol else "",
            "n_visits": int(df[vcol].nunique()) if vcol else int(len(df)),
            "reason_cols": reason_cols,
            "path_cols": path_cols,
            "masi_cols": masi_cols,
            "df": df,
        })

    inv_rows = []
    for c in sorted(candidates, key=lambda x: x["rows"], reverse=True)[:40]:
        inv_rows.append({
            "Candidate source": Path(c["source"]).name,
            "Sheet": c["sheet"],
            "Rows": c["rows"],
            "Patient-like field": c["pcol"],
            "Visit-like field": c["vcol"],
            "Patients": c["n_patients"],
            "Visits/rows": c["n_visits"],
            "Reason/status fields": ", ".join(c["reason_cols"][:8]),
            "Image/path fields": ", ".join(c["path_cols"][:8]),
            "MASI fields": ", ".join(c["masi_cols"][:8]),
        })
    candidate_table = pd.DataFrame(inv_rows)

    flow_rows = []
    flow_rows.append({
        "Step/category": "Final analytic cohort",
        "Patients": int(final_patients),
        "Visits/records": int(final_visits),
        "Count type": "final included",
        "Reason/source": "checkpoint_1_clean_361 final train/tuning/test files",
    })

    # Use explicit exclusion reason table if possible.
    explicit_reason_candidates = [c for c in candidates if c["reason_cols"] and not is_derived_modelling_output(c["source"])]
    if explicit_reason_candidates:
        # Pick largest with reason.
        c = sorted(explicit_reason_candidates, key=lambda x: x["rows"], reverse=True)[0]
        df = c["df"]
        reason_col = c["reason_cols"][0]
        reason_counts = df[reason_col].fillna("missing/blank").astype(str).str.strip().replace("", "missing/blank").value_counts()
        # This may be non-exclusive or a status column. Report as original field categories.
        for reason, n in reason_counts.items():
            flow_rows.append({
                "Step/category": sanitize_for_public_text(reason),
                "Patients": "",
                "Visits/records": int(n),
                "Count type": "source-field categories; may not be mutually exclusive unless source field was mutually exclusive",
                "Reason/source": f"{Path(c['source']).name}:{c['sheet']} field={reason_col}",
            })
        prov["flow_definition"] = f"Participant-flow categories extracted from source field {reason_col!r} in {c['source']} sheet {c['sheet']!r}; verify whether categories are mutually exclusive."
        unresolved.append("Participant flow: an explicit reason/status field was found and counted, but the script cannot guarantee that it matches the exact original mutually exclusive filtering hierarchy unless this field was the original pipeline reason field.")
    else:
        # Earliest verifiable denominator from largest plausible source.
        if candidates:
            c = sorted(candidates, key=lambda x: x["rows"], reverse=True)[0]
            flow_rows.insert(0, {
                "Step/category": "Earliest verifiable source denominator",
                "Patients": c["n_patients"],
                "Visits/records": c["n_visits"],
                "Count type": "candidate source denominator",
                "Reason/source": f"{Path(c['source']).name}:{c['sheet']}",
            })

            # Non-exclusive checks from candidate if possible.
            df = c["df"]
            path_cols = c["path_cols"]
            masi_cols = c["masi_cols"]
            if path_cols:
                missing_any = df[path_cols].isna().any(axis=1) | (df[path_cols].astype(str).apply(lambda x: x.str.strip()).eq("").any(axis=1))
                flow_rows.append({
                    "Step/category": "Incomplete image/path set in candidate source",
                    "Patients": "",
                    "Visits/records": int(missing_any.sum()),
                    "Count type": "non-exclusive descriptive screen",
                    "Reason/source": f"{Path(c['source']).name}:{c['sheet']} path-like fields",
                })
            if masi_cols:
                masi = to_numeric(df[masi_cols[0]])
                flow_rows.append({
                    "Step/category": "Missing/invalid MASI in candidate source",
                    "Patients": "",
                    "Visits/records": int(masi.isna().sum()),
                    "Count type": "non-exclusive descriptive screen",
                    "Reason/source": f"{Path(c['source']).name}:{c['sheet']} field={masi_cols[0]}",
                })
            vcol = c["vcol"]
            pcol = c["pcol"]
            if vcol:
                dup = df.duplicated(subset=[vcol], keep=False)
                flow_rows.append({
                    "Step/category": "Duplicate visit identifier in candidate source",
                    "Patients": "",
                    "Visits/records": int(dup.sum()),
                    "Count type": "non-exclusive descriptive screen",
                    "Reason/source": f"{Path(c['source']).name}:{c['sheet']} field={vcol}",
                })
            elif pcol and any("date" in str(col).lower() or "yyyymmdd" in str(col).lower() for col in df.columns):
                dcol = pick_col(df.columns, ["visit_yyyymmdd", "visit_date", "date"], contains=["date", "yyyymmdd"])
                dup = df.duplicated(subset=[pcol, dcol], keep=False) if dcol else pd.Series(False, index=df.index)
                flow_rows.append({
                    "Step/category": "Duplicate patient-date records in candidate source",
                    "Patients": "",
                    "Visits/records": int(dup.sum()),
                    "Count type": "non-exclusive descriptive screen",
                    "Reason/source": f"{Path(c['source']).name}:{c['sheet']} fields={pcol},{dcol}",
                })

            prov["flow_definition"] = f"No explicit original exclusion hierarchy detected. Earliest verifiable denominator taken from largest plausible source manifest {c['source']} sheet {c['sheet']!r}; additional checks are non-exclusive descriptive screens."
            unresolved.append("Participant flow: exact original mutually exclusive filtering sequence was not recoverable from detected source tables. The flow table therefore reports the earliest verifiable denominator and non-exclusive descriptive screens where possible.")
        else:
            prov["flow_definition"] = "No upstream source manifest/audit table detected; only final cohort count is recoverable."
            unresolved.append("Participant flow: no upstream source manifest/audit table was detected. Initial potentially eligible patients/visits and exclusion counts cannot be reconstructed by this script.")

    flow_table = pd.DataFrame(flow_rows)
    return {"participant_flow": flow_table, "flow_source_candidates": candidate_table}, prov, unresolved


# =============================================================================
# Image metadata audit
# =============================================================================

VIEW_SYNONYMS = {
    "frontal": ["frontal", "front", "正面", "face", "standard"],
    "left": ["left", "lt", "左侧", "左側"],
    "right": ["right", "rt", "右侧", "右側"],
}

CHANNEL_TERMS = [
    "brown spots", "brown_spots", "brownspots", "brown", "brown-channel", "brown_channel",
    "棕色斑", "pigmentation-focused", "pigmentation", "VISIA brown"
]


def identify_image_path_columns(df: pd.DataFrame) -> List[str]:
    """
    Identify the actual three image path fields.

    Older manifests contain both raw paths (img_path_1/2/3) and resolved duplicates
    (img_path_1_resolved/2_resolved/3_resolved). Counting both doubles the image audit.
    This function therefore prefers the raw img_path_1/2/3 fields and uses *_resolved only
    when the corresponding raw field is absent.
    """
    cols = [str(c) for c in df.columns]

    preferred = []
    for i in [1, 2, 3]:
        raw_candidates = [f"img_path_{i}", f"image_path_{i}", f"path_{i}"]
        resolved_candidates = [f"img_path_{i}_resolved", f"image_path_{i}_resolved", f"path_{i}_resolved"]
        chosen = None
        for c in raw_candidates:
            if c in cols:
                chosen = c
                break
        if chosen is None:
            for c in resolved_candidates:
                if c in cols:
                    chosen = c
                    break
        if chosen:
            preferred.append(chosen)

    if len(preferred) >= 3:
        return preferred[:3]

    detected = []
    for c in cols:
        lc = c.lower()
        if c in preferred:
            continue
        if any(bad in lc for bad in ["n_images", "rewrite_ok", "_exists", "exists", "_is_", "resolved"]):
            continue
        if ("path" in lc or "img" in lc or "image" in lc or "filename" in lc or "file_name" in lc) and not c.startswith("__"):
            vals = df[c].dropna().astype(str).head(50).tolist()
            if any((".jpg" in v.lower() or ".jpeg" in v.lower() or "/" in v or "\\" in v) for v in vals):
                detected.append(c)

    return preferred + [c for c in detected if c not in preferred]


def view_from_text(text: str, fallback: str) -> str:
    t = str(text).lower()
    # Check Chinese on original too.
    original = str(text)
    for view, toks in VIEW_SYNONYMS.items():
        for tok in toks:
            if tok.lower() in t or tok in original:
                return view
    return fallback


def resolve_image_path(raw: Any, image_root: Optional[Path]) -> Optional[Path]:
    if pd.isna(raw):
        return None
    s = str(raw).strip()
    if not s:
        return None
    p = Path(s)
    candidates = [p]
    # Try resolving if path contains Melasma_data in a different root.
    if image_root:
        if p.exists():
            return p
        parts = re.split(r"[\\/]", s)
        if "Melasma_data" in parts:
            idx = parts.index("Melasma_data")
            tail = Path(*parts[idx+1:])
            candidates.append(image_root / tail)
        else:
            candidates.append(image_root / s)
            # If absolute but root differs, try basename search only in exact subpath is impossible; avoid expensive search.
    for cand in candidates:
        try:
            if cand.exists():
                return cand
        except Exception:
            continue
    return p  # Return unresolved original path object for missing count.


def infer_bit_depth_from_mode(img) -> str:
    mode = getattr(img, "mode", "")
    if mode in {"RGB", "RGBA", "L", "P", "CMYK", "YCbCr"}:
        return "8-bit/channel mode"
    if mode in {"I;16", "I;16B", "I;16L"}:
        return "16-bit grayscale mode"
    if mode == "I":
        return "32-bit signed integer mode"
    if mode == "F":
        return "32-bit floating point mode"
    return "not recoverable from mode"


def extract_expected_images(final_df: pd.DataFrame, image_root: Optional[Path]) -> Tuple[pd.DataFrame, List[str]]:
    path_cols = identify_image_path_columns(final_df)
    unresolved = []
    rows = []

    if not path_cols:
        unresolved.append("Image metadata: no image path/filename columns were found in final analytic cohort files.")
        return pd.DataFrame(columns=["path_col", "view", "raw_path", "resolved_path", "exists"]), unresolved

    for c in path_cols:
        # If associated plane/view columns exist, use them; otherwise infer from field name and path.
        col_l = str(c).lower()
        p_match = re.search(r"(?:img_path_|path_|image_?path_?|p)(\d+)", col_l)
        fallback = ""
        if "front" in col_l or "frontal" in col_l:
            fallback = "frontal"
        elif "left" in col_l:
            fallback = "left"
        elif "right" in col_l:
            fallback = "right"
        elif p_match:
            # Do not hard-code 1/2/3 as specific view if not explicit; but older manifests usually have plane columns.
            fallback = f"unresolved_{p_match.group(1)}"
        else:
            fallback = "unresolved"

        assoc_candidates = []
        if p_match:
            idx = p_match.group(1)
            assoc_candidates = [f"_p{idx}_plane", f"p{idx}_plane", f"plane_{idx}", f"view_{idx}", f"_p{idx}_view"]
        assoc_col = pick_col(final_df.columns, assoc_candidates, contains=[])

        for _, row in final_df.iterrows():
            raw = row.get(c, "")
            if not isinstance(raw, str) and pd.isna(raw):
                continue
            text_for_view = str(c) + " " + str(raw)
            if assoc_col:
                text_for_view += " " + str(row.get(assoc_col, ""))
            view = view_from_text(text_for_view, fallback=fallback)
            resolved = resolve_image_path(raw, image_root)
            rows.append({
                "path_col": c,
                "associated_view_col": assoc_col or "",
                "view": view,
                "raw_path": str(raw),
                "resolved_path": str(resolved) if resolved is not None else "",
                "exists": bool(resolved is not None and resolved.exists()),
            })

    exp = pd.DataFrame(rows)

    # If more than exactly 3 image columns and duplicate paths exist, keep unique raw paths per visit implicitly.
    exp = exp.drop_duplicates(subset=["raw_path", "path_col"]).copy()

    return exp, unresolved


def audit_images(final_df: pd.DataFrame, image_root: Optional[Path]) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any], List[str]]:
    unresolved = []
    prov = {}
    expected, unres = extract_expected_images(final_df, image_root)
    unresolved.extend(unres)

    rows = []
    issue_counter = Counter()
    exif_counter = Counter()
    exif_values = defaultdict(Counter)
    stream_terms = Counter()

    for raw in expected["raw_path"].astype(str).tolist() if not expected.empty else []:
        low = raw.lower()
        for term in CHANNEL_TERMS:
            if term.lower() in low or term in raw:
                stream_terms[term] += 1
        # Chinese labels in path.
        for term in ["棕色斑", "正面", "左侧", "左側", "右侧", "右側"]:
            if term in raw:
                stream_terms[term] += 1

    if expected.empty:
        expected_found = pd.DataFrame([{"View": "not recoverable", "Expected files": 0, "Found": 0, "Readable": 0, "Missing": 0, "Unreadable": 0}])
        format_dims = pd.DataFrame([{"View": "", "Format": "", "Width": "", "Height": "", "Mode": "", "Bit-depth evidence": "", "Files": 0}])
        exif_table = pd.DataFrame([{"EXIF/metadata field": "not assessed", "Files retaining field": "", "Unique values": "", "Common value / note": "image paths not found"}])
        issues = pd.DataFrame([{"Issue": "image paths not found", "Files": ""}])
        stream_table = pd.DataFrame([{"Term": "not recoverable", "Occurrences in final manifest paths": ""}])
        return {
            "image_expected_found": expected_found,
            "image_format_dimensions": format_dims,
            "image_exif_metadata": exif_table,
            "image_issues": issues,
            "image_stream_terms": stream_table,
        }, prov, unresolved

    if Image is None:
        unresolved.append("Image metadata: Pillow is not installed; image files could not be decoded.")
        issue_counter["Pillow not installed"] += len(expected)
    else:
        for _, r in expected.iterrows():
            p = Path(r["resolved_path"])
            view = r["view"]
            if not r["exists"]:
                issue_counter[f"missing file ({view})"] += 1
                continue
            try:
                with Image.open(p) as img:
                    fmt = img.format or "not reported"
                    width, height = img.size
                    mode = img.mode
                    bit_depth = infer_bit_depth_from_mode(img)
                    # Load/verify by reading minimal pixel or verify after open.
                    try:
                        img.verify()
                    except Exception:
                        pass

                # Reopen for EXIF because verify invalidates parser.
                exif = {}
                try:
                    with Image.open(p) as img2:
                        exif_raw = img2.getexif()
                        if exif_raw:
                            for k, v in exif_raw.items():
                                tag = ExifTags.TAGS.get(k, str(k)) if ExifTags else str(k)
                                exif[tag] = v
                except Exception:
                    exif = {}

                rows.append({
                    "View": view,
                    "Format": fmt,
                    "Width": int(width),
                    "Height": int(height),
                    "Mode": mode,
                    "Bit-depth evidence": bit_depth,
                    "Files": 1,
                })

                for tag in ["Make", "Model", "Software", "ProcessingSoftware", "DateTime", "DateTimeOriginal", "ExifVersion", "ColorSpace"]:
                    if tag in exif:
                        exif_counter[tag] += 1
                        val = str(exif.get(tag))
                        if tag in {"DateTime", "DateTimeOriginal"}:
                            exif_values[tag]["date/time values retained but not printed"] += 1
                        else:
                            exif_values[tag][sanitize_for_public_text(val)[:120]] += 1

            except Exception:
                issue_counter[f"unreadable/corrupt image ({view})"] += 1

    # Expected/found by view.
    ef_rows = []
    for view, g in expected.groupby("view"):
        total = len(g)
        found = int(g["exists"].sum())
        # Readable from rows where opened.
        readable = sum(1 for rr in rows if rr["View"] == view)
        ef_rows.append({
            "View": view,
            "Expected files": total,
            "Found": found,
            "Readable": readable,
            "Missing": total - found,
            "Unreadable": max(found - readable, 0),
        })
    expected_found = pd.DataFrame(ef_rows).sort_values("View")

    if rows:
        format_dims = pd.DataFrame(rows).groupby(["View", "Format", "Width", "Height", "Mode", "Bit-depth evidence"], as_index=False)["Files"].sum()
    else:
        format_dims = pd.DataFrame([{"View": "", "Format": "", "Width": "", "Height": "", "Mode": "", "Bit-depth evidence": "", "Files": 0}])

    # Unexpected dimensions/formats compared with dominant.
    if rows:
        dims_counter = Counter((rr["Width"], rr["Height"]) for rr in rows)
        dominant_dim, dominant_count = dims_counter.most_common(1)[0]
        fmt_counter = Counter(rr["Format"] for rr in rows)
        dominant_fmt, _ = fmt_counter.most_common(1)[0]
        for rr in rows:
            if (rr["Width"], rr["Height"]) != dominant_dim:
                issue_counter[f"unexpected dimension {rr['Width']}x{rr['Height']} ({rr['View']})"] += 1
            if rr["Format"] != dominant_fmt:
                issue_counter[f"unexpected format {rr['Format']} ({rr['View']})"] += 1

    if issue_counter:
        issues = pd.DataFrame([{"Issue": k, "Files": int(v)} for k, v in issue_counter.items()])
    else:
        issues = pd.DataFrame([{"Issue": "No missing, corrupt/unreadable, unexpected-dimension, or unexpected-format files detected", "Files": 0}])

    exif_rows = []
    if exif_counter:
        for tag, n in exif_counter.items():
            common = exif_values[tag].most_common(1)
            exif_rows.append({
                "EXIF/metadata field": tag,
                "Files retaining field": int(n),
                "Unique values": int(len(exif_values[tag])),
                "Common value / note": common[0][0] if common else "",
            })
    else:
        exif_rows.append({
            "EXIF/metadata field": "No EXIF/software/export-version fields detected",
            "Files retaining field": 0,
            "Unique values": 0,
            "Common value / note": "acquisition/export software version, illumination mode and bit depth not recoverable from the archived files unless represented elsewhere",
        })
    exif_table = pd.DataFrame(exif_rows)

    # Stream terms
    if stream_terms:
        stream_table = pd.DataFrame([{"Term": k, "Occurrences in final manifest paths": int(v)} for k, v in stream_terms.items()])
    else:
        stream_table = pd.DataFrame([{"Term": "No brown/brown-spots/channel term detected in path strings", "Occurrences in final manifest paths": 0}])
        unresolved.append("Image stream/channel terminology: no brown/brown-spots term was detected in final image path strings; check source code/manifests manually.")

    prov["image_metadata_definition"] = (
        "Expected images were taken from image path/filename fields in final checkpoint_1_clean_361 cohort files. "
        "Files were resolved against MELASMA_IMAGE_ROOT where needed and decoded with Pillow. "
        "No image-derived demographic/clinical inference was performed."
    )
    prov["image_path_columns"] = sorted(expected["path_col"].dropna().unique().tolist())
    prov["image_root"] = str(image_root) if image_root else "not configured/found"

    # Add note if expected count does not match 361*3.
    total_expected = int(len(expected))
    if total_expected != EXPECTED_FINAL_VISITS * 3:
        unresolved.append(f"Image expected count was {total_expected}, not {EXPECTED_FINAL_VISITS*3}; check image path column detection and final manifest structure.")

    return {
        "image_expected_found": expected_found,
        "image_format_dimensions": format_dims,
        "image_exif_metadata": exif_table,
        "image_issues": issues,
        "image_stream_terms": stream_table,
    }, prov, unresolved


# =============================================================================
# Output: xlsx, docx, provenance
# =============================================================================

def write_xlsx(path: Path, tables: Dict[str, pd.DataFrame]) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, df in tables.items():
            sheet = name[:31]
            if df is None:
                df = pd.DataFrame()
            df.to_excel(writer, sheet_name=sheet, index=False)

    # Basic styling.
    wb = openpyxl.load_workbook(path)
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    thin = Side(border_style="thin", color="D9E2F3")
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.border = Border(bottom=thin)
        for col in ws.columns:
            max_len = 0
            letter = get_column_letter(col[0].column)
            for cell in col[:200]:
                val = "" if cell.value is None else str(cell.value)
                max_len = max(max_len, min(len(val), 60))
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            ws.column_dimensions[letter].width = max(10, min(max_len + 2, 42))
    wb.save(path)


def write_docx(path: Path, prose: Dict[str, str]) -> None:
    if Document is None:
        raise RuntimeError("python-docx is not installed. Install with: python -m pip install --user python-docx")
    doc = Document()
    styles = doc.styles
    styles["Normal"].font.name = "Arial"
    styles["Normal"].font.size = Pt(10)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title.add_run("Supplement Data Audit Summary")
    r.bold = True
    r.font.size = Pt(14)

    doc.add_paragraph(f"Generated: {now_iso()}")
    doc.add_paragraph(
        "Aggregate-only restricted source-data and image-metadata audit. "
        "No ML models were modified or rerun. No facial-image inference was performed."
    )

    for heading, text in prose.items():
        doc.add_heading(heading, level=1)
        for para in text.split("\n\n"):
            if para.strip():
                doc.add_paragraph(para.strip())

    doc.save(path)


def write_provenance(path: Path, prov: Dict[str, Any], unresolved: List[str]) -> None:
    lines = []
    lines.append("Supplement Data Audit Provenance")
    lines.append("=" * 40)
    lines.append(f"Extraction date/time: {now_iso()}")
    lines.append(f"Script: {Path(__file__).resolve() if '__file__' in globals() else 'interactive'}")
    lines.append(f"Python: {sys.version}")
    lines.append(f"Platform: {platform.platform()}")
    lines.append("")
    lines.append("Definitions and source fields")
    lines.append("-" * 40)
    for k, v in prov.items():
        lines.append(f"{k}: {json.dumps(v, ensure_ascii=False, default=str)}")
    lines.append("")
    lines.append("Unresolved ambiguity / not recoverable")
    lines.append("-" * 40)
    if unresolved:
        for item in sorted(set(unresolved)):
            lines.append(f"- {item}")
    else:
        lines.append("- None flagged by the automated audit.")
    lines.append("")
    lines.append("Governance note")
    lines.append("-" * 40)
    lines.append("Outputs are aggregate only. Patient-level source files, identifiers, unrestricted dates, clinical records, facial images, checkpoints, salts and linkage maps remain in the restricted archive.")
    path.write_text("\n".join(lines), encoding="utf-8")


def make_paste_ready_prose(
    final_df: pd.DataFrame,
    patient_col: str,
    visit_col: str,
    demo: Dict[str, pd.DataFrame],
    flow: Dict[str, pd.DataFrame],
    treatment: Dict[str, pd.DataFrame],
    image_tables: Dict[str, pd.DataFrame],
    unresolved: List[str],
) -> Dict[str, str]:
    patients = final_df[patient_col].nunique()
    visits = final_df[visit_col].nunique()

    # Age prose
    age_row = demo["age_at_first_visit"].iloc[0].to_dict()
    sex_parts = []
    for _, r in demo["sex"].iterrows():
        sex_parts.append(f"{r['Recorded sex category']}: {int(r['Patients'])} ({float(r['Percentage']):.1f}%)" if str(r["Patients"]).strip() != "" else str(r["Recorded sex category"]))
    sex_sentence = "; ".join(sex_parts)

    photo_df = demo["phototype"]
    if "Patients" in photo_df.columns and pd.to_numeric(photo_df["Patients"], errors="coerce").notna().any():
        photo_parts = []
        for _, r in photo_df.iterrows():
            if str(r["Patients"]).strip() != "":
                photo_parts.append(f"{r['Fitzpatrick phototype']}: {int(float(r['Patients']))} ({float(r['Percentage']):.1f}%)")
        phototype_sentence = "; ".join(photo_parts) if photo_parts else "separate Fitzpatrick III/IV counts were not recoverable from explicit source fields."
    else:
        phototype_sentence = str(photo_df.iloc[0]["Recoverability"])

    # Visit dates
    vd = demo["visit_dates_followup"]
    date_sentences = []
    for _, r in vd.iterrows():
        date_sentences.append(f"{r['Quantity']}: {r['Value']}")
    date_sentence = "; ".join(date_sentences)

    treatment_text = "No structured, linkable treatment field was recoverable from the audited source tables."
    if treatment.get("treatment_summary") is not None and not treatment["treatment_summary"].empty:
        ts = treatment["treatment_summary"]
        if not ts["Patients"].astype(str).eq("").all():
            parts = []
            for _, r in ts.iterrows():
                if str(r["Patients"]).strip() != "":
                    parts.append(f"{r['Category']}: {int(r['Patients'])} ({float(r['Percentage']):.1f}%)")
            if parts:
                treatment_text = "; ".join(parts) + ". Treatment-class counts, where present, can overlap because patients may have more than one recorded treatment."

    s1 = (
        f"The final analytic cohort comprised {patients} unique patients and {visits} eligible visits. "
        f"Age at the first eligible visit was available for {age_row['Available patients']} patients and missing for {age_row['Missing patients']}; "
        f"mean age was {age_row['Mean ± SD']} years, median age was {age_row['Median [IQR]']} years, and the range was {age_row['Range']} years. "
        f"Recorded sex distribution was: {sex_sentence}. "
        f"For Fitzpatrick phototype, {phototype_sentence} "
        f"Other structured demographic variables present in the analytic source and their missingness are summarised in Supplement_Data_Audit_Aggregates.xlsx; no new subgroup analyses were performed."
        "\n\n"
        f"Eligible visit dates were audited from the final analytic cohort. {date_sentence}. "
        "The repeated-visit time span is descriptive only."
        "\n\n"
        f"Treatment information: {treatment_text}"
    )

    # Flow prose
    flow_df = flow["participant_flow"]
    final_line = flow_df[flow_df["Step/category"].astype(str).str.contains("Final analytic", case=False, na=False)]
    flow_main = []
    if not flow_df.empty:
        for _, r in flow_df.iterrows():
            flow_main.append(f"{r['Step/category']}: {r['Visits/records']} visits/records; {r['Patients']} patients; source/count type: {r['Count type']}.")
    s2 = (
        "Participant flow was reconstructed from the earliest verifiable source/audit material found by the restricted audit script, preserving the detected pipeline categories where available. "
        + " ".join(flow_main)
        + "\n\n"
        "Where an original mutually exclusive exclusion-reason field was not available, exclusion checks are labelled as non-exclusive descriptive screens and should not be interpreted as a new filtering hierarchy. "
        "No outcome or image imputation was used; final analyses used complete eligible visits only."
    )

    # Image prose
    ef = image_tables["image_expected_found"]
    fmt = image_tables["image_format_dimensions"]
    exif = image_tables["image_exif_metadata"]
    issues = image_tables["image_issues"]
    stream = image_tables["image_stream_terms"]

    view_parts = []
    for _, r in ef.iterrows():
        view_parts.append(f"{r['View']}: expected {r['Expected files']}, found {r['Found']}, readable {r['Readable']}, missing {r['Missing']}, unreadable {r['Unreadable']}")
    view_sentence = "; ".join(view_parts)

    dim_parts = []
    for _, r in fmt.iterrows():
        if str(r.get("Files", "")).strip() != "":
            dim_parts.append(f"{r['View']} {r['Format']} {r['Width']}x{r['Height']} {r['Mode']} ({r['Files']} files; {r['Bit-depth evidence']})")
    dim_sentence = "; ".join(dim_parts[:10])
    if len(dim_parts) > 10:
        dim_sentence += "; additional dimension/mode combinations are listed in the aggregate workbook"

    exif_parts = []
    for _, r in exif.iterrows():
        exif_parts.append(f"{r['EXIF/metadata field']}: {r['Files retaining field']} files; {r['Common value / note']}")
    exif_sentence = "; ".join(exif_parts[:8])

    issue_parts = [f"{r['Issue']}: {r['Files']}" for _, r in issues.iterrows()]
    issue_sentence = "; ".join(issue_parts)

    stream_parts = [f"{r['Term']} ({r['Occurrences in final manifest paths']})" for _, r in stream.iterrows()]
    stream_sentence = "; ".join(stream_parts)

    s3 = (
        "The final analytic image files were programmatically inspected without using image content to infer any participant characteristic. "
        f"Expected/found counts by view were: {view_sentence}. "
        f"Decoded image format, dimensions and colour mode were: {dim_sentence}. "
        f"EXIF/software/export metadata retained in the files were: {exif_sentence}. "
        f"Image-file issues were: {issue_sentence}. "
        f"The image stream/channel terminology observed in final manifest paths or filenames was: {stream_sentence}. "
        "If acquisition/export software version, illumination mode or acquisition bit depth is not listed above, it was not recoverable from the archived files."
    )

    if unresolved:
        s3 += "\n\nItems not genuinely recoverable from the audited dataset/files are listed in the provenance file."

    return {
        "S1 Study setting and participant characteristics": s1,
        "S2 Eligibility, participant flow and missing data": s2,
        "S3 VISIA acquisition and image-file characteristics": s3,
    }


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    split_dir = first_existing(CANDIDATE_SPLIT_DIRS, "checkpoint_1_clean_361 split directory")
    image_root = first_existing(CANDIDATE_IMAGE_ROOTS, "image root")
    out_dir = first_existing(DEFAULT_OUT_DIRS, "output directory") or DEFAULT_OUT_DIRS[-1]
    out_dir = safe_mkdir(out_dir)

    if split_dir is None:
        raise RuntimeError("No checkpoint_1_clean_361 split directory was found. Set MELASMA_SPLIT_DIR.")

    print("[STEP] Loading final analytic cohort...", flush=True)
    final_df, final_prov = load_final_cohort(split_dir)
    patient_col = final_prov["patient_col"]
    visit_col = final_prov["visit_col"]
    print(f"[INFO] Final cohort rows={len(final_df)}, patients={final_df[patient_col].nunique()}, visits={final_df[visit_col].nunique()}", flush=True)

    # Discover source tables.
    roots = [p for p in CANDIDATE_SOURCE_ROOTS if p and p.exists()]
    print("[STEP] Discovering restricted/source tables...", flush=True)
    table_paths = list_candidate_tables(roots)
    print(f"[INFO] Candidate source tables found: {len(table_paths)}", flush=True)
    source_tables = load_source_tables(table_paths)
    print(f"[INFO] Loaded table/sheet objects: {len(source_tables)}", flush=True)

    unresolved = []
    prov = {
        "final_cohort": final_prov,
        "source_roots_scanned": [str(p) for p in roots],
        "expected_final_patients": EXPECTED_FINAL_PATIENTS,
        "expected_final_visits": EXPECTED_FINAL_VISITS,
    }

    if final_df[patient_col].nunique() != EXPECTED_FINAL_PATIENTS or final_df[visit_col].nunique() != EXPECTED_FINAL_VISITS:
        unresolved.append(
            f"Final cohort count mismatch: script found {final_df[patient_col].nunique()} patients and {final_df[visit_col].nunique()} visits; expected {EXPECTED_FINAL_PATIENTS} patients and {EXPECTED_FINAL_VISITS} visits."
        )

    print("[STEP] Summarising demographics and visit dates...", flush=True)
    demo_tables, demo_prov, demo_unres = summarize_demographics(final_df, patient_col, source_tables)
    prov.update(demo_prov)
    unresolved.extend(demo_unres)

    print("[STEP] Summarising treatment information...", flush=True)
    treatment_tables, treatment_prov, treatment_unres = treatment_summary(final_df, patient_col, source_tables)
    prov.update(treatment_prov)
    unresolved.extend(treatment_unres)

    print("[STEP] Reconstructing participant flow where source material permits...", flush=True)
    flow_tables, flow_prov, flow_unres = summarize_flow(final_df, patient_col, visit_col, source_tables)
    prov.update(flow_prov)
    unresolved.extend(flow_unres)

    print("[STEP] Auditing final analytic image metadata...", flush=True)
    image_tables, image_prov, image_unres = audit_images(final_df, image_root)
    prov.update(image_prov)
    unresolved.extend(image_unres)

    # Aggregate-only tables.
    tables = {}
    tables["README"] = pd.DataFrame([{
        "Item": "Scope",
        "Value": "Aggregate-only source-data and image-metadata audit; no ML model rerun; no image-content inference.",
    }, {
        "Item": "Generated",
        "Value": now_iso(),
    }])
    tables.update(demo_tables)
    tables.update(treatment_tables)
    tables.update(flow_tables)
    tables.update(image_tables)
    tables["source_table_inventory"] = source_table_inventory(source_tables)
    tables["unresolved_items"] = pd.DataFrame([{"Unresolved / not recoverable": x} for x in sorted(set(unresolved))]) if unresolved else pd.DataFrame([{"Unresolved / not recoverable": "None flagged by automated audit"}])

    prose = make_paste_ready_prose(final_df, patient_col, visit_col, demo_tables, flow_tables, treatment_tables, image_tables, unresolved)

    docx_path = out_dir / "Supplement_Data_Audit_Summary.docx"
    xlsx_path = out_dir / "Supplement_Data_Audit_Aggregates.xlsx"
    prov_path = out_dir / "Supplement_Data_Audit_Provenance.txt"
    json_path = out_dir / "Supplement_Data_Audit_Provenance.json"
    script_copy = out_dir / Path(globals().get("__file__", "R09_generate_restricted_supplement_data_audit_JUPYTER_SAFE_v3.py")).name

    print("[STEP] Writing deliverables...", flush=True)
    if openpyxl is None:
        raise RuntimeError("openpyxl is not installed. Install with: python -m pip install --user openpyxl")
    write_xlsx(xlsx_path, tables)
    write_docx(docx_path, prose)
    write_provenance(prov_path, prov, unresolved)
    json_path.write_text(json.dumps({"provenance": prov, "unresolved": sorted(set(unresolved))}, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    try:
        if "__file__" in globals() and Path(__file__).exists():
            script_copy.write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
        else:
            script_copy.write_text("# Script was executed from a Jupyter cell, so __file__ was not available.\n"
                                   "# Keep the original R09 script in the restricted archive.\n",
                                   encoding="utf-8")
    except Exception:
        pass

    print("\n[DONE] Aggregate-only deliverables written:", flush=True)
    print(f"  A. {docx_path}", flush=True)
    print(f"  B. {xlsx_path}", flush=True)
    print(f"  C. {prov_path}", flush=True)
    print(f"  Provenance JSON: {json_path}", flush=True)
    print(f"  Script copy: {script_copy}", flush=True)
    print("\n[IMPORTANT] Review unresolved_items in the workbook/provenance before copying text into the Supplement.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n[FAILED]", str(e), file=sys.stderr)
        traceback.print_exc()
        raise
