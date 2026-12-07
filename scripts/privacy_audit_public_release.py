from __future__ import annotations

import argparse
import re
from pathlib import Path
import csv
import json
import zipfile

FORBIDDEN_EXTS = {".pt", ".pth", ".npz", ".npy", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}
# Real images are not permitted, but synthetic images under examples/synthetic are allowed.
TEXT_EXTS = {".py", ".md", ".txt", ".csv", ".json", ".yaml", ".yml", ".toml", ".tsv", ".cff"}
FORBIDDEN_PATTERNS = {
    "local_unix_user_path": re.compile(r"/(?:users|home)/" + r"[A-Za-z0-9_.-]+(?:/|\b)", re.I),
    "windows_drive_path": re.compile(r"\b[A-Z]:" + r"[\\/]"),
    "email_address": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "raw_patient_folder_pattern": re.compile(r"P" + r"\d{3}_NO\.", re.I),
    "restricted_mapping_secret_pattern": re.compile(r"deid_" + r"salt|metadata_" + r"identifier_map|linkage_" + r"map", re.I),
}

ROW_LEVEL_NAME_HINTS = [
    "split_train", "split_val", "split_test", "patient_table", "oof_predictions",
    "predictions_test", "predictions_val", "fold_assignments", "adjacent_pair",
    "rater_by_visit", "individual_rater", "trajectory", "visit_distribution_deidentified",
    "cross_sectional_deidentified", "repeated_oof_deidentified", "high_masi_malar_sum_deidentified"
]

def is_synthetic(path: Path) -> bool:
    return "examples" in path.parts and "synthetic" in path.parts

def audit(repo_root: Path):
    findings = []
    for p in repo_root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(repo_root).as_posix()
        suffix = p.suffix.lower()

        if suffix in FORBIDDEN_EXTS and not is_synthetic(p):
            findings.append((rel, "forbidden_file_type", suffix))

        lower = rel.lower()
        for hint in ROW_LEVEL_NAME_HINTS:
            if hint in lower and not is_synthetic(p):
                findings.append((rel, "row_level_name_hint", hint))

        if suffix in TEXT_EXTS:
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            for label, pat in FORBIDDEN_PATTERNS.items():
                check_text = txt
                if label == "restricted_mapping_secret_pattern":
                    # Known source-code/config references, not secret contents.
                    allowed_references = {
                        "src/historical_scientific_code/s6_embedding_resolution_bundle/scripts/s6_export_embeddings.py": ("deid_" + "salt_file", "metadata_" + "identifier_map.csv"),
                        "src/historical_scientific_code/s6_embedding_resolution_bundle/config/s6_config.json": ("deid_" + "salt_file",),
                        "src/historical_scientific_code/s6_embedding_resolution_bundle/config/s6_config_template.json": ("deid_" + "salt_file",),
                    }
                    if rel in allowed_references and suffix == ".json":
                        try:
                            if json.loads(txt).get("deid_" + "salt_file") != "<RESTRICTED_SALT_FILE>":
                                findings.append((rel, "restricted_salt_path_not_placeholder", "config must use placeholder"))
                        except (ValueError, AttributeError):
                            findings.append((rel, "invalid_config", "cannot inspect restricted path placeholder"))
                    for token in allowed_references.get(rel, ()):
                        check_text = check_text.replace(token, "<known-source-reference>")
                if pat.search(check_text) or pat.search(rel):
                    findings.append((rel, label, "pattern match"))

            # Public non-synthetic CSVs should not contain obvious patient/visit/rater ID columns.
            if suffix in {".csv", ".tsv"} and not is_synthetic(p):
                sample = txt.splitlines()[:2]
                header = sample[0].lower() if sample else ""
                suspicious_cols = ["patient_id", "visit_id", "rater_id", "pair_id", "image_path", "img_path", "filename"]
                for col in suspicious_cols:
                    if col in header:
                        findings.append((rel, "possible_row_level_column", col))
    return findings

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=".")
    args = parser.parse_args()
    root = Path(args.repo_root).resolve()
    findings = audit(root)
    if findings:
        print("PUBLIC RELEASE AUDIT FAILED")
        for rel, label, detail in findings:
            print(f"{rel}\\t{label}\\t{detail}")
        raise SystemExit(1)
    print("PUBLIC RELEASE AUDIT PASSED")

if __name__ == "__main__":
    main()
