#!/usr/bin/env python3
"""Discover the 15 corrected 08cV2 fold runs and check checkpoint/image availability."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
from s6_common import read_json, sha256_file


def resolve_checkpoint(run_dir: Path, summary: dict, checkpoint_root: str | None) -> Path:
    local = run_dir / "best_model.pt"
    if local.exists():
        return local
    reported = Path(str(summary.get("best_checkpoint_path", "")))
    if reported.exists():
        return reported
    if checkpoint_root:
        root = Path(checkpoint_root)
        # Preserve repeat/fold/run-name relative path under runs/ when possible.
        parts = run_dir.parts
        if "runs" in parts:
            rel = Path(*parts[parts.index("runs")+1:])
            candidate = root / "runs" / rel / "best_model.pt"
            if candidate.exists():
                return candidate
        hits = list(root.glob(f"**/{run_dir.name}/best_model.pt"))
        if len(hits) == 1:
            return hits[0]
    return reported if str(reported) else local


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv-root", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--checkpoint-root", default="")
    ap.add_argument("--image-root-override", default="")
    args = ap.parse_args()
    cv_root = Path(args.cv_root)
    rows = []
    for rep_dir in sorted((cv_root / "runs").glob("repeat_*")):
        rep = int(rep_dir.name.split("_")[-1])
        for fold_dir in sorted(rep_dir.glob("fold_*")):
            fold = int(fold_dir.name.split("_")[-1])
            run_dirs = [p for p in fold_dir.iterdir() if p.is_dir() and (p/"summary.json").exists()]
            if len(run_dirs) != 1:
                raise RuntimeError(f"Expected one completed run in {fold_dir}, found {len(run_dirs)}")
            run_dir = run_dirs[0]
            summary = read_json(run_dir / "summary.json")
            cfg = read_json(run_dir / "config.json")
            ckpt = resolve_checkpoint(run_dir, summary, args.checkpoint_root or None)
            split_counts, patient_counts, image_checks = {}, {}, []
            for role in ["train", "val", "test"]:
                df = pd.read_csv(run_dir / f"split_{role}.csv")
                split_counts[role] = len(df)
                patient_counts[role] = df["patient_group_id"].nunique()
                for col in ["img_path_1", "img_path_2", "img_path_3"]:
                    if col not in df: continue
                    for raw in df[col].head(3):
                        p = Path(str(raw))
                        if args.image_root_override and not p.exists():
                            p = Path(args.image_root_override) / p.name
                        image_checks.append(p.exists())
            rows.append({
                "registry_index": len(rows), "repeat": rep, "fold": fold,
                "run_dir": str(run_dir), "checkpoint_path": str(ckpt),
                "checkpoint_exists": bool(ckpt.exists()),
                "checkpoint_sha256": sha256_file(ckpt) if ckpt.exists() else "",
                "backbone": cfg.get("backbone", ""), "image_size": cfg.get("image_size", ""),
                "train_visits": split_counts["train"], "val_visits": split_counts["val"], "test_visits": split_counts["test"],
                "train_patients": patient_counts["train"], "val_patients": patient_counts["val"], "test_patients": patient_counts["test"],
                "sample_image_paths_exist": bool(all(image_checks)) if image_checks else False,
            })
    out = pd.DataFrame(rows)
    if len(out) != 15:
        raise RuntimeError(f"Expected 15 corrected fold runs, found {len(out)}")
    path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(out[["registry_index","repeat","fold","checkpoint_exists","sample_image_paths_exist"]].to_string(index=False))
    missing = out[~out.checkpoint_exists]
    if len(missing):
        print(f"\nWARNING: {len(missing)} best_model.pt files are not accessible. Retrieve them on HPC before export.")

if __name__ == "__main__": main()
