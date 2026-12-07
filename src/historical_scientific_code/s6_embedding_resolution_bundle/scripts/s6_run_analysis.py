#!/usr/bin/env python3
"""Run validation, both S6 analyses and final figure after fold exports are complete."""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path

def run(cmd):
    print("\n+", " ".join(map(str,cmd)), flush=True)
    subprocess.run(cmd, check=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); args=ap.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    scripts=Path(__file__).resolve().parent; out=Path(cfg["output_root"]); emb=out/"01_embeddings"
    run([sys.executable,scripts/"s6_validate_exports.py","--embeddings-root",emb,"--output",out/"02_validation"/"embedding_validation_report.json"])
    run([sys.executable,scripts/"s6_high_masi_probe.py","--embeddings-root",emb,"--output-dir",out/"03_high_masi_probe","--c",str(cfg.get("probe_c",1.0)),"--bootstrap-n",str(cfg.get("bootstrap_n",2000)),"--bootstrap-seed",str(cfg.get("bootstrap_seed",20260724)),"--permutation-n",str(cfg.get("permutation_n",1000))])
    run([sys.executable,scripts/"s6_temporal_probe.py","--embeddings-root",emb,"--output-dir",out/"04_temporal_probe","--upper",str(cfg.get("temporal_upper_inclusive",20)),"--alpha-grid",','.join(map(str,cfg.get("ridge_alpha_grid",[0.1,1,10,100]))),"--bootstrap-n",str(cfg.get("bootstrap_n",2000)),"--bootstrap-seed",str(cfg.get("bootstrap_seed",20260724)),"--permutation-n",str(cfg.get("permutation_n",1000))])
    run([sys.executable,scripts/"s6_make_figure.py","--high-dir",out/"03_high_masi_probe","--temporal-dir",out/"04_temporal_probe","--output-prefix",out/"05_figure"/"Melasma_Supplementary_Figure_S6_Embedding_Resolution_Audit"])
if __name__=="__main__": main()
