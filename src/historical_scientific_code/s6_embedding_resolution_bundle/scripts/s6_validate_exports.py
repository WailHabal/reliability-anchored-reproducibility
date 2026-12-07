#!/usr/bin/env python3
"""Validate completeness, privacy, fold roles, dimensions and provenance of S6 exports."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from s6_common import discover_export_dirs, load_export_dir, write_json


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--embeddings-root",required=True)
    ap.add_argument("--output",required=True)
    args=ap.parse_args()
    dirs=discover_export_dirs(args.embeddings_root)
    checks=[]; all_ok=True; dims={}
    for d in dirs:
        try:
            meta,arr,prov=load_export_dir(d)
            repeat=int(meta["repeat"].iloc[0]); fold=int(meta["fold"].iloc[0])
            role_sets={r:set(meta.loc[meta.cv_role==r,"patient_deid"]) for r in ["train","val","test"]}
            no_overlap=not(role_sets["train"]&role_sets["val"] or role_sets["train"]&role_sets["test"] or role_sets["val"]&role_sets["test"])
            roles_complete=set(meta.cv_role)=={"train","val","test"}
            finite=all(np.isfinite(v).all() for v in arr.values())
            pred_match=np.max(np.abs(arr["model_pred"].reshape(-1)-meta.model_pred.to_numpy()))<1e-5
            keydims={k:list(v.shape[1:]) for k,v in arr.items()}
            for k,v in keydims.items(): dims.setdefault(k,set()).add(tuple(v))
            ok=bool(no_overlap and roles_complete and finite and pred_match and prov.get("checkpoint_sha256"))
            all_ok &= ok
            checks.append({"repeat":repeat,"fold":fold,"n_rows":len(meta),"no_patient_overlap":no_overlap,"roles_complete":roles_complete,"finite_arrays":finite,"metadata_prediction_matches_npz":pred_match,"checkpoint_hash_present":bool(prov.get("checkpoint_sha256")),"ok":ok,"message":""})
        except Exception as e:
            all_ok=False; checks.append({"repeat":None,"fold":None,"n_rows":None,"no_patient_overlap":False,"roles_complete":False,"finite_arrays":False,"metadata_prediction_matches_npz":False,"checkpoint_hash_present":False,"ok":False,"message":repr(e)})
    dimension_consistency=all(len(s)==1 for s in dims.values())
    all_ok &= dimension_consistency and len(dirs)==15
    report={"n_exports":len(dirs),"expected_exports":15,"dimension_sets":{k:[list(x) for x in sorted(v)] for k,v in dims.items()},"dimension_consistency":dimension_consistency,"all_checks_pass":bool(all_ok),"checks":checks}
    path=Path(args.output); path.parent.mkdir(parents=True,exist_ok=True)
    write_json(report,path)
    pd.DataFrame(checks).to_csv(path.with_suffix('.csv'),index=False)
    print(json.dumps(report,indent=2))
    if not all_ok: raise SystemExit(2)
if __name__=="__main__": main()
