#!/usr/bin/env python3
"""Fold-specific frozen linear probes for high-MASI (>20) versus medium (>10 to <=20)."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from s6_common import binary_metrics, discover_export_dirs, load_export_dir, patient_cluster_bootstrap, percentile_ci, write_json

EMB_NAMES=["backbone_fused","penultimate"]

def fit_score(Xtr,ytr,Xte,C):
    if len(np.unique(ytr))<2: raise ValueError("Training set has only one class")
    pipe=Pipeline([("scale",StandardScaler()),("clf",LogisticRegression(C=C,class_weight="balanced",solver="liblinear",max_iter=3000,random_state=42))])
    pipe.fit(Xtr,ytr)
    return pipe.predict_proba(Xte)[:,1]

def repeat_metrics(df):
    rows=[]
    for (rep,method),g in df.groupby(["repeat","method"]):
        rows.append({"repeat":rep,"method":method,**binary_metrics(g.y_true,g.score)})
    return pd.DataFrame(rows)

def aggregate_estimand(df):
    r=repeat_metrics(df)
    return r.groupby("method",as_index=False).mean(numeric_only=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--embeddings-root",required=True)
    ap.add_argument("--output-dir",required=True)
    ap.add_argument("--c",type=float,default=1.0)
    ap.add_argument("--bootstrap-n",type=int,default=2000)
    ap.add_argument("--bootstrap-seed",type=int,default=20260724)
    ap.add_argument("--permutation-n",type=int,default=1000)
    args=ap.parse_args()
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    held=[]; fold_rows=[]
    for d in discover_export_dirs(args.embeddings_root):
        meta,arr,prov=load_export_dir(d)
        eligible=(meta.true_masi>10)&(meta.true_masi<=20) | (meta.true_masi>20)
        train_mask=eligible & meta.cv_role.isin(["train","val"])
        test_mask=eligible & (meta.cv_role=="test")
        ytr=(meta.loc[train_mask,"true_masi"].to_numpy()>20).astype(int)
        yte=(meta.loc[test_mask,"true_masi"].to_numpy()>20).astype(int)
        for name in EMB_NAMES:
            score=fit_score(arr[name][train_mask.to_numpy()],ytr,arr[name][test_mask.to_numpy()],args.c)
            sub=meta.loc[test_mask,["repeat","fold","patient_deid","visit_deid","true_masi"]].copy(); sub["y_true"]=yte; sub["score"]=score; sub["method"]=name; held.append(sub)
            fold_rows.append({"repeat":int(meta["repeat"].iloc[0]),"fold":int(meta["fold"].iloc[0]),"method":name,**binary_metrics(yte,score),"n_train":len(ytr),"n_train_pos":int(ytr.sum())})
        sub=meta.loc[test_mask,["repeat","fold","patient_deid","visit_deid","true_masi"]].copy(); sub["y_true"]=yte; sub["score"]=meta.loc[test_mask,"model_pred"].to_numpy(); sub["method"]="scalar_output"; held.append(sub)
        fold_rows.append({"repeat":int(meta["repeat"].iloc[0]),"fold":int(meta["fold"].iloc[0]),"method":"scalar_output",**binary_metrics(yte,sub.score),"n_train":np.nan,"n_train_pos":np.nan})
    held=pd.concat(held,ignore_index=True); held.to_csv(out/"heldout_probe_scores.csv",index=False)
    pd.DataFrame(fold_rows).to_csv(out/"fold_metrics.csv",index=False)
    rep=repeat_metrics(held); rep.to_csv(out/"repeat_metrics.csv",index=False)
    point=aggregate_estimand(held)
    boot=[]
    for b,samp in enumerate(patient_cluster_bootstrap(held,"patient_deid",args.bootstrap_n,args.bootstrap_seed)):
        vals=aggregate_estimand(samp)
        vals["bootstrap"]=b; boot.append(vals)
    boot=pd.concat(boot,ignore_index=True)
    summary=[]
    for _,row in point.iterrows():
        method=row.method; bb=boot[boot.method==method]
        rec={"method":method}
        for metric in ["auroc","auprc"]:
            lo,hi=percentile_ci(bb[metric]); rec[metric]=float(row[metric]); rec[metric+"_ci_low"]=lo; rec[metric+"_ci_high"]=hi
        rec["mean_repeat_n_pos"]=float(rep.loc[rep.method==method,"n_pos"].mean()); rec["mean_repeat_n_neg"]=float(rep.loc[rep.method==method,"n_neg"].mean())
        summary.append(rec)
    summary=pd.DataFrame(summary); summary.to_csv(out/"summary_with_ci.csv",index=False)
    # Patient-block permutation on held-out scores, using patient-max label and score within repeat.
    rng=np.random.default_rng(args.bootstrap_seed+17); perm_rows=[]
    patient=held.groupby(["repeat","method","patient_deid"],as_index=False).agg(y_true=("y_true","max"),score=("score","max"))
    for method,g0 in patient.groupby("method"):
        obs=np.nanmean([binary_metrics(g.y_true,g.score)["auroc"] for _,g in g0.groupby("repeat")])
        null=[]
        for _ in range(args.permutation_n):
            vals=[]
            for _,g in g0.groupby("repeat"):
                yy=rng.permutation(g.y_true.to_numpy()); vals.append(binary_metrics(yy,g.score.to_numpy())["auroc"])
            null.append(np.nanmean(vals))
        p=(1+sum(x>=obs for x in null))/(len(null)+1)
        perm_rows.append({"method":method,"observed_patient_level_auroc":obs,"permutation_p":p,"n_permutations":len(null)})
    pd.DataFrame(perm_rows).to_csv(out/"patient_block_permutation.csv",index=False)
    write_json({"analysis":"High-MASI (>20) versus medium (>10 to <=20) frozen linear probe","primary_estimand":"Per-repeat held-out metrics averaged across three repeats; raw embeddings never pooled across fold models.","probe":"Fixed L2 logistic regression, standardised within fold, class_weight=balanced.","summary":summary.to_dict(orient="records")},out/"analysis_summary.json")
    print(summary.to_string(index=False))
if __name__=="__main__": main()
