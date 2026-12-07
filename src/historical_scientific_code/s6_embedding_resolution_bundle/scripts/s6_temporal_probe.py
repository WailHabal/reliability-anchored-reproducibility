#!/usr/bin/env python3
"""Fold-specific temporal responsiveness audit using adjacent visit embedding differences."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from s6_common import discover_export_dirs, load_export_dir, patient_cluster_bootstrap, percentile_ci, regression_metrics, write_json

EMB_NAMES=["backbone_fused","penultimate"]

def pairs_for_role(meta, arr, role, emb_name, upper=20.0):
    sub=meta[meta.cv_role==role].copy()
    rows=[]; X=[]
    for patient,g in sub.groupby("patient_deid"):
        g=g.sort_values(["visit_order","days_since_first","visit_deid"])
        for i in range(len(g)-1):
            a,b=g.iloc[i],g.iloc[i+1]
            if a.true_masi>upper or b.true_masi>upper: continue
            ia,ib=int(a.array_row),int(b.array_row)
            X.append(arr[emb_name][ib]-arr[emb_name][ia])
            rows.append({"repeat":int(a["repeat"]),"fold":int(a["fold"]),"patient_deid":patient,
                         "visit1_deid":a.visit_deid,"visit2_deid":b.visit_deid,
                         "delta_true":float(b.true_masi-a.true_masi),
                         "delta_scalar":float(b.model_pred-a.model_pred),
                         "interval_days":int(b.days_since_first-a.days_since_first)})
    return pd.DataFrame(rows), np.asarray(X,dtype=np.float32)

def visits_for_role(meta, arr, role, emb_name, upper=20.0):
    m=(meta.cv_role==role)&(meta.true_masi<=upper)
    return meta.loc[m].copy(), arr[emb_name][m.to_numpy()]

def choose_alpha(Xtr,ytr,Xv,yv,grid):
    if len(Xv)<5: return float(grid[len(grid)//2])
    best=None
    for alpha in grid:
        pipe=Pipeline([("scale",StandardScaler()),("ridge",Ridge(alpha=float(alpha)))])
        pipe.fit(Xtr,ytr); pred=pipe.predict(Xv); mae=np.mean(np.abs(pred-yv))
        if best is None or mae<best[0]: best=(mae,float(alpha))
    return best[1]

def fit_ridge(Xtr,ytr,alpha):
    p=Pipeline([("scale",StandardScaler()),("ridge",Ridge(alpha=float(alpha)))])
    p.fit(Xtr,ytr); return p

def repeat_metrics(df):
    rows=[]
    for (rep,method),g in df.groupby(["repeat","method"]): rows.append({"repeat":rep,"method":method,**regression_metrics(g.delta_true,g.delta_pred)})
    return pd.DataFrame(rows)

def aggregate(df): return repeat_metrics(df).groupby("method",as_index=False).mean(numeric_only=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--embeddings-root",required=True)
    ap.add_argument("--output-dir",required=True)
    ap.add_argument("--upper",type=float,default=20.0)
    ap.add_argument("--alpha-grid",default="0.1,1,10,100")
    ap.add_argument("--bootstrap-n",type=int,default=2000)
    ap.add_argument("--bootstrap-seed",type=int,default=20260724)
    ap.add_argument("--permutation-n",type=int,default=1000)
    args=ap.parse_args(); grid=[float(x) for x in args.alpha_grid.split(',')]
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    held=[]; fold_info=[]
    for d in discover_export_dirs(args.embeddings_root):
        meta,arr,prov=load_export_dir(d)
        # scalar comparator is added once per fold using penultimate pair metadata.
        scalar_added=False
        for emb_name in EMB_NAMES:
            tr_df,Xtr=pairs_for_role(meta,arr,"train",emb_name,args.upper)
            va_df,Xva=pairs_for_role(meta,arr,"val",emb_name,args.upper)
            te_df,Xte=pairs_for_role(meta,arr,"test",emb_name,args.upper)
            if len(tr_df)<5 or len(te_df)==0: continue
            alpha_t=choose_alpha(Xtr,tr_df.delta_true.to_numpy(),Xva,va_df.delta_true.to_numpy(),grid) if len(va_df) else grid[len(grid)//2]
            Xfit=np.concatenate([Xtr,Xva]) if len(Xva) else Xtr; yfit=pd.concat([tr_df,va_df]).delta_true.to_numpy() if len(va_df) else tr_df.delta_true.to_numpy()
            temporal=fit_ridge(Xfit,yfit,alpha_t); pred_temporal=temporal.predict(Xte)
            # Cross-sectional direction: fit severity on visit embeddings, then difference predictions.
            trv,Xtrv=visits_for_role(meta,arr,"train",emb_name,args.upper); vav,Xvav=visits_for_role(meta,arr,"val",emb_name,args.upper)
            alpha_c=choose_alpha(Xtrv,trv.true_masi.to_numpy(),Xvav,vav.true_masi.to_numpy(),grid) if len(vav)>=5 else grid[len(grid)//2]
            Xcv=np.concatenate([Xtrv,Xvav]) if len(vav) else Xtrv; ycv=pd.concat([trv,vav]).true_masi.to_numpy() if len(vav) else trv.true_masi.to_numpy()
            cross=fit_ridge(Xcv,ycv,alpha_c)
            # Recreate test adjacent predictions from visit-level scores.
            tev,Xtev=visits_for_role(meta,arr,"test",emb_name,args.upper); tev=tev.copy(); tev["probe_visit_pred"]=cross.predict(Xtev)
            pred_map=dict(zip(tev.visit_deid,tev.probe_visit_pred))
            pred_cross=np.asarray([pred_map[b]-pred_map[a] for a,b in zip(te_df.visit1_deid,te_df.visit2_deid)])
            base=te_df.copy(); base["delta_pred"]=pred_temporal; base["method"]=f"{emb_name}_temporal_probe"; held.append(base)
            base=te_df.copy(); base["delta_pred"]=pred_cross; base["method"]=f"{emb_name}_cross_sectional_direction"; held.append(base)
            if not scalar_added:
                base=te_df.copy(); base["delta_pred"]=base.delta_scalar; base["method"]="scalar_output_change"; held.append(base)
                base=te_df.copy(); base["delta_pred"]=0.0; base["method"]="no_change"; held.append(base); scalar_added=True
            fold_info.append({"repeat":int(meta["repeat"].iloc[0]),"fold":int(meta["fold"].iloc[0]),"embedding":emb_name,"train_pairs":len(tr_df),"val_pairs":len(va_df),"test_pairs":len(te_df),"temporal_alpha":alpha_t,"cross_sectional_alpha":alpha_c})
    held=pd.concat(held,ignore_index=True); held.to_csv(out/"heldout_temporal_predictions.csv",index=False)
    pd.DataFrame(fold_info).to_csv(out/"fold_probe_registry.csv",index=False)
    rep=repeat_metrics(held); rep.to_csv(out/"repeat_metrics.csv",index=False); point=aggregate(held)
    boot=[]
    for b,samp in enumerate(patient_cluster_bootstrap(held,"patient_deid",args.bootstrap_n,args.bootstrap_seed)):
        v=aggregate(samp); v["bootstrap"]=b; boot.append(v)
    boot=pd.concat(boot,ignore_index=True)
    summary=[]
    for _,row in point.iterrows():
        bb=boot[boot.method==row.method]; rec={"method":row.method}
        for metric in ["mae","rmse","pearson","slope","bias"]:
            lo,hi=percentile_ci(bb[metric]); rec[metric]=float(row[metric]); rec[metric+"_ci_low"]=lo; rec[metric+"_ci_high"]=hi
        rec["mean_repeat_n"]=float(rep.loc[rep.method==row.method,"n"].mean()); summary.append(rec)
    summary=pd.DataFrame(summary); summary.to_csv(out/"summary_with_ci.csv",index=False)
    # Patient-block permutation: permute complete delta sequences among patients with equal pair counts, within repeat.
    rng=np.random.default_rng(args.bootstrap_seed+29); perm=[]
    for method,g0 in held.groupby("method"):
        obs=np.nanmean([regression_metrics(g.delta_true,g.delta_pred)["pearson"] for _,g in g0.groupby("repeat")]); null=[]
        for _ in range(args.permutation_n):
            vals=[]
            for _,g in g0.groupby("repeat"):
                gg=g.copy(); blocks={p:x.delta_true.to_numpy() for p,x in gg.groupby("patient_deid")}
                assigned={}
                for n in sorted(set(map(len,blocks.values()))):
                    pats=[p for p,v in blocks.items() if len(v)==n]; perm_p=rng.permutation(pats)
                    for p,q in zip(pats,perm_p): assigned[p]=blocks[q]
                yy=np.concatenate([assigned[p] for p,_ in gg.groupby("patient_deid")]); pp=np.concatenate([x.delta_pred.to_numpy() for _,x in gg.groupby("patient_deid")]); vals.append(regression_metrics(yy,pp)["pearson"])
            null.append(np.nanmean(vals))
        p=(1+sum(abs(x)>=abs(obs) for x in null))/(len(null)+1); perm.append({"method":method,"observed_pearson":obs,"permutation_p_two_sided":p,"n_permutations":len(null)})
    pd.DataFrame(perm).to_csv(out/"patient_block_permutation.csv",index=False)
    write_json({"analysis":"Within-patient frozen-embedding responsiveness to adjacent MASI change","primary_estimand":"Fold-specific probes; test predictions pooled within repeat; metrics averaged over repeats.","methods":["scalar output change","cross-sectional embedding severity direction","dedicated temporal delta-embedding probe","no-change comparator"],"summary":summary.to_dict(orient="records")},out/"analysis_summary.json")
    print(summary.to_string(index=False))
if __name__=="__main__": main()
