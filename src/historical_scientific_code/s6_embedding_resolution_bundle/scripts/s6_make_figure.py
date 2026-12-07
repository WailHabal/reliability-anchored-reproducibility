#!/usr/bin/env python3
"""Create the four-panel Supplementary Figure S6 from completed audit outputs."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS={
 "backbone_fused":"Backbone fused","penultimate":"Penultimate","scalar_output":"Scalar output",
 "scalar_output_change":"Scalar output Δ","backbone_fused_cross_sectional_direction":"Backbone severity direction",
 "penultimate_cross_sectional_direction":"Penultimate severity direction","backbone_fused_temporal_probe":"Backbone temporal probe",
 "penultimate_temporal_probe":"Penultimate temporal probe","no_change":"No change"
}

def errbar(ax,y,x,lo,hi,**kw): ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt='o',capsize=3,**kw)

def main():
 ap=argparse.ArgumentParser(); ap.add_argument("--high-dir",required=True); ap.add_argument("--temporal-dir",required=True); ap.add_argument("--output-prefix",required=True); args=ap.parse_args()
 high=Path(args.high_dir); temp=Path(args.temporal_dir); hs=pd.read_csv(high/"summary_with_ci.csv"); ts=pd.read_csv(temp/"summary_with_ci.csv"); scores=pd.read_csv(high/"heldout_probe_scores.csv")
 plt.rcParams.update({"font.family":"Arial","font.size":8,"axes.linewidth":0.8})
 fig,axs=plt.subplots(2,2,figsize=(9.2,6.4)); ax=axs[0,0]
 methods=[m for m in ["backbone_fused","penultimate","scalar_output"] if m in set(hs.method)]
 for i,m in enumerate(methods):
  r=hs[hs.method==m].iloc[0]; errbar(ax,i,r.auroc,r.auroc_ci_low,r.auroc_ci_high,color='black')
 ax.set_yticks(range(len(methods)),[LABELS[m] for m in methods]); ax.set_xlim(0,1); ax.axvline(0.5,ls='--',color='0.6'); ax.set_xlabel('AUROC'); ax.set_title('A  High-MASI versus medium separability',loc='left',fontweight='bold')
 ax=axs[0,1]; m="penultimate" if "penultimate" in set(scores.method) else methods[0]; d=scores[scores.method==m]
 rng=np.random.default_rng(1)
 for j,(label,val) in enumerate([('Medium',0),('High-MASI',1)]):
  v=d.loc[d.y_true==val,'score'].to_numpy(); x=np.full(len(v),j)+rng.normal(0,0.045,len(v)); ax.scatter(x,v,s=10,alpha=.55); ax.boxplot(v,positions=[j],widths=.35,showfliers=False)
 ax.set_xticks([0,1],['Medium','High-MASI']); ax.set_ylabel('Held-out probe score'); ax.set_title('B  Penultimate held-out scores',loc='left',fontweight='bold')
 ax=axs[1,0]; methods_t=[m for m in ["scalar_output_change","backbone_fused_cross_sectional_direction","penultimate_cross_sectional_direction","backbone_fused_temporal_probe","penultimate_temporal_probe"] if m in set(ts.method)]
 for i,m in enumerate(methods_t):
  r=ts[ts.method==m].iloc[0]; errbar(ax,i,r.pearson,r.pearson_ci_low,r.pearson_ci_high,color='black')
 ax.set_yticks(range(len(methods_t)),[LABELS[m] for m in methods_t]); ax.axvline(0,ls='--',color='0.6'); ax.set_xlim(-.4,.8); ax.set_xlabel('Pearson r with observed adjacent ΔMASI'); ax.set_title('C  Temporal responsiveness',loc='left',fontweight='bold')
 ax=axs[1,1]; methods_m=[m for m in ["no_change","scalar_output_change","backbone_fused_cross_sectional_direction","penultimate_cross_sectional_direction","backbone_fused_temporal_probe","penultimate_temporal_probe"] if m in set(ts.method)]
 for i,m in enumerate(methods_m):
  r=ts[ts.method==m].iloc[0]; errbar(ax,i,r.mae,r.mae_ci_low,r.mae_ci_high,color='black')
 ax.set_yticks(range(len(methods_m)),[LABELS[m] for m in methods_m]); ax.set_xlabel('Adjacent-change MAE'); ax.set_title('D  Change error versus no-change',loc='left',fontweight='bold')
 for ax in axs.ravel(): ax.spines[['top','right']].set_visible(False)
 fig.tight_layout(); prefix=Path(args.output_prefix); prefix.parent.mkdir(parents=True,exist_ok=True); fig.savefig(str(prefix)+'.png',dpi=600,bbox_inches='tight'); fig.savefig(str(prefix)+'.pdf',bbox_inches='tight'); plt.close(fig)
if __name__=="__main__": main()
