"""Synthetic-only execution test of the historical training routine.

Tiny mode substitutes only the feature extractor and uses reduced image size.
Full mode uses the recorded timm backbone, random weights and 320-pixel input.
Neither mode reproduces the scientific study or proves numerical equivalence.
All training artefacts are temporary and are not part of the repository.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_validation.schemas import COMPONENTS, validate_synthetic_manifest

SOURCE = ROOT / 'src/historical_scientific_code/R08C_v2_script.py'
ARMS = {'A': 'A_total_only', 'B': 'B_components_only', 'C': 'C_multitask_revised'}

class TinyFeatureExtractor(nn.Module):
    """Test double; not a ConvNeXtV2 model or a study model."""
    num_features = 16
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(3,16,3,padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
    def forward(self, x):
        return self.layers(x)

def load_historical_runner():
    spec = importlib.util.spec_from_file_location('historical_training_smoke', SOURCE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

def fixture():
    base = ROOT/'examples/synthetic'
    df = pd.read_csv(base/'synthetic_manifest.csv')
    validate_synthetic_manifest(df)
    for k in ('front_image','left_image','right_image'):
        for f in df[k]:
            p=(base/f).resolve()
            if not p.is_relative_to(base.resolve()) or not p.is_file():
                raise ValueError('Missing or out-of-fixture image')
    df = df.rename(columns={'synthetic_patient_id':'patient_group_id','synthetic_visit_id':'visit_id',
        'synthetic_masi_total':'MASI_total_mean','synthetic_masi_std':'MASI_total_std',
        'front_image':'img_path_1','left_image':'img_path_2','right_image':'img_path_3',
        **{f'synthetic_{c}':c for c in COMPONENTS}})
    df['visit_yyyymmdd'] = (pd.Timestamp('2000-01-01') + pd.to_timedelta(30*df.synthetic_visit_index, unit='D')).dt.strftime('%Y%m%d')
    roles = {s:df[df.split==s].copy() for s in ('train','tuning','test')}
    return base, df, roles

def adjacent_deltas(df, pred_col=None):
    rows=[]
    for _,g in df.groupby('patient_group_id'):
        g=g.sort_values('synthetic_visit_index')
        for i in range(len(g)-1):
            a,b=g.iloc[i],g.iloc[i+1]
            if a.MASI_total_mean<=20 and b.MASI_total_mean<=20:
                rec={'actual':float(b.MASI_total_mean-a.MASI_total_mean)}
                if pred_col: rec['predicted']=float(b[pred_col]-a[pred_col])
                rows.append(rec)
    return pd.DataFrame(rows)

def run(args):
    base, df, roles=fixture()
    m=load_historical_runner()
    m.IMAGE_ROOT=str(base)
    m.SPLIT_DIR='synthetic fixture'
    m.PRETRAINED=False  # no external weights required; smoke-only override
    m.IMAGE_SIZE=64 if args.mode=='tiny' else 320
    m.BATCH_SIZE=4 if args.mode=='tiny' else 2
    m.MAX_EPOCHS=2
    m.EARLYSTOP_PATIENCE=3
    m.NUM_WORKERS=0
    m.DPI=60
    m.SAVE_FOLD_TEST_PLOTS_AND_THUMBS=False
    m.RUN_TAG='synthetic_execution_test'
    pt=df.groupby('patient_group_id')['MASI_total_mean'].agg(['max','median','mean','count']).reset_index().rename(columns={'max':'patient_max','median':'patient_median','mean':'patient_mean','count':'n_visits'})
    pt['sev_bin']=pt.patient_max.apply(m.severity_bin)
    reports=[]
    with tempfile.TemporaryDirectory(prefix='masi_synthetic_') as t:
        for arm in args.arms:
            m.set_seed(42)
            out=m.train_one_strategy(ARMS[arm], 'none', roles['train'],roles['tuning'],roles['test'],pt,Path(t))
            required=['best_model.pt','metrics_history.csv','checkpoint_selection_table.csv','predictions_val.csv','predictions_test.csv','summary.json','prediction_metrics_overall.csv']
            assert all((out/x).is_file() for x in required), 'Missing training artefacts'
            summary=json.loads((out/'summary.json').read_text())
            hist=pd.read_csv(out/'metrics_history.csv')
            sel=pd.read_csv(out/'checkpoint_selection_table.csv')
            assert len(hist)==2 and np.isfinite(hist[['train_rmse','val_rmse','train_mae','val_mae']].to_numpy()).all()
            assert sel.selected_checkpoint.astype(bool).sum()==1
            assert int(summary['best_epoch'])==int(hist.loc[hist.val_rmse.idxmin(),'epoch']) or abs(float(summary['val_best_rmse'])-float(hist.val_rmse.min()))<=m.MIN_DELTA_RMSE
            for filename,role in [('predictions_val.csv','tuning'),('predictions_test.csv','test')]:
                pred=pd.read_csv(out/filename)
                assert pred.visit_id.tolist()==roles[role].visit_id.tolist(), 'Prediction/visit ordering mismatch'
                assert np.allclose(pred.y_true_total,roles[role].MASI_total_mean)
                assert np.isfinite(pred.filter(regex=r'^y_pred_total_').to_numpy()).all()
                assert pred.filter(regex=r'^y_pred_total_').shape[1]>0
            pred=pd.read_csv(out/'predictions_test.csv')
            primary='y_pred_total_derived' if arm=='B' else 'y_pred_total_direct'
            train_delta=adjacent_deltas(roles['train']); test_delta=adjacent_deltas(pred,primary)
            assert len(train_delta)>0 and len(test_delta)>0 and np.isfinite(test_delta.to_numpy()).all()
            actual=test_delta.actual.to_numpy(); predicted=test_delta.predicted.to_numpy()
            comparators=[predicted,np.zeros(len(actual)),np.repeat(train_delta.actual.mean(),len(actual)),np.repeat(train_delta.actual.median(),len(actual))]
            assert all(np.isfinite(np.mean(np.abs(actual-p))) for p in comparators)
            reports.append({'arm':arm,'epochs':len(hist),'checkpoint_selected':True,'test_rows_aligned':True,'test_adjacent_pairs':len(test_delta),'finite_change_metrics':True})
    print(json.dumps({'status':'PASS','synthetic_only':True,'backbone_mode':args.mode,'device':'cuda' if torch.cuda.is_available() else 'cpu','torch_version':torch.__version__,'tests':reports},indent=2))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--mode',choices=['tiny','full'],default='tiny'); p.add_argument('--arms',nargs='+',choices=list(ARMS),default=['A','B','C']); args=p.parse_args()
    if args.mode=='tiny':
        torch.set_num_threads(2)
        timm=ModuleType('timm'); data=ModuleType('timm.data')
        timm.create_model=lambda *a,**k:TinyFeatureExtractor()
        data.resolve_model_data_config=lambda *a,**k:{'mean':(0.485,0.456,0.406),'std':(0.229,0.224,0.225)}
        timm.data=data
        with patch.dict(sys.modules,{'timm':timm,'timm.data':data}):
            run(args)
    else:
        import timm  # fail explicitly if the recorded dependency is absent
        run(args)
if __name__=='__main__':
    main()
