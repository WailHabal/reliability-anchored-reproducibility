#!/usr/bin/env python3
"""Export fold-specific deterministic embeddings from corrected 08cV2 checkpoints.

This script never pools raw embeddings across independently trained fold models.
It writes one self-contained export per repeat/fold with restricted and shareable metadata.
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import timm

from s6_common import add_visit_order, load_or_create_salt, read_json, sha256_file, stable_hash, write_json

class ThreeViewDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_size: int, mean, std, image_root_override: str=""):
        self.df = df.reset_index(drop=True)
        self.image_root_override = Path(image_root_override) if image_root_override else None
        self.tf = transforms.Compose([
            transforms.Resize(int(image_size * 1.1)), transforms.CenterCrop(image_size),
            transforms.ToTensor(), transforms.Normalize(mean=mean, std=std),
        ])
    def __len__(self): return len(self.df)
    def _resolve(self, raw):
        p = Path(str(raw))
        if p.exists(): return p
        if self.image_root_override:
            # First try preserving the final path components, then basename only.
            for n in [5,4,3,2,1]:
                try:
                    q = self.image_root_override / Path(*p.parts[-n:])
                    if q.exists(): return q
                except Exception: pass
            q = self.image_root_override / p.name
            if q.exists(): return q
        raise FileNotFoundError(f"Image not found: {p}")
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        imgs = []
        for col in ["img_path_1", "img_path_2", "img_path_3"]:
            path = self._resolve(row[col])
            imgs.append(self.tf(Image.open(path).convert("RGB")))
        return torch.stack(imgs, 0), torch.ones(3, dtype=torch.float32), idx

class ConvNeXtV2Feature(nn.Module):
    def __init__(self, name: str):
        super().__init__()
        self.model = timm.create_model(name, pretrained=False, num_classes=0, global_pool="avg")
        self.feat_dim = int(getattr(self.model, "num_features"))
    def forward(self, x): return self.model(x)

class TotalOnlyModel(nn.Module):
    def __init__(self, backbone: str):
        super().__init__()
        self.backbone = ConvNeXtV2Feature(backbone)
        F = self.backbone.feat_dim
        self.head_total = nn.Sequential(nn.Linear(F,512), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(512,1))
    def extract(self, x, vm):
        B,V,C,H,W = x.shape
        view = self.backbone(x.view(B*V,C,H,W)).view(B,V,-1)
        mask = vm.unsqueeze(-1)
        fused = (view*mask).sum(1)/mask.sum(1).clamp(min=1.0)
        pen = torch.relu(self.head_total[0](fused))
        pred = torch.nn.functional.softplus(self.head_total(fused)).squeeze(1)
        return view, fused, pen, pred


def find_checkpoint(run_dir: Path, registry_row: pd.Series | None) -> Path:
    candidates = [run_dir/"best_model.pt"]
    if registry_row is not None and str(registry_row.get("checkpoint_path", "")):
        candidates.append(Path(str(registry_row["checkpoint_path"])))
    summary = read_json(run_dir/"summary.json")
    if summary.get("best_checkpoint_path"):
        candidates.append(Path(summary["best_checkpoint_path"]))
    for p in candidates:
        if p.exists(): return p
    raise FileNotFoundError("No accessible best_model.pt. Checked:\n" + "\n".join(map(str,candidates)))


def load_state(checkpoint: Path, model: nn.Module):
    obj = torch.load(checkpoint, map_location="cpu")
    state = obj.get("model", obj.get("state_dict", obj)) if isinstance(obj, dict) else obj
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch. Missing={missing}; unexpected={unexpected}")
    return obj


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="")
    ap.add_argument("--registry-csv", default="")
    ap.add_argument("--registry-index", type=int, default=None)
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--deid-salt-file", required=True)
    ap.add_argument("--image-root-override", default="")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    args=ap.parse_args()
    registry_row=None
    if args.registry_csv:
        reg=pd.read_csv(args.registry_csv)
        if args.registry_index is None: raise ValueError("--registry-index is required with --registry-csv")
        registry_row=reg.loc[reg.registry_index.astype(int)==int(args.registry_index)].iloc[0]
        run_dir=Path(registry_row["run_dir"])
        repeat, fold=int(registry_row["repeat"]), int(registry_row["fold"])
    else:
        run_dir=Path(args.run_dir)
        if not run_dir: raise ValueError("Provide --run-dir or registry arguments")
        repeat=int(run_dir.parent.parent.name.split("_")[-1]); fold=int(run_dir.parent.name.split("_")[-1])
    out_dir=Path(args.output_root)/f"repeat_{repeat:02d}"/f"fold_{fold:02d}"
    if out_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {out_dir}. Use --overwrite after auditing it.")
    out_dir.mkdir(parents=True, exist_ok=True)
    restricted=Path(args.output_root)/"restricted"/f"repeat_{repeat:02d}"/f"fold_{fold:02d}"
    restricted.mkdir(parents=True, exist_ok=True)
    salt=load_or_create_salt(args.deid_salt_file)
    cfg=read_json(run_dir/"config.json"); data_cfg=read_json(run_dir/"data_config.json")
    ckpt=find_checkpoint(run_dir, registry_row)
    device=torch.device(args.device if args.device!="cuda" or torch.cuda.is_available() else "cpu")
    model=TotalOnlyModel(cfg["backbone"]); ckpt_obj=load_state(ckpt,model); model.eval().to(device)
    all_meta=[]; view_arr=[]; fused_arr=[]; pen_arr=[]; pred_arr=[]; internal_rows=[]
    cursor=0
    with torch.inference_mode():
        for role in ["train","val","test"]:
            df=pd.read_csv(run_dir/f"split_{role}.csv")
            df=add_visit_order(df)
            ds=ThreeViewDataset(df,int(cfg["image_size"]),data_cfg["mean"],data_cfg["std"],args.image_root_override)
            dl=DataLoader(ds,batch_size=args.batch_size,shuffle=False,num_workers=args.num_workers,pin_memory=(device.type=="cuda"))
            role_view=[]; role_fused=[]; role_pen=[]; role_pred=[]; order=[]
            for x,vm,idx in dl:
                x=x.to(device,non_blocking=True); vm=vm.to(device,non_blocking=True)
                v,f,p,y=model.extract(x,vm)
                role_view.append(v.cpu().numpy().astype(np.float32)); role_fused.append(f.cpu().numpy().astype(np.float32)); role_pen.append(p.cpu().numpy().astype(np.float32)); role_pred.append(y.cpu().numpy().astype(np.float32)); order.extend(idx.numpy().tolist())
            if order != list(range(len(df))): raise RuntimeError(f"Unexpected loader order for {role}")
            V=np.concatenate(role_view); F=np.concatenate(role_fused); P=np.concatenate(role_pen); Y=np.concatenate(role_pred)
            # Compare against existing deterministic test predictions.
            if role=="test" and (run_dir/"predictions_test.csv").exists():
                old=pd.read_csv(run_dir/"predictions_test.csv")
                old=old.set_index("visit_id").loc[df.visit_id]
                maxdiff=float(np.max(np.abs(old.y_pred_total_direct.to_numpy()-Y)))
                if maxdiff > 1e-3:
                    print(f"WARNING: Checkpoint/transform prediction mismatch recorded but not stopped: max |delta|={maxdiff:.6g}", flush=True)
            for i,row in df.reset_index(drop=True).iterrows():
                patient_raw=str(row["patient_group_id"]); visit_raw=str(row["visit_id"])
                all_meta.append({
                    "array_row": cursor+i, "repeat":repeat, "fold":fold, "cv_role":role,
                    "patient_deid":stable_hash(patient_raw,salt,"PAT"), "visit_deid":stable_hash(visit_raw,salt,"VIS"),
                    "visit_order":int(row["visit_order"]), "days_since_first":int(row["days_since_first"]),
                    "true_masi":float(row["MASI_total_mean"]), "model_pred":float(Y[i]),
                    "severity_group":"high" if row["MASI_total_mean"]>20 else ("medium" if row["MASI_total_mean"]>10 else "low"),
                })
                internal_rows.append({
                    "array_row":cursor+i,"repeat":repeat,"fold":fold,"cv_role":role,
                    "patient_group_id":patient_raw,"visit_id":visit_raw,"visit_date":str(row.get("visit_date",row.get("visit_yyyymmdd",""))),
                    "patient_deid":all_meta[-1]["patient_deid"],"visit_deid":all_meta[-1]["visit_deid"],
                })
            cursor+=len(df); view_arr.append(V); fused_arr.append(F); pen_arr.append(P); pred_arr.append(Y)
    meta=pd.DataFrame(all_meta); internal=pd.DataFrame(internal_rows)
    meta.to_csv(out_dir/"metadata_deidentified.csv",index=False)
    internal.to_csv(restricted/"metadata_identifier_map.csv",index=False)
    np.savez_compressed(out_dir/"embeddings.npz", view_features=np.concatenate(view_arr), backbone_fused=np.concatenate(fused_arr), penultimate=np.concatenate(pen_arr), model_pred=np.concatenate(pred_arr))
    prov={
        "repeat":repeat,"fold":fold,"run_dir":str(run_dir),"checkpoint_path":str(ckpt),"checkpoint_sha256":sha256_file(ckpt),
        "checkpoint_epoch":int(ckpt_obj.get("epoch",-1)) if isinstance(ckpt_obj,dict) else -1,
        "backbone":cfg["backbone"],"image_size":cfg["image_size"],"mean":data_cfg["mean"],"std":data_cfg["std"],
        "n_rows":len(meta),"n_train":int((meta.cv_role=="train").sum()),"n_val":int((meta.cv_role=="val").sum()),"n_test":int((meta.cv_role=="test").sum()),
        "embedding_dimensions":{"view_features":list(np.concatenate(view_arr).shape[1:]),"backbone_fused":int(np.concatenate(fused_arr).shape[1]),"penultimate":int(np.concatenate(pen_arr).shape[1])},
        "privacy":"Shareable metadata contain hashed patient/visit IDs and relative chronology only. Identifier map is restricted.",
    }
    write_json(prov,out_dir/"provenance.json")
    print(json.dumps(prov,indent=2))
if __name__=="__main__": main()
