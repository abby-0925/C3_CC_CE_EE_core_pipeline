#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
02a_extract_C3_4S156_roi_metrics.py

把C3队列的体素级FDC/SDC图分割为与当前受体相似性网络完全一致的4S156 ROI。

已知C3默认目录：
FDC:
  /data02/tanghui/C3_lesion_newversion/C3_img_aftercheck/FDCImg
SDC:
  /data02/tanghui/C3_lesion_newversion/C3_img_aftercheck/SDCImg

FDC输出：
  signed_mean
  abs_mean       <-- “损伤是否落在核心区”的首选定位指标
  pos_mean
  neg_abs_mean

SDC输出：
  mean
  p95
  max
  nonzero_fraction

程序会把4S156 atlas按每张FDC/SDC图的affine和shape做最近邻重采样，
因此FDC 3mm、SDC 2mm不要求与atlas原始分辨率一致。
"""

from __future__ import annotations
import argparse, json, re
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to

FDC_DIR = Path("/data02/tanghui/C3_lesion_newversion/C3_img_aftercheck/FDCImg")
SDC_DIR = Path("/data02/tanghui/C3_lesion_newversion/C3_img_aftercheck/SDCImg")
ATLAS = Path(
    "/data01/home/tanghui/hansen_receptors/code/4S156/"
    "tpl-MNI152NLin6Asym_atlas-4S156Parcels_res-01_dseg.nii.gz"
)
OUT = Path(
    "/data01/home/tanghui/hansen_receptors/"
    "results_4S156_Hansen_extended_156/C3_roi_metrics"
)
NROI = 156

def log(x): print(x, flush=True)

def sid_from_name(path):
    s=path.name
    s=s[:-7] if s.endswith(".nii.gz") else (s[:-4] if s.endswith(".nii") else s)
    m=re.match(r"^(\d+)",s)
    if m:return m.group(1)
    m=re.search(r"(\d{5,})",s)
    return m.group(1) if m else s

def list_nii(folder):
    files=sorted(list(folder.glob("*.nii"))+list(folder.glob("*.nii.gz")))
    if not files: raise FileNotFoundError(f"No NIfTI in {folder}")
    return files

def load3d(path):
    img=nib.load(str(path))
    d=np.asanyarray(img.dataobj)
    if d.ndim==4 and d.shape[3]==1:d=d[...,0]
    if d.ndim!=3:raise ValueError(f"{path.name}: {d.shape}")
    return img,d.astype(float)

def atlas_on_target(atlas_img,target_img):
    r=resample_from_to(
        atlas_img,(target_img.shape[:3],target_img.affine),order=0
    )
    lab=np.rint(np.asanyarray(r.dataobj)).astype(np.int16)
    present=set(np.unique(lab).tolist())
    missing=[i for i in range(1,NROI+1) if i not in present]
    if missing:
        raise ValueError(
            "Resampled atlas missing labels: "
            + ",".join(map(str,missing[:20]))
            + ("..." if len(missing)>20 else "")
        )
    return lab

def extract_one(data,lab,modality):
    out={}
    for roi in range(1,NROI+1):
        x=data[lab==roi]
        x=x[np.isfinite(x)]
        if len(x)==0:
            vals={}
        elif modality=="FDC":
            vals={
                "signed_mean":float(np.mean(x)),
                "abs_mean":float(np.mean(np.abs(x))),
                "pos_mean":float(np.mean(np.clip(x,0,None))),
                "neg_abs_mean":float(np.mean(np.clip(-x,0,None))),
            }
        else:
            vals={
                "mean":float(np.mean(x)),
                "p95":float(np.percentile(x,95)),
                "max":float(np.max(x)),
                "nonzero_fraction":float(np.mean(x>0)),
            }
        out[roi]=vals
    return out

def process(folder,modality,atlas_img):
    files=list_nii(folder)
    metrics=(["signed_mean","abs_mean","pos_mean","neg_abs_mean"]
             if modality=="FDC"
             else ["mean","p95","max","nonzero_fraction"])
    rows={m:[] for m in metrics}
    qc=[]
    cache={}

    for n,path in enumerate(files,1):
        sid=sid_from_name(path)
        img,data=load3d(path)
        key=(tuple(img.shape[:3]),tuple(np.round(img.affine,5).ravel()))
        if key not in cache:
            cache[key]=atlas_on_target(atlas_img,img)
        lab=cache[key]
        vals=extract_one(data,lab,modality)

        for metric in metrics:
            row={"ID":sid}
            for roi in range(1,NROI+1):
                row[f"ROI_{roi:03d}"]=vals[roi].get(metric,np.nan)
            rows[metric].append(row)

        qc.append({
            "ID":sid,"file":str(path),
            "shape":"x".join(map(str,data.shape)),
            "min":float(np.nanmin(data)),
            "max":float(np.nanmax(data)),
            "n_finite_voxels":int(np.isfinite(data).sum()),
        })
        if n%25==0 or n==len(files):
            log(f"{modality}: {n}/{len(files)}")

    return {m:pd.DataFrame(v) for m,v in rows.items()},pd.DataFrame(qc)

def run(fdc_dir,sdc_dir,atlas,out):
    out.mkdir(parents=True,exist_ok=True)
    if not atlas.exists():
        raise FileNotFoundError(
            f"4S156 atlas not found: {atlas}\n"
            "请用 --atlas 指定真实1mm 4S156 NIfTI路径。"
        )
    atlas_img=nib.load(str(atlas))
    meta={"atlas":str(atlas)}

    if fdc_dir is not None:
        tables,qc=process(fdc_dir,"FDC",atlas_img)
        for m,df in tables.items():
            df.to_csv(out/f"C3_FDC_{m}_4S156.csv",index=False)
        qc.to_csv(out/"C3_FDC_QC.csv",index=False)
        meta.update({"FDC_dir":str(fdc_dir),"FDC_n":len(qc)})

    if sdc_dir is not None:
        tables,qc=process(sdc_dir,"SDC",atlas_img)
        for m,df in tables.items():
            df.to_csv(out/f"C3_SDC_{m}_4S156.csv",index=False)
        qc.to_csv(out/"C3_SDC_QC.csv",index=False)
        meta.update({"SDC_dir":str(sdc_dir),"SDC_n":len(qc)})

    with open(out/"extraction_config.json","w",encoding="utf-8") as f:
        json.dump(meta,f,indent=2,ensure_ascii=False)
    log(f"DONE: {out}")

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--fdc-dir",type=Path,default=FDC_DIR)
    p.add_argument("--sdc-dir",type=Path,default=SDC_DIR)
    p.add_argument("--atlas",type=Path,default=ATLAS)
    p.add_argument("--out-dir",type=Path,default=OUT)
    p.add_argument("--no-fdc",action="store_true")
    p.add_argument("--no-sdc",action="store_true")
    return p.parse_args()

def main():
    a=parse_args()
    run(None if a.no_fdc else a.fdc_dir,
        None if a.no_sdc else a.sdc_dir,
        a.atlas,a.out_dir)

if __name__=="__main__":
    main()
