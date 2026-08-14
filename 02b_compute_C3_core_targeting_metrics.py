#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
02b_compute_C3_core_targeting_metrics.py

把每位C3患者的4S156 FDC/SDC区域值投射到CC/CE/EE核心节点。

推荐主输入：
  FDCabs  = C3_FDC_abs_mean_4S156.csv
  SDCmean = C3_SDC_mean_4S156.csv

患者层面输出的关键指标
----------------------
CC / EE:
  core_mean
  core_weighted
  core_specificity = core_mean - 同block非核心mean
  target_rho       = ROI损伤与节点importance的Spearman相关
  top20_precision  = 患者top20%损伤ROI中有多少属于核心
  core_hit_fraction= 核心节点中有多少进入患者top20%损伤ROI
  core_pair_mass   = 核心节点是否被成对/同时高负担击中

CE:
  CE_abs / CE_neg / CE_pos分别计算cortex侧、extra侧与combined burden
  CE_*_core_pair_mass衡量双侧核心是否同时被高负担击中

NTS:
  在CC/CE/EE每个block内，使用患者损伤rank乘积作为edge权重，
  计算共损伤ROI对的受体相似性：
    NTS_*_signed
    NTS_*_positive
    NTS_*_negative_abs
    NTS_*_absolute
"""

from __future__ import annotations
import argparse, json, re, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT=Path("/data01/home/tanghui/hansen_receptors")
BASE=ROOT/"results_4S156_Hansen_extended_156"
CORE=BASE/"core_node_analysis"/"10_core_node_sets_for_C3.csv"
SIM=BASE/"03_PRIMARY_receptor_similarity_156x156_cortical_reference.csv"
ROIDIR=BASE/"C3_roi_metrics"
OUT=BASE/"C3_core_damage"
N,NC=156,100
TOP_FRAC=0.20
DEFAULT_FLAG="strict_core"

def log(x): print(x,flush=True)

def parse_roi(c):
    s=str(c)
    m=re.search(r"(?i)ROI[_\-\s]*0*([1-9]\d{0,2})$",s)
    if m:return int(m.group(1))
    m=re.search(r"([1-9]\d{0,2})$",s)
    if m:
        v=int(m.group(1))
        if 1<=v<=156:return v
    return None

def detect_id(df):
    for c in ["ID","id","subject_id","SubjectID","subject","patient_id"]:
        if c in df.columns:return c
    c=df.columns[0]
    if df[c].nunique(dropna=True)==len(df):return c
    raise ValueError("Cannot detect ID")

def align_cols(df,labels):
    if all(x in df.columns for x in labels):
        return list(labels)
    m={}
    for c in df.columns:
        n=parse_roi(c)
        if n is not None and n not in m:m[n]=c
    if all(i in m for i in range(1,N+1)):
        return [m[i] for i in range(1,N+1)]
    raise ValueError("Cannot align 156 ROI columns")

def read_sim():
    df=pd.read_csv(SIM,index_col=0)
    return df.apply(pd.to_numeric,errors="coerce").to_numpy(float),df.index.astype(str).to_numpy()

def role_info(core,role,flag):
    t=core[core["core_role"]==role].copy()
    used=flag
    if used not in t.columns or pd.to_numeric(t[used],errors="coerce").fillna(0).sum()==0:
        for f in ["robust_core","primary_core"]:
            if f in t.columns and pd.to_numeric(t[f],errors="coerce").fillna(0).sum()>0:
                warnings.warn(f"{role}: fallback {used} -> {f}")
                used=f; break
    idx=pd.to_numeric(t["ROI_index"],errors="raise").astype(int).to_numpy()-1
    imp=pd.to_numeric(t["importance_score"],errors="coerce").fillna(0).to_numpy(float)
    iscore=pd.to_numeric(t[used],errors="coerce").fillna(0).astype(int).to_numpy()==1
    mask=np.zeros(N,bool); score=np.zeros(N,float)
    mask[idx]=iscore; score[idx]=imp
    return mask,score,used

def wmean(x,w,mask):
    g=np.isfinite(x)&np.isfinite(w)&mask
    if g.sum()==0:return np.nan
    ww=np.clip(w[g],0,None)
    if ww.sum()==0:return np.nan
    return float(np.sum(x[g]*ww)/np.sum(ww))

def rho(a,b):
    g=np.isfinite(a)&np.isfinite(b)
    if g.sum()<4 or np.std(a[g])==0 or np.std(b[g])==0:return np.nan
    return float(spearmanr(a[g],b[g]).statistic)

def rank01(x):
    q=np.full(len(x),np.nan)
    g=np.isfinite(x)
    if g.sum():q[g]=rankdata(x[g],method="average")/g.sum()
    return q

def get_top(x):
    g=np.where(np.isfinite(x))[0]
    k=max(1,int(np.ceil(TOP_FRAC*len(g))))
    order=g[np.argsort(x[g])[::-1]]
    m=np.zeros(N,bool);m[order[:k]]=True
    return m

def hit(top,core):
    nt, nc=int(top.sum()),int(core.sum())
    inter=int(np.sum(top&core))
    return (inter/nt if nt else np.nan,
            inter/nc if nc else np.nan,
            inter)

def pair_mass(q,a,b=None):
    if b is None:
        if len(a)<2:return np.nan
        M=q[a,None]*q[a][None,:]
        return float(np.nanmean(M[np.triu_indices(len(a),1)]))
    if len(a)==0 or len(b)==0:return np.nan
    return float(np.nanmean(q[a,None]*q[b][None,:]))

def nts(R,q,block):
    if block=="CC":
        a=np.arange(NC);M=R[np.ix_(a,a)];W=q[a,None]*q[a][None,:]
        iu=np.triu_indices(len(a),1);s=M[iu];w=W[iu]
    elif block=="EE":
        a=np.arange(NC,N);M=R[np.ix_(a,a)];W=q[a,None]*q[a][None,:]
        iu=np.triu_indices(len(a),1);s=M[iu];w=W[iu]
    else:
        c=np.arange(NC);e=np.arange(NC,N)
        s=R[np.ix_(c,e)].ravel();w=(q[c,None]*q[e][None,:]).ravel()
    g=np.isfinite(s)&np.isfinite(w)
    if g.sum()==0 or w[g].sum()<=0:return [np.nan]*4
    den=w[g].sum();ss=s[g];ww=w[g]
    return [
        float(np.sum(ww*ss)/den),
        float(np.sum(ww*np.clip(ss,0,None))/den),
        float(np.sum(ww*np.clip(-ss,0,None))/den),
        float(np.sum(ww*np.abs(ss))/den),
    ]

def compute(df,modality,R,labels,core,flag):
    idc=detect_id(df);cols=align_cols(df,labels)
    roles=["CC","EE","CE_abs_cortex","CE_abs_extra",
           "CE_neg_cortex","CE_neg_extra","CE_pos_cortex","CE_pos_extra"]
    info={r:role_info(core,r,flag) for r in roles}
    rows=[]

    for _,rr in df.iterrows():
        x=pd.to_numeric(rr[cols],errors="coerce").to_numpy(float)
        loc=np.abs(x) if "signed" in modality.lower() else x.copy()
        q=rank01(loc);top=get_top(loc)
        o={"ID":rr[idc],
           f"{modality}_global_mean":float(np.nanmean(x)),
           f"{modality}_global_abs_mean":float(np.nanmean(np.abs(x))),
           f"{modality}_C_mean":float(np.nanmean(x[:NC])),
           f"{modality}_E_mean":float(np.nanmean(x[NC:]))}

        for block,domain in [("CC",np.arange(NC)),("EE",np.arange(NC,N))]:
            mask,score,used=info[block]
            idx=np.where(mask)[0];non=domain[~mask[domain]]
            cm=float(np.nanmean(x[idx])) if len(idx) else np.nan
            nm=float(np.nanmean(x[non])) if len(non) else np.nan
            o[f"{modality}_{block}_core_mean"]=cm
            o[f"{modality}_{block}_core_weighted"]=wmean(x,score,mask)
            o[f"{modality}_{block}_noncore_mean"]=nm
            o[f"{modality}_{block}_core_specificity"]=cm-nm if np.isfinite(cm) and np.isfinite(nm) else np.nan
            o[f"{modality}_{block}_target_rho"]=rho(loc[domain],score[domain])
            p,r,n=hit(top,mask)
            o[f"{modality}_{block}_top20_precision"]=p
            o[f"{modality}_{block}_core_hit_fraction"]=r
            o[f"{modality}_{block}_n_core_hit"]=n
            o[f"{modality}_{block}_core_pair_mass"]=pair_mass(q,idx)

        for typ in ["abs","neg","pos"]:
            vals=[];ids={}
            for side,domain in [("cortex",np.arange(NC)),("extra",np.arange(NC,N))]:
                role=f"CE_{typ}_{side}"
                mask,score,used=info[role];idx=np.where(mask)[0];ids[side]=idx
                val=wmean(x,score,mask);vals.append(val)
                o[f"{modality}_CE_{typ}_{side}_weighted"]=val
                o[f"{modality}_CE_{typ}_{side}_target_rho"]=rho(loc[domain],score[domain])
                p,r,n=hit(top,mask)
                o[f"{modality}_CE_{typ}_{side}_top20_precision"]=p
                o[f"{modality}_CE_{typ}_{side}_core_hit_fraction"]=r
            o[f"{modality}_CE_{typ}_combined"]=float(np.nanmean(vals))
            o[f"{modality}_CE_{typ}_core_pair_mass"]=pair_mass(q,ids["cortex"],ids["extra"])

        for block in ["CC","CE","EE"]:
            sg,po,ne,ab=nts(R,q,block)
            o[f"{modality}_NTS_{block}_signed"]=sg
            o[f"{modality}_NTS_{block}_positive"]=po
            o[f"{modality}_NTS_{block}_negative_abs"]=ne
            o[f"{modality}_NTS_{block}_absolute"]=ab

        rows.append(o)
    return pd.DataFrame(rows)

def run(inputs,flag,out):
    out.mkdir(parents=True,exist_ok=True)
    R,labels=read_sim();core=pd.read_csv(CORE)
    tabs=[]
    for modality,path in inputs.items():
        if path is None:continue
        if not path.exists():
            warnings.warn(f"Skip missing {path}")
            continue
        tabs.append(compute(pd.read_csv(path),modality,R,labels,core,flag))
    if not tabs:raise ValueError("No input modality files")
    m=tabs[0]
    for t in tabs[1:]:
        m=m.merge(t,on="ID",how="outer",validate="one_to_one")
    m.to_csv(out/"01_C3_patient_core_targeting_metrics.csv",index=False)
    with open(out/"analysis_config.json","w",encoding="utf-8") as f:
        json.dump({"core_flag":flag,"top_fraction":TOP_FRAC,
                   "inputs":{k:str(v) if v else None for k,v in inputs.items()}},
                  f,indent=2,ensure_ascii=False)
    log(f"DONE: {out/'01_C3_patient_core_targeting_metrics.csv'}")

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--fdc-abs",type=Path,default=ROIDIR/"C3_FDC_abs_mean_4S156.csv")
    p.add_argument("--fdc-signed",type=Path,default=ROIDIR/"C3_FDC_signed_mean_4S156.csv")
    p.add_argument("--sdc-mean",type=Path,default=ROIDIR/"C3_SDC_mean_4S156.csv")
    p.add_argument("--sdc-frac",type=Path,default=None)
    p.add_argument("--core-flag",choices=["primary_core","robust_core","strict_core"],default=DEFAULT_FLAG)
    p.add_argument("--out-dir",type=Path,default=OUT)
    p.add_argument("--skip-fdc-signed",action="store_true")
    return p.parse_args()

def main():
    a=parse_args()
    run({"FDCabs":a.fdc_abs,
         "FDCsigned":None if a.skip_fdc_signed else a.fdc_signed,
         "SDCmean":a.sdc_mean,
         "SDCfrac":a.sdc_frac},a.core_flag,a.out_dir)

if __name__=="__main__":
    main()
