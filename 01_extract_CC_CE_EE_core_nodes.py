#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
01_extract_CC_CE_EE_core_nodes.py

从156×156受体相似性矩阵中，分别提取 CC、CE、EE 的稳健核心节点。

C = ROI 1..100
E = ROI 101..156

CC/EE:
  正相似网络；在10/15/20/25/30%多个密度下计算
  weighted strength、eigenvector centrality、nodal efficiency，
  取三者百分位秩均值作为 importance_score。

CE:
  CE是100×56双部网络，不能直接套普通方阵hub。
  分三类：
    CE_abs = 强跨区块关系，不分正负
    CE_neg = 负相似/分离界面
    CE_pos = 正相似/耦合界面
  在多个密度下，用 bipartite strength + SVD/HITS-like centrality
  分别给 cortex 侧与 extra 侧打分。

核心定义：
  primary_core = PRIMARY矩阵 top20%
  robust_core  = PRIMARY 与 SENSITIVITY 都 top20%
  strict_core  = robust_core 且 leave-one-receptor-out核心频率 >=70%
                 若没有156×19矩阵，则 strict_core=robust_core
"""

from __future__ import annotations
import argparse, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import shortest_path
from scipy.stats import spearmanr

ROOT = Path("/data01/home/tanghui/hansen_receptors")
BASE = ROOT / "results_4S156_Hansen_extended_156"
PRIMARY = BASE / "03_PRIMARY_receptor_similarity_156x156_cortical_reference.csv"
SENSITIVITY = BASE / "04_SENSITIVITY_receptor_similarity_156x156_whole156_zscore.csv"
RECEPTOR_MATRIX = ROOT / "results_4S156_receptor_similarity" / "01_receptor_data_4S156_156x19.csv"
OUT = BASE / "core_node_analysis"

N, NC = 156, 100
DENSITIES = np.array([0.10,0.15,0.20,0.25,0.30])
CORE_PERCENTILE = 80.0
LOO_STABLE_FREQ = 0.70
RECEPTORS = ["5HT1a","5HT1b","5HT2a","5HT4","5HT6","5HTT","A4B2",
             "CB1","D1","D2","DAT","GABAa","H3","M1","mGluR5",
             "MOR","NET","NMDA","VAChT"]

def log(x): print(x, flush=True)

def read_similarity(path):
    df = pd.read_csv(path, index_col=0)
    if df.shape != (N,N):
        raise ValueError(f"{path}: {df.shape} != {(N,N)}")
    R = df.apply(pd.to_numeric, errors="coerce").to_numpy(float)
    labels = df.index.astype(str).to_numpy()
    if np.nanmax(np.abs(R-R.T)) > 1e-6:
        warnings.warn(f"{path.name}: symmetrizing.")
        R = np.nanmean(np.stack([R,R.T]), axis=0)
    np.fill_diagonal(R,1.0)
    return R, labels

def pr(x):
    return pd.Series(np.asarray(x,float)).rank(method="average",pct=True).to_numpy(float)

def threshold_square(W,density):
    A=np.asarray(W,float).copy()
    A[~np.isfinite(A)]=0
    np.fill_diagonal(A,0)
    A[A<0]=0
    iu=np.triu_indices(A.shape[0],1)
    vals=A[iu]
    pos=np.where(vals>0)[0]
    out=np.zeros_like(A)
    if len(pos)==0: return out
    k=min(len(pos), max(1,int(np.ceil(density*len(vals)))))
    pv=vals[pos]
    keep=pos[np.argpartition(pv,-k)[-k:]]
    ii,jj=iu[0][keep],iu[1][keep]
    out[ii,jj]=vals[keep]; out[jj,ii]=vals[keep]
    return out

def eigencentrality(A):
    if np.allclose(A,0): return np.zeros(A.shape[0])
    vals,vecs=np.linalg.eigh(A)
    v=np.abs(vecs[:,np.argmax(vals)])
    return v/v.max() if v.max()>0 else v

def efficiency(A):
    n=A.shape[0]
    if np.allclose(A,0): return np.zeros(n)
    D=np.full_like(A,np.inf,dtype=float)
    m=A>0
    D[m]=1/A[m]
    np.fill_diagonal(D,0)
    SP=shortest_path(D,directed=False,unweighted=False)
    with np.errstate(divide="ignore",invalid="ignore"):
        E=1/SP
    E[~np.isfinite(E)]=0
    np.fill_diagonal(E,0)
    return E.sum(axis=1)/max(n-1,1)

def within_importance(Rsub,global_idx,labels,role):
    sts,evs,efs=[],[],[]
    signed=Rsub.copy(); np.fill_diagonal(signed,np.nan)
    for d in DENSITIES:
        A=threshold_square(Rsub,d)
        sts.append(A.sum(axis=1))
        evs.append(eigencentrality(A))
        efs.append(efficiency(A))
    st=np.mean(np.column_stack(sts),axis=1)
    ev=np.mean(np.column_stack(evs),axis=1)
    ef=np.mean(np.column_stack(efs),axis=1)
    hub=(pr(st)+pr(ev)+pr(ef))/3
    thr=np.percentile(hub,CORE_PERCENTILE)
    return pd.DataFrame({
        "ROI_index":global_idx+1,
        "ROI_label":labels[global_idx],
        "core_role":role,
        "signed_mean_similarity":np.nanmean(signed,axis=1),
        "positive_strength_full":np.nansum(np.clip(signed,0,None),axis=1),
        "negative_strength_abs_full":np.nansum(np.clip(-signed,0,None),axis=1),
        "strength_multidensity":st,
        "eigenvector_multidensity":ev,
        "efficiency_multidensity":ef,
        "importance_score":hub,
        "primary_core":(hub>=thr).astype(int),
    })

def threshold_bipartite(B,density):
    W=np.asarray(B,float).copy()
    W[~np.isfinite(W)]=0; W[W<0]=0
    flat=W.ravel(); pos=np.where(flat>0)[0]
    out=np.zeros_like(W)
    if len(pos)==0:return out
    k=min(len(pos),max(1,int(np.ceil(density*len(flat)))))
    keep=pos[np.argpartition(flat[pos],-k)[-k:]]
    out.ravel()[keep]=flat[keep]
    return out

def svd_centrality(W):
    if np.allclose(W,0):
        return np.zeros(W.shape[0]),np.zeros(W.shape[1])
    u,s,vt=np.linalg.svd(W,full_matrices=False)
    l=np.abs(u[:,0]); r=np.abs(vt[0,:])
    if l.max()>0:l/=l.max()
    if r.max()>0:r/=r.max()
    return l,r

def one_ce_mode(B,mode,labels):
    if mode=="abs": M=np.abs(B)
    elif mode=="neg": M=np.clip(-B,0,None)
    elif mode=="pos": M=np.clip(B,0,None)
    else: raise ValueError(mode)
    cst,est,csv,esv=[],[],[],[]
    for d in DENSITIES:
        W=threshold_bipartite(M,d)
        cst.append(W.sum(axis=1)); est.append(W.sum(axis=0))
        l,r=svd_centrality(W); csv.append(l); esv.append(r)
    cst=np.mean(np.column_stack(cst),axis=1)
    est=np.mean(np.column_stack(est),axis=1)
    csv=np.mean(np.column_stack(csv),axis=1)
    esv=np.mean(np.column_stack(esv),axis=1)
    ci=(pr(cst)+pr(csv))/2; ei=(pr(est)+pr(esv))/2
    ct=np.percentile(ci,CORE_PERCENTILE); et=np.percentile(ei,CORE_PERCENTILE)
    c=pd.DataFrame({"ROI_index":np.arange(1,NC+1),"ROI_label":labels[:NC],
        "core_role":f"CE_{mode}_cortex","bridge_strength_multidensity":cst,
        "bridge_svd_multidensity":csv,"importance_score":ci,
        "primary_core":(ci>=ct).astype(int)})
    e=pd.DataFrame({"ROI_index":np.arange(NC+1,N+1),"ROI_label":labels[NC:],
        "core_role":f"CE_{mode}_extra","bridge_strength_multidensity":est,
        "bridge_svd_multidensity":esv,"importance_score":ei,
        "primary_core":(ei>=et).astype(int)})
    return c,e

def calculate_roles(R,labels):
    roles={}
    roles["CC"]=within_importance(R[:NC,:NC],np.arange(NC),labels,"CC")
    roles["EE"]=within_importance(R[NC:,NC:],np.arange(NC,N),labels,"EE")
    B=R[:NC,NC:]
    for mode in ["abs","neg","pos"]:
        c,e=one_ce_mode(B,mode,labels)
        roles[f"CE_{mode}_cortex"]=c
        roles[f"CE_{mode}_extra"]=e
    return roles

def merge_sensitivity(p,s):
    out=p.merge(
        s[["ROI_index","importance_score"]].rename(
            columns={"importance_score":"importance_score_sensitivity"}),
        on="ROI_index",how="left",validate="one_to_one")
    st=np.percentile(out["importance_score_sensitivity"],CORE_PERCENTILE)
    out["sensitivity_core"]=(out["importance_score_sensitivity"]>=st).astype(int)
    out["robust_core"]=((out["primary_core"]==1)&(out["sensitivity_core"]==1)).astype(int)
    out["primary_sensitivity_rank_rho"]=float(
        spearmanr(out["importance_score"],out["importance_score_sensitivity"],
                  nan_policy="omit").statistic)
    return out

def anchor_zscore(X):
    Z=np.full_like(X,np.nan,float)
    for j in range(X.shape[1]):
        ref=X[:NC,j]; good=np.isfinite(ref)
        if good.sum()<2:continue
        mu=np.mean(ref[good]); sd=np.std(ref[good],ddof=0)
        if not np.isfinite(sd) or sd<=0:continue
        g=np.isfinite(X[:,j]); Z[g,j]=(X[g,j]-mu)/sd
    return Z

def rowcorr(Z):
    if np.isfinite(Z).all(): return np.corrcoef(Z)
    R=np.full((N,N),np.nan)
    for i in range(N):
        R[i,i]=1
        for j in range(i+1,N):
            g=np.isfinite(Z[i])&np.isfinite(Z[j])
            if g.sum()<min(15,Z.shape[1]):continue
            a,b=Z[i,g],Z[j,g]
            if np.std(a)<=0 or np.std(b)<=0:continue
            r=np.corrcoef(a,b)[0,1]; R[i,j]=R[j,i]=r
    return R

def add_loo(roles,labels):
    for k,t in roles.items():
        t["loo_core_frequency"]=np.nan
        t["loo_stable_core"]=0
        t["strict_core"]=t["robust_core"].astype(int)
        roles[k]=t

    if not RECEPTOR_MATRIX.exists():
        warnings.warn("No 156x19 receptor matrix; LOO skipped.")
        return roles,None

    df=pd.read_csv(RECEPTOR_MATRIX)
    if not all(c in df.columns for c in RECEPTORS):
        warnings.warn("LOO skipped: receptor columns incomplete.")
        return roles,None

    X=df[RECEPTORS].apply(pd.to_numeric,errors="coerce").to_numpy(float)
    rec=[]
    for oi,name in enumerate(RECEPTORS):
        keep=[j for j in range(19) if j!=oi]
        R=rowcorr(anchor_zscore(X[:,keep]))
        rr=calculate_roles(R,labels)
        for role,t in rr.items():
            for _,r in t.iterrows():
                rec.append({"omitted_receptor":name,"core_role":role,
                            "ROI_index":int(r["ROI_index"]),
                            "is_core":int(r["primary_core"])})
        log(f"LOO {oi+1}/19: {name}")

    loo=pd.DataFrame(rec)
    freq=(loo.groupby(["core_role","ROI_index"],as_index=False)["is_core"]
          .mean().rename(columns={"is_core":"loo_core_frequency"}))

    for role,t in roles.items():
        f=freq[freq["core_role"]==role][["ROI_index","loo_core_frequency"]]
        t=t.drop(columns=["loo_core_frequency"],errors="ignore").merge(
            f,on="ROI_index",how="left",validate="one_to_one")
        t["loo_stable_core"]=(t["loo_core_frequency"].fillna(0)>=LOO_STABLE_FREQ).astype(int)
        t["strict_core"]=((t["robust_core"]==1)&(t["loo_stable_core"]==1)).astype(int)
        roles[role]=t
    return roles,loo

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    Rp,labels=read_similarity(PRIMARY)
    Rs,labels2=read_similarity(SENSITIVITY)
    pr_roles=calculate_roles(Rp,labels)
    se_roles=calculate_roles(Rs,labels)
    roles={k:merge_sensitivity(pr_roles[k],se_roles[k]) for k in pr_roles}
    roles,loo=add_loo(roles,labels)

    order=["CC","EE","CE_abs_cortex","CE_abs_extra",
           "CE_neg_cortex","CE_neg_extra","CE_pos_cortex","CE_pos_extra"]
    for i,role in enumerate(order,1):
        roles[role].to_csv(OUT/f"{i:02d}_{role}_node_importance.csv",index=False)

    if loo is not None:
        loo.to_csv(OUT/"09_leave_one_receptor_out_core_membership.csv",index=False)

    unified=pd.concat([roles[k] for k in order],ignore_index=True,sort=False)
    unified.to_csv(OUT/"10_core_node_sets_for_C3.csv",index=False)

    cores=unified[(unified["primary_core"]==1)|(unified["robust_core"]==1)|
                  (unified["strict_core"]==1)]
    cores.to_csv(OUT/"11_core_nodes_only.csv",index=False)

    summary=[]
    for role in order:
        t=roles[role]
        summary.append({"core_role":role,"n_nodes":len(t),
            "n_primary_core":int(t["primary_core"].sum()),
            "n_robust_core":int(t["robust_core"].sum()),
            "n_strict_core":int(t["strict_core"].sum()),
            "primary_sensitivity_rank_rho":float(t["primary_sensitivity_rank_rho"].iloc[0])})
    pd.DataFrame(summary).to_csv(OUT/"12_core_summary.csv",index=False)
    log(f"DONE: {OUT/'10_core_node_sets_for_C3.csv'}")

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--primary",type=Path,default=PRIMARY)
    p.add_argument("--sensitivity",type=Path,default=SENSITIVITY)
    p.add_argument("--receptor-matrix",type=Path,default=RECEPTOR_MATRIX)
    p.add_argument("--out-dir",type=Path,default=OUT)
    return p.parse_args()

def main():
    global PRIMARY,SENSITIVITY,RECEPTOR_MATRIX,OUT
    a=parse_args()
    PRIMARY=a.primary; SENSITIVITY=a.sensitivity
    RECEPTOR_MATRIX=a.receptor_matrix; OUT=a.out_dir
    run()

if __name__=="__main__":
    main()
