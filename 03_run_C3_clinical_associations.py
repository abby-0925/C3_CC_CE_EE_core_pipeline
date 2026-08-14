#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
03_run_C3_clinical_associations.py

把患者层面的 CC/CE/EE core-targeting 指标与：
1) NIHSS总分
2) NIHSS条目
3) 3/6/12月mRS
进行关联分析。

统计原则
--------
每次只加入一个影像核心指标，模型始终校正：
  同模态global FDC/SDC burden
  age
  sex
  lesion volume
  lesion side
  CST load
  H_HYPT
  H_DIAB

mRS模型额外校正入院NIHSS。

NIHSS item模型不直接校正总NIHSS，而校正：
  NIHSS_other = NIHSS_total - NIHSS_item
避免part-whole偏倚。

模型
----
总NIHSS:
  log1p(NIHSS) + HC3 robust OLS

NIHSS item:
  ordinal logistic
  sensitivity: item>0 vs 0 logistic

mRS:
  ordinal logistic (主分析)
  mRS>=3 logistic (敏感性)

增量价值
--------
ordinal模型比较：
  base = clinical + global modality burden
  full = base + core metric
报告LR test、AIC变化。

多重比较：
  在 outcome × modality × model_family 内做BH-FDR。
"""

from __future__ import annotations
import argparse, json, re, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.multitest import multipletests

ROOT=Path("/data01/home/tanghui/hansen_receptors")
BASE=ROOT/"results_4S156_Hansen_extended_156"
METRICS=BASE/"C3_core_damage"/"01_C3_patient_core_targeting_metrics.csv"
OUT=BASE/"C3_core_damage"/"clinical_models"

PRIMARY_SUFFIXES=[
    "CC_core_weighted",
    "EE_core_weighted",
    "CE_abs_combined",
    "CE_neg_combined",
    "CC_core_specificity",
    "EE_core_specificity",
    "CC_core_pair_mass",
    "EE_core_pair_mass",
    "CE_abs_core_pair_mass",
    "NTS_CC_positive",
    "NTS_CE_negative_abs",
    "NTS_EE_positive",
]
SECONDARY_SUFFIXES=[
    "CC_target_rho",
    "EE_target_rho",
    "CC_core_hit_fraction",
    "EE_core_hit_fraction",
]
RECURRENCE_FLAGS={
    "m3_mRS":["m3_IS","m3_ICH"],
    "m6_mRS":["m6_IS","m6_ICH"],
    "m12_mRS":["m12_IS","m12_ICH"],
}
NIHSS_ITEMS=[
    "NIHSS_1a","NIHSS_2","NIHSS_5a","NIHSS_5b",
    "NIHSS_6a","NIHSS_6b","NIHSS_8","NIHSS_9",
    "NIHSS_10","NIHSS_11",
]

def log(x):print(x,flush=True)

def norm(s):return re.sub(r"[^a-z0-9]","",str(s).lower())

def find_col(df,aliases):
    if isinstance(aliases,str):aliases=[aliases]
    for a in aliases:
        if a in df.columns:return a
    m={norm(c):c for c in df.columns}
    for a in aliases:
        if norm(a) in m:return m[norm(a)]
    return None

def detect_id(df):
    c=find_col(df,["ID","id","subject_id","SubjectID","subject","patient_id"])
    if c:return c
    c=df.columns[0]
    if df[c].nunique(dropna=True)==len(df):return c
    raise ValueError("Cannot detect ID")

def covariates(df):
    cont=[
        find_col(df,["age","AGE"]),
        find_col(df,["lesion_volume_ml","lesion_volume","lesion_volume_mm3"]),
        find_col(df,["CST_load%","CST_load","cst_load"]),
    ]
    cat=[
        find_col(df,["sex","GENDER","gender"]),
        find_col(df,["lesion_side","side"]),
        find_col(df,["H_HYPT","hypertension"]),
        find_col(df,["H_DIAB","diabetes"]),
    ]
    return [x for x in cont if x],[x for x in cat if x]

def z(s):
    x=pd.to_numeric(s,errors="coerce")
    sd=x.std(ddof=0)
    if not np.isfinite(sd) or sd==0:return x*0
    return (x-x.mean())/sd

def design(df,cont,cat):
    parts=[]
    for c in cont:
        zz=z(df[c]);zz.name=c;parts.append(zz.to_frame())
    if cat:
        parts.append(pd.get_dummies(
            df[cat].astype("category"),
            prefix=cat,drop_first=True,dtype=float))
    X=pd.concat(parts,axis=1) if parts else pd.DataFrame(index=df.index)
    keep=[]
    for c in X.columns:
        v=pd.to_numeric(X[c],errors="coerce")
        if v.notna().sum()>0 and v.std(ddof=0)>0:keep.append(c)
    return X[keep].astype(float)

def modality_global(metric):
    if metric.startswith("FDCabs_"):return "FDCabs_global_mean"
    if metric.startswith("FDCsigned_"):return "FDCsigned_global_abs_mean"
    if metric.startswith("SDCmean_"):return "SDCmean_global_mean"
    if metric.startswith("SDCfrac_"):return "SDCfrac_global_mean"
    return None

def modality(metric):return metric.split("_",1)[0]

def fit_total(data,outcome,metric,global_metric,cont,cat,baseline=None):
    req=[outcome,metric,global_metric]+cont+cat+([baseline] if baseline else [])
    d=data[req].copy()
    for c in [outcome,metric,global_metric]+cont+([baseline] if baseline else []):
        d[c]=pd.to_numeric(d[c],errors="coerce")
    d=d.dropna()
    if len(d)<30:return None

    base_cont=cont+[global_metric]
    if baseline:
        d=d.copy()
        d["_baseline_log"]=np.log1p(d[baseline])
        base_cont+=["_baseline_log"]

    y=np.log1p(d[outcome].to_numpy(float))
    X0=sm.add_constant(design(d,base_cont,cat),has_constant="add")
    X1=sm.add_constant(design(d,base_cont+[metric],cat),has_constant="add")
    r0=sm.OLS(y,X0).fit(cov_type="HC3")
    r1=sm.OLS(y,X1).fit(cov_type="HC3")
    if metric not in r1.params:return None
    b=float(r1.params[metric]);se=float(r1.bse[metric])

    return {
        "outcome":outcome,"metric":metric,"modality":modality(metric),
        "model_family":"NIHSS_total_HC3_OLS_log1p","n":len(d),
        "beta_per_1SD":b,"SE":se,
        "CI_low":b-1.96*se,"CI_high":b+1.96*se,
        "p":float(r1.pvalues[metric]),
        "adjR2_base":float(r0.rsquared_adj),
        "adjR2_full":float(r1.rsquared_adj),
        "delta_adjR2":float(r1.rsquared_adj-r0.rsquared_adj),
        "AIC_base":float(r0.aic),"AIC_full":float(r1.aic),
    }

def fit_ordered(data,outcome,metric,global_metric,cont,cat,extra=None):
    extra=extra or []
    req=[outcome,metric,global_metric]+cont+cat+extra
    d=data[req].copy()
    for c in [outcome,metric,global_metric]+cont+extra:
        d[c]=pd.to_numeric(d[c],errors="coerce")
    d=d.dropna()
    if len(d)<50 or d[outcome].nunique()<2:return None
    y=d[outcome].astype(int)
    base_cont=cont+extra+[global_metric]
    X0=design(d,base_cont,cat)
    X1=design(d,base_cont+[metric],cat)
    try:
        r0=OrderedModel(y,X0,distr="logit").fit(method="bfgs",disp=False,maxiter=1000)
        r1=OrderedModel(y,X1,distr="logit").fit(method="bfgs",disp=False,maxiter=1000)
    except Exception as e:
        warnings.warn(f"Ordered failed {outcome} ~ {metric}: {e!r}")
        return None
    if metric not in r1.params:return None
    b=float(r1.params[metric]);se=float(r1.bse[metric])
    LR=max(0.0,2*(r1.llf-r0.llf))
    return {
        "outcome":outcome,"metric":metric,"modality":modality(metric),
        "model_family":"ordinal_logit","n":len(d),
        "beta_per_1SD":b,
        "OR_per_1SD":float(np.exp(b)),
        "CI_low_OR":float(np.exp(b-1.96*se)),
        "CI_high_OR":float(np.exp(b+1.96*se)),
        "p":float(r1.pvalues[metric]),
        "LR_increment":LR,"LR_p":float(chi2.sf(LR,1)),
        "AIC_base":float(r0.aic),"AIC_full":float(r1.aic),
        "delta_AIC":float(r1.aic-r0.aic),
    }

def fit_binary(data,outcome,metric,global_metric,cont,cat,extra=None):
    extra=extra or []
    req=[outcome,metric,global_metric]+cont+cat+extra
    d=data[req].copy()
    for c in [outcome,metric,global_metric]+cont+extra:
        d[c]=pd.to_numeric(d[c],errors="coerce")
    d=d.dropna()
    if len(d)<50 or d[outcome].nunique()<2:return None
    y=d[outcome].astype(int)
    X=sm.add_constant(
        design(d,cont+extra+[global_metric,metric],cat),
        has_constant="add")
    try:r=sm.GLM(y,X,family=sm.families.Binomial()).fit()
    except Exception as e:
        warnings.warn(f"Binary failed: {e!r}");return None
    if metric not in r.params:return None
    b=float(r.params[metric]);se=float(r.bse[metric])
    return {
        "outcome":outcome,"metric":metric,"modality":modality(metric),
        "model_family":"binary_logit","n":len(d),
        "OR_per_1SD":float(np.exp(b)),
        "CI_low_OR":float(np.exp(b-1.96*se)),
        "CI_high_OR":float(np.exp(b+1.96*se)),
        "p":float(r.pvalues[metric]),
    }

def add_fdr(df):
    if len(df)==0:return df
    df=df.copy();df["q_FDR"]=np.nan
    for _,idx in df.groupby(["outcome","modality","model_family"]).groups.items():
        idx=list(idx)
        p=pd.to_numeric(df.loc[idx,"p"],errors="coerce")
        g=p.notna()
        if g.sum():
            q=multipletests(p[g].to_numpy(),method="fdr_bh")[1]
            df.loc[p[g].index,"q_FDR"]=q
    return df

def metric_list(data):
    out=[]
    for mod in ["FDCabs","FDCsigned","SDCmean","SDCfrac"]:
        for suf in PRIMARY_SUFFIXES+SECONDARY_SUFFIXES:
            c=f"{mod}_{suf}"
            if c in data.columns and modality_global(c) in data.columns:out.append(c)
    return out

def run(clinical_csv):
    OUT.mkdir(parents=True,exist_ok=True)
    m=pd.read_csv(METRICS);c=pd.read_csv(clinical_csv)
    mid,cid=detect_id(m),detect_id(c)
    m=m.rename(columns={mid:"ID"});c=c.rename(columns={cid:"ID"})
    data=c.merge(m,on="ID",how="inner",validate="one_to_one")
    data.to_csv(OUT/"00_merged_analysis_dataset.csv",index=False)

    cont,cat=covariates(data)
    A=find_col(data,["A_NIHSS","NIHSS_total","NIHSS"])
    D=find_col(data,["D_NIHSS","discharge_NIHSS"])
    mrs=[find_col(data,["m3_mRS"]),find_col(data,["m6_mRS"]),find_col(data,["m12_mRS"])]
    mrs=[x for x in mrs if x]
    metrics=metric_list(data)

    rows=[]
    if A:
        for metric in metrics:
            r=fit_total(data,A,metric,modality_global(metric),cont,cat)
            if r:rows.append(r)
    if D:
        for metric in metrics:
            r=fit_total(data,D,metric,modality_global(metric),cont,cat,baseline=A)
            if r:rows.append(r)

    for outcome in mrs:
        d=data.copy()
        key=next((k for k in RECURRENCE_FLAGS if norm(k)==norm(outcome)),None)
        if key:
            for falias in RECURRENCE_FLAGS[key]:
                fc=find_col(d,falias)
                if fc:
                    fv=pd.to_numeric(d[fc],errors="coerce")
                    d=d[(fv!=1)|fv.isna()]
        for metric in metrics:
            g=modality_global(metric);extra=[A] if A else []
            r=fit_ordered(d,outcome,metric,g,cont,cat,extra)
            if r:rows.append(r)

            dd=d.copy()
            dd[f"{outcome}_poor_ge3"]=(pd.to_numeric(dd[outcome],errors="coerce")>=3).astype(float)
            rb=fit_binary(dd,f"{outcome}_poor_ge3",metric,g,cont,cat,extra)
            if rb:rows.append(rb)

    primary=add_fdr(pd.DataFrame(rows))
    primary.to_csv(OUT/"01_primary_total_NIHSS_and_mRS_models.csv",index=False)

    # NIHSS item-level
    itemrows=[]
    if A:
        for alias in NIHSS_ITEMS:
            item=find_col(data,alias)
            if not item:continue
            dd=data.copy()
            dd[item]=pd.to_numeric(dd[item],errors="coerce")
            dd[A]=pd.to_numeric(dd[A],errors="coerce")
            dd["_NIHSS_other"]=dd[A]-dd[item]
            for metric in metrics:
                g=modality_global(metric)
                r=fit_ordered(dd,item,metric,g,cont,cat,["_NIHSS_other"])
                if r:
                    r["NIHSS_item"]=item;itemrows.append(r)

                dd2=dd.copy()
                dd2[f"{item}_positive"]=(pd.to_numeric(dd2[item],errors="coerce")>0).astype(float)
                rb=fit_binary(dd2,f"{item}_positive",metric,g,cont,cat,["_NIHSS_other"])
                if rb:
                    rb["NIHSS_item"]=item;itemrows.append(rb)

    items=add_fdr(pd.DataFrame(itemrows))
    items.to_csv(OUT/"02_NIHSS_item_level_models.csv",index=False)

    if len(primary):
        primary[primary["q_FDR"]<0.05].to_csv(
            OUT/"03_FDR_significant_primary.csv",index=False)
    if len(items):
        items[items["q_FDR"]<0.05].to_csv(
            OUT/"04_FDR_significant_NIHSS_items.csv",index=False)

    with open(OUT/"analysis_summary.json","w",encoding="utf-8") as f:
        json.dump({"N_merged":len(data),"continuous_covariates":cont,
                   "categorical_covariates":cat,"A_NIHSS":A,
                   "D_NIHSS":D,"mRS":mrs,"n_metrics":len(metrics)},
                  f,indent=2,ensure_ascii=False)
    log(f"DONE: N={len(data)}")

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--clinical",type=Path,required=True)
    p.add_argument("--metrics",type=Path,default=METRICS)
    p.add_argument("--out-dir",type=Path,default=OUT)
    return p.parse_args()

def main():
    global METRICS,OUT
    a=parse_args();METRICS=a.metrics;OUT=a.out_dir
    run(a.clinical)

if __name__=="__main__":
    main()
