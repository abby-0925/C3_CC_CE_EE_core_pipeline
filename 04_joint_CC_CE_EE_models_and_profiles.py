#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
04_joint_CC_CE_EE_models_and_profiles.py

次要/探索性分析。

A. 联合CC/CE/EE模型：
对FDCabs和SDCmean同时进入
  CC_core_weighted
  CE_abs_combined
  EE_core_weighted
用来判断三类定位是否有独立贡献。

B. 患者core-hit表型：
以本队列75%分位数定义 high-CC / high-CE / high-EE，
分为 none / CC_only / CE_only / EE_only / multi。

注意：
分型仅用于描述和探索，主推断仍应以脚本03的连续指标模型为主。
"""

from __future__ import annotations
import argparse, json, re, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kruskal, chi2_contingency
from statsmodels.miscmodels.ordinal_model import OrderedModel

ROOT=Path("/data01/home/tanghui/hansen_receptors")
BASE=ROOT/"results_4S156_Hansen_extended_156"
METRICS=BASE/"C3_core_damage"/"01_C3_patient_core_targeting_metrics.csv"
OUT=BASE/"C3_core_damage"/"joint_models_profiles"
HIGH_Q=0.75

def norm(s):return re.sub(r"[^a-z0-9]","",str(s).lower())

def find_col(df,aliases):
    if isinstance(aliases,str):aliases=[aliases]
    for a in aliases:
        if a in df.columns:return a
    m={norm(c):c for c in df.columns}
    for a in aliases:
        if norm(a) in m:return m[norm(a)]
    return None

def idcol(df):
    return find_col(df,["ID","id","subject_id","SubjectID","subject"]) or df.columns[0]

def z(s):
    x=pd.to_numeric(s,errors="coerce");sd=x.std(ddof=0)
    return x*0 if not np.isfinite(sd) or sd==0 else (x-x.mean())/sd

def design(df,cont,cat):
    parts=[]
    for c in cont:
        zz=z(df[c]);zz.name=c;parts.append(zz.to_frame())
    if cat:
        parts.append(pd.get_dummies(df[cat].astype("category"),drop_first=True,dtype=float))
    X=pd.concat(parts,axis=1) if parts else pd.DataFrame(index=df.index)
    keep=[c for c in X if pd.to_numeric(X[c],errors="coerce").std(ddof=0)>0]
    return X[keep].astype(float)

def covars(df):
    cont=[find_col(df,["age","AGE"]),
          find_col(df,["lesion_volume_ml","lesion_volume","lesion_volume_mm3"]),
          find_col(df,["CST_load%","CST_load","cst_load"])]
    cat=[find_col(df,["sex","GENDER","gender"]),
         find_col(df,["lesion_side","side"]),
         find_col(df,["H_HYPT","hypertension"]),
         find_col(df,["H_DIAB","diabetes"])]
    return [x for x in cont if x],[x for x in cat if x]

def fit_joint(data,outcome,predictors,global_col,cont,cat,A):
    req=[outcome,global_col]+predictors+cont+cat+([A] if A else [])
    d=data[req].copy()
    for c in [outcome,global_col]+predictors+cont+([A] if A else []):
        d[c]=pd.to_numeric(d[c],errors="coerce")
    d=d.dropna()
    if len(d)<50:return None
    X=design(d,cont+([A] if A else [])+[global_col]+predictors,cat)
    try:
        r=OrderedModel(d[outcome].astype(int),X,distr="logit").fit(
            method="bfgs",disp=False,maxiter=1000)
    except Exception as e:
        warnings.warn(str(e));return None
    rows=[]
    for p in predictors:
        if p in r.params:
            b=float(r.params[p]);se=float(r.bse[p])
            rows.append({"outcome":outcome,"predictor":p,"n":len(d),
                         "OR_per_1SD":float(np.exp(b)),
                         "CI_low_OR":float(np.exp(b-1.96*se)),
                         "CI_high_OR":float(np.exp(b+1.96*se)),
                         "p":float(r.pvalues[p]),"AIC":float(r.aic)})
    return rows

def patterns(df,modality):
    cols={"CC":f"{modality}_CC_core_weighted",
          "CE":f"{modality}_CE_abs_combined",
          "EE":f"{modality}_EE_core_weighted"}
    if not all(c in df for c in cols.values()):return None,None
    th={k:df[c].quantile(HIGH_Q) for k,c in cols.items()}
    lab=[]
    for _,r in df.iterrows():
        a=r[cols["CC"]]>=th["CC"];b=r[cols["CE"]]>=th["CE"];c=r[cols["EE"]]>=th["EE"]
        n=int(a)+int(b)+int(c)
        lab.append("none" if n==0 else "multi" if n>=2 else
                   "CC_only" if a else "CE_only" if b else "EE_only")
    out=df.copy();out[f"{modality}_pattern"]=lab
    return out,th

def run(clinical):
    OUT.mkdir(parents=True,exist_ok=True)
    c=pd.read_csv(clinical);m=pd.read_csv(METRICS)
    c=c.rename(columns={idcol(c):"ID"});m=m.rename(columns={idcol(m):"ID"})
    d=c.merge(m,on="ID",how="inner",validate="one_to_one")
    cont,cat=covars(d)
    A=find_col(d,["A_NIHSS","NIHSS_total","NIHSS"])
    outcomes=[find_col(d,["m3_mRS"]),find_col(d,["m6_mRS"]),find_col(d,["m12_mRS"])]
    outcomes=[x for x in outcomes if x]

    joint=[];tests=[];cfg={}
    for modality,global_col in [("FDCabs","FDCabs_global_mean"),("SDCmean","SDCmean_global_mean")]:
        preds=[f"{modality}_CC_core_weighted",
               f"{modality}_CE_abs_combined",
               f"{modality}_EE_core_weighted"]
        if not all(p in d for p in preds) or global_col not in d:continue

        for outcome in outcomes:
            rr=fit_joint(d,outcome,preds,global_col,cont,cat,A)
            if rr:
                for r in rr:r["modality"]=modality;joint.append(r)

        dd,th=patterns(d,modality);cfg[modality]=th
        if dd is None:continue
        pc=f"{modality}_pattern"
        dd[["ID",pc]].to_csv(OUT/f"02_{modality}_patient_patterns.csv",index=False)

        for outcome in [find_col(dd,["A_NIHSS","NIHSS_total","NIHSS"]),
                        find_col(dd,["D_NIHSS"])]:
            if not outcome:continue
            dd[outcome]=pd.to_numeric(dd[outcome],errors="coerce")
            groups=[g[outcome].dropna().to_numpy(float)
                    for _,g in dd.groupby(pc) if g[outcome].notna().sum()>=3]
            if len(groups)>=2:
                st,p=kruskal(*groups)
                tests.append({"modality":modality,"outcome":outcome,
                              "test":"Kruskal_Wallis","statistic":st,"p":p})

        for outcome in outcomes:
            tmp=dd[[pc,outcome]].copy()
            tmp[outcome]=pd.to_numeric(tmp[outcome],errors="coerce")
            tmp=tmp.dropna();tmp["poor_ge3"]=(tmp[outcome]>=3).astype(int)
            tab=pd.crosstab(tmp[pc],tmp["poor_ge3"])
            tab.to_csv(OUT/f"03_{modality}_{outcome}_poor_mRS_by_pattern.csv")
            if tab.shape[0]>=2 and tab.shape[1]==2:
                st,p,dof,_=chi2_contingency(tab)
                tests.append({"modality":modality,"outcome":outcome,
                              "test":"Chi_square_poor_mRS","statistic":st,
                              "df":dof,"p":p})

    pd.DataFrame(joint).to_csv(OUT/"01_joint_CC_CE_EE_ordinal_mRS.csv",index=False)
    pd.DataFrame(tests).to_csv(OUT/"04_exploratory_pattern_tests.csv",index=False)
    with open(OUT/"analysis_config.json","w",encoding="utf-8") as f:
        json.dump({"high_quantile":HIGH_Q,"thresholds":cfg,
                   "note":"Exploratory profiles; continuous models are primary."},
                  f,indent=2,ensure_ascii=False)
    print(f"DONE: {OUT}")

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
