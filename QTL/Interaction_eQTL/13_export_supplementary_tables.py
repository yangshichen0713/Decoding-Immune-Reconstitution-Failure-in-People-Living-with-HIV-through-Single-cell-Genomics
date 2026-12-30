#!/usr/bin/env python3
"""Reproduce full interaction-table summaries without model refits; input/output remain local."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

KEY = ["celltype","gene","snp","Phenotype"]
FOCUS = ["M1","M2","M5","M6"]
CT = dict(zip(
    ["CD4_Naive_T-CCR7","CD4_Naive_T-SOX4","CD4_Tcm-CXCR5","CD4_Tcm-GPR183",
     "CD4_Tcm-IFIT3","CD4_Tcm-SOX4","CD4_Tem-CCR7neg","CD4_Tfh_like-CXCR5",
     "CD4_Th-TNFRSF11A","CD4_Th1-GZMK","CD4_Th17-RORC","CD4_Th22-CCR10",
     "CD4_Treg-FCRL3","CD4_Treg-FOXP3"],[637,288,520,293,371,351,226,563,503,458,464,505,413,488]))
def bh(values):
    p=np.asarray(values,dtype=float)
    good=np.flatnonzero(np.isfinite(p))
    if np.any(np.isinf(p)) or np.any((p[good]<0)|(p[good]>1)): raise ValueError("Invalid P value")
    order=good[np.argsort(p[good],kind="stable")]
    out=np.full(len(p),np.nan)
    if len(order):
        out[order]=np.minimum(1,np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(order)+1))[::-1])[::-1])
    return out

def require_keys(d,keys):
    if d[keys].isna().any().any() or d.duplicated(keys).any():
        raise ValueError(f"Missing or duplicate keys: {keys}")

def harmonize_gm(raw_dir, merged):
    rows=[]
    for ct,n in CT.items():
        for m in [f"M{i}" for i in range(1,8)]:
            z=pd.read_csv(raw_dir/f"{ct}_{m}.csv",low_memory=False)
            if not z["Phenotype"].eq(m).all(): raise ValueError(f"Mixed module labels: {ct} {m}")
            z["celltype"]=ct
            # One LRT per biological test, repeated across coefficient rows.
            stats=z[KEY+["lrt_pval"]].drop_duplicates()
            require_keys(stats,KEY)
            a=z.loc[z.term.eq("G:pheno"),KEY+["Estimate_full","Std_Error_full","lrt_pval"]].copy()
            require_keys(a,KEY)
            if len(a)!=n or len(stats)!=n: raise ValueError(f"Missing coefficient or LRT: {ct} {m}")
            a=a.rename(columns={"Estimate_full":"beta_GM","Std_Error_full":"se_GM"})
            for term,col,secol in [("G","beta_G","se_G"),("pheno","beta_M","se_M")]:
                v=z.loc[z.term.eq(term),KEY+["Estimate_full","Std_Error_full"]].rename(
                    columns={"Estimate_full":col,"Std_Error_full":secol})
                require_keys(v,KEY)
                a=a.merge(v,on=KEY,how="left",validate="one_to_one")
            rows.append(a)
    a=pd.concat(rows,ignore_index=True)
    b=merged[KEY+["p_GM"]].merge(a,on=KEY,how="outer",validate="one_to_one",indicator=True)
    if not b["_merge"].eq("both").all() or not np.allclose(b.p_GM,b.lrt_pval,rtol=1e-9,atol=1e-14,equal_nan=True):
        raise ValueError("Original module fit keys or LRT disagree with global BH file")
    if not np.isfinite(b[["beta_GM","se_GM"]]).all().all() or not (b.se_GM>0).all():
        raise ValueError("Missing or invalid interaction coefficients")
    return a.drop(columns="lrt_pval")

def process(gm,gd):
    gm=gm.copy(); gd=gd.copy()
    require_keys(gm,KEY);require_keys(gd,KEY[:3])
    if len(gm)!=42560 or len(gd)!=6080: raise ValueError("Unexpected test family sizes")
    if set(gm.celltype)!=set(CT) or set(gd.celltype)!=set(CT): raise ValueError("Unexpected cell types")
    if set(gm.Phenotype)!=set(f"M{i}" for i in range(1,8)): raise ValueError("Unexpected modules")
    if not gm.groupby(KEY[:3]).size().eq(7).all(): raise ValueError("Incomplete module family")
    compare=gm[KEY[:3]].drop_duplicates().merge(gd[KEY[:3]],on=KEY[:3],how="outer",indicator=True,validate="one_to_one")
    if not compare["_merge"].eq("both").all(): raise ValueError("GxM and GxD lead pairs differ")
    if not (gd.fit_status.eq("ok")==gd.lrt_pval.notna()).all(): raise ValueError("GxD model status/P mismatch")
    for d,p,stored in [(gm,"p_GM","FDR_GM_global"),(gd,"lrt_pval","FDR_global")]:
        d["Global_FDR"]=bh(d[p])
        d["Celltype_FDR"]=d.groupby("celltype")[p].transform(bh)
        if not np.allclose(d[stored],d.Global_FDR,rtol=1e-8,atol=1e-13,equal_nan=True):
            raise ValueError(f"Stored {stored} does not agree with independent BH")
        d["significant"]=d.Global_FDR.lt(.05)
    gm["Context_FDR"]=gm.groupby(["celltype","Phenotype"]).p_GM.transform(bh)
    gm["prioritized_module"]=gm.Phenotype.isin(FOCUS)
    valid=gd.fit_status.eq("ok")
    if not np.allclose(gd.loc[valid,"beta_INR"]-gd.loc[valid,"beta_IR"],gd.loc[valid,"beta_GD"],rtol=1e-8,atol=1e-10):
        raise ValueError("Clinical group coefficient algebra inconsistent")
    return gm,gd

def counts(gm,gd):
    stats=[]
    for d,p,cat in [(gm,"p_GM","Module-dependent"),(gd,"lrt_pval","Clinical status-dependent")]:
        stats.append(dict(analysis=cat,planned=len(d),valid=int(d[p].notna().sum()),
             nominal=int(d[p].lt(.05).sum()),context_fdr=int(d.Context_FDR.lt(.05).sum()) if "Context_FDR" in d else None,
             celltype_fdr=int(d.Celltype_FDR.lt(.05).sum()),global_fdr=int(d.significant.sum())))
    return pd.DataFrame(stats)

def check_expected(gm,gd):
    g=gm[gm.significant & gm.prioritized_module]; h=gd[gd.significant]
    observed=(int(gm.p_GM.notna().sum()),int(gm.p_GM.lt(.05).sum()),int(gm.Context_FDR.lt(.05).sum()),int(gm.Celltype_FDR.lt(.05).sum()),int(gm.significant.sum()),
              int(gd.lrt_pval.notna().sum()),int(gd.lrt_pval.lt(.05).sum()),int(gd.Celltype_FDR.lt(.05).sum()),int(gd.significant.sum()),len(g),h.gene.nunique(),len(set(g.gene)|set(h.gene)))
    expected=(42560,5206,392,343,332,5738,495,21,16,202,11,152)
    if observed!=expected: raise ValueError(f"Counts differ from revised manuscript: observed={observed}, expected={expected}")
    return g,h

def check_fgl2_for_release(gd):
    # Agreement with the revised manuscript is a release check, not a fit constraint.
    # Never swap labels or multiply coefficients merely to pass this check.
    z=gd.loc[gd.celltype.eq("CD4_Th22-CCR10")&gd.gene.eq("FGL2")&gd.snp.eq("7_77199958_A_[G]")]
    if len(z)!=1 or not np.allclose(z[["beta_IR","beta_INR","beta_GD"]].iloc[0],[.7850477194,1.4634144575,.6783667381],rtol=1e-3,atol=1e-4):
        raise ValueError("FGL2 clinical effects do not match corrected manuscript. Verify the source-stage mapping and corrected final export; do not automatically flip signs.")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--gm-bh",required=True);p.add_argument("--gd",required=True)
    p.add_argument("--raw-gm-dir", help="98 archived GxM fits for beta/SE; strongly recommended")
    p.add_argument("--out",required=True)
    p.add_argument("--audit-only",action="store_true",help="Verify counts; do not export files.")
    a=p.parse_args()
    gm,gd=process(pd.read_csv(a.gm_bh),pd.read_csv(a.gd))
    g,h=check_expected(gm,gd)
    print(counts(gm,gd).to_string(index=False))
    if a.audit_only:
        check_fgl2_for_release(gd)
        print("Count and corrected FGL2 consistency checks passed.");return
    check_fgl2_for_release(gd)
    if not a.raw_gm_dir: raise ValueError("Full Table 12 requires original GxM beta/SE: supply --raw-gm-dir")
    gm=gm.merge(harmonize_gm(Path(a.raw_gm_dir),gm),on=KEY,validate="one_to_one")
    g=gm[gm.significant&gm.prioritized_module]
    dest=Path(a.out);dest.mkdir(parents=True,exist_ok=True)
    gm.to_csv(dest/"T12_module_dependent_all.csv",index=False)
    gd.to_csv(dest/"T12_clinical_status_all.csv",index=False)
    counts(gm,gd).to_csv(dest/"T12_summary.csv",index=False)
    g.assign(analysis="Module-dependent").rename(columns={"p_GM":"LRT_P"})[
        KEY+["analysis","LRT_P","Global_FDR","beta_GM","se_GM"]].to_csv(dest/"T12_prioritized_module_hits.csv",index=False)
    h.to_csv(dest/"T12_clinical_status_hits.csv",index=False)
    pd.DataFrame({"gene":sorted(set(g.gene)|set(h.gene))}).to_csv(dest/"T12_unique_iegenes.csv",index=False)
if __name__=="__main__": main()
