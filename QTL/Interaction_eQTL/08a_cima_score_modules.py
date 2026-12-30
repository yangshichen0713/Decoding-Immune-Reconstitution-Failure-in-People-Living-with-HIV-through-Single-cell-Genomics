#!/usr/bin/env python3
"""Transfer the original CD4 module gene sets using Scanpy score_genes, not hME."""
import argparse
from pathlib import Path
import scanpy as sc
import pandas as pd

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--h5ad", required=True)
    p.add_argument("--modules", required=True, help="Original CSV with module and gene_name")
    p.add_argument("--out", required=True)
    a=p.parse_args()
    ad=sc.read_h5ad(a.h5ad)
    ad=ad[ad.obs["cell_type_l4"]=="CD4_Tn_CCR7"].copy()
    if not ad.n_obs or not ad.obs_names.is_unique or not ad.var_names.is_unique:
        raise ValueError("No matching CIMA cells, or non-unique cell/gene identifiers")
    modules=pd.read_csv(a.modules)
    columns=[]; coverage=[]
    for i in range(1,8):
        m=f"CD4{i}"
        genes=list(dict.fromkeys(modules.loc[modules["module"]==m,"gene_name"].astype(str)))
        found=[g for g in genes if g in ad.var_names]
        if len(found)<5: raise ValueError(f"{m} has fewer than five matching genes")
        sc.tl.score_genes(ad,gene_list=found,score_name=f"{m}_score",random_state=0)
        columns.append(f"{m}_score")
        coverage.append(dict(module=m,n_original=len(genes),n_found=len(found)))
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    ad.obs[columns].to_csv(out,index_label="X")
    pd.DataFrame(coverage).to_csv(out.with_name("CIMA_module_coverage.csv"),index=False)
if __name__=="__main__": main()
