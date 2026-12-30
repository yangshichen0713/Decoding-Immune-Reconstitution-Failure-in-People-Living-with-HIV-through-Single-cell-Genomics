#!/usr/bin/env python3
"""Export existing direct gene AUC and raw metadata; no new scoring.
Run in the Python environment that ran SCENIC+ (mudata/anndata installed).
"""
import argparse
from pathlib import Path
import pandas as pd
import mudata
import h5py
try:
    from anndata.io import read_elem
except ImportError:
    from anndata.experimental import read_elem


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenic-dir", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    src, out = Path(args.scenic_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    auc_path = src / "AUCell_direct.h5mu"
    m = mudata.read_h5mu(str(auc_path))
    print("AUC modalities:", list(m.mod.keys()))
    if "Gene_based" not in m.mod:
        raise ValueError("No Gene_based modality; inspect modalities before proceeding.")
    a = m.mod["Gene_based"]
    if not a.obs_names.is_unique or not a.var_names.is_unique:
        raise ValueError("Duplicated AUC observation IDs or regulon names.")
    tf = a.to_df()
    tf.index = tf.index.astype(str)
    tf.index.name = "score_id"
    tf.to_csv(out / "TF_gene_AUC.csv")
    print("TF dimensions:", tf.shape)
    print("First regulons:", list(tf.columns[:8]))

    # Preserve raw metadata from several sources, including their provenance.
    # Do not infer donor identity from a metacell name.
    meta = pd.DataFrame(index=tf.index)
    audit = []
    def add_obs(obs, source):
        if not isinstance(obs, pd.DataFrame):
            raise ValueError(f"{source}: expected obs DataFrame")
        obs = obs.copy()
        obs.index = obs.index.astype(str)
        if not obs.index.is_unique:
            raise ValueError(f"{source}: duplicate metadata IDs")
        hit = int(meta.index.isin(obs.index).sum())
        audit.append({"source": source, "n_obs": len(obs),
                      "n_auc_ids_matched": hit,
                      "n_columns": len(obs.columns)})
        if hit:
            obs.columns = [f"{source}__{c}" for c in obs.columns]
            if not obs.columns.is_unique:
                raise ValueError(f"{source}: duplicate column names")
            for c in obs.columns:
                meta[c] = obs[c].reindex(meta.index)
    add_obs(a.obs, "auc")
    add_obs(m.obs, "auc_global")

    sp = src / "scplusmdata.h5mu"
    if sp.exists():
        # Read only metadata from the large h5mu rather than count matrices.
        with h5py.File(sp, "r") as h:
            for path, label in (("obs","scplus"),
                                ("mod/scRNA_counts/obs","rna"),
                                ("mod/scATAC_counts/obs","atac")):
                if path in h:
                    add_obs(read_elem(h[path]), label)
    else:
        print("NOTE: scplusmdata.h5mu not present; AUC metadata only.")
    meta.index.name = "score_id"
    meta.to_csv(out / "TF_metadata.csv")
    pd.DataFrame(audit).to_csv(out / "TF_metadata_alignment_QC.csv", index=False)
    print("Metadata columns:", list(meta.columns))
    print(pd.DataFrame(audit).to_string(index=False))
    print("Exported files in:", out)
    print("For donor-level metacells, verify each unit contains cells from only one donor.")

if __name__ == "__main__":
    main()
