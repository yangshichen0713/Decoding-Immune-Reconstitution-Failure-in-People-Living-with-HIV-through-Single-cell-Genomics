# Optional reconstruction of the original nominated gene-variant manifest.
# Default: verify existing original manifest; do not change the discovery family.
suppressPackageStartupMessages(library(data.table))
root <- Sys.getenv("HIV_ROOT", ".")
expected <- c("CD4_Naive_T-CCR7"=637L,"CD4_Naive_T-SOX4"=288L,
"CD4_Tcm-CXCR5"=520L,"CD4_Tcm-GPR183"=293L,"CD4_Tcm-IFIT3"=371L,
"CD4_Tcm-SOX4"=351L,"CD4_Tem-CCR7neg"=226L,"CD4_Tfh_like-CXCR5"=563L,
"CD4_Th-TNFRSF11A"=503L,"CD4_Th1-GZMK"=458L,"CD4_Th17-RORC"=464L,
"CD4_Th22-CCR10"=505L,"CD4_Treg-FCRL3"=413L,"CD4_Treg-FOXP3"=488L)
dest <- file.path(root,"Data/ieQTL/gene_snp_pairs")
files <- file.path(dest,paste0("gene_snp_pairs_",names(expected),".csv"))
check <- function(z,ct) {
  stopifnot(all(c("gene","snp") %in% names(z)))
  z <- z[, .(gene=trimws(as.character(gene)),snp=trimws(as.character(snp)))]
  stopifnot(nrow(z)==expected[[ct]], !anyNA(z), all(nzchar(z$gene)), all(nzchar(z$snp)), !anyDuplicated(z))
  z
}
if (all(file.exists(files))) {
  invisible(lapply(names(expected),function(ct) check(fread(file.path(dest,paste0("gene_snp_pairs_",ct,".csv"))),ct)))
  message("Original manifest verified: 6,080 nominated tests.")
} else {
  if (any(file.exists(files))) stop("Incomplete original manifest; restore it instead of mixing versions.")
  if (!identical(Sys.getenv("RECONSTRUCT_LEAD_MANIFEST"),"1"))
    stop("Restore the original manifest. For optional reconstruction from the archived SAIGE-QTL genePval files, set RECONSTRUCT_LEAD_MANIFEST=1.")
  f <- list.files(file.path(root,"Result_merge"),pattern="_genePval_output[.]csv$",full.names=TRUE)
  stopifnot(length(f)>0L)
  z <- rbindlist(lapply(f,fread),use.names=TRUE,fill=TRUE)
  stopifnot(all(c("celltype","gene","top_MarkerID","ACAT_p") %in% names(z)))
  # Original 03.ieQTL notebook nominated gene-level ACAT_p < 0.05.
  # This is candidate nomination, NOT final interaction significance.
  z <- z[ACAT_p<0.05 & celltype %in% names(expected),
         .(celltype,gene,snp=top_MarkerID)]
  parts <- lapply(names(expected),function(ct) check(z[celltype==ct],ct))
  dir.create(dest,recursive=TRUE,showWarnings=FALSE)
  for(i in seq_along(parts)) fwrite(parts[[i]],files[i])
  message("Reconstructed manifest with expected counts. Compare exact keys with the archived manifest before use.")
}
