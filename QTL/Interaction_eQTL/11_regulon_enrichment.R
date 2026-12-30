# Existing QTLs + SCENIC+ gene-based AUC, all 14 CD4 subsets.
# Step 0: python 10_export_scenic_auc.py in SCENIC+ environment.
# No new ieQTL models or SCENIC+ network inference.
suppressPackageStartupMessages({library(data.table); library(dplyr); library(tidyr)})
root <- Sys.getenv("HIV_ROOT", ".")
scenic_dir <- Sys.getenv("SCENIC_DIR", "")
if (!nzchar(scenic_dir)) stop("Set SCENIC_DIR to the SCENIC+ output directory.")
qtl_dir <- Sys.getenv("IEQTL_RESULT_DIR", file.path(root,"Result_ieQTL_clinical_status","offset"))
out_dir <- file.path(root,"Result_ieQTL_eRegulon")
input_dir <- file.path(out_dir,"input")
dir.create(out_dir,recursive=TRUE,showWarnings=FALSE)
mods <- c("M1","M2","M5","M6")
naive <- "CD4_Naive_T-CCR7"
FDR_cutoff <- 0.05
# Optional: an exact one-column text file (no header) of the previously analyzed 58 eRegulons.
regulon_names_file <- Sys.getenv("EREG_NAMES_FILE","")
# Optional: previous Naive differential eRegulon table, columns eRegulon and FDR_Discovery.
previous_naive_diff_file <- Sys.getenv("EREG_NAIVE_DIFF_FILE","")
# For donor-specific metacells: explicitly choose raw metadata columns
# after inspecting TF_metadata.csv and verify one donor per score unit.
donor_meta_col <- Sys.getenv("EREG_DONOR_META_COL","")
celltype_meta_col <- Sys.getenv("EREG_CELLTYPE_META_COL","")
donor_pure <- identical(Sys.getenv("EREG_DONOR_PURE","0"),"1")
# QC thresholds; keep the same for all subtypes, do not tune based on P values.
min_module_cells <- 20L
min_auc_units <- 1L # number of AUC cells/metacells per donor-subtype; report counts
min_donors_group <- 10L

need <- function(x, cols, tag) {
  missing <- setdiff(cols,names(x))
  if(length(missing)) stop(tag,": missing fields: ",paste(missing,collapse=", "))
}
unique_key <- function(x, cols, tag) {
  need(x,cols,tag)
  if(anyNA(x[,cols,drop=FALSE]) || anyDuplicated(x[,cols,drop=FALSE]))
    stop(tag,": missing or duplicated keys")
}
chr <- function(x) trimws(as.character(x))
num <- function(x) suppressWarnings(as.numeric(as.character(x)))
status_code <- function(x) {
  s <- toupper(chr(x))
  ifelse(s %in% c("0","IR","IRS"),"IRs",
         ifelse(s %in% c("1","INR","INRS"),"INRs",NA_character_))
}
mean_finite <- function(x) {z <- num(x); z <- z[is.finite(z)]; if(length(z)) mean(z) else NA_real_}
clean_genes <- function(x) {x <- unique(chr(x)); x[!is.na(x)&nzchar(x)]}
rd <- function(f, ...) as.data.frame(fread(f,check.names=FALSE,...),check.names=FALSE)
bh <- function(p) p.adjust(p,"BH",n=length(p))

# 1. Read QTL summary tables (already globally corrected).
gm <- rd(file.path(qtl_dir,"module_global_BH.csv"))
gd <- rd(file.path(qtl_dir,"clinical_status_all.csv"))
need(gm,c("celltype","gene","snp","Phenotype","p_GM","FDR_GM_global"),"GM")
need(gd,c("celltype","gene","snp","lrt_pval","FDR_global","fit_status"),"GD")
unique_key(gm,c("celltype","gene","snp","Phenotype"),"GM")
unique_key(gd,c("celltype","gene","snp"),"GD")
celltypes <- unique(chr(gm$celltype))
stopifnot(length(celltypes)==14L, setequal(celltypes,unique(chr(gd$celltype))))
print(gm %>% filter(FDR_GM_global<.05) %>% summarise(GM=n(),
  GM_INR4=sum(Phenotype %in% mods)))
print(gd %>% filter(FDR_global<.05) %>% summarise(GD=n()))

# 2. Read direct gene AUC and the SCENIC+ target table.
TF_raw <- rd(file.path(input_dir,"TF_gene_AUC.csv"),colClasses=list(character="score_id"))
unique_key(TF_raw,"score_id","AUC")
ereg_tab <- rd(file.path(scenic_dir,"eRegulon_direct.tsv"),sep="\t")
need(ereg_tab,c("Gene_signature_name","Gene"),"eRegulon_direct.tsv")
eregulon_list_all <- split(chr(ereg_tab$Gene),chr(ereg_tab$Gene_signature_name))
eregulon_list_all <- lapply(eregulon_list_all,clean_genes)
# Exact signature matches; never remove signs, numbers or rename TFs.
regs <- intersect(setdiff(names(TF_raw),"score_id"),names(eregulon_list_all))
fwrite(data.frame(eRegulon=regs),file.path(out_dir,"matched_eRegulon_names.csv"))
message("Exact gene-signature matches: ",length(regs))
if(nzchar(regulon_names_file)) {
  selected <- clean_genes(readLines(regulon_names_file,warn=FALSE))
  if(!all(selected %in% regs)) stop("Previous eRegulon names missing from exact matches.")
  regs <- selected
}
if(length(regs)!=58L) stop("Expected the original 58 eRegulons. Inspect matched_eRegulon_names.csv; if raw AUC has more, supply the exact prior 58 names (EREG_NAMES_FILE). Do not filter by new significance.")
ereg_targets <- eregulon_list_all[regs]
TF <- as.matrix(TF_raw[,regs,drop=FALSE])
storage.mode(TF) <- "double"
rownames(TF) <- chr(TF_raw$score_id)
cat("TF dimensions:",dim(TF),"\n")
print(head(colnames(TF)))

print(summary(lengths(ereg_targets)))

# Optional flag for the previously identified INR-altered Naive eRegulons.
# NA = prior differential results not supplied, not 'no alteration'.
naive_abnormal <- rep(NA,length(regs)); names(naive_abnormal) <- regs
if(nzchar(previous_naive_diff_file)) {
  old <- rd(previous_naive_diff_file)
  need(old,c("eRegulon","FDR_Discovery"),"Previously identified Naive eRegulons")
  unique_key(old,"eRegulon","Prior Naive eRegulon table")
  old_q <- old$FDR_Discovery[match(regs,old$eRegulon)]
  naive_abnormal <- setNames(ifelse(is.na(old_q),NA,old_q<.05),regs)
}

# 3. Analysis 1: one-sided Fisher test in each subtype's tested background.
enrich <- function(q,bg,category,ct) {
  bg <- clean_genes(bg)
  q <- intersect(clean_genes(q),bg)
  bind_rows(lapply(regs,function(r) {
    t <- intersect(ereg_targets[[r]],bg)
    ov <- intersect(q,t)
    a <- length(ov); b <- length(q)-a; c <- length(t)-a; d <- length(bg)-a-b-c
    P <- OR <- NA_real_; status <- "not_testable"
    if(length(q)>0 && length(q)<length(bg) && length(t)>0 && length(t)<length(bg)) {
      f <- fisher.test(matrix(c(a,b,c,d),nrow=2,byrow=TRUE),alternative="greater")
      P <- f$p.value; OR <- unname(f$estimate); status <- "ok"
    }
    tibble(celltype=ct,Category=category,eRegulon=r,n_background=length(bg),
           n_ieGenes=length(q),n_targets=length(t),n_overlap=a,
           expected_overlap=if(length(bg)>0) length(q)*length(t)/length(bg) else NA_real_,
           OR=OR,P=P,overlap_genes=paste(sort(ov),collapse=";"),test_status=status)
  }))
}
enrich_all <- bind_rows(lapply(celltypes,function(ct) {
  a <- gm %>% filter(celltype==ct,Phenotype %in% mods,is.finite(p_GM))
  b <- gd %>% filter(celltype==ct,fit_status=="ok",is.finite(lrt_pval))
  bind_rows(enrich(a$gene[!is.na(a$FDR_GM_global)&a$FDR_GM_global<FDR_cutoff],a$gene,"Module-dependent",ct),
            enrich(b$gene[!is.na(b$FDR_global)&b$FDR_global<FDR_cutoff],b$gene,"Clinical status-dependent",ct))
})) %>% group_by(Category) %>% mutate(FDR_global=bh(P)) %>% ungroup() %>%
  mutate(Naive_INR_eRegulon=unname(naive_abnormal[eRegulon])) %>%
  arrange(FDR_global,P)
stopifnot(nrow(enrich_all)==14L*58L*2L)
fwrite(enrich_all,file.path(out_dir,"All_CD4_ieGene_eRegulon_enrichment.csv"))
fwrite(filter(enrich_all,FDR_global<.05),file.path(out_dir,"All_CD4_ieGene_eRegulon_enrichment_FDR05.csv"))
fwrite(filter(enrich_all,celltype==naive),file.path(out_dir,"Naive_ieGene_eRegulon_enrichment.csv"))
print(enrich_all %>% group_by(Category) %>% summarise(planned=n(),valid=sum(!is.na(P)),FDR05=sum(FDR_global<.05,na.rm=TRUE)))
message("Formal enrichment complete.")
