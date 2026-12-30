# G x M workflow, preserving the original Poisson mixed-model specification.
# Uses archived prepared covariates, raw-count phenofiles and donor genotype matrix.
suppressPackageStartupMessages({library(data.table);library(dplyr);library(tibble);library(lme4)})
root <- Sys.getenv("HIV_ROOT", ".")
input <- file.path(root,"Data/ieQTL")
out <- file.path(root,"Result_ieQTL")
dir.create(out,recursive=TRUE,showWarnings=FALSE)
cts <- c("CD4_Naive_T-CCR7","CD4_Naive_T-SOX4","CD4_Tcm-CXCR5","CD4_Tcm-GPR183",
"CD4_Tcm-IFIT3","CD4_Tcm-SOX4","CD4_Tem-CCR7neg","CD4_Tfh_like-CXCR5",
"CD4_Th-TNFRSF11A","CD4_Th1-GZMK","CD4_Th17-RORC","CD4_Th22-CCR10",
"CD4_Treg-FCRL3","CD4_Treg-FOXP3")
mods <- paste0("M",1:7)
expected <- setNames(c(637,288,520,293,371,351,226,563,503,458,464,505,413,488),cts)
chosen_ct <- Sys.getenv("IEQTL_CELLTYPE","")
chosen_m <- Sys.getenv("IEQTL_MODULE","")
if(nzchar(chosen_ct)) {stopifnot(chosen_ct %in% cts); cts <- chosen_ct}
if(nzchar(chosen_m)) {stopifnot(chosen_m %in% mods); mods <- chosen_m}
workers <- as.integer(Sys.getenv("IEQTL_WORKERS","1"))
stopifnot(!is.na(workers),workers>=1L)
read <- function(f,...) as.data.frame(fread(f,...,check.names=FALSE),check.names=FALSE)
ids <- function(x) {x <- trimws(as.character(x)); if(anyNA(x)||any(!nzchar(x))||anyDuplicated(x)) stop("Missing/duplicate ID"); x}
require_cols <- function(d,x) {if(!all(x %in% names(d))) stop("Missing: ",paste(setdiff(x,names(d)),collapse=", "))}
cv <- read(file.path(input,"covariates.df.csv"))
require_cols(cv,c("cell_barcode","orig.ident",paste0("M",1:7)))
cv$cell_barcode <- ids(cv$cell_barcode)
gt0 <- read(file.path(input,"gt.df.bulk.csv"))
require_cols(gt0,"orig.ident")
gt0$orig.ident <- ids(gt0$orig.ident)
# The sample information file must contain authoritative text labels, not guessed codes.
info <- read(file.path(input,"sample_information.csv"))
if(!"orig.ident" %in% names(info)) {
  alt <- intersect(c("sample","IID"),names(info))
  if(length(alt)!=1L) stop("Provide orig.ident in sample_information.csv")
  names(info)[match(alt,names(info))] <- "orig.ident"
}
require_cols(info,c("orig.ident","stage"))
info$orig.ident <- ids(info$orig.ident)
info$stage <- toupper(trimws(as.character(info$stage)))
# Numeric status must be explicitly decoded for each file.
decode <- function(x,zero) {
  z <- toupper(trimws(as.character(x))); ans <- rep(NA_character_,length(z))
  ans[z %in% c("IR","IRS")] <- "IR"
  ans[z %in% c("INR","INRS")] <- "INR"
  if(any(z %in% c("0","1"))) {
    if(!zero %in% c("IR","INR")) stop("Explicitly set stage-zero group IR/INR from source codebook.")
    ans[z %in% "0"] <- zero
    ans[z %in% "1"] <- setdiff(c("IR","INR"),zero)
  }
  ans
}
info$group <- decode(info$stage,Sys.getenv("IEQTL_STAGE_ZERO",""))
info <- info[!is.na(info$group)&info$orig.ident %in% gt0$orig.ident,,drop=FALSE]
stopifnot(sum(info$group=="IR")==46L,sum(info$group=="INR")==43L)

pme_gt_state_v2 <- function(ge, gt, covariates_raw, gene, snp, module){
    cell.order.f <- rownames(ge)
    gt <- cbind(covariates_raw, gt[, snp, drop = FALSE])
    G <- gt[cell.order.f, snp]
    E <- ge[, gene]
    
    covariates <- covariates_raw[,c("orig.ident", "age", "treat_time", "geno_PC1", "geno_PC2", "total_counts", "pct_counts_mt", paste0("PC_", 1:5))]
    covariates$pct_counts_mt <- as.numeric(scale(covariates$pct_counts_mt))
    covariates$total_counts <- as.numeric(scale(log10(covariates$total_counts)))
  
    pheno <- covariates_raw[, module]
    data.test <- data.frame(E, G, covariates, pheno)
    
    null_fm <- paste0("E ~ G + pheno + (1|orig.ident) + age + treat_time + geno_PC1 + geno_PC2 + total_counts + pct_counts_mt + ",paste0("PC_", 1:5, collapse = " + "))
    full_fm <- paste0("E ~ G * pheno + (1|orig.ident) + age + treat_time + geno_PC1 + geno_PC2 + total_counts + pct_counts_mt + ",paste0("PC_", 1:5, collapse = " + "))
  
    data.use <- data.test %>% filter(!is.na(G), !is.na(pheno), !is.na(E))
    
    full_model <- lme4::glmer(formula = as.formula(full_fm),family = "poisson",nAGQ = 0,data = data.use,control = lme4::glmerControl(optimizer = "nloptwrap"))
    null_model <- lme4::glmer(formula = as.formula(null_fm),family = "poisson",nAGQ = 0,data = data.use,control = lme4::glmerControl(optimizer = "nloptwrap"))
    model_lrt <- anova(null_model, full_model)
    full_summary <- summary(full_model)$coefficients
    colnames(full_summary) <- paste0(c("Estimate", "Std_Error", "z_value", "pval"),"_full")
  
    full_output <- data.frame(gene = gene,snp = snp,term = rownames(full_summary),full_summary) %>% remove_rownames()
    null_summary <- summary(null_model)$coefficients
    colnames(null_summary) <- paste0(c("Estimate", "Std_Error", "z_value", "pval"),"_null")
  
    null_output <- data.frame(gene = gene,snp = snp,term = rownames(null_summary),null_summary) %>% remove_rownames()
  
    output <- merge(full_output,null_output,by = c("gene", "snp", "term"),all = TRUE) %>% mutate(
        lrt_pval = model_lrt$`Pr(>Chisq)`[2],Phenotype = module)

    gc()
    return(output)
}
# Match by cell barcode and donor ID. Retain archived phenotype-file covariates;
# do not silently replace their scaling with a different model.
cov_names <- c("orig.ident","age","treat_time","geno_PC1","geno_PC2","total_counts","pct_counts_mt",paste0("PC_",1:5))
for(ct in cts) {
  p <- read(file.path(input,"gene_snp_pairs",paste0("gene_snp_pairs_",ct,".csv")))
  require_cols(p,c("gene","snp"))
  stopifnot(nrow(p)==expected[[ct]],!anyNA(p[,c("gene","snp")]),!anyDuplicated(p[,c("gene","snp")]))
  ge_raw <- read(file.path(root,"Data/phenofile",paste0(ct,".txt")),sep="\t")
  require_cols(ge_raw,c("cell_barcode","stage",cov_names,unique(p$gene)))
  ge_raw$cell_barcode <- ids(ge_raw$cell_barcode)
  ge_raw$orig.ident <- trimws(as.character(ge_raw$orig.ident))
  ci <- match(ge_raw$cell_barcode,cv$cell_barcode)
  di <- match(ge_raw$orig.ident,gt0$orig.ident)
  si <- match(ge_raw$orig.ident,info$orig.ident)
  # The original module file contains only IR/INR cells. Require exact alignment.
  if(anyNA(ci)|anyNA(di)|anyNA(si)) stop(ct,": incomplete original cell/donor match; reconcile inputs before fitting")
  if(any(trimws(as.character(cv$orig.ident[ci]))!=ge_raw$orig.ident)) stop(ct,": donor mismatch in module file")
  stage <- decode(ge_raw$stage,Sys.getenv("IEQTL_PHENO_STAGE_ZERO",""))
  if(anyNA(stage)||any(stage!=info$group[si])) stop(ct,": inconsistent clinical stage")
  if("celltype_L3" %in% names(cv) && any(cv$celltype_L3[ci]!=ct)) stop(ct,": inconsistent cell type")
  require_cols(gt0,unique(p$snp))
  ge <- ge_raw[,unique(p$gene),drop=FALSE]; rownames(ge)<-ge_raw$cell_barcode
  gt <- gt0[di,unique(p$snp),drop=FALSE]; rownames(gt)<-rownames(ge)
  cov <- cbind(ge_raw[,cov_names,drop=FALSE],cv[ci,paste0("M",1:7),drop=FALSE])
  rownames(cov)<-rownames(ge)
  stopifnot(identical(rownames(ge),rownames(gt)),identical(rownames(ge),rownames(cov)))
  if(any(!is.finite(cov$total_counts)|cov$total_counts<=0)) stop(ct,": invalid count exposure")
  for(m in mods) {
    f <- file.path(out,paste0(ct,"_",m,".csv"))
    if(file.exists(f)) stop("Refusing to overwrite archived model output: ",f)
    # Linux multicore; use one worker on Windows.
    if (.Platform$OS.type=="windows" && workers>1L) stop("Set IEQTL_WORKERS=1 on Windows")
    job <- function(k) pme_gt_state_v2(ge,gt,cov,p$gene[k],p$snp[k],m)
    res <- parallel::mclapply(seq_len(nrow(p)),job,mc.cores=workers,mc.preschedule=FALSE)
    if(any(vapply(res,inherits,logical(1),"try-error"))||any(vapply(res,is.null,logical(1)))) stop(ct," ",m,": a model failed; no incomplete table exported")
    z <- rbindlist(res,use.names=TRUE)
    stopifnot(length(unique(paste(z$gene,z$snp,sep="\t")))==nrow(p))
    fwrite(z,f,na="NA")
  }
}
