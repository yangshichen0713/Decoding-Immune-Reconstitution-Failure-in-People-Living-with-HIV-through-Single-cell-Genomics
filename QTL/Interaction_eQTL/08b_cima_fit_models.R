# Fit the original CIMA genotype-by-module score model using prepared data.
suppressPackageStartupMessages({library(data.table);library(dplyr);library(tibble);library(lme4)})
root <- Sys.getenv("HIV_ROOT",".")
cima <- file.path(root,"CIMA")
out <- file.path(cima,"Result")
dir.create(out,recursive=TRUE,showWarnings=FALSE)
read <- function(name) as.data.frame(fread(file.path(cima,name),check.names=FALSE),check.names=FALSE)
req <- function(x,cols) stopifnot(all(cols %in% names(x)))
id <- function(x) {x<-trimws(as.character(x));stopifnot(!anyNA(x),all(nzchar(x)),!anyDuplicated(x));x}
ge_raw <- read("ge.df.csv"); cov_raw <- read("covariates.df.csv")
gt_raw <- read("gt.df.bulk.csv"); pairs <- read("gene_snp_pairs.csv")
mods <- paste0("CD4",1:7,"_score")
cn <- c("sample","Age","sex","genoPC1","genoPC2","total_counts","pct_counts_mt",paste0("PC",1:5))
req(ge_raw,c("X","sample"));req(cov_raw,c("X",cn,mods));req(gt_raw,"variant_id");req(pairs,c("gene","snp"))
ge_raw$X <- id(ge_raw$X);cov_raw$X <- id(cov_raw$X);gt_raw$variant_id <- id(gt_raw$variant_id)
keep <- pairs$gene %in% names(ge_raw)&pairs$snp %in% gt_raw$variant_id
if(any(!keep)) message(sum(!keep)," unavailable gene/variant pairs excluded before fitting.")
pairs <- pairs[keep,c("gene","snp"),drop=FALSE]
stopifnot(nrow(pairs)>0L,!anyNA(pairs),!anyDuplicated(pairs))
ge <- ge_raw[,unique(pairs$gene),drop=FALSE];rownames(ge)<-ge_raw$X
ci <- match(ge_raw$X,cov_raw$X)
stopifnot(!anyNA(ci),all(as.character(cov_raw$sample[ci])==as.character(ge_raw$sample)))
cov <- cov_raw[ci,c(cn,mods),drop=FALSE];rownames(cov)<-rownames(ge)
variants <- match(unique(pairs$snp),gt_raw$variant_id)
gt_t <- as.data.frame(t(gt_raw[variants,setdiff(names(gt_raw),"variant_id"),drop=FALSE]),check.names=FALSE)
names(gt_t)<-unique(pairs$snp)
gi <- match(as.character(ge_raw$sample),rownames(gt_t))
stopifnot(!anyNA(gi))
gt <- gt_t[gi,,drop=FALSE];rownames(gt)<-rownames(ge)
stopifnot(identical(rownames(gt),rownames(ge)),identical(rownames(cov),rownames(ge)))

pme_gt_state_v2 <- function(ge, gt, covariates_raw, gene, snp, module){
    cell.order.f <- rownames(ge)
    gt <- cbind(covariates_raw, gt[, snp, drop = FALSE])
    G <- gt[cell.order.f, snp]
    E <- ge[, gene]
    
    covariates <- covariates_raw[,c("sample", "Age", "sex", "genoPC1", "genoPC2", "total_counts", "pct_counts_mt", paste0("PC", 1:5))]
    covariates$pct_counts_mt <- as.numeric(scale(covariates$pct_counts_mt))
    covariates$total_counts <- as.numeric(scale(log10(covariates$total_counts)))
  
    pheno <- covariates_raw[, module]
    data.test <- data.frame(E, G, covariates, pheno)
    
    null_fm <- paste0("E ~ G + pheno + (1|sample) + Age + sex + genoPC1 + genoPC2 + total_counts + pct_counts_mt + ",paste0("PC", 1:5, collapse = " + "))
    full_fm <- paste0("E ~ G * pheno + (1|sample) + Age + sex + genoPC1 + genoPC2 + total_counts + pct_counts_mt + ",paste0("PC", 1:5, collapse = " + "))
  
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
workers <- as.integer(Sys.getenv("IEQTL_WORKERS","1"))
stopifnot(!is.na(workers),workers>=1L)
if (.Platform$OS.type=="windows" && workers>1L) stop("Set IEQTL_WORKERS=1")
for(m in mods) {
  f <- file.path(out,paste0("CD4_Tn_CCR7_",m,".csv"))
  if(file.exists(f)) stop("Refusing to overwrite archived result: ",f)
  res <- parallel::mclapply(seq_len(nrow(pairs)),function(k)
    pme_gt_state_v2(ge,gt,cov,pairs$gene[k],pairs$snp[k],m),
    mc.cores=workers,mc.preschedule=FALSE)
  if(any(vapply(res,inherits,logical(1),"try-error"))||any(vapply(res,is.null,logical(1)))) stop("Incomplete CIMA fits.")
  fwrite(rbindlist(res,use.names=TRUE),f,na="NA")
}
