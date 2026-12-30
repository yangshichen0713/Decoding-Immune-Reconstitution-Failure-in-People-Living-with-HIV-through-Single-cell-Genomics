# Fig. 5 representative loci: extract original model statistics, not re-fit or re-test.
suppressPackageStartupMessages(library(data.table))
root <- Sys.getenv("HIV_ROOT",".")
qtl <- file.path(root,"Result_ieQTL_clinical_status","offset")
out <- file.path(root,"Fig5","representative_loci")
dir.create(out,recursive=TRUE,showWarnings=FALSE)
gm <- fread(file.path(qtl,"module_global_BH.csv"))
gd <- fread(file.path(qtl,"clinical_status_all.csv"))
m_cases <- data.table(celltype=c("CD4_Naive_T-CCR7","CD4_Th22-CCR10"),
                      gene=c("CAST","FGL2"),snp=c("5_96685589_A_[G]","7_77199958_A_[G]"),
                      Phenotype=c("M6","M2"))
g_cases <- data.table(celltype=c("CD4_Naive_T-CCR7","CD4_Th-TNFRSF11A","CD4_Th22-CCR10"),
                      gene=c("ITGAL","NUDT2","FGL2"),
                      snp=c("16_30316596_C_[T]","9_34369064_G_[C]","7_77199958_A_[G]"))
m_results <- merge(m_cases,gm,by=c("celltype","gene","snp","Phenotype"))
stopifnot(nrow(m_results)==nrow(m_cases),all(m_results$FDR_GM_global<.05))
m_coef <- rbindlist(lapply(seq_len(nrow(m_cases)),function(i){
    a <- m_cases[i]
    z <- fread(file.path(root,"Result_ieQTL",paste0(a$celltype,"_",a$Phenotype,".csv")))
    z <- z[gene==a$gene & snp==a$snp & term %in% c("G","pheno","G:pheno")]
    stopifnot(nrow(z)==3L,!anyDuplicated(z$term),all(z$Phenotype==a$Phenotype))
    z[,celltype:=a$celltype]
    z
}))
m_coef <- merge(m_coef,m_results,by=c("celltype","gene","snp","Phenotype"))
stopifnot(isTRUE(all.equal(m_coef$lrt_pval,m_coef$p_GM,tolerance=1e-9)))
g_results <- merge(g_cases,gd,by=c("celltype","gene","snp"))
stopifnot(nrow(g_results)==nrow(g_cases),all(g_results$fit_status=="ok"),all(g_results$FDR_global<.05))
# Check against the corrected FGL2 version (never force the sign).
fgl2 <- g_results[gene=="FGL2"]
if(!isTRUE(all.equal(c(fgl2$beta_IR,fgl2$beta_INR,fgl2$beta_GD),c(.7850477194,1.4634144575,.6783667381),tolerance=.001)))
    stop("FGL2 differs from the corrected manuscript estimates; check final clinical output.")
# The CAST GxD test is retained, even though not significant.
cast_status <- merge(m_cases[gene=="CAST",.(celltype,gene,snp)],gd,by=c("celltype","gene","snp"),all.x=TRUE)
itgal <- gd[gene=="ITGAL" & snp=="16_30316596_C_[T]"]
fwrite(m_coef,file.path(out,"representative_GxM_coefficients.csv"))
fwrite(g_results,file.path(out,"representative_GxD_coefficients.csv"))
fwrite(cast_status,file.path(out,"CAST_GxD_result.csv"))
fwrite(itgal,file.path(out,"ITGAL_all_subsets.csv"))
