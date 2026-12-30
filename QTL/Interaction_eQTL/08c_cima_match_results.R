# Recreate coordinate-matched comparison. Coordinate matching alone does not align counted alleles.
suppressPackageStartupMessages(library(data.table))
root <- Sys.getenv("HIV_ROOT",".")
cima <- file.path(root,"CIMA")
mods <- paste0("M",1:7)
ct <- "CD4_Naive_T-CCR7"
h <- rbindlist(lapply(mods,function(m){
  z<-fread(file.path(root,"Result_ieQTL",paste0(ct,"_",m,".csv")))
  z[term=="G:pheno",.(gene,snp,module=Phenotype,beta_hiv=Estimate_full,se_hiv=Std_Error_full,
                        p_hiv=pval_full,lrt_p_hiv=lrt_pval)]
}))
h[,SNP:=sub("^([0-9XY]+)_([0-9]+)_.*","chr\\1_\\2",snp)]
stopifnot(!anyDuplicated(h[,.(gene,SNP,module)]))
h <- h[is.finite(lrt_p_hiv)&lrt_p_hiv<.05]
c <- rbindlist(lapply(seq_along(mods),function(i){
  z<-fread(file.path(cima,"Result",paste0("CD4_Tn_CCR7_CD4",i,"_score.csv")))
  z[term=="G:pheno",.(gene,SNP=snp,module=mods[i],snp.y=snp,Phenotype,
                        beta_CIMA=Estimate_full,se_CIMA=Std_Error_full,p_CIMA=pval_full,lrt_p_CIMA=lrt_pval)]
}))
stopifnot(!anyDuplicated(c[,.(gene,SNP,module)]))
setnames(h,"snp","snp.x")
joined <- merge(h,c,by=c("gene","SNP","module"),all=FALSE)
if(nrow(joined)!=527L) stop("Coordinate matches differ from the archived 527-test family; verify input versions.")
f<-file.path(cima,"compare.csv")
if(file.exists(f)) stop("Refusing to overwrite archived compare.csv")
fwrite(joined,f,na="NA")
