# Reviewer 2: sensitivity of CIMA replication to discovery thresholds.
# This script reads ONLY existing results. No eQTL models are recomputed.
# Requirements: data.table and ggplot2.
# Directional comparisons initially use the original coefficient signs.
# Supply the checked allele/module orientation maps before making formal
# claims about directional concordance (see generated templates).

# ---- 1. Paths and utility functions ----

suppressPackageStartupMessages({
    library(data.table)
    library(ggplot2)
})
root <- Sys.getenv("HIV_ROOT", ".")
cima_dir <- file.path(root, "CIMA")
gm_dir <- file.path(root, "Result_ieQTL")
pair_dir <- file.path(root, "Data/ieQTL/gene_snp_pairs")
out_dir <- file.path(cima_dir, "Revision_thresholds")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

ct <- "CD4_Naive_T-CCR7"
mods <- paste0("M", 1:7)
focus <- c("M1", "M2", "M5", "M6")
key <- c("celltype", "gene", "snp", "Phenotype")
expected_n <- 42560L
# Keep the CIMA significance cutoff fixed across all discovery thresholds.
cima_alpha <- 0.05

need <- function(d, cols, label) {
    if (!all(cols %in% names(d))) stop(label, ": missing ", paste(setdiff(cols,names(d)), collapse=", "))
}
check_key <- function(d, cols, label) {
    need(d, cols, label)
    z <- as.data.frame(d)[, cols, drop=FALSE]
    if (anyNA(z) || anyDuplicated(z)) stop(label, ": missing or duplicated keys")
}
check_p <- function(p, label) {
    if (!all(is.na(p) | (is.finite(p) & p >= 0 & p <= 1))) stop("Invalid P values: ",label)
}
clean <- function(x) trimws(as.character(x))
ratio <- function(n,d) if (d > 0L) n/d else NA_real_
save_table <- function(x,nm) fwrite(x,file.path(out_dir,nm),na="NA")

# ---- 2. Read the exact discovery family and obtain global FDR ----

# Can reuse the table saved during the previous three-way analysis.
# Also accept the file saved at the end of the new clinical status analysis.
# If neither exists, reconstruct from the existing 98 gene-SNP-module files.
restore_global <- function() {
    paths <- file.path(root,"Result_ieQTL_clinical_status","offset","module_global_BH.csv")
    existing <- paths[file.exists(paths)]
    pair_files <- list.files(pair_dir,pattern="^gene_snp_pairs_.*\\.csv$",full.names=TRUE)
    if (length(pair_files)!=14L) stop("Expected lead-pair files for 14 CD4 subsets.")
    planned_pairs <- rbindlist(lapply(pair_files,function(path) {
        z <- fread(path,select=c("gene","snp"))
        z[, `:=`(celltype=sub("^gene_snp_pairs_(.*)\\.csv$","\\1",basename(path)),
                  gene=clean(gene),snp=clean(snp))]
        z
    }))
    check_key(planned_pairs,key[1:3],"Lead pairs")
    stopifnot(nrow(planned_pairs)==6080L)
    planned <- planned_pairs[,.(Phenotype=mods),by=key[1:3]]
    stopifnot(nrow(planned)==expected_n)

    if (length(existing)>0L) {
        message("Using complete discovery table: ",existing[1])
        h <- fread(existing[1])
        if (!"lrt_pval" %in% names(h) && "p_GM" %in% names(h)) setnames(h,"p_GM","lrt_pval")
        if (!"FDR_global" %in% names(h) && "FDR_GM_global" %in% names(h)) setnames(h,"FDR_GM_global","FDR_global")
        need(h,c(key,"lrt_pval"),"Global discovery table")
    } else {
        message("Rebuilding full table from original module results (no model fitting).")
        pieces <- list()
        for (cell in unique(planned_pairs$celltype)) for (m in mods) {
            path <- file.path(gm_dir,paste0(cell,"_",m,".csv"))
            if (!file.exists(path)) stop("Missing discovery result: ",path)
            z <- fread(path,select=c("gene","snp","Phenotype","lrt_pval"))
            if (anyNA(z$Phenotype) || any(z$Phenotype!=m)) stop("Module mismatch: ",path)
            z[, `:=`(celltype=cell,gene=clean(gene),snp=clean(snp))]
            # Original LRT was repeated on each coefficient row. Count once.
            z <- unique(z[,c(key,"lrt_pval"),with=FALSE])
            check_key(z,key,paste("Discovery result",path))
            pieces[[length(pieces)+1L]] <- z
        }
        h <- rbindlist(pieces)
    }
    for (v in key) set(h,j=v,value=clean(h[[v]]))
    check_key(h,key,"Full discovery family")
    check_p(h$lrt_pval,"Discovery")
    if (nrow(h)!=expected_n ||
        nrow(fsetdiff(planned[,..key],h[,..key])) ||
        nrow(fsetdiff(h[,..key],planned[,..key]))) stop("Full discovery family differs from the 42,560 planned tests.")
    q <- p.adjust(h$lrt_pval,method="BH",n=expected_n)
    if ("FDR_global" %in% names(h) && !isTRUE(all.equal(h$FDR_global,q,tolerance=1e-10))) {
        stop("Stored global BH values disagree with recalculation.")
    }
    h[,FDR_global:=q]
    message("All cells / all modules: ",nrow(h)," tests, ",sum(h$lrt_pval<.05,na.rm=TRUE),
            " nominal hits, ",sum(h$FDR_global<.05,na.rm=TRUE)," global FDR hits.")
    save_table(h[,c(key,"lrt_pval","FDR_global"),with=FALSE],"discovery_global_BH.csv")
    h[celltype==ct,.(gene,snp_hiv=snp,module=Phenotype,lrt_p_hiv=lrt_pval,FDR_hiv_global=FDR_global)]
}
hiv <- restore_global()
stopifnot(nrow(hiv)==637L*7L)
pair_key <- c("gene","snp_hiv","module")
check_key(hiv,pair_key,"Naive T-CCR7 discovery results")
print(hiv[,.(Tests=.N,Nominal=sum(lrt_p_hiv<.05,na.rm=TRUE),
             FDR05=sum(FDR_hiv_global<.05,na.rm=TRUE)),by=module][order(module)])

# ---- 3. Read the original CIMA comparison ----

compare_file <- file.path(cima_dir,"compare.csv")
cmp0 <- fread(compare_file)
need(cmp0,c("gene","snp.x","SNP","module","beta_hiv","lrt_p_hiv",
            "p_hiv","beta_CIMA","p_CIMA","lrt_p_CIMA"),"Original compare.csv")
cmp <- cmp0[,.(gene=clean(gene),snp_hiv=clean(snp.x),SNP=clean(SNP),module=clean(module),
                beta_hiv,p_hiv,lrt_p_hiv_original=lrt_p_hiv,beta_CIMA,p_CIMA,lrt_p_CIMA)]
check_key(cmp,pair_key,"Original CIMA matches")
check_key(cmp,c("gene","SNP","module"),"Original coordinate matches")
if (!all(cmp$module %in% mods)) stop("Unexpected CIMA module")
for (v in c("p_hiv","lrt_p_hiv_original","p_CIMA","lrt_p_CIMA")) check_p(cmp[[v]],v)
# Retain original 527 matches. The full SNP ID on the discovery side is used for FDR joining.
# Chromosome-position matching alone cannot establish the counted allele or genome build.
pos <- sub("^([0-9XY]+)_([0-9]+)_.*","chr\\1_\\2",cmp$snp_hiv)
if (!all(pos==cmp$SNP)) stop("Original SNP coordinate mismatch.")
joined <- merge(hiv,cmp,by=pair_key,all.x=TRUE,sort=FALSE)
stopifnot(nrow(joined)==nrow(hiv),sum(!is.na(joined$SNP))==nrow(cmp))
z <- joined[!is.na(SNP)]
if (!isTRUE(all.equal(z$lrt_p_hiv,z$lrt_p_hiv_original,tolerance=1e-10))) {
    stop("Original compare.csv discovery LRT differs from the original full discovery results.")
}
# A discovery FDR below 0.05 implies nominal P below 0.05, so the old targeted
# CIMA comparison can be reused for the stricter thresholds.
if (sum(hiv$lrt_p_hiv<.05,na.rm=TRUE)!=628L || nrow(cmp)!=527L) {
    warning("Current tables differ from notebook's 628 nominal / 527 matched counts. Check input version.")
}
message("CIMA original coordinate matches: ",nrow(cmp))
# Original notebook stored only significant discovery candidates, not all CIMA hypotheses.
# Missing matches remain missing at every threshold, rather than being declared non-replicated.

# ---- 4. Reproduce the original reported denominator (raw signs) ----

# The old notebook finishes at saving compare.csv. It does not display the
# actual calculation for 79/150. Audit LRT and Wald definitions explicitly.
audit <- rbindlist(lapply(c("lrt_p_CIMA","p_CIMA"),function(pcol) {
    d <- z[!is.na(lrt_p_hiv) & lrt_p_hiv<.05]
    d[, p_rep := get(pcol)]
    d <- d[is.finite(p_rep) & is.finite(beta_hiv) & is.finite(beta_CIMA)]
    same <- d$beta_hiv*d$beta_CIMA>0
    direction_known <- d$beta_hiv!=0 & d$beta_CIMA!=0
    sig <- d$p_rep<cima_alpha
    data.table(CIMA_P=pcol,Nominal_discovery=sum(hiv$lrt_p_hiv<.05,na.rm=TRUE),
               Matched=nrow(z),Testable=nrow(d),CIMA_significant=sum(sig),
               Same_sign_all=sum(same),Directional_all_denominator=sum(direction_known),
               Same_sign_among_significant=sum(same&sig),
               Directional_significant_denominator=sum(sig&direction_known),
               Reproduces_79_of_150=(sum(same&sig)==79L && sum(sig&direction_known)==150L))
}))
print(audit)
save_table(audit,"original_79_150_audit.csv")

# ---- 5. Allele and module orientation ----

# Optional orientation maps must be made from the ACTUAL genotype encoding and
# original module score definition. Do not infer allele orientation from MAF
# or choose directions to make effects agree. Sign 1 means same direction,
# sign -1 means reverse direction. Leave uncertain matches as NA.
allele_map_file <- file.path(cima_dir,"allele_orientation.csv")
module_map_file <- file.path(cima_dir,"module_orientation.csv")
allele_template <- unique(cmp[,.(snp_hiv,SNP,allele_sign=NA_integer_)])
module_template <- data.table(module=mods,module_sign=NA_integer_)
save_table(allele_template,"allele_orientation_template.csv")
save_table(module_template,"module_orientation_template.csv")

orientation_available <- file.exists(allele_map_file) && file.exists(module_map_file)
joined[, `:=`(beta_CIMA_raw=beta_CIMA,allele_sign=NA_integer_,module_sign=NA_integer_)]
if (orientation_available) {
    av <- fread(allele_map_file)
    mv <- fread(module_map_file)
    check_key(av,c("snp_hiv","SNP"),"Allele orientation")
    check_key(mv,"module","Module orientation")
    need(av,"allele_sign","Allele orientation")
    need(mv,"module_sign","Module orientation")
    if (!all(is.na(av$allele_sign)|av$allele_sign%in%c(-1,1)) ||
        !all(is.na(mv$module_sign)|mv$module_sign%in%c(-1,1))) stop("Orientation signs must be -1, 1 or NA")
    joined[av,on=.(snp_hiv,SNP),allele_sign:=i.allele_sign]
    joined[mv,on=.(module),module_sign:=i.module_sign]
    joined[,beta_CIMA_aligned:=beta_CIMA_raw*allele_sign*module_sign]
    message("Both orientation maps supplied: ",sum(is.finite(joined$beta_CIMA_aligned))," aligned effects.")
} else {
    joined[,beta_CIMA_aligned:=NA_real_]
    message("Orientation maps not supplied. Raw-sign outputs are PROVISIONAL for audit only.")
}
# Targeted BH on the original 527 matched tests, not the whole CIMA transcriptome.
joined[, CIMA_targeted_FDR := NA_real_]
matched <- which(!is.na(joined$SNP))
if (length(matched)!=527L || any(!is.finite(joined$lrt_p_CIMA[matched]))) stop("Expected the 527 finite archived CIMA LRTs.")
joined$CIMA_targeted_FDR[matched] <- p.adjust(joined$lrt_p_CIMA[matched], method="BH", n=length(matched))
sig_fixed <- matched[joined$CIMA_targeted_FDR[matched]<0.05]
direction_ok <- sig_fixed[is.finite(joined$beta_CIMA_aligned[sig_fixed]) &
                         joined$beta_CIMA_aligned[sig_fixed]!=0 & joined$beta_hiv[sig_fixed]!=0]
same <- sum(sign(joined$beta_CIMA_aligned[direction_ok])==sign(joined$beta_hiv[direction_ok]))
save_table(data.table(Matched=length(matched), Targeted_FDR05=length(sig_fixed),
                      Direction_testable=length(direction_ok),
                      Concordant=if(length(direction_ok)) same else NA_integer_),
           "CIMA_targeted_BH_summary.csv")
save_table(joined,"matched_discovery_CIMA_all.csv")

# ---- 6. Threshold sensitivity ----

cuts <- data.table(
    Label=c("P < 0.05","P < 0.01","P < 0.001","P < 0.0001","FDR < 0.05","FDR < 0.01"),
    Field=c(rep("lrt_p_hiv",4),rep("FDR_hiv_global",2)),
    Cutoff=c(.05,.01,.001,.0001,.05,.01)
)

summarize_thresholds <- function(base,pcol,beta_col,orientation) {
    rbindlist(lapply(seq_len(nrow(cuts)),function(i) {
        f <- cuts$Field[i]
        th <- cuts$Cutoff[i]
        d <- base[is.finite(get(f)) & get(f)<th]
        n_match <- sum(!is.na(d$SNP))
        # A coordinate match with finite estimates and a finite replication P
        # is a testable result under the original matching procedure.
        v <- d[!is.na(SNP) & is.finite(get(pcol)) &
                   is.finite(beta_hiv) & is.finite(beta_CIMA_raw)]
        sig <- v[[pcol]]<cima_alpha
        w <- is.finite(v[[beta_col]]) & v[[beta_col]]!=0 & v$beta_hiv!=0
        same <- rep(FALSE,nrow(v))
        same[w] <- sign(v$beta_hiv[w])==sign(v[[beta_col]][w])
        data.table(Threshold=cuts$Label[i],Discovery_field=f,Discovery_cutoff=th,
                   CIMA_P=pcol,Orientation=orientation,
                   Discovery=nrow(d),Matched=n_match,Testable=nrow(v),
                   CIMA_significant=sum(sig),
                   Nominal_replication_rate=ratio(sum(sig),nrow(v)),
                   Direction_testable=sum(w),Concordant=sum(same),
                   Concordance_all=ratio(sum(same),sum(w)),
                   Direction_testable_significant=sum(w&sig),
                   Concordant_significant=sum(same&sig),
                   Concordance_significant=ratio(sum(same&sig),sum(w&sig)),
                   Same_direction_replication_rate=ratio(sum(same&sig),sum(w)))
    }))
}

# Primary revised comparison uses the LRT P in BOTH cohorts.
# The Wald version reproduces/checks the historical definition separately.
# With no orientation maps, do not present the raw-sign results as verified.
summaries <- list()
for (scope in c("all7","INR4")) {
    base <- if (scope=="INR4") joined[module%in%focus] else joined
    for (pv in c("lrt_p_CIMA","p_CIMA")) {
        raw <- summarize_thresholds(base,pv,"beta_CIMA_raw","raw_unverified")
        raw[,Scope:=scope]
        summaries[[length(summaries)+1L]] <- raw
        if (orientation_available) {
            al <- summarize_thresholds(base,pv,"beta_CIMA_aligned","aligned")
            al[,Scope:=scope]
            summaries[[length(summaries)+1L]] <- al
        }
    }
}
out <- rbindlist(summaries)
save_table(out,"CIMA_threshold_summary_all.csv")
if (!orientation_available || anyNA(joined$beta_CIMA_aligned[matched]))
    stop("Directional results are not release-ready: supply verified allele and module orientation maps. Diagnostic tables and fixed-family BH were saved.")
orientation_mode <- "aligned"
main <- out[CIMA_P=="lrt_p_CIMA" & Orientation==orientation_mode]
# Explicitly output the full seven-module and disease-prioritized analyses.
save_table(main[Scope=="all7"],"CIMA_threshold_summary_all7.csv")
save_table(main[Scope=="INR4"],"CIMA_threshold_summary_INR4.csv")
print(main[Scope=="all7",.(Threshold,Discovery,Matched,Testable,CIMA_significant,
                           Concordant_significant,Nominal_replication_rate,Concordance_significant,
                           Same_direction_replication_rate,Concordance_all)])

# ---- 7. Visualization ----

# Use counts on the bars. The direction denominator is all nonzero aligned (or
# provisionally raw) effects among nominally significant CIMA associations.
plot_data <- main[Scope=="all7"]
plot_long <- rbindlist(list(
    plot_data[,.(Threshold,Metric="CIMA nominal significance",Rate=Nominal_replication_rate,
                  count=sprintf("%d/%d",CIMA_significant,Testable))],
    plot_data[,.(Threshold,Metric="Directional concordance\namong CIMA-significant",Rate=Concordance_significant,
                  count=sprintf("%d/%d",Concordant_significant,Direction_testable_significant))],
    plot_data[,.(Threshold,Metric="Same-direction nominal replication",Rate=Same_direction_replication_rate,
                  count=sprintf("%d/%d",Concordant_significant,Direction_testable))]
))
plot_long[,Threshold:=factor(Threshold,levels=cuts$Label)]
plot_long[,Metric:=factor(Metric,levels=c("CIMA nominal significance",
     "Directional concordance\namong CIMA-significant","Same-direction nominal replication"))]
ref <- data.table(Metric=factor("Directional concordance\namong CIMA-significant",levels=levels(plot_long$Metric)),ref=.5)
labels <- copy(plot_long)
labels[,y:=ifelse(is.na(Rate),.025,pmin(Rate+.035,1.06))]
labels[is.na(Rate),count:="NA"]
p <- ggplot(plot_long,aes(x=Threshold,y=Rate)) +
    geom_hline(data=ref,aes(yintercept=ref),linetype=2,colour="grey50") +
    geom_col(width=.65,fill="#438C9B",na.rm=TRUE) +
    geom_text(data=labels,aes(y=y,label=count),size=3.0,na.rm=TRUE) +
    facet_wrap(~Metric,nrow=1) +
    scale_y_continuous(limits=c(0,1.12),breaks=seq(0,1,.25),labels=function(x) paste0(100*x,"%"),
                       expand=expansion(mult=c(0,.01))) +
    labs(x=NULL,y="Proportion",
         title="CIMA replication across discovery significance thresholds",
         subtitle=if (orientation_available) "Allele and module orientation maps applied" else
                   "Provisional: effect direction has not been harmonized") +
    theme_classic(base_size=11) +
    theme(axis.text.x=element_text(angle=45,hjust=1),
          strip.background=element_blank(),strip.text=element_text(size=9),
          plot.subtitle=element_text(size=9),plot.title=element_text(size=12),
          panel.spacing=grid::unit(1,"lines"))
ggsave(file.path(out_dir,"CIMA_threshold_sensitivity.pdf"),p,width=11,height=4.1)
print(p)
writeLines(capture.output(sessionInfo()),file.path(out_dir,"sessionInfo.txt"))
message("Saved results to: ",out_dir)
