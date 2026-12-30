# Three-column forest plot for clinical status-dependent ieQTLs
# Standalone script; does not rerun ieQTL calling.
# Default: create both the complete 16-test figure and the six examples.
# Required packages: data.table, dplyr, ggplot2, patchwork
suppressPackageStartupMessages({
  library(data.table)
  library(dplyr)
  library(ggplot2)
  library(patchwork)
})

# ==================== 1. Settings ====================
root <- Sys.getenv("HIV_ROOT",
  ".")
qtl_dir <- Sys.getenv("IEQTL_RESULT_DIR",
  file.path(root, "Result_ieQTL_clinical_status", "offset"))
infile <- file.path(qtl_dir, "clinical_status_all.csv")
out_dir <- Sys.getenv("IEQTL_FIG_DIR", file.path(root, "Extended_Data_Fig7"))
dir.create(out_dir, recursive=TRUE, showWarnings=FALSE)

font <- Sys.getenv("IEQTL_FIG_FONT", "Arial")
mode <- Sys.getenv("IEQTL_FOREST_MODE", "both") # both | all | examples
stopifnot(mode %in% c("both", "all", "examples"))
# Keep real IR/INR 95% CIs by default; set to "0" for points only.
show_group_ci <- Sys.getenv("IEQTL_SHOW_GROUP_CI", "1") == "1"
# SNP IDs are always retained in the source data.
# Set "1" to add them as a third line under each gene on the figure.
show_snp <- Sys.getenv("IEQTL_FOREST_SHOW_SNP", "0") == "1"
group_colors <- c(IRs="#DCA446", INRs="#A43F46")
sign_colors <- c(Positive="#A43F46", Negative="#477891")

celltypes <- c("CD4_Naive_T-CCR7","CD4_Naive_T-SOX4","CD4_Tcm-CXCR5",
  "CD4_Tcm-GPR183","CD4_Tcm-IFIT3","CD4_Tcm-SOX4","CD4_Tem-CCR7neg",
  "CD4_Tfh_like-CXCR5","CD4_Th-TNFRSF11A","CD4_Th1-GZMK",
  "CD4_Th17-RORC","CD4_Th22-CCR10","CD4_Treg-FCRL3","CD4_Treg-FOXP3")
ct_labels <- setNames(c("Naive T–CCR7","Naive T–SOX4","Tcm–CXCR5",
  "Tcm–GPR183","Tcm–IFIT3","Tcm–SOX4","Tem–CCR7neg","Tfh-like–CXCR5",
  "Th–TNFRSF11A","Th1–GZMK","Th17–RORC","Th22–CCR10",
  "Treg–FCRL3","Treg–FOXP3"),celltypes)

# ==================== 2. Read significant G x D tests ====================
gd <- as.data.frame(fread(infile, check.names=FALSE))
needed <- c("celltype","gene","snp","fit_status","lrt_pval","FDR_global",
  "beta_IR","se_IR","beta_INR","se_INR","beta_GD","se_GD","CI_low","CI_high")
stopifnot(all(needed %in% names(gd)),
          nrow(gd)==6080L,
          !anyDuplicated(gd[c("celltype","gene","snp")]))
gd$valid <- !is.na(gd$fit_status) & gd$fit_status=="ok" & is.finite(gd$lrt_pval)
p <- ifelse(gd$valid,gd$lrt_pval,NA_real_)
# Preserve the original planned-test denominator, including failed fits.
stopifnot(isTRUE(all.equal(p.adjust(p, method="BH", n=nrow(gd)),
                           gd$FDR_global, tolerance=1e-8)))
sig <- gd %>%
  filter(valid, !is.na(FDR_global), FDR_global < 0.05) %>%
  mutate(celltype_label=unname(ct_labels[celltype]),
         celltype_order=match(celltype,celltypes),
         IR_low=beta_IR-1.96*se_IR,
         IR_high=beta_IR+1.96*se_IR,
         INR_low=beta_INR-1.96*se_INR,
         INR_high=beta_INR+1.96*se_INR,
         Sign=if_else(beta_GD>0,"Positive","Negative")) %>%
  arrange(celltype_order,FDR_global,gene,snp)
stopifnot(nrow(sig)==16L, all(!is.na(sig$celltype_label)),
          all(is.finite(as.matrix(sig[,c("beta_IR","se_IR","beta_INR","se_INR",
                                        "beta_GD","se_GD","CI_low","CI_high")]))),
          all(sig$se_IR>0),all(sig$se_INR>0),all(sig$se_GD>0),
          all(abs(sig$beta_INR-sig$beta_IR-sig$beta_GD)<1e-7),
          all(abs(sig$CI_low-(sig$beta_GD-1.96*sig$se_GD))<1e-7),
          all(abs(sig$CI_high-(sig$beta_GD+1.96*sig$se_GD))<1e-7))

# Six representative results shown in the reference layout, in the same order.
example_keys <- data.frame(
  gene=c("CDIPT","ITGAL","SLC44A2","RUNX3","DIP2B","FGL2"),
  celltype=c(rep("CD4_Naive_T-CCR7",3),"CD4_Tem-CCR7neg",
             "CD4_Tfh_like-CXCR5","CD4_Th22-CCR10"),
  snp=c("16_30316596_C_[T]","16_30316596_C_[T]","19_9996927_G_[A]",
        "1_24940230_A_[G]","12_51125867_G_[A]","7_77199958_A_[G]"),
  example_order=1:6
)
examples <- inner_join(example_keys,sig,by=c("gene","celltype","snp")) %>%
  arrange(example_order)
stopifnot(nrow(examples)==6L)

# ==================== 3. Plot style ====================
theme_forest <- theme_classic(base_size=10, base_family=font) +
  theme(
    plot.title=element_text(face="bold",size=12,hjust=.5,margin=margin(b=9)),
    axis.text.x=element_text(size=9,colour="#333333"),
    axis.title.x=element_text(size=10,margin=margin(t=6)),
    axis.title.y=element_blank(),
    axis.text.y=element_blank(),
    axis.ticks.y=element_blank(),
    axis.line.y=element_blank(),
    axis.line.x=element_line(colour="#555555",linewidth=.45),
    axis.ticks.x=element_line(colour="#555555",linewidth=.35),
    panel.grid=element_blank(),
    legend.title=element_blank(),
    legend.text=element_text(size=10),
    plot.margin=margin(5,6,5,6)
  )
common_y <- function(n) scale_y_continuous(
  limits=c(.5,n+.5), breaks=seq_len(n), expand=expansion(mult=0))

# ==================== 4. Build the aligned three-column plot ====================
make_forest <- function(d, suffix) {
  n <- nrow(d)
  d <- d %>% mutate(y=rev(seq_len(n)))
  # Every row has the same center in all three panels.
  # Genotype coefficients are slightly separated vertically to avoid overlap.
  group_data <- bind_rows(
    d %>% transmute(gene,celltype,snp,group="IRs",y=y+.14,
                    beta=beta_IR,lower=IR_low,upper=IR_high),
    d %>% transmute(gene,celltype,snp,group="INRs",y=y-.14,
                    beta=beta_INR,lower=INR_low,upper=INR_high)
  ) %>% mutate(group=factor(group,levels=c("IRs","INRs")))

  # Left: gene and cell population, optional SNP ID.
  p_label <- ggplot(d,aes(y=y)) +
    geom_hline(yintercept=d$y,colour="#E7E7E7",linewidth=.33) +
    geom_text(aes(x=.02,y=y+if(show_snp) .24 else .14,label=gene),
              hjust=0,fontface="italic",family=font,size=3.45,
              colour="#222222") +
    geom_text(aes(x=.02,y=y-if(show_snp) .015 else .16,label=celltype_label),
              hjust=0,family=font,size=2.8,colour="#555555") +
    common_y(n) +
    scale_x_continuous(limits=c(0,1),expand=expansion(mult=0)) +
    labs(title="Gene / Cell type") +
    theme_void(base_family=font) +
    theme(plot.title=element_text(face="bold",size=12,hjust=.5,
                                  margin=margin(b=9)),
          plot.margin=margin(5,0,5,6))
  if (show_snp) {
    p_label <- p_label +
      geom_text(aes(x=.02,y=y-.25,label=snp),
                hjust=0,family=font,size=2.45,colour="#777777")
  }

  # Middle: IR and INR genotype coefficients from the same joint model.
  p_geno <- ggplot(group_data,aes(beta,y,colour=group)) +
    geom_hline(yintercept=d$y,colour="#E7E7E7",linewidth=.33) +
    geom_vline(xintercept=0,colour="#999999",linetype="dashed",linewidth=.45)
  if(show_group_ci) {
    p_geno <- p_geno +
      geom_segment(aes(x=lower,xend=upper,yend=y),
                   linewidth=.62,show.legend=FALSE)
  }
  p_geno <- p_geno +
    geom_point(size=2.7) +
    scale_colour_manual(values=group_colors,breaks=c("IRs","INRs")) +
    common_y(n) +
    scale_x_continuous(expand=expansion(mult=c(.07,.09))) +
    labs(title="Genotype effects",x=expression(beta[genotype]),y=NULL) +
    theme_forest

  # Right: the formal G x D interaction estimate (INR minus IR).
  # Color encodes signed coefficient, not increase/decrease in magnitude.
  p_inter <- ggplot(d,aes(beta_GD,y,colour=Sign)) +
    geom_hline(yintercept=d$y,colour="#E7E7E7",linewidth=.33) +
    geom_vline(xintercept=0,colour="#999999",linetype="dashed",linewidth=.45) +
    geom_segment(aes(x=CI_low,xend=CI_high,yend=y),linewidth=.75) +
    geom_point(size=2.7) +
    scale_colour_manual(values=sign_colors,guide="none") +
    common_y(n) +
    scale_x_continuous(limits=c(-max(abs(c(d$CI_low,d$CI_high)))*1.10,
                               max(abs(c(d$CI_low,d$CI_high)))*1.10),
                       expand=expansion(mult=0)) +
    labs(title="Interaction effects",x=expression(beta["interaction (G × D)"]),
         y=NULL) +
    theme_forest

  # Patchwork aligns the actual panels, so the three y coordinates match.
  combined <- (p_label | p_geno | p_inter) +
    plot_layout(widths=c(if(show_snp) 2.9 else 2.45,3.6,3.2),
                guides="collect")
  combined <- combined & theme(legend.position="bottom")
  height <- max(3.2,1.45+n*if(show_snp) .48 else .37)
  stem <- paste0("ED7c_combined_forest_",suffix)
  ggsave(file.path(out_dir,paste0(stem,".pdf")),combined,
         device=grDevices::cairo_pdf,width=10.3,height=height,units="in")
  ggsave(file.path(out_dir,paste0(stem,".png")),combined,
         dpi=300,width=10.3,height=height,units="in",bg="white")
  # The source data contain SNP IDs, LRT P and FDR, donor genotype counts if
  # available, and all point estimates / exact plotted interval endpoints.
  fwrite(d,file.path(out_dir,paste0(stem,"_source_data.csv")))
  fwrite(group_data,file.path(out_dir,paste0(stem,"_group_effects.csv")))
  combined
}

# ==================== 5. Output ====================
if(mode %in% c("both","all")) {
  p_all <- make_forest(sig,"all16")
  if(interactive()) print(p_all)
}
if(mode %in% c("both","examples")) {
  p_examples <- make_forest(examples,"examples6")
  if(interactive()) print(p_examples)
}
message("Done: ", out_dir)
