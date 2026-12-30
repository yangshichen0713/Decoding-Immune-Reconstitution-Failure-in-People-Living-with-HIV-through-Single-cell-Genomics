# Extended Data Fig. 7a: multiple testing.
# Standalone: Rscript 04_multiple_testing.R
# No new ieQTL calling; BH is recalculated from all original LRT P values.
suppressPackageStartupMessages({
  library(data.table)
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(grid)
})

root <- Sys.getenv("HIV_ROOT",
  ".")
qtl_dir <- Sys.getenv("IEQTL_RESULT_DIR", file.path(root,"Result_ieQTL_clinical_status","offset"))
out <- file.path(root,"Extended_Data_Fig7")
dir.create(out,recursive=TRUE,showWarnings=FALSE)
font <- Sys.getenv("IEQTL_FIG_FONT","Arial")
focus <- c("M1","M2","M5","M6")
allmods <- paste0("M",1:7)
categories <- c("Module-dependent","Clinical status-dependent")
cols <- c("Module-dependent"="#527D96","Clinical status-dependent"="#A43F46")
blue <- c("#E2EDF2","#BCD4DE","#7DA7BA","#3A7695","#194B65")

celltypes <- c("CD4_Naive_T-CCR7","CD4_Naive_T-SOX4","CD4_Tcm-CXCR5","CD4_Tcm-GPR183",
  "CD4_Tcm-IFIT3","CD4_Tcm-SOX4","CD4_Tem-CCR7neg","CD4_Tfh_like-CXCR5",
  "CD4_Th-TNFRSF11A","CD4_Th1-GZMK","CD4_Th17-RORC","CD4_Th22-CCR10","CD4_Treg-FCRL3","CD4_Treg-FOXP3")
ct_labels <- setNames(c("Naive T–CCR7","Naive T–SOX4","Tcm–CXCR5","Tcm–GPR183","Tcm–IFIT3",
  "Tcm–SOX4","Tem–CCR7neg","Tfh-like–CXCR5","Th–TNFRSF11A","Th1–GZMK","Th17–RORC",
  "Th22–CCR10","Treg–FCRL3","Treg–FOXP3"),celltypes)
read_df <- function(path) as.data.frame(fread(path,check.names=FALSE))
need <- function(d,cols,name) {
  if(!all(cols %in% names(d))) stop(name,": missing ",paste(setdiff(cols,names(d)),collapse=", "))
}
save_table <- function(d,name) fwrite(d,file.path(out,paste0(name,".csv")))
theme_ng <- theme_classic(base_size=10,base_family=font) +
  theme(text=element_text(colour="black"),axis.text=element_text(colour="black",size=9),
        axis.title=element_text(size=10),plot.title=element_text(size=10,hjust=.5),
        axis.line=element_line(colour="#444444",linewidth=.4),
        axis.ticks=element_line(colour="#444444",linewidth=.35),
        legend.title=element_text(size=9),legend.text=element_text(size=8),
        plot.tag=element_text(face="bold",size=14),plot.tag.position=c(0,1),
        plot.margin=margin(7,7,7,7))
save_plot <- function(p,name,w,h) {
  ggsave(file.path(out,paste0(name,".pdf")),p,width=w,height=h,device=cairo_pdf)
}
GM <- read_df(file.path(qtl_dir,"module_global_BH.csv"))
GD <- read_df(file.path(qtl_dir,"clinical_status_all.csv"))
need(GM,c("celltype","gene","snp","Phenotype","p_GM","FDR_GM_global"),"GM")
need(GD,c("celltype","gene","snp","lrt_pval","FDR_global","fit_status","beta_IR","beta_INR"),"GD")
stopifnot(nrow(GM)==42560L,nrow(GD)==6080L,
  setequal(celltypes,unique(GM$celltype)),setequal(celltypes,unique(GD$celltype)),
  !anyDuplicated(GM[c("celltype","gene","snp","Phenotype")]),
  !anyDuplicated(GD[c("celltype","gene","snp")]))
# 1. Multiple-testing correction.
# G x M and G x D are distinct prespecified hypothesis families.
# Global: all modules and cell types (GM), or all cell types (GD).
# Celltype: all seven modules within each cell type (GM), or all GD pairs
#           within each cell type (GD).
# Context: each cell type x module separately (GM only).
# Failed fits count toward the planned denominator; their FDR stays NA.
# Local FDR is a sensitivity analysis, not a replacement for global FDR.

bh <- function(p) {
  stopifnot(all(is.na(p) | (is.finite(p) & p >= 0 & p <= 1)))
  p.adjust(p, method = "BH", n = length(p))
}
gm <- GM %>%
  mutate(valid = is.finite(p_GM),
         p = if_else(valid, p_GM, NA_real_),
         Global_FDR = bh(p)) %>%
  group_by(celltype) %>%
  mutate(Celltype_FDR = bh(p)) %>%
  group_by(celltype, Phenotype) %>%
  mutate(Context_FDR = bh(p)) %>%
  ungroup()
gd <- GD %>%
  mutate(valid = coalesce(fit_status == "ok", FALSE) & is.finite(lrt_pval),
         p = if_else(valid, lrt_pval, NA_real_),
         Global_FDR = bh(p)) %>%
  group_by(celltype) %>%
  mutate(Celltype_FDR = bh(p)) %>%
  ungroup() %>%
  mutate(Context_FDR = NA_real_) # GD context and celltype would be identical

# Verify that the recalculated global FDR matches the previous full analysis.
stopifnot(
  isTRUE(all.equal(gm$Global_FDR, GM$FDR_GM_global, tolerance=1e-8)),
  isTRUE(all.equal(gd$Global_FDR, GD$FDR_global, tolerance=1e-8)),
  setequal(unique(gm$Phenotype), allmods),
  sum(gm$Global_FDR < .05, na.rm=TRUE) == 332L,
  sum(gm$Global_FDR < .05 & gm$Phenotype %in% focus, na.rm=TRUE) == 202L,
  sum(gd$Global_FDR < .05, na.rm=TRUE) == 16L,
  sum(gd$valid) == 5738L
)

all_tests <- bind_rows(
  gm %>% transmute(Category=categories[1],celltype,gene,snp,Phenotype,
                   valid,p,Global_FDR,Celltype_FDR,Context_FDR),
  gd %>% transmute(Category=categories[2],celltype,gene,snp,
                   Phenotype="Clinical status",
                   valid,p,Global_FDR,Celltype_FDR,Context_FDR)
) %>% mutate(
  Category=factor(Category,levels=categories),
  celltype=factor(celltype,levels=celltypes),
  Phenotype=factor(Phenotype,levels=c(allmods,"Clinical status"))
)
save_table(all_tests,"ED7a_all_tests_BH")

# 2. Summarise counts of interaction tests (not unique ieGenes).
#    Context FDR is not applicable to clinical-status tests.
summarise_counts <- function(d, group_cols) {
  d %>% group_by(across(all_of(group_cols))) %>%
    summarise(
      Planned=n(),
      Valid=sum(valid),
      Nominal=sum(p < .05, na.rm=TRUE),
      Context_FDR=if (all(is.na(Context_FDR))) NA_integer_ else
        sum(Context_FDR < .05, na.rm=TRUE),
      Celltype_FDR=sum(Celltype_FDR < .05, na.rm=TRUE),
      Global_FDR=sum(Global_FDR < .05, na.rm=TRUE),
      .groups="drop"
    )
}
by_family <- summarise_counts(all_tests, "Category")
by_module <- summarise_counts(filter(all_tests, Category==categories[1]),
                             "Phenotype")
by_celltype <- summarise_counts(all_tests, c("Category","celltype"))
by_context <- summarise_counts(filter(all_tests, Category==categories[1]),
                              c("celltype","Phenotype"))

save_table(by_family,"ED7a_multiple_testing_overall")
save_table(by_module,"ED7a_multiple_testing_by_module")
save_table(by_celltype,"ED7a_multiple_testing_by_celltype")
save_table(by_context,"ED7a_multiple_testing_by_context")
print(by_family)

# 3. Shared plot settings.
threshold_order <- c("Nominal","Context_FDR","Celltype_FDR","Global_FDR")
threshold_labels <- c(
  Nominal="Nominal P < 0.05",
  Context_FDR="Context FDR < 0.05",
  Celltype_FDR="Celltype FDR < 0.05",
  Global_FDR="Global FDR < 0.05"
)
threshold_colors <- c(
  Nominal="#C4CCD0", Context_FDR="#9ABFCC",
  Celltype_FDR="#648FA5", Global_FDR="#254F67"
)
long_counts <- function(d) {
  d %>% pivot_longer(all_of(threshold_order),names_to="Threshold",
                     values_to="Count") %>%
    filter(!is.na(Count)) %>%
    mutate(Threshold=factor(Threshold,levels=threshold_order),
           Correction=factor(if_else(Threshold=="Nominal","Nominal","BH-adjusted"),
                             levels=c("Nominal","BH-adjusted")))
}
bar_scale <- function() {
  scale_fill_manual(values=threshold_colors,breaks=threshold_order,
                    labels=threshold_labels,name=NULL)
}

# 4. Overall counts, separately for the two hypothesis families.
# Nominal and FDR are displayed on separate y scales for legibility.
a_overall <- long_counts(by_family)
p_overall <- ggplot(a_overall,aes(Threshold,Count,fill=Threshold)) +
  geom_col(width=.68) +
  geom_text(aes(label=Count),vjust=-.35,size=3,family=font) +
  facet_wrap(vars(Correction,Category),nrow=2,scales="free") +
  bar_scale() +
  scale_x_discrete(labels=c(Nominal="Nominal",Context_FDR="Context",
    Celltype_FDR="Celltype",Global_FDR="Global")) +
  scale_y_continuous(expand=expansion(mult=c(0,.22))) +
  labs(x=NULL,y="No. of significant interaction tests") +
  theme_ng + theme(legend.position="none",
    axis.text.x=element_text(angle=35,hjust=1),
    strip.background=element_rect(fill="#EDEDED",colour=NA),
    strip.text=element_text(size=9))
save_plot(p_overall,"ED7a_multiple_testing_overall",7.2,4.6)

# 5. Module-level breakdown: all seven modules, all correction scopes.
#    Counts are sums over the fourteen cell types.
p_module <- ggplot(long_counts(by_module),
                  aes(Phenotype,Count,fill=Threshold)) +
  geom_col(position=position_dodge(.8),width=.72) +
  geom_text(aes(label=Count),position=position_dodge(.8),
            vjust=-.35,size=2.65,family=font) +
  facet_grid(Correction~.,scales="free_y") +
  bar_scale() +
  scale_y_continuous(expand=expansion(mult=c(0,.20))) +
  labs(x=NULL,y="No. of significant interaction tests",
       title="Module-dependent ieQTLs") +
  theme_ng+theme(legend.position="top",legend.box="vertical",
    strip.background=element_rect(fill="#EDEDED",colour=NA),
    strip.text=element_text(size=9))
save_plot(p_module,"ED7a_multiple_testing_by_module",7.2,4.6)

# 6. Celltype-level breakdown.
#    Within each cell type, celltype BH controls FDR across all its tests.
#    For GM it includes seven modules; for GD it includes all gene-SNP pairs.
#    Nominal and BH counts use separate x scales.
plot_celltypes <- function(category) {
  d <- by_celltype %>% filter(Category==category) %>% long_counts()
  # Use explicit vertical offsets to align horizontal bars and their
  # labels consistently, even in cells with zero discoveries.
  offsets <- if (category==categories[1])
    c(Nominal=0,Context_FDR=.26,Celltype_FDR=0,Global_FDR=-.26) else
    c(Nominal=0,Celltype_FDR=.16,Global_FDR=-.16)
  d <- d %>% mutate(y=match(as.character(celltype),rev(celltypes)) +
                       unname(offsets[as.character(Threshold)]))
  ggplot(d,aes(Count,y,fill=Threshold)) +
    geom_col(orientation="y",position="identity",width=.24) +
    geom_text(aes(label=Count),hjust=-.16,size=2.5,family=font) +
    facet_grid(.~Correction,scales="free_x") +
    scale_y_continuous(breaks=seq_along(celltypes),
      labels=unname(ct_labels[rev(celltypes)]),
      limits=c(.5,length(celltypes)+.5),expand=expansion(add=0)) +
    scale_x_continuous(expand=expansion(mult=c(0,.18))) +
    bar_scale() +
    labs(x="No. of significant interaction tests",y=NULL,title=category) +
    theme_ng+theme(legend.position="top",legend.box="vertical",
      strip.background=element_rect(fill="#EDEDED",colour=NA),
      strip.text=element_text(size=9))
}
p_celltype_GM <- plot_celltypes(categories[1])
p_celltype_GD <- plot_celltypes(categories[2])
save_plot(p_celltype_GM,"ED7a_multiple_testing_by_celltype_GM",7.8,6)
save_plot(p_celltype_GD,"ED7a_multiple_testing_by_celltype_GD",7.8,5.4)

# 7. Context-level heatmaps, one PDF for each correction criterion.
#    The three BH heatmaps share a single color scale for fair comparison.
#    Nominal uses its own range (much larger counts).
heat_data <- long_counts(by_context)
fdr_max <- max(heat_data$Count[heat_data$Threshold!="Nominal"],1)
nominal_max <- max(heat_data$Count[heat_data$Threshold=="Nominal"],1)
plot_context <- function(criterion) {
  d <- heat_data %>% filter(Threshold==criterion)
  max_count <- if (criterion=="Nominal") nominal_max else fdr_max
  ggplot(d,aes(Phenotype,celltype,fill=Count)) +
    geom_tile(colour="white",linewidth=.6) +
    geom_text(aes(label=Count,colour=Count > max_count*.57),
              family=font,size=3) +
    scale_colour_manual(values=c("FALSE"="#25313A","TRUE"="white"),
                        guide="none") +
    scale_fill_gradientn(colours=c("#F7FAFB",blue),limits=c(0,max_count),
                         name="No. of ieQTLs") +
    scale_x_discrete(limits=allmods,position="top",drop=FALSE,
                     expand=expansion(add=0)) +
    scale_y_discrete(limits=rev(celltypes),labels=ct_labels,
                     drop=FALSE,expand=expansion(add=0)) +
    labs(x=NULL,y=NULL,title=unname(threshold_labels[criterion])) +
    theme_ng+theme(axis.line=element_blank(),axis.ticks=element_blank(),
      legend.position="right",axis.text.x=element_text(face="bold"),
      panel.border=element_rect(fill=NA,colour="#858585",linewidth=.35))
}
p_heatmaps <- setNames(lapply(threshold_order,plot_context),threshold_order)
for (nm in threshold_order) {
  save_plot(p_heatmaps[[nm]],paste0("ED7a_context_heatmap_",nm),5.7,5.1)
}

# Keep a single entry point for notebook users. Existing Fig. 7a output
# is replaced by the expanded module-level plot; other PDFs are separate.
p_a <- p_module
save_plot(p_a,"ED7a_multiple_testing",7.2,4.6)

if (interactive()) {
  print(p_overall)
  print(p_module)
  print(p_celltype_GM)
  print(p_celltype_GD)
  for (p_heat in p_heatmaps) print(p_heat)
}
message("Finished panel a: ",out)
