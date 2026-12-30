# Extended Data Fig. 7d: shared ieGenes.
# Standalone: Rscript 06_shared_iegenes.R
# No new ieQTL calling; global BH tables are reused.
suppressPackageStartupMessages({
  library(data.table)
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(patchwork)
  library(grid)
})

root <- Sys.getenv("HIV_ROOT",
  ".")
qtl_dir <- Sys.getenv("IEQTL_RESULT_DIR", file.path(root,"Result_ieQTL_clinical_status","offset"))
ereg_dir <- file.path(root,"Result_ieQTL_eRegulon")
scenic_dir <- Sys.getenv("SCENIC_DIR",
  "")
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
major_levels <- c("CD4 Tn","CD4 Tm","CD4 Th","CD4 Treg")
major_map <- setNames(rep(major_levels,c(2,5,5,2)),celltypes)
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
gm <- GM %>%
  mutate(valid=is.finite(p_GM),nominal=valid & p_GM<.05,
         significant=valid & !is.na(FDR_GM_global) & FDR_GM_global<.05)
gd <- GD %>%
  mutate(valid=fit_status=="ok" & is.finite(lrt_pval),
         nominal=valid & lrt_pval<.05,
         significant=valid & !is.na(FDR_global) & FDR_global<.05)
gm4 <- gm %>% filter(Phenotype %in% focus)
stopifnot(sum(gm$significant)==332L,sum(gm4$significant)==202L,sum(gd$significant)==16L,
          sum(gd$valid)==5738L)

# D. Gene-level sharing across four broad CD4 groups; same 152-gene universe as Fig.4g.
# These are descriptive overlaps, not independent replications or specificity tests.
genes <- bind_rows(
  gm4 %>% filter(significant) %>% transmute(celltype,gene,Category=categories[1]),
  gd %>% filter(significant) %>% transmute(celltype,gene,Category=categories[2])
) %>% distinct()
stopifnot(n_distinct(genes$gene)==152)
membership <- genes %>% mutate(major=unname(major_map[celltype])) %>%
  distinct(gene,major)
stopifnot(!anyNA(membership$major))
presence <- expand_grid(gene=sort(unique(membership$gene)),major=major_levels) %>%
  left_join(mutate(membership,present=TRUE),by=c("gene","major")) %>%
  mutate(present=coalesce(present,FALSE),major=factor(major,levels=major_levels)) %>%
  arrange(gene,major)
patterns <- presence %>% group_by(gene) %>%
  summarise(pattern=paste(as.integer(present),collapse=""),.groups="drop")
intersections <- patterns %>% count(pattern,name="n_genes") %>%
  arrange(desc(n_genes),pattern) %>% mutate(idx=row_number())
inter_genes <- left_join(patterns,intersections,by="pattern")
set_sizes <- membership %>% count(major,name="n_genes")
matrix_d <- left_join(presence,inter_genes,by="gene") %>%
  distinct(idx,pattern,major,present) %>%
  mutate(y=match(as.character(major),rev(major_levels)))
segments_d <- matrix_d %>% filter(present) %>% group_by(idx) %>%
  summarise(ymin=min(y),ymax=max(y),.groups="drop")
stopifnot(sum(intersections$n_genes)==152L)
save_table(membership,"ED7d_gene_membership")
save_table(inter_genes,"ED7d_intersection_gene_list")
save_table(intersections,"ED7d_intersection_counts")
save_table(set_sizes,"ED7d_set_sizes")
label_y <- paste0(rev(major_levels)," (",set_sizes$n_genes[match(rev(major_levels),set_sizes$major)],")")
p_dt <- ggplot(intersections,aes(idx,n_genes))+
  geom_col(width=.72,fill="#506D7B")+
  geom_text(aes(label=n_genes),vjust=-.3,size=3,family=font)+
  scale_x_continuous(breaks=intersections$idx,expand=expansion(add=.5))+
  scale_y_continuous(expand=expansion(mult=c(0,.12)))+
  labs(y="Intersection size",x=NULL,title="Shared ieGenes across CD4 populations",tag="d")+
  theme_ng+theme(axis.text.x=element_blank(),axis.ticks.x=element_blank(),axis.line.x=element_blank(),
       plot.margin=margin(7,7,0,7))
p_dm <- ggplot(matrix_d,aes(idx,y))+
  geom_point(colour="#DEE2E3",size=2.4)+
  geom_segment(data=segments_d,aes(x=idx,xend=idx,y=ymin,yend=ymax),inherit.aes=FALSE,
       colour="#506D7B",linewidth=.65)+
  geom_point(data=filter(matrix_d,present),colour="#506D7B",size=2.7)+
  scale_x_continuous(breaks=intersections$idx,expand=expansion(add=.5))+
  scale_y_continuous(breaks=seq_along(major_levels),labels=label_y,expand=expansion(add=.55))+
  labs(x="ieGenes (n = 152)",y=NULL)+
  theme_ng+theme(axis.line=element_blank(),axis.ticks=element_blank(),axis.text.x=element_blank(),
       plot.margin=margin(0,7,7,7))
p_d <- p_dt / p_dm + plot_layout(heights=c(2.4,1))
save_plot(p_d,"ED7d_shared_ieGenes",6.4,4.0)


if (interactive() && !is.null(p_d)) print(p_d)
message("Finished panel d: ",out)
