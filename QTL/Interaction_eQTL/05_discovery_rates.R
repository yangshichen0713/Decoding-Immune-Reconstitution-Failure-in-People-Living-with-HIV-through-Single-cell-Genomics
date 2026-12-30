# Extended Data Fig. 7b: discovery rates.
# Standalone: Rscript 05_discovery_rates.R
# No new ieQTL calling; global BH tables are reused.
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

# B. Discovery fraction of planned tests, not a measure of true prevalence.
# All seven modules shown in A; B prioritizes the four INR-associated modules.
b_data <- bind_rows(
  gm4 %>% group_by(celltype) %>% summarise(planned=n(),valid=sum(valid),
       nominal=sum(nominal),significant=sum(significant),.groups="drop") %>%
       mutate(Category=categories[1]),
  gd %>% group_by(celltype) %>% summarise(planned=n(),valid=sum(valid),
       nominal=sum(nominal),significant=sum(significant),.groups="drop") %>%
       mutate(Category=categories[2])
) %>% mutate(pct_planned=100*significant/planned,
             pct_valid=if_else(valid>0,100*significant/valid,NA_real_),
             count_label=paste0(significant,"/",planned),
             celltype=factor(celltype,levels=rev(celltypes)),
             Category=factor(Category,levels=categories))
save_table(b_data,"ED7b_discovery_rates")
p_b <- ggplot(b_data,aes(pct_planned,celltype,fill=Category))+
  geom_col(width=.64)+
  geom_text(aes(label=count_label),hjust=-.10,size=2.55,family=font)+
  facet_grid(.~Category)+
  scale_fill_manual(values=cols)+
  scale_y_discrete(labels=ct_labels,drop=FALSE)+
  scale_x_continuous(expand=expansion(mult=c(0,.35)))+
  labs(x="Significant / planned tests (%)",y=NULL,tag="b")+
  theme_ng+theme(legend.position="none",axis.line.y=element_blank(),
       strip.background=element_rect(fill="#D3D3D3",colour="#444444",linewidth=.4),
       strip.text=element_text(size=9),
       panel.grid.major.y=element_line(colour="#EEEEEE",linewidth=.25))
save_plot(p_b,"ED7b_discovery_rates",7.3,4.9)


if (interactive() && !is.null(p_b)) print(p_b)
message("Finished panel b: ",out)
