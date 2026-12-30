# Extended Data Fig. 7e: full regulon overlap.
# Standalone: Rscript 12_regulon_target_overlap.R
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

genes <- bind_rows(
  gm4 %>% filter(significant) %>% transmute(celltype,gene,Category=categories[1]),
  gd %>% filter(significant) %>% transmute(celltype,gene,Category=categories[2])
) %>% distinct()
stopifnot(n_distinct(genes$gene)==152)
# E. Full regulatory overlap, unlike top-15 in main Fig.4i.
# Use the complete server-produced result if present; otherwise reconstruct from
# the existing SCENIC+ target table + selected 58 signatures (no new network inference).
regs_file <- file.path(ereg_dir,"input","selected_58_eRegulons.txt")
links_file <- file.path(ereg_dir,"All152_ieGene_eRegulon_importance.csv")
p_e <- NULL
if(file.exists(regs_file) && (file.exists(links_file) || file.exists(file.path(scenic_dir,"eRegulon_direct.tsv")))){
  regs <- unique(readLines(regs_file,warn=FALSE))
  stopifnot(length(regs)==58L)
  tf_label <- setNames(sub("_direct_.*$","",regs),regs)
  if(anyDuplicated(tf_label)) tf_label <- setNames(regs,regs)
  if(file.exists(links_file)){
    links <- read_df(links_file)
    need(links,c("celltype","Category","gene","eRegulon","Importance_percentile"),"152-gene eRegulon links")
    source_keys <- distinct(links,celltype,Category,gene)
    if(nrow(anti_join(genes,source_keys,by=c("celltype","Category","gene"))) ||
       nrow(anti_join(source_keys,genes,by=c("celltype","Category","gene"))))
       stop("Existing eRegulon links are stale; regenerate All152_ieGene_eRegulon_importance.csv.")
    stopifnot(all(na.omit(links$eRegulon) %in% regs))
  } else {
    er <- read_df(file.path(scenic_dir,"eRegulon_direct.tsv"))
    need(er,c("Gene_signature_name","Gene","importance_TF2G"),"SCENIC+")
    map <- er %>% filter(Gene_signature_name %in% regs) %>%
      transmute(eRegulon=Gene_signature_name,gene=Gene,importance_TF2G) %>% distinct()
    stopifnot(setequal(unique(map$eRegulon),regs),!anyDuplicated(map[c("eRegulon","gene")]))
    map <- map %>% mutate(importance_TF2G=if_else(is.finite(importance_TF2G),importance_TF2G,NA_real_)) %>%
      group_by(eRegulon) %>% mutate(n_scored=sum(!is.na(importance_TF2G)),
        Importance_percentile=if(n_scored[1]>1) 100*(rank(importance_TF2G,ties.method="average",
          na.last="keep")-1)/(n_scored[1]-1) else NA_real_) %>% ungroup()
    links <- left_join(genes,map,by="gene",relationship="many-to-many")
  }
  save_table(links,"ED7e_all152_gene_regulon_links")
  median_safe <- function(x) if(any(is.finite(x))) median(x[is.finite(x)]) else NA_real_
  e_data <- links %>% filter(!is.na(eRegulon)) %>%
    distinct(celltype,Category,gene,eRegulon,Importance_percentile) %>%
    group_by(celltype,Category,eRegulon) %>%
    summarise(n_ieGenes=n_distinct(gene),median_percentile=median_safe(Importance_percentile),
              overlap_genes=paste(sort(unique(gene)),collapse=";"),.groups="drop")
  e_rank <- links %>% filter(!is.na(eRegulon)) %>% distinct(eRegulon,gene) %>%
    count(eRegulon,name="n_genes") %>% arrange(desc(n_genes),eRegulon)
  # Full table always includes every one of 14 x 58 x 2 categories.
  full_e <- expand_grid(celltype=celltypes,Category=categories,eRegulon=regs) %>%
    left_join(e_data,by=c("celltype","Category","eRegulon")) %>%
    mutate(n_ieGenes=coalesce(n_ieGenes,0L),TF=unname(tf_label[eRegulon]))
  save_table(full_e,"ED7e_all58_overlap_summary")
  # By default display every regulon with any overlap, not only the top 15.
  # Set IEQTL_SHOW_ALL_58=1 to include even empty columns.
  reg_order <- e_rank$eRegulon
  if(Sys.getenv("IEQTL_SHOW_ALL_58","0")=="1") reg_order <- c(reg_order,setdiff(regs,reg_order))
  if(length(reg_order)){
    e_plot <- e_data %>% mutate(celltype=factor(celltype,levels=rev(celltypes)),
      Category=factor(Category,levels=categories),x=match(eRegulon,reg_order)) %>%
      group_by(celltype,eRegulon) %>%
      mutate(x=x+(if(n_distinct(Category)>1) if_else(Category==categories[1],-.16,.16) else 0)) %>% ungroup()
    p_e <- ggplot(e_plot,aes(x,celltype))+
      geom_point(aes(size=n_ieGenes,fill=median_percentile,shape=Category,colour=Category),stroke=.5)+
      scale_shape_manual(values=c("Module-dependent"=21,"Clinical status-dependent"=23),name=NULL)+
      scale_colour_manual(values=cols,name=NULL)+
      scale_fill_gradientn(colours=blue,limits=c(0,100),breaks=c(0,25,50,75,100),
        na.value="#BDBDBD",name="Median TF2G importance percentile")+
      scale_size_area(max_size=4.4,limits=c(0,max(e_plot$n_ieGenes)),
        breaks=seq_len(max(e_plot$n_ieGenes)),name="No. of ieGenes")+
      scale_x_continuous(breaks=seq_along(reg_order),labels=unname(tf_label[reg_order]),
                         expand=expansion(add=.5))+
      scale_y_discrete(labels=ct_labels,drop=FALSE)+
      labs(x=NULL,y=NULL,tag="e")+
      guides(shape=guide_legend(order=1,override.aes=list(size=3,fill="#83AABD")),
             colour=guide_legend(order=1),
             size=guide_legend(order=2,override.aes=list(shape=21,fill="#83AABD",colour="#496875")),
             fill=guide_colorbar(order=3,barwidth=unit(36,"mm"),barheight=unit(3,"mm")))+
      theme_ng+theme(axis.text.x=element_text(angle=60,hjust=1,size=8),
          axis.ticks=element_blank(),axis.line=element_blank(),
          panel.grid.major.y=element_line(colour="#E8E8E8",linewidth=.3),
          panel.border=element_rect(fill=NA,colour="#777777",linewidth=.4),
          legend.position="bottom",legend.box="vertical")
    save_plot(p_e,"ED7e_full_regulon_overlap",max(8,2.5+.23*length(reg_order)),4.9)
  }
} else {
  stop("Missing selected_58_eRegulons.txt and/or SCENIC+ links. Run Fig.4i preparation first.")
}


if (interactive() && !is.null(p_e)) print(p_e)
message("Finished panel e: ",out)
