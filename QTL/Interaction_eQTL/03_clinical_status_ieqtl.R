# Clinical status-dependent ieQTL calling (G x D)
# Primary analysis: all 6,080 nominated gene-SNP-celltype combinations.
# Run on Linux with data.table and lme4 installed. The original GM results are read only.
# For a small trial:
#   IEQTL_PILOT_N=3 IEQTL_CELLTYPE=CD4_Naive_T-CCR7 IEQTL_WORKERS=2 Rscript 03_clinical_status_ieqtl.R
# Full analysis (resumable):
#   IEQTL_WORKERS=8 Rscript 03_clinical_status_ieqtl.R
# Optional: set IEQTL_ROOT, IEQTL_BATCH_SIZE, IEQTL_LIBRARY_MODE, IEQTL_CELLTYPE.
# The script can be split into jobs with distinct IEQTL_CELLTYPE values. Run once
# with no celltype restriction after they finish to assemble the global FDR.
# Choose the analysis settings before inspecting the results.

# ---- 1. Configuration and utilities ----

suppressPackageStartupMessages({
    library(data.table)
    library(lme4)
})
setDTthreads(1L)
Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", MKL_NUM_THREADS = "1")

root <- Sys.getenv("IEQTL_ROOT", unset = Sys.getenv("HIV_ROOT", unset = "."))
input_dir <- file.path(root, "Data/ieQTL")
pair_dir <- file.path(input_dir, "gene_snp_pairs")
gm_dir <- file.path(root, "Result_ieQTL")

expected <- c(
    "CD4_Naive_T-CCR7" = 637L, "CD4_Naive_T-SOX4" = 288L,
    "CD4_Tcm-CXCR5" = 520L, "CD4_Tcm-GPR183" = 293L,
    "CD4_Tcm-IFIT3" = 371L, "CD4_Tcm-SOX4" = 351L,
    "CD4_Tem-CCR7neg" = 226L, "CD4_Tfh_like-CXCR5" = 563L,
    "CD4_Th-TNFRSF11A" = 503L, "CD4_Th1-GZMK" = 458L,
    "CD4_Th17-RORC" = 464L, "CD4_Th22-CCR10" = 505L,
    "CD4_Treg-FCRL3" = 413L, "CD4_Treg-FOXP3" = 488L
)
expected_tests <- sum(expected)
stopifnot(expected_tests == 6080L)
focus <- c("M1", "M2", "M5", "M6")
modules <- paste0("M", 1:7)

read_int <- function(key, default) {
    x <- suppressWarnings(as.numeric(Sys.getenv(key, unset = as.character(default))))
    stopifnot(is.finite(x), x >= 1, x == floor(x), x <= .Machine$integer.max)
    as.integer(x)
}
workers <- read_int("IEQTL_WORKERS", 4L)
batch_size <- read_int("IEQTL_BATCH_SIZE", 32L)
pilot_n <- suppressWarnings(as.numeric(Sys.getenv("IEQTL_PILOT_N", unset = "Inf")))
stopifnot(!is.na(pilot_n), pilot_n > 0, is.infinite(pilot_n) || pilot_n == floor(pilot_n))
is_pilot <- is.finite(pilot_n)

# "offset" is the primary count model used like the recent 202-pair follow-up:
# fixed exposure log(total_counts), no separate depth coefficient.
# "covariate" uses scaled log10(total_counts), like 03.ieQTL.ipynb.
# Do not compare the modes to select the one yielding more discoveries.
library_mode <- match.arg(Sys.getenv("IEQTL_LIBRARY_MODE", unset = "offset"), c("offset", "covariate"))
nAGQ <- 1L
min_cells <- 20L
min_donors_group <- 10L
min_carriers_group <- 5L
# Add sex/gender if it varies; omit it if constant. No WGCNA score in this analysis.
# Match genotypes and genetic PCs using donor IDs, never row position.
# Interpret beta per coded genotype allele in the source file; verify allele orientation before naming alleles.
# Optional donor-level descriptive sensitivity model for successful fits.
run_pb <- TRUE

ct_input <- Sys.getenv("IEQTL_CELLTYPE", unset = "")
target_ct <- if (nzchar(ct_input)) trimws(strsplit(ct_input, ",", fixed = TRUE)[[1]]) else names(expected)
stopifnot(all(target_ct %in% names(expected)), !anyDuplicated(target_ct))
tag <- paste0(library_mode, if (is_pilot) paste0("_pilot", pilot_n) else "")
out_dir <- file.path(root, "Result_ieQTL_clinical_status", tag)
batch_dir <- file.path(out_dir, "batches")
dir.create(batch_dir, recursive = TRUE, showWarnings = FALSE)

clean_id <- function(x) trimws(as.character(x))
num <- function(x) suppressWarnings(as.numeric(as.character(x)))
need <- function(x, cols, what) {
    if (!all(cols %in% names(x))) stop(what, ": missing ", paste(setdiff(cols, names(x)), collapse = ", "))
}
check_key <- function(x, cols, what) {
    need(x, cols, what)
    z <- as.data.frame(x)[, cols, drop = FALSE]
    if (anyNA(z) || any(vapply(z, function(v) any(!nzchar(clean_id(v))), logical(1))) ||
        anyDuplicated(z)) stop(what, ": missing/duplicate keys")
}
read_csv <- function(path, ...) {
    if (!file.exists(path)) stop("Missing file: ", path)
    fread(path, ..., check.names = FALSE, na.strings = c("NA", "NaN", ""))
}
status_code <- function(x, zero_group = Sys.getenv("IEQTL_STAGE_ZERO", "")) {
    z <- toupper(trimws(as.character(x)))
    ans <- rep(NA_integer_, length(z))
    ans[z %in% c("IR", "IRS")] <- 0L
    ans[z %in% c("INR", "INRS")] <- 1L
    if (any(z %in% c("0","1"))) {
        zero_group <- toupper(zero_group)
        if (!zero_group %in% c("IR","INR"))
            stop("Numeric stage code present. Verify the original codebook and explicitly set IEQTL_STAGE_ZERO/IEQTL_PHENO_STAGE_ZERO to IR or INR.")
        ans[z == "0" & !is.na(z)] <- if (zero_group == "IR") 0L else 1L
        ans[z == "1" & !is.na(z)] <- if (zero_group == "IR") 1L else 0L
    }
    ans
}
zscore <- function(x) {
    s <- sd(x)
    if (!is.finite(s) || s == 0) return(rep(0, length(x)))
    (x - mean(x))/s
}
bh_all <- function(p, n) {
    stopifnot(length(p) == n, all(is.na(p) | (is.finite(p) & p >= 0 & p <= 1)))
    p.adjust(p, method = "BH", n = n)
}
save_csv <- function(x, path) {
    tmp <- tempfile(pattern = ".writing_", tmpdir = dirname(path))
    on.exit(unlink(tmp), add = TRUE)
    fwrite(x, tmp, na = "NA")
    if (!file.rename(tmp, path)) stop("Cannot commit ", path)
}
key3 <- c("celltype", "gene", "snp")
key4 <- c(key3, "Phenotype")

# ---- 2. Restore the complete candidate list and donor covariates ----

pair_paths <- setNames(file.path(pair_dir, paste0("gene_snp_pairs_", names(expected), ".csv")), names(expected))
phenofile_paths <- setNames(file.path(root, "Data/phenofile", paste0(names(expected), ".txt")), names(expected))
pair_list <- lapply(names(expected), function(ct) {
    v <- read_csv(pair_paths[[ct]])
    need(v, c("gene", "snp"), pair_paths[[ct]])
    z <- v[, .(celltype = ct, gene = clean_id(gene), snp = clean_id(snp))]
    check_key(z, key3, paste("Lead pairs", ct))
    if (nrow(z) != expected[[ct]]) stop(ct, ": expected ", expected[[ct]], " original lead pairs; found ", nrow(z))
    z
})
planned <- rbindlist(pair_list, use.names = TRUE)
planned[, test_id := .I]
stopifnot(nrow(planned) == expected_tests)
check_key(planned, key3, "Complete lead test family")
candidates <- if (is_pilot) planned[, head(.SD, min(.N, pilot_n)), by = celltype] else copy(planned)

info_file <- file.path(input_dir, "sample_information.csv")
pc_file <- file.path(input_dir, "genetics_PCA.csv")
gt_file <- file.path(input_dir, "gt.df.bulk.csv")

info <- read_csv(info_file)
if (!"orig.ident" %in% names(info)) {
    alt <- intersect(c("sample", "IID"), names(info))
    if (length(alt) != 1L) stop("Cannot identify clinical donor column; expected orig.ident, sample or IID")
    setnames(info, alt, "orig.ident")
}
need(info, c("orig.ident", "stage", "age", "treat_time", "gender"), "Clinical metadata")
info[, orig.ident := clean_id(orig.ident)]
check_key(info, "orig.ident", "Clinical metadata")
info[, D := status_code(stage)]

pc <- read_csv(pc_file)
need(pc, "IID", "Genetic PCA")
if (!all(c("geno_PC1", "geno_PC2") %in% names(pc))) {
    need(pc, c("PC1", "PC2"), "Genetic PCA")
    setnames(pc, c("PC1", "PC2"), c("geno_PC1", "geno_PC2"))
}
pc <- pc[, .(orig.ident = clean_id(IID), geno_PC1 = num(geno_PC1), geno_PC2 = num(geno_PC2))]
check_key(pc, "orig.ident", "Genetic PCA")
# Earlier notebook bound geneticsPCA to info by row order. This uses the actual IDs.
info <- info[!is.na(D), .(orig.ident, D, age = num(age), treat_time = num(treat_time),
                          gender = clean_id(gender))]
info <- merge(info, pc, by = "orig.ident", all = FALSE, sort = FALSE)

gt <- read_csv(gt_file)
need(gt, "orig.ident", "Genotypes")
gt[, orig.ident := clean_id(orig.ident)]
check_key(gt, "orig.ident", "Genotypes")
info <- info[orig.ident %in% gt$orig.ident]
check_key(info, "orig.ident", "Matched clinical donors")
donor_cov <- c("age", "treat_time", "geno_PC1", "geno_PC2")
if (any(!complete.cases(info[, ..donor_cov])) ||
    any(!is.finite(as.matrix(info[, ..donor_cov]))) ||
    anyNA(info$gender) || any(!nzchar(info$gender))) {
    stop("Missing covariates among matched donors. Check clinical/PCA files before proceeding.")
}
donor_counts <- info[, .(n_donors = .N), by = D][order(D)]
print(donor_counts)
if (!identical(as.integer(donor_counts$D), 0:1) ||
    !identical(as.integer(donor_counts$n_donors), c(46L, 43L))) {
    stop("Expected 46 IRs (D=0) and 43 INRs (D=1) after joining clinical information, PCs and genotypes.")
}
# Restrict genotype table to the 89 clinical donors and the nominated SNPs.
missing_snps <- setdiff(unique(planned$snp), names(gt))
if (length(missing_snps)) stop("Genotype columns missing: ", paste(head(missing_snps, 10), collapse = ", "))
gt <- gt[match(info$orig.ident, gt$orig.ident), c("orig.ident", unique(planned$snp)), with = FALSE]
stopifnot(identical(gt$orig.ident, info$orig.ident))
save_csv(info, file.path(out_dir, "matched_donors.csv"))

# Resume only with identical model/QC settings and the same inputs.
source_files <- c(unname(pair_paths), unname(phenofile_paths), info_file, pc_file, gt_file)
fi <- file.info(source_files)
if (anyNA(fi$size)) stop("Original input file missing: ", paste(source_files[is.na(fi$size)], collapse = ", "))
manifest <- list(version = "clinical_status_v2_explicit_stage_map", settings = list(Sys.getenv("IEQTL_STAGE_ZERO", ""), Sys.getenv("IEQTL_PHENO_STAGE_ZERO", ""), library_mode, nAGQ, min_cells,
                  min_donors_group, min_carriers_group, run_pb, pilot_n, batch_size),
                 pairs = as.data.frame(planned), inputs = data.frame(path = source_files,
                  size = fi$size, mtime = as.numeric(fi$mtime)),
                 packages = c(lme4 = as.character(packageVersion("lme4")), R = as.character(getRversion())))
manifest_file <- file.path(out_dir, "run_manifest.rds")
if (file.exists(manifest_file)) {
    if (!identical(readRDS(manifest_file), manifest)) {
        stop("Resume manifest differs. Keep previous outputs and use a fresh run directory for changed inputs/settings.")
    }
} else {
    tmp <- tempfile(tmpdir = out_dir)
    saveRDS(manifest, tmp)
    if (!file.rename(tmp, manifest_file)) stop("Cannot save manifest.")
}
save_csv(candidates, file.path(out_dir, "candidate_manifest.csv"))

# ---- 3. Model fitting ----

# Generate a consistent one-row result, including unsuccessful tests.
empty_result <- function(row) {
    ans <- as.data.frame(row)
    ans$Phenotype <- "Clinical_status"
    ints <- c("n_cells", "n_donors", "n_IR", "n_INR", "n_IR_G0", "n_IR_G1", "n_IR_G2",
              "n_INR_G0", "n_INR_G1", "n_INR_G2")
    doubles <- c("MAF", "beta_IR", "se_IR", "beta_INR", "se_INR", "beta_GD", "se_GD",
                 "CI_low", "CI_high", "p_wald", "LRT", "lrt_pval", "dispersion",
                 "random_intercept_sd", "beta_GD_pb", "se_GD_pb", "p_GD_pb", "runtime_min")
    for (v in ints) ans[[v]] <- NA_integer_
    for (v in doubles) ans[[v]] <- NA_real_
    ans$singular <- NA
    ans$fit_status <- "not_run"
    ans$diagnostics <- ""
    ans$pb_status <- "not_run"
    ans
}

# A cheap, donor-level sensitivity check. This logCPM analysis uses HC3
# standard errors at the donor level, on the SAME eligible donors.
# It is not the primary PME test, nor independent replication.
pb_check <- function(d, cov) {
    # aggregate raw gene counts and library totals, use donor-level covariates
    # Convert only the columns needed by the donor-level sensitivity model.
    dat <- as.data.table(d[, unique(c("orig.ident", "E", "total_counts", "G", "D", cov)), drop = FALSE])
    b <- dat[, .(Y = sum(E), N = sum(total_counts)), by = orig.ident]
    dc <- dat[!duplicated(orig.ident), c("orig.ident", "G", "D", cov), with = FALSE]
    b <- merge(b, dc, by = "orig.ident")
    b[, expr := log2(1e6*(Y + 0.5)/(N + 1))]
    f <- reformulate(c("G*D", cov), response = "expr")
    m <- lm(f, data = b, na.action = na.fail)
    X <- model.matrix(m)
    if (qr(X)$rank != ncol(X) || df.residual(m) <= 0) stop("Rank deficient pseudobulk model")
    h <- hatvalues(m)
    if (any(h >= 1 - 1e-10)) stop("Excessive donor leverage")
    A <- solve(crossprod(X))
    W <- X * as.numeric(resid(m)/(1 - h))
    V <- A %*% crossprod(W) %*% A
    be <- unname(coef(m)["G:D"])
    se <- sqrt(V["G:D", "G:D"])
    if (!is.finite(be) || !is.finite(se) || se <= 0) stop("Invalid pseudobulk coefficient/SE")
    c(beta = be, se = se, p = 2*pt(abs(be/se), df = df.residual(m), lower.tail = FALSE))
}

fit_one <- function(row, ge, base) {
    t0 <- proc.time()[["elapsed"]]
    ans <- empty_result(row)
    finish <- function(status, detail = "") {
        ans$fit_status <- status
        ans$diagnostics <- detail
        ans$runtime_min <- (proc.time()[["elapsed"]] - t0)/60
        ans
    }
    tryCatch({
        g <- row$gene[[1]]
        s <- row$snp[[1]]
        d <- base
        d$E <- num(ge[[g]])
        raw_g <- gt[[s]]
        ng <- num(raw_g)
        if (any(!is.na(raw_g) & !is.finite(ng)) ||
            any(is.finite(ng) & !ng %in% 0:2)) {
            return(finish("invalid_genotype", "Expected hard-call dosage 0/1/2"))
        }
        d$G <- ng[d$donor_index]
        if (any(is.finite(d$E) & (d$E < 0 | abs(d$E-round(d$E)) > 1e-8))) {
            return(finish("invalid_expression", "PME requires nonnegative integer UMI counts"))
        }
        d <- d[is.finite(d$E) & is.finite(d$G), , drop = FALSE]
        if (!nrow(d)) return(finish("no_complete_cells"))
        nc <- table(d$orig.ident)
        d <- d[d$orig.ident %in% names(nc[nc >= min_cells]), , drop = FALSE]
        if (!nrow(d)) return(finish("no_eligible_donors"))

        ds <- unique(d[, c("orig.ident", "D", "G")])
        check_key(ds, "orig.ident", "Donor genotype/status consistency")
        tab <- table(factor(ds$D, levels = 0:1), factor(ds$G, levels = 0:2))
        ans$n_cells <- nrow(d)
        ans$n_donors <- nrow(ds)
        ans$n_IR <- as.integer(sum(tab[1, ]))
        ans$n_INR <- as.integer(sum(tab[2, ]))
        for (i in 1:2) for (j in 1:3) {
            ans[[paste0("n_", c("IR","INR")[i], "_G", j-1L)]] <- as.integer(tab[i,j])
        }
        ans$MAF <- min(mean(ds$G)/2, 1-mean(ds$G)/2)
        if (any(rowSums(tab) < min_donors_group)) return(finish("too_few_donors"))
        minor <- if (mean(ds$G) <= 1) ds$G else 2-ds$G
        support <- table(factor(ds$D, levels = 0:1), factor(minor > 0, levels = c(FALSE, TRUE)))
        if (any(support < min_carriers_group)) return(finish("insufficient_genotype_support"))
        if (!any(d$E > 0)) return(finish("no_expression"))
        if (any(d$E > d$total_counts)) return(finish("invalid_expression", "Gene count exceeds total_counts"))
        if (any(tapply(d$E, d$D, sum) == 0)) return(finish("no_expression_in_one_group"))

        # Standardize covariates jointly. Coding of G and D is unchanged.
        d$orig.ident <- factor(d$orig.ident)
        d$gender <- factor(d$gender)
        d$log_depth <- log(d$total_counts)
        d$depth_cov <- zscore(log10(d$total_counts))
        all_cov <- c(donor_cov, "pct_counts_mt", paste0("PC_", 1:5))
        for (v in all_cov) d[[v]] <- zscore(d[[v]])
        cov <- all_cov[vapply(d[all_cov], function(x) length(unique(x)) > 1L, logical(1))]
        if (nlevels(d$gender) > 1L) cov <- c(cov, "gender")
        # For the sensitivity model aggregate count and library size, not log(count).
        # Only use donor covariates in that model.
        pb_cov <- intersect(c(donor_cov, "gender"), cov)

        depth_term <- if (library_mode == "offset") "offset(log_depth)" else "depth_cov"
        if (library_mode == "covariate" && length(unique(d$depth_cov)) == 1L) depth_term <- character(0)
        rhs <- paste(c(cov, depth_term, "(1 | orig.ident)"), collapse = " + ")
        f0 <- as.formula(paste("E ~ G + D +", rhs))
        f1 <- as.formula(paste("E ~ G * D +", rhs))
        # Same cells, likelihood, offsets, covariates and random intercept.
        warnings <- character()
        fit <- function(f) {
            withCallingHandlers(
                glmer(f, data = d, family = poisson(link = "log"), nAGQ = nAGQ,
                      control = glmerControl(optimizer = "bobyqa",
                                             optCtrl = list(maxfun = 200000)),
                      na.action = na.fail),
                warning = function(w) {
                    warnings <<- c(warnings, conditionMessage(w))
                    invokeRestart("muffleWarning")
                }
            )
        }
        m0 <- fit(f0)
        m1 <- fit(f1)
        ans$singular <- isSingular(m0, tol = 1e-4) || isSingular(m1, tol = 1e-4)
        ans$random_intercept_sd <- unname(attr(VarCorr(m1)[[1]], "stddev")[1])
        if (df.residual(m1) > 0) {
            ans$dispersion <- sum(residuals(m1, type = "pearson")^2)/df.residual(m1)
        }
        messages <- unique(c(warnings, m0@optinfo$conv$lme4$messages, m1@optinfo$conv$lme4$messages))
        detail <- paste(messages, collapse = " | ")
        if (length(attr(getME(m0,"X"),"col.dropped")) || length(attr(getME(m1,"X"),"col.dropped"))) {
            return(finish("rank_deficient", detail))
        }
        if (ans$singular) return(finish("singular_fit", detail))
        if (any(c(m0@optinfo$conv$opt, m1@optinfo$conv$opt) != 0) || length(messages) > 0L) {
            return(finish("convergence_failed", detail))
        }
        if (nobs(m0) != nobs(m1) || nobs(m1) != nrow(d)) return(finish("different_model_rows"))
        b <- fixef(m1)
        V <- as.matrix(vcov(m1))
        if (!all(c("G","G:D") %in% names(b))) return(finish("missing_interaction_coefficient"))
        lr <- 2*(as.numeric(logLik(m1)) - as.numeric(logLik(m0)))
        df <- attr(logLik(m1),"df") - attr(logLik(m0),"df")
        if (!is.finite(lr) || lr < -1e-6 || df != 1) return(finish("invalid_LRT"))
        ans$beta_IR <- unname(b["G"])
        ans$se_IR <- sqrt(V["G","G"])
        ans$beta_GD <- unname(b["G:D"])
        ans$se_GD <- sqrt(V["G:D","G:D"])
        ans$beta_INR <- ans$beta_IR + ans$beta_GD
        var_INR <- V["G","G"] + V["G:D","G:D"] + 2*V["G","G:D"]
        if (!is.finite(var_INR) || var_INR <= 0 || !is.finite(ans$se_GD) || ans$se_GD <= 0 ||
            !is.finite(ans$se_IR) || ans$se_IR <= 0) return(finish("invalid_SE"))
        ans$se_INR <- sqrt(var_INR)
        ans$CI_low <- ans$beta_GD - 1.96*ans$se_GD
        ans$CI_high <- ans$beta_GD + 1.96*ans$se_GD
        ans$p_wald <- 2*pnorm(abs(ans$beta_GD/ans$se_GD), lower.tail = FALSE)
        ans$LRT <- max(lr, 0)

        # Optional descriptive donor-level sensitivity. This does not change primary P.
        if (run_pb) {
            bp <- tryCatch(pb_check(d, pb_cov), error = function(e) e)
            if (inherits(bp, "error")) {
                ans$pb_status <- paste0("failed: ", conditionMessage(bp))
            } else {
                ans$beta_GD_pb <- unname(bp["beta"])
                ans$se_GD_pb <- unname(bp["se"])
                ans$p_GD_pb <- unname(bp["p"])
                ans$pb_status <- "ok"
            }
        }
        ans$lrt_pval <- pchisq(ans$LRT, df = 1, lower.tail = FALSE)
        finish("ok", detail)
    }, error = function(e) finish("error", conditionMessage(e)))
}

# ---- 4. Load matched phenofile data ----

load_celltype <- function(ct, cc) {
    path <- phenofile_paths[[ct]]
    header <- names(fread(path, nrows = 0, check.names = FALSE))
    cell_cov <- c("total_counts", "pct_counts_mt", paste0("PC_",1:5))
    mandatory <- c("cell_barcode", "orig.ident", "stage", cell_cov)
    required <- unique(c(mandatory, cc$gene))
    if (!all(required %in% header)) stop(ct, ": missing phenofile columns: ",
                                         paste(setdiff(required, header), collapse = ", "))
    optional <- intersect(c("geno_PC1", "geno_PC2"), header)
    ge <- read_csv(path, sep = "\t", select = unique(c(required, optional)))
    ge[, orig.ident := clean_id(orig.ident)]
    ge[, cell_barcode := clean_id(cell_barcode)]
    check_key(ge, "cell_barcode", paste("Phenofile", ct))
    di <- match(ge$orig.ident, info$orig.ident)
    matched <- !is.na(di)
    if (!any(matched)) stop(ct, ": no matched donors")
    # Check numeric (0/1) or textual (IRs/INRs) stage against authoritative clinical file.
    # If rows have unrecognized encodings or disagreements, stop rather than infer from order.
    gs <- status_code(ge$stage[matched], Sys.getenv("IEQTL_PHENO_STAGE_ZERO", ""))
    if (anyNA(gs) || any(gs != info$D[di[matched]])) {
        print(table(phenofile = ge$stage[matched], clinical_D = info$D[di[matched]], useNA = "ifany"))
        stop(ct, ": stage mismatch. Confirm stage coding before changing status_code().")
    }
    dd <- as.data.frame(info[di[matched]])
    dd$donor_index <- di[matched]
    dd$cell_barcode <- ge$cell_barcode[matched]
    ge <- ge[matched]
    for (v in cell_cov) dd[[v]] <- num(ge[[v]])
    # Prior phenofiles may have PCs produced by positional joining; rely on the ID match.
    pc_mismatch <- c(NA_integer_, NA_integer_)
    for (j in 1:2) {
        v <- paste0("geno_PC", j)
        if (v %in% names(ge)) {
            old <- num(ge[[v]])
            pc_mismatch[j] <- sum(is.finite(old) & abs(old-dd[[v]]) > 1e-6)
            if (pc_mismatch[j] > 0L) message(ct, ": ", pc_mismatch[j], " cells with differing ", v,
                                             "; using donor-ID-matched PCs.")
        }
    }
    stopifnot(identical(dd$cell_barcode, ge$cell_barcode), identical(dd$orig.ident, ge$orig.ident))
    valid <- Reduce("&", lapply(dd[, cell_cov, drop = FALSE], is.finite)) & dd$total_counts > 0
    if (any(valid & abs(dd$total_counts - round(dd$total_counts)) > 1e-8, na.rm = TRUE)) {
        stop(ct, ": total_counts must be raw library UMI totals for the requested exposure model.")
    }
    qc <- data.table(celltype = ct, original_cells = length(di), matched_cells = sum(matched),
                     unmatched_cells = sum(!matched), cells_after_covariate_QC = sum(valid),
                     donors_after_covariate_QC = length(unique(dd$orig.ident[valid])),
                     PC1_mismatch_cells = pc_mismatch[1], PC2_mismatch_cells = pc_mismatch[2])
    print(qc)
    save_csv(qc, file.path(out_dir, paste0("alignment_",ct,".csv")))
    if (!any(valid)) stop(ct, ": no cells with complete technical covariates.")
    dd <- dd[valid, , drop = FALSE]
    ge <- ge[valid, unique(cc$gene), with = FALSE]
    list(ge = ge, base = dd)
}

# ---- 5. Batch fitting and checkpoint validation ----

batch_indices <- function(n) split(seq_len(n), ceiling(seq_len(n)/batch_size))
batch_path <- function(ct, k) file.path(batch_dir, sprintf("%s_%04d.csv", ct, k))
keys_ok <- function(z, cc) {
    req <- c(key3, "test_id","fit_status","lrt_pval")
    need(z, req, "Batch result")
    check_key(z, key3, "Batch result")
    if (nrow(z) != nrow(cc)) stop("Incomplete checkpoint")
    for (v in c("test_id", key3)) {
        if (!identical(as.character(z[[v]]), as.character(cc[[v]]))) stop("Checkpoint keys differ: ", v)
    }
    if (!all((z$fit_status == "ok") == !is.na(z$lrt_pval))) stop("Checkpoint QC/P mismatch")
    if (any(!is.na(z$lrt_pval) & (!is.finite(z$lrt_pval) | z$lrt_pval < 0 | z$lrt_pval > 1))) {
        stop("Invalid checkpoint P value")
    }
}

run_celltype <- function(ct) {
    cc <- candidates[celltype == ct]
    idx <- batch_indices(nrow(cc))
    paths <- vapply(seq_along(idx), function(k) batch_path(ct,k), character(1))
    present <- file.exists(paths)
    if (any(present)) for (k in which(present)) keys_ok(read_csv(paths[k]), cc[idx[[k]]])
    if (all(present)) { message("Already complete: ",ct); return(invisible(NULL)) }
    message("Processing ", ct, ", ", nrow(cc), " candidates; ", sum(present), "/", length(idx), " batches done.")
    d <- load_celltype(ct,cc)
    ge <- d$ge
    base <- d$base
    for (k in which(!present)) {
        ii <- idx[[k]]
        one <- function(i) fit_one(cc[i], ge, base)
        rr <- if (workers == 1L || .Platform$OS.type == "windows") lapply(ii,one) else
            parallel::mclapply(ii,one,mc.cores = min(workers,length(ii)),mc.preschedule = TRUE)
        if (any(!vapply(rr,is.data.frame,logical(1)))) {
            stop(ct, ": worker failure in batch ",k,". Resume with fewer workers.")
        }
        z <- rbindlist(rr, use.names = TRUE)
        keys_ok(z, cc[ii])
        save_csv(z,paths[k])
        message(ct, " batch ",k,"/",length(idx), "; success ",sum(z$fit_status=="ok"),"/",nrow(z),
                "; median fit minutes ",round(median(z$runtime_min,na.rm=TRUE),2))
        rm(rr,z)
        gc()
    }
    invisible(NULL)
}
# Results are saved after each batch. Do not run two jobs on the same cell type
# and output directory simultaneously.
for (ct in target_ct) run_celltype(ct)

# ---- 6. Merge, adjust across all 6,080 planned tests ----

load_completed <- function(ct) {
    cc <- candidates[celltype == ct]
    idx <- batch_indices(nrow(cc))
    paths <- vapply(seq_along(idx), function(k) batch_path(ct,k), character(1))
    if (!all(file.exists(paths))) return(NULL)
    a <- lapply(seq_along(idx), function(k) {
        z <- read_csv(paths[k])
        keys_ok(z,cc[idx[[k]]])
        z
    })
    rbindlist(a, use.names = TRUE)
}
res_list <- lapply(names(expected), load_completed)
done <- !vapply(res_list,is.null,logical(1))
res <- rbindlist(res_list[done], use.names = TRUE)
if (!nrow(res)) stop("No completed cell-type results")
setorder(res,test_id)
check_key(res,key3,"Combined completed results")
complete <- all(done) && nrow(res) == nrow(candidates)
if (!complete || is_pilot) {
    # A pilot or one cell type is NOT the planned correction family.
    res[, FDR_global := NA_real_]
    save_csv(res,file.path(out_dir,"clinical_status_partial_or_pilot.csv"))
    message("No formal FDR for partial/pilot results. Completed cell types: ",paste(names(expected)[done],collapse=", "))
} else {
    stopifnot(nrow(res) == expected_tests, identical(as.integer(res$test_id),seq_len(expected_tests)))
    res[, FDR_global := bh_all(lrt_pval, expected_tests)]
    save_csv(res,file.path(out_dir,"clinical_status_all.csv"))
    sig <- res[fit_status == "ok" & !is.na(FDR_global) & FDR_global < 0.05][order(FDR_global,lrt_pval)]
    save_csv(sig,file.path(out_dir,"clinical_status_FDR05.csv"))
    summary <- res[, .(Total_tests = .N, Valid_tests = sum(!is.na(lrt_pval)),
                       Failed_or_ineligible = sum(is.na(lrt_pval)),
                       Nominal = sum(lrt_pval < 0.05, na.rm = TRUE),
                       Global_FDR = sum(FDR_global < 0.05,na.rm = TRUE),
                       ieGenes = uniqueN(gene[!is.na(FDR_global) & FDR_global < .05])),
                   by = celltype]
    total <- res[, .(celltype = "All", Total_tests = .N, Valid_tests = sum(!is.na(lrt_pval)),
                     Failed_or_ineligible = sum(is.na(lrt_pval)),
                     Nominal = sum(lrt_pval < 0.05,na.rm=TRUE),
                     Global_FDR = sum(FDR_global < 0.05,na.rm=TRUE),
                     ieGenes = uniqueN(gene[!is.na(FDR_global) & FDR_global < .05]))]
    summary <- rbind(total,summary)
    save_csv(summary,file.path(out_dir,"clinical_status_summary.csv"))
    print(summary)
    print(res[, .N, by = fit_status][order(-N)])
}
save_csv(res[, .N, by = .(celltype, fit_status)],file.path(out_dir,"fit_QC_summary.csv"))
writeLines(capture.output(sessionInfo()),file.path(out_dir,"sessionInfo.txt"))

# ---- 7. Optional: integrate with the precomputed module results ----

integrate_GM <- function(res) {
    # Recover the entire original family across seven modules BEFORE restricting
    # to the four disease-associated modules. No GM model is run here.
    gm_parts <- list()
    for (ct in names(expected)) for (m in modules) {
        f <- file.path(gm_dir,paste0(ct,"_",m,".csv"))
        z <- read_csv(f,select = c("gene","snp","Phenotype","lrt_pval"))
        if (!nrow(z) || anyNA(z$Phenotype) || any(z$Phenotype!=m)) stop("Module mismatch: ",f)
        z[, `:=`(gene = clean_id(gene),snp = clean_id(snp),celltype = ct)]
        if (any(!is.na(z$lrt_pval) & (!is.finite(z$lrt_pval) | z$lrt_pval < 0 | z$lrt_pval > 1))) {
            stop("Invalid original module P value: ",f)
        }
        # Original model produced several coefficient rows with the same LRT P.
        # Count each biological test once, ensuring that repeated P values agree.
        dedup <- z[, .(n_distinct_p = uniqueN(lrt_pval[!is.na(lrt_pval)]),
                        p_GM = if (all(is.na(lrt_pval))) NA_real_ else lrt_pval[!is.na(lrt_pval)][1]),
                   by = key4]
        if (any(dedup$n_distinct_p > 1L)) stop("Inconsistent duplicate module P values: ", f)
        gm_parts[[length(gm_parts)+1L]] <- dedup
    }
    gm <- rbindlist(gm_parts,use.names=TRUE)
    check_key(gm,key4,"Original GM tests")
    stopifnot(nrow(gm) == expected_tests*length(modules))
    plan_gm <- planned[, .(Phenotype = modules), by = key3]
    check_key(plan_gm,key4,"Planned GM tests")
    if (nrow(fsetdiff(plan_gm,gm[, ..key4])) || nrow(fsetdiff(gm[, ..key4],plan_gm))) {
        stop("Module results do not match original 6,080-pair family")
    }
    gm[, FDR_GM_global := bh_all(p_GM,expected_tests*length(modules))]
    message("Module family: ",nrow(gm)," tests; ",sum(gm$FDR_GM_global < .05,na.rm=TRUE)," global discoveries.")
    save_csv(gm,file.path(out_dir,"module_global_BH.csv"))

    gd <- res[, .(celltype,gene,snp,p_GD = lrt_pval,FDR_GD_global = FDR_global,
                  beta_GD,se_GD,beta_IR,beta_INR,GD_fit_status = fit_status)]
    gd[, GD_sig := ifelse(is.na(FDR_GD_global),NA,FDR_GD_global < .05)]
    for (scope in c("all7","INR4")) {
        selected <- if (scope=="all7") modules else focus
        x <- gm[Phenotype %in% selected]
        hits <- x[!is.na(FDR_GM_global) & FDR_GM_global < .05]
        # One row per gene-SNP-celltype for classification. Preserve uncertainty
        # when GM was not successfully tested in every module.
        gms <- x[, .(GM_sig = if (any(FDR_GM_global<.05,na.rm=TRUE)) TRUE else
                            if (all(!is.na(FDR_GM_global))) FALSE else NA,
                     n_modules_valid = sum(!is.na(p_GM)),
                     n_modules_sig = sum(FDR_GM_global < .05,na.rm=TRUE),
                     significant_modules = paste(Phenotype[!is.na(FDR_GM_global) & FDR_GM_global<.05],collapse=";")),
                 by=key3]
        pair_sum <- merge(gd,gms,by=key3,all=TRUE,sort=FALSE)
        stopifnot(nrow(pair_sum)==expected_tests)
        pair_sum[, category := fcase(is.na(GD_sig)|is.na(GM_sig),"Not evaluable",
                                     GD_sig & GM_sig,"Both",
                                     GD_sig & !GM_sig,"Clinical status only",
                                     !GD_sig & GM_sig,"Module only",
                                     default = "Neither")]
        overlap <- merge(gd[GD_sig==TRUE],hits,by=key3,all=FALSE)
        setorder(overlap,FDR_GD_global,FDR_GM_global)
        save_csv(overlap,file.path(out_dir,paste0("GD_GM_overlap_",scope,".csv")))
        save_csv(pair_sum,file.path(out_dir,paste0("GD_GM_pair_summary_",scope,".csv")))
        save_csv(pair_sum[, .N, by=.(celltype,category)],
                 file.path(out_dir,paste0("GD_GM_summary_by_celltype_",scope,".csv")))
        print(pair_sum[, .N, by=category])
    }
    # Intersection of two separately BH-significant lists is descriptive.
    # It does not have a guaranteed 5% conjunction FDR and is not G x M x D.
}
if (!is_pilot && complete && Sys.getenv("IEQTL_INTEGRATE_GM",unset="1") == "1") {
    if (all(file.exists(unlist(lapply(names(expected),function(ct)
            file.path(gm_dir,paste0(ct,"_",modules,".csv"))))))) {
        tryCatch(integrate_GM(res), error = function(e) {
            warning("Clinical-status results have been saved. GM integration failed: ",conditionMessage(e))
        })
    } else message("Precomputed module files not complete. Clinical-status results are saved; rerun after restoring them.")
}
