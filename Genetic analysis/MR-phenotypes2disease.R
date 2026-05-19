# ------------------------------------------------------------------
# 0. Load packages & define global paths
# ------------------------------------------------------------------
library(TwoSampleMR)
library(ieugwasr)
library(plinkbinr)
library(ggplot2)

exp_dir   <- "/path/to/exposure_data"
out_dir   <- "/path/to/outcome_data"
ld_panel  <- "/path/to/ld_reference/EUR"
fig_root  <- "/path/to/output/figures"
log_root  <- "/path/to/output/logs"

dir.create(fig_root, recursive = TRUE, showWarnings = FALSE)
dir.create(log_root, recursive = TRUE, showWarnings = FALSE)

# ------------------------------------------------------------------
# Exposure and outcome trait prefixes
# ------------------------------------------------------------------
expo_vec <- c(
  "Phenotype_01", "Phenotype_02", "Phenotype_03", "Phenotype_04",
  "Phenotype_05", "Phenotype_06", "Phenotype_07", "Phenotype_08",
  "Phenotype_09", "Phenotype_10", "Phenotype_11", "Phenotype_12",
  "Phenotype_13", "Phenotype_14", "Phenotype_15", "Phenotype_16",
  "Phenotype_17", "Phenotype_18", "Phenotype_19", "Phenotype_20",
  "Phenotype_21", "Phenotype_22", "Phenotype_23", "Phenotype_24",
  "Phenotype_25"
)

outc_vec <- c("Exposure_A", "Exposure_B", "Exposure_C")

# ------------------------------------------------------------------
# 1. Mendelian Randomization workflow for one exposure-outcome pair
# ------------------------------------------------------------------
run_mr_pair <- function(exp_pref, out_pref) {

  ts <- format(Sys.time(), "%Y%m%d_%H%M%S")

  logf <- file.path(
    log_root,
    sprintf("%s_%s_%s.log", exp_pref, out_pref, ts)
  )

  log_con <- file(logf, "wt")

  sink(log_con, type = "output", split = TRUE)
  sink(log_con, type = "message")

  on.exit({
    sink(type = "message")
    sink(type = "output")
    close(log_con)

    message("Log file saved: ", logf)
  }, add = TRUE)

  cat(
    "===== Processing Exposure:",
    exp_pref,
    "× Outcome:",
    out_pref,
    "=====\n"
  )

  # ----------------------------------------------------------------
  # A. Read exposure data
  # ----------------------------------------------------------------
  exp_file <- file.path(
    exp_dir,
    paste0(exp_pref, "_lead_snps.csv")
  )

  if (!file.exists(exp_file)) {
    cat("Exposure file not found:", exp_file, "\n")
    return()
  }

  exp_dat <- read_exposure_data(
    exp_file,
    sep = ",",
    snp_col = "SNPID",
    beta_col = "BETA",
    se_col = "SE",
    effect_allele_col = "ALT",
    other_allele_col = "REF",
    eaf_col = "EAF",
    pval_col = "P",
    samplesize_col = "N",
    chr_col = "CHR",
    pos_col = "POS"
  )

  exp_dat$exposure <- exp_pref

  # ----------------------------------------------------------------
  # B. LD clumping
  # ----------------------------------------------------------------
  dat_clump <- data.frame(
    rsid = exp_dat$SNP,
    chr  = exp_dat$chr.exposure,
    pos  = exp_dat$pos.exposure,
    pval = exp_dat$pval.exposure
  )

  clumped <- ieugwasr::ld_clump_local(
    dat_clump,
    get_plink_exe(),
    clump_p  = 1,
    clump_r2 = 0.001,
    clump_kb = 10000,
    bfile    = ld_panel
  )

  if (!nrow(clumped)) {
    cat("No SNPs remaining after LD clumping. Skipping.\n")
    return()
  }

  exp_dat <- exp_dat[exp_dat$SNP %in% clumped$rsid, ]

  # ----------------------------------------------------------------
  # C. Read outcome data
  # ----------------------------------------------------------------
  out_file <- file.path(
    out_dir,
    sprintf("outcome_dataset_%s.txt", out_pref)
  )

  if (!file.exists(out_file)) {
    cat("Outcome file not found:", out_file, "\n")
    return()
  }

  out_dat <- read_outcome_data(
    out_file,
    sep = "\t",
    snps = clumped$rsid,
    beta_col = "log_OR",
    se_col = "SE",
    effect_allele_col = "A1",
    other_allele_col = "A2",
    pval_col = "P",
    samplesize_col = "N",
    chr_col = "CHR",
    pos_col = "POS"
  )

  out_dat$outcome <- out_pref

  # ----------------------------------------------------------------
  # D. Harmonization
  # ----------------------------------------------------------------
  dat <- harmonise_data(exp_dat, out_dat)

  if (nrow(dat) < 3) {
    cat("Fewer than 3 valid SNPs after harmonization. Skipping.\n")
    return()
  }

  # ----------------------------------------------------------------
  # E. Mendelian Randomization analysis
  # ----------------------------------------------------------------
  res   <- mr(dat)
  het   <- mr_heterogeneity(dat)
  pleio <- mr_pleiotropy_test(dat)

  # ----------------------------------------------------------------
  # F. Save results and figures
  # ----------------------------------------------------------------
  pair_dir <- file.path(fig_root, out_pref, exp_pref)

  dir.create(pair_dir, recursive = TRUE, showWarnings = FALSE)

  saveRDS(
    list(dat = dat),
    file = file.path(pair_dir, "mr_dat.rds")
  )

  saveRDS(
    list(
      res   = res,
      het   = het,
      pleio = pleio
    ),
    file = file.path(pair_dir, "mr_objects.rds")
  )

  print(res)
  print(het)
  print(pleio)

  # ----------------------------------------------------------------
  # Outcome label mapping
  # ----------------------------------------------------------------
  outcome_labels <- c(
    "Exposure_A" = "Disease_A",
    "Exposure_B" = "Disease_B",
    "Exposure_C" = "Disease_C"
  )

  # ----------------------------------------------------------------
  # Determine plot axis range
  # ----------------------------------------------------------------
  max_beta <- max(
    abs(dat$beta.exposure),
    abs(dat$beta.outcome),
    na.rm = TRUE
  )

  limit <- ceiling(max_beta * 1.2 * 10) / 10

  # ----------------------------------------------------------------
  # Scatter plot
  # ----------------------------------------------------------------
  p_scatter <- mr_scatter_plot(res, dat)[[1]] +
    xlab(exp_pref) +
    ylab(outcome_labels[out_pref]) +
    theme(
      legend.position = "none",
      plot.margin = margin(5.5, 15, 5.5, 5.5)
    ) +
    coord_fixed(
      ratio = 1,
      xlim = c(-limit, limit),
      ylim = c(-limit, limit)
    )

  ggsave(
    file.path(pair_dir, "scatter.pdf"),
    p_scatter,
    width = 5,
    height = 4
  )

  # ----------------------------------------------------------------
  # Single SNP analysis
  # ----------------------------------------------------------------
  res_single <- mr_singlesnp(dat)

  # ----------------------------------------------------------------
  # Forest plot
  # ----------------------------------------------------------------
  ggsave(
    file.path(pair_dir, "forest.png"),
    mr_forest_plot(res_single)[[1]],
    width = 6,
    height = 4,
    dpi = 300
  )

  # ----------------------------------------------------------------
  # Funnel plot
  # ----------------------------------------------------------------
  ggsave(
    file.path(pair_dir, "funnel.png"),
    mr_funnel_plot(res_single)[[1]],
    width = 6,
    height = 4,
    dpi = 300
  )

  # ----------------------------------------------------------------
  # Leave-one-out analysis
  # ----------------------------------------------------------------
  loo_obj <- mr_leaveoneout(dat)

  ggsave(
    file.path(pair_dir, "leave1out.png"),
    mr_leaveoneout_plot(loo_obj)[[1]],
    width = 6,
    height = 4,
    dpi = 300
  )

  cat("Completed:", exp_pref, "→", out_pref, "\n")
}

# ------------------------------------------------------------------
# 2. Batch processing for all exposure-outcome combinations
# ------------------------------------------------------------------
for (out_pref in outc_vec) {

  for (exp_pref in expo_vec) {

    tryCatch(

      run_mr_pair(exp_pref, out_pref),

      error = function(e) {
        message(
          "Error in ",
          exp_pref,
          " → ",
          out_pref,
          ": ",
          e$message
        )
      }
    )
  }
}
