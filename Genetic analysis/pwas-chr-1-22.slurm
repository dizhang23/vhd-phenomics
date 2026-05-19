#!/bin/bash
#SBATCH --job-name=PWAS-chr
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=120:00:00
#SBATCH --output=/FUSION/PWAS-25/output/01_%A_%a.out
#SBATCH --error=/FUSION/PWAS-25/output/01_%A_%a.err
#SBATCH --array=1-22

source ~/.bashrc
conda activate R-4.4.0

LDREF_DIR="/FUSION/TWAS/data/LDREF"
OUTDIR="/FUSION/PWAS-25/result"
SUMSTATS_DIR="/FUSION/TWAS-25/sumstats_cleaned"
WEIGHTS_DIR="/FUSION/PWAS/data/PWAS_EA/Plasma_Protein_weights_EA"

chr=$SLURM_ARRAY_TASK_ID

for sumstats_file in "$SUMSTATS_DIR"/*.sumstats.gz; do
  sumstats_base=$(basename "$sumstats_file" .sumstats.gz)

  echo "Running PWAS: $sumstats_base | chr$chr"

  Rscript ./scripts/PWAS.assoc_test.R \
    --sumstats "$sumstats_file" \
    --weights /FUSION/PWAS/data/PWAS_EA/Plasma_Protein_EA_hg19.pos \
    --weights_dir "$WEIGHTS_DIR" \
    --ref_ld_chr "$LDREF_DIR"/1000G.EUR. \
    --chr "$chr" \
    --force_model enet \
    --out "$OUTDIR"/${sumstats_base}.chr${chr}.bat
 
done

