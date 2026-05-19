#!/bin/bash
#SBATCH --job-name=TWAS-chr-enet
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=120:00:00
#SBATCH --output=/FUSION/TWAS-25/output/02-2_%A_%a.out
#SBATCH --error=/FUSION/TWAS-25/output/02-2_%A_%a.err
#SBATCH --array=1-22

source ~/.bashrc
conda activate R-4.4.0

LDREF_DIR="/FUSION/TWAS/data/LDREF"
OUTDIR="/FUSION/TWAS-25/result-enet"
SUMSTATS_DIR="/FUSION/TWAS-25/sumstats_cleaned"
WEIGHTS_DIR="/FUSION/TWAS/data"

chr=$SLURM_ARRAY_TASK_ID


tissues=("GTExv8.EUR.Heart_Atrial_Appendage" "GTExv8.EUR.Heart_Left_Ventricle" "GTExv8.EUR.Artery_Aorta" "GTExv8.EUR.Artery_Coronary" "GTExv8.EUR.Whole_Blood")


for sumstats_file in "$SUMSTATS_DIR"/*.sumstats.gz; do
  sumstats_base=$(basename "$sumstats_file" .sumstats.gz)

  for pos_file in "$WEIGHTS_DIR"/*.pos; do
    tissue=$(basename "$pos_file" .pos)

    
        if [[ " ${tissues[@]} " =~ " ${tissue} " ]]; then
            echo "Running TWAS: $sumstats_base | $tissue | chr$chr"

            Rscript /fusion_twas-master/FUSION.assoc_test.R \
              --sumstats "$sumstats_file" \
              --weights "$pos_file" \
              --weights_dir "$WEIGHTS_DIR" \
              --ref_ld_chr "$LDREF_DIR"/1000G.EUR. \
              --chr "$chr" \
              --force_model enet \
              --out "$OUTDIR"/${sumstats_base}.${tissue}.chr${chr}.dat
        fi
  done
done
