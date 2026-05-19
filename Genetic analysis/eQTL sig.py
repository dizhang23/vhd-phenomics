import pandas as pd
import gzip
import os

# -----------------------------
# Path configuration
# -----------------------------

# Directory containing GTEx eQTL files
eqtl_dir = "./data/GTEx_Analysis_v8_eQTL"

# Directory containing group input files
group_dir = "./result/del-pro"

# Directory for saving output results
output_dir = "./output_eqtl_result"

os.makedirs(output_dir, exist_ok=True)

# -----------------------------
# GTEx eQTL file list
# -----------------------------
eqtl_files = {
    "Whole_Blood": "Whole_Blood.v8.signif_variant_gene_pairs.txt.gz",
    "Heart_Left_Ventricle": "Heart_Left_Ventricle.v8.signif_variant_gene_pairs.txt.gz",
    "Heart_Atrial_Appendage": "Heart_Atrial_Appendage.v8.signif_variant_gene_pairs.txt.gz",
    "Artery_Coronary": "Artery_Coronary.v8.signif_variant_gene_pairs.txt.gz",
    "Artery_Aorta": "Artery_Aorta.v8.signif_variant_gene_pairs.txt.gz"
}

# Group labels
groups = ["A", "M", "T"]

# -----------------------------
# Load all eQTL datasets
# -----------------------------
eqtl_all = {}

for tissue, filename in eqtl_files.items():

    file_path = os.path.join(eqtl_dir, filename)

    print(f"Reading {tissue} ({file_path}) ...")

    with gzip.open(file_path, "rt") as gz:

        df = pd.read_csv(
            gz,
            sep="\t",
            usecols=["variant_id", "min_pval_nominal"],
            dtype=str
        )

        df["min_pval_nominal"] = pd.to_numeric(
            df["min_pval_nominal"],
            errors="coerce"
        )

    eqtl_all[tissue] = df

    print(f"Loaded {len(df):,} variant-gene pairs from {tissue}\n")

# Concatenate all tissues
eqtl_concat = pd.concat(eqtl_all.values(), ignore_index=True)

# Extract the minimum p-value across all tissues
eqtl_minp_all = (
    eqtl_concat
    .groupby("variant_id", as_index=False)["min_pval_nominal"]
    .min()
)

# -----------------------------
# Define processing function
# -----------------------------
def process_group(group_name):

    input_file = os.path.join(
        group_dir,
        f"{group_name}_group_genes_filtered_by_symbol_min_dist.tsv"
    )

    print(f"\nProcessing {group_name}-group ({input_file}) ...")

    # Load group SNP-gene mapping
    df = pd.read_csv(input_file, sep="\t", dtype=str)

    df = df[["symbol", "variant_id"]].dropna()

    # ---------------------------------
    # Combined analysis across tissues
    # ---------------------------------
    merged_all = pd.merge(
        df,
        eqtl_minp_all,
        on="variant_id",
        how="left"
    )

    result_all = (
        merged_all
        .groupby("symbol", as_index=False)["min_pval_nominal"]
        .min()
    )

    result_all.columns = ["gene", "p"]

    result_all = (
        result_all
        .dropna(subset=["p"])
        .sort_values("p")
    )

    all_output_file = os.path.join(
        output_dir,
        f"{group_name}_group_eqtl_minp.txt"
    )

    result_all.to_csv(
        all_output_file,
        sep="\t",
        index=False
    )

    print(f"Saved combined result: {all_output_file} ({len(result_all)} genes)")

    # ---------------------------------
    # Tissue-specific analysis
    # ---------------------------------
    for tissue, eqtl_df in eqtl_all.items():

        merged_tissue = pd.merge(
            df,
            eqtl_df,
            on="variant_id",
            how="left"
        )

        result_tissue = (
            merged_tissue
            .groupby("symbol", as_index=False)["min_pval_nominal"]
            .min()
        )

        result_tissue.columns = ["gene", "p"]

        result_tissue = (
            result_tissue
            .dropna(subset=["p"])
            .sort_values("p")
        )

        tissue_output_file = os.path.join(
            output_dir,
            f"{group_name}_group_eqtl_minp_{tissue}.txt"
        )

        result_tissue.to_csv(
            tissue_output_file,
            sep="\t",
            index=False
        )

        print(f"   ↳ {tissue}: {len(result_tissue)} genes saved")


# -----------------------------
# Run analysis
# -----------------------------
for group in groups:
    process_group(group)