import os
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import numpy as np
from statsmodels.stats.multitest import multipletests
import matplotlib as mpl

# =========================
# Global configuration
# =========================
MAIN_DIR = "./"  # project root directory

DATA_DIR = os.path.join(MAIN_DIR, "data")
RESULT_DIR = os.path.join(MAIN_DIR, "result")

os.makedirs(RESULT_DIR, exist_ok=True)

# Set global font style
mpl.rcParams['font.family'] = 'Times New Roman'
mpl.rcParams['mathtext.fontset'] = 'custom'
mpl.rcParams['mathtext.rm'] = 'Times New Roman'
mpl.rcParams['mathtext.it'] = 'Times New Roman:italic'
mpl.rcParams['mathtext.bf'] = 'Times New Roman:bold'


# =========================
# Data loading
# =========================
data_path = os.path.join(DATA_DIR, "data_61071.csv")
data = pd.read_csv(data_path)


# =========================
# Feature definitions
# =========================
imaging_features = [
    '2ch_MADED', '2ch_MADES', '4ch_MADED', '4ch_TADED', '4ch_MADES', '4ch_TADES',
    '3ch_MADED', '3ch_MADES', '3ch_MADMS',
    'Alpha', 'Beta', 'Theta',
    'AMVT', 'HMVT', 'LAML',
    'Regurgitation_fraction', 'Stroke_volume', 'Regurgitant_volume', 'Net_flow',
    'Aorta_perimeter', 'Max_aorta', 'Min_aorta', 'Aorta_area',
    'Max_velocity', 'Min_velocity'
]

clinical_features = [
    "Gender", "Age",
    "Systolic blood pressure", "BMI", "BSA", "WHR",
    "Cholesterol", "C-reactive protein",
    "HDL cholesterol", "LDL direct",
    "Lipoprotein A", "Triglycerides", "HbA1c"
]


# =========================
# Variable grouping (for plotting structure)
# =========================
categories = {
    'Demographics': ['Gender', 'Age'],
    'Anthropometrics': ["Systolic blood pressure", "BMI", "BSA", "WHR"],
    'Metabolites': [
        "Cholesterol",
        "C-reactive protein",
        "HDL cholesterol",
        "LDL direct",
        "Lipoprotein A",
        "Triglycerides",
        "HbA1c"
    ]
}

colors = {
    'Demographics': 'blue',
    'Anthropometrics': 'green',
    'Metabolites': 'red'
}


# =========================
# Feature display mapping (standardized naming)
# =========================
display_names = {
    'Regurgitation_fraction': 'Regurgitation Fraction',
    'Stroke_volume': 'Stroke Volume',
    'Regurgitant_volume': 'Regurgitant Volume',
    'Net_flow': 'Net Flow',
    'Aorta_perimeter': 'Aortic Perimeter',
    'Max_aorta': 'Aortic Max Diameter',
    'Min_aorta': 'Aortic Min Diameter',
    'Aorta_area': 'Aortic Area',
    'Max_velocity': 'Peak Velocity',
    'Min_velocity': 'Minimum Velocity',

    '2ch_MADED': 'MAD ED (2CH)',
    '2ch_MADES': 'MAD ES (2CH)',
    '3ch_MADED': 'MAD ED (3CH)',
    '3ch_MADES': 'MAD ES (3CH)',
    '3ch_MADMS': 'MAD MS (3CH)',

    '4ch_MADED': 'MAD ED (4CH)',
    '4ch_MADES': 'MAD ES (4CH)',
    '4ch_TADED': 'TAD ED (4CH)',
    '4ch_TADES': 'TAD ES (4CH)',

    'Alpha': r'$\alpha$',
    'Beta': r'$\beta$',
    'Theta': r'$\theta$',

    'AMVT': 'AMVT',
    'HMVT': 'HMVT',
    'LAML': 'LAML'
}


# =========================
# Outlier filtering (IQR method)
# =========================
def quartile_filter(df, col):
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    return df[(df[col] >= (q1 - 1.5 * iqr)) & (df[col] <= (q3 + 1.5 * iqr))]


# =========================
# Regression analysis
# =========================
results = {}

for phenotype in imaging_features:

    df_filtered = quartile_filter(data, phenotype)

    X = df_filtered[clinical_features]
    X = sm.add_constant(X)
    X = X.fillna(X.median())

    y = df_filtered[phenotype]

    model = sm.OLS(y, X).fit()

    results[phenotype] = (
        model.params[1:],        # coefficients
        model.conf_int()[1:],   # confidence intervals
        model.pvalues[1:]       # p-values
    )


# =========================
# Multiple testing correction (FDR)
# =========================
corrected_results = {}

for phenotype, (coef, conf_int, pvals) in results.items():

    rejected, pvals_fdr, _, _ = multipletests(
        pvals,
        alpha=0.05,
        method='fdr_bh'
    )

    corrected_results[phenotype] = {
        "coef": coef,
        "conf_int": conf_int,
        "pvals_fdr": pvals_fdr,
        "significant": rejected
    }


# =========================
# Visualization
# =========================
fig, axes = plt.subplots(5, 5, figsize=(38, 50))
fig.subplots_adjust(hspace=0.25, wspace=0.1)

# feature ordering
sorted_features = []
for cat, vars_ in categories.items():
    sorted_features.extend(vars_)

feature_index = {f: i for i, f in enumerate(sorted_features)}


for idx, (phenotype, data_dict) in enumerate(corrected_results.items()):

    row, col = divmod(idx, 5)
    ax = axes[row, col]

    ax.axvline(0, color='black', linestyle='--', linewidth=1)

    coef = data_dict["coef"]
    conf_int = data_dict["conf_int"]
    sig = data_dict["significant"]

    for i, (c, ci, s) in enumerate(zip(coef, conf_int.values, sig)):

        var = clinical_features[i]
        pos = feature_index.get(var, i)

        category = next(k for k, v in categories.items() if var in v)
        color = colors[category]

        alpha = 0.7 if s else 0.2

        ax.scatter(c, pos, color=color, alpha=alpha, edgecolor='black', marker='D', s=150)
        ax.hlines(pos, ci[0], ci[1], color=color, alpha=alpha, linewidth=4)

    ax.set_yticks(range(len(sorted_features)))

    if col == 0:
        ax.set_yticklabels(sorted_features, fontsize=28)
    else:
        ax.set_yticklabels([])

    ax.set_xlabel("Regression Coefficient", fontsize=30)
    ax.set_title(display_names.get(phenotype, phenotype), fontsize=30)
    ax.tick_params(axis='both', labelsize=25)

    # legend
    handles = [plt.Line2D([0], [0], color=c, lw=6) for c in colors.values()]
    labels = list(categories.keys())
    ax.legend(handles, labels, fontsize=18, framealpha=0.5)


# =========================
# Save figure
# =========================
out_fig = os.path.join(RESULT_DIR, "regression_coefficients.svg")
plt.savefig(out_fig, format='svg', bbox_inches='tight', pad_inches=0)

plt.show()

print(f"Figure saved to: {out_fig}")


# =========================
# Save summary matrix
# =========================
matrix = {}

for phenotype in corrected_results:
    row = {}

    coef = corrected_results[phenotype]["coef"]
    pvals = corrected_results[phenotype]["pvals_fdr"]

    for i, var in enumerate(clinical_features):

        beta = round(coef[i], 3)
        pval = pvals[i]

        star = ""
        if pval < 0.001:
            star = "***"
        elif pval < 0.01:
            star = "**"
        elif pval < 0.05:
            star = "*"

        row[var] = f"{beta}{star} (p={pval:.2e})"

    matrix[phenotype] = row


df_matrix = pd.DataFrame.from_dict(matrix, orient="index")

out_csv = os.path.join(RESULT_DIR, "summary_matrix_fdr_corrected.csv")
df_matrix.to_csv(out_csv)

print(f"Matrix saved to: {out_csv}")