import os
import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.api import OLS, add_constant
from statsmodels.stats.multitest import multipletests
import matplotlib as mpl

# =========================
# Global configuration
# =========================
MAIN_DIR = "./"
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
# Load dataset
# =========================
data_path = os.path.join(DATA_DIR, "data_61071.csv")
data = pd.read_csv(data_path)

# Remove subject ID column if exists
if 'eid' in data.columns:
    data.drop('eid', axis=1, inplace=True)


# =========================
# Covariates (adjustment variables)
# =========================
covariates = ['Age', 'Gender', 'BSA']


# =========================
# Imaging phenotype list
# =========================
phenotypes = [
    '2ch_MADED', '2ch_MADES',
    '4ch_MADED', '4ch_TADED', '4ch_MADES', '4ch_TADES',
    '3ch_MADED', '3ch_MADES', '3ch_MADMS',
    'Alpha', 'Beta', 'Theta',
    'AMVT', 'HMVT', 'LAML',
    'Regurgitation_fraction', 'Stroke_volume',
    'Regurgitant_volume', 'Net_flow',
    'Aorta_perimeter', 'Max_aorta', 'Min_aorta',
    'Aorta_area', 'Max_velocity', 'Min_velocity'
]


# =========================
# Display names (standardized scientific naming)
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
    'Theta': r'$\theta$'
}


# =========================
# Outlier handling (IQR method)
# =========================
def handle_outliers(series):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    s = series.copy()
    s[(s < lower) | (s > upper)] = np.nan
    return s


# Apply outlier filtering
data[phenotypes] = data[phenotypes].apply(handle_outliers)


# =========================
# Residual computation (covariate adjustment)
# =========================
residuals_df = pd.DataFrame(index=data.index)

for col in phenotypes:

    tmp = data[[col] + covariates].dropna()

    if len(tmp) > 10:
        y = tmp[col]
        X = add_constant(tmp[covariates])

        model = OLS(y, X).fit()
        residuals_df.loc[tmp.index, col] = model.resid


# =========================
# Correlation matrix
# =========================
corr_matrix = residuals_df.corr()


# =========================
# P-value matrix (Pearson correlation)
# =========================
p_matrix = pd.DataFrame(
    np.ones_like(corr_matrix),
    index=corr_matrix.index,
    columns=corr_matrix.columns
)

for i in range(len(phenotypes)):
    for j in range(i):

        x = residuals_df[phenotypes[i]]
        y = residuals_df[phenotypes[j]]

        idx = x.dropna().index.intersection(y.dropna().index)

        if len(idx) > 2:
            r, p = stats.pearsonr(x.loc[idx], y.loc[idx])
            p_matrix.iloc[i, j] = p
            p_matrix.iloc[j, i] = p


# =========================
# FDR correction
# =========================
lower_idx = np.tril_indices_from(p_matrix, k=-1)
raw_p = p_matrix.values[lower_idx]

_, fdr_p, _, _ = multipletests(raw_p, method='fdr_bh')

p_fdr = p_matrix.copy()
p_fdr.values[lower_idx] = fdr_p
p_fdr.values[(lower_idx[1], lower_idx[0])] = fdr_p


# Apply display names
corr_matrix.rename(index=display_names, columns=display_names, inplace=True)
p_fdr.rename(index=display_names, columns=display_names, inplace=True)


# =========================
# Plot correlation heatmap
# =========================
mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

plt.figure(figsize=(12, 10))

ax = sns.heatmap(
    corr_matrix,
    mask=mask,
    cmap='coolwarm',
    vmin=-1,
    vmax=1,
    square=True,
    linewidths=0.5
)

# Colorbar formatting
cbar = ax.collections[0].colorbar
cbar.ax.tick_params(labelsize=14)


# =========================
# Add significance stars
# =========================
for i in range(len(corr_matrix.columns)):
    for j in range(i):

        p_val = p_fdr.iloc[i, j]

        if p_val < 0.001:
            star = '*'
        else:
            star = ''

        if star:
            ax.text(
                j + 0.5,
                i + 0.75,
                star,
                ha='center',
                va='center',
                fontsize=14,
                color='black'
            )


# Axis formatting
plt.xticks(rotation=45, ha='right', fontsize=15)
plt.yticks(fontsize=15)
plt.tick_params(axis='both', direction='out')


# =========================
# Save figure
# =========================
out_fig = os.path.join(RESULT_DIR, "phenotype_correlation_matrix.svg")

plt.tight_layout()
plt.savefig(out_fig, format='svg', bbox_inches='tight')
plt.show()

print(f"Figure saved to: {out_fig}")


# =========================
# Save filtered correlation table
# =========================
threshold = 0.1
filtered = pd.DataFrame('', index=corr_matrix.index, columns=corr_matrix.columns)

for i in range(len(phenotypes)):
    for j in range(len(phenotypes)):

        r = corr_matrix.iloc[i, j]

        if abs(r) > threshold:

            p_val = p_fdr.iloc[i, j]

            if p_val < 0.001:
                star = '***'
            elif p_val < 0.01:
                star = '**'
            elif p_val < 0.05:
                star = '*'
            else:
                star = ''

            filtered.iloc[i, j] = f"{r:.2f}{star}"


out_csv = os.path.join(RESULT_DIR, "phenotype_correlation_filtered.csv")
filtered.to_csv(out_csv)

print(f"Filtered table saved to: {out_csv}")