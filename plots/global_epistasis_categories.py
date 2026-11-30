# %%
import sys
sys.path.append("..")   # fix to import modules from root
from src.general_imports import *
from src.aux import *
from src.survival_predictor_aux import *
from scipy.stats import linregress
import ast


# Import results
with open('../exports/all_processed_with_deterministic.pk', 'rb') as f:
    cohort = pk.load(f)

summary = pd.read_csv('../results/mutation_df.csv', index_col=0)
summary['log_fitness'] = np.log(summary.fitness)
# normalise_parameter(summary, 'log_fitness')

# convert clonal structure to tuple (needed for grouping)
summary['clonal_structure'] = summary['clonal_structure'].apply(eval)
summary['clonal_structure_tuple'] = summary['clonal_structure'].apply(tuple)
summary['cs_tuple_genes'] = summary.clonal_structure_tuple.map(lambda x: tuple([m.split(' ')[0] for m in x]))
summary[summary.PreferredSymbol=='PPM1D']

cs_df = summary.groupby(['compound_id', 'cs_tuple_genes']).mean(numeric_only=True)
cs_df = cs_df.reset_index()

fitness_dict = summary[['PreferredSymbol', 'fitness']].groupby('PreferredSymbol').mean().to_dict()['fitness']

df = pd.DataFrame(columns=['mut_gene', 'PreferredSymbol', 'fitness', 'log_fitness'])
for filtered_gene in summary.PreferredSymbol.unique():
    # node colors

    # Calculate normalized node colors
    for i, row in cs_df.iterrows():
        gene_tuple = row.cs_tuple_genes
        if filtered_gene in gene_tuple:
            gene_list = list(gene_tuple)
            gene_list.remove(filtered_gene)
            if len(gene_list) == 0:
                df = pd.concat([df,
                                    pd.DataFrame({
                                        'mut_gene': filtered_gene,
                                        'PreferredSymbol': 'single',
                                                'fitness':[row.fitness],
                                                'log_fitness': [row.log_fitness]})],
                                                ignore_index=True)
            else:
                # add an instance of co-occurrence only one per co-mutation
                for gene in set(gene_list):
                    df = pd.concat([df,
                                        pd.DataFrame({
                                            'mut_gene': filtered_gene,
                                            'PreferredSymbol': [gene],
                                            'fitness':[row.fitness],
                                        'log_fitness': [row.log_fitness]})], ignore_index=True)


    df = df[df.PreferredSymbol != 'single']
    df['ref_fitness'] = df['PreferredSymbol'].map(fitness_dict)
    df['diff_fitness']= df['fitness'] - df['ref_fitness']

df['global_epistasis_pvalue'] = np.nan
df['global_epistasis_rvalue'] = np.nan
for mut_gene in df.mut_gene.unique():
    filtered_df = df[df.mut_gene == mut_gene]
    if (filtered_df.PreferredSymbol.unique().shape[0]>1 and len(filtered_df)>5):
        regr = linregress(filtered_df.ref_fitness, filtered_df.diff_fitness)
        df.loc[df.mut_gene == mut_gene, 'global_epistasis_pvalue'] = regr.pvalue
        df.loc[df.mut_gene == mut_gene, 'global_epistasis_rvalue'] = regr.rvalue
        df.loc[df.mut_gene == mut_gene, 'global_epistasis_slope'] = regr.slope

fig, ax = plt.subplots()

sns.scatterplot(data=df, x='ref_fitness', y='diff_fitness', ax=ax)
sns.regplot(data=df, x='ref_fitness', y='diff_fitness', color='red', scatter=False, ax=ax)
# ax.set_ylim(-0.15, 0.4)
ax.set_xlim(0,0.3)
ax.set_xlabel('Avg fitness of co-mutant gene')
ax.set_ylabel('Fitness difference')

regr = linregress(df.ref_fitness, df.diff_fitness)
plt.title(f'Slope: {regr.slope:.2f}\n' 
          + f'R\u00b2: {regr.rvalue**2:.2f}, P-value:{regr.pvalue:.2f} ')
sns.despine()
regr

plt.savefig('../plots/Figure 3/global_epistasis.png', transparent=True, dpi=200)
plt.savefig('../plots/Figure 3/global_epistasis.svg')
plt.show()

df.to_csv('global_epistasis.csv')


# %%


# =====================================
# Category map
# =====================================
inverse_gene_categories = {
    "ASXL1": "Epigenetic Regulation",
    "TET2": "Epigenetic Regulation",
    "DNMT3A": "Epigenetic Regulation",
    "SF3B1": "RNA Splicing",
    "PPM1D": "Signal Transduction",
    "TP53": "Transcription Factor",
    "CBL": "Signal Transduction",
    "SRSF2": "RNA Splicing",
    "NOTCH1": "Signal Transduction",
    "JAK2": "Signal Transduction",
    "CREBBP": "Epigenetic Regulation",
    "BCORL1": "Transcription Factor",
    "KRAS": "Signal Transduction",
    "U2AF1": "RNA Splicing",
    "BRCC3": "Chromatin Structure",
    "STAG2": "Chromatin Structure",
    "WT1": "Transcription Factor",
    "GNAS": "Signal Transduction",
    "ZRSR2": "U12",
    "EZH2": "Epigenetic Regulation",
    "ZNF318": "Transcription Factor",
    "RAD21": "Chromatin Structure",
    "SMC1A": "Chromatin Structure",
    "CUX1": "Transcription Factor",
    "KDM6A": "Epigenetic Regulation",
    "GNB1": "Signal Transduction",
    "LUC7L2": "RNA Splicing",
    "SMC3": "Chromatin Structure",
    "NRAS": "Signal Transduction",
    "U2AF2": "RNA Splicing",
    "CEBPA": "Transcription Factor",
    "PTPN11": "Signal Transduction",
    "SH2B3": "Signal Transduction",
    "CTCF": "Chromatin Structure",
    "NF1": "Signal Transduction",
    "PRPF40B": "RNA Splicing",
    "PHF6": "Epigenetic Regulation",
    "BRAF": "Signal Transduction",
    "MPL": "Signal Transduction",
    "IDH1": "Epigenetic Regulation",
    "RUNX1": "Transcription Factor",
    "IDH2": "Epigenetic Regulation",
    "ZBTB33": "Transcription Factor",
    "ETV6": "Transcription Factor",
    "SF3A1": "RNA Splicing",
    "PTEN": "Signal Transduction",
    "GATA2": "Transcription Factor",
    "CALR": "Signal Transduction",
    "KMT2A": "Epigenetic Regulation",
    "BCOR": "Transcription Factor",
    "CSF3R": "Signal Transduction",
    "KIT": "Signal Transduction",
    "SF1": "RNA Splicing",
    "FLT3": "Signal Transduction",
}


# =====================================
# Helpers
# =====================================
def parse_clonal_structure(value):
    if isinstance(value, (list, tuple)):
        return tuple(value)
    if pd.isna(value):
        return tuple()
    return tuple(ast.literal_eval(value))


def mutation_to_gene(mutation):
    return str(mutation).split(" ")[0]


def mutation_to_category(mutation):
    gene = mutation_to_gene(mutation)
    return inverse_gene_categories.get(gene)


# %%
# Import results
with open("../exports/all_processed_with_deterministic.pk", "rb") as f:
    cohort = pk.load(f)

summary = pd.read_csv("../results/mutation_df.csv", index_col=0).copy()
summary["log_fitness"] = np.log(summary["fitness"])

# Safer parsing than eval
summary["clonal_structure"] = summary["clonal_structure"].apply(parse_clonal_structure)
summary["clonal_structure_tuple"] = summary["clonal_structure"].apply(tuple)

# gene-level tuple
summary["cs_tuple_genes"] = summary["clonal_structure_tuple"].apply(
    lambda x: tuple(mutation_to_gene(m) for m in x)
)

# category-level tuple
summary["cs_tuple_categories"] = summary["clonal_structure_tuple"].apply(
    lambda x: tuple(
        c for c in (mutation_to_category(m) for m in x)
        if c is not None
    )
)

summary["gene_category"] = summary["PreferredSymbol"].map(inverse_gene_categories)

# Optional: inspect one gene
summary[summary.PreferredSymbol == "PPM1D"]

# =====================================
# Aggregate at category-clonal-structure level
# =====================================
cs_df = (
    summary.groupby(["compound_id", "cs_tuple_categories"])
    .mean(numeric_only=True)
    .reset_index()
)

# Baseline fitness per gene category
category_fitness_dict = (
    summary.dropna(subset=["gene_category"])
    .groupby("gene_category")["fitness"]
    .mean()
    .to_dict()
)


# =====================================
# Build long dataframe for category-level epistasis
# =====================================
rows = []

for filtered_category in sorted(summary["gene_category"].dropna().unique()):
    for row in cs_df.itertuples(index=False):
        cat_tuple = row.cs_tuple_categories

        if filtered_category not in cat_tuple:
            continue

        other_categories = list(cat_tuple)
        other_categories.remove(filtered_category)

        # Skip singletons for this analysis, since you later compare to ref_fitness
        # and you were removing 'single' anyway
        if len(other_categories) == 0:
            continue

        # Add one instance per unique co-category
        for co_category in set(other_categories):
            rows.append(
                {
                    "mut_category": filtered_category,
                    "co_category": co_category,
                    "fitness": row.fitness,
                    "log_fitness": row.log_fitness,
                }
            )

df = pd.DataFrame(rows)

# Remove rows where co-category could not be mapped or baseline is missing
df["ref_fitness"] = df["co_category"].map(category_fitness_dict)
df = df.dropna(subset=["ref_fitness"]).copy()

# Effect relative to average fitness of co-mutant category
df["diff_fitness"] = df["fitness"] - df["ref_fitness"]


# =====================================
# Per-category global epistasis regression
# =====================================
df["global_epistasis_pvalue"] = np.nan
df["global_epistasis_rvalue"] = np.nan
df["global_epistasis_slope"] = np.nan

for mut_category in df["mut_category"].unique():
    filtered_df = df[df["mut_category"] == mut_category]

    if filtered_df["co_category"].nunique() > 1 and len(filtered_df) > 5:
        regr = linregress(filtered_df["ref_fitness"], filtered_df["diff_fitness"])

        mask = df["mut_category"] == mut_category
        df.loc[mask, "global_epistasis_pvalue"] = regr.pvalue
        df.loc[mask, "global_epistasis_rvalue"] = regr.rvalue
        df.loc[mask, "global_epistasis_slope"] = regr.slope


# =====================================
# Summary table: one row per mut_category
# =====================================
category_summary = (
    df.dropna(subset=["global_epistasis_pvalue"])
    .groupby("mut_category", as_index=False)
    .agg(
        n_points=("mut_category", "size"),
        n_co_categories=("co_category", "nunique"),
        global_epistasis_slope=("global_epistasis_slope", "first"),
        global_epistasis_rvalue=("global_epistasis_rvalue", "first"),
        global_epistasis_pvalue=("global_epistasis_pvalue", "first"),
    )
    .sort_values("global_epistasis_rvalue")
)

print(category_summary)


# =====================================
# Global pooled plot across all category-level points
# =====================================
filtered_df = df.dropna(subset=["global_epistasis_pvalue"]).copy()

fig, ax = plt.subplots(figsize=(6, 5))

sns.scatterplot(
    data=filtered_df,
    x="ref_fitness",
    y="diff_fitness",
    hue="mut_category",
    ax=ax,
)

sns.regplot(
    data=filtered_df,
    x="ref_fitness",
    y="diff_fitness",
    scatter=False,
    color="red",
    ax=ax,
)

ax.set_xlim(0, 0.3)
ax.set_xlabel("Average fitness of co-mutant category")
ax.set_ylabel("Fitness difference")

regr = linregress(filtered_df["ref_fitness"], filtered_df["diff_fitness"])
ax.set_title(
    f"Slope: {regr.slope:.2f}\n"
    f"R²: {regr.rvalue**2:.2f}, P-value: {regr.pvalue:.2g}"
)

sns.despine()
plt.tight_layout()
plt.savefig("../plots/Figure 3/global_epistasis_by_category.png", dpi=300)
plt.savefig("../plots/Figure 3/global_epistasis_by_category.svg")
plt.show()


# %%
# =====================================
# Grid plot: one panel per mutated category
# =====================================
unique_categories = category_summary["mut_category"].tolist()
n_categories = len(unique_categories)
n_cols = 3
n_rows = int(np.ceil(n_categories / n_cols))

fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4 * n_rows), squeeze=False)
axes = axes.flatten()

for i, category in enumerate(unique_categories):
    ax = axes[i]
    category_data = filtered_df[filtered_df["mut_category"] == category]

    sns.scatterplot(
        data=category_data,
        x="ref_fitness",
        y="diff_fitness",
        ax=ax,
    )

    sns.regplot(
        data=category_data,
        x="ref_fitness",
        y="diff_fitness",
        ax=ax,
        ci=90,
        scatter=False,
        color="red",
    )

    slope = category_data["global_epistasis_slope"].iloc[0]
    pvalue = category_data["global_epistasis_pvalue"].iloc[0]
    rvalue = category_data["global_epistasis_rvalue"].iloc[0]

    ax.set_title(
        f"{category}\nSlope: {slope:.2f} | R²: {rvalue**2:.2f} | p={pvalue:.3g}",
        y=0.96,
    )
    ax.set_ylim(-0.2, 0.4)
    ax.set_xlim(0, 0.3)
    ax.set_xlabel("Avg fitness of co-mutant category")
    ax.set_ylabel("Fitness difference")
    ax.axhline(y=0, color="grey", linestyle="--", alpha=0.7)

# Hide unused axes
for i in range(n_categories, len(axes)):
    axes[i].set_visible(False)

sns.despine()
plt.tight_layout()
plt.savefig("../plots/Figure 3/global_epistasis_grid_by_category.png", dpi=300, transparent=True)
plt.savefig("../plots/Figure 3/global_epistasis_grid_by_category.svg")
plt.show()
# %%
