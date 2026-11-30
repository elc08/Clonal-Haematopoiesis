# %%
import sys
sys.path.append("..")   # fix to import modules from root
from src.general_imports import *
from src.aux import *
from src.survival_predictor_aux import *
from statannotations.Annotator import Annotator


import pickle as pk
# Import results
with open('../exports/all_processed_with_deterministic.pk', 'rb') as f:
    cohort = pk.load(f)

summary = pd.read_csv('../results/mutation_df.csv', index_col=0)
summary['log_fitness'] = np.log(summary.fitness)

# convert clonal structure to tuple (needed for grouping)
summary['clonal_structure'] = summary['clonal_structure'].apply(eval)
summary['clonal_structure_tuple'] = summary['clonal_structure'].apply(tuple)
summary['cs_tuple_genes'] = summary.clonal_structure_tuple.map(lambda x: tuple([m.split(' ')[0] for m in x]))
summary['log_fitness'] = np.log(summary.fitness)


cs_df = summary.groupby(['compound_id', 'cs_tuple_genes']).mean(numeric_only=True)
cs_df = cs_df.reset_index()

# Create categories:
inverse_gene_categories = {
    # Existing genes remain unchanged
    'ASXL1': 'Epigenetic Regulation',
    'TET2': 'Epigenetic Regulation',
    'DNMT3A': 'Epigenetic Regulation',
    'SF3B1': 'RNA Splicing',
    'PPM1D': 'Signal Transduction',
    'TP53': 'Transcription Factor',
    'CBL': 'Signal Transduction',
    'SRSF2': 'RNA Splicing',
    'NOTCH1': 'Signal Transduction',
    'JAK2': 'Signal Transduction',
    'CREBBP': 'Epigenetic Regulation',
    'BCORL1': 'Transcription Factor',
    'KRAS': 'Signal Transduction',
    'U2AF1': 'RNA Splicing',
    'BRCC3': 'Chromatin Structure',
    'STAG2': 'Chromatin Structure',
    'WT1': 'Transcription Factor',
    'GNAS': 'Signal Transduction',
    'ZRSR2': 'U12',
    'EZH2': 'Epigenetic Regulation',
    'ZNF318': 'Transcription Factor',
    'RAD21': 'Chromatin Structure',
    'SMC1A': 'Chromatin Structure',
    'CUX1': 'Transcription Factor',
    'KDM6A': 'Epigenetic Regulation',
    'GNB1': 'Signal Transduction',
    'LUC7L2': 'RNA Splicing',
    'SMC3': 'Chromatin Structure',
    'NRAS': 'Signal Transduction',
    'U2AF2': 'RNA Splicing',
    'CEBPA': 'Transcription Factor',
    'PTPN11': 'Signal Transduction',
    'SH2B3': 'Signal Transduction',
    'CTCF': 'Chromatin Structure',
    'NF1': 'Signal Transduction',
    'PRPF40B': 'RNA Splicing',
    'PHF6': 'Epigenetic Regulation',
    'BRAF': 'Signal Transduction',
    'MPL': 'Signal Transduction',
    'IDH1': 'Epigenetic Regulation',
    'RUNX1': 'Transcription Factor',
    'IDH2': 'Epigenetic Regulation',
    'ZBTB33': 'Transcription Factor',
    'ETV6': 'Transcription Factor',
    'SF3A1': 'RNA Splicing',
    'PTEN': 'Signal Transduction',
    'GATA2': 'Transcription Factor',
    'CALR': 'Signal Transduction',
    'KMT2A': 'Epigenetic Regulation',
    'BCOR': 'Transcription Factor',
    'CSF3R': 'Signal Transduction',
    'KIT': 'Signal Transduction',
    'SF1': 'RNA Splicing',
    'FLT3': 'Signal Transduction'
}

splicing_genes = [a for a, i in inverse_gene_categories.items() if i =='RNA Splicing']

# %%
filtered_gene = 'DNMT3A'
min_mut = 1

# node colors
df = pd.DataFrame(columns=['PreferredSymbol', 'fitness', 'log_fitness'])

# Calculate normalized node colors
for i, row in cs_df.iterrows():
    gene_tuple = row.cs_tuple_genes
    if filtered_gene in gene_tuple:
        gene_list = list(gene_tuple)
        gene_list.remove(filtered_gene)

        alt_gene_list = [g if g not in splicing_genes else 'RNA Splicing' for g in gene_list]

        if len(gene_list) == 0:
            df = pd.concat(
                [
                    df,
                    pd.DataFrame(
                        {
                            'PreferredSymbol': ['single'],
                            'fitness': [row.fitness],
                            'log_fitness': [row.log_fitness]
                        }
                    )
                ],
                ignore_index=True
            )
        else:
            # add an instance of co-occurrence only one per co-mutation
            for gene in set(gene_list):
                if gene in splicing_genes:
                    gene = 'RNA Splicing'
                df = pd.concat(
                    [
                        df,
                        pd.DataFrame(
                            {
                                'PreferredSymbol': [gene],
                                'fitness': [row.fitness],
                                'log_fitness': [row.log_fitness]
                            }
                        )
                    ],
                    ignore_index=True
                )

gene_counts = df.PreferredSymbol.value_counts()
keep_genes = [g for g, v in gene_counts.items() if v > min_mut]
df = df[df.PreferredSymbol.isin(keep_genes)].copy()

# counts for annotation
counts = df['PreferredSymbol'].value_counts()

order = df.groupby(by='PreferredSymbol').mean(numeric_only=True).sort_values(
    by='log_fitness', ascending=True
).index

# Statistical testing versus "single"
pairs = [(x, 'single') for x in df.PreferredSymbol.unique() if x != 'single']
ps = []

for p in pairs:
    s, p_value = stats.brunnermunzel(
        df[df.PreferredSymbol == p[0]].log_fitness,
        df[df.PreferredSymbol == p[1]].log_fitness
    )
    print(p, len(df[df.PreferredSymbol == p[0]]), p_value)
    ps.append(p_value)

ps = np.array(ps)
ps = stats.false_discovery_control(ps, method='bh')
significant_pairs = [pairs[i] for i in np.argwhere(ps < 0.05).flatten()]
significant_categories = {p[0] for p in significant_pairs}

# =====================================
# Ad hoc print: logFC for significant associations
# =====================================
print("\nSignificant associations:\n")

for co, single in significant_pairs:
    single_vals = df.loc[df["PreferredSymbol"] == "single", "log_fitness"].dropna()
    co_vals = df.loc[df["PreferredSymbol"] == co, "log_fitness"].dropna()

    if len(single_vals) == 0 or len(co_vals) == 0:
        continue

    single_med = single_vals.median()
    co_med = co_vals.median()
    logFC = co_med - single_med

    print(
        f"{filtered_gene}: single vs {co}\n"
        f"  logFC = {logFC:.2f}\n"
        f"  median log_fitness: single={single_med:.4f}, {co}={co_med:.4f}\n"
        f"  FDR = {ps[pairs.index((co, 'single'))]:.3g}\n"
    )

# Color mapping:
# - "single" -> seaborn color 0
# - significant categories -> seaborn color 1
# - all others -> lightgrey
base_colors = sns.color_palette()
palette = {
    g: (
        base_colors[0] if g == 'single'
        else base_colors[1] if g in significant_categories
        else 'lightgrey'
    )
    for g in order
}

# --- target visual box width ---
dpi = 200                # must match savefig dpi
box_width_px = 80        # width per category (adjust once)
margin_px = 220          # space for margins / y-axis / padding
fig_height_in = 4        # keep constant

n_boxes = len(order)

fig_width_in = (margin_px + n_boxes * box_width_px) / dpi

fig, ax = plt.subplots(figsize=(fig_width_in, fig_height_in), dpi=dpi)
ax = sns.boxplot(
    data=df,
    x='PreferredSymbol',
    y='log_fitness',
    showmeans=True,
    order=order,
    palette=palette,
    width=0.6,
    ax=ax
)


# add sample size to x labels
ax.set_xticklabels([f"{g} (n={counts[g]})" for g in order], rotation=45, ha='right')

if len(significant_pairs) > 0:
    annotator = Annotator(
        ax,
        significant_pairs,
        data=df,
        x='PreferredSymbol',
        y='log_fitness',
        order=order
    )
    annotator.configure(test='Brunner-Munzel', text_format='simple', loc='inside')
    annotator.apply_and_annotate()

sns.despine()
plt.title(f'{filtered_gene} context specific\nfitness differences')
plt.xlabel('')
plt.ylabel('Log Fitness')

change_boxplot_opacity(ax, 0.7)

plt.savefig(
    f'../plots/Supp Figure 3/network_differences_{filtered_gene}.png',
    bbox_inches='tight',
    transparent=True,
    dpi=200
)
# %%


summary = pd.read_csv('../results/mutation_df.csv', index_col=0)
summary['log_fitness'] = np.log(summary.fitness)

min_mut = 4

# Create categories:
inverse_gene_categories = {
    # Existing genes remain unchanged
    'ASXL1': 'Epigenetic Regulation',
    'TET2': 'Epigenetic Regulation',
    'DNMT3A': 'Epigenetic Regulation',
    'SF3B1': 'RNA Splicing',
    'PPM1D': 'Signal Transduction',
    'TP53': 'Transcription Factor',
    'CBL': 'Signal Transduction',
    'SRSF2': 'RNA Splicing',
    'NOTCH1': 'Signal Transduction',
    'JAK2': 'Signal Transduction',
    'CREBBP': 'Epigenetic Regulation',
    'BCORL1': 'Transcription Factor',
    'KRAS': 'Signal Transduction',
    'U2AF1': 'RNA Splicing',
    'BRCC3': 'Chromatin Structure',
    'STAG2': 'Chromatin Structure',
    'WT1': 'Transcription Factor',
    'GNAS': 'Signal Transduction',
    'ZRSR2': 'U12',
    'EZH2': 'Epigenetic Regulation',
    'ZNF318': 'Transcription Factor',
    'RAD21': 'Chromatin Structure',
    'SMC1A': 'Chromatin Structure',
    'CUX1': 'Transcription Factor',
    'KDM6A': 'Epigenetic Regulation',
    'GNB1': 'Signal Transduction',
    'LUC7L2': 'RNA Splicing',
    'SMC3': 'Chromatin Structure',
    'NRAS': 'Signal Transduction',
    'U2AF2': 'RNA Splicing',
    'CEBPA': 'Transcription Factor',
    'PTPN11': 'Signal Transduction',
    'SH2B3': 'Signal Transduction',
    'CTCF': 'Chromatin Structure',
    'NF1': 'Signal Transduction',
    'PRPF40B': 'RNA Splicing',
    'PHF6': 'Epigenetic Regulation',
    'BRAF': 'Signal Transduction',
    'MPL': 'Signal Transduction',
    'IDH1': 'Epigenetic Regulation',
    'RUNX1': 'Transcription Factor',
    'IDH2': 'Epigenetic Regulation',
    'ZBTB33': 'Transcription Factor',
    'ETV6': 'Transcription Factor',
    'SF3A1': 'RNA Splicing',
    'PTEN': 'Signal Transduction',
    'GATA2': 'Transcription Factor',
    'CALR': 'Signal Transduction',
    'KMT2A': 'Epigenetic Regulation',
    'BCOR': 'Transcription Factor',
    'CSF3R': 'Signal Transduction',
    'KIT': 'Signal Transduction',
    'SF1': 'RNA Splicing',
    'FLT3': 'Signal Transduction'
}

summary['gene_category'] = summary.PreferredSymbol.map(inverse_gene_categories)

# convert clonal structure to tuple (needed for grouping)
summary['clonal_structure'] = summary['clonal_structure'].apply(eval)
summary['clonal_structure_tuple'] = summary['clonal_structure'].apply(tuple)
summary['cs_tuple_genes'] = summary.clonal_structure_tuple.map(lambda x: tuple([inverse_gene_categories[
    m.split(' ')[0]] for m in x]))


cs_df = summary.groupby(['compound_id', 'cs_tuple_genes']).mean(numeric_only=True)
cs_df = cs_df.reset_index()

gene_categories_list = list(summary.gene_category.unique())

global_df = pd.DataFrame(columns=['REF', 'CO', 'fitness', 'log_fitness'])

pairs = []

filtered_gene='Epigenetic Regulation'
for filtered_gene in gene_categories_list:
    # initialize a gene-specific 
    focused_df = pd.DataFrame(columns=['REF', 'CO', 'fitness', 'log_fitness'])
    focused_pairs = []
    # Calculate normalized node colors
    for i, row in cs_df.iterrows():
        gene_tuple = row.cs_tuple_genes
        if filtered_gene in gene_tuple:
            gene_list = list(gene_tuple)
            gene_list.remove(filtered_gene)
            if len(gene_list) == 0:
                focused_df = pd.concat([focused_df,
                                pd.DataFrame({'REF': filtered_gene,
                                            'CO': 'Single',
                                            'fitness':[row.fitness],
                                            'log_fitness': [row.log_fitness]})],
                                            ignore_index=True)
            else:
                # add an instance of co-occurrence only one per co-mutation
                for gene in set(gene_list):
                    focused_df = pd.concat([focused_df,
                                    pd.DataFrame({'REF': filtered_gene,
                                                'CO': gene,
                                                'fitness':[row.fitness],
                                                'log_fitness': [row.log_fitness]})],
                                                ignore_index=True)
    
    gene_counts = focused_df.CO.value_counts()
    keep_genes = [g for g, v in gene_counts.items() if v > min_mut]
    focused_df = focused_df[focused_df.CO.isin(keep_genes)].copy()

    order = focused_df.groupby(by='CO').mean(numeric_only=True).sort_values(
        by='log_fitness', ascending=True
        ).index


    global_df = pd.concat([global_df, focused_df], ignore_index=True)
    focused_pairs.extend(
        [((filtered_gene, 'Single'),
          (filtered_gene, x)) for x in focused_df.CO.unique() if x!= 'Single'])
    
    
    # compute Brunner Munzel test for Single vs co-occurrence in each reference pathway
    ps = []
    for p in focused_pairs:
    
        s, p_value = stats.brunnermunzel(focused_df[focused_df.CO == 'Single'].log_fitness,
                            focused_df[focused_df.CO == p[1][1]].log_fitness)
        ps.append(p_value)

    ps = np.array(ps)
    ps = np.where(np.isnan(ps), 1, ps)
    ps = stats.false_discovery_control(ps, method='bh')
    significant_pairs = [focused_pairs[i] for i in 
                        np.argwhere(ps<0.05).flatten()]
    
    pairs.extend(significant_pairs)

# =====================================
# Ad hoc print: median log_fitness for significant associations
# =====================================
print("\nSignificant associations (medians):\n")

for ref_category, sigs in significance_data.items():
    if ref_category not in focus_data:
        continue

    focused_df = focus_data[ref_category]["df"]

    for co, info in sigs.items():
        if not info["significant"]:
            continue

        single_vals = focused_df.loc[
            focused_df["CO"] == "Single", "log_fitness"
        ].dropna()

        co_vals = focused_df.loc[
            focused_df["CO"] == co, "log_fitness"
        ].dropna()

        if len(single_vals) == 0 or len(co_vals) == 0:
            continue

        print(
            f"{ref_category}: Single vs {co} | "
            f" Log fold change = {(co_vals.median() - single_vals.median()):.2f}\n"
            f"median log_fitness Single={single_vals.median():.4f}, "
            f"{co}={co_vals.median():.4f}, "
            f"FDR={info['adj_p']:.3g}"
            f"\n\n"

        )
# Abbreviations
abbr_dict = {
    'Single': 'Single',
    'Epigenetic Regulation': 'ER',
    'Transcription Factor': 'TF',
    'Chromatin Structure': 'CR',
    'Signal Transduction': 'ST',
    'RNA Splicing': 'RS'
}

# Full legend labels
label_dict = {
    'Single': 'Single mutation',
    'Epigenetic Regulation': 'Epigenetic Regulation (ER)',
    'Transcription Factor': 'Transcription Factor (TF)',
    'Chromatin Structure': 'Chromatin Structure (CR)',
    'Signal Transduction': 'Signal Transduction (ST)',
    'RNA Splicing': 'RNA Splicing (RS)'
}

order = gene_categories_list
hue_order = ['Single'] + gene_categories_list

x = 'REF'
y = 'log_fitness'
hue = 'CO'

fig, ax = plt.subplots(figsize=(14, 7))

sns.boxplot(
    data=global_df,
    x=x,
    y=y,
    hue=hue,
    order=order,
    hue_order=hue_order,
    ax=ax
)

annotator = Annotator(
    ax,
    pairs,
    data=global_df,
    x=x,
    y=y,
    hue=hue,
    order=order,
    hue_order=hue_order
)

annotator.configure(
    test='Brunner-Munzel',
    text_format='simple',
    loc='inside'
)
annotator.apply_and_annotate()

sns.despine(ax=ax)
change_boxplot_opacity(ax, 0.7)

# Legend
handles, labels = ax.get_legend_handles_labels()
ax.legend(
    handles,
    [label_dict.get(label, label) for label in labels],
    bbox_to_anchor=(0.5, 1.18),
    loc='center',
    ncol=3,
    borderaxespad=0.
)

ax.set_xlabel('Reference Gene Category', fontsize=13)
ax.set_ylabel('Log Fitness', fontsize=13)

# --------------------------------------------------
# Build box-level tick labels and category-level labels
# --------------------------------------------------
counts = global_df.groupby([x, hue]).size()

categories = order
hues = hue_order

group_width = 0.8
n_hues = len(hues)

minor_tick_positions = []
minor_tick_labels = []
major_tick_positions = []
major_tick_labels = []

for i, cat in enumerate(categories):
    cat_positions = []

    for j, h in enumerate(hues):
        # compute position regardless of whether data exists
        offset = -group_width / 2 + (j + 0.5) * (group_width / n_hues)
        xpos = i + offset

        if (cat, h) not in counts.index:
            continue  # skip label, but DON'T skip position calculation

        n = counts[(cat, h)]
        cat_positions.append(xpos)
        minor_tick_positions.append(xpos)
        minor_tick_labels.append(f"{abbr_dict.get(h, h)}(n={n})")

    if len(cat_positions) > 0:
        major_tick_positions.append(np.mean(cat_positions))
        major_tick_labels.append(cat)

# Minor ticks = compared category + n
ax.set_xticks(minor_tick_positions, minor=True)
ax.set_xticklabels(
    minor_tick_labels,
    minor=True,
    rotation=45,        # rotate labels
    ha='right',
    fontsize=9
)

# Major ticks = reference category
ax.set_xticks(major_tick_positions)
ax.set_xticklabels(
    major_tick_labels,
    fontsize=12,
    fontweight='bold'
)

# Show ticks on axis
ax.tick_params(axis='x', which='major', bottom=True, top=False,
               length=6, width=1.2, pad=55)

ax.tick_params(axis='x', which='minor', bottom=True, top=False,
               length=4, width=1, pad=3)

ax.xaxis.set_ticks_position('bottom')

plt.tight_layout()
plt.savefig('Supp Figure 3/network_difference_categories_all.png',
            transparent=True, dpi=200, bbox_inches='tight')

# %%
from __future__ import annotations

import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import stats


# =====================================
# Config
# =====================================
INPUT_PATH = "../results/mutation_df.csv"
OUTPUT_PATH = "Supp Figure 3/network_difference_categories_all.png"

MIN_MUT_WITHIN_REF = 1    # keep CO categories within each REF only if count > this
MIN_TOTAL_INSTANCES = 10   # keep categories overall only if total count >= this
ALPHA = 0.05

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

preferred_category_order = [
    "Epigenetic Regulation",
    "Transcription Factor",
    "Chromatin Structure",
    "Signal Transduction",
    "RNA Splicing",
    "U12",
]

abbr_dict = {
    "Single": "Single",
    "Epigenetic Regulation": "ER",
    "Transcription Factor": "TF",
    "Chromatin Structure": "CR",
    "Signal Transduction": "ST",
    "RNA Splicing": "RS",
    "U12": "U12",
}

label_dict = {
    "Single": "Single mutation",
    "Epigenetic Regulation": "Epigenetic Regulation (ER)",
    "Transcription Factor": "Transcription Factor (TF)",
    "Chromatin Structure": "Chromatin Structure (CR)",
    "Signal Transduction": "Signal Transduction (ST)",
    "RNA Splicing": "RNA Splicing (RS)",
    "U12": "U12",
}

palette = {
    "Single": "#BDBDBD",
    "Epigenetic Regulation": "#4C78A8",
    "Transcription Factor": "#F58518",
    "Chromatin Structure": "#54A24B",
    "Signal Transduction": "#E45756",
    "RNA Splicing": "#B279A2",
    "U12": "#72B7B2",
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


def mutation_to_category(mutation):
    gene = str(mutation).split(" ")[0]
    return inverse_gene_categories.get(gene)


def clonal_structure_to_category_tuple(clonal_structure):
    cats = [mutation_to_category(m) for m in clonal_structure]
    return tuple(c for c in cats if c is not None)


def p_to_stars(p):
    if p < 1e-4:
        return "****"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return None


def fdr_bh(pvals):
    """Benjamini-Hochberg FDR correction."""
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    if n == 0:
        return pvals

    order = np.argsort(pvals)
    ranked = pvals[order]
    adjusted = ranked * n / (np.arange(1, n + 1))
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)

    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out


def draw_sig_bar(ax, x1, x2, y, h, text, lw=1.0):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=lw, c="black", clip_on=False)
    ax.text((x1 + x2) / 2, y + h, text, ha="center", va="bottom", fontsize=10)


def build_focus_df(cs_df, ref_category, min_mut_within_ref=4):
    """
    For a given reference category, create long-form rows:
    REF, CO, fitness, log_fitness

    Rules
    -----
    - 'Single' means the clonal structure contains only the reference category once.
    - Same-category co-occurrence (e.g. REF='ER', CO='ER') is preserved if the
      reference category appears more than once in the category tuple.
    - Other co-categories are added once per row.
    - Then filter CO categories within that REF using MIN_MUT_WITHIN_REF.
    """
    rows = []

    for row in cs_df.itertuples(index=False):
        gene_tuple = row.cs_tuple_genes
        if ref_category not in gene_tuple:
            continue

        ref_count = gene_tuple.count(ref_category)
        other_categories = [g for g in gene_tuple if g != ref_category]

        co_categories = set(other_categories)

        # Preserve same-category co-mutation:
        # if ref appears more than once, include REF vs REF
        if ref_count > 1:
            co_categories.add(ref_category)

        # True single: only one instance of ref and nothing else
        if ref_count == 1 and len(other_categories) == 0:
            rows.append({
                "REF": ref_category,
                "CO": "Single",
                "fitness": row.fitness,
                "log_fitness": row.log_fitness,
            })
        else:
            for co in sorted(co_categories):
                rows.append({
                    "REF": ref_category,
                    "CO": co,
                    "fitness": row.fitness,
                    "log_fitness": row.log_fitness,
                })

    focused_df = pd.DataFrame(rows)
    if focused_df.empty:
        return focused_df

    counts = focused_df["CO"].value_counts()
    keep = counts[counts > min_mut_within_ref].index
    focused_df = focused_df[focused_df["CO"].isin(keep)].copy()

    return focused_df


def compute_significance(focused_df, alpha=0.05):
    """
    Compare Single vs each co-category within one REF group.
    Returns:
        {co_category: {"raw_p": ..., "adj_p": ..., "significant": bool}}
    """
    result = {}

    if focused_df.empty or "Single" not in focused_df["CO"].values:
        return result

    single = focused_df.loc[focused_df["CO"] == "Single", "log_fitness"].dropna()
    if len(single) == 0:
        return result

    co_categories = [c for c in focused_df["CO"].unique() if c != "Single"]
    raw_pvals = []

    for co in co_categories:
        comp = focused_df.loc[focused_df["CO"] == co, "log_fitness"].dropna()

        if len(comp) == 0:
            raw_pvals.append(1.0)
            continue

        try:
            _, p = stats.brunnermunzel(single, comp)
            if np.isnan(p):
                p = 1.0
        except Exception:
            p = 1.0

        raw_pvals.append(p)

    adj_pvals = fdr_bh(raw_pvals)

    for co, raw_p, adj_p in zip(co_categories, raw_pvals, adj_pvals):
        result[co] = {
            "raw_p": raw_p,
            "adj_p": adj_p,
            "significant": adj_p < alpha,
        }

    return result


# =====================================
# Load + preprocess
# =====================================
summary = pd.read_csv(INPUT_PATH, index_col=0).copy()
summary["log_fitness"] = np.log(summary["fitness"])
summary["gene_category"] = summary["PreferredSymbol"].map(inverse_gene_categories)

summary["clonal_structure_tuple"] = summary["clonal_structure"].apply(parse_clonal_structure)
summary["cs_tuple_genes"] = summary["clonal_structure_tuple"].apply(clonal_structure_to_category_tuple)

summary = summary[summary["cs_tuple_genes"].map(len) > 0].copy()

# -------------------------------------
# Overall category filter
# Keep only categories with at least N instances overall
# -------------------------------------
all_categories_long = pd.Series(
    [cat for cats in summary["cs_tuple_genes"] for cat in cats],
    name="category"
)

overall_category_counts = all_categories_long.value_counts()
allowed_categories = set(
    overall_category_counts[overall_category_counts >= MIN_TOTAL_INSTANCES].index
)

summary["cs_tuple_genes"] = summary["cs_tuple_genes"].apply(
    lambda cats: tuple(cat for cat in cats if cat in allowed_categories)
)

summary = summary[summary["cs_tuple_genes"].map(len) > 0].copy()

# Aggregate after filtering
cs_df = (
    summary.groupby(["compound_id", "cs_tuple_genes"], as_index=False)
    .mean(numeric_only=True)
)

observed_categories = sorted({
    cat
    for cats in summary["cs_tuple_genes"]
    for cat in cats
})

gene_categories_list = [c for c in preferred_category_order if c in observed_categories]
gene_categories_list += [c for c in observed_categories if c not in gene_categories_list]


# =====================================
# Build per-reference data
# =====================================
focus_data = {}
significance_data = {}

for ref_category in gene_categories_list:
    focused_df = build_focus_df(
        cs_df,
        ref_category,
        min_mut_within_ref=MIN_MUT_WITHIN_REF,
    )

    if focused_df.empty:
        continue

    # Compute medians
    medians = (
        focused_df
        .groupby("CO")["log_fitness"]
        .median()
    )

    # Separate single and co-mutations
    co_medians = medians.drop("Single", errors="ignore").sort_values()

    ordered_cos = []

    # Always start with Single if present
    if "Single" in medians.index:
        ordered_cos.append("Single")

    # Then add the others sorted by median
    ordered_cos.extend(co_medians.index.tolist())

    focus_data[ref_category] = {
        "df": focused_df,
        "co_order": ordered_cos,
    }

    significance_data[ref_category] = compute_significance(
        focused_df,
        alpha=ALPHA,
    )

# =====================================
# Ad hoc print: median log_fitness for significant associations
# =====================================
print("\nSignificant associations (medians):\n")

for ref_category, sigs in significance_data.items():
    if ref_category not in focus_data:
        continue

    focused_df = focus_data[ref_category]["df"]

    for co, info in sigs.items():
        if not info["significant"]:
            continue

        single_vals = focused_df.loc[
            focused_df["CO"] == "Single", "log_fitness"
        ].dropna()

        co_vals = focused_df.loc[
            focused_df["CO"] == co, "log_fitness"
        ].dropna()

        if len(single_vals) == 0 or len(co_vals) == 0:
            continue

        print(
            f"{ref_category}: Single vs {co} | "
            f" Log fold change = {(co_vals.median() - single_vals.median()):.2f}\n"
            f"median log_fitness Single={single_vals.median():.4f}, "
            f"{co}={co_vals.median():.4f}, "
            f"FDR={info['adj_p']:.3g}"
            f"\n\n"

        )


# =====================================
# Plot manually (only existing boxes)
# =====================================
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "xtick.labelsize": 9,
    "ytick.labelsize": 11,
})

fig, ax = plt.subplots(figsize=(15, 8))

box_width = 0.7
intra_gap = 0.95
group_gap = 1.25

xpos = 0.0
box_positions = {}
group_centers = []
group_labels = []
minor_positions = []
minor_labels = []

all_y = []

for ref_category in gene_categories_list:
    if ref_category not in focus_data:
        continue

    focused_df = focus_data[ref_category]["df"]
    co_order = focus_data[ref_category]["co_order"]

    current_group_positions = []

    for co in co_order:
        vals = focused_df.loc[focused_df["CO"] == co, "log_fitness"].dropna().values
        if len(vals) == 0:
            continue

        x = xpos
        box_positions[(ref_category, co)] = x
        current_group_positions.append(x)
        minor_positions.append(x)
        minor_labels.append(f"{abbr_dict.get(co, co)}\n(n={len(vals)})")
        all_y.extend(vals.tolist())

        bp = ax.boxplot(
            [vals],
            positions=[x],
            widths=box_width,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="black", linewidth=1.5),
            whiskerprops=dict(color="black", linewidth=1.1),
            capprops=dict(color="black", linewidth=1.1),
            boxprops=dict(color="black", linewidth=1.1),
        )

        for patch in bp["boxes"]:
            patch.set_facecolor(palette.get(co, "#999999"))

        xpos += intra_gap

    if current_group_positions:
        group_centers.append(np.mean(current_group_positions))
        group_labels.append(ref_category)

    xpos += group_gap


# =====================================
# Significance bars
# =====================================
if len(all_y) > 0:
    y_min = float(np.nanmin(all_y))
    y_max = float(np.nanmax(all_y))
    y_range = max(y_max - y_min, 1e-6)
else:
    y_min, y_max, y_range = 0, 1, 1

for ref_category in gene_categories_list:
    if ref_category not in significance_data:
        continue

    sigs = significance_data[ref_category]
    if not sigs:
        continue

    if (ref_category, "Single") not in box_positions:
        continue

    x_single = box_positions[(ref_category, "Single")]
    focused_df = focus_data[ref_category]["df"]

    sig_i = 0
    for co, info in sigs.items():
        if not info["significant"]:
            continue

        if (ref_category, co) not in box_positions:
            continue

        x_co = box_positions[(ref_category, co)]

        vals_single = focused_df.loc[focused_df["CO"] == "Single", "log_fitness"].dropna().values
        vals_co = focused_df.loc[focused_df["CO"] == co, "log_fitness"].dropna().values
        local_top = max(np.max(vals_single), np.max(vals_co))

        y = local_top + y_range * (0.06 + 0.07 * sig_i)
        h = y_range * 0.025
        stars = p_to_stars(info["adj_p"])

        if stars is not None:
            draw_sig_bar(ax, x_single, x_co, y, h, stars)

        sig_i += 1


# =====================================
# Axis formatting
# =====================================
ax.set_xticks(minor_positions)
ax.set_xticklabels(minor_labels, rotation=50, ha="right", fontsize=9)

ax.tick_params(axis="x", which="major", bottom=True, length=3, width=1.0, pad=3)

ax.set_xlabel("Co-occurring category", labelpad=22)
ax.set_ylabel("Log Fitness")

ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.4)
ax.grid(axis="x", visible=False)

for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

# Add group labels manually under the box labels
trans = ax.get_xaxis_transform()  # x in data coords, y in axes coords

for xc, label in zip(group_centers, group_labels):
    ax.text(
        xc,
        -0.32,
        label,
        transform=trans,
        ha="center",
        va="top",
        fontsize=12,
        fontweight="bold",
    )

legend_order = ["Single"] + [c for c in gene_categories_list if c in palette]
handles = [
    Patch(facecolor=palette[c], edgecolor="black", label=label_dict.get(c, c))
    for c in legend_order
]
ax.legend(
    handles=handles,
    bbox_to_anchor=(0.5, 1.16),
    loc="center",
    ncol=3,
    frameon=False,
    title="Co-occurring category",
)

plt.tight_layout()
plt.savefig(OUTPUT_PATH, dpi=300, transparent=True, bbox_inches="tight")
plt.show()
# %%


