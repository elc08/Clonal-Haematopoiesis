# %%
import sys
sys.path.append("..")   # fix to import modules from root
from src.general_imports import *
from src.clonal_inference import *
from src.deterministic_aux import *

import matplotlib.gridspec as gridspec
import pickle as pk

from scipy import stats

# Import results
with open('../exports/all_processed_with_deterministic.pk', 'rb') as f:
    cohort = pk.load(f)

summary = pd.read_csv('../results/mutation_df.csv')
summary['clipped_init_age'] = np.where(summary.init_age<0, 0, summary.init_age)

part_summary = pd.read_csv('../results/participant_df.csv')

part_summary = part_summary.sort_values(by='cohort')

summary.groupby('PreferredSymbol').mean(numeric_only=True).sort_values(by='fitness').fitness
# %%
# Figure 1A
# Plot one participant from each cohort
cohort_high = [part for part in cohort if (part.shape[0]>2) & (part.uns['cohort']=='sardiNIA')]
combined_posterior_plot(cohort_high[9])
plt.savefig('../plots/Figure 1/example_sardiNIA.png')
plt.savefig('../plots/Figure 1/example_sardiNIA.svg')
plt.show()
plt.clf()
 
cohort_high = [part for part in cohort if (part.shape[0]>2) & (part.uns['cohort']=='WHI')]
combined_posterior_plot(cohort_high[14])
plt.savefig('../plots/Figure 1/example_WHI.png')
plt.savefig('../plots/Figure 1/example_WHI.svg')
plt.show()
plt.clf()

cohort_high = [part for part in cohort if (part.shape[0]>2) & (part.uns['cohort']=='LBC')]
combined_posterior_plot(cohort_high[3])
plt.savefig('../plots/Figure 1/example_LBC.png')
plt.savefig('../plots/Figure 1/example_LBC.svg')

plt.show()
plt.clf()


# %%
# Single cell evidence
for part in cohort:
    if part.uns['participant_id'] in ['LBC360002', 'LBC360914', 'LBC360030'] :
        part = refine_optimal_model_posterior_vec(part, 201)
        deterministic_fit(part  )

        combined_posterior_plot(part)
        plt.savefig(f'../plots/Figure 1/{part.uns["participant_id"]}.png', transparent=True)
        plt.clf()
# %%
# Figure 1B
def plot_normalized_kde(data, x=None, y=None, hue=None, ax=None, palette=None, **kwargs):
    """
    Plot KDE where each curve's maximum height is normalized to 1.
    
    Parameters:
    -----------
    data : pandas.DataFrame
        Input data
    x : str, optional
        Column name for x-axis (for horizontal KDE)
    y : str, optional
        Column name for y-axis (for vertical KDE)
    hue : str
        Column name for grouping
    ax : matplotlib.axes.Axes
        Axes object to plot on
    palette : dict
        Color mapping for hue groups
    """
    if ax is None:
        ax = plt.gca()
        
    # Get unique values in hue column
    hue_vals = data[hue].unique()
    
    for hue_val in hue_vals:
        subset = data[data[hue] == hue_val]
        
        if x is not None:
            # Horizontal KDE
            density = sns.kdeplot(data=subset, x=x, ax=ax, color=palette[hue_val],
                                fill=False, legend=False, **kwargs)
            line = density.lines[-1]
            # Get the y values and normalize them
            y_values = line.get_ydata()
            y_values = y_values / y_values.max()
            line.set_ydata(y_values)
            
        if y is not None:
            # Vertical KDE
            density = sns.kdeplot(data=subset, y=y, ax=ax, color=palette[hue_val],
                                fill=False, legend=False, **kwargs)
            line = density.lines[-1]
            # Get the x values and normalize them
            x_values = line.get_xdata()
            x_values = x_values / x_values.max()
            line.set_xdata(x_values)

# Age vs Fitness
# Perform linear regression
slope, intercept, r_value, p_value, std_err = stats.linregress(
    summary['part_age_tp_0'], summary['fitness'])

# Calculate R-squared
r_squared = r_value**2
# Create main figure
fig = plt.figure(figsize=(8,7))

# First divide the figure into top and bottom sections with matching margins
outer_gs = gridspec.GridSpec(2, 2, figure=fig,
                           width_ratios=[6, 1],
                           height_ratios=[1, 6],
                           hspace=0.1, wspace=0.1)

# Create the broken axis subplot for main scatter
gs_scatter = gridspec.GridSpecFromSubplotSpec(2, 1, 
                                            subplot_spec=outer_gs[1, 0],
                                            height_ratios=[1, 6], 
                                            hspace=0.05)

# Create broken axis subplot for right KDE
gs_kde_right = gridspec.GridSpecFromSubplotSpec(2, 1,
                                              subplot_spec=outer_gs[1, 1],
                                              height_ratios=[1, 6],
                                              hspace=0.05)

# Create all axes
ax_kde_top = fig.add_subplot(outer_gs[0, 0])      # Top KDE
ax_kde_right_top = fig.add_subplot(gs_kde_right[0])    # Right KDE top
ax_kde_right_bottom = fig.add_subplot(gs_kde_right[1])  # Right KDE bottom
ax_main_top = fig.add_subplot(gs_scatter[0])      # Top part of broken axis
ax_main_bottom = fig.add_subplot(gs_scatter[1])    # Bottom part of broken axis

# Plot KDEs
# sns.kdeplot(data=summary, x='part_age_tp_0', hue='cohort',
#             palette=cohort_color_dict, 
#             fill=False, legend=False, ax=ax_kde_top)
plot_normalized_kde(data=summary, x='part_age_tp_0', hue='cohort',
                   palette=cohort_color_dict, ax=ax_kde_top)

# Plot right KDE in both top and bottom parts
for ax in [ax_kde_right_top, ax_kde_right_bottom]:
    # sns.kdeplot(data=summary, y='fitness', hue='cohort',
    #             palette=cohort_color_dict, 
    #             fill=False, legend=False, ax=ax)
    plot_normalized_kde(data=summary, y='fitness', hue='cohort',
                   palette=cohort_color_dict, ax=ax)
    
# Plot scatter plots
for ax in [ax_main_top, ax_main_bottom]:
    sns.scatterplot(data=summary, x='part_age_tp_0', y='fitness', 
                   hue='cohort', alpha=0.7, 
                   palette=cohort_color_dict, ax=ax)
        
    sns.regplot(data=summary, x='part_age_tp_0', y='fitness',
                scatter=False, order=1, color='tab:grey', ax=ax)

# Style the top KDE
ax_kde_top.set_xlim(48, 100)
ax_kde_top.set_ylim(0.05, 1.05)

ax_kde_top.set_ylabel('')
ax_kde_top.set_xlabel('')
ax_kde_top.tick_params(labelbottom=False, labelleft=False, left=False)
sns.despine(ax=ax_kde_top, top=True, left=True, right=True)

# Style the right KDEs
ax_kde_right_top.set_ylim(0.94, 1.0)
ax_kde_right_top.set_xlim(0.05, 1.05)
ax_kde_right_bottom.set_ylim(-0.02, 0.65)
ax_kde_right_bottom.set_xlim(0.05, 1.05)

for ax in [ax_kde_right_top, ax_kde_right_bottom]:
    ax.set_ylabel('')
    ax.set_xlabel('')
    ax.tick_params(labelbottom=False, labelleft=False, bottom=False)
    sns.despine(ax=ax, top=True, right=True, bottom=True)

# Configure broken right KDE appearance
ax_kde_right_top.spines.bottom.set_visible(False)
ax_kde_right_bottom.spines.top.set_visible(False)

# Set different y-axis limits for broken main axis
ax_main_top.set_ylim(0.94, 1.0)
ax_main_bottom.set_ylim(-0.02, 0.65)
ax_main_top.set_xlim(48, 100)
ax_main_bottom.set_xlim(48, 100)

# Configure broken main axis appearance
ax_main_top.spines.bottom.set_visible(False)
ax_main_top.tick_params(labeltop=False,labelbottom=False, bottom=False)
ax_main_top.spines.top.set_visible(False)
ax_main_top.spines.right.set_visible(False)
ax_main_top.set_yticks([0.95, 1])
ax_main_top.set_ylabel("")
ax_main_top.set_xlabel("")

ax_main_top.get_legend().remove()

ax_main_bottom.spines.top.set_visible(False)
ax_main_bottom.xaxis.tick_bottom()
ax_main_bottom.spines.right.set_visible(False)
ax_main_bottom.set_ylabel("Fitness", fontsize=12)
ax_main_bottom.set_xlabel("Age at first observation", fontsize=12)

# Add broken axis indicators for main plot
d = .5
kwargs = dict(marker=[(-1, -d), (1, d)], markersize=12,
             linestyle="none", color='k', mec='k', mew=1, clip_on=False)
ax_main_top.plot([0], [0], transform=ax_main_top.transAxes, **kwargs)
ax_main_bottom.plot([0], [1], transform=ax_main_bottom.transAxes, **kwargs)

# Add broken axis indicators for right KDE
ax_kde_right_top.plot([0], [0], transform=ax_kde_right_top.transAxes, **kwargs)
ax_kde_right_bottom.plot([0], [1], transform=ax_kde_right_bottom.transAxes, **kwargs)

# Handle legend
ax_main_bottom.legend(title='Cohort', bbox_to_anchor=(1.02, 1), loc='best')


# Add R-squared and p-value to the title
ax_main_bottom.text(x=60, y=0.57, 
                    s=f'Fitness vs Age (R² = {r_squared:.3f}, p = {p_value:.3e})',
                    fontsize=12,
                    color='tab:grey'
                    )

# plt.savefig('../plots/Figure 1/age_vs_fitness_scatter.png', transparent=True, dpi=1000)
# plt.savefig('../plots/Figure 1/age_vs_fitness_scatter.svg')

# %%

# Figure 1C
# import cosmic data
cosmic_df = pd.read_csv('../data/Site_mutsWed Apr 3 10 00 12 2024.csv')
cosmic_df['p_key'] = cosmic_df['Gene Name'] + ' ' + cosmic_df['AA Mutation']

# Assuming cosmic_df and summary_filtered dataframes are already loaded
fitness_threshold = 0
gene_count_threshold = 1

gene_counts = summary[summary.fitness > fitness_threshold].PreferredSymbol.value_counts()
gene_keep = gene_counts[gene_counts > gene_count_threshold].index

# summary_filtered
summary_filtered = summary[(summary.fitness > fitness_threshold)
                           & (summary.PreferredSymbol.isin(gene_keep))]

# Sort dataframe by gene mean
means = summary_filtered.groupby('PreferredSymbol')['fitness'].mean()
sorted_means = means.sort_values(ascending=False)

# Reorder the categories in PreferredSymbol based on the sorted means
summary_filtered['PreferredSymbol'] = pd.Categorical(
    summary_filtered['PreferredSymbol'],
    categories=sorted_means.index,
    ordered=True
)


outliers= []
# Identify outliers
for preferred_symbol in summary_filtered['PreferredSymbol'].cat.categories:
    subset = summary_filtered[summary_filtered['PreferredSymbol'] == preferred_symbol]
    q1 = subset['fitness'].quantile(0.25)
    q3 = subset['fitness'].quantile(0.75)
    iqr = q3 - q1
    # lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outliers.append(subset[subset['fitness'] > upper_bound])

outliers = pd.concat(outliers)

outliers_dict = {'SF3B1 p.K666M': 'AML/MDS',
                'TET2 p.I1873T': 'AML/MDS',
                'TET2 p.Y1245C': 'CML',
                'TET2 p.L1332P': 'AML',
                'DNMT3A p.M682Cfs*23': 'AML',
                'DNMT3A p.S770L': 'AML/MDS',
                'U2AF1 p.Q84R': 'AML',
                'BCORL1 p.Leu236Arg': 'Not Reported',
                'CBL c.2252-2A>G': 'Meningioma',
                'TET2 p.T1883K': 'AML/CML',
                'TET2 p.P401fs': 'AML',
                'TET2 p.I274fs': 'CML',
                'TET2 p.Gln321Ter': 'AML/MDS',
                'NOTCH1 p.A1323S': 'Glioma',
                'NaN': 'AML/Lymph Neoplasm',
                'DNMT3A c.1429+1G>A':'AML/Lymph Neoplasm',
                'DNMT3A p.Tyr735Cys': 'AML',
                'DNMT3A p.R379C': 'Carcinoma',
                'ZNF318 p.R275Vfs*6': 'Carcinoma',
                'CUX1 p.V282V': 'Not Reported'}

outliers['reports'] = outliers['p_key'].map(outliers_dict)

# Define the desired order for the hue categories
hue_order = ['AML', 'CML', 'AML/CML', 'AML/MDS', 'AML/Lymph Neoplasm', 
             'Meningioma', 'Glioma', 'Carcinoma', 'Not Reported']

# Create figure with broken axis
f, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(14, 6), 
                            gridspec_kw={'height_ratios': [1,   6], 'hspace': 0.05})

# Plot the same data on both axes
sns.boxplot(data=summary_filtered, x='PreferredSymbol', y='fitness',
            showfliers=False, showmeans=True, palette=sns.color_palette(), legend=False,
            ax=ax1)

sns.boxplot(data=summary_filtered, x='PreferredSymbol', y='fitness',
            showfliers=False, showmeans=True, palette=sns.color_palette(), ax=ax2)

# Plot stripplot for outliers on both axes
sns.stripplot(data=outliers, x='PreferredSymbol', y='fitness',
             hue='reports', jitter=0.8, hue_order=hue_order, dodge=True, 
             marker='o', size=7, edgecolor='none', ax=ax1)

sns.stripplot(data=outliers, x='PreferredSymbol', y='fitness',
             hue='reports', jitter=0.8, hue_order=hue_order, dodge=True, 
             marker='o', size=7, edgecolor='none', ax=ax2)

# Set different y-axis limits for each subplot
ax1.set_ylim(0.94, 1.0)  # Upper subplot
ax2.set_ylim(0, 0.65)     # Lower subplot
ax1.set_ylim(0.94, 1.0)  # Upper subplot
ax2.set_ylim(0, 0.65)     # Lower subplot

# hide the spines between ax and ax2
ax1.spines.bottom.set_visible(False)
ax1.tick_params(labeltop=False, bottom=False)
ax1.spines.top.set_visible(False)
ax1.spines.right.set_visible(False)
ax1.set_yticks([0.95, 1])
ax1.set_ylabel("")

ax2.spines.top.set_visible(False)
ax2.xaxis.tick_bottom()
ax2.spines.right.set_visible(False)
ax2.set_ylabel("Fitness", fontsize=15)
ax2.set_xlabel("")
ax1.tick_params(axis='both', which='major', labelsize=12)  # Increase top subplot tick size
ax2.tick_params(axis='both', which='major', labelsize=12)
ax2.legend(title='Reports', bbox_to_anchor=(1.05, 1), loc='upper left')

# Set x-tick labels with right anchor
plt.setp(ax2.get_xticklabels(), rotation=55, ha='right', rotation_mode="anchor")


d = .5  # proportion of vertical to horizontal extent of the slanted line
kwargs = dict(marker=[(-1, -d), (1, d)], markersize=12,
              linestyle="none", color='k', mec='k', mew=1, clip_on=False)
ax1.plot([0], [0], transform=ax1.transAxes, **kwargs)
ax2.plot([0], [1], transform=ax2.transAxes, **kwargs)

plt.xticks(rotation=55)
# Move legend to top right of ax1
ax1.legend(title='Reports', bbox_to_anchor=(1.02, 1), loc='best')
ax2.get_legend().remove()  # Remove legend from bottom plot

change_boxplot_opacity(ax2, 0.7)

# Adjust layout to prevent label cutoff
# plt.tight_layout()
plt.xlim(-1)

# Save the figure
plt.savefig('../plots/Figure 1/cosmic_combined_fitness_box_broken.png', 
            dpi=1000, transparent=True, bbox_inches='tight')

# Save the figure
plt.savefig('../plots/Figure 1/cosmic_combined_fitness_box_broken.svg', 
            bbox_inches='tight')
plt.show()

# %%
from matplotlib.colors import TwoSlopeNorm

# Assuming your dataset is called 'df'
# df = pd.read_csv('your_dataset.csv')

def brunnermunzel_test(group1, group2):
    if len(group1) < 2 or len(group2) < 2:
        return 0, 1  # Return statistic 0 and p-value 1
    if group1.equals(group2):  # Skip if the groups are identical
        return 0, 1  # Return statistic 0 and p-value 1
    try:
        # statistic, p_value = stats.kruskal(group1, group2)
        statistic, p_value = stats.brunnermunzel(group1, group2)

        return statistic, p_value
    except ValueError:
        return 0, 1  # Return statistic 0 and p-value 1
    
summary_filtered = summary[summary.fitness>fitness_threshold].copy()
# Get genes with at least 2 instances
gene_counts = summary['PreferredSymbol'].value_counts()
valid_genes = gene_counts[gene_counts >= 2].index.tolist()


# Calculate median fitness for each gene
median_fitness = summary.groupby('PreferredSymbol')['fitness'].median().sort_values(ascending=False)
ordered_genes = median_fitness.index.intersection(valid_genes).tolist()

# Create empty DataFrames to store results
p_values = pd.DataFrame(1.0, index=ordered_genes, columns=ordered_genes)

# Perform Kruskal-Wallis test for each pair of genes
for i, gene1 in enumerate(ordered_genes):
    for j, gene2 in enumerate(ordered_genes):
        if i < j:  # To avoid redundant comparisons
            group1 = summary[summary['PreferredSymbol'] == gene1]['fitness']
            group2 = summary[summary['PreferredSymbol'] == gene2]['fitness']
            _, p_value = brunnermunzel_test(group1, group2)
            # _, p_value = stats.brunnermunzel(group1, group2)
            p_values.loc[gene1, gene2] = p_value
            p_values.loc[gene2, gene1] = p_value


# Filter out genes without any significant interactions
significant_genes = p_values.index[
    (p_values < 0.05).any(axis=1) | (p_values < 0.05).any(axis=0)
].tolist()
p_values_filtered = p_values.loc[significant_genes, significant_genes]
log_p_values = -np.log10(p_values_filtered)
log_p_values_clipped = log_p_values.where(log_p_values<3, 3)
fig, ax = plt.subplots(figsize=(12, 10))
rdgn = sns.diverging_palette(h_neg=220, h_pos=20, s=70, l=60, sep=1, as_cmap=True)
divnorm = TwoSlopeNorm(vmin=np.min(log_p_values_clipped), vcenter=1.3, vmax=np.max(log_p_values_clipped))
sns.heatmap(log_p_values_clipped, cmap=rdgn, norm=divnorm, 
            cbar=True, ax=ax)
x_ticks = log_p_values_clipped.index
# ax.tick_params(axis='x', labelsize=12)
# ax.xaxis.set_tick_params(rotation=60)
# ax.tick_params(axis='y', labelsize=12)
ax.set_xticklabels(x_ticks, rotation=60, fontsize=12, ha='right') # rotate the labels with proper anchoring.
ax.set_yticklabels(x_ticks, fontsize=12, ha='right') # rotate the labels with proper anchoring.

# Add significance level line to colorbar
colorbar = ax.collections[0].colorbar
# Increase tick label size
colorbar.ax.tick_params(labelsize=12)  # Increase tick label size

# Add significance level
colorbar.ax.axhline(y=1.3, color='black', linestyle='--', linewidth=1)
colorbar.ax.text(2, 1.5, 'Significance level \n-log10 (p-value)', 
                va='center', 
                ha='left',
                color='black',
                rotation=90,
                fontsize=12,
                )

plt.savefig('../plots/Figure 1/kruskal_wallis_heatmap.png', transparent=True, dpi=300)
plt.savefig('../plots/Figure 1/kruskal_wallis_heatmap.svg')

# %%
# %%
inverse_gene_categories = {
    'DNMT3A': 'Epigenetic_Regulation',
    'TET2': 'Epigenetic_Regulation',
    'ASXL1': 'Epigenetic_Regulation',
    'SF3B1': 'RNA_Splicing',
    'PPM1D': 'Signal_Transduction',
    'TP53': 'Transcription_Factors',
    'CBL': 'Signal_Transduction',
    'SRSF2': 'RNA_Splicing',
    'NOTCH1': 'Signal_Transduction',
    'JAK2': 'Signal_Transduction',
    'CREBBP': 'Epigenetic_Regulation',
    'BCORL1': 'Transcription_Factors',
    'KRAS': 'Signal_Transduction',
    'U2AF1': 'RNA_Splicing',
    'BRCC3': 'Chromatin_Structure',
    'STAG2': 'Chromatin_Structure',
    'WT1': 'Transcription_Factors',
    'GNAS': 'Signal_Transduction',
    'ZRSR2': 'U12',
    'EZH2': 'Epigenetic_Regulation',
    'ZNF318': 'Transcription_Factors',
    'RAD21': 'Chromatin_Structure',
    'SMC1A': 'Chromatin_Structure',
    'CUX1': 'Transcription_Factors',
    'KDM6A': 'Epigenetic_Regulation',
    'GNB1': 'Signal_Transduction',
    'LUC7L2': 'RNA_Splicing',
    'SMC3': 'Chromatin_Structure',
    'NRAS': 'Signal_Transduction',
    'U2AF2': 'RNA_Splicing',
    'CEBPA': 'Transcription_Factors',
    'PTPN11': 'Signal_Transduction',
    'SH2B3': 'Signal_Transduction',
    'CTCF': 'Chromatin_Structure',
    'NF1': 'Signal_Transduction',
    'PRPF40B': 'RNA_Splicing',
    'PHF6': 'Epigenetic_Regulation',
    'BRAF': 'Signal_Transduction',
    'MPL': 'Signal_Transduction',
    'IDH1': 'Epigenetic_Regulation',
    'RUNX1': 'Transcription_Factors',
    'IDH2': 'Epigenetic_Regulation',
    'ZBTB33': 'Transcription_Factors',
    'ETV6': 'Transcription_Factors',
    'SF3A1': 'RNA_Splicing',
    'PTEN': 'Signal_Transduction',
    'GATA2': 'Transcription_Factors',
    'CALR': 'Signal_Transduction'
}

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy import stats

# --------------------------------------------------
# 1. Prepare data and enforce SAME category set/order
# --------------------------------------------------
summary['gene_category'] = summary.PreferredSymbol.map(inverse_gene_categories)
summary_filtered = summary[summary.fitness > fitness_threshold].copy()

gene_category_order = (
    summary_filtered
    .groupby('gene_category')
    .mean(numeric_only=True)
    .sort_values(by='fitness', ascending=False)
    .index
    .tolist()
)

def brunnermunzel_test(group1, group2):
    if len(group1) < 2 or len(group2) < 2:
        return 0, 1
    if group1.equals(group2):
        return 0, 1
    try:
        statistic, p_value = stats.brunnermunzel(group1, group2)
        return statistic, p_value
    except ValueError:
        return 0, 1

# categories eligible for heatmap
gene_counts = summary_filtered['gene_category'].value_counts()
valid_categories = gene_counts[gene_counts >= 2].index.tolist()

# THIS is the common order used by both panels
common_order = [g for g in gene_category_order if g in valid_categories]

# filter both datasets to common categories only
summary_plot = summary_filtered[summary_filtered['gene_category'].isin(common_order)].copy()

# --------------------------------------------------
# 2. Outliers for boxplot
# --------------------------------------------------
outliers = []
for category in common_order:
    subset = summary_plot[summary_plot['gene_category'] == category]
    q1 = subset['fitness'].quantile(0.25)
    q3 = subset['fitness'].quantile(0.75)
    iqr = q3 - q1
    upper_bound = q3 + 1.5 * iqr
    outliers.append(subset[subset['fitness'] > upper_bound])

outliers = pd.concat(outliers) if len(outliers) else pd.DataFrame(columns=summary_plot.columns)

outliers_dict = {
    'SF3B1 p.K666M': 'AML/MDS',
    'TET2 p.I1873T': 'AML/MDS',
    'TET2 p.Y1245C': 'CML',
    'TET2 p.L1332P': 'AML',
    'DNMT3A p.M682Cfs*23': 'AML',
    'DNMT3A p.S770L': 'AML/MDS',
    'U2AF1 p.Q84R': 'AML',
    'BCORL1 p.Leu236Arg': 'Not Reported',
    'CBL c.2252-2A>G': 'Meningioma',
    'TET2 p.T1883K': 'AML/CML',
    'TET2 p.P401fs': 'AML',
    'TET2 p.I274fs': 'CML',
    'TET2 p.Gln321Ter': 'AML/MDS',
    'NOTCH1 p.A1323S': 'Glioma',
    'NaN': 'AML/Lymph\nNeoplasm',
    'DNMT3A c.1429+1G>A': 'AML/Lymph\nNeoplasm',
    'DNMT3A p.Tyr735Cys': 'AML',
    'DNMT3A p.R379C': 'Carcinoma',
    'ZNF318 p.R275Vfs*6': 'Carcinoma',
    'CUX1 p.V282V': 'Not Reported'
}

outliers['reports'] = outliers['p_key'].map(outliers_dict)

hue_order = [
    'AML', 'CML', 'AML/CML', 'AML/MDS', 'AML/Lymph\nNeoplasm',
    'Meningioma', 'Glioma', 'Carcinoma', 'Not Reported'
]

# --------------------------------------------------
# 3. Heatmap matrix in EXACT same order
# --------------------------------------------------
p_values = pd.DataFrame(1.0, index=common_order, columns=common_order)

for i, gene1 in enumerate(common_order):
    for j, gene2 in enumerate(common_order):
        if i < j:
            group1 = summary_plot.loc[summary_plot['gene_category'] == gene1, 'fitness']
            group2 = summary_plot.loc[summary_plot['gene_category'] == gene2, 'fitness']
            _, p_value = brunnermunzel_test(group1, group2)
            p_values.loc[gene1, gene2] = p_value
            p_values.loc[gene2, gene1] = p_value

log_p_values = -np.log10(p_values)
log_p_values_clipped = log_p_values.clip(upper=3)

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy import stats

# --------------------------------------------------
# 1. Prepare data and enforce SAME category set/order
# --------------------------------------------------
summary['gene_category'] = summary.PreferredSymbol.map(inverse_gene_categories)
summary_filtered = summary[summary.fitness > fitness_threshold].copy()

gene_category_order = (
    summary_filtered
    .groupby('gene_category')
    .mean(numeric_only=True)
    .sort_values(by='fitness', ascending=False)
    .index
    .tolist()
)

def brunnermunzel_test(group1, group2):
    if len(group1) < 2 or len(group2) < 2:
        return 0, 1
    if group1.equals(group2):
        return 0, 1
    try:
        statistic, p_value = stats.brunnermunzel(group1, group2)
        return statistic, p_value
    except ValueError:
        return 0, 1

gene_counts = summary_filtered['gene_category'].value_counts()
valid_categories = gene_counts[gene_counts >= 2].index.tolist()

common_order = [g for g in gene_category_order if g in valid_categories]
summary_plot = summary_filtered[summary_filtered['gene_category'].isin(common_order)].copy()

# --------------------------------------------------
# 2. Outliers
# --------------------------------------------------
outliers = []
for category in common_order:
    subset = summary_plot[summary_plot['gene_category'] == category]
    q1 = subset['fitness'].quantile(0.25)
    q3 = subset['fitness'].quantile(0.75)
    iqr = q3 - q1
    upper_bound = q3 + 1.5 * iqr
    outliers.append(subset[subset['fitness'] > upper_bound])

outliers = pd.concat(outliers) if len(outliers) else pd.DataFrame(columns=summary_plot.columns)

outliers_dict = {
    'SF3B1 p.K666M': 'AML/MDS',
    'TET2 p.I1873T': 'AML/MDS',
    'TET2 p.Y1245C': 'CML',
    'TET2 p.L1332P': 'AML',
    'DNMT3A p.M682Cfs*23': 'AML',
    'DNMT3A p.S770L': 'AML/MDS',
    'U2AF1 p.Q84R': 'AML',
    'BCORL1 p.Leu236Arg': 'Not Reported',
    'CBL c.2252-2A>G': 'Meningioma',
    'TET2 p.T1883K': 'AML/CML',
    'TET2 p.P401fs': 'AML',
    'TET2 p.I274fs': 'CML',
    'TET2 p.Gln321Ter': 'AML/MDS',
    'NOTCH1 p.A1323S': 'Glioma',
    'NaN': 'AML/Lymph\nNeoplasm',
    'DNMT3A c.1429+1G>A': 'AML/Lymphz\nNeoplasm',
    'DNMT3A p.Tyr735Cys': 'AML',
    'DNMT3A p.R379C': 'Carcinoma',
    'ZNF318 p.R275Vfs*6': 'Carcinoma',
    'CUX1 p.V282V': 'Not Reported'
}
outliers['reports'] = outliers['p_key'].map(outliers_dict)

hue_order = [
    'AML', 'CML', 'AML/CML', 'AML/MDS', 'AML/Lymph\nNeoplasm',
    'Meningioma', 'Glioma', 'Carcinoma', 'Not Reported'
]

# --------------------------------------------------
# 3. Heatmap matrix
# --------------------------------------------------
p_values = pd.DataFrame(1.0, index=common_order, columns=common_order)

for i, gene1 in enumerate(common_order):
    for j, gene2 in enumerate(common_order):
        if i < j:
            group1 = summary_plot.loc[summary_plot['gene_category'] == gene1, 'fitness']
            group2 = summary_plot.loc[summary_plot['gene_category'] == gene2, 'fitness']
            _, p_value = brunnermunzel_test(group1, group2)
            p_values.loc[gene1, gene2] = p_value
            p_values.loc[gene2, gene1] = p_value

log_p_values = -np.log10(p_values)
log_p_values_clipped = log_p_values.clip(upper=3)

# counts for heatmap labels
category_counts = summary_plot['gene_category'].value_counts().reindex(common_order)
pretty_labels = [cat.replace("_", " ") for cat in common_order]
x_labels_with_n = [f"{label}\n(n={category_counts[cat]})"
                   for label, cat in zip(pretty_labels, common_order)]
# --------------------------------------------------
# 4. Figure layout: dedicate a separate column to colorbar
# --------------------------------------------------
fig = plt.figure(figsize=(8, 10))

# 2 columns:
#   col 0 = actual plots
#   col 1 = colorbar / legend space
outer = fig.add_gridspec(
    nrows=2,
    ncols=2,
    width_ratios=[30, 2],
    height_ratios=[2.2, 3.8],
    hspace=0.15,
    wspace=0.12
)

# top-left cell gets the broken axis boxplot
top_gs = outer[0, 0].subgridspec(2, 1, height_ratios=[1, 6], hspace=0.05)
ax1 = fig.add_subplot(top_gs[0])
ax2 = fig.add_subplot(top_gs[1], sharex=ax1)

# bottom-left = heatmap
ax3 = fig.add_subplot(outer[1, 0])

# bottom-right = dedicated colorbar axis
cax = fig.add_subplot(outer[1, 1])

# top-right can stay empty
ax_empty = fig.add_subplot(outer[0, 1])
ax_empty.axis('off')

# --------------------------------------------------
# 5. Top broken-axis boxplot
# --------------------------------------------------
grey_rgba = (0.5, 0.5, 0.5, 0.7)

sns.boxplot(
    data=summary_plot,
    x='gene_category',
    y='fitness',
    order=common_order,
    showfliers=False,
    color='grey',
    ax=ax1
)

sns.boxplot(
    data=summary_plot,
    x='gene_category',
    y='fitness',
    order=common_order,
    showfliers=False,
    color='grey',
    ax=ax2
)

for patch in ax1.patches:
    patch.set_facecolor(grey_rgba)
for patch in ax2.patches:
    patch.set_facecolor(grey_rgba)

if not outliers.empty:
    sns.stripplot(
        data=outliers,
        x='gene_category',
        y='fitness',
        order=common_order,
        hue='reports',
        hue_order=hue_order,
        jitter=0.8,
        dodge=True,
        marker='o',
        size=7,
        edgecolor='none',
        ax=ax1
    )
    sns.stripplot(
        data=outliers,
        x='gene_category',
        y='fitness',
        order=common_order,
        hue='reports',
        hue_order=hue_order,
        jitter=0.8,
        dodge=True,
        marker='o',
        size=7,
        edgecolor='none',
        ax=ax2
    )

ax1.set_ylim(0.94, 1.0)
ax2.set_ylim(-0.05, 0.65)

ax1.set_yticks([0.95, 1.0])
ax1.set_yticklabels(['0.95', '1'])
ax2.set_yticks([0.0, 0.2, 0.4, 0.6])
ax2.set_yticklabels(['0', '0.2', '0.4', '0.6'])

ax1.spines.bottom.set_visible(False)
ax1.spines.top.set_visible(False)
ax1.spines.right.set_visible(False)
ax1.tick_params(labeltop=False, bottom=False)
ax1.set_ylabel("")
ax1.set_xlabel("")

ax2.spines.top.set_visible(False)
ax2.spines.right.set_visible(False)
ax2.set_ylabel("Fitness", fontsize=15)
ax2.set_xlabel("")

ax1.set_xticklabels([])
ax2.set_xticklabels([])

n = len(common_order)
ax1.set_xlim(-0.5, n - 0.5)
ax2.set_xlim(-0.5, n - 0.5)

d = 0.5
kwargs = dict(
    marker=[(-1, -d), (1, d)],
    markersize=12,
    linestyle='none',
    color='k',
    mec='k',
    mew=1,
    clip_on=False
)
ax1.plot([0], [0], transform=ax1.transAxes, **kwargs)
ax2.plot([0], [1], transform=ax2.transAxes, **kwargs)

# keep one legend only
if ax2.get_legend() is not None:
    ax2.get_legend().remove()
if ax1.get_legend() is not None:
    ax1.legend(title='Reports', bbox_to_anchor=(1.02, 1), loc='upper left', frameon=False)

# --------------------------------------------------
# 6. Bottom heatmap with separate colorbar axis
# --------------------------------------------------
rdgn = sns.diverging_palette(h_neg=220, h_pos=20, s=70, l=60, sep=1, as_cmap=True)
divnorm = TwoSlopeNorm(
    vmin=np.nanmin(log_p_values_clipped.values),
    vcenter=1.3,
    vmax=np.nanmax(log_p_values_clipped.values)
)

hm = sns.heatmap(
    log_p_values_clipped,
    cmap=rdgn,
    norm=divnorm,
    cbar=True,
    cbar_ax=cax,
    ax=ax3
)

ax3.set_xticklabels(x_labels_with_n, rotation=55, ha='right', rotation_mode='anchor', fontsize=12)
ax3.set_yticklabels(x_labels_with_n, fontsize=12)
ax3.set_xlabel("")
ax3.set_ylabel("")

colorbar = hm.collections[0].colorbar
colorbar.ax.tick_params(labelsize=12)
colorbar.ax.axhline(y=1.3, color='black', linestyle='--', linewidth=1)
colorbar.ax.text(
    2.2 , 1.5,
    'Significance level\n-log10(p-value)',
    va='center',
    ha='left',
    color='black',
    rotation=90,
    fontsize=12,
    transform=colorbar.ax.transData
)

plt.savefig(
    '../plots/Figure 1/combined_boxplot_heatmap_fixed_width.png',
    dpi=200,
    transparent=True,
    bbox_inches='tight'
)
plt.savefig(
    '../plots/Figure 1/combined_boxplot_heatmap_fixed_width.svg',
    bbox_inches='tight'
)
plt.show()
# %%

max_order = 5

# Create filtered dataset for only relevant genes
filtered_df = summary[summary.PreferredSymbol.isin(['DNMT3A', 'TET2','PPM1D', 'ASXL1'])]
summary_copy = summary.copy()
summary_copy['PreferredSymbol'] = 'ALL'
filtered_df = pd.concat([filtered_df, summary_copy])

filtered_df = filtered_df[filtered_df.overall_order<max_order]
filtered_df = filtered_df.sort_values(by='PreferredSymbol')
filtered_df = filtered_df[filtered_df.fitness<0.6]


# %%
fig, ax = plt.subplots()

# Create boxplot
new_palette = [sns.color_palette()[7], *sns.color_palette()]
sns.boxplot(data=filtered_df, 
            x='overall_order', 
            y='fitness',
            showfliers=False,
            palette=new_palette,
            hue='PreferredSymbol', 
            ax=ax)

# Add statistical annotations
# Filter only 'ALL' data for statistics
all_data = filtered_df[filtered_df.PreferredSymbol == 'ALL']

for i in range(1,4):
    subset = filtered_df[filtered_df.overall_order == i]
    q1 = subset['fitness'].quantile(0.25)
    q3 = subset['fitness'].quantile(0.75)
    iqr = q3 - q1
    upper_bound_0 = q3 + 1.5 * iqr


    subset = filtered_df[filtered_df.overall_order == i+1]
    q1 = subset['fitness'].quantile(0.25)
    q3 = subset['fitness'].quantile(0.75)
    iqr = q3 - q1
    upper_bound_1 = q3 + 1.5 * iqr

    x1, x2 = -0.33+i-1, -0.33+i
    y, h, col = min(upper_bound_0, upper_bound_1)+0.01, 0.01, 'k'
    ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], lw=1.5, c=col)
    ax.text((x1+x2)*.5, y+h, "*", ha='center', va='bottom', color=col)

# Add connecting lines between ALL boxplots
# Get positions of 'ALL' boxplots
all_medians = []
for order in range(max_order):
    order_data = all_data[all_data.overall_order == order].fitness
    if not order_data.empty:
        all_medians.append(order_data.median())

# Plot connecting lines
x_positions = np.array(range(len(all_medians)))-0.
ax.plot(x_positions-0.33, all_medians, color='gray', linestyle='--', alpha=0.5)
ax.legend(loc=(-0.1,1.1), ncol=3)
sns.despine()


for patch in ax.patches:
    r, g, b, a = patch.get_facecolor()
    patch.set_facecolor((r, g, b, 0.4))

ax.set_ylabel('Fitness')
ax.set_xlabel('Overall mutation order')
ax.set_xticklabels(['1st', '2nd', '3rd', '4th'])
plt.savefig('../plots/Figure 1/mutation_order.svg')
# %%
# Create the subplot layout
fig, ax = plt.subplots(1, 2, gridspec_kw={'wspace': 0.05, 'width_ratios': [5, 1]})

# Create boxplot
new_palette = [sns.color_palette()[7], *sns.color_palette()]
sns.boxplot(data=filtered_df, 
            x='overall_order', 
            y='fitness',
            showfliers=False,
            palette=new_palette,
            hue='PreferredSymbol', 
            ax=ax[0])

# Add statistical annotations
# Filter only 'ALL' data for statistics
all_data = filtered_df[filtered_df.PreferredSymbol == 'ALL']

x1, x2 = 0, 1
y, h, col = all_data[all_data.overall_order.isin([0,1])].fitness.max()-0.01, 0.01, 'k'
ax[0].plot([x1, x1, x2, x2], [y, y+h, y+h, y], lw=1.5, c=col)
ax[0].text((x1+x2)*.5, y+h, "*", ha='center', va='bottom', color=col)

# Add connecting lines between ALL boxplots
# Get positions of 'ALL' boxplots
all_medians = []
for order in range(max_order):
    order_data = all_data[all_data.overall_order == order].fitness
    if not order_data.empty:
        all_medians.append(order_data.median())

# Plot connecting lines
x_positions = range(len(all_medians))
ax[0].plot(x_positions, all_medians, color='gray', linestyle='--', alpha=0.5)

# Create density plot
div_palette = sns.diverging_palette(h_neg=240, h_pos=20, s=70, l=35, sep=1, center='light', n=max_order-1)
sns.kdeplot(filtered_df[filtered_df.overall_order < max_order],
            y='fitness',
            hue='overall_order',
            palette=div_palette,
            common_norm=False,
            fill=True, 
            ax=ax[1])

# Adjust plot aesthetics
ax[0].set_ylim(-0.01, 0.6)
ax[1].set_ylim(-0.01, 0.6)
sns.despine()

# Hide the spines between ax and ax2
ax[1].tick_params(labelleft=False, labelbottom=False, bottom=False)
ax[1].set_ylabel('')
ax[0].legend(loc="upper left", ncol=3)

# Adjust layout
# plt.tight_layout()
plt.savefig('../plots/Figure 1/fitness_by_overall_order_selected_genes.png', transparent=True, dpi=200)
plt.savefig('../plots/Figure 1/fitness_by_overall_order_selected_genes.svg')

# %%
sns.boxplot(data=filtered_df, x='overall_order', y='fitness',
            showfliers=False,
            hue='PreferredSymbol', ax=ax[0])

import statsmodels.api as sm
import statsmodels.formula.api as smf

mod = smf.ols(formula='fitness ~ scale(overall_order) + scale(clipped_init_age)', data=summary)
res = mod.fit()
print(res.summary())



# %%

cohort_color_dict
# %%
summary['clipped_init_age'] = np.where(summary.init_age<0, 0, summary.init_age)
sns.scatterplot(summary, x='clipped_init_age', y='fitness', hue='cohort', palette=cohort_color_dict)
# sns.scatterplot(summary, x='clipped_init_age', y='fitness', hue='part_age_tp_0')

# Customize the plot
plt.xlabel('ATMA', fontsize=12)
plt.ylabel('Fitness', fontsize=12)
plt.ylim(0, 0.6)
sns.despine()

max_age = part_summary.age_wave_1.max()
N = 100_000
ATMA = np.linspace(1, 70, 70)
y = np.log(0.01*N)/(max_age - ATMA)
sns.lineplot(x=ATMA, y=y, color='grey', linestyle='--', label='Minimum\ndetectable fitness')

# Add the filled area under the curve
plt.fill_between(ATMA, y, 0, color='grey', alpha=0.1)  # alpha controls transparency


# Show the plot
plt.tight_layout()
plt.savefig('../plots/Figure 1/fitness_vs_ATMA.png', transparent=True, dpi=200)
plt.savefig('../plots/Figure 1/fitness_vs_ATMA.svg')

plt.show()
plt.clf()
# %%
summary['clipped_init_age'] = np.where(summary.init_age<0, 0, summary.init_age)
sns.scatterplot(summary, x='clipped_init_age', y='fitness', hue='part_age_tp_0', palette='coolwarm')
# sns.scatterplot(summary, x='clipped_init_age', y='fitness', hue='part_age_tp_0')

# Customize the plot
plt.xlabel('ATMA', fontsize=12)
plt.ylabel('Fitness', fontsize=12)
plt.ylim(0, 0.6)
sns.despine()

max_age = part_summary.age_wave_1.max()
N = 100_000
ATMA = np.linspace(1, 70, 70)
y = np.log(0.01*N)/(max_age - ATMA)
sns.lineplot(x=ATMA, y=y, color='grey', linestyle='--', label='Minimum\ndetectable fitness')

# Add the filled area under the curve
plt.fill_between(ATMA, y, 0, color='grey', alpha=0.1)  # alpha controls transparency


# Show the plot
plt.tight_layout()
plt.savefig('../plots/Figure 1/fitness_vs_ATMA_by age.png', transparent= True, dpi=200)
plt.savefig('../plots/Figure 1/fitness_vs_ATMA_by_age.svg')

plt.show()
plt.clf()




# %%

from scipy.stats import linregress
summary['clipped_init_age'] = np.where(summary.init_age < 0, 0, summary.init_age)

ax = sns.scatterplot(
    data=summary[summary.PreferredSymbol.isin(['DNMT3A', 'TET2'])],
    x='clipped_init_age',
    y='fitness',
    hue='PreferredSymbol',
    palette='coolwarm'
)

# Correlations with ATMA
all_regr = linregress(
    summary.clipped_init_age,
    summary.fitness
)

# Correlations with ATMA
d3_regr = linregress(
    summary.loc[summary.PreferredSymbol == 'DNMT3A', 'clipped_init_age'],
    summary.loc[summary.PreferredSymbol == 'DNMT3A', 'fitness']
)

TET2_regr = linregress(
    summary.loc[summary.PreferredSymbol == 'TET2', 'clipped_init_age'],
    summary.loc[summary.PreferredSymbol == 'TET2', 'fitness']
)

# Customize the plot
plt.xlabel('ATMA', fontsize=12)
plt.ylabel('Fitness', fontsize=12)
plt.ylim(0, 0.6)
sns.despine()

max_age = part_summary.age_wave_1.max()
N = 100_000
ATMA = np.linspace(1, 70, 70)
y = np.log(0.01 * N) / (max_age - ATMA)

sns.lineplot(
    x=ATMA,
    y=y,
    color='grey',
    linestyle='--',
    label='Minimum\ndetectable fitness'
)

plt.fill_between(ATMA, y, 0, color='grey', alpha=0.1)

# Add correlation statistics box
stats_text = (
    f"DNMT3A: r = {d3_regr.rvalue:.2f}, p = {d3_regr.pvalue:.2g}\n"
    f"TET2:      r = {TET2_regr.rvalue:.2f}, p = {TET2_regr.pvalue:.2g}"
)

ax.text(
    0.98, 0.98,
    stats_text,
    transform=ax.transAxes,
    ha='right',
    va='top',
    fontsize=10,
    bbox=dict(
        boxstyle='round,pad=0.4',
        facecolor='white',
        edgecolor='grey',
        alpha=0.9
    )
)

plt.savefig(
    'Figure 1/fitness_vs_ATMA_DNMT3A_TET2.png',
    dpi=200,
    transparent=True,
    bbox_inches='tight'
)
# %%
summary['clipped_init_age'] = np.where(summary.init_age < 0, 0, summary.init_age)

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde

fig, ax = plt.subplots()

groups = sorted(summary['clonal_structure_size'].dropna().unique())
palette = sns.color_palette('tab10', n_colors=len(groups))

x_grid = np.linspace(0.01, 1, 500)

for group, color in zip(groups, palette):

    values = summary.loc[
        summary['clonal_structure_size'] == group,
        'fitness'
    ].dropna()

    kde = gaussian_kde(values)
    density = kde(x_grid)

    # Normalize so maximum density = 1
    density_norm = density / density.max()

    # Peak location
    peak_idx = np.argmax(density_norm)
    peak_x = x_grid[peak_idx]

    ax.plot(
        x_grid,
        density_norm,
        color=color,
        label=group
    )

    # Highlight peak
    ax.scatter(
        peak_x,
        1,
        color=color,
        s=45,
        zorder=5
    )

    ax.axvline(
        peak_x,
        color=color,
        linestyle='--',
        alpha=0.4
    )

    # stagger labels vertically to avoid overlap
    label_y = 1.02 + 0.05 * (groups.index(group) % 3)

    ax.text(
        peak_x,
        label_y,
        f'{peak_x:.3f}',
        color=color,
        ha='center',
        va='bottom',
        fontsize=9
    )

ax.set_xlim(0.01, 1)
ax.set_ylim(0, 1.1)

ax.set_xlabel('Fitness')
ax.set_ylabel('Normalized density')
ax.legend(title='Clonal structure size')

sns.despine()
plt.xscale('log')
plt.savefig(
    'Figure 1/fitness_vs_co_ocurrence.svg',
    dpi=200,
    transparent=True,
    bbox_inches='tight'
)

# %%
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

fig, ax = plt.subplots()

for size in [1, 2, 3]:

    vals = (
        summary.loc[
            summary.clonal_structure_size == size,
            'fitness'
        ]
        .dropna()
        .sort_values()
        .values
    )

    survival = 1 - np.arange(1, len(vals) + 1) / len(vals)

    ax.step(
        vals,
        survival,
        where='post',
        label=f'{size}'
    )

ax.set_xscale('log')
ax.set_xlabel('Fitness')
ax.set_ylabel('Fraction with fitness ≥ x')
ax.legend(title='Clonal structure size')
sns.despine()
# %%
outliers = summary[
                (summary.mut_max_VAF<0.05) 
                   & (summary.fitness>0.3) 
                #    & (summary.mut_max_VAF>0.02)
                   ]

outliers[['index', 'p_key']]
outliers_dict = {'DNMT3A c.1122+1G>A': 'Tatton-Brown',
                'U2AF2 c.56173940T>G': 'AML',
                'U2AF1 c.44514777T>C':'AML',
                'PPM1D c.1351G>T': 'Carcinoma',	
                'CBL c.1139T>C': 'CML',
                'CBL c.119149219G>A	': 'AML',
                'BRAF c.140453193T>A': 'CLL',
                'SF3B1 c.198267360T>G	':'AML/CLL',
                'SF3B1 p.K700E': 'AML/CLL',
                'SF3B1 c.2098A>G': 'AML/CLL',
                'SF3B1 c.1998G>T':'AML',
                'SF3B1 c.198266834T>C':'CLL',
                'SRSF2 c.74732959G>T': 'CML',
                'TET2 c.106180841C>T': 'TL',
                    	}
outliers['Reports'] = outliers['index'].map(outliers_dict)

fig, ax = plt.subplots()
sns.regplot(summary, x='fitness', y='mut_max_VAF',
            color='grey',ax=ax)

plt.hlines(0.05, 0.3, 1, linestyle='--', color='red')
plt.vlines(0.3, 0, 0.05, linestyle='--', color='red')

# Add transparent red box
rect = plt.Rectangle((0.3, 0), 0.7, 0.05, 
                    facecolor='red', 
                    alpha=0.1)  # alpha controls transparency

ax.add_patch(rect)
sns.scatterplot(outliers, x='fitness', y='mut_max_VAF', hue='Reports')
sns.despine()
plt.xlabel('Fitness')
plt.ylabel('Max VAF')
# plt.ylim(-0.005,0.5)
plt.yscale('log')

# Set specific y-ticks including 0.05
y_ticks = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
ax.set_yticks(y_ticks)
ax.set_yticklabels(['{:.2f}'.format(y) for y in y_ticks])


plt.legend(loc='upper right')

plt.savefig('../plots/Supp Figure 1/low_vaf_high_fitness.png', transparent=True, dpi=200)
plt.savefig('../plots/Supp Figure 1/low_vaf_high_fitness.svg', transparent=True)

from scipy.stats import linregress
linregress(summary.mut_max_VAF, summary.fitness)
# %%

# export participant_data
with open('../exports/final_participant_list.pk', 'rb') as f:
    cohort = pk.load(f)


len([part for part in cohort if part.shape[0]==3])
sub_cohort = [part for part in cohort if part.shape[0]==3]

# Export mutation-level dataframe
overlaping_columns = [set(part.obs.columns) for part in sub_cohort]
overlaping_columns = list(set.intersection(*overlaping_columns))

summary = pd.concat([part.obs[overlaping_columns] for part in sub_cohort])
summary = summary.sort_values(by='fitness', ascending=False)


# Create filtered dataset for only relevant genes
filtered_df = summary[summary.PreferredSymbol.isin(['DNMT3A', 'TET2','PPM1D', 'ASXL1'])]
summary_copy = summary.copy()

summary_copy['PreferredSymbol'] = 'ALL'
filtered_df = pd.concat([filtered_df, summary_copy])

filtered_df = filtered_df[filtered_df.overall_order<max_order]
filtered_df = filtered_df.sort_values(by='PreferredSymbol')
filtered_df = filtered_df[filtered_df.fitness<0.6]

sns.boxplot(data=filtered_df, x='overall_order', y='fitness',
            showfliers=False,
            hue='PreferredSymbol')

import statsmodels.api as sm
import statsmodels.formula.api as smf

mod = smf.ols(formula='fitness ~ scale(overall_order) + scale(clipped_init_age)', data=summary)
res = mod.fit()
print(res.summary())

# %%

gene_counter = Counter(summary.PreferredSymbol)
keep_genes = [k for k, v in gene_counter.items() if v>2]

grouped_summary = summary[summary.PreferredSymbol.isin(keep_genes)
                        ].groupby('PreferredSymbol'
                            ).mean(numeric_only=True
                                ).sort_values('init_age', ascending=False
                                              )

gene_order = grouped_summary.index
# Create figure with broken axis
f, ax = plt.subplots(figsize=(14, 6))

# Plot the same data on both axes
sns.boxplot(data=summary[summary.PreferredSymbol.isin(keep_genes)],
            x='PreferredSymbol', y='clipped_init_age',
            order=gene_order,
            showfliers=True, palette=sns.color_palette(), legend=False,
            ax=ax)


plt.xticks(rotation=55)
plt.xlabel('Gene')
change_boxplot_opacity(ax, 0.7)
sns.despine()


# %%
summary_filtered.groupby('PreferredSymbol').mean(numeric_only=True).fitness['TET2']
sns.boxplot(summary_filtered, x='PreferredSymbol', y='fitness')

# %%
summary.groupby('PreferredSymbol').mean(numeric_only=True)


# %%

import pandas as pd

import seaborn as sns
import matplotlib.pyplot as plt

data = []

for cohort_name in ['LBC', 'sardiNIA']:
    for part in cohort:
        if part.uns['cohort'] == cohort_name:
            sex = part.uns['sex']

            for fitness in part.obs['fitness'].values:
                data.append({
                    'Cohort': cohort_name,
                    'Sex': sex,
                    'Fitness': fitness
                })

df = pd.DataFrame(data)

plt.figure()

sns.boxplot(
    data=df,
    x='Cohort',
    y='Fitness',
    hue='Sex',
    hue_order=['M', 'F'],
    showfliers=False
)
sns.despine()

plt.xlabel('Cohort')
plt.ylabel('Fitness')
plt.title('Fitness distribution by sex and cohort')
plt.legend(title='Sex')
plt.tight_layout()
plt.savefig('Supp Figure 1/Sex_diff.png', transparent=True)
plt.show()


# %%
