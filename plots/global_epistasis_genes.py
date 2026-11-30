# %%
import sys
sys.path.append("..")   # fix to import modules from root
from src.general_imports import *
from src.aux import *
from src.survival_predictor_aux import *


import pickle as pk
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

# %%# %%
from scipy.stats import linregress

df['global_epistasis_pvalue'] = np.nan
df['global_epistasis_rvalue'] = np.nan
for mut_gene in df.mut_gene.unique():
    filtered_df = df[df.mut_gene == mut_gene]
    if (filtered_df.PreferredSymbol.unique().shape[0]>1 and len(filtered_df)>5):
        regr = linregress(filtered_df.ref_fitness, filtered_df.diff_fitness)
        df.loc[df.mut_gene == mut_gene, 'global_epistasis_pvalue'] = regr.pvalue
        df.loc[df.mut_gene == mut_gene, 'global_epistasis_rvalue'] = regr.rvalue
        df.loc[df.mut_gene == mut_gene, 'global_epistasis_slope'] = regr.slope
# %%


# filtered_df = df[df.global_epistasis_pvalue< 0.5]
filtered_df = df[~np.isnan(df.global_epistasis_pvalue)].copy()
filtered_df = filtered_df.sort_values(by='global_epistasis_rvalue')

fig, ax = plt.subplots()

sns.scatterplot(data=filtered_df, x='ref_fitness', y='diff_fitness', ax=ax)
sns.regplot(data=filtered_df, x='ref_fitness', y='diff_fitness', color='red', scatter=False, ax=ax)
# ax.set_ylim(-0.15, 0.4)
ax.set_xlim(0,0.3)
ax.set_xlabel('avg fitness of co-mutant gene')
ax.set_ylabel('fitness difference')

regr = linregress(filtered_df.ref_fitness, filtered_df.diff_fitness)
plt.title(f'Slope: {regr.slope:.2f}\n' 
          + f'R\u00b2: {regr.rvalue**2:.2f}, P-value:{regr.pvalue:.2f} ')
sns.despine()


plt.savefig('../plots/Figure 3/global_epistasis.png')
plt.savefig('../plots/Figure 3/global_epistasis.svg')
# %%
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Get unique genes and calculate grid dimensions
unique_genes = filtered_df['mut_gene'].unique()
n_genes = len(unique_genes)
n_cols = 3
n_rows = int(np.ceil(n_genes / n_cols))

# Create subplots
fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4*n_rows))
axes = axes.flatten() if n_genes > 1 else [axes]  # Handle single subplot case

# Plot each gene
for i, gene in enumerate(unique_genes):
    ax = axes[i]
    gene_data = filtered_df[filtered_df['mut_gene'] == gene]
    
    # Scatter plot with default color
    sns.scatterplot(data=gene_data, 
                    x='ref_fitness', 
                    y='diff_fitness', 
                    ax=ax)
    
    # Regression line and confidence interval in red
    sns.regplot(data=gene_data, 
                x='ref_fitness', 
                y='diff_fitness', 
                ax=ax,
                ci=90,
                scatter=False,  # Don't plot dots again
                color='red')
    
    # Get slope and create title
    slope = np.round(filtered_df[filtered_df.mut_gene==gene].iloc[0].global_epistasis_slope, 2)
    title = f'{gene}\nSlope: {slope}'
    
    ax.set_title(title, y=0.8)  # Lower the title position
    ax.set_ylim(-0.2, 0.4)
    ax.set_xlim(0,0.3)
    ax.set_xlabel('avg fitness of co-mutant gene')
    ax.set_ylabel('fitness difference')
    ax.axhline(y=0, color='grey', linestyle='--', alpha=0.7)

# Hide empty subplots if any
for i in range(n_genes, len(axes)):
    axes[i].set_visible(False)

# fig.suptitle('Fitness Correlation by Reference Gene', y=1.02)
plt.tight_layout()
sns.despine()
plt.savefig('../plots/Figure 3/global_epistasis_grid.png')
plt.savefig('../plots/Figure 3/global_epistasis_grid.svg')
plt.show()

# %%

filtered_df['mut_gene_avg_fitness'] = filtered_df['mut_gene'].map(fitness_dict)
grouped = filtered_df.groupby('mut_gene').mean(numeric_only='True')

# Create the plot with more control
sns.scatterplot(data=grouped.reset_index(), x='mut_gene_avg_fitness', y='global_epistasis_slope')
sns.regplot(data=grouped.reset_index(), x='mut_gene_avg_fitness', y='global_epistasis_slope', color ='red', ci=90, scatter=False)

# Calculate offset based on y-axis range
y_range = grouped['global_epistasis_slope'].max() - grouped['global_epistasis_slope'].min()
offset = y_range * 0.02  # 2% of the y-range

# Add text labels with offset
for idx, row in grouped.iterrows():
    plt.text(row['mut_gene_avg_fitness'], row['global_epistasis_slope'] + offset, 
             idx, ha='center', va='bottom')
    
plt.axhline(y=0, color='grey', linestyle='--', alpha=0.7)
plt.xlabel('avg gene fitness')
plt.ylabel('global epistasis slope')
sns.despine()

plt.savefig('../plots/Figure 3/global_epistasis_slope_vs_avg_fitness.png')
plt.savefig('../plots/Figure 3/global_epistasis_slope_vs_avg_fitness.svg')
plt.show()


linregress(grouped.mut_gene_avg_fitness, grouped.global_epistasis_slope)
# %%


filtered_df.to_csv('global_epistasis.csv')

