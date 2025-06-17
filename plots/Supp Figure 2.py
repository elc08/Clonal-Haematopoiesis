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
# normalise_parameter(summary, 'log_fitness')

# convert clonal structure to tuple (needed for grouping)
summary['clonal_structure'] = summary['clonal_structure'].apply(eval)
summary['clonal_structure_tuple'] = summary['clonal_structure'].apply(tuple)
summary['cs_tuple_genes'] = summary.clonal_structure_tuple.map(lambda x: tuple([m.split(' ')[0] for m in x]))


cs_df = summary.groupby(['compound_id', 'cs_tuple_genes']).mean(numeric_only=True)
cs_df = cs_df.reset_index()

filtered_gene = 'PPM1D'
min_mut = 0


# node colors
df = pd.DataFrame(columns=['PreferredSymbol', 'fitness', 'log_fitness'])

# Calculate normalized node colors
for i, row in cs_df.iterrows():
    gene_tuple = row.cs_tuple_genes
    if filtered_gene in gene_tuple:
        gene_list = list(gene_tuple)
        gene_list.remove(filtered_gene)
        if len(gene_list) == 0:
            df = pd.concat([df,
                                pd.DataFrame({'PreferredSymbol': 'single',
                                              'fitness':[row.fitness],
                                              'log_fitness': [row.log_fitness]})],
                                             ignore_index=True)
        else:
            # add an instance of co-occurrence only one per co-mutation
            for gene in set(gene_list):
                df = pd.concat([df,
                                    pd.DataFrame({'PreferredSymbol': [gene],
                                                'fitness':[row.fitness],
                                    'log_fitness': [row.log_fitness]})], ignore_index=True)

gene_counts = df.PreferredSymbol.value_counts()
keep_genes = [g for g, v in gene_counts.items() if v>min_mut]
df = df[df.PreferredSymbol.isin(keep_genes)].copy()
order = df.groupby(by='PreferredSymbol').mean().sort_values(
    by='log_fitness', ascending=True).index

ax = sns.boxplot(x=df.PreferredSymbol,
                 y=df.log_fitness,
                 showmeans=True,
                 order=order,
                 color='grey')

pairs = [(x, 'single') for x in df.PreferredSymbol.unique() if x!= 'single']
keep_pairs = []
ps=[]
for p in pairs:
    s, p_value = stats.brunnermunzel(df[df.PreferredSymbol==p[0]].log_fitness,
                        df[df.PreferredSymbol==p[1]].log_fitness)
    print (p, len(df[df.PreferredSymbol==p[0]]), p_value)
    # if p_value < 0.05:
    # keep_pairs.append(p)
    ps.append(p_value)
ps = np.array(ps)
ps = stats.false_discovery_control(ps, method='by')
significant_pairs = [pairs[i] for i in 
                     np.argwhere(ps<0.05).flatten()]

if len(significant_pairs) >0:
    annotator = Annotator(ax, significant_pairs, data=df, x='PreferredSymbol', y='log_fitness', order=order)
    annotator.configure(test='Brunner-Munzel', text_format='simple', loc='inside')
    annotator.apply_and_annotate()

sns.despine()
plt.title(f'{filtered_gene} context specific\nfitness differences')
plt.xlabel('')
plt.ylabel('Log Fitness')
plt.xticks(rotation=45)

change_boxplot_opacity(ax, 0.7)

plt.savefig(f'../plots/Supp Figure 3/network_differences_{filtered_gene}.png', 
            bbox_inches='tight', transparent=True, dpi=200 )

df.groupby(by='PreferredSymbol').mean()
Counter(df.PreferredSymbol)
# %%
from itertools import combinations
order = [1,2,3,4]
pairs = list(combinations(order,2))
ax= sns.swarmplot(x=summary.clonal_structure_size, y=summary.fitness)

annotator = Annotator(ax, pairs, x=summary.clonal_structure_size, y=summary.fitness, order=order)
annotator.configure(test='Mann-Whitney', text_format='star', loc='inside')
annotator.apply_and_annotate()
sns.despine()
plt.xlabel('')
plt.ylabel('Fitness')

plt.ylim(0, 1.2)
plt.savefig('../plots/Supp Figure 3/clone_size_vs_fitness.png', transparent=True,dpi=200)
plt.savefig('../plots/Supp Figure 3/clone_size_vs_fitness.svg')


# %%


summary = pd.read_csv('../results/mutation_df.csv', index_col=0)
summary['log_fitness'] = np.log(summary.fitness)

# Create categories:
inverse_gene_categories = {
    # Existing genes remain unchanged
    'ASXL1': 'ER',
    'TET2': 'ER',
    'DNMT3A': 'ER',
    'SF3B1': 'RS',
    'PPM1D': 'ST',
    'TP53': 'TF',
    'CBL': 'ST',
    'SRSF2': 'RS',
    'NOTCH1': 'ST',
    'JAK2': 'ST',
    'CREBBP': 'ER',
    'BCORL1': 'TF',
    'KRAS': 'ST',
    'U2AF1': 'RS',
    'BRCC3': 'CS',
    'STAG2': 'CS',
    'WT1': 'TF',
    'GNAS': 'ST',
    'ZRSR2': 'RS',
    'EZH2': 'ER',
    'ZNF318': 'TF',
    'RAD21': 'CS',
    'SMC1A': 'CS',
    'CUX1': 'TF',
    'KDM6A': 'ER',
    'GNB1': 'ST',
    'LUC7L2': 'RS',
    'SMC3': 'CS',
    'NRAS': 'ST',
    'U2AF2': 'RS',
    'CEBPA': 'TF',
    'PTPN11': 'ST',
    'SH2B3': 'ST',
    'CTCF': 'CS',
    'NF1': 'ST',
    'PRPF40B': 'RS',
    'PHF6': 'ER',
    'BRAF': 'ST',
    'MPL': 'ST',
    'IDH1': 'ER',
    'RUNX1': 'TF',
    'IDH2': 'ER',
    'ZBTB33': 'TF',
    'ETV6': 'TF',
    'SF3A1': 'RS',
    'PTEN': 'ST',
    'GATA2': 'TF',
    'CALR': 'ST',
    'KMT2A': 'ER',
    'BCOR': 'TF',
    'CSF3R': 'ST',
    'KIT': 'ST',
    'SF1': 'RS',
    'FLT3': 'ST'
}


summary['gene_category'] = summary.PreferredSymbol.map(inverse_gene_categories)

# convert clonal structure to tuple (needed for grouping)
summary['clonal_structure'] = summary['clonal_structure'].apply(eval)
summary['clonal_structure_tuple'] = summary['clonal_structure'].apply(tuple)
summary['cs_tuple_genes'] = summary.clonal_structure_tuple.map(lambda x: tuple([inverse_gene_categories[
    m.split(' ')[0]] for m in x]))


summary
# %%

cs_df = summary.groupby(['compound_id', 'cs_tuple_genes']).mean(numeric_only=True)
cs_df = cs_df.reset_index()

gene_categories_list = set(inverse_gene_categories.values())
min_mut = 1

for filtered_gene in gene_categories_list:

    # node colors
    df = pd.DataFrame(columns=['PreferredSymbol', 'fitness', 'log_fitness'])

    # Calculate normalized node colors
    for i, row in cs_df.iterrows():
        gene_tuple = row.cs_tuple_genes
        if filtered_gene in gene_tuple:
            gene_list = list(gene_tuple)
            gene_list.remove(filtered_gene)
            if len(gene_list) == 0:
                df = pd.concat([df,
                                    pd.DataFrame({'PreferredSymbol': 'single - '+ filtered_gene,
                                                'fitness':[row.fitness],
                                                'log_fitness': [row.log_fitness]})],
                                                ignore_index=True)
            else:
                # add an instance of co-occurrence only one per co-mutation
                for gene in set(gene_list):
                    df = pd.concat([df,
                                        pd.DataFrame({'PreferredSymbol': [filtered_gene + ' - ' + gene],
                                                    'fitness':[row.fitness],
                                        'log_fitness': [row.log_fitness]})], ignore_index=True)

    gene_counts = df.PreferredSymbol.value_counts()
    keep_genes = [g for g, v in gene_counts.items() if v>min_mut]
    df = df[df.PreferredSymbol.isin(keep_genes)].copy()
    order = df.groupby(by='PreferredSymbol').mean().sort_values(
        by='log_fitness', ascending=True).index

    ax = sns.boxplot(x=df.PreferredSymbol,
                    y=df.log_fitness,
                    showmeans=True,
                    order=order,
                    color='grey')

    pairs = [(x, 'single - ' + filtered_gene) for x in df.PreferredSymbol.unique() if x!= 'single']
    from itertools import combinations
    # pairs = list(combinations(df.PreferredSymbol.unique(), 2))
    keep_pairs = []
    ps=[]
    for p in pairs:
        s, p_value = stats.brunnermunzel(df[df.PreferredSymbol == p[0]].log_fitness,
                            df[df.PreferredSymbol==p[1]].log_fitness)
        print (p, len(df[df.PreferredSymbol==p[0]]), p_value)
        # if p_value < 0.05:
        # keep_pairs.append(p)
        ps.append(p_value)

    ps = np.array(ps)
    ps = np.where(np.isnan(ps), 1, ps)
    ps = stats.false_discovery_control(ps, method='by')
    significant_pairs = [pairs[i] for i in 
                        np.argwhere(ps<0.05).flatten()]

    if len(significant_pairs) >0:
        annotator = Annotator(ax, significant_pairs, data=df, x='PreferredSymbol', y='log_fitness', order=order)
        annotator.configure(test='Brunner-Munzel', text_format='simple', loc='inside')
        annotator.apply_and_annotate()

    sns.despine()
    plt.title(f'{filtered_gene} context specific\nfitness differences')
    plt.xlabel('')
    plt.ylabel('Log Fitness')
    plt.xticks(rotation=45)

    change_boxplot_opacity(ax, 0.7)
    plt.savefig(f'../plots/Supp Figure 3/network_differences_{filtered_gene}.png', 
                bbox_inches='tight', transparent=True, dpi=200 )
    plt.show()

    plt.clf()
# %%
# All together
from itertools import combinations
cs_df = summary.groupby(['compound_id', 'cs_tuple_genes']).mean(numeric_only=True)
cs_df = cs_df.reset_index()

gene_categories_list = set(inverse_gene_categories.values())


# node colors
df = pd.DataFrame(columns=['PreferredSymbol', 'fitness', 'log_fitness'])

row = cs_df.iloc[-3]
# Calculate normalized node colors
for i, row in cs_df.iterrows():
    gene_tuple = row.cs_tuple_genes
    gene_list = list(gene_tuple)
    gene_list.sort()
    if len(gene_list) == 1:
        df = pd.concat([df,
                pd.DataFrame({'PreferredSymbol': ['single - '+ gene_list[0]],
                                        'fitness':[row.fitness],
                                        'log_fitness': [row.log_fitness]})],
                                        ignore_index=True)
    else:
        # create list of unique genes in clone
        all_pairs = list(combinations(gene_list, 2)) # combinations doesn't repeat pairs
        for gene_pair in all_pairs:
            df = pd.concat([df,
                                pd.DataFrame({'PreferredSymbol': [" - ".join(gene_pair)],
                                            'fitness':[row.fitness],
                                'log_fitness': [row.log_fitness]})], ignore_index=True)

gene_counts = df.PreferredSymbol.value_counts()
keep_genes = [g for g, v in gene_counts.items() if v>min_mut]
df = df[df.PreferredSymbol.isin(keep_genes)].copy()
order = df.groupby(by='PreferredSymbol').mean().sort_values(
    by='log_fitness', ascending=True).index
# %%
f, ax = plt.subplots(figsize=(10,7))

sns.boxplot(x=df.PreferredSymbol,
                y=df.log_fitness,
                showmeans=True,
                order=order,
                color='grey', ax=ax)

# pairs = [(x, 'single') for x in df.PreferredSymbol.unique() if x!= 'single']
from itertools import combinations
pairs = list(combinations(df.PreferredSymbol.unique(), 2))
keep_pairs = []
ps=[]
for p in pairs:
    s, p_value = stats.brunnermunzel(df[df.PreferredSymbol==p[0]].log_fitness,
                        df[df.PreferredSymbol==p[1]].log_fitness)
    print (p, len(df[df.PreferredSymbol==p[0]]), p_value)
    # if p_value < 0.05:
    # keep_pairs.append(p)
    ps.append(p_value)

ps = np.array(ps)
ps = np.where(np.isnan(ps), 1, ps)
ps = stats.false_discovery_control(ps, method='by')
significant_pairs = [pairs[i] for i in 
                    np.argwhere(ps<0.05).flatten()]

if len(significant_pairs) >0:
    annotator = Annotator(ax, significant_pairs, data=df, x='PreferredSymbol', y='log_fitness', order=order)
    annotator.configure(test='Brunner-Munzel', text_format='star', loc='inside')
    annotator.apply_and_annotate()

sns.despine()
plt.title(f'{filtered_gene} context specific\nfitness differences')
plt.xlabel('')
plt.ylabel('Log Fitness')
plt.xticks(rotation=45, ha='right')

change_boxplot_opacity(ax, 0.7)
plt.savefig(f'../plots/Supp Figure 3/network_differences_categories.png', 
            bbox_inches='tight', transparent=True, dpi=200 )
plt.savefig(f'../plots/Supp Figure 3/network_differences_categories.png', 
            bbox_inches='tight', transparent=True, dpi=200 )
plt.show()

plt.clf()
# %%

summary = pd.read_csv('../results/mutation_df.csv', index_col=0)
summary['log_fitness'] = np.log(summary.fitness)

# Create categories:
inverse_gene_categories = {
    # Existing genes remain unchanged
    'ASXL1': 'ER',
    'TET2': 'ER',
    'DNMT3A': 'ER',
    'SF3B1': 'RS',
    'PPM1D': 'ST',
    'TP53': 'TF',
    'CBL': 'ST',
    'SRSF2': 'RS',
    'NOTCH1': 'ST',
    'JAK2': 'ST',
    'CREBBP': 'ER',
    'BCORL1': 'TF',
    'KRAS': 'ST',
    'U2AF1': 'RS',
    'BRCC3': 'CS',
    'STAG2': 'CS',
    'WT1': 'TF',
    'GNAS': 'ST',
    'ZRSR2': 'RS',
    'EZH2': 'ER',
    'ZNF318': 'TF',
    'RAD21': 'CS',
    'SMC1A': 'CS',
    'CUX1': 'TF',
    'KDM6A': 'ER',
    'GNB1': 'ST',
    'LUC7L2': 'RS',
    'SMC3': 'CS',
    'NRAS': 'ST',
    'U2AF2': 'RS',
    'CEBPA': 'TF',
    'PTPN11': 'ST',
    'SH2B3': 'ST',
    'CTCF': 'CS',
    'NF1': 'ST',
    'PRPF40B': 'RS',
    'PHF6': 'ER',
    'BRAF': 'ST',
    'MPL': 'ST',
    'IDH1': 'ER',
    'RUNX1': 'TF',
    'IDH2': 'ER',
    'ZBTB33': 'TF',
    'ETV6': 'TF',
    'SF3A1': 'RS',
    'PTEN': 'ST',
    'GATA2': 'TF',
    'CALR': 'ST',
    'KMT2A': 'ER',
    'BCOR': 'TF',
    'CSF3R': 'ST',
    'KIT': 'ST',
    'SF1': 'RS',
    'FLT3': 'ST'
}


summary['gene_category'] = summary.PreferredSymbol.map(inverse_gene_categories)

# convert clonal structure to tuple (needed for grouping)
summary['clonal_structure'] = summary['clonal_structure'].apply(eval)
summary['clonal_structure_tuple'] = summary['clonal_structure'].apply(tuple)
summary['cs_tuple_genes'] = summary.clonal_structure_tuple.map(lambda x: tuple([inverse_gene_categories[
    m.split(' ')[0]] for m in x]))


cs_df = summary.groupby(['compound_id', 'cs_tuple_genes']).mean(numeric_only=True)
cs_df = cs_df.reset_index()

gene_categories_list = ['ER', 'TF', 'CS', 'ST', 'RS']

filtered_gene = 'ER'
global_df = pd.DataFrame(columns=['REF', 'CO', 'fitness', 'log_fitness'])
row = cs_df.iloc[-3]
pairs = []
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
                                            'CO': 'single',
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
   
    global_df = pd.concat([global_df, focused_df], ignore_index=True)
    focused_pairs.extend(
        [((filtered_gene, 'single'),
          (filtered_gene, x)) for x in focused_df.CO.unique() if x!= 'single'])
    
    # compute Brunner Munzel test for single vs co-occurrence in each reference pathway
    ps = []
    for p in focused_pairs:
        s, p_value = stats.brunnermunzel(focused_df[focused_df.CO == 'single'].log_fitness,
                            focused_df[focused_df.CO == p[1][1]].log_fitness)
        ps.append(p_value)

    ps = np.array(ps)
    ps = np.where(np.isnan(ps), 1, ps)
    ps = stats.false_discovery_control(ps, method='by')
    significant_pairs = [focused_pairs[i] for i in 
                        np.argwhere(ps<0.05).flatten()]
    
    pairs.extend(significant_pairs)
    # if len(significant_pairs) >0:
    #     annotator = Annotator(ax, significant_pairs, data=df, x='PreferredSymbol', y='log_fitness', order=order)
    #     annotator.configure(test='Brunner-Munzel', text_format='simple', loc='inside')
    #     annotator.apply_and_annotate()

    # sns.despine()
    # plt.title(f'{filtered_gene} context specific\nfitness differences')
    # plt.xlabel('')
    # plt.ylabel('Log Fitness')
    # plt.xticks(rotation=45)

    # change_boxplot_opacity(ax, 0.7)
    # plt.savefig(f'../plots/Supp Figure 3/network_differences_{filtered_gene}.png', 
    #             bbox_inches='tight', transparent=True, dpi=200 )
    # plt.show()

    # plt.clf()

Counter(global_df[global_df.REF=='RS'].CO)
global_df[global_df.REF=='RS'].groupby('CO').mean(numeric_only=True)

pairs
# %%
order = gene_categories_list
hue_order = ['single'] + gene_categories_list
x='REF'
y='log_fitness'
hue='CO'
fig, ax = plt.subplots(figsize=(10,6))
sns.boxplot(data=global_df, x=x, y=y,
            hue=hue, order=order, 
            hue_order=hue_order, ax=ax)
# Annotator.new_plot(ax, pairs, data=global_df, x=x, y=y, order=order, hue=hue, hue_order=hue_order)

annotator = Annotator(ax, pairs, data=global_df, x=x, y=y,
            hue=hue, order=order, 
            hue_order=hue_order)
annotator.configure(test='Brunner-Munzel', text_format='simple', loc='inside')
annotator.apply_and_annotate()
sns.despine()
change_boxplot_opacity(ax, 0.7)

# Create dictionary for label mapping
label_dict = {
    'single': 'single mutation',
    'ER': 'Epigenetic Regulator (ER)',
    'TF': 'Transcription Factor (TF)',
    'CS': 'Chromatin Structure (CR)',
    'ST': 'Signal Transduction (ST)',
    'RS': 'RNA Splicing (RS)'
}

# Get the current legend handles and labels
handles, labels = ax.get_legend_handles_labels()

# Create new labels using the dictionary
new_labels = [label_dict[label] for label in labels]

# Update legend with new labels and position
ax.legend(handles, 
         [label_dict[label] for label in labels],
         bbox_to_anchor=(0.5, 1.15),  # Center at the top
         loc='center',                # Center alignment
         ncol=3,                      # Split into 3 columns
         borderaxespad=0.)            # Remove padding between legend and plot

plt.xlabel('Refence Gene Category')
plt.ylabel('Log Fitness')
plt.tight_layout()
plt.savefig('Supp Figure 3/network_difference_categories_all.png', transparent=True, dpi=200)
# %%