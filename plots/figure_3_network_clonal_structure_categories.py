# %%
import sys
sys.path.append("..")   # fix to import modules from root
from src.general_imports import *
from src.clonal_inference import *
from src.blood_markers_aux import *
from src.aux import *

import pandas as pd
from pyvis.network import Network
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import ast
from collections import Counter
from itertools import combinations
import networkx as nx

min_edge_size = 1
min_node_size = 1
in_edge = True
contains_gene = None

# Create new summary so we can convert clonal structures to tuples
# Import results
with open('../exports/final_participant_list.pk', 'rb') as f:
    cohort = pk.load(f)


summary = pd.read_csv('../results/mutation_df.csv', index_col=0)
summary['log_fitness'] = np.log(summary.fitness)
normalise_parameter(summary, 'log_fitness')

# Create categories:
inverse_gene_categories = {
    # Existing genes remain unchanged
    'ASXL1': 'Epigenetic_Regulation',
    'TET2': 'Epigenetic_Regulation',
    'DNMT3A': 'Epigenetic_Regulation',
    'SF3B1': 'RNA_Splicing_Processing',
    'PPM1D': 'Signal_Transduction',
    'TP53': 'Transcription_Factors',
    'CBL': 'Signal_Transduction',
    'SRSF2': 'RNA_Splicing_Processing',
    'NOTCH1': 'Signal_Transduction',
    'JAK2': 'Signal_Transduction',
    'CREBBP': 'Epigenetic_Regulation',
    'BCORL1': 'Transcription_Factors',
    'KRAS': 'Signal_Transduction',
    'U2AF1': 'RNA_Splicing_Processing',
    'BRCC3': 'Chromatin_Structure',
    'STAG2': 'Chromatin_Structure',
    'WT1': 'Transcription_Factors',
    'GNAS': 'Signal_Transduction',
    'ZRSR2': 'RNA_Splicing_Processing',
    'EZH2': 'Epigenetic_Regulation',
    'ZNF318': 'Transcription_Factors',
    'RAD21': 'Chromatin_Structure',
    'SMC1A': 'Chromatin_Structure',
    'CUX1': 'Transcription_Factors',
    'KDM6A': 'Epigenetic_Regulation',
    'GNB1': 'Signal_Transduction',
    'LUC7L2': 'RNA_Splicing_Processing',
    'SMC3': 'Chromatin_Structure',
    'NRAS': 'Signal_Transduction',
    'U2AF2': 'RNA_Splicing_Processing',
    'CEBPA': 'Transcription_Factors',
    'PTPN11': 'Signal_Transduction',
    'SH2B3': 'Signal_Transduction',
    'CTCF': 'Chromatin_Structure',
    'NF1': 'Signal_Transduction',
    'PRPF40B': 'RNA_Splicing_Processing',
    'PHF6': 'Epigenetic_Regulation',
    'BRAF': 'Signal_Transduction',
    'MPL': 'Signal_Transduction',
    'IDH1': 'Epigenetic_Regulation',
    'RUNX1': 'Transcription_Factors',
    'IDH2': 'Epigenetic_Regulation',
    'ZBTB33': 'Transcription_Factors',
    'ETV6': 'Transcription_Factors',
    'SF3A1': 'RNA_Splicing_Processing',
    'PTEN': 'Signal_Transduction',
    'GATA2': 'Transcription_Factors',
    'CALR': 'Signal_Transduction',
    'KMT2A': 'Epigenetic_Regulation',
    'BCOR': 'Transcription_Factors',
    'CSF3R': 'Signal_Transduction',
    'KIT': 'Signal_Transduction',
    'SF1': 'RNA_Splicing_Processing',
    'FLT3': 'Signal_Transduction'
}


summary['gene_category'] = summary.PreferredSymbol.map(inverse_gene_categories)

# convert clonal structure to tuple (needed for grouping)
summary['clonal_structure'] = summary['clonal_structure'].apply(eval)
summary['clonal_structure_tuple'] = summary['clonal_structure'].apply(tuple)
summary['cs_tuple_genes'] = summary.clonal_structure_tuple.map(lambda x: tuple([inverse_gene_categories[
    m.split(' ')[0]] for m in x]))

# Group summary so that we just have one instance of each clonal structure
# notice that we can take the mean of fitness in a clonal structure
# as it does not vary between mutations in the structure 
cs_df = summary.groupby(['compound_id', 'cs_tuple_genes']).mean(numeric_only=True)
cs_df = cs_df.reset_index()

# Initialize NetworkX graph
G = nx.Graph()

# Create colormap
cmap = mpl.colormaps['plasma']
# Calculate min and max for normalization 
min_log_fitness = np.amin(summary.log_fitness)
max_log_fitness = np.amax(summary.log_fitness)

# Create normalized colormap
norm = mpl.colors.Normalize(vmin=min_log_fitness, vmax=max_log_fitness)
cmap = mpl.colormaps['plasma']
color_mapper = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)

# Add all possible nodes to NetworkX graph
# Nodes and size
list_nodes = []
for i, row in cs_df.iterrows():
    list_nodes.extend(row.cs_tuple_genes)

gene_dict = Counter(list_nodes)

# node colors
node_df = pd.DataFrame(columns=['PreferredSymbol', 'fitness', 'log_fitness'])

# Calculate normalized node colors
for i, row in cs_df.iterrows():
    gene_tuple  = row.cs_tuple_genes
    for gene in gene_tuple:
        node_df = pd.concat([node_df,
                            pd.DataFrame({'PreferredSymbol': [gene],
                                        'fitness':[row.fitness],
                            'log_fitness': [row.log_fitness]})], ignore_index=True)

node_df = node_df.groupby('PreferredSymbol').mean()
node_df['size'] = node_df.index.map(gene_dict)
node_df['size_log'] = 5 + np.log(np.array(node_df['size']))

node_color_rgba = color_mapper.to_rgba(node_df.log_fitness)
node_color_hex = [mpl.colors.rgb2hex(color) for color in node_color_rgba]
node_df['hex'] = node_color_hex

# extract pairs of genes in clonal structure and their clonal fitness
all_edges = []
edge_df = pd.DataFrame(columns=['edge', 'fitness', 'log_fitness'])
for i, row in cs_df.iterrows():
    gene_tuple = row.cs_tuple_genes
    if len(gene_tuple) > 1:
        # sort genes so that we can group edges properly
        gene_tuple = sorted(gene_tuple)
        gene_pairs = list(combinations(gene_tuple, 2))

        for pair in gene_pairs:
            edge_df = pd.concat([edge_df,
                                pd.DataFrame({'edge':[pair],
                                            'fitness':row.fitness,
                                            'log_fitness':row.log_fitness})],
                                ignore_index=True)

edge_size = Counter(edge_df.edge)
edge_df = edge_df.groupby('edge').mean()
edge_df['edge_size'] = edge_df.index.map(edge_size)
edge_df['log_edge_size'] = 1 + np.log(1 + np.array(edge_df.edge_size))
edge_df = edge_df.sort_values(by='edge_size', ascending=False)
edge_color_rgba = color_mapper.to_rgba(edge_df.log_fitness)
edge_color_hex = [mpl.colors.rgb2hex(color) for color in edge_color_rgba]
edge_df['hex'] = edge_color_hex

edge_df = edge_df.reset_index()

# find all nodes that are endpoints of some edge
nodes_in_edge = []
for i, row in edge_df.iterrows():
    nodes_in_edge.extend(list(row.edge))
nodes_in_edge = set(nodes_in_edge)

# find nodes and edges in edges to linking to contain_gene
if contains_gene:
    contains_gene_edges = []
    contains_gene_nodes = []
    for i, row in edge_df.iterrows():
        if contains_gene in row.edge:
            contains_gene_edges.append(row.edge)
            contains_gene_nodes.extend(row.edge)
    keep_nodes = list(set(contains_gene_nodes).intersection(nodes_in_edge))
    keep_edges = list(contains_gene_edges)
else:
    keep_nodes = nodes_in_edge
    keep_edges = edge_df.edge.to_list()



# Add nodes and edges to graph object
# Add nodes with sizes and colors
node_df = node_df.reset_index()
for i, row in node_df.iterrows():
    # only add nodes that are connected through some edge
    if row.PreferredSymbol in keep_nodes:
            rename_car = row.PreferredSymbol.replace('_', ' ')
            G.add_node(row.PreferredSymbol, label=rename_car, size=row.size_log, color=row.hex, font=100)

for i, row in edge_df.iterrows():
    if row.edge in keep_edges:
        G.add_edge(row.edge[0], row.edge[1],
                weight=row['log_edge_size'],
                color=row['hex'])

# Initialize pyvis Network
net = Network(height="1000px", width="1000px")

# net = Network()
font_size = 20
# Add nodes to pyvis Network
for node in G.nodes(data=True):
        net.add_node(node[0], size=node[1]['size'], color=node[1]['color'],
                    font={'size': font_size})

# Add edges to pyvis Network
for edge in G.edges(data=True):
    net.add_edge(edge[0], edge[1], width=edge[2]['weight'], color=edge[2]['color'])

# # Options
net.set_options("""
    const options = {
        "physics": {
            "forceAtlas2Based": {
        "gravitationalConstant": -262,
        "springLength": 100
        },
        "minVelocity": 0.75,
        "solver": "forceAtlas2Based",
        "timestep": 0.48
    }
    }
    """)

# net.show_buttons(filter_=['physics'])
# Save graph
if contains_gene is None:
    net.save_graph(name='../results/clonal_structure_cat_graph.html')
else:
    net.save_graph(name=f'../results/clonal_structure_cat_{contains_gene}_graph.html')

# %%
# Plot legends
fig, ax = plt.subplots()

# Colorbar for node colors
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=min_log_fitness, vmax=max_log_fitness))
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax, orientation='vertical')
cbar.set_label('Normalised log Fitness')

# Width legend for edges
thickness_levels = [1.7, 4.95]  # Example thickness levels
transformed_levels = [1, 50]
edge_legend_elements = [plt.Line2D([0], [0], color='black', lw=thickness, label=f'{transformed} occurences')
                   for thickness, transformed in zip(thickness_levels, transformed_levels)]


# Node size legend
node_sizes = {
    '1 occurences': 100,     # Example values
    '20 occurences': 100,
    '200 occurrences': 100
}

node_size_legend_elements = [plt.Line2D([0], [0], marker='o', color='w', markersize=np.sqrt(size) / 10,
                                        markerfacecolor='skyblue', label=label)
                             for label, size in node_sizes.items()]

# Combine legends
edge_legend = ax.legend(handles=edge_legend_elements, title='Edge Thickness ~ Log Occurrences', loc='upper right')
node_size_legend = ax.legend(handles=node_size_legend_elements, title='Node Sizes ~ Log Occurences', loc='lower right')

# Add legends to plot
ax.add_artist(edge_legend)  # Add the edge legend to the plot
ax.add_artist(node_size_legend)  # Add the node size legend to the plot

# ax.legend(handles=legend_elements, title='Edge Thickness ~ Log Occurences', loc='upper right')
# ax.set_title('Network Graph Legends')
if contains_gene is not None:
    plt.savefig(f'../results/network_clonal_structure_cat_graph_legend_{contains_gene}.svg')

else:
    plt.savefig('../results/network/clonal_structure_cat_graph_legend.svg')

# %%
