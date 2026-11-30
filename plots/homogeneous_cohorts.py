import sys
sys.path.append("..")   # fix to import modules from root
from src.general_imports import *
from src.clonal_inference import *
from src.deterministic_aux import *
summary = pd.read_csv('../results/mutation_df.csv')


common_genes=['DNMT3A'
,'IDH2'
,'ASXL1'
,'JAK2'
,'TET2'
,'TP53'
,'U2AF1'
,'SF3B1'
,'PPM1D'
,'CBL'
,'IDH1'
,'GNB1']

summary['in_common_genes'] = False
summary.loc[summary.PreferredSymbol.isin(common_genes), 'in_common_genes'] = True

summary.in_common_genes.sum()/summary.shape[0]


common_genes_LBC_Sardinia=['DNMT3A'
,'IDH2'
,'ASXL1'
,'JAK2'
,'TET2'
,'TP53'
,'U2AF1'
,'SF3B1'
,'PPM1D'
,'CBL'
,'IDH1'
,'GNB1'
,'RAD21'
,'STAG2'
,'ETV6'
,'EZH2'
,'JAK3'
,'NOTCH1'
,'RUNX1'
,'BCOR'
,'CEBPA'
,'KDM6A'
,'BCORL1'
,'CSF3R'
,'FLT3'
,'KIT'
,'NRAS'
,'U2AF2'
,'BRAF'
,'CUX1'
,'KMT2A'
,'WT1'
,'GATA2'
,'KRAS'
,'PHF6'
,'CALR'
,'GNAS'
,'SMC1A'
,'ZRSR2'
,'PTEN'
,'MPL'
,'PTPN11']

summary['in_common_genes_LBC_sardinia'] = False
summary.loc[summary.PreferredSymbol.isin(common_genes_LBC_Sardinia), 'in_common_genes_LBC_sardinia'] = True

summary.in_common_genes_LBC_sardinia.sum()/summary.shape[0]