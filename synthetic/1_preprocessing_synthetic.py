# Import necessary libraries and set up the environment
import sys
sys.path.append("..")   # Add parent directory to Python path for imports
from src.general_imports import *
from src.preprocessing_aux import *

warnings.filterwarnings(action='ignore', category=UserWarning)

# Load non-synonymous and synonymous mutation data
data_ns = pd.read_csv('../synthetic/synthetic_ns_df.csv', index_col=0)
data_s = pd.read_csv('../synthetic/synthetic_syn_df.csv', index_col=0)
survival_df = pd.read_csv('../synthetic/synthetic_survival_df.csv', index_col=0)

# Define columns to be used for observations
obs_columns = ['PreferredSymbol', 'HGVSc', 'chromosome', 'position', 'reference', 'mutation', 'consequence', 'Variant_Classification', 'key', 'p_key']

i=0
data=data_ns
# Process both non-synonymous and synonymous data
for i, data in enumerate([data_ns, data_s]):
    
    # Set mutation type based on current dataset
    if i == 0:
        mut_type = 'non_synonymous'
    else:
        mut_type = 'synonymous'
    
    # create list of participants
    participant_list = []
    unique_part_ids = data['participant_id'].unique()
    
    # Loop trhough data of each participant
    for part_id in unique_part_ids:
        # process participant data
        new_ad = preprocess_participant(data, part_id, obs_columns)
        if new_ad is None:
            continue

        # Add LBC specific metadata to the AnnData object
        new_ad.uns['mutation_type'] = mut_type

        # append new participant
        participant_list.append(new_ad)

    # Filter cohort based on qc
    if i == 0:
        output_file = 'synth_ns_qc.txt'
    else:
        output_file = 'synth_syn_qc.txt'
       
    filtered_participant_list = cohort_qc(participant_list, output_file=output_file)

    for part in filtered_participant_list: 
        survival_slice = survival_df[survival_df.participant_id == part.uns['participant_id']].copy()
        part.uns['survival_df'] = survival_slice

    # Save processed data
    if i == 0:
        dump_pickle(filtered_participant_list,
                    '../exports/synthetic/synth_ns_cohort.pk')

    if i == 1:
        dump_pickle(filtered_participant_list,
                    '../exports/synthetic/synth_syn_cohort.pk')
    