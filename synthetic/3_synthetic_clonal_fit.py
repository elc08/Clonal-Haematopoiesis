import sys
sys.path.append("..")   # fix to import modules from root
from src.general_imports import *
from src.clonal_inference import *
from multiprocessing import Pool

with open('../exports/synthetic/synth_ns_cohort_LiFT_updated.pk', 'rb') as f:
    synth_cohort = pk.load(f)

# filter synthetic cohort
synth_cohort = [part[part.obs.LiFT_value>1] for part in synth_cohort]
synth_cohort = [part for part in synth_cohort if part.shape[0]>0]

# merge cohorts
cohort = synth_cohort

processed_part_list = []
for i, part in enumerate(cohort):
    print(f'Participant {i} of {len(cohort)}')
    
    # Vectorised clonal inference
    part = compute_clonal_models_prob_vec(part)
    part = refine_optimal_model_posterior_vec(part, 201)
    
    # Append processed results
    processed_part_list.append(part)

# export participatn_data
with open('../exports/synthetic_fitted.pk', 'wb') as f:
    pk.dump(processed_part_list, f)
