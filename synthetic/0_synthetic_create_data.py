# Import necessary libraries and set up the environment
import sys
sys.path.append("..")   # Add parent directory to Python path for imports
from src.general_imports import *
from src.preprocessing_aux import *
from scipy.stats import norm


warnings.filterwarnings(action='ignore', category=UserWarning)

# create synthetic data for a cohort of n_part, based on last lbc samples

# number of synthetically created participants
n_part = 50

# set random seed
np.random.seed(123)
with open('../exports/LBC/LBC_syn_cohort_2_qc.pk', 'rb') as f:
    participant_syn = pk.load(f)


with open('../exports/LBC/LBC_non_syn_cohort_2_qc.pk', 'rb') as f:
    participant_ns = pk.load(f)

# select all participants with 3 datapoints
participant_ns = [part for part in participant_ns if part.shape[1] == 3]
participant_syn = [part for part in participant_syn if part.shape[1] == 3]

# initialize synthetic participant list
synth_participant_ns = []

# extract a list of the number of trajectories in all participants
total_n_trajectories = [part.shape[0] for part in participant_ns]
concat_ad = ad.concat(participant_ns)

for i in range(n_part):
    # select random number of trajectories in participant
    n_trajectories = np.random.choice(total_n_trajectories)
    total_n_trajectories.remove(n_trajectories)

    mut_list = []
    for  j in range(n_trajectories):
        sub_concat_ad = concat_ad.copy()
        mutation_slice = sub_concat_ad[np.random.choice(len(sub_concat_ad))]
        mut_list.append(mutation_slice)
        sub_concat_ad[sub_concat_ad.obs.index!= mutation_slice.obs.index[0]]

    new_part = ad.concat(mut_list)
    new_part.var['time_points'] = [70,73,76]
    new_part.var['delta_t'] = [0,3,3]
    new_part.uns['participant_id'] = i
    new_part.uns['cohort'] = 'synthetic'
    new_part.uns['subcohort'] = 'sub_synthetic'
    new_part.uns['sex'] = np.random.choice(['F', 'M'])

    synth_participant_ns.append(new_part)


synth_participant_syn = []


# extract a list of the number of trajectories in all participants
total_n_trajectories = [part.shape[0] for part in participant_syn]
concat_ad = ad.concat(participant_syn)

for i in range(n_part):
    # select random number of trajectories in participant
    n_trajectories = np.random.choice(total_n_trajectories)
    total_n_trajectories.remove(n_trajectories)

    mut_list = []
    for  j in range(n_trajectories):
        sub_concat_ad = concat_ad.copy()
        mutation_slice = sub_concat_ad[np.random.choice(len(sub_concat_ad))]
        mut_list.append(mutation_slice)
        sub_concat_ad[sub_concat_ad.obs.index!= mutation_slice.obs.index[0]]

    new_part = ad.concat(mut_list)
    new_part.var['time_points'] = [70,73,76]
    new_part.var['delta_t'] = [0,3,3]
    new_part.uns['participant_id'] = i
    new_part.uns['cohort'] = 'synthetic'
    new_part.uns['subcohort'] = 'sub_synthetic'
    new_part.uns['sex'] = np.random.choice(['F', 'M'])

    synth_participant_syn.append(new_part)

df_entries = []
for part in synth_participant_ns:
    for i in range(part.shape[0]):
        for j in range(part.shape[1]):
            obs = part[i].obs.reset_index(names='key').copy()
            obs['participant_id'] = part.uns['participant_id']
            obs['cohort'] = 'synthetic'
            obs['sub_cohort'] = 'sub_synthetic'
            obs['age'] = part[i,j].var['time_points'].values[0]
            obs['sex'] = part[i].uns['sex']
            obs['AO'] = part[i,j].layers['AO'][0][0]
            obs['DP'] = part[i,j].layers['DP'][0][0]
            obs['AF'] = part[i,j].X[0][0]

            df_entries.append(obs)

synth_ns_df = pd.concat(df_entries, ignore_index=True)


df_entries = []
for part in synth_participant_syn:
    for i in range(part.shape[0]):
        for j in range(part.shape[1]):
            obs = part[i].obs.reset_index(names='key').copy()
            obs['participant_id'] = i
            obs['cohort'] = 'synthetic'
            obs['sub_cohort'] = 'sub_synthetic'
            obs['age'] = part[i,j].var['time_points'].values[0]
            obs['AO'] = part[i,j].layers['AO'][0][0]
            obs['DP'] = part[i,j].layers['DP'][0][0]
            obs['AF'] = part[i,j].X[0][0]



            df_entries.append(obs)

synth_syn_df = pd.concat(df_entries, ignore_index=True)

lbc36_meta = pd.read_csv('../data/ERIC_COHORT_EPI_VALUES/LBC36/LBC1936_Survival_and_SingleTimepoint.obs_matrix.tsv', sep='\t')

# fit norm distribution to agedays_lastcensor
age_days = [a for a in lbc36_meta.AgedaysApx_LastCensor if ~np.isnan(a)]
mean, std = norm.fit(age_days)

survival_list = []
for i in range(n_part):
    dead = np.random.choice([0,1])
    last_censor = norm.rvs(mean, std)/265.2422
    survival_list.append(
        pd.DataFrame({'participant_id': [i],
                      'dead':np.random.choice([0,1]),
                      'age_last_censor': [last_censor],
                      'age_death': [last_censor],
                      'from_wave_1': [last_censor],
                      'cohort':['synthetic'],
                      'death_cause':['NaN'],
                      'death_cause_num':[np.nan]
                      })
    )

survival_df = pd.concat(survival_list, ignore_index=True)

synth_ns_df.to_csv('../synthetic/synthetic_ns_df.csv')
synth_syn_df.to_csv('../synthetic/synthetic_syn_df.csv')
survival_df.to_csv('../synthetic/synthetic_survival_df.csv')