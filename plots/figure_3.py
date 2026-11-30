# %%
import sys
sys.path.append("..")   # fix to import modules from root
from src.general_imports import *
from src.clonal_inference import *
from src.deterministic_aux import *

from src.aux import *
from src.blood_markers_aux import *


import matplotlib.gridspec as gridspec
import pickle as pk

from scipy import stats
from lifelines import CoxPHFitter
from lifelines import KaplanMeierFitter
import statsmodels.formula.api as smf
# # Import results
# with open('../exports/all_processed_with_deterministic.pk', 'rb') as f:
#     cohort = pk.load(f)

summary = pd.read_csv('../results/mutation_df.csv')
summary['clipped_init_age'] = np.where(summary.init_age<0, 0, summary.init_age)

part_summary = pd.read_csv('../results/participant_df.csv')
part_summary = part_summary.sort_values(by='cohort')
survival_df = part_summary[part_summary['dead'].notna()].copy()
ylabel_dict = {'max_VAF_z_score': 'Max VAF',
               'max_fitness_z_score':'Max Fitness',
               'scale(age_wave_1)': 'Age',
               'Female': 'Sex',
               'max_size_prediction_120_z_score': 'MACS 120'}

# %%

fitness = 0.1
ATMA = np.array([70, 50])

t = np.linspace(ATMA, 120, 100)
cs = np.exp(fitness*(t.T-ATMA[:, None]))

fig, ax = plt.subplots()
sns.lineplot(x=t[:, 0], y=cs[0])
sns.lineplot(x=t[:, 1], y=cs[1])

ax.axvline(x=ATMA[0], linestyle='--', color=sns.color_palette()[0])
ax.text(ATMA[0]+1, ax.get_ylim()[1], f"ATMA = {ATMA[0]}", 
         rotation=90, va='top', ha='left')

ax.axvline(x=ATMA[1], linestyle='--', color=sns.color_palette()[1])
ax.text(ATMA[1]+1, ax.get_ylim()[1], f"ATMA = {ATMA[1]}", 
         rotation=90, va='top', ha='left')

ax.text(120+1, cs[0, -1], f"Max Predicted\nCS at age 120", 
        color=sns.color_palette()[0],
         va='top', ha='left')


ax.text(120+1, cs[1, -1], f"Max Predicted\nCS at age 120", 
        color=sns.color_palette()[1],
         va='top', ha='left')

# ax.axvline(x=ATMA[1], linestyle='--', color=sns.color_palette()[1])
# ax.text(ATMA[1]+1, ax.get_ylim()[1], f"ATMA = {ATMA[1]}", 
#          rotation=90, va='top', ha='left')
# plt.xlim(50, 130)
plt.title('Evolution of two mutations with same fitness\n')
sns.despine()
plt.ylabel('Clone Size')
plt.xlabel('Participant Age')
plt.savefig('../plots/Figure 2/predicted_CS.png', dpi=1_000, bbox_inches = 'tight')
plt.savefig('../plots/Figure 2/predicted_CS.svg',bbox_inches='tight')

# %%
# Fit the Cox proportional hazards model
cph = CoxPHFitter()
cph.fit(survival_df, 
        duration_col='from_wave_1',
        event_col='dead',
        formula="max_VAF_z_score + max_fitness_z_score + scale(age_wave_1) + Female + max_size_prediction_120_z_score")
      #   formula="max_VAF_z_score + max_fitness_z_score + age_wave_1 + Female ")
      #   formula="max_VAF_z_score + max_size_prediction_120_z_score + age_wave_1 + Female ")

cph.print_summary()

# Get the summary data
summary = cph.summary


summary = summary.loc[summary.index.to_list()]
summary = summary.sort_values(by='exp(coef)')
# Create a new figure with a larger size
fig, ax = plt.subplots()

# Calculate y positions
y_pos = range(len(summary))

# Plot CI lines in grey with no edges (caps)
plt.errorbar(summary['coef'], y_pos,
            xerr=[summary['coef'] - summary['coef lower 95%'],
                  summary['coef upper 95%'] - summary['coef']],
            fmt='none',  # Remove marker
            color='grey',  # Grey CI lines
            alpha=0.5, 
            capsize=0)  # Remove caps

# Add blue scatter points for effect sizes
plt.scatter(summary['coef'], y_pos, 
           color=sns.color_palette()[0],  # Blue points
           zorder=3)  # Ensure points are plotted on top

# Add labels and title
plt.xlabel('log HR (95% CI)')
plt.title('Combined Cohorts')

# Add a vertical line at x=0
ax.grid(axis='both', color='grey', linestyle='--', alpha=0.5)
plt.axvline(x=0, color='red', linestyle='--', alpha=0.5, zorder=1)
# Set y-ticks and labels
ax.set_yticks(y_pos)
ax.set_yticklabels(summary.index.map(ylabel_dict))
sns.despine()

# Add grey vertical grid lines before the plot
plt.grid(axis='x', color='grey', linestyle='--', alpha=0.3, zorder=0)
plt.grid(axis='y', color='grey', linestyle='--', alpha=0.3, zorder=0)

# Adjust layout
plt.tight_layout()
plt.savefig('../plots/Figure 2/combined cohorts.png', dpi=200)
plt.show()
plt.clf()
# %%

for covariate in ['max_VAF_z_score', 'max_fitness_z_score', 'Female',
                   'scale(age_wave_1)', 'max_size_prediction_120_z_score']:

    fig, ax = plt.subplots()
    # Define the fitness values you want to plot
    fitness_values = np.quantile(survival_df[covariate], [0.25,0.5, 0.75])
    
    # Plot partial effects with confidence intervals
    for i, value in enumerate(fitness_values):
        color = sns.color_palette('deep')[(i+6)%10]
        cph.plot_partial_effects_on_outcome(covariates=covariate, 
                                            values=[value],
                                            plot_baseline=False,
                                            ax=ax,
                                            color=color,
                                            label=f'Fitness: {value:.2f}')
        
    ax.grid(axis='both', color='grey', linestyle='--', alpha=0.5)

    # Add labels and title
    plt.xlabel('Survival Years')
    plt.ylabel('Proportion Survivors (%)')
    plt.title(f'Partial Effect of {ylabel_dict[covariate]} on Survival')

    plt.legend(['25% quantile', 'mean', '75% quantile'], loc='best')
    sns.despine()
    plt.savefig(f'../plots/Figure 2/partial_effects_on_outcome_{ylabel_dict[covariate]}.png', transparent=True, dpi=200)
    plt.savefig(f'../plots/Figure 2/partial_effects_on_outcome_{ylabel_dict[covariate]}.svg', transparent=True, dpi=200)

    plt.show()
    plt.clf()

# %%
# survival by cohort
cohort_choice = ['LBC', 'WHI', 'sardiNIA']
# Initialize a dictionary to store results
results = {}
# Fit separate models for each cohort

for cohort in cohort_choice:
    cohort_data = survival_df[survival_df['cohort'] == cohort].copy()
    normalise_parameter(cohort_data, 'max_fitness')
    normalise_parameter(cohort_data, 'max_VAF')
    normalise_parameter(cohort_data, 'max_size_prediction_120')
    normalise_parameter(cohort_data, 'max_size_prediction_next_30')

    if cohort == 'WHI':
        formula = "max_VAF_z_score + max_fitness_z_score + scale(age_wave_1) + max_size_prediction_120_z_score"
    else:
        formula = "max_VAF_z_score + max_fitness_z_score + scale(age_wave_1) + Female + max_size_prediction_120_z_score"
    cph = CoxPHFitter()
    cph.fit(cohort_data, duration_col='from_wave_1', event_col='dead', 
            formula=formula)
    
    results[cohort] = cph.summary

# Combine results
combined_results = pd.concat(results.values(), keys=results.keys(), names=['Cohort', 'Covariate'])
combined_results = combined_results.reset_index()

combined_results = combined_results.sort_values(by='coef', ascending=True)

# Calculate y-positions to avoid overlap
y_positions = {cov: i for i, cov in enumerate(combined_results['Covariate'].unique())}
offset = 0.2  # Offset for different cohorts

fig, ax = plt.subplots()
for i, cohort in enumerate(cohort_choice):
    cohort_data = combined_results[combined_results['Cohort'] == cohort]
    y_pos = [y_positions[cov] + (i - 1)* offset for cov in cohort_data['Covariate']]
    
    plt.errorbar(cohort_data['coef'], y_pos, 
                 xerr=[cohort_data['coef'] - cohort_data['coef lower 95%'],
                       cohort_data['coef upper 95%'] - cohort_data['coef']],
                 fmt='none', alpha=0.5, color='grey', capsize=0)
    
    # Add scatter points for effect sizes
    plt.scatter(cohort_data['coef'], y_pos, 
            label=cohort,
            color=cohort_color_dict[cohort],  # Blue points
            zorder=3)  # Ensure points are plotted on top

sns.despine()

# Add grey vertical grid lines before the plot
plt.grid(axis='x', color='grey', linestyle='--', alpha=0.3, zorder=0)
plt.grid(axis='y', color='grey', linestyle='--', alpha=0.3, zorder=0)

plt.axvline(x=0, color='red', linestyle='--', alpha=0.5, zorder=1)

# ax.grid(axis='x', color='grey', linestyle='--', alpha=0.5)
plt.xlabel('log HR (95% CI)')

plt.yticks(list(y_positions.values()), list(y_positions.keys()))
ax.set_yticklabels([ylabel_dict[cov] for cov in combined_results.Covariate.unique()])

plt.ylabel('Covariate')
plt.title('Survival HR by Cohort')
plt.legend(loc='best')
plt.tight_layout()
plt.savefig('../plots/Supp Figure 2/survival_by_cohort.png',  transparent=True, dpi=200)
plt.savefig('../plots/Supp Figure 2/survival_by_cohort.svg')
plt.show()
plt.clf()

# %%
# Survival Analysis by age bins

# Step 1: Create age bins
survival_df['age_bin'] = pd.cut(survival_df['age_wave_1'], 
                                    bins=[49, 60, 70, 80, np.inf], 
                                    labels=['50-59', '60-69', '70-79', '80+'])
results = {}

for age_group in survival_df['age_bin'].unique():
    group_data = survival_df[survival_df['age_bin'] == age_group].copy()
    
    cph = CoxPHFitter()
    cph.fit(group_data, duration_col='from_wave_1', event_col='dead', 
            formula="max_VAF_z_score + max_fitness_z_score + Female + max_size_prediction_120_z_score")
    
    results[age_group] = cph.summary

# Combine results
combined_results = pd.concat(results.values(), keys=results.keys(), names=['Age Group', 'Covariate'])
combined_results = combined_results.reset_index()
combined_results.sort_values(by='Age Group', ascending=False)

np.linspace(-2,2, 4)
bin_to_y_offfset_dict = {'80+': 0.2,
                 '70-79':0.06,
                  '60-69':-0.06,
                '50-59':-0.2}
y_positions = {cov: i for i, cov in enumerate(combined_results['Covariate'].unique())}
offset = 0.1  # Offset for different cohorts

fig , ax = plt.subplots()
for i, group in enumerate(combined_results['Age Group'].unique()):
    group_data = combined_results[combined_results['Age Group'] == group]
    y_pos = [y_positions[cov] + bin_to_y_offfset_dict[group] for cov in group_data['Covariate']]
    
    plt.errorbar(group_data['coef'], y_pos, 
                 xerr=[group_data['coef'] - group_data['coef lower 95%'],
                       group_data['coef upper 95%'] - group_data['coef']],
                 fmt='None', capsize=0,
                 color='grey', alpha=0.5)
    

    # Add scatter points for effect sizes
    plt.scatter(group_data['coef'], y_pos, 
            label=group,
            color=sns.color_palette('tab10')[(i+5)%10],  # Blue points
            zorder=3)  # Ensure points are plotted on top

plt.xlabel('log HR (95% CI)')
plt.yticks(list(y_positions.values()), list(y_positions.keys()))

ax.set_yticklabels([ylabel_dict[cov] for cov in combined_results.Covariate.unique()])
plt.ylabel('Covariate')
plt.title('Survival HR by Age Group')
plt.tight_layout()

# Get the current handles and labels
handles, labels = ax.get_legend_handles_labels()

# Define a custom sorting key function
def sort_key(label):
    if label == '80+':
        return 80
    else:
        return int(label.split('-')[0])

# Sort the handles and labels
sorted_pairs = sorted(zip(handles, labels), key=lambda pair: sort_key(pair[1]), reverse=True)
handles, labels = zip(*sorted_pairs)

# Create the legend with the sorted handles and labels
ax.legend(handles, labels)

# plt.legend(combined_results['Age Group'].unique(), loc='best')

# Add grey vertical grid lines before the plot
plt.grid(axis='x', color='grey', linestyle='--', alpha=0.3, zorder=0)
plt.grid(axis='y', color='grey', linestyle='--', alpha=0.3, zorder=0)

plt.axvline(x=0, color='red', linestyle='--', alpha=0.5, zorder=1)

plt.xlabel('log HR (95% CI)')

sns.despine()
plt.savefig('../plots/Supp Figure 2/survival_by_age_bin.png', transparent=True, dpi=200)
plt.savefig('../plots/Supp Figure 2/survival_by_age_bin.svg')

plt.show()
plt.clf()
# %%
# cause of death analysis
survival_WHI = survival_df[survival_df.cohort=='WHI'].copy()

# Analize death cause
cause_df = survival_WHI[survival_WHI['death_cause'].notna()].copy()
death_cause_counts = cause_df.death_cause.value_counts().to_dict()

results = []
for cause in cause_df.death_cause.unique():
    if death_cause_counts[cause] < 2:
        continue
    cause_num = cause + f' ({death_cause_counts[cause]})'

    if cause in ['Lymphoma (NHL only)', 'Unknown Cause']:
        continue
    cause_df['cause'] = (cause_df['death_cause'].isin([cause]))*1


    model_logit = smf.logit(formula="cause ~ max_size_prediction_120_z_score + age_wave_1", data=cause_df)
    res = model_logit.fit()

    conf_int = res.conf_int().loc['max_size_prediction_120_z_score']
    beta = res.params['max_size_prediction_120_z_score']

    # Append the results to the list
    results.append({
        'cause': cause_num,
        'beta': beta,
        'conf_low': conf_int[0],
        'conf_high': conf_int[1]
    })

# Convert the results list to a DataFrame
results_df = pd.DataFrame(results)
results_df  = results_df.sort_values(by='beta')

fig, ax = plt.subplots()  # Reduced height for closer lines

# Create a seaborn plot
plt.errorbar(results_df['beta'],
             results_df['cause'],
             xerr=(results_df['beta'] - results_df['conf_low'],
                   results_df['conf_high'] - results_df['beta']),
                   fmt='o', capsize=3,
                   color=sns.color_palette('tab10')[0],
            )

# Add a dotted vertical line at x=0
plt.axvline(x=0, color='red', linestyle='--')
ax.grid(axis='x', color='grey', linestyle='--', alpha=0.5)

# Add labels and title
plt.xlabel('Fitness Effect (Beta Value)')
plt.ylabel('Death Cause (number of observations)')
plt.title('Correlation Between Fitness and Death Cause')
sns.despine()
plt.tight_layout()
plt.savefig('../plots/Figure 2/fitness_vs_death_cause.png', dpi=1000)
plt.show()
plt.clf()
# %%

dead_df = survival_df[survival_df.dead==1].copy()
dead_df['surv_offset'] = 0
survival_df['surv_offset'] = 0

for cohort in cohort_choice:
    dead_mask = dead_df.cohort == cohort
    survival_mask = survival_df.cohort == cohort

    cohort_data = dead_df[dead_mask]
    regr = stats.linregress(x=cohort_data.age_wave_1,
                            y=cohort_data.from_wave_1)

    dead_df.loc[dead_mask, 'surv_offset'] = (dead_df[dead_mask].from_wave_1 
                            - dead_df[dead_mask].age_wave_1*regr.slope 
                            - regr.intercept)
    
    survival_df.loc[survival_mask, 'surv_offset'] = (survival_df[survival_mask].from_wave_1 
                            - survival_df[survival_mask].age_wave_1*regr.slope 
                            - regr.intercept)


stats.linregress(x=dead_df.surv_offset, y=dead_df.max_size_prediction_120_z_score)   
stats.linregress(x=dead_df.surv_offset, y=dead_df.max_fitness_z_score)   


sns.scatterplot(dead_df, x='max_size_prediction_120_z_score', y='max_fitness_z_score', hue='surv_offset')
# %%

sns.regplot(x=dead_df.max_size_prediction_120_z_score - dead_df.max_fitness_z_score,
                y=dead_df.surv_offset)
# %%

# %%
# %%
# Leave-one-cohort-out survival analysis

cohort_choice = ['LBC', 'WHI', 'sardiNIA']

# Initialize dictionary to store results
results_loo = {}

# Fit one model leaving out each cohort
for cohort_left_out in cohort_choice:

    # Keep all cohorts except the one being left out
    loo_data = survival_df[
        survival_df['cohort'] != cohort_left_out
    ].copy()

    # Re-normalise within the retained sample
    normalise_parameter(loo_data, 'max_fitness')
    normalise_parameter(loo_data, 'max_VAF')
    normalise_parameter(loo_data, 'max_size_prediction_120')
    normalise_parameter(loo_data, 'max_size_prediction_next_30')

    # Same model structure as your combined survival analysis
    formula = (
        "max_VAF_z_score + "
        "max_fitness_z_score + "
        "scale(age_wave_1) + "
        "Female + "
        "max_size_prediction_120_z_score"
    )

    cph = CoxPHFitter()

    cph.fit(
        loo_data,
        duration_col='from_wave_1',
        event_col='dead',
        formula=formula
    )

    results_loo[cohort_left_out] = cph.summary.copy()

# Combine results

combined_results_loo = pd.concat(
    results_loo.values(),
    keys=results_loo.keys(),
    names=['Cohort left out', 'Covariate']
)

combined_results_loo = combined_results_loo.reset_index()

combined_results_loo = combined_results_loo.sort_values(
    by='coef',
    ascending=True
)


# Calculate y-positions to avoid overlap

y_positions = {
    cov: i
    for i, cov in enumerate(
        combined_results_loo['Covariate'].unique()
    )
}

offset = 0.2

# Plot

fig, ax = plt.subplots()

for i, cohort_left_out in enumerate(cohort_choice):

    cohort_data = combined_results_loo[
        combined_results_loo['Cohort left out'] == cohort_left_out
    ]

    y_pos = [
        y_positions[cov] + (i - 1) * offset
        for cov in cohort_data['Covariate']
    ]

    # Confidence intervals
    plt.errorbar(
        cohort_data['coef'],
        y_pos,
        xerr=[
            cohort_data['coef']
            - cohort_data['coef lower 95%'],

            cohort_data['coef upper 95%']
            - cohort_data['coef']
        ],
        fmt='none',
        alpha=0.5,
        color='grey',
        capsize=0
    )

    # Effect size points
    plt.scatter(
        cohort_data['coef'],
        y_pos,
        label=f'Without {cohort_left_out}',
        color=cohort_color_dict[cohort_left_out],
        zorder=3
    )

# Styling

sns.despine()

plt.grid(
    axis='x',
    color='grey',
    linestyle='--',
    alpha=0.3,
    zorder=0
)

plt.grid(
    axis='y',
    color='grey',
    linestyle='--',
    alpha=0.3,
    zorder=0
)

plt.axvline(
    x=0,
    color='red',
    linestyle='--',
    alpha=0.5,
    zorder=1
)

plt.xlabel('log HR (95% CI)')

# Y-axis labels

plt.yticks(
    list(y_positions.values()),
    list(y_positions.keys())
)

ax.set_yticklabels([
    ylabel_dict[cov]
    for cov in y_positions.keys()
])

plt.ylabel('Covariate')


# Title and legend

plt.title('Leave-One-Cohort-Out Survival Analysis')

plt.legend(
    title='Cohort excluded',
    loc='best'
)

plt.tight_layout()

# Save

plt.savefig(
    '../plots/Supp Figure 2/survival_leave_one_out.png',
    transparent=True,
    dpi=200
)

plt.savefig(
    '../plots/Supp Figure 2/survival_leave_one_out.svg',
    transparent=True
)

plt.show()
plt.clf()
# %%
# %%
# ============================================================
# 9. SECOND FIGURE:
# COEFFICIENT SHIFT PLOT
#
# Color = model complexity
#   blue   -> single predictor + age + sex
#   green  -> two predictors + age + sex
#   orange -> full model (three predictors + age + sex)
#
# Symbol = biological parameter
#   o -> VAF
#   X -> Fitness
#   ^ -> MACS120
# ============================================================

from matplotlib.lines import Line2D


# ------------------------------------------------------------
# Plot settings
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(6, 5.2))

y_positions = {
    'Max VAF': 0,
    'Max Fitness': 1,
    'MACS120': 2
}

# Vertical offsets within each row
offsets = {
    'single': -0.18,
    'pair1': -0.06,
    'pair2': 0.06,
    'full': 0.18
}

# Marker shapes represent parameters
marker_map = {
    'max_VAF_z_score': 'o',
    'max_fitness_z_score': 'X',
    'max_size_prediction_120_z_score': '^'
}

# Colors represent model complexity
color_map = {
    'single': sns.color_palette()[0],
    'pair': sns.color_palette()[2],
    'full': sns.color_palette()[1]
}


# ------------------------------------------------------------
# Helper function
# ------------------------------------------------------------

def get_row(model_name, covariate):
    return predictor_results[
        (predictor_results['Model'] == model_name) &
        (predictor_results['Covariate'] == covariate)
    ].iloc[0]


def plot_point(row, y, marker, color):
    ax.errorbar(
        row['coef'],
        y,
        xerr=[
            [row['coef'] - row['coef lower 95%']],
            [row['coef upper 95%'] - row['coef']]
        ],
        fmt=marker,
        color=color,
        ecolor='grey',
        alpha=0.95,
        markersize=8,
        capsize=0,
        zorder=3
    )


# ------------------------------------------------------------
# Define what to plot for each focal predictor row
# For pairwise models, the marker is the parameter being added.
# For the full model, use the focal predictor's own marker.
# ------------------------------------------------------------

plot_structure = {

    'Max VAF': {
        'focal_var': 'max_VAF_z_score',
        'single_model': 'VAF only',
        'pair1_model': 'VAF + Fitness',
        'pair1_added_var': 'max_fitness_z_score',
        'pair2_model': 'VAF + MACS120',
        'pair2_added_var': 'max_size_prediction_120_z_score',
        'full_model': 'VAF + Fitness + MACS120'
    },

    'Max Fitness': {
        'focal_var': 'max_fitness_z_score',
        'single_model': 'Fitness only',
        'pair1_model': 'VAF + Fitness',
        'pair1_added_var': 'max_VAF_z_score',
        'pair2_model': 'Fitness + MACS120',
        'pair2_added_var': 'max_size_prediction_120_z_score',
        'full_model': 'VAF + Fitness + MACS120'
    },

    'MACS120': {
        'focal_var': 'max_size_prediction_120_z_score',
        'single_model': 'MACS120 only',
        'pair1_model': 'VAF + MACS120',
        'pair1_added_var': 'max_VAF_z_score',
        'pair2_model': 'Fitness + MACS120',
        'pair2_added_var': 'max_fitness_z_score',
        'full_model': 'VAF + Fitness + MACS120'
    }
}


# ------------------------------------------------------------
# Plot each row
# ------------------------------------------------------------

for predictor_name, info in plot_structure.items():

    focal_var = info['focal_var']
    y0 = y_positions[predictor_name]

    # Single model
    row_single = get_row(info['single_model'], focal_var)
    y_single = y0 + offsets['single']
    plot_point(
        row_single,
        y_single,
        marker_map[focal_var],
        color_map['single']
    )

    # Pairwise model 1
    row_pair1 = get_row(info['pair1_model'], focal_var)
    y_pair1 = y0 + offsets['pair1']
    plot_point(
        row_pair1,
        y_pair1,
        marker_map[info['pair1_added_var']],
        color_map['pair']
    )

    # Pairwise model 2
    row_pair2 = get_row(info['pair2_model'], focal_var)
    y_pair2 = y0 + offsets['pair2']
    plot_point(
        row_pair2,
        y_pair2,
        marker_map[info['pair2_added_var']],
        color_map['pair']
    )

    # Full model
    row_full = get_row(info['full_model'], focal_var)
    y_full = y0 + offsets['full']
    plot_point(
        row_full,
        y_full,
        marker_map[focal_var],
        color_map['full']
    )

    # Connecting line
    ax.plot(
        [
            row_single['coef'],
            row_pair1['coef'],
            row_pair2['coef'],
            row_full['coef']
        ],
        [
            y_single,
            y_pair1,
            y_pair2,
            y_full
        ],
        color='grey',
        alpha=0.35,
        linewidth=1,
        zorder=1
    )


# ------------------------------------------------------------
# Reference line and formatting
# ------------------------------------------------------------

ax.axvline(
    x=0,
    color='red',
    linestyle='--',
    alpha=0.5,
    zorder=0
)

ax.set_yticks(list(y_positions.values()))
ax.set_yticklabels(list(y_positions.keys()))
ax.invert_yaxis()

ax.set_xlabel('log Hazard Ratio (95% CI)')
ax.set_ylabel('')
ax.set_title('Change in Survival Effect Estimates Across Model Specifications')

ax.grid(
    axis='x',
    linestyle='--',
    color='grey',
    alpha=0.25,
    zorder=0
)

sns.despine()


# ------------------------------------------------------------
# Two legends
#   1) color legend for model complexity
#   2) black symbol legend for biological parameter
# ------------------------------------------------------------

complexity_handles = [
    Line2D(
        [0], [0],
        marker='o',
        color='none',
        markerfacecolor=color_map['single'],
        markeredgecolor=color_map['single'],
        markersize=8,
        linestyle='None',
        label='1 predictor + age + sex'
    ),
    Line2D(
        [0], [0],
        marker='o',
        color='none',
        markerfacecolor=color_map['pair'],
        markeredgecolor=color_map['pair'],
        markersize=8,
        linestyle='None',
        label='2 predictors + age + sex'
    ),
    Line2D(
        [0], [0],
        marker='o',
        color='none',
        markerfacecolor=color_map['full'],
        markeredgecolor=color_map['full'],
        markersize=8,
        linestyle='None',
        label='3 predictors + age + sex'
    )
]

shape_handles = [
    Line2D(
        [0], [0],
        marker='o',
        color='black',
        markerfacecolor='black',
        markersize=8,
        linestyle='None',
        label='VAF'
    ),
    Line2D(
        [0], [0],
        marker='X',
        color='black',
        markerfacecolor='black',
        markersize=8,
        linestyle='None',
        label='Fitness'
    ),
    Line2D(
        [0], [0],
        marker='^',
        color='black',
        markerfacecolor='black',
        markersize=8,
        linestyle='None',
        label='MACS120'
    )
]

legend1 = ax.legend(
    handles=complexity_handles,
    title='Model size',
    loc='upper right',
    bbox_to_anchor=(1.0, 1.02),
    frameon=True
)

ax.add_artist(legend1)

legend2 = ax.legend(
    handles=shape_handles,
    title='Parameter symbol',
    loc='upper right',
    bbox_to_anchor=(1.0, 0.62),
    frameon=True
)


plt.tight_layout()

plt.savefig(
    '../plots/Supp Figure 2/'
    'survival_coefficient_shift_pairwise_colored.png',
    dpi=300,
    transparent=True,
    bbox_inches='tight'
)

plt.savefig(
    '../plots/Supp Figure 2/'
    'survival_coefficient_shift_pairwise_colored.svg',
    transparent=True,
    bbox_inches='tight'
)

plt.show()
plt.clf()
# %%
# %%
# ============================================================
# COMPLETE SURVIVAL MODEL COMPARISON
#
# Produces:
#
#   1. Hierarchical coefficient plot
#      - color = number of biological predictors in model
#      - symbol = biological predictor
#
#   2. Multifacet coefficient plot
#      - one panel per focal predictor
#
# IMPORTANT:
#   - uses EXISTING z-score variables
#   - does NOT recalculate z-scores
#   - does NOT use penalization
#   - all models include age + sex
# ============================================================


# ============================================================
# 1. IMPORTS
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from lifelines import CoxPHFitter
from matplotlib.lines import Line2D


# ============================================================
# 2. PREPARE DATA
# ============================================================

required_columns = [
    'from_wave_1',
    'dead',
    'age_wave_1',
    'Female',
    'max_VAF_z_score',
    'max_fitness_z_score',
    'max_size_prediction_120_z_score'
]


# Same complete-case sample for every model
analysis_df = survival_df[
    required_columns
].dropna().copy()


print('==========================================')
print('ANALYSIS SAMPLE')
print('==========================================')

print(
    'N participants:',
    len(analysis_df)
)

print(
    'N deaths:',
    int(analysis_df['dead'].sum())
)


# ============================================================
# 3. DEFINE ALL COX MODELS
#
# Every model includes:
#   age + sex
#
# Biological predictors are then introduced as:
#
#   1 predictor
#   2 predictors
#   3 predictors
# ============================================================

model_formulas = {

    # --------------------------------------------------------
    # SINGLE PREDICTOR MODELS
    # --------------------------------------------------------

    'VAF only':
        "max_VAF_z_score + "
        "scale(age_wave_1) + "
        "Female",

    'Fitness only':
        "max_fitness_z_score + "
        "scale(age_wave_1) + "
        "Female",

    'MACS120 only':
        "max_size_prediction_120_z_score + "
        "scale(age_wave_1) + "
        "Female",


    # --------------------------------------------------------
    # PAIRWISE MODELS
    # --------------------------------------------------------

    'VAF + Fitness':
        "max_VAF_z_score + "
        "max_fitness_z_score + "
        "scale(age_wave_1) + "
        "Female",

    'VAF + MACS120':
        "max_VAF_z_score + "
        "max_size_prediction_120_z_score + "
        "scale(age_wave_1) + "
        "Female",

    'Fitness + MACS120':
        "max_fitness_z_score + "
        "max_size_prediction_120_z_score + "
        "scale(age_wave_1) + "
        "Female",


    # --------------------------------------------------------
    # FULL MODEL
    # --------------------------------------------------------

    'VAF + Fitness + MACS120':
        "max_VAF_z_score + "
        "max_fitness_z_score + "
        "max_size_prediction_120_z_score + "
        "scale(age_wave_1) + "
        "Female"
}


# ============================================================
# 4. FIT ALL MODELS
# ============================================================

results = []


for model_name, formula in model_formulas.items():

    print('\n')
    print('==========================================')
    print(model_name)
    print('==========================================')

    cph = CoxPHFitter()

    cph.fit(
        analysis_df,
        duration_col='from_wave_1',
        event_col='dead',
        formula=formula
    )


    # Extract Cox summary
    temp = (
        cph.summary
        .reset_index()
    )


    # Print important results
    print(
        temp[
            [
                'covariate',
                'coef',
                'exp(coef)',
                'p'
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


    # Store all covariates
    for _, row in temp.iterrows():

        results.append({

            'Model':
                model_name,

            'Covariate':
                row['covariate'],

            'coef':
                row['coef'],

            'coef lower 95%':
                row['coef lower 95%'],

            'coef upper 95%':
                row['coef upper 95%'],

            'HR':
                row['exp(coef)'],

            'HR lower 95%':
                row['exp(coef) lower 95%'],

            'HR upper 95%':
                row['exp(coef) upper 95%'],

            'p':
                row['p']
        })


results_df = pd.DataFrame(
    results
)


# ============================================================
# 5. KEEP BIOLOGICAL PREDICTORS
# ============================================================

predictors = [
    'max_VAF_z_score',
    'max_fitness_z_score',
    'max_size_prediction_120_z_score'
]


predictor_labels = {

    'max_VAF_z_score':
        'Max VAF',

    'max_fitness_z_score':
        'Max Fitness',

    'max_size_prediction_120_z_score':
        'MACS120'
}


predictor_results = results_df[
    results_df['Covariate'].isin(
        predictors
    )
].copy()


predictor_results[
    'Predictor'
] = (
    predictor_results[
        'Covariate'
    ]
    .map(
        predictor_labels
    )
)


# ============================================================
# 6. PRINT CLEAN RESULTS TABLE
# ============================================================

print('\n')
print('==========================================')
print('BIOLOGICAL PREDICTOR RESULTS')
print('==========================================')

print(
    predictor_results[
        [
            'Model',
            'Predictor',
            'coef',
            'HR',
            'HR lower 95%',
            'HR upper 95%',
            'p'
        ]
    ]
    .round(4)
    .to_string(
        index=False
    )
)


# ============================================================
# 7. VERIFY FULL MODEL
#
# These values should reproduce your original analysis
# ============================================================

full_results = predictor_results[
    predictor_results['Model']
    == 'VAF + Fitness + MACS120'
]


print('\n')
print('==========================================')
print('FULL MODEL')
print('==========================================')

print(
    full_results[
        [
            'Predictor',
            'coef',
            'HR',
            'HR lower 95%',
            'HR upper 95%',
            'p'
        ]
    ]
    .round(4)
    .to_string(
        index=False
    )
)


# ============================================================
# 8. HELPER FUNCTION
# ============================================================

def get_result(
    model_name,
    covariate
):

    result = predictor_results[
        (
            predictor_results['Model']
            == model_name
        )
        &
        (
            predictor_results['Covariate']
            == covariate
        )
    ]

    if len(result) != 1:

        raise ValueError(
            f'Expected one result for '
            f'{model_name} / {covariate}, '
            f'found {len(result)}'
        )

    return result.iloc[0]


# ============================================================
# ============================================================
#
# FIGURE 1:
# HIERARCHICAL COEFFICIENT PLOT
#
# ============================================================
# ============================================================


# ============================================================
# 9. PLOT SETTINGS
# ============================================================

fig, ax = plt.subplots(
    figsize=(6, 5.4)
)


# Focal predictor = coefficient being tracked
y_positions = {
    'Max VAF': 0,
    'Max Fitness': 1,
    'MACS120': 2
}


# Slight vertical displacement within each focal predictor
offsets = {
    'single': -0.18,
    'pair1': -0.06,
    'pair2': 0.06,
    'full': 0.18
}


# ------------------------------------------------------------
# Marker = biological parameter
# ------------------------------------------------------------

marker_map = {

    'max_VAF_z_score':
        'o',

    'max_fitness_z_score':
        'X',

    'max_size_prediction_120_z_score':
        '^'
}


# ------------------------------------------------------------
# Color = model complexity
# ------------------------------------------------------------

complexity_colors = {

    'single':
        sns.color_palette()[0],

    'pair':
        sns.color_palette()[2],

    'full':
        sns.color_palette()[1]
}


# ============================================================
# 10. DEFINE HIERARCHICAL STRUCTURE
#
# For pairwise models:
# marker indicates the ADDITIONAL predictor
#
# Example:
#
# Max VAF row
#
#   circle   = VAF alone
#   cross    = VAF + Fitness
#   triangle = VAF + MACS120
#
# ============================================================

plot_structure = {

    'Max VAF': {

        'focal_var':
            'max_VAF_z_score',

        'single_model':
            'VAF only',

        'pair1_model':
            'VAF + Fitness',

        'pair1_added_var':
            'max_fitness_z_score',

        'pair2_model':
            'VAF + MACS120',

        'pair2_added_var':
            'max_size_prediction_120_z_score',

        'full_model':
            'VAF + Fitness + MACS120'
    },


    'Max Fitness': {

        'focal_var':
            'max_fitness_z_score',

        'single_model':
            'Fitness only',

        'pair1_model':
            'VAF + Fitness',

        'pair1_added_var':
            'max_VAF_z_score',

        'pair2_model':
            'Fitness + MACS120',

        'pair2_added_var':
            'max_size_prediction_120_z_score',

        'full_model':
            'VAF + Fitness + MACS120'
    },


    'MACS120': {

        'focal_var':
            'max_size_prediction_120_z_score',

        'single_model':
            'MACS120 only',

        'pair1_model':
            'VAF + MACS120',

        'pair1_added_var':
            'max_VAF_z_score',

        'pair2_model':
            'Fitness + MACS120',

        'pair2_added_var':
            'max_fitness_z_score',

        'full_model':
            'VAF + Fitness + MACS120'
    }
}


# ============================================================
# 11. FUNCTION FOR POINT + CI
# ============================================================

def plot_coefficient(
    row,
    y,
    marker,
    color
):

    ax.errorbar(

        row['coef'],

        y,

        xerr=[
            [
                row['coef']
                - row['coef lower 95%']
            ],

            [
                row['coef upper 95%']
                - row['coef']
            ]
        ],

        fmt=marker,

        color=color,

        ecolor='grey',

        alpha=0.95,

        markersize=8,

        capsize=0,

        zorder=3
    )


# ============================================================
# 12. DRAW HIERARCHICAL PLOT
# ============================================================

for predictor_name, info in plot_structure.items():

    focal_var = info[
        'focal_var'
    ]

    y0 = y_positions[
        predictor_name
    ]


    # --------------------------------------------------------
    # SINGLE PREDICTOR MODEL
    # --------------------------------------------------------

    single = get_result(
        info['single_model'],
        focal_var
    )

    y_single = (
        y0
        + offsets['single']
    )

    plot_coefficient(
        single,
        y_single,
        marker_map[focal_var],
        complexity_colors['single']
    )


    # --------------------------------------------------------
    # PAIRWISE MODEL 1
    # --------------------------------------------------------

    pair1 = get_result(
        info['pair1_model'],
        focal_var
    )

    y_pair1 = (
        y0
        + offsets['pair1']
    )

    plot_coefficient(
        pair1,
        y_pair1,
        marker_map[
            info['pair1_added_var']
        ],
        complexity_colors['pair']
    )


    # --------------------------------------------------------
    # PAIRWISE MODEL 2
    # --------------------------------------------------------

    pair2 = get_result(
        info['pair2_model'],
        focal_var
    )

    y_pair2 = (
        y0
        + offsets['pair2']
    )

    plot_coefficient(
        pair2,
        y_pair2,
        marker_map[
            info['pair2_added_var']
        ],
        complexity_colors['pair']
    )


    # --------------------------------------------------------
    # FULL MODEL
    #
    # Use focal predictor marker
    # --------------------------------------------------------

    full = get_result(
        info['full_model'],
        focal_var
    )

    y_full = (
        y0
        + offsets['full']
    )

    plot_coefficient(
        full,
        y_full,
        marker_map[focal_var],
        complexity_colors['full']
    )


    # --------------------------------------------------------
    # CONNECT ESTIMATES
    #
    # This is only a visual guide.
    # Pairwise models are alternative specifications.
    # --------------------------------------------------------

    ax.plot(

        [
            single['coef'],
            pair1['coef'],
            pair2['coef'],
            full['coef']
        ],

        [
            y_single,
            y_pair1,
            y_pair2,
            y_full
        ],

        color='grey',

        alpha=0.30,

        linewidth=1,

        zorder=1
    )


# ============================================================
# 13. FORMAT HIERARCHICAL PLOT
# ============================================================

ax.axvline(
    x=0,
    color='red',
    linestyle='--',
    alpha=0.5,
    zorder=0
)


ax.set_yticks(
    list(
        y_positions.values()
    )
)


ax.set_yticklabels(
    list(
        y_positions.keys()
    )
)


ax.invert_yaxis()


ax.set_xlabel(
    'log Hazard Ratio (95% CI)'
)


ax.set_ylabel(
    'Focal predictor\n'
    '(coefficient being tracked)'
)


ax.set_title(
    'Survival Effect Estimates Across Model Specifications'
)


ax.grid(
    axis='x',
    linestyle='--',
    color='grey',
    alpha=0.25,
    zorder=0
)


sns.despine()


# ============================================================
# 14. LEGEND 1:
# MODEL COMPLEXITY = COLOR
# ============================================================

complexity_handles = [

    Line2D(
        [0],
        [0],
        marker='o',
        color='none',
        markerfacecolor=
            complexity_colors['single'],
        markeredgecolor=
            complexity_colors['single'],
        markersize=8,
        linestyle='None',
        label='1 predictor + age + sex'
    ),

    Line2D(
        [0],
        [0],
        marker='o',
        color='none',
        markerfacecolor=
            complexity_colors['pair'],
        markeredgecolor=
            complexity_colors['pair'],
        markersize=8,
        linestyle='None',
        label='2 predictors + age + sex'
    ),

    Line2D(
        [0],
        [0],
        marker='o',
        color='none',
        markerfacecolor=
            complexity_colors['full'],
        markeredgecolor=
            complexity_colors['full'],
        markersize=8,
        linestyle='None',
        label='3 predictors + age + sex'
    )
]


legend_complexity = ax.legend(

    handles=
        complexity_handles,

    title=
        'Model complexity',

    loc=
        'upper right',

    bbox_to_anchor=
        (1.0, 1.02),

    frameon=True
)


ax.add_artist(
    legend_complexity
)


# ============================================================
# 15. LEGEND 2:
# PARAMETER = SYMBOL
# ============================================================

parameter_handles = [

    Line2D(
        [0],
        [0],
        marker='o',
        color='black',
        markerfacecolor='black',
        markersize=8,
        linestyle='None',
        label='VAF'
    ),

    Line2D(
        [0],
        [0],
        marker='X',
        color='black',
        markerfacecolor='black',
        markersize=8,
        linestyle='None',
        label='Fitness'
    ),

    Line2D(
        [0],
        [0],
        marker='^',
        color='black',
        markerfacecolor='black',
        markersize=8,
        linestyle='None',
        label='MACS120'
    )
]


ax.legend(

    handles=
        parameter_handles,

    title=
        'Parameter',

    loc=
        'upper right',

    bbox_to_anchor=
        (1.0, 0.62),

    frameon=True
)


plt.tight_layout()

plt.title('')
# ============================================================
# 16. SAVE HIERARCHICAL FIGURE
# ============================================================

plt.savefig(
    '../plots/Supp Figure 2/'
    'survival_hierarchical_model_comparison.png',
    dpi=300,
    transparent=True,
    bbox_inches='tight'
)


plt.savefig(
    '../plots/Supp Figure 2/'
    'survival_hierarchical_model_comparison.svg',
    transparent=True,
    bbox_inches='tight'
)


plt.show()
plt.clf()


# ============================================================
# ============================================================
#
# FIGURE 2:
# MULTIFACET / SMALL-MULTIPLES PLOT
#
# ============================================================
# ============================================================


# ============================================================
# 17. DEFINE MODEL STRUCTURE FOR EACH PANEL
# ============================================================

facet_structure = {

    'Max VAF': [

        (
            'VAF only',
            'VAF\nonly',
            'o',
            'single'
        ),

        (
            'VAF + Fitness',
            '+ Fitness',
            'X',
            'pair'
        ),

        (
            'VAF + MACS120',
            '+ MACS120',
            '^',
            'pair'
        ),

        (
            'VAF + Fitness + MACS120',
            '+ Fitness\n+ MACS120',
            's',
            'full'
        )
    ],


    'Max Fitness': [

        (
            'Fitness only',
            'Fitness\nonly',
            'X',
            'single'
        ),

        (
            'VAF + Fitness',
            '+ VAF',
            'o',
            'pair'
        ),

        (
            'Fitness + MACS120',
            '+ MACS120',
            '^',
            'pair'
        ),

        (
            'VAF + Fitness + MACS120',
            '+ VAF\n+ MACS120',
            's',
            'full'
        )
    ],


    'MACS120': [

        (
            'MACS120 only',
            'MACS120\nonly',
            '^',
            'single'
        ),

        (
            'VAF + MACS120',
            '+ VAF',
            'o',
            'pair'
        ),

        (
            'Fitness + MACS120',
            '+ Fitness',
            'X',
            'pair'
        ),

        (
            'VAF + Fitness + MACS120',
            '+ VAF\n+ Fitness',
            's',
            'full'
        )
    ]
}


variable_dict = {

    'Max VAF':
        'max_VAF_z_score',

    'Max Fitness':
        'max_fitness_z_score',

    'MACS120':
        'max_size_prediction_120_z_score'
}


# ============================================================
# 18. COMMON X-AXIS LIMITS
# ============================================================

relevant_models = list(
    model_formulas.keys()
)


relevant_plot_results = predictor_results[
    predictor_results[
        'Model'
    ].isin(
        relevant_models
    )
]


x_min = (
    relevant_plot_results[
        'coef lower 95%'
    ].min()
    - 0.1
)


x_max = (
    relevant_plot_results[
        'coef upper 95%'
    ].max()
    + 0.1
)


# ============================================================
# 19. CREATE MULTIFACET FIGURE
# ============================================================

fig, axes = plt.subplots(

    1,
    3,

    figsize=(10, 5),

    sharex=True
)


panel_order = [
    'Max VAF',
    'Max Fitness',
    'MACS120'
]


for ax_facet, predictor_name in zip(
    axes,
    panel_order
):

    focal_variable = variable_dict[
        predictor_name
    ]

    specifications = facet_structure[
        predictor_name
    ]


    # --------------------------------------------------------
    # Plot each model
    # --------------------------------------------------------

    for i, (
        model_name,
        display_label,
        marker,
        complexity
    ) in enumerate(
        specifications
    ):

        row = get_result(
            model_name,
            focal_variable
        )


        # top -> bottom
        y = (
            len(specifications)
            - 1
            - i
        )


        ax_facet.errorbar(

            row['coef'],

            y,

            xerr=[
                [
                    row['coef']
                    - row['coef lower 95%']
                ],

                [
                    row['coef upper 95%']
                    - row['coef']
                ]
            ],

            fmt=marker,

            color=
                complexity_colors[
                    complexity
                ],

            ecolor='grey',

            alpha=0.95,

            markersize=8,

            capsize=0,

            zorder=3
        )


    # --------------------------------------------------------
    # Reference line
    # --------------------------------------------------------

    ax_facet.axvline(

        x=0,

        color='red',

        linestyle='--',

        alpha=0.5,

        zorder=0
    )


    # --------------------------------------------------------
    # Y labels
    # --------------------------------------------------------

    display_labels = [
        specification[1]
        for specification
        in specifications
    ][::-1]


    ax_facet.set_yticks(
        range(
            len(
                specifications
            )
        )
    )


    ax_facet.set_yticklabels(
        display_labels
    )


    # --------------------------------------------------------
    # Panel title
    # --------------------------------------------------------

    ax_facet.set_title(
        predictor_name
    )


    # --------------------------------------------------------
    # Common x limits
    # --------------------------------------------------------

    ax_facet.set_xlim(
        x_min,
        x_max
    )


    ax_facet.grid(
        axis='x',
        linestyle='--',
        color='grey',
        alpha=0.25
    )


# ============================================================
# 20. MULTIFACET LABELS
# ============================================================

fig.supxlabel(
    'log Hazard Ratio (95% CI)'
)


fig.supylabel(
    'Model specification'
)


fig.suptitle(
    'Conditional Survival Effects Across Model Specifications',
    y=1.02
)


sns.despine()

plt.tight_layout()


# ============================================================
# 21. SAVE MULTIFACET FIGURE
# ============================================================

plt.savefig(
    '../plots/Supp Figure 2/'
    'survival_multifacet_model_comparison.png',
    dpi=300,
    transparent=True,
    bbox_inches='tight'
)


plt.savefig(
    '../plots/Supp Figure 2/'
    'survival_multifacet_model_comparison.svg',
    transparent=True,
    bbox_inches='tight'
)


plt.show()
plt.clf()
# %%
