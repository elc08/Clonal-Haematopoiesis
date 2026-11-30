# %%
import sys
sys.path.append("..")   # fix to import modules from root
from src.general_imports import *
from src.clonal_inference import *
from src.deterministic_aux import *

import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.lines import Line2D

import re

import matplotlib.gridspec as gridspec
import pickle as pk

from scipy import stats

ams = pd.read_csv('../resources/merged_AMS.csv', index_col=0)

summary = pd.read_csv('../results/mutation_df.csv', index_col=0)
summary['clipped_init_age'] = np.where(summary.init_age<0, 0, summary.init_age)


# Classify SBS substitutions
# Reference and alternative reads must be single nucleotide
summary['is_SBS'] = (summary.reference.apply(len) + summary.mutation.apply(len)) ==2

# Drop uncertain mutations containing *
summary = summary[~summary['index'].str.contains("*", regex=False)].copy()
# Drop mutations occuring in exonic regions 
# chromosomal coordinates with - or +
summary = summary[(~summary['index'].str.contains("-", regex=False))
                  & (~summary['index'].str.contains("+", regex=False))].copy()
# p_key coordinates with - or +
summary = summary[(~summary['p_key'].str.contains("-", regex=False))
                  & (~summary['p_key'].str.contains("+", regex=False))].copy()
summary = summary.reset_index(drop=True)

# %%

# Unify protein change notation
AA3_TO_1 = {
    "Ala":"A","Arg":"R","Asn":"N","Asp":"D","Cys":"C","Gln":"Q","Glu":"E",
    "Gly":"G","His":"H","Ile":"I","Leu":"L","Lys":"K","Met":"M","Phe":"F",
    "Pro":"P","Ser":"S","Thr":"T","Trp":"W","Tyr":"Y","Val":"V",
    "Ter":"*","X":"*"
}

MISSENSE_PREFIX_RE = re.compile(r"^([A-Z\*])(\d+)([A-Z\*])")  # e.g. R1452Q, Q120*, etc.

def unify_p_key_drop_frameshift(p_key):
    """
    Unify p_key notation and, if protein string contains a missense-looking
    prefix followed by frameshift detail (e.g. R1452Qfs*6), keep only R1452Q.
    """
    if p_key is None or pd.isna(p_key):
        return None

    s = str(p_key).strip()
    s = s.replace(":", " ").replace("_", " ")

    m = re.search(r"^(\S+)\s+p\.(.+)$", s)
    if not m:
        return s  # unexpected format; keep as-is

    gene, prot = m.groups()
    prot = prot.strip().strip("()")

    # Convert 3-letter AAs to 1-letter
    for aa3, aa1 in AA3_TO_1.items():
        prot = re.sub(aa3, aa1, prot)

    # Normalize stop
    prot = prot.replace("Ter", "*").replace("X", "*")

    # If it starts like a simple AA change, keep only that prefix (drops fs*6 etc.)
    mm = MISSENSE_PREFIX_RE.match(prot)
    if mm:
        prot = "".join(mm.groups())

    # Drop synonymous marker
    if prot == "=":
        return None

    return f"{gene} p.{prot}"


summary["p_key_unified"] = summary["p_key"].apply(unify_p_key_drop_frameshift)


# %%

def extract_position(variant):
    """Extract amino acid position from variant notation."""
    match = re.search(r'p\.([A-Z][a-z]{0,2})(\d+)', variant)
    return int(match.group(2)) if match else None

# Add the position column
summary['position'] = summary['p_key'].apply(extract_position)
ams['p_key'] = ams['Gene name'] + ' p.' + ams['a.a.1'] + ams['position'].astype('str') + ams['a.a.2'] 

# Combine AlphaMissense predictions
p_score_dict = dict(zip(ams['p_key'], ams['pathogenicity score']))
p_class_dict = dict(zip(ams['p_key'], ams['pathogenicity class']))

summary['pathogenicity_class'] = summary.p_key_unified.map(p_class_dict)
summary['pathogenicity_score'] = summary.p_key_unified.map(p_score_dict)

# fill all indels
summary.loc[~summary.is_SBS, 'pathogenicity_class'] = 'indel'
summary.loc[~summary.is_SBS, 'pathogenicity_score'] = 1

# fill all terminating SBS
summary.loc[summary['p_key_unified'].str.contains("*", regex=False), 'pathogenicity_class'] = 'nonesense'
summary.loc[summary['p_key_unified'].str.contains("*", regex=False), 'pathogenicity_score'] = 1


# drop indices with conflicting amino acid annotation
drop_idx = []
for i, row in summary.iterrows():

    if row.is_SBS == True:
        p_key = row.p_key_unified
        
        if p_key[-1] == '*':
            summary.iloc[i]['pathogenicity_class'] = 'terminating'
            summary.iloc[i]['pathogenicity_score'] = 1

        else:
            variant_am = ams[ams.p_key == row.p_key_unified]
            if len(variant_am) == 0:
                drop_idx.append(i)
            else:
                summary.loc[summary.p_key_unified==p_key, 'pathogenicity_score'] = variant_am['pathogenicity score'].values[0]
                summary.loc[summary.p_key_unified==p_key, 'pathogenicity_class'] = variant_am['pathogenicity class'].values[0]

summary = summary.drop(drop_idx).copy()

# summary.to_csv('../results/mutation_df_with_path_score.csv')
# %%

for gene in summary.PreferredSymbol.unique():
    data = summary[summary.PreferredSymbol == gene]
    if len(data) < 10:
        continue
    # -----------------------------
    # Colors
    # -----------------------------
    SBS_BLUE = sns.color_palette()[0]  # seaborn default blue (for legend marker)

    # Choose colors for pathogenicity_class (adjust keys to match your exact labels)
    class_colors = {
        "likely_benign": mpl.cm.viridis(0.1),
        "ambiguous": mpl.cm.viridis(0.5),
        "likely_pathogenic": mpl.cm.viridis(0.90),
    }

    # -----------------------------
    # Subsets
    # -----------------------------
    nonesense = data[data["pathogenicity_class"] == "nonesense"]
    indels = data[data["pathogenicity_class"] == "indel"]
    sbs_main = data[~data['pathogenicity_class'].isin(["nonesense", "indel"])]

    # -----------------------------
    # Figure layout (joint + marginals)
    # -----------------------------
    fig = plt.figure(figsize=(9, 8))
    gs = fig.add_gridspec(
        nrows=2, ncols=2,
        height_ratios=(1.2, 5),
        width_ratios=(5, 1.2),
        hspace=0.05, wspace=0.05
    )

    ax_marg_x = fig.add_subplot(gs[0, 0])
    ax_joint  = fig.add_subplot(gs[1, 0], sharex=ax_marg_x)
    ax_marg_y = fig.add_subplot(gs[1, 1], sharey=ax_joint)

    # reduce label clutter on marginals but keep axes/ticks
    ax_marg_x.tick_params(axis="x", labelbottom=False)
    ax_marg_x.tick_params(axis="y", labelleft=False)

    ax_marg_y.tick_params(axis="y", labelleft=False)
    ax_marg_y.tick_params(axis="x", labelbottom=False)

    # -----------------------------
    # Scatter layers
    # -----------------------------
    # nonesense (x)
    sns.scatterplot(
        data=nonesense, x="position", y="fitness",
        ax=ax_joint,
        color="lightgrey", marker="x", s=40,
        linewidth=2,
        legend=False
    )

    # Indels / PTVs (x)
    sns.scatterplot(
        data=indels, x="position", y="fitness",
        ax=ax_joint,
        color="lightcoral", marker="x", s=40,
        linewidth=2,
        legend=False
    )

    # SBS (open circles) colored by pathogenicity_class
    # (If you want unfilled circles, keep facecolor='none' and map color to edgecolor manually.
    #  Here we fill to make class colors obvious.)
    sns.scatterplot(
        data=sbs_main, x="position", y="fitness",
        ax=ax_joint,
        hue="pathogenicity_class",
        palette=class_colors,
        marker="o",
        edgecolor="black",
        s=45,
        legend=False
    )

    if gene == 'TET2':
        highlight_key = "TET2 p.I1873T"

        highlight_df = sbs_main[sbs_main["p_key"] == highlight_key]

        sns.scatterplot(
            data=highlight_df,
            x="position",
            y="fitness",
            ax=ax_joint,
            marker="o",
            s=160,                 # big but not ridiculous
            facecolor="none",      # hollow highlight
            edgecolor="orange",
            linewidth=2.5,
            zorder=10,
            legend=False,
            label=highlight_key
        )

    if gene == 'DNMT3A':
        highlight_key = "DNMT3A p.R882H"

        highlight_df = sbs_main[sbs_main["p_key"] == highlight_key]

        sns.scatterplot(
            data=highlight_df,
            x="position",
            y="fitness",
            ax=ax_joint,
            marker="o",
            s=160,                 # big but not ridiculous
            facecolor="none",      # hollow highlight
            edgecolor="orange",
            linewidth=2.5,
            zorder=10,
            legend=False,
            label=highlight_key
        )
    # -----------------------------
    # Marginal KDE lines
    #   bw_adjust=0.5 top, 1.0 right (as requested)
    # -----------------------------
    kde_kws_x = dict(
        linewidth=1.8,
        fill=False,
        common_norm=False,
        common_grid=True,
        bw_adjust=0.5,  # TOP marginal
        cut=0
    )

    kde_kws_y = dict(
        linewidth=1.8,
        fill=False,
        common_norm=False,
        common_grid=True,
        bw_adjust=1.0,  # RIGHT marginal
        cut=0
    )

    # Top marginal (position)
    sns.kdeplot(data=nonesense, x="position", ax=ax_marg_x, color="lightgrey", **kde_kws_x)
    sns.kdeplot(data=indels,  x="position", ax=ax_marg_x, color="lightcoral", **kde_kws_x)
    sns.kdeplot(data=sbs_main, x="position", ax=ax_marg_x, color=SBS_BLUE, **kde_kws_x)

    # Right marginal (fitness)
    sns.kdeplot(data=nonesense, y="fitness", ax=ax_marg_y, color="lightgrey", **kde_kws_y)
    sns.kdeplot(data=indels,  y="fitness", ax=ax_marg_y, color="lightcoral", **kde_kws_y)
    sns.kdeplot(data=sbs_main, y="fitness", ax=ax_marg_y, color=SBS_BLUE, **kde_kws_y)

    # -----------------------------
    # Axis limits + labels
    # -----------------------------
    # number of amino acids in gene:
    max_aa_position = ams[ams['Gene name']==gene].iloc[-1].position

    ax_joint.set_ylim(-0.02, 0.5)
    ax_joint.set_xlim(-25, max_aa_position + 25)

    ax_joint.set_xlabel(f'Amino Acid Position within {gene}')
    ax_joint.set_ylabel("Fitness")

    # keep marginals aligned to joint range
    ax_marg_x.set_xlim(ax_joint.get_xlim())
    ax_marg_y.set_ylim(ax_joint.get_ylim())

    # rescale marginal density axes so KDEs are visible
    ymax = max((max(ln.get_ydata()) for ln in ax_marg_x.lines if len(ln.get_ydata())), default=0)
    if ymax > 0:
        ax_marg_x.set_ylim(0, ymax * 1.10)

    xmax = max((max(ln.get_xdata()) for ln in ax_marg_y.lines if len(ln.get_xdata())), default=0)
    if xmax > 0:
        ax_marg_y.set_xlim(0, xmax * 1.10)

    # -----------------------------
    # Despine (central + marginals)
    # -----------------------------
    sns.despine(ax=ax_joint, top=True, right=True)
    sns.despine(ax=ax_marg_x, top=True, right=True)
    sns.despine(ax=ax_marg_y, top=True, right=True)

    # -----------------------------
    # Custom legend (variant types + SBS classes)
    # -----------------------------
    EM = "\u2003"   # em space (wide, visible indent)

    legend_elements = [
        # Variant types
        Line2D([0], [0], marker="x", linestyle="None",
            color="lightgrey", markersize=10,
            markeredgewidth=1.8,
            label="Nonesense"),

        Line2D([0], [0], marker="x", linestyle="None",
            color="lightcoral", markersize=10,
            markeredgewidth=1.8,
            label="Indels"),

        # spacer
        Line2D([], [], linestyle="None", label=""),

        # SBS header WITH marker
        Line2D([0], [0], marker="o", linestyle="None",
            #    markerfacecolor="none",
            markeredgecolor=SBS_BLUE,
            markeredgewidth=1.5,
            markersize=10,
            label="Single base substitutions"),

        # --- indented SBS subclasses (smaller markers) ---
        Line2D([0], [0], marker="o", linestyle="None",
            markerfacecolor=class_colors["likely_benign"],
            markeredgecolor="black",
            markersize=8,
            label=f"{EM}{EM}Likely benign"),

        Line2D([0], [0], marker="o", linestyle="None",
            markerfacecolor=class_colors["ambiguous"],
            markeredgecolor="black",
            markersize=8,
            label=f"{EM}{EM}Ambiguous"),

        Line2D([0], [0], marker="o", linestyle="None",
            markerfacecolor=class_colors["likely_pathogenic"],
            markeredgecolor="black",
            markersize=8,
            label=f"{EM}{EM}Likely pathogenic"),
    ]

    leg = ax_joint.legend(
        handles=legend_elements,
        loc="upper right",
        frameon=True,
        handlelength=1.5,
        labelspacing=0.9,
        borderpad=0.8
    )

    # Make the SBS header bold (optional)
    for txt in leg.get_texts():
        if txt.get_text() == "Single base substitutions":
            txt.set_fontweight("bold")

    # plt.title(gene)
    # plt.savefig(f'../plots/Location/{gene} distribution.svg')
    # plt.savefig(f'../plots/Location/{gene} distribution.png', dpi=200, transparent=True)

    plt.show()
    plt.clf()

# %%

print('overall, pathogenicity scores mean nothing')
sns.boxplot(summary, x='pathogenicity_class', y='fitness')

plt.show()
plt.clf()
print('they only make sense when comparing mutations within a single gene')
gene='TET2'
sns.boxplot(summary[(summary.is_SBS==True) & (summary.PreferredSymbol == gene)], x='pathogenicity_class', y='fitness')
plt.title(gene)
plt.show()
plt.clf()
# %%

# Import results
with open('../exports/all_processed_with_deterministic.pk', 'rb') as f:
    cohort = pk.load(f)


count = 0
for part in cohort: 
    if 'TET2 p.I1873T' in list(part.obs.p_key):
        print('yes')
        combined_posterior_plot(part)
        plt.savefig(f'../plots/Location/tet2_sample_{count}.svg', transparent=True)
        plt.clf()
        count+=1
        
# %%

summary[['participant_id', 'fitness', 'p_key_unified', 'is_SBS', 'pathogenicity_class', 'pathogenicity_score']].to_csv('../results/mutations_pathogenicity.csv')


sns.boxplot(summary, x='pathogenicity_class', y='fitness')
