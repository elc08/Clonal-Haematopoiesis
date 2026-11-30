import numpy as np
from scipy.stats import nbinom, expon, weibull_min
from tqdm import tqdm
import multiprocessing as mp
from functools import partial
import seaborn as sns
import matplotlib.pyplot as plt
import pickle as pk

import pandas as pd
# load_real_mutation_data

# Import results
with open('../exports/all_processed_with_deterministic.pk', 'rb') as f:
    cohort = pk.load(f)

FILE_PATH = '../data/ATMA_vs_fitness.csv'
PLOT_PATH = '../plots/Figure 3/'

dataframe_list = []

for part in cohort:
    age_max_VAF = []
    for row in part:
        # skip all mutations acquired before birth 
        # as simulation would need embrionic clonal expansion
        if row.obs.init_age.values[0] < 0:
            continue

        # find age at which max VAF is observed
        age_max_vaf_obs = row.var.iloc[np.argmax(row.X)].time_points
        # find max_VAF
        max_VAF = row.X.max()

        # extract fitness
        fitness = row.obs.fitness.values[0]

        # extract ATMA
        atma = row.obs.init_age.values[0]

        dataframe_list.append(
            pd.DataFrame.from_dict(
            {'ATMA': [atma],
             'fitness': [fitness],
             'max_VAF': [max_VAF],
             'age_max_vaf_obs': [age_max_vaf_obs]},
            )
        )

atma_fitness_df = pd.concat(dataframe_list, ignore_index=True)
atma_fitness_df.to_csv(FILE_PATH)



# FIT MODEL TO DATA

import json
import sys

import numpy as np
import pandas as pd
from numpy.polynomial.laguerre import laggauss
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize
from scipy.special import gammaincc
from scipy.stats import chi2, ks_2samp

# ----------------------------------------------------------------- constants
NW = 100_000.0          # wild-type HSCs
VAF_CUT = 0.01          # ascertainment threshold
BIRTH = 1.0             # symmetric division rate, yr^-1
WSTAR = 2 * NW * VAF_CUT / (1 - 2 * VAF_CUT)        # 2040.816 cells
NREP = 300              # replicate cohorts for predictive checks

# tab10, matching the cohort trajectory plots
COL_OBS, COL_DYN, COL_FIX = "#1f77b4", "#ff7f0e", "#2ca02c"


def vaf_of(W, nw=NW):
    return W / (2.0 * (nw + W))


# --------------------------------------------------------------------- model
class CHModel:
    """Poisson arrivals, exponential fitness marks, gamma clone size, VAF cutoff."""

    def __init__(self, nw=NW, vaf_cut=VAF_CUT, birth=BIRTH, n_t=96, n_f=64):
        self.nw = float(nw)
        self.b = float(birth)
        self.wstar = 2 * nw * vaf_cut / (1 - 2 * vaf_cut)
        self.xt, self.wt = leggauss(n_t)       # acquisition age
        self.uf, self.wf = laggauss(n_f)       # fitness

    def p_select(self, tau, f0, sigma):
        """P(clone establishes and exceeds the detection size)."""
        mu = np.exp(np.clip(f0 * np.maximum(tau, 0.0), -700, 700))
        est = np.clip(f0 / self.b, 0.0, 1.0)
        return est * gammaincc(sigma, sigma * self.wstar / mu)

    def kernel(self, ages, c, lam, sigma):
        """Expected selected clones per unit alpha, one value per age.
        ATMA > 0 restricts acquisition ages to (0, A)."""
        A = np.asarray(ages, float)[:, None]
        t0 = 0.5 * A * (self.xt[None, :] + 1.0)
        w_t = 0.5 * A * self.wt[None, :]
        theta = c * np.exp(lam * t0)
        f0 = theta[:, :, None] * self.uf[None, None, :]
        p = self.p_select((A - t0)[:, :, None], f0, sigma)
        return np.sum(np.einsum("ijk,k->ij", p, self.wf) * w_t, axis=1)

    def loglik(self, atma, fitness, A, cohort, c, lam, sigma):
        """Profile log-likelihood; returns (alpha_hat, logL)."""
        if c <= 0 or sigma <= 0:
            return np.nan, -np.inf
        t0 = np.asarray(atma, float)
        f0 = np.asarray(fitness, float)
        tau = np.asarray(A, float) - t0
        if np.any(t0 <= 0) or np.any(f0 <= 0):
            return np.nan, -np.inf
        uniq, cnt = np.unique(np.asarray(cohort, float), return_counts=True)
        K = float(self.kernel(uniq, c, lam, sigma) @ cnt)
        if not np.isfinite(K) or K <= 0:
            return np.nan, -np.inf
        theta = c * np.exp(lam * t0)
        ps = self.p_select(tau, f0, sigma)
        if np.any(ps <= 0):
            return np.nan, -np.inf
        g = float((-np.log(theta) - f0 / theta + np.log(ps)).sum())
        if not np.isfinite(g):
            return np.nan, -np.inf
        n = len(t0)
        return n / K, n * np.log(n / K) + g - n

    def fit(self, atma, fitness, A, cohort, dynamic, starts):
        """dynamic=False fits M0 (lam fixed at 0); True fits M1."""
        names = ["c", "lam", "sigma"] if dynamic else ["c", "sigma"]
        logpar = {"c", "sigma"}
        best = None
        for st in starts:
            x0 = np.array([np.log(st[k]) if k in logpar else st[k] for k in names])

            def unpack(x):
                d = dict(c=st["c"], lam=0.0, sigma=st["sigma"])
                for k, xi in zip(names, x):
                    d[k] = np.exp(xi) if k in logpar else xi
                return d

            def nll(x):
                d = unpack(x)
                _, ll = self.loglik(atma, fitness, A, cohort, d["c"], d["lam"], d["sigma"])
                return np.inf if not np.isfinite(ll) else -ll

            opts = dict(maxiter=4000, xatol=1e-9, fatol=1e-9)
            r = minimize(nll, x0, method="Nelder-Mead", options=opts)
            r = minimize(nll, r.x, method="Nelder-Mead", options=opts)
            d = unpack(r.x)
            a, ll = self.loglik(atma, fitness, A, cohort, d["c"], d["lam"], d["sigma"])
            if np.isfinite(ll) and (best is None or ll > best["loglik"]):
                k = len(names) + 1                       # + alpha
                best = dict(alpha=a, c=d["c"], lam=d["lam"], sigma=d["sigma"],
                            loglik=ll, k=k)
        return best

    def simulate(self, cohort, alpha, c, lam, sigma, rng=None, t0_min=-25.0):
        """Returns (ATMA, fitness, VAF, observation age) for selected clones."""
        rng = np.random.default_rng(rng)
        A_, F_, V_, G_ = [], [], [], []
        for A in np.asarray(cohort, float):
            n = rng.poisson(alpha * (A - t0_min))
            if n == 0:
                continue
            t0 = rng.uniform(t0_min, A, n)
            f0 = rng.exponential(c * np.exp(lam * t0))
            live = rng.random(n) < np.clip(f0 / self.b, 0.0, 1.0)
            t0, f0 = t0[live], f0[live]
            if t0.size == 0:
                continue
            mu = np.exp(np.clip(f0 * (A - t0), -700, 700))
            W = rng.gamma(sigma, mu / sigma)
            keep = (W > self.wstar) & (t0 > 0)           # both selection criteria
            A_.append(t0[keep]); F_.append(f0[keep])
            V_.append(vaf_of(W[keep], self.nw)); G_.append(np.full(int(keep.sum()), A))
        cat = lambda L: np.concatenate(L) if L else np.array([])
        return cat(A_), cat(F_), cat(V_), cat(G_)


# ------------------------------------------------------------------ analysis
def run(csv_path=FILE_PATH, seed=11):
    d = pd.read_csv(csv_path)
    t = d["ATMA"].values
    f = d["fitness"].values
    v = d["max_VAF"].values
    A = d["age_max_vaf_obs"].values
    cohort = np.round(A)
    n = len(d)
    model = CHModel()

    fits = {
        "M0": model.fit(t, f, A, cohort, dynamic=False,
                        starts=[dict(c=c, sigma=s)
                                for c in (0.03, 0.057, 0.10) for s in (5., 7., 11.)]),
        "M1": model.fit(t, f, A, cohort, dynamic=True,
                        starts=[dict(c=c, lam=l, sigma=s)
                                for c in (0.012, 0.021, 0.035)
                                for l in (0.010, 0.016, 0.022) for s in (5., 6.5, 9.)]),
    }
    for k, r in fits.items():
        r["aic"] = -2 * r["loglik"] + 2 * r["k"]
        r["bic"] = -2 * r["loglik"] + r["k"] * np.log(n)
        json.dump({kk: float(vv) for kk, vv in r.items()}, open(f"fit_{k}.json", "w"))

    print(f"n = {n} clones; observation ages {A.min():.0f}-{A.max():.0f} yr; "
          f"Wstar = {WSTAR:.1f} cells\n")
    print(f"{'model':28s} {'alpha':>8s} {'c':>8s} {'lambda':>10s} {'sigma':>6s} "
          f"{'logL':>10s} {'k':>2s} {'dAIC':>7s} {'dBIC':>7s}")
    ba = min(r["aic"] for r in fits.values())
    bb = min(r["bic"] for r in fits.values())
    lab = {"M0": "M0  constant fitness", "M1": "M1  dynamic fitness"}
    for k in ("M0", "M1"):
        r = fits[k]
        print(f"{lab[k]:28s} {r['alpha']:8.3f} {r['c']:8.4f} {r['lam']:+10.5f} "
              f"{r['sigma']:6.2f} {r['loglik']:10.2f} {r['k']:2d} "
              f"{r['aic']-ba:7.1f} {r['bic']-bb:7.1f}")
    D = 2 * (fits["M1"]["loglik"] - fits["M0"]["loglik"])
    print(f"\nlikelihood-ratio test: 2 dlogL = {D:.1f} on 1 df, p = {chi2.sf(D, 1):.3g}")
    print(f"M1: mean fitness of new mutations doubles every "
          f"{np.log(2)/fits['M1']['lam']:.1f} yr")

    rng = np.random.default_rng(seed)
    reps = {k: [x for x in
                [model.simulate(cohort, r["alpha"], r["c"], r["lam"], r["sigma"], rng=rng)
                 for _ in range(NREP)] if len(x[0]) > 30]
            for k, r in fits.items()}

    print(f"\n{'statistic':22s} {'observed':>9s}{'M0':>20s}{'M1':>20s}")
    def check(name, fn, idx, obs):
        o = fn(obs); line = f"{name:22s} {o:9.3f}"
        for k in ("M0", "M1"):
            x = np.array([fn(z[idx]) for z in reps[k]])
            p = 2 * min((x >= o).mean(), (x <= o).mean())
            line += f"{np.median(x):11.3f} p={p:5.3f}"
        print(line)
    check("clone count", lambda x: float(len(x)), 0, t)
    o = np.corrcoef(t, f)[0, 1]; line = f"{'corr(ATMA, fitness)':22s} {o:9.3f}"
    for k in ("M0", "M1"):
        x = np.array([np.corrcoef(z[0], z[1])[0, 1] for z in reps[k]])
        line += f"{np.median(x):11.3f} p={2*min((x>=o).mean(),(x<=o).mean()):5.3f}"
    print(line)
    check("median ATMA", np.median, 0, t)
    check("median fitness", np.median, 1, f)
    check("median VAF", np.median, 2, v)
    for k in ("M0", "M1"):
        print(f"  {k}: KS(ATMA) = "
              f"{np.median([ks_2samp(t, z[0]).statistic for z in reps[k][:150]]):.3f}   "
              f"KS(fitness) = "
              f"{np.median([ks_2samp(f, z[1]).statistic for z in reps[k][:150]]):.3f}   "
              f"KS(VAF, held out) = "
              f"{np.median([ks_2samp(v, z[2]).statistic for z in reps[k][:150]]):.3f}")

    figure_params = {
        "t": t,
        "f": f,
        "v": v,
        "A": A,
        "reps": reps,
        "n": n,
    }

    make_figures(**figure_params)

    return fits, figure_params


# ------------------------------------------------------------------- figures
def make_figures(t, f, v, A, reps, n):
    import matplotlib as mpl
    mpl.use("Agg")
    mpl.rcParams["svg.fonttype"] = "none"
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    sns.set_theme(style="ticks", palette="tab10")
    mpl.rcParams.update({"font.size": 9, "axes.labelsize": 9.5, "legend.fontsize": 8,
                         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                         "legend.frameon": False})

    def med(k):
        c = np.array([len(x[0]) for x in reps[k]])
        return reps[k][int(np.argmin(abs(c - np.median(c))))]

    def save(fig, name):
        for ext in ("png", "pdf", "svg"):
            fig.savefig(PLOT_PATH + f"{name}.{ext}", dpi=300 if ext == "png" else None,
                        bbox_inches="tight")
        plt.close(fig)

    # --- scatter ---
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    s1, s0 = med("M1"), med("M0")
    ax.scatter(s0[0], s0[1], s=13, alpha=.50, color=COL_FIX, lw=0, zorder=1)
    ax.scatter(s1[0], s1[1], s=13, alpha=.60, color=COL_DYN, lw=0, zorder=2)
    ax.scatter(t, f, s=13, alpha=.90, color=COL_OBS, lw=0, zorder=3)
    atma = np.linspace(1, 70, 70)
    y = np.log(VAF_CUT * NW) / (93.9 - atma)          # max_age = 93.9 yr
    ax.plot(atma, y, color="0.4", ls="--", lw=1.2, zorder=4)
    ax.fill_between(atma, y, 0, color="0.5", alpha=.10, lw=0, zorder=0)
    ax.set(xlim=(0, 75), ylim=(0, 0.6), xlabel="ATMA", ylabel="Fitness")
    ax.legend(handles=[
        Line2D([], [], color=COL_OBS, marker="o", ls="", ms=6,
               label=f"observed data  (n = {n})"),
        Line2D([], [], color=COL_DYN, marker="o", ls="", ms=6, alpha=.85,
               label="dynamic fitness model"),
        Line2D([], [], color=COL_FIX, marker="o", ls="", ms=6, alpha=.85,
               label="constant fitness model"),
        Line2D([], [], color="0.4", ls="--", lw=1.2, label="minimum detectable fitness")],
        loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, handletextpad=.4,
        labelspacing=.35, columnspacing=1.4, borderaxespad=0.)
    sns.despine(ax=ax)
    save(fig, "S_scatter")

    # --- held-out VAF ---
    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    vb = np.linspace(np.log10(VAF_CUT), np.log10(0.5), 26)
    ax.hist(np.log10(v), bins=vb, density=True, histtype="stepfilled",
            facecolor=COL_OBS, alpha=.22, edgecolor="none")
    ax.hist(np.log10(v), bins=vb, density=True, histtype="step", lw=1.8, color=COL_OBS)
    handles = [Patch(facecolor=COL_OBS, alpha=.35, edgecolor=COL_OBS, lw=1.8,
                     label="observed data")]
    for k, col, lb in [("M0", COL_FIX, "constant fitness model"),
                       ("M1", COL_DYN, "dynamic fitness model")]:
        pv = np.concatenate([x[2] for x in reps[k]])
        D = np.median([ks_2samp(v, x[2]).statistic for x in reps[k][:150]])
        ax.hist(np.log10(pv), bins=vb, density=True, histtype="step", lw=1.8, color=col)
        handles.append(Line2D([], [], color=col, lw=1.8, label=f"{lb}   $D$ = {D:.2f}"))
    ax.set(xlabel="$\\log_{10}$ VAF", ylabel="Density", ylim=(0, 2.6),
           xlim=(np.log10(VAF_CUT), np.log10(0.5)))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.26, 0.99),
              handletextpad=.5, labelspacing=.4)
    sns.despine(ax=ax)
    save(fig, "S_vaf")

    # --- decomposition of the correlation ---
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    r_obs = np.corrcoef(t, f)[0, 1]
    r0 = np.array([np.corrcoef(x[0], x[1])[0, 1] for x in reps["M0"]])
    r1 = np.array([np.corrcoef(x[0], x[1])[0, 1] for x in reps["M1"]])
    bins = np.linspace(0, 0.95, 64)
    ax.hist(r0, bins=bins, density=True, color=COL_FIX, alpha=.85, lw=0)
    ax.hist(r1, bins=bins, density=True, color=COL_DYN, alpha=.90, lw=0)
    ax.axvline(r_obs, color=COL_OBS, lw=2.4)
    ymax = ax.get_ylim()[1]
    ax.set_ylim(0, ymax * 1.34)
    yb = ymax * 1.15
    m0, m1 = np.median(r0), np.median(r1)
    share = m0 / r_obs
    ax.annotate("", xy=(m0, yb), xytext=(0, yb),
                arrowprops=dict(arrowstyle="-", color=COL_FIX, lw=6, alpha=.9))
    ax.annotate("", xy=(r_obs, yb), xytext=(m0, yb),
                arrowprops=dict(arrowstyle="-", color=COL_DYN, lw=6, alpha=.9))
    ax.text(m0 / 2, yb * 1.05, f"sequencing limitations\n{100*share:.0f}%",
            ha="center", va="bottom", fontsize=8, color="0.3")
    ax.text((m0 + r_obs) / 2, yb * 1.05, f"dynamic fitness\n{100*(1-share):.0f}%",
            ha="center", va="bottom", fontsize=8, color=COL_DYN, fontweight="bold")
    ax.legend(handles=[
        Line2D([], [], color=COL_OBS, lw=2.4, label=f"observed data   $r$ = {r_obs:.2f}"),
        Patch(color=COL_FIX, alpha=.85,
              label=f"constant fitness model   $r$ = {m0:.2f}\n(sequencing limitations only)"),
        Patch(color=COL_DYN, alpha=.90, label=f"dynamic fitness model   $r$ = {m1:.2f}")],
        loc="center left", bbox_to_anchor=(0.02, 0.45), handletextpad=.6, labelspacing=.8)
    ax.set(xlabel="Correlation of ATMA with fitness, $r$", ylabel="Density",
           xlim=(0, 0.95), yticks=[])
    sns.despine(ax=ax, left=True)
    save(fig, "S_correlation")


    # --- combined scatter + correlation (70:30) ---

    fig, (ax_sc, ax_corr) = plt.subplots(
        1, 2,
        figsize=(11.5, 4.5),
        gridspec_kw={"width_ratios": [7, 3], "wspace": 0.1}
    )

    # =========================================================
    # Panel A: Scatterplot (70%)
    # =========================================================
    s1, s0 = med("M1"), med("M0")

    ax_sc.scatter(s0[0], s0[1], s=13, alpha=.50,
                  color=COL_FIX, lw=0, zorder=1)
    ax_sc.scatter(s1[0], s1[1], s=13, alpha=.60,
                  color=COL_DYN, lw=0, zorder=2)
    ax_sc.scatter(t, f, s=13, alpha=.90,
                  color=COL_OBS, lw=0, zorder=3)

    atma = np.linspace(1, 70, 70)
    y = np.log(VAF_CUT * NW) / (93.9 - atma)

    ax_sc.plot(atma, y, color="0.4", ls="--",
               lw=1.2, zorder=4)
    ax_sc.fill_between(atma, y, 0, color="0.5",
                       alpha=.10, lw=0, zorder=0)

    ax_sc.set(
        xlim=(0, 75),
        ylim=(0, 0.6),
        xlabel="ATMA",
        ylabel="Fitness"
    )
    sns.despine(ax=ax_sc)

    # =========================================================
    # Panel B: Correlation decomposition (30%)
    # =========================================================
    r_obs = np.corrcoef(t, f)[0, 1]
    r0 = np.array([
        np.corrcoef(x[0], x[1])[0, 1]
        for x in reps["M0"]
    ])
    r1 = np.array([
        np.corrcoef(x[0], x[1])[0, 1]
        for x in reps["M1"]
    ])

    bins = np.linspace(0, 0.95, 64)

    ax_corr.hist(r0, bins=bins, density=True,
                 color=COL_FIX, alpha=.85, lw=0)
    ax_corr.hist(r1, bins=bins, density=True,
                 color=COL_DYN, alpha=.90, lw=0)
    ax_corr.axvline(r_obs, color=COL_OBS, lw=2.4)

    ymax = ax_corr.get_ylim()[1]
    ax_corr.set_ylim(0, ymax * 1.34)
    yb = ymax * 1.15

    m0, m1 = np.median(r0), np.median(r1)
    share = m0 / r_obs

    ax_corr.annotate(
        "", xy=(m0, yb), xytext=(0, yb),
        arrowprops=dict(
            arrowstyle="-", color=COL_FIX,
            lw=6, alpha=.9
        )
    )
    ax_corr.annotate(
        "", xy=(r_obs, yb), xytext=(m0, yb),
        arrowprops=dict(
            arrowstyle="-", color=COL_DYN,
            lw=6, alpha=.9
        )
    )

    ax_corr.text(
        m0 / 2, yb * 1.05,
        f"sequencing\nlimitations\n{100*share:.0f}%",
        ha="center", va="bottom",
        fontsize=7.5, color="0.3"
    )
    ax_corr.text(
        (m0 + r_obs) / 2, yb * 1.05,
        f"dynamic\nfitness\n{100*(1-share):.0f}%",
        ha="center", va="bottom",
        fontsize=7.5, color=COL_DYN,
        fontweight="bold"
    )

    ax_corr.set(
        xlabel="Correlation of ATMA with fitness, $r$",
        ylabel="Density",
        xlim=(0, 0.95),
        yticks=[]
    )
    sns.despine(ax=ax_corr, left=True)

    # =========================================================
    # Shared legend
    # =========================================================
    handles = [
        Line2D([], [], color=COL_OBS, marker="o",
               ls="", ms=6,
               label=f"observed data (n = {n})"),

        Line2D([], [], color=COL_DYN, marker="o",
               ls="", ms=6, alpha=.85,
               label="dynamic fitness model"),

        Line2D([], [], color=COL_FIX, marker="o",
               ls="", ms=6, alpha=.85,
               label="constant fitness model"),

        Line2D([], [], color="0.4", ls="--",
               lw=1.2,
               label="minimum detectable fitness")
    ]

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=4,
        frameon=False,
        fontsize=9,
        handletextpad=.4,
        columnspacing=1.5
    )

    # Reserve space for shared legend
    fig.subplots_adjust(top=0.82)

    save(fig, "S_scatter_correlation")


    print("\nwrote S_scatter, S_vaf, S_correlation (.png/.pdf/.svg)")



fits, figure_params = run()

make_figures(**figure_params)