"""Clonal-structure inference from longitudinal alternate-read counts.

Replacement for the original clonal_inference.py.  Requires numpy, scipy, pandas
(for data objects), and optionally matplotlib/seaborn for plotting.  JAX is NOT
required. The public compute/refine entry points used in 7_clonal_fit.py remain.

IMPORTANT MODEL OPTIONS
-----------------------
shared_fitness (optional): reproduces the *structural assumption* in the paper:
  a separate latent birth-death trajectory per mutation but a shared fitness
  parameter for mutations placed in one clone. This is NOT an identical-cell
  shared-state model. Numerical integration/prior differ from the original.
shared_state (default): one birth-death latent state and a joint binomial emission for
  mutations placed in one clone. This assumes equal cellular prevalence,
  heterozygous diploid calls, and no copy-number effects; not a nested-subclone
  model. Do NOT interpret results as proof of physical colocalization.

Optional must_link=((0, 1),) restricts the candidate partitions to those
placing specified mutation indices together. Use this ONLY when co-occurrence
is established independently, not merely because VAFs look similar.

All model scores are integrated marginal likelihoods under an explicit
log-uniform initial clone-size prior, not probabilities of structures until
model priors have also been applied. Compare these scores only within the same
mode and the same configuration.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations
import warnings
import numpy as np
from scipy.special import betaincinv, gammaln, logsumexp
from scipy.stats import binom, nbinom

try:
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import jax.scipy.special as jspecial
    _JAX_AVAILABLE = True
except ImportError:
    _JAX_AVAILABLE = False


@dataclass(frozen=True)
class HMMConfig:
    mode: str = "shared_state"
    n_states: int = 256
    s_resolution: int = 50
    min_s: float = 0.01
    max_s: float = 1.0
    lamb: float = 1.3
    N_w: float = 100_000.0
    # Bounds of the *common* log-uniform initial population-size prior.
    initial_x_min: float = 1.0
    initial_x_max: float = 100_000_000.0
    # Deterministic beta-quantile grid around observation-supported VAFs.
    quantile_tail: float = 1e-5
    pearson_distance_threshold: float = 0.5
    filter_invalid: bool = True
    max_structures: int = 100
    # Posterior prior proportional to exp(-clone_penalty * (k-1)).
    clone_penalty: float = 0.0
    must_link: tuple = ()  # independently established co-clonal mutation-index groups
    backend: str = "numpy"  # "jax" accelerates NB forward recursion
    transition: str = "nb"  # exact discrete BD requires a separate discrete-grid HMM
    # Model-comparison prior: default equal mass per partition.
    # Set clone_penalty > 0 for an explicit simplicity prior.

    def validate(self):
        if self.backend not in {"numpy", "jax"}:
            raise ValueError("backend must be numpy or jax")
        if self.backend == "jax" and not _JAX_AVAILABLE:
            raise ImportError("JAX backend requested but JAX is not installed")
        if self.transition != "nb":
            raise ValueError("Only the original NB approximation is supported in this continuous-grid HMM. Exact BD needs an integer-state forward recursion.")
        if not np.isfinite(self.clone_penalty):
            raise ValueError("Invalid exact_max_state or clone_penalty")
        for group in self.must_link:
            if len(group) < 2 or len(set(group)) != len(group) or any(not isinstance(j, (int, np.integer)) or j < 0 for j in group):
                raise ValueError("Each must_link group needs at least two unique nonnegative mutation indices")
        if self.mode not in {"shared_fitness", "shared_state"}:
            raise ValueError("mode must be 'shared_fitness' or 'shared_state'")
        if self.n_states < 24 or self.s_resolution < 3:
            raise ValueError("n_states>=24 and s_resolution>=3 required")
        if not 0 < self.min_s < self.max_s or self.lamb <= 0:
            raise ValueError("Fitness bounds and birth/death lambda must be positive")
        if not 0 < self.initial_x_min < self.initial_x_max:
            raise ValueError("Invalid initial clone-size prior bounds")
        if not 0 < self.quantile_tail < 0.1:
            raise ValueError("quantile_tail must lie in (0, 0.1)")
        return self


def _reads(part):
    ao = np.asarray(part.layers["AO"], dtype=float).T
    dp = np.asarray(part.layers["DP"], dtype=float).T
    times = np.asarray(part.var["time_points"], dtype=float)
    if ao.ndim != 2 or ao.shape != dp.shape or ao.shape[0] != len(times):
        raise ValueError("Expected AO/DP shaped (mutations, visits), with matching time_points")
    if not np.all(np.isfinite(ao)) or not np.all(np.isfinite(dp)):
        raise ValueError("AO/DP must be finite")
    if np.any(dp <= 0) or np.any(ao < 0) or np.any(ao > dp):
        raise ValueError("Require 0 <= AO <= DP and DP > 0")
    if not np.all(np.diff(times) > 0):
        raise ValueError("time_points must be strictly increasing; sort visits first")
    return ao, dp, times


def partition(collection):
    """Generate set partitions (order of blocks is not meaningful)."""
    collection = list(collection)
    if not collection:
        yield []
        return
    first = collection[0]
    for smaller in partition(collection[1:]):
        for i in range(len(smaller)):
            yield smaller[:i] + [[first] + smaller[i]] + smaller[i + 1:]
        yield [[first]] + smaller


def compute_invalid_combinations(part, pearson_distance_threshold=0.5):
    """Pearson trends with constant VAF are undefined: do not reject those pairs."""
    ao, dp, times = _reads(part)
    vaf = ao / dp
    correlations = []
    for j in range(vaf.shape[1]):
        if np.std(vaf[:, j]) == 0 or np.std(times) == 0:
            correlations.append(np.nan)
        else:
            correlations.append(np.corrcoef(vaf[:, j], times)[0, 1])
    correlations = np.asarray(correlations)
    invalid = []
    for i, j in combinations(range(len(correlations)), 2):
        if (np.isfinite(correlations[i]) and np.isfinite(correlations[j])
                and abs(correlations[i] - correlations[j]) > pearson_distance_threshold):
            invalid.append([i, j])
    part.uns["invalid_combinations"] = invalid
    return invalid


def find_valid_clonal_structures(part, p_distance_threshold=0.5, filter_invalid=True):
    n = int(part.shape[0])
    if n == 0:
        return []
    invalid = set()
    if filter_invalid and n > 1:
        invalid = {tuple(v) for v in compute_invalid_combinations(part, p_distance_threshold)}
    valid = []
    for cs in partition(range(n)):
        if all(tuple(sorted(pair)) not in invalid
               for clone in cs for pair in combinations(clone, 2)):
            valid.append(cs)
    return valid


def compute_deterministic_size(cs, AO, DP, n_mutations=None, N_w=100_000.0):
    """Preserve the paper's deterministic population-denominator approximation."""
    ao, dp = np.asarray(AO, dtype=float), np.asarray(DP, dtype=float)
    if ao.shape != dp.shape or ao.ndim != 2:
        raise ValueError("AO/DP expected (visits, mutations)")
    frac = ao / dp
    leaders = [max(block, key=lambda j: float(np.sum(frac[:, j]))) for block in cs]
    leading_vaf_sum = np.sum(frac[:, leaders], axis=1)
    if np.any(leading_vaf_sum >= 0.5):
        raise ValueError("Sum of leading-clone VAFs >= 0.5: denominator approximation invalid")
    total = np.ceil(N_w / (1.0 - 2.0 * leading_vaf_sum))
    deterministic = 2.0 * frac * total[:, None]
    return deterministic, total


def _quad_weights(x):
    """Trapezoidal integration weights, for strictly ordered continuous states."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2 or np.any(np.diff(x) <= 0):
        raise ValueError("Quadrature state grid must be strictly increasing")
    w = np.empty_like(x)
    w[0] = (x[1] - x[0]) / 2
    w[-1] = (x[-1] - x[-2]) / 2
    w[1:-1] = (x[2:] - x[:-2]) / 2
    return w


def _state_grid(ao, dp, residual_cells, cfg):
    """Monotone, continuous deterministic clone-size grids for each visit.

    Beta quantiles are used ONLY as grid locations. They are not used as an
    unacknowledged prior or equal-weight Monte Carlo points.
    """
    q = np.linspace(cfg.quantile_tail, 1.0 - cfg.quantile_tail, cfg.n_states)
    grids = []
    for t in range(ao.shape[0]):
        # Pooled counts locate the shared-state grid when several observations
        # address a common latent clone size. This is a proposal grid only.
        a, d = float(np.sum(ao[t])), float(np.sum(dp[t]))
        p = betaincinv(a + 1, d - a + 1, q)
        p = np.clip(p, 1e-12, 0.5 - 1e-9)
        if p[-1] >= 0.5 - 1e-9:
            raise ValueError("VAF grid approaches 0.5; model assumption invalid")
        x = 2 * residual_cells[t] * p / (1 - 2 * p)
        # No ceil(): repeated integer clone sizes invalidate naive trapezoids.
        x = np.maximum(x, cfg.initial_x_min)
        if not np.all(np.diff(x) > 0):
            raise ValueError("Non-monotone state grid; try lower quantile_tail")
        grids.append(x)
    return np.stack(grids)


def _binom_logpmf(a, d, p):
    # Broadcasting a/d against the last axis of p.
    a, d = np.asarray(a, float), np.asarray(d, float)
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return (gammaln(d + 1) - gammaln(a + 1) - gammaln(d - a + 1)
            + a * np.log(p) + (d - a) * np.log1p(-p))


def _nb_logpmf_continuous(x_new, x_old, dt, s, lamb):
    """Continuous extension of NB count PMF on clone-size quadrature grid.

    The exact underlying BD process is discrete. This smooth approximation
    follows the original paper's use of integrating NB PMF over states; for
    small clones a discrete grid/sum is preferable.
    Returns shape (next_state, previous_state).
    """
    e = np.exp(dt * s)
    mu = x_old * e
    var = x_old * (2 * lamb + s) * e * np.expm1(dt * s) / s
    # NB(mu, var) exists only when var > mu. For short intervals it can fail.
    if np.any(var <= mu):
        raise ValueError("Birth-death NB approximation has variance <= mean; "
                         "consider a smaller time step or an exact BD transition")
    r = mu**2 / (var - mu)
    p = mu / var  # scipy's NB success probability (original paper prints 1-p)
    k = x_new[:, None]
    return (gammaln(k + r[None, :]) - gammaln(r[None, :])
            - gammaln(k + 1) + r[None, :] * np.log(p)[None, :]
            + k * np.log1p(-p)[None, :])


def _exact_bd_logpmf_integer(x_new, x_old, dt, s, lamb):
    """Exact linear birth-death transition for integer populations.

    One ancestor gives zero offspring with probability p0, or a positive
    geometric number of offspring. For n founders, mix over the binomial
    number of surviving lineages, then sum negative-binomial counts.
    Intended only for small x because the sum is O(n * states^2).
    """
    b, d = lamb + s, lamb
    delta = b - d
    loss = -np.expm1(-delta * dt)
    denom = b - d * np.exp(-delta * dt)
    p0 = d * loss / denom
    q = b * loss / denom
    q = np.clip(q, 0, 1 - 1e-15)
    old = np.rint(x_old).astype(int)
    new = np.rint(x_new).astype(int)
    result = np.full((len(new), len(old)), -np.inf)
    for col, n in enumerate(old):
        if n == 0:
            result[new == 0, col] = 0.0
            continue
        for row, k in enumerate(new):
            if k == 0:
                result[row, col] = n * np.log(p0) if p0 > 0 else -np.inf
            else:
                js = np.arange(1, min(n, k) + 1)
                terms = binom.logpmf(js, n, 1-p0) + nbinom.logpmf(k-js, js, 1-q)
                result[row, col] = logsumexp(terms)
    return result


def _transition_logpmf(x_new, x_old, dt, s, cfg):
    return _nb_logpmf_continuous(x_new, x_old, dt, s, cfg.lamb)


if _JAX_AVAILABLE:
    @jax.jit
    def _jax_forward_batch(x, em, times, s_vec, log_w, log_initial, lamb):
        """Batched scaled log-forward HMM, varying only the fitness parameter."""
        def single_s(s):
            alpha = log_initial + em[0] + log_w[0]
            scale = jspecial.logsumexp(alpha)
            alpha = alpha - scale
            accumulated = scale
            for t in range(1, x.shape[0]):
                dt = times[t] - times[t-1]
                exp_term = jnp.exp(dt * s)
                mu = x[t-1] * exp_term
                var = x[t-1] * (2 * lamb + s) * exp_term * jnp.expm1(dt*s) / s
                k = x[t][:,None]
                r = mu**2 / (var-mu)
                pp = mu/var
                log_t = (jspecial.gammaln(k+r[None,:])
                         -jspecial.gammaln(r[None,:])
                         -jspecial.gammaln(k+1)
                         +r[None,:]*jnp.log(pp)[None,:]
                         +k*jnp.log1p(-pp)[None,:])
                nxt = em[t] + jspecial.logsumexp(log_t + alpha[None,:],axis=1) + log_w[t]
                z = jspecial.logsumexp(nxt)
                alpha = nxt-z
                accumulated = accumulated+z
            return accumulated
        return jax.vmap(single_s)(s_vec)


def _evaluate_fitness_grid(x, emission, times, sgrid, cfg):
    if cfg.backend == "numpy":
        return np.array([_forward_loglike(x, emission, times, s, cfg) for s in sgrid])
    xj = jnp.asarray(x, dtype=jnp.float64)
    ej = jnp.asarray(emission, dtype=jnp.float64)
    w = jnp.asarray(np.stack([_quad_weights(v) for v in x]),dtype=jnp.float64)
    lo, hi = cfg.initial_x_min, cfg.initial_x_max
    prior = -np.log(x[0])-np.log(np.log(hi/lo))
    prior = np.where((x[0]>=lo)&(x[0]<=hi), prior, -np.inf)
    return np.asarray(_jax_forward_batch(xj,ej,jnp.asarray(times),jnp.asarray(sgrid),jnp.log(w),jnp.asarray(prior),cfg.lamb))


def _forward_loglike(x, emission, times, s, cfg):
    """Stable, normalized forward recursion with explicit x-quadrature weights."""
    # Prior is global and identical in form across candidate models. It is NOT
    # renormalized on the observation-adapted grid (which would be empirical Bayes).
    lower, upper = cfg.initial_x_min, cfg.initial_x_max
    log_prior = -np.log(x[0]) - np.log(np.log(upper / lower))
    log_prior = np.where((x[0] >= lower) & (x[0] <= upper), log_prior, -np.inf)
    log_w = np.log(_quad_weights(x[0]))
    alpha = log_prior + emission[0] + log_w
    scale = logsumexp(alpha)
    if not np.isfinite(scale):
        return -np.inf
    alpha -= scale
    evidence = scale
    for t in range(1, len(times)):
        log_t = _transition_logpmf(x[t], x[t - 1], times[t] - times[t - 1], s, cfg)
        # Previous alpha already contains quadrature weights.
        new_alpha = emission[t] + logsumexp(log_t + alpha[None, :], axis=1)
        new_alpha += np.log(_quad_weights(x[t]))
        scale = logsumexp(new_alpha)
        if not np.isfinite(scale):
            return -np.inf
        alpha = new_alpha - scale
        evidence += scale
    return float(evidence)


def _clone_loglikelihoods(cs, ao, dp, times, cfg):
    cfg.validate()
    deterministic, total = compute_deterministic_size(cs, ao, dp, N_w=cfg.N_w)
    sgrid = np.linspace(cfg.min_s, cfg.max_s, cfg.s_resolution)
    out = np.empty((len(sgrid), len(cs)), dtype=float)
    if cfg.mode == "shared_state":
        for i, block in enumerate(cs):
            # Shared state contributes once to total cells. The deterministic
            # denominator uses the leading mutation for the block.
            leader = max(block, key=lambda j: float(np.sum(ao[:, j] / dp[:, j])))
            residual = total - deterministic[:, leader]
            if np.any(residual <= 0):
                raise ValueError("Non-positive residual population")
            x = _state_grid(ao[:, block], dp[:, block], residual, cfg)
            p = x / (2 * (residual[:, None] + x))
            emission = np.zeros_like(x)
            for j in block:
                emission += _binom_logpmf(ao[:, j, None], dp[:, j, None], p)
            out[:, i] = _evaluate_fitness_grid(x, emission, times, sgrid, cfg)
    else:
        # Same-fitness approximation: separate mutation-specific HMMs,
        # joint clone likelihood = product of their likelihoods at common s.
        for i, block in enumerate(cs):
            for j in block:
                residual = total - deterministic[:, j]
                if np.any(residual <= 0):
                    raise ValueError("Non-positive residual population")
                x = _state_grid(ao[:, [j]], dp[:, [j]], residual, cfg)
                p = x / (2 * (residual[:, None] + x))
                emission = _binom_logpmf(ao[:, j, None], dp[:, j, None], p)
                val = _evaluate_fitness_grid(x, emission, times, sgrid, cfg)
                if j == block[0]:
                    out[:, i] = val
                else:
                    out[:, i] += val
    return out, sgrid


def _logtrapzexp(y, x, axis=0):
    # Integrate nonnegative likelihood over uniformly or nonuniformly spaced s.
    x = np.asarray(x)
    w = _quad_weights(x)
    shape = [1] * np.asarray(y).ndim
    shape[axis] = len(w)
    return logsumexp(y + np.log(w).reshape(shape), axis=axis)


def compute_model_likelihood(output, cs, s_range, *, log_input=False,
                             return_log=False):
    """Integrate each clone's fitness likelihood under a uniform s prior."""
    arr = np.asarray(output, dtype=float)
    if arr.shape != (len(s_range), len(cs)):
        raise ValueError("output must be (n_fitness_points, n_clones)")
    log_arr = arr if log_input else np.where(arr > 0, np.log(np.maximum(arr, 1e-300)), -np.inf)
    log_clone = _logtrapzexp(log_arr, s_range, axis=0) - np.log(s_range[-1] - s_range[0])
    log_evidence = float(np.sum(log_clone))
    return log_evidence if return_log else float(np.exp(log_evidence))


def _fit_all(part, cfg, disable_progressbar=False):
    ao, dp, times = _reads(part)
    cs_list = find_valid_clonal_structures(part, cfg.pearson_distance_threshold,
                                            cfg.filter_invalid)
    if cfg.must_link:
        n_mut = ao.shape[1]
        for group in cfg.must_link:
            if any(j >= n_mut for j in group):
                raise ValueError("must_link references a nonexistent mutation index")
        cs_list = [cs for cs in cs_list if all(
            any(set(group).issubset(set(block)) for block in cs)
            for group in cfg.must_link
        )]
    if not cs_list:
        raise ValueError("No candidate clonal structures satisfy the filters and must_link constraints")
    if len(cs_list) > cfg.max_structures:
        if cfg.must_link:
            raise ValueError("Too many allowed structures with must_link: raise max_structures; independent fallback would violate constraints")
        warnings.warn("Too many structures; falling back to all-independent model", RuntimeWarning)
        part.uns["warning"] = "Too many possible structures; independent fallback"
        cs_list = [[[j] for j in range(ao.shape[1])]]
    else:
        part.uns["warning"] = None
    outcomes = []
    for cs in cs_list:
        loglikes, sgrid = _clone_loglikelihoods(cs, ao, dp, times, cfg)
        logscore = compute_model_likelihood(loglikes, cs, sgrid,
                                            log_input=True, return_log=True)
        outcomes.append((cs, logscore))
    outcomes.sort(key=lambda t: t[1] - cfg.clone_penalty * (len(t[0]) - 1), reverse=True)
    # Rank by evidence times structure prior; report raw likelihoods separately.
    # To retain the old model_dict indexing / probability interface, exponentiate
    # for presentation ONLY. Use log_model_dict for ranking / scientific use.
    part.uns["model_dict"] = {
        f"model_{i}": (cs, float(np.exp(score))) for i, (cs, score) in enumerate(outcomes)
    }
    part.uns["log_model_dict"] = {
        f"model_{i}": (cs, float(score)) for i, (cs, score) in enumerate(outcomes)
    }
    log_scores = np.array([score for _, score in outcomes])
    log_priors = np.array([-cfg.clone_penalty * (len(cs) - 1) for cs, _ in outcomes])
    probs = np.exp(log_scores + log_priors - logsumexp(log_scores + log_priors))
    part.uns["structure_posterior"] = {
        f"model_{i}": float(probs[i]) for i in range(len(outcomes))
    }
    part.uns["inference_config"] = vars(cfg).copy()
    part.uns["log_model_prior_unnormalized"] = {f"model_{i}": float(v) for i,v in enumerate(log_priors)}
    return part


def compute_clonal_models_prob_vec(part, s_resolution=50, min_s=0.01,
                                   max_s=1, filter_invalid=True,
                                   disable_progressbar=False, *,
                                   mode="shared_state", n_states=256,
                                   **kwargs):
    """Original pipeline entry point with optional new parameters.

    Example: compute_clonal_models_prob_vec(part, mode='shared_state', n_states=512, must_link=((0,1),))
    """
    cfg = HMMConfig(mode=mode, n_states=n_states, s_resolution=s_resolution,
                    min_s=min_s, max_s=max_s, filter_invalid=filter_invalid,
                    **kwargs).validate()
    return _fit_all(part, cfg, disable_progressbar)


def refine_optimal_model_posterior_vec(part, s_resolution=100):
    """Recompute the winning structure's fitness posterior at finer resolution."""
    if "log_model_dict" not in part.uns:
        raise ValueError("Run compute_clonal_models_prob_vec first")
    cfg = HMMConfig(**part.uns["inference_config"])
    cfg = replace(cfg, s_resolution=s_resolution).validate()
    cs = next(iter(part.uns["log_model_dict"].values()))[0]
    ao, dp, times = _reads(part)
    loglikes, sgrid = _clone_loglikelihoods(cs, ao, dp, times, cfg)
    # The posterior is a *density* normalized by integral over s.
    log_norm = _logtrapzexp(loglikes, sgrid, axis=0)
    density = np.exp(loglikes - log_norm[None, :])
    mutation_structure = [list(part.obs.iloc[block].index) for block in cs]
    part.uns["optimal_model"] = {
        "clonal_structure": cs,
        "mutation_structure": mutation_structure,
        "posterior": density,
        "log_likelihood": loglikes,
        "s_range": sgrid,
        "mode": cfg.mode,
    }
    fitness, lo, hi, ids, structures = [], [], [], [], []
    for j in range(ao.shape[1]):
        i = next(i for i, block in enumerate(cs) if j in block)
        posterior = density[:, i]
        weights = _quad_weights(sgrid)
        masses = posterior * weights
        masses /= masses.sum()
        cdf = np.cumsum(masses)
        fitness.append(float(sgrid[np.argmax(posterior)]))
        lo.append(float(np.interp(0.05, cdf, sgrid)))
        hi.append(float(np.interp(0.95, cdf, sgrid)))
        ids.append(i)
        structures.append(mutation_structure[i])
    part.obs["fitness"] = fitness
    part.obs["fitness_5"] = lo
    part.obs["fitness_95"] = hi
    part.obs["clonal_index"] = ids
    # Object-dtype avoids dataframe broadcast for list-valued elements.
    values = np.empty(len(structures), dtype=object)
    values[:] = structures
    part.obs["clonal_structure"] = values
    return part


def compute_clonal_models_prob(part, s_resolution=50, **kwargs):
    return compute_clonal_models_prob_vec(part, s_resolution=s_resolution, **kwargs)


def single_cs_posterior(part, cs, s_resolution=100, *, mode="shared_state", **kwargs):
    ao, dp, times = _reads(part)
    cfg = HMMConfig(mode=mode, s_resolution=s_resolution, **kwargs).validate()
    loglikes, sgrid = _clone_loglikelihoods(cs, ao, dp, times, cfg)
    return np.exp(loglikes), sgrid



def check_model_convergence(part, *, mode="shared_state", state_resolutions=(128,256,512),
                            fitness_resolutions=(50,100), logbf_tolerance=0.1,
                            backend="numpy", **kwargs):
    """Re-run complete structure comparison on increasing state and fitness grids.

    Returns records and stability flag; never silently declares convergence.
    For more than two partitions compare the top-two log-evidence margin.
    """
    import copy
    records = []
    for n in state_resolutions:
        for ns in fitness_resolutions:
            candidate = copy.deepcopy(part)
            fit = compute_clonal_models_prob_vec(candidate, mode=mode, n_states=int(n),
                 s_resolution=int(ns), backend=backend, disable_progressbar=True, **kwargs)
            ordered = list(fit.uns["log_model_dict"].values())
            winner = str(ordered[0][0])
            gap = float(ordered[0][1] - ordered[1][1]) if len(ordered)>1 else np.inf
            records.append(dict(n_states=int(n), s_resolution=int(ns),
                                winning_structure=winner, top_two_log_gap=gap,
                                log_evidence={str(cs):score for cs,score in ordered}))
    latest = records[-1]
    previous = records[-2] if len(records)>1 else None
    stable = bool(previous is not None and latest["winning_structure"] == previous["winning_structure"]
                  and abs(latest["top_two_log_gap"]-previous["top_two_log_gap"])<logbf_tolerance)
    return {"runs": records, "last_two_stable": stable,
            "note": "Last-two-grid agreement is a diagnostic, not a convergence proof."}

def plot_optimal_model(part):
    import matplotlib.pyplot as plt
    model = part.uns["optimal_model"]
    for i, block in enumerate(model["clonal_structure"]):
        label = "\n".join(str(part.obs.iloc[j].get("p_key", part.obs.index[j])) for j in block)
        y = np.asarray(model["posterior"][:, i])
        plt.plot(model["s_range"], y / y.max(), label=label)
    plt.xlabel("Fitness")
    plt.ylabel("Normalised likelihood")
    plt.legend()
    return plt.gca()


__all__ = ["HMMConfig", "partition", "compute_invalid_combinations",
           "find_valid_clonal_structures", "compute_deterministic_size",
           "compute_model_likelihood", "compute_clonal_models_prob_vec",
           "refine_optimal_model_posterior_vec", "compute_clonal_models_prob",
           "single_cs_posterior", "plot_optimal_model", "check_model_convergence"]
