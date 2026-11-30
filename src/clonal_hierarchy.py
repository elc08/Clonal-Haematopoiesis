"""Candidate-tree generation, inexpensive read-count screening, and experimental
joint birth-death particle-HMM scoring for longitudinal mutation data.

This module leaves the published clonal_inference.py untouched.

MODEL ASSUMPTIONS: heterozygous diploid variants; mutually exclusive *genotypes*
with mutations inherited along ancestry; no new mutation acquisitions during
observation; genotype-specific independent birth/death after baseline; fixed
wild-type cell count. The stochastic scorer is a particle approximation, NOT
an exact ancestry-aware birth-death HMM or a validated tree caller.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product
from math import log
from typing import Optional
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp, xlogy


@dataclass(frozen=True)
class Tree:
    groups: tuple[tuple[int, ...], ...]
    parents: tuple[int, ...]  # -1 means attached to wild-type root; otherwise group index

    def signature(self):
        return (self.groups, self.parents)

    def names(self, mutation_names=None):
        names = mutation_names or tuple(str(i) for g in self.groups for i in g)
        return [{"mutations": [names[i] for i in group],
                 "parent_group": int(self.parents[j])}
                for j, group in enumerate(self.groups)]


def partitions(items):
    if not items:
        yield ()
        return
    head, *tail = items
    for partition in partitions(tail):
        yield ((head,),) + partition
        for i in range(len(partition)):
            output = list(partition)
            output[i] = tuple(sorted((head,) + output[i]))
            yield tuple(sorted(output))


def valid_forest(parents):
    for i in range(len(parents)):
        seen = set()
        node = i
        while node != -1:
            if node in seen:
                return False
            seen.add(node)
            node = parents[node]
    return True


def enumerate_trees(n_mutations: int):
    if not 1 <= n_mutations <= 5:
        raise ValueError("Candidate enumeration limited to 1-5 mutations")
    trees = []
    seen = set()
    for raw in partitions(list(range(n_mutations))):
        groups = tuple(sorted(raw))
        k = len(groups)
        for parents in product(range(-1, k), repeat=k):
            if any(p == j for j, p in enumerate(parents)) or not valid_forest(parents):
                continue
            tree = Tree(groups, parents)
            if tree.signature() not in seen:
                seen.add(tree.signature())
                trees.append(tree)
    return trees


def carrier_matrix(tree: Tree):
    """C[mutation, genotype] = 1 if genotype node carries mutation."""
    n = sum(map(len, tree.groups))
    k = len(tree.groups)
    C = np.zeros((n, k), dtype=float)
    for j in range(k):
        node = j
        while node != -1:
            C[list(tree.groups[node]), j] = 1.
            node = tree.parents[node]
    return C


def observations(part):
    # Original AnnData: rows mutations, columns timepoints.
    AO = np.asarray(part.layers['AO'], dtype=float)
    DP = np.asarray(part.layers['DP'], dtype=float)
    times = np.asarray(part.var.time_points, dtype=float)
    if AO.shape != DP.shape or AO.ndim != 2 or AO.shape[1] != len(times):
        raise ValueError("AO, DP and time_points shapes incompatible")
    if np.any(AO < 0) or np.any(DP <= 0) or np.any(AO > DP):
        raise ValueError("Invalid read counts/depths")
    if np.any(np.diff(times) <= 0):
        raise ValueError("Time points must be strictly increasing")
    return AO, DP, times


def _per_time_fit(C, a, d):
    """Constrained binomial MLE of exclusive genotype fractions."""
    k = C.shape[1]
    observed = np.clip(a / d, 1e-7, .499999)
    f0 = np.maximum(np.linalg.lstsq(C / 2, observed, rcond=None)[0], 1e-6)
    f0 *= min(1., .95 / max(float(f0.sum()), 1e-9))

    def fun(f):
        p = np.clip((C @ f) / 2, 1e-10, 1 - 1e-10)
        return -float(np.sum(xlogy(a, p) + xlogy(d-a, 1-p)))

    def grad(f):
        p = np.clip((C @ f) / 2, 1e-10, 1 - 1e-10)
        return -.5 * (C.T @ (a / p - (d-a)/(1-p)))

    opt = minimize(fun, f0, jac=grad, bounds=[(0, 1)]*k,
                   constraints=[{'type':'ineq', 'fun':lambda f: 1-f.sum(),
                                 'jac':lambda f: -np.ones_like(f)}],
                   method='SLSQP', options={'maxiter':100,'ftol':1e-8})
    # Occasional SLSQP precision-loss warnings do not justify infeasible fits.
    if np.any(opt.x < -1e-6) or opt.x.sum() > 1+1e-6:
        raise RuntimeError('Constrained fit failed: infeasible candidate')
    return fun(np.maximum(opt.x, 0)), opt.x, opt.success


def screen_tree(tree, AO, DP):
    C = carrier_matrix(tree)
    fits = [_per_time_fit(C, AO[:, t], DP[:, t]) for t in range(AO.shape[1])]
    # Saturated model is common to all candidates; deviance is comparable.
    p_sat = np.clip(AO / DP, 1e-12, 1-1e-12)
    saturated = -np.sum(xlogy(AO, p_sat) + xlogy(DP-AO, 1-p_sat))
    return {'deviance': max(0., 2*(sum(v[0] for v in fits)-saturated)),
            'fractions': np.array([v[1] for v in fits]),
            'optimizer_ok': bool(all(v[2] for v in fits))}


def shortlist_candidates(part, max_candidates=20, deviance_window=12.0,
                         max_mutations=5):
    """Exhaustively enumerate cheaply; retain ties near best and cap shortlist.

    Note: a cap discards candidate mass and therefore invalidates global posterior
    normalization. Screening is unconstrained across time and must NOT be treated
    as a Bayes factor.
    """
    AO, DP, _ = observations(part)
    if AO.shape[0] > max_mutations:
        raise ValueError('Participant exceeds max_mutations')
    results = []
    for tree in enumerate_trees(AO.shape[0]):
        fit = screen_tree(tree, AO, DP)
        results.append({'tree':tree, **fit})
    results.sort(key=lambda r:r['deviance'])
    eligible = [r for r in results if r['deviance'] <= results[0]['deviance'] + deviance_window]
    return {'shortlist':eligible[:max_candidates], 'n_generated':len(results),
            'n_in_window':len(eligible), 'n_discarded':len(results)-min(max_candidates,len(eligible)),
            'best_deviance':results[0]['deviance'],
            'cutoff_truncated':len(eligible)>max_candidates}


def _log_binom(a, d, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.sum(gammaln(d+1)-gammaln(a+1)-gammaln(d-a+1)
                  + xlogy(a,p)+xlogy(d-a,1-p), axis=-1)


def _systematic_resample(weights, rng):
    n = len(weights)
    u = (rng.random() + np.arange(n)) / n
    return np.searchsorted(np.cumsum(weights), u)


def particle_hmm_log_evidence(tree, AO, DP, times, *,
                              n_particles=4000, seed=1, n_wild=100000.,
                              s_min=.01, s_max=.5, lambda_bd=1.3,
                              x_min=1., x_max=100000.,
                              resample_ess_fraction=.5):
    """Joint genotype particle filter; rough *prior-predictive* evidence estimate.

    Common priors across structures: each exclusive genotype gets independent
    log-uniform initial abundance and uniform net fitness. This choice materially
    affects model Bayes factors. No mutations emerge during observed follow-up.
    Returns diagnostics; do NOT interpret evidence without replication, ESS and
    prior-sensitivity checks.
    """
    rng = np.random.default_rng(seed)
    C = carrier_matrix(tree)
    n = int(n_particles)
    k = C.shape[1]
    s = rng.uniform(s_min, s_max, size=(n, k))
    x = np.exp(rng.uniform(np.log(x_min), np.log(x_max), size=(n,k)))

    def emissions(xcur, t):
        total = n_wild + np.sum(xcur, axis=1)
        vaf = (xcur @ C.T) / (2*total[:, None])
        return _log_binom(AO[:,t][None,:], DP[:,t][None,:], vaf)

    logweights = np.full(n, -np.log(n))
    incremental = []
    ess_trace = []
    logZ = 0.
    for t in range(AO.shape[1]):
        if t > 0:
            dt = times[t]-times[t-1]
            expst = np.exp(np.clip(s*dt, -100, 100))
            mu = x * expst
            variance = x*(2*lambda_bd+s)*expst*np.expm1(s*dt)/s
            # NB is defined only for variance > mean; use exact conditional
            # parameterization of the original moment-matched approximation.
            valid = (variance > mu) | (x == 0)
            if not np.all(valid):
                raise ValueError('Invalid NB moments; adjust priors or dt')
            shape = np.where(x > 0, mu*mu/np.maximum(variance-mu, 1e-300), 1.)
            prob = np.where(x > 0, mu/np.maximum(variance, 1e-300), 1.)
            x = rng.negative_binomial(shape, prob).astype(float)
        tmp = logweights + emissions(x,t)
        inc = logsumexp(tmp)
        if not np.isfinite(inc):
            raise RuntimeError('All particles collapsed; raise particle count/change priors')
        logZ += inc
        logweights = tmp - inc
        w = np.exp(logweights)
        ess = 1/np.sum(w*w)
        ess_trace.append(float(ess))
        incremental.append(float(inc))
        if t < AO.shape[1]-1 and ess < resample_ess_fraction*n:
            indices = _systematic_resample(w, rng)
            x, s = x[indices], s[indices]
            logweights.fill(-np.log(n))
    return {'log_evidence':float(logZ), 'ess':ess_trace,
            'log_increments':incremental, 'n_particles':n,
            'seed':seed, 'n_genotypes':k}


def compare_shortlist(part, *, max_candidates=20,
                      deviance_window=12, n_particles=4000,
                      seeds=(1,2,3), **particle_kwargs):
    """Screen then score; results are EXPERIMENTAL, not calibrated calls."""
    AO, DP, times = observations(part)
    screen = shortlist_candidates(part, max_candidates=max_candidates,
                                  deviance_window=deviance_window)
    out=[]
    for candidate in screen['shortlist']:
        runs=[particle_hmm_log_evidence(candidate['tree'], AO, DP, times,
                                        n_particles=n_particles, seed=seed,
                                        **particle_kwargs) for seed in seeds]
        logs=np.array([r['log_evidence'] for r in runs])
        out.append({'tree':candidate['tree'], 'deviance':candidate['deviance'],
                    'log_evidence_runs':logs.tolist(),
                    'log_evidence_mean':float(np.mean(logs)),
                    'log_evidence_sd':float(np.std(logs, ddof=1)) if len(logs)>1 else np.nan,
                    'min_ess':min(min(r['ess']) for r in runs),
                    'particle_runs':runs})
    out.sort(key=lambda r:r['log_evidence_mean'], reverse=True)
    return {'models':out, 'screening':{k:v for k,v in screen.items() if k!='shortlist'},
            'WARNING':'Experimental particle-filter evidence; do not report as calibrated hierarchy posterior.'}
