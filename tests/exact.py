"""Exact reference distributions for testing, computed independently of leapex's Rust core.

The chemical master equation (CME) of a small CRN is solved by enumerating the reachable states
(breadth-first, optionally truncated) and applying the matrix exponential of the generator.
Propensities use the falling-factorial mass-action convention with rate constants divided by
``volume ** (order - 1)``, computed here from the :class:`leapex.crn.Reaction` objects directly
(not via leapex's own export), so that a bug in either would show up as a disagreement.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from typing import Any, Hashable, Iterable, Mapping, Sequence

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
from scipy.stats import binom, chi2, poisson

from leapex.crn import Reaction, Specie, replace_reversible_rxns

State = tuple[int, ...]


def _falling(x: int, m: int) -> int:
    """Falling factorial x (x - 1) ... (x - m + 1), or 0 if x < m."""
    out = 1
    for j in range(m):
        out *= x - j
    return max(out, 0) if x >= m else 0


def reactions_as_tables(
    rxns: Iterable[Reaction], species: Sequence[Specie], volume: float
) -> list[tuple[dict[int, int], np.ndarray, float]]:
    """(reactant multiplicities, net change vector, rate c) for each irreversible reaction."""
    index = {s: i for i, s in enumerate(species)}
    tables = []
    for rxn in replace_reversible_rxns(rxns):
        reactants = Counter(index[s] for s in rxn.reactants.species)
        change = np.zeros(len(species), dtype=np.int64)
        for s in rxn.reactants.species:
            change[index[s]] -= 1
        for s in rxn.products.species:
            change[index[s]] += 1
        order = len(rxn.reactants.species)
        c = rxn.rate_constant / volume ** (order - 1)
        tables.append((dict(reactants), change, c))
    return tables


def propensity(table: tuple[dict[int, int], np.ndarray, float], x: State) -> float:
    """Mass-action propensity in state ``x`` of a reaction table from :func:`reactions_as_tables`."""
    reactants, _, c = table
    a = c
    for s, m in reactants.items():
        a *= _falling(x[s], m)
    return a


def cme_distribution(
    rxns: Iterable[Reaction],
    species: Sequence[Specie],
    init: dict[Specie, int],
    t: float,
    volume: float,
    max_count: int | None = None,
    max_states: int = 200_000,
) -> tuple[dict[State, float], float]:
    """Distribution of the configuration at time ``t`` (dict state -> probability), plus the
    probability mass that leaked out of the truncated state space (0 if not truncated).

    If ``max_count`` is given, states with any count above it are not expanded; transitions into
    them go to an absorbing "outside" state whose final mass is returned as the leak.
    """
    tables = reactions_as_tables(rxns, species, volume)
    x0: State = tuple(int(init.get(s, 0)) for s in species)
    index: dict[State, int] = {x0: 0}
    states: list[State] = [x0]
    queue = deque([x0])
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    outside = -1
    out_rates: dict[int, float] = {}
    while queue:
        x = queue.popleft()
        i = index[x]
        for table in tables:
            a = propensity(table, x)
            if a <= 0:
                continue
            y = tuple(int(v) for v in np.asarray(x) + table[1])
            if min(y) < 0:
                raise AssertionError(f"negative count reached from {x}")
            if max_count is not None and max(y) > max_count:
                out_rates[i] = out_rates.get(i, 0.0) + a
                rows.append(i)
                cols.append(i)
                vals.append(-a)
                continue
            if y not in index:
                if len(states) >= max_states:
                    raise AssertionError("state space too large")
                index[y] = len(states)
                states.append(y)
                queue.append(y)
            j = index[y]
            rows += [i, i]
            cols += [j, i]
            vals += [a, -a]
    n = len(states)
    if out_rates:
        outside = n
        for i, a in out_rates.items():
            rows.append(i)
            cols.append(outside)
            vals.append(a)
        n += 1
    q = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    p0 = np.zeros(n)
    p0[0] = 1.0
    pt = expm_multiply(q.T.tocsr() * t, p0)
    pt = np.clip(pt, 0.0, None)
    leak = float(pt[outside]) if outside >= 0 else 0.0
    dist = {states[i]: float(pt[i]) for i in range(len(states))}
    return dist, leak


def chi_square_pvalue(
    samples: Iterable[Hashable], expected: Mapping[Any, float], min_expected: float = 5.0
) -> tuple[float, int]:
    """Goodness-of-fit p-value of the samples against the exact distribution.

    * Any sampled outcome that the exact distribution does not contain (an impossible state, e.g. one
      violating a conservation law, or beyond a truncated state space whose total mass is negligible)
      gives p = 0.
    * Outcomes with expected count below ``min_expected`` are pooled into one tail bin. If that bin's
      expected count is itself at least ``min_expected`` it joins the chi-square test; otherwise it is
      tested separately with an exact Poisson upper tail (an excess of rare outcomes), and the two
      p-values are combined with a Bonferroni correction.

    Returns (p-value, number of chi-square bins).
    """
    counts = Counter(samples)
    total = sum(counts.values())
    if any(expected.get(k, 0.0) <= 0.0 for k in counts):
        return 0.0, 0
    big = {k: p for k, p in expected.items() if p * total >= min_expected}
    observed_big = [counts.get(k, 0) for k in big]
    expected_big = [p * total for p in big.values()]
    observed_small = total - sum(observed_big)
    expected_small = max(total - sum(expected_big), 0.0)
    obs = observed_big
    exp = expected_big
    p_tail = None
    if expected_small >= min_expected:
        obs = obs + [observed_small]
        exp = exp + [expected_small]
    elif observed_small > 0:
        p_tail = float(poisson.sf(observed_small - 1, max(expected_small, 1e-300)))
    df = len(obs) - 1
    p_chi = 1.0 if df <= 0 else float(chi2.sf(sum((o - e) ** 2 / e for o, e in zip(obs, exp)), df))
    if p_tail is None:
        return p_chi, len(obs)
    return min(1.0, 2.0 * min(p_chi, p_tail)), len(obs)


def binomial_pmf(n: int, p: float) -> dict[int, float]:
    """Binomial(n, p) probability mass function, omitting outcomes of probability 0."""
    pmf = binom.pmf(np.arange(n + 1), n, p)
    return {k: float(pmf[k]) for k in range(n + 1) if pmf[k] > 0}


def poisson_pmf(mean: float, cutoff: int) -> dict[int, float]:
    """Poisson(mean) probability mass function on 0, ..., ``cutoff``."""
    out = {}
    log_p = -mean
    for k in range(cutoff + 1):
        out[k] = math.exp(log_p)
        log_p += math.log(mean) - math.log(k + 1)
    return out
