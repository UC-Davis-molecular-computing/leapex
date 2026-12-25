"""Checks for tube_ab.py.

1. strip_count, exit_probability and the first-exit distribution against brute-force enumeration
   of all arrangements, for small sizes.
2. Exactness: x_A at time t_end from many simulations against the exact distribution. For
   A <-> B with rate constants 1 each molecule flips independently, so x_A(t) is
   Binomial(a0, p) + Binomial(N - a0, q) with p = (1 + e^(-2t))/2, q = (1 - e^(-2t))/2.
"""

from __future__ import annotations

import itertools
import math
import sys

import numpy as np
from scipy import stats

import tube_ab
from tube_ab import Counter, Stats, exit_probability, exited_by, first_exit_given_exit, lcomb, simulate, strip_count


def brute(n, u, a, b):
    """Over all arrangements: count staying, and count first exits by (step, side)."""
    stay = 0
    first = {}
    total = 0
    for ups in itertools.combinations(range(n), u):
        upset = set(ups)
        x = 0
        total += 1
        for i in range(n):
            x += 1 if i in upset else -1
            if x > a or x < -b:
                first[(i + 1, 1 if x > a else -1)] = first.get((i + 1, 1 if x > a else -1), 0) + 1
                break
        else:
            stay += 1
    return total, stay, first


def check_counting():
    ctr = Counter()
    worst = 0.0
    for n in range(0, 13):
        for u in range(0, n + 1):
            for a in range(0, 4):
                for b in range(0, 4):
                    total, stay, first = brute(n, u, a, b)
                    pe = exit_probability(n, u, a, b, ctr)
                    worst = max(worst, abs(pe - (1 - stay / total)))
                    # exited_by(m) against the cumulative first-exit counts
                    for m in range(1, n + 1):
                        cum = sum(c for (i, _), c in first.items() if i <= m) / total
                        worst = max(worst, abs(exited_by(m, n, u, a, b, ctr) - cum))
                    # strip_count with an endpoint inside the strip
                    if -b <= 2 * u - n <= a:
                        got = strip_count(n, u, a, b, lcomb(n, u), ctr)
                        worst = max(worst, abs(got - stay / total))
    print(f"counting: worst abs error over all small cases = {worst:.2e}")
    assert worst < 1e-9


def check_halving(draws=20000):
    """first_exit_given_exit against brute-force first-exit frequencies (BASE lowered so that the
    halving recursion, not the direct sampler, does the work)."""
    rng = np.random.default_rng(99)
    ctr = Counter()
    old = tube_ab.BASE
    tube_ab.BASE = 1
    pvals = []
    for n, u, a, b in [(12, 6, 2, 2), (13, 5, 1, 3), (12, 9, 3, 0), (11, 4, 2, 2), (10, 5, 1, 1)]:
        total, stay, first = brute(n, u, a, b)
        keys = sorted(first)
        probs = np.array([first[k] for k in keys], dtype=float)
        probs /= probs.sum()
        got = [first_exit_given_exit(n, u, a, b, ctr, rng) for _ in range(draws)]
        obs = np.array([sum(1 for g in got if g == k) for k in keys])
        assert sum(obs) == draws, "sampler returned an impossible (step, side)"
        chi2, p = stats.chisquare(obs, probs * draws)
        print(f"halving n={n} u={u} strip=[-{b},{a}]: chi2 = {chi2:.1f} on {len(keys) - 1} df, p = {p:.3f}")
        pvals.append(p)
    tube_ab.BASE = old
    return pvals


def exact_pmf(a0, N, t):
    p = (1 + math.exp(-2 * t)) / 2
    q = (1 - math.exp(-2 * t)) / 2
    pa = stats.binom.pmf(np.arange(a0 + 1), a0, p)
    pb = stats.binom.pmf(np.arange(N - a0 + 1), N - a0, q)
    return np.convolve(pa, pb)  # index = x_A


def chi_square(samples, pmf, label):
    counts = np.bincount(samples, minlength=len(pmf))
    exp = pmf * len(samples)
    # pool cells with small expectation into neighbours
    obs_p, exp_p = [], []
    o = e = 0.0
    for oc, ec in zip(counts, exp):
        o += oc
        e += ec
        if e >= 20:
            obs_p.append(o)
            exp_p.append(e)
            o = e = 0.0
    obs_p[-1] += o
    exp_p[-1] += e
    chi2, pval = stats.chisquare(obs_p, exp_p)
    print(f"{label}: chi2 = {chi2:.1f} on {len(obs_p) - 1} df, p = {pval:.3f}")
    return pval


def check_exactness(runs):
    rng = np.random.default_rng(12345)
    pvals = []
    cases = [
        # (label, N, a0, t_end, choose)
        ("w=1, T=0.05", 40, 30, 0.5, lambda a, N: (1, 0.05)),
        ("w=2, T=0.2", 40, 30, 0.5, lambda a, N: (2, 0.2)),
        ("w=4, T=0.1", 40, 30, 0.5, lambda a, N: (4, 0.1)),
        ("w=3, T=1 (horizon never binds)", 40, 10, 0.5, lambda a, N: (3, 1.0)),
        ("w=0 (Gillespie steps)", 20, 15, 0.3, lambda a, N: (0, 0.1)),
        ("w=6, T=0.01 (short batches)", 60, 55, 0.4, lambda a, N: (6, 0.01)),
    ]
    for label, N, a0, t_end, choose in cases:
        st = Stats()
        samples = np.array([simulate(a0, N, t_end, choose, rng, st) for _ in range(runs)])
        pvals.append(chi_square(samples, exact_pmf(a0, N, t_end), label))
        print(
            f"    batches/run {st.batches / runs:.1f}, ended by horizon {st.ended_by_horizon}, "
            f"leftover {st.ended_by_leftover}, exit {st.ended_by_exit}"
        )
    return pvals


if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
    check_counting()
    pvals = check_halving()
    for fe in (tube_ab.first_exit_fast, tube_ab.first_exit):
        print(f"--- exactness with {fe.__name__}")
        tube_ab.FIRST_EXIT = fe
        pvals += check_exactness(runs)
    print("smallest p-value:", min(pvals))
