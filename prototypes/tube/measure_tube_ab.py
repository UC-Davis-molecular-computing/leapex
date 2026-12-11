"""Reactions per batch of tube batches vs leapex, for A <-> B at equilibrium (x_A = x_B = N/2).

For each N, tries a grid of (kappa, c) for the tube (half-width w = kappa * sqrt(reactions per
batch), c expected leftover rings per batch) and reports the best. leapex runs with
direct_threshold=0 (batches only). Neither number is a timing: Python vs Rust times are not
comparable. Work per batch of the tube's exit check is reported as log-binomial evaluations.
"""

from __future__ import annotations

import sys

import numpy as np

from leapex import Simulation, species
from tube_ab import Stats, scaling_choice, simulate

BATCHES = 3000


def tube(N, kappa, c, seed):
    choose = scaling_choice(kappa, c)
    w, T = choose(N // 2, N)
    st = Stats()
    rng = np.random.default_rng(seed)
    simulate(N // 2, N, BATCHES * T, choose, rng, st)
    return st


def leapex_rpb(N, seed):
    a, b = species("A B")
    sim = Simulation({a: N // 2, b: N - N // 2}, [(a | b).k(1).r(1)], seed=seed, direct_threshold=0)
    t = 0.0
    # run in pieces until enough batches
    while sim.stats["batches"] < BATCHES:
        t += 50 / N**0.5
        sim.run(50 / N**0.5, 50 / N**0.5)
    s = sim.stats
    return (s["reactions"] - s["gillespie_steps"]) / s["batches"]


def main(Ns):
    print(f"{'N':>12} {'leapex r/b':>11} {'tube r/b':>9} {'ratio':>6} {'kappa':>5} {'c':>4} "
          f"{'w':>6} {'exit%':>6} {'leftover%':>9} {'horizon%':>8} {'terms/batch':>11} {'terms/rxn':>9}")
    for N in Ns:
        lp = leapex_rpb(N, 1)
        best = None
        for kappa in (0.5, 0.75, 1.0, 1.5, 2.0):
            for c in (1.0, 2.0, 3.0, 4.0, 6.0):
                st = tube(N, kappa, c, 2)
                rpb = st.reactions / st.batches
                if best is None or rpb > best[0]:
                    best = (rpb, kappa, c, st)
        rpb, kappa, c, st = best
        w, _ = scaling_choice(kappa, c)(N // 2, N)
        b = st.batches
        print(f"{N:>12.0e} {lp:>11.0f} {rpb:>9.0f} {rpb / lp:>6.2f} {kappa:>5} {c:>4} {w:>6} "
              f"{100 * st.ended_by_exit / b:>6.1f} {100 * st.ended_by_leftover / b:>9.1f} "
              f"{100 * st.ended_by_horizon / b:>8.1f} {st.counter.terms / b:>11.0f} {st.counter.terms / st.reactions:>9.4f}", flush=True)


if __name__ == "__main__":
    Ns = [int(float(x)) for x in sys.argv[1:]] or [10**4, 10**5, 10**6, 10**7, 10**8, 10**9]
    main(Ns)
