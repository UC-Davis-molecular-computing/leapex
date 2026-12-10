"""Histogram of leapex vs rebop (exact Gillespie) on dimerization, writing images/leapex_vs_rebop.{png,svg}.

    python scripts/make_rebop_histogram.py [--resample]

Simulates the dimerization CRN 2M <-> D (both rate constants 1, volume n) from #M = n to time 0.5, many
times with each simulator, and plots the empirical distribution of #D from each, side by side, together
with the exact distribution from the chemical master equation (a matrix exponential on the n/2 + 1 states).
n = 1000 so that leapex takes batches (at n = 100 it only takes direct Gillespie steps).

The sampled counts are cached in images/leapex_vs_rebop_counts.json (rebop takes a few minutes for
10^5 runs); the figure is redrawn from the cache unless --resample is given.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm
from scipy.stats import chi2_contingency

N, T_END, TRIALS = 1000, 0.5, 10**5
ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "images"
CACHE = IMAGES / "leapex_vs_rebop_counts.json"
BLUE, ORANGE = "#0072B2", "#E69F00"  # Okabe-Ito


def sample_leapex() -> np.ndarray:
    from leapex import Simulation, species

    m, d = species("M D")
    sim = Simulation({m: N}, [(2 * m | d).k(1).r(1)], seed=1)
    return np.asarray(sim.sample_future_configuration(T_END, num_samples=TRIALS)["D"], dtype=int)


def sample_rebop() -> np.ndarray:
    import rebop

    # rebop's propensity for 2M -> D is k #M (#M - 1), so k = 1/n matches leapex's volume n
    crn = rebop.Gillespie()
    crn.add_reaction(1 / N, ["M", "M"], ["D"])
    crn.add_reaction(1, ["D"], ["M", "M"])
    return np.array([int(crn.run({"M": N}, T_END, 1, rng=i)["D"].values[-1]) for i in range(TRIALS)])


def exact_distribution() -> np.ndarray:
    """Distribution of #D at T_END: states D = 0..N/2 with M = N - 2D."""
    S = N // 2 + 1
    Q = np.zeros((S, S))
    for D in range(S):
        M = N - 2 * D
        if D < S - 1:
            Q[D, D + 1] = M * (M - 1) / N
        if D > 0:
            Q[D, D - 1] = D
        Q[D, D] = -Q[D].sum()
    return expm(Q * T_END)[0]


def main() -> None:
    if "--resample" in sys.argv or not CACHE.exists():
        counts = {"leapex": sample_leapex().tolist(), "rebop": sample_rebop().tolist()}
        CACHE.write_text(json.dumps({k: np.bincount(v, minlength=N // 2 + 1).tolist() for k, v in counts.items()}))
    hist = {k: np.array(v) for k, v in json.loads(CACHE.read_text()).items()}
    exact = exact_distribution()

    # chi-square test of homogeneity (do the two samples come from the same distribution?),
    # merging values where either expected count is below 5
    both = np.vstack([hist["leapex"], hist["rebop"]])
    keep = both.sum(axis=0) * 0.5 >= 5
    table = np.hstack([both[:, keep], both[:, ~keep].sum(axis=1, keepdims=True)])
    p = chi2_contingency(table).pvalue
    print(f"chi-square test, leapex vs rebop: p = {p:.3f}")

    values = np.arange(N // 2 + 1)
    lo, hi = np.flatnonzero(exact * TRIALS >= 20)[[0, -1]]
    lo, hi = lo - 2, hi + 2
    w = 0.4
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(values - w / 2, hist["leapex"] / TRIALS, w, color=BLUE, label=f"leapex ({TRIALS:,} runs)")
    ax.bar(values + w / 2, hist["rebop"] / TRIALS, w, color=ORANGE, label=f"rebop, exact Gillespie ({TRIALS:,} runs)")
    ax.plot(values, exact, color="#1F2328", lw=1.2, label="exact (master equation)")
    ax.set_xlim(lo, hi)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(f"#D at time {T_END}")
    ax.set_ylabel("probability")
    ax.set_title(rf"Dimerization $2M \rightleftarrows D$ from #M = {N}:  chi-square test, leapex vs rebop, $p = {p:.2f}$",
                 fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(IMAGES / f"leapex_vs_rebop.{ext}", dpi=200)
    print(f"wrote {IMAGES / 'leapex_vs_rebop.png'} and .svg")


if __name__ == "__main__":
    main()
