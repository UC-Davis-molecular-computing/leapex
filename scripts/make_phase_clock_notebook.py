"""Generate and execute examples/phase_clock.ipynb:

    python scripts/make_phase_clock_notebook.py [--no-execute]

The notebook simulates the leader-driven phase clock of Angluin, Aspnes & Eisenstat, measures how much of it leapex
simulates with Gillespie steps and why its batches have the length they have, checks it against rebop, and plots
the run times that benchmark/run_challenges.py measured and cached in benchmark/data/challenges/ (the notebook only
reads those files). Executing it takes a few minutes.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from notebook_tools import build_notebook  # noqa: E402

cells: list[tuple[str, str]] = []


def md(text: str) -> None:
    """Append a markdown cell to the notebook."""
    cells.append(("markdown", text.strip("\n")))


def code(text: str) -> None:
    """Append a code cell to the notebook."""
    cells.append(("code", text.strip("\n")))


md(r"""
# A leader-driven phase clock

This notebook simulates the phase clock of Angluin, Aspnes and Eisenstat,
[Fast computation by population protocols with a leader](https://cs.yale.edu/homes/aspnes/papers/fast-population-protocols-abstract.html)
(DISC 2006, Distributed Computing 2008), as a CRN. One molecule, the *leader*, and $n - 1$ *followers* each carry a
phase $i \in \{0, \dots, m-1\}$; all start in phase 0. Phase $j$ is *ahead* of phase $i$ if
$1 \le (j - i) \bmod m \le \lfloor (m-1)/2 \rfloor$. With $m = 7$ phases and every rate constant 1 (divided by the
volume $n$, as everywhere in leapex):

* $F_i + F_j \to 2F_j$ for $j$ ahead of $i$: a follower adopts a later phase (an epidemic);
* $L_i + F_j \to L_i + F_i$ for $i$ ahead of $j$: so does a follower that meets the leader;
* $L_i + F_i \to L_{i+1} + F_{i+1} + C$: the leader advances when it meets a follower in its own phase, and
  produces a molecule of $C$, which counts the advances (it is never a reactant, so it affects no propensity).

The leader waits in phase $i$ until it meets a follower in phase $i$. A new phase $i+1$ starts with one follower and
spreads in about $\ln n$ time units, and the leader, in phase $i+1$, meets one of those followers about one time unit
after most of them have it. So each phase lasts about $\ln n + 1$ time units and takes about $n$ reactions.

This CRN tests leapex on a species of count 1 that changes often: the leader is one molecule, its species changes at
every advance, and its reactions have propensity about 1, against about $n$ for the epidemic reactions.
""")

code(r"""
import time
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from leapex import Simulation, species
from leapex.crn import replace_reversible_rxns

M = 7  # phases


def ahead(j, i, m=M):
    '''Whether phase j is ahead of phase i on the circle of m phases.'''
    return 1 <= (j - i) % m <= (m - 1) // 2


def phase_clock(n, m=M):
    '''Reactions and initial configuration of the phase clock with n molecules: the leader and n - 1 followers,
    all in phase 0.'''
    fs = species(" ".join(f"F{i}" for i in range(m)))
    ls = species(" ".join(f"L{i}" for i in range(m)))
    (c,) = species("C")
    rxns = []
    for i in range(m):
        for j in range(m):
            if ahead(j, i, m):
                rxns.append((fs[i] + fs[j] >> 2 * fs[j]).k(1))  # follower adopts a later phase
                rxns.append((ls[j] + fs[i] >> ls[j] + fs[j]).k(1))  # follower adopts the leader's later phase
        rxns.append((ls[i] + fs[i] >> ls[(i + 1) % m] + fs[(i + 1) % m] + c).k(1))  # leader advances
    return rxns, {fs[0]: n - 1, ls[0]: 1}


rxns, init = phase_clock(1000)
print(f"{len(rxns)} reactions, {2 * M + 1} species")
""")

md(r"""
## A trajectory

At $n = 10^6$, the follower counts of each phase, and the leader's phase (the number of advances, mod 7):
""")

code(r"""
n = 10**6
rxns, init = phase_clock(n)
sim = Simulation(init, rxns, seed=1)
sim.run(100.0, 0.25, timer=False)
h = sim.history
fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
for i in range(M):
    ax.plot(h.index, h[f"F{i}"], label=f"$F_{i}$")
ax.set_ylabel("count")
ax.legend(ncol=M, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.13))
ax2.step(h.index, h["C"] % M, where="post", color="k")
ax2.set_ylabel("leader's phase")
ax2.set_xlabel("time")
ax2.set_yticks(range(M))
fig.tight_layout()
leader_phase = h["C"].to_numpy() % M
lag = max((leader_phase[k] - i) % M for k in range(len(h)) for i in range(M) if h[f"F{i}"].iloc[k] > 0)
print(f"{int(h['C'].iloc[-1])} advances of the leader, {sim.stats['reactions']:,} reactions; "
      f"largest number of phases by which a follower was behind the leader: {lag}")
""")

md(r"""
Most followers are in the leader's phase or the one before it; a few, which the epidemics reach last, are 2 or 3
phases behind. With 7 phases a follower 4 phases behind the leader would count as ahead of the others and pull them
back; in this run none was more than the number printed above behind it. More phases would widen that margin.

## How much does leapex simulate with Gillespie steps?

§5 of [ALGORITHM.md](../ALGORITHM.md#gillespie-steps-where-batches-would-be-short) says that leapex takes Gillespie
steps instead of batches "when even the best batch yields only a few reactions (typically because a species with a
large share of the total propensity has a small count, as $X_1$ in the troughs of the Oregonator)". In the phase
clock, the leader is such a species when every follower has the leader's phase: then only the leader's reactions can
occur. To see how often that happens, we run the simulation in intervals of 0.05 time units and read leapex's work
counters (`Simulation.stats`) after each: an interval is *in Gillespie mode* if most of its reactions were Gillespie
steps taken instead of batches (`direct_steps`).
""")

code(r"""
def profile(n, t_end=60.0, dt=0.05, seed=1):
    '''Run the phase clock with n molecules to t_end in intervals of dt. Returns one row per interval: its end time,
    reactions, Gillespie steps taken instead of batches, batches, sum of the batches' lengths N, wall-clock seconds,
    and the configuration at its end.'''
    rxns, init = phase_clock(n)
    sim = Simulation(init, rxns, seed=seed)
    prev = dict(sim.stats)
    rows, configs = [], []
    for k in range(1, round(t_end / dt) + 1):
        w = time.perf_counter()
        sim.run(dt, dt, timer=False)
        w = time.perf_counter() - w
        st = dict(sim.stats)
        d = {key: st[key] - prev[key] for key in st}
        prev = st
        rows.append({"time": k * dt, "reactions": d["reactions"], "gillespie": d["direct_steps"],
                     "batches": d["batches"], "N_sum": d["batch_length_sum"], "wall": w})
        configs.append(sim.config_array.copy())
    df = pd.DataFrame(rows)
    df["gillespie_mode"] = df["gillespie"] > df["reactions"] - df["gillespie"]
    return df, np.array(configs), sim


df, configs, sim = profile(10**6)
names = [str(s) for s in sim.state_list]
F = pd.DataFrame(configs, columns=names, index=df["time"])[[f"F{i}" for i in range(M)]]

fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for i in range(M):
    ax.semilogy(F.index, F[f"F{i}"].where(F[f"F{i}"] > 0), label=f"$F_{i}$")
ax2.semilogy(df["time"], df["reactions"].where(df["reactions"] > 0), color="k", lw=1)
for a in (ax, ax2):
    for t in df.loc[df["gillespie_mode"], "time"]:
        a.axvspan(t - 0.05, t, color="tab:red", alpha=0.25, lw=0)
ax.set_ylabel("count")
ax.legend(ncol=M, fontsize=8, loc="lower right")
ax.set_title(r"$n = 10^6$: intervals in Gillespie mode shaded")
ax2.set_ylabel("reactions per 0.05 time units")
ax2.set_xlabel("time")
fig.tight_layout()
""")

md(r"""
The shaded intervals come right after each advance of the leader: the new phase has a few followers, and the
reactions $F_i + F_{i+1} \to 2F_{i+1}$ make up most of the total propensity, so a batch could contain only a few
reactions before $F_{i+1}$ changes by a large fraction. This is the situation that the sentence above describes,
with $F_{i+1}$, not the leader, as the species of small count. During these intervals few reactions happen at all
(bottom panel), so they take a small share of the reactions and of the run time. Over several $n$:
""")

code(r"""
rows = []
for exponent in range(4, 9):
    n = 10**exponent
    d, _, s = profile(n)
    st = s.stats
    g = d["gillespie_mode"]
    rows.append({
        "n": f"10^{exponent}",
        "time in Gillespie mode": d.loc[g, "time"].count() / len(d),
        "reactions in Gillespie mode": d.loc[g, "reactions"].sum() / d["reactions"].sum(),
        "wall time in Gillespie mode": d.loc[g, "wall"].sum() / d["wall"].sum(),
        "Gillespie steps / reactions": st["direct_steps"] / st["reactions"],
        "reactions per batch": (st["reactions"] - st["direct_steps"]) / st["batches"],
        "reactions per batch / sqrt(n)": (st["reactions"] - st["direct_steps"]) / st["batches"] / np.sqrt(n),
        "wall time (s)": d["wall"].sum(),
    })
table = pd.DataFrame(rows).set_index("n")
table.style.format({c: "{:.2%}" for c in table.columns[:4]} | {"reactions per batch": "{:.0f}",
                    "reactions per batch / sqrt(n)": "{:.3f}", "wall time (s)": "{:.2f}"})
""")

md(r"""
From $n = 10^7$ on, about 7% of the simulated time is in Gillespie mode, but it contains less than $10^{-5}$ of the
reactions and less than half a percent of the run time (at $n = 10^6$: 12% of the time, 0.06% of the reactions and
about 2% of the run time). (The wall time per interval includes the overhead of
calling `Simulation.run`, about the same for every interval, which inflates the share of the short intervals at
small $n$.) The leader, of count 1, does not by itself make batches short: while the followers are spread over two
phases with many followers each, leapex simulates in batches.

## What limits the length of the batches

Batches contain about $0.06\sqrt{n}$ reactions, against $0.17\sqrt{n}$ to $0.21\sqrt{n}$ on the stiff dimerization
and the Schlögl model of the [README](../README.md#crns-that-are-hard-for-other-methods). The length of a batch is
set by the total slack $D = \sum_r (u_r - l_r)$ between the propensity bounds over the batch's box
([ALGORITHM.md §2](../ALGORITHM.md#2-propensity-bounds-over-a-batch)), relative to the total propensity. The box
bounds each species separately: a species of count $x$ that a reaction can increase by 1 gets the upper bound
$x + h$, with $h = N - 1$. That includes the six leader species of count 0, even though only one leader species can
become nonzero during a batch, and the follower phases of count 0. Their reactions get lower bound 0 and an upper
bound of about $h$ times (count of the other reactant)$/n$. Splitting $D$ by kind of reaction, at the batches'
mean $N$ in each interval in batch mode:
""")

code(r"""
def slack_by_kind(rxns, state_list, x, N, volume):
    '''The total slack D = sum_r (u_r - l_r) over the box of ALGORITHM.md §2 around configuration x, for batch
    length N, split by kind of reaction, and the total lower bound L.'''
    index = {s: i for i, s in enumerate(state_list)}
    S = len(state_list)
    tables, d_minus, d_plus = [], np.zeros(S), np.zeros(S)
    for r in replace_reversible_rxns(rxns):
        nu = np.zeros(S)
        for s in r.reactants.species:
            nu[index[s]] -= 1
        for s in r.products.species:
            nu[index[s]] += 1
        d_minus, d_plus = np.maximum(d_minus, -nu), np.maximum(d_plus, nu)
        reactant_names = [s.name for s in r.reactants.species]
        if any(s.name == "C" for s in r.products.species):
            kind = "leader advances"
        elif any(name.startswith("L") for name in reactant_names):
            kind = "leader -> follower"
        else:
            kind = "follower epidemics"
        c = r.rate_constant / volume ** (len(reactant_names) - 1)
        tables.append(([index[s] for s in r.reactants.species], c, kind))
    h = N - 1
    lo, hi = np.maximum(0, x - h * d_minus), x + h * d_plus
    D, L = Counter(), 0.0
    for reactants, c, kind in tables:  # bimolecular, distinct reactants
        l, u = c * np.prod(lo[reactants]), c * np.prod(hi[reactants])
        D[kind] += u - l
        L += l
    return D, L


rows = []
for exponent in (6, 8):
    n = 10**exponent
    rxns, _ = phase_clock(n)
    d, configs, s = profile(n)
    total = Counter()
    for (_, row), x in zip(d.iterrows(), configs):
        if row["batches"] and not row["gillespie_mode"]:
            D, _ = slack_by_kind(rxns, s.state_list, x.astype(float), max(1, round(row["N_sum"] / row["batches"])), n)
            total.update(D)
    st = s.stats
    rows.append({"n": f"10^{exponent}"} | {k: v / sum(total.values()) for k, v in total.items()}
                | {"exceptional attempts with no reaction": st["no_reaction_attempts"] / st["exceptional_attempts"]})
pd.DataFrame(rows).set_index("n").style.format("{:.0%}")
""")

md(r"""
About 90% of the exceptional attempts execute no reaction: the slack is mostly that of reactions with a reactant of
count 0, whose true propensity is 0. The leader's reactions account for about 36% of the slack, as their numbers
predict: each follower phase $F_i$ appears in 6 epidemic reactions, 3 reactions with a leader that is ahead of it
and 1 advance of the leader, and each of these has slack about $h \cdot \#F_i / n$, so the shares are about
6 : 3 : 1.

Bounds that used the fact that there is exactly one leader (so that at most one leader species, or two if the
leader may advance, can be nonzero during a batch) would remove at most the leader's share of $D$. The controller chooses $N$ so that $N\delta \approx 1$
([ALGORITHM.md §5](../ALGORITHM.md#5-choosing-n)), and $\delta = D/U$ grows about in proportion to $N$, so $N$ is
proportional to $1/\sqrt{D/(NU)}$: removing 36% of $D$ would make batches at most $1/\sqrt{0.64} \approx 1.25$
times longer.

## Is it exact?

leapex vs rebop (an independent implementation of Gillespie's direct method) at $n = 300$ and $t = 25$ (about 5
advances of the leader), from 4000 runs each: the distribution of the number of advances (chi-square test of
homogeneity) and of the number of followers in the leader's phase (two-sample Kolmogorov-Smirnov test), with
leapex's default settings (at this $n$, Gillespie steps only), with batches only, and with batches of fixed
length 9 (frequent exceptional attempts).
""")

code(r"""
import rebop
from scipy.stats import chi2_contingency, ks_2samp

n, t_end, samples = 300, 25.0, 4000
rxns, init = phase_clock(n)
names = [f"F{i}" for i in range(M)] + [f"L{i}" for i in range(M)] + ["C"]


def summary(counts):
    '''(number of advances, followers in the leader's phase) of a configuration given as {name: count}.'''
    advances = counts.get("C", 0)
    return advances, counts.get(f"F{advances % M}", 0)


model = rebop.Gillespie()
for r in replace_reversible_rxns(rxns):
    reactants = [s.name for s in r.reactants.species]
    model.add_reaction(r.rate_constant / n ** (len(reactants) - 1), reactants, [s.name for s in r.products.species])
start = {name: 0 for name in names} | {"F0": n - 1, "L0": 1}
reference = np.array([summary({k: int(ds[k].values[-1]) for k in names})
                      for ds in (model.run(start, t_end, 1, rng=i, sparse=True) for i in range(samples))])

rows = []
for label, options in [("default", {}), ("batches only", {"direct_threshold": 0}), ("N = 9", {"batch_length": 9})]:
    sim = Simulation(init, rxns, seed=7, **options)
    out = []
    for _ in range(samples):
        sim.reset()
        sim.run(t_end, t_end, timer=False)
        out.append(summary({s.name: c for s, c in sim.config_dict.items()}))
    out = np.array(out)
    values = sorted(set(reference[:, 0]) | set(out[:, 0]))
    counts = np.array([[np.sum(a[:, 0] == v) for v in values] for a in (reference, out)])
    counts = counts[:, counts.sum(axis=0) >= 10]
    st = sim.stats
    rows.append({"leapex settings": label, "mean advances, rebop": reference[:, 0].mean(),
                 "mean advances, leapex": out[:, 0].mean(), "p (advances)": chi2_contingency(counts)[1],
                 "p (followers in leader's phase)": ks_2samp(reference[:, 1], out[:, 1]).pvalue,
                 "Gillespie steps / reactions": st["direct_steps"] / st["reactions"]})
pd.DataFrame(rows).set_index("leapex settings").style.format("{:.3g}")
""")

md(r"""
## Run time

`python benchmark/run_challenges.py --suite n --crn phase-clock` times leapex, batss and rebop on this CRN up to
$t = 100$ (from about 18 advances of the leader at $n = 10^2$ to 3 at $n = 10^{12}$), the same way as the other
CRNs of the [README](../README.md#crns-that-are-hard-for-other-methods), and caches the results in
`benchmark/data/challenges/`. This cell only plots them:
""")

code(r"""
import sys

sys.path.insert(0, "../benchmark")
from challenges import CHALLENGE_DATA_DIR, FAMILY_BY_KEY, leapex_work, _load_stats  # noqa: E402
from benchmarking import plot_runtimes  # noqa: E402

spec = FAMILY_BY_KEY["phase-clock"].spec()
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
plot_runtimes(spec, ax, data_dir=CHALLENGE_DATA_DIR)
stats = _load_stats(spec, CHALLENGE_DATA_DIR)
ns = sorted(k for k, s in stats.items() if s.get("batches", 0) >= 10)
ax2.loglog(ns, [leapex_work(stats[k])["reactions/batch"] for k in ns], "o-", label="leapex")
ax2.loglog(ns, np.sqrt(ns), "k--", lw=1, label=r"$\sqrt{n}$")
ax2.set_xlabel("initial molecular count n")
ax2.set_ylabel("reactions per batch")
ax2.grid(True, which="major", alpha=0.3)
ax2.legend()
fig.tight_layout()
""")

out = Path(__file__).resolve().parent.parent / "examples" / "phase_clock.ipynb"
build_notebook(cells, out, execute="--no-execute" not in sys.argv)
