"""Generate and execute examples/crn_examples.ipynb:

    python scripts/make_examples_notebook.py [--no-execute]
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
# CRN examples with leapex

`leapex` simulates stochastic chemical reaction networks (CRNs) **exactly** -- every run is a sample from
the same distribution as the Gillespie algorithm -- but instead of simulating one reaction at a time, it
simulates batches of $\Theta(\sqrt{n})$ reactions at once, where $n$ is the scale of the molecular counts.
It has the same interface as [batss](https://github.com/UC-Davis-molecular-computing/batss): declare
species with `species`, write reactions with `>>`, build a `Simulation`, `run` it, and look at
`sim.history`.

This notebook goes through the five CRNs used as benchmarks in the batss paper:

* [Lotka-Volterra](#Lotka-Volterra)
* [Dimerization](#Dimerization)
* [Rössler-Willamowski](#Rössler-Willamowski)
* [Oregonator](#Oregonator)
* [Brusselator](#Brusselator)

and then looks under the hood: [how big the batches are](#How-big-are-the-batches?), and
[a check that the distribution is exact](#Is-it-really-exact?). Finally, it stress-tests leapex on
[CRNs in which some counts are large and others small](#Large-and-small-counts-at-the-same-time).
""")

code(r"""
import time

import numpy as np
import matplotlib.pyplot as plt

from leapex import species, Simulation

n = 10**6
""")

md(r"""
## Lotka-Volterra

Rabbits $R$ breed, foxes $F$ eat rabbits and breed, and foxes starve:

$$R \xrightarrow{1} 2R, \qquad R + F \xrightarrow{1} 2F, \qquad F \xrightarrow{1} \emptyset.$$

`>>` separates reactants from products, `+` combines species, `2*r` is a stoichiometric coefficient,
`None` means no products, and `.k(...)` sets a rate constant (the default is 1). As in batss, a reaction
with $o$ reactants has its rate constant divided by `volume ** (o-1)`, where `volume` defaults to the
total initial count $n$; this keeps the time scale independent of $n$.
""")

code(r"""
r, f = species("R F")
lotka_volterra = [
    r >> 2 * r,
    (r + f >> 2 * f).k(1),
    f >> None,
]
inits = {
    r: n // 2,
    f: n // 2,
}

sim = Simulation(inits, lotka_volterra, seed=1)
start = time.perf_counter()
sim.run(20.0, 0.02)
print(f"simulated {sim.stats['reactions']:,} reactions in {time.perf_counter() - start:.2f} seconds")
p = sim.history.plot(title="Lotka-Volterra")
""")

md(r"""
`sim.history` is a pandas `DataFrame` indexed by time, so all of pandas' tools work on it. The phase plane
shows the stochastic CRN slowly spiralling outward (the deterministic ODE would trace a closed orbit).
""")

code(r"""
ax = sim.history.plot(x="R", y="F", legend=False, title="phase plane")
ax.set_xlabel("rabbits $R$")
p = ax.set_ylabel("foxes $F$")
""")

md(r"""
## Dimerization

Two monomers $M$ reversibly bind into a dimer $D$:

$$2M \underset{1}{\overset{1}{\rightleftharpoons}} D.$$

`|` makes a reaction reversible; `.k(...)` sets the forward and `.r(...)` the reverse rate constant.
The counts settle into an equilibrium around $\#M \approx n/2$, $\#D \approx n/4$.
""")

code(r"""
m, d = species("M D")
dimerization = [(2 * m | d).k(1).r(1)]

sim = Simulation({m: n}, dimerization, seed=1)
sim.run(2.0, 0.004)
p = sim.history.plot(title="Dimerization")
""")

md(r"""
## Rössler-Willamowski

A chemical system with a chaotic attractor:

$$\begin{aligned}
X_1 &\xrightarrow{30} 2X_1, & 2X_1 &\xrightarrow{0.5} X_1, \\
X_1 + X_2 &\xrightarrow{1} 2X_2, & X_2 &\xrightarrow{10} \emptyset, \\
X_1 + X_3 &\xrightarrow{1} \emptyset, & X_3 &\xrightarrow{16.5} 2X_3, \\
2X_3 &\xrightarrow{0.5} X_3.
\end{aligned}$$

The counts grow to dozens of times their initial values, so this simulates roughly $10^9$ reactions per
unit of time at $n = 10^6$.
""")

code(r"""
x1, x2, x3 = species("X1 X2 X3")
rossler = [
    (x1 >> 2 * x1).k(30),
    (2 * x1 >> x1).k(0.5),
    (x2 + x1 >> 2 * x2).k(1),
    (x2 >> None).k(10),
    (x1 + x3 >> None).k(1),
    (x3 >> 2 * x3).k(16.5),
    (2 * x3 >> x3).k(0.5),
]

sim = Simulation({x1: n // 3, x2: n // 3, x3: n // 3}, rossler, seed=1)
start = time.perf_counter()
sim.run(8.0, 0.016)
print(f"simulated {sim.stats['reactions']:,} reactions in {time.perf_counter() - start:.2f} seconds")
p = sim.history.plot(title="Rössler-Willamowski")
""")

md(r"""
## Oregonator

The standard minimal model of the Belousov-Zhabotinsky oscillating reaction:

$$\begin{aligned}
X_2 &\xrightarrow{0.0871} X_1, & X_1 + X_2 &\xrightarrow{1000} \emptyset, \\
X_1 &\xrightarrow{520} 2X_1 + X_3, & 2X_1 &\xrightarrow{40} \emptyset, \\
X_3 &\xrightarrow{443.324} X_2, & X_3 &\xrightarrow{2.676} \emptyset.
\end{aligned}$$

As in the batss examples, the bimolecular rate constants are scaled down from the textbook values so the
limit cycle sits at counts of order $n$, and the initial condition is placed on the limit cycle. Its counts
do not sum to $n$, so `volume=n` is passed explicitly.

The Oregonator is the CRN on which batss is slowest relative to Gillespie: its disparate rate constants
make most of batss's sampled reactions *passive* (they do nothing). leapex has no passive reactions: every
reaction it counts is a reaction of the CRN.
""")

code(r"""
oregonator = [
    (x2 >> x1).k(0.0871),
    (x2 + x1 >> None).k(1000),
    (x1 >> 2 * x1 + x3).k(520),
    (2 * x1 >> None).k(40),
    (x3 >> x2).k(443.324),
    (x3 >> None).k(2.676),
]

inits = {x1: int(0.0029 * n), x2: int(0.5358 * n), x3: int(0.0034 * n)}
sim = Simulation(inits, oregonator, volume=n, seed=1)
start = time.perf_counter()
sim.run(5.0, 0.005)
print(f"simulated {sim.stats['reactions']:,} reactions in {time.perf_counter() - start:.2f} seconds")
ax = sim.history.plot(title="Oregonator (symlog scale)")
ax.set_yscale("symlog")
p = ax.set_ylim(bottom=0)
""")

md(r"""
## Brusselator

An oscillator with an **order-3** reaction. $A$ and $B$ are catalytic fuel: their counts never change.

$$\begin{aligned}
A &\xrightarrow{1} A + X, & 2X + Y &\xrightarrow{1} 3X, \\
B + X &\xrightarrow{1} B + Y, & X &\xrightarrow{1} \emptyset.
\end{aligned}$$

Catalysts cost leapex nothing: a species whose count cannot change contributes no uncertainty to the
propensity bounds that determine the batch length, however large or small its count.
""")

code(r"""
a, b, x, y = species("A B X Y")
brusselator = [
    (a >> a + x).k(1),
    (2 * x + y >> 3 * x).k(1),
    (b + x >> b + y).k(1),
    (x >> None).k(1),
]

sim = Simulation({a: n, b: 3 * n, x: n, y: n}, brusselator, volume=n, seed=1)
sim.run(20.0, 0.02)
p = sim.history[["X", "Y"]].plot(title="Brusselator")
""")

md(r"""
## How big are the batches?

Each batch of the algorithm costs about the same amount of work -- a few random variates per reaction
*channel*, independent of how many reactions the batch contains -- so the speed of leapex is governed by the
number of reactions per batch. `sim.stats` reports the work done. The batch length grows like $\sqrt{n}$:
multiplying $n$ by 100 multiplies the reactions per batch by about 10.
""")

code(r"""
rows = []
for exponent in range(3, 11):
    N = 10**exponent
    sim = Simulation({r: N // 2, f: N // 2}, lotka_volterra, seed=1)
    start = time.perf_counter()
    sim.run(1.0, 1.0, timer=False)
    elapsed = time.perf_counter() - start
    s = sim.stats
    rows.append((N, s["reactions"], s["batches"], s["reactions"] / s["batches"], elapsed))

print(f"{'n':>14} {'reactions':>16} {'batches':>10} {'reactions/batch':>16} {'seconds':>9}")
for N, reactions, batches, per_batch, elapsed in rows:
    print(f"{N:>14,} {reactions:>16,} {batches:>10,} {per_batch:>16.1f} {elapsed:>9.4f}")
""")

code(r"""
Ns = np.array([row[0] for row in rows], dtype=float)
per_batch = np.array([row[3] for row in rows])
fig, ax = plt.subplots(figsize=(5, 4))
ax.loglog(Ns, per_batch, "o-", label="leapex: reactions per batch")
ax.loglog(Ns, 0.3 * np.sqrt(Ns), "--", color="gray", label=r"$0.3\sqrt{n}$")
ax.set_xlabel("n")
ax.legend()
p = ax.set_title("Lotka-Volterra")
""")

md(r"""
## Is it really exact?

The batss paper checks its batching algorithm against Gillespie by simulating dimerization
$2M \rightleftharpoons D$ from $\#M = 100$ to time $0.5$ many times, and comparing the empirical
distribution of $\#D$. Here we compare leapex against the *exact* distribution, obtained by solving the
chemical master equation (a linear ODE on the 51 possible states) with a matrix exponential.

`sample_future_configuration` runs many independent simulations from the current configuration (in Rust,
so it is fast).
""")

code(r"""
from scipy.linalg import expm

# dimerization 2M <-> D, with forward and reverse rate constants 1
m, d = species("M D")
dimerization = [(2 * m | d).k(1).r(1)]

N, t_end, trials = 100, 0.5, 10**6
sim = Simulation({m: N}, dimerization, seed=1)
samples = sim.sample_future_configuration(t_end, num_samples=trials)

# exact distribution of #D: states D = 0..50 with M = N - 2D; propensities k/V * M(M-1) and k * D
Q = np.zeros((N // 2 + 1, N // 2 + 1))
for D in range(N // 2 + 1):
    M = N - 2 * D
    if D < N // 2:
        Q[D, D + 1] = M * (M - 1) / N
    if D > 0:
        Q[D, D - 1] = D
    Q[D, D] = -Q[D].sum()
exact = expm(Q * t_end)[0]

empirical = np.bincount(samples["D"], minlength=N // 2 + 1) / trials
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(np.arange(N // 2 + 1), empirical, alpha=0.5, label=f"leapex ({trials:,} runs)")
ax.plot(np.arange(N // 2 + 1), exact, "k.-", label="exact (master equation)")
ax.set_xlim(5, 35)
ax.set_xlabel("#D at time 0.5")
ax.set_ylabel("probability")
p = ax.legend()
""")

code(r"""
from scipy.stats import chisquare

# Chi-square goodness-of-fit test of the leapex samples against the exact distribution.
# The statistic sums (observed - expected)^2 / expected over the values of #D; bins expected to get
# fewer than 5 samples are merged into one so the test is valid.
#
# p is the probability, if leapex samples the exact distribution, of a statistic at least as large as
# the one observed. If leapex is exact, p is uniformly distributed on [0, 1]; a small p (say below 0.01)
# would be evidence that the distributions differ.
mask = exact * trials >= 5
observed = np.bincount(samples["D"], minlength=N // 2 + 1)
stat, pvalue = chisquare(
    np.append(observed[mask], observed[~mask].sum()), np.append(exact[mask], exact[~mask].sum()) * trials
)
print(f"chi-square goodness of fit: p = {pvalue:.3f}")
""")

md(r"""
The test suite (`tests/test_exactness.py`) does this for a dozen CRNs, under settings that force every
branch of the algorithm, and `scripts/mutation_test.py` checks that those tests catch deliberately
introduced bugs. See [ALGORITHM.md](../ALGORITHM.md) for why the algorithm is exact.
""")

md(r"""
## Large and small counts at the same time

In the CRNs above, every count that matters is large. Many CRNs mix large and small counts, and then both
of the usual approaches fall short. Gillespie's algorithm is exact, but it takes one step per reaction, so the
large counts make it slow. ODEs are fast, but they treat counts as continuous concentrations, so they miss
what the small counts do. The [ppsim paper](https://arxiv.org/abs/2105.04702) (§4) discusses examples.

Small counts can slow leapex down too. It keeps each batch short enough that the propensities, taken
together, stay within narrow bounds: for a batch of up to $L$ reactions, the gaps between the propensities'
upper and lower bounds add up to only about $1/L$ of the total propensity (§2 and §5 of
[ALGORITHM.md](../ALGORITHM.md)). A propensity that depends on a small count can change by a large factor
within a few reactions, so its own bounds are wide. Wide bounds force short batches, and when a batch would
hold fewer than about 5 reactions on average, leapex takes ordinary Gillespie steps instead (which are just
as exact). What matters, though, is not how small a count is, but how much of the total propensity one
molecule of it controls. The three CRNs below test this. In the first
two, no molecule takes part in more than one or two reactions per unit time, while most reactions happen
when thousands to billions of them occur per unit time. So leapex keeps its large batches, and needs
Gillespie steps for only a tiny fraction of the reactions. In the third, a single molecule takes part in
half of all reactions, and leapex takes nothing but Gillespie steps.

### Rock-paper-scissors

The example of the ppsim paper (its Figure 3, with $n = 10^4$) is the rock-paper-scissors oscillator. Here it
is with the same initial fractions 0.2, 0.3 and 0.5 of $A$, $B$ and $C$, but $n = 10^5$:

$$A + B \xrightarrow{1} 2B, \qquad B + C \xrightarrow{1} 2C, \qquad C + A \xrightarrow{1} 2A.$$

Its ODEs, $\dot a = a(c - b)$, $\dot b = b(a - c)$, $\dot c = c(b - a)$ for the concentrations
$a = \#A/n$, $b$ and $c$, conserve the product $abc$, so every solution goes around a closed orbit forever
and no species ever dies out. The CRN does not conserve $\#A \#B \#C$: its expected value decays exactly as
$e^{-3t/n}$, because the changes of $\#A \#B \#C$ by the three reactions, weighted by their propensities, add
up to $-3 \#A \#B \#C / n$. The oscillations grow until, at the bottom of a swing, a count reaches 0, and then
one of the other two species takes over. The expected time until then grows linearly with $n$
([Reichenbach, Mobilia & Frey 2006](https://doi.org/10.1103/PhysRevE.74.051907)), so the number of reactions,
and hence of steps of Gillespie's algorithm, grows like $n^2$. `run` with no end time runs until no reaction can occur, here until
only one species is left:
""")

code(r"""
a, b, c = species("A B C")
rps = [
    a + b >> 2 * b,  # B beats A
    b + c >> 2 * c,  # C beats B
    c + a >> 2 * a,  # A beats C
]
N = 10**5
inits = {a: N * 2 // 10, b: N * 3 // 10, c: N * 5 // 10}

sim = Simulation(inits, rps, seed=1)
start = time.perf_counter()
sim.run(None, 0.5, timer=False)
elapsed = time.perf_counter() - start
s = sim.stats
print(f"one species left at time {sim.time:,.0f}, after {s['reactions']:,} reactions ({elapsed:.1f} seconds)")
print(
    f"{s['reactions'] / s['batches']:.0f} reactions per batch; "
    f"{s['direct_steps']:,} reactions as Gillespie steps instead of batches"
)
""")

code(r"""
h = sim.history.astype(float)
product = h["A"] * h["B"] * h["C"] / (inits[a] * inits[b] * inits[c])
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.semilogy(h.index, product, lw=0.5, label="this run")
ax1.semilogy(h.index, np.exp(-3 * h.index / N), "k:", label="expected value, $e^{-3t/n}$")
ax1.axhline(1, color="k", ls="--", lw=1, label="ODE")
ax1.set_xlabel("time")
ax1.set_title("#A #B #C, relative to its initial value")
ax1.legend()
last = h[h.index >= sim.time - 300].replace(0, np.nan)  # leave out the zeros on the log scale
last.plot(ax=ax2, logy=True, lw=0.8, title="the last 300 time units")
p = ax2.set_xlabel("time")
""")

md(r"""
In the last oscillations, each species swings between nearly all $10^5$ molecules and a small remnant, which
shrinks to a handful in the very last swings, until one of them misses.

The small counts barely slow leapex down: only a few hundred of the more than a billion reactions were
Gillespie steps taken instead of batches. When a species is rare, so are its reactions: the propensity of
$A + B \to 2B$ is $\#A \#B / n$, so a molecule of $A$ takes part in it at rate $\#B/n \le 1$, rare or not.
Gillespie's algorithm, on the other hand, takes one step per reaction. Limiting leapex to batches of one
reaction (`max_batch_length=1`) makes it take only its own Gillespie (direct-method) steps, which shows
roughly how long that would take (an optimized implementation such as rebop is about 1.5 to 2 times faster
per step on this CRN):
""")

code(r"""
sim_g = Simulation(inits, rps, seed=1, max_batch_length=1)
start = time.perf_counter()
sim_g.run(1000.0, 1000.0, timer=False)
rate = sim_g.stats["reactions"] / (time.perf_counter() - start)
print(
    f"Gillespie steps: {rate / 1e6:.0f} million reactions per second, "
    f"so about {s['reactions'] / rate:.0f} seconds for the run above"
)
print(f"leapex: {s['reactions'] / elapsed / 1e6:.0f} million reactions per second")
""")

md(r"""
At $n = 10^6$, a run takes on average about 100 times as many reactions, while leapex's batches get only
about 3 times longer: a run to extinction is then a matter of minutes for leapex and of roughly an hour for
Gillespie's algorithm.

### One molecule among $1.7 \cdot 10^{10}$

The ppsim paper also cites [Lathrop, Lutz, Lutz, Potter & Riley (2020)](https://doi.org/10.4230/LIPIcs.DNA.2020.5),
who construct CRNs whose outcome changes at a population threshold that, they argue, is beyond the reach of
simulation and model checking (in their tests, simulating a closely related network failed at $10^8$
molecules, and model checking at 400). In their network $N_1$, molecules of $Z_0$ pair up into $Z_1$, pairs of $Z_1$ into $Z_2$,
and so on, like a binary counter. Each pairing below level 33 also makes a blue molecule $B$, each pairing from
level 33 on a red molecule $R$, and red molecules turn blue ones red:

$$\begin{aligned}
Z_i + Z_i &\to Z_{i+1} + B \quad (0 \le i < 33), & Z_i + Z_i &\to Z_{i+1} + R \quad (33 \le i < 35), \\
Z_{35} + Z_{35} &\to Z_{35} + R, & B + R &\to 2R.
\end{aligned}$$

Starting from $p < 2^{36}$ molecules of $Z_0$, every run ends with the binary digits of $p$ as the counts of
$Z_0, Z_1, \ldots$, whatever the rate constants and whatever order the reactions happen in, and all the other
molecules blue or all red. The first $R$ needs two molecules of $Z_{33}$, which takes $p \ge 2^{34} \approx 1.7
\cdot 10^{10}$ molecules: below that, every run ends blue; from $2^{34}$ on, every run ends red. Whether a
second molecule of $Z_{33}$ ever appears decides the color of $1.7 \cdot 10^{10}$ molecules. The paper's point
is that simulation and model checking, limited to much smaller populations, would conclude that $N_1$ always
ends blue. ODEs cannot see the threshold at all: written for concentrations (with volume $p$), they do not
depend on $p$, they put a positive concentration on every level, and they end all red for every $p$.

(This is $N_1$ with $m = 33$ and $n = 35$. The paper says that its threshold is $2^m$, but with the reactions as
printed it is $2^{m+1}$, so $m = 33$ puts it at $2^{34}$, the value the paper discusses.)

The runs below are at the threshold. They last about $3 \cdot 10^{10}$ and $3 \cdot 10^{11}$ time units, since
near the end each level waits for its last two molecules to meet. So the history is recorded at geometrically
spaced times, and `stopping_interval=float("inf")` keeps `run` from returning to Python every time unit (its
default) to check whether to stop; the run still ends at its last reaction:
""")

code(r"""
z = species(" ".join(f"Z{i}" for i in range(36)))
blue, red = species("B R")
lathrop = [2 * z[i] >> z[i + 1] + (blue if i < 33 else red) for i in range(35)]
lathrop += [2 * z[35] >> z[35] + red, blue + red >> 2 * red]

histories = {}
for population in [2**34 - 1, 2**34]:
    sim = Simulation({z[0]: population}, lathrop, seed=1)
    start = time.perf_counter()
    sim.run(None, lambda t: max(1.0, t / 10), stopping_interval=float("inf"), timer=False)
    elapsed = time.perf_counter() - start
    s = sim.stats
    final = sim.config_dict
    digits = "".join(str(final.get(z[i], 0)) for i in reversed(range(35)))
    print(f"p = {population:,}: {final.get(blue, 0):,} blue, {final.get(red, 0):,} red; #Z34 ... #Z0 = {digits}")
    print(f"    the run ended at time {sim.time:.1e}, after {s['reactions']:,} reactions ({elapsed:.1f} seconds)")
    print(
        f"    {s['reactions'] / s['batches']:.0f} reactions per batch; "
        f"{s['direct_steps']:,} reactions as Gillespie steps instead of batches"
    )
    histories[population] = sim.history

sim_g = Simulation({z[0]: 2**34}, lathrop, seed=1, max_batch_length=1)
start = time.perf_counter()
sim_g.run(1e-3, 1e-3, timer=False)
rate = sim_g.stats["reactions"] / (time.perf_counter() - start)
print(
    f"Gillespie steps: {rate / 1e6:.0f} million reactions per second, "
    f"so about {s['reactions'] / rate / 60:.0f} minutes for the second run"
)
""")

code(r"""
# The history is recorded at geometrically spaced times, so the red takeover at the very end (which takes about
# 2 ln(p) = 47 time units) shows up only in the last recorded configuration: hence the markers.
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, (population, h) in zip(axes, histories.items()):
    colorless = population - h["B"] - h["R"]
    ax.loglog(h.index, colorless.replace(0, np.nan), ".-", color="gray", label="$Z_0, Z_1, \\ldots$")
    ax.loglog(h.index, h["B"].replace(0, np.nan), ".-", color="tab:blue", label="$B$")
    ax.loglog(h.index, h["R"].replace(0, np.nan), "o", color="tab:red", label="$R$")
    ax.set_title(f"p = {population:,}: ends all {'red' if h['R'].iloc[-1] > 0 else 'blue'}")
    ax.set_xlabel("time")
p = axes[0].legend()
""")

md(r"""
leapex simulated each run in seconds, with thousands of reactions per batch on average. (Gillespie's algorithm
would need about an hour for the second run, so exact simulation at the threshold is possible after all.)
Most pairings happen early, while the low levels hold billions of molecules. Once only a few dozen pairings
happen per time unit, leapex takes Gillespie steps for the rest, about 3.4 million of them, a tiny fraction
of all reactions: the bounds must allow for a molecule of $R$, which some pairings could make, and such a
molecule would take part in about one reaction per time unit, a large share of so few. In the second run, the
very last pairing makes the first $R$, and the red takeover that follows is half of all its reactions: $B + R
\to 2R$, about
$1.7 \cdot 10^{10}$ times in some 50 time units. It starts from a single $R$, and while there are fewer than
about a hundred $R$, each of them takes part in a large share of all reactions, so leapex takes Gillespie
steps meanwhile. But most of the takeover happens while $B$ and $R$ both number in the billions, which is
why the second run has longer batches on average.

### One gene, a million mRNAs

The third CRN is the classic small-count model of gene expression, the two-state ("telegraph") model
([Peccoud & Ycart 1995](https://doi.org/10.1006/tpbi.1995.1027)). A single copy of a gene switches on and off at
random, about every 10 time units; while it is on, it is transcribed $10^6$ times per unit time; and each mRNA
$M$ lasts about one time unit:

$$G_\mathrm{off} \underset{0.1}{\overset{0.1}{\rightleftharpoons}} G_\mathrm{on}, \qquad G_\mathrm{on}
\xrightarrow{10^6} G_\mathrm{on} + M, \qquad M \xrightarrow{1} \emptyset.$$

All four reactions have a single reactant, so the ODEs give the expected counts exactly: half a gene copy is
on, and $\#M$ settles at $5 \cdot 10^5$. But no run looks like that. The gene is either on or off, and $\#M$
follows it, between about $10^6$ and about 0. Its stationary distribution is U-shaped, and the value of the
ODEs is where it is lowest.
""")

code(r"""
from scipy.integrate import solve_ivp

g_off, g_on, mrna = species("Goff Gon M")
telegraph = [
    (g_off >> g_on).k(0.1),
    (g_on >> g_off).k(0.1),
    (g_on >> g_on + mrna).k(10**6),
    (mrna >> None).k(1),
]
sim = Simulation({g_off: 1}, telegraph, seed=1)
start = time.perf_counter()
sim.run(100.0, 0.05)
elapsed = time.perf_counter() - start
s = sim.stats
print(
    f"simulated {s['reactions']:,} reactions in {elapsed:.1f} seconds, "
    f"{s['direct_steps'] / s['reactions']:.0%} of them as Gillespie steps instead of batches"
)

# ODEs for the concentration of G_on (= its expected count) and the expected #M
t = np.linspace(0, 100, 1001)
ode = solve_ivp(
    lambda t, y: [0.1 * (1 - y[0]) - 0.1 * y[0], 10**6 * y[0] - y[1]], (0, 100), [0, 0], t_eval=t, rtol=1e-8
)
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(sim.history.index, sim.history["M"], lw=0.8, label="leapex")
ax.plot(t, ode.y[1], "k--", label="ODE (the expected value)")
ax.set_xlabel("time")
ax.set_ylabel("#M")
ax.set_ylim(top=1.25e6)
p = ax.legend(loc="upper center", ncol=2)
""")

md(r"""
Every reaction was a Gillespie step: here leapex is no faster than Gillespie's algorithm (and a dedicated
implementation such as rebop is somewhat faster). The gene's count is 0 or 1, but some reactions change it,
and the bounds of a batch of $L$ reactions (§2 of [ALGORITHM.md](../ALGORITHM.md)) allow for each of its first
$L - 1$ reactions changing it. So, with the gene on, a batch has to allow anything from 0 to $L$ active copies
(for $L \ge 2$), and the transcription propensity anything from 0 to $10^6 L$. That gap alone is about $L/2$
times the total propensity (about $2 \cdot 10^6$ while the gene is on), instead of about $1/L$ of it, so a
batch would end after about one reaction. One molecule of $G_\mathrm{on}$ takes part in half of all
reactions.

With more copies of the gene, each transcribed proportionally less often (so that $\#M$ stays the same), the
number of active copies, and so $\#M$, fluctuates by only about $1/\sqrt{\text{copies}}$ (7% at 200 copies, 3% at
a thousand), so the ODEs describe single runs better and better. And leapex batches again, from somewhere
between 100 and 200 copies on: at first with about 7 reactions per batch, then with a number of reactions per
batch that grows like $\sqrt{\text{copies}}$:
""")

code(r"""
print(f"{'gene copies':>11} {'not in batches':>15} {'reactions per batch':>20}")
for copies in [1, 10, 100, 200, 1000, 10**4, 10**5]:
    rxns = [
        (g_off >> g_on).k(0.1),
        (g_on >> g_off).k(0.1),
        (g_on >> g_on + mrna).k(10**6 / copies),
        (mrna >> None).k(1),
    ]
    sim = Simulation({g_off: copies // 2, g_on: copies - copies // 2, mrna: 5 * 10**5}, rxns, seed=1)
    sim.run(10.0, 10.0, timer=False)
    s = sim.stats
    per_batch = f"{(s['reactions'] - s['direct_steps']) / s['batches']:.1f}" if s["batches"] else "-"
    print(f"{copies:>11,} {s['direct_steps'] / s['reactions']:>15.0%} {per_batch:>20}")
""")

md(r"""
So this is where leapex's batching fails: a few molecules that reactions change, each taking part in a large
share of all reactions throughout the run. §9 of [ALGORITHM.md](../ALGORITHM.md) describes an exact remedy, not
implemented: let each occurrence of a reaction that changes such a species end the batch. Then
the gene's count would be fixed during a batch, and a batch here could contain hundreds of reactions.
""")

out = Path(__file__).resolve().parent.parent / "examples" / "crn_examples.ipynb"
build_notebook(cells, out, execute="--no-execute" not in sys.argv)
