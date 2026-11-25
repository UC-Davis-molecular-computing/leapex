"""Generate examples/crn_examples.ipynb (then execute it with nbconvert to fill in the outputs):

    python scripts/make_examples_notebook.py
    python -m jupyter nbconvert --to notebook --execute --inplace examples/crn_examples.ipynb
"""

from pathlib import Path

import nbformat as nbf

cells: list[tuple[str, str]] = []


def md(text: str) -> None:
    cells.append(("markdown", text.strip("\n")))


def code(text: str) -> None:
    cells.append(("code", text.strip("\n")))


md(r"""
# CRN examples with leap

`leap` simulates stochastic chemical reaction networks (CRNs) **exactly** -- every run is a sample from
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
[a check that the distribution is exact](#Is-it-really-exact?).
""")

code(r"""
import time

import numpy as np
import matplotlib.pyplot as plt

from leap import species, Simulation

n = 10 ** 6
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
r, f = species('R F')
lotka_volterra = [
    r >> 2*r,
    (r + f >> 2*f).k(1),
    f >> None,
]

sim = Simulation({r: n // 2, f: n // 2}, lotka_volterra, seed=1)
start = time.perf_counter()
sim.run(20.0, 0.02)
print(f'simulated {sim.stats["reactions"]:,} reactions in {time.perf_counter() - start:.2f} seconds')
p = sim.history.plot(title='Lotka-Volterra')
""")

md(r"""
`sim.history` is a pandas `DataFrame` indexed by time, so all of pandas' tools work on it. The phase plane
shows the stochastic CRN slowly spiralling outward (the deterministic ODE would trace a closed orbit).
""")

code(r"""
ax = sim.history.plot(x='R', y='F', legend=False, title='phase plane')
ax.set_xlabel('rabbits $R$')
p = ax.set_ylabel('foxes $F$')
""")

md(r"""
## Dimerization

Two monomers $M$ reversibly bind into a dimer $D$:

$$2M \underset{1}{\overset{1}{\rightleftharpoons}} D.$$

`|` makes a reaction reversible; `.k(...)` sets the forward and `.r(...)` the reverse rate constant.
The counts settle into an equilibrium around $\#M \approx n/2$, $\#D \approx n/4$.
""")

code(r"""
m, d = species('M D')
dimerization = [(2*m | d).k(1).r(1)]

sim = Simulation({m: n}, dimerization, seed=1)
sim.run(2.0, 0.004)
p = sim.history.plot(title='Dimerization')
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
x1, x2, x3 = species('X1 X2 X3')
rossler = [
    (x1 >> 2*x1).k(30),
    (2*x1 >> x1).k(0.5),
    (x2 + x1 >> 2*x2).k(1),
    (x2 >> None).k(10),
    (x1 + x3 >> None).k(1),
    (x3 >> 2*x3).k(16.5),
    (2*x3 >> x3).k(0.5),
]

sim = Simulation({x1: n // 3, x2: n // 3, x3: n // 3}, rossler, seed=1)
start = time.perf_counter()
sim.run(8.0, 0.016)
print(f'simulated {sim.stats["reactions"]:,} reactions in {time.perf_counter() - start:.2f} seconds')
p = sim.history.plot(title='Rössler-Willamowski')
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
make most of batss's sampled reactions *passive* (they do nothing). leap has no passive reactions: every
reaction it counts is a reaction of the CRN.
""")

code(r"""
oregonator = [
    (x2 >> x1).k(0.0871),
    (x2 + x1 >> None).k(1000),
    (x1 >> 2*x1 + x3).k(520),
    (2*x1 >> None).k(40),
    (x3 >> x2).k(443.324),
    (x3 >> None).k(2.676),
]

inits = {x1: int(0.0029 * n), x2: int(0.5358 * n), x3: int(0.0034 * n)}
sim = Simulation(inits, oregonator, volume=n, seed=1)
start = time.perf_counter()
sim.run(5.0, 0.005)
print(f'simulated {sim.stats["reactions"]:,} reactions in {time.perf_counter() - start:.2f} seconds')
ax = sim.history.plot(title='Oregonator (symlog scale)')
ax.set_yscale('symlog')
p = ax.set_ylim(bottom=0)
""")

md(r"""
## Brusselator

An oscillator with an **order-3** reaction. $A$ and $B$ are catalytic fuel: their counts never change.

$$\begin{aligned}
A &\xrightarrow{1} A + X, & 2X + Y &\xrightarrow{1} 3X, \\
B + X &\xrightarrow{1} B + Y, & X &\xrightarrow{1} \emptyset.
\end{aligned}$$

Catalysts cost leap nothing: a species whose count cannot change contributes no uncertainty to the
propensity bounds that determine the batch length, however large or small its count.
""")

code(r"""
a, b, x, y = species('A B X Y')
brusselator = [
    (a >> a + x).k(1),
    (2*x + y >> 3*x).k(1),
    (b + x >> b + y).k(1),
    (x >> None).k(1),
]

sim = Simulation({a: n, b: 3*n, x: n, y: n}, brusselator, volume=n, seed=1)
sim.run(20.0, 0.02)
p = sim.history[['X', 'Y']].plot(title='Brusselator')
""")

md(r"""
## How big are the batches?

Each batch of the algorithm costs about the same amount of work -- a few random variates per reaction
*channel*, independent of how many reactions the batch contains -- so the speed of leap is governed by the
number of reactions per batch. `sim.stats` reports the work done. The batch length grows like $\sqrt{n}$:
multiplying $n$ by 100 multiplies the reactions per batch by about 10.
""")

code(r"""
rows = []
for exponent in range(3, 11):
    N = 10 ** exponent
    sim = Simulation({r: N // 2, f: N // 2}, lotka_volterra, seed=1)
    start = time.perf_counter()
    sim.run(1.0, 1.0, timer=False)
    elapsed = time.perf_counter() - start
    s = sim.stats
    rows.append((N, s['reactions'], s['batches'], s['reactions'] / s['batches'], elapsed))

print(f'{"n":>14} {"reactions":>16} {"batches":>10} {"reactions/batch":>16} {"seconds":>9}')
for N, reactions, batches, per_batch, elapsed in rows:
    print(f'{N:>14,} {reactions:>16,} {batches:>10,} {per_batch:>16.1f} {elapsed:>9.4f}')
""")

code(r"""
Ns = np.array([row[0] for row in rows], dtype=float)
per_batch = np.array([row[3] for row in rows])
fig, ax = plt.subplots(figsize=(5, 4))
ax.loglog(Ns, per_batch, 'o-', label='leap: reactions per batch')
ax.loglog(Ns, 0.3 * np.sqrt(Ns), '--', color='gray', label=r'$0.3\sqrt{n}$')
ax.set_xlabel('n')
ax.legend()
p = ax.set_title('Lotka-Volterra')
""")

md(r"""
## Is it really exact?

The batss paper checks its batching algorithm against Gillespie by simulating dimerization
$2M \rightleftharpoons D$ from $\#M = 100$ to time $0.5$ many times, and comparing the empirical
distribution of $\#D$. Here we compare leap against the *exact* distribution, obtained by solving the
chemical master equation (a linear ODE on the 51 possible states) with a matrix exponential.

`sample_future_configuration` runs many independent simulations from the current configuration (in Rust,
so it is fast).
""")

code(r"""
from math import comb
from scipy.linalg import expm

N, t_end, trials = 100, 0.5, 200_000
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

empirical = np.bincount(samples['D'], minlength=N // 2 + 1) / trials
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(np.arange(N // 2 + 1), empirical, alpha=0.5, label=f'leap ({trials:,} runs)')
ax.plot(np.arange(N // 2 + 1), exact, 'k.-', label='exact (master equation)')
ax.set_xlim(5, 35)
ax.set_xlabel('#D at time 0.5')
ax.set_ylabel('probability')
p = ax.legend()
""")

code(r"""
from scipy.stats import chisquare

mask = exact * trials >= 5
observed = np.bincount(samples['D'], minlength=N // 2 + 1)
stat, pvalue = chisquare(np.append(observed[mask], observed[~mask].sum()),
                         np.append(exact[mask], exact[~mask].sum()) * trials)
print(f'chi-square goodness of fit: p = {pvalue:.3f}')
""")

md(r"""
The test suite (`tests/test_exactness.py`) does this for a dozen CRNs, under settings that force every
branch of the algorithm, and `scripts/mutation_test.py` checks that those tests catch deliberately
introduced bugs. See [ALGORITHM.md](../ALGORITHM.md) for why the algorithm is exact.
""")

nb = nbf.v4.new_notebook()
nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "markdown" else nbf.v4.new_code_cell(src) for kind, src in cells]
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python"}
out = Path(__file__).resolve().parent.parent / "examples" / "crn_examples.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print(f"wrote {out}")
