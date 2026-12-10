"""Generate and execute benchmark/benchmark.ipynb, which plots the cached results of
benchmark/run_benchmarks.py:

    python scripts/make_benchmark_notebook.py [--no-execute]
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
# Benchmarks: leapex vs batss vs rebop

This notebook plots run times of three exact stochastic simulators on the five CRNs used as benchmarks
in the batss paper:

* **leapex** (this package): batches of $\Theta(\sqrt{n})$ reactions from propensity bounds.
* **[batss](https://github.com/UC-Davis-molecular-computing/batss)**: batching of a transformed CRN
  (padded with filler species so that it becomes a generalized population protocol).
* **[rebop](https://github.com/Armavica/rebop)**: a fast Rust implementation of Gillespie's direct method,
  one reaction at a time.

Each point is the wall-clock time (median of up to 5 runs for fast cases) to simulate from time 0 to the
CRN's benchmark end time (the same end times as the batss paper), starting from the paper's initial
conditions scaled to total initial count $n$. Rate constants are converted exactly as in batss's own
benchmark (`volume=n` for leapex and batss; order-$o$ rate constants divided by $n^{o-1}$ for rebop).

The measurements are made by `python benchmark/run_benchmarks.py`, which caches them in `benchmark/data/`;
this notebook only reads that cache. A (CRN, simulator) series stops when a run exceeds 30 seconds or is
predicted to exceed 2 minutes.

rebop is timed at its simulation core (the call its public `run` makes, with the same seed and hence the
same trajectory), excluding the xarray `Dataset` that `run` then builds, which costs almost a millisecond
per call regardless of $n$; leapex's and batss's timed regions likewise only record a numpy array. Each
point is a single trajectory (seed 1, as in batss's benchmark), and the three simulators consume random
numbers differently, so at small $n$ (below about $10^4$) they follow different trajectories whose costs
can differ a lot (e.g. whether a species dies out early). The large-$n$ behavior is what matters: there
leapex's run time grows like $\sqrt{n}$, rebop's like $n$, and batss's like $\sqrt{n}$ times a CRN-dependent
slowdown from passive reactions (it tracks rebop on the Oregonator and the Brusselator).
""")

code(r"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path.cwd()))
from benchmarking import SPECS, BACKENDS, DATA_DIR, plot_runtimes, load_runtimes, speedup_table, stats_path

machine = (DATA_DIR / 'machine.txt').read_text() if (DATA_DIR / 'machine.txt').exists() else 'unknown'
print(machine)
""")

md(r"""
## Run time vs population size
""")

code(r"""
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, spec in zip(axes.flat, SPECS):
    plot_runtimes(spec, ax)
axes.flat[-1].axis('off')
fig.tight_layout()
""")

md(r"""
## Speedup of leapex

`leapex vs batss` is batss's run time divided by leapex's at the same $n$ (and likewise for rebop), so values
above 1 mean leapex is faster.
""")

code(r"""
table = speedup_table()
pd.set_option('display.float_format', lambda v: f'{v:.3g}')
table
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, other in zip(axes, ['batss', 'rebop']):
    for spec in SPECS:
        sub = table[table['CRN'] == spec.name].dropna(subset=[f'leapex vs {other}'])
        ax.loglog(sub['n'], sub[f'leapex vs {other}'], 'o-', label=spec.name)
    ax.axhline(1, color='gray', lw=1)
    ax.set_xlabel('initial molecular count n')
    ax.set_title(f'speedup of leapex over {other}')
    ax.grid(True, which='major', alpha=0.3)
axes[0].set_ylabel('run time ratio')
axes[0].legend()
fig.tight_layout()
""")

md(r"""
## Why leapex scales like $\sqrt{n}$

Each batch costs a constant amount of work (one geometric, one multinomial over the reaction channels, one
gamma variate, and at most one individually handled reaction), so what matters is the number of reactions
per batch. These are leapex's own counters for the benchmark runs: reactions per batch grow like $\sqrt{n}$ for
every CRN. The constant differs between CRNs: it is smallest for the Oregonator, whose $X_1$ repeatedly drops
to low counts, where the propensity bounds must be tight and batches short.
""")

code(r"""
fig, ax = plt.subplots(figsize=(6, 4.5))
for spec in SPECS:
    path = stats_path(spec)
    if not path.exists():
        continue
    stats = json.loads(path.read_text())
    # reactions simulated by batches (excluding Gillespie steps taken in direct-method mode),
    # for runs with enough batches for the ratio to be meaningful
    ns = sorted(int(n) for n in stats if stats[n]['batches'] >= 10)
    per_batch = [(stats[str(n)]['reactions'] - stats[str(n)].get('direct_steps', 0)) / stats[str(n)]['batches']
                 for n in ns]
    ax.loglog(ns, per_batch, 'o-', label=spec.name)
ns = np.logspace(2, 12, 11)
ax.loglog(ns, np.sqrt(ns), 'k--', lw=1, label=r'$\sqrt{n}$')
ax.set_xlabel('initial molecular count n')
ax.set_ylabel('reactions per batch')
ax.grid(True, which='major', alpha=0.3)
ax.legend(fontsize=8)
p = ax.set_title('leapex: reactions per batch')
""")

code(r"""
rows = []
for spec in SPECS:
    path = stats_path(spec)
    if not path.exists():
        continue
    stats = json.loads(path.read_text())
    runtimes = load_runtimes(spec, 'leapex')
    for n in sorted(int(k) for k in stats):
        s = stats[str(n)]
        batched = s['reactions'] - s.get('direct_steps', 0)
        rows.append({
            'CRN': spec.name, 'n': n, 'reactions': s['reactions'], 'batches': s['batches'],
            'reactions/batch': batched / s['batches'] if s['batches'] else np.nan,
            'Gillespie-step fraction': s.get('direct_steps', 0) / max(s['reactions'], 1),
            'exceptional attempts/batch': s['exceptional_attempts'] / s['batches'] if s['batches'] else np.nan,
            'ns/reaction': 1e9 * runtimes.get(n, np.nan) / max(s['reactions'], 1),
        })
pd.DataFrame(rows)
""")
md(r"""
The fraction of batches that end with an exceptional attempt stays near $1 - e^{-1} \approx 0.63$: the
batch-length controller aims for one expected exceptional attempt per batch (`target_exceptions=1`), which
maximizes the expected number of reactions per batch to within a few percent. At the smallest $n$, batches
would be too short to pay off, so leapex simulates mostly or entirely with Gillespie steps (the
"Gillespie-step fraction"), and its cost per reaction approaches that of a direct-method simulator.
""")

out = Path(__file__).resolve().parent.parent / "benchmark" / "benchmark.ipynb"
build_notebook(cells, out, execute="--no-execute" not in sys.argv)
