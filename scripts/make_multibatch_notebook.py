"""Generate and execute examples/multibatch.ipynb, which plots the cached results of
benchmark/run_multibatch.py (leapex with and without multibatches on the CRNs of the README):

    python scripts/make_multibatch_notebook.py [--no-execute]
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
# leapex with and without multibatches

A leapex batch ends at its first exceptional attempt. With `Simulation(..., multibatch=True)`, every batch
instead runs all of its $H$ attempts and decides its exceptional attempts inside the batch by *slot
lookups*, so the bounds, the Erlang variate and the multinomial are paid once for several exceptional
attempts ([ALGORITHM.md §11](../ALGORITHM.md#11-multibatches-optional)). The batch-length controller then
aims for 4 exceptional attempts per batch instead of 1. Both versions are exact; only the run time differs.

This notebook compares the run times of the two versions on the eleven CRNs of the README: the five
benchmark CRNs of the batss paper and the six CRNs that are hard for other methods, with the same
reactions, initial conditions, end times and timing rules as the README's benchmarks
([`benchmark/benchmark.ipynb`](../benchmark/benchmark.ipynb)). Each point is the median wall-clock time of up
to 5 runs of one trajectory (seed 1; for the telegraph model, the mean over 10 trajectories), measured for
the two versions back to back at each $n$. A series stops once a run exceeds 30 seconds or is predicted to
exceed 2 minutes.

The measurements are made by `python benchmark/run_multibatch.py`, which caches them in
`benchmark/data/multibatch/`; this notebook only reads that cache. The two versions consume random numbers
differently, so they follow different trajectories. At large $n$ this does not matter, but at small $n$
(below about $10^4$) a single trajectory's cost varies from seed to seed, so the ratios there are noisy.
""")

code(r"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path.cwd().parent / 'benchmark'))
from benchmarking import SPECS, load_runtimes, plot_runtimes, stats_path
from challenges import FAMILIES
from run_multibatch import MULTIBATCH_DATA_DIR, VARIANTS

specs = list(SPECS) + [family.spec() for family in FAMILIES]
print((MULTIBATCH_DATA_DIR / 'machine.txt').read_text())
""")

md(r"""
## Run time vs population size

`leapex` is the default (batches that end at their first exceptional attempt); `leapex-multibatch` is
`Simulation(..., multibatch=True)`.
""")

code(r"""
fig, axes = plt.subplots(4, 3, figsize=(15, 17))
for ax, spec in zip(axes.flat, specs):
    plot_runtimes(spec, ax, VARIANTS, MULTIBATCH_DATA_DIR)
    ax.set_title(f'{spec.name}\n(t = {spec.end_time})', fontsize=10)
axes.flat[-1].axis('off')
fig.tight_layout()
""")

md(r"""
## Speedup from multibatches

The run time without multibatches divided by the run time with them, at each $n$ where both were measured:
values above 1 mean that multibatches are faster.
""")

code(r"""
rows = []
for spec in specs:
    plain = load_runtimes(spec, 'leapex', MULTIBATCH_DATA_DIR)
    multi = load_runtimes(spec, 'leapex-multibatch', MULTIBATCH_DATA_DIR)
    for n in sorted(set(plain) & set(multi)):
        rows.append({'CRN': spec.name, 'n': n, 'leapex (s)': plain[n], 'multibatch (s)': multi[n],
                     'speedup': plain[n] / multi[n]})
table = pd.DataFrame(rows)

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for ax, group in zip(axes, [specs[:5], specs[5:]]):
    for spec in group:
        sub = table[table['CRN'] == spec.name]
        ax.semilogx(sub['n'], sub['speedup'], 'o-', label=spec.name)
    ax.axhline(1, color='gray', lw=1)
    ax.set_xlabel('initial molecular count n')
    ax.grid(True, which='major', alpha=0.3)
    ax.legend(fontsize=8)
axes[0].set_ylabel('run time without / with multibatches')
axes[0].set_title('benchmark CRNs of the batss paper')
p = axes[1].set_title('CRNs that are hard for other methods')
""")

md(r"""
At the largest $n$ where both versions were measured:
""")

code(r"""
pd.set_option('display.float_format', lambda v: f'{v:.3g}')
largest = table.loc[table.groupby('CRN', sort=False)['n'].idxmax()].reset_index(drop=True)
largest['n'] = [f'10^{round(np.log10(n))}' for n in largest['n']]
largest
""")

md(r"""
At large $n$, multibatches make leapex 1.3 to 2.6 times as fast on every CRN except the telegraph model:

* **About 2 times or more** on Rössler-Willamowski, the Oregonator and lattice diffusion. Their batches are
  expensive (more reactions or higher orders in the bounds and the multinomial, and 198 reactions on the
  lattice), so paying for a batch once per 4 exceptional attempts saves the most; lattice diffusion gains
  the most (2.6 times at $n = 10^9$) because its batch cost grows with the batch length.
* **1.3 to 1.7 times** on Dimerization (whose batches are cheapest), Lotka-Volterra, the Brusselator, the
  stiff dimerization and the Schlögl model.
* **1.5 to 1.6 times** on colloidal aggregation and the phase clock, although there many exceptional attempts
  are for *hard* reactions (below): colloidal aggregation has sparsely populated large clusters, and the
  phase clock has leader species of count 0 or 1.
* **No difference** on the telegraph model, on which leapex takes Gillespie steps throughout with or without
  multibatches (the remaining differences there are run-to-run noise).

At small $n$ (up to about $10^4$) both versions mostly take Gillespie steps and the ratios scatter around 1,
also because the two versions follow different trajectories; a few points below 1 there come from runs of
a millisecond or less. Single points in the middle range (such as Dimerization at $n = 10^7$, about 1 ms)
are noisy for the same reason.
""")

md(r"""
## Where the difference comes from

leapex's own counters for the same runs (for the telegraph model, of the last of its 10 trajectories).
*Reactions per batch* counts only reactions executed by batches; the *Gillespie-step fraction* is the
fraction of all reactions executed by Gillespie steps, which leapex takes where batches would be short, and
which multibatches do not change.
""")

code(r"""
def counters(spec, variant):
    path = stats_path(spec, MULTIBATCH_DATA_DIR, variant)
    return json.loads(path.read_text()) if path.exists() else {}

rows = []
for spec in specs:
    by_variant = {v: counters(spec, v) for v in VARIANTS}
    for n in sorted(set(by_variant['leapex']) & set(by_variant['leapex-multibatch']), key=int):
        row = {'CRN': spec.name, 'n': f'10^{round(np.log10(int(n)))}'}
        for v, label in zip(VARIANTS, ['', ' (mb)']):
            s = by_variant[v][n]
            batched = s['reactions'] - s['direct_steps']
            row['reactions/batch' + label] = batched / s['batches'] if s['batches'] else np.nan
            row['exceptional/batch' + label] = s['exceptional_attempts'] / s['batches'] if s['batches'] else np.nan
            row['Gillespie fraction' + label] = s['direct_steps'] / max(s['reactions'], 1)
        s = by_variant['leapex-multibatch'][n]
        row['settlements/exceptional (mb)'] = s['settlements'] / s['exceptional_attempts'] if s['exceptional_attempts'] else np.nan
        rows.append(row)
work = pd.DataFrame(rows)
work[work['n'].isin(['10^4', '10^6', '10^8', '10^10', '10^12'])].reset_index(drop=True)
""")

code(r"""
fig, ax = plt.subplots(figsize=(7, 5))
for spec in specs:
    sub = work[(work['CRN'] == spec.name) & work['reactions/batch'].notna() & work['reactions/batch (mb)'].notna()]
    if len(sub):
        ns = [10 ** int(e.split('^')[1]) for e in sub['n']]
        ax.semilogx(ns, sub['reactions/batch (mb)'] / sub['reactions/batch'], 'o-', label=spec.name)
ax.axhline(2 / (1 - np.exp(-1)), color='k', ls='--', lw=1, label=r'$2/(1 - e^{-1}) \approx 3.16$')
ax.set_xlabel('initial molecular count n')
ax.set_ylabel('reactions per batch, with / without multibatches')
ax.grid(True, which='major', alpha=0.3)
p = ax.legend(fontsize=7, loc='center left', bbox_to_anchor=(1.02, 0.5))
""")

md(r"""
With 4 exceptional attempts per batch instead of 1, the controller makes batches about twice as long
($\delta$ grows about linearly in $H$, so $H\delta$ grows like $H^2$), and a multibatch runs all of its $H$
attempts, where a batch ends at its first exceptional attempt, after $1 - e^{-1} \approx 63\%$ of $H$ on
average. So once counts are large, a multibatch executes about $2/(1 - e^{-1}) \approx 3.16$ times as many
reactions as a batch (dashed line), while costing only somewhat more: its exceptional attempts are decided
by slot lookups, which cost much less than a batch. An exceptional attempt for a *hard* reaction (one
whose reactant counts are within the reach of the batch from zero) cannot use lookups and costs about as
much as a batch; the last column shows how often that happens. On colloidal aggregation and the phase clock
it happens for half or more of the exceptional attempts, so the controller aims for fewer exceptional
attempts per batch (1.2 to 1.6 instead of 4), and batches gain only a factor of about 1.7 to 2 in length.
""")

out = Path(__file__).resolve().parent.parent / "examples" / "multibatch.ipynb"
build_notebook(cells, out, execute="--no-execute" not in sys.argv)
