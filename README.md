# leapex

`leapex` is a Python package implementing *leapex* (fast **ex**act **leap**ing algorithm), a very fast simulation algorithm (described in [ALGORITHM.md](ALGORITHM.md)) for chemical reaction networks. The algorithm was developed in a conversation with GPT, first starting with some older version of GPT, but the prompt producing the algorithm below was with Astra 6.2. I then pointed Claude Opus 5.5 at the conversation and asked it to implement the algorithm in a Rust-backed Python package similar to [`batss`](https://github.com/UC-Davis-molecular-computing/batss).

`leapex` simulates stochastic chemical reaction networks (CRNs) **exactly** — every run is a sample
from the same distribution as Gillespie's stochastic simulation algorithm — while simulating
$\Theta(\sqrt{n})$ reactions at a time instead of one, where $n$ is the scale of the molecular counts.
The time-critical parts are written in Rust; the Python interface is the same as that of
[batss](https://github.com/UC-Davis-molecular-computing/batss).

```python
from leapex import species, Simulation

r, f = species("R F")
lotka_volterra = [
    r >> 2 * r,
    r + f >> 2 * f,
    f >> None,
]
n = 10**9
sim = Simulation({r: n // 2, f: n // 2}, lotka_volterra, seed=0)
sim.run(10.0, 0.02)  # ~3*10^10 reactions, in well under a second
sim.history.plot()
```

## Performance

Run time to simulate the five benchmark CRNs of the batss paper (same reactions, rate constants,
initial conditions, end times and rate conventions as batss's own benchmark) from $n = 10^2$ to
$10^{12}$ molecules, compared with batss and with rebop (a fast Rust implementation of Gillespie's
direct method, timed at its simulation core). At each $n$ the three simulators are measured back to
back; each series stops once a run exceeds 30 seconds.

![run time vs n](benchmark/data/runtimes.png)

At the largest $n$ where all three were measured:

| CRN | $n$ | leapex | batss | rebop | leapex vs batss | leapex vs rebop |
|---|---:|---:|---:|---:|---:|---:|
| Dimerization | $10^{10}$ | 0.037 s | 7.3 s | 51 s | 195× | 1366× |
| Lotka-Volterra | $10^{9}$ | 0.039 s | 2.9 s | 22 s | 76× | 564× |
| Rössler-Willamowski | $10^{6}$ | 0.46 s | 7.4 s | 31 s | 16× | 67× |
| Oregonator | $10^{8}$ | 2.5 s | 94 s | 103 s | 37× | 41× |
| Brusselator | $10^{7}$ | 0.95 s | 90 s | 76 s | 94× | 80× |

leapex's run time grows like $\sqrt{n}$ on every CRN, because each batch costs about the same and
contains $\Theta(\sqrt{n})$ reactions. In particular it has no trouble with the two CRNs on which
batss is no faster than Gillespie (the Oregonator, with its disparate rate constants, and the order-3
Brusselator), since it never simulates passive reactions. At small $n$ (up to about $10^3$, or $10^4$
for the Oregonator) everything takes milliseconds or less, leapex mostly takes Gillespie steps itself, and
rebop's highly optimized direct method is up to about 2-3 times faster; leapex overtakes it between $10^3$ and
$10^5$ depending on the CRN. Details are in [`benchmark/benchmark.ipynb`](https://github.com/UC-Davis-molecular-computing/leapex/blob/main/benchmark/benchmark.ipynb);
measured on one core of an AMD Ryzen 9 7940HS (Zen 4) mini PC (Windows 11), batss 1.0.4, rebop 0.9.1.

## How it works

Each reaction's propensity is bounded above and below by constants $l_r \le a_r(x) \le u_r$ valid for
every configuration $x$ reachable within the next $L$ reactions. Think of a Poisson clock ringing at
rate $U = \sum_r u_r$. Each ring is, with constant probability $l_r/U$, a *guaranteed* occurrence of
reaction $r$, and otherwise an *exceptional* ring whose outcome (some reaction, or nothing) depends on
the current configuration. This is ordinary Poisson thinning, so it reproduces Gillespie kinetics
exactly. Because the guaranteed probabilities do not depend on the configuration:

* the number of guaranteed reactions before the first exceptional ring is **geometric**,
* their reaction counts are **one multinomial** sample (their order never matters),
* the elapsed time is **one Erlang** (gamma) sample,
* the single exceptional ring is then resolved in the configuration where it occurs.

A batch therefore costs $O(m)$ work for $m$ reaction channels however many reactions it contains, and
with $L = \Theta(\sqrt N)$ it contains $\Theta(\sqrt N)$ of them. Stopping at an exact time (e.g. to
record the history) needs no rejection sampling: given the time of the last ring, the earlier rings are
uniformly distributed, so the number before the stopping time is binomial. When the counts that matter
are small, batches get short; once a batch would yield fewer than about 5 reactions, leapex takes ordinary
Gillespie steps instead (also exact, and cheaper there), so it is never much slower than Gillespie.

Unlike batss, leapex does not transform the CRN, so there are no filler species, no passive reactions, no
collision sampling, and no hypoexponential distributions — and no `f128` or other extended-precision
arithmetic: differences of propensities are computed by a telescoping sum with no subtractive
cancellation, so plain `f64` suffices and leapex builds on stable Rust. See [ALGORITHM.md](https://github.com/UC-Davis-molecular-computing/leapex/blob/main/ALGORITHM.md)
for an informal overview with a worked example, the precise algorithm, the argument that it is exact,
the numerics, the complexity analysis, and a comparison with related exact algorithms (RSSA, ER-leap
and batss) and with approximate ones such as [tau-leaping](https://en.wikipedia.org/wiki/Tau-leaping).

## Usage

The interface is the same as 
[`batss`](https://github.com/UC-Davis-molecular-computing/batss#readme);
code written for batss typically runs unchanged with `from leapex import ...`.

* **Species and reactions.** `species('A B C')` returns one `Specie` per name. `>>` separates reactants
  from products, `+` combines species, `2*a` is a stoichiometric coefficient, `None` means no products
  (or no reactants), `|` makes a reaction reversible, `.k(...)` sets the (forward) rate constant (default 1)
  and `.r(...)` the reverse one. `print(sim.reactions)` shows how they were parsed.
* **Rate constants** use the mass-action convention with volume: a reaction with $o$ reactants has its
  rate constant divided by `volume ** (o-1)`, and `volume` defaults to the total initial count $n$, which
  keeps the time scale independent of $n$. The propensity of e.g. $2A + B \to \cdots$ with rate constant
  $k$ is $\frac{k}{V^2} x_A(x_A-1)x_B$, where $x_A$ and $x_B$ are the counts of $A$ and $B$ (the same
  convention as batss and rebop).
* **`Simulation(inits, rxns, seed=None, volume=None, time_units=None)`**, then
  **`sim.run(run_until, history_interval)`**. `run_until` is an amount of time, or a function of the
  configuration dict that returns `True` when the run should stop, or `None` to run until no reaction is
  possible. `history_interval` may be a function of the current time.
* **`sim.history`** is a pandas `DataFrame` of the recorded configurations, indexed by time.
  `sim.config_dict`, `sim.config_array`, `sim.time`, `sim.reset()`, `sim.set_config(...)`.
* **`sim.sample_future_configuration(time, num_samples)`** returns a `DataFrame` of independent samples
  of the configuration `time` units in the future (computed in Rust; the simulation itself is unchanged).
* **Snapshots** (`leapex.snapshot.StatePlotter`, `HistoryPlotter`, `TimeUpdate`) and `sim.snapshot_slider()`
  work as in batss.
* **`sim.stats`** reports the work done: batches, reactions, exceptional rings, and so on.

### Differences from batss

* leapex simulates CRNs only (batss's legacy population-protocol rule formats are not accepted).
* With a seed, a run is exactly reproducible.
* `sim.run(t)` always advances exactly `t` time units, even if the configuration becomes silent
  (it then stays as it is); `sim.run()` stops at the time of the last reaction.
* There are no passive reactions, so there is no `active_fractions`; `sim.stats` reports leapex's own
  counters instead. There is no `simulator_method` or `continuous_time` option: leapex always uses
  its own algorithm, in continuous time.
* `sample_future_configuration` leaves the simulation's configuration unchanged, and
  `sample_silence_time` is implemented.
* Some CRNs that batss cannot simulate work fine, e.g. $2A \to \emptyset$.
* Reactions with no net change (e.g. $A \to A$, $A + B \to A + B$) or with rate constant 0 cannot change
  the configuration, so they are not simulated or counted; a configuration is *silent* when no reaction
  that changes it can occur.
* Mass-action rate units (`.k(..., units=RateConstantUnits.mass_action)`) are converted correctly for
  reactions of any order (batss's conversion is right only for bimolecular reactions, and it rejects
  them on unimolecular ones), and `None` works on either side of `>>` and `|`.
* Optional tuning parameters (none affects correctness): `target_exceptions` (default 1, the expected
  number of exceptional rings per batch that the batch-length controller aims for), `direct_threshold`
  (default 5: below this many expected reactions per batch, use Gillespie steps; 0 = batches only),
  `max_batch_length`, and `batch_length` (a fixed batch length, for testing); batch lengths are limited
  to $2^{40}$.

## Examples and benchmarks

* [`examples/crn_examples.ipynb`](https://github.com/UC-Davis-molecular-computing/leapex/blob/main/examples/crn_examples.ipynb): the five benchmark CRNs of the batss
  paper (Lotka-Volterra, dimerization, Rössler-Willamowski, Oregonator, Brusselator), how the batch size
  grows with $n$, a check of the simulated distribution against the exact one, and three CRNs that mix large and
  small counts.
* [`examples/dsd_oscillator.ipynb`](https://github.com/UC-Davis-molecular-computing/leapex/blob/main/examples/dsd_oscillator.ipynb): the full mechanistic model of the DNA strand
  displacement oscillator of Srinivas et al. (Science 2017), with leak and toehold occlusion (162 species, 495
  reactions): checked against the authors' ODE model and its fit to their data, simulated at small volumes, and timed.
  On one core, leapex simulates it in real time up to about 0.4 nL, and the simplified model of ppsim's example
  (which ppsim can also simulate) up to about 90 µL (`python benchmark/run_dsd_realtime.py` regenerates the timings).
* [`benchmark/benchmark.ipynb`](https://github.com/UC-Davis-molecular-computing/leapex/blob/main/benchmark/benchmark.ipynb): run time of leapex vs batss vs rebop on those
  CRNs, from $n = 10^2$ to $10^{10}$ (`python benchmark/run_benchmarks.py` regenerates the data).

## Installation

```
pip install leapex
```

Wheels are provided for Linux and macOS (x86_64 and arm64) and Windows (x86_64), for CPython 3.10 and
later. To build from source instead you need a stable [Rust toolchain](https://rustup.rs/) and [maturin](https://www.maturin.rs/):

```
pip install maturin
pip install .            # or, for development: maturin develop --release
```

See [CONTRIBUTING.md](https://github.com/UC-Davis-molecular-computing/leapex/blob/main/CONTRIBUTING.md) for development notes (building, tests, benchmarks,
releasing).

## Testing

```
python -m pytest tests            # or: python -m unittest discover -s tests -t .
cargo test --no-default-features  # Rust unit tests (no Python needed)
```

`tests/test_exactness.py` checks that leapex samples from the exact distribution: for a dozen CRNs
(first- to third-order reactions, reversible reactions, catalysts, open and closed systems) it compares
the distribution of the configuration at a fixed time with the exact distribution (closed forms, or the
chemical master equation solved by a matrix exponential) using chi-square tests. Every CRN is run under
settings that force each branch of the algorithm (adaptive and fixed batch lengths from 2 to
$10^4$, many intermediate stops), and against an independent Gillespie implementation (rebop).
[`scripts/mutation_test.py`](https://github.com/UC-Davis-molecular-computing/leapex/blob/main/scripts/mutation_test.py) checks that these tests catch deliberately
introduced subtle bugs (e.g. a clock running 2% fast, bounds valid for one reaction too few, an
off-by-one in a ring count): every mutant is caught.
