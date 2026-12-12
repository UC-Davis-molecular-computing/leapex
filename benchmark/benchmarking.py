"""
Benchmark leapex against batss and rebop on the five CRNs of the batss paper.

The CRN definitions (reactions, rate constants, initial conditions, and benchmark end times) are
copied from batss's ``benchmark/generate_gallery_figures.py``, the authoritative definitions of the
paper's benchmark CRNs. Rate conventions are matched exactly as in batss's own benchmark:
leapex and batss get ``volume=n``; rebop (which has no notion of volume) gets every order-``o``
rate constant divided by ``n ** (o - 1)``.

Each measurement times one simulation from time 0 to the CRN's benchmark end time, excluding the
construction of the simulator. Results are cached in ``data/<CRN>_runtime_<backend>_t<end>.json``
as ``[[n, seconds], ...]`` (the same format batss uses), and leapex's work counters in
``data/<CRN>_stats_leapex_t<end>.json``.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Callable, Iterable

if TYPE_CHECKING:
    import batss
    import leapex
    import pandas as pd
    import rebop
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

DATA_DIR = Path(__file__).resolve().parent / "data"

CRNDefinition = tuple[list[Any], dict[Any, int]]
"""A CRN as (reactions, initial counts), built with either ``leapex`` or ``batss``."""


@dataclass
class CRNSpec:
    """A benchmark CRN: how to build it at a given size, and how long to simulate it."""

    name: str
    """Name used in plots and cache filenames."""

    build: Callable[[ModuleType, int], CRNDefinition]
    """Given the package module (``leapex`` or ``batss``) and the size ``n``, return (reactions,
    initial counts). Simulations use ``volume=n``; a CRN whose rate constants must change with ``n``
    (e.g. so that a single gene copy drives a flux proportional to ``n``) can set them from ``n``."""

    end_time: float
    """Simulated end time of the runtime benchmark."""

    trajectory_end_time: float
    """End time used for trajectory plots."""

    runs: int = 1
    """Number of independent trajectories (seeds ``seed``, ``seed + 1``, ...) whose run times are averaged.
    More than 1 only for a CRN whose amount of work varies a lot from run to run even at large n, such as a
    single gene copy that switches a large flux on and off: a single run would mostly measure its luck."""


def _dimerization(pkg: ModuleType, n: int) -> CRNDefinition:
    """Reversible dimerization M + M <-> D, starting from n monomers."""
    m, d = pkg.species("M D")
    return [(m + m >> d).k(1), (d >> m + m).k(1)], {m: n}


def _lotka_volterra(pkg: ModuleType, n: int) -> CRNDefinition:
    """Lotka-Volterra predator-prey oscillator, starting from n molecules split evenly between prey R
    and predators F."""
    r, f = pkg.species("R F")
    return [(r + f >> 2 * f).k(1), (r >> 2 * r).k(1), (f >> None).k(1)], {r: n // 2, f: n - n // 2}


def _rossler(pkg: ModuleType, n: int) -> CRNDefinition:
    """Rössler-Willamowski chaotic oscillator, starting from n // 3 molecules of each species."""
    y1, y2, y3 = pkg.species("X1 X2 X3")
    rxns = [
        (y1 >> 2 * y1).k(30),
        (2 * y1 >> y1).k(0.5),
        (y2 + y1 >> 2 * y2).k(1),
        (y2 >> None).k(10),
        (y1 + y3 >> None).k(1),
        (y3 >> 2 * y3).k(16.5),
        (2 * y3 >> y3).k(0.5),
    ]
    return rxns, {y1: n // 3, y2: n // 3, y3: n // 3}


def _oregonator(pkg: ModuleType, n: int) -> CRNDefinition:
    """Oregonator model of the Belousov-Zhabotinsky oscillator, with initial counts proportional to
    n."""
    x1, x2, x3 = pkg.species("X1 X2 X3")
    rxns = [
        (x2 >> x1).k(0.0871),
        (x2 + x1 >> None).k(1000),
        (x1 >> 2 * x1 + x3).k(520),
        (2 * x1 >> None).k(40),
        (x3 >> x2).k(443.324),
        (x3 >> None).k(2.676),
    ]
    return rxns, {x1: int(0.0029 * n), x2: int(0.5358 * n), x3: int(0.0034 * n)}


def _brusselator(pkg: ModuleType, n: int) -> CRNDefinition:
    """Brusselator oscillator with an order-3 autocatalytic step, with initial counts proportional to
    n."""
    a, b, x, y = pkg.species("A B X Y")
    rxns = [(a >> a + x).k(1), (2 * x + y >> 3 * x).k(1), (b + x >> b + y).k(1), (x >> None).k(1)]
    return rxns, {a: n, b: 3 * n, x: n, y: n}


SPECS: list[CRNSpec] = [
    CRNSpec("Dimerization", _dimerization, end_time=0.5, trajectory_end_time=2.0),
    CRNSpec("Lotka Volterra", _lotka_volterra, end_time=1.0, trajectory_end_time=20.0),
    CRNSpec("Rössler-Willamowski", _rossler, end_time=1.0, trajectory_end_time=8.0),
    CRNSpec("Oregonator", _oregonator, end_time=1.0, trajectory_end_time=5.0),
    CRNSpec("Order-3 Brusselator", _brusselator, end_time=40.0, trajectory_end_time=20.0),
]

SPEC_BY_NAME = {spec.name: spec for spec in SPECS}

BACKENDS = ("leapex", "batss", "rebop")

LEAPEX_VARIANTS: dict[str, dict[str, Any]] = {"leapex": {}, "leapex-multibatch": {"multibatch": True}}
"""leapex backends and the ``leapex.Simulation`` options they use: "leapex-multibatch" is leapex with
multibatches (ALGORITHM.md §11). Only examples/multibatch.ipynb measures it."""


# --- simulators ---------------------------------------------------------------------------------


def leapex_simulation(spec: CRNSpec, n: int, seed: int = 1, **kwargs: Any) -> leapex.Simulation:
    """leapex simulation of ``spec`` at size ``n`` with ``volume=n``; ``kwargs`` go to
    ``leapex.Simulation``."""
    import leapex

    rxns, init = spec.build(leapex, n)
    return leapex.Simulation(init, rxns, seed=seed, volume=n, **kwargs)


def batss_simulation(spec: CRNSpec, n: int, seed: int = 1) -> batss.Simulation:
    """batss continuous-time CRN simulation of ``spec`` at size ``n`` with ``volume=n``."""
    import batss

    rxns, init = spec.build(batss, n)
    return batss.Simulation(init, rxns, simulator_method="crn", continuous_time=True, seed=seed, volume=n)


def rebop_model(spec: CRNSpec, n: int) -> tuple[rebop.Gillespie, dict[str, int]]:
    """rebop Gillespie object and initial condition, with rates scaled exactly as in batss's benchmark."""
    import leapex
    import rebop

    rxns, init_counts = spec.build(leapex, n)
    model = rebop.Gillespie()
    names: set[str] = set()
    for rxn in leapex.replace_reversible_rxns(rxns):
        reactants = [s.name for s in rxn.reactants.species]
        products = [s.name for s in rxn.products.species]
        names.update(reactants)
        names.update(products)
        model.add_reaction(rxn.rate_constant / n ** (len(reactants) - 1), reactants, products)
    init = {s.name: c for s, c in init_counts.items()}
    for name in names:
        init.setdefault(name, 0)
    return model, init


REBOP_SPARSE_MIN_SPECIES = 5
"""rebop's core (0.9.1) represents reactions densely unless told otherwise, so each propensity costs
time proportional to the number of species. On CRNs with 5 to 100 species its sparse representation
was 1.1x to 38x faster (never slower), and with at most 4 species neither was consistently faster
(0.9x to 1.1x), so the benchmark CRNs of the batss paper (2-4 species) keep rebop's default."""


def rebop_sparse(init: dict[str, int]) -> bool:
    """Whether to run rebop with sparse reactions on a CRN with these species."""
    return len(init) >= REBOP_SPARSE_MIN_SPECIES


def rebop_core_runner(model: Any, init: dict[str, int], end: float, seed: int) -> Callable[[], None]:
    """A function that runs rebop's simulation core from ``init`` to ``end``.

    ``rebop.Gillespie.run`` wraps its Rust core (``model.gillespie``) and then builds an xarray
    ``Dataset`` from the result, which costs about half a millisecond per call regardless of the
    population size -- far more than the whole simulation at small n. leapex's and batss's timed regions
    only record a numpy array, so for a comparison of the simulation algorithms we time rebop's core
    the same way its own ``run`` calls it (with the seed derived the same way, so the trajectory is
    unchanged), excluding the Dataset construction. Falls back to the public ``run`` if the core API
    differs from rebop 0.9's. (The core builds its reaction list at every call, in time proportional to
    reactions times species: about 0.5 s for 10^4 species and 2 * 10^4 reactions, and microseconds for
    small CRNs. It is included in the timing.)
    """
    import numpy as np

    sparse = rebop_sparse(init)
    core = getattr(model, "gillespie", None)
    if core is None or not hasattr(core, "set_init") or not hasattr(core, "run"):
        return lambda: model.run(init, end, 1, rng=seed, sparse=sparse)
    core_seed = np.random.default_rng(seed).integers(np.iinfo(np.uint64).max, dtype=np.uint64)

    def run() -> None:
        """Run rebop's core once from ``init`` to ``end``."""
        core.set_init(init)
        core.run(end, 1, params={}, seed=core_seed, sparse=sparse, var_names=None)

    return run


def make_runner(backend: str, spec: CRNSpec, n: int, seed: int = 1, **kwargs: Any) -> tuple[Callable[[], None], Callable[[], None], Callable[[], dict]]:
    """Return (run, rewind, stats): run simulates [0, end_time]; rewind restores time 0."""
    end = spec.end_time
    if backend in LEAPEX_VARIANTS:
        sim = leapex_simulation(spec, n, seed, **LEAPEX_VARIANTS[backend], **kwargs)

        def run() -> None:
            sim.run(end, end, stopping_interval=end, timer=False)

        def rewind() -> None:
            sim.reset()
            sim.simulator.reset_stats()

        return run, rewind, lambda: dict(sim.stats)
    if backend == "batss":
        sim = batss_simulation(spec, n, seed)

        def run() -> None:
            sim.run(end, end, stopping_interval=end, timer=False)

        def rewind() -> None:
            sim.reset()

        return run, rewind, lambda: {}
    if backend == "rebop":
        model, init = rebop_model(spec, n)
        run = rebop_core_runner(model, init, end, seed)
        return run, lambda: None, lambda: {}
    raise ValueError(f"unknown backend {backend!r}")


# --- measurement ----------------------------------------------------------------------------------


def runtime_path(spec: CRNSpec, backend: str, data_dir: Path = DATA_DIR) -> Path:
    """Path of the JSON file caching ``backend``'s run times on ``spec``."""
    return data_dir / f"{spec.name}_runtime_{backend}_t{spec.end_time}.json"


def stats_path(spec: CRNSpec, data_dir: Path = DATA_DIR, backend: str = "leapex") -> Path:
    """Path of the JSON file caching a leapex backend's work counters on ``spec``, keyed by n."""
    return data_dir / f"{spec.name}_stats_{backend}_t{spec.end_time}.json"


def load_runtimes(spec: CRNSpec, backend: str, data_dir: Path = DATA_DIR) -> dict[int, float]:
    """Cached run times of ``backend`` on ``spec`` as {n: seconds} (empty if none are cached)."""
    path = runtime_path(spec, backend, data_dir)
    if not path.exists():
        return {}
    return {int(n): float(t) for n, t in json.loads(path.read_text())}


def _write_json(path: Path, payload: Any) -> None:
    """Atomically write ``payload`` as JSON to ``path`` (via a temporary file), creating its directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=1)
    tmp = path.with_name(path.name + ".tmp")
    # Retry: Dropbox or antivirus can briefly lock a file just written (os error 32 on Windows).
    for attempt in range(5):
        try:
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)
            return
        except OSError:
            time.sleep(0.2 * (attempt + 1))
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def measure(
    spec: CRNSpec,
    backend: str,
    n: int,
    seed: int = 1,
    min_total_seconds: float = 1.0,
    max_repeats: int = 5,
) -> tuple[float, dict]:
    """Median wall-clock seconds of runs from 0 to ``spec.end_time`` (fast runs are repeated until
    ``min_total_seconds`` have elapsed, at most ``max_repeats`` times), and the last run's leapex stats.

    If ``spec.runs > 1``, the mean over that many independent trajectories (seeds ``seed``, ``seed + 1``,
    ...) instead, each timed by ``measure_trajectory`` within ``min_total_seconds / spec.runs``."""
    if spec.runs > 1:
        results = [
            measure_trajectory(spec, backend, n, seed + i, min_total_seconds / spec.runs, max_repeats)
            for i in range(spec.runs)
        ]
        return statistics.fmean(seconds for seconds, _ in results), results[-1][1]
    run, rewind, stats = make_runner(backend, spec, n, seed)
    times: list[float] = []
    while True:
        rewind()
        t0 = time.perf_counter()
        run()
        times.append(time.perf_counter() - t0)
        if len(times) >= max_repeats or sum(times) >= min_total_seconds:
            break
    return statistics.median(times), stats()


def measure_trajectory(
    spec: CRNSpec,
    backend: str,
    n: int,
    seed: int,
    min_total_seconds: float,
    max_repeats: int = 5,
) -> tuple[float, dict]:
    """Median wall-clock seconds of one trajectory from 0 to ``spec.end_time``, and its leapex stats.

    Each repeat (until ``min_total_seconds`` have elapsed, at most ``max_repeats`` times) runs on a new
    simulator built with ``seed``, so leapex and batss replay the same trajectory, as rebop's core does;
    rewinding a leapex or batss simulator would continue its random state instead."""
    times: list[float] = []
    while True:
        run, _, stats = make_runner(backend, spec, n, seed)
        t0 = time.perf_counter()
        run()
        times.append(time.perf_counter() - t0)
        if len(times) >= max_repeats or sum(times) >= min_total_seconds:
            break
    return statistics.median(times), stats()


def warm_up(backend: str) -> None:
    """Run each backend once on a tiny CRN so first-call costs are not charged to a measurement."""
    spec = SPECS[0]
    run, rewind, _ = make_runner(backend, spec, 1000)
    run()
    rewind()


def benchmark(
    specs: Iterable[CRNSpec],
    backends: Iterable[str],
    pop_sizes: Iterable[int],
    max_seconds: float = 30.0,
    data_dir: Path = DATA_DIR,
    seed: int = 1,
    log: Callable[[str], None] = print,
) -> None:
    """Measure every (CRN, backend, n), caching to JSON as it goes.

    For each CRN the backends are measured interleaved: all backends at one ``n``, then all at the next.
    A laptop's speed drifts by tens of percent with its thermal and power state, so this keeps the
    simulators being compared at each ``n`` under the same conditions. Once a backend's run time exceeds
    ``max_seconds`` it is skipped for larger ``n`` (run time grows with n), and a run predicted (by
    near-linear extrapolation from the previous size) to take more than ``4 * max_seconds`` is skipped
    without running it. Sizes in the requested range that a backend did not measure are removed from its
    cache, so plots never mix measurements from different runs."""
    pop_sizes = sorted(pop_sizes)
    backends = list(backends)
    for backend in backends:
        warm_up(backend)
    for spec in specs:
        data = {b: load_runtimes(spec, b, data_dir) for b in backends}
        all_stats: dict[str, dict[str, dict]] = {}  # leapex backend -> n -> work counters
        for backend in backends:
            if backend in LEAPEX_VARIANTS:
                path = stats_path(spec, data_dir, backend)
                all_stats[backend] = json.loads(path.read_text()) if path.exists() else {}
        previous: dict[str, tuple[int, float]] = {}
        stopped: dict[str, list[int]] = {}  # backend -> sizes it will not measure in this run
        for i, n in enumerate(pop_sizes):
            for backend in backends:
                if backend in stopped:
                    continue
                if backend in previous:
                    n0, t0 = previous[backend]
                    predicted = t0 * (n / n0) ** 0.9
                    if predicted > 4 * max_seconds:
                        log(f"{spec.name:22s} {backend:7s} n=10^{math.log10(n):.1f} predicted {predicted:.0f}s; skipping")
                        stopped[backend] = pop_sizes[i:]
                        continue
                seconds, stats = measure(spec, backend, n, seed)
                previous[backend] = (n, seconds)
                data[backend][n] = seconds
                _write_json(runtime_path(spec, backend, data_dir), [[k, v] for k, v in sorted(data[backend].items())])
                if backend in all_stats:
                    all_stats[backend][str(n)] = stats
                    _write_json(stats_path(spec, data_dir, backend), all_stats[backend])
                extra = ""
                if stats.get("batches"):
                    extra = f"  ({stats['reactions'] / stats['batches']:.1f} reactions/batch)"
                log(f"{spec.name:22s} {backend:7s} n=10^{math.log10(n):<4.1f} {seconds:10.4g} s{extra}")
                if seconds > max_seconds:
                    log(f"{spec.name:22s} {backend:7s} exceeded {max_seconds}s; skipping larger n")
                    stopped[backend] = pop_sizes[i + 1 :]
        for backend, skipped in stopped.items():
            for m in skipped:
                data[backend].pop(m, None)
                if backend in all_stats:
                    all_stats[backend].pop(str(m), None)
            _write_json(runtime_path(spec, backend, data_dir), [[k, v] for k, v in sorted(data[backend].items())])
            if backend in all_stats:
                _write_json(stats_path(spec, data_dir, backend), all_stats[backend])


# --- plotting -------------------------------------------------------------------------------------

STYLE = {
    "leapex": dict(marker="o", color="#1b7837"),
    "batss": dict(marker="s", color="#2166ac"),
    "rebop": dict(marker="^", color="#b2182b"),
    "leapex-multibatch": dict(marker="D", color="#762a83"),
}


def plot_runtimes(
    spec: CRNSpec, ax: Axes | None = None, backends: Iterable[str] = BACKENDS, data_dir: Path = DATA_DIR
) -> Axes:
    """Log-log plot of each backend's cached run time on ``spec`` against n, on ``ax`` (or a new
    figure)."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    for backend in backends:
        data = load_runtimes(spec, backend, data_dir)
        if not data:
            continue
        ns = sorted(data)
        ax.loglog(ns, [data[n] for n in ns], label=backend, **STYLE.get(backend, {}))
    ax.set_xlabel("initial molecular count n")
    ax.set_ylabel("run time (s)")
    ax.set_title(f"{spec.name} (t = {spec.end_time})")
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(loc="upper left")
    return ax


def plot_all_runtimes(
    path: Path | None = None, backends: Iterable[str] = BACKENDS, data_dir: Path = DATA_DIR
) -> Figure:
    """Grid of run-time plots, one per benchmark CRN, saved to ``path`` if given."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, spec in zip(axes.flat, SPECS):
        plot_runtimes(spec, ax, backends, data_dir)
    axes.flat[-1].axis("off")
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, bbox_inches="tight", dpi=120)
    return fig


def speedup_table(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """DataFrame of run times and leapex's speedup over batss and rebop, per CRN and n."""
    import pandas as pd

    rows = []
    for spec in SPECS:
        runtimes = {b: load_runtimes(spec, b, data_dir) for b in BACKENDS}
        for n in sorted(set().union(*[set(d) for d in runtimes.values()])):
            row: dict[str, Any] = {"CRN": spec.name, "n": n}
            for b in BACKENDS:
                row[f"{b} (s)"] = runtimes[b].get(n, float("nan"))
            row["leapex vs batss"] = row["batss (s)"] / row["leapex (s)"]
            row["leapex vs rebop"] = row["rebop (s)"] / row["leapex (s)"]
            rows.append(row)
    return pd.DataFrame(rows)
