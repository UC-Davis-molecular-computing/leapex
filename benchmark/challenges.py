"""
CRNs that are known to be hard for other stochastic simulation methods (GitHub issue #1).

Each CRN is a *family* with one parameter that sets how hard it is (stiffness,
gene copy number, number of species). The family's default member is benchmarked like the main
benchmark (run time vs n); a *sweep* times every member at a fixed n.

Rate conventions and runners are those of ``benchmarking.py``: leapex and batss get ``volume=n``,
rebop gets every order-``o`` rate constant divided by ``n ** (o - 1)``. Results are cached in the same
JSON formats, under ``data/challenges/`` (run time vs n) and ``data/challenges/sweeps/`` (sweeps), so
they never mix with the batss-paper benchmark.
"""

from __future__ import annotations

import json
import math
import statistics
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Callable, Iterable

from benchmarking import (
    BACKENDS,
    DATA_DIR,
    STYLE,
    CRNDefinition,
    CRNSpec,
    _write_json,
    batss_simulation,
    benchmark,
    leapex_simulation,
    load_runtimes,
    measure,
    plot_runtimes,
    rebop_model,
    rebop_sparse,
    runtime_path,
    stats_path,
)

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

CHALLENGE_DATA_DIR = DATA_DIR / "challenges"
SWEEP_DATA_DIR = CHALLENGE_DATA_DIR / "sweeps"
DEFAULT_SWEEP_N = 10**6

Build = Callable[[ModuleType, int], CRNDefinition]
"""A ``CRNSpec.build`` function: (package module, n) -> (reactions, initial counts)."""


# --- the CRN families -----------------------------------------------------------------------------

DIMERIZATION_N0 = 1198
"""Reference size of the stiff decaying dimerization: x1(0) + x2(0) = 400 + 798 (Rathinam et al. 2003)."""


def _stiff_dimerization(stiffness: float) -> Build:
    """Decaying-dimerizing reactions (Gillespie 2001) with the stiff rate constants of Rathinam,
    Petzold, Cao & Gillespie (2003, Sec. V.A): c = (1, 10, 1000, 0.1), x(0) = (400, 798, 0) on the
    slow manifold, simulated on [0, 0.2] (about 310,000 SSA steps).

    Their dimerization propensity is (c2/2) x1 (x1 - 1) = 5 x1 (x1 - 1); here it is (k2/V) x1 (x1 - 1)
    with V = n, so k2 = 5 * DIMERIZATION_N0 reproduces the published system exactly at
    n = DIMERIZATION_N0. Other n scale the initial counts, so the ODE limit is the same for every n.

    ``stiffness`` multiplies c2 and c3, the fast reversible dimerization. Their ratio, hence the slow
    manifold x2 = (c2 / 2 c3) x1 (x1 - 1) and the initial condition on it, do not change; only the fast
    relaxation rate (about 9000 * stiffness, against slow rates 1 and 0.1) and the number of fast
    reactions per unit time do. stiffness = 1 is the published problem; stiffness = 0.001 is not stiff.
    """

    def build(pkg: ModuleType, n: int) -> CRNDefinition:
        """The stiff dimerization at size ``n``, with x(0) on the slow manifold."""
        s1, s2, s3 = pkg.species("S1 S2 S3")
        rxns = [
            (s1 >> None).k(1),
            (2 * s1 >> s2).k(5 * DIMERIZATION_N0 * stiffness),
            (s2 >> 2 * s1).k(1000 * stiffness),
            (s2 >> s3).k(0.1),
        ]
        x1 = round(n * 400 / DIMERIZATION_N0)
        return rxns, {s1: x1, s2: n - x1}

    return build


def _telegraph(gene_copies: int) -> Build:
    """Two-state ("telegraph") model of gene expression (Peccoud & Ycart 1995): each of the
    ``gene_copies`` gene copies switches off <-> on at rates 1, an on copy transcribes mRNA M, and each
    M decays at rate 1.

    The transcription rate constant 2 n / gene_copies makes the mean mRNA count
    gene_copies * P(on) * k_tx = n (M starts there), so the flux grows with n while the number of gene
    copies does not: with one copy, a reaction with propensity 2n turns on and off about once per unit
    time. All reactions are unimolecular, so the volume plays no role.
    """

    def build(pkg: ModuleType, n: int) -> CRNDefinition:
        """The telegraph model at size ``n``, with half the gene copies on and n mRNAs."""
        g_off, g_on, m = pkg.species("Goff Gon M")
        rxns = [
            (g_off >> g_on).k(1),
            (g_on >> g_off).k(1),
            (g_on >> g_on + m).k(2 * n / gene_copies),
            (m >> None).k(1),
        ]
        return rxns, {g_off: gene_copies // 2, g_on: gene_copies - gene_copies // 2, m: n}

    return build


def _lattice_diffusion(voxels: int) -> Build:
    """Diffusion on a 1D lattice of ``voxels`` voxels with reflecting ends: X_i -> X_{i+1} and
    X_{i+1} -> X_i at rate 1, starting from n molecules spread uniformly (n / voxels per voxel).

    This is the reaction-diffusion master equation without reactions, the simplest large, weakly
    coupled network: 2 (voxels - 1) reactions, each affecting at most 4 others. It is the setting of the
    next-subvolume method (Elf & Ehrenberg 2004) and close to the linear-chain benchmark of Ramaswamy,
    González-Segredo & Sbalzarini (2009).
    """

    def build(pkg: ModuleType, n: int) -> CRNDefinition:
        """The lattice with n molecules spread as evenly as possible over the voxels."""
        xs = pkg.species(" ".join(f"X{i}" for i in range(voxels)))
        rxns = []
        for left, right in zip(xs, xs[1:]):
            rxns.append((left >> right).k(1))
            rxns.append((right >> left).k(1))
        base, extra = divmod(n, voxels)
        return rxns, {x: base + (1 if i < extra else 0) for i, x in enumerate(xs)}

    return build


def _colloidal_aggregation(sizes: int) -> Build:
    """Colloidal aggregation (Ramaswamy, González-Segredo & Sbalzarini 2009): clusters S1..S<sizes>,
    S_i + S_j -> S_{i+j} for i <= j, i + j <= sizes, and S_p -> S_i + S_{p-i} for 1 <= i <= p/2, every
    rate constant 1 (in this package's convention), starting from n monomers.

    About sizes**2 / 2 reactions, strongly coupled (a change of S_i affects O(sizes) reactions). The
    stationary concentrations are c_k = c**k with c = (3 - sqrt 5)/2 = 0.38, so only about ln(n) sizes
    are populated; the others are empty most of the time but can be produced.
    """

    def build(pkg: ModuleType, n: int) -> CRNDefinition:
        """The aggregation network starting from n monomers."""
        s = pkg.species(" ".join(f"S{k}" for k in range(1, sizes + 1)))  # s[k - 1] is S_k

        def pair(i: int, j: int) -> Any:
            """The reactant/product expression S_i + S_j (2 S_i if i == j)."""
            return 2 * s[i - 1] if i == j else s[i - 1] + s[j - 1]

        rxns = []
        for i in range(1, sizes // 2 + 1):
            for j in range(i, sizes - i + 1):
                rxns.append((pair(i, j) >> s[i + j - 1]).k(1))
        for p in range(2, sizes + 1):
            for i in range(1, p // 2 + 1):
                rxns.append((s[p - 1] >> pair(i, p - i)).k(1))
        return rxns, {s[0]: n}

    return build


def _schlogl(pkg: ModuleType, n: int) -> CRNDefinition:
    """Schlögl's bistable model (Schlögl 1972) with its commonly used parameters: c = (3e-7, 1e-4,
    1e-3, 3.5), buffered N_A = 1e5 and N_B = 2e5, propensities (c1/2) N_A x(x-1), (c2/6) x(x-1)(x-2),
    c3 N_B and c4 x, and x(0) = 250, the unstable state between the stable states near 85 and 565.

    Here A and B are catalysts with A = B = x(0) = n/3, and the rate constants reproduce the classic
    propensities exactly at n = 750 (where x(0) = 250) with V = n:
    (k1/V^2) A x(x-1) = 0.015 x(x-1) needs k1 = 3 * 0.015 * 750 = 33.75;
    (k2/V^2) x(x-1)(x-2) = (1e-4/6) x(x-1)(x-2) needs k2 = (1e-4/6) * 750**2 = 9.375;
    k3 B = c3 N_B = 200 needs k3 = 0.8; k4 = c4 = 3.5.
    """
    a, b, x = pkg.species("A B X")
    rxns = [
        (a + 2 * x >> a + 3 * x).k(33.75),
        (3 * x >> 2 * x).k(9.375),
        (b >> b + x).k(0.8),
        (x >> None).k(3.5),
    ]
    third = n // 3
    return rxns, {a: third, b: third, x: n - 2 * third}


def phase_ahead(j: int, i: int, phases: int) -> bool:
    """Whether phase j is ahead of phase i on the circle of ``phases`` phases: 1 <= (j - i) mod phases
    <= (phases - 1) // 2."""
    return 1 <= (j - i) % phases <= (phases - 1) // 2


def _phase_clock(phases: int) -> Build:
    """Leader-driven phase clock (Angluin, Aspnes & Eisenstat 2006, "Fast computation by population
    protocols with a leader"): one leader L_i and n - 1 followers F_i, each in a phase i mod ``phases``,
    all starting in phase 0, every rate constant 1:

    * F_i + F_j -> 2 F_j for j ahead of i (followers adopt the later phase),
    * L_i + F_j -> L_i + F_i for i ahead of j (so does a follower that meets the leader),
    * L_i + F_i -> L_{i+1} + F_{i+1} + C (the leader advances when it meets a follower in its own phase).

    "Ahead" is the circular comparison of :func:`phase_ahead`. C counts the leader's advances; it is
    never a reactant, so it affects no propensity. The leader waits until most followers have reached
    its phase, so a phase lasts about ln n + O(1) time units and takes about n reactions.

    The leader is a single molecule whose species changes at every advance: the propensities of its
    reactions are about 1, against about n for the epidemic reactions between two follower phases.
    """

    def build(pkg: ModuleType, n: int) -> CRNDefinition:
        """The phase clock with n agents: the leader and n - 1 followers, all in phase 0."""
        fs = pkg.species(" ".join(f"F{i}" for i in range(phases)))
        ls = pkg.species(" ".join(f"L{i}" for i in range(phases)))
        (c,) = pkg.species("C")
        rxns = []
        for i in range(phases):
            for j in range(phases):
                if phase_ahead(j, i, phases):
                    rxns.append((fs[i] + fs[j] >> 2 * fs[j]).k(1))
                    rxns.append((ls[j] + fs[i] >> ls[j] + fs[j]).k(1))
            nxt = (i + 1) % phases
            rxns.append((ls[i] + fs[i] >> ls[nxt] + fs[nxt] + c).k(1))
        return rxns, {fs[0]: n - 1, ls[0]: 1}

    return build


@dataclass(frozen=True)
class Family:
    """A family of challenge CRNs with one parameter that sets how hard it is, and how to benchmark it."""

    key: str
    """Name on the command line."""

    title: str
    """Name in plots and cache filenames."""

    challenge: str
    """What makes this CRN hard, in one line."""

    make_build: Callable[[Any], Build]
    """Parameter value -> ``CRNSpec.build``."""

    end_time: float
    """Simulated end time of the runtime benchmark."""

    trajectory_end_time: float
    """End time used for trajectory plots."""

    symbol: str = ""
    """Symbol of the parameter in spec names (empty for a CRN without a parameter)."""

    param_label: str = ""
    """Axis label of the parameter in sweep plots."""

    default: float = 0
    """Parameter value used for run time vs n."""

    sweep_values: tuple[float, ...] = ()
    """Parameter values of a sweep, in order of increasing expected cost: once a backend's run
    exceeds the time limit, it skips the remaining values."""

    runs: int = 1
    """Independent trajectories whose run times are averaged in each measurement (``CRNSpec.runs``)."""

    def spec(self, value: float | None = None) -> CRNSpec:
        """The member of the family with parameter ``value`` (default: ``self.default``)."""
        if not self.symbol:
            return CRNSpec(self.title, self.make_build(None), self.end_time, self.trajectory_end_time, self.runs)
        if value is None:
            value = self.default
        name = f"{self.title} ({self.symbol}={value:g})"
        return CRNSpec(name, self.make_build(value), self.end_time, self.trajectory_end_time, self.runs)


FAMILIES: list[Family] = [
    Family(
        "stiff-dimerization",
        "Stiff decaying dimerization",
        "fast reversible dimerization in partial equilibrium beside slow reactions (stiffness)",
        _stiff_dimerization,
        end_time=0.2,
        trajectory_end_time=2.0,
        symbol="s",
        param_label="stiffness s (factor on the fast rate constants)",
        default=1,
        sweep_values=(0.001, 0.01, 0.1, 1, 10, 100),
    ),
    Family(
        "telegraph",
        "Telegraph gene expression",
        "g gene copies gate a reaction with propensity ~n (small counts and disparate rates)",
        _telegraph,
        end_time=1.0,
        trajectory_end_time=10.0,
        symbol="g",
        param_label="gene copies g",
        default=1,
        sweep_values=(100000, 10000, 1000, 100, 10, 1),
        # With few gene copies, how long they happen to be on sets the amount of work: with g = 1, from about
        # 0.63 n (the copy switches off at once) to 3.37 n (it stays on) reactions in [0, 1] at any n, so a
        # single run would mostly measure its luck.
        runs=10,
    ),
    Family(
        "lattice-diffusion",
        "Lattice diffusion",
        "many species (q voxels with n/q molecules each), weakly coupled",
        _lattice_diffusion,
        end_time=1.0,
        trajectory_end_time=1.0,
        symbol="q",
        param_label="voxels q",
        default=100,
        sweep_values=(10, 30, 100, 300, 1000, 3000, 10000),
    ),
    Family(
        "colloidal-aggregation",
        "Colloidal aggregation",
        "about q^2/2 strongly coupled reactions, most species sparsely populated",
        _colloidal_aggregation,
        end_time=1.0,
        trajectory_end_time=5.0,
        symbol="q",
        param_label="largest cluster size q",
        default=20,
        sweep_values=(5, 10, 20, 40, 80, 160),
    ),
    Family(
        "schlogl",
        "Schlögl",
        "bistable with rare switching (an accuracy challenge for approximate methods), trimolecular",
        lambda _: _schlogl,
        end_time=1.0,
        trajectory_end_time=10.0,
    ),
    Family(
        "phase-clock",
        "Leader-driven phase clock",
        "one leader molecule, whose reactions have propensity ~1, advances m phases spread by epidemics",
        _phase_clock,
        # about ln n + 1 time units per phase: from 15 phases at n = 10^2 to 3 at 10^12
        end_time=100.0,
        trajectory_end_time=100.0,
        symbol="m",
        param_label="phases m",
        default=7,
    ),
]

FAMILY_BY_KEY = {family.key: family for family in FAMILIES}

ALL_BACKENDS = BACKENDS


# --- parameter sweeps -----------------------------------------------------------------------------


def _drop_cached(spec: CRNSpec, backend: str, n: int, data_dir: Path) -> None:
    """Remove the cached run time (and leapex stats) of ``spec`` at ``n``, if any."""
    runtimes = load_runtimes(spec, backend, data_dir)
    if runtimes.pop(n, None) is not None:
        _write_json(runtime_path(spec, backend, data_dir), [[k, v] for k, v in sorted(runtimes.items())])
    path = stats_path(spec, data_dir)
    if backend == "leapex" and path.exists():
        stats = json.loads(path.read_text())
        if stats.pop(str(n), None) is not None:
            _write_json(path, stats)


def benchmark_sweep(
    family: Family,
    backends: Iterable[str],
    n_values: Iterable[int],
    max_seconds: float = 30.0,
    data_dir: Path = SWEEP_DATA_DIR,
    seed: int = 1,
    log: Callable[[str], None] = print,
) -> None:
    """Time every member of ``family`` at each n in ``n_values``, caching like ``benchmark``.

    For each n the backends are measured interleaved (all backends at one parameter value, then all at
    the next). The values are in order of increasing expected cost, so once a backend's run exceeds
    ``max_seconds`` it skips the remaining values at that n, and their cached results are removed so that
    plots never mix measurements from different runs. A run that raises (e.g. a simulator that cannot
    build a CRN this large) is reported and also stops that backend at that n."""
    backends = list(backends)
    for n in sorted(n_values):
        stopped: set[str] = set()
        for value in family.sweep_values:
            spec = family.spec(value)
            for backend in backends:
                if backend in stopped:
                    _drop_cached(spec, backend, n, data_dir)
                    continue
                label = f"{spec.name:40s} {backend:16s} n=10^{math.log10(n):<4.1f}"
                try:
                    seconds, stats = measure(spec, backend, n, seed)
                except Exception as exc:  # report and go on: a long unattended run should not die here
                    log(f"{label} FAILED: {exc!r}; skipping larger {family.symbol}")
                    _drop_cached(spec, backend, n, data_dir)
                    stopped.add(backend)
                    continue
                runtimes = load_runtimes(spec, backend, data_dir)
                runtimes[n] = seconds
                _write_json(runtime_path(spec, backend, data_dir), [[k, v] for k, v in sorted(runtimes.items())])
                extra = ""
                if backend == "leapex":
                    path = stats_path(spec, data_dir)
                    all_stats = json.loads(path.read_text()) if path.exists() else {}
                    all_stats[str(n)] = stats
                    _write_json(path, all_stats)
                    work = leapex_work(stats)
                    extra = f"  ({work['reactions/batch']:.1f} reactions/batch, {work['Gillespie-step fraction']:.0%} Gillespie steps)"
                log(f"{label} {seconds:10.4g} s{extra}")
                if seconds > max_seconds:
                    log(f"{label} exceeded {max_seconds}s; skipping larger {family.symbol}")
                    stopped.add(backend)


def sweep_runtimes(family: Family, backend: str, n: int, data_dir: Path = SWEEP_DATA_DIR) -> dict[float, float]:
    """Cached run time of each member of ``family`` at ``n``: {parameter value: seconds}."""
    out = {}
    for value in family.sweep_values:
        seconds = load_runtimes(family.spec(value), backend, data_dir).get(n)
        if seconds is not None:
            out[value] = seconds
    return out


def leapex_work(stats: dict) -> dict[str, float]:
    """Summary of leapex's counters: reactions, reactions per batch (counting only reactions simulated
    by batches), and the fraction of reactions simulated by Gillespie steps in direct-method mode."""
    reactions = stats.get("reactions", 0)
    batches = stats.get("batches", 0)
    direct = stats.get("direct_steps", 0)
    return {
        "reactions": reactions,
        "reactions/batch": (reactions - direct) / batches if batches else math.nan,
        "Gillespie-step fraction": direct / reactions if reactions else math.nan,
    }


def _load_stats(spec: CRNSpec, data_dir: Path) -> dict[int, dict]:
    """Cached leapex work counters of ``spec`` as {n: stats} (empty if none are cached)."""
    path = stats_path(spec, data_dir)
    if not path.exists():
        return {}
    return {int(n): s for n, s in json.loads(path.read_text()).items()}


# --- do the simulators agree? ---------------------------------------------------------------------

CHECK_N = {
    "stiff-dimerization": DIMERIZATION_N0,  # exactly the published system
    "telegraph": 200,  # batss is very slow on this CRN, so keep it small
    "lattice-diffusion": 1000,
    "colloidal-aggregation": 1000,
    "schlogl": 750,  # exactly the classic system
    "phase-clock": 300,
}


def final_counts(backend: str, spec: CRNSpec, n: int, runs: int, seed: int = 1) -> list[dict[str, int]]:
    """Configurations at ``spec.end_time`` of ``runs`` independent simulations, as {name: count}."""
    end = spec.end_time
    if backend == "rebop":
        model, init = rebop_model(spec, n)
        out = []
        for i in range(runs):
            ds = model.run(init, end, 1, rng=seed + i, sparse=rebop_sparse(init))
            out.append({name: int(ds[name].values[-1]) for name in init})
        return out
    if backend == "batss":
        sim = batss_simulation(spec, n, seed)
    elif backend == "leapex":
        sim = leapex_simulation(spec, n, seed)
    else:
        raise ValueError(f"unknown backend {backend!r}")
    out = []
    for _ in range(runs):
        sim.reset()  # the random state carries on, so the runs are independent
        sim.run(end, end, stopping_interval=end, timer=False)
        out.append({str(s): int(c) for s, c in sim.config_dict.items()})
    return out


def species_names(spec: CRNSpec, n: int) -> list[str]:
    """Names of the species of the CRN itself (batss's configurations also contain the species that
    its transformation of the CRN adds, such as the catalyst K)."""
    import leapex

    rxns, init = spec.build(leapex, n)
    names = {str(s) for rxn in rxns for s in (*rxn.reactants.species, *rxn.products.species)}
    return sorted(names | {str(s) for s in init})


def _worst_z(a: list[dict[str, int]], b: list[dict[str, int]], names: Iterable[str]) -> tuple[float, str]:
    """The largest |z| over the species ``names`` of a two-sample test for equal means, and that species."""
    worst, worst_name = 0.0, ""
    for name in names:
        xa = [s.get(name, 0) for s in a]
        xb = [s.get(name, 0) for s in b]
        ma, mb = statistics.fmean(xa), statistics.fmean(xb)
        se = math.sqrt(statistics.variance(xa) / len(xa) + statistics.variance(xb) / len(xb))
        z = 0.0 if ma == mb else (abs(ma - mb) / se if se > 0 else math.inf)
        if z > worst:
            worst, worst_name = z, name
    return worst, worst_name


def check_backends(
    backends: list[str],
    families: Iterable[Family] = FAMILIES,
    runs: int = 100,
    threshold: float = 5.0,
    log: Callable[[str], None] = print,
) -> bool:
    """Check that the backends simulate the same CRNs: compare the mean count of every species at the
    end time with the first backend's, by a two-sample z test on ``runs`` runs each (no timing). A
    mismatch means a rate or convention error in a CRN definition or a backend adapter, which would make
    the timings incomparable. Returns True if every |z| is below ``threshold``."""
    ok = True
    reference = backends[0]
    for family in families:
        spec = family.spec()
        n = CHECK_N[family.key]
        samples = {backend: final_counts(backend, spec, n, runs) for backend in backends}
        names = species_names(spec, n)
        for backend in backends[1:]:
            z, name = _worst_z(samples[reference], samples[backend], names)
            verdict = "ok" if z < threshold else "MISMATCH"
            ok &= z < threshold
            log(f"{spec.name:40s} n={n:<6d} {reference} vs {backend:16s} largest |z| = {z:5.2f} ({name}): {verdict}")
    return ok


# --- quick end-to-end test ------------------------------------------------------------------------


def smoke(backends: list[str], log: Callable[[str], None] = print) -> Path:
    """Run every part of the challenge benchmark at tiny sizes into a new temporary directory (not
    ``data/``), to check that everything works on a new machine. Returns that directory."""
    out = Path(tempfile.mkdtemp(prefix="leapex-challenges-smoke-"))
    benchmark([f.spec() for f in FAMILIES], backends, [100, 1000], max_seconds=2.0, data_dir=out, log=log)
    for family in FAMILIES:
        if family.sweep_values:
            benchmark_sweep(family, backends, [1000], max_seconds=2.0, data_dir=out / "sweeps", log=log)
    write_outputs(out, out / "sweeps", [1000], backends)
    return out


# --- plots and tables -----------------------------------------------------------------------------


def plot_reactions_per_batch(specs: Iterable[CRNSpec], ax: Axes, data_dir: Path = CHALLENGE_DATA_DIR) -> Axes:
    """leapex's reactions per batch vs n (runs with at least 10 batches); a CRN that never got there is
    listed in the legend as taking Gillespie steps only."""
    import numpy as np

    unbatched = []
    for spec in specs:
        stats = _load_stats(spec, data_dir)
        ns = sorted(n for n, s in stats.items() if s.get("batches", 0) >= 10)
        if ns:
            ax.loglog(ns, [leapex_work(stats[n])["reactions/batch"] for n in ns], "o-", label=spec.name)
        elif stats:
            unbatched.append(spec.name)
    ns = np.logspace(2, 12, 11)
    ax.loglog(ns, np.sqrt(ns), "k--", lw=1, label=r"$\sqrt{n}$")
    for name in unbatched:  # after the curves, so that they keep their colors
        ax.plot([], [], " ", label=f"{name}: Gillespie steps only")
    ax.set_xlabel("initial molecular count n")
    ax.set_ylabel("reactions per batch")
    ax.set_title("leapex: reactions per batch")
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(fontsize=7)
    return ax


def plot_challenge_runtimes(
    path: Path | None = None, backends: Iterable[str] = ALL_BACKENDS, data_dir: Path = CHALLENGE_DATA_DIR
) -> Figure:
    """Run time vs n of each family's default member."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, family in zip(axes.flat, FAMILIES):
        plot_runtimes(family.spec(), ax, backends, data_dir)
        parameter = f"{family.symbol} = {family.default:g}, " if family.symbol else ""
        ax.set_title(f"{family.title} ({parameter}t = {family.end_time})")
        if family.runs > 1:
            ax.text(0.98, 0.03, f"mean of {family.runs} runs per point", transform=ax.transAxes, ha="right", va="bottom")
    for ax in axes.flat[len(FAMILIES):]:
        ax.axis("off")
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, bbox_inches="tight", dpi=120)
    return fig


def plot_sweep(
    family: Family,
    n: int,
    ax: Axes | None = None,
    backends: Iterable[str] = ALL_BACKENDS,
    data_dir: Path = SWEEP_DATA_DIR,
) -> Axes:
    """Run time of each member of ``family`` at ``n``."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    for backend in backends:
        data = sweep_runtimes(family, backend, n, data_dir)
        if data:
            values = sorted(data)
            ax.loglog(values, [data[v] for v in values], label=backend, **STYLE.get(backend, {}))
    ax.set_xlabel(family.param_label)
    ax.set_ylabel("run time (s)")
    ax.set_title(f"{family.title} (n = 10^{math.log10(n):g}, t = {family.end_time})")
    if family.runs > 1:
        ax.text(0.98, 0.03, f"mean of {family.runs} runs per point", transform=ax.transAxes, ha="right", va="bottom")
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(loc="best")
    return ax


def plot_sweep_work(family: Family, n: int, ax: Axes, data_dir: Path = SWEEP_DATA_DIR) -> Axes:
    """leapex's reactions per batch and Gillespie-step fraction for each member of ``family`` at ``n``."""
    values, per_batch, fraction = [], [], []
    for value in family.sweep_values:
        stats = _load_stats(family.spec(value), data_dir).get(n)
        if stats:
            work = leapex_work(stats)
            values.append(value)
            per_batch.append(work["reactions/batch"])
            fraction.append(work["Gillespie-step fraction"])
    green, gray = STYLE["leapex"]["color"], "#888888"
    ax.loglog(values, per_batch, "o-", color=green)
    ax.set_xlabel(family.param_label)
    ax.set_ylabel("leapex reactions per batch (circles)", color=green)
    ax.tick_params(axis="y", colors=green, which="both")
    ax.grid(True, which="major", alpha=0.3)
    twin = ax.twinx()
    twin.semilogx(values, fraction, "s--", color=gray)
    twin.set_ylim(-0.05, 1.05)
    twin.set_ylabel("Gillespie-step fraction (squares)", color=gray)
    twin.tick_params(axis="y", colors=gray)
    ax.set_title(f"leapex work, {family.title}")
    return ax


def plot_all_sweeps(
    n: int, path: Path | None = None, backends: Iterable[str] = ALL_BACKENDS, data_dir: Path = SWEEP_DATA_DIR
) -> Figure:
    """Grid of sweep plots at ``n``: run times (top row) and leapex's work (bottom row) for each family
    with a sweep, saved to ``path`` if given."""
    import matplotlib.pyplot as plt

    families = [f for f in FAMILIES if f.sweep_values]
    fig, axes = plt.subplots(2, len(families), figsize=(5.5 * len(families), 9), squeeze=False)
    for j, family in enumerate(families):
        plot_sweep(family, n, axes[0, j], backends, data_dir)
        plot_sweep_work(family, n, axes[1, j], data_dir)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, bbox_inches="tight", dpi=120)
    return fig


def _times_row(row: dict[str, Any], runtimes: dict[str, float | None], stats: dict | None) -> dict[str, Any]:
    """Add to ``row`` each backend's run time (NaN if missing), leapex's speedups over batss and rebop,
    and leapex's work from ``stats``; return ``row``."""
    for backend, seconds in runtimes.items():
        row[f"{backend} (s)"] = math.nan if seconds is None else seconds
    for other in ("batss", "rebop"):
        if other in runtimes:
            row[f"leapex vs {other}"] = row[f"{other} (s)"] / row.get("leapex (s)", math.nan)
    if stats:
        work = leapex_work(stats)
        row["leapex reactions/batch"] = work["reactions/batch"]
        row["leapex Gillespie-step fraction"] = work["Gillespie-step fraction"]
    return row


def runtime_table(backends: Iterable[str] = ALL_BACKENDS, data_dir: Path = CHALLENGE_DATA_DIR) -> pd.DataFrame:
    """DataFrame of run time vs n for each family's default member, with leapex's speedups and work."""
    import pandas as pd

    backends = list(backends)
    rows = []
    for family in FAMILIES:
        spec = family.spec()
        runtimes = {b: load_runtimes(spec, b, data_dir) for b in backends}
        stats = _load_stats(spec, data_dir)
        for n in sorted(set().union(*runtimes.values())):
            rows.append(_times_row({"CRN": spec.name, "n": n}, {b: runtimes[b].get(n) for b in backends}, stats.get(n)))
    return pd.DataFrame(rows)


def sweep_table(n: int, backends: Iterable[str] = ALL_BACKENDS, data_dir: Path = SWEEP_DATA_DIR) -> pd.DataFrame:
    """DataFrame of the sweeps at ``n``: run times, leapex's speedups and work, per parameter value."""
    import pandas as pd

    backends = list(backends)
    rows = []
    for family in FAMILIES:
        for value in family.sweep_values:
            spec = family.spec(value)
            runtimes = {b: load_runtimes(spec, b, data_dir).get(n) for b in backends}
            if all(t is None for t in runtimes.values()):
                continue
            row = {"CRN": family.title, "parameter": family.symbol, "value": value, "n": n}
            rows.append(_times_row(row, runtimes, _load_stats(spec, data_dir).get(n)))
    return pd.DataFrame(rows)


def _markdown(table: pd.DataFrame) -> str:
    """``table`` as a Markdown table, without its all-NaN columns (or "(no data)" if it is empty)."""
    table = table.dropna(axis=1, how="all")  # backends that were not measured
    return table.to_markdown(index=False, floatfmt=".4g") if len(table) else "(no data)"


def write_outputs(
    data_dir: Path = CHALLENGE_DATA_DIR,
    sweep_dir: Path = SWEEP_DATA_DIR,
    sweep_ns: Iterable[int] = (DEFAULT_SWEEP_N,),
    backends: Iterable[str] = ALL_BACKENDS,
) -> None:
    """Plots (``runtimes.png``, ``reactions_per_batch.png``, and ``sweeps_n<n>.png`` for each n with sweep results) and tables
    (``summary.md``) of the cached results."""
    import matplotlib.pyplot as plt

    backends = list(backends)
    data_dir.mkdir(parents=True, exist_ok=True)
    plt.close(plot_challenge_runtimes(data_dir / "runtimes.png", backends, data_dir))
    fig, ax = plt.subplots(figsize=(6, 4.5))
    plot_reactions_per_batch([f.spec() for f in FAMILIES], ax, data_dir)
    fig.tight_layout()
    fig.savefig(data_dir / "reactions_per_batch.png", bbox_inches="tight", dpi=120)
    plt.close(fig)
    parts =["# Challenge CRNs: run time vs n\n", _markdown(runtime_table(backends, data_dir))]
    notes = [
        f"* {f.title}: every run time (also in the parameter sweeps) is the mean of {f.runs} independent runs;"
        " leapex's work columns are those of the last of them."
        for f in FAMILIES
        if f.runs > 1
    ]
    if notes:
        parts += ["", *notes]
    for n in sweep_ns:
        table = sweep_table(n, backends, sweep_dir)
        if not len(table):
            continue  # no sweep has been run at this n
        plt.close(plot_all_sweeps(n, data_dir / f"sweeps_n{n}.png", backends, sweep_dir))
        parts += [f"\n\n# Parameter sweeps at n = {n}\n", _markdown(table)]
    (data_dir / "summary.md").write_text("\n".join(parts) + "\n", encoding="utf-8")
