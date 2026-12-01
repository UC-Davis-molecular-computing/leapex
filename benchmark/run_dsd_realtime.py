"""How large a volume can be simulated in real time? Wall-clock timings for the DNA strand displacement oscillator.

    python benchmark/run_dsd_realtime.py --ppsim "ppsim 1.0.2=PATH/TO/python" [--ppsim LABEL=PYTHON ...]
    python benchmark/run_dsd_realtime.py --quick     # smoke test: tiny windows, a few volumes; writes to a temp dir

Two CRNs model the oscillator of Srinivas et al., "Enzyme-free nucleic acid dynamical systems", Science 2017:

* "full": the full mechanistic model of examples/dsd_oscillator.ipynb (strand displacement, leak and toehold
  occlusion; 162 species, 495 reactions), built by the model cells of scripts/make_dsd_oscillator_notebook.py, in
  experiment CAB, for 60 hours as in that notebook. Only leapex simulates it here: it has reactions with one or three
  products, so it is not a population protocol.
* "simple": the model of ppsim's example (https://github.com/UC-Davis-molecular-computing/ppsim-rust/blob/main/
  examples/crn.ipynb, section "DSD oscillator"): strand displacement only, every rate constant 1e6 /M/s, for 12 hours
  as there. Every reaction has two reactants and two products, so it is a population protocol, and ppsim simulates it
  too.

The *cost ratio* at volume V (with the concentrations fixed) is the wall-clock time per simulated second, averaged
over the experiment's duration T. It is measured in K windows: at the midpoint of each of K equal parts of [0, T], a
simulation starts from the solution of the mass-action ODEs at that time (rounded to molecular counts at volume V),
runs untimed for a short warm-up, and is then timed for about a second of wall-clock time. The simulation is real-time
at the volume where the cost ratio is 1: that volume is interpolated (log-log) between measured volumes and then
measured directly. Then each simulator runs the experiment (ppsim: its first 2 hours) from time 0 at one small volume
in one piece, which checks the windowed estimate against an actual run, and the simulated trajectories against the
ODEs (time scale).
Finally the measurement at the real-time volume is repeated, which shows how much the machine's speed drifted.

Background activity on the machine, even light, can change these timings by tens of percent: run it on an idle
machine, and do not edit files in a synced folder (such as Dropbox) or an IDE workspace while it runs.

Every measurement runs in a fresh process: leapex in this interpreter's environment, each ppsim build in the
interpreter given by --ppsim (one environment per build, since every build is imported as "ppsim"); those
environments need only ppsim and its dependencies. Run on an otherwise idle machine: these are wall-clock timings.
The results are written to benchmark/data/dsd_realtime/realtime.json, which examples/dsd_oscillator.ipynb reads.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "benchmark" / "data" / "dsd_realtime"
NM = 1e-9  # molar
AVOGADRO = 6.02214076e23  # the value leapex and ppsim use
EXPERIMENT_VOLUME = 1.5e-3  # liters: the experiments' cuvettes (see examples/dsd_oscillator.ipynb)

# Measurement parameters (see the module docstring)
WINDOW_WALL = 1.0  # seconds of timed wall-clock time per window (at least one chunk)
CHUNK_WALL = 0.1  # target wall-clock seconds per sim.run call in a window
STOP_RATIO = 3.0  # stop a series (over the volume grid) after the first volume whose cost ratio exceeds this
GRID = [10 ** (j / 2) for j in range(-28, -5)]  # volumes (L): 1e-14, 3.2e-14, ..., 1e-3, half a decade apart
EXPERIMENTS = {  # duration (s) and number of windows K of each CRN's experiment
    "full": (60 * 3600, 20),
    "simple": (12 * 3600, 24),
}


# ----------------------------------------------------------------------------------------------------------------------
# The two CRNs, as plain data: species names, reactions (reactants, products, k, k_reverse or None, in /M/s and /s),
# initial concentrations (M), and groups of species whose totals are compared with the ODEs.


def simple_crn() -> dict:
    """The DSD oscillator of ppsim's example notebook (examples/crn.ipynb, section "DSD oscillator", in ppsim's
    repository): the same species names, reactions (in the same order), rate constants and initial concentrations."""
    k = 1e6  # /M/s, for every reaction and every reverse reaction
    reactions = []
    initial = {"a1": 11 * NM, "b1": 10 * NM, "c1": 3 * NM}
    for u, v in (("a", "b"), ("b", "c"), ("c", "a")):  # the module of the formal reaction U + V -> 2V
        react, back, flux = f"react_{u}_{v}_{v}1", f"back_{u}_{v}", f"flux_{v}_{v}1"
        produce, helper, produce_int = f"produce_{v}_{v}1_{v}2", f"helper_{v}_{v}2", f"productint_{v}_{v}1_{v}2"
        for i in (1, 2):  # u_i + React <-> Back + ReactInt
            reactions.append(([f"{u}{i}", react], [back, f"reactint_{u}{i}_{v}_{v}1"], k, k))
        for i in (1, 2):  # ReactInt + v_j -> Waste + Flux
            for j in (1, 2):
                reactions.append(([f"reactint_{u}{i}_{v}_{v}1", f"{v}{j}"], [f"waste_{u}{i}_{v}{j}", flux], k, None))
        reactions.append(([flux, produce], [f"{v}1", produce_int], k, k))  # Flux + Produce <-> v1 + ProduceInt
        reactions.append(([helper, produce_int], [f"waste_{v}_{v}1_{v}2", f"{v}2"], k, None))  # -> Waste + v2
        initial.update({react: 100 * NM, back: 100 * NM, produce: 100 * NM, helper: 75 * NM})
    groups = {x.upper(): [f"{x}1", f"{x}2"] for x in "abc"}
    groups.update({f"Helper {x.upper()}": [f"helper_{x}_{x}2"] for x in "abc"})
    return _crn("simple", reactions, initial, groups)


def full_crn() -> dict:
    """The full mechanistic model of examples/dsd_oscillator.ipynb in experiment CAB, built by the notebook's own
    model cells (scripts/make_dsd_oscillator_notebook.py)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from make_dsd_oscillator_notebook import model_namespace

    model = model_namespace()
    names = model["names"]
    reactions = [([names[s] for s in reactants], [names[s] for s in products], k, None)
                 for reactants, products, k, _ in model["rxns"]]
    initial = {names[s]: c for s, c in model["initial_concentrations"]("CAB").items() if c > 0}

    def containing(test):  # names of the species s with test(s), and of the occluded complexes containing one
        return [names[s] for s in model["dsd_species"] if test(s) or (s[0] == "occ" and (test(s[1]) or test(s[2])))]

    # as in the notebook: a signal is the total of its two strands, "Helper" includes CatHelper; occluded included
    groups = {x.upper(): containing(lambda s, x=x: s[0] == "sig" and s[1] == x) for x in "abc"}
    groups.update({f"Helper {x.upper()}": containing(lambda s, x=x: s[0] in ("helper", "cathelper") and s[1] == x)
                   for x in "abc"})
    return _crn("full", reactions, initial, groups)


def _crn(name: str, reactions: list, initial: dict, groups: dict) -> dict:
    species = sorted({s for r in reactions for s in r[0] + r[1]} | set(initial))
    return {"name": name, "species": species, "reactions": reactions, "initial": initial, "groups": groups}


def solve_odes(crn: dict, times):
    """Concentrations (M) of crn["species"] at the given times (s) under mass-action kinetics, as an array of shape
    (len(times), number of species), and the total rate of all reactions per liter (reactions/s/L) at those times."""
    import numpy as np
    from scipy.integrate import solve_ivp

    index = {s: i for i, s in enumerate(crn["species"])}
    directed = []  # (reactants, products, k)
    for reactants, products, k, k_reverse in crn["reactions"]:
        directed.append((reactants, products, k))
        if k_reverse is not None:
            directed.append((products, reactants, k_reverse))
    assert all(1 <= len(r) <= 2 for r, _, _ in directed), "only uni- and bimolecular reactions are supported"
    stoichiometry = np.zeros((len(index), len(directed)))
    for j, (reactants, products, _) in enumerate(directed):
        for s in reactants:
            stoichiometry[index[s], j] -= 1
        for s in products:
            stoichiometry[index[s], j] += 1
    first = np.array([index[r[0]] for r, _, _ in directed])
    second = np.array([index[r[-1]] for r, _, _ in directed])
    bimolecular = np.array([len(r) == 2 for r, _, _ in directed])
    k = np.array([k for _, _, k in directed])
    rows = np.arange(len(directed))

    def rates(c):
        return k * c[first] * np.where(bimolecular, c[second], 1.0)

    def jacobian(t, c):
        d = np.zeros((len(directed), len(index)))  # derivative of each rate with respect to each concentration
        d[rows, first] = k * np.where(bimolecular, c[second], 1.0)
        d[rows[bimolecular], second[bimolecular]] += k[bimolecular] * c[first[bimolecular]]
        return stoichiometry @ d

    c0 = np.array([crn["initial"].get(s, 0.0) for s in crn["species"]])
    times = np.asarray(times, dtype=float)
    solution = solve_ivp(lambda t, c: stoichiometry @ rates(c), (0, times[-1]), c0, method="LSODA", jac=jacobian,
                         t_eval=times, rtol=1e-10, atol=1e-18)
    assert solution.success, solution.message
    concentrations = solution.y.T
    return concentrations, np.array([rates(c).sum() for c in concentrations]) * AVOGADRO


def counts_at(crn: dict, concentrations, volume: float) -> dict[str, int]:
    """Molecular counts in `volume` (L) for concentrations (M) of crn["species"] (rounded; negative ODE noise -> 0)."""
    counts = {s: round(c * AVOGADRO * volume) for s, c in zip(crn["species"], concentrations)}
    return {s: n for s, n in counts.items() if n > 0}


# ----------------------------------------------------------------------------------------------------------------------
# Worker: runs in its own process, in the environment of the simulator it measures (leapex or one ppsim build).


def _reactions(pkg, crn: dict) -> tuple[dict, list]:
    """The CRN's species and reactions in the package `pkg` (leapex and ppsim share this interface)."""
    from functools import reduce
    from operator import add

    species = dict(zip(crn["species"], pkg.species(crn["species"])))
    units = pkg.RateConstantUnits.mass_action
    reactions = []
    for reactants, products, k, k_reverse in crn["reactions"]:
        lhs = reduce(add, (species[s] for s in reactants))
        rhs = reduce(add, (species[s] for s in products))
        if k_reverse is None:
            reactions.append((lhs >> rhs).k(k, units=units))
        else:
            reactions.append((lhs | rhs).k(k, units=units).r(k_reverse, units=units))
    return species, reactions


def _counters(package: str, sim) -> dict[str, int]:
    """The simulator's work counters, which depend only on the seed, not on the computer."""
    if package == "leapex":
        stats = sim.stats
        return {key: int(stats[key]) for key in ("reactions", "batches", "direct_steps")}
    # ppsim: interactions, including null ones, and whether it is currently taking Gillespie steps
    return {"interactions": int(sim.simulator.t), "gillespie": int(sim.simulator.do_gillespie)}


def _measure_window(sim, package: str, spec: dict) -> dict:
    """Untimed warm-up, then time sim.run calls of `delta` simulated seconds each until spec["window_wall"] seconds
    have passed (at least one call, and at most spec["budget"] simulated seconds in all, warm-up included)."""
    min_chunk, budget, chunk_wall = spec["min_chunk"], spec["budget"], spec["chunk_wall"]
    # warm-up: double the chunk length until one call takes chunk_wall seconds (or a quarter of the budget is used)
    delta, warmup = min_chunk, 0.0
    while True:
        start = perf_counter()
        sim.run(delta, delta, timer=False)
        elapsed = perf_counter() - start
        warmup += delta
        if elapsed >= chunk_wall or warmup + 2 * delta > budget / 4:
            break
        delta *= 2
    # chunk length for about chunk_wall seconds per call; whole seconds when min_chunk is a second (ppsim, see Series)
    delta = max(min_chunk, min(chunk_wall * delta / max(elapsed, 1e-9), (budget - warmup) / 2))
    if min_chunk >= 1:
        delta = float(math.ceil(delta))
    before = _counters(package, sim)
    wall = simulated = 0.0
    chunks = 0
    while chunks == 0 or (wall < spec["window_wall"] and simulated + delta <= budget - warmup):
        start = perf_counter()
        sim.run(delta, delta, timer=False)
        wall += perf_counter() - start
        simulated += delta
        chunks += 1
    after = _counters(package, sim)
    return {"warmup": warmup, "delta": delta, "chunks": chunks, "sim": simulated, "wall": wall,
            **{key: after[key] - before[key] if key != "gillespie" else after[key] for key in after}}


def worker(spec_path: str, out_path: str) -> None:
    """Run the measurement described in the JSON file spec_path and write the results to out_path."""
    import importlib.metadata

    spec = json.loads(Path(spec_path).read_text())
    package = spec["package"]
    pkg = importlib.import_module(package)
    crn, volume = spec["crn"], spec["volume"]
    species, reactions = _reactions(pkg, crn)

    def simulation(counts: dict[str, int], seed: int):
        return pkg.Simulation({species[s]: n for s, n in counts.items()}, reactions, volume=volume, seed=seed)

    result: dict = {"version": importlib.metadata.version(package), "volume": volume}
    if spec["mode"] == "windows":
        windows = []
        for k, state in enumerate(spec["states"]):
            start = perf_counter()
            sim = simulation(state["counts"], seed=k + 1)
            build = perf_counter() - start
            window = _measure_window(sim, package, spec)
            windows.append({"t": state["t"], "molecules": sum(state["counts"].values()), "build": build, **window})
        result["windows"] = windows
    else:  # one run from time 0, recording the configuration every minute as in both notebooks
        sim = simulation(spec["counts"], seed=1)
        start = perf_counter()
        sim.run(spec["duration"], 60.0, timer=False)
        result["wall"] = perf_counter() - start
        result["counters"] = _counters(package, sim)
        history = sim.history
        history = history.iloc[:: max(1, len(history) // 1000)]  # at most about 1000 time points are kept
        columns = {str(c): c for c in history.columns}
        result["times"] = [float(t) for t in history.index]
        result["groups"] = {g: history[[columns[s] for s in names if s in columns]].sum(axis=1).astype(float).tolist()
                            for g, names in crn["groups"].items()}
    Path(out_path).write_text(json.dumps(result))


def _rounded(x, digits: int = 6):
    """x with every float rounded to `digits` significant digits (to keep the JSON file small)."""
    if isinstance(x, float):
        return float(f"{x:.{digits}g}")
    if isinstance(x, dict):
        return {k: _rounded(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_rounded(v, digits) for v in x]
    return x


# ----------------------------------------------------------------------------------------------------------------------
# Orchestration


@dataclass
class Series:
    """The measurements of one simulator on one CRN."""

    crn: str  # "full" or "simple"
    package: str  # "leapex" or "ppsim"
    label: str  # e.g. "leapex" or "ppsim 1.0.2"
    python: str  # interpreter whose environment provides the package
    start_volume: float  # smallest volume measured
    validation: tuple[float, float]  # (volume, duration in s) of the run in one piece from time 0
    points: list = field(default_factory=list)
    stopped: bool = False
    version: str | None = None

    @property
    def key(self) -> str:
        return f"{self.crn} / {self.label}"

    @property
    def min_chunk(self) -> float:
        # ppsim's run() advances in steps of at most `stopping_interval` (default 1 s), and its multibatch epochs end at
        # each step; with shorter sim.run calls the epochs would be cut shorter than in normal use, which changes
        # ppsim's speed. So ppsim's calls are whole seconds. leapex's speed does not depend on the call length.
        return 1.0 if self.package == "ppsim" else 1e-6


def run_worker(series: Series, spec: dict, tmp: Path) -> dict:
    spec = {**spec, "package": series.package}
    spec_path, out_path = tmp / "spec.json", tmp / "out.json"
    spec_path.write_text(json.dumps(spec))
    out_path.unlink(missing_ok=True)
    proc = subprocess.run([series.python, str(Path(__file__).resolve()), "--worker", str(spec_path), str(out_path)],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{series.key} worker failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}")
    result = json.loads(out_path.read_text())
    series.version = result["version"]
    return result


def summarize(windows: list[dict]) -> dict:
    """Cost ratio (mean over the windows, i.e. averaged over the experiment's duration), its range, and the work.

    Like the cost ratio, the work is averaged over the experiment's time: rates per simulated second are averaged over
    the windows, so that cost ratio = (reactions per second) / (reactions per batch) * (seconds per batch) exactly.
    (Totals over the windows would weight each window by its wall-clock time instead.)"""
    ratios = [w["wall"] / w["sim"] for w in windows]
    point = {"ratio": sum(ratios) / len(ratios), "ratio_min": min(ratios), "ratio_max": max(ratios),
             "molecules": windows[0]["molecules"]}
    if "reactions" in windows[0]:
        def mean_rate(key):  # time average of a counter's rate per simulated second
            return sum(key(w) / w["sim"] for w in windows) / len(windows)

        steps = mean_rate(lambda w: w["batches"] + w["direct_steps"])  # batches (or Gillespie steps) per second
        point["reactions_per_second"] = mean_rate(lambda w: w["reactions"])
        point["reactions_per_batch"] = point["reactions_per_second"] / steps
        point["seconds_per_batch"] = point["ratio"] / steps
        point["direct_fraction"] = mean_rate(lambda w: w["direct_steps"]) / steps
    return point


def crossing(points: list[dict], key: str = "ratio") -> float | None:
    """The volume where points[key] crosses 1, interpolated linearly in log-log between measured volumes."""
    points = sorted(points, key=lambda p: p["volume"])
    for a, b in zip(points, points[1:]):
        if a[key] <= 1 < b[key]:
            la, lb, ra, rb = (math.log(x) for x in (a["volume"], b["volume"], a[key], b[key]))
            return math.exp(la + (lb - la) * (0 - ra) / (rb - ra))
    return None


def machine_info() -> dict:
    import importlib.metadata
    import os
    import platform

    info = {"platform": platform.platform(), "python": platform.python_version(),
            "leapex": importlib.metadata.version("leapex")}
    try:
        sys.path.insert(0, str(ROOT / "benchmark"))
        from run_benchmarks import cpu_name

        info["processor"] = f"{cpu_name()} ({os.cpu_count()} logical CPUs)"
    except Exception:
        info["processor"] = platform.processor()
    try:
        info["leapex_commit"] = subprocess.run(["git", "-C", str(ROOT), "describe", "--always", "--dirty"],
                                               capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        pass
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--ppsim", action="append", default=[], metavar="LABEL=PYTHON",
                        help="a ppsim build to measure on the simple CRN: a label and the interpreter that imports it")
    parser.add_argument("--quick", action="store_true", help="smoke test; results go to a temporary directory")
    parser.add_argument("--resummarize", action="store_true",
                        help="recompute the summaries in realtime.json from its stored windows (no measurements)")
    parser.add_argument("--worker", nargs=2, metavar=("SPEC", "OUT"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(*args.worker)
        return
    if args.resummarize:
        path = DATA_DIR / "realtime.json"
        data = json.loads(path.read_text())
        for s in data["series"].values():
            for point in s["points"] + [s.get("confirm"), s.get("confirm_repeat")]:
                if point is not None:
                    point.update(summarize(point["windows"]))
        path.write_text(json.dumps(_rounded(data)))
        print(f"rewrote the summaries in {path}")
        return

    window_wall, chunk_wall = (0.05, 0.01) if args.quick else (WINDOW_WALL, CHUNK_WALL)
    series = [
        Series("full", "leapex", "leapex", sys.executable, 1e-14, (1e-14, 60 * 3600)),
        Series("simple", "leapex", "leapex", sys.executable, 1e-12, (1e-9, 12 * 3600)),
    ]
    for spec in args.ppsim:
        label, python = spec.split("=", 1)
        # ppsim's run in one piece covers only the first 2 hours: at 1 pL ppsim 1.0.2 needs 0.04 s per simulated second,
        # so all 12 hours would take half an hour
        series.append(Series("simple", "ppsim", label, python, 1e-13, (1e-12, 2 * 3600)))
    if args.quick:
        for s in series:
            s.validation = (s.start_volume, 600.0)

    run_start = perf_counter()  # each point records when it started, to show drifts of the machine's speed
    crns = {"full": full_crn(), "simple": simple_crn()}
    states, profiles = {}, {}
    for name, crn in crns.items():
        duration, num_windows = EXPERIMENTS[name]
        times = [(k + 0.5) * duration / num_windows for k in range(2 if args.quick else num_windows)]
        concentrations, total_rate = solve_odes(crn, times)
        states[name] = list(zip(times, concentrations))
        profiles[name] = {"times": times, "reactions_per_liter_per_second": total_rate.tolist()}

    def measure(s: Series, volume: float, tmp: Path) -> dict:
        duration, num_windows = EXPERIMENTS[s.crn]
        spec = {"mode": "windows", "crn": crns[s.crn], "volume": volume, "min_chunk": s.min_chunk,
                "budget": duration / num_windows, "window_wall": window_wall, "chunk_wall": chunk_wall,
                "states": [{"t": t, "counts": counts_at(crns[s.crn], c, volume)} for t, c in states[s.crn]]}
        start = perf_counter()
        windows = run_worker(s, spec, tmp)["windows"]
        point = {"volume": volume, "started": start - run_start, **summarize(windows), "windows": windows}
        extra = (f", {point['reactions_per_batch']:,.0f} reactions/batch" if "reactions_per_batch" in point else "")
        print(f"{s.key:>34}  V={volume:8.2e} L  n={point['molecules']:9.2e}  cost ratio {point['ratio']:9.3g} "
              f"(windows {point['ratio_min']:.3g}..{point['ratio_max']:.3g}){extra}  [{perf_counter() - start:.0f} s]",
              flush=True)
        return point

    out_dir = Path(tempfile.mkdtemp(prefix="dsd_realtime_")) if args.quick else DATA_DIR
    # partial results after every measurement, outside the repository (which may be synced, e.g. by Dropbox)
    checkpoint = Path(tempfile.gettempdir()) / "dsd_realtime_checkpoint.json"
    print(f"partial results: {checkpoint}", flush=True)
    results: dict[str, dict] = {}

    def record(s: Series, **fields) -> None:
        results.setdefault(s.key, {"crn": s.crn, "simulator": s.label, "package": s.package, "points": s.points})
        results[s.key].update(version=s.version, **fields)
        checkpoint.write_text(json.dumps(_rounded(results)))

    def attempt(s: Series, what, *args):
        try:
            return what(*args)
        except Exception as error:  # a failing series is recorded and skipped, the others go on
            print(f"{s.key}: {error}", flush=True)
            s.stopped = True
            record(s, error=str(error)[-2000:])
            return None

    with tempfile.TemporaryDirectory(prefix="dsd_realtime_worker_") as tmp_name:
        tmp = Path(tmp_name)
        # 1. the volume grid, interleaving the series at each volume
        grid = [1e-13, 1e-12] if args.quick else GRID
        for volume in grid:
            for s in series:
                if s.stopped or volume < s.start_volume * (1 - 1e-9):
                    continue
                point = attempt(s, measure, s, volume, tmp)
                if point is not None:
                    s.points.append(point)
                    record(s)
                    if point["ratio"] > STOP_RATIO:
                        s.stopped = True
        # 2. leapex at the experiment's volume (its windows are short: leapex's calls can be as short as needed)
        for s in series:
            if s.package == "leapex" and not args.quick and "error" not in results.get(s.key, {}):
                point = attempt(s, measure, s, EXPERIMENT_VOLUME, tmp)
                if point is not None:
                    s.points.append(point)
                    record(s)
        # 3. the real-time volume, measured directly
        for s in series:
            if "error" in results.get(s.key, {"error": None}):
                continue
            realtime = crossing(s.points)
            confirm = attempt(s, measure, s, float(f"{realtime:.2g}"), tmp) if realtime is not None else None
            record(s, realtime_volume=realtime, keeps_pace_volume=crossing(s.points, "ratio_max"), confirm=confirm)
        # 4. one run in one piece from time 0 per series: actual wall time vs the windowed estimate, and the
        #    trajectories vs the ODEs
        for s in series:
            if "error" in results.get(s.key, {"error": None}):
                continue
            volume, duration = s.validation
            crn = crns[s.crn]
            counts = counts_at(crn, [crn["initial"].get(sp, 0.0) for sp in crn["species"]], volume)
            run = attempt(s, run_worker, s, {"mode": "run", "crn": crn, "volume": volume, "duration": duration,
                                             "counts": counts}, tmp)
            if run is None:
                continue
            ode, _ = solve_odes(crn, run["times"])
            index = {sp: i for i, sp in enumerate(crn["species"])}
            groups_ode = {g: (ode[:, [index[n] for n in names]].sum(axis=1) * AVOGADRO * volume).tolist()
                          for g, names in crn["groups"].items()}
            point = next((p for p in s.points if math.isclose(p["volume"], volume)), None)
            estimate = None
            if point is not None:  # windows that lie in [0, duration], as a time average times the duration
                inside = [w["wall"] / w["sim"] for w in point["windows"] if w["t"] < duration]
                estimate = sum(inside) / len(inside) * duration if inside else None
            record(s, validation={"volume": volume, "duration": duration, "wall": run["wall"],
                                  "windowed_estimate": estimate, "counters": run["counters"], "times": run["times"],
                                  "groups": run["groups"], "groups_ode": groups_ode})
            print(f"{s.key:>34}  run from time 0: V={volume:.2e} L, {duration / 3600:g} h in {run['wall']:.1f} s"
                  + (f" (windowed estimate {estimate:.1f} s)" if estimate else ""), flush=True)
        # 5. the measurement at the real-time volume once more, at the end: how much did the machine's speed drift?
        for s in series:
            confirm = results.get(s.key, {}).get("confirm")
            if confirm is not None and "error" not in results[s.key]:
                repeat = attempt(s, measure, s, confirm["volume"], tmp)
                if repeat is not None:
                    record(s, confirm_repeat=repeat)

    data = {"machine": machine_info(), "window_wall": window_wall, "chunk_wall": chunk_wall,
            "experiment_volume": EXPERIMENT_VOLUME,
            "experiments": {name: {"duration": d, "windows": k, **profiles[name]} for name, (d, k) in EXPERIMENTS.items()},
            "series": results}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "realtime.json").write_text(json.dumps(_rounded(data)))
    print(f"\nwrote {out_dir / 'realtime.json'}")
    for key, r in results.items():
        confirm = r.get("confirm")
        print(f"{key:>34}: real time at {r.get('realtime_volume') or float('nan'):.2e} L"
              + (f" (measured there: cost ratio {confirm['ratio']:.2f})" if confirm else ""))


if __name__ == "__main__":
    main()
