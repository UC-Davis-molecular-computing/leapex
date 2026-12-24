"""Compare leapex's two ways of sampling batches: by number of reactions (the default) and by time.

For each CRN, size n and ``direct_threshold`` this runs both methods with several values of
``target_exceptions`` (and, by time, of ``time_cap_margin``), then times each method's fastest setting in fresh
runs. "speedup" is time(reactions) / time(time) with its standard error, so above 1 means by time is faster.
Compare the total times: batches sampled by time are a little shorter, so time per batch alone favors them.
See TIME_BASED_LEAPEX.md.

    python prototypes/tube/compare_batch_by.py [--n 1e6 1e8] [--rounds 6] [--budget 0.5]

These are wall-clock timings: use an otherwise idle machine and a release build.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmark"))

from benchmarking import SPECS, CRNDefinition, CRNSpec, make_runner, warm_up  # noqa: E402


def _tube_crn(pkg: ModuleType, n: int) -> CRNDefinition:
    """The CRN of the moving-tube C++ comparison: A -> B, B -> 0, A + B -> 2A. Its initial condition is
    not recorded in TIME_BASED_LEAPEX.md; this uses the 4:1 split of the exactness check there."""
    a, b = pkg.species("A B")
    return [a >> b, b >> None, (a + b >> 2 * a).k(1)], {a: n - n // 5, b: n // 5}


TUBE_SPEC = CRNSpec("Tube CRN", _tube_crn, end_time=0.1, trajectory_end_time=1.0)

# Settings tried for each method; the time cap margin is varied only at the default target.
SETTINGS: dict[str, list[dict[str, Any]]] = {
    "reactions": [{"target_exceptions": c} for c in (0.5, 1.0, 2.0)],
    "time": [{"target_exceptions": c} for c in (0.5, 1.0, 2.0)] + [{"time_cap_margin": z} for z in (2.0, 4.0)],
}


def time_runs(runners: list[Any], min_rounds: int, budget: float) -> list[list[tuple[float, dict[str, int]]]]:
    """(seconds, stats) of repeated runs of every runner, for at least ``min_rounds`` rounds and ``budget``
    seconds per runner. Runs are interleaved, so that drifts of the machine's speed affect all alike. Each
    run continues the random state of the one before, so it is a new trajectory."""
    results: list[list[tuple[float, dict[str, int]]]] = [[] for _ in runners]
    start = time.perf_counter()
    rounds = 0
    while rounds < min_rounds or time.perf_counter() - start < budget * len(runners):
        rounds += 1
        for (run, rewind, stats), result in zip(runners, results):
            rewind()
            t0 = time.perf_counter()
            run()
            result.append((time.perf_counter() - t0, stats()))
    return results


def main() -> None:
    """Print one table row per CRN, n, direct_threshold and method."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=float, nargs="+", default=[1e6, 1e8], help="population sizes")
    parser.add_argument("--rounds", type=int, default=6, help="minimum number of timed runs per method")
    parser.add_argument("--budget", type=float, default=0.5, help="minimum seconds of timed runs per method")
    args = parser.parse_args()
    warm_up("leapex")
    print(f"{'CRN':20s} {'n':>6s} {'direct':>6s} {'batch_by':9s} {'target':>6s} {'margin':>6s} {'runs':>5s} {'ms':>9s} "
          f"{'batches':>9s} {'ns/batch':>8s} {'reac/batch':>10s} {'overflow':>8s}  speedup")
    for spec in [TUBE_SPEC, *SPECS]:
        for n in map(int, args.n):
            for direct_threshold in (0.0, 5.0):
                chosen = []
                for by, options in SETTINGS.items():
                    settings = [{"batch_by": by, "direct_threshold": direct_threshold, **s} for s in options]
                    trials = time_runs([make_runner("leapex", spec, n, **s) for s in settings], 3, args.budget / 5)
                    medians = [statistics.median(seconds for seconds, _ in runs) for runs in trials]
                    chosen.append(settings[medians.index(min(medians))])
                # Fresh runs of the chosen settings: the ones that selected them are biased toward being fast.
                results = time_runs([make_runner("leapex", spec, n, seed=2, **s) for s in chosen], args.rounds, args.budget)
                means = [statistics.fmean(seconds for seconds, _ in runs) for runs in results]
                errors = [statistics.stdev(seconds for seconds, _ in runs) / len(runs) ** 0.5 / mean
                          for runs, mean in zip(results, means)]
                for s, runs, mean in zip(chosen, results, means):
                    total = {key: sum(st[key] for _, st in runs) for key in ("batches", "reactions", "overflows")}
                    batches = max(total["batches"], 1)
                    is_time = s["batch_by"] == "time"
                    speedup = means[0] / means[1]
                    print(f"{spec.name:20s} {n:6.0e} {direct_threshold:6g} {s['batch_by']:9s} "
                          f"{s.get('target_exceptions', 1.0):6g} {s.get('time_cap_margin', 3.0) if is_time else '-':>6} "
                          f"{len(runs):5d} {1e3 * mean:9.3f} {total['batches'] / len(runs):9.0f} "
                          f"{1e9 * mean * len(runs) / batches:8.0f} {total['reactions'] / batches:10.1f} "
                          f"{total['overflows'] / batches:8.2%}"
                          + (f"  {speedup:.2f} +- {speedup * (errors[0] ** 2 + errors[1] ** 2) ** 0.5:.2f}" if is_time else ""),
                          flush=True)


if __name__ == "__main__":
    main()
