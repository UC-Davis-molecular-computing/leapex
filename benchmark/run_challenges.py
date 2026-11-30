"""Benchmark leapex, batss and rebop on CRNs that challenge other simulation methods (GitHub issue #1;
TODO.md has the background and the predictions to check).

    python benchmark/run_challenges.py --check     # do the simulators agree on these CRNs? (no timing)
    python benchmark/run_challenges.py --smoke     # tiny end-to-end run into a temporary directory
    python benchmark/run_challenges.py             # everything: run time vs n, then the parameter sweeps
    python benchmark/run_challenges.py --suite n --crn telegraph --max-exponent 8
    python benchmark/run_challenges.py --suite sweep --crn stiff-dimerization --sweep-n 100000
    python benchmark/run_challenges.py --plot-only

Results are cached in benchmark/data/challenges/ (run time vs n; plots and summary.md) and
benchmark/data/challenges/sweeps/ (sweeps). Run on an otherwise idle machine: these are wall-clock
timings. A (CRN, backend) series stops at the first n, or the first sweep value, whose run exceeds
--max-seconds.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmarking import BACKENDS, benchmark, warm_up  # noqa: E402
from challenges import (  # noqa: E402
    ALL_BACKENDS,
    CHALLENGE_DATA_DIR,
    DEFAULT_SWEEP_N,
    FAMILIES,
    FAMILY_BY_KEY,
    benchmark_sweep,
    check_backends,
    smoke,
    write_outputs,
)
from run_benchmarks import write_machine_info  # noqa: E402


def installed(backends: list[str]) -> list[str]:
    """The backends whose package is installed (with a warning for the others)."""
    out = []
    for backend in backends:
        package = "leapex" if backend.startswith("leapex") else backend
        if importlib.util.find_spec(package) is None:
            print(f"warning: {package} is not installed; skipping backend {backend}")
        else:
            out.append(backend)
    return out


def main() -> None:
    """Parse the command line, then check the backends, run a smoke test, or run the requested benchmarks
    and write their plots and tables."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--crn", action="append", choices=list(FAMILY_BY_KEY), help="CRN family (default all)")
    parser.add_argument("--backend", action="append", choices=list(ALL_BACKENDS), help="default: leapex, batss, rebop")
    parser.add_argument("--suite", choices=["all", "n", "sweep"], default="all",
                        help="run time vs n of each family's default member, parameter sweeps, or both")
    parser.add_argument("--min-exponent", type=int, default=2, help="smallest n = 10**min_exponent (run time vs n)")
    parser.add_argument("--max-exponent", type=int, default=10, help="largest n = 10**max_exponent (run time vs n)")
    parser.add_argument("--sweep-n", type=int, action="append",
                        help=f"n at which to run the parameter sweeps (repeatable; default {DEFAULT_SWEEP_N})")
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument("--check", action="store_true", help="only check that the backends agree (no timing)")
    parser.add_argument("--check-runs", type=int, default=100, help="runs per backend and CRN for --check")
    parser.add_argument("--smoke", action="store_true", help="tiny end-to-end run into a temporary directory")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    families = [FAMILY_BY_KEY[key] for key in args.crn] if args.crn else FAMILIES
    backends = installed(args.backend or list(BACKENDS))
    sweep_ns = args.sweep_n or [DEFAULT_SWEEP_N]

    if args.check:
        ok = check_backends(backends, families, runs=args.check_runs)
        print("all backends agree" if ok else "MISMATCH: fix the CRN definitions before timing anything")
        sys.exit(0 if ok else 1)
    if args.smoke:
        out = smoke(backends)
        print(f"smoke test passed; plots and tables in {out}")
        return
    if not args.plot_only:
        write_machine_info(CHALLENGE_DATA_DIR)
        for backend in backends:
            warm_up(backend)
        if args.suite in ("all", "n"):
            pop_sizes = [10**e for e in range(args.min_exponent, args.max_exponent + 1)]
            benchmark([f.spec() for f in families], backends, pop_sizes, max_seconds=args.max_seconds,
                      data_dir=CHALLENGE_DATA_DIR)
        if args.suite in ("all", "sweep"):
            for family in families:
                if family.sweep_values:
                    benchmark_sweep(family, backends, sweep_ns, max_seconds=args.max_seconds)
    write_outputs(sweep_ns=sweep_ns)
    print((CHALLENGE_DATA_DIR / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
