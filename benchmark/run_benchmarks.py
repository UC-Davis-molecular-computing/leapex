"""Run the runtime benchmarks and cache the results in benchmark/data/.

    python benchmark/run_benchmarks.py                       # all CRNs, all backends, n = 10^2..10^10
    python benchmark/run_benchmarks.py --crn Oregonator --backend leap --max-exponent 12
    python benchmark/run_benchmarks.py --plot-only

Run on an otherwise idle machine: these are wall-clock timings. A (CRN, backend) pair stops at
the first n whose run exceeds --max-seconds.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmarking import BACKENDS, DATA_DIR, SPEC_BY_NAME, SPECS, benchmark, plot_all_runtimes, speedup_table  # noqa: E402


def write_machine_info() -> None:
    import importlib.metadata
    import os
    import platform

    lines = [
        f"platform: {platform.platform()}",
        f"processor: {platform.processor()} ({os.cpu_count()} logical CPUs)",
        f"python: {platform.python_version()}",
    ]
    for package in ("leap", "batss", "rebop"):
        try:
            lines.append(f"{package}: {importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            lines.append(f"{package}: not installed")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "machine.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--crn", action="append", choices=list(SPEC_BY_NAME), help="CRN(s) to benchmark (default all)")
    parser.add_argument("--backend", action="append", choices=list(BACKENDS) + ["leap-gillespie"])
    parser.add_argument("--min-exponent", type=int, default=2)
    parser.add_argument("--max-exponent", type=int, default=10)
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    if not args.plot_only:
        specs = [SPEC_BY_NAME[name] for name in args.crn] if args.crn else SPECS
        backends = args.backend or list(BACKENDS)
        pop_sizes = [10**e for e in range(args.min_exponent, args.max_exponent + 1)]
        write_machine_info()
        benchmark(specs, backends, pop_sizes, max_seconds=args.max_seconds)

    plot_all_runtimes(DATA_DIR / "runtimes.png")
    table = speedup_table()
    with open(DATA_DIR / "speedups.md", "w", encoding="utf-8") as f:
        f.write(table.to_markdown(index=False, floatfmt=".4g"))
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
