"""Run the runtime benchmarks and cache the results in benchmark/data/.

    python benchmark/run_benchmarks.py                       # all CRNs, all backends, n = 10^2..10^10
    python benchmark/run_benchmarks.py --crn Oregonator --backend leapex --max-exponent 12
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


def cpu_name() -> str:
    """Best-effort human-readable CPU model name."""
    import platform
    import subprocess

    try:
        if platform.system() == "Windows":
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                capture_output=True, text=True, timeout=20,
            ).stdout.strip()
            if out:
                return out
        elif platform.system() == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        elif platform.system() == "Darwin":
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=20
            ).stdout.strip()
            if out:
                return out
    except Exception:
        pass
    return platform.processor()


def write_machine_info(data_dir: Path = DATA_DIR) -> None:
    """Record the platform, CPU, and package versions in ``data_dir/machine.txt``."""
    import importlib.metadata
    import os
    import platform

    lines = [
        f"platform: {platform.platform()}",
        f"processor: {cpu_name()} ({os.cpu_count()} logical CPUs)",
        f"python: {platform.python_version()}",
    ]
    for package in ("leapex", "batss", "rebop"):
        try:
            lines.append(f"{package}: {importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            lines.append(f"{package}: not installed")
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "machine.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Parse the command line, run the requested benchmarks, and write the plot and speedup table."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--crn", action="append", choices=list(SPEC_BY_NAME), help="CRN(s) to benchmark (default all)")
    parser.add_argument("--backend", action="append", choices=list(BACKENDS) + ["leapex-gillespie"])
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
