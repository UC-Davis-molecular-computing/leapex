"""Time leapex with and without multibatches (ALGORITHM.md §11) on the eleven CRNs of the README and cache
the results in benchmark/data/multibatch/, which examples/multibatch.ipynb plots:

    python benchmark/run_multibatch.py                        # all CRNs, n = 10^2..10^12
    python benchmark/run_multibatch.py --crn Oregonator --crn schlogl --max-exponent 8

--crn takes a CRN name of the batss-paper benchmark (e.g. Oregonator) or a challenge family key (e.g.
schlogl). The two leapex variants are measured back to back at each n, with the timing rule and the
stopping rule of run_benchmarks.py (a series stops at the first n whose run exceeds --max-seconds, or
whose run is predicted to exceed 4 times that). Run on an otherwise idle machine: these are wall-clock
timings.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmarking import DATA_DIR, SPEC_BY_NAME, SPECS, CRNSpec, benchmark  # noqa: E402
from challenges import FAMILIES, FAMILY_BY_KEY  # noqa: E402
from run_benchmarks import write_machine_info  # noqa: E402

MULTIBATCH_DATA_DIR = DATA_DIR / "multibatch"
VARIANTS = ["leapex", "leapex-multibatch"]


def all_specs() -> list[CRNSpec]:
    """The five CRNs of the batss-paper benchmark, then the default member of each challenge family."""
    return list(SPECS) + [family.spec() for family in FAMILIES]


def main() -> None:
    """Parse the command line and run the measurements."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--crn", action="append", choices=list(SPEC_BY_NAME) + list(FAMILY_BY_KEY),
                        help="CRN(s) to measure (default all)")
    parser.add_argument("--min-exponent", type=int, default=2)
    parser.add_argument("--max-exponent", type=int, default=12)
    parser.add_argument("--max-seconds", type=float, default=30.0)
    args = parser.parse_args()

    if args.crn:
        specs = [SPEC_BY_NAME[c] if c in SPEC_BY_NAME else FAMILY_BY_KEY[c].spec() for c in args.crn]
    else:
        specs = all_specs()
    write_machine_info(MULTIBATCH_DATA_DIR)
    pop_sizes = [10**e for e in range(args.min_exponent, args.max_exponent + 1)]
    benchmark(specs, VARIANTS, pop_sizes, max_seconds=args.max_seconds, data_dir=MULTIBATCH_DATA_DIR)


if __name__ == "__main__":
    main()
