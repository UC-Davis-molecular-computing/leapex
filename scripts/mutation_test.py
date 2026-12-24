"""Mutation testing: does the statistical test suite catch subtle bugs in the batch algorithm?

Each mutant is a small, plausible bug in ``src/simulator.rs`` (an off-by-one in an attempt count, a
slightly wrong attempt rate, bounds that are one reaction too tight, ...). For each mutant this script
copies the crate to a scratch directory, applies the mutation, builds a wheel, unpacks it, and runs
``tests/test_exactness.py`` against it (via PYTHONPATH, without touching the installed leapex). A
mutant is *caught* if the tests fail. Every mutant should be caught.

    python scripts/mutation_test.py [scratch_dir] [mutant_name ...]

Requires maturin and a Rust toolchain. Builds share one cargo target directory so dependencies
compile only once; expect roughly a minute per mutant.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent

# (name, file, original snippet, mutated snippet, description)
MUTANTS: list[tuple[str, str, str, str, str]] = [
    (
        "straddle_counts_ring_k",
        "src/simulator.rs",
        "let before = binomial(&mut self.rng, k - 1, fraction);",
        "let before = binomial(&mut self.rng, k, fraction);",
        "when the batch straddles t_end, also count attempt k itself as a possible reaction",
    ),
    (
        "straddle_fraction_skewed",
        "src/simulator.rs",
        "let fraction = ((t_end - self.time) / attempt_time).clamp(0.0, 1.0);",
        "let fraction = ((t_end - self.time) / attempt_time).clamp(0.0, 1.0).powf(1.1);",
        "attempt times before attempt k are not quite uniform",
    ),
    (
        "one_attempt_too_few",
        "src/simulator.rs",
        "if at_least_n { (n, false) } else { (g + 1, true) }",
        "if at_least_n { (n, false) } else { (g.max(1), true) }",
        "the exceptional attempt is attempt G (not G+1): one attempt too few in the batch time",
    ),
    (
        "extra_typical_attempt",
        "src/simulator.rs",
        "let typical = if exceptional { k - 1 } else { k };",
        "let typical = if exceptional && k > 1 { k - 1 } else { k };",
        "a batch whose first attempt is exceptional gets an extra typical attempt before it",
    ),
    (
        "attempt_rate_two_percent_fast",
        "src/simulator.rs",
        "let attempt_time = erlang(&mut self.rng, k, u);",
        "let attempt_time = erlang(&mut self.rng, k, u * 1.02);",
        "the attempt rate is 2% too high",
    ),
    (
        "too_few_exceptions",
        "src/simulator.rs",
        "let (g, at_least_n) = geometric_capped(&mut self.rng, d / u, n);",
        "let (g, at_least_n) = geometric_capped(&mut self.rng, 0.8 * d / u, n);",
        "exceptional attempts sampled 20% too rarely",
    ),
    (
        "bounds_one_reaction_short",
        "src/simulator.rs",
        "            self.compute_bounds(n - 1);\n            let y = self.exceptions_per_batch(n);",
        "            self.compute_bounds(n.saturating_sub(2));\n            let y = self.exceptions_per_batch(n);",
        "adaptive bounds cover N-2 instead of N-1 reactions (invalid for the last attempt)",
    ),
    (
        "fixed_bounds_one_reaction_short",
        "src/simulator.rs",
        "            self.compute_bounds(fixed - 1);",
        "            self.compute_bounds(fixed.saturating_sub(2));",
        "fixed-N bounds cover N-2 instead of N-1 reactions (invalid for the last attempt)",
    ),
    (
        "recompute_keeps_long_batch",
        "src/simulator.rs",
        "                n = shrunk.clamp(1, n - 1);\n"
        "                self.stats.bound_recomputations += 1;\n"
        "                continue;",
        "                let shrunk = shrunk.clamp(1, n - 1);\n"
        "                self.compute_bounds(shrunk - 1);\n"
        "                self.stats.bound_recomputations += 1;\n"
        "                return n;",
        "after a bound recomputation the batch runs with the old, longer N but the shorter N's bounds",
    ),
    (
        "exceptional_never_no_reaction",
        "src/simulator.rs",
        "if v * self.diff[r] < above_lower {",
        "if v * self.diff[r] <= self.diff[r] {",
        "every exceptional attempt executes its channel's reaction (the no-reaction case never happens)",
    ),
    (
        "exceptional_acceptance_reversed",
        "src/simulator.rs",
        "let above_lower = self.crn.propensity_difference(r, &self.config, &self.lo);",
        "let above_lower = self.crn.propensity_difference(r, &self.hi, &self.config);",
        "exceptional acceptance uses u - a(x) instead of a(x) - l",
    ),
    (
        "no_reaction_skips_wait",
        "src/simulator.rs",
        "        self.stats.no_reaction_attempts += 1;\n        self.gillespie_step(t_end)",
        "        self.stats.no_reaction_attempts += 1;\n"
        "        let a = self.crn.propensities(&self.config, &mut self.props);\n"
        "        if !(a > 0.0) { return Step::Silent; }\n"
        "        let r = categorical(&mut self.rng, &self.props, a);\n"
        "        self.crn.apply(r, &mut self.config, 1);\n"
        "        self.stats.reactions += 1;\n"
        "        Step::Progress",
        "after an attempt with no reaction, the next reaction happens immediately (its waiting time is dropped)",
    ),
    # batches sampled by time (batch_by="time")
    (
        "timed_overflow_ends_at_duration",
        "src/simulator.rs",
        "let fraction = beta(&mut self.rng, n, total - n + 1);",
        "let fraction = beta(&mut self.rng, n, total - n + 1).max(1.0);",
        "a batch that overflows ends at the full sampled duration instead of at the time of attempt N",
    ),
    (
        "timed_overflow_misses_exactly_n",
        "src/simulator.rs",
        "if total >= n {",
        "if total > n {",
        "exactly N typical attempts are not treated as an overflow (bounds invalid after attempt N)",
    ),
    (
        "timed_overflow_keeps_exceptional_attempt",
        "src/simulator.rs",
        "            self.time = (self.time + duration * fraction).min(t_end);\n",
        "            self.time = (self.time + duration * fraction).min(t_end);\n"
        "            if exception_time < cap { return self.exceptional_attempt(t_end); }\n",
        "the exceptional attempt is applied even though the batch overflowed before it",
    ),
    (
        "timed_overflow_jumps_to_end",
        "src/simulator.rs",
        "            self.time = (self.time + duration * fraction).min(t_end);\n",
        "            self.time = (self.time + duration * fraction).min(t_end);\n"
        "            if remaining <= duration { self.time = t_end; }\n",
        "a batch that would have reached t_end jumps there even though it overflowed before",
    ),
    (
        "timed_attempts_ignore_exception",
        "src/simulator.rs",
        "poisson(&mut self.rng, l * duration)",
        "poisson(&mut self.rng, l * cap)",
        "typical attempts are counted up to the time cap even if an exceptional attempt comes first",
    ),
]


def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
    """Run ``cmd``, capturing its output as UTF-8 text; ``kwargs`` are passed to :func:`subprocess.run`."""
    # maturin prints emoji; decode as UTF-8 rather than the Windows console code page
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", **kwargs)


def build_mutant(name: str, file: str, old: str, new: str, scratch: Path, target_dir: Path) -> Path:
    """
    Copy the repo to ``scratch/name``, replace ``old`` with ``new`` in ``file``, build a wheel,
    and return the directory the wheel was extracted to.
    """
    work = scratch / name
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    for item in ["src", "python", "Cargo.toml", "Cargo.lock", "pyproject.toml", "README.md", "LICENSE"]:
        source = REPO / item
        if source.is_dir():
            shutil.copytree(source, work / item, ignore=shutil.ignore_patterns("*.pyd", "*.so", "__pycache__"))
        else:
            shutil.copy2(source, work / item)
    path = work / file
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    if text.count(old) != 1:
        raise RuntimeError(f"{name}: snippet found {text.count(old)} times in {file}")
    path.write_text(text.replace(old, new), encoding="utf-8")
    env = dict(os.environ, CARGO_TARGET_DIR=str(target_dir))
    env.pop("CONDA_PREFIX", None)
    wheels = work / "wheels"
    result = run(["maturin", "build", "--release", "--out", str(wheels), "-i", sys.executable], cwd=work, env=env)
    if result.returncode != 0:
        raise RuntimeError(f"{name}: build failed\n{result.stdout}\n{result.stderr}")
    wheel = next(wheels.glob("*.whl"))
    site = work / "site"
    with zipfile.ZipFile(wheel) as z:
        z.extractall(site)
    return site


def test_against(site: Path, quick: bool = True) -> tuple[bool, str]:
    """
    Run the exactness tests against the mutant extracted at ``site``.

    Returns:
        whether the tests failed (i.e. the mutant was caught), and the last line of pytest's output
    """
    env = dict(os.environ, PYTHONPATH=str(site))
    check = run([sys.executable, "-c", "import leapex.leapex_rust as m; print(m.__file__)"], cwd=REPO, env=env)
    if str(site) not in check.stdout:
        raise RuntimeError(f"mutant not imported: {check.stdout} {check.stderr}")
    cmd = [sys.executable, "-m", "pytest", "tests/test_exactness.py", "-q", "-p", "no:cacheprovider"]
    if quick:
        cmd.append("-x")
    result = run(cmd, cwd=REPO, env=env)
    summary = [line for line in result.stdout.splitlines() if line.strip()][-1:] or [result.stderr[-300:]]
    return result.returncode != 0, summary[0]


def main() -> None:
    """Build and test each mutant (or those named on the command line); exit nonzero if any survives."""
    args = sys.argv[1:]
    scratch = Path(args[0]) if args else Path(tempfile.gettempdir()) / "leapex-mutants"
    selected = set(args[1:])
    target_dir = scratch / "cargo-target"
    scratch.mkdir(parents=True, exist_ok=True)
    caught_all = True
    for name, file, old, new, description in MUTANTS:
        if selected and name not in selected:
            continue
        t0 = time.perf_counter()
        site = build_mutant(name, file, old, new, scratch, target_dir)
        caught, summary = test_against(site)
        caught_all &= caught
        verdict = "CAUGHT  " if caught else "MISSED  "
        print(f"{verdict}{name:34s} {time.perf_counter() - t0:6.1f}s  {description}\n          {summary}", flush=True)
    print("all mutants caught" if caught_all else "SOME MUTANTS WERE NOT CAUGHT")
    sys.exit(0 if caught_all else 1)


if __name__ == "__main__":
    main()
