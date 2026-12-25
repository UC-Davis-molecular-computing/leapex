# Contributing to leapex

## Layout

* `src/` — the Rust core (stable Rust; no nightly features):
  * `crn.rs`: reactions, falling-factorial propensities, the reachable-box bounds, and
    cancellation-free (telescoped) propensity differences;
  * `sampling.rs`: geometric, Erlang, binomial, categorical and multinomial variates;
  * `simulator.rs`: the batch step of [ALGORITHM.md](ALGORITHM.md), the batch-length controller, and a
    reference Gillespie direct method;
  * `python.rs`: the pyo3 bindings (`leapex.leapex_rust.LeapexSimulator`). Only this file depends on pyo3,
    and only when the `python` feature (on by default) is enabled.
* `python/leapex/` — the Python package: `crn.py` (reaction notation, as in batss), `simulation.py`
  (`Simulation`, with the batss interface), `snapshot.py` (live plots, as in batss), `leapex_rust.pyi`
  (type stubs for the extension module).
* `tests/` — `test_api.py` (interface, reproducibility, bounds, errors), `test_exactness.py` (statistical
  tests against exact distributions), `exact.py` (CME solver and goodness-of-fit helpers).
* `benchmark/` — `benchmarking.py` (CRN definitions, runners for leapex/batss/rebop, plots),
  `run_benchmarks.py` (CLI), `benchmark.ipynb`, and cached results in `data/` (committed);
  `challenges.py` and `run_challenges.py` benchmark CRNs that are hard for other simulators (GitHub
  issue #1), with results in `data/challenges/`; `run_dsd_realtime.py` times the DNA strand
  displacement oscillator of `examples/dsd_oscillator.ipynb` (how large a volume runs in real time), with
  results in `data/dsd_realtime/`.
* `examples/` — the example notebooks: `crn_examples.ipynb` (the batss benchmark CRNs, and CRNs with large and
  small counts) and `dsd_oscillator.ipynb` (the full mechanistic model of a DNA strand displacement oscillator).
* `scripts/` — notebook generators and `mutation_test.py`.

## Building

You need a stable Rust toolchain and maturin (`pip install maturin`).

```
maturin develop --release        # build and install into the active virtualenv / conda env
```

* `maturin develop` installs into the environment named by `VIRTUAL_ENV` or `CONDA_PREFIX`. If you use a
  conda base environment that is not "activated" in your shell, set `CONDA_PREFIX` to its path, e.g.
  `CONDA_PREFIX=C:/Users/<you>/anaconda3 maturin develop --release`. Alternatively `pip install -e .`
  works from any interpreter.
* Rebuild after every change to `src/`; changes to `python/` take effect immediately.
* **Dropbox / synced folders:** put cargo's build directory outside the synced tree, e.g.
  `CARGO_TARGET_DIR=$LOCALAPPDATA/leapex-cargo-target` (Windows) or `$HOME/leapex-cargo-target`. This avoids
  syncing gigabytes of build artifacts and an intermittent Windows file lock (`os error 32`).
* **Windows "file is being used by another process":** a Python process (typically a Jupyter kernel) has
  the extension module loaded. Restart that kernel and rebuild.
* Fast type check without building the extension: `cargo check`.

## Tests

```
python -m pytest tests                     # all Python tests (~1 minute)
python -m unittest discover -s tests -t .  # the same, with unittest
cargo test --no-default-features --release # Rust unit tests (no Python needed)
```

`cargo test` with default features would link the pyo3 bindings and need a Python library at link time;
`--no-default-features` tests the pure-Rust core. Debug-mode Rust tests (without `--release`) also
check internal `debug_assert`s, such as the precondition of the telescoped differences.

The statistical tests use fixed seeds, so they are deterministic. If you change the order in which the
simulator consumes random numbers, the samples change and a test can in principle fail by chance; each
check fails a correct implementation with probability about `1e-5`, so a failure deserves investigation
(rerun with other seeds to tell a fluke from a bias).

`python scripts/mutation_test.py` builds deliberately buggy variants of the batch step and checks that the
exactness tests catch each of them (about a minute per mutant). Keep it passing when changing the tests.

## Benchmarks

```
python benchmark/run_benchmarks.py                    # all CRNs, leapex/batss/rebop, n = 10^2..10^10
python benchmark/run_benchmarks.py --backend leapex     # only leapex (e.g. after changing the Rust core)
python benchmark/run_benchmarks.py --plot-only        # redraw data/runtimes.png and data/speedups.md
python scripts/make_benchmark_notebook.py             # regenerate and execute benchmark/benchmark.ipynb
python benchmark/run_challenges.py --check            # hard CRNs: do the simulators agree?
python benchmark/run_challenges.py                    # hard CRNs: run time vs n and parameter sweeps
python benchmark/run_challenges.py --suite n          # hard CRNs: only run time vs n (the README figure; ~1 hour)
python benchmark/run_challenges.py --plot-only        # redraw data/challenges/runtimes.png and summary.md
python benchmark/run_dsd_realtime.py --ppsim "ppsim 1.0.2=PATH/TO/python"   # DSD oscillator in real time (~1 hour)
```

The batss and rebop benchmarks need both packages installed in the same environment. Run benchmarks on an
otherwise idle machine; they are wall-clock timings. Results are merged into the JSON files in
`benchmark/data/`, so measuring one backend does not discard the others.

`run_dsd_realtime.py` runs every measurement in a fresh process. leapex runs in the current environment, and each
`--ppsim LABEL=PYTHON` build runs in its own interpreter, since every ppsim build is imported as `ppsim`. Its
results replace `data/dsd_realtime/realtime.json`; `--quick` is a smoke test that writes to a temporary directory.
Keep the machine truly idle while it runs: in one run, other processes (including IDE analysis and Dropbox syncing
triggered by edits in the repository) changed its timings by tens of percent.

## Notebooks

The notebooks are generated by scripts so that their content can be reviewed as code. Each script writes
the notebook, executes it, and strips the progress-bar outputs that a non-interactive run freezes at "0%":

```
python scripts/make_examples_notebook.py      # examples/crn_examples.ipynb
python scripts/make_benchmark_notebook.py     # benchmark/benchmark.ipynb (reads the cached benchmark data)
python scripts/make_dsd_oscillator_notebook.py  # examples/dsd_oscillator.ipynb (some minutes; downloads the
                                                # authors' data; reads the cached data/dsd_realtime timings)
```

Pass `--no-execute` to only write the cells.

## Math in Markdown files

GitHub's Markdown renderer processes backslash escapes *inside* `$...$` and `$$...$$` before MathJax
sees them, so `\;` becomes `;`, `\,` becomes `,`, `\{` becomes `{`, and so on, while VS Code's preview
(KaTeX) renders them as intended. To keep `README.md` and `ALGORITHM.md` correct in both:

* inside `$...$`, never put a backslash before punctuation: drop spacing commands such as `\,` and `\;`,
  write `\lbrace`, `\rbrace` for braces, and `\lt`, `\gt` for `<`, `>` (GitHub escapes those twice);
* write display math as a ```` ```math ```` fenced block, not `$$...$$`, and not inside a list item
  (GitHub's renderer emits a fenced block there as code); fenced blocks are passed to MathJax verbatim;
* do not start inline math right after `-` or `/` (GitHub then leaves `$...$` as text);
* GitHub converts TeX to MathML and lets the browser draw it, and refuses some macros: avoid
  `\operatorname` (refused; use `\mathrm`), `\mathbb` (drawn as plain italics; use `ℤ`, `ℕ`, or
  `\mathrm{E}`), and underlines on small scripts such as `x^{\underline{m}}` (the line disappears).

To check a change, render the file with GitHub's API (`gh api markdown -F text=@ALGORITHM.md -f mode=gfm`)
and compare the TeX inside the `<math-renderer>` elements with the source.

## Releasing to PyPI

The package is published as [`leapex`](https://pypi.org/project/leapex/) by
`.github/workflows/build_and_publish.yml`: it runs the Rust and Python tests, builds wheels (Linux and
macOS x86_64/arm64, Windows x86_64; one abi3 wheel per platform covers CPython 3.11+) and an sdist, and
publishes them with PyPI Trusted Publishing, so no API token is stored anywhere.

**To release a new version** (nothing needs to be done on the PyPI website):

1. Bump `version` in `Cargo.toml` (the only place the version is defined), run `cargo check` to update
   `Cargo.lock`, and commit and push both.
2. Optionally run the workflow by hand (Actions → Build and Publish Python Package → Run workflow): it
   builds and tests everything without publishing.
3. Create a GitHub Release with a new tag matching the version, on the website or with
   `gh release create v1.2.3 --target main --title v1.2.3 --generate-notes`. Publishing the release runs the
   workflow, which uploads to PyPI once every job has succeeded. PyPI never accepts the same version twice.

**Already done; do not repeat for a release.** This setup was needed once, before the first release. It would
only need changing if the repository, the workflow file or the `pypi` environment were renamed or moved:

* On PyPI, a trusted publisher for the project `leapex`
  ([settings](https://pypi.org/manage/project/leapex/settings/publishing/)): owner
  `UC-Davis-molecular-computing`, repository `leapex`, workflow `build_and_publish.yml`, environment `pypi`.
* On GitHub, an environment named `pypi` (Settings → Environments).

`maturin build --release` and `maturin sdist` build the same artifacts locally; `twine check dist/*`
validates their metadata and README rendering.
