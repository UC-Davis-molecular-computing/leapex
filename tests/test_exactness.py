"""Statistical tests that leapex samples from exactly the Gillespie (CME) distribution.

Every test compares the empirical distribution of the configuration at a fixed time with an exact
distribution (closed form, or the CME solved by matrix exponential in :mod:`tests.exact`) using a
chi-square goodness-of-fit test. Each CRN is simulated under several settings that exercise every
branch of the batch algorithm:

With ``batch_by="reactions"``:

* the adaptive batch length, with Gillespie steps where batches would be short,
* the adaptive batch length with batches only,
* a fixed batch length of 2 (mostly typical attempts, many exceptional ones),
* a moderate fixed batch length (frequent exceptional attempts, some with no reaction),
* a fixed batch length larger than the counts (lower bounds of zero, so every batch is a single
  exceptional attempt, which mostly executes no reaction and is followed by a Gillespie step),
* a large ``target_exceptions`` (long adaptive batches that usually end early),
* a tiny ``target_exceptions`` (the controller's bound recomputation in almost every batch).

With ``batch_by="time"``, the default:

* the default settings, batches only, and fixed batch lengths, as above,
* a ``time_cap_margin`` of 0 or less, so that many batches overflow (reach ``N`` typical attempts).

All batches that straddle the observation time exercise the exact stopping rule. Each setting also
asserts the work counters it is meant to exercise, so coverage cannot silently disappear. (At the small
counts of most of these CRNs the default settings simulate with Gillespie steps only; the decay test
from n = 5000 switches between batches and Gillespie steps in both directions.)

Seeds are fixed, so the tests are deterministic. A correct implementation fails a given check with
probability about ``ALPHA`` for a random seed. With 40,000 samples the tests reliably detect global
errors such as a rate or the attempt rate that is off by 1% (which shifts the whole distribution), but a localized
bias needs to be larger to be caught: raising the probability of the single most likely outcome by 10%
(relative) is detected about 60-90% of the time, by 3% hardly ever. ``scripts/mutation_test.py``
checks that the plausible bugs in the batch step are caught.

Run with ``python -m unittest tests.test_exactness`` (or pytest).
"""

from __future__ import annotations

import math
import unittest
from typing import Any, Callable

import numpy as np

from leapex import Simulation, species
from leapex.leapex_rust import LeapexSimulator

from tests.exact import binomial_pmf, chi_square_pvalue, cme_distribution, poisson_pmf

ALPHA = 1e-5
SAMPLES = 40_000

# (label, Simulation keyword arguments)
SETTINGS: list[tuple[str, dict[str, Any]]] = [
    ("reactions", {"batch_by": "reactions"}),  # adaptive N, switching to Gillespie steps when batches would be short
    ("batches only", {"batch_by": "reactions", "direct_threshold": 0}),  # adaptive N, never Gillespie steps
    ("N=2", {"batch_by": "reactions", "batch_length": 2}),
    ("N=9", {"batch_by": "reactions", "batch_length": 9}),
    ("N=10000", {"batch_by": "reactions", "batch_length": 10_000}),
    ("target=8", {"batch_by": "reactions", "target_exceptions": 8.0, "direct_threshold": 0}),
    ("target=0.05", {"batch_by": "reactions", "target_exceptions": 0.05, "direct_threshold": 0}),  # forces bound recomputations
    ("default", {}),  # by time
    ("time, batches only", {"batch_by": "time", "direct_threshold": 0}),
    ("time, N=3, z=0", {"batch_by": "time", "batch_length": 3, "time_cap_margin": 0}),
    ("time, N=2, z=-1", {"batch_by": "time", "batch_length": 2, "time_cap_margin": -1}),
    ("time, N=9", {"batch_by": "time", "batch_length": 9}),
    ("time, N=10000", {"batch_by": "time", "batch_length": 10_000}),
    ("time, target=8, z=0", {"batch_by": "time", "target_exceptions": 8.0, "time_cap_margin": 0, "direct_threshold": 0}),
]

# Work counters each setting must have exercised (checked after sampling).
EXPECTED_COUNTERS: dict[str, Callable[[dict[str, int]], bool]] = {
    "batches only": lambda st: st["batches"] > 0 and st["direct_steps"] == 0,
    "N=2": lambda st: st["batches"] > 0 and st["exceptional_attempts"] > 0 and st["direct_steps"] == 0,
    "N=9": lambda st: st["batches"] > 0 and st["no_reaction_attempts"] > 0 and st["direct_steps"] == 0,
    "N=10000": lambda st: st["batches"] > 0 and st["direct_steps"] == 0,
    "target=8": lambda st: st["batches"] > 0 and st["direct_steps"] == 0 and st["overflows"] == 0,
    "time, batches only": lambda st: st["batches"] > 0 and st["direct_steps"] == 0,
    # overflows in at least 10% of the batches, and exceptional attempts too
    "time, N=3, z=0": lambda st: st["overflows"] > 0.1 * st["batches"] and st["exceptional_attempts"] > 0,
    "time, N=2, z=-1": lambda st: st["overflows"] > 0.1 * st["batches"] and st["exceptional_attempts"] > 0,
    "time, N=9": lambda st: st["batches"] > 0 and st["no_reaction_attempts"] > 0 and st["direct_steps"] == 0,
    "time, N=10000": lambda st: st["batches"] > 0 and st["direct_steps"] == 0,
    "time, target=8, z=0": lambda st: st["overflows"] > 0 and st["exceptional_attempts"] > 0,
}


def sample_configs(sim: Simulation, t: float, num_samples: int) -> np.ndarray:
    """Configurations at time ``t`` from the simulation's initial configuration (one row per sample)."""
    return np.array(sim.simulator.sample_future_configurations(t, num_samples), dtype=np.int64)


class ExactnessTestCase(unittest.TestCase):
    """Base class: checks sampled configurations against an exact distribution under every setting."""
    def check(
        self,
        name: str,
        make_sim: Callable[..., Simulation],
        t: float,
        exact: dict[Any, float],
        project: Callable[[np.ndarray], Any] = lambda row: tuple(int(v) for v in row),
        samples: int = SAMPLES,
        settings: list[tuple[str, dict[str, Any]]] = SETTINGS,
        invariant: Callable[[np.ndarray], bool] | None = None,
    ) -> list[dict[str, int]]:
        """Run every setting; return the work counters of each. ``invariant`` (e.g. a conservation
        law) must hold for every sampled row; it matters when ``project`` keeps only part of the row."""
        all_stats = []
        for seed, (label, kwargs) in enumerate(settings, start=1):
            with self.subTest(setting=label):
                sim = make_sim(seed=1000 + seed, **kwargs)
                rows = sample_configs(sim, t, samples)
                stats = sim.stats
                all_stats.append(stats)
                if invariant is not None:
                    self.assertTrue(all(invariant(r) for r in rows), f"{name} [{label}]: invariant violated")
                p, bins = chi_square_pvalue((project(r) for r in rows), exact)
                self.assertGreater(
                    p, ALPHA, f"{name} [{label}]: chi-square p-value {p:.3g} with {bins} bins; stats {stats}"
                )
                expected = EXPECTED_COUNTERS.get(label)
                if expected is not None:
                    self.assertTrue(expected(stats), f"{name} [{label}]: counters not exercised: {stats}")
        return all_stats


class TestClosedForms(ExactnessTestCase):
    """CRNs whose distribution at time t has a closed form."""
    def test_decay(self) -> None:
        """A -> 0 at rate k: A(t) ~ Binomial(n, exp(-k t))."""
        (a,) = species("A")
        n, k, t = 60, 1.3, 0.4

        def make(**kw: Any) -> Simulation:
            """A Simulation of the CRN under test, with the given Simulation keyword arguments."""
            return Simulation({a: n}, [(a >> None).k(k)], **kw)

        sim = make()
        self.check("decay", make, t, binomial_pmf(n, math.exp(-k * t)), lambda r: int(r[sim.state_dict[a]]))

    def test_isomerization(self) -> None:
        """A <-> B with rates k1, k2 from A = n: A(t) ~ Binomial(n, p(t))."""
        a, b = species("A B")
        n, k1, k2, t = 80, 2.0, 0.5, 0.3
        p = (k2 + k1 * math.exp(-(k1 + k2) * t)) / (k1 + k2)

        def make(**kw: Any) -> Simulation:
            """A Simulation of the CRN under test, with the given Simulation keyword arguments."""
            return Simulation({a: n}, [(a | b).k(k1).r(k2)], **kw)

        sim = make()
        self.check(
            "isomerization", make, t, binomial_pmf(n, p), lambda r: int(r[sim.state_dict[a]]),
            invariant=lambda r: int(r.sum()) == n,
        )

    def test_decay_crossing_into_direct_mode(self) -> None:
        """A -> 0 from n = 5000 to t = 5.5 (mean 20 left): batches while counts are large, Gillespie
        steps once batches get short, so the default setting switches between the two mid-run."""
        (a,) = species("A")
        n, t = 5000, 5.5
        samples = 5000

        def make(**kw: Any) -> Simulation:
            """A Simulation of the CRN under test, with the given Simulation keyword arguments."""
            return Simulation({a: n}, [a >> None], **kw)

        settings = [
            ("reactions", {"batch_by": "reactions"}),
            ("batches only", {"batch_by": "reactions", "direct_threshold": 0}),
            ("default", {}),
        ]
        stats = self.check(
            "decay into direct mode", make, t, binomial_pmf(n, math.exp(-t)), lambda r: int(r[0]),
            samples=samples, settings=settings,
        )
        # the initial ramp takes at most 3 blocks of 32 Gillespie steps per sample (N = 1, 2, 4), or 4 when
        # batches are sampled by time (N = 8 too); more than that means the run switched back into direct
        # mode after batching
        for counters, ramp_blocks in [(stats[0], 3), (stats[2], 4)]:
            self.assertGreater(counters["batches"], samples)
            self.assertGreater(counters["direct_steps"], 32 * ramp_blocks * samples)

    def test_birth_death(self) -> None:
        """0 -> A (rate k, zeroth order so scaled by volume), A -> 0 (rate mu), from A = 0:
        A(t) ~ Poisson(k V / mu (1 - exp(-mu t)))."""
        (a,) = species("A")
        k, mu, volume, t = 5.0, 1.5, 10.0, 1.0
        mean = k * volume / mu * (1 - math.exp(-mu * t))

        def make(**kw: Any) -> Simulation:
            """A Simulation of the CRN under test, with the given Simulation keyword arguments."""
            return Simulation({a: 0}, [(None >> a).k(k), (a >> None).k(mu)], volume=volume, **kw)

        self.check("birth-death", make, t, poisson_pmf(mean, 200), lambda r: int(r[0]))

    def test_birth_death_large_counts(self) -> None:
        """The same with mean ~ 3000, where batches are long: checks the bulk path at scale."""
        (a,) = species("A")
        k, mu, volume, t = 2.0, 0.7, 1500.0, 2.0
        mean = k * volume / mu * (1 - math.exp(-mu * t))

        def make(**kw: Any) -> Simulation:
            """A Simulation of the CRN under test, with the given Simulation keyword arguments."""
            return Simulation({a: 0}, [(None >> a).k(k), (a >> None).k(mu)], volume=volume, **kw)

        # one reaction at a time is slow here (~1e4 reactions per sample), so only batched settings
        settings = [
            ("reactions", {"batch_by": "reactions"}),
            ("N=200", {"batch_by": "reactions", "batch_length": 200}),
            ("target=8", {"batch_by": "reactions", "target_exceptions": 8.0, "direct_threshold": 0}),
            ("default", {}),
            ("time, N=200, z=0", {"batch_by": "time", "batch_length": 200, "time_cap_margin": 0}),
        ]
        self.check("birth-death large", make, t, poisson_pmf(mean, 6000), lambda r: int(r[0]), settings=settings)


class TestCME(ExactnessTestCase):
    """Small CRNs checked against the CME solved numerically."""
    def cme_check(
        self,
        name: str,
        rxns: list,
        init: dict,
        t: float,
        volume: float | None = None,
        max_count: int | None = None,
        **check_kwargs: Any,
    ) -> list[dict[str, int]]:
        """Solve the CME for ``rxns`` from ``init`` and :meth:`check` every setting against it."""
        def make(**kw: Any) -> Simulation:
            """A Simulation of the CRN under test, with the given Simulation keyword arguments."""
            return Simulation(init, rxns, volume=volume, **kw)

        sim = make()
        exact, leak = cme_distribution(rxns, sim.state_list, init, t, sim.volume, max_count=max_count)
        self.assertLess(leak, 1e-9, "truncated state space too small")
        return self.check(name, make, t, exact, **check_kwargs)

    def test_dimerization(self) -> None:
        """2M <-> D (k = r = 1) from M = 100 at t = 0.5: the batss paper's Figure 6 comparison.
        Here the tiny-target setting exercises the controller's bound recomputation heavily."""
        m, d = species("M D")
        stats = self.cme_check("dimerization", [(2 * m | d).k(1).r(1)], {m: 100}, 0.5)
        labels = [label for label, _ in SETTINGS]
        self.assertGreater(stats[labels.index("target=0.05")]["bound_recomputations"], SAMPLES)

    def test_bimolecular_reversible(self) -> None:
        """A + B <-> C from A = 30, B = 20."""
        a, b, c = species("A B C")
        self.cme_check("A+B<->C", [(a + b | c).k(1.5).r(0.8)], {a: 30, b: 20}, 0.7)

    def test_order_three(self) -> None:
        """2X + Y -> 3X (order 3) and X -> Y: exercises the X(X-1)Y / V^2 propensity."""
        x, y = species("X Y")
        self.cme_check("2X+Y->3X", [(2 * x + y >> 3 * x).k(1), (x >> y).k(1)], {x: 10, y: 30}, 0.5)

    def test_triple_multiplicity(self) -> None:
        """3A -> 3B and B -> A: a reactant of multiplicity 3 consumed entirely."""
        a, b = species("A B")
        self.cme_check("3A->3B", [(3 * a >> 3 * b).k(2), (b >> a).k(1)], {a: 40, b: 5}, 0.4)

    def test_catalyst(self) -> None:
        """B + X -> B + Y with a large constant catalyst count, and Y -> X."""
        b, x, y = species("B X Y")
        self.cme_check("catalyst", [(b + x >> b + y).k(1), (y >> x).k(0.5)], {b: 1000, x: 50}, 0.3)

    def test_lotka_volterra_small(self) -> None:
        """Lotka-Volterra from R = F = 15 (open system: CME truncated, leak checked)."""
        r, f = species("R F")
        self.cme_check(
            "lotka-volterra",
            [r >> 2 * r, (r + f >> 2 * f).k(1), f >> None],
            {r: 15, f: 15},
            0.6,
            max_count=150,
        )

    def test_null_reaction_does_not_matter(self) -> None:
        """A fast reaction with no net change (dropped by leapex, a self-loop in the CME) alongside
        A + B <-> C: the configuration law is the same as without it."""
        a, b, c = species("A B C")
        self.cme_check("null reaction", [(a + b >> a + b).k(50), (a + b | c).k(1.5).r(0.8)], {a: 30, b: 20}, 0.7)

    def test_annihilation_to_nothing(self) -> None:
        """2A -> 0 together with 0 -> A (batss cannot simulate 2A -> 0)."""
        (a,) = species("A")
        self.cme_check("2A->0", [(2 * a >> None).k(1), (None >> a).k(3)], {a: 40}, 0.8, volume=10.0, max_count=200)


class TestExactStoppingTimes(unittest.TestCase):
    """Stopping many times must not change the distribution: each stop discards sampled future
    information (the time of the next attempt), which is only correct if the stopping rule is exact."""

    def test_many_stops_dimerization(self) -> None:
        """2M <-> D, sampled by running to time t in 25 equal steps."""
        m, d = species("M D")
        rxns = [(2 * m | d).k(1).r(1)]
        t, stops, samples = 0.5, 25, 20_000
        sim = Simulation({m: 100}, rxns)
        exact, _ = cme_distribution(rxns, sim.state_list, {m: 100}, t, sim.volume)
        for label, kwargs in [
            ("default", {}),
            ("reactions", {"batch_by": "reactions"}),
            ("batches only", {"batch_by": "reactions", "direct_threshold": 0}),
            ("N=30", {"batch_by": "reactions", "batch_length": 30}),
            ("target=8", {"batch_by": "reactions", "target_exceptions": 8, "direct_threshold": 0}),
            ("time, batches only", {"batch_by": "time", "direct_threshold": 0}),
            ("time, N=30, z=0", {"batch_by": "time", "batch_length": 30, "time_cap_margin": 0}),
        ]:
            with self.subTest(setting=label):
                sim = Simulation({m: 100}, rxns, seed=7, **kwargs)
                rust: LeapexSimulator = sim.simulator
                init = list(rust.config)
                rows = []
                for _ in range(samples):
                    rust.reset(init, 0.0)
                    for k in range(1, stops + 1):
                        rust.run(t * k / stops)
                    rows.append(tuple(rust.config))
                p, bins = chi_square_pvalue(rows, exact)
                self.assertGreater(p, ALPHA, f"[{label}] p = {p:.3g}")

    def test_history_interval_does_not_bias(self) -> None:
        """Through the Python API: a run recorded every 0.05 matches the exact law at each recorded time."""
        (a,) = species("A")
        n, k = 200, 1.0
        times = [0.25, 0.5, 1.0]
        trials = 3000
        values: dict[float, list[int]] = {tt: [] for tt in times}
        for trial in range(trials):
            sim = Simulation({a: n}, [(a >> None).k(k)], seed=trial)
            sim.run(1.0, 0.05, timer=False)
            h = sim.history
            for tt in times:
                values[tt].append(int(h.loc[tt, "A"]))
        for tt in times:
            p, _ = chi_square_pvalue(values[tt], binomial_pmf(n, math.exp(-k * tt)))
            self.assertGreater(p, ALPHA, f"t={tt}: p = {p:.3g}")


class TestAgainstRebop(unittest.TestCase):
    """leapex and rebop (an independent Gillespie implementation) agree on a nonlinear open CRN."""

    def test_lotka_volterra_means(self) -> None:
        """Final R and F counts agree in distribution (two-sample KS test)."""
        try:
            import rebop  # type: ignore
        except ImportError:
            self.skipTest("rebop not installed")
        from scipy.stats import ks_2samp

        r, f = species("R F")
        n, t, samples = 1000, 1.0, 2000
        rxns = [r >> 2 * r, (r + f >> 2 * f).k(1), f >> None]
        sim = Simulation({r: n // 2, f: n // 2}, rxns, seed=3)
        leapex_rows = sample_configs(sim, t, samples)
        g = rebop.Gillespie()
        g.add_reaction(1.0, ["R"], ["R", "R"])
        g.add_reaction(1.0 / n, ["R", "F"], ["F", "F"])
        g.add_reaction(1.0, ["F"], [])
        rebop_r, rebop_f = [], []
        for i in range(samples):
            ds = g.run({"R": n // 2, "F": n // 2}, t, 1, rng=i)
            rebop_r.append(int(ds["R"].values[-1]))
            rebop_f.append(int(ds["F"].values[-1]))
        for name, column, other in [("R", sim.state_dict[r], rebop_r), ("F", sim.state_dict[f], rebop_f)]:
            p = ks_2samp(leapex_rows[:, column], other).pvalue
            self.assertGreater(p, ALPHA, f"{name}: KS p = {p:.3g}")


if __name__ == "__main__":
    unittest.main()
