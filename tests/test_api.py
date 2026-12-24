"""Tests of the leapex Python API: CRN notation, the Simulation interface (the same as batss's),
reproducibility, propensity bounds, and error handling.

Run with ``python -m unittest tests.test_api`` (or pytest).
"""

from __future__ import annotations

import math
import pickle
import unittest

import numpy as np
import pandas as pd

from leapex import CRN, Reaction, RateConstantUnits, Simulation, avogadro, species, time_trials
from leapex.crn import replace_reversible_rxns
from leapex.leapex_rust import LeapexSimulator


class TestNotation(unittest.TestCase):
    """Species and reaction notation, rate constants, and their export to the Rust core."""
    def test_species(self) -> None:
        """species() parses names, rejects duplicates, and returns Specie objects."""
        a, b, c = species("A B C")
        self.assertEqual(["A", "B", "C"], [s.name for s in (a, b, c)])
        self.assertEqual((a, b), species(["A", "B"]))
        with self.assertRaises(ValueError):
            species("A A")
        self.assertEqual("A", repr(a))
        self.assertFalse(a.is_special_specie)

    def test_reaction_notation(self) -> None:
        """+, * and >> build reactions with the right reactants, products and rate constant."""
        a, b, c = species("A B C")
        rxn = (a + 2 * b >> 3 * c).k(2.5)
        self.assertEqual([a, b, b], sorted(rxn.reactants.species))  # order within a side is irrelevant
        self.assertEqual([c, c, c], rxn.products.species)
        self.assertEqual(2.5, rxn.rate_constant)
        self.assertEqual("A + B -->(2.5) C + C + C", str((a + b >> 3 * c).k(2.5)))
        self.assertEqual([], (a >> None).products.species)
        self.assertEqual([], (None >> a).reactants.species)
        self.assertEqual([a, b], (a + b >> c).reactants.species)
        self.assertEqual([a, a, b], (2 * a + b >> c).reactants.species)
        self.assertEqual([a, b, a, b], (2 * (a + b) >> c).reactants.species)

    def test_reversible(self) -> None:
        """| builds a reversible reaction that splits into forward and reverse reactions."""
        a, b, c, d = species("A B C D")
        rxn: Reaction = (a + b | c + d).k(2).r(3)
        self.assertTrue(rxn.reversible)
        forward, reverse = replace_reversible_rxns([rxn])
        self.assertEqual([a, b], forward.reactants.species)
        self.assertEqual([c, d], reverse.reactants.species)
        self.assertEqual(2, forward.rate_constant)
        self.assertEqual(3, reverse.rate_constant)
        with self.assertRaises(ValueError):
            (a >> b).r(2)

    def test_mass_action_units(self) -> None:
        """Mass-action rate constants convert to stochastic ones via Avogadro's number."""
        a, b = species("A B")
        rxn = (a + b >> a).k(avogadro, units=RateConstantUnits.mass_action)
        self.assertAlmostEqual(1.0, rxn.rate_constant_stochastic)
        # for a unimolecular reaction mass-action and stochastic units coincide (batss rejects this)
        self.assertEqual(2.5, (a >> b).k(2.5, units=RateConstantUnits.mass_action).rate_constant_stochastic)

    def test_exported_rates_scale_with_volume(self) -> None:
        """Exported rate constants are divided by volume ** (order - 1)."""
        a, b = species("A B")
        rxns = [(None >> a).k(2), (a >> b).k(3), (a + b >> None).k(5), (2 * a + b >> a).k(7)]
        crn = CRN(rxns, [a, b])
        exported = crn.exportable_reactions(volume=10.0)
        self.assertEqual([([], [0], 20.0), ([0], [1], 3.0), ([0, 1], [], 0.5), ([0, 0, 1], [0], 0.07)], exported)


class TestSimulationInterface(unittest.TestCase):
    """The batss-compatible Simulation interface, on a Lotka-Volterra CRN."""
    def setUp(self) -> None:
        """Lotka-Volterra reactions on species R and F."""
        self.r, self.f = species("R F")
        self.rxns = [self.r >> 2 * self.r, (self.r + self.f >> 2 * self.f).k(1), self.f >> None]

    def test_run_records_history(self) -> None:
        """run records history at the given interval, relative to the current time."""
        sim = Simulation({self.r: 500, self.f: 500}, self.rxns, seed=0)
        sim.run(2.0, 0.25, timer=False)
        h = sim.history
        self.assertIsInstance(h, pd.DataFrame)
        self.assertEqual(["F", "R"], list(h.columns))
        self.assertEqual([0.25 * i for i in range(9)], list(h.index))
        self.assertEqual("time", h.index.name)
        self.assertEqual(2.0, sim.time)
        self.assertEqual(1000, sim.n)
        self.assertEqual(1000, sim.volume)
        np.testing.assert_array_equal(h.iloc[-1].to_numpy(), sim.config_array)
        # run is relative: a second call continues from the current time
        sim.run(1.0, 0.5, timer=False)
        self.assertEqual(3.0, sim.time)
        self.assertEqual([2.5, 3.0], list(sim.history.index[-2:]))

    def test_history_interval_function_and_stopping_interval(self) -> None:
        """history_interval may be a function of the current time."""
        sim = Simulation({self.r: 500, self.f: 500}, self.rxns, seed=0)
        sim.run(4.0, history_interval=lambda t: 1.0 if t < 2 else 2.0, stopping_interval=0.1, timer=False)
        self.assertEqual([0.0, 1.0, 2.0, 4.0], list(sim.history.index))

    def test_floating_point_schedule_does_not_duplicate_last_record(self) -> None:
        """Rounding in the recording schedule does not record the final time twice."""
        sim = Simulation({self.r: 50, self.f: 50}, self.rxns, seed=1)
        sim.run(10.0, 0.01, timer=False)
        self.assertEqual(1001, len(sim.history))
        self.assertTrue(sim.history.index.is_unique)

    def test_reproducible_with_seed(self) -> None:
        """The same seed gives the same history; different seeds give different ones."""
        def history(seed: int) -> pd.DataFrame:
            """History of a run with the given seed."""
            sim = Simulation({self.r: 5000, self.f: 5000}, self.rxns, seed=seed)
            sim.run(3.0, 0.1, timer=False)
            return sim.history

        pd.testing.assert_frame_equal(history(11), history(11))
        self.assertFalse(history(11).equals(history(12)))

    def test_wallclock_interruptions_do_not_change_the_result(self) -> None:
        """Returning control to Python mid-interval (as progress bars do) must not change the sample."""

        def final(max_wallclock: float | None) -> list[int]:
            """Configuration at time 2, running the Rust core with the given wall-clock limit per call."""
            rust = Simulation({self.r: 50_000, self.f: 50_000}, self.rxns, seed=5).simulator
            while rust.time < 2.0:
                rust.run(2.0, max_wallclock)
            return rust.config

        self.assertEqual(final(None), final(0.0))

    def test_run_until_condition(self) -> None:
        """run stops at the first recorded time at which the condition holds."""
        n = 1000
        sim = Simulation({self.r: n // 2, self.f: n // 2}, self.rxns, seed=0)

        def extinct(config: dict) -> bool:
            """Whether R or F has died out."""
            return config.get(self.r, 0) == 0 or config.get(self.f, 0) == 0

        sim.run(extinct, 0.5, timer=False)
        self.assertTrue(extinct(sim.config_dict))
        self.assertEqual(sim.time, sim.history.index[-1])

    def test_run_until_silent(self) -> None:
        """run() with no end time stops when no reaction can occur; silence time can be sampled."""
        leader, follower = species("L F")
        sim = Simulation({leader: 20}, [2 * leader >> leader + follower], seed=1)
        sim.run()  # until silent
        self.assertEqual({leader: 1, follower: 19}, sim.config_dict)
        self.assertTrue(sim.silent())
        silence = sim.time
        self.assertTrue(0 < silence < math.inf)
        self.assertEqual(silence, sim.history.index[-1])
        # a fixed-time run of a silent configuration just advances time
        sim.run(5.0, 1.0, timer=False)
        self.assertEqual(silence + 5.0, sim.time)
        self.assertEqual({leader: 1, follower: 19}, sim.config_dict)
        t = sim.sample_silence_time()
        self.assertTrue(0 < t < math.inf)
        self.assertEqual({leader: 1, follower: 19}, sim.config_dict)

    def test_reset_and_set_config(self) -> None:
        """reset and set_config change the configuration (from a dict or an array) and the history."""
        sim = Simulation({self.r: 500, self.f: 500}, self.rxns, seed=0)
        sim.run(1.0, 0.5, timer=False)
        sim.reset()
        self.assertEqual(0.0, sim.time)
        self.assertEqual(1, len(sim.history))
        self.assertEqual({self.r: 500, self.f: 500}, sim.config_dict)
        sim.reset({self.r: 7})
        self.assertEqual({self.r: 7}, sim.config_dict)
        sim.set_config({self.r: 3, self.f: 4})
        self.assertEqual({self.r: 3, self.f: 4}, sim.config_dict)
        self.assertEqual(2, len(sim.history))
        sim.set_config(np.array([1, 2]))
        self.assertEqual({self.f: 1, self.r: 2}, sim.config_dict)

    def test_sample_future_configuration(self) -> None:
        """Sampled future configurations form a DataFrame, and the simulation is left unchanged."""
        sim = Simulation({self.r: 500, self.f: 500}, self.rxns, seed=0)
        sim.run(1.0, 1.0, timer=False)
        before = sim.config_dict
        samples = sim.sample_future_configuration(0.5, num_samples=20)
        self.assertEqual((20, 2), samples.shape)
        self.assertEqual(["F", "R"], list(samples.columns))
        self.assertEqual("trial #", samples.index.name)
        self.assertEqual(before, sim.config_dict)  # unchanged
        self.assertEqual(1.0, sim.time)
        self.assertGreater(samples.drop_duplicates().shape[0], 1)

    def test_time_units(self) -> None:
        """With time_units the history index is a TimedeltaIndex."""
        sim = Simulation({self.r: 500, self.f: 500}, self.rxns, time_units="seconds", seed=1)
        sim.run(1.0, 0.5, timer=False)
        self.assertIsInstance(sim.history.index, pd.TimedeltaIndex)
        self.assertEqual(pd.Timedelta(seconds=1), sim.history.index[-1])

    def test_reactions_string(self) -> None:
        """Simulation.reactions lists the reactions as written."""
        sim = Simulation({self.r: 5, self.f: 5}, self.rxns)
        # .k(1) stores the int as given (as in batss), so it prints as 1 rather than 1.0
        self.assertEqual("R -->(1.0) R + R\nR + F -->(1) F + F\nF -->(1.0) ", sim.reactions)

    def test_pickle(self) -> None:
        """A pickled simulation can be restored and continued."""
        sim = Simulation({self.r: 500, self.f: 500}, self.rxns, seed=0)
        sim.run(1.0, 0.5, timer=False)
        clone = pickle.loads(pickle.dumps(sim))
        self.assertEqual(sim.config_dict, clone.config_dict)
        self.assertEqual(1.0, clone.time)
        clone.run(1.0, 0.5, timer=False)
        self.assertEqual(2.0, clone.time)
        self.assertEqual(5, len(clone.history))

    def test_volume_default_and_explicit(self) -> None:
        """Volume defaults to the population size and scales bimolecular propensities."""
        a, b = species("A B")
        rxns = [(a + b >> 2 * b).k(1)]
        sim = Simulation({a: 90, b: 10}, rxns)
        self.assertEqual(100, sim.volume)
        # propensity = k / V * A * B
        self.assertAlmostEqual(90 * 10 / 100, sim.simulator.total_propensity())
        sim = Simulation({a: 90, b: 10}, rxns, volume=3.0)
        self.assertAlmostEqual(90 * 10 / 3, sim.simulator.total_propensity())

    def test_snapshots_and_progress_bar(self) -> None:
        """Snapshots can be added and moved in time; the default progress bar is removed after run."""
        import matplotlib

        matplotlib.use("Agg")
        from leapex.snapshot import HistoryPlotter, StatePlotter

        sim = Simulation({self.r: 500, self.f: 500}, self.rxns, seed=1)
        sim.add_snapshot(StatePlotter())
        sim.add_snapshot(HistoryPlotter())
        sim.run(1.0, 0.25)
        sim.set_snapshot_index(2)
        sim.set_snapshot_time(0.5)
        self.assertEqual(0.5, sim.snapshots[0].time)
        sim2 = Simulation({self.r: 500, self.f: 500}, self.rxns, seed=1)
        sim2.run(1.0, 0.25, timer=True)  # default progress bar is added and removed
        self.assertEqual([], sim2.snapshots)

    def test_time_trials(self) -> None:
        """time_trials returns one row per trial for each population size."""
        leader, follower = species("L F")
        df = time_trials([2 * leader >> leader + follower], [10, 20], lambda n: {leader: n}, num_trials=5)
        self.assertEqual(10, len(df))
        self.assertEqual({10, 20}, set(df["n"]))


class TestDirectMode(unittest.TestCase):
    """Gillespie steps replace batches where batches would be short (never affecting correctness)."""

    def test_small_counts_use_direct_steps(self) -> None:
        """At small counts Gillespie steps are used, unless direct_threshold is 0."""
        a, b = species("A B")
        sim = Simulation({a: 50, b: 50}, [(a + b >> 2 * b).k(1), (b >> a).k(1)], seed=2)
        sim.run(2.0, 2.0, timer=False)
        self.assertGreater(sim.stats["direct_steps"], 0)
        sim = Simulation({a: 50, b: 50}, [(a + b >> 2 * b).k(1), (b >> a).k(1)], seed=2, direct_threshold=0)
        sim.run(2.0, 2.0, timer=False)
        self.assertEqual(0, sim.stats["direct_steps"])
        self.assertGreater(sim.stats["batches"], 0)

    def test_large_counts_use_batches(self) -> None:
        """At large counts almost all reactions are simulated in batches."""
        r, f = species("R F")
        n = 10**7
        sim = Simulation({r: n // 2, f: n // 2}, [r >> 2 * r, (r + f >> 2 * f).k(1), f >> None], seed=2)
        sim.run(0.5, 0.5, timer=False)
        stats = sim.stats
        self.assertLess(stats["direct_steps"], stats["reactions"] / 10_000)
        self.assertFalse(sim.simulator.in_direct_mode)

    def test_threshold_setter(self) -> None:
        """direct_threshold can be read and set, and rejects negative values."""
        a, b = species("A B")
        sim = Simulation({a: 5}, [a >> b])
        self.assertEqual(5.0, sim.simulator.direct_threshold)
        sim.simulator.direct_threshold = 0.0
        self.assertEqual(0.0, sim.simulator.direct_threshold)
        with self.assertRaises(ValueError):
            sim.simulator.direct_threshold = -1.0


class TestBatchBy(unittest.TestCase):
    """The option to sample batches by time."""

    def test_option(self) -> None:
        """The default is by reactions; both options can be read and set, and bad values are rejected."""
        a, b = species("A B")
        sim = Simulation({a: 5}, [a >> b])
        self.assertEqual(("reactions", 3.0), (sim.simulator.batch_by, sim.simulator.time_cap_margin))
        sim = Simulation({a: 5}, [a >> b], batch_by="time", time_cap_margin=2)
        self.assertEqual(("time", 2.0), (sim.simulator.batch_by, sim.simulator.time_cap_margin))
        restored = pickle.loads(pickle.dumps(sim))
        self.assertEqual(("time", 2.0), (restored.simulator.batch_by, restored.simulator.time_cap_margin))
        sim.simulator.batch_by = "reactions"
        sim.simulator.time_cap_margin = -1.0
        self.assertEqual(("reactions", -1.0), (sim.simulator.batch_by, sim.simulator.time_cap_margin))
        with self.assertRaises(ValueError):
            Simulation({a: 5}, [a >> b], batch_by="attempts")  # type: ignore[arg-type]
        for margin in [math.nan, math.inf, 11, -11]:
            with self.assertRaises(ValueError):
                Simulation({a: 5}, [a >> b], batch_by="time", time_cap_margin=margin)

    def test_run(self) -> None:
        """A run with history records exactly the scheduled times, and is reproducible."""
        r, f = species("R F")
        rxns = [r >> 2 * r, (r + f >> 2 * f).k(1), f >> None]
        histories = []
        for _ in range(2):
            sim = Simulation({r: 5 * 10**5, f: 5 * 10**5}, rxns, seed=4, batch_by="time")
            sim.run(2.0, 0.1, timer=False)
            self.assertEqual(21, len(sim.history))
            self.assertEqual(2.0, sim.time)
            self.assertGreater(sim.stats["batches"], 0)
            histories.append(sim.history)
        pd.testing.assert_frame_equal(*histories)


class TestNullReactions(unittest.TestCase):
    """Reactions that cannot change the configuration are dropped before simulation."""
    def test_null_reactions_ignored(self) -> None:
        """A + B -> A + B cannot change the configuration; it is not simulated or counted."""
        a, b = species("A B")
        sim = Simulation({a: 1000, b: 1000}, [(a + b >> a + b).k(1000), (a >> b).k(1)], seed=1)
        self.assertEqual(1, sim.simulator.num_reactions)
        sim.run()  # until silent: all A become B
        self.assertEqual({b: 2000}, sim.config_dict)
        self.assertEqual(1000, sim.stats["reactions"])
        self.assertIn("A + B -->(1000) A + B", sim.reactions)  # still shown as written

    def test_rate_zero_reactions_ignored(self) -> None:
        """Reactions with rate constant 0 are not simulated."""
        a, b = species("A B")
        sim = Simulation({a: 100}, [(a >> b).k(1), (2 * b >> None).k(0)], seed=1)
        self.assertEqual(1, sim.simulator.num_reactions)
        sim.run()
        self.assertEqual({b: 100}, sim.config_dict)

    def test_only_null_reactions_is_silent(self) -> None:
        """A CRN whose only reaction is null is silent, and running it changes nothing."""
        (a,) = species("A")
        sim = Simulation({a: 3}, [(a >> a).k(1)], seed=1)
        self.assertTrue(sim.silent())
        sim.run(1.0, 0.5, timer=False)
        self.assertEqual({a: 3}, sim.config_dict)


class TestRunRobustness(unittest.TestCase):
    """Simulation.run stays consistent after errors and does not depend on wall-clock timing."""
    def setUp(self) -> None:
        """Lotka-Volterra reactions on species R and F."""
        self.r, self.f = species("R F")
        self.rxns = [self.r >> 2 * self.r, (self.r + self.f >> 2 * self.f).k(1), self.f >> None]

    def test_exception_in_detector_keeps_state_consistent(self) -> None:
        """An exception in a run_until callable leaves time, history and snapshots consistent."""
        sim = Simulation({self.r: 5000, self.f: 5000}, self.rxns, seed=3)
        calls = []

        def detector(config: dict) -> bool:
            """Never stops the run; raises on its third call."""
            calls.append(1)
            if len(calls) == 3:
                raise RuntimeError("boom")
            return False

        with self.assertRaises(RuntimeError):
            sim.run(detector, 0.25, stopping_interval=0.1)
        self.assertEqual(sim.simulator.time, sim.time)
        self.assertEqual(sim.time, sim.history.index[-1])
        self.assertEqual([], sim.snapshots)  # the automatic progress bar was removed
        sim.run(0.5, 0.01, timer=False)  # and the simulation can continue normally
        self.assertAlmostEqual(sim.time, sim.history.index[-1])

    def test_invalid_history_interval_leaves_no_progress_bar(self) -> None:
        """A rejected history_interval leaves no progress bar behind and does not advance time."""
        sim = Simulation({self.r: 50, self.f: 50}, self.rxns, seed=3)
        with self.assertRaises(ValueError):
            sim.run(1.0, history_interval=0)
        with self.assertRaises(ValueError):
            sim.run(1.0, history_interval=lambda t: -1.0)
        self.assertEqual([], sim.snapshots)
        self.assertEqual(0.0, sim.time)

    def test_detector_runs_only_on_schedule(self) -> None:
        """A callable run_until is evaluated only at scheduled times, not whenever Rust returns early to
        refresh snapshots, so a seeded run stops at the same time whatever the wall-clock speed."""
        import matplotlib

        matplotlib.use("Agg")
        from leapex.snapshot import HistoryPlotter

        n = 200_000

        def detector(config: dict) -> bool:
            """Whether R has reached 55% of n."""
            return config.get(self.r, 0) >= 0.55 * n

        def final(snapshot_update_time: float | None) -> tuple[float, dict]:
            """Stopping time and configuration, optionally with a snapshot that makes Rust return early."""
            sim = Simulation({self.r: n // 2, self.f: n // 2}, self.rxns, seed=42)
            if snapshot_update_time is not None:
                sim.add_snapshot(HistoryPlotter(update_time=snapshot_update_time))
            sim.run(detector, 0.5, stopping_interval=0.25, timer=False)
            return sim.time, sim.config_dict

        reference = final(None)
        self.assertEqual(0.0, reference[0] % 0.25)
        self.assertEqual(reference, final(0.0))  # Rust returns after every chunk

    def test_infinite_snapshot_update_time(self) -> None:
        """A snapshot with update_time = inf does not stall the run."""
        import matplotlib

        matplotlib.use("Agg")
        from leapex.snapshot import HistoryPlotter

        sim = Simulation({self.r: 500, self.f: 500}, self.rxns, seed=1)
        sim.add_snapshot(HistoryPlotter(update_time=math.inf))
        sim.run(1.0, 0.5)
        self.assertEqual(1.0, sim.time)

    def test_reactions_are_copied(self) -> None:
        """Changing a rate after constructing a Simulation must not affect it, or its copies."""
        rxns = [self.r >> 2 * self.r, (self.r + self.f >> 2 * self.f).k(1), self.f >> None]
        sim = Simulation({self.r: 500, self.f: 500}, rxns, seed=0)
        before = sim.simulator.propensities()
        rxns[1].k(100.0)
        clone = pickle.loads(pickle.dumps(sim))
        self.assertEqual(before, clone.simulator.propensities())
        self.assertIn("R + F -->(1) F + F", sim.reactions)


class TestNotationExtras(unittest.TestCase):
    """Less common notation: None as a side of a reaction, and mass-action units of every order."""
    def test_none_as_reactants_and_reversible_with_none(self) -> None:
        """None as reactants or products, including in reversible reactions."""
        a, b = species("A B")
        rxn = None >> 2 * a
        self.assertEqual([], rxn.reactants.species)
        self.assertEqual([a, a], rxn.products.species)
        rxn = None >> a + b
        self.assertEqual([a, b], rxn.products.species)
        rxn = (a | None).k(2).r(3)
        self.assertTrue(rxn.reversible)
        self.assertEqual([], rxn.products.species)
        rxn = None | a
        self.assertEqual([], rxn.reactants.species)
        rxn = (a + b) | None
        self.assertEqual([], rxn.products.species)
        sim = Simulation({a: 10}, [(a | None).k(1).r(5)], volume=10, seed=1)
        self.assertEqual(2, sim.simulator.num_reactions)

    def test_mass_action_conversion_for_every_order(self) -> None:
        """Mass-action units convert correctly for orders 0, 2 and 3, and for reverse reactions."""
        a, b, c = species("A B C")
        units = RateConstantUnits.mass_action
        volume = 1e-15  # liters
        rxns = [
            (None >> a).k(1, units=units),  # M/s
            (a + b >> c).k(1, units=units),  # /M/s
            (2 * a + b >> c).k(1, units=units),  # /M^2/s
        ]
        exported = CRN(rxns, [a, b, c]).exportable_reactions(volume)
        n_av = avogadro * volume
        expected = [1 * n_av, 1 / n_av, 1 / n_av**2]
        for (_, _, rate), want in zip(exported, expected):
            self.assertAlmostEqual(1.0, rate / want, places=12)
        # the reverse of a reversible reaction converts at its own order
        rev = (a + b | c).k(1, units=units).r(1, units=units)
        forward, reverse = CRN([rev], [a, b, c]).exportable_reactions(volume)
        self.assertAlmostEqual(1.0, forward[2] * n_av, places=12)
        self.assertAlmostEqual(1.0, reverse[2], places=12)


class TestErrors(unittest.TestCase):
    """Invalid inputs raise ValueError or TypeError."""
    def test_bad_inputs(self) -> None:
        """Invalid configurations, reactions and Simulation parameters are rejected."""
        a, b = species("A B")
        (c,) = species("C")
        rxns = [a >> b]
        with self.assertRaises(ValueError):
            Simulation({c: 1}, rxns)  # species not in reactions
        with self.assertRaises(ValueError):
            Simulation({a: -1}, rxns)
        with self.assertRaises(ValueError):
            Simulation({a: 1.5}, rxns)
        with self.assertRaises(TypeError):
            Simulation({a: 1}, {(a, b): (b, b)})  # population-protocol dict rule
        with self.assertRaises(ValueError):
            Simulation({}, rxns)  # empty configuration needs an explicit volume
        with self.assertRaises(ValueError):
            Simulation({a: 1}, rxns, batch_length=0)
        with self.assertRaises(ValueError):
            Simulation({a: 1}, rxns, target_exceptions=0)
        with self.assertRaises(ValueError):
            Simulation({a: 1}, [(a >> b).k(-1)])
        self.assertEqual({a: 1000000}, Simulation({a: 1e6}, rxns).config_dict)  # integral floats are fine
        with self.assertRaises(ValueError):
            Simulation({a: 1}, rxns, batch_length=2**40 + 1)  # beyond L_max
        with self.assertRaises(ValueError):
            Simulation({a: 1}, rxns, max_batch_length=2**41)
        sim = Simulation({a: 1}, rxns, batch_length=2**40)
        with self.assertRaises(ValueError):
            sim.set_config(np.array([1.5, 2.0]))  # non-integral counts
        sim.set_config(np.array([3.0, 2.0]))  # integral floats are fine
        self.assertEqual({a: 3, b: 2}, sim.config_dict)
        with self.assertRaises(ValueError):
            sim.simulator.reset([1, 1], math.nan)
        with self.assertRaises(ValueError):
            sim.simulator.run(1.0, math.nan)  # NaN wall-clock limit

    def test_bad_run_arguments(self) -> None:
        """Invalid arguments to run are rejected."""
        a, b = species("A B")
        sim = Simulation({a: 10}, [a >> b])
        with self.assertRaises(ValueError):
            sim.run(1.0, history_interval=0, timer=False)
        with self.assertRaises(ValueError):
            sim.run(-1.0, timer=False)
        with self.assertRaises(TypeError):
            sim.run("forever", timer=False)  # type: ignore
        with self.assertRaises(ValueError):
            sim.simulator.run(math.inf)  # infinite time needs stop_when_silent


class TestRustSimulator(unittest.TestCase):
    """The Rust LeapexSimulator directly: propensity bounds, batch lengths, extreme counts."""
    def test_propensity_bounds(self) -> None:
        """Propensity bounds over N - 1 reactions match hand-computed values."""
        # A + B -> 2B (c = 0.5), A -> 0 (c = 2), from A = 10, B = 4
        rust = LeapexSimulator([10, 4], [([0, 1], [1, 1], 0.5), ([0], [], 2.0)], seed=1)
        lower, upper = rust.propensity_bounds(1)
        self.assertEqual(lower, upper)
        self.assertEqual([0.5 * 10 * 4, 2.0 * 10], lower)
        # N = 4 (h = 3): A in [7, 10], B in [4, 7]
        lower, upper = rust.propensity_bounds(4)
        self.assertEqual([0.5 * 7 * 4, 2.0 * 7], lower)
        self.assertEqual([0.5 * 10 * 7, 2.0 * 10], upper)
        # N = 100: A can reach 0
        lower, upper = rust.propensity_bounds(100)
        self.assertEqual([0.0, 0.0], lower)

    def test_bounds_hold_along_trajectories(self) -> None:
        """l <= a(x) <= u in every configuration reachable within N - 1 reactions.

        Walks pick uniformly among the *applicable* reactions (not by propensity), so unlikely but
        reachable configurations are visited too."""
        rxns = [([0, 0], [1], 0.01), ([1], [0, 0], 1.0), ([0, 1], [2], 0.02), ([2], [], 0.3), ([], [0], 5.0)]
        changes = []
        for reactants, products, _ in rxns:
            change = np.zeros(3, dtype=np.int64)
            np.subtract.at(change, reactants, 1)
            np.add.at(change, products, 1)
            changes.append(change)
        rng = np.random.default_rng(0)
        for trial in range(300):
            x0 = [int(v) for v in rng.integers(0, 60, size=3)]
            length = int(rng.integers(1, 40))
            rust = LeapexSimulator(x0, rxns, seed=trial)
            lower, upper = rust.propensity_bounds(length)
            x = np.array(x0)
            for step in range(length):
                rust.reset([int(v) for v in x])
                props = rust.propensities()
                for r in range(len(rxns)):
                    self.assertLessEqual(lower[r], props[r], f"trial {trial} step {step} reaction {r}")
                    self.assertLessEqual(props[r], upper[r], f"trial {trial} step {step} reaction {r}")
                applicable = [r for r in range(len(rxns)) if props[r] > 0]
                if not applicable or step == length - 1:
                    break
                x = x + changes[int(rng.choice(applicable))]
                self.assertTrue((x >= 0).all())

    def test_long_batches_at_large_counts(self) -> None:
        """At large counts the adaptive batch length is long, so batches are few."""
        r, f = species("R F")
        n = 10**7
        sim = Simulation({r: n // 2, f: n // 2}, [r >> 2 * r, (r + f >> 2 * f).k(1), f >> None], seed=2)
        sim.run(1.0, 1.0, timer=False)
        stats = sim.stats
        self.assertGreater(stats["reactions"], 0.9e7)
        self.assertGreater(stats["reactions"] / stats["batches"], 500)

    def test_extreme_counts(self) -> None:
        """Counts near 1e15 (well beyond 2^53 in products) run without overflow or precision trouble."""
        x, y = species("X Y")
        n = 10**15
        sim = Simulation({x: n, y: n}, [(2 * x + y >> 3 * x).k(1), (x >> y).k(1)], seed=4)
        sim.run(1e-4, 1e-4, timer=False)
        self.assertEqual(2 * n, sum(sim.config_dict.values()))
        self.assertGreater(sim.stats["reactions"], 10**10)


if __name__ == "__main__":
    unittest.main()
