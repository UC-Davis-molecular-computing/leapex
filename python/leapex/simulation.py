"""
A module for simulating chemical reaction networks.

The main class :class:`Simulation` is created with a list of reactions and the initial condition,
and is responsible for running the simulation. Its interface is the same as that of
:class:`batss.Simulation`:

.. code-block:: python

    from leapex import species, Simulation

    a, b, u = species('A B U')
    approx_majority = [
        a + b >> 2 * u,
        a + u >> 2 * a,
        b + u >> 2 * b,
    ]
    n = 10 ** 5
    init_config = {a: 51 * n // 100, b: 49 * n // 100}
    sim = Simulation(init_config, approx_majority)
    sim.run()
    sim.history.plot()

:func:`time_trials` is a convenience function used for gathering data about the
convergence time of a CRN.
"""

from __future__ import annotations

import copy
import math
import numbers
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Callable, Iterable, TypeAlias, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
from natsort import natsorted
from tqdm.auto import tqdm

from leapex.crn import CRN, Reaction, Specie
from leapex.leapex_rust import LeapexSimulator
from leapex.snapshot import Snapshot, TimeUpdate

ConvergenceDetector: TypeAlias = Callable[[dict[Specie, int]], bool]
"""A function mapping a configuration (dict from species to counts) to True when the run should stop."""

InitialCondition: TypeAlias = dict[Specie, int]

SIMULATOR_METHODS = ("leapex", "crn", "gillespie")


def _as_count(value: Any, specie: Any) -> int:
    """Convert an initial count to a nonnegative int, rejecting non-integral values."""
    if isinstance(value, bool):
        raise TypeError(f"count of {specie} must be an integer, not {value!r}")
    if isinstance(value, numbers.Integral):
        count = int(value)
    elif isinstance(value, numbers.Real) and float(value).is_integer():
        count = int(value)
    else:
        raise ValueError(f"count of {specie} must be a nonnegative integer, got {value!r}")
    if count < 0:
        raise ValueError(f"count of {specie} must be nonnegative, got {count}")
    return count


@dataclass
class Simulation:
    """Class to simulate a chemical reaction network with the leapex algorithm."""

    state_list: list[Specie]
    """A sorted list of all species."""

    state_dict: dict[Specie, int]
    """Maps species to their integer index, used in array representations of configurations."""

    simulator: LeapexSimulator
    """The Rust simulator (:class:`leapex.leapex_rust.LeapexSimulator`) that performs the simulation."""

    configs: list[npt.NDArray[np.int64]]
    """A list of all configurations that have been recorded during the simulation, as integer arrays."""

    time: float
    """The current time."""

    times: list[float]
    """A list of all the corresponding times for configs."""

    n: int
    """The total molecular count of the initial configuration."""

    volume: float
    """The volume. A reaction with ``o`` reactants has its rate constant divided by ``volume ** (o - 1)``."""

    time_units: str | None
    """
    The units that time is in.

    For options see https://pandas.pydata.org/docs/reference/api/pandas.to_timedelta.html
    """

    continuous_time: bool
    """Always True: CRNs are simulated in continuous time (kept for compatibility with batss)."""

    column_names: list[str]
    """Columns of :data:`Simulation.history`: the names of the species in :data:`Simulation.state_list`."""

    snapshots: list[Snapshot]
    """
    A list of :class:`leapex.snapshot.Snapshot` objects, which get periodically called during the
    running of the simulation to give live updates.
    """

    rng: np.random.Generator
    """A numpy random generator, seeded with :data:`Simulation.seed` (not used by the simulator itself)."""

    seed: int | None
    """The optional integer seed used inside the Rust simulator."""

    simulator_method: str
    """``'leapex'`` (the batched algorithm) or ``'gillespie'`` (Gillespie's direct method, one reaction at a time)."""

    def __init__(
        self,
        init_config: dict[Specie, int],
        rule: Iterable[Reaction],
        *,
        seed: int | None = None,
        volume: float | None = None,
        continuous_time: bool | None = None,
        time_units: str | None = None,
        simulator_method: str = "leapex",
        target_exceptions: float = 1.0,
        max_batch_length: int | None = None,
        batch_length: int | None = None,
        direct_threshold: float = 5.0,
    ) -> None:
        """
        Initialize a Simulation.

        Args:
            init_config: The starting configuration, as a dictionary mapping species to
                (nonnegative integer) counts.

            rule: The reactions of the CRN, as an iterable of :class:`leapex.crn.Reaction` objects
                (built with :func:`leapex.crn.species` and the ``>>``, ``|``, ``.k``, ``.r`` notation).

            seed: An optional integer seed for all pseudorandom number generation. With a seed,
                a simulation is exactly reproducible. Defaults to None (seeded from the OS).

            volume: The volume. A reaction with ``o`` reactants has its rate constant divided by
                ``volume ** (o - 1)``. Defaults to None, meaning the total initial count ``n``,
                which keeps the time scale independent of the population size.

            continuous_time: Must be None or True; CRNs are simulated in continuous time.
                (Accepted for compatibility with batss.)

            time_units: An optional string given the units that time is in. Defaults to None.
                This must be a valid string to pass as unit to pandas.to_timedelta.

            simulator_method: ``'leapex'`` (default; ``'crn'`` is accepted as a synonym for
                compatibility with batss) for the batched algorithm, or ``'gillespie'`` for
                Gillespie's direct method, which simulates one reaction at a time and is mainly
                useful as a reference.

            target_exceptions: Tuning parameter of the batched algorithm (it never affects
                correctness): the batch length ``L`` is chosen so that the expected number of
                exceptional events among ``L`` clock rings is about this value. Defaults to 1.

            max_batch_length: Optional upper limit on the batch length ``L`` (at most ``2**40``, the
                default).

            batch_length: If given, every batch uses exactly this ``L`` (between 1 and ``2**40``)
                instead of choosing it adaptively (for testing; any value is correct, but most are slow).

            direct_threshold: Tuning parameter (it never affects correctness): while the expected
                number of reactions per batch is below this -- typically because some species with
                a large share of the total propensity has a small count -- leapex simulates with
                Gillespie direct-method steps instead, which are then cheaper per reaction. ``0``
                disables this (batches only). Defaults to 5.

        Reactions with no net change (such as ``A -> A`` or ``A + B -> A + B``) or with rate constant 0
        cannot change the configuration, so they are not simulated (and not counted in
        :data:`Simulation.stats`).
        """
        if continuous_time is False:
            raise ValueError("leapex simulates CRNs in continuous time only; continuous_time must be None or True")
        method = simulator_method.lower()
        if method not in SIMULATOR_METHODS:
            raise ValueError(f"simulator_method must be one of {SIMULATOR_METHODS}, got {simulator_method!r}")
        self.simulator_method = "leapex" if method == "crn" else method

        rule_list = list(rule) if not isinstance(rule, (dict, str)) and not callable(rule) else None
        if rule_list is None or not all(isinstance(rxn, Reaction) for rxn in rule_list):
            raise TypeError(
                "rule must be an iterable of Reaction objects (leapex simulates CRNs; the population-protocol "
                "rule formats of batss's old simulators are not supported)"
            )
        if len(rule_list) == 0:
            raise ValueError("rule must contain at least one reaction")
        # A private copy: Reaction objects are mutable (.k() and .r() change them in place), and the
        # simulator is rebuilt from these when a Simulation is unpickled or copied.
        rule_list = copy.deepcopy(rule_list)

        species_set: set[Specie] = set()
        for rxn in rule_list:
            species_set.update(rxn.reactants.species)
            species_set.update(rxn.products.species)
        for sp in init_config.keys():
            if sp not in species_set:
                raise ValueError(f'species "{sp}" in init_config not found in the reactions: {rule_list}')

        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.time_units = time_units
        self.continuous_time = True
        self.state_list = natsorted(species_set, key=lambda x: repr(x))
        self.state_dict = {state: i for i, state in enumerate(self.state_list)}
        self.column_names = [str(s) for s in self.state_list]
        self._crn = CRN(reactions=rule_list, species=self.state_list)

        init_array = self.array_from_dict(init_config)
        self.n = int(init_array.sum())
        if volume is None:
            if self.n == 0:
                raise ValueError("the initial configuration is empty, so volume must be given explicitly")
            volume = self.n
        if not (math.isfinite(volume) and volume > 0):
            raise ValueError(f"volume must be positive and finite, got {volume}")
        self.volume = volume
        self._simulator_options = dict(
            target_exceptions=target_exceptions,
            max_batch_length=max_batch_length,
            batch_length=batch_length,
            direct_threshold=direct_threshold,
        )
        self.initialize_simulator(init_array)

        self.configs = []
        self.times = []
        self.time = 0.0
        self.snapshots = []
        self.add_config()
        self._history = self._history_frame(self.configs, self.times)

    def initialize_simulator(self, config: npt.NDArray[np.integer], time: float = 0.0) -> None:
        """
        Build the Rust simulator for the given configuration.

        Args:
            config: The configuration array (ordered like :data:`Simulation.state_list`).
            time: The time at which the simulator starts.
        """
        reactions = self._crn.exportable_reactions(self.volume)
        self.simulator = LeapexSimulator(
            [int(c) for c in config],
            reactions,
            seed=self.seed,
            method=self.simulator_method,
            **self._simulator_options,
        )
        if time != 0.0:
            self.simulator.reset([int(c) for c in config], time)

    def array_from_dict(self, d: dict[Specie, Any]) -> npt.NDArray[np.int64]:
        """Convert a configuration dictionary to an array.

        Args:
            d: A dictionary mapping species to counts.

        Returns:
            An array giving counts of all species, in the order of :data:`Simulation.state_list`.
        """
        a = np.zeros(len(self.state_list), dtype=np.int64)
        for k, v in d.items():
            if k not in self.state_dict:
                raise ValueError(f'species "{k}" not found in the reactions')
            a[self.state_dict[k]] += _as_count(v, k)
        return a

    def silent(self) -> bool:
        """True if the configuration is silent (no reaction can occur)."""
        return self.simulator.silent

    def run(
        self,
        run_until: float | ConvergenceDetector | None = None,
        history_interval: float | Callable[[float], float] = 1.0,
        stopping_interval: float = 1.0,
        timer: bool = True,
    ) -> None:
        """Runs the simulation.

        Can give a fixed amount of time to run the simulation, or a function that checks
        the configuration for convergence.

        Args:
            run_until: The stop condition. To run for a fixed amount of time, give
                a numerical value; the simulation then always advances by exactly that amount
                (a configuration that becomes silent simply stays as it is). To run until a
                convergence criterion, give a function mapping a configuration (as a dictionary
                mapping species to counts) to a boolean; the run will stop when the function returns
                True (or the configuration becomes silent). Defaults to None, meaning: run until the
                configuration is silent (no reaction can occur), stopping at the time of the last
                reaction. Beware that this never returns if the CRN cannot become silent.

            history_interval: The length to run the simulator before recording data,
                in current time units. Defaults to 1.
                This can either be a float, or a function that takes the current time and
                and returns a float.

            stopping_interval: The length to run the simulator before checking for the stop
                condition.

            timer: If True, and there are no other snapshot objects, a default :class:`leapex.snapshot.TimeUpdate`
                snapshot will be created to print updates with the current time.
                Defaults to True.
        """
        if not stopping_interval > 0:
            raise ValueError("stopping_interval must always be strictly positive.")
        if not callable(history_interval) and not history_interval > 0:
            raise ValueError("history_interval must always be strictly positive.")

        end_time: float | None = None
        stop_when_silent = True
        stop_condition: Callable[[], bool]
        if run_until is None:

            def stop_condition() -> bool:
                return False

        elif isinstance(run_until, numbers.Real) and not isinstance(run_until, bool):
            if not run_until >= 0:
                raise ValueError(f"run_until must be nonnegative, got {run_until}")
            end_time = self.time + float(run_until)
            stop_when_silent = False

            def stop_condition() -> bool:
                assert end_time is not None
                return self.time >= end_time

        elif callable(run_until):
            detector = cast(ConvergenceDetector, run_until)

            def stop_condition() -> bool:
                return detector(self.config_dict)

        else:
            raise TypeError("run_until must be a float, int, function, or None.")

        # Stop if the stop condition is already met
        if stop_condition() or (stop_when_silent and self.silent()):
            return

        # The history schedule is a running sum of history_interval, one term per recorded configuration.
        # A plain `t += interval` lets rounding error build up over thousands of steps (with end_time=10
        # and history_interval=0.01 the sum drifts a few ulps below 10, so the final configuration looks
        # later than the last scheduled one and gets recorded twice). A Neumaier compensation term keeps
        # the sum correctly rounded at O(1) cost per step.
        history_sum = self.time
        history_compensation = 0.0

        def get_next_history_time() -> float:
            """Advance the compensated running sum of history intervals and return the next history time."""
            nonlocal history_sum, history_compensation
            length = history_interval(self.time) if callable(history_interval) else history_interval
            if not length > 0:
                raise ValueError("history_interval must always be strictly positive.")
            total = history_sum + length
            if abs(history_sum) >= abs(length):
                history_compensation += (history_sum - total) + length
            else:
                history_compensation += (length - total) + history_sum
            history_sum = total
            return history_sum + history_compensation

        next_history_time = get_next_history_time()

        def get_next_time() -> float:
            """Next time to run until: the next history time, stop-condition check, or end time, whichever is first."""
            # The next time the simulator will run until: the next history time, the next check of
            # the stop condition, or the end time, whichever comes first.
            t = min(next_history_time, self.time + stopping_interval)
            if end_time is not None:
                t = min(t, end_time)
            return t

        auto_timer: TimeUpdate | None = None
        if len(self.snapshots) == 0 and timer is True:
            auto_timer = TimeUpdate(time_bound=end_time - self.time if end_time is not None else None)
            self.add_snapshot(auto_timer)
        try:
            for snapshot in self.snapshots:
                snapshot.next_snapshot_time = perf_counter() + snapshot.update_time
            # Return control from Rust at least this often (in wall-clock seconds) to refresh snapshots.
            max_wallclock_time = min(s.update_time for s in self.snapshots) if len(self.snapshots) > 0 else None

            next_time = get_next_time()
            while True:
                self.simulator.run(next_time, max_wallclock_time, stop_when_silent)
                self.time = self.simulator.time
                if self.time >= next_history_time:
                    assert self.time == next_history_time, (
                        f"self.time = {self.time} overshot next_history_time = {next_history_time}"
                    )
                    self.add_config()
                    next_history_time = get_next_history_time()
                for snapshot in self.snapshots:
                    if perf_counter() >= snapshot.next_snapshot_time:
                        snapshot.update()
                        snapshot.next_snapshot_time = perf_counter() + snapshot.update_time
                if stop_when_silent and self.silent():
                    break
                # The stop condition is checked only at scheduled times (every stopping_interval and
                # history_interval), never when Rust returned early merely so that snapshots could be
                # refreshed. That keeps a seeded run reproducible regardless of wall-clock speed.
                if self.time >= next_time:
                    if stop_condition():
                        break
                    next_time = get_next_time()
        finally:
            # Also reached on an exception, e.g. KeyboardInterrupt from inside the simulator: keep
            # self.time and the history consistent with the simulator, and remove the automatic
            # progress bar (only that one).
            self.time = self.simulator.time
            if self.time > self.times[-1]:
                self.add_config()
            if auto_timer is not None:
                auto_timer.update()
                auto_timer.pbar.close()
                self.snapshots = [snap for snap in self.snapshots if snap is not auto_timer]

        # final updates for the remaining snapshots
        for snapshot in self.snapshots:
            snapshot.update()

    @property
    def reactions(self) -> str:
        """
        A string showing the reactions of the CRN, one per line, as written by the user.

        ``print(sim.reactions)`` is a quick way to confirm that leapex parsed them as intended.
        """
        return "\n".join(str(reaction) for reaction in self._crn.reactions)

    @property
    def stats(self) -> dict[str, int]:
        """
        Counters describing the work the simulator has done so far: number of batches, reactions
        (in total, and by route: guaranteed, exceptional, Gillespie steps after dummies), and so on.
        """
        return dict(self.simulator.stats())

    def reset(self, init_config: dict[Specie, int] | None = None) -> None:
        """Reset the simulation (time 0, history cleared).

        Args:
            init_config: The configuration to reset to. Defaults to None.
                If None, will use the old initial configuration.
        """
        if init_config is None:
            config = np.array(self.configs[0], dtype=np.int64)
        else:
            config = self.array_from_dict(init_config)
        self.simulator.reset([int(c) for c in config], 0.0)
        self.configs = []
        self.times = []
        self.time = 0.0
        self.add_config()
        self._history = self._history_frame(self.configs, self.times)

    def set_config(self, config: dict[Specie, int] | npt.ArrayLike) -> None:
        """Change the current configuration (the time is unchanged), and record it in the history.

        Args:
            config: The configuration to change to. This can be a dictionary,
                mapping species to counts, or an array giving counts in the order
                of :data:`Simulation.state_list`.
        """
        if isinstance(config, dict):
            config_array = self.array_from_dict(config)
        else:
            values = np.asarray(config)
            if values.shape != (len(self.state_list),):
                raise ValueError("config must be an array of nonnegative counts, one per species")
            config_array = np.array(
                [_as_count(v.item() if hasattr(v, "item") else v, self.state_list[i]) for i, v in enumerate(values)],
                dtype=np.int64,
            )
        self.simulator.reset([int(c) for c in config_array], self.time)
        self.add_config()

    @property
    def config_dict(self) -> dict[Specie, int]:
        """The current configuration, as a dictionary mapping species to counts, omitting zero counts."""
        config = self.simulator.config
        return {self.state_list[i]: count for i, count in enumerate(config) if count > 0}

    @property
    def config_array(self) -> npt.NDArray[np.int64]:
        """
        The current configuration in the simulator, as an array of counts.

        The array is given in the same order as self.state_list. The index of species s
        is self.state_dict[s].
        """
        return np.array(self.simulator.config, dtype=np.int64)

    def _history_frame(self, configs: list[npt.NDArray[np.int64]], times: list[float]) -> pd.DataFrame:
        """DataFrame with one row per configuration in ``configs``, indexed by ``times`` in the time units."""
        index = pd.Index(self.times_in_units(times))
        df = pd.DataFrame(data=np.array(configs, dtype=np.int64).reshape(len(configs), len(self.state_list)),
                          index=index, columns=self.column_names)
        if self.time_units is None:
            df.index.name = "time (continuous units)"
        else:
            df.index.name = f"time ({self.time_units})"
        return df

    @property
    def history(self) -> pd.DataFrame:
        """A pandas dataframe containing the history of all recorded configurations."""
        h = len(self._history)
        if h < len(self.configs):
            new_history = self._history_frame(self.configs[h:], self.times[h:])
            self._history = pd.concat([self._history, new_history])
        return self._history

    def times_in_units(self, times: Iterable[float]) -> Iterable[Any]:
        """If :data:`Simulation.time_units` is defined, convert time list to appropriate units."""
        if self.time_units is not None:
            # type ignore: pandas declares unit as a Literal, but this is a str variable
            return pd.to_timedelta(list(times), unit=self.time_units)  # type: ignore
        else:
            return list(times)

    def add_config(self) -> None:
        """Appends the current simulator configuration and time."""
        self.configs.append(np.array(self.simulator.config, dtype=np.int64))
        self.times.append(self.time)

    def set_snapshot_time(self, time: float) -> None:
        """Updates all snapshots to the nearest recorded configuration to a specified time.

        Args:
            time: The time to update the snapshots to.
        """
        index = int(np.searchsorted(self.times, time))
        index = min(index, len(self.times) - 1)
        for snapshot in self.snapshots:
            snapshot.update(index=index)

    def set_snapshot_index(self, index: int) -> None:
        """Updates all snapshots to the configuration :data:`Simulation.configs` ``[index]``.

        Args:
            index: The index of the configuration.
        """
        for snapshot in self.snapshots:
            snapshot.update(index=index)

    def add_snapshot(self, snap: Snapshot) -> None:
        """Add a new :class:`leapex.snapshot.Snapshot` to :data:`Simulation.snapshots`.

        Args:
            snap: The :class:`leapex.snapshot.Snapshot` object to be added.
        """
        snap.simulation = self
        snap.initialize()
        snap.update()
        self.snapshots.append(snap)

    def snapshot_slider(self, var: str = "index") -> Any:
        """Returns a slider that updates all :class:`leapex.snapshot.Snapshot` objects.

        Returns a slider from the ipywidgets library.

        Args:
            var: What variable the slider uses, either ``'index'`` or ``'time'``.
        """
        import ipywidgets as widgets  # type: ignore

        if var.lower() == "index":
            return widgets.interactive(
                self.set_snapshot_index,
                index=widgets.IntSlider(min=0, max=len(self.times) - 1, layout=widgets.Layout(width="100%"), step=1),
            )
        elif var.lower() == "time":
            return widgets.interactive(
                self.set_snapshot_time,
                time=widgets.FloatSlider(
                    min=self.times[0], max=self.times[-1], layout=widgets.Layout(width="100%"), step=0.01
                ),
            )
        else:
            raise ValueError("var must be either 'index' or 'time'.")

    def sample_silence_time(self) -> float:
        """Starts a new trial from the initial configuration and returns the time until silence
        (the time of the last reaction). Never returns if the CRN cannot become silent."""
        self.reset()
        try:
            self.simulator.run(math.inf, None, True)
        finally:
            self.time = self.simulator.time
            if self.time > self.times[-1]:
                self.add_config()
        return self.time

    def sample_future_configuration(self, time: float, num_samples: int = 100) -> pd.DataFrame:
        """Repeatedly samples the configuration at a fixed future time.

        Each sample is an independent simulation started from the current configuration. The
        simulation's own configuration and time are left unchanged.

        Args:
            time: The amount of time ahead to sample the configuration.
            num_samples: The number of samples to get.

        Returns:
            A dataframe whose rows are the sampled configurations.
        """
        samples = self.simulator.sample_future_configurations(float(time), int(num_samples))
        return pd.DataFrame(
            data=np.array(samples, dtype=np.int64).reshape(len(samples), len(self.state_list)),
            index=pd.Index(range(num_samples), name="trial #"),
            columns=self.column_names,
        )

    def __getstate__(self) -> dict[str, Any]:
        """Returns information to be pickled (everything except the Rust simulator)."""
        d = dict(self.__dict__)
        d["_history"] = self._history_frame(self.configs[0:1], self.times[0:1])
        del d["simulator"]
        return d

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Instantiates from the pickled state information (the random state is not restored)."""
        self.__dict__ = state
        self.initialize_simulator(self.configs[-1], self.time)


def time_trials(
    rule: Iterable[Reaction],
    ns: list[int],
    initial_conditions: Callable[[int], InitialCondition] | list[InitialCondition],
    convergence_condition: ConvergenceDetector | None = None,
    convergence_check_interval: float = 0.1,
    num_trials: int = 100,
    max_wallclock_time: float = 60 * 60 * 24,
    **kwargs: Any,
) -> pd.DataFrame:
    """Gathers data about the convergence time of a CRN.

    Args:
        rule: The reactions used to generate the :class:`Simulation` object.
        ns: A list of population sizes n to sample from.
            This should be in increasing order.
        initial_conditions: An initial condition is a dict mapping species to counts.
            This can either be a list of initial conditions, or a function mapping
            population size n to an initial condition of n molecules.
        convergence_condition: A boolean function that takes a configuration dict
            (mapping species to counts) as input and returns True if that configuration has converged.
            Defaults to None. If None, the simulation will run until silent
            (no reaction can occur), and the data will be for silence time.
        convergence_check_interval: How often (in simulated time) the simulation will
            run between convergence checks. Defaults to 0.1.
            Smaller values give better resolution, but spend more time checking for
            convergence.
        num_trials: The maximum number of trials that will be done for each
            population size n, if there is sufficient time. Defaults to 100.
            If you want to ensure that you get the full num_trials samples for
            each value n, use a large value for max_wallclock_time.
        max_wallclock_time: A bound (in seconds) for how long this function will run.
            Each value n is given a time budget based on the time remaining, and
            will stop before doing num_trials runs when this time budget runs out.
            Defaults to 60 * 60 * 24 (one day).
        **kwargs: Other keyword arguments to pass into :class:`Simulation`.

    Returns:
        A pandas dataframe giving the data from each trial, with two columns
        ``'n'`` and ``'time'``. A good way to visualize this dataframe is using the
        seaborn library, calling ``sns.lineplot(x='n', y='time', data=df)``.
    """
    d: dict[str, list[float]] = {"n": [], "time": []}
    end_time = perf_counter() + max_wallclock_time
    if callable(initial_conditions):
        initial_conditions = [initial_conditions(n) for n in ns]
    rule = list(rule)
    for i in tqdm(range(len(ns))):
        sim = Simulation(initial_conditions[i], rule, **kwargs)
        t = perf_counter()
        time_limit = t + (end_time - t) / (len(ns) - i)
        j = 0
        while j < num_trials and perf_counter() < time_limit:
            j += 1
            sim.reset(initial_conditions[i])
            sim.run(convergence_condition, stopping_interval=convergence_check_interval, timer=False)
            d["n"].append(ns[i])
            d["time"].append(sim.time)

    return pd.DataFrame(data=d)


__all__ = ["Simulation", "time_trials", "ConvergenceDetector", "InitialCondition"]
