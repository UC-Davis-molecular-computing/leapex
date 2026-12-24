"""Type stubs for the Rust extension module ``leapex.leapex_rust``."""

from typing import Literal

class LeapexSimulator:
    """
    Exact stochastic simulator for a chemical reaction network (the Rust core of :class:`leapex.Simulation`).

    Reactions are given as ``(reactants, products, rate)`` triples, where ``reactants`` and ``products``
    are lists of species indices (with repetition, so ``2A`` is ``[a, a]``) and ``rate`` is the rate
    constant already divided by ``volume ** (order - 1)``. The propensity of a reaction is ``rate`` times
    the product over reactant species of the falling factorial ``x (x-1) ... (x-m+1)``.

    Reactions that can never change the configuration -- with no net change (such as ``A -> A``) or with
    rate constant 0 -- are not simulated; :meth:`propensities` and :meth:`propensity_bounds` list the
    remaining reactions, in order. Batch lengths are limited to ``2**40``.
    """

    def __init__(
        self,
        init_config: list[int],
        reactions: list[tuple[list[int], list[int], float]],
        seed: int | None = None,
        target_exceptions: float = 1.0,
        max_batch_length: int | None = None,
        batch_length: int | None = None,
        direct_threshold: float = 5.0,
        batch_by: Literal["reactions", "time"] = "reactions",
        time_cap_margin: float = 3.0,
    ) -> None: ...
    def run(self, t_max: float, max_wallclock_time: float | None = None, stop_when_silent: bool = False) -> None:
        """
        Run until the simulated time reaches ``t_max``.

        Returns early (with ``time < t_max``) if ``max_wallclock_time`` seconds elapse first, or -- if
        ``stop_when_silent`` -- as soon as no reaction can occur, in which case ``time`` is the time of the
        last reaction. Otherwise a silent configuration simply advances to ``t_max``. ``t_max`` may be
        ``inf`` if ``stop_when_silent`` is true.
        """
        ...
    def reset(self, config: list[int], time: float = 0.0) -> None:
        """Replace the configuration (and time). Random state and statistics are kept."""
        ...
    def seed(self, seed: int) -> None:
        """Re-seed the random number generator."""
        ...
    def sample_future_configurations(self, duration: float, num_samples: int) -> list[list[int]]:
        """
        Sample ``num_samples`` independent configurations at time ``time + duration``, each started from
        the current configuration. The simulator's own configuration and time are left unchanged.
        """
        ...
    @property
    def config(self) -> list[int]:
        """The current configuration (species counts, indexed like ``init_config``)."""
        ...
    @property
    def time(self) -> float:
        """The current simulated time."""
        ...
    @property
    def n(self) -> int:
        """Total molecular count in the current configuration."""
        ...
    @property
    def silent(self) -> bool:
        """True iff no reaction can occur in the current configuration."""
        ...
    @property
    def num_species(self) -> int: ...
    @property
    def num_reactions(self) -> int: ...
    target_exceptions: float
    """Target for ``N * delta``, the expected number of exceptional attempts per batch."""
    max_batch_length: int
    """Upper limit on the batch length ``N`` (at most ``2**40``)."""
    batch_length: int | None
    """Fixed batch length ``N`` for every batch, or ``None`` for the adaptive choice."""
    small_multinomial_threshold: int
    """Maximum number of typical attempts whose reactions are drawn individually rather than by sequential binomials."""
    direct_threshold: float
    """Below this expected number of reactions per batch, Gillespie steps are used instead of batches (0: batches only)."""
    batch_by: Literal["reactions", "time"]
    """Whether each batch is sampled by number of reactions or by time."""
    time_cap_margin: float
    """With ``batch_by="time"``, the margin (in standard deviations) keeping a batch's typical attempts below ``N``."""
    @property
    def in_direct_mode(self) -> bool:
        """True while Gillespie steps are used because batches would be short."""
        ...
    @property
    def next_batch_length(self) -> int:
        """The batch length the adaptive controller will try next."""
        ...
    @property
    def num_reactions_simulated(self) -> int:
        """Total number of reactions simulated so far (all routes)."""
        ...
    def propensities(self) -> list[float]:
        """Current propensity of every reaction."""
        ...
    def total_propensity(self) -> float: ...
    def propensity_bounds(self, batch_length: int) -> tuple[list[float], list[float]]:
        """
        Lower and upper propensity bounds ``(l, u)`` valid in every configuration reachable from the
        current one by at most ``batch_length - 1`` reactions.
        """
        ...
    def stats(self) -> dict[str, int]:
        """Work counters, as a dict."""
        ...
    def reset_stats(self) -> None: ...
