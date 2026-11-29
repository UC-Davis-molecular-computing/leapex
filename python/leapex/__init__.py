"""
leapex: exact batched stochastic simulation of chemical reaction networks.

This package provides tools for simulating chemical reaction networks (CRNs) exactly, i.e., sampling
from the same distribution as the Gillespie algorithm, but advancing many reactions at a time. The
core simulation engine is implemented in Rust for performance, with a Python interface (the same as
that of `batss <https://github.com/UC-Davis-molecular-computing/batss>`_) for ease of use and
visualization.

Modules:
    - :mod:`leapex.simulation`: Module for simulating chemical reaction networks
    - :mod:`leapex.crn`: Module for expressing chemical reaction networks
    - :mod:`leapex.snapshot`: Module for visualizing species counts during or after simulation

Example:
    .. code-block:: python

        from leapex import species, Simulation

        r, f = species('R F')
        lotka_volterra = [r >> 2 * r, r + f >> 2 * f, f >> None]
        n = 10 ** 7
        sim = Simulation({r: n // 2, f: n // 2}, lotka_volterra, seed=0)
        sim.run(10.0, 0.01)
        sim.history.plot()
"""

try:
    from importlib.metadata import version

    __version__ = version("leapex")
except Exception:
    __version__ = "0.0.0+unknown"

# Import order matters to avoid circular imports
from leapex.crn import *  # noqa: F401,F403
from leapex.snapshot import *  # noqa: F401,F403
from leapex.simulation import *  # noqa: F401,F403
from leapex.leapex_rust import LeapexSimulator  # noqa: F401
