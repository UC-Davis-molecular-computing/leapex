//! leapex: exact batched stochastic simulation of chemical reaction networks.
//!
//! The algorithm (specified in ALGORITHM.md) dominates every reaction's propensity by constant
//! lower and upper bounds valid for a whole batch of up to `N` reactions. Attempts happen at the
//! upper bound's total rate, and *typical* attempts execute reactions with constant,
//! state-independent probabilities, so all of them up to the first exceptional attempt can be sampled
//! at once: by default as one Poisson variate per reaction, or as a geometric number of attempts split
//! by a single multinomial; the first *exceptional* attempt is handled individually in the
//! configuration where it occurs.
//!
//! Module layout:
//! - [`crn`]: reactions, propensities, bounds, cancellation-free propensity differences.
//! - [`binomial`]: BINV/BTPE binomial variates, accurate for huge `n`.
//! - [`sampling`]: Poisson/geometric/gamma/beta/multinomial/categorical variates.
//! - [`simulator`]: the batched algorithm.
//! - `python` (feature `python`): pyo3 bindings for the `leapex` Python package.

pub mod binomial;
pub mod crn;
pub mod sampling;
pub mod simulator;

#[cfg(feature = "python")]
mod python;
