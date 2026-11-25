//! leap: exact batched stochastic simulation of chemical reaction networks.
//!
//! The algorithm (specified in ALGORITHM.md) dominates every reaction's propensity by constant
//! lower and upper bounds valid for a whole batch of up to `L` reactions. Clock rings at the upper
//! bound's total rate are *guaranteed* reactions with constant, state-independent probabilities,
//! so a geometric number of them can be sampled at once with a single multinomial; the first
//! *exceptional* ring is handled individually in the configuration where it occurs.
//!
//! Module layout:
//! - [`crn`]: reactions, propensities, bounds, cancellation-free propensity differences.
//! - [`sampling`]: geometric/gamma/binomial/multinomial/categorical variates.
//! - [`simulator`]: the batched algorithm and a reference Gillespie direct method.
//! - `python` (feature `python`): pyo3 bindings for the `leap` Python package.

pub mod crn;
pub mod sampling;
pub mod simulator;

#[cfg(feature = "python")]
mod python;
