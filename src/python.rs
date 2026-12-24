//! Python bindings (pyo3). Everything algorithmic lives in the pure-Rust modules; this file only
//! converts arguments, runs the simulation in chunks so that Python can be interrupted
//! (Ctrl-C) and progress bars can refresh, and exposes statistics.

use std::time::{Duration, Instant};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::crn::ReactionSpec;
use crate::simulator::{BatchBy, Params, RunStatus, Simulator, DEFAULT_DIRECT_THRESHOLD, DEFAULT_TIME_CAP_MARGIN};

/// Batches/steps run between checks for Ctrl-C and the wall-clock limit.
const CHUNK_STEPS: u64 = 4096;

fn value_error(msg: String) -> PyErr {
    PyValueError::new_err(msg)
}

/// The way of sampling batches named by the Python argument `batch_by`.
fn parse_batch_by(name: &str) -> PyResult<BatchBy> {
    match name {
        "reactions" => Ok(BatchBy::Reactions),
        "time" => Ok(BatchBy::Time),
        _ => Err(value_error(format!("batch_by must be \"reactions\" or \"time\", got {name:?}"))),
    }
}

/// The instant `seconds` from now, or `None` (no limit) for `None`, infinity, or a duration too
/// large to represent.
fn deadline_after(seconds: Option<f64>) -> PyResult<Option<Instant>> {
    match seconds {
        None => Ok(None),
        Some(s) if s.is_nan() => Err(value_error("max_wallclock_time must not be NaN".to_string())),
        Some(s) => Ok(Duration::try_from_secs_f64(s.max(0.0)).ok().and_then(|d| Instant::now().checked_add(d))),
    }
}

/// Exact stochastic simulator for a chemical reaction network (the Rust core of
/// :class:`leapex.Simulation`).
///
/// Reactions are given as ``(reactants, products, rate)`` triples, where ``reactants`` and
/// ``products`` are lists of species indices (with repetition, so ``2A`` is ``[a, a]``) and
/// ``rate`` is the rate constant already divided by ``volume ** (order - 1)``. The propensity of a
/// reaction is ``rate`` times the product over reactant species of the falling factorial
/// ``x (x-1) ... (x-m+1)``.
///
/// Reactions that can never change the configuration -- those with no net change (such as
/// ``A -> A`` or ``A + B -> A + B``) and those with rate constant 0 -- are not simulated;
/// :meth:`propensities` and :meth:`propensity_bounds` list the remaining reactions, in their
/// original order. Batch lengths are limited to ``2**40`` (see ALGORITHM.md).
#[pyclass(module = "leapex.leapex_rust")]
pub struct LeapexSimulator {
    inner: Simulator,
}

#[pymethods]
impl LeapexSimulator {
    #[new]
    #[pyo3(signature = (
        init_config,
        reactions,
        seed=None,
        target_exceptions=1.0,
        max_batch_length=None,
        batch_length=None,
        direct_threshold=DEFAULT_DIRECT_THRESHOLD,
        batch_by="reactions",
        time_cap_margin=DEFAULT_TIME_CAP_MARGIN,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        init_config: Vec<u64>,
        reactions: Vec<ReactionSpec>,
        seed: Option<u64>,
        target_exceptions: f64,
        max_batch_length: Option<u64>,
        batch_length: Option<u64>,
        direct_threshold: f64,
        batch_by: &str,
        time_cap_margin: f64,
    ) -> PyResult<Self> {
        let mut params = Params {
            target_exceptions,
            fixed_batch_length: batch_length,
            direct_threshold,
            batch_by: parse_batch_by(batch_by)?,
            time_cap_margin,
            ..Params::default()
        };
        if let Some(max_n) = max_batch_length {
            params.max_batch_length = max_n;
        }
        let num_species = init_config.len();
        let inner = Simulator::new(num_species, &reactions, init_config, seed, params).map_err(value_error)?;
        Ok(LeapexSimulator { inner })
    }

    /// Run until the simulated time reaches ``t_max``.
    ///
    /// Returns early (with ``time < t_max``) if ``max_wallclock_time`` seconds elapse first, or
    /// -- if ``stop_when_silent`` -- as soon as no reaction can occur, in which case ``time`` is the
    /// time of the last reaction. Otherwise a silent configuration simply advances to ``t_max``.
    /// ``t_max`` may be ``inf`` if ``stop_when_silent`` is true.
    #[pyo3(signature = (t_max, max_wallclock_time=None, stop_when_silent=false))]
    fn run(
        &mut self,
        py: Python<'_>,
        t_max: f64,
        max_wallclock_time: Option<f64>,
        stop_when_silent: bool,
    ) -> PyResult<()> {
        if t_max.is_nan() {
            return Err(value_error("t_max must not be NaN".to_string()));
        }
        if t_max.is_infinite() && !stop_when_silent {
            return Err(value_error("t_max may be infinite only with stop_when_silent=True".to_string()));
        }
        let deadline = deadline_after(max_wallclock_time)?;
        loop {
            // Release the GIL while simulating, so that other Python threads (including the one
            // through which Jupyter delivers "interrupt kernel" on Windows) can run.
            let inner = &mut self.inner;
            match py.detach(|| inner.run_steps(t_max, stop_when_silent, CHUNK_STEPS)) {
                RunStatus::Reached | RunStatus::Silent => return Ok(()),
                RunStatus::StepLimit => {}
            }
            py.check_signals()?;
            if let Some(deadline) = deadline {
                if Instant::now() >= deadline {
                    return Ok(());
                }
            }
        }
    }

    /// Replace the configuration (and time). Random state and statistics are kept.
    #[pyo3(signature = (config, time=0.0))]
    fn reset(&mut self, config: Vec<u64>, time: f64) -> PyResult<()> {
        self.inner.reset(config, time).map_err(value_error)
    }

    /// Re-seed the random number generator.
    fn seed(&mut self, seed: u64) {
        self.inner.reseed(seed);
    }

    /// Sample ``num_samples`` independent configurations at time ``time + duration``, each
    /// started from the current configuration. The simulator's own configuration and time are
    /// left unchanged (its random state advances).
    fn sample_future_configurations(
        &mut self,
        py: Python<'_>,
        duration: f64,
        num_samples: usize,
    ) -> PyResult<Vec<Vec<u64>>> {
        if !(duration >= 0.0 && duration.is_finite()) {
            return Err(value_error(format!("duration must be finite and nonnegative, got {duration}")));
        }
        let start_config = self.inner.config.clone();
        let start_time = self.inner.time;
        let end = start_time + duration;
        let mut samples = Vec::with_capacity(num_samples);
        let mut result = Ok(());
        for _ in 0..num_samples {
            self.inner.reset(start_config.clone(), start_time).map_err(value_error)?;
            loop {
                let inner = &mut self.inner;
                match py.detach(|| inner.run_steps(end, false, CHUNK_STEPS)) {
                    RunStatus::Reached | RunStatus::Silent => break,
                    RunStatus::StepLimit => {
                        if let Err(e) = py.check_signals() {
                            result = Err(e);
                            break;
                        }
                    }
                }
            }
            if result.is_err() {
                break;
            }
            samples.push(self.inner.config.clone());
        }
        self.inner.reset(start_config, start_time).map_err(value_error)?;
        result.map(|_| samples)
    }

    /// The current configuration (species counts, indexed like ``init_config``).
    #[getter]
    fn config(&self) -> Vec<u64> {
        self.inner.config.clone()
    }

    /// The current simulated time.
    #[getter]
    fn time(&self) -> f64 {
        self.inner.time
    }

    /// Total molecular count in the current configuration.
    #[getter]
    fn n(&self) -> u64 {
        self.inner.config.iter().sum()
    }

    /// True iff no reaction can occur in the current configuration.
    #[getter]
    fn silent(&self) -> bool {
        self.inner.is_silent()
    }

    #[getter]
    fn num_species(&self) -> usize {
        self.inner.crn.num_species
    }

    #[getter]
    fn num_reactions(&self) -> usize {
        self.inner.crn.num_reactions()
    }

    /// Target for ``N * delta``, the expected number of exceptional attempts per batch.
    #[getter]
    fn target_exceptions(&self) -> f64 {
        self.inner.params.target_exceptions
    }

    #[setter]
    fn set_target_exceptions(&mut self, value: f64) -> PyResult<()> {
        let mut params = self.inner.params.clone();
        params.target_exceptions = value;
        self.inner.set_params(params).map_err(value_error)
    }

    /// Upper limit on the batch length ``N``.
    #[getter]
    fn max_batch_length(&self) -> u64 {
        self.inner.params.max_batch_length
    }

    #[setter]
    fn set_max_batch_length(&mut self, value: u64) -> PyResult<()> {
        let mut params = self.inner.params.clone();
        params.max_batch_length = value;
        self.inner.set_params(params).map_err(value_error)
    }

    /// Fixed batch length ``N`` for every batch, or ``None`` for the adaptive choice.
    #[getter]
    fn batch_length(&self) -> Option<u64> {
        self.inner.params.fixed_batch_length
    }

    #[setter]
    fn set_batch_length(&mut self, value: Option<u64>) -> PyResult<()> {
        let mut params = self.inner.params.clone();
        params.fixed_batch_length = value;
        self.inner.set_params(params).map_err(value_error)
    }

    /// Maximum number of typical attempts whose reactions are drawn individually rather than by
    /// sequential binomials.
    #[getter]
    fn small_multinomial_threshold(&self) -> u64 {
        self.inner.params.small_multinomial_threshold
    }

    #[setter]
    fn set_small_multinomial_threshold(&mut self, value: u64) -> PyResult<()> {
        let mut params = self.inner.params.clone();
        params.small_multinomial_threshold = value;
        self.inner.set_params(params).map_err(value_error)
    }

    /// Below this expected number of reactions per batch, Gillespie steps are used instead of
    /// batches (``0`` disables them: batches only).
    #[getter]
    fn direct_threshold(&self) -> f64 {
        self.inner.params.direct_threshold
    }

    #[setter]
    fn set_direct_threshold(&mut self, value: f64) -> PyResult<()> {
        let mut params = self.inner.params.clone();
        params.direct_threshold = value;
        self.inner.set_params(params).map_err(value_error)
    }

    /// How batches are sampled: ``"reactions"`` or ``"time"``.
    #[getter]
    fn batch_by(&self) -> &'static str {
        match self.inner.params.batch_by {
            BatchBy::Reactions => "reactions",
            BatchBy::Time => "time",
        }
    }

    #[setter]
    fn set_batch_by(&mut self, value: &str) -> PyResult<()> {
        let mut params = self.inner.params.clone();
        params.batch_by = parse_batch_by(value)?;
        self.inner.set_params(params).map_err(value_error)
    }

    /// With ``batch_by="time"``, the margin ``z`` (in standard deviations) that keeps the number of
    /// typical attempts of a batch below ``N``.
    #[getter]
    fn time_cap_margin(&self) -> f64 {
        self.inner.params.time_cap_margin
    }

    #[setter]
    fn set_time_cap_margin(&mut self, value: f64) -> PyResult<()> {
        let mut params = self.inner.params.clone();
        params.time_cap_margin = value;
        self.inner.set_params(params).map_err(value_error)
    }

    /// The batch length the adaptive controller will try next.
    #[getter]
    fn next_batch_length(&self) -> u64 {
        self.inner.next_batch_length()
    }

    /// True while Gillespie steps are used because batches would be short.
    #[getter]
    fn in_direct_mode(&self) -> bool {
        self.inner.in_direct_mode()
    }

    /// Current propensity of every reaction.
    fn propensities(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.inner.crn.num_reactions()];
        self.inner.crn.propensities(&self.inner.config, &mut out);
        out
    }

    fn total_propensity(&self) -> f64 {
        self.inner.total_propensity()
    }

    /// Lower and upper propensity bounds ``(l, u)`` valid in every configuration reachable from
    /// the current one by at most ``batch_length - 1`` reactions.
    fn propensity_bounds(&self, batch_length: u64) -> (Vec<f64>, Vec<f64>) {
        self.inner.propensity_bounds(batch_length)
    }

    /// Work counters, as a dict.
    fn stats(&self) -> std::collections::BTreeMap<&'static str, u64> {
        let s = &self.inner.stats;
        let mut d = std::collections::BTreeMap::new();
        d.insert("batches", s.batches);
        d.insert("reactions", s.reactions);
        d.insert("typical_reactions", s.typical_reactions);
        d.insert("exceptional_attempts", s.exceptional_attempts);
        d.insert("exceptional_reactions", s.exceptional_reactions);
        d.insert("no_reaction_attempts", s.no_reaction_attempts);
        d.insert("gillespie_steps", s.gillespie_steps);
        d.insert("direct_steps", s.direct_steps);
        d.insert("bound_recomputations", s.bound_recomputations);
        d.insert("batch_length_sum", s.batch_length_sum);
        d.insert("overflows", s.overflows);
        d
    }

    fn reset_stats(&mut self) {
        self.inner.stats = Default::default();
    }

    /// Total number of reactions simulated so far (all routes).
    #[getter]
    fn num_reactions_simulated(&self) -> u64 {
        self.inner.stats.reactions
    }

    fn __repr__(&self) -> String {
        format!(
            "LeapexSimulator(species={}, reactions={}, time={}, n={})",
            self.inner.crn.num_species,
            self.inner.crn.num_reactions(),
            self.inner.time,
            self.inner.config.iter().sum::<u64>()
        )
    }
}

#[pymodule]
fn leapex_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<LeapexSimulator>()?;
    Ok(())
}
