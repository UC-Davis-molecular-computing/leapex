//! The leapex simulator: exact batched simulation from propensity bounds (see ALGORITHM.md),
//! plus a plain Gillespie direct-method simulator used as an in-house reference.

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

use crate::crn::{Crn, ReactionSpec};
use crate::sampling::{binomial, categorical, erlang, exponential, geometric_capped, multinomial};

/// Which algorithm advances the simulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// The batched algorithm of ALGORITHM.md.
    Leapex,
    /// Gillespie's direct method, one reaction at a time (reference implementation).
    Gillespie,
}

impl Method {
    pub fn parse(name: &str) -> Result<Method, String> {
        match name.to_ascii_lowercase().as_str() {
            "leapex" | "crn" => Ok(Method::Leapex),
            "gillespie" | "ssa" => Ok(Method::Gillespie),
            other => Err(format!("unknown method {other:?}; expected 'leapex' or 'gillespie'")),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Method::Leapex => "leapex",
            Method::Gillespie => "gillespie",
        }
    }
}

/// Tuning parameters of the batched algorithm. None of them affects correctness.
#[derive(Clone, Debug)]
pub struct Params {
    /// Target value `c` of `L * delta(L)`, the expected number of exceptional rings among `L`
    /// rings. Larger values mean longer but more often truncated batches.
    pub target_exceptions: f64,
    /// Upper limit on the maximum batch length `L`.
    pub max_batch_length: u64,
    /// If set, every batch uses exactly this `L` (for testing); otherwise `L` is adaptive.
    pub fixed_batch_length: Option<u64>,
    /// Guaranteed-reaction counts up to this size are sampled by individual categorical draws
    /// instead of sequential binomials.
    pub small_multinomial_threshold: u64,
    /// While the expected number of reactions per batch is below this, simulate with Gillespie
    /// direct-method steps instead of batches, which are then more expensive per reaction (the
    /// typical case when some relevant count is small). `0` disables direct-method steps, giving
    /// the batch algorithm alone. Ignored when `fixed_batch_length` is set.
    pub direct_threshold: f64,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            target_exceptions: 1.0,
            max_batch_length: MAX_BATCH_LENGTH,
            fixed_batch_length: None,
            small_multinomial_threshold: 16,
            direct_threshold: DEFAULT_DIRECT_THRESHOLD,
        }
    }
}

/// The largest allowed batch length `L_max = 2^40` (ALGORITHM.md §4): it keeps the sampler
/// parameters (`n <= L` in every binomial, the gamma shape `k <= L`) in the range where integer
/// conversions to `f64` are exact and the samplers' accuracy is established. Batches of `2^40`
/// reactions already amortize the per-batch cost completely, so nothing is gained beyond it.
pub const MAX_BATCH_LENGTH: u64 = 1 << 40;

/// When `L * delta` exceeds `RECOMPUTE_FACTOR * target_exceptions`, the bounds are recomputed
/// with a smaller `L` before the batch is run.
const RECOMPUTE_FACTOR: f64 = 3.0;
/// The suggested `L` grows by at most this factor from one batch to the next.
const MAX_GROWTH: f64 = 2.0;
/// Default for [`Params::direct_threshold`]: a batch costs about as much as this many Gillespie
/// steps when its guaranteed reactions are few (measured on the benchmark CRNs).
pub const DEFAULT_DIRECT_THRESHOLD: f64 = 5.0;
/// In direct-method mode, the number of Gillespie steps between re-evaluations of the bounds.
const DIRECT_BLOCK: u64 = 32;
/// Leave direct-method mode only when the expected reactions per batch exceed the threshold by
/// this factor (hysteresis, so that the mode does not flip back and forth at the boundary).
const DIRECT_HYSTERESIS: f64 = 1.25;

/// Counters describing the work done so far.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// Batches run (each batch computes bounds once, or more if recomputed).
    pub batches: u64,
    /// Real reactions executed, by any route.
    pub reactions: u64,
    /// Reactions executed as guaranteed reactions (bulk multinomial samples).
    pub guaranteed_reactions: u64,
    /// Exceptional clock rings processed.
    pub exceptional_rings: u64,
    /// Exceptional rings that executed a reaction directly.
    pub exceptional_reactions: u64,
    /// Exceptional rings that were dummies (followed by one Gillespie step).
    pub dummies: u64,
    /// Gillespie direct-method steps (after dummies, in direct-method mode, or with method = gillespie).
    pub gillespie_steps: u64,
    /// Gillespie steps taken in direct-method mode (see [`Params::direct_threshold`]).
    pub direct_steps: u64,
    /// Extra bound computations made because the suggested batch length was much too long.
    pub bound_recomputations: u64,
    /// Sum over batches of the batch length bound `L` (for the mean `L`).
    pub batch_length_sum: u64,
}

/// Outcome of a single batch or Gillespie step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    /// Time advanced and at least one reaction may have occurred; `time < t_end`.
    Progress,
    /// The simulation reached `t_end` exactly (`time == t_end`).
    ReachedEnd,
    /// No reaction is possible from the current configuration (time unchanged).
    Silent,
}

/// Why [`Simulator::run_steps`] returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunStatus {
    /// `time == t_end`.
    Reached,
    /// The configuration is silent and `stop_when_silent` was set; `time` is the time of the last
    /// reaction.
    Silent,
    /// The step budget was used up before reaching `t_end`.
    StepLimit,
}

#[derive(Clone, Debug)]
pub struct Simulator {
    pub crn: Crn,
    pub config: Vec<u64>,
    pub time: f64,
    pub method: Method,
    pub params: Params,
    pub stats: Stats,
    rng: SmallRng,
    /// Batch length suggested by the previous batch.
    next_batch_length: u64,
    /// Whether the simulator is in direct-method mode, and how many Gillespie steps remain before
    /// the bounds are evaluated again.
    direct_mode: bool,
    direct_steps_left: u64,
    /// Lower bound on `E[K] / L` valid whenever `L * delta <= RECOMPUTE_FACTOR * c`, i.e.
    /// `(1 - e^{-Y}) / Y` with `Y = RECOMPUTE_FACTOR * target_exceptions` (derived from `params`).
    min_yield_per_length: f64,
    // Per-batch scratch space (allocated once; the hot loop does not allocate).
    lo: Vec<u64>,
    hi: Vec<u64>,
    lower: Vec<f64>,
    diff: Vec<f64>,
    props: Vec<f64>,
    suffix: Vec<f64>,
    bound_b: f64,
    bound_d: f64,
}

impl Simulator {
    pub fn new(
        num_species: usize,
        reactions: &[ReactionSpec],
        config: Vec<u64>,
        seed: Option<u64>,
        method: Method,
        params: Params,
    ) -> Result<Simulator, String> {
        // Validate the caller's list as given (so error messages cite the caller's indices).
        Crn::new(num_species, reactions)?;
        // A reaction with no net change, or with rate constant 0, can never change the
        // configuration (the former is a self-loop of the Markov chain, the latter never fires), so
        // leaving it out does not change the law of the configuration process, while keeping it
        // would only shorten batches: it widens the box of reachable configurations or adds to the
        // total propensity and to its uncertainty.
        let changing: Vec<ReactionSpec> = reactions
            .iter()
            .filter(|(reactants, products, rate)| {
                let mut r = reactants.clone();
                let mut p = products.clone();
                r.sort_unstable();
                p.sort_unstable();
                r != p && *rate > 0.0
            })
            .cloned()
            .collect();
        let crn = Crn::new(num_species, &changing)?;
        if config.len() != num_species {
            return Err(format!("configuration has {} entries but the CRN has {num_species} species", config.len()));
        }
        Self::validate_params(&params)?;
        let params_for_cache = params.clone();
        let rng = match seed {
            Some(s) => SmallRng::seed_from_u64(s),
            None => SmallRng::from_rng(&mut rand::rng()),
        };
        let m = crn.num_reactions();
        Ok(Simulator {
            crn,
            config,
            time: 0.0,
            method,
            params,
            stats: Stats::default(),
            rng,
            next_batch_length: 1,
            direct_mode: false,
            direct_steps_left: 0,
            min_yield_per_length: Self::min_yield(&params_for_cache),
            lo: vec![0; num_species],
            hi: vec![0; num_species],
            lower: vec![0.0; m],
            diff: vec![0.0; m],
            props: vec![0.0; m],
            suffix: vec![0.0; m],
            bound_b: 0.0,
            bound_d: 0.0,
        })
    }

    /// `(1 - e^{-Y}) / Y` for `Y = RECOMPUTE_FACTOR * target_exceptions`: since
    /// `E[K] = (1 - (1-delta)^L) / delta >= L (1 - e^{-y}) / y` and the right side decreases in
    /// `y = L delta`, `E[K] >= L * min_yield` whenever `y <= Y`.
    fn min_yield(params: &Params) -> f64 {
        let y_max = RECOMPUTE_FACTOR * params.target_exceptions;
        -(-y_max).exp_m1() / y_max
    }

    /// Replaces the tuning parameters (validated first).
    pub fn set_params(&mut self, params: Params) -> Result<(), String> {
        Self::validate_params(&params)?;
        self.min_yield_per_length = Self::min_yield(&params);
        self.params = params;
        if !self.direct_steps_enabled() {
            self.direct_mode = false;
            self.direct_steps_left = 0;
        }
        Ok(())
    }

    /// Whether the leapex method may take Gillespie steps where batches would be short.
    #[inline]
    fn direct_steps_enabled(&self) -> bool {
        self.params.fixed_batch_length.is_none() && self.params.direct_threshold > 0.0
    }

    pub fn validate_params(params: &Params) -> Result<(), String> {
        if !(params.direct_threshold.is_finite() && params.direct_threshold >= 0.0) {
            return Err(format!("direct_threshold must be nonnegative, got {}", params.direct_threshold));
        }
        if !(params.target_exceptions.is_finite() && params.target_exceptions > 0.0) {
            return Err(format!("target_exceptions must be positive, got {}", params.target_exceptions));
        }
        if params.max_batch_length == 0 || params.max_batch_length > MAX_BATCH_LENGTH {
            return Err(format!(
                "max_batch_length must be between 1 and 2**40 = {MAX_BATCH_LENGTH}, got {}",
                params.max_batch_length
            ));
        }
        if let Some(l) = params.fixed_batch_length {
            if l == 0 || l > MAX_BATCH_LENGTH {
                return Err(format!("batch_length must be between 1 and 2**40 = {MAX_BATCH_LENGTH}, got {l}"));
            }
        }
        Ok(())
    }

    /// Replaces the configuration and time. The random state and statistics are kept.
    pub fn reset(&mut self, config: Vec<u64>, time: f64) -> Result<(), String> {
        if !time.is_finite() {
            return Err(format!("time must be finite, got {time}"));
        }
        if config.len() != self.crn.num_species {
            return Err(format!(
                "configuration has {} entries but the CRN has {} species",
                config.len(),
                self.crn.num_species
            ));
        }
        self.config = config;
        self.time = time;
        self.next_batch_length = 1;
        self.direct_mode = false;
        self.direct_steps_left = 0;
        Ok(())
    }

    pub fn reseed(&mut self, seed: u64) {
        self.rng = SmallRng::seed_from_u64(seed);
    }

    pub fn next_batch_length(&self) -> u64 {
        self.next_batch_length
    }

    /// True while the simulator uses Gillespie steps because batches would be short.
    pub fn in_direct_mode(&self) -> bool {
        self.direct_mode
    }

    pub fn total_propensity(&self) -> f64 {
        self.crn.total_propensity(&self.config)
    }

    /// True iff no reaction can occur in the current configuration.
    pub fn is_silent(&self) -> bool {
        !(self.total_propensity() > 0.0)
    }

    /// Lower and upper propensity bounds `(l, u) = (a(x_lo), a(x_hi))` for a batch of length
    /// `batch_length` from the current configuration (exposed for testing). Both are computed by
    /// [`Crn::propensity`], whose rounding is monotone, so `l <= a(x) <= u` holds exactly in
    /// floating point for every `x` in the box. (The batch itself never uses `u` directly, only
    /// `l` and the telescoped differences `u - l` and `a(x) - l`, which are mutually consistent
    /// in the same sense.)
    pub fn propensity_bounds(&self, batch_length: u64) -> (Vec<f64>, Vec<f64>) {
        let q = self.crn.num_species;
        let m = self.crn.num_reactions();
        let (mut lo, mut hi) = (vec![0; q], vec![0; q]);
        self.crn.reachable_box(&self.config, batch_length.max(1) - 1, &mut lo, &mut hi);
        let lower = (0..m).map(|r| self.crn.propensity(r, &lo)).collect();
        let upper = (0..m).map(|r| self.crn.propensity(r, &hi)).collect();
        (lower, upper)
    }

    /// Advances the simulation until `time == t_end`, or until the configuration is silent if
    /// `stop_when_silent`, or until `max_steps` batches/steps have been taken.
    ///
    /// If the configuration becomes silent and `stop_when_silent` is false, the time jumps to
    /// `t_end` (nothing can happen in between). `t_end` may be `f64::INFINITY` together with
    /// `stop_when_silent`.
    pub fn run_steps(&mut self, t_end: f64, stop_when_silent: bool, max_steps: u64) -> RunStatus {
        let mut steps = 0;
        while self.time < t_end {
            if steps >= max_steps {
                return RunStatus::StepLimit;
            }
            steps += 1;
            let step = match self.method {
                Method::Leapex => self.leapex_step(t_end),
                Method::Gillespie => self.gillespie_step(t_end),
            };
            match step {
                Step::Progress => {}
                Step::ReachedEnd => return RunStatus::Reached,
                Step::Silent => {
                    if stop_when_silent {
                        return RunStatus::Silent;
                    }
                    self.time = t_end;
                    return RunStatus::Reached;
                }
            }
        }
        RunStatus::Reached
    }

    /// Chooses the batch length `L` for a batch starting now and leaves the bounds for that `L`
    /// in `lo`, `hi`, `lower`, `diff`, `bound_b`, `bound_d`.
    ///
    /// The choice depends only on the current configuration and on earlier batches, never on
    /// randomness drawn for the coming batch, so it cannot bias the simulation.
    fn prepare_batch(&mut self) -> u64 {
        if let Some(fixed) = self.params.fixed_batch_length {
            self.compute_bounds(fixed - 1);
            return fixed;
        }
        let c = self.params.target_exceptions;
        let max_l = self.params.max_batch_length;
        let mut l = self.next_batch_length.clamp(1, max_l);
        loop {
            self.compute_bounds(l - 1);
            let y = self.exceptions_per_batch(l);
            if y > RECOMPUTE_FACTOR * c && l > 1 {
                let shrunk = ((l as f64) * (c / y).sqrt()).floor() as u64;
                l = shrunk.clamp(1, l - 1);
                self.stats.bound_recomputations += 1;
                continue;
            }
            let factor = if y > 0.0 { (c / y).sqrt().min(MAX_GROWTH) } else { MAX_GROWTH };
            let suggestion = ((l as f64) * factor).round();
            self.next_batch_length = if suggestion >= max_l as f64 { max_l } else { (suggestion as u64).max(1) };
            return l;
        }
    }

    /// Expected number of real reactions in a batch of length `l` with the bounds currently stored:
    /// `sum_{j<l} (1-delta)^j = (1 - (1-delta)^l) / delta` (no sampling needed).
    #[inline]
    fn expected_batch_reactions(&self, l: u64) -> f64 {
        if !(self.bound_d > 0.0) {
            return l as f64;
        }
        let delta = self.bound_d / (self.bound_b + self.bound_d);
        if delta >= 1.0 {
            return 1.0;
        }
        -((l as f64) * (-delta).ln_1p()).exp_m1() / delta
    }

    /// `L * delta(L)` for the bounds currently stored.
    #[inline]
    fn exceptions_per_batch(&self, l: u64) -> f64 {
        if self.bound_d > 0.0 {
            (l as f64) * (self.bound_d / (self.bound_b + self.bound_d))
        } else {
            0.0
        }
    }

    #[inline]
    fn compute_bounds(&mut self, h: u64) {
        let (b, d) =
            self.crn.compute_bounds(&self.config, h, &mut self.lo, &mut self.hi, &mut self.lower, &mut self.diff);
        self.bound_b = b;
        self.bound_d = d;
    }

    /// Executes `count` guaranteed reactions: a `Multinomial(count, lower / B)` sample of reaction
    /// counts, applied to the configuration. Their order is irrelevant (see ALGORITHM.md §3).
    fn apply_guaranteed(&mut self, count: u64) {
        if count == 0 {
            return;
        }
        self.stats.reactions += count;
        self.stats.guaranteed_reactions += count;
        let Simulator { crn, config, rng, lower, suffix, bound_b, params, .. } = self;
        multinomial(rng, count, lower, *bound_b, suffix, params.small_multinomial_threshold, |r, s| {
            crn.apply(r, config, s)
        });
    }

    /// One step of the leapex method: a batch (ALGORITHM.md §4), or a Gillespie step when batches
    /// are expected to be so short that a Gillespie step per reaction is cheaper (ALGORITHM.md §5).
    ///
    /// The choice depends only on the current configuration and on earlier steps (never on
    /// randomness drawn for the coming step), and both kinds of step are exact, so any mixture of
    /// them is exact.
    fn leapex_step(&mut self, t_end: f64) -> Step {
        if self.direct_mode && self.direct_steps_left > 0 && self.direct_steps_enabled() {
            self.direct_steps_left -= 1;
            return self.direct_step(t_end);
        }
        let l = self.prepare_batch();
        if self.direct_steps_enabled() {
            let threshold = if self.direct_mode {
                self.params.direct_threshold * DIRECT_HYSTERESIS
            } else {
                self.params.direct_threshold
            };
            // After prepare_batch, y = L delta <= RECOMPUTE_FACTOR * c (or L = 1), and
            // E[K] ~ L (1 - e^{-y}) / y is decreasing in y, so a long batch clearly beats the
            // threshold; skip the exact (ln_1p + exp_m1) evaluation, which would cost ~10% of a batch.
            let clearly_long = (l as f64) * self.min_yield_per_length >= threshold;
            if !clearly_long && self.expected_batch_reactions(l) < threshold {
                self.direct_mode = true;
                self.direct_steps_left = DIRECT_BLOCK - 1;
                return self.direct_step(t_end);
            }
        }
        self.direct_mode = false;
        self.direct_steps_left = 0;
        self.run_batch(l, t_end)
    }

    /// A Gillespie step taken in direct-method mode (counted in `stats.direct_steps` if it
    /// executes a reaction).
    #[inline]
    fn direct_step(&mut self, t_end: f64) -> Step {
        let step = self.gillespie_step(t_end);
        if step == Step::Progress {
            self.stats.direct_steps += 1;
        }
        step
    }

    /// One batch of the leapex algorithm (ALGORITHM.md §4) with batch length `l`, using the bounds
    /// computed by [`Simulator::prepare_batch`].
    fn run_batch(&mut self, l: u64, t_end: f64) -> Step {
        let b = self.bound_b;
        let d = self.bound_d;
        if !(b > 0.0) && self.is_silent() {
            return Step::Silent;
        }
        self.stats.batches += 1;
        self.stats.batch_length_sum = self.stats.batch_length_sum.saturating_add(l);
        let u = b + d;

        // Number k of clock rings in this batch, and whether the last one is exceptional.
        let (k, exceptional) = if d > 0.0 {
            let (g, at_least_l) = geometric_capped(&mut self.rng, d / u, l);
            if at_least_l { (l, false) } else { (g + 1, true) }
        } else {
            (l, false)
        };

        // Time of ring k, and the exact stop if it falls after t_end.
        let ring_time = erlang(&mut self.rng, k, u);
        let new_time = self.time + ring_time;
        if !(new_time < t_end) {
            // Conditioned on ring k at ring_time, the earlier k-1 rings are uniform on
            // [0, ring_time]; those before t_end are all guaranteed reactions.
            let fraction = ((t_end - self.time) / ring_time).clamp(0.0, 1.0);
            let before = binomial(&mut self.rng, k - 1, fraction);
            self.apply_guaranteed(before);
            self.time = t_end;
            return Step::ReachedEnd;
        }

        let guaranteed = if exceptional { k - 1 } else { k };
        self.apply_guaranteed(guaranteed);
        self.time = new_time;
        if !exceptional {
            return Step::Progress;
        }

        // The exceptional ring, in the configuration reached by the guaranteed reactions.
        self.stats.exceptional_rings += 1;
        let r = categorical(&mut self.rng, &self.diff, d);
        let above_lower = self.crn.propensity_difference(r, &self.config, &self.lo);
        let v: f64 = self.rng.random();
        if v * self.diff[r] < above_lower {
            self.crn.apply(r, &mut self.config, 1);
            self.stats.exceptional_reactions += 1;
            self.stats.reactions += 1;
            return Step::Progress;
        }

        // Dummy: nothing happens at this ring. By memorylessness the next real reaction from
        // here is one ordinary Gillespie step.
        self.stats.dummies += 1;
        self.gillespie_step(t_end)
    }

    /// One step of Gillespie's direct method from the current configuration.
    fn gillespie_step(&mut self, t_end: f64) -> Step {
        let a = self.crn.propensities(&self.config, &mut self.props);
        if !(a > 0.0) {
            return Step::Silent;
        }
        let wait = exponential(&mut self.rng, a);
        let new_time = self.time + wait;
        if !(new_time < t_end) {
            self.time = t_end;
            return Step::ReachedEnd;
        }
        self.time = new_time;
        let r = categorical(&mut self.rng, &self.props, a);
        self.crn.apply(r, &mut self.config, 1);
        self.stats.gillespie_steps += 1;
        self.stats.reactions += 1;
        Step::Progress
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decay(n: u64, method: Method, params: Params, seed: u64) -> Simulator {
        // A -> 0 at rate 1
        Simulator::new(1, &[(vec![0], vec![], 1.0)], vec![n], Some(seed), method, params).unwrap()
    }

    #[test]
    fn reaches_end_time_exactly() {
        let mut sim = decay(1000, Method::Leapex, Params::default(), 1);
        assert_eq!(sim.run_steps(0.5, false, u64::MAX), RunStatus::Reached);
        assert_eq!(sim.time, 0.5);
        assert_eq!(sim.run_steps(0.75, false, u64::MAX), RunStatus::Reached);
        assert_eq!(sim.time, 0.75);
    }

    #[test]
    fn stops_when_silent() {
        let mut sim = decay(50, Method::Leapex, Params::default(), 2);
        assert_eq!(sim.run_steps(f64::INFINITY, true, u64::MAX), RunStatus::Silent);
        assert_eq!(sim.config, vec![0]);
        assert!(sim.time.is_finite() && sim.time > 0.0);
        assert_eq!(sim.stats.reactions, 50);
        // silent and not stopping: jumps to t_end
        let t = sim.time;
        assert_eq!(sim.run_steps(t + 10.0, false, u64::MAX), RunStatus::Reached);
        assert_eq!(sim.time, t + 10.0);
    }

    #[test]
    fn same_seed_same_result() {
        let run = |seed| {
            let mut sim = decay(100_000, Method::Leapex, Params::default(), seed);
            sim.run_steps(1.0, false, u64::MAX);
            (sim.config.clone(), sim.stats.reactions)
        };
        assert_eq!(run(5), run(5));
        assert_ne!(run(5), run(6));
    }

    #[test]
    fn direct_mode_used_only_when_batches_are_short() {
        // small counts: batches would yield few reactions, so Gillespie steps take over
        let mut small = decay(30, Method::Leapex, Params::default(), 3);
        small.run_steps(f64::INFINITY, true, u64::MAX);
        assert!(small.stats.direct_steps > 0);
        assert_eq!(small.config, vec![0]);
        // batches only
        let params = Params { direct_threshold: 0.0, ..Params::default() };
        let mut only_batches = decay(30, Method::Leapex, params, 3);
        only_batches.run_steps(f64::INFINITY, true, u64::MAX);
        assert_eq!(only_batches.stats.direct_steps, 0);
        assert!(only_batches.stats.batches > 0);
        // large counts: almost all reactions are simulated in batches
        let mut large = decay(1_000_000, Method::Leapex, Params::default(), 3);
        large.run_steps(1.0, false, u64::MAX);
        assert!(large.stats.direct_steps < large.stats.reactions / 1000, "{:?}", large.stats);
        // fixed batch length disables direct steps
        let params = Params { fixed_batch_length: Some(3), ..Params::default() };
        let mut fixed = decay(30, Method::Leapex, params, 3);
        fixed.run_steps(f64::INFINITY, true, u64::MAX);
        assert_eq!(fixed.stats.direct_steps, 0);
    }

    /// The controller's bound recomputation (y > 3c) normally triggers only after abrupt changes.
    /// Force it at every batch start by suggesting a huge L after each reset: for n = 400 it shrinks
    /// 2^20 -> ~1024 -> ~32 before the batch runs, and A(t) must still be Binomial(n, e^{-t}).
    #[test]
    fn bound_recomputation_branch_is_exact() {
        let n = 400u64;
        let t = 0.7f64;
        let p = (-t).exp();
        let (mean, var) = (n as f64 * p, n as f64 * p * (1.0 - p));
        let params = Params { direct_threshold: 0.0, ..Params::default() };
        let mut sim = decay(n, Method::Leapex, params, 23);
        let trials = 20_000;
        let (mut s1, mut s2) = (0.0, 0.0);
        for _ in 0..trials {
            sim.reset(vec![n], 0.0).unwrap();
            sim.next_batch_length = 1 << 20;
            sim.run_steps(t, false, u64::MAX);
            let a = sim.config[0] as f64;
            s1 += a;
            s2 += a * a;
        }
        assert!(sim.stats.bound_recomputations >= trials, "{:?}", sim.stats);
        let m = s1 / trials as f64;
        let v = s2 / trials as f64 - m * m;
        assert!((m - mean).abs() < 5.0 * (var / trials as f64).sqrt(), "mean {m} vs {mean}");
        assert!((v / var - 1.0).abs() < 0.06, "var {v} vs {var}");
    }

    #[test]
    fn rejects_batch_lengths_above_the_cap_and_nonfinite_times() {
        let too_long = Params { max_batch_length: MAX_BATCH_LENGTH + 1, ..Params::default() };
        assert!(Simulator::validate_params(&too_long).is_err());
        let fixed = Params { fixed_batch_length: Some(MAX_BATCH_LENGTH + 1), ..Params::default() };
        assert!(Simulator::validate_params(&fixed).is_err());
        let ok = Params { fixed_batch_length: Some(MAX_BATCH_LENGTH), ..Params::default() };
        assert!(Simulator::validate_params(&ok).is_ok());
        let mut sim = decay(10, Method::Leapex, Params::default(), 1);
        assert!(sim.reset(vec![10], f64::NAN).is_err());
        assert!(sim.reset(vec![10], f64::NEG_INFINITY).is_err());
        assert!(sim.reset(vec![10], 3.5).is_ok());
    }

    #[test]
    fn disabling_direct_steps_clears_direct_mode() {
        let mut sim = decay(30, Method::Leapex, Params::default(), 4);
        sim.run_steps(0.05, false, u64::MAX);
        assert!(sim.in_direct_mode());
        let params = Params { direct_threshold: 0.0, ..sim.params.clone() };
        sim.set_params(params).unwrap();
        assert!(!sim.in_direct_mode());
        let before = sim.stats.direct_steps;
        sim.run_steps(0.5, false, u64::MAX);
        assert_eq!(sim.stats.direct_steps, before);
    }

    #[test]
    fn rate_zero_reactions_are_not_simulated() {
        // A -> B at rate 1, and 2B -> 0 at rate 0 (which would otherwise widen the box for B)
        let specs = vec![(vec![0], vec![1], 1.0), (vec![1, 1], vec![], 0.0)];
        let sim = Simulator::new(2, &specs, vec![10, 0], Some(1), Method::Leapex, Params::default()).unwrap();
        assert_eq!(sim.crn.num_reactions(), 1);
        assert_eq!(sim.crn.max_decrease, vec![1, 0]);
        // validation errors cite the caller's index even after a dropped reaction
        let bad = vec![(vec![0], vec![0], 1.0), (vec![0], vec![1], -2.0)];
        let err = Simulator::new(2, &bad, vec![1, 1], None, Method::Leapex, Params::default()).unwrap_err();
        assert!(err.starts_with("reaction 1:"), "{err}");
    }

    #[test]
    fn null_reactions_are_not_simulated() {
        // A + B -> A + B (fast, no net change), A -> B
        let specs = vec![(vec![0, 1], vec![1, 0], 1000.0), (vec![0], vec![1], 1.0)];
        let mut sim = Simulator::new(2, &specs, vec![1000, 1000], Some(1), Method::Leapex, Params::default()).unwrap();
        assert_eq!(sim.crn.num_reactions(), 1);
        sim.run_steps(f64::INFINITY, true, u64::MAX);
        assert_eq!(sim.config, vec![0, 2000]);
        assert_eq!(sim.stats.reactions, 1000);
        // invalid null reactions are still rejected
        assert!(Simulator::new(2, &[(vec![5], vec![5], 1.0)], vec![1, 1], None, Method::Leapex, Params::default()).is_err());
    }

    /// A -> 0 from n: A(t) ~ Binomial(n, e^{-t}). Check the mean and variance of A(t) for
    /// several fixed batch lengths, which exercises guaranteed, exceptional and dummy branches.
    #[test]
    fn decay_distribution_matches_binomial() {
        let n = 400u64;
        let t = 0.7f64;
        let p = (-t).exp();
        let mean = n as f64 * p;
        let var = n as f64 * p * (1.0 - p);
        for fixed in [None, Some(1u64), Some(5), Some(40), Some(1000)] {
            for method in [Method::Leapex, Method::Gillespie] {
                if method == Method::Gillespie && fixed.is_some() {
                    continue;
                }
                let params = Params { fixed_batch_length: fixed, ..Params::default() };
                let mut sim = decay(n, method, params, 17);
                let trials = 20_000;
                let (mut s1, mut s2) = (0.0, 0.0);
                for _ in 0..trials {
                    sim.reset(vec![n], 0.0).unwrap();
                    sim.run_steps(t, false, u64::MAX);
                    let a = sim.config[0] as f64;
                    s1 += a;
                    s2 += a * a;
                }
                let m = s1 / trials as f64;
                let v = s2 / trials as f64 - m * m;
                let se = (var / trials as f64).sqrt();
                assert!((m - mean).abs() < 5.0 * se, "{method:?} {fixed:?}: mean {m} vs {mean}");
                assert!((v / var - 1.0).abs() < 0.06, "{method:?} {fixed:?}: var {v} vs {var}");
            }
        }
    }
}
