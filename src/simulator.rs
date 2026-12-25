//! The leapex simulator: exact batched simulation from propensity bounds (see ALGORITHM.md).

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

use crate::crn::{Crn, ReactionSpec};
use crate::sampling::{beta, binomial, categorical, erlang, exponential, geometric_capped, multinomial, poisson};

/// How a batch is sampled. Both ways are exact and use the same propensity bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchBy {
    /// Sample the number of attempts (geometric), then their total duration (Erlang) and their
    /// reactions (multinomial): [`Simulator::run_batch`].
    Reactions,
    /// Sample the duration (exponential, up to a time cap), then the number of typical attempts of
    /// each reaction (independent Poissons): [`Simulator::run_timed_batch`].
    Time,
}

/// Tuning parameters of the batched algorithm. None of them affects correctness.
#[derive(Clone, Debug)]
pub struct Params {
    /// Target value `c` of `N * delta(N)`, the expected number of exceptional attempts among `N`
    /// attempts. Larger values mean longer but more often truncated batches.
    pub target_exceptions: f64,
    /// Upper limit on the maximum batch length `N`.
    pub max_batch_length: u64,
    /// If set, every batch uses exactly this `N` (for testing); otherwise `N` is adaptive.
    pub fixed_batch_length: Option<u64>,
    /// Counts of typical attempts up to this size have their reactions sampled by individual
    /// categorical draws instead of sequential binomials.
    pub small_multinomial_threshold: u64,
    /// While the expected number of reactions per batch is below this, simulate with Gillespie
    /// direct-method steps instead of batches, which are then more expensive per reaction (the
    /// typical case when some relevant count is small). `0` disables direct-method steps, giving
    /// the batch algorithm alone. Ignored when `fixed_batch_length` is set.
    pub direct_threshold: f64,
    /// Whether batches are sampled by number of reactions or by time.
    pub batch_by: BatchBy,
    /// Only for [`BatchBy::Time`]: the margin `z` in the time cap of a batch, which is chosen so that
    /// the number of typical attempts by the cap, with mean `M`, reaches `N` only if it is `z`
    /// standard deviations above its mean: `M + z sqrt(M) = N`. Larger values give shorter batches
    /// that overflow (reach `N`) more rarely; zero or negative values make overflows common.
    pub time_cap_margin: f64,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            target_exceptions: 1.0,
            max_batch_length: MAX_BATCH_LENGTH,
            fixed_batch_length: None,
            small_multinomial_threshold: 16,
            direct_threshold: DEFAULT_DIRECT_THRESHOLD,
            batch_by: BatchBy::Time,
            time_cap_margin: DEFAULT_TIME_CAP_MARGIN,
        }
    }
}

/// The largest allowed batch length `L_max = 2^40` (ALGORITHM.md §4): it keeps the sampler
/// parameters (`n <= N` in every binomial, the gamma shape `k <= N`) in the range where integer
/// conversions to `f64` are exact and the samplers' accuracy is established. Batches of `2^40`
/// reactions already amortize the per-batch cost completely, so nothing is gained beyond it.
pub const MAX_BATCH_LENGTH: u64 = 1 << 40;

/// When `N * delta` exceeds `RECOMPUTE_FACTOR * target_exceptions`, the bounds are recomputed
/// with a smaller `N` before the batch is run.
const RECOMPUTE_FACTOR: f64 = 3.0;
/// The suggested `N` grows by at most this factor from one batch to the next.
const MAX_GROWTH: f64 = 2.0;
/// Default for [`Params::direct_threshold`]: a batch costs about as much as this many Gillespie
/// steps when it has few typical attempts (measured on the benchmark CRNs).
pub const DEFAULT_DIRECT_THRESHOLD: f64 = 5.0;
/// Default for [`Params::time_cap_margin`]: about 0.1% of long batches overflow.
pub const DEFAULT_TIME_CAP_MARGIN: f64 = 3.0;
/// Largest allowed absolute value of [`Params::time_cap_margin`]. A larger margin would only make
/// batches uselessly short (or, if negative, sample many more attempts than the batch can use).
const MAX_TIME_CAP_MARGIN: f64 = 10.0;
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
    /// Reactions executed by typical attempts (bulk multinomial samples).
    pub typical_reactions: u64,
    /// Exceptional attempts processed.
    pub exceptional_attempts: u64,
    /// Exceptional attempts that executed a reaction directly.
    pub exceptional_reactions: u64,
    /// Exceptional attempts that executed no reaction (each followed by one Gillespie step).
    pub no_reaction_attempts: u64,
    /// Gillespie direct-method steps (after attempts with no reaction, or in direct-method mode).
    pub gillespie_steps: u64,
    /// Gillespie steps taken in direct-method mode (see [`Params::direct_threshold`]).
    pub direct_steps: u64,
    /// Extra bound computations made because the suggested batch length was much too long.
    pub bound_recomputations: u64,
    /// Sum over batches of the batch length bound `N` (for the mean `N`).
    pub batch_length_sum: u64,
    /// Batches sampled by time whose typical attempts reached `N`, so that they ended at attempt `N`.
    pub overflows: u64,
}

/// Outcome of a single batch or Gillespie step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    /// Time advanced and at least one reaction may have occurred; `time < t_end` (or, by rounding in a
    /// batch sampled by time, `time == t_end`).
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
    pub params: Params,
    pub stats: Stats,
    rng: SmallRng,
    /// Batch length suggested by the previous batch.
    next_batch_length: u64,
    /// Whether the simulator is in direct-method mode, and how many Gillespie steps remain before
    /// the bounds are evaluated again.
    direct_mode: bool,
    direct_steps_left: u64,
    /// Lower bound on `E[K] / N` valid whenever `N * delta <= RECOMPUTE_FACTOR * c`, i.e.
    /// `(1 - e^{-Y}) / Y` with `Y = RECOMPUTE_FACTOR * target_exceptions` (derived from `params`).
    min_yield_per_length: f64,
    // Per-batch scratch space (allocated once; the hot loop does not allocate).
    lo: Vec<u64>,
    hi: Vec<u64>,
    lower: Vec<f64>,
    diff: Vec<f64>,
    props: Vec<f64>,
    suffix: Vec<f64>,
    counts: Vec<u64>,
    bound_l: f64,
    bound_d: f64,
}

impl Simulator {
    pub fn new(
        num_species: usize,
        reactions: &[ReactionSpec],
        config: Vec<u64>,
        seed: Option<u64>,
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
            counts: vec![0; m],
            bound_l: 0.0,
            bound_d: 0.0,
        })
    }

    /// `(1 - e^{-Y}) / Y` for `Y = RECOMPUTE_FACTOR * target_exceptions`: since
    /// `E[K] = (1 - (1-delta)^N) / delta >= N (1 - e^{-y}) / y` and the right side decreases in
    /// `y = N delta`, `E[K] >= N * min_yield` whenever `y <= Y`.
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
        if !(params.time_cap_margin.abs() <= MAX_TIME_CAP_MARGIN) {
            return Err(format!(
                "time_cap_margin must be between -{MAX_TIME_CAP_MARGIN} and {MAX_TIME_CAP_MARGIN}, got {}",
                params.time_cap_margin
            ));
        }
        if params.max_batch_length == 0 || params.max_batch_length > MAX_BATCH_LENGTH {
            return Err(format!(
                "max_batch_length must be between 1 and 2**40 = {MAX_BATCH_LENGTH}, got {}",
                params.max_batch_length
            ));
        }
        if let Some(n) = params.fixed_batch_length {
            if n == 0 || n > MAX_BATCH_LENGTH {
                return Err(format!("batch_length must be between 1 and 2**40 = {MAX_BATCH_LENGTH}, got {n}"));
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
            match self.leapex_step(t_end) {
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

    /// Chooses the batch length `N` for a batch starting now and leaves the bounds for that `N`
    /// in `lo`, `hi`, `lower`, `diff`, `bound_l`, `bound_d`.
    ///
    /// The choice depends only on the current configuration and on earlier batches, never on
    /// randomness drawn for the coming batch, so it cannot bias the simulation.
    fn prepare_batch(&mut self) -> u64 {
        if let Some(fixed) = self.params.fixed_batch_length {
            self.compute_bounds(fixed - 1);
            return fixed;
        }
        let c = self.params.target_exceptions;
        let max_n = self.params.max_batch_length;
        let mut n = self.next_batch_length.clamp(1, max_n);
        loop {
            self.compute_bounds(n - 1);
            let y = self.exceptions_per_batch(n);
            if y > RECOMPUTE_FACTOR * c && n > 1 {
                let shrunk = ((n as f64) * (c / y).sqrt()).floor() as u64;
                n = shrunk.clamp(1, n - 1);
                self.stats.bound_recomputations += 1;
                continue;
            }
            let factor = if y > 0.0 { (c / y).sqrt().min(MAX_GROWTH) } else { MAX_GROWTH };
            let suggestion = ((n as f64) * factor).round();
            self.next_batch_length = if suggestion >= max_n as f64 { max_n } else { (suggestion as u64).max(1) };
            return n;
        }
    }

    /// Expected number of real reactions in a batch of length `n` with the bounds currently stored:
    /// `sum_{j<n} (1-delta)^j = (1 - (1-delta)^n) / delta` (no sampling needed).
    #[inline]
    fn expected_batch_reactions(&self, n: u64) -> f64 {
        if !(self.bound_d > 0.0) {
            return n as f64;
        }
        let delta = self.bound_d / (self.bound_l + self.bound_d);
        if delta >= 1.0 {
            return 1.0;
        }
        -((n as f64) * (-delta).ln_1p()).exp_m1() / delta
    }

    /// `N * delta(N)` for the bounds currently stored.
    #[inline]
    fn exceptions_per_batch(&self, n: u64) -> f64 {
        if self.bound_d > 0.0 {
            (n as f64) * (self.bound_d / (self.bound_l + self.bound_d))
        } else {
            0.0
        }
    }

    #[inline]
    fn compute_bounds(&mut self, h: u64) {
        let (l, d) =
            self.crn.compute_bounds(&self.config, h, &mut self.lo, &mut self.hi, &mut self.lower, &mut self.diff);
        self.bound_l = l;
        self.bound_d = d;
    }

    /// Executes the reactions of `count` typical attempts: a `Multinomial(count, lower / L)`
    /// sample of reaction counts, applied to the configuration. Their order is irrelevant (see
    /// ALGORITHM.md §3).
    fn apply_typical(&mut self, count: u64) {
        if count == 0 {
            return;
        }
        self.stats.reactions += count;
        self.stats.typical_reactions += count;
        let Simulator { crn, config, rng, lower, suffix, bound_l, params, .. } = self;
        multinomial(rng, count, lower, *bound_l, suffix, params.small_multinomial_threshold, |r, s| {
            crn.apply(r, config, s)
        });
    }

    /// One step of the leapex method: a batch (ALGORITHM.md §4, §11), or a Gillespie step when batches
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
        let n = self.prepare_batch();
        let by_time = self.params.batch_by == BatchBy::Time;
        let duration_cap = if by_time { self.batch_duration_cap(n) } else { f64::INFINITY };
        if self.direct_steps_enabled() {
            let threshold = if self.direct_mode {
                self.params.direct_threshold * DIRECT_HYSTERESIS
            } else {
                self.params.direct_threshold
            };
            let too_short = if by_time {
                // a batch executes at most N reactions (the estimate ignores overflows)
                (n as f64) < threshold || self.timed_batch_is_shorter_than(threshold, duration_cap)
            } else {
                // After prepare_batch, y = N delta <= RECOMPUTE_FACTOR * c (or N = 1), and
                // E[K] ~ N (1 - e^{-y}) / y is decreasing in y, so a long batch clearly beats the
                // threshold; skip the exact (ln_1p + exp_m1) evaluation, which would cost ~10% of a batch.
                let clearly_long = (n as f64) * self.min_yield_per_length >= threshold;
                !clearly_long && self.expected_batch_reactions(n) < threshold
            };
            if too_short {
                self.direct_mode = true;
                self.direct_steps_left = DIRECT_BLOCK - 1;
                return self.direct_step(t_end);
            }
        }
        self.direct_mode = false;
        self.direct_steps_left = 0;
        if by_time {
            self.run_timed_batch(n, duration_cap, t_end)
        } else {
            self.run_batch(n, t_end)
        }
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

    /// One batch of the leapex algorithm (ALGORITHM.md §4) with batch length `n`, using the bounds
    /// computed by [`Simulator::prepare_batch`].
    fn run_batch(&mut self, n: u64, t_end: f64) -> Step {
        let l = self.bound_l;
        let d = self.bound_d;
        if !(l > 0.0) && self.is_silent() {
            return Step::Silent;
        }
        self.stats.batches += 1;
        self.stats.batch_length_sum = self.stats.batch_length_sum.saturating_add(n);
        let u = l + d;

        // Number k of attempts in this batch, and whether the last one is exceptional.
        let (k, exceptional) = if d > 0.0 {
            let (g, at_least_n) = geometric_capped(&mut self.rng, d / u, n);
            if at_least_n { (n, false) } else { (g + 1, true) }
        } else {
            (n, false)
        };

        // Time of attempt k, and the exact stop if it falls after t_end.
        let attempt_time = erlang(&mut self.rng, k, u);
        let new_time = self.time + attempt_time;
        if !(new_time < t_end) {
            // Conditioned on attempt k at attempt_time, the earlier k-1 attempts are uniform on
            // [0, attempt_time]; those before t_end are all typical attempts.
            let fraction = ((t_end - self.time) / attempt_time).clamp(0.0, 1.0);
            let before = binomial(&mut self.rng, k - 1, fraction);
            self.apply_typical(before);
            self.time = t_end;
            return Step::ReachedEnd;
        }

        let typical = if exceptional { k - 1 } else { k };
        self.apply_typical(typical);
        self.time = new_time;
        if !exceptional {
            return Step::Progress;
        }

        self.exceptional_attempt(t_end)
    }

    /// The time cap `h` of a batch sampled by time, with the bounds currently stored: `h = M / L`, where
    /// `M` solves `M + z sqrt(M) = n` for `z = time_cap_margin`. Typical attempts occur at rate `L`, so
    /// `M` is their expected number by time `h`, and fewer than `n` occur by then unless their number is
    /// `z` standard deviations above its mean. Infinite if there are no typical attempts (`L = 0`).
    ///
    /// Any cap chosen before the batch is sampled is exact.
    #[inline]
    fn batch_duration_cap(&self, n: u64) -> f64 {
        if !(self.bound_l > 0.0) {
            return f64::INFINITY;
        }
        let z = self.params.time_cap_margin;
        let n = n as f64;
        let root = (z * z + 4.0 * n).sqrt();
        // sqrt(M) = (root - z) / 2, written without cancellation for z > 0
        let sqrt_m = if z > 0.0 { 2.0 * n / (root + z) } else { 0.5 * (root - z) };
        // finite even for a tiny L, so that l_r * h is a valid Poisson mean
        (sqrt_m * sqrt_m / self.bound_l).min(f64::MAX)
    }

    /// Whether a batch sampled by time with cap `h` is expected to execute fewer than `threshold`
    /// reactions, ignoring overflows. Typical attempts occur at rate `L` until time
    /// `min(Exp(D), h)`, whose mean is `(1 - e^{-Dh}) / D`, and an exceptional attempt before `h`
    /// (probability `1 - e^{-Dh}`) leads to one more reaction, so the expected number is
    /// `(1 - e^{-Dh}) U / D = U h (1 - e^{-y}) / y` with `y = D h`.
    #[inline]
    fn timed_batch_is_shorter_than(&self, threshold: f64, h: f64) -> bool {
        if !(self.bound_l > 0.0) {
            return 1.0 < threshold; // the batch is a single exceptional attempt
        }
        let y = self.bound_d * h;
        let attempts = (self.bound_l + self.bound_d) * h;
        // (1 - e^{-y}) / y >= 1 / (1 + y), which settles long batches without computing exp_m1
        if attempts >= threshold * (1.0 + y) {
            return false;
        }
        let expected = if y > 0.0 { attempts * -(-y).exp_m1() / y } else { attempts };
        expected < threshold
    }

    /// One batch sampled by time (ALGORITHM.md §11), not by number of attempts, with batch length `n`, using the
    /// bounds computed by [`Simulator::prepare_batch`] and the time cap `h` from
    /// [`Simulator::batch_duration_cap`].
    ///
    /// Typical attempts of reaction `r` form a Poisson process of rate `l_r`, and exceptional attempts
    /// an independent one of rate `D`. So up to the first exceptional attempt or the cap, whichever is
    /// first, the numbers of typical attempts are independent Poissons. If their total reaches `n`
    /// (an *overflow*), the bounds may be invalid after attempt `n`, so the batch ends there instead.
    fn run_timed_batch(&mut self, n: u64, h: f64, t_end: f64) -> Step {
        let d = self.bound_d;
        if !(self.bound_l > 0.0) && self.is_silent() {
            return Step::Silent;
        }
        self.stats.batches += 1;
        self.stats.batch_length_sum = self.stats.batch_length_sum.saturating_add(n);

        let remaining = t_end - self.time;
        let cap = h.min(remaining);
        let exception_time = if d > 0.0 { exponential(&mut self.rng, d) } else { f64::INFINITY };
        let duration = exception_time.min(cap);
        let mut total = 0;
        for (count, &l) in self.counts.iter_mut().zip(&self.lower) {
            *count = if l > 0.0 { poisson(&mut self.rng, l * duration) } else { 0 };
            total += *count;
        }

        if total >= n {
            // Overflow. Given the total, the typical attempts are at independent uniform times in
            // [0, duration], and each executes r with probability l_r / L independently of the times and
            // of the total. So attempt n is at time duration * Beta(n, total - n + 1), and the first n
            // attempts' reactions are a fresh Multinomial(n, l / L) sample. Whatever would come after
            // attempt n (including the exceptional attempt) is discarded.
            self.stats.overflows += 1;
            self.apply_typical(n);
            let fraction = beta(&mut self.rng, n, total - n + 1);
            self.time = (self.time + duration * fraction).min(t_end);
            return Step::Progress;
        }

        self.stats.reactions += total;
        self.stats.typical_reactions += total;
        for (r, &count) in self.counts.iter().enumerate() {
            if count > 0 {
                self.crn.apply(r, &mut self.config, count);
            }
        }
        if exception_time < cap {
            self.time = (self.time + exception_time).min(t_end);
            return self.exceptional_attempt(t_end);
        }
        if remaining <= h {
            self.time = t_end;
            return Step::ReachedEnd;
        }
        self.time = (self.time + h).min(t_end);
        Step::Progress
    }

    /// The exceptional attempt that ends a batch, at the current time, in the configuration reached by
    /// the typical attempts' reactions; if it executes no reaction, a Gillespie step follows.
    #[inline]
    fn exceptional_attempt(&mut self, t_end: f64) -> Step {
        self.stats.exceptional_attempts += 1;
        let r = categorical(&mut self.rng, &self.diff, self.bound_d);
        let above_lower = self.crn.propensity_difference(r, &self.config, &self.lo);
        let v: f64 = self.rng.random();
        if v * self.diff[r] < above_lower {
            self.crn.apply(r, &mut self.config, 1);
            self.stats.exceptional_reactions += 1;
            self.stats.reactions += 1;
            return Step::Progress;
        }

        // No reaction: nothing happens at this attempt. By memorylessness the next real reaction
        // from here is one ordinary Gillespie step.
        self.stats.no_reaction_attempts += 1;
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

    fn decay(n: u64, params: Params, seed: u64) -> Simulator {
        // A -> 0 at rate 1
        Simulator::new(1, &[(vec![0], vec![], 1.0)], vec![n], Some(seed), params).unwrap()
    }

    #[test]
    fn reaches_end_time_exactly() {
        let mut sim = decay(1000, Params::default(), 1);
        assert_eq!(sim.run_steps(0.5, false, u64::MAX), RunStatus::Reached);
        assert_eq!(sim.time, 0.5);
        assert_eq!(sim.run_steps(0.75, false, u64::MAX), RunStatus::Reached);
        assert_eq!(sim.time, 0.75);
    }

    #[test]
    fn stops_when_silent() {
        let mut sim = decay(50, Params::default(), 2);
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
            let mut sim = decay(100_000, Params::default(), seed);
            sim.run_steps(1.0, false, u64::MAX);
            (sim.config.clone(), sim.stats.reactions)
        };
        assert_eq!(run(5), run(5));
        assert_ne!(run(5), run(6));
    }

    #[test]
    fn direct_mode_used_only_when_batches_are_short() {
        // small counts: batches would yield few reactions, so Gillespie steps take over
        let mut small = decay(30, Params::default(), 3);
        small.run_steps(f64::INFINITY, true, u64::MAX);
        assert!(small.stats.direct_steps > 0);
        assert_eq!(small.config, vec![0]);
        // batches only
        let params = Params { direct_threshold: 0.0, ..Params::default() };
        let mut only_batches = decay(30, params, 3);
        only_batches.run_steps(f64::INFINITY, true, u64::MAX);
        assert_eq!(only_batches.stats.direct_steps, 0);
        assert!(only_batches.stats.batches > 0);
        // large counts: almost all reactions are simulated in batches
        let mut large = decay(1_000_000, Params::default(), 3);
        large.run_steps(1.0, false, u64::MAX);
        assert!(large.stats.direct_steps < large.stats.reactions / 1000, "{:?}", large.stats);
        // fixed batch length disables direct steps
        let params = Params { fixed_batch_length: Some(3), ..Params::default() };
        let mut fixed = decay(30, params, 3);
        fixed.run_steps(f64::INFINITY, true, u64::MAX);
        assert_eq!(fixed.stats.direct_steps, 0);
    }

    /// The controller's bound recomputation (y > 3c) normally triggers only after abrupt changes.
    /// Force it at every batch start by suggesting a huge N after each reset: for n = 400 it shrinks
    /// 2^20 -> ~1024 -> ~32 before the batch runs, and A(t) must still be Binomial(n, e^{-t}).
    #[test]
    fn bound_recomputation_branch_is_exact() {
        let n = 400u64;
        let t = 0.7f64;
        let p = (-t).exp();
        let (mean, var) = (n as f64 * p, n as f64 * p * (1.0 - p));
        let params = Params { direct_threshold: 0.0, ..Params::default() };
        let mut sim = decay(n, params, 23);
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

    fn timed(fixed: Option<u64>, margin: f64) -> Params {
        Params {
            batch_by: BatchBy::Time,
            fixed_batch_length: fixed,
            time_cap_margin: margin,
            direct_threshold: 0.0,
            ..Params::default()
        }
    }

    #[test]
    fn timed_batch_duration_cap_solves_its_equation() {
        for z in [-10.0, -1.0, 0.0, 0.5, 3.0, 10.0] {
            for n in [1u64, 7, 1000, MAX_BATCH_LENGTH] {
                let mut sim = decay(1000, timed(None, z), 1);
                sim.bound_l = 2.5;
                let m = sim.batch_duration_cap(n) * 2.5;
                assert!(((m + z * m.sqrt()) / n as f64 - 1.0).abs() < 1e-9, "z={z} n={n}: M={m}");
            }
        }
        let mut sim = decay(1000, timed(None, 3.0), 1);
        sim.bound_l = 0.0;
        assert_eq!(sim.batch_duration_cap(5), f64::INFINITY);
        sim.bound_l = 5e-324;
        assert!(sim.batch_duration_cap(MAX_BATCH_LENGTH).is_finite());
    }

    #[test]
    fn timed_batches_reach_the_end_time_and_silence() {
        for params in [timed(None, 3.0), timed(None, 0.0), timed(Some(3), 0.0), timed(Some(1), 3.0), timed(Some(500), 3.0)] {
            let mut sim = decay(200, params.clone(), 5);
            assert_eq!(sim.run_steps(0.5, false, u64::MAX), RunStatus::Reached);
            assert_eq!(sim.time, 0.5);
            assert_eq!(sim.run_steps(f64::INFINITY, true, u64::MAX), RunStatus::Silent, "{params:?}");
            assert_eq!(sim.config, vec![0]);
            assert_eq!(sim.stats.reactions, 200);
            assert!(sim.time.is_finite());
        }
        // a tiny rate, so that the time cap is close to the largest f64
        let mut sim = Simulator::new(1, &[(vec![0], vec![], 1e-305)], vec![3], Some(1), timed(None, 3.0)).unwrap();
        assert_eq!(sim.run_steps(f64::INFINITY, true, u64::MAX), RunStatus::Silent);
        assert_eq!(sim.config, vec![0]);
    }

    /// At the default margin overflows are rare, and they are common at margin 0.
    #[test]
    fn timed_batches_overflow_as_often_as_intended() {
        let fraction = |margin| {
            let mut sim = decay(100_000_000, timed(None, margin), 6);
            sim.run_steps(1.0, false, u64::MAX);
            assert!(sim.stats.batches > 5_000);
            sim.stats.overflows as f64 / sim.stats.batches as f64
        };
        assert!(fraction(3.0) < 0.005);
        assert!(fraction(0.0) > 0.1);
    }

    /// The expected batch length that decides between batches and Gillespie steps matches the mean
    /// number of reactions of the batches actually run.
    #[test]
    fn timed_batch_length_estimate_matches_batches() {
        let mut sim = decay(100_000, timed(Some(300), 3.0), 8);
        let trials = 50_000u64;
        for _ in 0..trials {
            sim.reset(vec![100_000], 0.0).unwrap();
            sim.run_steps(f64::INFINITY, true, 1);
        }
        let mean = sim.stats.reactions as f64 / trials as f64;
        sim.reset(vec![100_000], 0.0).unwrap();
        let n = sim.prepare_batch();
        let h = sim.batch_duration_cap(n);
        assert!(sim.timed_batch_is_shorter_than(mean * 1.02, h), "mean {mean}");
        assert!(!sim.timed_batch_is_shorter_than(mean * 0.98, h), "mean {mean}");
    }

    #[test]
    fn rejects_batch_lengths_above_the_cap_and_nonfinite_times() {
        let too_long = Params { max_batch_length: MAX_BATCH_LENGTH + 1, ..Params::default() };
        assert!(Simulator::validate_params(&too_long).is_err());
        let fixed = Params { fixed_batch_length: Some(MAX_BATCH_LENGTH + 1), ..Params::default() };
        assert!(Simulator::validate_params(&fixed).is_err());
        let ok = Params { fixed_batch_length: Some(MAX_BATCH_LENGTH), ..Params::default() };
        assert!(Simulator::validate_params(&ok).is_ok());
        for bad in [f64::NAN, f64::INFINITY, 11.0, -11.0] {
            assert!(Simulator::validate_params(&timed(None, bad)).is_err());
        }
        let mut sim = decay(10, Params::default(), 1);
        assert!(sim.reset(vec![10], f64::NAN).is_err());
        assert!(sim.reset(vec![10], f64::NEG_INFINITY).is_err());
        assert!(sim.reset(vec![10], 3.5).is_ok());
    }

    #[test]
    fn disabling_direct_steps_clears_direct_mode() {
        let mut sim = decay(30, Params::default(), 4);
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
        let sim = Simulator::new(2, &specs, vec![10, 0], Some(1), Params::default()).unwrap();
        assert_eq!(sim.crn.num_reactions(), 1);
        assert_eq!(sim.crn.max_decrease, vec![1, 0]);
        // validation errors cite the caller's index even after a dropped reaction
        let bad = vec![(vec![0], vec![0], 1.0), (vec![0], vec![1], -2.0)];
        let err = Simulator::new(2, &bad, vec![1, 1], None, Params::default()).unwrap_err();
        assert!(err.starts_with("reaction 1:"), "{err}");
    }

    #[test]
    fn null_reactions_are_not_simulated() {
        // A + B -> A + B (fast, no net change), A -> B
        let specs = vec![(vec![0, 1], vec![1, 0], 1000.0), (vec![0], vec![1], 1.0)];
        let mut sim = Simulator::new(2, &specs, vec![1000, 1000], Some(1), Params::default()).unwrap();
        assert_eq!(sim.crn.num_reactions(), 1);
        sim.run_steps(f64::INFINITY, true, u64::MAX);
        assert_eq!(sim.config, vec![0, 2000]);
        assert_eq!(sim.stats.reactions, 1000);
        // invalid null reactions are still rejected
        assert!(Simulator::new(2, &[(vec![5], vec![5], 1.0)], vec![1, 1], None, Params::default()).is_err());
    }

    /// A -> 0 from n: A(t) ~ Binomial(n, e^{-t}). Check the mean and variance of A(t) for
    /// several fixed batch lengths, which exercises typical, exceptional and no-reaction branches.
    #[test]
    fn decay_distribution_matches_binomial() {
        let n = 400u64;
        let t = 0.7f64;
        let p = (-t).exp();
        let mean = n as f64 * p;
        let var = n as f64 * p * (1.0 - p);
        let lengths = [None, Some(1u64), Some(5), Some(40), Some(1000)];
        for (batch_by, fixed) in [BatchBy::Reactions, BatchBy::Time].into_iter().flat_map(|b| lengths.map(|n| (b, n))) {
            let params = Params { batch_by, fixed_batch_length: fixed, ..Params::default() };
            let mut sim = decay(n, params, 17);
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
            assert!((m - mean).abs() < 5.0 * se, "{batch_by:?} {fixed:?}: mean {m} vs {mean}");
            assert!((v / var - 1.0).abs() < 0.06, "{batch_by:?} {fixed:?}: var {v} vs {var}");
        }
    }
}
