//! The multibatch step (ALGORITHM.md §11): a batch of exactly `N` attempts in which every
//! exceptional attempt is decided inside the batch, so a batch costs one bound computation, one
//! Erlang variate and (without hard reactions) one multinomial no matter how many exceptional
//! attempts it contains.
//!
//! # Slot lookups
//!
//! Number the attempts of a batch `1..=N` (*slots*) and let `h = N - 1`. Attempt `i` happens in
//! the configuration `x = x0 + v_1 + ... + v_{i-1}`, where `v_j` is the net change of slot `j` (zero
//! if slot `j` executed no reaction). For a species `s` with largest decrease `d-` and largest
//! increase `d+` per reaction, the box is `lo_s = x0_s - h d-` (when this is nonnegative) and
//! `hi_s = x0_s + h d+`, and
//!
//! `(x_s - lo_s) / (hi_s - lo_s) = (1/h) sum_{j=1..h} (d- + v_{j,s}) / (d- + d+)`,  with `v_j = 0` for `j >= i`.
//!
//! Every term lies in `[0, 1]`, so a coin with probability `(x_s - lo_s) / (hi_s - lo_s)` is: pick
//! a slot `J` uniformly from `1..=h`, then flip a coin with probability `(d- + v_{J,s}) / (d- + d+)`.
//! Only the one slot `J` must be known. An exceptional slot before `i` is known already; a typical
//! slot's reaction is drawn from `l / L` when it is first looked up and remembered (it is
//! independent of everything else), and the batch's final multinomial covers only the typical
//! slots that were never looked up.
//!
//! A propensity is `c_r prod_k f_k(x)` with linear factors `f_k(x) = x_{s_k} - j_k`. If no factor
//! is clipped over the box (`lo_{s_k} >= j_k` without clamping at 0) each factor is affine there:
//! `f_k(x) = a_k + w_k p_k` with `a_k = f_k(lo)`, `w_k = hi_{s_k} - lo_{s_k}` and `p_k` the fraction
//! above. By the telescoping identity of [`Crn::propensity_difference`],
//!
//! `(a_r(x) - l_r) / (u_r - l_r) = sum_k (t_k / sum t) p_k prod_{k' > k} (a_{k'} + w_{k'} p_{k'}) / (a_{k'} + w_{k'})`
//!
//! with `t_k = prod_{k' < k} a_{k'} * w_k * prod_{k' > k} (a_{k'} + w_{k'})`. So: choose `k` with
//! probability `t_k / sum t`; factor `k` needs a successful lookup; each later factor passes with
//! probability `a_{k'} / (a_{k'} + w_{k'})` and otherwise needs a successful lookup. At large counts
//! `a >> w`, so an exceptional attempt costs about one lookup.
//!
//! # Hard reactions
//!
//! A reaction with a clipped factor (some reactant count within `h d-` of its offset) is *hard*:
//! its acceptance probability is not affine in the slot changes. An exceptional attempt choosing a
//! hard reaction *settles* the slots before it (one multinomial for the typical slots not yet
//! looked up), evaluates the acceptance exactly in the resulting configuration, and the batch
//! continues. Lookups into settled slots `1..=b` use their total: the configuration `x_b` after
//! them satisfies `sum_{j <= b} (d- + v_{j,s}) = x_{b,s} - x0_s + b d-`, which lies in
//! `[0, b (d- + d+)]`, so a lookup that lands in `1..=b` is one coin with probability
//! `(x_{b,s} - x0_s + b d-) / (b (d- + d+))`.
//!
//! # Time
//!
//! The batch's time is drawn first: attempt `N` happens after `Erlang(N, U)`; if that is not before
//! `t_end`, the attempts before `t_end` are a `Binomial(N - 1, (t_end - t) / T)` number of the
//! first `N - 1`, and only those are executed. Attempt types and outcomes are independent of the
//! attempt times, so drawing the times first does not change the law of anything else.
//!
//! # Order of application
//!
//! Settling applies the typical reactions first (in any order) and then the exceptional ones in
//! slot order. Every intermediate configuration is nonnegative: a typical reaction consuming `e`
//! copies of `s` needs `lo_s >= e`, so the at most `N - j` typical slots after slot `j` consume at
//! most `(h + 1 - j) e <= lo_s + (h - j) d-`, while `x_{j,s} >= x0_s - j d- = lo_s + (h - j) d-`.

use rand::rngs::SmallRng;
use rand::Rng;
use rand_distr::Exp1;

use super::{Simulator, Stats, Step};
use crate::profile::{self, Sec};
use crate::crn::{Crn, STACK_ORDER};
use crate::sampling::{binomial, categorical, erlang};

/// `reaction` of a known exceptional slot that executed no reaction.
const NO_REACTION: u32 = u32::MAX;

/// A slot after the settled prefix whose outcome is fixed: an exceptional attempt (with its
/// outcome), or a typical attempt whose reaction was drawn when a lookup first landed on it.
#[derive(Clone, Copy, Debug)]
struct KnownSlot {
    slot: u64,
    reaction: u32,
    exceptional: bool,
}

/// Per-batch scratch space of the multibatch step (allocated once).
#[derive(Clone, Debug)]
pub(super) struct Scratch {
    /// Configuration at the start of the batch.
    x0: Vec<u64>,
    /// Known slots after `base`, sorted by slot.
    known: Vec<KnownSlot>,
    /// Slots `1..=base` are settled: their reactions are applied to the configuration.
    base: u64,
    /// Whether some reaction is hard for the current bounds; `hard[r]` is valid only if so.
    pub(super) any_hard: bool,
    hard: Vec<bool>,
    /// Sum of `diff[r]` over the hard reactions.
    pub(super) hard_d: f64,
}

impl Scratch {
    pub(super) fn new(num_species: usize, num_reactions: usize) -> Scratch {
        Scratch {
            x0: vec![0; num_species],
            known: Vec::new(),
            base: 0,
            any_hard: false,
            hard: vec![false; num_reactions],
            hard_d: 0.0,
        }
    }
}

/// Whether the factor `max(x_s - j, 0)` equals `x_s - j` on the whole box of radius `h` around `x`
/// (that is, `x_s - h d-_s >= j`), with the box's upper corner and width representable.
#[inline]
fn factor_is_affine(crn: &Crn, x: &[u64], h: u64, s: usize, j: u64) -> bool {
    let dm = crn.max_decrease[s];
    let dp = crn.max_increase[s];
    let Some(down) = h.checked_mul(dm) else { return false };
    let Some(up) = h.checked_mul(dp) else { return false };
    if down.checked_add(up).is_none() || x[s].checked_add(up).is_none() {
        return false;
    }
    down.checked_add(j).is_some_and(|need| x[s] >= need)
}

impl Simulator {
    /// Marks the hard reactions for the bounds just computed with radius `h` (multibatch mode).
    /// Cost `O(num_species)` when no reactant count is near its box edge, which is the usual case.
    pub(super) fn classify_hard(&mut self, h: u64) {
        let _s = profile::scope(Sec::ClassifyHard);
        let crn = &self.crn;
        let x = &self.config;
        let any = (0..crn.num_species).any(|s| {
            let m = crn.max_multiplicity[s];
            m > 0 && !factor_is_affine(crn, x, h, s, m - 1)
        });
        self.mb.any_hard = any;
        self.mb.hard_d = 0.0;
        if !any {
            return;
        }
        let mut hard_d = 0.0;
        for (r, rxn) in crn.reactions.iter().enumerate() {
            let hard = rxn.factors.iter().any(|f| !factor_is_affine(crn, x, h, f.species, f.offset));
            self.mb.hard[r] = hard;
            if hard {
                hard_d += self.diff[r];
            }
        }
        self.mb.hard_d = hard_d;
    }

    /// One multibatch of `n` attempts with the bounds computed by `prepare_batch`.
    pub(super) fn run_multibatch(&mut self, n: u64, t_end: f64) -> Step {
        let l = self.bound_l;
        let d = self.bound_d;
        if !(l > 0.0) && self.is_silent() {
            return Step::Silent;
        }
        self.stats.batches += 1;
        self.stats.batch_length_sum = self.stats.batch_length_sum.saturating_add(n);
        let u = l + d;

        // Time of attempt n, and the attempts before t_end if it is not before t_end.
        let _e = profile::scope(Sec::Erlang);
        let batch_time = erlang(&mut self.rng, n, u);
        let new_time = self.time + batch_time;
        let reaches_end = !(new_time < t_end);
        let attempts = if reaches_end {
            let fraction = ((t_end - self.time) / batch_time).clamp(0.0, 1.0);
            binomial(&mut self.rng, n - 1, fraction)
        } else {
            n
        };
        drop(_e);

        self.mb.x0.copy_from_slice(&self.config);
        self.mb.known.clear();
        self.mb.base = 0;
        if d > 0.0 {
            let _s = profile::scope(Sec::SlotGaps);
            // Exceptional slots: each slot is exceptional with probability p = D / U, so the gaps
            // of typical slots are Geometric(p), sampled by inversion as in `geometric_capped` with
            // -ln(1 - p) computed once per batch.
            let p = d / u;
            let rate = if p < 1.0 { -(-p).ln_1p() } else { f64::INFINITY };
            let h = n - 1;
            let mut i = 0u64;
            while i < attempts {
                let remaining = (attempts - i) as f64; // <= 2^40, exact
                let e: f64 = if p < 1.0 { self.rng.sample(Exp1) } else { 0.0 };
                let g = (e / rate).floor();
                if !(g < remaining) {
                    break;
                }
                i += g as u64 + 1;
                self.exceptional_attempt(i, h);
            }
        }
        self.settle(attempts);
        if reaches_end {
            self.time = t_end;
            Step::ReachedEnd
        } else {
            self.time = new_time;
            Step::Progress
        }
    }

    /// The exceptional attempt in slot `i` (all earlier exceptional slots are decided).
    fn exceptional_attempt(&mut self, i: u64, h: u64) {
        self.stats.exceptional_attempts += 1;
        let r = {
            let _s = profile::scope(Sec::Exceptional);
            categorical(&mut self.rng, &self.diff, self.bound_d)
        };
        if self.mb.any_hard && self.mb.hard[r] {
            // Settle the slots before i, then decide exactly in the configuration before slot i.
            self.settle(i - 1);
            self.stats.settlements += 1;
            let _s = profile::scope(Sec::HardDecision);
            let above_lower = self.crn.propensity_difference(r, &self.config, &self.lo);
            let v: f64 = self.rng.random();
            if v * self.diff[r] < above_lower {
                self.crn.apply(r, &mut self.config, 1);
                self.stats.exceptional_reactions += 1;
                self.stats.reactions += 1;
            } else {
                self.stats.no_reaction_attempts += 1;
            }
            self.mb.base = i;
            return;
        }
        let accept = self.accept_by_lookups(r, i, h);
        if accept {
            self.stats.exceptional_reactions += 1;
            self.stats.reactions += 1;
        } else {
            self.stats.no_reaction_attempts += 1;
        }
        let reaction = if accept { r as u32 } else { NO_REACTION };
        self.mb.known.push(KnownSlot { slot: i, reaction, exceptional: true });
    }

    /// Decides whether the exceptional attempt in slot `i` for the easy reaction `r` executes `r`:
    /// returns true with probability `(a_r(x) - l_r) / (u_r - l_r)` for the configuration `x`
    /// before slot `i`.
    fn accept_by_lookups(&mut self, r: usize, i: u64, h: u64) -> bool {
        let _s = profile::scope(Sec::Lookups);
        let Simulator { crn, rng, lo, hi, lower, bound_l, config, mb, stats, .. } = self;
        let factors = &crn.reactions[r].factors;
        let order = factors.len();
        let first = if order == 1 {
            0
        } else {
            // t_k = prod_{k' < k} a_{k'} * w_k * prod_{k' > k} (a_{k'} + w_{k'}), as in the telescope.
            let mut stack = [0.0f64; STACK_ORDER];
            let mut heap = Vec::new();
            let terms: &mut [f64] = if order <= STACK_ORDER {
                &mut stack[..order]
            } else {
                heap.resize(order, 0.0);
                &mut heap
            };
            let mut suffix = 1.0f64;
            for k in (0..order).rev() {
                let f = factors[k];
                terms[k] = suffix * (hi[f.species] - lo[f.species]) as f64;
                suffix *= (hi[f.species] - f.offset) as f64;
            }
            let mut prefix = 1.0f64;
            let mut total = 0.0;
            for (k, t) in terms.iter_mut().enumerate() {
                let f = factors[k];
                *t *= prefix;
                total += *t;
                prefix *= (lo[f.species] - f.offset) as f64;
            }
            categorical(rng, terms, total)
        };
        let mut lookup = Lookup {
            crn,
            rng,
            lower,
            bound_l: *bound_l,
            config,
            x0: &mb.x0,
            known: &mut mb.known,
            base: mb.base,
            attempt: i,
            stats,
        };
        let f = factors[first];
        let w = hi[f.species] - lo[f.species];
        debug_assert!(w > 0 && w % h == 0);
        let z = lookup.rng.random_range(0..w);
        if !lookup.coin(f.species, z) {
            return false;
        }
        for f in &factors[first + 1..] {
            let a = lo[f.species] - f.offset;
            let top = hi[f.species] - f.offset;
            let z = lookup.rng.random_range(0..top);
            if z >= a && !lookup.coin(f.species, z - a) {
                return false;
            }
        }
        true
    }

    /// Applies the reactions of slots `base + 1 ..= upto` to the configuration: a multinomial for
    /// the typical slots never looked up, then the looked-up typical slots, then the exceptional
    /// slots in slot order (see the module documentation for why this order keeps every count
    /// nonnegative). Every known slot must be `<= upto`.
    fn settle(&mut self, upto: u64) {
        // Checked: a wrapped count would mean a multinomial of about 2^64 attempts.
        let unrevealed = upto
            .checked_sub(self.mb.base)
            .and_then(|slots| slots.checked_sub(self.mb.known.len() as u64))
            .expect("a multibatch has more known slots than unsettled slots; this is a bug in leapex");
        self.apply_typical(unrevealed);
        let _s = profile::scope(Sec::SettleApply);
        let Simulator { crn, config, mb, .. } = self;
        for k in mb.known.iter().filter(|k| !k.exceptional) {
            crn.apply(k.reaction as usize, config, 1);
        }
        for k in mb.known.iter().filter(|k| k.exceptional && k.reaction != NO_REACTION) {
            crn.apply(k.reaction as usize, config, 1);
        }
        mb.known.clear();
        mb.base = upto;
    }
}

/// The state a slot lookup reads (split borrows of the simulator).
struct Lookup<'a> {
    crn: &'a Crn,
    rng: &'a mut SmallRng,
    lower: &'a [f64],
    bound_l: f64,
    /// The configuration after the settled slots `1..=base`.
    config: &'a [u64],
    x0: &'a [u64],
    known: &'a mut Vec<KnownSlot>,
    base: u64,
    /// The slot of the exceptional attempt being decided.
    attempt: u64,
    stats: &'a mut Stats,
}

impl Lookup<'_> {
    /// A coin with probability `(x_s - lo_s) / (h (d- + d+))` for the configuration `x` before
    /// slot `attempt`, given `z` uniform on `[0, h (d- + d+))`: `z` encodes the slot
    /// `J = z / (d- + d+) + 1` and, independently, a uniform `z mod (d- + d+)`.
    #[inline]
    fn coin(&mut self, s: usize, z: u64) -> bool {
        self.stats.lookups += 1;
        let dm = self.crn.max_decrease[s];
        let width = dm + self.crn.max_increase[s];
        let b = self.base;
        if z < b * width {
            // A settled slot: the settled slots contribute x_{b,s} - x0_s + b d- in total, and z is
            // uniform on [0, b (d- + d+)). (x0_s >= h d- >= b d- since s's factors are affine.)
            self.stats.prefix_lookups += 1;
            return z < self.config[s] - (self.x0[s] - b * dm);
        }
        let slot = z / width + 1;
        let v = if slot >= self.attempt { 0 } else { self.slot_change(slot, s) };
        ((z % width) as i64) < dm as i64 + v
    }

    /// Net change of species `s` in the unsettled slot `slot` (before the current attempt),
    /// drawing the reaction of a typical slot the first time it is looked up.
    #[inline]
    fn slot_change(&mut self, slot: u64, s: usize) -> i64 {
        let reaction = match self.known.binary_search_by_key(&slot, |k| k.slot) {
            Ok(idx) => self.known[idx].reaction,
            Err(idx) => {
                // Not exceptional (exceptional slots before the current attempt are all known),
                // so typical: its reaction is l / L, independent of everything decided so far.
                let _s = profile::scope(Sec::Reveal);
                let r = categorical(self.rng, self.lower, self.bound_l) as u32;
                self.known.insert(idx, KnownSlot { slot, reaction: r, exceptional: false });
                self.stats.revealed_labels += 1;
                self.stats.typical_reactions += 1;
                self.stats.reactions += 1;
                r
            }
        };
        if reaction == NO_REACTION {
            0
        } else {
            self.crn.change_of(reaction as usize, s)
        }
    }
}
