//! Representation of a chemical reaction network, its propensities, and propensity bounds.
//!
//! Propensities use the falling-factorial mass-action convention (the same as batss and rebop):
//! `a_r(x) = c_r * prod_s x_s (x_s - 1) ... (x_s - m_{r,s} + 1)`, where `c_r` is the rate constant
//! already divided by `volume^(order - 1)` on the Python side.
//!
//! Every propensity is stored as a product of *linear factors*, one per reactant copy: the `j`-th
//! copy of species `s` contributes `max(x_s - j, 0)`. For integer counts the product of these
//! clamped factors is exactly the falling factorial (if `x_s < m_{r,s}` one factor is exactly 0),
//! and each factor is nonnegative and nondecreasing in `x_s`. That monotonicity is what makes the
//! box bounds of [`Crn::compute_bounds`] valid, and the factor structure is what lets
//! [`Crn::propensity_difference`] compute `a_r(x) - a_r(y)` without subtractive cancellation.

use std::collections::BTreeMap;

/// One linear factor `max(x[species] - offset, 0)` of a propensity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Factor {
    pub species: usize,
    pub offset: u64,
}

impl Factor {
    #[inline(always)]
    pub fn value(&self, x: &[u64]) -> u64 {
        x[self.species].saturating_sub(self.offset)
    }
}

/// A single irreversible reaction.
#[derive(Clone, Debug)]
pub struct Reaction {
    /// Linear factors of the propensity, one per reactant copy (grouped by species).
    pub factors: Vec<Factor>,
    /// Net change of the configuration when the reaction fires: `(species, delta)` pairs with
    /// `delta != 0`, sorted by species.
    pub change: Vec<(usize, i64)>,
    /// Rate constant `c_r` in the propensity (already divided by `volume^(order-1)`).
    pub rate: f64,
}

impl Reaction {
    pub fn order(&self) -> usize {
        self.factors.len()
    }
}

/// A CRN: species are `0..num_species`, reactions are indexed `0..reactions.len()`.
#[derive(Clone, Debug)]
pub struct Crn {
    pub num_species: usize,
    pub reactions: Vec<Reaction>,
    /// `max_decrease[s]` = largest net decrease of species `s` caused by any single reaction.
    pub max_decrease: Vec<u64>,
    /// `max_increase[s]` = largest net increase of species `s` caused by any single reaction.
    pub max_increase: Vec<u64>,
    /// `max_multiplicity[s]` = largest multiplicity of species `s` among the reactants of any
    /// reaction (0 if `s` is no reactant), so the factors of `s` have offsets `< max_multiplicity[s]`.
    pub max_multiplicity: Vec<u64>,
}

/// Reaction description as received from Python: reactant species indices (with repetition),
/// product species indices (with repetition), and rate constant `c_r`.
pub type ReactionSpec = (Vec<usize>, Vec<usize>, f64);

/// Factor arrays up to this order live on the stack in [`Crn::propensity_difference`].
pub(crate) const STACK_ORDER: usize = 16;

impl Crn {
    pub fn new(num_species: usize, specs: &[ReactionSpec]) -> Result<Crn, String> {
        let mut reactions = Vec::with_capacity(specs.len());
        for (idx, (reactants, products, rate)) in specs.iter().enumerate() {
            if !(rate.is_finite() && *rate >= 0.0) {
                return Err(format!("reaction {idx}: rate constant must be finite and nonnegative, got {rate}"));
            }
            let mut multiplicity: BTreeMap<usize, u64> = BTreeMap::new();
            let mut net: BTreeMap<usize, i64> = BTreeMap::new();
            for &s in reactants {
                if s >= num_species {
                    return Err(format!("reaction {idx}: reactant species index {s} out of range"));
                }
                *multiplicity.entry(s).or_insert(0) += 1;
                *net.entry(s).or_insert(0) -= 1;
            }
            for &s in products {
                if s >= num_species {
                    return Err(format!("reaction {idx}: product species index {s} out of range"));
                }
                *net.entry(s).or_insert(0) += 1;
            }
            let mut factors = Vec::new();
            for (&s, &m) in &multiplicity {
                for j in 0..m {
                    factors.push(Factor { species: s, offset: j });
                }
            }
            let change: Vec<(usize, i64)> = net.into_iter().filter(|&(_, d)| d != 0).collect();
            reactions.push(Reaction { factors, change, rate: *rate });
        }
        let mut max_decrease = vec![0u64; num_species];
        let mut max_increase = vec![0u64; num_species];
        let mut max_multiplicity = vec![0u64; num_species];
        for rxn in &reactions {
            for &(s, d) in &rxn.change {
                if d < 0 {
                    max_decrease[s] = max_decrease[s].max(d.unsigned_abs());
                } else {
                    max_increase[s] = max_increase[s].max(d as u64);
                }
            }
            for f in &rxn.factors {
                max_multiplicity[f.species] = max_multiplicity[f.species].max(f.offset + 1);
            }
        }
        Ok(Crn { num_species, reactions, max_decrease, max_increase, max_multiplicity })
    }

    pub fn num_reactions(&self) -> usize {
        self.reactions.len()
    }

    /// Propensity of reaction `r` in configuration `x`. The factors are multiplied in a fixed
    /// order, and rounding is monotone, so this is monotone in `x` even in floating point.
    #[inline]
    pub fn propensity(&self, r: usize, x: &[u64]) -> f64 {
        let rxn = &self.reactions[r];
        let mut p = rxn.rate;
        for f in &rxn.factors {
            p *= f.value(x) as f64;
        }
        p
    }

    /// Writes every propensity into `out` and returns their sum (accumulated in index order).
    pub fn propensities(&self, x: &[u64], out: &mut [f64]) -> f64 {
        let mut total = 0.0;
        for (r, slot) in out.iter_mut().enumerate().take(self.reactions.len()) {
            let p = self.propensity(r, x);
            *slot = p;
            total += p;
        }
        total
    }

    pub fn total_propensity(&self, x: &[u64]) -> f64 {
        (0..self.reactions.len()).map(|r| self.propensity(r, x)).sum()
    }

    /// `a_r(xa) - a_r(xb)` for configurations with `xa >= xb` on every reactant species of `r`,
    /// computed without subtractive cancellation by the telescoping identity
    ///
    /// `prod_i a_i - prod_i b_i = sum_i (prod_{j<i} b_j) (a_i - b_i) (prod_{j>i} a_j)`,
    ///
    /// where `a_i >= b_i >= 0` are the linear factors at `xa` and `xb`. Each `a_i - b_i` is an exact
    /// integer difference and every term is nonnegative, so the result is accurate to a few ulps
    /// relative to itself, is never negative, and is exactly zero when `xa` and `xb` agree on the
    /// reactant species. Rounding is monotone, so if `xb <= xc <= xa` coordinatewise then the
    /// computed differences satisfy `diff(xc, xb) <= diff(xa, xb)` exactly.
    pub fn propensity_difference(&self, r: usize, xa: &[u64], xb: &[u64]) -> f64 {
        let rxn = &self.reactions[r];
        let o = rxn.factors.len();
        if o == 0 {
            return 0.0;
        }
        if o <= STACK_ORDER {
            let mut suffix = [1.0f64; STACK_ORDER + 1];
            Self::telescope(rxn, xa, xb, &mut suffix[..=o])
        } else {
            let mut suffix = vec![1.0f64; o + 1];
            Self::telescope(rxn, xa, xb, &mut suffix)
        }
    }

    #[inline]
    fn telescope(rxn: &Reaction, xa: &[u64], xb: &[u64], suffix: &mut [f64]) -> f64 {
        let o = rxn.factors.len();
        // suffix[i] = prod_{j >= i} a_j, suffix[o] = 1
        suffix[o] = 1.0;
        for i in (0..o).rev() {
            suffix[i] = suffix[i + 1] * rxn.factors[i].value(xa) as f64;
        }
        let mut prefix_b = rxn.rate; // rate * prod_{j < i} b_j
        let mut total = 0.0;
        for i in 0..o {
            let f = rxn.factors[i];
            let a_i = f.value(xa);
            let b_i = f.value(xb);
            debug_assert!(a_i >= b_i, "propensity_difference requires xa >= xb on reactant species");
            let d = a_i.saturating_sub(b_i);
            if d != 0 {
                total += prefix_b * (d as f64) * suffix[i + 1];
            }
            prefix_b *= b_i as f64;
        }
        total
    }

    /// The box `[lo, hi]` of configurations reachable from `x` by at most `h` reactions:
    /// `lo_s = max(0, x_s - h * max_decrease_s)`, `hi_s = x_s + h * max_increase_s` (saturating).
    pub fn reachable_box(&self, x: &[u64], h: u64, lo: &mut [u64], hi: &mut [u64]) {
        for s in 0..self.num_species {
            lo[s] = x[s].saturating_sub(h.saturating_mul(self.max_decrease[s]));
            hi[s] = x[s].saturating_add(h.saturating_mul(self.max_increase[s]));
        }
    }

    /// Computes the batch bounds for `h = N - 1`: fills `lo`/`hi` with the reachable box, `lower[r]`
    /// with `l_r = a_r(lo)` and `diff[r]` with `u_r - l_r = a_r(hi) - a_r(lo)`, and returns
    /// `(L, D) = (sum_r l_r, sum_r diff_r)`, both accumulated in index order.
    pub fn compute_bounds(
        &self,
        x: &[u64],
        h: u64,
        lo: &mut [u64],
        hi: &mut [u64],
        lower: &mut [f64],
        diff: &mut [f64],
    ) -> (f64, f64) {
        let mut total_l = 0.0;
        let mut total_d = 0.0;
        if h == 0 {
            lo.copy_from_slice(x);
            hi.copy_from_slice(x);
            for r in 0..self.reactions.len() {
                let l = self.propensity(r, x);
                lower[r] = l;
                diff[r] = 0.0;
                total_l += l;
            }
            return (total_l, total_d);
        }
        self.reachable_box(x, h, lo, hi);
        for r in 0..self.reactions.len() {
            let l = self.propensity(r, lo);
            let du = self.propensity_difference(r, hi, lo);
            lower[r] = l;
            diff[r] = du;
            total_l += l;
            total_d += du;
        }
        (total_l, total_d)
    }

    /// Net change of species `s` when reaction `r` fires once.
    #[inline]
    pub fn change_of(&self, r: usize, s: usize) -> i64 {
        for &(sp, d) in &self.reactions[r].change {
            if sp == s {
                return d;
            }
        }
        0
    }

    /// Applies reaction `r` `times` times to `x`. Panics (instead of wrapping) if a count would
    /// become negative or overflow, which would indicate a bug: the algorithm only ever applies
    /// reactions whose net effect keeps every count nonnegative.
    #[inline]
    pub fn apply(&self, r: usize, x: &mut [u64], times: u64) {
        if times == 0 {
            return;
        }
        for &(s, d) in &self.reactions[r].change {
            let delta = (d as i128) * (times as i128);
            let new = x[s] as i128 + delta;
            assert!(
                (0..=(u64::MAX as i128)).contains(&new),
                "count of species {s} would become {new} after applying reaction {r} {times} times; \
                 this is a bug in leapex"
            );
            x[s] = new as u64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn falling(x: u64, m: u64) -> f64 {
        (0..m).map(|j| x.saturating_sub(j) as f64).product()
    }

    fn crn_examples() -> Crn {
        // species: 0=A, 1=B, 2=C
        let specs: Vec<ReactionSpec> = vec![
            (vec![0], vec![1], 1.5),               // A -> B
            (vec![0, 0], vec![2], 0.25),           // 2A -> C
            (vec![0, 1], vec![1, 1], 2.0),         // A + B -> 2B
            (vec![], vec![0], 3.0),                // 0 -> A
            (vec![0, 0, 0, 1], vec![0, 1], 1e-3),  // 3A + B -> A + B
            (vec![2], vec![2], 7.0),               // C -> C (no net change)
        ];
        Crn::new(3, &specs).unwrap()
    }

    fn assert_close(a: f64, b: f64) {
        assert!((a - b).abs() <= 1e-14 * b.abs(), "{a} vs {b}");
    }

    #[test]
    fn propensities_are_falling_factorials() {
        let crn = crn_examples();
        let x = [7u64, 3, 2];
        assert_close(crn.propensity(0, &x), 1.5 * 7.0);
        assert_close(crn.propensity(1, &x), 0.25 * falling(7, 2));
        assert_close(crn.propensity(2, &x), 2.0 * 7.0 * 3.0);
        assert_close(crn.propensity(3, &x), 3.0);
        assert_close(crn.propensity(4, &x), 1e-3 * falling(7, 3) * 3.0);
        assert_close(crn.propensity(5, &x), 7.0 * 2.0);
        // too few molecules: exactly zero
        assert_eq!(crn.propensity(1, &[1, 0, 0]), 0.0);
        assert_eq!(crn.propensity(4, &[2, 5, 0]), 0.0);
        assert_close(crn.propensity(4, &[3, 5, 0]), 1e-3 * 6.0 * 5.0);
    }

    #[test]
    fn changes_and_max_changes() {
        let crn = crn_examples();
        assert_eq!(crn.reactions[0].change, vec![(0, -1), (1, 1)]);
        assert_eq!(crn.reactions[1].change, vec![(0, -2), (2, 1)]);
        assert_eq!(crn.reactions[2].change, vec![(0, -1), (1, 1)]);
        assert_eq!(crn.reactions[3].change, vec![(0, 1)]);
        assert_eq!(crn.reactions[4].change, vec![(0, -2)]);
        assert!(crn.reactions[5].change.is_empty());
        assert_eq!(crn.max_decrease, vec![2, 0, 0]);
        assert_eq!(crn.max_increase, vec![1, 1, 1]);
        assert_eq!(crn.max_multiplicity, vec![3, 1, 1]);
    }

    #[test]
    fn telescoped_difference_matches_direct_difference() {
        let crn = crn_examples();
        let pairs: Vec<([u64; 3], [u64; 3])> = vec![
            ([10, 5, 3], [10, 5, 3]),
            ([10, 5, 3], [8, 5, 3]),
            ([10, 5, 3], [0, 0, 0]),
            ([3, 1, 1], [2, 0, 0]),
            ([1000, 999, 5], [990, 990, 5]),
        ];
        for (xa, xb) in pairs {
            for r in 0..crn.num_reactions() {
                let direct = crn.propensity(r, &xa) - crn.propensity(r, &xb);
                let tele = crn.propensity_difference(r, &xa, &xb);
                assert!(tele >= 0.0);
                assert!((tele - direct).abs() <= 1e-12 * direct.abs().max(1.0), "r={r} {tele} vs {direct}");
                if xa == xb {
                    assert_eq!(tele, 0.0);
                }
            }
        }
    }

    #[test]
    fn telescoped_difference_has_no_cancellation_at_huge_counts() {
        // 2X + Y with X, Y ~ 1e15: the products are ~1e45, the difference ~1e30.
        let crn = Crn::new(2, &[(vec![0, 0, 1], vec![0, 0, 0], 1.0)]).unwrap();
        let xb = [1_000_000_000_000_000u64, 3_000_000_000_000_000];
        let xa = [xb[0] + 1, xb[1]];
        // exact: (x+1)x y - x(x-1) y = 2 x y
        let exact = 2.0 * (xb[0] as f64) * (xb[1] as f64);
        let tele = crn.propensity_difference(0, &xa, &xb);
        assert!(((tele - exact) / exact).abs() < 1e-14, "{tele} vs {exact}");
        // the naive difference of rounded products is garbage at this scale
        let naive = crn.propensity(0, &xa) - crn.propensity(0, &xb);
        assert!(((naive - exact) / exact).abs() > 1e-3);
    }

    #[test]
    fn bounds_hold_on_random_walks() {
        use rand::rngs::SmallRng;
        use rand::{Rng, SeedableRng};
        let crn = crn_examples();
        let mut rng = SmallRng::seed_from_u64(1);
        let m = crn.num_reactions();
        let (mut lo, mut hi) = (vec![0; 3], vec![0; 3]);
        let (mut lower, mut diff) = (vec![0.0; m], vec![0.0; m]);
        for trial in 0..2000 {
            let x0 = [rng.random_range(0..40u64), rng.random_range(0..40u64), rng.random_range(0..40u64)];
            let n = rng.random_range(1..12u64);
            let (total_l, total_d) = crn.compute_bounds(&x0, n - 1, &mut lo, &mut hi, &mut lower, &mut diff);
            assert!(total_l >= 0.0 && total_d >= 0.0);
            // random walk of up to n-1 applicable reactions
            let mut x = x0;
            for step in 0..n {
                for r in 0..m {
                    let a = crn.propensity(r, &x);
                    assert!(lower[r] <= a, "trial {trial} step {step} r {r}: l={} > a={a}", lower[r]);
                    let above = crn.propensity_difference(r, &x, &lo);
                    assert!(above <= diff[r], "trial {trial} step {step} r {r}: a-l={above} > u-l={}", diff[r]);
                }
                if step == n - 1 {
                    break;
                }
                let applicable: Vec<usize> = (0..m).filter(|&r| crn.propensity(r, &x) > 0.0).collect();
                if applicable.is_empty() {
                    break;
                }
                let r = applicable[rng.random_range(0..applicable.len())];
                crn.apply(r, &mut x, 1);
            }
        }
    }

    #[test]
    fn rejects_bad_input() {
        assert!(Crn::new(2, &[(vec![2], vec![0], 1.0)]).is_err());
        assert!(Crn::new(2, &[(vec![0], vec![5], 1.0)]).is_err());
        assert!(Crn::new(2, &[(vec![0], vec![1], -1.0)]).is_err());
        assert!(Crn::new(2, &[(vec![0], vec![1], f64::NAN)]).is_err());
    }

    #[test]
    #[should_panic(expected = "bug in leapex")]
    fn apply_panics_instead_of_wrapping() {
        let crn = Crn::new(1, &[(vec![0], vec![], 1.0)]).unwrap();
        let mut x = [2u64];
        crn.apply(0, &mut x, 3);
    }
}
