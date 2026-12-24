//! Random variate generation used by the simulator.
//!
//! All samplers are exact (up to the usual f64 rounding of their parameters):
//! the geometric distribution by inversion, gamma by Marsaglia–Tsang and exponential by the
//! ziggurat, Poisson by Ahrens–Dieter (all from `rand_distr`), and binomials by BINV/BTPE ([`crate::binomial`], a copy of
//! `rand_distr`'s sampler fixed to stay accurate for huge `n`). Multinomials are sampled by
//! sequential conditional binomials.

use rand::Rng;
use rand_distr::{Distribution, Exp1, Gamma, Poisson};

/// `min(G, cap)` where `G ~ Geometric(p)` counts failures before the first success
/// (`Pr[G >= j] = (1-p)^j`), together with whether `G >= cap`.
///
/// Inversion: with `E ~ Exp(1)`, `G = floor(E / -ln(1-p))`, since
/// `Pr[E / -ln(1-p) >= j] = exp(j ln(1-p)) = (1-p)^j`. `ln_1p` keeps `-ln(1-p)` accurate for
/// tiny `p` (down to the smallest positive double), and the comparison against `cap` happens in
/// floating point before any conversion, so huge `G` cannot overflow.
#[inline]
pub fn geometric_capped<R: Rng + ?Sized>(rng: &mut R, p: f64, cap: u64) -> (u64, bool) {
    if !(p > 0.0) {
        return (cap, true); // G = infinity
    }
    if p >= 1.0 {
        return if cap == 0 { (0, true) } else { (0, false) };
    }
    let e: f64 = rng.sample(Exp1);
    let rate = -(-p).ln_1p(); // -ln(1-p) > 0
    let g = (e / rate).floor();
    if g >= cap as f64 {
        (cap, true)
    } else {
        let g = g as u64;
        if g >= cap { (cap, true) } else { (g, false) }
    }
}

/// `Exp(rate)` variate (mean `1/rate`).
#[inline]
pub fn exponential<R: Rng + ?Sized>(rng: &mut R, rate: f64) -> f64 {
    let e: f64 = rng.sample(Exp1);
    e / rate
}

/// `Gamma(shape = k, rate)` variate, i.e. the time of the `k`-th attempt when attempts form a
/// Poisson process of rate `rate` (Erlang). Sampled as `Gamma(k, 1) / rate`.
#[inline]
pub fn erlang<R: Rng + ?Sized>(rng: &mut R, k: u64, rate: f64) -> f64 {
    debug_assert!(k >= 1);
    if k == 1 {
        return exponential(rng, rate);
    }
    let g = Gamma::new(k as f64, 1.0).expect("valid gamma parameters");
    g.sample(rng) / rate
}

/// `Poisson(mean)` variate; 0 if `mean` is not positive. `mean` must be finite.
///
/// Unlike `rand_distr`'s binomial sampler, its Poisson sampler has no error growing with the mean: it
/// evaluates the log-density as `k v^2 (-1/2 + v/3 - ...)` with `v = (mean - k) / k`, which involves no
/// cancellation. The tests below check it up to a mean of `2^40`.
#[inline]
pub fn poisson<R: Rng + ?Sized>(rng: &mut R, mean: f64) -> u64 {
    if !(mean > 0.0) {
        return 0;
    }
    let k: f64 = Poisson::new(mean).expect("valid Poisson mean").sample(rng);
    k as u64
}

/// `Beta(a, b)` variate for positive integers `a`, `b`: the `a`-th smallest of `a + b - 1` independent
/// uniform variates on `[0, 1]`. Sampled as `X / (X + Y)` with `X ~ Gamma(a)`, `Y ~ Gamma(b)`.
#[inline]
pub fn beta<R: Rng + ?Sized>(rng: &mut R, a: u64, b: u64) -> f64 {
    let x = erlang(rng, a, 1.0);
    let y = erlang(rng, b, 1.0);
    x / (x + y)
}

/// `Binomial(n, p)` variate; `p` is clamped to `[0, 1]`.
#[inline]
pub fn binomial<R: Rng + ?Sized>(rng: &mut R, n: u64, p: f64) -> u64 {
    if n == 0 || !(p > 0.0) {
        return 0;
    }
    if p >= 1.0 {
        return n;
    }
    crate::binomial::sample(rng, n, p)
}

/// Index `r` drawn with probability `weights[r] / total`, where `total` must be the sum of
/// `weights` accumulated in index order (so the running sum ends exactly at `total`).
/// Only indices with positive weight can be returned.
#[inline]
pub fn categorical<R: Rng + ?Sized>(rng: &mut R, weights: &[f64], total: f64) -> usize {
    debug_assert!(total > 0.0);
    let target = rng.random::<f64>() * total;
    let mut cumulative = 0.0;
    let mut last_positive = usize::MAX;
    for (r, &w) in weights.iter().enumerate() {
        if w > 0.0 {
            cumulative += w;
            last_positive = r;
            if target < cumulative {
                return r;
            }
        }
    }
    // Only reachable if rounding made target == total; return the last positive weight.
    debug_assert!(last_positive != usize::MAX, "categorical called with no positive weight");
    last_positive
}

/// Multinomial sampling helper. For each category `r` with a positive count, calls
/// `emit(r, count)`; the counts sum to `n` and are `Multinomial(n, weights / total)`.
///
/// Small `n` uses `n` categorical draws; otherwise sequential conditional binomials
/// `S_r ~ Binomial(n_remaining, w_r / sum_{r' >= r} w_r')` with the suffix sums accumulated
/// from the end (no subtractive cancellation; the last positive category gets probability 1
/// exactly). `suffix` is scratch space of length `weights.len()`.
pub fn multinomial<R: Rng + ?Sized, F: FnMut(usize, u64)>(
    rng: &mut R,
    n: u64,
    weights: &[f64],
    total: f64,
    suffix: &mut [f64],
    small_n_threshold: u64,
    mut emit: F,
) {
    if n == 0 {
        return;
    }
    if n <= small_n_threshold {
        for _ in 0..n {
            let r = categorical(rng, weights, total);
            emit(r, 1);
        }
        return;
    }
    let m = weights.len();
    let mut acc = 0.0;
    for r in (0..m).rev() {
        acc += weights[r];
        suffix[r] = acc;
    }
    let mut remaining = n;
    for r in 0..m {
        if remaining == 0 {
            break;
        }
        let w = weights[r];
        if !(w > 0.0) {
            continue;
        }
        let p = w / suffix[r];
        let s = binomial(rng, remaining, p);
        if s > 0 {
            emit(r, s);
            remaining -= s;
        }
    }
    debug_assert_eq!(remaining, 0, "multinomial did not allocate every trial");
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::SmallRng;
    use rand::SeedableRng;

    #[test]
    fn geometric_mean_matches() {
        let mut rng = SmallRng::seed_from_u64(7);
        for &p in &[0.5, 0.1, 0.01, 1e-3] {
            let n = 200_000;
            let mut sum = 0.0;
            for _ in 0..n {
                let (g, capped) = geometric_capped(&mut rng, p, u64::MAX);
                assert!(!capped);
                sum += g as f64;
            }
            let mean = sum / n as f64;
            let expected = (1.0 - p) / p;
            let sd = ((1.0 - p) / (p * p)).sqrt() / (n as f64).sqrt();
            assert!((mean - expected).abs() < 5.0 * sd, "p={p}: mean {mean} vs {expected}");
        }
    }

    #[test]
    fn geometric_cap_probability() {
        // Pr[G >= N] = (1-p)^N
        let mut rng = SmallRng::seed_from_u64(9);
        let (p, cap, n) = (0.02, 30u64, 200_000);
        let mut capped = 0;
        for _ in 0..n {
            if geometric_capped(&mut rng, p, cap).1 {
                capped += 1;
            }
        }
        let expected = (1.0f64 - p).powi(cap as i32);
        let frac = capped as f64 / n as f64;
        let sd = (expected * (1.0 - expected) / n as f64).sqrt();
        assert!((frac - expected).abs() < 5.0 * sd, "{frac} vs {expected}");
    }

    #[test]
    fn geometric_edge_cases() {
        let mut rng = SmallRng::seed_from_u64(1);
        assert_eq!(geometric_capped(&mut rng, 0.0, 10), (10, true));
        assert_eq!(geometric_capped(&mut rng, 1.0, 10), (0, false));
        assert_eq!(geometric_capped(&mut rng, 1.0, 0), (0, true));
        assert_eq!(geometric_capped(&mut rng, 1e-300, 1 << 40), (1 << 40, true));
        // tiny p: G is huge, so capped with overwhelming probability
        for _ in 0..100 {
            assert!(geometric_capped(&mut rng, 1e-18, 1_000_000).1);
        }
    }

    #[test]
    fn erlang_mean_and_variance() {
        let mut rng = SmallRng::seed_from_u64(3);
        for &(k, rate) in &[(1u64, 2.0), (5, 0.5), (1000, 10.0)] {
            let n = 100_000;
            let xs: Vec<f64> = (0..n).map(|_| erlang(&mut rng, k, rate)).collect();
            let mean = xs.iter().sum::<f64>() / n as f64;
            let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n as f64 - 1.0);
            let em = k as f64 / rate;
            let ev = k as f64 / (rate * rate);
            assert!((mean - em).abs() < 5.0 * (ev / n as f64).sqrt(), "k={k}: mean {mean} vs {em}");
            assert!((var / ev - 1.0).abs() < 0.05, "k={k}: var {var} vs {ev}");
        }
    }

    /// Chi-square test against the exact pmf, computed outward from the mode by its recurrence. Covers
    /// `rand_distr`'s two methods (it switches at mean 12).
    #[test]
    fn poisson_matches_exact_pmf() {
        let mut rng = SmallRng::seed_from_u64(31);
        for &mean in &[0.05f64, 1.0, 5.0, 11.9, 12.0, 15.0, 40.0, 300.0, 1e4, 1e6] {
            let mode = mean.floor() as usize;
            let radius = (12.0 * mean.sqrt()) as usize + 30;
            let first = mode.saturating_sub(radius);
            let mut pmf = vec![0.0; mode + radius - first + 1];
            pmf[mode - first] = 1.0;
            for k in mode + 1..=mode + radius {
                pmf[k - first] = pmf[k - 1 - first] * mean / k as f64;
            }
            for k in (first..mode).rev() {
                pmf[k - first] = pmf[k + 1 - first] * (k + 1) as f64 / mean;
            }
            let total: f64 = pmf.iter().sum();
            let trials = 1_000_000;
            let mut counts = vec![0u64; pmf.len()];
            for _ in 0..trials {
                counts[poisson(&mut rng, mean) as usize - first] += 1;
            }
            // consecutive outcomes are pooled until each bin expects at least 50 samples
            let (mut stat, mut bins, mut obs, mut exp) = (0.0, 0, 0.0, 0.0);
            let mut left = trials as f64;
            for (&c, &p) in counts.iter().zip(&pmf) {
                obs += c as f64;
                exp += p / total * trials as f64;
                if exp >= 50.0 && left - exp >= 50.0 {
                    stat += (obs - exp) * (obs - exp) / exp;
                    bins += 1;
                    left -= exp;
                    (obs, exp) = (0.0, 0.0);
                }
            }
            stat += (obs - exp) * (obs - exp) / exp;
            let df = bins as f64;
            assert!(stat < df + 6.0 * (2.0 * df).sqrt() + 10.0, "mean {mean}: chi2 {stat}, df {df}");
        }
    }

    #[test]
    fn poisson_moments_up_to_the_largest_mean() {
        let mut rng = SmallRng::seed_from_u64(32);
        for &mean in &[1e8f64, 1e10, (1u64 << 40) as f64] {
            let trials = 1_000_000;
            let (mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0);
            for _ in 0..trials {
                let z = (poisson(&mut rng, mean) as f64 - mean) / mean.sqrt();
                s1 += z;
                s2 += z * z;
                s3 += z * z * z;
            }
            let t = trials as f64;
            // for a standard normal, z, z^2 and z^3 have variances 1, 2 and 15; the skewness is tiny here
            assert!((s1 / t).abs() < 5.0 / t.sqrt(), "mean {mean}: {}", s1 / t);
            assert!((s2 / t - 1.0).abs() < 5.0 * (2.0 / t).sqrt(), "mean {mean}: second moment {}", s2 / t);
            assert!((s3 / t).abs() < 5.0 * (15.0 / t).sqrt(), "mean {mean}: third moment {}", s3 / t);
        }
    }

    #[test]
    fn poisson_edge_cases() {
        let mut rng = SmallRng::seed_from_u64(33);
        assert_eq!(poisson(&mut rng, 0.0), 0);
        assert_eq!(poisson(&mut rng, 5e-324), 0);
    }

    #[test]
    fn beta_mean_and_variance() {
        let mut rng = SmallRng::seed_from_u64(34);
        for &(a, b) in &[(1u64, 1u64), (3, 1), (1, 4), (50, 7), (1_000_000, 300)] {
            let n = 200_000;
            let xs: Vec<f64> = (0..n).map(|_| beta(&mut rng, a, b)).collect();
            let mean = xs.iter().sum::<f64>() / n as f64;
            let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n as f64 - 1.0);
            let (a, b) = (a as f64, b as f64);
            let em = a / (a + b);
            let ev = a * b / ((a + b) * (a + b) * (a + b + 1.0));
            assert!(xs.iter().all(|x| (0.0..=1.0).contains(x)));
            assert!((mean - em).abs() < 5.0 * (ev / n as f64).sqrt(), "a={a} b={b}: mean {mean} vs {em}");
            assert!((var / ev - 1.0).abs() < 0.03, "a={a} b={b}: var {var} vs {ev}");
        }
    }

    #[test]
    fn categorical_frequencies() {
        let mut rng = SmallRng::seed_from_u64(5);
        let w = [0.0, 1.0, 0.0, 3.0, 6.0];
        let total: f64 = w.iter().sum();
        let mut counts = [0u64; 5];
        let n = 200_000;
        for _ in 0..n {
            counts[categorical(&mut rng, &w, total)] += 1;
        }
        assert_eq!(counts[0], 0);
        assert_eq!(counts[2], 0);
        for r in [1, 3, 4] {
            let p = w[r] / total;
            let sd = (p * (1.0 - p) / n as f64).sqrt();
            assert!((counts[r] as f64 / n as f64 - p).abs() < 5.0 * sd);
        }
    }

    #[test]
    fn multinomial_moments_both_methods() {
        let mut rng = SmallRng::seed_from_u64(11);
        let w = [0.5, 0.0, 2.0, 1.5, 0.0];
        let total: f64 = w.iter().sum();
        let mut suffix = [0.0; 5];
        for &(n, threshold) in &[(10u64, 100u64), (10, 0), (5000, 0)] {
            let trials = 20_000;
            let mut sums = [0.0f64; 5];
            for _ in 0..trials {
                let mut got = [0u64; 5];
                multinomial(&mut rng, n, &w, total, &mut suffix, threshold, |r, c| got[r] += c);
                assert_eq!(got.iter().sum::<u64>(), n);
                assert_eq!(got[1] + got[4], 0);
                for r in 0..5 {
                    sums[r] += got[r] as f64;
                }
            }
            for r in [0, 2, 3] {
                let p = w[r] / total;
                let mean = sums[r] / trials as f64;
                let sd = (n as f64 * p * (1.0 - p) / trials as f64).sqrt();
                assert!((mean - n as f64 * p).abs() < 5.0 * sd, "n={n} r={r}: {mean}");
            }
        }
    }
}
