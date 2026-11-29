//! Binomial random variates, accurate for very large `n`.
//!
//! This is the BINV / BTPE sampler of `rand_distr` 0.5.1 (Kachitvichyanukul & Schmeiser, "Binomial
//! random variate generation", CACM 1988), vendored with changes that keep the per-variate error at
//! the level of f64 rounding of the parameters for large `n`. The upstream code loses accuracy
//! roughly in proportion to `n * 2^-54`, e.g. about `1e-4` in total variation at `n = 2^40`, which
//! leapex can reach when every propensity is constant (then only `L_max = 2^40` limits the batch
//! length). BTPE works with absolute f64 positions near the mode `m ~ n p`, so it needs
//! `n p < 2^52` (beyond that, candidates can no longer represent every integer), and integer
//! conversions need `n < 2^62`; leapex's binomials have `n <= 2^40`. All changes are plain f64; no
//! extended precision is needed:
//!
//! 1. BINV: `P(X = 0) = (1-p)^n` is computed as `exp(n * ln_1p(-p))` instead of `q.powf(n)` with
//!    `q = 1 - p` already rounded (whose relative error is amplified by `n`). This also makes the
//!    upstream Poisson fallback for `p` so small that `1 - p` rounds to 1 unnecessary.
//! 2. BTPE step 5.3: `ln(f1 / x1)` and `ln(z / w)` are logarithms of ratios close to 1 that are then
//!    multiplied by about `n`. Since `f1 - x1 = m - y` and `z - w = y - m` are exact integers, they are
//!    computed as `ln_1p((m - y) / x1)` and `ln_1p((y - m) / w)`.
//! 3. BTPE region 4: the candidate `x_r - ln(v) / lambda_r` is checked in floating point before being
//!    converted to an integer (upstream panics when the uniform `v` is exactly 0).
//! 4. BTPE region 3: a left-tail candidate below 0 is rejected, as the reference algorithm's floor
//!    does; upstream truncates candidates in `(-1, 0)` to 0, which roughly doubles `P(X = 0)` just
//!    above `n p = 10`.
//!
//! Original code: Copyright 2018 Developers of the Rand project; Copyright 2016-2017 The Rust Project
//! Developers. Licensed under the Apache License, Version 2.0 or the MIT license, at your option.

use std::cmp::Ordering;

use rand::Rng;

/// Samples `Binomial(n, p)`, for `n < 2^62` with `n * min(p, 1-p) < 2^52`. `p` outside `(0, 1)` is
/// clamped (giving `0` or `n`).
#[inline]
pub fn sample<R: Rng + ?Sized>(rng: &mut R, n: u64, p: f64) -> u64 {
    if n == 0 || !(p > 0.0) {
        return 0;
    }
    if p >= 1.0 {
        return n;
    }
    // The distribution is symmetric under p -> 1 - p, which is exact in f64 for p in [0.5, 1].
    let flipped = p > 0.5;
    let p = if flipped { 1.0 - p } else { p };
    let y = if (n as f64) * p < BINV_THRESHOLD { binv(rng, n, p) } else { btpe(rng, n, p) };
    if flipped {
        n - y
    } else {
        y
    }
}

/// For `n * p` below this, the inversion algorithm BINV is used; otherwise BTPE. The paper suggests
/// 10, Ranlib uses 30, and GSL uses 14.
const BINV_THRESHOLD: f64 = 10.0;

/// Inversion (BINV), for `n * p < 10`, `p <= 1/2`.
fn binv<R: Rng + ?Sized>(rng: &mut R, n: u64, p: f64) -> u64 {
    // It is possible for the search to wander far into the tail; restart beyond this point. When
    // n p < 10 the variance is below 10, so a value above 110 is more than 31 standard deviations out.
    const BINV_MAX_X: u64 = 110;
    let q = 1.0 - p;
    let s = p / q;
    let a = (n as f64 + 1.0) * s;
    // (1 - p)^n without amplifying the rounding error of 1 - p by n
    let r0 = ((n as f64) * (-p).ln_1p()).exp();
    'outer: loop {
        let mut r = r0;
        let mut u: f64 = rng.random();
        let mut x = 0u64;
        while u > r {
            u -= r;
            x += 1;
            if x > BINV_MAX_X || x > n {
                continue 'outer;
            }
            r *= a / (x as f64) - s;
        }
        return x;
    }
}

/// Convert a finite `f64` of magnitude below `2^52` to `i64` (callers guarantee the range).
#[inline]
fn to_i64(x: f64) -> i64 {
    debug_assert!(x < 9.2e18 && x > -9.2e18, "{x} out of i64 range");
    x as i64
}

/// BTPE (triangle, parallelograms, exponential tails), for `n * p >= 10`, `p <= 1/2`.
#[allow(clippy::many_single_char_names)]
fn btpe<R: Rng + ?Sized>(rng: &mut R, n_int: u64, p: f64) -> u64 {
    // Threshold for using the squeeze algorithm. Ranlib and GSL use 20.
    const SQUEEZE_THRESHOLD: i64 = 20;

    // Step 0: constants as functions of n and p.
    debug_assert!(n_int < 1 << 62, "BTPE needs n < 2^62, got {n_int}");
    let n = n_int as f64;
    let q = 1.0 - p;
    let np = n * p;
    debug_assert!(np < 4.5e15, "BTPE needs n p < 2^52, got {np}");
    let npq = np * q;
    let f_m = np + p;
    let m = to_i64(f_m);
    // radius of the triangle region (its height is 1, so this is also its area)
    let p1 = (2.195 * npq.sqrt() - 4.6 * q).floor() + 0.5;
    let x_m = (m as f64) + 0.5; // tip of the triangle
    let x_l = x_m - p1; // left edge of the triangle
    let x_r = x_m + p1; // right edge of the triangle
    let c = 0.134 + 20.5 / (15.3 + (m as f64));
    let p2 = p1 * (1.0 + 2.0 * c); // p1 + area of the parallelograms

    fn lambda(a: f64) -> f64 {
        a * (1.0 + 0.5 * a)
    }
    let lambda_l = lambda((f_m - x_l) / (f_m - x_l * p));
    let lambda_r = lambda((x_r - f_m) / (x_r * q));
    let p3 = p2 + c / lambda_l;
    let p4 = p3 + c / lambda_r;

    let mut y: i64;
    loop {
        // Step 1: choose the region; region 1 is a triangle.
        let u = rng.random::<f64>() * p4;
        let mut v: f64 = rng.random();
        if !(u > p1) {
            y = to_i64(x_m - p1 * v + u);
            break;
        }

        if !(u > p2) {
            // Step 2: region 2, parallelograms.
            let x = x_l + (u - p1) / c;
            v = v * c + 1.0 - (x - x_m).abs() / p1;
            if v > 1.0 || x < 0.0 {
                continue;
            }
            y = to_i64(x);
        } else if !(u > p3) {
            // Step 3: region 3, left exponential tail.
            let x = x_l + v.ln() / lambda_l;
            if !(x >= 0.0) {
                continue;
            }
            y = to_i64(x);
            v *= (u - p2) * lambda_l;
        } else {
            // Step 4: region 4, right exponential tail. (Checked in floating point first: v can be 0.)
            let x = x_r - v.ln() / lambda_r;
            if !(x < n + 1.0) {
                continue;
            }
            y = to_i64(x);
            if y > n_int as i64 {
                continue;
            }
            v *= (u - p3) * lambda_r;
        }

        // Step 5: acceptance/rejection comparison.
        // Step 5.0: choose how to evaluate f(y).
        let k = (y - m).abs();
        if !(k > SQUEEZE_THRESHOLD && (k as f64) < 0.5 * npq - 1.0) {
            // Step 5.1: evaluate f(y) by the recurrence from the mode.
            let s = p / q;
            let a = s * (n + 1.0);
            let mut f = 1.0;
            match m.cmp(&y) {
                Ordering::Less => {
                    let mut i = m;
                    loop {
                        i += 1;
                        f *= a / (i as f64) - s;
                        if i == y {
                            break;
                        }
                    }
                }
                Ordering::Greater => {
                    let mut i = y;
                    loop {
                        i += 1;
                        f /= a / (i as f64) - s;
                        if i == m {
                            break;
                        }
                    }
                }
                Ordering::Equal => {}
            }
            if v > f {
                continue;
            }
            break;
        }

        // Step 5.2: squeeze ln(v) between bounds on ln(f(y)).
        let kf = k as f64;
        let rho = (kf / npq) * ((kf * (kf / 3.0 + 0.625) + 1.0 / 6.0) / npq + 0.5);
        let t = -0.5 * kf * kf / npq;
        let alpha = v.ln();
        if alpha < t - rho {
            break;
        }
        if alpha > t + rho {
            continue;
        }

        // Step 5.3: final test against ln f(y) by Stirling's formula.
        let x1 = (y + 1) as f64;
        let f1 = (m + 1) as f64;
        let z = (n_int as i64 + 1 - m) as f64;
        let w = (n_int as i64 - y + 1) as f64;

        fn stirling(a: f64) -> f64 {
            let a2 = a * a;
            (13860. - (462. - (132. - (99. - 140. / a2) / a2) / a2) / a2) / a / 166320.
        }

        // ln(f1 / x1) = ln_1p((m - y) / x1) and ln(z / w) = ln_1p((y - m) / w): the numerators are
        // exact integers, so these avoid the cancellation of taking logs of ratios near 1, whose
        // rounding errors the factors x_m and n - m + 1/2 (about n) would otherwise amplify.
        let ln_f1_x1 = (((m - y) as f64) / x1).ln_1p();
        let ln_z_w = (((y - m) as f64) / w).ln_1p();
        if alpha
            > x_m * ln_f1_x1
                + (n - (m as f64) + 0.5) * ln_z_w
                + ((y - m) as f64) * (w * p / (x1 * q)).ln()
                // The signs follow the GSL implementation, which differ from the reference;
                // according to the GSL authors they were verified by one of the algorithm's designers.
                + stirling(f1)
                + stirling(z)
                - stirling(x1)
                - stirling(w)
        {
            continue;
        }
        break;
    }
    debug_assert!(y >= 0 && (y as u64) <= n_int);
    y as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::SmallRng;
    use rand::SeedableRng;

    /// log of the binomial pmf, via lgamma-free summation for moderate n.
    fn pmf(n: u64, p: f64) -> Vec<f64> {
        let mut out = vec![0.0; (n + 1) as usize];
        let mut log_p = (n as f64) * (-p).ln_1p();
        for k in 0..=n {
            out[k as usize] = log_p.exp();
            if k < n {
                log_p += ((n - k) as f64).ln() - ((k + 1) as f64).ln() + p.ln() - (-p).ln_1p();
            }
        }
        out
    }

    fn chi_square_ok(counts: &[u64], probs: &[f64], trials: u64) -> (f64, usize) {
        // pool bins with expected < 10, return (statistic, degrees of freedom)
        let mut stat = 0.0;
        let mut bins = 0usize;
        let (mut pooled_obs, mut pooled_exp) = (0.0, 0.0);
        for (k, &p) in probs.iter().enumerate() {
            let e = p * trials as f64;
            let o = *counts.get(k).unwrap_or(&0) as f64;
            if e >= 10.0 {
                stat += (o - e) * (o - e) / e;
                bins += 1;
            } else {
                pooled_obs += o;
                pooled_exp += e;
            }
        }
        if pooled_exp >= 10.0 {
            stat += (pooled_obs - pooled_exp) * (pooled_obs - pooled_exp) / pooled_exp;
            bins += 1;
        }
        (stat, bins.saturating_sub(1))
    }

    #[test]
    fn matches_exact_pmf() {
        let mut rng = SmallRng::seed_from_u64(2024);
        // covers BINV (np < 10), BTPE (np >= 10), the flipped case, and the step 5.1 / 5.3 paths
        for &(n, p) in &[(5u64, 0.3), (40, 0.1), (60, 0.5), (200, 0.08), (300, 0.7), (2000, 0.3), (5000, 0.02)] {
            let trials = 400_000u64;
            let mut counts = vec![0u64; (n + 1) as usize];
            for _ in 0..trials {
                counts[sample(&mut rng, n, p) as usize] += 1;
            }
            let (stat, df) = chi_square_ok(&counts, &pmf(n, p), trials);
            // mean of chi-square(df) is df, sd sqrt(2 df); allow 6 sd
            assert!(stat < df as f64 + 6.0 * (2.0 * df as f64).sqrt(), "n={n} p={p}: chi2 {stat} df {df}");
        }
    }

    #[test]
    fn moments_at_huge_n() {
        let mut rng = SmallRng::seed_from_u64(7);
        for &(n, p) in &[(1u64 << 40, 0.3), (1_000_000_000_000u64, 1e-9), (1u64 << 52, 2e-15), (1u64 << 50, 0.5)] {
            let trials = 200_000;
            let em = n as f64 * p;
            let ev = em * (1.0 - p);
            // moments of x - E[x] (computed in i128 first), so that E[x^2] - E[x]^2 does not cancel
            let center = em.round() as i128;
            let (mut s1, mut s2) = (0.0, 0.0);
            for _ in 0..trials {
                let d = (sample(&mut rng, n, p) as i128 - center) as f64;
                s1 += d;
                s2 += d * d;
            }
            let shifted_mean = s1 / trials as f64;
            let mean = center as f64 + shifted_mean;
            let var = s2 / trials as f64 - shifted_mean * shifted_mean;
            assert!((mean - em).abs() < 6.0 * (ev / trials as f64).sqrt(), "n={n} p={p}: mean {mean} vs {em}");
            assert!((var / ev - 1.0).abs() < 0.05, "n={n} p={p}: var {var} vs {ev}");
        }
    }

    fn zero_frequency_z_score(n: u64, p: f64, trials: u64, seed: u64) -> f64 {
        let mut rng = SmallRng::seed_from_u64(seed);
        let zeros = (0..trials).filter(|_| sample(&mut rng, n, p) == 0).count() as f64;
        let exact = ((n as f64) * (-p).ln_1p()).exp(); // P(X = 0) = (1-p)^n, accurately
        (zeros - exact * trials as f64) / (exact * (1.0 - exact) * trials as f64).sqrt()
    }

    /// The upstream BINV computes (1-p)^n as q.powf(n) with q = 1-p rounded. For this p, 1 - p is
    /// exactly halfway between two doubles, so the rounding error of q is 2^-54, which raised to
    /// the power n = 2^50 makes P(X = 0) off by about 6% (a z-score of about 45 here).
    #[test]
    fn binv_zero_probability_at_huge_n() {
        let n = 1u64 << 50;
        let p = 2f64.powi(-49) + 2f64.powi(-54);
        let z = zero_frequency_z_score(n, p, 4_000_000, 9);
        assert!(z.abs() < 5.0, "z = {z}");
    }

    /// The upstream BTPE converts a left-tail candidate in (-1, 0) to 0 by truncation instead of
    /// rejecting it (the reference algorithm takes the floor), which roughly doubles P(X = 0) just
    /// above n p = 10 (a z-score of about 14 here).
    #[test]
    fn btpe_zero_probability_near_np_10() {
        let z = zero_frequency_z_score(1000, 0.0101, 5_000_000, 10);
        assert!(z.abs() < 5.0, "z = {z}");
    }

    #[test]
    fn edge_cases() {
        let mut rng = SmallRng::seed_from_u64(1);
        assert_eq!(sample(&mut rng, 0, 0.5), 0);
        assert_eq!(sample(&mut rng, 10, 0.0), 0);
        assert_eq!(sample(&mut rng, 10, 1.0), 10);
        assert_eq!(sample(&mut rng, 10, f64::NAN), 0);
        for _ in 0..10_000 {
            assert!(sample(&mut rng, 3, 0.999) <= 3);
            assert!(sample(&mut rng, 1 << 40, 1e-300) <= 3);
        }
    }
}
