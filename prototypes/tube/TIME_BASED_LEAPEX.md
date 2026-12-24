# An option for leapex to end batches at a simulated time

**Status:** implemented as `Simulation(..., batch_by="time", time_cap_margin=3.0)`, where
`time_cap_margin` is $z$ below. It is now the default; `batch_by="reactions"` selects the method called
"current" below. `compare_batch_by.py` compares
the two. The rest of this file is the original plan, which the code follows except on overflow: instead
of removing K - H attempts one at a time, it samples the H remaining reactions afresh from
Multinomial(H, l/L). Given K, each attempt's reaction is independently r with probability l_r/L, so the
law is the same, and the cost does not depend on K - H. The sampler timings and the profile under "What to
measure" have not been done.

## The question

The moving-tube C++ code (from Eric's shared folder) beats a C++ version of standard leapex by 13.3× at
n = 10^12 on A→B, B→∅, A+B→2A up to time 0.1. That factor splits into two parts:

| | leapex C++ | tube C++ | factor |
|---|---:|---:|---:|
| batches | 412,211 | 53,150 | 7.8× fewer |
| time per batch | 274 ns | 160 ns | 1.7× cheaper |

(An independent rerun on a Mac got 174 ns and 132 ns, so 1.3× cheaper.)

The 7.8× comes from longer batches, so it is due to the tube. **Does the 1.3–1.7× come only from sampling
by time (an exponential and Poissons) rather than by number of attempts (geometric, Erlang, multinomial)?**
If so, standard leapex could get it too, without a tube.

**What to build:** an option that keeps leapex's constant bounds and box, but samples each batch by time.
Keep the current method as the default and compare the two in the same Rust code.

## The algorithm

Notation is from `ALGORITHM.md` (the Rust code writes `N` for $H$). Given the box for $H$, the bounds
$l_r, u_r$, and $L = \sum_r l_r$, $D = \sum_r (u_r - l_r)$, typical attempts of $r$ form a Poisson process
of rate $l_r$, and exceptional attempts an independent one of rate $D$.

```
h   = time cap chosen before sampling (see below)
cap = min(h, t_end - t)
E   = Exponential(D)                     # infinity if D == 0
τ   = min(E, cap)
k_r = Poisson(l_r · τ) for each r        # independent
K   = sum_r k_r

if K < H:
    apply all k_r
    if E < cap:                          # τ is an exceptional attempt
        t += τ;  resolve it at the current x, exactly as run_batch does now
    else if cap == t_end - t:  t = t_end, done
    else:  t += h                        # nothing happens at time h; start a new batch
else:                                    # overflow: attempt H happened before τ
    remove K - H attempts, each chosen uniformly from those remaining
    apply the remaining H;  t += τ · Beta(H, K - H + 1)
    discard the exceptional attempt, and do not jump to t_end
```

Why it is exact:

* Splitting attempts into independent typical and exceptional processes is Poisson thinning. The number of
  typical attempts before time E is geometric, the same as leapex's $G$.
* Given K and τ, the typical attempts are at K independent uniform times on [0, τ], in uniformly random
  order. So the first H of them are a uniform subset, and the H-th is at time τ·Beta(H, K−H+1).
* The count only increases, so K ≥ H is the complete test for having reached the horizon. No tube-style
  exit check is needed.
* The case K = H is an overflow too: after H reactions the bounds may be invalid, so the batch must stop at
  attempt H and not continue to τ.

I checked this in a small Python simulation (volume 60, starting from 48 A and 12 B, the CRN above,
time 0.5, 20,000 runs per setting) against the exact distribution. For five settings of (H, z), with
overflow in 0–39% of batches, the chi-square p-values were 0.14–0.93.
The test has power: using τ instead of τ·Beta(...), or treating K = H as no overflow, each gives p < 0.001 (8,000
runs, H = 3, z = 0), where the correct version gives p = 0.79.

### Choosing the time cap h

Leapex reaches its horizon often: with one expected exceptional attempt per batch, about e^-1 ≈ 37% of the
time. Without a time cap, overflow would be equally common here, and removing the excess would be
slow. So choose h to make overflow rare:

* Let M be the expected number of typical attempts by time h, and require M + z√M = H.
  Then √M = (−z + √(z² + 4H))/2, and h = M/L.
* Any h chosen before sampling the batch is exact, so z affects only speed. Start with z = 3.
* The excess K − H is then usually small, so the attempts can be removed one at a time, each from r with
  probability k_r / (current total). Without the cap this could take a very long time.

The margin costs some batch length. With δ(H) = κ(H−1), the best expected reactions per batch, relative to
the current method, are:

| 1/κ | current reactions/batch | z = 2 | z = 3 | z = 4 |
|---:|---:|---:|---:|---:|
| 10^2 | 7 | 0.80 | 0.73 | 0.66 |
| 10^4 | 64 | 0.92 | 0.88 | 0.85 |
| 10^6 | 639 | 0.97 | 0.96 | 0.94 |
| 10^8 | 6,382 | 0.99 | 0.99 | 0.98 |

So short batches may be better off with the current method, and time per batch alone is not a fair
comparison. **Compare total time to reach t_end.**

`prepare_batch` aims for Hδ ≈ c. The matching quantity here is D·h, which is a little smaller for the same
H, so the best `target_exceptions` may differ. Tune it separately for each method before comparing.

## Where it goes in the code

* `src/sampling.rs`: add a Poisson sampler. `rand_distr` 0.5 has one, but `src/binomial.rs` exists because
  `rand_distr`'s binomial was inaccurate at huge n, so check the Poisson too (moments and chi-square, up
  to means near 2^40) before trusting it. Also add a Beta sampler, e.g. from two Gammas.
* `src/simulator.rs`: add the choice to `Params`, and a `run_timed_batch` next to `run_batch`, called from
  `leapex_step`. Move the exceptional attempt out of `run_batch` so both use the same code. Add a counter
  for overflows to `Stats`.
* `src/python.rs`, `python/leapex/simulation.py`, `python/leapex/leapex_rust.pyi`: expose the option, e.g.
  `batch_by="reactions"` (default) or `"time"`.
* The current method should give the same results as before for the same seed.

## Tests

* Add the new option to `SETTINGS` in `tests/test_exactness.py`, with an `EXPECTED_COUNTERS` entry
  requiring overflows. At a normal z they almost never happen, so make z adjustable and test z = 0 or
  negative.
* Add mutations to `scripts/mutation_test.py`: using τ instead of τ·Beta(...) on overflow, treating K = H as
  no overflow, applying the exceptional attempt after an overflow, and jumping to t_end after an overflow.

## What to measure

Benchmark only on the Windows desktop, not the laptop.

1. **Samplers alone:** ns per call for the geometric, Erlang, binomial and Poisson samplers, at means of
   about 10^2, 10^4 and 10^6. The binomial's parameters must change on every call, as they do in a
   multinomial.
2. **Current vs time-based leapex:** total time, batches, ns per batch and reactions per batch, on the CRN
   above and the benchmark CRNs, for several n. Use `direct_threshold=0` for the comparison of batches, then
   repeat with the default. Include CRNs with many reactions.
3. **A profile of the current method:** the fraction of a batch spent on bounds, on choosing H, on sampling,
   and on the exceptional attempt with its possible Gillespie step.

How to read the results:

* **Time-based leapex is 1.3–1.7× cheaper per batch:** the tube's cheaper batches are mostly due to
  sampling. If total time improves too, consider making it the default for long batches.
* **Little or no difference:** the tube's cheaper batches come from something else. Candidates:
  * The C++ leapex picks a fresh near-optimal H and recomputes the box every batch, while the tube's w and
    maximum duration appear to depend only on n.
  * After an exceptional attempt with no reaction, leapex takes a Gillespie step; the tube just restarts.

The C++ timings used NumPy's samplers and the Rust code uses others, so a Rust result does not by itself
explain the C++ one. To settle that, make the same change in the C++ stationary code
(`Moving-tube-checks.zip` in the shared folder).

## Reasons for doubt

For m reactions, the number of random variates per batch is about the same:

* current: 1 geometric + 1 Erlang + (m−1) binomials = m + 1
* time-based: 1 exponential + m Poissons = m + 1

So any gain must come from a Poisson being cheaper than a binomial, and an exponential being cheaper than a
geometric plus an Erlang. From reading the Rust samplers, for large means:

* **Poisson** (`rand_distr`, Ahrens–Dieter): one normal variate, and about half the time it returns right
  away. The setup is small.
* **Binomial** (`src/binomial.rs`, BTPE): at least two uniforms, a longer setup with a square root and
  several divisions, and a rejection loop.
* **Erlang** (Marsaglia–Tsang): one normal and one uniform most of the time, so already cheap.
* **Geometric:** one exponential and one logarithm.

A modest gain is plausible, but this reading does not show that it reaches 1.7×.
