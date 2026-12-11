"""Prototype: moving-box ("tube") batches for A <-> B, with an exact tube-exit check.

CRN: A -> B and B -> A, both rate constant 1, so the propensities are x_A and x_B = N - x_A.

One batch, starting from x_A = a0 at time t:

* Tube: x_A in [a0 - w, a0 + w]. The forecast is constant (z(t) = a0). Any forecast keeps the
  algorithm exact; near equilibrium the drift over one batch is small, so a constant one is good
  enough here, and it keeps the known-clock rates constant, which the exit check below needs.
* Known clocks: A -> B at rate l1 = a0 - w, B -> A at rate l2 = (N - a0) - w (the propensities at the
  tube's corners). Leftover clocks: rates (x_A - l1) and (x_B - l2), which sum to exactly 2w while
  x_A is in the tube, so one leftover clock of rate 2w suffices; when it rings, it fires A -> B with
  probability (x_A - l1)/(2w) and B -> A otherwise.
* E ~ Exp(2w) (first leftover ring), s = min(E, T). Known-clock counts K1 ~ Poisson(l1 s) (A -> B, steps
  -1 of x_A) and K2 ~ Poisson(l2 s) (B -> A, steps +1).
* Exit check: given K1, K2, the order of the K1 + K2 steps is a uniformly random arrangement (both
  known clocks have constant rates), and the ring times are independent of the order (uniform order
  statistics on [0, s]). The tube does not move, so leaving it depends only on the order. The number
  of +-1 paths that stay in a strip is an alternating sum over reflections (strip_count below), which
  gives P(stay) and, by binary search, the first exit step.
* If the path leaves the tube at step m, the batch keeps the first m reactions (the m-th was fired
  from inside the tube, so it is valid), ends at the time of the m-th ring, and discards the rest.

Probabilities are computed in floating point from log-binomials (math.lgamma); this is a prototype,
not a careful implementation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

TINY = 1e-25  # relative size below which reflection terms are dropped


def lcomb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


@dataclass
class Counter:
    """Work done by the exit check, in log-binomial evaluations."""

    terms: int = 0


def reflection_sum(m: int, start: int, period: int, lnorm: float, ctr: Counter) -> float:
    """sum over integers k of C(m, start + k*period) / exp(lnorm), dropping negligible terms."""
    total = 0.0
    mode = m / 2
    # k = 0, 1, 2, ...
    idx = start
    while idx <= m:
        if idx >= 0:
            term = math.exp(lcomb(m, idx) - lnorm)
            ctr.terms += 1
            total += term
            if idx >= mode and term < TINY:
                break
        idx += period
    # k = -1, -2, ...
    idx = start - period
    while idx >= 0:
        if idx <= m:
            term = math.exp(lcomb(m, idx) - lnorm)
            ctr.terms += 1
            total += term
            if idx <= mode and term < TINY:
                break
        idx -= period
    return total


def strip_count(m: int, up: int, a: int, b: int, lnorm: float, ctr: Counter) -> float:
    """(number of m-step +-1 paths from 0 with `up` up-steps that stay in [-b, a]) / exp(lnorm).

    Reflection principle: sum_k [C(m, up + kL) - C(m, down + a + 1 + kL)], L = a + b + 2.
    """
    down = m - up
    if up < 0 or down < 0 or not (-b <= up - down <= a):
        return 0.0
    period = a + b + 2
    pos = reflection_sum(m, up, period, lnorm, ctr)
    neg = reflection_sum(m, down + a + 1, period, lnorm, ctr)
    return max(pos - neg, 0.0)


def exit_probability(n: int, u: int, a: int, b: int, ctr: Counter) -> float:
    """P(a uniformly random arrangement of u up-steps and n-u down-steps leaves [-b, a]).

    Computed as the reflection terms of 1 - P(stay), so there is no cancellation when it is small.
    """
    d = n - u
    if not (-b <= u - d <= a):
        return 1.0
    lnorm = lcomb(n, u)
    period = a + b + 2
    neg = reflection_sum(n, d + a + 1, period, lnorm, ctr)
    pos = reflection_sum(n, u, period, lnorm, ctr) - 1.0  # minus the k = 0 term, which is 1
    return min(max(neg - pos, 0.0), 1.0)


def exited_by(m: int, n: int, u: int, a: int, b: int, ctr: Counter) -> float:
    """P(the arrangement has left [-b, a] within its first m steps)."""
    lnorm = lcomb(n, u)
    stay = 0.0
    lo_up = max(0, m - (n - u), math.ceil((m - b) / 2))
    hi_up = min(u, m, (m + a) // 2)
    for up_m in range(lo_up, hi_up + 1):
        # paths of the first m steps that stay, times arbitrary completions
        rest = lcomb(n - m, u - up_m)
        stay += strip_count(m, up_m, a, b, lnorm - rest, ctr)
    return 1.0 - stay


def first_exit(n: int, u: int, a: int, b: int, v: float, ctr: Counter, rng: np.random.Generator):
    """Couple the arrangement to the uniform v: it leaves the strip iff v < P(exit). If it does,
    return (m, side): the first step outside the strip and side +1 (above a) or -1 (below -b)."""
    if n == 0 or v >= exit_probability(n, u, a, b, ctr):
        return None
    lo, hi = 1, n  # smallest m with exited_by(m) > v
    while lo < hi:
        mid = (lo + hi) // 2
        if exited_by(mid, n, u, a, b, ctr) > v:
            hi = mid
        else:
            lo = mid + 1
    m = lo
    # Which side: the first m-1 steps stay and end at a (then step up) or at -b (then step down).
    lnorm = lcomb(n, u)
    w_top = w_bot = 0.0
    up_top = (m - 1 + a) // 2  # up-steps among the first m-1 steps when ending at a
    if (m - 1 + a) % 2 == 0 and 0 <= u - up_top - 1 <= n - m:
        w_top = strip_count(m - 1, up_top, a, b, lnorm - lcomb(n - m, u - up_top - 1), ctr)
    up_bot = (m - 1 - b) // 2
    if (m - 1 - b) % 2 == 0 and 0 <= u - up_bot <= n - m:
        w_bot = strip_count(m - 1, up_bot, a, b, lnorm - lcomb(n - m, u - up_bot), ctr)
    side = 1 if rng.random() * (w_top + w_bot) < w_top else -1
    return m, side


BASE = 16  # arrangements this short are sampled directly


def first_exit_given_exit(n: int, u: int, a: int, b: int, ctr: Counter, rng: np.random.Generator):
    """(m, side) of the first exit of a uniformly random arrangement of u up-steps and n-u
    down-steps from [-b, a], conditioned on the arrangement leaving the strip.

    Recursive halving: propose the number of up-steps in the first half from its unconditional
    (hypergeometric) law and accept it with probability P(exit | that midpoint); then the first exit
    is in the first half with probability P(first half exits) / P(exit), and we recurse into that
    half only. Each level evaluates a few reflection sums.
    """
    if n <= BASE:
        steps = np.array([1] * u + [-1] * (n - u))
        while True:  # rejection: shuffle until the arrangement leaves
            rng.shuffle(steps)
            x = 0
            for i, st in enumerate(steps):
                x += st
                if x > a:
                    return i + 1, 1
                if x < -b:
                    return i + 1, -1
    m1 = n // 2
    while True:
        u1 = int(rng.hypergeometric(u, n - u, m1)) if 0 < u < n else (m1 if u == n else 0)
        x1 = 2 * u1 - m1
        p1 = exit_probability(m1, u1, a, b, ctr)
        if p1 >= 1.0:
            p_exit = 1.0
        else:
            p2 = exit_probability(n - m1, u - u1, a - x1, b + x1, ctr)
            p_exit = p1 + (1 - p1) * p2
        if rng.random() < p_exit:
            break
    if rng.random() * p_exit < p1:
        return first_exit_given_exit(m1, u1, a, b, ctr, rng)
    m, side = first_exit_given_exit(n - m1, u - u1, a - x1, b + x1, ctr, rng)
    return m1 + m, side


def first_exit_fast(n: int, u: int, a: int, b: int, v: float, ctr: Counter, rng: np.random.Generator):
    """Same contract as first_exit, using recursive halving to locate the exit."""
    if n == 0 or v >= exit_probability(n, u, a, b, ctr):
        return None
    return first_exit_given_exit(n, u, a, b, ctr, rng)


@dataclass
class Stats:
    batches: int = 0
    reactions: int = 0
    ended_by_horizon: int = 0
    ended_by_leftover: int = 0
    ended_by_exit: int = 0
    counter: Counter = field(default_factory=Counter)


def tube_batch(a0: int, N: int, t: float, t_end: float, w: int, T: float, rng: np.random.Generator, st: Stats):
    """One batch. Returns (x_A, time)."""
    w = min(w, a0, N - a0)
    l1, l2 = a0 - w, N - a0 - w
    D = 2 * w
    T = min(T, t_end - t)
    E = rng.exponential(1 / D) if D > 0 else math.inf
    s = min(E, T)
    K1 = int(rng.poisson(l1 * s))  # A -> B: x_A steps down
    K2 = int(rng.poisson(l2 * s))  # B -> A: x_A steps up
    n = K1 + K2
    st.batches += 1
    ex = FIRST_EXIT(n, K2, w, w, rng.random(), st.counter, rng)
    if ex is not None:
        m, side = ex
        st.ended_by_exit += 1
        st.reactions += m
        # time of the m-th of n uniform ring times on [0, s]
        return a0 + side * (w + 1), t + s * rng.beta(m, n - m + 1)
    a = a0 + K2 - K1
    st.reactions += n
    if s == T:
        st.ended_by_horizon += 1
        return a, t + T
    st.ended_by_leftover += 1
    st.reactions += 1
    if rng.random() * D < a - l1:
        a -= 1
    else:
        a += 1
    return a, t + E


FIRST_EXIT = first_exit_fast  # or first_exit (binary search over exited_by, O(w log n) per exit)


def simulate(a0: int, N: int, t_end: float, choose, rng: np.random.Generator, st: Stats | None = None) -> int:
    """Run tube batches from x_A = a0 until t_end; choose(a, N) -> (w, T). Returns x_A at t_end."""
    st = st if st is not None else Stats()
    a, t = a0, 0.0
    while t < t_end:
        w, T = choose(a, N)
        a, t = tube_batch(a, N, t, t_end, w, T, rng, st)
    return a


def scaling_choice(kappa: float, c: float):
    """w ~ kappa * sqrt(reactions per batch) and c expected leftover rings per batch:
    2 w T = c and w = kappa * sqrt(N T) give w = (kappa^2 N c / 2)^(1/3)."""

    def choose(a: int, N: int):
        w = max(1, round((kappa**2 * N * c / 2) ** (1 / 3)))
        return w, c / (2 * w)

    return choose
