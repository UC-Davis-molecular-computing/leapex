# The leap algorithm

This document specifies the algorithm implemented by `leap`, argues that it is **exact** (it samples
from precisely the same distribution as Gillespie's stochastic simulation algorithm), and records the
numerical and engineering decisions made in the implementation. It is the reference for the Rust core
in [`src/`](src/).

The algorithm was proposed in a conversation about combining three ideas: the propensity bounds of
ER-leap (Mjolsness et al., "Exact accelerated stochastic simulation of chemical reaction networks" /
"exact R-leap"), the Poisson-thinning interpretation of rejection-based SSA (Thanh, Priami & Zunino,
"Efficient rejection-based simulation of biochemical reactions with stochastic noise and delays",
J. Chem. Phys. 2014), and the "sample how far you get before the first problem, then handle the
problem individually" strategy of batching population-protocol simulators (Berenbrink et al.;
Petrack & Doty, arXiv:2508.04079, implemented in [`batss`](https://github.com/UC-Davis-molecular-computing/batss)).

Unlike `batss`, `leap` never transforms the CRN: there are no filler species, no uniformization of
reaction orders, no passive reactions, no collision sampling, and no hypoexponential distributions.
Every reaction it counts is a reaction of the original CRN.

## 1. Model and conventions

A CRN has species $1,\dots,q$ and reactions $1,\dots,m$. Reaction $r$ has reactant multiplicities
$m_{r,s}$, net change vector $\nu_r \in \mathbb{Z}^q$, order $o_r = \sum_s m_{r,s}$, and user rate
constant $k_r$. With volume $V$ (default: total initial count $n$, as in `batss`), its propensity in
configuration $x \in \mathbb{N}^q$ is

$$a_r(x) = c_r \prod_s x_s^{\underline{m_{r,s}}}, \qquad c_r = \frac{k_r}{V^{\,o_r-1}},$$

where $x^{\underline{m}} = x(x-1)\cdots(x-m+1)$ is the falling factorial. This is the convention of
both `batss` and `rebop` (e.g. $2A \to \dots$ has propensity $c\,A(A-1)$; verified empirically for
`batss`). Total propensity: $A(x) = \sum_r a_r(x)$. Rate constants must be finite and nonnegative and
the volume finite and positive (if the default $V = n$ would be $0$, the user must give $V$).

A reaction with $\nu_r = 0$ (such as $A \to A$ or $A + B \to A + B$) is a self-loop of the Markov chain:
it never changes the configuration, so dropping it does not change the law of the configuration
process, while keeping it would add to $U$ and $D$ below and shorten batches. The same holds for a
reaction with rate constant 0 (it never fires, but would widen the box below). leap drops both kinds.
Accordingly a configuration is *silent* when no reaction that changes it can occur.

It is convenient to write each propensity as a product of $o_r$ *linear factors*: one factor
$f(x) = \max(x_s - j,\, 0)$ for every reactant copy, where $j = 0,1,\dots,m_{r,s}-1$ enumerates the
copies of species $s$. For integer $x_s \ge 0$ the product of these clamped factors is exactly the
falling factorial (if $x_s < m_{r,s}$ one factor is exactly $0$). Each factor is **nonnegative and
nondecreasing** in $x_s$, hence so is $a_r$ in every coordinate.

## 2. Propensity bounds over a batch

Fix the configuration $x^0$ at the start of a batch and a maximum batch length $L \ge 1$ (number of
real reactions). Let $h = L-1$ and, for each species,

$$d^-_s = \max_r \max(0, -\nu_{r,s}), \qquad d^+_s = \max_r \max(0, \nu_{r,s}),$$

$$x^{\mathrm{lo}}_s = \max(0,\; x^0_s - h\,d^-_s), \qquad x^{\mathrm{hi}}_s = x^0_s + h\,d^+_s$$

(computed with saturating 64-bit arithmetic; a saturated corner is still a valid bound).

Every configuration reachable from $x^0$ by at most $h$ reactions lies in the box
$[x^{\mathrm{lo}}, x^{\mathrm{hi}}]$, so by monotonicity

$$l_r := a_r(x^{\mathrm{lo}}) \;\le\; a_r(x) \;\le\; a_r(x^{\mathrm{hi}}) =: u_r$$

for every such $x$. Define $B = \sum_r l_r$, $D = \sum_r (u_r - l_r)$, $U = B + D$ and
$\delta = D/U$. (If $L=1$ the box is the single point $x^0$ and $l = u = a(x^0)$, $D=0$.)

Catalysts are free: a species with $d^+_s = d^-_s = 0$ (e.g. the fuel species $A, B$ of the
Brusselator) contributes no uncertainty however small its count. Species that occur in no reactant
set do not matter at all.

## 3. The clock construction (why it is exact)

Run a Poisson clock of rate $U$. At each ring, with the current configuration $x$ (which during a
batch is always within $h$ reactions of $x^0$), draw one of the following outcomes:

| outcome | probability | effect |
|---|---|---|
| *guaranteed* reaction $r$ | $l_r / U$ | execute $r$ |
| *exceptional* reaction $r$ | $(a_r(x) - l_r)/U$ | execute $r$ |
| *dummy* | $(U - A(x))/U$ | nothing |

These are valid probabilities precisely because of the bounds, and they sum to one. The probability
that a ring executes reaction $r$ is $a_r(x)/U$, so reaction $r$ fires at rate
$U \cdot a_r(x)/U = a_r(x)$: this is standard Poisson thinning (uniformization), and the resulting
process is exactly the CTMC of the CRN.

Group the outcomes as **guaranteed** (total probability $B/U = 1-\delta$, independent of $x$) versus
**exceptional** (probability $\delta$, also independent of $x$; only the *split* of an exceptional
ring among "reaction $r$" and "dummy" depends on $x$). Consequently:

1. The labels guaranteed/exceptional of successive rings are i.i.d. Bernoulli, so the number $G$ of
   guaranteed rings before the first exceptional one is $\mathrm{Geometric}(\delta)$:
   $\Pr[G \ge j] = (1-\delta)^j$.
2. Conditioned on being guaranteed, a ring's reaction is $r$ with probability $l_r / B$,
   independently of everything else. So the counts of the first $J$ guaranteed reactions are
   $\mathrm{Multinomial}(J;\, l/B)$, and their order never needs to be known: only their net effect
   $\sum_r S_r \nu_r$ on the configuration.
3. Ring times are independent of the outcomes. The $k$-th ring occurs at time
   $T_k \sim \mathrm{Gamma}(k, \text{rate } U)$ (Erlang), and conditioned on $T_k$ the earlier $k-1$
   ring times are distributed as sorted i.i.d. $\mathrm{Uniform}(0, T_k)$ samples.

## 4. One batch

Given $x^0$, time $t$, end time $t_{\mathrm{end}}$ and $L$ (with $A(x^0) > 0$):

```
compute l, u, B, D, U = B + D, delta = D/U
G = infinity if D == 0 else Geometric(delta)          # failures before first success
if G >= L:  k = L,     exceptional = false            # L guaranteed rings
else:       k = G + 1, exceptional = true             # G guaranteed rings, then 1 exceptional ring
T = Gamma(k, rate U)                                  # time of ring k, relative to t
if t + T > t_end:                                     # the batch straddles t_end
    M = Binomial(k - 1, (t_end - t)/T)                # rings strictly before t_end (all guaranteed)
    S = Multinomial(M, l/B);  x += sum_r S_r nu_r
    t = t_end;  return
J = k - 1 if exceptional else k
S = Multinomial(J, l/B);  x += sum_r S_r nu_r          # J guaranteed reactions, order irrelevant
t += T
if exceptional:                                       # one ring, at the current x
    pick channel r with probability (u_r - l_r)/D
    with probability (a_r(x) - l_r)/(u_r - l_r):  execute r          # exceptional reaction
    otherwise (dummy):                                               # skip straight to next reaction
        Z = Exponential(A(x))
        if t + Z > t_end:  t = t_end;  return
        t += Z;  execute r' chosen with probability a_{r'}(x)/A(x)
```

* The two-stage choice in the exceptional branch picks "reaction $r$" with probability
  $\frac{u_r-l_r}{D}\cdot\frac{a_r(x)-l_r}{u_r-l_r} = \frac{a_r(x)-l_r}{D}$ and "dummy" with
  probability $\sum_r \frac{u_r - a_r(x)}{D} = \frac{U - A(x)}{D}$, i.e. exactly the conditional
  distribution of an exceptional ring (this is the rejection step of RSSA). It needs $a_r(x)$ for
  one channel only.
* After a dummy the configuration is unchanged, so by memorylessness the remaining wait for the next
  real reaction is $\mathrm{Exp}(A(x))$ and that reaction is $r'$ with probability $a_{r'}(x)/A(x)$:
  one ordinary Gillespie step. Thus every batch that does not hit $t_{\mathrm{end}}$ executes at least
  one real reaction and at most $L$.
* Every ring of the batch happens in a configuration reached by at most $L-1$ reactions from $x^0$
  (ring $i \le k \le L$ happens after $i-1$ reactions), so the bounds are valid wherever they are
  used. The Gillespie step after a dummy uses exact propensities and needs no bounds.
* The batch ends at a stopping time of the construction (the last real reaction, or $t_{\mathrm{end}}$),
  so the next batch may start afresh from the current configuration with new bounds. (More precisely:
  given the whole history of the construction, ring times and labels included, each reaction $r$ fires
  at rate $a_r(X(t^-))$ at every instant, and every decision to end a batch or choose the next $L$ uses
  only the past; so the concatenated batches form the CTMC.) Knowing $G \ge L$ reveals nothing about
  rings after ring $L$ (labels are i.i.d.).
* **Stopping at $t_{\mathrm{end}}$.** If ring $k$ falls after $t_{\mathrm{end}}$, the number of rings
  before $t_{\mathrm{end}}$ is $\mathrm{Binomial}(k-1, (t_{\mathrm{end}}-t)/T)$ by fact 3, and all of
  them are guaranteed. If the dummy's extra wait $Z$ overshoots, nothing else happens before
  $t_{\mathrm{end}}$. Either way the configuration at $t_{\mathrm{end}}$ has exactly the right
  distribution; information about the future that was sampled along the way is discarded, which is
  harmless because the future depends on the past only through the configuration at
  $t_{\mathrm{end}}$. No rejection sampling is involved.
* The choice of $L$ (below) depends only on $x^0$ and on earlier batches, never on randomness drawn
  in the current batch, so it cannot bias the result. Any $1 \le L \le L_{\max}$ is correct; $L$ only
  affects speed. (The cap $L_{\max} = 2^{40}$ keeps $L$ and the sampler parameters in the range where
  integer conversions are exact and the samplers' accuracy is established; see §6.)
* With $L = 1$ the batch is exactly one Gillespie direct-method step.
* Every guaranteed reaction has $l_r > 0$, i.e. is applicable everywhere in the box, so applying the
  multinomial counts $S_r \nu_r$ one reaction type at a time, in any order, never makes a count
  negative (the total consumption of each species is at most what $L$ reactions can consume, which
  the box guarantees is available). The exceptional reaction has $a_r(x) > l_r \ge 0$, and the
  Gillespie step after a dummy has $A(x) > 0$ (either $A(x) \ge B > 0$, or $B = 0$, which forces
  $G = 0$ and $x = x^0$), so both are applicable too.

No step anywhere rejects-and-retries or discards a sampled reaction.

## 5. Choosing $L$

The expected number of real reactions in a batch is

$$\mathbb{E}[K] = \sum_{j=0}^{L-1} (1-\delta)^j = \frac{1-(1-\delta)^L}{\delta},$$

and a batch costs $O(m)$ regardless of $L$ (one geometric, one multinomial over the channels with
$l_r > 0$, one gamma, at most one exceptional ring and one Gillespie step). For large counts,
$\delta(L) \approx \kappa (L-1)$ for a state-dependent $\kappa = O(1/N)$, where $N$ is the scale of
the relevant counts. Writing $y = L\,\delta(L)$ (the expected number of exceptional rings among $L$
rings), $\mathbb{E}[K] \approx (1-e^{-y})/\sqrt{\kappa y}$, which is maximized at $y \approx 1.26$
and is flat near its maximum. So we aim for $L\,\delta(L) \approx c$ with a tunable target $c$
(default $1$), giving $L = \Theta(\sqrt{N})$ and $\mathbb{E}[K] = \Theta(\sqrt{N})$ reactions per
$O(m)$ work.

The controller is multiplicative and cheap: each batch starts from the $L$ suggested by the previous
batch; after computing the bounds it computes $y = L\delta$; if $y > 3c$ the bounds are recomputed with
$L \leftarrow \max(1, \min(L-1, \lfloor L\sqrt{c/y} \rfloor))$ (this is rare: only after the
configuration changes abruptly); the suggestion for the next batch is $L \min(\sqrt{c/y}, 2)$ (or $2L$
if $y = 0$, e.g. when $D = 0$), clamped to $[1, L_{\max}]$. The fixed point $y = c$ reaches at least
99% of the best-$L$ value of $\mathbb{E}[K]$ on all five benchmark CRNs, and the iteration contracts
locally whenever $y \propto L^\alpha$ with $\alpha < 4$.

### Gillespie steps where batches would be short

A batch costs several times as much as one Gillespie direct-method step (bounds, a geometric, a gamma
and a multinomial variate, plus usually an exceptional ring), so when even the best batch yields only a
few reactions -- typically because a species with a large share of the total propensity has a small
count, as $X_1$ in the troughs of the Oregonator -- Gillespie steps are cheaper per reaction. Before
each batch leap computes, from the bounds already in hand and without sampling,
$\mathbb{E}[K] = (1-(1-\delta)^L)/\delta$. If it is below a threshold $\theta$ (default 5, measured on
the benchmark CRNs), leap takes a block of 32 Gillespie steps instead, then evaluates the bounds again
(which also keeps adapting the suggested $L$); it returns to batches when $\mathbb{E}[K]$ exceeds
$1.25\,\theta$ (hysteresis). For long batches the exact evaluation is skipped: since
$\mathbb{E}[K] \ge L(1-e^{-y})/y$ and $y \le 3c$ after the controller, $L \ge \theta\,3c/(1-e^{-3c})$
already guarantees $\mathbb{E}[K] \ge \theta$. The decision depends only on the current configuration
and on earlier steps, and both kinds of step are exact, so any mixture of them is exact. With
`direct_threshold=0` leap runs the batch algorithm alone.

## 6. Numerics: why no extended precision is needed

`batss` needed `f128` because it evaluated the cumulative distribution of collision-free run lengths
in a regime where the answer is a tiny difference of huge, nearly equal quantities. Nothing here has
that structure:

* **Differences of propensities** ($u_r - l_r$ and $a_r(x) - l_r$) are never computed by subtracting
  two rounded products. With $a_i \ge b_i \ge 0$ the linear factors at the two configurations,

  $$\prod_i a_i - \prod_i b_i = \sum_i \Big(\prod_{j<i} b_j\Big)(a_i - b_i)\Big(\prod_{j>i} a_j\Big),$$

  where $a_i - b_i$ is an exact integer difference and every term is nonnegative. So these
  differences are computed to a few ulps of *relative* accuracy, are never negative, and are exactly
  zero when the two configurations agree on the relevant species.
* $\delta = D/U$ is a ratio of two such accurately computed nonnegative sums ($U = B + D$, so the
  outcome probabilities are consistent by construction).
* $G = \lfloor \ln V / \ln(1-\delta) \rfloor$ with $V \sim \mathrm{Uniform}(0,1]$ and `ln_1p(-delta)`,
  accurate for $\delta$ down to the smallest positive double.
* The multinomial is sampled by conditional binomials with suffix sums of $l_r$ (no subtractive
  cancellation); gamma and exponential variates come from `rand_distr` (Marsaglia–Tsang, ziggurat).
* Counts are exact 64-bit integers; propensities are `f64` and only need relative accuracy.

**Binomial variates.** `rand_distr` 0.5.1's binomial sampler (BINV for $np < 10$, BTPE otherwise) has
two cancellations whose error grows like $n \cdot 2^{-54}$: BINV computes $(1-p)^n$ as `q.powf(n)` with
$q = 1-p$ already rounded, and BTPE's final test takes logarithms of ratios close to 1 that are then
multiplied by about $n$. At $n \approx 2^{40}$ (reachable when all propensities are constant, so nothing
limits $L$) this is an error of about $10^{-4}$ per variate; at $n = 2^{50}$ we measured 6.7% too many
zeros. In addition its BTPE region 3 truncates left-tail candidates in $(-1, 0)$ to 0 instead of
rejecting them (the reference algorithm takes the floor), which roughly doubles $\Pr[X=0]$ just above
$np = 10$ (measured: $z = +61$ over $10^8$ draws). leap therefore uses a copy of that sampler
([`src/binomial.rs`](src/binomial.rs)) with plain-`f64` fixes: $(1-p)^n = \exp(n\,\mathrm{ln1p}(-p))$, and
$\ln(f_1/x_1)$, $\ln(z/w)$ computed as $\mathrm{ln1p}$ of exact integer differences over $x_1$, $w$;
plus the floor in region 3 and a floating-point range check in region 4 (where upstream can panic on a
uniform variate of exactly 0).

**Floating-point invariants the implementation keeps.**
(i) The straddle test is `!(t + T < t_end)`, with the fraction $(t_{\mathrm{end}}-t)/T$ clamped to
$[0, 1]$ (when $\mathrm{fl}(t+T) = t_{\mathrm{end}}$ but $t + T < t_{\mathrm{end}}$ exactly, the unclamped
fraction can exceed 1; dropping a ring that falls an ulp before $t_{\mathrm{end}}$ is an ulp-level timing
error). (ii) Categorical scans draw $V \in [0,1)$, return the first index whose running sum exceeds
$V$ times the total (accumulated in the same order), skip zero weights, and fall back to the last positive
weight. (iii) The multinomial skips zero weights and stops once nothing remains. (iv) $u_r - l_r$ and
$a_r(x) - l_r$ come from one routine with identical operation order, so $0 \le a_r(x) - l_r \le u_r - l_r$
holds exactly under rounding, and neither is ever formed by subtraction.

The remaining floating-point error is the same kind of error (a few ulps in a probability) that any
`f64` Gillespie implementation, including `rebop`, makes on every step.

## 7. Complexity

Assume constant numbers of species and reactions, constant stoichiometry, and that the counts of the
species that matter stay $\ge N$. Then $\kappa = \Theta(1/N)$, $L = \Theta(\sqrt N)$, each batch costs
$O(1)$ and simulates $\Theta(\sqrt N)$ reactions in expectation, so simulating $\ell$ reactions costs
$O(1 + \ell/\sqrt N)$ expected time. For example, $t$ units of time of a CRN with $\Theta(n)$
total propensity cost $O(t\sqrt n)$ rather than Gillespie's $O(t n)$. When some relevant count is
small, $L$ shrinks automatically, and once batches would be shorter than about 5 reactions leap switches
to Gillespie steps (§5), so it is never much slower than the direct method.

Compared with `batss` there is no multiplicative slowdown from passive reactions (which is what
makes `batss` slow on the Oregonator and on order-3 CRNs such as the Brusselator), and no
logarithmic factor from sampling collision-free run lengths. Compared with ER-leap there is no
$O(L)$ fallback when a cheap test fails: an exceptional ring merely ends the batch early.

## 8. Possible extensions (exact, not implemented)

An independent review of this design identified the following refinements. All keep the algorithm
exact; none is needed for the benchmark CRNs, but the first matters a great deal for CRNs with
few-copy species that change rarely (genes, promoters, enzymes).

* **Batch-ending reactions.** The bounds only need to hold where rings happen, and every ring happens
  after at most $L-1$ *guaranteed* reactions. Choose (from $x^0$ and the past only) a set $Z$ of
  reactions whose guaranteed occurrences end the batch, like an exceptional ring does. Then the box only
  needs $d^\pm_s$ over reactions outside $Z$, so species changed only by $Z$-reactions get a point box.
  The run length becomes $\mathrm{Geometric}(q)$ with $q = (D + B_Z)/U$, the guaranteed counts are a
  multinomial over $l_{\notin Z}$, and the batch-ending ring is a $Z$-reaction with probability
  $B_Z/(D + B_Z)$ (chosen $\propto l_r$) or exceptional otherwise. The special case $Z = \{r : l_r = 0\}$
  is free. Estimated gains: from about 3.5 to $\Theta(\sqrt{M})$ reactions per batch (20-200 for
  $M = 10^3..10^5$ mRNA) on a one-gene expression model; +8% on the Oregonator (with $Z = \{2X_1 \to
  \emptyset\}$, which alone sets $d^-_{X_1} = 2$); under 0.3% on the other benchmark CRNs.
* **A tighter scalar upper bound.** The thinning argument needs $l_r \le a_r(x)$ per channel but only
  $U \ge A(x)$ in total; $\sum_r a_r(x^{\mathrm{hi}})$ assumes every reactant is at its maximum at once,
  which conservation laws often rule out. $U' = \min(\sum_r u_r,\, A(x^0) + h\Gamma)$, with $\Gamma$ a bound
  on the increase of $A$ per reaction within the box, is also valid; estimated gains of 5-17% in
  reactions per batch (Dimerization, Lotka-Volterra, Rössler, Brusselator), at the price of evaluating
  all $a_r(x)$ at an exceptional ring and one subtraction that is not cancellation-free (harmless).
* **Per-species budgets** (stopping when some species has changed $h_s < h$ times) need a first-passage
  rule on the label sequence; in the Oregonator two thirds of reactions change each species, so the
  estimated gain is at most about 1.2x.

## 9. How the implementation is verified

* `tests/test_exactness.py` compares the distribution of the configuration at a fixed time with exact
  distributions (closed forms, or the CME solved by a matrix exponential) by chi-square tests, for a dozen
  CRNs with first- to third-order reactions, reversible reactions, catalysts, null reactions and open
  systems, each under settings that force every branch: the default, batches only, fixed $L \in
  \{2, 9, 10^4\}$, a large $c$, and the reference Gillespie method; also with many intermediate stops, and
  against rebop.
* `scripts/mutation_test.py` builds variants of the batch step with deliberately introduced subtle bugs
  (a clock 2% fast, bounds valid for one reaction too few, an off-by-one in the ring count, ring times
  before the stop that are not quite uniform, ...) and checks that the exactness tests catch every one.
* The Rust unit tests check the bounds along random walks over reachable configurations, the
  cancellation-free differences at counts near $10^{15}$, and the samplers (including the binomial
  regressions of §6).
* An independent review re-derived the exactness argument, brute-forced the bounds over about 24,000
  small CRN/state/$L$ cases with exact integers, and compared a separate transcription of §4-§5 with exact
  CME distributions over about $10^8$ sample paths, finding no discrepancy.
