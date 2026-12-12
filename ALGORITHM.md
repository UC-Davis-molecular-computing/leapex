# The leapex algorithm

This document explains *leapex*, the algorithm implemented by the [`leapex`](README.md) package, first informally and then precisely. It
argues that the algorithm is **exact** (it samples from precisely the same distribution as Gillespie's
stochastic simulation algorithm), compares it with related exact algorithms, and records the numerical
and engineering decisions made in the implementation. It is the reference for the Rust core in
[`src/`](src/). A table of all symbols and terms is at the end.

The algorithm was proposed in a conversation about combining three ideas: the propensity bounds of
ER-leap ([Mjolsness et al. 2009](https://doi.org/10.1063/1.3078490)), the Poisson-thinning view of the
rejection-based SSA ([Thanh, Priami & Zunino 2014](https://doi.org/10.1063/1.4896985)), and the "sample
how far you get before the first problem, then handle the problem individually" strategy of batching
simulators for population protocols ([Berenbrink et al. 2020](https://arxiv.org/abs/2005.03584)) and for
CRNs ([Petrack & Doty 2027](https://arxiv.org/abs/2508.04079), implemented in
[`batss`](https://github.com/UC-Davis-molecular-computing/batss)). §8 compares leapex with each of them.

## Contents

* [Overview](#overview)
* [1. Model and conventions](#1-model-and-conventions)
* [2. Propensity bounds over a batch](#2-propensity-bounds-over-a-batch)
* [3. Attempts at rate $U$ (why it is exact)](#3-attempts-at-rate-u-why-it-is-exact)
* [4. One batch](#4-one-batch)
* [5. Choosing $H$](#5-choosing-h)
  * [Gillespie steps where batches would be short](#gillespie-steps-where-batches-would-be-short)
* [6. Numerics: why no extended precision is needed](#6-numerics-why-no-extended-precision-is-needed)
* [7. Complexity](#7-complexity)
* [8. Related exact algorithms](#8-related-exact-algorithms)
  * [RSSA](#rssa)
  * [ER-leap](#er-leap)
  * [batss](#batss)
* [9. Possible extensions (exact, not implemented)](#9-possible-extensions-exact-not-implemented)
* [10. How the implementation is verified](#10-how-the-implementation-is-verified)
* [11. Multibatches (optional)](#11-multibatches-optional)
  * [Slot lookups](#slot-lookups)
  * [Deciding an exceptional attempt](#deciding-an-exceptional-attempt)
  * [Hard reactions](#hard-reactions)
  * [Why a multibatch is exact](#why-a-multibatch-is-exact)
  * [Batch length, Gillespie steps and speed](#batch-length-gillespie-steps-and-speed)
* [Notation and terms](#notation-and-terms)
* [References](#references)

## Overview

**Gillespie's algorithm, and why it is slow for large counts.** Gillespie's direct method simulates a
CRN one reaction at a time. Each step computes every reaction's *propensity* (the rate at which that
reaction occurs in the current configuration), picks the next reaction with probability proportional to
its propensity, advances time by an exponentially distributed amount whose rate is the total propensity,
applies the reaction, and repeats. A CRN with $n$ molecules typically undergoes $\Theta(n)$ reactions per
unit time, so simulating a fixed span of time takes $\Theta(n)$ steps.

**The observation.** When counts are large, one reaction changes them by only a few molecules, and so
changes every propensity very little. Over the next $H$ reactions, whichever they turn out to be, each
count stays within a range that can be computed in advance (a *box*), so each reaction $r$'s propensity
stays between a lower bound $l_r$ and an upper bound $u_r$ (§2). If the propensities stayed exactly
constant, the next $H$ reactions would be independent draws, and a single multinomial sample would say
how many times each reaction occurred among them. The bounds let leapex do almost that, and exactly.

**Typical or exceptional: one coin flip per attempt.** Add up the bounds over all reactions:
$L = \sum_r l_r$ is a total rate that the CRN is certain to have everywhere in the box, and
$U = \sum_r u_r$ a total rate it cannot exceed there. Let *attempts* happen at random times at rate
$U$; each attempt is an opportunity for a reaction. At each attempt, flip one coin:

* With probability $L/U$ (close to 1) the attempt is **typical**: it executes a reaction, which is $r$
  with probability $l_r/L$. Neither probability depends on the current configuration.
* With probability $\delta = 1 - L/U$ (close to 0) the attempt is **exceptional**. Only now is the current
  configuration $\vec{x}$ needed: with $D = U - L = \sum_r (u_r - l_r)$ the total slack between the
  bounds, the attempt executes reaction $r$ with probability $(\rho_r(\vec{x}) - l_r)/D$, and with the
  remaining probability $(U - P(\vec{x}))/D$ it executes **no reaction**.

This simulates the CRN exactly: an attempt executes reaction $r$ with probability
$\frac{L}{U}\cdot\frac{l_r}{L} + \frac{D}{U}\cdot\frac{\rho_r(\vec{x}) - l_r}{D} = \frac{\rho_r(\vec{x})}{U}$,
so $r$ occurs at rate $U \cdot \rho_r(\vec{x})/U = \rho_r(\vec{x})$, its propensity (§3).

**Batches.** The coin has the same probabilities at every attempt of a batch (every attempt happens inside the box, §2),
so leapex never flips it attempt by attempt. The number $G$ of typical attempts before the first exceptional one
is a single $\mathrm{Geometric}(\delta)$ sample. The typical attempts choose their reactions
independently with the fixed probabilities $l_r/L$, so how many of them execute each reaction is a single
multinomial sample, and their order does not matter, because applying a reaction just adds its change
vector to the counts. The attempts form a Poisson process, so the time of the last attempt is a single Erlang
sample. Only the exceptional attempt needs the current configuration; leapex resolves it individually, and
the batch ends there.

**Why the maximum batch length $H$ is fixed in advance.** The rate of $G$ (the coin's probabilities $L/U$ and $\delta$)
comes from the bounds $l_r$, $u_r$, and the bounds hold only inside the box, which contains every
configuration reachable within $H - 1$ reactions of the batch's start. Attempts $1, \dots, H$ happen in
such configurations; an attempt after $H$ or more reactions could see a propensity outside $[l_r, u_r]$,
so the coin's probabilities are known only for the first $H$ attempts. That is why leapex first fixes $H$, then
computes the box and the bounds, and
only then samples $G$. $G$ is sampled as if these probabilities held at every attempt, but it is used only through
$J = \min(G, H)$: if $G \ge H$, the batch is $H$ typical attempts and has no exceptional attempt
([§4](#4-one-batch) shows why this is exact). The next batch computes new bounds around the
configuration it starts from. A larger $H$ makes batches
longer but the box wider, so $\delta$ grows; §5 chooses $H$ to balance the two.

The pseudocode below implements this for a single batch of length $H$ starting from configuration $\vec{x}$. 
A CRN simulator typically takes as input a value $t_{\mathrm{end}}$ 
and simulates reactions until the simulated time reaches/surpasses $t_{\mathrm{end}}$,
which is ignored by the pseudocode below.
§4 handles this case, and §5 explains how $H$ is chosen.
§4 also has an optimized implementation of the exceptional attempt, 
which evaluates the propensity of only one reaction rather than all of them, similar to the rejection step of RSSA
([Thanh, Priami & Zunino 2014](https://doi.org/10.1063/1.4896985); see §8).

```
Batch(x, H):
    compute the bounds l_r, u_r over the box around x (§2)
    L = sum_r l_r;  U = sum_r u_r;  D = U - L;  δ = D/U

    G = Geometric(δ)                     # typical attempts before the first exceptional attempt
    J = min(G, H)

    # J typical attempts, in bulk
    S_1,...,S_m = Multinomial(J, l_1/L, ..., l_m/L)   # S_r: how many of them execute r (m: number of reactions)
    x = x + sum_r S_r v_r
    t = t + Erlang(J if J == H else J + 1, rate U)     # time of the last attempt
    if J == H:
        return

    # one exceptional attempt, at the current x
    with probability (ρ_r(x) - l_r)/D for each r:  execute r
    otherwise (no reaction, probability (U - P(x))/D):
        # so that every batch executes at least one reaction
        execute one Gillespie step from x
```

A **batch** is therefore up to $H$ typical attempts, whose reactions are applied all at once, followed by
at most one exceptional attempt, at the cost of a few random variates. (After an exceptional attempt with
no reaction, leapex takes one ordinary Gillespie step so that every batch executes at least one reaction.
Ending the batch there instead would also be exact; see §4.)

**An example.** Take the decay $A \to \emptyset$ with rate constant 1, so its propensity is the count
$`\#A`$, starting from 10,000 molecules of $A$, with batches of at most $H = 101$ reactions. Bounds are
needed only where attempts happen, and at most 100 reactions precede any attempt of a batch, so at every
attempt $`9900 \le \#A \le 10000`$: the box is $[9900, 10000]$, so $L = 9900$ and $U = 10000$. Each attempt is
typical with probability $L/U = 0.99$ and exceptional with probability $\delta = 0.01$. A batch draws
the number $G$ of typical attempts before the first exceptional one. If $G \ge 101$, the batch consists of
101 typical attempts, and $`\#A`$ decreases by 101 in one step. Otherwise $`\#A`$ decreases by $G$ and
the batch ends with the exceptional attempt, at which the true propensity is $10000 - G$: the attempt
executes the reaction with probability $(\rho(\vec{x}) - L)/D = (100 - G)/100$, and otherwise no reaction,
after which leapex takes one ordinary Gillespie step. The elapsed time is one Erlang variate. A batch
contains about 64 reactions on average, each of which would have been a separate step of Gillespie's
algorithm. With $10^6$ molecules, $H \approx 1000$ and a batch contains about 633 reactions: the number of
reactions per batch grows like the square root of the counts.

**Choosing the batch length.** Longer batches can contain more reactions, but they need a wider box,
which makes exceptional attempts more frequent and ends batches sooner. The best compromise is about one
expected exceptional attempt per batch (§5). It makes $H$, and the number of reactions per batch, grow like
$\sqrt Q$, where $Q$ is the scale of the counts that the propensities depend on. When a batch would
contain only a few reactions, because some count that matters is small, leapex takes ordinary Gillespie
steps instead. §5 explains how $H$ is chosen, which counts matter, and the exact rule for switching
to Gillespie steps ("Gillespie steps where batches would be short").

**Multibatches (optional).** A batch ends at its first exceptional attempt because resolving that attempt
needs the configuration where it happens, so the typical attempts before it must be applied first. With
the option `multibatch`, every batch instead runs all of its $H$ attempts and decides each exceptional
attempt inside the batch. The probability that an exceptional attempt executes its reaction is built from
averages over the earlier attempts of the batch, so it can be decided by looking up the reactions of one
or a few randomly chosen earlier attempts, without computing the configuration. A batch can then contain
several exceptional attempts, and on the benchmark CRNs leapex becomes 1.4-2.2 times as fast at large
counts (§11).

**Why it is exact.** Making attempts at a rate at least the total propensity, and letting the surplus
attempts do nothing, is *uniformization*, a standard exact construction for continuous-time Markov chains. Batching changes
only the order in which the random choices are sampled, not their joint distribution, and stopping at a
prescribed time is handled exactly as well (§4). Nothing is approximated, and nothing is rejected and
retried. Empirically, leapex and rebop (Gillespie's direct method) sample the same distribution: here are
$10^5$ runs of each on dimerization $`2M \rightleftharpoons D`$ from $`\#M = 1000`$, with the exact distribution
from the chemical master equation (made by `scripts/make_rebop_histogram.py`):

![Histograms of #D at time 0.5 from leapex and rebop, side by side, both matching the exact distribution](https://raw.githubusercontent.com/UC-Davis-molecular-computing/leapex/main/images/leapex_vs_rebop.svg)

## 1. Model and conventions

A CRN has $q$ species (written in uppercase: $A$, $B$, or a generic species $S$) and reactions
$1, \dots, m$. Reaction $r$ consumes $m_{r,S}$ molecules of species $S$ (its *reactant multiplicities*),
changes the counts by its *net change vector* $v_r \in ℤ^q$ (products minus reactants), has *order*
$o_r = \sum_S m_{r,S}$ (the number of reactant molecules), and has user rate constant $k_r$, written over
the arrow: $2A \xrightarrow{3} B$ has $k_r = 3$, and $2A \to B$ means $2A \xrightarrow{1} B$ (a rate
constant of 1 is left off). A *configuration* $\vec{x} \in ℕ^q$ gives the count $`\#S`$ of every species
$S$. With volume $V$ (default: total initial count $n$, as in `batss`), the propensity of reaction $r$ in
configuration $\vec{x}$ is

```math
\rho_r(\vec{x}) = \frac{k_r}{V^{o_r-1}} \prod_S (\#S)_{m_{r,S}},
```

where $(z)_m = z(z-1)\cdots(z-m+1)$ is the falling factorial ($(z)_0 = 1$). The propensity is the rate at
which $r$ occurs: in a short time interval of length $dt$, it occurs with probability about
$\rho_r(\vec{x}) \cdot dt$. The falling factorial counts the ways to pick the reactant molecules one after another (for
$2A \to \dots$, $`\#A`$ choices for the first $A$ and $`\#A - 1`$ for the second), and dividing by
$V^{o_r-1}$ makes reactions that need several molecules to meet slower in a larger volume; with the
default $V = n$, the time scale does not depend on $n$. This is the convention of both `batss` and
`rebop` (e.g. $2A \to \dots$ has propensity $`\frac{k_r}{V}\,\#A(\#A-1)`$; verified empirically for `batss`). The total
propensity $P(\vec{x}) = \sum_r \rho_r(\vec{x})$ is the rate at which *some* reaction occurs. Rate constants must be
finite and nonnegative and the volume finite and positive (if the default $V = n$ would be $0$, the user
must give $V$).

A reaction with $v_r = 0$ (such as $A \to A$ or $A + B \to A + B$) is a self-loop of the Markov chain:
it can occur but never changes the configuration, so dropping it does not change the law of the
configuration process, while keeping it would add to $U$ and $D$ below and shorten batches. The same holds
for a reaction with rate constant 0 (it never occurs, but would widen the box below). leapex drops both
kinds. Accordingly a configuration is *silent* when no reaction that changes it can occur.

It is convenient to write each propensity as a product of $o_r$ *linear factors*: one factor
$`\max(\#S - j, 0)`$ for every reactant copy, where $j = 0, 1, \dots, m_{r,S}-1$ enumerates the
copies of species $S$. The factor for copy $j$ counts the molecules still available for it once copies
$0, \dots, j-1$ have each taken one. For integer $`\#S \ge 0`$ the product of these clamped factors is
exactly the falling factorial (if $`\#S \lt m_{r,S}`$, one factor is exactly $0$: there are not enough
molecules for the reaction). Each factor is **nonnegative and nondecreasing** in $`\#S`$, hence so is $\rho_r$
in every coordinate: more molecules never make a reaction less likely. This monotonicity is what makes
the bounds of §2 cheap.

## 2. Propensity bounds over a batch

Before a batch, leapex computes a box that the configuration cannot leave while the batch needs bounds,
and bounds every propensity over that box. The batch then uses only the bounds, except at its one
exceptional attempt.

Fix the configuration $\vec{x}^0$ at the start of a batch and a maximum batch length $H \ge 1$ (the number of
real reactions the batch may contain). Let $h = H-1$ and, for each species $S$,

```math
d^-_S = \max_r \max(0, -v_{r,S}), \qquad d^+_S = \max_r \max(0, v_{r,S}),
```

the largest number of molecules of $S$ that a single reaction can remove, and the largest number it can
add. After $h$ reactions the count of $S$ has decreased by at most $h d^-_S$ and increased by at most
$h d^+_S$, so let

```math
\#S^{\mathrm{lo}} = \max(0,\; \#S^0 - h\,d^-_S), \qquad \#S^{\mathrm{hi}} = \#S^0 + h\,d^+_S
```

(computed with saturating 64-bit arithmetic: a corner that would overflow is replaced by the nearest
representable value, which is still a valid bound).

Why $h = H-1$ rather than $H$: bounds are used only at attempts (§3), and the $i$-th attempt of a
batch happens after $i-1 \le H-1$ reactions. Every configuration reachable from $\vec{x}^0$ by at most $h$
reactions lies in the box $[\vec{x}^{\mathrm{lo}}, \vec{x}^{\mathrm{hi}}]$, so by monotonicity

```math
l_r := \rho_r(\vec{x}^{\mathrm{lo}}) \;\le\; \rho_r(\vec{x}) \;\le\; \rho_r(\vec{x}^{\mathrm{hi}}) =: u_r
```

for every such $\vec{x}$. Define $L = \sum_r l_r$, $D = \sum_r (u_r - l_r)$, $U = L + D$ and $\delta = D/U = 1 - L/U$.
(If $H = 1$ the box is the single point $\vec{x}^0$ and $l = u = \rho(\vec{x}^0)$, $D = 0$.)

In words: $l_r$ is a rate that reaction $r$ is certain to have throughout the batch, and $u_r$ a rate
it cannot exceed. $L$ is the total certain rate, $D$ the total uncertain rate (the slack between the
bounds), $U$ the rate of the attempts of §3, and $\delta$ the fraction of attempts that are exceptional. The
narrower the box relative to the counts, the smaller $\delta$ and the longer the batches.

Catalysts are free: a species with $d^+_S = d^-_S = 0$ (e.g. the fuel species $A, B$ of the
Brusselator) contributes no uncertainty however small its count, because no reaction changes it. Species
that occur in no reactant set do not matter at all, because no propensity depends on them.

## 3. Attempts at rate $U$ (why it is exact)

*Attempts* happen at random times, forming a *Poisson process* of rate $U$: in any short interval of
length $dt$ an attempt happens with probability about $U \cdot dt$, independently of the past, so the gaps
between consecutive attempts are independent exponential random variables with mean $1/U$. Each attempt
is an opportunity for a reaction.

At each attempt, with the current configuration $\vec{x}$ (which during a batch is always within $h$
reactions of $\vec{x}^0$), first flip a coin, then choose what the attempt does:

| coin | probability | then | probability, given the coin | effect |
|---|---|---|---|---|
| *typical* | $L/U = 1-\delta$ | reaction $r$ | $l_r / L$ | execute $r$ |
| *exceptional* | $D/U = \delta$ | reaction $r$ | $(\rho_r(\vec{x}) - l_r)/D$ | execute $r$ |
| | | *no reaction* | $(U - P(\vec{x}))/D$ | nothing |

These are valid probabilities precisely because of the bounds ($l_r \le \rho_r(\vec{x}) \le u_r$ for every $r$,
so every entry is nonnegative); the two sides of the coin sum to one, and so do the choices after each
side. The probability that an attempt executes reaction $r$ is

```math
\frac{L}{U}\cdot\frac{l_r}{L} + \frac{D}{U}\cdot\frac{\rho_r(\vec{x}) - l_r}{D} = \frac{\rho_r(\vec{x})}{U},
```

so reaction $r$ occurs at rate $U \cdot \rho_r(\vec{x})/U = \rho_r(\vec{x})$: this is standard Poisson
*thinning*, and the resulting process is exactly the continuous-time Markov chain (CTMC) of the CRN.
(Thinning: keeping each event of a Poisson process of rate $U$ independently with probability $p$ leaves
a Poisson process of rate $pU$. Simulating a CTMC with attempts at a rate at least every state's total
rate, letting the surplus attempts do nothing, is called *uniformization*.)

The coin's probabilities ($L/U$ and $\delta$) do not depend on $\vec{x}$, and neither does the choice of reaction
after the coin comes up typical; only what an exceptional attempt does depends on $\vec{x}$. In words: the *label*
of an attempt (typical or exceptional, and for a typical attempt, which reaction) is drawn with probabilities that
are fixed for the whole batch; only *resolving* an exceptional attempt requires the current configuration.
Consequently:

1. The labels typical/exceptional of successive attempts are independent coin flips (i.i.d. Bernoulli),
   so the number $G$ of typical attempts before the first exceptional one is $\mathrm{Geometric}(\delta)$:
   $\Pr[G \ge j] = (1-\delta)^j$.
2. Conditioned on being typical, an attempt's reaction is $r$ with probability $l_r / L$, independently
   of everything else. So the counts of the reactions of the first $J$ typical attempts (how many of
   the $J$ execute reaction $r$, for each $r$) are $\mathrm{Multinomial}(J; l_1/L, \dots, l_m/L)$, and their order never needs to be
   known: only their net effect $\sum_r S_r v_r$ on the configuration.
3. Attempt times are independent of the outcomes. The $k$-th attempt occurs at time
   $T_k \sim \mathrm{Erlang}(k, \text{rate } U)$ (a sum of $k$ independent
   exponential gaps), and conditioned on $T_k$ the earlier $k-1$ attempt times are distributed as sorted
   i.i.d. $\mathrm{Uniform}(0, T_k)$ samples: given when the $k$-th attempt happens, the earlier attempts are
   scattered uniformly before it.

## 4. One batch

A batch samples, in this order: how many attempts it contains ($k$), when its last attempt happens ($T$), how
many times each reaction occurs among its typical attempts ($S$), and how its final exceptional attempt, if
any, is resolved. Given $\vec{x}^0$, time $t$, end time $t_{\mathrm{end}}$ and $H$ (with $P(\vec{x}^0) \gt 0$):

```
compute l, u (§2);  L = sum_r l_r,  D = sum_r (u_r - l_r),  U = L + D,  δ = D/U
G = infinity if D == 0 else Geometric(δ)    # typical attempts before the first exceptional attempt
J = min(G, H)                               # typical attempts in this batch
k = H if J == H else J + 1                  # attempts in this batch: the last is exceptional if J < H
T = Erlang(k, rate U)                       # time of attempt k, relative to t
if t + T > t_end:                           # the batch straddles t_end
    M = Binomial(k - 1, (t_end - t)/T)      # attempts strictly before t_end (all typical)
    S_1,...,S_m = Multinomial(M, l_1/L, ..., l_m/L);  x += sum_r S_r v_r
    t = t_end;  return
S_1,...,S_m = Multinomial(J, l_1/L, ..., l_m/L);  x += sum_r S_r v_r     # J typical attempts, order irrelevant
t += T
if J == H:  return                          # no exceptional attempt
# one exceptional attempt, at the current x
pick r with probability (u_r - l_r)/D
with probability (ρ_r(x) - l_r)/(u_r - l_r):  execute r          # exceptional reaction
otherwise (no reaction):                                         # skip straight to next reaction
    Z = Exponential(P(x))
    if t + Z > t_end:  t = t_end;  return
    t += Z;  execute r' chosen with probability ρ_r'(x)/P(x)
```

**Why $J = \min(G, H)$, and why a batch with $G \ge H$ has no exceptional attempt.** Compare the batch with
the slow procedure it replaces: let attempts happen as in §3 and flip the coin at attempts $1, 2, \dots$ one at a time,
stopping at the first exceptional attempt or after attempt $H$, whichever comes first. The procedure must stop by
attempt $H$, because attempt $H+1$ would come after $H$ reactions, possibly outside the box, where the coin's
probabilities are unknown (§2). Let $J$ be the number of typical attempts it sees: the number of typical attempts among the next $H$
attempts that come before the first exceptional attempt. The flips are independent and
have the same probabilities, so for $j \lt H$ it sees $j$ typical attempts followed by an exceptional attempt $j+1$ with
probability $(1-\delta)^j\delta$, and it sees $H$ typical attempts and no exceptional attempt with probability
$(1-\delta)^H$. A sample $G \sim \mathrm{Geometric}(\delta)$, the number of flips that come up typical
before the first exceptional one in an unending sequence of flips, has

```math
\Pr[G = j] = (1-\delta)^j\,\delta \quad (0 \le j \lt H), \qquad \Pr[G \ge H] = (1-\delta)^H .
```

So $\min(G, H)$ has exactly the distribution of $J$, and the event $G \lt H$ is exactly the event that one of
the first $H$ attempts is exceptional: one sample of $G$ replaces up to $H$ coin flips. Hence:

* If $G \lt H$, the batch has $k = J + 1$ attempts, the last of them exceptional.
* If $G \ge H$, the slow procedure also sees $H$ typical attempts and stops; it never flips the coin of
  attempt $H+1$. The batch has $k = H$ attempts, all typical, and ends at the time $T$ of attempt $H$ with $H$
  reactions executed. What $G$ would say about attempt $H+1$ and later is discarded, since those flips are
  independent of the first $H$ and are not used.

In both cases the next batch starts where this one ended, with new bounds, attempt rate and probabilities
computed around the configuration it starts from. That is allowed because the construction of §3 is exact
for any attempt rate that bounds the propensities, and a batch ends at a time decided only by what has
happened so far (the stopping-time bullet below). By memorylessness, the next batch's attempts need nothing
from this one.

* The two-stage choice in the exceptional branch picks "reaction $r$" with probability
  $\frac{u_r-l_r}{D} \cdot \frac{\rho_r(\vec{x})-l_r}{u_r-l_r} = \frac{\rho_r(\vec{x})-l_r}{D}$ and "no reaction" with
  probability $\sum_r \frac{u_r - \rho_r(\vec{x})}{D} = \frac{U - P(\vec{x})}{D}$, i.e. exactly the conditional
  distribution of an exceptional attempt (this is the rejection step of RSSA, §8). The first stage picks
  the channel whose slack the attempt falls in; the second asks whether the current propensity actually
  reaches that far into the slack. It needs $\rho_r(\vec{x})$ for one channel only.
* After an attempt with no reaction the configuration is unchanged, so by memorylessness (an exponential waiting time does
  not depend on how long one has already waited) the remaining wait for the next real reaction is
  $\mathrm{Exp}(P(\vec{x}))$, and that reaction is $r'$ with probability $\rho_{r'}(\vec{x})/P(\vec{x})$: one ordinary
  Gillespie step. Thus every batch that does not hit $t_{\mathrm{end}}$ executes at least one real
  reaction and at most $H$. (Ending the batch right after the attempt with no reaction would also be exact,
  since that too is a stopping time, see below; the Gillespie step guarantees that every batch makes progress, and it
  keeps the number of reactions in a batch equal to $\min(G+1, H)$, which §5 uses.)
* Every attempt of the batch happens in a configuration reached by at most $H-1$ reactions from $\vec{x}^0$
  (attempt $i \le k \le H$ happens after $i-1$ reactions), so the bounds are valid wherever they are used.
  The Gillespie step after an attempt with no reaction uses exact propensities and needs no bounds.
* The batch ends at a *stopping time* of the construction (a time decided by what has happened so far,
  without looking ahead): the last real reaction, or $t_{\mathrm{end}}$. So the next batch may start
  afresh from the current configuration with new bounds. (More precisely: given the whole history of the
  construction, attempt times and labels included, each reaction $r$ fires at rate $\rho_r(\vec{X}(t^-))$ at every
  instant, and every decision to end a batch or choose the next $H$ uses only the past; so the
  concatenated batches form the CTMC.) Knowing $G \ge H$ reveals nothing about attempts after attempt $H$
  (labels are i.i.d.).
* **Stopping at $t_{\mathrm{end}}$.** The batch *straddles* $t_{\mathrm{end}}$ when its last attempt would
  come after $t_{\mathrm{end}}$. Then by fact 3 the number of attempts before $t_{\mathrm{end}}$ is
  $\mathrm{Binomial}(k-1, (t_{\mathrm{end}}-t)/T)$ (each of the $k-1$ earlier attempts independently falls
  before $t_{\mathrm{end}}$ with that probability), and all of them are typical. If the extra wait $Z$
  after an attempt with no reaction overshoots, nothing else happens before $t_{\mathrm{end}}$. Either way the configuration at
  $t_{\mathrm{end}}$ has exactly the right distribution; information about the future that was sampled
  along the way is discarded, which is harmless because the future depends on the past only through the
  configuration at $t_{\mathrm{end}}$. No rejection sampling is involved.
* The choice of $H$ (below) depends only on $\vec{x}^0$ and on earlier batches, never on randomness drawn
  in the current batch, so it cannot bias the result. Any $1 \le H \le H_{\max}$ is correct; $H$ only
  affects speed. (The cap $H_{\max} = 2^{40}$ keeps $H$ and the sampler parameters in the range where
  integer conversions are exact and the samplers' accuracy is established; see §6.)
* With $H = 1$ the batch is exactly one Gillespie direct-method step.
* Every reaction executed by a typical attempt has $l_r \gt 0$, i.e. is applicable everywhere in the box, so applying the
  multinomial counts $S_r v_r$ one reaction type at a time, in any order, never makes a count
  negative (the total consumption of each species is at most what $H$ reactions can consume, which
  the box guarantees is available). The exceptional reaction has $\rho_r(\vec{x}) \gt l_r \ge 0$, and the
  Gillespie step after an attempt with no reaction has $P(\vec{x}) \gt 0$ (either $P(\vec{x}) \ge L \gt 0$, or $L = 0$, which forces
  $G = 0$ and $\vec{x} = \vec{x}^0$), so both are applicable too.

No step anywhere rejects-and-retries or discards a sampled reaction.

## 5. Choosing $H$

The trade-off: a longer batch can contain more reactions, but it needs a wider box, so $\delta$ grows
roughly in proportion to $H$, and a batch ends at its first exceptional attempt, which comes after about
$1/\delta$ attempts. If $H \delta \ll 1$, batches almost always run to their full length $H$, and a larger
$H$ would give longer batches at no cost. If $H \delta \gg 1$, batches almost always end at an exceptional
attempt well before $H$, and a smaller $H$ would give a narrower box, a smaller $\delta$, and therefore
*longer* batches. The best choice lies in between, at about one expected exceptional attempt per batch.

Quantitatively, the number $K$ of real reactions in a batch is $\min(G+1, H)$ (ignoring
$t_{\mathrm{end}}$): the reactions of the typical attempts, plus one more if the batch ends with an exceptional attempt.
Its expected value is

```math
\mathrm{E}[K] = \sum_{j=0}^{H-1} (1-\delta)^j = \frac{1-(1-\delta)^H}{\delta},
```

and a batch costs $O(m)$ regardless of $H$ (one geometric, one multinomial over the channels with
$l_r \gt 0$, one Erlang variate, at most one exceptional attempt and one Gillespie step). For large counts,
$\delta(H) \approx \kappa (H-1)$, where $\kappa = O(1/Q)$ (the uncertainty added per reaction of
look-ahead) depends on the state and $Q$ is the scale of the relevant counts. Writing $y = H \delta(H)$
(the expected number of exceptional attempts among $H$ attempts), $\mathrm{E}[K] \approx (1-e^{-y})/\sqrt{\kappa y}$,
which is maximized at $y \approx 1.26$ and is flat near its maximum. So we aim for $H \delta(H) \approx c$
with a tunable target $c$ (`target_exceptions`, default $1$; 4 for multibatches, §11), giving $H = \Theta(\sqrt{Q})$ and
$\mathrm{E}[K] = \Theta(\sqrt{Q})$ reactions per $O(m)$ work.

The controller is multiplicative and cheap: each batch starts from the $H$ suggested by the previous
batch; after computing the bounds it computes $y = H\delta$; if $y \gt 3c$ the bounds are recomputed with
$H \leftarrow \max(1, \min(H-1, \lfloor H\sqrt{c/y} \rfloor))$ (this is rare: only after the
configuration changes abruptly); the suggestion for the next batch is $H \min(\sqrt{c/y}, 2)$ (or $2H$
if $y = 0$, e.g. when $D = 0$), clamped to $[1, H_{\max}]$. Since $y$ grows roughly like $H^2$, the
factor $\sqrt{c/y}$ is the correction that would bring $y$ to $c$ in one step, and the factor 2 limits
how fast $H$ can grow. The fixed point $y = c$ reaches at least 99% of the value of $\mathrm{E}[K]$ at
the best $H$ on all five benchmark CRNs, and the iteration contracts locally whenever
$y \propto H^\alpha$ with $\alpha \lt 4$.

### Gillespie steps where batches would be short

A batch costs several times as much as one Gillespie direct-method step (bounds, a geometric, an Erlang
and a multinomial variate, plus usually an exceptional attempt), so when even the best batch yields only a
few reactions (typically because a species with a large share of the total propensity has a small count,
as $X_1$ in the troughs of the Oregonator) Gillespie steps are cheaper per reaction. Before each batch,
leapex computes $\mathrm{E}[K] = (1-(1-\delta)^H)/\delta$ from the bounds already in hand, without sampling.
If it is below a threshold $\theta$ (`direct_threshold`, default 5, measured on the benchmark CRNs), leapex
takes a block of 32 Gillespie steps instead, then evaluates the bounds again (which also keeps adapting
the suggested $H$). It returns to batches when $\mathrm{E}[K]$ exceeds $1.25 \theta$; the gap between the
two thresholds (*hysteresis*) keeps leapex from switching back and forth when $\mathrm{E}[K]$ hovers near
$\theta$. For long batches the exact evaluation is skipped: since $\mathrm{E}[K] \ge H(1-e^{-y})/y$ and
$y \le 3c$ after the controller, $H \ge 3c\theta/(1-e^{-3c})$ already guarantees
$\mathrm{E}[K] \ge \theta$. The decision depends only on the current configuration and on earlier steps,
and both kinds of step are exact, so any mixture of them is exact. With `direct_threshold=0` leapex runs
the batch algorithm alone. Multibatches apply this rule to the single batch the controller would choose
for them (§11).

## 6. Numerics: why no extended precision is needed

*Cancellation* is the loss of accuracy when two nearly equal rounded numbers are subtracted: the leading
digits cancel, and what remains is mostly rounding error. `batss` needed `f128` because it evaluated the
cumulative distribution of collision-free run lengths in a regime where the answer is a tiny difference
of huge, nearly equal quantities. Nothing here has that structure.

**Differences of propensities** ($u_r - l_r$ and $\rho_r(\vec{x}) - l_r$) are small differences of large
products, but they are never computed by subtracting two rounded products. With $f_i \ge g_i \ge 0$ the
linear factors at the two configurations,

```math
\prod_i f_i - \prod_i g_i = \sum_i \Big(\prod_{j \lt i} g_j\Big)(f_i - g_i)\Big(\prod_{j \gt i} f_j\Big).
```

The identity replaces the factors' values at one configuration by their values at the other, one factor
at a time. Each $f_i - g_i$ is an exact integer difference and every term is nonnegative. So these
differences are computed to a few ulps (units in the last place, about $10^{-16}$ relative for `f64`) of *relative*
accuracy, are never negative, and are exactly zero when the two configurations agree on the relevant
species. The other quantities are just as benign:

* $\delta = D/U$ is a ratio of two such accurately computed nonnegative sums ($U = L + D$, so the
  outcome probabilities are consistent by construction).
* $G = \lfloor E / (-\ln(1-\delta)) \rfloor$ with $E \sim \mathrm{Exp}(1)$, where $\ln(1-\delta)$ is
  computed as `ln_1p(-delta)`, accurate for $\delta$ down to the smallest positive double.
* The multinomial is sampled by conditional binomials with suffix sums of $l_r$ (no subtractive
  cancellation); Erlang variates (gamma variates with integer shape) and exponential variates come from `rand_distr`
  (Marsaglia–Tsang, ziggurat).
* Counts are exact 64-bit integers; propensities are `f64` and only need relative accuracy.

**Binomial variates.** `rand_distr` 0.5.1's binomial sampler (BINV, an inversion method, for $np \lt 10$;
BTPE, a rejection method, otherwise) has two cancellations whose error grows like $n \cdot 2^{-54}$: BINV
computes $(1-p)^n$ as `q.powf(n)` with $q = 1-p$ already rounded, and BTPE's final test takes logarithms
of ratios close to 1 that are then multiplied by about $n$. At $n \approx 2^{40}$ (reachable when all
propensities are constant, so nothing limits $H$) this is an error of about $10^{-4}$ per variate; at
$n = 2^{50}$ we measured 6.7% too many zeros. In addition its BTPE region 3 truncates left-tail candidates
in $(-1, 0)$ to 0 instead of rejecting them (the reference algorithm takes the floor), which roughly
doubles $\Pr[X=0]$ just above $np = 10$ (measured: $z = +61$ over $10^8$ draws). leapex therefore uses a
copy of that sampler ([`src/binomial.rs`](src/binomial.rs)) with plain-`f64` fixes:
$(1-p)^n = \exp(n \cdot \mathrm{ln1p}(-p))$, and $\ln(f_1/x_1)$, $\ln(z/w)$ computed as
$\mathrm{ln1p}$ of exact integer differences over $x_1$, $w$; plus the floor in region 3 and a
floating-point range check in region 4 (where upstream can panic on a uniform variate of exactly 0).

**Floating-point invariants the implementation keeps.**
(i) The straddle test is `!(t + T < t_end)`, with the fraction $(t_{\mathrm{end}}-t)/T$ clamped to
$[0, 1]$ (when $\mathrm{fl}(t+T) = t_{\mathrm{end}}$ but $t + T \lt t_{\mathrm{end}}$ exactly, the
unclamped fraction can exceed 1; dropping an attempt that falls an ulp before $t_{\mathrm{end}}$ is an
ulp-level timing error). (ii) Categorical scans draw $\xi \in [0,1)$, return the first index whose
running sum exceeds $\xi$ times the total (accumulated in the same order), skip zero weights, and fall
back to the last positive weight. (iii) The multinomial skips zero weights and stops once nothing
remains. (iv) $u_r - l_r$ and $\rho_r(\vec{x}) - l_r$ come from one routine with identical operation order, so
$0 \le \rho_r(\vec{x}) - l_r \le u_r - l_r$ holds exactly under rounding, and neither is ever formed by
subtraction.

The remaining floating-point error is the same kind of error (a few ulps in a probability) that any
`f64` Gillespie implementation, including `rebop`, makes on every step.

## 7. Complexity

Assume constant numbers of species and reactions, constant stoichiometry, and that the counts of the
species that matter stay $\ge Q$. Then $\kappa = \Theta(1/Q)$, $H = \Theta(\sqrt Q)$, each batch costs
$O(1)$ and simulates $\Theta(\sqrt Q)$ reactions in expectation, so simulating $\ell$ reactions costs
$O(1 + \ell/\sqrt Q)$ expected time. For example, $t$ units of time of a CRN with $\Theta(n)$
total propensity cost $O(t\sqrt n)$ rather than Gillespie's $O(t n)$. When some relevant count is
small, $H$ shrinks automatically, and once batches would be shorter than about 5 reactions leapex switches
to Gillespie steps (§5), so it is never much slower than the direct method. §8 compares this with the
complexity of related algorithms.

## 8. Related exact algorithms

leapex belongs to a family of *exact* simulation algorithms. Like Gillespie's direct method
([Gillespie 1977](https://doi.org/10.1021/j100540a008)), each of them samples trajectories from
precisely the distribution of the CRN's continuous-time Markov chain (the solution of its chemical master
equation), up to floating-point rounding. That sets them apart from
[tau-leaping](https://en.wikipedia.org/wiki/Tau-leaping) ([Gillespie 2001](https://doi.org/10.1063/1.1378322))
and its relative R-leaping ([Auger, Chatelain & Koumoutsakos 2006](https://doi.org/10.1063/1.2218339)),
which also execute many reactions per step, but do so by *assuming* that the propensities stay constant
during the step (for a fixed time $\tau$, or for a fixed number $H$ of reactions). That assumption
introduces an error that depends on the step size and does not average out over many runs, and in their
basic forms these methods can even drive counts negative. The exact algorithms below start from the same
intuition, that propensities change little over a short stretch of a simulation, but instead of ignoring
the change they bound it and correct for it exactly, by rejection or by thinning.

| | Gillespie direct method | RSSA | ER-leap | batss | leapex |
|---|---|---|---|---|---|
| reactions per step | 1 | 1 | exactly $H$ | random, about $\sqrt n$ | random, about $\sqrt Q$ |
| sampled together | (nothing) | (nothing) | $H$ reactions proposed from upper bounds, accepted or rejected as a whole | a collision-free run of a transformed CRN | the typical attempts |
| needs the configuration | every step | candidates that fail the cheap test (one propensity) | proposals that fail the cheap test (replay of $H$ reactions, may be rejected) | the collision | the exceptional attempt (one propensity); it ends the batch |
| work per reaction, large counts | constant | constant | about $Q^{-1/3}$ | about $(\log n)/\sqrt n$, divided by the fraction of active reactions | about $Q^{-1/2}$ |
| extended precision | no | no | no | `f128` | no |

Here $n$ is the total count and $Q$ the scale of the counts that matter for the propensity bounds (§7).

### RSSA

The rejection-based SSA ([Thanh, Priami & Zunino 2014](https://doi.org/10.1063/1.4896985)) simulates one
reaction at a time, like Gillespie's algorithm, but avoids recomputing propensities after every reaction.
It keeps a *fluctuation interval* around the configuration (for instance, each count within 10% of its
value when the interval was set) and bounds every propensity over it, $l_r \le \rho_r(\vec{x}) \le u_r$ in our
notation. Each step proposes a candidate reaction $r$ with probability $u_r/U$ and accepts it with
probability $\rho_r(\vec{x})/u_r$, in two stages: a uniform variate below $l_r/u_r$ accepts at once, without
computing $\rho_r(\vec{x})$; otherwise $\rho_r(\vec{x})$ is computed and compared. Every proposal, accepted or not, takes an
$\mathrm{Exp}(U)$ amount of time, so the time to the accepted reaction after $j$ proposals is
$\mathrm{Erlang}(j, U)$. The bounds are recomputed only when a count leaves its interval. That is what
saves work in large networks, where updating propensities after every reaction dominates the cost of the
direct method. The paper also extends the method to reactions with delays.

leapex's attempts are exactly RSSA's stream of proposals (rate $U$, reaction $r$ proposed with probability
$u_r/U$). A typical attempt is a proposal accepted by RSSA's cheap test, an exceptional attempt is one that
needs $\rho_r(\vec{x})$, and an exceptional attempt with no reaction is a rejection; leapex's two-stage
resolution of an exceptional attempt (§4) is
RSSA's acceptance test, restricted to proposals that failed the cheap test. The difference is what is
done with this structure. RSSA examines proposals one at a time and checks after every reaction whether
the configuration has left the fluctuation interval, so its cost remains proportional to the number of
reactions. leapex replaces the fluctuation interval by the box of configurations reachable within the
batch (§2), which the configuration cannot leave while the batch needs bounds. Then the outcomes of the
cheap test do not depend on the configuration at all, and a whole run of accepted proposals can be
sampled at once.

### ER-leap

ER-leap, for "exact R-leap" ([Mjolsness, Orendorff, Chatelain & Koumoutsakos 2009](https://doi.org/10.1063/1.3078490);
[free version](https://pmc.ncbi.nlm.nih.gov/articles/PMC2852436/)), is leapex's closest relative. Each
step executes exactly $H$ reactions, and its bounds are essentially leapex's: each count after $j$ of the
$H$ reactions is bounded by $`\#S + j \min_r v_{r,S}`$ and $`\#S + j \max_r v_{r,S}`$, which is the box of
§2. In our notation, a step proposes the counts $S$ of its $H$ reactions from
$\mathrm{Multinomial}(H, u_1/U, \dots, u_m/U)$ and their total duration $\tau$ from $\mathrm{Erlang}(H, L)$, and accepts
the whole proposal at once with probability

```math
\underline{P} = \prod_r \left(\frac{l_r}{u_r}\right)^{S_r} e^{-\tau D}.
```

Otherwise it samples an order of the $H$ reactions and their individual waiting times, replays them with
exact propensities, and then either accepts the proposal or rejects it and starts over with a new one.
$H$ is adjusted by $\pm 1$ at a time to keep the early-acceptance probability near $1 - 1/H$, which
balances the constant cost of a proposal against the $O(H)$ cost of a replay. Compared with leapex:

* **A failed cheap test.** In ER-leap it costs a replay of all $H$ reactions and may discard the whole
  proposal; in leapex it costs one propensity evaluation (plus at most one Gillespie step) and merely ends
  the batch, so no work is ever discarded. This changes the asymptotics. ER-leap's early-rejection
  probability $1 - \underline{P}$ is about $2H\delta$, which grows like $H^2/Q$ (each of the $H$ proposed
  reactions sees a box whose width is proportional to $H$), and keeping it near $1/H$ limits $H$ to about
  $Q^{1/3}$ and the work per reaction to about $Q^{-1/3}$. The paper measured CPU times growing like
  $n^{0.65}$ and $n^{0.58}$ on its two scaling benchmarks (a Galton–Watson process and a dimerization),
  against $n^{0.99}$ and $n^{0.86}$ for SSA. leapex expects about one exceptional attempt per batch, at no
  extra cost, so $H \approx \sqrt Q$ and the work per reaction is about $Q^{-1/2}$.
* **Batch length.** An ER-leap step contains exactly $H$ reactions; a leapex batch contains a random number
  between 1 and $H$ (unless it reaches $t_{\mathrm{end}}$), because it stops at its first exceptional
  attempt.
* **Time.** ER-leap proposes durations from an Erlang distribution with the *lower* total rate $L$ and
  corrects for that with the factor $e^{-\tau D}$ in its acceptance probability. In leapex the elapsed time
  is simply the time of the last attempt, with attempts at the *upper* total rate $U$; the attempts with
  no reaction account for the slack, so no correction is needed.
* **Stopping at a prescribed time.** The order of the reactions in an ER-leap step is not sampled when
  the step is accepted early, so the configuration at a time inside a step is not available. The paper
  notes that observing at fixed times through such steps creates "a small but nonzero bias", which it
  reduces by switching to single SSA steps shortly before each observation time. leapex stops exactly at
  $t_{\mathrm{end}}$ by the binomial step of §4.

### batss

batss ([Petrack & Doty 2027](https://arxiv.org/abs/2508.04079)) adapts the batching algorithm of
[Berenbrink et al. (2020)](https://arxiv.org/abs/2005.03584) for population protocols. It chooses
reactions the way a population protocol chooses interacting agents: by drawing the reactant *molecules*
uniformly at random. For that to simulate a general CRN, batss first transforms it into a *uniformly
reactive* CRN. A catalyst species $K$ is added to lower-order reactions so that every reaction has the
same order. An inert species $W$ is added to products so that every reaction changes the total count by
the same amount. And *passive* reactions, which only produce $W$, are added so that every multiset of reactants has the same total rate constant. A batch is then a
*collision-free run*: a sequence of reactions in which no molecule takes part twice. Its length has a
birthday-problem distribution with mean $\Theta(\sqrt n)$ and is sampled by a binary search over its
cumulative distribution function; how many times each reaction occurs in the run is sampled by
multivariate hypergeometric draws ($\Theta(q^o)$ of them for $q$ species and order $o$); and the
*collision*, the first reaction that reuses a molecule, is sampled individually. Because the total
propensity of the transformed CRN depends only on the total count, the duration of a run is a sum of
exponentials with different rates (a hypoexponential distribution). The paper shows how to sample it
exactly; the implementation uses a close gamma approximation, which affects only the timestamps, and
those negligibly.

batss and leapex have the same overall shape. Each batch is a run of about $\sqrt n$ reactions whose order
does not matter, sampled with a few random variates, and it ends with the first event that needs the
actual configuration (a collision in batss, an exceptional attempt in leapex), which is then handled
individually. They differ in *why* the order does not matter: in batss the reactions of a run involve
disjoint sets of molecules, while in leapex they are executed by typical attempts, whose probabilities are the same
in every configuration the batch can reach. Consequences:

* **Passive reactions.** batss spends part of every batch on passive reactions, which do not change the
  original CRN's configuration. When the fraction of active reactions is small, as on the Oregonator
  (whose rate constants span four orders of magnitude) and on order-3 CRNs such as the Brusselator (where
  most possible triples of reactant species match no reaction), batss is no faster than Gillespie's
  algorithm. leapex simulates only reactions of the original CRN.
* **What limits the batch length.** A batss run ends when a molecule is reused, which depends on the
  total count $n$, including the added $K$ molecules. A leapex batch ends when the propensities have become
  too uncertain, which depends on the counts of the species whose changes affect propensities. Catalysts
  cost nothing however few they are (§2), but a frequently used reactant with a small count forces short
  batches, and then leapex falls back to Gillespie steps (§5).
* **Work per batch.** batss: $\Theta(q^o)$ hypergeometric draws, plus the binary search for the run
  length and the duration. leapex: $O(m)$ for $m$ reactions (the bounds, one multinomial over the
  reactions, and a few scalar variates).
* **Numerics.** batss's binary search compares a uniform variate with the cumulative distribution of
  the run length, a tiny difference of huge, nearly equal quantities, which it evaluates in quad
  precision (`f128`). leapex needs no extended precision (§6).

## 9. Possible extensions (exact, not implemented)

An independent review of this design identified the following refinements. All keep the algorithm
exact; none is needed for the five benchmark CRNs of the batss paper, but the first matters a great deal
for CRNs with few-copy species that change rarely (genes, promoters, enzymes).

* **Batch-ending reactions.** The bounds only need to hold where attempts happen, and every attempt
  happens after at most $H-1$ reactions, all executed by *typical* attempts. Choose (from $\vec{x}^0$ and
  the past only) a set $Z$ of reactions whose occurrence at a typical attempt ends the batch, like an
  exceptional attempt does. Then the box only
  needs $d^\pm_S$ over reactions outside $Z$, so species changed only by $Z$-reactions get a point box.
  The run length becomes $\mathrm{Geometric}(\delta_Z)$ with $\delta_Z = (D + L_Z)/U$, the counts of the
  typical attempts are a multinomial over $l_{\notin Z}$, and the batch-ending attempt executes a
  $Z$-reaction with probability $L_Z/(D + L_Z)$ (chosen $\propto l_r$) or is exceptional otherwise. The special case
  $Z = \lbrace r : l_r = 0 \rbrace$ is free. Estimated gains: on a one-gene expression model such as the
  telegraph model of the README's benchmark, from about 1.25 reactions per batch (measured with
  `direct_threshold=0`; by default leapex takes Gillespie steps there) to $\Theta(\sqrt{M})$ (20-200 for
  $M$ between $10^3$ and $10^5$ mRNA); +8% on the Oregonator (with $Z = \lbrace 2X_1 \to \emptyset \rbrace$, which alone sets $d^-_{X_1} = 2$);
  under 0.3% on the other benchmark CRNs.
* **A tighter scalar upper bound.** The thinning argument needs $l_r \le \rho_r(\vec{x})$ per channel but only
  $U \ge P(\vec{x})$ in total; $\sum_r \rho_r(\vec{x}^{\mathrm{hi}})$ assumes every reactant is at its maximum at once,
  which conservation laws often rule out. $U' = \min(\sum_r u_r, P(\vec{x}^0) + h\Gamma)$, with $\Gamma$ a
  bound on the increase of $P$ per reaction within the box, is also valid; estimated gains of 5-17% in
  reactions per batch (Dimerization, Lotka-Volterra, Rössler, Brusselator), at the price of evaluating
  all $\rho_r(\vec{x})$ at an exceptional attempt and one subtraction that is not cancellation-free (harmless).
* **Per-species budgets** (stopping when some species has changed $h_S \lt h$ times) need a first-passage
  rule on the label sequence; in the Oregonator two thirds of reactions change each species, so the
  estimated gain is at most about 1.2x.

## 10. How the implementation is verified

* `tests/test_exactness.py` compares the distribution of the configuration at a fixed time with exact
  distributions (closed forms, or the CME solved by a matrix exponential) by chi-square tests, for a dozen
  CRNs with first- to third-order reactions, reversible reactions, catalysts, null reactions and open
  systems, each under settings that force every branch: the default, batches only, fixed
  $H \in \lbrace 2, 9, 10^4 \rbrace$, a large $c$, and the reference Gillespie method; also with many
  intermediate stops, and against rebop.
* `scripts/mutation_test.py` builds variants of the batch step with deliberately introduced subtle bugs
  (an attempt rate 2% too high, bounds valid for one reaction too few, an off-by-one in the attempt
  count, attempt times before the stop that are not quite uniform, ...) and checks that the exactness tests catch every one.
* The Rust unit tests check the bounds along random walks over reachable configurations, the
  cancellation-free differences at counts near $10^{15}$, and the samplers (including the binomial
  regressions of §6).
* An independent review re-derived the exactness argument, brute-forced the bounds over about 24,000
  small cases (a CRN, a configuration and an $H$) with exact integers, and compared a separate
  transcription of §4-§5 with exact CME distributions over about $10^8$ sample paths, finding no discrepancy.
* Multibatches (§11) are tested the same way. `tests/test_exactness.py` also runs every CRN with
  multibatches (adaptive, batches only, fixed $H \in \lbrace 2, 9, 100 \rbrace$, and $c = 64$), and their
  counters confirm that lookups, revealed slots, settlements and lookups into settled slots all occur. A
  Rust unit test compares the mean and variance with the binomial laws of $A \to \emptyset$ and
  $A \rightleftharpoons B$ for fixed $H$ from 2 to 1000 and several targets. `scripts/mutation_test.py` adds
  nine multibatch mutants (a lookup that treats the current attempt's own slot as an earlier one, an
  off-by-one in a slot coin or in a lookup into settled slots, a hard attempt's slot left out of the settled
  slots, revealed slots counted again by the final multinomial, ...).

## 11. Multibatches (optional)

A batch ends at its first exceptional attempt because resolving that attempt needs the configuration where
it happens, so the typical attempts before it must be applied first; continuing the batch would cost one
multinomial per exceptional attempt. With the option `multibatch` (off by default), leapex runs
*multibatches* instead. A multibatch consists of exactly $H$ attempts (fewer if it reaches
$t_{\mathrm{end}}$), all inside the box of §2, and decides its exceptional attempts one after another without
computing the configuration (except for the hard reactions below), so that without hard reactions it
needs only one multinomial however many exceptional attempts it contains. This is the counterpart of the
*multibatching* of [Berenbrink et al. (2020)](https://arxiv.org/abs/2005.03584), implemented in ppsim
([Doty & Severson 2021](https://doi.org/10.1007/978-3-030-85633-5_16)), in which a batch of a
population-protocol simulation does not end at its first collision but continues with further
collision-free runs. Like a batch, a multibatch computes the bounds once and draws one Erlang variate and
one multinomial, and each exceptional attempt adds only a few random draws. A multibatch can therefore
afford several exceptional attempts: by default the controller aims for $y = H\delta \approx 4$.

```
compute l, u (§2) and the hard reactions (below);  L, D, U, δ as in §2
T = Erlang(H, rate U)                          # time of attempt H, relative to t
if t + T > t_end:                              # the multibatch straddles t_end
    M = Binomial(H - 1, (t_end - t)/T);  t_next = t_end     # attempts before t_end
else:
    M = H;  t_next = t + T
i = 0;  b = 0                                  # slots 1..b are settled (applied to x)
loop:                                          # the exceptional slots, in increasing order
    i = i + G + 1, where G = infinity if D == 0 else Geometric(δ)
    if i > M:  break
    pick r with probability (u_r - l_r)/D
    if r is hard:
        Settle(i - 1)                          # x is now the configuration before attempt i
        with probability (ρ_r(x) - l_r)/(u_r - l_r):  execute r
        b = i
    else:
        DecideByLookups(r)                     # below; records the outcome of slot i
Settle(M);  t = t_next

Settle(b'):                                    # applies slots b+1..b' to x
    S_1,...,S_m = Multinomial(number of typical slots in b+1..b' not yet revealed, l_1/L, ..., l_m/L)
    x += sum_r S_r v_r
    apply the revealed typical slots in b+1..b', then the exceptional slots in b+1..b' in slot order
    b = b'
```

### Slot lookups

Number the attempts of a multibatch $1, \dots, H$ (its *slots*), and let $\Delta_j \in ℤ^q$ be the change made
by the attempt in slot $j$: $v_r$ if it executes reaction $r$, and $0$ if it executes no reaction. Attempt $i$
happens in the configuration $\vec{x}^0 + \sum_{j \lt i} \Delta_j$, and every $\Delta_{j,S}$ lies in
$[-d^-_S, d^+_S]$. Take a species $S$ whose lower corner is not clamped at 0, i.e. $`\#S^0 \ge h\,d^-_S`$, so
that its box has width $`w_S = \#S^{\mathrm{hi}} - \#S^{\mathrm{lo}} = h(d^-_S + d^+_S)`$. Setting
$\Delta_j = 0$ for $j \ge i$ (those attempts have not happened yet), the count of $S$ at attempt $i$
satisfies

```math
\frac{\#S - \#S^{\mathrm{lo}}}{w_S} = \frac{1}{h} \sum_{j=1}^{h} \frac{d^-_S + \Delta_{j,S}}{d^-_S + d^+_S},
```

an average of $h$ numbers in $[0, 1]$. So a coin that comes up heads with probability
$`(\#S - \#S^{\mathrm{lo}})/w_S`$ needs only one slot: pick $j$ uniformly from $1, \dots, h$, then flip a coin
with probability $(d^-_S + \Delta_{j,S})/(d^-_S + d^+_S)$. One uniform integer $z \in [0, w_S)$ supplies both
choices: $j = \lfloor z/(d^-_S + d^+_S) \rfloor + 1$, and the coin is heads if
$z \bmod (d^-_S + d^+_S) \lt d^-_S + \Delta_{j,S}$ (the remainder is uniform and independent of $j$). This is a
*slot lookup*. It needs $\Delta_j$, which is available when attempt $i$ is decided:

* If $j \ge i$, then $\Delta_j = 0$.
* If $j \lt i$ and slot $j$ is exceptional, its outcome is already decided, because exceptional slots are
  decided in increasing order.
* If $j \lt i$ and slot $j$ is typical, its reaction is $r$ with probability $l_r/L$, independently of
  everything else (§3, fact 2). So it can be drawn when a lookup first lands on slot $j$ (the slot is then
  *revealed*) and kept for later lookups. Which slots are revealed depends only on independent uniforms
  and on the reactions of slots revealed before, so the typical slots that are never revealed still choose
  their reactions independently with probabilities $l_r/L$, and one multinomial applies them all at the end.

### Deciding an exceptional attempt

As in §4, an exceptional attempt picks reaction $r$ with probability $(u_r - l_r)/D$, and then must execute
$r$ with probability $(\rho_r(\vec{x}) - l_r)/(u_r - l_r)$. Write $\rho_r$ as $k_r/V^{o_r-1}$ times the product
of its linear factors $f_1, \dots, f_{o_r}$ (§1), $f_\phi$ being a factor of species $S_\phi$. Call $r$ *easy*
if $`\#S^0 \ge h\,d^-_S + m_{r,S} - 1`$ for every reactant $S$ of $r$. Then neither a factor of $r$ nor the
lower corner of a reactant is clamped at 0 anywhere in the box, so each factor is affine there:
$f_\phi = a_\phi + w_\phi\,p_\phi$, where $a_\phi \ge 0$ is its value at $\vec{x}^{\mathrm{lo}}$,
$w_\phi = w_{S_\phi}$, and $`p_\phi = (\#S_\phi - \#S_\phi^{\mathrm{lo}})/w_{S_\phi} \in [0, 1]`$ is the
probability of a slot lookup for $S_\phi$. The telescoping identity of §6, at $\vec{x}$ and at
$\vec{x}^{\mathrm{hi}}$ (where every $p_\phi = 1$), gives

```math
\frac{\rho_r(\vec{x}) - l_r}{u_r - l_r} = \sum_\phi \frac{t_\phi}{\sum_{\phi'} t_{\phi'}}\; p_\phi \prod_{\phi' \gt \phi} \frac{a_{\phi'} + w_{\phi'}\,p_{\phi'}}{a_{\phi'} + w_{\phi'}},
\qquad
t_\phi = \Big(\prod_{\phi' \lt \phi} a_{\phi'}\Big)\, w_\phi \Big(\prod_{\phi' \gt \phi} (a_{\phi'} + w_{\phi'})\Big),
```

and each fraction in the product equals $\frac{a_{\phi'}}{a_{\phi'} + w_{\phi'}} + \frac{w_{\phi'}}{a_{\phi'} + w_{\phi'}}\,p_{\phi'}$.
Hence:

```
DecideByLookups(r):                   # executes r with probability (ρ_r(x) - l_r)/(u_r - l_r)
    pick a factor φ with probability t_φ / sum_φ' t_φ'
    z = uniform integer in [0, w_φ)
    if not Lookup(S_φ, z):  return                                # no reaction
    for each factor φ' after φ:
        z = uniform integer in [0, a_φ' + w_φ')
        if z >= a_φ' and not Lookup(S_φ', z - a_φ'):  return       # no reaction
    execute r

Lookup(S, z):                         # heads with probability (#S - #S^lo)/w_S at attempt i
    if z < b (d-_S + d+_S):           # z falls in the settled slots 1..b (see hard reactions)
        return z < #S - #S^0 + b d-_S # #S: the current count, which is the count after slot b
    j = floor(z / (d-_S + d+_S)) + 1
    Δ = 0 if j >= i else the change of slot j (revealing slot j if it is typical and not yet revealed)
    return (z mod (d-_S + d+_S)) < d-_S + Δ_S
```

Given the reactions of all slots, the lookups are independent (they use independent uniforms), so $r$ is
executed with exactly the probability above, also when two lookups land in the same slot. At large counts
$a_\phi \gg w_\phi$, so an exceptional attempt usually needs a single lookup. Lookups use only integer
arithmetic; no propensity is evaluated.

### Hard reactions

A reaction that is not easy is *hard*: for some reactant $S$, $`\#S^0 \lt h\,d^-_S + m_{r,S} - 1`$, so a
factor or the lower corner may be clamped at 0 inside the box, and the acceptance probability is not affine in
the changes of the slots. (A reaction is also hard if its box corners would overflow 64 bits.) The hard
reactions are found when the bounds are computed, usually with one comparison per species; when all
reactant counts are large, there are none. An exceptional attempt that picks a hard reaction *settles* the
slots before it (`Settle` above), which yields the configuration $\vec{x}$ before the attempt, and decides as
in §4 with the exact $\rho_r(\vec{x})$; the multibatch then continues. Later lookups need only the total of
the settled slots $1, \dots, b$,

```math
\sum_{j=1}^{b} (d^-_S + \Delta_{j,S}) = \#S^{(b)} - \#S^0 + b\,d^-_S \;\in\; [0,\, b(d^-_S + d^+_S)],
```

where $`\#S^{(b)}`$ is the count after slot $b$. A lookup whose $z$ is below $b(d^-_S + d^+_S)$ picks a
settled slot uniformly, and given that, $z$ is uniform on $[0, b(d^-_S + d^+_S))$. So the coin of a uniformly
chosen settled slot, which is heads with probability
$`(\#S^{(b)} - \#S^0 + b\,d^-_S)/(b(d^-_S + d^+_S))`$, can be decided as
$`z \lt \#S^{(b)} - \#S^0 + b\,d^-_S`$, which is what `Lookup` does. Settling costs a multinomial, about as much as a batch,
so the controller aims for fewer exceptional attempts when hard reactions make up much of $D$ (below).

### Why a multibatch is exact

* **Labels and outcomes.** The slots' labels are independent coin flips with probabilities $L/U$ and
  $\delta$, so the gaps between exceptional slots are independent $\mathrm{Geometric}(\delta)$ samples (computed
  as in §6, with $\ln(1-\delta)$ evaluated once per multibatch). The typical slots' reactions are independent
  with probabilities $l_r/L$, whenever they are drawn. Given everything before it, each exceptional slot
  executes $r$ with probability $(\rho_r(\vec{x}) - l_r)/D$ in the configuration $\vec{x}$ where it happens.
  This is the attempt-by-attempt procedure of §3, with the random choices sampled in a different order.
* **Bounds.** Attempt $i \le H$ happens after $i - 1 \le h$ attempts, each of which executed at most one
  reaction, so the bounds of §2 hold at every attempt of the multibatch. An exceptional attempt with no
  reaction is not followed by a Gillespie step; the multibatch continues with the next attempt.
* **Time.** Attempt times are independent of labels and outcomes (§3, fact 3), so the time $T$ of attempt
  $H$ can be drawn first. If $t + T \gt t_{\mathrm{end}}$, the number of attempts before $t_{\mathrm{end}}$ is
  $\mathrm{Binomial}(H-1, (t_{\mathrm{end}}-t)/T)$ as in §4, and only those slots are executed, exceptional
  ones included. Otherwise the multibatch ends at the time of attempt $H$, a stopping time. $H$ is chosen
  from the past only, as in §4.
* **Order of application.** `Settle` applies the reactions in a different order from the one in which they
  happened. The result is the same configuration, and no count becomes negative on the way. A reaction of a
  typical slot has $l_r \gt 0$, so it removes at most $`e_S = \min(d^-_S, \#S^{\mathrm{lo}})`$ molecules of
  each species $S$. After the exceptional slot $j$ is applied, the configuration is the one after attempt
  $j$, which has at least $`\#S^0 - j\,d^-_S`$ molecules of $S$, plus the changes of the typical slots after
  $j$ that this settling applies, which remove at most $(H - j)\,e_S$. If $`\#S^0 \ge h\,d^-_S`$, then
  $`(H - j)\,e_S \le \#S^{\mathrm{lo}} + (h - j)\,d^-_S = \#S^0 - j\,d^-_S`$; otherwise $`\#S^{\mathrm{lo}} = 0`$
  and $e_S = 0$. The same bound with $j = b$ covers the typical slots, which are applied first.

### Batch length, Gillespie steps and speed

* **Target.** A multibatch with $y = H\delta$ exceptional attempts costs about
  $C_{\mathrm{b}} + y\,C_{\mathrm{e}}$, where $C_{\mathrm{b}}$ is the cost of the bounds, the Erlang variate and
  the multinomial, and $C_{\mathrm{e}}$ that of an exceptional attempt decided by lookups. It executes about $H$
  reactions, and $H$ grows like $\sqrt{y}$ because $\delta$ grows about linearly in $H$ (§5). So the cost per
  reaction is proportional to $(C_{\mathrm{b}} + y\,C_{\mathrm{e}})/\sqrt{y}$, which is smallest at
  $y = C_{\mathrm{b}}/C_{\mathrm{e}}$ and flat near it. On the benchmark CRNs at large counts, $C_{\mathrm{b}}$ is
  about 100-510 ns and $C_{\mathrm{e}}$ about 70-80 ns, and $c = 4$, the default `target_exceptions` for
  multibatches, was best or within 7% of best on each of them.
* **Hard reactions.** An exceptional attempt for a hard reaction costs about $C_{\mathrm{b}}$. If hard reactions
  make up the fraction $f$ of $D$, the cost per reaction is proportional to
  $(C_{\mathrm{b}} + y\,((1-f)\,C_{\mathrm{e}} + f\,C_{\mathrm{b}}))/\sqrt{y}$, which is smallest at
  $y = c/(1 + f(c-1))$ with $c = C_{\mathrm{b}}/C_{\mathrm{e}}$. The controller of §5 aims for this value
  instead of $c$. It is $c$ when no reaction is hard, and 1 when all of $D$ comes from hard reactions, so that
  every exceptional attempt costs about as much as a batch.
* **Gillespie steps.** Multibatches take Gillespie steps where single batches would. With $y = H\delta$ for
  the multibatch's $H$, the single batch that the controller would choose for $c = 1$ has length
  $H_1 = H/\sqrt{y}$ and $y_1 = 1$ if $y \gt 1$ (otherwise $H_1 = H$ and $y_1 = y$), so it would execute about
  $H_1 (1 - e^{-y_1})/y_1$ reactions. If this is below $\theta$, leapex takes a block of Gillespie steps,
  with the hysteresis of §5. A multibatch costs less per reaction than a single batch, so this rule errs
  toward Gillespie steps.
* **Speed.** With $c = 1$ a single batch executes about $(1 - e^{-1})\,H_1 \approx 0.63\,H_1$ reactions on
  average, while a multibatch with $c = 4$ runs all of its $H \approx 2H_1$ attempts, so it executes about
  3.2 times as many reactions (measured: 3.1-3.2). On the five benchmark CRNs, multibatches make leapex
  1.4-2.2 times as fast at large counts: about 2 times on Rössler, Oregonator and Brusselator, where
  $C_{\mathrm{b}}/C_{\mathrm{e}}$ is largest, and 1.4 times on Dimerization, where it is smallest. At small
  counts they make it 1.0-1.8 times as fast, least where both versions take mostly Gillespie steps.
* **A fixed $H$ much larger than the controller's** (`batch_length`, for testing) makes $\delta$ close to 1:
  most attempts are exceptional, and most of those execute no reaction. A batch then ends after a few
  attempts, but a multibatch decides all of its exceptional attempts, about $H\delta$ of them, which can be far
  more work than the reactions it executes. It remains exact.

## Notation and terms

| symbol or term | meaning |
|---|---|
| $q$, $m$ | number of species; number of reactions |
| $\vec{x}$, $`\#S`$ | configuration (the counts of all species); count of species $S$ |
| $n$ | total initial count |
| $V$ | volume (default $n$) |
| $k_r$ | rate constant given by the user (1 when not written) |
| $m_{r,S}$, $o_r$ | molecules of species $S$ consumed by reaction $r$; their total over $S$ (the order of $r$) |
| $v_r$ | net change vector of $r$: what one occurrence of $r$ adds to $\vec{x}$ |
| $\rho_r(\vec{x})$, $P(\vec{x})$ | propensity of $r$ (the rate at which $r$ occurs in configuration $\vec{x}$); total propensity $P(\vec{x}) = \sum_r \rho_r(\vec{x})$ |
| linear factor | $`\max(\#S - j, 0)`$, the number of molecules available for the $j$-th reactant copy of $S$ |
| $H$, $h$ | maximum batch length (the most real reactions a batch may contain; the number of attempts of a multibatch); $h = H-1$, the most reactions that precede any attempt of the batch |
| $d^-_S$, $d^+_S$ | the largest number of molecules of $S$ that one reaction can remove; that it can add |
| $\vec{x}^0$, $`\#S^0`$ | configuration at the start of a batch; count of species $S$ in it |
| box $[\vec{x}^{\mathrm{lo}}, \vec{x}^{\mathrm{hi}}]$ | contains every configuration reachable from $\vec{x}^0$ by at most $h$ reactions; its corners have counts $`\#S^{\mathrm{lo}}`$, $`\#S^{\mathrm{hi}}`$ |
| $l_r$, $u_r$ | propensity of $r$ at the low and high corners of the box: a rate $r$ is certain to have, and one it cannot exceed, during the batch |
| $L$, $D$, $U$ | $\sum_r l_r$, the rate of typical attempts; $\sum_r (u_r - l_r)$, the total slack and the rate of exceptional attempts; $L + D$, the attempt rate |
| $\delta$ | $D/U = 1 - L/U$, the probability that an attempt is exceptional (the coin of §3) |
| attempt | an event of the Poisson process of rate $U$ (§3): an opportunity for a reaction |
| typical attempt | an attempt (probability $L/U$) that executes a reaction, $r$ with probability $l_r/L$, whatever the configuration in the box |
| exceptional attempt | an attempt (probability $\delta$) whose outcome depends on the current configuration; it ends a batch, but not a multibatch |
| no reaction | what an exceptional attempt executes with probability $(U - P(\vec{x}))/D$; in a batch, leapex follows it with one Gillespie step |
| $G$ | number of typical attempts before the first exceptional one, $\mathrm{Geometric}(\delta)$ |
| $k$ | number of attempts in a batch, $\min(G+1, H)$ |
| $T$ | time from the start of a batch to its last attempt, $\mathrm{Erlang}(k, U)$ |
| $J$, $S_r$ | number of typical attempts in the batch, $\min(G, H)$; how many of them execute reaction $r$ (multinomial) |
| $t_{\mathrm{end}}$, $M$ | the time to stop at; the number of attempts before it when a batch straddles it (binomial) |
| $K$ | number of real reactions in a batch |
| $y$ | $H\delta$, the expected number of exceptional attempts among $H$ attempts |
| $c$ | the target for $y$ (`target_exceptions`, default 1, or 4 for multibatches) |
| $\kappa$, $Q$ | $\delta \approx \kappa (H-1)$; $Q$ is the scale of the counts that matter, and $\kappa = O(1/Q)$ |
| $\theta$ | `direct_threshold` (default 5): below this many expected reactions per batch, leapex takes Gillespie steps |
| $H_{\max}$ | $2^{40}$, the largest allowed $H$ |
| multibatch | a batch of exactly $H$ attempts (fewer if it reaches $t_{\mathrm{end}}$) that decides its exceptional attempts by slot lookups (option `multibatch`, §11) |
| slot, $\Delta_j$ | the position $j$ of an attempt in a multibatch; the change that attempt makes ($v_r$, or 0 for no reaction) |
| $w_S$ | $`\#S^{\mathrm{hi}} - \#S^{\mathrm{lo}}`$, the width of the box for species $S$ |
| slot lookup | a coin with probability $`(\#S - \#S^{\mathrm{lo}})/w_S`$, decided from one uniformly chosen slot (§11) |
| easy, hard reaction | easy if $`\#S^0 \ge h\,d^-_S + m_{r,S} - 1`$ for every reactant $S$; an exceptional attempt for a hard reaction settles (applies) the slots before it (§11) |

## References

* D. T. Gillespie. Exact stochastic simulation of coupled chemical reactions. *J. Phys. Chem.* 81:2340–2361,
  1977. [doi:10.1021/j100540a008](https://doi.org/10.1021/j100540a008)
* D. T. Gillespie. Approximate accelerated stochastic simulation of chemically reacting systems.
  *J. Chem. Phys.* 115:1716–1733, 2001. [doi:10.1063/1.1378322](https://doi.org/10.1063/1.1378322)
  (tau-leaping; see also [Wikipedia](https://en.wikipedia.org/wiki/Tau-leaping))
* A. Auger, P. Chatelain, P. Koumoutsakos. R-leaping: Accelerating the stochastic simulation algorithm by
  reaction leaps. *J. Chem. Phys.* 125:084103, 2006. [doi:10.1063/1.2218339](https://doi.org/10.1063/1.2218339)
* E. Mjolsness, D. Orendorff, P. Chatelain, P. Koumoutsakos. An exact accelerated stochastic simulation
  algorithm. *J. Chem. Phys.* 130:144110, 2009. [doi:10.1063/1.3078490](https://doi.org/10.1063/1.3078490)
  ([PMC2852436](https://pmc.ncbi.nlm.nih.gov/articles/PMC2852436/)) (ER-leap)
* V. H. Thanh, C. Priami, R. Zunino. Efficient rejection-based simulation of biochemical reactions with
  stochastic noise and delays. *J. Chem. Phys.* 141:134116, 2014.
  [doi:10.1063/1.4896985](https://doi.org/10.1063/1.4896985) (RSSA)
* P. Berenbrink, D. Hammer, D. Kaaser, U. Meyer, M. Penschuck, H. Tran. Simulating population protocols in
  sub-constant time per interaction. *ESA 2020*, LIPIcs 173, 16:1–16:22.
  [arXiv:2005.03584](https://arxiv.org/abs/2005.03584)
* D. Doty, E. Severson. ppsim: A software package for efficiently simulating and visualizing population
  protocols. *CMSB 2021*, LNBI 12881, 245–253.
  [doi:10.1007/978-3-030-85633-5_16](https://doi.org/10.1007/978-3-030-85633-5_16)
  ([arXiv:2105.04702](https://arxiv.org/abs/2105.04702)) (ppsim)
* J. Petrack, D. Doty. Exactly simulating stochastic chemical reaction networks in sub-constant time per
  reaction. *SODA 2027*, to appear. [arXiv:2508.04079](https://arxiv.org/abs/2508.04079) (batss)
