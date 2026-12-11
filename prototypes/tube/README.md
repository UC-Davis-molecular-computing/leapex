# Prototype: tube batches with an exact exit check, for A ⇄ B

This tests the "moving box" (tube) idea in its simplest setting: $A \rightleftharpoons B$, both rate
constants 1, near equilibrium. The question is whether batches really grow like $n^{2/3}$ (against
leapex's $\sqrt n$) once the hard step, deciding exactly whether the path left the tube and where it
first left, is done.

## The batch ([`tube_ab.py`](tube_ab.py))

From $x_A = a_0$:

* **Tube:** $x_A \in [a_0 - w, a_0 + w]$. The forecast is constant. Any forecast is exact, and near
  equilibrium the drift over one batch is small; a constant forecast also keeps the known-clock rates
  constant, which the exit check needs.
* **Known clocks:** $A \to B$ at rate $a_0 - w$, $B \to A$ at rate $N - a_0 - w$. **Leftover clock:** total
  rate exactly $2w$ while $x_A$ is in the tube (the two leftovers are $x_A - a_0 + w$ and $a_0 + w - x_A$).
* $E \sim \mathrm{Exp}(2w)$, $s = \min(E, T)$, known-clock counts $K_1, K_2$ are Poisson.
* **Exit check.** Given $K_1, K_2$, the order of the steps is a uniformly random arrangement, the ring times
  are uniform order statistics independent of the order, and the tube does not move. So
  P(stay) = (number of ±1 paths that stay in the strip) / $\binom{K_1+K_2}{K_2}$, where the numerator is an
  alternating sum over reflections. Only a few terms are not negligible.
* **First exit**, if the path leaves (`first_exit_given_exit`): split the arrangement in half, propose
  the first half's number of up-steps from its hypergeometric law, accept with probability P(exit | midpoint),
  then recurse into the half that contains the first exit, which has probability P(first half exits)/P(exit).
  That gives $O(\log n)$ levels of a few reflection sums each. The batch keeps the reactions up to and
  including the first one that leaves (it was fired from inside the tube), ends at its ring time, and
  discards the rest.

The probabilities are computed in floating point from `math.lgamma`.

## Exactness ([`check_tube_ab.py`](check_tube_ab.py))

* `exit_probability`, `strip_count` and the cumulative first-exit probabilities match brute-force
  enumeration of all arrangements for every $n \le 12$ and strip $[-b, a]$ with $a, b \le 3$ (worst
  error $7 \cdot 10^{-15}$).
* The halving sampler's distribution of (first exit step, side) matches brute force (chi-square,
  5 cases, $p \ge 0.1$).
* $x_A$ at $t_\text{end}$ from $2 \cdot 10^4$ runs matches the exact distribution (each molecule flips
  independently, so $x_A(t)$ is a sum of two binomials), for 6 settings of $(w, T)$ including $w = 0$, and
  for both exit samplers: all $p \ge 0.2$.
* The test has power: with the exit check removed (pretending the path never leaves), it fails with
  $p = 0.009$ and $p < 10^{-6}$ (chi-square 360 on 18 df) on the first two settings.

Run: `python check_tube_ab.py [runs]` (about 30 s at 20000 runs).

## Batch length against leapex ([`measure_tube_ab.py`](measure_tube_ab.py))

$x_A = x_B = N/2$, 3000 batches each. leapex with `direct_threshold=0`. The tube uses half-width
$w = \kappa \sqrt{\text{reactions per batch}}$ and $c$ expected leftover rings per batch, which gives
$w = (\kappa^2 N c/2)^{1/3}$ and $T = c/(2w)$; the table shows the best $(\kappa, c)$ on a grid.
"terms" counts log-binomial evaluations in the exit check.

|      N | leapex reactions/batch | tube reactions/batch | ratio | κ    | c | w    | ended by exit | by leftover | terms/batch |
|-------:|-------:|--------:|------:|-----:|--:|-----:|----:|----:|----:|
| 10^4   |     32 |     174 |  5.4  | 0.5  | 6 |   20 | 30% | 70% |  35 |
| 10^5   |    100 |     798 |  8.0  | 0.75 | 3 |   44 | 30% | 70% |  64 |
| 10^6   |    312 |   3,703 | 11.9  | 0.75 | 4 |  104 | 23% | 77% |  93 |
| 10^7   |    993 |  16,994 | 17.1  | 0.75 | 3 |  204 | 30% | 69% | 144 |
| 10^8   |  3,165 |  78,739 | 24.9  | 0.75 | 4 |  483 | 23% | 76% | 126 |
| 10^9   |  9,778 | 365,879 | 37.4  | 0.75 | 4 | 1040 | 24% | 76% | 162 |

* Tube batches grow by a factor of about 4.6 per decade of $N$, i.e. like $N^{2/3}$; leapex's by
  $\sqrt{10} \approx 3.2$. The ratio grows like $N^{1/6}$ (×1.47 per decade).
* The best tube is narrow ($\kappa \approx 0.75$, i.e. less than one standard deviation of the wander) and
  long ($c \approx 3$–$4$ leftover rings expected over $T$): about a quarter of batches end by leaving the
  tube, and that is cheap.
* The exit check costs 35–160 log-binomial evaluations per batch, growing about like $\log N$.
  (The first version located exits by binary search over the step index, summing over all $2w+1$
  positions each time: 20,000 evaluations per batch at $N = 10^8$, which would have cancelled the gain.)

A tube batch costs more than a leapex batch (two Poissons, an exponential, and on the order of 100
log-binomials vs leapex's few variates), so the wall-clock gain is smaller than the ratio column; it
would need a Rust implementation to measure. Python and Rust times are not compared here.

## What this does not cover

* **Drift.** The forecast is constant, so the tube does not move. Away from equilibrium the known-clock
  rates must follow the forecast, the arrangement of steps is then not uniform, and the
  reflection-counting check no longer applies directly.
* **Several species.** Here $x_B = N - x_A$, so there is one quantity to keep in a strip. In general the
  batch ends when any species first leaves its band, and the species share reactions.
