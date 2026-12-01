# Differences from batss

leapex has the same Python interface as [batss](https://github.com/UC-Davis-molecular-computing/batss), and
code written for batss typically runs unchanged with `from leapex import ...`. This file lists where the two
differ, for readers who know batss. The algorithms are compared in detail in
[ALGORITHM.md §8](https://github.com/UC-Davis-molecular-computing/leapex/blob/main/ALGORITHM.md#8-related-exact-algorithms).

## Algorithm

batss transforms the CRN before simulating it: it adds filler species and *passive* reactions (which do not
change the configuration) so that every multiset of reactants has the same total rate constant, samples
collisions between molecules, and draws hypoexponential waiting times, which needs `f128` arithmetic.
leapex does none of this: it simulates the CRN as given, so none of these concepts exist in leapex.
Differences of propensities are computed by a telescoping sum with no subtractive cancellation, so plain
`f64` suffices and leapex builds on stable Rust.

## Interface

* leapex simulates CRNs only; batss's legacy population-protocol rule formats are not accepted.
* There are no passive reactions, so there is no `active_fractions`; `sim.stats` reports leapex's own
  counters instead. There is no `simulator_method` or `continuous_time` option: leapex always uses its own
  algorithm, in continuous time.
* With a seed, a leapex run is exactly reproducible.
* `sim.run(t)` always advances exactly `t` time units, even if the configuration becomes silent (it then
  stays as it is); `sim.run()` stops at the time of the last reaction.
* `sample_future_configuration` leaves the simulation's configuration unchanged, and `sample_silence_time`
  is implemented.
* Some CRNs that batss cannot simulate work fine, e.g. $2A \to \emptyset$.
* Mass-action rate units (`.k(..., units=RateConstantUnits.mass_action)`) are converted correctly for
  reactions of any order; batss's conversion is right only for bimolecular reactions, and it rejects them
  on unimolecular ones. `None` works on either side of `>>` and `|`.

## Benchmarks

The README compares leapex's run times with batss's. Two of the differences there come from batss's
algorithm:

* On the Oregonator (with its disparate rate constants) and the order-3 Brusselator, batss is no faster
  than Gillespie's algorithm, because most of what it simulates are passive reactions. leapex has no
  passive reactions, and its run time grows like $\sqrt{n}$ on these CRNs as on the others.
* On the telegraph model, both take Gillespie steps: batss switches to its Gillespie mode, which uses
  rebop's implementation, so it runs at about rebop's speed there.
