# TODO: benchmark leapex on CRNs that challenge other simulation methods

Plan for [issue #1](https://github.com/UC-Davis-molecular-computing/leapex/issues/1) ("test against
CRNs that challenge other methods, such as widely different rates").

## Status

- [x] Literature survey of what makes CRNs hard for other simulators (§1).
- [x] Five benchmark CRN families chosen, with parameters from the literature (§2), and leapex's
  behavior on each predicted from the algorithm (§3).
- [x] Benchmark code written (§4): `benchmark/challenges.py` and `benchmark/run_challenges.py`. On the
  development laptop, `--check` (leapex, batss and rebop agree on every new CRN) and `--smoke` (every
  code path at tiny sizes) pass. **No timing data has been collected yet.**
- [ ] Run the benchmark on the benchmark machine (§5).
- [ ] Analyze it, write the notebook and a README section, and answer the issue (§6).
- [ ] Follow-ups, depending on the results (§7).

## 1. What makes a CRN hard to simulate

**Where the issue's claim comes from.** The batss paper (Petrack & Doty, §6) blames batss's poor
Oregonator performance on "the Oregonator's disparate rate constants, with the issue being exacerbated
during parts of the simulation that have very low counts of some species". It does not itself say that
such CRNs are hard for tau-leaping. Among its tau-leaping references (§1.1), though, is Rathinam & El
Samad (2007), a tau-leaping method for "small number and stiff" systems, which names the two classic
problems of tau-leaping. Both are well documented, and so is a third that defeats exact SSAs (network
size). Together with bistability (an accuracy problem) that makes four kinds of challenge.

### 1.1 Stiffness: widely separated time scales (the issue's example)

Some reactions, typically a fast reversible pair in partial equilibrium, fire orders of magnitude more
often than the reactions that drive the slow dynamics of interest.

* **Exact SSA** simulates every fast reaction: "Because the SSA simulates one reaction at a time, it
  will be very slow in the commonly occurring case that some reactions take place on a very fast time
  scale" (Rathinam et al. 2003). Their stiff decaying-dimerization takes about 310,000 SSA steps for
  0.2 time units. The stiff enzyme-substrate example of Cao, Gillespie & Petzold (2005c) takes 58.4
  million reactions to make 3000 product molecules, about 19,000 fast reactions per slow one.
* **Explicit tau-leaping** is limited by *stability* to steps of about 2 divided by the fast relaxation
  rate, even though the fast reactions barely change anything net. On the stiff dimerization it
  "becomes unstable at step sizes roughly equal to or larger than 2.2×10⁻⁴" (Rathinam et al. 2003).
* **Remedies** are all approximate. Implicit tau-leaping (Rathinam et al. 2003) was 380× faster than
  SSA on the dimerization (15 s against 5697 s of CPU for 10⁴ runs), but it damps the fluctuations of
  the fast species: the standard deviation of x1 was 3.07 against 18.42 exact. The others are
  slow-scale SSA (Cao, Gillespie & Petzold 2005a; about 950× on the enzyme example), multiscale SSA
  (2005b), nested SSA (E, Liu & Vanden-Eijnden 2005), and hybrid methods (Haseltine & Rawlings 2002;
  Salis & Kaznessis 2005).
* **batss** pads every reactant multiset to the largest rate constant with passive reactions, so slow
  reactions among abundant species are mostly passive. On the Oregonator, 90-99.5% of the simulated
  reactions are passive in steady state.
* **leapex (prediction).** Rate constants never enter the box (§2 of ALGORITHM.md): it depends only on
  counts and stoichiometry, so a fast reaction costs what any reaction costs, about 1/√N of a batch.
  But leapex is exact, so it still simulates every fast reaction. Its run time is proportional to the
  stiffness, like Gillespie's, and should be about √n times smaller at every stiffness. Approximate
  methods can make the cost independent of the fast rate; no exact method can. A second-order effect:
  a *rare* reaction with a large stoichiometric change widens the box of every species it touches, by
  a factor of that change. The batch-ending reactions of ALGORITHM.md §9 would remove that effect.

### 1.2 Small counts coupled to large propensities ("small number and stiff")

A species with a few copies (a gene, a promoter, an enzyme, or X1 in the Oregonator's troughs) is a
reactant of a reaction with a large propensity whose products are abundant.

* **Tau-leaping.** The leap condition fails for the small species, because one firing changes its count
  by 100%. That forces tiny steps and risks negative counts. Remedies simulate such "critical"
  reactions by SSA (Cao, Gillespie & Petzold 2005d) or partition the species into discrete and
  continuous ones (Haseltine & Rawlings 2002; Salis & Kaznessis 2005). REMM-τ (Rathinam & El Samad
  2007) targets exactly the "small number and stiff" case.
* **batss.** Its open questions (§7) say: "It is possible that any exact algorithm that chooses
  reactions by selecting individual reactants will suffer from this slowdown, as it is necessary to
  ensure correct reaction probabilities in configurations where a high-propensity reaction has one or
  more low-count reactants." In addition, a large rate constant on a one-copy species makes the
  reactions of every abundant species mostly passive.
* **leapex (prediction).** This is leapex's known weak spot (ALGORITHM.md §9). The box of a one-copy
  species that any reaction changes is [0, 1 + h], so the reaction it gates has l = 0 and u ∝ h. The
  whole propensity of the gated reaction becomes slack, a batch would end after 1-2 reactions, and
  leapex switches to Gillespie steps: no faster than rebop. The §9 extension, which makes the gene's
  switching reactions end the batch, would give batches of about √M reactions between switches.

### 1.3 Large networks: many species and reactions

Hundreds to thousands of species or reactions, often with few molecules per species. Spatial models
(species × voxels) and rule-based signaling models (FcεRI, BCR: 10³-10⁴ reactions) are the usual cases.

* **Gillespie's direct method** costs O(M) per reaction. That is the motivation for the next reaction
  method (Gibson & Bruck 2000, O(log M)), the optimized and sorting direct methods (Cao, Li & Petzold
  2004; McCollum et al. 2006), composition-rejection (Slepoy, Thompson & Plimpton 2008, O(1) for weakly
  coupled networks), partial-propensity methods (Ramaswamy, González-Segredo & Sbalzarini 2009) and
  RSSA-CR (Thanh, Zunino & Priami 2017). Strongly coupled networks, where one reaction affects O(M)
  others, defeat dependency graphs (Ramaswamy et al. 2009). **rebop** is a plain direct method: it
  recomputes every propensity at every step (checked in its source), so it is O(M) per reaction too.
* **Tau-leaping** draws O(M) Poisson variates per step, and its step is limited by the smallest
  populations.
* **batss** needs Θ(q^o) multivariate hypergeometric samples per batch for q species and order o (batss
  paper §4.3; §1.1 notes of the population-protocol batching it builds on that "the time to update a
  batch scales quadratically with the total number of species").
* **leapex (prediction).** A batch costs O(M) (bounds for every reaction, a multinomial over the
  channels), and so does a Gillespie step in direct-method mode (full recomputation). Worse, the batch
  length is limited by the per-species counts, not by n. Every reaction whose reactants could change
  within the batch adds slack proportional to h, *including reactions of empty species that could be
  produced*. For a lattice of q voxels the batch is about 0.45 √(n/q) reactions. For a strongly
  coupled network with about q² reactions it is roughly √n/q. batss's batch length depends on the total
  n (about √n), and on an order-1 CRN its per-batch work is Θ(q), so **batss may beat leapex on lattice
  diffusion with many voxels**. That would be the first CRN where it does.

### 1.4 Bistability and rare events

Long stays in metastable states with rare switching (the Schlögl model, genetic toggle switches); the
mean switching time grows exponentially with the system size.

* **Approximate methods** can get switching rates and mode weights qualitatively wrong. The batss paper
  (§1.1) cites Doty & Severson (2021) and Lathrop et al. (2020) for CRNs where "τ-leaping introduces
  systematic inaccuracies that disrupt the fundamental qualitative behavior of the system"; see also
  Soloveichik (2009).
* **Exact methods** are right by construction; the problem is simulating long enough to see switching.
  For the classic Schlögl parameters, the exact birth-death chain gives modes at 82 and 563 with 22% and
  78% of the stationary mass, and mean switching times of 5.0×10⁴ (low to high) and 1.8×10⁵ (high to
  low) time units, i.e. 10⁸ to 10⁹ reactions.
* **leapex (prediction).** Nothing special for run time, since the counts scale with n and batches with
  √n; its exactness is the point. The trimolecular reactions stress batss, as the order-3 Brusselator
  does.

### 1.5 Already covered, or considered and left out

* *Disparate rates together with oscillation through low counts*: the Oregonator, already in the
  benchmark. *High-order reactions*: the order-3 Brusselator, already in the benchmark.
* *Few-enzyme Michaelis-Menten* (Cao, Gillespie & Petzold 2005c, Ex. 2: 10 enzymes, 3000 substrate
  molecules, c = (10⁻⁴, 6, 10⁻³)), the canonical "small number and stiff" example. With the enzyme
  count fixed, its flux, and hence the cost of every method, does not grow with n; with every count
  scaled by n, it is an ordinary stiff CRN. Here the small species is changed by the *fast* reactions
  themselves, so even batch-ending reactions would not help, and no exact batching method can beat
  Gillespie on it. It could be added as a single fixed-size instance.
* *Leader election* 2L → L + F (batss paper §1.2) is hard for batss because of its null interactions.
  leapex has none and takes Gillespie steps at small counts, so it is not a challenge for leapex.
  It could be added cheaply to illustrate batss's worst case.
* *Real rule-based models* with thousands of reactions (BioNetGen's FcεRI, BCR) are the realistic
  form of §1.3, but they need a BNGL/SBML importer. Colloidal aggregation is a synthetic stand-in.

## 2. The benchmark CRNs

All use the conventions of the main benchmark: `volume=n` for leapex and batss, and order-o rate
constants divided by n^(o-1) for rebop. Each family has one parameter that controls its difficulty.
The default member is timed from n = 10² to 10¹⁰ (run time vs n); a sweep times every member at a
fixed n (default 10⁶). Definitions are in `benchmark/challenges.py`.

| `--crn` | Challenge (§) | Reactions (rate constants) | Initial counts; end time | Sweep (default) |
|---|---|---|---|---|
| `stiff-dimerization` | stiffness (1.1) | S1 → ∅ (1); 2 S1 → S2 (5·1198·s); S2 → 2 S1 (1000·s); S2 → S3 (0.1) | S1 = 400n/1198, S2 = the rest; t = 0.2 | stiffness s = 0.001 ... 100 (1) |
| `telegraph` | small counts (1.2) | Goff ⇌ Gon (1, 1); Gon → Gon + M (2n/g); M → ∅ (1) | g gene copies, half on; M = n; t = 1 | gene copies g = 10⁵ ... 1 (1) |
| `lattice-diffusion` | many species, weakly coupled (1.3) | X_i ⇌ X_{i+1} (1, 1), i < q | n/q per voxel; t = 1 | voxels q = 10 ... 10⁴ (100) |
| `colloidal-aggregation` | many species, strongly coupled (1.3) | S_i + S_j → S_{i+j}, i ≤ j, i + j ≤ q (1); S_p → S_i + S_{p-i}, i ≤ p/2 (1) | n monomers; t = 1 | largest size q = 5 ... 160 (20) |
| `schlogl` | bistability (1.4) | A + 2X → A + 3X (33.75); 3X → 2X (9.375); B → B + X (0.8); X → ∅ (3.5) | A = B = X = n/3; t = 1 | none |

* **Stiff decaying dimerization**: the decaying-dimerizing reactions of Gillespie (2001) with the stiff
  constants of Rathinam et al. (2003): c = (1, 10, 1000, 0.1), x(0) = (400, 798, 0) on the slow
  manifold, t ∈ [0, 0.2]. At n = 1198 and s = 1 it is exactly the published system. Checked: the
  means at t = 0.2 over 2000 runs are 387.2, 749.6, 15.44, against 387.3, 749.5, 15.45 in their Table I,
  and the standard deviations agree within sampling error. The stiffness s multiplies both fast rate
  constants, so the slow manifold, and the initial condition on it, are the same for every s. s = 1 is
  the published problem (fast relaxation rate about 9000 against slow rates 1 and 0.1); s = 0.001 is not
  stiff.
* **Telegraph gene expression** (Peccoud & Ycart 1995): k_tx = 2n/g keeps the mean mRNA count at n
  however many gene copies there are, so with g = 1 a single molecule switches a reaction of
  propensity about 2n on and off about once per unit time. The sweep from g = 10⁵ down to 1 shows when
  "small" starts to hurt.
* **Lattice diffusion**: the reaction-diffusion master equation without reactions, as in the
  next-subvolume method (Elf & Ehrenberg 2004). It is close to the linear chain of Ramaswamy et al.
  (2009), but reversible and stationary, so its cost per unit time does not drift.
* **Colloidal aggregation**: Ramaswamy et al. (2009), with rate constants 1 in this package's
  convention, about q²/2 reactions. The stationary cluster concentrations are 0.38^k, so only about
  ln n sizes are populated.
* **Schlögl** (Schlögl 1972) with the commonly used parameters (e.g. arXiv:1303.3614): c = (3×10⁻⁷,
  10⁻⁴, 10⁻³, 3.5), buffered N_A = 10⁵ and N_B = 2×10⁵, x(0) = 250 (the unstable state). A and B are
  catalysts here; at n = 750 the propensities are exactly the classic ones. Checked: a long leapex run
  sits in the low mode near 85, as expected given the exact mean switching time of 5×10⁴.

## 3. Predictions

Reactions per batch follow from the box (§2 of ALGORITHM.md) with about one exceptional ring per batch
(E[K] ≈ 0.63 L):

* Stiff dimerization: δ ≈ h (4/x1 + 1/x2) ≈ 13.5 h/n, so E[K] ≈ 0.17 √n. **No rate constant appears**,
  so the batch length does not depend on s.
* Telegraph: δ ≈ h/g_on, so E[K] ≈ 0.63 √(g/2); **n does not appear**. Below 5 (g ≲ 120) leapex takes
  Gillespie steps.
* Lattice: δ ≈ 2hq/n, so E[K] ≈ 0.45 √(n/q). Gillespie steps take over when n/q ≲ 120.
* Colloidal aggregation: the about q²/4 fragmentation reactions of (mostly empty) sizes each add slack
  2h, so E[K] is roughly √n/q.

leapex's own counters (deterministic for a seed, and independent of the machine; no timings) confirm
these numbers:

| CRN | n | parameter | predicted reactions per batch | measured (seed 1) |
|---|---:|---|---:|---:|
| stiff dimerization | 10⁵ | s = 1 | 54 | 54.6 |
| stiff dimerization | 10⁶ | s = 1 | 170 | 171.4 |
| stiff dimerization | 10⁶ | s = 0.01 | 170 | 170.7 |
| telegraph | 10⁵ | g = 1 | Gillespie steps | 100% Gillespie steps |
| telegraph | 10⁵ | g = 100 | 4.5: Gillespie steps | 100% Gillespie steps |
| telegraph | 10⁵ | g = 10⁴ | 45 | 43.5 |
| telegraph | 10⁶ | g = 10⁵ | 141 | 135.2 |
| lattice | 10⁶ | q = 100 | 45 | 45.3 |
| lattice | 10⁶ | q = 1000 | 14 | 14.8 |
| lattice | 10⁶ | q = 10⁴ | Gillespie steps | 100% Gillespie steps |
| colloidal aggregation | 10⁶ | q = 20 | about 50 | 40.0 |
| colloidal aggregation | 10⁶ | q = 80 | about 12 | 12.2 |
| Schlögl | 10⁶ | | | 209.5 |

Expected run-time results, to check against the data:

1. **Stiffness**: leapex's and rebop's run times both grow linearly in s, so leapex's speedup over rebop
   does not depend on s, and it grows like √n. batss: unknown. Its passive fraction depends on which
   reactant pairs are abundant, so measure it.
2. **Telegraph**: at g = 1, leapex takes only Gillespie steps. It should match rebop's speed, perhaps
   1-2× slower because it re-evaluates the bounds every 32 steps. batss should be extremely slow: the
   largest rate constant is 2n/g, so there are about 2n²/g passive events per unit time. leapex's
   speedup over rebop grows like √g once g ≳ 10³.
3. **Lattice**: leapex's speedup over rebop is about √(n/q) divided by a constant, and it vanishes at
   n/q ≲ 120. batss may overtake leapex at large q.
4. **Colloidal aggregation**: leapex is about as fast as rebop at large q (both O(M) per reaction).
   batss pays Θ(q²) per batch.
5. **Schlögl**: like the five batss-paper CRNs.

## 4. What is implemented

* `benchmark/benchmarking.py`: `CRNSpec.build(pkg, n)` now receives n and returns the initial counts
  directly, because the telegraph model's transcription rate depends on n; the five batss-paper CRNs are
  unchanged. rebop now uses its sparse reaction representation on CRNs with at least 5 species.
  rebop 0.9.1 is dense by default (`sparse=None`), so each propensity costs O(q). Dense was 1.1-38×
  slower on CRNs with 5-100 species (38× on the 100-voxel lattice) and never faster. With at most 4
  species neither mode was consistently faster (0.9-1.1×), so the main benchmark is unaffected.
* `benchmark/challenges.py`: the five families, `benchmark_sweep` (interleaved backends; once a run
  exceeds the time limit, that backend skips the remaining, costlier, sweep values), `check_backends`,
  `smoke`, plots and tables. Results go to `benchmark/data/challenges/` and
  `benchmark/data/challenges/sweeps/`, separate from the main benchmark.
* `benchmark/run_challenges.py`: the command-line interface (§5).
* Checked on the development laptop (Ryzen 9 7940HS, Windows 11; leapex 0.1.0, batss 1.0.4, rebop
  0.9.1):
  * `--check`: the mean of every species at the end time agrees between leapex and each of batss and
    rebop over 100 runs, with every |z| below 3.5 (the largest values are maxima over the lattice's
    100 voxels). batss's own added species, such as its catalyst K, are excluded.
  * `--smoke` passes.
  * The published-system checks of §2 pass.
  * The largest sweep members can be constructed by every backend (at most about 70 MiB, at most 17 s
    of untimed construction).

## 5. Running it on the benchmark machine

```
pip install maturin batss==1.0.4 rebop==0.9.1 matplotlib pandas tabulate
maturin develop --release                        # build leapex in release mode
python benchmark/run_challenges.py --check       # do the simulators agree? (~20 s, no timing)
python benchmark/run_challenges.py --smoke       # every code path at tiny sizes (~1 min, temp dir)
python benchmark/run_challenges.py               # the benchmark: run time vs n, then the sweeps
```

* Run it on an idle machine; these are wall-clock timings. A rough estimate is 1-2 hours, mostly
  series running up to the 30 s limit. Expect one batss run on the telegraph family to take several
  minutes before its series stops. If time is short, run `--suite n` and `--suite sweep` separately.
  `--crn`, `--backend`, `--max-exponent`, `--sweep-n` and `--max-seconds` narrow the run.
* Outputs in `benchmark/data/challenges/`: `runtimes.png` (run time vs n, plus leapex's reactions per
  batch), `sweeps_n1000000.png`, `summary.md` (tables with speedups and leapex's work counters),
  `machine.txt`, and the JSON caches. Commit them, as for the main benchmark.
* `python benchmark/run_challenges.py --plot-only` redraws everything from the caches.

## 6. After the data are in

- [ ] `scripts/make_challenges_notebook.py` → `benchmark/challenges.ipynb`, modeled on
  `scripts/make_benchmark_notebook.py`.
- [ ] A short README subsection ("CRNs that are hard for other methods"): the plots and an honest
  summary of where leapex keeps its √n advantage (stiffness, bistability) and where it degrades to
  Gillespie speed (small gating counts, many sparse species).
- [ ] Compare the measured results with §3, and update ALGORITHM.md §7-§9 where estimates can be
  replaced by measurements.
- [ ] Summarize the findings in a comment on issue #1, and close it or turn the follow-ups into issues.

## 7. Possible follow-ups (depending on the results)

- [ ] **Batch-ending reactions** (ALGORITHM.md §9) for small gating counts. Expected: the telegraph model
  at g = 1 goes from Gillespie steps to about √n reactions per batch between switches. The telegraph
  sweep is the before-and-after benchmark.
- [ ] **A faster Gillespie fallback for large networks**: a dependency graph plus O(log M) or O(1)
  selection in direct-method mode, which is currently O(M) per step. It matters for the lattice at small
  n/q and for colloidal aggregation at large q.
- [ ] **Per-species budgets** (ALGORITHM.md §9) for many-species CRNs. The box allows every voxel to
  change h times, while in a batch of L reactions over q voxels each changes only about L/q times.
- [ ] **More baselines.**
  * A log-time or constant-time exact SSA for the large-network families, e.g. JumpProcesses.jl's NRM,
    DirectCR or RSSACR through juliacall. rebop, an O(M)-per-reaction direct method, flatters leapex
    there.
  * An approximate tau-leaping baseline (GillesPy2's `TauLeapingSolver` or `TauHybridSolver`) to show
    the stiffness and small-number problems directly. Report accuracy next to run time, since run time
    alone favors approximations.
- [ ] **Rare events**: estimate the Schlögl model's mean switching times with leapex and compare with the
  exact values (§1.4); optionally show tau-leaping's bias.
- [ ] **Exactness tests** for the new structures in `tests/test_exactness.py`: the telegraph model (exact
  stationary distribution known) and the stiff dimerization at small counts (CME by matrix exponential).
- [ ] The few-enzyme Michaelis-Menten system and leader election (§1.5), if wanted.

## References

* Y. Cao, D. T. Gillespie, L. R. Petzold. The slow-scale stochastic simulation algorithm. *J. Chem.
  Phys.* 122:014116, 2005 (2005a). [doi:10.1063/1.1824902](https://doi.org/10.1063/1.1824902)
* Y. Cao, D. Gillespie, L. Petzold. Multiscale stochastic simulation algorithm with stochastic partial
  equilibrium assumption for chemically reacting systems. *J. Comput. Phys.* 206:395-411, 2005 (2005b).
  [doi:10.1016/j.jcp.2004.12.014](https://doi.org/10.1016/j.jcp.2004.12.014)
* Y. Cao, D. T. Gillespie, L. R. Petzold. Accelerated stochastic simulation of the stiff enzyme-substrate
  reaction. *J. Chem. Phys.* 123:144917, 2005 (2005c). [doi:10.1063/1.2052596](https://doi.org/10.1063/1.2052596)
* Y. Cao, D. T. Gillespie, L. R. Petzold. Avoiding negative populations in explicit Poisson tau-leaping.
  *J. Chem. Phys.* 123:054104, 2005 (2005d).
* Y. Cao, H. Li, L. Petzold. Efficient formulation of the stochastic simulation algorithm for chemically
  reacting systems. *J. Chem. Phys.* 121:4059, 2004.
* D. Doty, E. Severson. ppsim: A software package for efficiently simulating and visualizing population
  protocols. *CMSB* 2021.
* W. E, D. Liu, E. Vanden-Eijnden. Nested stochastic simulation algorithm for chemical kinetic systems
  with disparate rates. *J. Chem. Phys.* 123:194107, 2005.
* J. Elf, M. Ehrenberg. Spontaneous separation of bi-stable biochemical systems into spatial domains of
  opposite phases. *IEE Proc. Syst. Biol.* 1(2):230-236, 2004. [doi:10.1049/sb:20045021](https://doi.org/10.1049/sb:20045021)
* M. A. Gibson, J. Bruck. Efficient exact stochastic simulation of chemical systems with many species and
  many channels. *J. Phys. Chem. A* 104:1876, 2000.
* D. T. Gillespie. Approximate accelerated stochastic simulation of chemically reacting systems.
  *J. Chem. Phys.* 115:1716, 2001. [doi:10.1063/1.1378322](https://doi.org/10.1063/1.1378322)
* E. L. Haseltine, J. B. Rawlings. Approximate simulation of coupled fast and slow reactions for
  stochastic chemical kinetics. *J. Chem. Phys.* 117:6959, 2002.
* J. I. Lathrop et al. Population-induced phase transitions and the verification of chemical reaction
  networks. *DNA 26*, 2020.
* J. M. McCollum, G. D. Peterson, C. D. Cox, M. L. Simpson, N. F. Samatova. The sorting direct method for
  stochastic simulation of biochemical systems with varying reaction execution behavior. *Comput. Biol.
  Chem.* 30:39, 2006.
* J. Peccoud, B. Ycart. Markovian modeling of gene-product synthesis. *Theor. Popul. Biol.*
  48(2):222-234, 1995. [doi:10.1006/tpbi.1995.1027](https://doi.org/10.1006/tpbi.1995.1027)
* J. Petrack, D. Doty. Exactly simulating stochastic chemical reaction networks in sub-constant time per
  reaction. [arXiv:2508.04079](https://arxiv.org/abs/2508.04079) (batss).
* R. Ramaswamy, N. González-Segredo, I. F. Sbalzarini. A new class of highly efficient exact stochastic
  simulation algorithms for chemical reaction networks. *J. Chem. Phys.* 130:244104, 2009.
  [arXiv:0906.1992](https://arxiv.org/abs/0906.1992)
* M. Rathinam, L. R. Petzold, Y. Cao, D. T. Gillespie. Stiffness in stochastic chemically reacting
  systems: The implicit tau-leaping method. *J. Chem. Phys.* 119:12784, 2003.
  [doi:10.1063/1.1627296](https://doi.org/10.1063/1.1627296)
* M. Rathinam, H. El Samad. Reversible-equivalent-monomolecular tau: A leaping method for "small number
  and stiff" stochastic chemical systems. *J. Comput. Phys.* 224(2):897-923, 2007.
* H. Salis, Y. Kaznessis. Accurate hybrid stochastic simulation of a system of coupled chemical or
  biochemical reactions. *J. Chem. Phys.* 122:054103, 2005.
* F. Schlögl. Chemical reaction models for non-equilibrium phase transitions. *Z. Physik* 253:147-161, 1972.
* A. Slepoy, A. P. Thompson, S. J. Plimpton. A constant-time kinetic Monte Carlo algorithm for simulation
  of large biochemical reaction networks. *J. Chem. Phys.* 128:205101, 2008.
* D. Soloveichik. Robust stochastic chemical reaction networks and bounded tau-leaping. *J. Comput.
  Biol.* 16(3):501-522, 2009.
* V. H. Thanh, R. Zunino, C. Priami. Efficient constant-time complexity algorithm for stochastic
  simulation of large reaction networks. *IEEE/ACM Trans. Comput. Biol. Bioinform.*, 2017.
