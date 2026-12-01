"""Generate and execute examples/dsd_oscillator.ipynb:

    python scripts/make_dsd_oscillator_notebook.py [--no-execute]

The notebook simulates the full mechanistic model of the DNA strand displacement oscillator of Srinivas et al.
(Science 2017), including toehold occlusion, and tests its reactions against the authors' model. Executing it runs
one stochastic simulation of more than 10^8 reactions (some minutes) and downloads the authors' data. Its last
section shows the timings that benchmark/run_dsd_realtime.py measured and cached in
benchmark/data/dsd_realtime/realtime.json (the notebook only reads that file).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from notebook_tools import build_notebook  # noqa: E402

cells: list[tuple[str, str]] = []
model_cells: list[str] = []  # the code cells that build the model (see model_namespace below)


def md(text: str) -> None:
    """Append a markdown cell to the notebook."""
    cells.append(("markdown", text.strip("\n")))


def code(text: str, model: bool = False) -> None:
    """Append a code cell to the notebook; model=True marks a cell that builds the model."""
    cells.append(("code", text.strip("\n")))
    if model:
        model_cells.append(text.strip("\n"))


SI = "https://www.biorxiv.org/content/biorxiv/suppl/2017/07/29/138420.DC2/138420-1.pdf"

md(rf"""
# DNA strand displacement oscillator

This notebook simulates a much larger CRN than those in [crn_examples.ipynb](crn_examples.ipynb): the full
*mechanistic model* of the DNA strand displacement oscillator of Srinivas, Parkin, Seelig, Winfree and Soloveichik,
[Enzyme-free nucleic acid dynamical systems](https://doi.org/10.1126/science.aal2052), Science 2017
([bioRxiv](https://www.biorxiv.org/content/10.1101/138420v2)). It implements the rock-paper-scissors CRN

$$B + A \to 2B, \qquad C + B \to 2C, \qquad A + C \to 2A$$

with DNA: each formal species is a signal strand, and each formal reaction is a module of fuel complexes and strands
(React, Backward, Produce, Helper, CatHelper) that consumes two signal strands and releases two, through a cascade of
toehold-mediated strand displacement reactions. Section S6 of the paper's
[supplementary information]({SI}) (SI) describes a CRN with one reaction per strand displacement step, which the
authors fit to their fluorescence data. Besides the intended reactions it models three imperfections:

* **truncated outputs**: some React and Produce complexes carry a truncated output strand, which cannot act as the
  input of another module ([SI §S6.1]({SI}#page=46), Fig. S12);
* **leak**: Produce complexes and Helper strands react slowly even without a signal
  ([SI §S3.2]({SI}#page=15), [§S6.2]({SI}#page=47));
* **toehold occlusion** ([SI §S3.3]({SI}#page=18), [§S6.3]({SI}#page=47)): an open toehold binds its complement on
  another molecule where no strand displacement can follow, sequestering both molecules in an inactive complex for
  a while: $X + Y \rightleftharpoons X{{:}}Y$.

The [DSD oscillator example of ppsim](https://github.com/UC-Davis-molecular-computing/ppsim-rust/blob/main/examples/crn.ipynb)
has only the intended strand displacement reactions: it leaves out truncated outputs, leak, toehold occlusion and
CatHelper, and uses one rate constant, $10^6$ /M/s, for every reaction (it is timed against this model at the end of
this notebook). Here we build the whole model, translated function by function
from the authors' Mathematica implementation (SI ref. [91], the notebook `full oscillator.nb` in
[mechanistic_model.zip](http://users.ece.utexas.edu/~soloveichik/supplementary/oscillator/mechanistic_model.zip)).
""")

code(rf"""
# Full mechanistic model of the DNA strand displacement oscillator of Srinivas et al., "Enzyme-free nucleic acid
# dynamical systems", Science 2017 (https://doi.org/10.1126/science.aal2052). It is a translation of the authors'
# Mathematica model (SI ref. [91]: "full oscillator.nb" in the zip file below). Section, table and figure numbers refer
# to the supplementary information (SI); "#page=" links open the PDF at that page.
SI = "{SI}"
MODEL_ZIP = "http://users.ece.utexas.edu/~soloveichik/supplementary/oscillator/mechanistic_model.zip"

nM = 1e-9  # molar
fuels = 100 * nM  # each fuel is added at 100 nM in the experiments (SI Fig. S27, {SI}#page=44)
cat_frac = 0.25  # 25 of each module's 100 nM of Helper is CatHelper (Fig. S27; SI §S3.4, {SI}#page=19)

# The module implementing the formal reaction U + V -> X + Y (here X = Y = U), with history domains n, o of the
# outputs X and Y (SI §S2.1-§S3.1 and Figs. S7-S9, {SI}#page=11):
#   React step:   U + React <-> Back + ReactInt  (kfwd1, kback),   V + ReactInt -> Flux  (kfwd2)
#   Produce step: Flux + Produce <-> X + ProduceInt  (kfwd1, kback),   ProduceInt + Helper -> Y  (kfwd2)
# Rate constants in /M/s, measured separately for each step (SI Table S2, {SI}#page=22).
# The last number is the rate constant (/M/s) of the Produce-Helper leak (SI §S6.2, {SI}#page=47) used in [91];
# for comparison, SI Table S4 ({SI}#page=25) estimates 3.13, 1.99 and 10.07 /M/s.
modules = {{  # formal reaction: (U, V, X, Y, n, o, React step, Produce step, leak)
    "B+A->2B": ("b", "a", "b", "b", 11, 12, (1.8e5, 6.2e5, 2.7e5), (6.0e5, 4.6e5, 1.5e6), 2.5),
    "C+B->2C": ("c", "b", "c", "c", 21, 22, (8.6e4, 9.8e5, 3.0e5), (1.6e6, 2.4e5, 2.6e6), 1.6),
    "A+C->2A": ("a", "c", "a", "a", 31, 32, (2.7e5, 1.1e6, 1.4e5), (2.1e5, 2.2e5, 1.2e6), 8.4),
}}

# Toehold occlusion X + Y <-> X:Y (SI §S6.3, {SI}#page=47): association rate constant k_on (/M/s), "somewhat
# arbitrarily" 2e6, and the fitted dissociation rate constant k_off (/s; 0.226 in SI Table S7, {SI}#page=49)
k_on = 2e6
k_off = 10**-0.646192635007638
# fitted truncation parameter (SI §S6.1, {SI}#page=46; Table S7): the truncated React complex and each of the two
# singly truncated Produce complexes start at trunc_frac * 100 nM (see module() below)
trunc_frac = 0.11009064123411984
# fraction of the Produce and Helper fuels that already leaked at time 0 ("initial leak"; SI §S6.2 and §S6.4,
# {SI}#page=47; Table S7)
leak_frac = 0.075

# The three experiments of Fig. 4B of the paper (SI Fig. S28, {SI}#page=45), named in [91] after the order in which
# the modules fire; (A, B, C) = (0, 10, 13), (11, 0, 13) and (11, 10, 3) nM of signal were added. The initial
# signals in the model were fitted instead (SI §S6.4 and Table S7, {SI}#page=48): these amounts (nM) of
# Ap, Br and Cj, on top of the 7.5 nM of Aq, Bs and Ck released by the initial leak.
experiments = {{
    "CAB": (-6.315892397974167, -0.9396445296262321, 1.061001453596841),
    "ABC": (-3.279117622300479, -4.91538243558551, 2.744867590620945),
    "BCA": (-2.8229885600683993, -0.09425610213120095, -0.06992772715029005),
}}
""", model=True)

md(r"""
## The model

Species are nested tuples that mirror the Mathematica expressions of [91]: `("sig", "b", 11)` is the signal strand
for B with history domain 11, `("react", ("backward", "b", "a"), ("flux", "a", 11))` is the React complex of the
module $B + A \to 2B$, and so on. Below they get the names of the SI's naming scheme. Each formal signal is
represented by two strands that differ only in their *history domain*, e.g. `Br` and `Bs` for B.
""")

code(rf"""
from collections import defaultdict

# Each formal signal is two strands that differ only in their history domain (SI §S2.1, {SI}#page=11)
signals = {{
    "a": [("sig", "a", 31), ("sig", "a", 32)],
    "b": [("sig", "b", 11), ("sig", "b", 12)],
    "c": [("sig", "c", 21), ("sig", "c", 22)],
}}
rxns = []  # (reactants, products, rate constant in /s or /M/s, kind)
conc = defaultdict(float)  # initial concentrations (M), except for the signals added in each experiment
leaks = []  # the Produce-Helper leak reactions, added below together with their versions for occluded species


def module(u, v, x, y, n, o, react_k, produce_k, k_leak):
    # The module implementing u + v -> x + y: bibi[...] in [91]. Intended pathways: SI §S3.1 and Figs. S7-S9
    # ({SI}#page=12) and §S6.1 ({SI}#page=46); leak: §S3.2, Figs. S10b and S11b ({SI}#page=15) and §S6.2.
    back = ("backward", u, v)
    kfwd1, kback, kfwd2 = react_k
    # React step: input u displaces the Backward strand from React (reversibly); then input v displaces the Flux
    # strand from ReactInt. A truncated Flux strand ("truncflux") cannot trigger the Produce step (Fig. S12,
    # {SI}#page=17). Waste complexes are inert and not modeled.
    for su in signals[u]:
        for flux_kind in ("flux", "truncflux"):
            react, react_int = ("react", back, (flux_kind, v, n)), ("react", su, (flux_kind, v, n))
            rxns.append(((su, react), (react_int, back), kfwd1, "displacement"))
            rxns.append(((react_int, back), (su, react), kback, "displacement"))
            for sv in signals[v]:
                rxns.append(((sv, react_int), ((flux_kind, v, n),), kfwd2, "displacement"))
    # Produce step: Flux displaces output x from Produce (reversibly); then Helper displaces output y from
    # ProduceInt. CatHelper also does that, and in addition releases the Flux strand (SI §S3.4 and Fig. S14,
    # {SI}#page=19). Either output strand may be truncated ("truncsig"): a truncated strand cannot act as the input of
    # another module, but, as in [91], a truncated x can still bind ProduceInt in the backward Produce reaction.
    flux = ("flux", v, n)
    kfwd1, kback, kfwd2 = produce_k
    for sx in ("sig", "truncsig"):
        for sy in ("sig", "truncsig"):
            produce, produce_int = ("prod", (sx, x, n), (sy, y, o)), ("prod", flux, (sy, y, o))
            rxns.append(((flux, produce), ((sx, x, n), produce_int), kfwd1, "displacement"))
            rxns.append((((sx, x, n), produce_int), (flux, produce), kback, "displacement"))
    for sy in ("sig", "truncsig"):
        produce_int = ("prod", flux, (sy, y, o))
        rxns.append(((produce_int, ("helper", x, y, o)), ((sy, y, o),), kfwd2, "displacement"))
        rxns.append(((produce_int, ("cathelper", x, y, o)), ((sy, y, o), flux), kfwd2, "displacement"))

    # Initial concentrations, as in [91] (SI §S6.1): React starts at (1 - trunc_frac) * 100 nM intact and
    # trunc_frac * 100 nM with a truncated Flux strand. The intact Produce starts at (1 - trunc_frac) * 100 nM (some of
    # it leaked, below) and each of the two singly truncated Produce complexes at trunc_frac * 100 nM, so Produce
    # complexes total (1 + trunc_frac) * 100 nM, about 111 nM; the doubly truncated Produce starts at 0.
    conc[("react", back, ("flux", v, n))] += (1 - trunc_frac) * fuels
    conc[("react", back, ("truncflux", v, n))] += trunc_frac * fuels
    conc[("prod", ("sig", x, n), ("sig", y, o))] += (1 - trunc_frac) * fuels
    conc[("prod", ("truncsig", x, n), ("sig", y, o))] += trunc_frac * fuels
    conc[("prod", ("sig", x, n), ("truncsig", y, o))] += trunc_frac * fuels
    conc[back] += fuels
    conc[("helper", x, y, o)] += (1 - cat_frac) * fuels
    conc[("cathelper", x, y, o)] += cat_frac * fuels

    # Produce-Helper leak (SI Fig. S10b, {SI}#page=15): Helper displaces output y from an intact Produce complex,
    # leaving a Leaked-Produce complex, from which a Flux strand still releases output x (Fig. S11b, {SI}#page=16).
    produce, helper = ("prod", ("sig", x, n), ("sig", y, o)), ("helper", x, y, o)
    leaked = ("prod", ("sig", x, n), helper)
    leaks.append(((produce, helper), (leaked, ("sig", y, o)), k_leak))
    rxns.append(((flux, leaked), (("sig", x, n),), produce_k[0], "leak"))
    # Initial leak (SI §S6.2): a fraction leak_frac of Produce and Helper has already leaked at time 0
    conc[produce] -= leak_frac * fuels
    conc[helper] -= leak_frac * fuels
    conc[leaked] += leak_frac * fuels
    conc[("sig", y, o)] += leak_frac * fuels


module_ends = []  # number of reactions after each module (to show some of them below)
for params in modules.values():
    module(*params)
    module_ends.append(len(rxns))
""", model=True)

code(rf"""
# Toehold occlusion (SI §S3.3 and Fig. S13, {SI}#page=18; §S6.3, {SI}#page=47): every pair of species X, Y matching
# one of these pairs of templates binds reversibly, X + Y <-> X:Y, with rate constants k_on * multiplicity and k_off
# (generateOcclusionReactions in [91]; multiplicity 2 counts two independent ways to occlude). In a template, "_"
# matches anything, a set matches any of its elements, and "?u" matches anything, but it must match the same thing in
# X and in Y (like the pattern a_ that [91] uses in both templates).
H = {{"helper", "cathelper"}}
FLUX = {{"flux", "truncflux"}}
occlusion_templates = [  # (template for X, template for Y, multiplicity)
    # within a module, like ReactACAp and HelperAAq
    (("react", ("backward", "?u", "_"), "_"), (H, "?u", "_", "_"), 2),
    # within a module, like ProduceABrBs and A
    (("prod", ("sig", "b", "_"), "_"), ("sig", "a", "_"), 1),
    (("prod", ("sig", "c", "_"), "_"), ("sig", "b", "_"), 1),
    (("prod", ("sig", "a", "_"), "_"), ("sig", "c", "_"), 1),
    # within a module, like ProduceIntABrBs and HelperBBs
    (("prod", ("flux", "a", "_"), ("sig", "b", "_")), (H, "b", "_", "_"), 1),
    (("prod", ("flux", "b", "_"), ("sig", "c", "_")), (H, "c", "_", "_"), 1),
    (("prod", ("flux", "c", "_"), ("sig", "a", "_")), (H, "a", "_", "_"), 1),
    # across modules, like ReactBABr and BackCB
    (("react", ("backward", "?u", "_"), "_"), ("backward", "_", "?u"), 1),
    # across modules, like ReactIntApCAp and HelperCCk
    (("react", ("sig", "a", "_"), (FLUX, "_", "_")), (H, "c", "_", "_"), 2),
    (("react", ("sig", "b", "_"), (FLUX, "_", "_")), (H, "a", "_", "_"), 2),
    (("react", ("sig", "c", "_"), (FLUX, "_", "_")), (H, "b", "_", "_"), 2),
    # across modules, like ProduceBCjCk and BackBA
    (("prod", ("sig", "c", "_"), "_"), ("backward", "b", "_"), 1),
    (("prod", ("sig", "b", "_"), "_"), ("backward", "a", "_"), 1),
    (("prod", ("sig", "a", "_"), "_"), ("backward", "c", "_"), 1),
    # across modules, like ProduceBCjCk and ProduceABrBs
    (("prod", ("sig", "c", "_"), "_"), ("prod", ("sig", "b", "_"), ("sig", "b", "_")), 2),
    (("prod", ("sig", "b", "_"), "_"), ("prod", ("sig", "a", "_"), ("sig", "a", "_")), 2),
    (("prod", ("sig", "a", "_"), "_"), ("prod", ("sig", "c", "_"), ("sig", "c", "_")), 2),
    # across modules, like ProduceIntABrBs and BackCB
    (("prod", ("flux", "a", "_"), ("sig", "b", "_")), ("backward", "c", "_"), 1),
    (("prod", ("flux", "b", "_"), ("sig", "c", "_")), ("backward", "a", "_"), 1),
    (("prod", ("flux", "c", "_"), ("sig", "a", "_")), ("backward", "b", "_"), 1),
    # across modules, like ProduceBCjCk and ProduceIntABrBs
    (("prod", ("sig", "c", "_"), "_"), ("prod", ("flux", "a", "_"), ("sig", "b", "_")), 1),
    (("prod", ("sig", "a", "_"), "_"), ("prod", ("flux", "b", "_"), ("sig", "c", "_")), 1),
    (("prod", ("sig", "b", "_"), "_"), ("prod", ("flux", "c", "_"), ("sig", "a", "_")), 1),
]


def match(template, s, bound):
    # whether species s matches the template, given (and extending) the bindings of the "?" variables
    if template == "_":
        return True
    if isinstance(template, str) and template.startswith("?"):
        return bound.setdefault(template, s) == s
    if isinstance(template, set):
        return s in template
    if isinstance(template, tuple):
        return isinstance(s, tuple) and len(s) == len(template) and all(
            match(t, part, bound) for t, part in zip(template, s)
        )
    return template == s


def all_species():
    return sorted({{s for r in rxns for s in r[0] + r[1]}} | set(conc), key=repr)


species_without_occlusion = all_species()
for template_x, template_y, multiplicity in occlusion_templates:
    for sx in species_without_occlusion:
        bound = {{}}
        if match(template_x, sx, bound):
            for sy in species_without_occlusion:
                if match(template_y, sy, dict(bound)):
                    rxns.append(((sx, sy), (("occ", sx, sy),), k_on * multiplicity, "occlusion"))
                    rxns.append(((("occ", sx, sy),), (sx, sy), k_off, "occlusion"))

# Leak needs no toehold, so occluded Produce complexes and Helper strands leak too (SI §S6.3, {SI}#page=48;
# generateLeakReactions in [91]): each leak reaction P + H -> ... also happens with P and/or H inside an occluded
# complex, which then releases its other molecule too.
species_with_occlusion = all_species()


def forms(s):
    # s itself, and every occluded complex containing it, with the other molecule of that complex
    yield s, ()
    for c in species_with_occlusion:
        if c[0] == "occ" and s in c[1:]:
            yield c, tuple(m for m in c[1:] if m != s)


for (produce, helper), products, k_leak in leaks:
    for p, p_partners in forms(produce):
        for h, h_partners in forms(helper):
            rxns.append(((p, h), products + p_partners + h_partners, k_leak, "leak"))
""", model=True)

code(rf"""
from collections import Counter
from functools import reduce
from operator import add

from leapex import species, Simulation, RateConstantUnits, concentration_to_count, avogadro

# Names follow the SI's naming scheme (SI §S2.2, Fig. S6, {SI}#page=11; Figs. S7-S14): for the module U + V -> X + Y
# with outputs Xn and Yo: ReactUVXn, BackUV, ReactIntUjVXn (holding Uj), FluxVXn, ProduceVXnYo, ProduceIntVXnYo,
# HelperXYo, CatHelperXnYo and Leaked-ProduceVXnYo (Fig. S10b). Truncated strands and the complexes that hold them
# get "Trunc" (like ReactTruncCBCj and FluxTruncBCj in Fig. S12), and an occluded pair X, Y is the complex X:Y.
strand_names = {{31: "Ap", 32: "Aq", 11: "Br", 12: "Bs", 21: "Cj", 22: "Ck"}}
second_input = {{11: "A", 12: "A", 21: "B", 22: "B", 31: "C", 32: "C"}}  # V of the module with outputs of that history


def name(s):
    kind = s[0]
    if kind in ("sig", "truncsig"):
        return strand_names[s[2]] + ("Trunc" if kind == "truncsig" else "")
    if kind == "backward":
        return "Back" + s[1].upper() + s[2].upper()
    if kind in ("flux", "truncflux"):
        return ("FluxTrunc" if kind == "truncflux" else "Flux") + s[1].upper() + strand_names[s[2]]
    if kind == "helper":
        return "Helper" + s[1].upper() + strand_names[s[3]]
    if kind == "cathelper":
        return "CatHelper" + strand_names[s[3] - 1] + strand_names[s[3]]
    if kind == "react":
        inner, flux = s[1], s[2]
        trunc = "Trunc" if flux[0] == "truncflux" else ""
        if inner[0] == "backward":
            return "React" + trunc + inner[1].upper() + inner[2].upper() + strand_names[flux[2]]
        return "ReactInt" + trunc + name(inner) + flux[1].upper() + strand_names[flux[2]]
    if kind == "prod":
        first, second = s[1], s[2]
        if first[0] == "flux":
            return "ProduceInt" + first[1].upper() + strand_names[first[2]] + name(second)
        if second[0] == "helper":
            return "Leaked-Produce" + second_input[first[2]] + name(first) + strand_names[second[3]]
        return "Produce" + second_input[first[2]] + name(first) + name(second)
    if kind == "occ":
        return name(s[1]) + ":" + name(s[2])
    raise ValueError(f"unknown species {{s}}")


dsd_species = all_species()
names = {{s: name(s) for s in dsd_species}}
assert len(set(names.values())) == len(names)
specie = dict(zip(dsd_species, species([names[s] for s in dsd_species])))

# leapex reactions; rate constants are in mass-action units (/M/s and /s), with the volume in liters
dsd = [
    (reduce(add, map(specie.get, reactants)) >> reduce(add, map(specie.get, products))).k(
        k, units=RateConstantUnits.mass_action
    )
    for reactants, products, k, kind in rxns
]
kinds = [kind for _, _, _, kind in rxns]
print(f"{{len(dsd_species)}} species and {{len(dsd)}} reactions: {{dict(Counter(kinds))}}")
print("reactions of the module B + A -> 2B without truncated strands:")
for i in range(module_ends[0]):
    if not any("Trunc" in names[s] for s in rxns[i][0] + rxns[i][1]):
        print(f"  {{kinds[i]:>12}}: {{dsd[i]}}")
first_occlusion = kinds.index("occlusion")
print("and for example:")
for i in (kinds.index("leak", first_occlusion), first_occlusion, first_occlusion + 1, len(dsd) - 1):
    print(f"  {{kinds[i]:>12}}: {{dsd[i]}}")
""", model=True)

code(r"""
def initial_concentrations(experiment, nonnegative=True):
    # initial concentrations (M) in one of the three experiments
    c = dict(conc)
    for x, added in zip("abc", experiments[experiment]):
        first, second = signals[x]
        c[first] = c.get(first, 0.0) + added * nM
        # The fitted amount can make the concentration of the first strand (Ap, Br or Cj) negative, which the ODEs of
        # [91] allow. Molecular counts cannot be negative, so take the deficit from the other strand of that signal.
        if nonnegative and c[first] < 0:
            c[second] += c[first]
            c[first] = 0.0
    return c


print({names[s]: f"{c / nM:.2f} nM" for s, c in initial_concentrations("CAB").items() if c > 0})
""", model=True)

md(rf"""
## Checking the model against the authors' ODEs

The authors simulated the model with ordinary differential equations (mass-action kinetics). Solving the same ODEs
here reproduces their fit to the measured Helper concentrations ([SI Fig. S29]({SI}#page=48)) and the signal
oscillations it implies ([SI Fig. S30]({SI}#page=50)). If their data ([91]) can be downloaded, the next cell also
recomputes their fitting objective: for each experiment, the mean squared error of the Helper consumption rates
$-d[\text{{Helper}}]/dt$ at data points 20 to 1000, summed over the three experiments ([SI §S6.4]({SI}#page=48));
`myFit` in [91] gives 0.08638876 at the fitted parameters.

To compare with the experiments, "Helper" is the total of Helper and CatHelper ([SI §S5.1]({SI}#page=43)) and a signal
is the total of its two strands, in both cases including occluded molecules, as in [91].
""")

code(rf"""
import io
import urllib.request
import zipfile

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp, trapezoid

index = {{s: i for i, s in enumerate(dsd_species)}}
stoichiometry = np.zeros((len(index), len(rxns)))  # net change of each species in each reaction
for j, reaction in enumerate(rxns):
    for s in reaction[0]:
        stoichiometry[index[s], j] -= 1
    for s in reaction[1]:
        stoichiometry[index[s], j] += 1
first = np.array([index[r[0][0]] for r in rxns])
second = np.array([index[r[0][1]] if len(r[0]) == 2 else 0 for r in rxns])
bimolecular = np.array([len(r[0]) == 2 for r in rxns])
rate_constants = np.array([r[2] for r in rxns])


def rates(c):  # mass-action rate (M/s) of every reaction in concentrations c
    return rate_constants * c[first] * np.where(bimolecular, c[second], 1.0)


def jacobian(t, c):
    d = np.zeros((len(rxns), len(index)))  # derivative of each rate with respect to each concentration
    rows = np.arange(len(rxns))
    d[rows, first] = rate_constants * np.where(bimolecular, c[second], 1.0)
    d[rows[bimolecular], second[bimolecular]] += rate_constants[bimolecular] * c[first[bimolecular]]
    return stoichiometry @ d


def solve_odes(c0, times):  # concentrations (M) at the given times (s)
    c0 = np.array([c0.get(s, 0.0) for s in dsd_species])
    solution = solve_ivp(lambda t, c: stoichiometry @ rates(c), (0, times[-1]), c0, method="LSODA", jac=jacobian,
                         t_eval=times, rtol=1e-10, atol=1e-18)
    return solution.y


def containing(test):  # indices of the species s with test(s), and of the occluded complexes that contain one
    return [index[s] for s in dsd_species if test(s) or (s[0] == "occ" and (test(s[1]) or test(s[2])))]


signal_indices = {{x: containing(lambda s, x=x: s[0] == "sig" and s[1] == x) for x in "abc"}}
helper_indices = {{x: containing(lambda s, x=x: s[0] in ("helper", "cathelper") and s[1] == x) for x in "abc"}}
colors = {{"a": "#257de0", "b": "#f47230", "c": "#00b894"}}

try:  # the authors' data: measured Helper concentrations and their time derivatives (SI §S6.4)
    with urllib.request.urlopen(MODEL_ZIP, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    data = {{
        (e, f): np.loadtxt(archive.open(f"mechanistic_model/OscillatorData/{{e}}_{{f}}.csv"), delimiter=",")
        for e in experiments
        for f in ("Helper", "HelperDiff")
    }}
except Exception as error:
    data = None
    print(f"could not get the authors' data ({{error}}), so it is not shown")

times = np.linspace(0, 60 * 3600, 1201)  # 60 hours
loss = 0.0
fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True, layout="constrained")
for column, experiment in enumerate(experiments):
    # with the initial concentrations of [91], some of them negative (see initial_concentrations)
    c = solve_odes(initial_concentrations(experiment, nonnegative=False), times)
    for x in "abc":
        axes[0, column].plot(times / 3600, c[signal_indices[x]].sum(axis=0) / nM, color=colors[x], lw=2)
        axes[1, column].plot(times / 3600, c[helper_indices[x]].sum(axis=0) / nM, "--", color=colors[x], lw=2)
    if data is not None:
        measured = data[experiment, "Helper"]
        for i, x in enumerate("abc"):
            axes[1, column].plot(measured[:, 0], measured[:, i + 1], color=colors[x], lw=1)
        # the fitting objective of [91]: data points 20 to 1000 of the Helper consumption rates (nM/hour)
        derivatives = data[experiment, "HelperDiff"][19:1000]
        c = solve_odes(initial_concentrations(experiment, nonnegative=False), derivatives[:, 0] * 3600)
        flows = stoichiometry @ np.array([rates(ci) for ci in c.T]).T  # d/dt of every species (M/s)
        model = np.array([-flows[helper_indices[x]].sum(axis=0) / nM * 3600 for x in "abc"]).T
        loss += np.mean((model - derivatives[:, 1:]) ** 2)
    axes[0, column].set_title(f"experiment {{experiment}}")
    axes[1, column].set_xlabel("time (hours)")
axes[0, 0].set_ylabel("signal (nM), ODE")
axes[1, 0].set_ylabel("Helper + CatHelper (nM)")
axes[0, 0].legend(handles=[Line2D([], [], color=colors[x], lw=2, label=x.upper()) for x in "abc"])
styles = [Line2D([], [], color="#666666", lw=1, label="measured"), Line2D([], [], color="#666666", ls="--", lw=2,
                                                                        label="ODE")]
axes[1, 0].legend(handles=styles if data is not None else styles[1:])
if data is not None:
    print(f"fitting objective (myFit in [91]): {{loss:.8f}}; [91] gives 0.08638876")
""")


md(r"""
The leapex reactions must be these same reactions with these rate constants: in any configuration, the propensity of
each reaction (per second) must be its mass-action rate (M/s) times $N_A V$. A check in a random configuration in which
every species is present:
""")

code(r"""
volume = 1e-12  # liters
random_counts = np.random.default_rng(1).integers(1, 10**6, size=len(dsd_species))
test = Simulation(dict(zip(map(specie.get, dsd_species), random_counts)), dsd, volume=volume)
expected = rates(random_counts / (avogadro * volume)) * avogadro * volume
difference = np.abs(np.array(test.simulator.propensities()) - expected) / expected
print(f"largest relative difference over the {len(dsd)} reactions: {difference.max():.1e}")
""")

md(r"""
## Stochastic simulation at a small volume

The ODEs describe the limit of large molecular counts. To simulate the CRN with leapex we need a volume. The
experiments used about 1.5 mL (see below), but first a much smaller volume with the same concentrations:
$V = 10^{-14}$ L = 10 fL, about the volume of ten *E. coli* cells. There each fuel starts at about 600 molecules,
and each signal is at most a few dozen. Rate constants are given in mass-action units (/M/s, and /s for the dissociation
of occluded complexes) and the volume in liters, so time is in seconds.

This simulates more than $10^8$ reactions. When a batch would contain fewer than about 5 reactions, as at these small
counts, leapex takes ordinary Gillespie steps (the direct method) instead, each of which recomputes all 495
propensities; this run takes a few minutes.
""")

code(r"""
volume = 1e-14  # liters
experiment = "CAB"
inits = {specie[s]: concentration_to_count(c, volume) for s, c in initial_concentrations(experiment).items()}
sim = Simulation({sp: count for sp, count in inits.items() if count > 0}, dsd, volume=volume, seed=1)
print(f"{sim.n:,} molecules")
sim.run(60 * 3600, 60)  # 60 hours, recording the configuration every minute
print(f"simulated {sim.stats['reactions']:,} reactions")
""")

code(r"""
hours = sim.history.index / 3600
to_nM = 1 / (avogadro * volume * nM)  # a molecular count, in nM
ode = solve_odes(initial_concentrations(experiment), times)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
for x in "abc":
    signal = sim.history[[names[dsd_species[i]] for i in signal_indices[x]]].sum(axis=1)
    helper = sim.history[[names[dsd_species[i]] for i in helper_indices[x]]].sum(axis=1)
    axes[0].plot(hours, signal * to_nM, color=colors[x], lw=1)
    axes[1].plot(hours, helper * to_nM, color=colors[x], lw=1)
    axes[0].plot(times / 3600, ode[signal_indices[x]].sum(axis=0) / nM, "--", color=colors[x], lw=2)
    axes[1].plot(times / 3600, ode[helper_indices[x]].sum(axis=0) / nM, "--", color=colors[x], lw=2)
axes[0].set_ylabel("signal (nM)")
axes[1].set_ylabel("Helper + CatHelper (nM)")
for ax in axes:
    ax.set_xlabel("time (hours)")
fig.suptitle(f"experiment {experiment} in {volume:g} L")
p = fig.legend(
    handles=[Line2D([], [], color=colors[x], lw=2, label=x.upper()) for x in "abc"]
    + [Line2D([], [], color="#666666", lw=1, label="leapex"), Line2D([], [], color="#666666", ls="--", lw=2, label="ODE")],
    loc="outside right upper",
)
""")

md(r"""
With a few dozen molecules of each signal, the oscillations are noisy, and runs differ a lot from one another. In
this run (seed 1), all three signals stay high most of the time, and the Helper strands are used up much faster than
in the ODE solution: 12 to 16 nM of each are left after 60 hours, against 41 to 44 nM. In seven more runs with seeds 2
to 8 (not shown; a few minutes each), 25 to 35 nM were left in one run and 46 to 56 nM in the other six; averaged over
all eight runs, 43 nM are left, close to the ODEs. In most of these runs, a signal falls to a few molecules, or none,
for hours at a time, and meanwhile little Helper is used. Fuel used up faster also means less toehold occlusion, so
this run took $1.16 \times 10^8$ reactions, fewer than the $1.4 \times 10^8$ expected from the ODEs (computed below),
while the other seven took 1.37 to $1.49 \times 10^8$. Smaller volumes are even noisier; larger ones approach the
ODEs, but take longer to simulate (see below).

## Can we simulate the actual experiment?

The SI says the reactions ran in quartz cuvettes "with a total volume 1.6 ml" ([SI §S1]({SI}#page=4)). The same
lab's other experiments with these cuvettes filled them with 1.5 mL
([Zhang & Winfree 2010](https://doi.org/10.1093/nar/gkq088)), so we take $V = 1.5$ mL. Then each fuel species is about
$9 \times 10^{13}$ molecules, $10^{15}$ in all.

The number of reactions to simulate is the integral of the total propensity, which the ODEs give: in a volume $V$, the
expected number of reactions is $N_A V \int_0^{60\text{ h}} \sum_r \text{rate}_r(t)\, dt$.
""".replace("{SI}", SI))

code(r"""
experiment_volume = 1.5e-3  # liters
c = solve_odes(initial_concentrations(experiment), times)
per_liter = trapezoid(np.array([rates(ci) for ci in c.T]), times, axis=0) * avogadro  # reactions per liter
kinds_array = np.array(kinds)
for kind in ("displacement", "leak", "occlusion"):
    share = per_liter[kinds_array == kind].sum() / per_liter.sum()
    print(f"{kind:>12}: {100 * share:9.5f}% of the reactions")
print(f"60 hours: {per_liter.sum():.2e} reactions per liter, {per_liter.sum() * experiment_volume:.1e} in 1.5 mL")
""")

md(r"""
Almost all reactions are toehold occlusion: each occluded complex dissociates after $1/k_{\text{off}} \approx 4.4$
seconds on average, so almost every fuel molecule binds and unbinds about 17,000 to 31,000 times in 60 hours. leapex is exact,
so it simulates every one of these reactions, but in batches. How many reactions does a batch contain? Below are
leapex's work counters (which depend only on the seed, not on the computer) over 10,000 batches at several volumes,
starting from the state of the ODEs halfway through the experiment (30 hours).
""")

code(r"""
midpoint = solve_odes(initial_concentrations(experiment), np.array([0, 30 * 3600]))[:, -1]
print(f"{'volume (L)':>10} {'molecules':>10} {'reactions in 60 h (ODE)':>23} {'reactions/batch':>15} "
      f"{'batches (or Gillespie steps) for 60 h':>37}")
for v in (1e-14, 1e-11, 1e-8, experiment_volume):
    counts = {specie[s]: concentration_to_count(ci, v) for s, ci in zip(dsd_species, midpoint)}
    sim_v = Simulation({sp: count for sp, count in counts.items() if count > 0}, dsd, volume=v, seed=1)
    step = 1e-6
    while sim_v.stats["batches"] + sim_v.stats["direct_steps"] < 10_000:
        sim_v.run(step, step, timer=False)
        step *= 2
    s = sim_v.stats
    per_batch = s["reactions"] / (s["batches"] + s["direct_steps"])  # a Gillespie step counts as a batch of 1
    total = per_liter.sum() * v
    print(f"{v:>10.1e} {sim_v.n:>10.1e} {total:>23.1e} {per_batch:>15,.0f} {total / per_batch:>37.1e}")
""")

md(r"""
leapex has no trouble with the experiment's $10^{15}$ molecules: there a batch contains about 800,000 reactions.
But 60 hours of the experiment are about $2 \times 10^{19}$ reactions, so about $3 \times 10^{13}$ batches, and a
batch does work proportional to the number of reactions in the CRN (495 here). Measured below, a batch at this volume
takes about 25 µs on one core of the computer used, so the 60 hours would take about 21 years to simulate. So
simulating the experiment at its real molecular counts is not feasible. Almost all of the
cost is toehold occlusion: only about 0.1% of the reactions are strand displacement or leak. Once batches are long
(from about $10^{-13}$ L here), the number of batches grows like $\sqrt{V}$ (the number of reactions like $V$, the
reactions per batch like $\sqrt{V}$); below that, leapex takes Gillespie steps, whose number grows like $V$. Small
volumes are cheap: the 10 fL run above, all Gillespie steps, takes a few minutes.

At the experiment's counts, though, a stochastic simulation would hardly differ from the ODEs: with about $10^{12}$
molecules of each signal, the relative fluctuations are about $10^{-6}$. Stochastic effects, like the differences
between the runs above, matter only at small volumes, and those leapex can simulate.

## How large a volume can be simulated in real time?

A simulation runs in *real time* if it takes as long as the experiment: one simulated second per second of wall-clock
time. With the concentrations fixed, the volume $V$ sets the molecular counts, and with them the cost of simulating,
so there is a largest volume that can be simulated in real time. We measured it for two models of the oscillator:

* the full model of this notebook, in experiment CAB, for 60 hours as above;
* the simplified model of
  [ppsim's example](https://github.com/UC-Davis-molecular-computing/ppsim-rust/blob/main/examples/crn.ipynb) ("DSD
  oscillator"): only the intended strand displacement reactions (no leak, truncated strands, CatHelper or toehold
  occlusion), with every rate constant $10^6$ /M/s, 100 nM of each fuel except 75 nM of each Helper, and 11, 10 and
  3 nM of A, B and C (the signals added in experiment BCA, without the initial leak), for 12 hours as there. Its
  modules also take their two inputs in the opposite order: in the module of $B + A \to 2B$, A binds React first and
  B then releases Flux, while in [91] and the full model B binds first. It keeps the waste complexes as species, so
  each of its reactions has two reactants and two products: it is a population protocol, which
  [ppsim](https://github.com/UC-Davis-molecular-computing/ppsim-rust) can simulate as well. With these rate constants
  it uses up its Helper strands within about 3 hours (in the ODEs); then it stops oscillating, and its reactions slow
  down more than tenfold.

The cost of a simulation at volume $V$ is its *cost ratio*: wall-clock seconds per simulated second, averaged over the
experiment. [`benchmark/run_dsd_realtime.py`](../benchmark/run_dsd_realtime.py) measures it at volumes half a decade
apart: at the midpoints of 20 (full model) or 24 (simplified model) equal parts of the experiment, a simulation starts
from the ODE solution at that time, in molecular counts at volume $V$, runs untimed for a short warm-up, and is then
timed for about a second. The volume where the cost ratio is 1 is interpolated between the measured volumes and then
measured directly, twice: right away, and again at the end of the run, about 13 minutes later, to see whether the
computer's speed drifted. Each measurement runs in its own process, on one core of the computer printed below, which was
otherwise idle (other programs running at the same time changed some timings by tens of percent); this notebook
only reads the results, from `benchmark/data/dsd_realtime/realtime.json`. ppsim is measured in two versions: its
current release, 1.0.2, and the same code without one line, explained below.
""")

code(r"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path("../benchmark").resolve()))
from run_dsd_realtime import simple_crn  # the simplified model, as timed

realtime = json.loads(Path("../benchmark/data/dsd_realtime/realtime.json").read_text())
machine = realtime["machine"]
print(f"measured on {machine['processor']}, {machine['platform']}, Python {machine['python']}, "
      f"leapex {machine['leapex']} (commit {machine['leapex_commit']})")
simple = simple_crn()
print(f"simplified model: {len(simple['species'])} species, "
      f"{sum(1 if k_reverse is None else 2 for *_, k_reverse in simple['reactions'])} reactions; the module B + A -> 2B:")
for reactants, products, k, k_reverse in simple["reactions"][:8]:
    print(f"  {' + '.join(reactants)} {'<-->' if k_reverse else '-->'} {' + '.join(products)}")
""")

code(r"""
model_name = {"full": "full model", "simple": "simplified model"}
experiment_volume = realtime["experiment_volume"]
simulator_color = {}  # the color follows the simulator (other colors than A, B, C), the marker and line style the model
for s in realtime["series"].values():
    if s["simulator"] not in simulator_color:
        simulator_color[s["simulator"]] = ["#6a4ce2", "#f2a600", "#008a17"][len(simulator_color)]
model_style = {"full": dict(marker="o", ls="-"), "simple": dict(marker="s", ls="--")}
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained", gridspec_kw={"width_ratios": [3, 2]})
for s in realtime["series"].values():
    color, style = simulator_color[s["simulator"]], model_style[s["crn"]]
    grid = sorted((p for p in s["points"] if p["volume"] != experiment_volume), key=lambda p: p["volume"])
    volumes = [p["volume"] for p in grid]
    ax.fill_between(volumes, [p["ratio_min"] for p in grid], [p["ratio_max"] for p in grid], color=color, alpha=0.12,
                    lw=0)
    ax.plot(volumes, [p["ratio"] for p in grid], color=color, lw=1.5, ms=5, **style,
            label=f"{model_name[s['crn']]}, {s['simulator']}")
    for p in s["points"]:
        if p["volume"] == experiment_volume:  # leapex at the experiment's volume
            ax.plot(p["volume"], p["ratio"], color=color, ms=7, mfc="white", marker=style["marker"], ls="none")
    if s.get("confirm"):  # measured at the interpolated real-time volume
        ax.plot(s["confirm"]["volume"], s["confirm"]["ratio"], "*", color=color, ms=13, mec="white", mew=0.8)
    if s["package"] == "leapex":
        ax2.plot(volumes, [p["reactions_per_batch"] for p in grid], color=color, lw=1.5, ms=5, **style,
                 label=model_name[s["crn"]])
ax.axhline(1, color="#666666", lw=1)
ax.text(0.01, 1.12, "real time", color="#444444", transform=ax.get_yaxis_transform())
for x, text, xshift, ha, y, va in ((1e-8, "10 nL: ppsim's example", 1.3, "left", 0.98, "top"),
                                   (experiment_volume, "1.5 mL: the experiment", 1 / 1.3, "right", 0.02, "bottom")):
    ax.axvline(x, color="#999999", lw=0.8)
    ax.text(x * xshift, y, text, rotation=90, ha=ha, va=va, color="#444444", transform=ax.get_xaxis_transform())
ax.set(xscale="log", yscale="log", ylim=(1e-6, 1e5), xlabel="volume (L)",
       ylabel="wall-clock seconds per simulated second",
       title="cost ratio: average over the experiment (line), range over it (band)")
ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
handles, _ = ax.get_legend_handles_labels()
handles += [Line2D([], [], color="#666666", marker="*", ms=11, ls="none", label="measured at the real-time volume"),
            Line2D([], [], color="#666666", marker="o", mfc="white", ms=7, ls="none", label="leapex at 1.5 mL")]
ax.legend(handles=handles, loc="upper left", fontsize=9)
ax2.set(xscale="log", yscale="log", xlabel="volume (L)", ylabel="reactions per batch (a Gillespie step counts as 1)",
        title="leapex: reactions per batch")
ax2.grid(True, which="major", color="#e6e6e6", lw=0.6)
ax2.legend(loc="lower right", fontsize=9);
""")

code(r"""
def duration(seconds):
    for unit, length in (("years", 365.25 * 86400), ("days", 86400), ("hours", 3600), ("minutes", 60)):
        if seconds >= length:
            return f"{seconds / length:.3g} {unit}"
    return f"{seconds:.2g} seconds"


initial_molar = {"full": sum(initial_concentrations(experiment).values()), "simple": sum(simple["initial"].values())}
rows = []
for s in realtime["series"].values():
    v, confirm, repeat = s.get("realtime_volume"), s.get("confirm"), s.get("confirm_repeat")
    at_experiment = [p for p in s["points"] if p["volume"] == experiment_volume]
    experiment_seconds = realtime["experiments"][s["crn"]]["duration"]
    rows.append({
        "model": model_name[s["crn"]],
        "simulator": s["simulator"],
        "real-time volume (L)": f"{v:.2g}" if v else "",
        "molecules there": f"{initial_molar[s['crn']] * avogadro * v:.1e}" if v else "",
        "cost ratio measured there (and at the end)": f"{confirm['ratio']:.2f}" + (f" ({repeat['ratio']:.2f})" if repeat
                                                                                   else "") if confirm else "",
        "real time throughout the experiment, up to (L)": f"{s['keeps_pace_volume']:.2g}" if s.get("keeps_pace_volume") else "",
        "time to simulate the experiment at 1.5 mL": duration(at_experiment[0]["ratio"] * experiment_seconds)
        if at_experiment else "",
    })
pd.DataFrame(rows)
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), layout="constrained")
for ax, crn in zip(axes, ("full", "simple")):
    for s in realtime["series"].values():
        if s["crn"] == crn and s.get("confirm"):
            windows = s["confirm"]["windows"]
            ax.plot([w["t"] / 3600 for w in windows], [w["wall"] / w["sim"] for w in windows], lw=1.5, ms=4,
                    color=simulator_color[s["simulator"]], marker=model_style[crn]["marker"],
                    label=f"{s['simulator']} at {s['confirm']['volume']:.2g} L")
    ax.axhline(1, color="#666666", lw=1)
    ax.set(ylim=(0, None), xlabel="time in the experiment (hours)", ylabel="wall-clock s per simulated s",
           title=f"{model_name[crn]}, at each simulator's real-time volume")
    ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
    ax.legend(fontsize=9);
""")

md(r"""
So on this computer, leapex simulates the full model in real time up to about **0.4 nL** ($3 \times 10^8$ molecules),
and the simplified model up to about **90 µL** ($6 \times 10^{13}$ molecules), more than 200,000 times as large. The
measurement at the interpolated volume (the stars) gives a cost ratio within 2% of 1 in all four cases, and repeating
it at the end of the run gave the same within 0.5%. The experiment's 1.5 mL is far beyond the full model's real-time
volume: there, its 60 hours would take about 21 years (cost ratio about 3,100), while the simplified model's 12 hours
would take about two days.

The cost varies during the experiment (the bands in the first plot, and the plot just above, at the real-time volumes).
For the simplified model it is highest while the Helper strands last: leapex keeps up with the experiment at every moment,
not just on average, only up to about 7 µL. For the full model the cost varies much less (up to about 0.3 nL).

Why is the full model so much more expensive? At the same volume its cost ratio is about 630 to 1,100 times that of
the simplified model. The table below splits leapex's cost into reactions per simulated second, reactions per batch
and time per batch, each averaged over the experiment, so that the cost ratio is the first divided by the second
times the third. At 1 nL, the full model has about 220 times as many reactions per simulated second (almost all of
them toehold occlusion), and although its batches hold about 2.6 times as many reactions, each takes about 8 times as
long, since every batch bounds and samples all 495 reactions, against 33.
""")

code(r"""
# leapex's work, averaged over the experiment: cost ratio = reactions per second / reactions per batch * time per batch
work = {}
for volume, label in ((1e-9, "1 nL"), (experiment_volume, "1.5 mL")):
    for s in realtime["series"].values():
        if s["package"] == "leapex":
            p = next(p for p in s["points"] if np.isclose(p["volume"], volume, rtol=1e-6, atol=0))
            work[f"{model_name[s['crn']]}, {label}"] = {
                "reactions per simulated second": f"{p['reactions_per_second']:.2e}",
                "reactions per batch": f"{p['reactions_per_batch']:,.0f}",
                "wall-clock µs per batch": f"{1e6 * p['seconds_per_batch']:.1f}",
                "cost ratio": f"{p['ratio']:.3g}",
            }
pd.DataFrame(work).rename_axis("leapex")
""")

md(r"""
### leapex and ppsim on the simplified model

ppsim 1.0.2, the current release, simulates the simplified model in real time only up to about **24 pL**
($1.7 \times 10^7$ molecules), and its cost ratio grows linearly with the volume, not like $\sqrt{V}$ (it went from
0.04 at 1 pL to 4.3 at 100 pL). It processes about $10^7$ interactions per second at every volume from 1 pL to
100 pL (printed below), and this model needs about $0.6\,n$ interactions per simulated second for $n$ molecules, more
than 99.6% of them null (two molecules that do not react). The reason is one line in ppsim 1.0.2,
`self.batch_threshold = self.n / 2;` in `SimulatorMultiBatch::set_n_parameters`
([src/simulator.rs](https://github.com/UC-Davis-molecular-computing/ppsim-rust/blob/v1.0.2/src/simulator.rs#L743)).
It replaces the length of the multibatch epochs computed in the line before, about $\sqrt{n / \ln n}$ times the number
of states, as in the multibatching algorithm of [Berenbrink et al.](https://arxiv.org/abs/2005.03584), by $n/2$
interactions (then capped at $n/4$). In epochs that long, a constant fraction of the interactions are collisions,
which ppsim simulates one at a time, so it spends constant time per interaction. The line came in together with a
debugging print in May 2025; ppsim 1.0.1 does not have it.

Without that line ("ppsim 1.0.2 without n/2 override" here), ppsim simulates the simplified model in real time up to
about **6 nL**, consistent with ppsim's example, which says its simulation at 10 nL takes "a couple seconds of real
time per second of simulated time" (1.3 here). At equal volumes, leapex is about 3,000 to 7,000 times faster than
ppsim 1.0.2 (at 10 to 100 pL) and about 140 times faster than ppsim without that line (at 1 to 10 nL), and its
real-time volume is about 15,000 times as large as the latter's.

At small volumes (below about 1 pL for ppsim 1.0.2, and below about 100 pL without the $n/2$ line), ppsim takes
Gillespie steps during part of the experiment: it switches to them when no two molecules in a multibatch epoch could
react, and back only when more than $2/\sqrt{n}$ of its interactions would react. Gillespie steps are cheap here,
since fewer than 0.4% of the interactions react, so the cost there depends on the mode: that explains the wide bands
of the ppsim curves at small volumes, and the dip of the curve without the $n/2$ line at 0.3 pL.
""")

code(r"""
simple_series = [s for s in realtime["series"].values() if s["crn"] == "simple"]
common = [10.0**e for e in range(-12, -7)]  # volumes (L) to compare (ppsim 1.0.2 stopped after 100 pL)
comparison = pd.DataFrame({
    s["simulator"]: [next((p["ratio"] for p in s["points"] if np.isclose(p["volume"], v, rtol=1e-6, atol=0)), np.nan)
                     for v in common]
    for s in simple_series
}, index=pd.Index([f"{v:g}" for v in common], name="volume (L)"))
for s in simple_series:
    if s["package"] == "ppsim":
        comparison[f"leapex's speedup over {s['simulator']}"] = comparison[s["simulator"]] / comparison["leapex"]
print("simplified model: cost ratio (wall-clock seconds per simulated second), and leapex's speedup")
print(comparison.map(lambda x: "" if np.isnan(x) else f"{x:.3g}").to_string())
print()
for s in simple_series:
    if s["package"] == "ppsim" and "override" not in s["simulator"]:  # (the other build's speed depends on its mode)
        speeds = [(p["volume"], sum(w["interactions"] for w in p["windows"]) / sum(w["wall"] for w in p["windows"]))
                  for p in sorted(s["points"], key=lambda p: p["volume"])]
        print(f"{s['simulator']}, interactions per wall-clock second: "
              + ", ".join(f"{v:.1g} L: {speed:.1e}" for v, speed in speeds))
""")

md(r"""
### Checks

Two checks of these measurements. Each simulator also ran its experiment in one piece from time 0, at one small
volume: the full model for all 60 hours at 10 fL, and the simplified model for all 12 hours at 1 nL with leapex and
for its first 2 hours at 1 pL with ppsim. The wall-clock time of such a run should agree with the estimate from the
windows over the same span, and the simulated signals should follow the ODEs, which checks that all simulators run
the same model on the same time scale. At 10 fL, though, a single run of the full model follows the ODEs only roughly
(see above), and its cost depends on how many reactions it happens to take, so only rough agreement is expected
there.
""")

code(r"""
series_list = list(realtime["series"].values())
fig, axes = plt.subplots(1, len(series_list), figsize=(3.4 * len(series_list), 3.6), layout="constrained")
rows = []
for ax, s in zip(axes, series_list):
    run = s["validation"]
    to_nM = 1 / (avogadro * run["volume"] * nM)
    hours = np.array(run["times"]) / 3600
    for x in "abc":
        ax.plot(hours, np.array(run["groups"][x.upper()]) * to_nM, color=colors[x], lw=1)
        ax.plot(hours, np.array(run["groups_ode"][x.upper()]) * to_nM, "--", color=colors[x], lw=1.5)
    ax.set_title(f"{model_name[s['crn']]}, {run['volume']:g} L\n{s['simulator']}", fontsize=9)
    ax.set_xlabel("time (hours)")
    rows.append({"model": model_name[s["crn"]], "simulator": s["simulator"], "volume (L)": f"{run['volume']:g}",
                 "simulated (hours)": f"{run['duration'] / 3600:g}", "wall-clock time (s)": f"{run['wall']:.1f}",
                 "estimated from the windows (s)": f"{run['windowed_estimate']:.1f}" if run["windowed_estimate"] else ""})
axes[0].set_ylabel("signal (nM)")
fig.legend(handles=[Line2D([], [], color=colors[x], lw=2, label=x.upper()) for x in "abc"]
           + [Line2D([], [], color="#666666", lw=1, label="simulation"),
              Line2D([], [], color="#666666", ls="--", lw=1.5, label="ODE")], loc="outside right upper")
pd.DataFrame(rows)
""")

md(r"""
For the simplified model, the runs in one piece took as long as the windows predict: 110 s against 108 s (leapex,
12 hours at 1 nL) and 271 s against 272 s (ppsim 1.0.2, 2 hours at 1 pL). Two runs took less, for reasons the windows
cannot see. At 1 pL, ppsim without the $n/2$ line switches to Gillespie steps about 1.5 hours into its 2-hour run,
once fewer than $2/\sqrt{n}$ (0.24% here, against 0.36% at the start) of its interactions react, and then stays
there, while each window starts a new simulation, in multibatch mode (41 s against 54 s; at its real-time volume it
never switches). And the full model's run at 10 fL is the run shown earlier, which
took $1.16 \times 10^8$ reactions instead of the $1.4 \times 10^8$ expected (170 s against 208 s). The simulated signals
follow the ODEs, the full model's only roughly at 10 fL, as expected there.

## Summary

On one core of this computer, simulating as fast as the experiment runs:

| model | simulator | largest real-time volume |
|---|---|---|
| full model (this notebook) | leapex | about 0.4 nL |
| simplified model (ppsim's example) | leapex | about 90 µL |
| simplified model | ppsim 1.0.2 without its $n/2$ line | about 6 nL |
| simplified model | ppsim 1.0.2 | about 24 pL |

The experiment itself used about 1.5 mL: about 4 million times the full model's real-time volume, but only about 16 times
the simplified model's. The full model's extra cost comes from toehold occlusion (99.9% of its reactions) and from
its size: every batch bounds and samples all 495 of its reactions.
""")


def model_namespace() -> dict:
    """Run the cells that build the model, as the notebook does, and return their variables (rxns, names,
    initial_concentrations, dsd, ...). benchmark/run_dsd_realtime.py uses it to time the CRN this notebook shows."""
    import contextlib
    import io

    namespace: dict = {}
    with contextlib.redirect_stdout(io.StringIO()):  # the cells print summaries for the notebook
        for source in model_cells:
            exec(source, namespace)
    return namespace


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "examples" / "dsd_oscillator.ipynb"
    build_notebook(cells, out, execute="--no-execute" not in sys.argv, timeout=7200)
