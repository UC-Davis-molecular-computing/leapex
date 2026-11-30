"""
Module for describing chemical reaction networks (CRNs).

The notation is the same as in `batss <https://github.com/UC-Davis-molecular-computing/batss>`_
(whose CRN notation was in turn adapted from https://github.com/enricozb/python-crn), so code that
builds reactions for batss works unchanged with leapex:

.. code-block:: python

    from leapex import species, Simulation

    r, f = species('R F')
    lotka_volterra = [
        r >> 2 * r,
        (r + f >> 2 * f).k(1.0),
        f >> None,
    ]
    n = 10 ** 6
    sim = Simulation({r: n // 2, f: n // 2}, lotka_volterra)

``>>`` separates reactants from products, ``+`` combines species, ``2 * r`` gives a stoichiometric
coefficient, ``None`` means no products, ``|`` makes a reaction reversible, ``.k(...)`` sets the
(forward) rate constant and ``.r(...)`` the reverse rate constant.
"""

from __future__ import annotations  # needed for forward references in type hints

import copy
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, TypeAlias
from xml.dom import minidom


def species(sp: str | Iterable[str]) -> tuple[Specie, ...]:
    """
    Create a tuple of :class:`Specie` objects.

    Args:
        sp: A string or iterable of strings giving the names of the species being created.
            If a single string, species names are interpreted as whitespace-separated.

    Examples:

    .. code-block:: python

        w, x, y, z = species('W X Y Z')
        rxn = x + y >> z + w

    .. code-block:: python

        w, x, y, z = species(['W', 'X', 'Y', 'Z'])
        rxn = x + y >> z + w
    """
    species_names_list: list[str]
    if isinstance(sp, str):
        species_names_list = sp.split()
    else:
        species_names_list = [specie.strip() for specie in sp]

    if len(species_names_list) != len(set(species_names_list)):
        raise ValueError(f"species_list {species_names_list} cannot contain duplicates.")

    return tuple(Specie(name) for name in species_names_list)


SpeciePair: TypeAlias = tuple["Specie", "Specie"]


def replace_reversible_rxns(rxns: Iterable[Reaction]) -> list[Reaction]:
    """
    Args:
        rxns: list of :class:`Reaction`'s

    Returns: list of :class:`Reaction`'s, where every reversible reaction in `rxns` has been replaced by
        two irreversible reactions, and all others have been left as they are
    """
    new_rxns: list[Reaction] = []
    for rxn in rxns:
        if not rxn.reversible:
            new_rxns.append(copy.deepcopy(rxn))
        else:
            forward_rxn = Reaction(
                reactants=rxn.reactants,
                products=rxn.products,
                k=rxn.rate_constant,
                rate_constant_units=rxn.rate_constant_units,
                reversible=False,
            )
            reverse_rxn = Reaction(
                reactants=rxn.products,
                products=rxn.reactants,
                k=rxn.rate_constant_reverse,
                rate_constant_units=rxn.rate_constant_reverse_units,
                reversible=False,
            )
            new_rxns.extend([forward_rxn, reverse_rxn])
    return new_rxns


@dataclass(frozen=True)
class Specie:
    """A chemical species. Create these with :func:`species`."""

    name: str
    is_special_specie: bool = False
    """Always False in leapex. (batss uses it to mark the filler species it adds; leapex adds none.
    The field is kept so that code written for batss, which filters on it, still works.)"""

    def __add__(self, other: Specie | Expression) -> Expression:
        """Sum this species with another species or expression, e.g. ``a + b``."""
        if isinstance(other, Expression):
            return other + Expression([self])
        elif isinstance(other, Specie):
            return Expression([self]) + Expression([other])

        raise NotImplementedError()

    __radd__ = __add__

    def __rshift__(self, other: Specie | Expression | None) -> Reaction:
        """Irreversible reaction with this species as the reactant: ``a >> b`` (``a >> None`` has no products)."""
        if other is not None:
            return Reaction(self, other)
        else:
            return Reaction(self, Expression([]))

    def __rrshift__(self, other: Specie | Expression | None) -> Reaction:
        """Irreversible reaction with this species as the product: ``b >> a`` (``None >> a`` has no reactants)."""
        if other is not None:
            return Reaction(other, self)
        else:
            return Reaction(Expression([]), self)

    def __or__(self, other: Specie | Expression | None) -> Reaction:
        """Reversible reaction with this species on the left: ``a | b`` (``a | None`` has no products)."""
        return Reaction(self, Expression([]) if other is None else other, reversible=True)

    def __ror__(self, other: Specie | Expression | None) -> Reaction:
        """Reversible reaction with this species on the right: ``b | a`` (``None | a`` has no reactants)."""
        return Reaction(Expression([]) if other is None else other, self, reversible=True)

    def __mul__(self, other: int) -> Expression:
        """Repeat this species ``other`` times, e.g. ``a * 2`` is ``a + a``."""
        if isinstance(other, int):
            return other * Expression([self])
        else:
            raise NotImplementedError()

    def __rmul__(self, other: int) -> Expression:
        """Repeat this species ``other`` times, e.g. ``2 * a`` is ``a + a``."""
        if isinstance(other, int):
            return other * Expression([self])
        else:
            raise NotImplementedError()

    def __str__(self) -> str:
        """The species name."""
        return self.name

    # The dataclass-generated repr ("Specie(name='F', is_special_specie=False)") makes anything holding
    # species unreadable, e.g. printing Simulation.config_dict. The name is the useful identifier.
    __repr__ = __str__

    def __lt__(self, other: object) -> bool:
        """Order species by name."""
        if not isinstance(other, Specie):
            return NotImplemented
        return self.name < other.name

    def __eq__(self, other: object) -> bool:
        """Species are equal if they have the same name and :data:`is_special_specie` flag."""
        if not isinstance(other, Specie):
            return NotImplemented
        return self.name == other.name and self.is_special_specie == other.is_special_specie

    def __hash__(self) -> int:
        """Hash consistent with :meth:`__eq__`."""
        return hash((self.name, self.is_special_specie))

    __req__ = __eq__


@dataclass(frozen=True)
class Expression:
    """
    Class used for very basic symbolic manipulation of left/right hand
    side of stoichiometric equations. Not very user friendly; users should
    just use the :func:`species` function and manipulate those to get their
    reactions.
    """

    species: list[Specie]
    """ordered list of species in expression, e.g, A+A+B is [A,A,B]"""

    def __add__(self, other: Expression | Specie) -> Expression:
        """Concatenate the species of this expression with another expression or species."""
        if isinstance(other, Expression):
            species_copy = list(self.species)
            species_copy.extend(other.species)
            return Expression(species_copy)
        elif isinstance(other, Specie):
            return self + Expression([other])
        else:
            raise NotImplementedError()

    def __rmul__(self, coeff: int) -> Expression:
        """Repeat this expression ``coeff`` times, e.g. ``2 * (a + b)`` is ``a + b + a + b``."""
        if isinstance(coeff, int):
            species_copy = []
            for _ in range(coeff):
                species_copy.extend(self.species)
            return Expression(species_copy)
        else:
            raise NotImplementedError()

    __mul__ = __rmul__

    def __rshift__(self, expr: Specie | Expression | None) -> Reaction:
        """Irreversible reaction with this expression as the reactants (``None`` means no products)."""
        if expr is not None:
            return Reaction(self, expr)
        else:
            return Reaction(self, Expression([]))

    def __rrshift__(self, other: Specie | Expression | None) -> Reaction:
        """Irreversible reaction with this expression as the products (``None`` means no reactants)."""
        # `None >> 2*a` and `None >> a + b`: no reactants
        return Reaction(Expression([]) if other is None else other, self)

    def __or__(self, other: Specie | Expression | None) -> Reaction:
        """Reversible reaction with this expression on the left (``None`` means no products)."""
        return Reaction(self, Expression([]) if other is None else other, reversible=True)

    def __ror__(self, other: Specie | Expression | None) -> Reaction:
        """Reversible reaction with this expression on the right (``None`` means no reactants)."""
        return Reaction(Expression([]) if other is None else other, self, reversible=True)

    def __str__(self) -> str:
        """The species joined by ``+``, e.g. ``A + A + B``."""
        return " + ".join(s.name for s in self.species)

    def __len__(self) -> int:
        """Number of species in the expression, counting multiplicity."""
        return len(self.species)

    def get_species(self) -> set[Specie]:
        """
        Returns the set of species in this expression, not their
        coefficients.
        """
        return set(self.species)


avogadro = 6.02214076e23


def concentration_to_count(concentration: float, volume: float) -> int:
    """

    Args:
        concentration: units of M (molar) = moles / liter
        volume: units of liter

    Returns:
        count of molecule with `concentration` in `volume`
    """
    return round(avogadro * concentration * volume)


class RateConstantUnits(Enum):
    """Units in which a reaction's rate constant is given."""
    stochastic = "stochastic"
    """Stochastic (molecule-count) units: for a reaction with ``o`` reactants, (volume units)^(o-1)/s,
    e.g. L/s for a bimolecular reaction with the volume in liters. The simulated propensity is this
    constant divided by ``volume ** (o - 1)`` times the falling factorials of the reactant counts."""

    mass_action = "mass_action"
    """Mass-action (molar) units: for a reaction with ``o`` reactants, M^(1-o)/s, e.g. /M/s for a
    bimolecular reaction or M/s for a zeroth-order one. Converted to stochastic units by dividing by
    Avogadro's number to the power ``o - 1``."""


@dataclass
class Reaction:
    """
    Representation of a stoichiometric reaction using a pair of Expressions,
    one for the reactants and one for the products.
    """

    reactants: Expression
    """The left side of species in the reaction."""

    products: Expression
    """The right side of species in the reaction."""

    rate_constant: float = 1
    """Rate constant of forward reaction."""

    rate_constant_reverse: float = 1
    """Rate constant of reverse reaction (only used if :py:data:`Reaction.reversible` is true)."""

    rate_constant_units: RateConstantUnits = RateConstantUnits.stochastic
    """Units of forward rate constant."""

    rate_constant_reverse_units: RateConstantUnits = RateConstantUnits.stochastic
    """Units of reverse rate constant."""

    reversible: bool = False
    """Whether reaction is reversible, i.e. products &rarr; reactants is a reaction also."""

    def __init__(
        self,
        reactants: Specie | Expression,
        products: Specie | Expression,
        k: float = 1,
        r: float = 1,
        rate_constant_units: RateConstantUnits = RateConstantUnits.stochastic,
        rate_constant_reverse_units: RateConstantUnits = RateConstantUnits.stochastic,
        reversible: bool = False,
    ) -> None:
        """
        Args:
            reactants: left side of species in the reaction
            products: right side of species in the reaction
            k: Rate constant of forward reaction
            r: Rate constant of reverse reaction (only used if :py:data:`Reaction.reversible` is true
            rate_constant_units: Units of forward rate constant
            rate_constant_reverse_units: Units of reverse rate constant
            reversible: Whether reaction is reversible
        """
        if not (isinstance(reactants, Specie) or isinstance(reactants, Expression)):
            raise ValueError(
                "Attempted construction of reaction with type of reactants "
                f"as {type(reactants)}. Type of reactants must be Species "
                "or Expression"
            )
        if not (isinstance(products, Specie) or isinstance(products, Expression)):
            raise ValueError(
                "Attempted construction of products with type of products "
                f"as {type(products)}. Type of products must be Species "
                "or Expression"
            )

        if isinstance(reactants, Specie):
            reactants = Expression([reactants])
        if isinstance(products, Specie):
            products = Expression([products])

        self.reactants = reactants
        self.products = products
        self.rate_constant = float(k)
        self.rate_constant_reverse = float(r)
        self.rate_constant_units = rate_constant_units
        self.rate_constant_reverse_units = rate_constant_reverse_units
        self.reversible = reversible

    def is_unimolecular(self) -> bool:
        """
        Returns: true if there is one reactant
        """
        return self.num_reactants() == 1

    def is_bimolecular(self) -> bool:
        """
        Returns: true if there are two reactants
        """
        return self.num_reactants() == 2

    def symmetric(self) -> bool:
        """
        Returns: true if there are two reactants that are the same species
        """
        return self.num_reactants() == 2 and self.reactants.species[0] == self.reactants.species[1]

    def symmetric_products(self) -> bool:
        """
        Returns: true if there are two products that are the same species
        """
        return self.num_products() == 2 and self.products.species[0] == self.products.species[1]

    def num_reactants(self) -> int:
        """
        Returns: number of reactants
        """
        return len(self.reactants)

    def num_products(self) -> int:
        """
        Returns: number of products
        """
        return len(self.products)

    def is_conservative(self) -> bool:
        """
        Returns: true if number of reactants equals number of products
        """
        return self.num_reactants() == self.num_products()

    def reactant_if_unimolecular(self) -> Specie:
        """
        Returns: unique reactant if there is only one
        Raises: ValueError if there are multiple reactants
        """
        if self.is_unimolecular():
            return self.reactants.species[0]
        else:
            raise ValueError(f"reaction {self} is not unimolecular")

    def product_if_unique(self) -> Specie:
        """
        Returns: unique product if there is only one
        Raises: ValueError if there are multiple products
        """
        if self.num_products() == 1:
            return self.products.species[0]
        else:
            raise ValueError(f"reaction {self} does not have exactly one product")

    def reactants_if_bimolecular(self) -> tuple[Specie, Specie]:
        """
        Returns: pair of reactants if there are exactly two
        Raises: ValueError if there are not exactly two reactants
        """
        if self.is_bimolecular():
            return self.reactants.species[0], self.reactants.species[1]
        else:
            raise ValueError(f"reaction {self} is not bimolecular")

    def reactant_names_if_bimolecular(self) -> tuple[str, str]:
        """
        Returns: pair of reactant names if there are exactly two
        Raises: ValueError if there are not exactly two reactants
        """
        r1, r2 = self.reactants_if_bimolecular()
        return r1.name, r2.name

    def products_if_exactly_two(self) -> tuple[Specie, Specie]:
        """
        Returns: pair of products if there are exactly two
        Raises: ValueError if there are not exactly two products
        """
        if self.num_products() == 2:
            return self.products.species[0], self.products.species[1]
        else:
            raise ValueError(f"reaction {self} does not have exactly two products")

    def product_names_if_exactly_two(self) -> tuple[str, str]:
        """
        Returns: pair of product names if there are exactly two
        Raises: ValueError if there are not exactly two products
        """
        p1, p2 = self.products_if_exactly_two()
        return p1.name, p2.name

    def generativity(self) -> int:
        """
        Returns: number of products minus number of reactants
        """
        return self.num_products() - self.num_reactants()

    def __str__(self) -> str:
        """Human-readable form, e.g. ``A + B -->(1.0) C``, showing the reverse rate if reversible."""
        rev_rate_str = f"({self.rate_constant_reverse})<" if self.reversible else ""
        return f"{self.reactants} {rev_rate_str}-->({self.rate_constant}) {self.products}"

    def __repr__(self) -> str:
        """Constructor-like representation of the reaction."""
        return f"Reaction({repr(self.reactants)}, {repr(self.products)}, {self.rate_constant})"

    @property
    def rate_constant_stochastic(self) -> float:
        """
        Returns: forward rate constant in stochastic units (converts from mass-action if necessary,
        dividing by Avogadro's number to the power ``order - 1``)
        """
        return (
            self.rate_constant
            if self.rate_constant_units == RateConstantUnits.stochastic
            else self.rate_constant / avogadro ** (self.num_reactants() - 1)
        )

    @property
    def rate_constant_reverse_stochastic(self) -> float:
        """
        Returns: reverse rate constant in stochastic units (converts from mass-action if necessary,
        dividing by Avogadro's number to the power ``order - 1`` of the reverse reaction)
        """
        return (
            self.rate_constant_reverse
            if self.rate_constant_reverse_units == RateConstantUnits.stochastic
            else self.rate_constant_reverse / avogadro ** (self.num_products() - 1)
        )

    def k(self, coeff: float, units: RateConstantUnits = RateConstantUnits.stochastic) -> Reaction:
        """
        Changes the reaction coefficient to `coeff` and returns `self`.

        This is useful for including the rate constant during the construction
        of a reaction. For example

        .. code-block:: python

            x, y, z = species("X Y Z")
            rxns = [
                (x + y >> z).k(2.5),
                (z >> x).k(1.5),
                (z >> y).k(0.5)),
            ]

        args:
            coeff: float
                The new reaction coefficient
            units: float
                units of rate constant (default stochastic). Mass-action units are converted
                according to the order of the reaction (for a unimolecular reaction the two kinds of
                units coincide; batss instead rejects mass-action units there).
        """
        self.rate_constant_units = units
        self.rate_constant = coeff
        return self

    def r(self, coeff: float, units: RateConstantUnits = RateConstantUnits.stochastic) -> Reaction:
        """
        Changes the reverse reaction reaction rate constant to `coeff` and returns `self`.

        This is useful for including the rate constant during the construction
        of a reaction. For example

        .. code-block:: python

            x, y, z = species("X Y Z")
            rxns = [
                (x + y | z).k(2.5).r(1.5),
            ]

        args:
            coeff: float
                The new reverse reaction rate constant
            units: float
                units of rate constant (default stochastic), converted according to the order of
                the reverse reaction
        """
        if not self.reversible:
            raise ValueError("cannot set r on an irreversible reaction")
        self.rate_constant_reverse_units = units
        self.rate_constant_reverse = coeff
        return self

    def get_species(self) -> tuple[Specie, ...]:
        """
        Return:
            the species present in the products and reactants.
        """
        all_species = []
        all_species_set = set()
        for s in self.reactants.species + self.products.species:
            if s not in all_species_set:
                all_species.append(s)
                all_species_set.add(s)
        return tuple(all_species)


@dataclass
class CRN:
    """
    Representation of a CRN, a set of reactions together with an ordering of its species.
    """

    reactions: list[Reaction]
    """The reactions comprising the CRN, as written by the user (reversible reactions included)."""

    species: list[Specie]
    """The species in the CRN, ordered by the index that represents them in the simulator."""

    def __str__(self) -> str:
        """List of the string forms of the CRN's reactions."""
        return str([str(rxn) for rxn in self.reactions])

    def irreversible_reactions(self) -> list[Reaction]:
        """The reactions with every reversible reaction split into its two directions."""
        return replace_reversible_rxns(self.reactions)

    def order(self) -> int:
        """
        Returns: the order of the CRN, the greatest number of reactants in any reaction
        (reversible reactions are counted in both directions).
        """
        return max(rxn.num_reactants() for rxn in self.irreversible_reactions())

    def generativity(self) -> int:
        """
        Returns: the generativity of the CRN, the greatest number of products minus reactants
        in any reaction (reversible reactions are counted in both directions).
        """
        return max(rxn.generativity() for rxn in self.irreversible_reactions())

    def exportable_reactions(self, volume: float) -> list[tuple[list[int], list[int], float]]:
        """
        Returns: the irreversible reactions as ``(reactant indices, product indices, rate)``
        triples for the Rust simulator, where indices refer to :data:`CRN.species` (with repetition
        for stoichiometric coefficients) and ``rate`` is the stochastic rate constant divided by
        ``volume ** (order - 1)``. The propensity of a reaction is then ``rate`` times the product
        over reactant species of the falling factorial ``x (x-1) ... (x-m+1)``.
        """
        index = {sp: i for i, sp in enumerate(self.species)}
        exported: list[tuple[list[int], list[int], float]] = []
        for rxn in self.irreversible_reactions():
            reactants = [index[s] for s in rxn.reactants.species]
            products = [index[s] for s in rxn.products.species]
            order = len(reactants)
            rate = rxn.rate_constant_stochastic / volume ** (order - 1)
            exported.append((reactants, products, float(rate)))
        return exported


def species_in_rxns(rxns: Iterable[Reaction]) -> list[Specie]:
    """
    Args:
        rxns: iterable of :class:`Reaction`'s

    Returns: list of species (without repetitions) in :class:`Reaction`'s in `rxns`
    """
    species_set: set[Specie] = set()
    species_list: list[Specie] = []
    for rxn in rxns:
        for sp in rxn.reactants.species + rxn.products.species:
            if sp not in species_set:
                species_set.add(sp)
                species_list.append(sp)
    return species_list


def gpac_format(rxns: Iterable[Reaction], init_config: dict[Specie, int]) -> tuple[list[Any], dict[Any, int]]:
    """
    Create a gpac CRN in the form of equivalent initial configuration and list of gpac Reaction objects.

    These can be simulated using the Gillespie algorithm (with the rebop package as a backend)
    in gpac using gpac.rebop_crn_counts, and plotted using gpac.plot_crn_counts.
    Requires the optional package ``gpac``.

    Args:
        rxns: reactions to translate to gpac
        init_config: dict mapping each (leapex) :class:`Specie` to its initial count

    Returns:
        A tuple of (reactions, config) essentially equivalent to the leapex init_config and rxns
        but using the gpac package's versions of those data structures.
    """
    import gpac as gp  # type: ignore

    gp_init = {gp.Specie(name=sp.name): count for sp, count in init_config.items()}
    gp_rxns = []
    for rxn in rxns:
        gp_reactants = [gp.Specie(name=sp.name) for sp in rxn.reactants.species]
        gp_products = [gp.Specie(name=sp.name) for sp in rxn.products.species]
        gp_rxn = (gp.Expression(gp_reactants) >> gp.Expression(gp_products)).k(rxn.rate_constant)
        if rxn.reversible:
            gp_rxn.r(rxn.rate_constant_reverse)
        gp_rxns.append(gp_rxn)

    return gp_rxns, gp_init


def gillespy2_format(init_config: dict[Specie, int], rxns: Iterable[Reaction], volume: float = 1.0) -> Any:
    """
    Create a gillespy2 Model object from a CRN description. Requires the optional package ``gillespy2``.

    Args:
        init_config: dict mapping each :class:`Specie` to its initial count
        rxns: reactions to translate
        volume: volume in liters

    Returns:
        An equivalent gillespy2 Model object
    """
    import gillespy2  # type: ignore

    rxns = replace_reversible_rxns(rxns)
    species_list = species_in_rxns(rxns)
    model = gillespy2.Model()

    init_config = defaultdict(int, init_config)

    gillespy2_species = {s: gillespy2.Species(name=s.name, initial_value=init_config[s]) for s in species_list}
    model.add_species(list(gillespy2_species.values()))
    model.volume = volume
    rates = [gillespy2.Parameter(name="r" + str(i), expression=r.rate_constant) for i, r in enumerate(rxns)]
    model.add_parameter(rates)
    for rxn, rate in zip(rxns, rates):
        reactants = {gillespy2_species[s]: rxn.reactants.species.count(s) for s in rxn.reactants.get_species()}
        # Divide rate by 2 in same-species bimolecular reaction because gillespy2 propensity would be x(x-1)
        if list(reactants.values()) == [2]:
            assert rate.expression is not None
            rate.expression = float(rate.expression) / 2
        products = {gillespy2_species[s]: rxn.products.species.count(s) for s in rxn.products.get_species()}
        model.add_reaction(gillespy2.Reaction(reactants=reactants, products=products, rate=rate))
    return model


def stochkit_format(
    rxns: Iterable[Reaction], init_config: dict[Specie, int], volume: float = 1.0, name: str = "CRN"
) -> str:
    """

    Args:
        rxns: reactions to translate to StochKit format
        init_config: dict mapping each :class:`Specie` to its initial count
        volume: volume in liters
        name: name of the CRN

    Returns:
        string describing CRN in StochKit XML format
    """
    rxns = replace_reversible_rxns(rxns)
    species_list = species_in_rxns(rxns)

    root = minidom.Document()

    model = root.createElement("Model")
    root.appendChild(model)

    def add_text_node(parent: Any, tag: str, text: str) -> None:
        """Append to ``parent`` a child element ``tag`` containing ``text``."""
        node = root.createElement(tag)
        parent.appendChild(node)
        node.appendChild(root.createTextNode(text))

    add_text_node(model, "Description", name)
    add_text_node(model, "NumberOfReactions", str(len(rxns)))
    add_text_node(model, "NumberOfSpecies", str(len(species_list)))

    species_node = root.createElement("SpeciesList")
    model.appendChild(species_node)
    for specie in species_list:
        specie_node = root.createElement("Species")
        species_node.appendChild(specie_node)
        add_text_node(specie_node, "Id", specie.name)
        add_text_node(specie_node, "Description", specie.name)
        add_text_node(specie_node, "InitialPopulation", str(init_config.get(specie, 0)))

    rxns_node = root.createElement("ReactionsList")
    model.appendChild(rxns_node)
    for idx, rxn in enumerate(rxns):
        rxn_node = root.createElement("Reaction")
        rxns_node.appendChild(rxn_node)
        add_text_node(rxn_node, "Id", f"R{idx}")
        add_text_node(rxn_node, "Description", str(rxn))
        add_text_node(rxn_node, "Type", "mass-action")
        rate = rxn.rate_constant_stochastic
        if rxn.is_bimolecular():
            rate /= volume
        add_text_node(rxn_node, "Rate", f"{rate}")

        reactants_node = root.createElement("Reactants")
        rxn_node.appendChild(reactants_node)
        for reactant in rxn.reactants.get_species():
            reactant_node = root.createElement("SpeciesReference")
            reactants_node.appendChild(reactant_node)
            reactant_node.setAttribute("id", reactant.name)
            reactant_node.setAttribute("stoichiometry", str(rxn.reactants.species.count(reactant)))

        products_node = root.createElement("Products")
        rxn_node.appendChild(products_node)
        for product in rxn.products.get_species():
            product_node = root.createElement("SpeciesReference")
            products_node.appendChild(product_node)
            product_node.setAttribute("id", product.name)
            product_node.setAttribute("stoichiometry", str(rxn.products.species.count(product)))

    stochkit_xml: str = root.toprettyxml(indent="  ")
    return stochkit_xml


def write_stochkit_file(
    filename: str, rxns: Iterable[Reaction], init_config: dict[Specie, int], volume: float = 1.0, name: str = "CRN"
) -> None:
    """
    Write stochkit file
    Args:
        filename: name of file to write
        rxns: reactions to translate to StochKit format
        init_config: dict mapping each :class:`Specie` to its initial count
        volume: volume in liters
        name: name of the CRN
    """
    xml = stochkit_format(rxns, init_config, volume, name)
    with open(filename, "w") as f:
        f.write(xml)


__all__ = [
    "species",
    "Specie",
    "Expression",
    "Reaction",
    "RateConstantUnits",
    "CRN",
    "avogadro",
    "concentration_to_count",
    "replace_reversible_rxns",
    "species_in_rxns",
    "gpac_format",
    "gillespy2_format",
    "stochkit_format",
    "write_stochkit_file",
]
