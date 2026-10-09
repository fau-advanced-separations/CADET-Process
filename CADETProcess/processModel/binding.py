from typing import Any, Optional
from warnings import warn

import numpy as np

from CADETProcess import CADETProcessError
from CADETProcess.dataStructure import (
    Bool,
    Float,
    FloatList,
    PositiveFloat,
    RangedInteger,
    SizedFloatList,
    SizedPositiveList,
    SizedRangedIntegerList,
    SizedUnsignedIntegerList,
    SizedUnsignedList,
    String,
    Structure,
    UnsignedFloat,
    UnsignedInteger,
    frozen_attributes,
)

from .componentSystem import ComponentSystem

__all__ = [
    "BindingBaseClass",
    "NoBinding",
    "Linear",
    "Langmuir",
    "LangmuirLDF",
    "LangmuirLDFLiquidPhase",
    "BiLangmuir",
    "BiLangmuirLDF",
    "FreundlichLDF",
    "StericMassAction",
    "AntiLangmuir",
    "Spreading",
    "MobilePhaseModulator",
    "ExtendedMobilePhaseModulator",
    "SelfAssociation",
    "BiStericMassAction",
    "MultistateStericMassAction",
    "SimplifiedMultistateStericMassAction",
    "Saska",
    "GeneralizedIonExchange",
    "HICUnified",
    "HICConstantWaterActivity",
    "HICWaterOnHydrophobicSurfaces",
    "MultiComponentColloidal",
    "AffinityComplexTitration",
    "ColloidalParticleAdsorption",
]


@frozen_attributes
class BindingBaseClass(Structure):
    """
    Abstract base class for parameters of binding models.

    Attributes
    ----------
    name : str
        name of the binding model.
    component_system : ComponentSystem
        system of components.
    n_comp : int
        number of components.
    n_binding_sites : int
        Number of binding sites.
        Relevant for Multi-Site isotherms such as Bi-Langmuir.
        The default is 1.
    bound_states : list of unsigned integers.
        Number of binding sites per component.
    non_binding_component_indices : list
        (Hardcoded) list of non binding modifier components (e.g. pH).
    is_kinetic : bool
        If False, adsorption is assumed to be in rapid equilibriu.
        The default is True.
    """

    name = String()
    is_kinetic = Bool(
        default=True,
        unit=None,
        description=(
            "Kinetic (true) vs. quasi-stationary/rapid-equilibrium (false) "
            "adsorption."
        ),
    )

    n_binding_sites = RangedInteger(lb=1, ub=1, default=1)
    _bound_states = SizedRangedIntegerList(
        size=("n_binding_sites", "n_comp"), lb=0, ub=1, default=1
    )
    non_binding_component_indices = []

    _parameters = ["is_kinetic"]

    def __init__(
        self,
        component_system: ComponentSystem,
        name: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """
        Initialize binding model.

        Parameters
        ----------
        component_system: ComponentSystem
            Component system of the binding model.
        name: str
            Name of the binding model.

        """
        self.component_system = component_system
        self.name = name

        super().__init__(*args, **kwargs)

    @property
    def model(self) -> str:
        """str: Name of the binding model."""
        return self.__class__.__name__

    @property
    def component_system(self) -> ComponentSystem:
        """ComponentSystem: Component system of the binding model."""
        return self._component_system

    @component_system.setter
    def component_system(self, component_system: ComponentSystem) -> None:
        if not isinstance(component_system, ComponentSystem):
            raise TypeError("Expected ComponentSystem")
        self._component_system = component_system

    @property
    def n_comp(self) -> int:
        """int: Number of components."""
        return self.component_system.n_comp

    @property
    def bound_states(self) -> list[int]:
        """list[int]: Number of bound states per component."""
        bound_states = self._bound_states
        for i in self.non_binding_component_indices:
            bound_states[i] = 0
        return bound_states

    @bound_states.setter
    def bound_states(self, bound_states: np.ndarray) -> None:
        indices = self.non_binding_component_indices
        if any(bound_states[i] > 0 for i in indices):
            raise CADETProcessError("Cannot set bound state for non-binding component.")

        self._bound_states = bound_states

    @property
    def n_bound_states(self) -> int:
        """int: Number of bound states."""
        return sum(self.bound_states)

    def check_config(self) -> bool:
        """
        Check constraints between parameters that descriptors cannot express.

        Returns
        -------
        bool
            True if the binding model is configured consistently. False otherwise.
        """
        return True

    def __repr__(self) -> str:
        """str: String representation of the binding model."""
        return f"{self.__class__.__name__}(\
            component_system={self.component_system}, name={self.name})')"

    def __str__(self) -> str:
        """str: String representation of the binding model."""
        if self.name is None:
            return self.__class__.__name__
        return self.name


class NoBinding(BindingBaseClass):
    """
    Dummy class for units that do not experience binging behavior.

    The number of components is set to zero for this class.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialize NoBinding."""
        super().__init__(ComponentSystem(), name="NoBinding")


class Linear(BindingBaseClass):
    """
    Linear binding model.

    Attributes
    ----------
    adsorption_rate : list of unsigned floats.
        Adsorption rate constants. Length depends on `n_comp`.
    desorption_rate : list of unsigned floats.
        Desorption rate constants. Length depends on `n_comp`.
    """

    adsorption_rate = SizedUnsignedList(
        size="n_comp",
        unit=r"\frac{\mathrm{m}^{3}_{\mathrm{MP}}}{\mathrm{m}^{3}_{\mathrm{SP}}\cdot\mathrm{s}}",
        description="Adsorption rate constant.",
    )
    desorption_rate = SizedUnsignedList(
        size="n_comp",
        unit=r"\frac{1}{\mathrm{s}}",
        description="Desorption rate constant.",
    )

    _parameters = [
        "adsorption_rate",
        "desorption_rate",
    ]

    @property
    def k_eq(self) -> list[float]:
        """list[float]: Equilibrium constant."""
        return np.divide(self.adsorption_rate, self.desorption_rate).tolist()

    @property
    def henry_coefficient(self) -> list[float]:
        """list[float]: Henry coefficient."""
        return self.k_eq


class Langmuir(BindingBaseClass):
    """
    Multi Component Langmuir binding model.

    Attributes
    ----------
    adsorption_rate : list of unsigned floats.
        Adsorption rate constants. Length depends on `n_comp`.
    desorption_rate : list of unsigned floats.
        Desorption rate constants. Length depends on `n_comp`.
    capacity : list of unsigned floats.
        Maximum adsorption capacities. Length depends on `n_comp`.
    """

    adsorption_rate = SizedUnsignedList(
        size="n_comp",
        unit=r"\frac{\mathrm{m}^{3}_{\mathrm{MP}}}{\mathrm{mol}\cdot\mathrm{s}}",
        description="Adsorption rate constant.",
    )
    desorption_rate = SizedUnsignedList(
        size="n_comp",
        unit=r"\frac{1}{\mathrm{s}}",
        description="Desorption rate constant.",
    )
    capacity = SizedUnsignedList(
        size="n_comp",
        unit=r"\frac{\mathrm{mol}}{\mathrm{m}^{3}_{\mathrm{SP}}}",
        description=(
            "Maximum adsorption capacity, per component."
        ),
    )

    _parameters = [
        "adsorption_rate",
        "desorption_rate",
        "capacity",
    ]

    @property
    def k_eq(self) -> list[float]:
        """list[float]: Equilibrium constant."""
        return np.divide(self.adsorption_rate, self.desorption_rate).tolist()

    @property
    def henry_coefficient(self) -> list[float]:
        """list[float]: Henry coefficient."""
        return np.multiply(self.k_eq, self.capacity).tolist()


class LangmuirLDF(BindingBaseClass):
    """
    Multi Component Langmuir binding model with linear driving force approximation.

    Note, this variant is based on the equilibrium concentration q* for given c.

    Attributes
    ----------
    equilibrium_constant : list of unsigned floats.
        Adsorption rate constants. Length depends on `n_comp`.
    driving_force_coefficient : list of unsigned floats.
        Desorption rate constants. Length depends on `n_comp`.
    capacity : list of unsigned floats.
        Maximum adsorption capacities. Length depends on `n_comp`.
    """

    equilibrium_constant = SizedUnsignedList(size="n_comp")
    driving_force_coefficient = SizedUnsignedList(size="n_comp")
    capacity = SizedUnsignedList(size="n_comp")

    _parameters = [
        "equilibrium_constant",
        "driving_force_coefficient",
        "capacity",
    ]


class LangmuirLDFLiquidPhase(BindingBaseClass):
    """
    Multi Component Langmuir binding model with linear driving force approximation.

    Note, this variant is based on the equilibrium concentration c* for given q.

    Attributes
    ----------
    equilibrium_constant : list of unsigned floats.
        Adsorption rate constants. Length depends on `n_comp`.
    driving_force_coefficient : list of unsigned floats.
        Desorption rate constants. Length depends on `n_comp`.
    capacity : list of unsigned floats.
        Maximum adsorption capacities. Length depends on `n_comp`.
    """

    equilibrium_constant = SizedUnsignedList(size="n_comp")
    driving_force_coefficient = SizedUnsignedList(size="n_comp")
    capacity = SizedUnsignedList(size="n_comp")

    _parameters = [
        "equilibrium_constant",
        "driving_force_coefficient",
        "capacity",
    ]


class BiLangmuir(BindingBaseClass):
    """
    Multi Component Bi-Langmuir binding model.

    Attributes
    ----------
    adsorption_rate : list of unsigned floats.
        Adsorption rate constants in state-major ordering.
        Length depends on `n_bound_states`.
    desorption_rate : list of unsigned floats.
        Desorption rate constants in state-major ordering.
        Length depends on `n_bound_states`.
    capacity : list of unsigned floats.
        Maximum adsorption capacities in state-major ordering.
        Length depends on `n_bound_states`.
    """

    n_binding_sites = UnsignedInteger(default=2)

    adsorption_rate = SizedUnsignedList(size="n_bound_states")
    desorption_rate = SizedUnsignedList(size="n_bound_states")
    capacity = SizedUnsignedList(size="n_bound_states")

    _parameters = [
        "adsorption_rate",
        "desorption_rate",
        "capacity",
    ]

    def __init__(self, *args: Any, n_binding_sites: int = 2, **kwargs: Any) -> None:
        """Initialize BiLangmuir."""
        self.n_binding_sites = n_binding_sites

        super().__init__(*args, **kwargs)


class BiLangmuirLDF(BindingBaseClass):
    """
    Multi Component Bi-Langmuir binding model.

    Attributes
    ----------
    equilibrium_constant : list of unsigned floats.
        Adsorption rate constants in state-major ordering.
        Length depends on `n_bound_states`.
    driving_force_coefficient : list of unsigned floats.
        Desorption rate constants in state-major ordering.
        Length depends on `n_bound_states`.
    capacity : list of unsigned floats.
        Maximum adsorption capacities in state-major ordering.
        Length depends on `n_bound_states`.
    """

    n_binding_sites = UnsignedInteger(default=2)

    equilibrium_constant = SizedUnsignedList(size="n_bound_states")
    driving_force_coefficient = SizedUnsignedList(size="n_bound_states")
    capacity = SizedUnsignedList(size="n_bound_states")

    _parameters = [
        "equilibrium_constant",
        "driving_force_coefficient",
        "capacity",
    ]

    def __init__(self, *args: Any, n_binding_sites: int = 2, **kwargs: Any) -> None:
        """Initialize BiLangmuirLDF."""
        self.n_binding_sites = n_binding_sites

        super().__init__(*args, **kwargs)


class FreundlichLDF(BindingBaseClass):
    """
    Freundlich isotherm model.

    Attributes
    ----------
    driving_force_coefficient : list of unsigned floats.
        Driving force coefficient for each component. Length depends on `n_comp`.
    freundlich_coefficient : list of unsigned floats.
        Freundlich coefficient for each component. Length depends on `n_comp`.
    exponent : list of unsigned floats.
        Freundlich exponent for each component. Length depends on `n_comp`.
    """

    driving_force_coefficient = SizedUnsignedList(size="n_comp")
    freundlich_coefficient = SizedUnsignedList(size="n_comp")
    exponent = SizedUnsignedList(size="n_comp")

    _parameters = [
        "driving_force_coefficient",
        "freundlich_coefficient",
        "exponent",
    ]


class StericMassAction(BindingBaseClass):
    r"""
    Steric Mass Action Law binding model.

    Attributes
    ----------
    adsorption_rate : list of unsigned floats.
        Adsorption rate constants. Length depends on `n_comp`.
    desorption_rate : list of unsigned floats.
        Desorption rate constants. Length depends on `n_comp`.
    characteristic_charge : list of unsigned floats.
        Characteristic charges of the protein; The number of sites $\nu$ that the
        protein interacts with on the resin surface.
        Length depends on `n_comp`.
    steric_factor : list of unsigned floats.
        Steric factors of the protein: The number of sites $\sigma$ on the surface
        that are shielded by the protein and prevented from exchange with salt
        counterions in solution.
        Length depends on `n_comp`.
    capacity : unsigned float.
        Stationary phase capacity (monovalent salt counterions); The total
        number of binding sites available on the resin surface.
    reference_liquid_phase_conc : unsigned float.
        Reference liquid phase concentration.
        The default is 1.0
    reference_solid_phase_conc : unsigned float.
        Reference liquid phase concentration.
        The default is 1.0
    """

    adsorption_rate = SizedUnsignedList(
        size="n_comp",
        unit=r"\frac{\mathrm{m}^{3}_{\mathrm{MP}}}{\mathrm{m}^{3}_{\mathrm{SP}}\cdot\mathrm{s}}",
        description="Adsorption rate constant.",
    )
    desorption_rate = SizedUnsignedList(
        size="n_comp",
        unit=r"\frac{1}{\mathrm{s}}",
        description="Desorption rate constant.",
    )
    characteristic_charge = SizedUnsignedList(
        size="n_comp",
        unit=None,
        description=(
            "Characteristic charge (nu): number of resin sites the protein "
            "interacts with."
        ),
    )
    steric_factor = SizedUnsignedList(
        size="n_comp",
        unit=None,
        description=(
            "Steric factor (sigma): number of resin sites shielded by the "
            "bound protein."
        ),
    )
    capacity = UnsignedFloat(
        unit=r"\frac{\mathrm{mol}}{\mathrm{m}^{3}_{\mathrm{SP}}}",
        description=(
            "Stationary phase capacity (monovalent salt counterions): total "
            "number of binding sites on the resin surface. A single value "
            "shared by the whole resin, not per component."
        ),
    )
    reference_liquid_phase_conc = PositiveFloat(
        default=1.0,
        unit=r"\frac{\mathrm{mol}}{\mathrm{m}^{3}_{\mathrm{MP}}}",
        description=(
            "Reference liquid phase concentration of the mobile phase "
            "modulator (e.g. salt); normalizes the desorption rate constant. "
            "Recommended: average or maximum inlet modulator concentration."
        ),
    )
    reference_solid_phase_conc = PositiveFloat(
        default=1.0,
        unit=r"\frac{\mathrm{mol}}{\mathrm{m}^{3}_{\mathrm{SP}}}",
        description=(
            "Reference solid phase concentration of the mobile phase "
            "modulator; normalizes the adsorption rate constant. "
            "Recommended: the ionic capacity."
        ),
    )

    _parameters = [
        "adsorption_rate",
        "desorption_rate",
        "characteristic_charge",
        "steric_factor",
        "capacity",
        "reference_liquid_phase_conc",
        "reference_solid_phase_conc",
    ]

    @property
    def adsorption_rate_untransformed(self) -> list[UnsignedFloat]:
        """list[float]: Untransformed adsorption rate."""
        if self.adsorption_rate is None:
            return None

        nu = np.array(self.characteristic_charge)
        return self.adsorption_rate * self.reference_solid_phase_conc ** (-nu)

    @adsorption_rate_untransformed.setter
    def adsorption_rate_untransformed(
        self,
        adsorption_rate_untransformed: list[float],
    ) -> None:
        if self.characteristic_charge is None:
            raise ValueError(
                "Please set nu before setting an untransformed rate constant."
            )

        nu = np.array(self.characteristic_charge)
        self.adsorption_rate = (
            adsorption_rate_untransformed / self.reference_solid_phase_conc ** (-nu)
        ).tolist()

    @property
    def desorption_rate_untransformed(self) -> list[UnsignedFloat]:
        """list[float]: Untransformed desorption rate."""
        if self.desorption_rate is None:
            return None

        nu = np.array(self.characteristic_charge)
        return self.desorption_rate * self.reference_liquid_phase_conc ** (-nu)

    @desorption_rate_untransformed.setter
    def desorption_rate_untransformed(
        self,
        desorption_rate_untransformed: list[float],
    ) -> None:
        if self.characteristic_charge is None:
            raise ValueError(
                "Please set nu before setting a transformed rate constant."
            )

        nu = np.array(self.characteristic_charge)
        self.desorption_rate = (
            desorption_rate_untransformed / self.reference_liquid_phase_conc ** (-nu)
        ).tolist()


class AntiLangmuir(BindingBaseClass):
    """
    Multi Component Anti-Langmuir adsorption isotherm.

    Attributes
    ----------
    adsorption_rate : list of unsigned floats.
        Adsorption rate constants. Length depends on `n_comp`.
    desorption_rate : list of unsigned floats
        Desorption rate constants. Length depends on `n_comp`.
    capacity : list of unsigned floats.
        Maximum adsorption capacities. Length depends on `n_comp`.
    antilangmuir : list of {-1, 1}.
        Anti-Langmuir coefficients. Length depends on `n_comp`.
    """

    adsorption_rate = SizedUnsignedList(size="n_comp")
    desorption_rate = SizedUnsignedList(size="n_comp")
    capacity = SizedUnsignedList(size="n_comp")
    antilangmuir = SizedFloatList(size="n_comp")

    _parameters = ["adsorption_rate", "desorption_rate", "capacity", "antilangmuir"]


class Spreading(BindingBaseClass):
    """
    Multi Component Spreading adsorption isotherm.

    Attributes
    ----------
    adsorption_rate : list of unsigned floats.
        Adsorption rate constants in state-major ordering.
        Length depends on `n_bound_states`.
    desorption_rate : list of unsigned floats.
        Desorption rate constants in state-major ordering.
        Length depends on `n_bound_states`.
    capacity : list of unsigned floats.
        Maximum adsorption capacities in state-major ordering.
        Length depends on `n_bound_states`.
    exchange_from_1_2 : list of unsigned floats.
        Exchange rates from the first to the second bound state.
        Length depends on `n_comp`.
    exchange_from_2_1 : list of unsigned floats.
        Exchange rates from the second to the first bound state.
        Length depends on `n_comp`.
    """

    n_binding_sites = RangedInteger(lb=2, ub=2, default=2)

    adsorption_rate = SizedUnsignedList(size="n_bound_states")
    desorption_rate = SizedUnsignedList(size="n_bound_states")
    capacity = SizedUnsignedList(size="n_bound_states")
    exchange_from_1_2 = SizedUnsignedList(size="n_comp")
    exchange_from_2_1 = SizedUnsignedList(size="n_comp")

    _parameters = [
        "adsorption_rate",
        "desorption_rate",
        "capacity",
        "exchange_from_1_2",
        "exchange_from_2_1",
    ]


class MobilePhaseModulator(BindingBaseClass):
    """
    Mobile Phase Modulator adsorption isotherm.

    Attributes
    ----------
    adsorption_rate : list of unsigned floats.
        Adsorption rate constants. Length depends on `n_comp`.
    desorption_rate : list of unsigned floats.
        Desorption rate constants. Length depends on `n_comp`.
    capacity : list of unsigned floats.
        Maximum adsorption capacities. Length depends on `n_comp`.
    ion_exchange_characteristic : list of unsigned floats.
        Parameters describing the ion-exchange characteristics (IEX).
        Length depends on `n_comp`.
    hydrophobicity : list of floats.
        Parameters describing the hydrophobicity (HIC).
        Length depends on `n_comp`.
    linear_threshold : UnsignedFloat
        Concentration of c0 at which to switch to linear model approximation.
    """

    adsorption_rate = SizedUnsignedList(size="n_comp")
    desorption_rate = SizedUnsignedList(size="n_comp")
    capacity = SizedUnsignedList(size="n_comp")
    ion_exchange_characteristic = SizedUnsignedList(size="n_comp")
    beta = ion_exchange_characteristic
    hydrophobicity = SizedFloatList(size="n_comp")
    gamma = hydrophobicity
    linear_threshold = UnsignedFloat(default=1e-8)

    _parameters = [
        "adsorption_rate",
        "desorption_rate",
        "capacity",
        "ion_exchange_characteristic",
        "hydrophobicity",
        "linear_threshold",
    ]


class ExtendedMobilePhaseModulator(BindingBaseClass):
    """
    Mobile Phase Modulator adsorption isotherm.

    Attributes
    ----------
    adsorption_rate : list of unsigned floats.
        Adsorption rate constants. Length depends on `n_comp`.
    desorption_rate : list of unsigned floats.
        Desorption rate constants. Length depends on `n_comp`.
    capacity : list of unsigned floats.
        Maximum adsorption capacities. Length depends on `n_comp`.
    ion_exchange_characteristic : list of unsigned floats.
        Parameters describing the ion-exchange characteristics (IEX).
        Length depends on `n_comp`.
    hydrophobicity : list of floats.
        Parameters describing the hydrophobicity (HIC).
        Length depends on `n_comp`.
    component_mode : list of unsigned integers.
        Mode of each component;
        0 denotes the modifier component,
        1 is linear binding,
        2 is modified Langmuir binding.
        Length depends on `n_comp`.
    """

    adsorption_rate = SizedUnsignedList(size="n_comp")
    desorption_rate = SizedUnsignedList(size="n_comp")
    capacity = SizedUnsignedList(size="n_comp")
    ion_exchange_characteristic = SizedUnsignedList(size="n_comp")
    beta = ion_exchange_characteristic
    hydrophobicity = SizedFloatList(size="n_comp")
    gamma = hydrophobicity
    component_mode = SizedUnsignedIntegerList(size="n_comp", ub=2)

    _parameters = [
        "adsorption_rate",
        "desorption_rate",
        "capacity",
        "ion_exchange_characteristic",
        "hydrophobicity",
        "component_mode",
    ]


class SelfAssociation(BindingBaseClass):
    r"""
    Self Association adsorption isotherm.

    Attributes
    ----------
    adsorption_rate : list of unsigned floats.
        Adsorption rate constants. Length depends on `n_comp`.
    adsorption_rate_dimerization : list of unsigned floats.
        Adsorption rate constants of dimerization. Length depends on `n_comp`.
    desorption_rate : list of unsigned floats.
        Desorption rate constants. Length depends on `n_comp`.
    characteristic_charge : list of unsigned floats.
        The characteristic charge $\nu$ of the protein. Length depends on `n_comp`.
    steric_factor : list of unsigned floats.
        Steric factor of of the protein. Length depends on `n_comp`.
    capacity : unsigned float.
        Stationary phase capacity (monovalent salt counterions); The total number of
        binding sites available on the resin surface.
    reference_liquid_phase_conc : unsigned float.
        Reference liquid phase concentration (optional, default value = 1.0).
        The default = 1.0
    reference_solid_phase_conc : unsigned float.
        Reference liquid phase concentration (optional)
        The default = 1.0
    """

    adsorption_rate = SizedUnsignedList(size="n_comp")
    adsorption_rate_dimerization = SizedUnsignedList(size="n_comp")
    desorption_rate = SizedUnsignedList(size="n_comp")
    characteristic_charge = SizedUnsignedList(size="n_comp")
    steric_factor = SizedUnsignedList(size="n_comp")
    capacity = UnsignedFloat()
    reference_liquid_phase_conc = PositiveFloat(default=1.0)
    reference_solid_phase_conc = PositiveFloat(default=1.0)

    _parameters = [
        "adsorption_rate",
        "adsorption_rate_dimerization",
        "desorption_rate",
        "characteristic_charge",
        "steric_factor",
        "capacity",
        "reference_liquid_phase_conc",
        "reference_solid_phase_conc",
    ]


class BiStericMassAction(BindingBaseClass):
    """
    Bi Steric Mass Action adsorption isotherm.

    Attributes
    ----------
    adsorption_rate : list of unsigned floats.
        Adsorption rate constants in state-major ordering.
        Length depends on `n_bound_states`.
    desorption_rate : list of unsigned floats.
        Desorption rate constants in state-major ordering.
        Length depends on `n_bound_states`.
    characteristic_charge : list of unsigned floats.
        Characteristic charges v(i,j) of the it-h protein with respect to the
        j-th binding site type in state-major ordering.
        Length depends on `n_bound_states`.
    steric_factor : list of unsigned floats.
        Steric factor o (i,j) of the it-h protein with respect to the j-th
        binding site type in state-major ordering.
        Length depends on `n_bound_states`.
    capacity : unsigned float.
        Stationary phase capacity (monovalent salt counterions); The total
        number of binding sites available on the resin surface.
        Length depends on `n_binding_sites`.
    reference_liquid_phase_conc : list of unsigned floats.
        Reference liquid phase concentration for each binding site type or one
        value for all types.
        The default is 1.0
    reference_solid_phase_conc : list of unsigned floats.
        Reference solid phase concentration for each binding site type or one
        value for all types.
        The default is 1.0
    """

    n_binding_sites = UnsignedInteger(default=2)

    adsorption_rate = SizedUnsignedList(size="n_bound_states")
    adsorption_rate_dimerization = SizedUnsignedList(size="n_bound_states")
    desorption_rate = SizedUnsignedList(size="n_bound_states")
    characteristic_charge = SizedUnsignedList(size="n_bound_states")
    steric_factor = SizedUnsignedList(size="n_bound_states")
    capacity = SizedUnsignedList(size="n_binding_sites")
    reference_liquid_phase_conc = SizedPositiveList(size="n_binding_sites", default=1)
    reference_solid_phase_conc = SizedPositiveList(size="n_binding_sites", default=1)

    _parameters = [
        "adsorption_rate",
        "desorption_rate",
        "characteristic_charge",
        "steric_factor",
        "capacity",
        "reference_liquid_phase_conc",
        "reference_solid_phase_conc",
    ]

    def __init__(self, *args: Any, n_states: int = 2, **kwargs: Any) -> None:
        """Initialize BiStericMassAction class."""
        self.n_states = n_states
        super().__init__(*args, **kwargs)


class MultistateStericMassAction(BindingBaseClass):
    r"""
    Multistate Steric Mass Action adsorption isotherm.

    Attributes
    ----------
    adsorption_rate : list of unsigned floats.
        Adsorption rate constants of the components to different bound states in
        component-major ordering.
        Length depends on `n_bound_states`.
    desorption_rate : list of unsigned floats.
        Desorption rate constants of the components to different bound states in
        component-major ordering.
        Length depends on `n_bound_states`.
    characteristic_charge : list of unsigned floats.
        Characteristic charges of the components to different bound states in
        component-major ordering.
        Length depends on `n_bound_states`.
    steric_factor : list of unsigned floats.
        Steric factor of the components to different bound states in component-major
        ordering.
        Length depends on `n_bound_states`.
    conversion_rate : list of unsigned floats.
        Conversion rates between different bound states in
        component-major ordering.
        Length: $sum_{i=1}^{n_{comp}} n_{bound, i}$
    capacity : unsigned float.
        Stationary phase capacity (monovalent salt counterions); The total number of
        binding sites available on the resin surface.
    reference_liquid_phase_conc : unsigned float.
        Reference liquid phase concentration.
        The default = 1.0
    reference_solid_phase_conc : unsigned float, optional
        Reference solid phase concentration.
        The default = 1.0
    """

    bound_states = SizedUnsignedIntegerList(
        size=("n_binding_sites", "n_comp"), default=1
    )

    adsorption_rate = SizedUnsignedList(size="n_bound_states")
    desorption_rate = SizedUnsignedList(size="n_bound_states")
    characteristic_charge = SizedUnsignedList(size="n_bound_states")
    steric_factor = SizedUnsignedList(size="n_bound_states")
    conversion_rate = SizedUnsignedList(size="_conversion_entries")
    capacity = UnsignedFloat()
    reference_liquid_phase_conc = PositiveFloat(default=1)
    reference_solid_phase_conc = PositiveFloat(default=1)

    _parameters = [
        "adsorption_rate",
        "desorption_rate",
        "characteristic_charge",
        "steric_factor",
        "conversion_rate",
        "capacity",
        "reference_liquid_phase_conc",
        "reference_solid_phase_conc",
    ]

    @property
    def _conversion_entries(self) -> int:
        n = 0
        for state in self.bound_states:
            n += state ** 2

        return n


class SimplifiedMultistateStericMassAction(BindingBaseClass):
    """
    Simplified multistate Steric Mass Action adsorption isotherm.

    Attributes
    ----------
    adsorption_rate : list of unsigned floats.
        Adsorption rate constants of the components to different bound states
        in component-major ordering.
        Length depends on `n_bound_states`.
    desorption_rate : list of unsigned floats.
        Desorption rate constants of the components to different bound states
        in component-major ordering.
        Length depends on `n_bound_states`.
    characteristic_charge_first : list of unsigned floats.
        Characteristic charges of the components in the first (weakest) bound state.
        Length depends on `n_comp`.
    characteristic_charge_last : list of unsigned floats.
        Characteristic charges of the components in the last (strongest) bound state.
        Length depends on `n_comp`.
    quadratic_modifiers_charge : list of floats.
        Quadratic modifiers of the characteristic charges of the different components
        depending on the index of the bound state.
        Length depends on `n_comp`.
    steric_factor_first : list of unsigned floats.
        Steric factor of the components in the first (weakest) bound state.
        Length depends on `n_comp`.
    steric_factor_last : list of unsigned floats.
        Steric factor of the components in the last (strongest) bound state.
        Length depends on `n_comp`.
    quadratic_modifiers_steric : list of floats.
        Quadratic modifiers of the sterif factors of the different components depending
        on the index of the bound state.
        Length depends on `n_comp`.
    capacity : unsigned float.
        Stationary phase capacity (monovalent salt counterions): The total number of
        binding sites available on the resin surface.
    exchange_from_weak_stronger : list of unsigned floats.
        Exchangde rated from a weakly bound state to the next stronger bound state.
    linear_exchange_ws : list of floats.
        Linear exchange rate coefficients from a weakly bound state to the next stronger
        bound state.
        Length depends on `n_comp`.
    quadratic_exchange_ws : list of floats.
        Quadratic exchange rate coefficients from a weakly bound state to the next
        stronger bound state.
        Length depends on `n_comp`.
    exchange_from_stronger_weak : list of unsigned floats.
        Exchange rate coefficients from a strongly bound state to the next weaker bound
        state.
        Length depends on `n_comp`.
    linear_exchange_sw : list of floats.
        Linear exchange rate coefficients from a strongly bound state to the next weaker
        bound state.
        Length depends on `n_comp`.
    quadratic_exchange_sw : list of floats.
        Quadratic exchange rate coefficients from a strongly bound state to the next
        weaker bound state.
        Length depends on `n_comp`.
    characteristic_charge_salt : unsigned float.
        Characteristic charge of the salt component (optional, default value = 1.0).
    reference_liquid_phase_conc : list of unsigned floats.
        Reference liquid phase concentration (optional, default value = 1.0).
    reference_solid_phase_conc : list of unsigned floats.
        Reference solid phase concentration (optional, default value = 1.0).
    """

    bound_states = SizedUnsignedIntegerList(
        size=("n_binding_sites", "n_comp"), default=1
    )

    adsorption_rate = SizedUnsignedList(size="n_bound_states")
    desorption_rate = SizedUnsignedList(size="n_bound_states")
    characteristic_charge_first = SizedUnsignedList(size="n_comp")
    characteristic_charge_last = SizedUnsignedList(size="n_comp")
    quadratic_modifiers_charge = SizedFloatList(size="n_comp")
    steric_factor_first = SizedUnsignedList(size="n_comp")
    steric_factor_last = SizedUnsignedList(size="n_comp")
    quadratic_modifiers_steric = SizedFloatList(size="n_comp")
    capacity = UnsignedFloat()
    exchange_from_weak_stronger = SizedUnsignedList(size="n_comp")
    linear_exchange_ws = SizedFloatList(size="n_comp")
    quadratic_exchange_ws = SizedFloatList(size="n_comp")
    exchange_from_stronger_weak = SizedUnsignedList(size="n_comp")
    linear_exchange_sw = SizedFloatList(size="n_comp")
    quadratic_exchange_sw = SizedFloatList(size="n_comp")
    characteristic_charge_salt = PositiveFloat(default=1)
    reference_liquid_phase_conc = PositiveFloat(default=1)
    reference_solid_phase_conc = PositiveFloat(default=1)

    _parameters = [
        "adsorption_rate",
        "desorption_rate",
        "characteristic_charge_first",
        "characteristic_charge_last",
        "quadratic_modifiers_charge",
        "steric_factor_first",
        "steric_factor_last",
        "quadratic_modifiers_steric",
        "capacity",
        "exchange_from_weak_stronger",
        "linear_exchange_ws",
        "quadratic_exchange_ws",
        "exchange_from_stronger_weak",
        "linear_exchange_sw",
        "quadratic_exchange_sw",
        "characteristic_charge_salt",
        "reference_liquid_phase_conc",
        "reference_solid_phase_conc",
    ]


class Saska(BindingBaseClass):
    """
    Quadratic Isotherm.

    Attributes
    ----------
    henry_const : list of unsigned floats.
        The Henry coefficient. Length depends on `n_comp`.
    quadratic_factor : list of unsigned floats.
        Quadratic factors. Length depends on `n_comp`.
    """

    henry_const = SizedUnsignedList(size="n_comp")
    quadratic_factor = SizedUnsignedList(size=("n_comp", "n_comp"))

    _parameters = [
        "henry_const",
        "quadratic_factor",
    ]


class GeneralizedIonExchange(BindingBaseClass):
    r"""
    Generalized Ion Exchange isotherm model.

    Attributes
    ----------
    adsorption_rate : list of unsigned floats.
        Adsorption rate constants. Length depends on `n_comp`.
    adsorption_rate_linear : list of unsigned floats.
        Linear dependence coefficient of adsorption rate on modifier component
        Length depends on `n_comp`.
    adsorption_rate_quadratic : list of unsigned floats.
        Quadratic dependence coefficient of adsorption rate on modifier component.
        Length depends on `n_comp`.
    adsorption_rate_salt : list of unsigned floats.
        Salt coefficient of adsorption rate;
        difference of water-protein and salt-protein interactions.
        Length depends on `n_comp`.
    adsorption_rate_protein : list of unsigned floats.
        Protein coefficient of adsorption rate;
        difference of water-protein and protein-protein interactions.
        Length depends on `n_comp`.
    desorption_rate : list of unsigned floats.
        Desorption rate constants. Length depends on `n_comp`.
    desorption_rate_linear : list of unsigned floats.
        Linear dependence coefficient of desorption rate on modifier component.
        Length depends on `n_comp`.
    desorption_rate_quadratic : list of unsigned floats.
        Quadratic dependence coefficient of desorption rate on modifier component.
        Length depends on `n_comp`.
    desorption_rate_salt : list of unsigned floats.
        Salt coefficient of desorption rate;
        difference of water-protein and salt-protein interactions.
        Length depends on `n_comp`.
    desorption_rate_protein : list of unsigned floats.
        Protein coefficient of desorption rate;
        difference of water-protein and protein-protein interactions
        Length depends on `n_comp`.
    characteristic_charge : list of unsigned floats.
        Base value for characteristic charges of the protein; The number of sites $\nu$
        that the protein interacts with on the resin surface.
        Length depends on `n_comp`.
    characteristic_charge_linear : list of unsigned floats.
        Linear dependence coefficient of characteristic charge on modifier component.
        Length depends on `n_comp`.
    characteristic_charge_quadratic : list of unsigned floats.
        Quadratic dependence coefficient of characteristic charge on modifier component.
        Length depends on `n_comp`.
    steric_factor : list of unsigned floats.
        Steric factors of the protein: The number of sites $\sigma$ on the surface that
        are shielded by the protein and prevented from exchange with salt counterions in
        solution.
        Length depends on `n_comp`.
    capacity : unsigned float.
        Stationary phase capacity (monovalent salt counterions); The total number of
        binding sites available on the resin surface.
    reference_liquid_phase_conc : unsigned float.
        Reference liquid phase concentration (optional, default value = 1.0).
    reference_solid_phase_conc : unsigned float.
        Reference liquid phase concentration (optional, default value = 1.0).
    """

    non_binding_component_indices = [1]

    adsorption_rate = SizedFloatList(size="n_comp")
    adsorption_rate_linear = SizedFloatList(size="n_comp", default=0)
    adsorption_rate_quadratic = SizedFloatList(size="n_comp", default=0)
    adsorption_rate_salt = SizedFloatList(size="n_comp", default=0)
    adsorption_rate_protein = SizedFloatList(size="n_comp", default=0)
    desorption_rate = SizedFloatList(size="n_comp")
    desorption_rate_linear = SizedFloatList(size="n_comp", default=0)
    desorption_rate_quadratic = SizedFloatList(size="n_comp", default=0)
    desorption_rate_salt = SizedFloatList(size="n_comp", default=0)
    desorption_rate_protein = SizedFloatList(size="n_comp", default=0)
    characteristic_charge = SizedFloatList(size="n_comp")
    characteristic_charge_linear = SizedFloatList(size="n_comp", default=0)
    characteristic_charge_quadratic = SizedFloatList(size="n_comp", default=0)
    steric_factor = SizedUnsignedList(size="n_comp")
    capacity = UnsignedFloat()
    reference_liquid_phase_conc = PositiveFloat(default=1)
    reference_solid_phase_conc = PositiveFloat(default=1)

    _parameters = [
        "adsorption_rate",
        "adsorption_rate_linear",
        "adsorption_rate_quadratic",
        "adsorption_rate_salt",
        "adsorption_rate_protein",
        "desorption_rate",
        "desorption_rate_linear",
        "desorption_rate_quadratic",
        "desorption_rate_salt",
        "desorption_rate_protein",
        "characteristic_charge",
        "characteristic_charge_linear",
        "characteristic_charge_quadratic",
        "steric_factor",
        "capacity",
        "reference_liquid_phase_conc",
        "reference_solid_phase_conc",
    ]


class HICConstantWaterActivity(BindingBaseClass):
    """
    HIC based on Constant Water Activity adsorption isotherm.

    Attributes
    ----------
    adsorption_rate : list of unsigned floats.
        Adsorption rate constants. Size depends on `n_comp`.
    desorption_rate : list of unsigned floats.
        Desorption rate constants. Size depends on `n_comp`.
    capacity : list of unsigned floats.
        Maximum adsorption capacities. Size depends on `n_comp`.
    hic_characteristic : list of unsigned floats.
        Parameters describing the number of ligands per ligand-protein interaction.
        Size depends on `n_comp`.
    beta_0 : unsigned float.
        Parameter describing the number of highly ordered water molecules that stabilize
        the hydrophobic surfaces at infinitely diluted salt concentration.
    beta_1 : unsigned float.
        Parameter describing the change in the number of highly ordered water molecules that
        stabilize the hydrophobic surfaces with respect to changes in the salt concentration.
    water_activity : unsigned float.
        Constant water activity (optional, default value = 0.1).
    """

    adsorption_rate = SizedFloatList(size="n_comp")
    desorption_rate = SizedFloatList(size="n_comp")
    capacity = SizedFloatList(size="n_comp")
    hic_characteristic = SizedFloatList(size="n_comp")

    beta_0 = UnsignedFloat()
    beta_1 = UnsignedFloat()
    water_activity = UnsignedFloat(default=0.1)

    _parameters = [
        "adsorption_rate",
        "desorption_rate",
        "hic_characteristic",
        "capacity",
        "beta_0",
        "beta_1",
        "water_activity",
    ]


class HICUnified(BindingBaseClass):
    """HIC based on Constant Water Activity adsorption isotherm.

    Attributes
    ----------
    adsorption_rate : list of unsigned floats
        Adsorption rate constants. Size depends on `n_comp`.
    desorption_rate : list of unsigned floats.
        Desorption rate constants. Size depends on `n_comp`.
    capacity : list of unsigned floats
        Maximum adsorption capacities. Size depends on `n_comp`.
    hic_characteristic : list of unsigned floats.
        Parameters describing the number of ligands per ligand-protein interaction.
        Size depends on `n_comp`.
    beta_0 : unsigned float
        Parameter describing the number of highly ordered water molecules that stabilize
        the hydrophobic surfaces at infinitely diluted salt concentration.
    beta_1 : unsigned float
        Parameter describing the change in the number of highly ordered water molecules
        that stabilize the hydrophobic surfaces with respect to changes in the salt
        concentration.
    reference_liquid_phase_conc_c1 : unsigned float.
       Reference for component 1 (optional, defaults to :math:`0.0`)
    rho : unsigned float
        Osmotic effect of :math:`c_0` on the water activity,
        calculated as osmotic_coefficient * molar_weight_of_water * ion_number.
        Optional, defaults to 3.35e-5 for NaCl
    """

    adsorption_rate = SizedFloatList(size="n_comp")
    adsorption_rate_linear = SizedFloatList(size="n_comp")
    desorption_rate = SizedFloatList(size="n_comp")
    protein_coefficient = SizedFloatList(size="n_comp")
    salt_coefficient = SizedFloatList(size="n_comp")
    bound_protein_coefficient = SizedFloatList(size="n_comp")
    hic_characteristic = SizedFloatList(size="n_comp")
    hic_characteristic_linear = SizedFloatList(size="n_comp")
    capacity = SizedFloatList(size="n_comp")

    beta_0 = UnsignedFloat()
    beta_1 = UnsignedFloat()
    reference_liquid_phase_conc_c1 = UnsignedFloat(default=0.0)
    rho = UnsignedFloat(degault=3.35e-5)

    _parameters = [
        "adsorption_rate",
        "adsorption_rate_linear",
        "desorption_rate",
        "protein_coefficient",
        "salt_coefficient",
        "bound_protein_coefficient",
        "hic_characteristic",
        "hic_characteristic_linear",
        "capacity",
        "beta_0",
        "beta_1",
        "reference_liquid_phase_conc_c1",
        "rho",
    ]


class HICWaterOnHydrophobicSurfaces(BindingBaseClass):
    """
    HIC isotherm by Wang et al. based on their 2016 paper.

    Attributes
    ----------
    adsorption_rate : list of unsigned floats.
        Adsorption rate constants. Size depends on `n_comp`.
    desorption_rate : list of unsigned floats.
        Desorption rate constants. Size depends on `n_comp`.
    capacity : list of unsigned floats.
        Maximum adsorption capacities. Size depends on `n_comp`.
    hic_characteristic : list of unsigned floats.
        Parameters describing the number of ligands per ligand-protein interaction.
        Size depends on `n_comp`.
    beta_0 : unsigned float.
        Parameter describing the number of highly ordered water molecules that stabilize
        the hydrophobic surfaces at infinitely diluted salt concentration.
    beta_1 : unsigned float.
        Parameter describing the change in the number of highly ordered water molecules that
        stabilize the hydrophobic surfaces with respect to changes in the salt concentration.
    """

    adsorption_rate = SizedFloatList(size="n_comp")
    desorption_rate = SizedFloatList(size="n_comp")
    capacity = SizedFloatList(size="n_comp")
    hic_characteristic = SizedFloatList(size="n_comp")

    beta_0 = UnsignedFloat()
    beta_1 = UnsignedFloat()

    _parameters = [
        "adsorption_rate",
        "desorption_rate",
        "hic_characteristic",
        "capacity",
        "beta_0",
        "beta_1",
    ]


class MultiComponentColloidal(BindingBaseClass):
    """
    Colloidal isotherm from Xu and Lenhoff 2009.

    Attributes
    ----------
    phase_ratio : unsigned float.
        Phase ratio.
    kappa_exponential : float.
        Screening term exponential factor.
        The Debye form of the screening length uses -0.5.
    kappa_factor : unsigned float.
        Screening term factor.
    kappa_constant : unsigned float.
        Screening term constant.
    coordination_number : unsigned float.
        Coordination number.
    logkeq_ph_exponent : list of unsigned floats.
        Equilibrium constant factor exponent term for pH. Size depends on `n_comp`.
    logkeq_power_exponent : list of unsigned floats.
        Equilibrium constant power exponent term for salt. Size depends on `n_comp`.
    logkeq_power_factor : list of unsigned floats.
        Equilibrium constant power factor term for salt. Size depends on `n_comp`.
    logkeq_exponent_factor : list of unsigned floats.
        Equilibrium constant exponent factor term for salt. Size depends on `n_comp`.
    logkeq_exponent_multiplier : list of unsigned floats.
        Equilibrium constant exponent multiplier term for salt. Size depends on `n_comp`.
    bpp_ph_exponent : list of unsigned floats..
        BPP constant exponent factor term for pH. Size depends on `n_comp`.
    bpp_power_exponent : list of unsigned floats.
        Bpp constant power exponent term for salt. Size depends on `n_comp`.
    bpp_power_factor : list of unsigned floats.
        Bpp constant power factor term for salt. Size depends on `n_comp`.
    bpp_exponent_factor  : list of unsigned floats.
        Bpp constant exponent factor term for salt. Size depends on `n_comp`.
    bpp_exponent_multiplier : list of unsigned floats.
        Bpp constant exponent multiplier term for salt. Size depends on `n_comp`.
    protein_radius : list of unsigned floats.
        Protein radius. Size depends on `n_comp`.
    kinetic_rate_constant : list of unsigned floats.
        Adsorption kinetics. Size depends on `n_comp`.
    linear_threshold : unsigned float.
        Linear threshold.
    use_ph : Boolean.
        Include pH or not.
    """

    bound_states = SizedUnsignedIntegerList(
        size=("n_binding_sites", "n_comp"), default=1
    )

    phase_ratio = UnsignedFloat()
    kappa_exponential = Float()
    kappa_factor = UnsignedFloat()
    kappa_constant = UnsignedFloat()
    coordination_number = UnsignedFloat()
    logkeq_ph_exponent = SizedFloatList(size="n_comp")
    logkeq_power_exponent = SizedFloatList(size="n_comp")
    logkeq_power_factor = SizedFloatList(size="n_comp")
    logkeq_exponent_factor = SizedFloatList(size="n_comp")
    logkeq_exponent_multiplier = SizedFloatList(size="n_comp")
    bpp_ph_exponent = SizedFloatList(size="n_comp")
    bpp_power_exponent = SizedFloatList(size="n_comp")
    bpp_power_factor = SizedFloatList(size="n_comp")
    bpp_exponent_factor = SizedFloatList(size="n_comp")
    bpp_exponent_multiplier = SizedFloatList(size="n_comp")
    protein_radius = SizedFloatList(size="n_comp")
    kinetic_rate_constant = SizedFloatList(size="n_comp")
    linear_threshold = UnsignedFloat(default=1e-8)
    use_ph = Bool(default=False)

    _parameters = [
        "phase_ratio",
        "kappa_exponential",
        "kappa_factor",
        "kappa_constant",
        "coordination_number",
        "logkeq_ph_exponent",
        "logkeq_power_exponent",
        "logkeq_power_factor",
        "logkeq_exponent_factor",
        "logkeq_exponent_multiplier",
        "bpp_ph_exponent",
        "bpp_power_exponent",
        "bpp_power_factor",
        "bpp_exponent_factor",
        "bpp_exponent_multiplier",
        "protein_radius",
        "kinetic_rate_constant",
        "linear_threshold",
        "use_ph",
    ]


class AffinityComplexTitration(BindingBaseClass):
    """
    Colloidal isotherm from Xu and Lenhoff 2009.

    Attributes
    ----------
    adsorption_rate: list of unsigned floats.
        Adsorption rate. Size depends on `n_comp`.
    desorption_rate: list of unsigned floats.
        Desorption rate. Size depends on `n_comp`.
    capacity: list of unsigned floats.
        Maximum adsorption capacities. Length depends on `n_comp`.
    eta_a: list of unsigned floats.
        Hill-type coefficients denoting the slope for the binding capacity changes as a
        function of pH changes. Length depends on `n_comp`.
    eta_g: list of unsigned floats.
        Hill-type coefficients denoting the slope for the equilibrium constant changes
        as a function of pH changes. Length depends on `n_comp`.
    pka_a: list of unsigned floats.
        Center point for the binding capacity changes as a function of pH changes.
        Length depends on `n_comp`.
    pka_g: list of unsigned floats.
        Center point for the equilibrium constant changes as a function of pH changes.
        Length depends on `n_comp`.
    """

    adsorption_rate = SizedFloatList(size="n_comp")
    desorption_rate = SizedFloatList(size="n_comp")
    capacity = SizedUnsignedList(size="n_comp")
    eta_a = SizedUnsignedList(size="n_comp")
    eta_g = SizedUnsignedList(size="n_comp")
    pka_a = SizedUnsignedList(size="n_comp")
    pka_g = SizedUnsignedList(size="n_comp")

    _parameters = [
        "adsorption_rate",
        "desorption_rate",
        "capacity",
        "eta_a",
        "eta_g",
        "pka_a",
        "pka_g",
    ]


PROTON_SPECIES_NAMES = ("H^+", "H+", "$H^+$")


class ColloidalParticleAdsorption(BindingBaseClass):
    """
    Colloidal particle adsorption with a non-binding proton component.

    The proton concentration determines pH. The proton is the species named
    ``H+``, ``H^+`` or ``$H^+$`` unless `proton_index` is set explicitly.

    Effective charge coefficients are ordered by increasing polynomial power,
    with one entry per component in each row, including non-binding components.
    Set `effective_charge_polynomial_degree` and then assign each row through
    `effective_charge_coefficient_0`, `effective_charge_coefficient_1`, etc.
    Order 0 is constant, order 1 is linear, and order 2 is quadratic.

    The ionic strength is the fixed `ionic_strength` unless
    `ionic_strength_from_charges` is True. Then CADET-Core computes it from the
    pore-phase concentrations and the ionic valences, and applies the Davies
    activity correction to the proton. The valences are the species charges of
    the component system unless `ionic_valence` is set. Species without a
    declared charge do not contribute; the proton's charge must be declared.
    Protein charges belong to the effective charge polynomial; to keep a declared
    protein charge out of the ionic strength, set `ionic_valence` with 0 for it.

    Attributes
    ----------
    temperature : float
        Absolute temperature in K.
    ionic_strength : float
        Ionic strength of the mobile phase in mol/m^3. CADET-Core requires it
        even when `ionic_strength_from_charges` is True, and then ignores it.
    ionic_strength_from_charges : bool
        Whether to compute the ionic strength from the species charges.
        The default is False.
    permittivity : float
        Relative permittivity of the solvent.
    ligand_density : unsigned float
        Ligand surface density in mol/m².
    ligand_charge_full : unsigned float
        Charge of the fully protonated ligand.
    ligand_pk : float
        Ligand dissociation constant.
    specific_surface_area : list of unsigned floats
        Adsorber surface per skeleton volume in 1/m. Length is `n_comp`.
    protein_radius : list of unsigned floats
        Protein radius in m. Length is `n_comp`.
    effective_charge_coefficients : list of floats
        Polynomial-order-row-major protein charge coefficients. Length is a
        positive multiple of `n_comp`.
    effective_charge_polynomial_degree : unsigned integer
        Highest polynomial power. Inferred from the coefficients when set.
    lateral_charge : list of floats
        Lateral protein charge. Length is `n_comp`.
    reference_ph : unsigned float
        Reference pH for the protein charge polynomial.
    delta_ref : list of unsigned floats
        Reference interaction layer parameter. Length is `n_comp`.
    delta_linear : list of unsigned floats
        Slope of log10(delta) with surface charge density. Length is `n_comp`.
    kinetic_prefactor : list of unsigned floats
        Kinetic prefactor in 1/s. Length is `n_comp`.
    proton_index : unsigned integer, optional
        Index of the non-binding proton component. If None, the proton is found
        by its species name.
    ionic_valence : list of integers, optional
        Ionic valences used when `ionic_strength_from_charges` is True.
        Length is `n_comp`. If None, the species charges are used.
    max_iterations : unsigned integer
        Maximum adsorber surface potential iterations. Defaults to 100.
    """

    temperature = PositiveFloat()
    ionic_strength = PositiveFloat()
    ionic_strength_from_charges = Bool(default=False)
    permittivity = PositiveFloat()
    ligand_density = UnsignedFloat()
    ligand_charge_full = UnsignedFloat()
    ligand_pk = PositiveFloat()
    specific_surface_area = SizedUnsignedList(size="n_comp")
    protein_radius = SizedUnsignedList(size="n_comp")
    effective_charge_coefficients = FloatList()
    lateral_charge = SizedFloatList(size="n_comp")
    reference_ph = UnsignedFloat()
    delta_ref = SizedUnsignedList(size="n_comp")
    delta_linear = SizedUnsignedList(size="n_comp")
    kinetic_prefactor = SizedUnsignedList(size="n_comp")
    proton_index = UnsignedInteger(is_optional=True)
    ionic_valence = SizedRangedIntegerList(size="n_comp", is_optional=True)
    max_iterations = RangedInteger(lb=1, default=100)

    _parameters = [
        "temperature",
        "ionic_strength",
        "ionic_strength_from_charges",
        "permittivity",
        "ligand_density",
        "ligand_charge_full",
        "ligand_pk",
        "specific_surface_area",
        "protein_radius",
        "effective_charge_coefficients",
        "lateral_charge",
        "reference_ph",
        "delta_ref",
        "delta_linear",
        "kinetic_prefactor",
        "proton_index",
        "ionic_valence",
        "max_iterations",
    ]

    def __init__(
        self,
        component_system: ComponentSystem,
        name: Optional[str] = None,
        *args: Any,
        effective_charge_polynomial_degree: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the CPA model."""
        super().__init__(component_system, name, *args, **kwargs)
        if effective_charge_polynomial_degree is not None:
            self.effective_charge_polynomial_degree = effective_charge_polynomial_degree

    @property
    def resolved_proton_index(self) -> Optional[int]:
        """int: Index of the proton, explicit or found by species name; None if neither."""
        if self.proton_index is not None:
            return self.proton_index
        species = self.component_system.species
        for name in PROTON_SPECIES_NAMES:
            if name in species:
                return species.index(name)
        return None

    @property
    def resolved_ionic_valence(self) -> Optional[list[int]]:
        """list[int]: Valences, explicit or species charges with undeclared as 0."""
        if not self.ionic_strength_from_charges:
            return None
        if self.ionic_valence is not None:
            return list(self.ionic_valence)
        return [0 if z is None else z for z in self.component_system.charges]

    @property
    def effective_charge_polynomial_degree(self) -> Optional[int]:
        """int: Highest power of the effective charge polynomial, if configured."""
        coefficients = self.effective_charge_coefficients
        if coefficients is None:
            return None
        if len(coefficients) < self.n_comp or len(coefficients) % self.n_comp != 0:
            raise ValueError("Effective charge coefficients must contain complete rows.")
        return len(coefficients) // self.n_comp - 1

    @effective_charge_polynomial_degree.setter
    def effective_charge_polynomial_degree(self, degree: int) -> None:
        if not isinstance(degree, int) or degree < 0:
            raise ValueError("Effective charge polynomial degree must be non-negative.")
        size = (degree + 1) * self.n_comp
        coefficients = (self.effective_charge_coefficients or [])[:size]
        self.effective_charge_coefficients = coefficients + [0.0] * (size - len(coefficients))

    def get_effective_charge_coefficient(self, order: int) -> list[float]:
        """Return one component vector of the charge polynomial."""
        degree = self.effective_charge_polynomial_degree
        if degree is None or not isinstance(order, int) or not 0 <= order <= degree:
            raise ValueError("Effective charge order is outside the configured degree.")
        start = order * self.n_comp
        return self.effective_charge_coefficients[start:start + self.n_comp]

    def set_effective_charge_coefficient(self, order: int, values: list[float]) -> None:
        """Set one component vector of the charge polynomial."""
        degree = self.effective_charge_polynomial_degree
        if degree is None or not isinstance(order, int) or not 0 <= order <= degree:
            raise ValueError("Effective charge order is outside the configured degree.")
        values = np.asarray(values, dtype=float)
        if values.shape != (self.n_comp,):
            raise ValueError(f"Expected {self.n_comp} effective charge coefficients.")
        start = order * self.n_comp
        coefficients = self.effective_charge_coefficients.copy()
        coefficients[start:start + self.n_comp] = values.tolist()
        self.effective_charge_coefficients = coefficients

    def __getattr__(self, name: str) -> list[float]:
        """Return a charge coefficient vector by its numbered attribute name."""
        prefix = "effective_charge_coefficient_"
        if name.startswith(prefix):
            order = name[len(prefix):]
            if order.isdecimal() and str(int(order)) == order:
                degree = self.effective_charge_polynomial_degree
                if degree is not None and int(order) <= degree:
                    return self.get_effective_charge_coefficient(int(order))
        raise AttributeError(f"{type(self).__name__} object has no attribute {name}")

    def __setattr__(self, name: str, value: Any) -> None:
        """Set a charge coefficient vector by its numbered attribute name."""
        prefix = "effective_charge_coefficient_"
        if name.startswith(prefix):
            order = name[len(prefix):]
            if order.isdecimal() and str(int(order)) == order:
                self.set_effective_charge_coefficient(int(order), value)
                return
        super().__setattr__(name, value)

    @property
    def non_binding_component_indices(self) -> list[int]:
        """list[int]: Index of the non-binding proton component, once known."""
        proton_index = self.resolved_proton_index
        return [] if proton_index is None else [proton_index]

    def check_config(self) -> bool:
        """
        Check constraints between parameters that descriptors cannot express.

        Returns
        -------
        bool
            True if the binding model is configured consistently. False otherwise.
        """
        flag = True

        if self.n_comp < 2:
            warn(f"{self}: CPA needs a proton and at least one other component.")
            flag = False

        proton_index = self.resolved_proton_index
        if proton_index is None:
            warn(
                f"{self}: No proton species found; set proton_index or name a "
                f"species one of {', '.join(PROTON_SPECIES_NAMES)}."
            )
            flag = False
        elif proton_index >= self.n_comp:
            warn(f"{self}: proton_index {proton_index} exceeds the component count.")
            flag = False
        elif (
            self.ionic_strength_from_charges
            and self.ionic_valence is None
            and self.component_system.charges[proton_index] is None
        ):
            warn(
                f"{self}: ionic_strength_from_charges needs a declared proton charge; "
                "without it, CADET-Core skips the activity correction."
            )
            flag = False

        coefficients = self.effective_charge_coefficients
        if coefficients is not None and (
            len(coefficients) < self.n_comp or len(coefficients) % self.n_comp != 0
        ):
            warn(
                f"{self}: effective_charge_coefficients needs complete rows of "
                f"{self.n_comp} values, got {len(coefficients)}."
            )
            flag = False

        return flag
