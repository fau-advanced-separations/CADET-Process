import unittest

import numpy
import pytest
from CADETProcess import CADETProcessError
from CADETProcess.processModel import (
    BiLangmuir,
    BindingBaseClass,
    ColloidalParticleAdsorption,
    ComponentSystem,
    GeneralizedIonExchange,
    HICConstantWaterActivity,
    Langmuir,
    MobilePhaseModulator,
    MultiComponentColloidal,
    MultistateStericMassAction,
    SimplifiedMultistateStericMassAction,
    StericMassAction,
    binding,
)
from CADETProcess.simulator.cadetAdapter import (
    AdsorptionParameters,
    adsorption_parameters_map,
)


class Test_Binding(unittest.TestCase):
    def setUp(self):
        component_system = ComponentSystem(2)

        binding_model = Langmuir(component_system, name="test")

        binding_model.adsorption_rate = [0.02, 0.03]
        binding_model.desorption_rate = [1, 1]
        binding_model.capacity = [100, 100]

        self.langmuir = binding_model

        binding_model = BiLangmuir(component_system, name="test")

        binding_model.adsorption_rate = [0.02, 0.03, 0.001, 0.002]
        binding_model.desorption_rate = [1, 1, 2, 2]
        binding_model.capacity = [100, 100, 200, 200]

        self.bi_langmuir = binding_model

        binding_model = MultistateStericMassAction(component_system, name="test")

        self.multi_state_sma = binding_model

        binding_model = StericMassAction(component_system, name="test")

        binding_model.adsorption_rate = [0.02, 0.03]
        binding_model.desorption_rate = [1, 1]
        binding_model.characteristic_charge = [5, 10]
        binding_model.steric_factor = [10, 10]
        binding_model.capacity = 100
        binding_model.reference_liquid_phase_conc = 200
        binding_model.reference_solid_phase_conc = 100
        self.sma = binding_model

        binding_model = MobilePhaseModulator(component_system, name="test")

        binding_model.adsorption_rate = [0.02, 0.03]
        binding_model.desorption_rate = [1, 1]
        binding_model.capacity = [100, 100]
        binding_model.ion_exchange_characteristic = [1.4, 1.7]
        binding_model.hydrophobicity = [1.4, 1.7]
        binding_model.linear_threshold = 1e-8
        self.mobile_phase_modulator = binding_model

    def test_sma_reference_concentration_transformations(self):
        adsorption_rate = numpy.array(self.sma.adsorption_rate)
        desorption_rate = numpy.array(self.sma.desorption_rate)
        characteristic_charge = numpy.array(self.sma.characteristic_charge)
        expected_untransformed_adsorption_rate = adsorption_rate * (
            self.sma.reference_solid_phase_conc**-characteristic_charge
        )
        expected_untransformed_desorption_rate = desorption_rate * (
            self.sma.reference_liquid_phase_conc**-characteristic_charge
        )
        assert numpy.allclose(
            expected_untransformed_adsorption_rate,
            self.sma.adsorption_rate_untransformed,
        )
        assert numpy.allclose(
            expected_untransformed_desorption_rate,
            self.sma.desorption_rate_untransformed,
        )

        with self.assertRaises(ValueError):
            component_system = ComponentSystem(2)
            binding_model = StericMassAction(component_system, name="test")
            binding_model.adsorption_rate_untransformed = [0.02, 0.03]

    def test_in_cadetAdapter(self):
        binding_classes = {
            name: cls
            for name, cls in binding.__dict__.items()
            if (isinstance(cls, type) and issubclass(cls, BindingBaseClass))
        }
        binding_classes.pop("BindingBaseClass")

        # Parameters the adapter converts itself instead of mapping them one to one.
        converted_parameters = {
            "ColloidalParticleAdsorption": {
                "proton_index",
                "ionic_valence",
                "ionic_strength_from_charges",
            },
        }

        for name, cls in binding_classes.items():
            self.assertIn(name, adsorption_parameters_map)
            map = adsorption_parameters_map[name]
            parameters = set(cls._parameters) - converted_parameters.get(name, set())
            try:
                assert parameters == set(
                    map["parameters"].values()
                )  # This needs to compare to .values
            except AssertionError:
                raise AssertionError(
                    f"Isotherm '{name}' has these parameters in cadetAdapter.py missing: "
                    f"{set(cls._parameters) - set(map['parameters'].values())} "
                    "and these parameters in binding.py missing: "
                    f"{set(map['parameters'].values()) - set(cls._parameters)}"
                )

    def test_colloidal_particle_adsorption_config(self):
        component_system = ComponentSystem()
        component_system.add_component("Protein A")
        component_system.add_component("H+", charge=1)
        component_system.add_component("Protein B")
        model = ColloidalParticleAdsorption(
            component_system, effective_charge_polynomial_degree=1
        )
        model.temperature = 298.15
        model.ionic_strength = 100
        model.permittivity = 78.5
        model.ligand_density = 1e-6
        model.ligand_charge_full = 1
        model.ligand_pk = 7
        model.specific_surface_area = [1e7, 0, 1e7]
        model.protein_radius = [3e-9, 0, 4e-9]
        model.effective_charge_coefficient_0 = [5, 0, 6]
        model.effective_charge_coefficient_1 = [-1, 0, -2]
        model.lateral_charge = [5, 0, 6]
        model.reference_ph = 7
        model.delta_ref = [0.1, 0, 0.2]
        model.delta_linear = [1, 0, 2]
        model.kinetic_prefactor = [1, 0, 2]

        self.assertTrue(model.check_config())
        self.assertEqual(model.bound_states, [1, 0, 1])

        config = AdsorptionParameters(model).parameters
        self.assertEqual(config["ADSORPTION_MODEL"], "COLLOIDAL_PARTICLE_ADSORPTION")
        self.assertEqual(config["CPA_PROTON_IDX"], 1)
        self.assertEqual(config["CPA_IONIC_STRENGTH"], 100)
        self.assertEqual(config["CPA_EFFECTIVE_CHARGE_COEF"], [5, 0, 6, -1, 0, -2])
        self.assertNotIn("CPA_IONIC_VALENCE", config)
        self.assertEqual(model.get_effective_charge_coefficient(1), [-1, 0, -2])
        self.assertEqual(model.effective_charge_coefficient_0, [5, 0, 6])
        self.assertFalse(hasattr(model, "effective_charge_coefficient_2"))

        model.effective_charge_polynomial_degree = 4
        model.effective_charge_coefficient_4 = [0.5, 0, -0.5]
        self.assertEqual(model.get_effective_charge_coefficient(2), [0, 0, 0])
        self.assertEqual(
            AdsorptionParameters(model).parameters["CPA_EFFECTIVE_CHARGE_COEF"],
            [5, 0, 6, -1, 0, -2, 0, 0, 0, 0, 0, 0, 0.5, 0, -0.5],
        )

        with self.assertRaises(ValueError):
            model.set_effective_charge_coefficient(5, [1, 2, 3])

        with self.assertRaises(ValueError):
            model.set_effective_charge_coefficient(2, [1, 2])

        with self.assertRaises(ValueError):
            model.temperature = 0

        with self.assertRaises(CADETProcessError):
            model.bound_states = [1, 1, 1]

    def test_colloidal_particle_adsorption_ionic_strength_from_charges(self):
        component_system = ComponentSystem()
        component_system.add_component("Protein")
        component_system.add_component("H+", charge=1)
        component_system.add_component("Cl-", charge=-1)
        model = ColloidalParticleAdsorption(component_system)
        model.ionic_strength = 100
        model.ionic_strength_from_charges = True

        config = AdsorptionParameters(model).parameters
        self.assertEqual(config["CPA_IONIC_VALENCE"], [0, 1, -1])
        self.assertEqual(config["CPA_IONIC_STRENGTH"], 100)

        model.ionic_valence = [0, 1, 0]
        config = AdsorptionParameters(model).parameters
        self.assertEqual(config["CPA_IONIC_VALENCE"], [0, 1, 0])

        model.ionic_strength_from_charges = False
        self.assertNotIn("CPA_IONIC_VALENCE", AdsorptionParameters(model).parameters)

    def test_colloidal_particle_adsorption_proton(self):
        component_system = ComponentSystem(["Protein", "Proton"])
        model = ColloidalParticleAdsorption(component_system)
        with self.assertWarnsRegex(UserWarning, "No proton species"):
            self.assertFalse(model.check_config())

        model.proton_index = 1
        self.assertTrue(model.check_config())
        self.assertEqual(AdsorptionParameters(model).parameters["CPA_PROTON_IDX"], 1)

        model.ionic_strength_from_charges = True
        with self.assertWarnsRegex(UserWarning, "declared proton charge"):
            self.assertFalse(model.check_config())

        model.ionic_valence = [0, 1]
        self.assertTrue(model.check_config())

    def test_colloidal_particle_adsorption_incomplete_charge_rows(self):
        model = ColloidalParticleAdsorption(ComponentSystem(["H+", "Protein"]))
        model.effective_charge_coefficients = [1, 2, 3]
        with self.assertWarnsRegex(UserWarning, "complete rows"):
            self.assertFalse(model.check_config())

    def test_get_parameters(self):
        parameters_expected = {
            "is_kinetic": True,
            "adsorption_rate": [0.02, 0.03],
            "desorption_rate": [1.0, 1.0],
            "capacity": [100.0, 100.0],
        }
        parameters = self.langmuir.parameters
        self.assertDictEqual(parameters_expected, parameters)

    def test_binding_sites(self):
        self.assertEqual(self.bi_langmuir.n_binding_sites, 2)
        self.assertEqual(self.bi_langmuir.n_bound_states, 4)

        self.bi_langmuir.n_binding_sites = 3
        self.assertEqual(self.bi_langmuir.n_binding_sites, 3)
        self.assertEqual(self.bi_langmuir.n_bound_states, 6)

        with self.assertRaises(ValueError):
            self.langmuir.n_binding_sites = 2

    def test_bound_states(self):
        self.assertEqual(self.multi_state_sma.n_bound_states, 2)

        self.multi_state_sma.bound_states = [3, 2]
        self.assertEqual(self.multi_state_sma.n_bound_states, 5)

        with self.assertRaises(ValueError):
            self.multi_state_sma.bound_states = [1, 2, 3]

        with self.assertRaises(ValueError):
            self.langmuir.bound_states = [2, 2]


# Expected field names below are taken from the CADET-Core v5.1.2 sources, not from
# `adsorption_parameters_map`, so that a wrong map entry cannot confirm itself.


def test_simplified_mssma_is_written_under_its_own_model_name():
    binding_model = SimplifiedMultistateStericMassAction(
        ComponentSystem(2), name="test"
    )

    config = AdsorptionParameters(binding_model).parameters

    assert config["ADSORPTION_MODEL"] == "SIMPLIFIED_MULTISTATE_STERIC_MASS_ACTION"


def test_giex_config_omits_fields_the_engine_does_not_read():
    binding_model = GeneralizedIonExchange(ComponentSystem(3), name="test")

    config = AdsorptionParameters(binding_model).parameters

    unread = {"GIEX_KA_CUBE", "GIEX_KD_CUBE", "GIEX_NU_CUBE", "GIEX_NU_BREAKS"}
    assert unread.isdisjoint(config)


def test_hic_constant_water_activity_writes_water_activity():
    binding_model = HICConstantWaterActivity(ComponentSystem(2), name="test")

    assert binding_model.water_activity == pytest.approx(0.1)  # engine default

    binding_model.water_activity = 0.5
    config = AdsorptionParameters(binding_model).parameters

    assert config["HICCWA_WATER_ACTIVITY"] == pytest.approx(0.5)


def test_colloidal_accepts_negative_kappa_exponent():
    binding_model = MultiComponentColloidal(ComponentSystem(2), name="test")

    # The Debye length scales with ionic strength to the power of -1/2.
    binding_model.kappa_exponential = -0.5

    assert binding_model.kappa_exponential == pytest.approx(-0.5)


@pytest.mark.parametrize("coordination_number", [6.0, 4.5])
def test_colloidal_accepts_real_coordination_number(coordination_number):
    binding_model = MultiComponentColloidal(ComponentSystem(2), name="test")

    binding_model.coordination_number = coordination_number

    assert binding_model.coordination_number == pytest.approx(coordination_number)


@pytest.mark.parametrize(
    "parameter",
    [
        "quadratic_modifiers_charge",
        "quadratic_modifiers_steric",
        "linear_exchange_ws",
        "quadratic_exchange_ws",
        "linear_exchange_sw",
        "quadratic_exchange_sw",
    ],
)
def test_simplified_mssma_accepts_negative_modifiers(parameter):
    binding_model = SimplifiedMultistateStericMassAction(
        ComponentSystem(2), name="test"
    )

    # The engine only requires the resulting values to be non-negative in every state.
    setattr(binding_model, parameter, [0, -0.1])

    assert getattr(binding_model, parameter) == pytest.approx([0, -0.1])


def test_simplified_mssma_writes_salt_characteristic_charge():
    binding_model = SimplifiedMultistateStericMassAction(
        ComponentSystem(2), name="test"
    )

    assert binding_model.characteristic_charge_salt == pytest.approx(1)  # engine default

    binding_model.characteristic_charge_salt = 2
    config = AdsorptionParameters(binding_model).parameters

    assert config["SMSSMA_NU_SALT"] == pytest.approx(2)


if __name__ == "__main__":
    unittest.main()


def test_process_check_config_includes_binding_model(monkeypatch):
    from CADETProcess.processModel import Cstr, FlowSheet, Inlet, Outlet, Process

    component_system = ComponentSystem(2)
    inlet = Inlet(component_system, name="inlet")
    inlet.flow_rate = 1e-6
    cstr = Cstr(component_system, name="cstr")
    cstr.init_liquid_volume = 1e-3
    cstr.const_solid_volume = 1e-4
    binding_model = Langmuir(component_system, name="langmuir")
    binding_model.adsorption_rate = [1, 1]
    binding_model.desorption_rate = [1, 1]
    binding_model.capacity = [1, 1]
    cstr.binding_model = binding_model
    outlet = Outlet(component_system, name="outlet")

    flow_sheet = FlowSheet(component_system)
    for unit in (inlet, cstr, outlet):
        flow_sheet.add_unit(unit)
    flow_sheet.add_connection(inlet, cstr)
    flow_sheet.add_connection(cstr, outlet)
    process = Process(flow_sheet, name="process")
    process.cycle_time = 10

    assert process.check_config()

    monkeypatch.setattr(Langmuir, "check_config", lambda self: False)
    assert not process.check_config()
