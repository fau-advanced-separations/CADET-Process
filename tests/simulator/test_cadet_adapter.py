import shutil
import unittest
from pathlib import Path
from typing import Optional

import numpy as np
import numpy.testing as npt
import pytest
from CADETProcess import CADETProcessError
from CADETProcess.processModel import (
    MCT,
    ComponentSystem,
    Cstr,
    FlowSheet,
    GeneralRateModel,
    Inlet,
    Langmuir,
    Linear,
    LumpedRateModelWithPores,
    MassActionLaw,
    MassActionLawParticle,
    MultistateStericMassAction,
    Outlet,
    Process,
)
from CADETProcess.processModel.discretization import NoDiscretization
from CADETProcess.simulationResults import SimulationResults
from CADETProcess.simulator import Cadet

from tests.integration.create_LWE import create_lwe


def detect_cadet(install_path: Optional[Path] = None):
    try:
        simulator = Cadet(install_path)
        found_cadet = True
        install_path = simulator.install_path
    except FileNotFoundError:
        found_cadet = False

    return found_cadet, install_path


install_path = None
found_cadet, install_path = detect_cadet()


class Test_Adapter(unittest.TestCase):
    @unittest.skipIf(found_cadet is False, "Skip if CADET is not installed.")
    def test_check_cadet(self):
        simulator = Cadet(install_path)

        self.assertTrue(simulator.check_cadet())

        file_name = simulator.get_tempfile_name()
        cwd = simulator.temp_dir
        sim = simulator.get_new_cadet_instance()
        sim.create_lwe(cwd / file_name)

        # Check for CADET-Python >= v1.1, which introduced the .run_simulation interface.
        # If it's not present, assume CADET-Python <= 1.0.4 and use the old .run_load() interface
        # This check can be removed at some point in the future.
        if hasattr(sim, "run_simulation"):
            return_information = sim.run_simulation()
        else:
            return_information = sim.run_load()

    @unittest.skipIf(found_cadet is False, "Skip if CADET is not installed.")
    def test_create_lwe(self):
        simulator = Cadet(install_path)

        file_name = simulator.get_tempfile_name()
        cwd = simulator.temp_dir
        sim = simulator.get_new_cadet_instance()
        sim.create_lwe(cwd / file_name)

        # Check for CADET-Python >= v1.1, which introduced the .run_simulation interface.
        # If it's not present, assume CADET-Python <= 1.0.4 and use the old .run_load() interface
        # This check can be removed at some point in the future.
        if hasattr(sim, "run_simulation"):
            return_information = sim.run_simulation()
        else:
            return_information = sim.run_load()

    @unittest.skipIf(found_cadet is False, "Skip if CADET is not installed.")
    def test_version(self):
        simulator = Cadet(install_path)
        version_pattern = r"\d\.\d\.\d"
        self.assertRegex(
            simulator.version, version_pattern, "Version format should be X.X.X"
        )

    def tearDown(self):
        shutil.rmtree("./tmp", ignore_errors=True)


unit_types = [
    "Cstr",
    "GeneralRateModel",
    "GeneralRateModel2D",
    "TubularReactor",
    "LumpedRateModelWithoutPores",
    "LumpedRateModelWithPores",
    "MCT",
]

parameter_combinations = [
    {},  # Default parameters
    {"n_par": 1},
    {"n_col": 1},
]

# Parameters to skip for specific unit types
exclude_rules = {
    "Cstr": [{"n_col": 1}, {"n_par": 1}],
    "TubularReactor": [{"n_par": 1}],
    "LumpedRateModelWithoutPores": [{"n_par": 1}],
    "LumpedRateModelWithPores": [{"n_par": 1}],
    "MCT": [{"n_par": 1}],
}


# Helper function to format parameters
def format_params(params):
    if not params:
        return "default"
    return "-".join(f"{k}={v}" for k, v in params.items())


process_test_cases = [
    pytest.param(
        (unit_type, params),
        id=f"{unit_type}-{format_params(params)}",
    )
    for unit_type in unit_types
    for params in parameter_combinations
    if not (unit_type in exclude_rules and params in exclude_rules[unit_type])
]

use_dll_options = [True, False]

simulation_test_cases = [
    pytest.param(
        (unit_type, params, use_dll),
        id=f"{unit_type}-{format_params(params)}-dll={use_dll}",
    )
    for unit_type in unit_types
    for params in parameter_combinations
    for use_dll in use_dll_options
    if not (unit_type in exclude_rules and params in exclude_rules[unit_type])
]


def run_simulation(
    process: Process,
    install_path: Optional[str] = None,
    use_dll: bool = False,
    n_cycles: int = 1,
) -> SimulationResults:
    """
    Run the CADET simulation for the given process and handle potential issues.

    Parameters
    ----------
    process : Process
        The process to simulate.
    install_path : str, optional
        The path to the CADET installation.
    use_dll : bool
        Whether to use the DLL runner.
    n_cycles : int
        Number of cycles to simulate.

    Returns
    -------
    SimulationResults
        The results of the simulation.

    Raises
    ------
    CADETProcessError
        If the simulation fails with an error.
    """
    try:
        process_simulator = Cadet(install_path)
        process_simulator.use_dll = use_dll
        process_simulator.n_cycles = n_cycles
        simulation_results = process_simulator.simulate(process)

        if not simulation_results.exit_flag == 0:
            raise CADETProcessError(
                f"LWE simulation failed with {simulation_results.exit_message}."
            )

        return simulation_results

    except Exception as e:
        raise CADETProcessError(f"CADET simulation failed: {e}.") from e


@pytest.fixture()
def process(request: pytest.FixtureRequest):
    """
    Fixture to set up the process for each unit type without running the simulation.
    """
    unit_type, kwargs = request.param
    process = create_lwe(unit_type, **kwargs)
    return process


@pytest.fixture(scope="class")
def simulation_results(request: pytest.FixtureRequest):
    """
    Fixture to set up the simulation for each unit type with different `use_dll` options.
    """
    unit_type, kwargs, use_dll = request.param  # Extract `use_dll`
    process = create_lwe(unit_type, **kwargs)  # Process remains unchanged
    simulation_results = run_simulation(process, install_path, use_dll=use_dll)
    return simulation_results


@pytest.mark.parametrize("process", process_test_cases, indirect=True)
@pytest.mark.slow
class TestProcessWithLWE:
    def return_process_config(self, process: Process) -> dict:
        """
        Returns the process configuration.

        Parameters
        ----------
        process : Process
            The process object.

        Returns
        -------
        dict
            The configuration of the process.
        """
        process_simulator = Cadet(install_path)
        process_config = process_simulator.get_process_config(process).input
        return process_config

    def test_model_config(self, process: Process):
        """
        Test the model configuration for various unit types in the process.

        Parameters
        ----------
        process : Process
            The process object.
        """
        process_config = self.return_process_config(process)

        n_comp = process.component_system.n_comp
        unit = process.flow_sheet.units[1]

        model_config = process_config.model
        input_config = model_config.unit_000
        output_config = model_config.unit_002
        unit_config = model_config.unit_001

        # ASSERT INPUT CONFIGURATION
        c1_lwe = [[50.0], [0.0], [[100.0, 0.2]]]
        cx_lwe = [[1.0], [0.0], [0.0]]

        expected_input_config = {
            "UNIT_TYPE": "INLET",
            "NCOMP": n_comp,
            "INLET_TYPE": "PIECEWISE_CUBIC_POLY",
            "discretization": {"nbound": n_comp * [0]},
            "sec_000": {
                "const_coeff": np.array(c1_lwe[0] + cx_lwe[0] * (n_comp - 1)),
                "lin_coeff": np.array([0.0] * n_comp),
                "quad_coeff": np.array([0.0] * n_comp),
                "cube_coeff": np.array([0.0] * n_comp),
            },
            "sec_001": {
                "const_coeff": np.array(c1_lwe[1] + cx_lwe[1] * (n_comp - 1)),
                "lin_coeff": np.array([0.0] * n_comp),
                "quad_coeff": np.array([0.0] * n_comp),
                "cube_coeff": np.array([0.0] * n_comp),
            },
            "sec_002": {
                "const_coeff": np.array([c1_lwe[2][0][0]] + cx_lwe[2] * (n_comp - 1)),
                "lin_coeff": np.array([c1_lwe[2][0][1]] + cx_lwe[2] * (n_comp - 1)),
                "quad_coeff": np.array([0.0] * n_comp),
                "cube_coeff": np.array([0.0] * n_comp),
            },
        }

        npt.assert_equal(input_config, expected_input_config)

        # ASSERT OUTPUT CONFIGURATION
        expected_output_config = {
            "UNIT_TYPE": "OUTLET",
            "NCOMP": n_comp,
            "discretization": {"nbound": n_comp * [0]},
        }

        npt.assert_equal(output_config, expected_output_config)

        # ASSERT MODEL CONFIGURATION
        assert unit_config.NCOMP == n_comp
        assert model_config.nunits == 3

        if unit.name == "Cstr":
            self.check_cstr(unit, unit_config)
        elif unit.name == "GeneralRateModel":
            self.check_general_rate_model(unit, unit_config)
        elif unit.name == "GeneralRateModel2D":
            self.check_general_rate_model_2d(unit, unit_config)
        elif unit.name == "TubularReactor":
            self.check_tubular_reactor(unit, unit_config)
        elif unit.name == "LumpedRateModelWithoutPores":
            self.check_lumped_rate_model_without_pores(unit, unit_config)
        elif unit.name == "LumpedRateModelWithPores":
            self.check_lumped_rate_model_with_pores(unit, unit_config)
        elif unit.name == "MCT":
            self.check_mct(unit, unit_config)

    def check_cstr(self, unit, unit_config):
        """
        Check the configuration for a CSTR unit.

        Parameters
        ----------
        unit : Unit
            The unit object.
        unit_config : dict
            The configuration of the unit.
        """
        n_comp = unit.component_system.n_comp

        assert unit_config.UNIT_TYPE == "CSTR"
        assert unit_config.INIT_Q == n_comp * [0]
        assert unit_config.INIT_C == n_comp * [0]
        assert unit_config.INIT_LIQUID_VOLUME == 0.0008425
        assert unit_config.CONST_SOLID_VOLUME == 0.00015749999999999998
        assert unit_config.FLOWRATE_FILTER == 0.0
        assert unit_config.nbound == [1, 1, 1, 1]

        self.check_adsorption_config(unit, unit_config)

    def check_general_rate_model(self, unit, unit_config):
        """
        Check the configuration for a General Rate Model unit.

        Parameters
        ----------
        unit : Unit
            The unit object.
        unit_config : dict
            The configuration of the unit.
        """
        n_comp = unit.component_system.n_comp

        assert unit_config.UNIT_TYPE == "GENERAL_RATE_MODEL"
        assert unit_config.INIT_Q == n_comp * [0]
        assert unit_config.INIT_C == n_comp * [0]
        assert unit_config.INIT_CP == n_comp * [0]
        assert unit_config.VELOCITY == unit.flow_direction
        assert unit_config.COL_DISPERSION == n_comp * [5.75e-08]
        assert unit_config.CROSS_SECTION_AREA == np.pi * 0.01**2
        assert unit_config.COL_LENGTH == 0.014
        assert unit_config.COL_POROSITY == 0.37
        assert unit_config.FILM_DIFFUSION == [6.9e-6] * n_comp

        self.check_particle_config(unit_config)
        self.check_adsorption_config(unit, unit_config)
        self.check_discretization(unit, unit_config)

    def check_general_rate_model_2d(self, unit, unit_config):
        """
        Check the configuration for a 2D General Rate Model unit.

        Parameters
        ----------
        unit : Unit
            The unit object.
        unit_config : dict
            The configuration of the unit.
        """
        n_comp = unit.component_system.n_comp
        n_rad = unit.discretization.nrad

        assert unit_config.UNIT_TYPE == 'GENERAL_RATE_MODEL_2D'
        assert unit_config.INIT_Q == n_rad * n_comp * [0]
        assert unit_config.INIT_C == n_rad * n_comp * [0]
        assert unit_config.INIT_CP == n_rad * n_comp * [0]
        assert unit_config.VELOCITY == unit.flow_direction
        assert unit_config.COL_DISPERSION == n_rad * n_comp * [5.75e-08]
        assert unit_config.COL_DISPERSION_RADIAL == n_rad * n_comp * [5.75e-08]
        assert unit_config.CROSS_SECTION_AREA == np.pi * 0.01 ** 2
        assert unit_config.COL_LENGTH == 0.014
        assert unit_config.COL_POROSITY == [0.37] * n_rad
        assert unit_config.FILM_DIFFUSION == [6.9e-6] * n_comp

        self.check_particle_config(unit_config)
        self.check_adsorption_config(unit, unit_config)
        self.check_discretization(unit, unit_config)

    def check_tubular_reactor(self, unit, unit_config):
        """
        Check the configuration for a Tubular Reactor unit.

        Parameters
        ----------
        unit : Unit
            The unit object.
        unit_config : dict
            The configuration of the unit.
        """
        n_comp = unit.component_system.n_comp

        assert unit_config.UNIT_TYPE == "LUMPED_RATE_MODEL_WITHOUT_PORES"
        assert unit_config.INIT_C == n_comp * [0]
        assert unit_config.VELOCITY == unit.flow_direction
        assert unit_config.COL_DISPERSION == n_comp * [5.75e-08]
        assert unit_config.CROSS_SECTION_AREA == np.pi * 0.01**2
        assert unit_config.COL_LENGTH == 0.014
        assert unit_config.TOTAL_POROSITY == 1

        self.check_discretization(unit, unit_config)

    def check_lumped_rate_model_without_pores(self, unit, unit_config):
        """
        Check the configuration for a Lumped Rate Model Without Pores unit.

        Parameters
        ----------
        unit : Unit
            The unit object.
        unit_config : dict
            The configuration of the unit.
        """
        n_comp = unit.component_system.n_comp

        assert unit_config.UNIT_TYPE == "LUMPED_RATE_MODEL_WITHOUT_PORES"
        assert unit_config.INIT_C == n_comp * [0]
        assert unit_config.VELOCITY == unit.flow_direction
        assert unit_config.COL_DISPERSION == n_comp * [5.75e-08]
        assert unit_config.CROSS_SECTION_AREA == np.pi * 0.01**2
        assert unit_config.COL_LENGTH == 0.014
        assert unit_config.TOTAL_POROSITY == 0.8425

        self.check_adsorption_config(unit, unit_config)
        self.check_discretization(unit, unit_config)

    def check_lumped_rate_model_with_pores(self, unit, unit_config):
        """
        Check the configuration for a Lumped Rate Model With Pores unit.

        Parameters
        ----------
        unit : Unit
            The unit object.
        unit_config : dict
            The configuration of the unit.
        """
        n_comp = unit.component_system.n_comp

        assert unit_config.UNIT_TYPE == "LUMPED_RATE_MODEL_WITH_PORES"
        assert unit_config.INIT_C == n_comp * [0]
        assert unit_config.INIT_Q == n_comp * [0]
        assert unit_config.INIT_CP == n_comp * [0]
        assert unit_config.VELOCITY == unit.flow_direction
        assert unit_config.COL_DISPERSION == n_comp * [5.75e-08]
        assert unit_config.CROSS_SECTION_AREA == np.pi * 0.01**2
        assert unit_config.COL_LENGTH == 0.014
        assert unit_config.COL_POROSITY == 0.37
        assert unit_config.FILM_DIFFUSION == [6.9e-6] * n_comp

        self.check_adsorption_config(unit, unit_config)
        self.check_discretization(unit, unit_config)
        self.check_particle_config(unit_config)

    def check_mct(self, unit, unit_config):
        """
        Check the configuration for a Multi-Channel Transport unit.

        Parameters
        ----------
        unit : Unit
            The unit object.
        unit_config : dict
            The configuration of the unit.
        """
        n_comp = unit.component_system.n_comp
        n_channel = unit.nchannel

        assert unit_config.UNIT_TYPE == "MULTI_CHANNEL_TRANSPORT"
        npt.assert_equal(unit_config.INIT_C, n_comp * [(n_channel * [0])])
        assert unit_config.VELOCITY == unit.flow_direction
        npt.assert_equal(
            unit_config.EXCHANGE_MATRIX,
            np.array(
                [
                    [n_comp * [0.0], n_comp * [0.001], n_comp * [0.0]],
                    [n_comp * [0.002], n_comp * [0.0], n_comp * [0.003]],
                    [n_comp * [0.0], n_comp * [0.0], n_comp * [0.0]],
                ]
            ),
        )
        assert unit_config.COL_DISPERSION == n_comp * n_channel * [5.75e-08]
        assert unit_config.NCHANNEL == 3
        assert unit_config.CHANNEL_CROSS_SECTION_AREAS == 3 * [2 * np.pi * (0.01**2)]

        self.check_discretization(unit, unit_config)

    def check_adsorption_config(self, unit, unit_config):
        """
        Check the adsorption configuration.

        Parameters
        ----------
        unit : Unit
            The unit object.
        unit_config : dict
            The configuration of the unit.
        """
        n_comp = unit.component_system.n_comp

        expected_adsorption_config = {
            "ADSORPTION_MODEL": "STERIC_MASS_ACTION",
            "IS_KINETIC": True,
            "SMA_KA": n_comp * [35.5],
            "SMA_KD": n_comp * [1000.0],
            "SMA_LAMBDA": 1200.0,
            "SMA_NU": n_comp * [4.7],
            "SMA_SIGMA": n_comp * [11.83],
            "SMA_REFC0": 1.0,
            "SMA_REFQ": 1.0,
        }

        assert unit_config.adsorption_model == "STERIC_MASS_ACTION"
        npt.assert_equal(unit_config.adsorption, expected_adsorption_config)

    def check_particle_config(self, unit_config):
        """
        Check the particle configuration.

        Parameters
        ----------
        unit_config : dict
            The configuration of the unit.
        """
        assert unit_config.PAR_POROSITY == 0.75
        assert unit_config.PAR_RADIUS == 4.5e-05
        assert unit_config.discretization.par_geom == "SPHERE"

    def check_discretization(self, unit, unit_config):
        """
        Check the discretization configuration.

        Parameters
        ----------
        unit : Unit
            The unit object.
        unit_config : dict
            The configuration of the unit.
        """
        assert unit_config.discretization.ncol == unit.discretization.ncol
        assert (
            unit_config.discretization.use_analytic_jacobian
            == unit.discretization.use_analytic_jacobian
        )
        assert unit_config.discretization.reconstruction == "WENO"

        npt.assert_equal(
            unit_config.discretization.weno,
            {"boundary_model": 0, "weno_eps": 1e-10, "weno_order": 3},
        )

        npt.assert_equal(
            unit_config.discretization.consistency_solver,
            {
                "solver_name": "LEVMAR",
                "init_damping": 0.01,
                "min_damping": 0.0001,
                "max_iterations": 50,
                "subsolvers": ["ATRN_ERR", "LEVMAR"],
            },
        )

        # spatial_method is a constant of the discretization class, not one of its
        # parameters, so it reaches the config only through the export.
        assert (
            unit_config.discretization.spatial_method
            == unit.discretization.spatial_method
        )

        if "npar" in unit.discretization.parameters:
            assert unit_config.discretization.npar == unit.discretization.npar
            assert unit_config.discretization.par_disc_type == "EQUIDISTANT_PAR"

    def test_solver_config(self, process: Process):
        """
        Test the solver configuration for the process.

        Parameters
        ----------
        process : Process
            The process object.
        """
        process_config = self.return_process_config(process)
        solver_config = process_config.solver

        expected_solver_config = {
            "nthreads": 1,
            "consistent_init_mode": 1,
            "consistent_init_mode_sens": 1,
            "user_solution_times": np.arange(0.0, 120 * 60 + 1),
            "sections": {
                "nsec": 3,
                "section_times": [0.0, 10.0, 90.0, 7200.0],
                "section_continuity": [0, 0],
            },
            "time_integrator": {
                "abstol": 1e-08,
                "algtol": 1e-12,
                "reltol": 1e-06,
                "reltol_sens": 1e-12,
                "init_step_size": 1e-06,
                "max_steps": 1000000,
                "max_step_size": 0.0,
                "errortest_sens": True,
                "max_newton_iter": 4,
                "max_errtest_fail": 10,
                "max_convtest_fail": 10,
                "max_newton_iter_sens": 4,
            },
        }

        npt.assert_equal(solver_config, expected_solver_config)

    def test_return_config(self, process: Process):
        """
        Test the return configuration for the process.

        Parameters
        ----------
        process : Process
            The process object.
        """
        process_config = self.return_process_config(process)
        return_config = process_config["return"]

        # Assert that all values in return_config.unit_001 (model unit operation) are True
        for key, value in return_config["unit_001"].items():
            assert value, f"The value for key '{key}' is not True. Found: {value}"

    def test_sensitivity_config(self, process: Process):
        """
        Test the sensitivity configuration for the process.

        Parameters
        ----------
        process : Process
            The process object.
        """
        process_config = self.return_process_config(process)
        sensitivity_config = process_config.sensitivity

        expected_sensitivity_config = {"sens_method": "ad1", "nsens": 0}
        npt.assert_equal(sensitivity_config, expected_sensitivity_config)


@pytest.mark.parametrize("simulation_results", simulation_test_cases, indirect=True)
@pytest.mark.slow
class TestResultsWithLWE:
    def test_compare_solution_shape(self, simulation_results):
        """
        Compare the dimensions of the solution object against the expected solution shape.
        """
        process = simulation_results.process
        unit = process.flow_sheet.units[1]

        if unit.name == "MCT":
            port_name = "channel_0"
        elif unit.name == "GeneralRateModel2D":
            port_name = "radial_cell_0"

        # for units without ports
        if not unit.has_ports:
            # assert solution inlet has shape (t, n_comp)
            assert simulation_results.solution[unit.name].inlet.solution_shape == (
                int(process.cycle_time + 1),
                process.component_system.n_comp,
            )
            # assert solution outlet has shape (t, n_comp)
            assert simulation_results.solution[unit.name].outlet.solution_shape == (
                int(process.cycle_time + 1),
                process.component_system.n_comp,
            )
            # assert solution bulk has shape (t, n_col, n_comp)
            if not isinstance(unit.discretization, NoDiscretization):
                assert simulation_results.solution[unit.name].bulk.solution_shape == (
                    int(process.cycle_time + 1),
                    unit.discretization.ncol,
                    process.component_system.n_comp,
                )

        # for units with ports
        else:
            # assert solution inlet is given for each port
            assert len(simulation_results.solution[unit.name].inlet) == unit.n_ports
            # assert solution for port 0 has shape (t, n_comp)
            assert simulation_results.solution[
                unit.name
            ].inlet[port_name].solution_shape == (
                int(process.cycle_time + 1),
                process.component_system.n_comp,
            )
            # assert solution bulk has shape (t, n_col, n_ports, n_comp)
            assert simulation_results.solution[unit.name].bulk.solution_shape == (
                int(process.cycle_time + 1),
                unit.discretization.ncol,
                unit.n_ports,
                process.component_system.n_comp,
            )

        # for units with particles and without ports
        if unit.supports_binding and not isinstance(
            unit.discretization, NoDiscretization
        ) and not unit.has_ports:
            # for units with solid phase and particle discretization
            if "npar" in unit.discretization.parameters:
                # assert solution solid has shape (t, n_col, n_par, n_comp)
                assert simulation_results.solution[unit.name].solid.solution_shape == (
                    int(process.cycle_time + 1),
                    unit.discretization.ncol,
                    unit.discretization.npar,
                    process.component_system.n_comp,
                )
            # for units with solid phase and without particle discretization
            else:
                # assert solution solid has shape (t, ncol, n_comp)
                assert simulation_results.solution[unit.name].solid.solution_shape == (
                    int(process.cycle_time + 1),
                    unit.discretization.ncol,
                    process.component_system.n_comp,
                )

                # for units with particles and with ports
        if unit.supports_binding and not isinstance(
            unit.discretization, NoDiscretization
        ) and unit.has_ports:
            # for units with solid phase and particle discretization
            if "npar" in unit.discretization.parameters:
                # assert solution solid has shape (t, n_col, n_ports, n_par, n_comp)
                assert simulation_results.solution[unit.name].solid.solution_shape == (
                    int(process.cycle_time + 1),
                    unit.discretization.ncol,
                    unit.n_ports,
                    unit.discretization.npar,
                    process.component_system.n_comp,
                )

        # for units with particle mobile phase and particle discretization and without ports
        if (
            unit.supports_particle_reaction
            and unit.name != "LumpedRateModelWithoutPores" and not unit.has_ports
        ):
            # assert soluction particle has shape (t, n_col, n_par, n_comp)
            if "npar" in unit.discretization.parameters:
                assert simulation_results.solution[
                    unit.name
                ].particle.solution_shape == (
                    int(process.cycle_time + 1),
                    unit.discretization.ncol,
                    unit.discretization.npar,
                    process.component_system.n_comp,
                )
            # for units with particle mobiles phase and without particle discretization
            else:
                # assert solution particle has shape (t, n_col, n_comp)
                assert simulation_results.solution[
                    unit.name
                ].particle.solution_shape == (
                    int(process.cycle_time + 1),
                    unit.discretization.ncol,
                    process.component_system.n_comp,
                )

        # for units with particle mobile phase and particle discretization and with ports
        if (
            unit.supports_particle_reaction
            and unit.name != "LumpedRateModelWithoutPores"
            and unit.has_ports
        ):
            # assert soluction particle has shape (t, n_col, n_ports, n_par, n_comp)
            if "npar" in unit.discretization.parameters:
                assert simulation_results.solution[
                    unit.name
                ].particle.solution_shape == (
                    int(process.cycle_time + 1),
                    unit.discretization.ncol,
                    unit.n_ports,
                    unit.discretization.npar,
                    process.component_system.n_comp,
                )

    def test_ported_unit_bulk_cycle_count(self, simulation_results):
        """Bulk/particle/solid/volume are per-unit, not per-port.

        Regression test: for units with ports, these fields must be appended once
        per cycle, not once per port per cycle.
        """
        process = simulation_results.process
        unit = process.flow_sheet.units[1]
        if not unit.has_ports:
            pytest.skip("Unit has no ports")

        unit_cycles = simulation_results.solution_cycles[unit.name]
        first_port = next(iter(unit_cycles["inlet"]))
        n_cycles = len(unit_cycles["inlet"][first_port])

        assert len(unit_cycles["bulk"]) == n_cycles


@pytest.fixture
def mct_multicycle():
    """MCT process simulated for 2 cycles; used to test per-unit field cycle counts."""
    process = create_lwe("MCT")
    return run_simulation(process, install_path, n_cycles=2)


@pytest.mark.slow
class TestMultiCyclePortedUnit:
    def test_bulk_cycle_count(self, mct_multicycle):
        """Bulk entries must equal n_cycles, not n_cycles * n_ports."""
        unit_cycles = mct_multicycle.solution_cycles["MCT"]
        first_port = next(iter(unit_cycles["inlet"]))
        n_cycles = len(unit_cycles["inlet"][first_port])

        assert n_cycles == 2
        assert len(unit_cycles["bulk"]) == n_cycles


def build_sensitivity_test_process(n_col: int = 20) -> Process:
    """
    Build a minimal LRMP + Linear binding process for sensitivity regression tests.

    Linear binding keeps c = cp = q = 0 a consistent initial state (no
    electroneutrality constraint, unlike Steric Mass Action), so the forward
    sensitivity solve converges without the extra machinery an SMA fixture
    would need.
    """
    component_system = ComponentSystem(1)

    inlet = Inlet(component_system, name="inlet")
    inlet.flow_rate = 1.2e-3

    column = LumpedRateModelWithPores(component_system, name="column")
    column.length = 0.014
    column.diameter = 0.02
    column.bed_porosity = 0.37
    column.axial_dispersion = 5.75e-8
    column.particle_radius = 4.5e-5
    column.particle_porosity = 0.75
    column.film_diffusion = [6.9e-6]
    column.discretization.ncol = n_col

    binding_model = Linear(component_system)
    binding_model.is_kinetic = True
    binding_model.adsorption_rate = [2.0]
    binding_model.desorption_rate = [1.0]
    column.binding_model = binding_model

    outlet = Outlet(component_system, name="outlet")

    flow_sheet = FlowSheet(component_system)
    flow_sheet.add_unit(inlet)
    flow_sheet.add_unit(column)
    flow_sheet.add_unit(outlet)
    flow_sheet.add_connection(inlet, column)
    flow_sheet.add_connection(column, outlet)

    process = Process(flow_sheet, "sensitivity_test")
    process.cycle_time = 600
    process.add_event("load", "flow_sheet.inlet.c", [1.0], 0)
    process.add_event("wash", "flow_sheet.inlet.c", [0.0], 10)

    return process


def _set_film_diffusion(process: Process, value: float) -> None:
    process.flow_sheet["column"].film_diffusion = [value]


def _set_adsorption_rate(process: Process, value: float) -> None:
    process.flow_sheet["column"].binding_model.adsorption_rate = [value]


sensitivity_test_cases = [
    pytest.param(
        "column.film_diffusion",
        "film_diffusion_0",
        6.9e-6,
        _set_film_diffusion,
        id="transport-film_diffusion",
    ),
    pytest.param(
        "column.binding_model.adsorption_rate",
        "ka_0",
        2.0,
        _set_adsorption_rate,
        id="binding-adsorption_rate",
    ),
]


@pytest.mark.slow
@unittest.skipIf(found_cadet is False, "Skip if CADET is not installed.")
class TestParameterSensitivity:
    """Forward sensitivities must agree with a central finite difference."""

    @pytest.mark.parametrize(
        "parameter_path, sens_name, nominal_value, set_parameter",
        sensitivity_test_cases,
    )
    def test_matches_central_finite_difference(
        self, parameter_path, sens_name, nominal_value, set_parameter
    ):
        simulator = Cadet(install_path)

        process = build_sensitivity_test_process()
        process.add_parameter_sensitivity(
            parameter_path, name=sens_name, components="0"
        )
        sens_solution = (
            simulator.simulate(process)
            .sensitivity[sens_name]["column"]["outlet"]
            .solution
        )

        h = 1e-2 * nominal_value

        def perturbed_solution(delta: float) -> np.ndarray:
            perturbed_process = build_sensitivity_test_process()
            set_parameter(perturbed_process, nominal_value + delta)
            return (
                simulator.simulate(perturbed_process)
                .solution["column"]["outlet"]
                .solution
            )

        finite_difference = (perturbed_solution(h) - perturbed_solution(-h)) / (2 * h)

        relative_l2_error = np.linalg.norm(
            sens_solution - finite_difference
        ) / np.linalg.norm(finite_difference)
        assert relative_l2_error < 1e-3


def build_unit_sensitivity_test_process(
    unit_type: str = "LumpedRateModelWithPores", n_col: int = 20
) -> Process:
    """
    Build a minimal process for sensitivity tests across unit operations.

    The unit under test is always named ``column``. The flow rate gives a
    residence time of a few minutes, so transport parameters noticeably affect
    the outlet and their finite differences are not dominated by solver noise. Linear binding keeps
    c = cp = q = 0 a consistent initial state (no electroneutrality constraint,
    unlike Steric Mass Action), so the forward sensitivity solve converges
    without the extra machinery an SMA fixture would need.
    """
    component_system = ComponentSystem(1)

    inlet = Inlet(component_system, name="inlet")
    inlet.flow_rate = 1e-8

    if unit_type == "Cstr":
        column = Cstr(component_system, name="column")
        column.init_liquid_volume = 1e-6
        column.const_solid_volume = 1e-7
    elif unit_type == "MCT":
        column = MCT(component_system, nchannel=2, name="column")
        column.length = 0.014
        # Equal areas: CADET-Core 5 has a wrong exchange Jacobian for unequal
        # areas (cadet/CADET-Core#537), which is unrelated to the config tested here
        column.channel_cross_section_areas = [3e-4, 3e-4]
        column.axial_dispersion = 5.75e-8
        column.exchange_matrix = np.array([[[0.0], [0.1]], [[0.05], [0.0]]])
        column.discretization.ncol = n_col
    else:
        column_class = {
            "LumpedRateModelWithPores": LumpedRateModelWithPores,
            "GeneralRateModel": GeneralRateModel,
        }[unit_type]
        column = column_class(component_system, name="column")
        column.length = 0.014
        column.diameter = 0.02
        column.bed_porosity = 0.37
        column.axial_dispersion = 5.75e-8
        column.particle_radius = 4.5e-5
        column.particle_porosity = 0.75
        column.film_diffusion = [6.9e-6]
        if unit_type == "GeneralRateModel":
            column.pore_diffusion = [7e-10]
            column.discretization.npar = 5
        column.discretization.ncol = n_col

    if unit_type != "MCT":
        binding_model = Linear(component_system)
        binding_model.is_kinetic = True
        binding_model.adsorption_rate = [2.0]
        binding_model.desorption_rate = [1.0]
        column.binding_model = binding_model

    outlet = Outlet(component_system, name="outlet")

    flow_sheet = FlowSheet(component_system)
    flow_sheet.add_unit(inlet)
    flow_sheet.add_unit(column)
    flow_sheet.add_unit(outlet)
    if unit_type == "MCT":
        flow_sheet.add_connection(inlet, column, destination_port="channel_0")
        flow_sheet.add_connection(column, outlet, origin_port="channel_0")
    else:
        flow_sheet.add_connection(inlet, column)
        flow_sheet.add_connection(column, outlet)

    process = Process(flow_sheet, "sensitivity_test")
    process.cycle_time = 600
    process.add_event("load", "flow_sheet.inlet.c", [1.0], 0)
    process.add_event("wash", "flow_sheet.inlet.c", [0.0], 10)

    return process


def _get_parameter(process: Process, parameter_path: str) -> float:
    unit_name, *attributes = parameter_path.split(".")
    obj = process.flow_sheet[unit_name]
    for attribute in attributes:
        obj = getattr(obj, attribute)
    return float(np.ravel(obj)[0])


def _set_parameter(process: Process, parameter_path: str, value: float) -> None:
    unit_name, *attributes = parameter_path.split(".")
    obj = process.flow_sheet[unit_name]
    for attribute in attributes[:-1]:
        obj = getattr(obj, attribute)
    is_list = np.ndim(getattr(obj, attributes[-1])) > 0
    setattr(obj, attributes[-1], [value] if is_list else value)


def _outlet_solution(results: SimulationResults | dict) -> np.ndarray:
    outlet = results["column"]["outlet"]
    if isinstance(outlet, dict):
        outlet = outlet["channel_0"]
    return outlet.solution


# (unit type, parameter path, components)
unit_sensitivity_test_cases = [
    pytest.param("LumpedRateModelWithPores", "column.length", None,
                 id="LRMP-length"),
    pytest.param("LumpedRateModelWithPores", "column.axial_dispersion", "0",
                 id="LRMP-axial_dispersion"),
    pytest.param("LumpedRateModelWithPores", "column.bed_porosity", None,
                 id="LRMP-bed_porosity"),
    pytest.param("LumpedRateModelWithPores", "column.particle_porosity", None,
                 id="LRMP-particle_porosity"),
    pytest.param("GeneralRateModel", "column.pore_diffusion", "0",
                 id="GRM-pore_diffusion"),
    pytest.param("Cstr", "column.binding_model.adsorption_rate", "0",
                 id="CSTR-adsorption_rate"),
    pytest.param("MCT", "column.length", None,
                 id="MCT-length"),
]


@pytest.mark.slow
@unittest.skipIf(found_cadet is False, "Skip if CADET is not installed.")
class TestUnitParameterSensitivity:
    """
    Sensitivities of unit parameters must agree with a central finite difference.

    Covers parameters that Core registers with and without a particle type
    index, so a wrong ``SENS_PARTYPE`` shows up as a mismatch.
    """

    @pytest.mark.parametrize(
        "unit_type, parameter_path, components", unit_sensitivity_test_cases
    )
    def test_matches_central_finite_difference(
        self, unit_type, parameter_path, components
    ):
        simulator = Cadet(install_path)

        process = build_unit_sensitivity_test_process(unit_type)
        process.add_parameter_sensitivity(
            parameter_path, name="sens", components=components
        )
        sens_solution = _outlet_solution(
            simulator.simulate(process).sensitivity["sens"]
        )

        nominal_value = _get_parameter(process, parameter_path)
        h = 1e-2 * nominal_value

        def perturbed_solution(delta: float) -> np.ndarray:
            perturbed_process = build_unit_sensitivity_test_process(unit_type)
            _set_parameter(perturbed_process, parameter_path, nominal_value + delta)
            return _outlet_solution(simulator.simulate(perturbed_process).solution)

        finite_difference = (perturbed_solution(h) - perturbed_solution(-h)) / (2 * h)

        assert np.linalg.norm(finite_difference) > 0
        relative_l2_error = np.linalg.norm(
            sens_solution - finite_difference
        ) / np.linalg.norm(finite_difference)
        # A parameter ID that does not match Core yields zero or unrelated
        # sensitivities (relative error ~1); 1e-2 leaves room for FD noise.
        assert relative_l2_error < 1e-2


def build_mct_channel_sensitivity_test_process() -> Process:
    """
    Build a 3-channel MCT process for channel dependent sensitivity tests.

    Every channel pair exchanges in both directions, since CADET-Core drops
    Jacobian entries of one-directional exchange (cadet/CADET-Core#790).
    """
    component_system = ComponentSystem(1)

    inlet = Inlet(component_system, name="inlet")
    inlet.flow_rate = 1e-8

    column = MCT(component_system, nchannel=3, name="column")
    column.length = 0.014
    column.channel_cross_section_areas = [3e-4, 3e-4, 3e-4]
    column.axial_dispersion = [5e-8, 7e-8, 9e-8]
    column.exchange_matrix = np.array(
        [
            [[0.0], [0.01], [0.02]],
            [[0.03], [0.0], [0.04]],
            [[0.05], [0.06], [0.0]],
        ]
    )
    column.c = [[0.1, 0.2, 0.3]]
    column.discretization.ncol = 20
    column.solution_recorder.write_solution_bulk = True
    column.solution_recorder.write_sens_bulk = True

    outlet = Outlet(component_system, name="outlet")

    flow_sheet = FlowSheet(component_system)
    flow_sheet.add_unit(inlet)
    flow_sheet.add_unit(column)
    flow_sheet.add_unit(outlet)
    flow_sheet.add_connection(inlet, column, destination_port="channel_0")
    flow_sheet.add_connection(column, outlet, origin_port="channel_0")

    process = Process(flow_sheet, "mct_channel_sensitivity_test")
    process.cycle_time = 600
    process.add_event("load", "flow_sheet.inlet.c", [1.0], 0)
    process.add_event("wash", "flow_sheet.inlet.c", [0.0], 10)

    return process


def _cadet_major_version() -> int:
    if not found_cadet:
        return 0
    return int(Cadet(install_path).version.split(".")[0])


requires_core_6 = pytest.mark.skipif(
    _cadet_major_version() < 6,
    reason="MCT exchange and cross section sensitivities need CADET-Core 6.",
)

# (parameter, channel_indices, components, flat index of the perturbed entry)
mct_channel_sensitivity_test_cases = [
    pytest.param(
        "exchange_matrix", (1, 2), "0", 5, id="exchange_matrix", marks=requires_core_6
    ),
    pytest.param(
        "channel_cross_section_areas",
        1,
        None,
        1,
        id="channel_cross_section_areas",
        marks=requires_core_6,
    ),
    pytest.param("axial_dispersion", 1, "0", 1, id="axial_dispersion"),
    pytest.param("c", 1, "0", 1, id="c"),
]


@pytest.mark.slow
@pytest.mark.skipif(not found_cadet, reason="Skip if CADET is not installed.")
class TestMCTChannelParameterSensitivity:
    """Sensitivities of channel dependent MCT parameters must match FD."""

    @pytest.mark.parametrize(
        "parameter, channel_indices, components, entry",
        mct_channel_sensitivity_test_cases,
    )
    def test_matches_central_finite_difference(
        self, parameter, channel_indices, components, entry
    ):
        simulator = Cadet(install_path)

        process = build_mct_channel_sensitivity_test_process()
        process.add_parameter_sensitivity(
            f"column.{parameter}",
            name="sens",
            components=components,
            channel_indices=channel_indices,
        )
        sens_solution = (
            simulator.simulate(process).sensitivity["sens"]["column"]["bulk"].solution
        )

        nominal = np.array(getattr(process.flow_sheet["column"], parameter), dtype=float)
        h = 1e-3 * nominal.flat[entry]

        def perturbed_solution(delta: float) -> np.ndarray:
            perturbed_process = build_mct_channel_sensitivity_test_process()
            value = nominal.copy()
            value.flat[entry] += delta
            setattr(perturbed_process.flow_sheet["column"], parameter, value.tolist())
            results = simulator.simulate(perturbed_process)
            return results.solution["column"]["bulk"].solution

        finite_difference = (perturbed_solution(h) - perturbed_solution(-h)) / (2 * h)

        assert np.linalg.norm(finite_difference) > 0
        relative_l2_error = np.linalg.norm(
            sens_solution - finite_difference
        ) / np.linalg.norm(finite_difference)
        assert relative_l2_error < 1e-2


class TestMultiPathParameterSensitivity:
    """Non-polynomial parameters can share one sensitivity direction."""

    @staticmethod
    def add_shared_charge_sensitivity(process):
        process.add_parameter_sensitivity(
            2 * ["LumpedRateModelWithPores.binding_model.characteristic_charge"],
            name="shared_charge",
            components=["1", "2"],
        )
        return process.parameter_sensitivities[0]

    def test_omitted_coefficients_default_for_each_parameter(self):
        process = create_lwe("LumpedRateModelWithPores")
        sensitivity = self.add_shared_charge_sensitivity(process)

        assert len(process.parameter_sensitivities) == 1
        assert sensitivity.name == "shared_charge"
        assert sensitivity.parameters == 2 * ["characteristic_charge"]
        assert sensitivity.components == ["1", "2"]
        assert sensitivity.polynomial_coefficients == [None, None]
        assert sensitivity.factors == [1, 1]

    @pytest.mark.skipif(not found_cadet, reason="Skip if CADET is not installed.")
    def test_combined_parameters_are_mapped_to_core_slots(self):
        process = create_lwe("LumpedRateModelWithPores")
        sensitivity = self.add_shared_charge_sensitivity(process)

        config = Cadet(install_path).get_sensitivity_config(process, sensitivity)
        assert config.sens_comp == [1, 2]
        assert config.sens_name == ["SMA_NU", "SMA_NU"]
        assert config.sens_factor == [1, 1]


def build_inlet_polynomial_sensitivity_test_process(
    c_coefficients: tuple[float, float, float, float] = (1.0, 1e-2, 1e-4, 1e-6),
) -> Process:
    """Build an inlet with a cubic concentration profile feeding a column."""
    component_system = ComponentSystem(1)

    inlet = Inlet(component_system, name="inlet")
    inlet.flow_rate = 1e-8

    column = LumpedRateModelWithPores(component_system, name="column")
    column.length = 0.01
    column.diameter = 0.01
    column.bed_porosity = 0.4
    column.particle_porosity = 0.5
    column.particle_radius = 1e-5
    column.film_diffusion = [1e-5]
    column.axial_dispersion = 1e-7
    column.discretization.ncol = 20

    outlet = Outlet(component_system, name="outlet")

    flow_sheet = FlowSheet(component_system)
    flow_sheet.add_unit(inlet)
    flow_sheet.add_unit(column)
    flow_sheet.add_unit(outlet)
    flow_sheet.add_connection(inlet, column)
    flow_sheet.add_connection(column, outlet)

    process = Process(flow_sheet, "inlet_polynomial_sensitivity_test")
    process.cycle_time = 300
    process.add_event("load", "flow_sheet.inlet.c", [list(c_coefficients)], 0)
    process.add_event("wash", "flow_sheet.inlet.c", [[0.0, 0.0, 0.0, 0.0]], 50)

    return process


@pytest.mark.slow
@pytest.mark.skipif(not found_cadet, reason="Skip if CADET is not installed.")
@pytest.mark.parametrize("coefficient", [0, 1, 2, 3])
def test_inlet_polynomial_sensitivity_matches_central_finite_difference(coefficient):
    simulator = Cadet(install_path)

    process = build_inlet_polynomial_sensitivity_test_process()
    process.add_parameter_sensitivity(
        "inlet.c",
        name="sens",
        components="0",
        polynomial_coefficients=coefficient,
        section_indices=0,
    )
    sens_solution = (
        simulator.simulate(process).sensitivity["sens"]["column"]["outlet"].solution
    )

    # All terms are of similar size at the end of the load section (t = 50).
    nominal = np.array([1.0, 1e-2, 1e-4, 1e-6])
    h = 1e-2 * nominal[coefficient]

    def perturbed_solution(delta: float) -> np.ndarray:
        coefficients = nominal.copy()
        coefficients[coefficient] += delta
        perturbed_process = build_inlet_polynomial_sensitivity_test_process(
            tuple(coefficients)
        )
        results = simulator.simulate(perturbed_process)
        return results.solution["column"]["outlet"].solution

    finite_difference = (perturbed_solution(h) - perturbed_solution(-h)) / (2 * h)

    assert np.linalg.norm(finite_difference) > 0
    relative_l2_error = np.linalg.norm(
        sens_solution - finite_difference
    ) / np.linalg.norm(finite_difference)
    # The sensitivity of a different coefficient is off by far more than 1e-2.
    assert relative_l2_error < 1e-2


class TestChannelIndexValidation:
    """add_parameter_sensitivity must check channel indices without running CADET."""

    @pytest.mark.parametrize(
        "parameter, channel_indices, components",
        [
            pytest.param("axial_dispersion", None, "0", id="missing-channel"),
            pytest.param("exchange_matrix", 1, "0", id="exchange-needs-pair"),
            pytest.param("exchange_matrix", (1, 1), "0", id="same-origin-destination"),
            pytest.param("channel_cross_section_areas", 3, None, id="out-of-range"),
            pytest.param("length", 0, None, id="not-channel-dependent"),
            pytest.param("exchange_matrix", (0, 1), None, id="missing-component"),
        ],
    )
    def test_invalid_channel_indices(self, parameter, channel_indices, components):
        process = build_mct_channel_sensitivity_test_process()
        with pytest.raises(CADETProcessError):
            process.add_parameter_sensitivity(
                f"column.{parameter}",
                components=components,
                channel_indices=channel_indices,
            )

    def test_channel_index_on_column_raises(self):
        process = build_unit_sensitivity_test_process("LumpedRateModelWithPores")
        with pytest.raises(CADETProcessError):
            process.add_parameter_sensitivity("column.length", channel_indices=0)

    @pytest.mark.skipif(not found_cadet, reason="Skip if CADET is not installed.")
    def test_channel_indices_are_mapped_to_core_slots(self):
        process = build_mct_channel_sensitivity_test_process()
        process.add_parameter_sensitivity(
            "column.axial_dispersion", components="0", channel_indices=1
        )
        process.add_parameter_sensitivity("column.c", components="0", channel_indices=2)
        simulator = Cadet(install_path)
        dispersion, init_c = (
            simulator.get_sensitivity_config(process, sens)
            for sens in process.parameter_sensitivities
        )
        assert dispersion.sens_name == ["COL_DISPERSION"]
        assert dispersion.sens_partype == [1]
        assert init_c.sens_name == ["INIT_C"]
        assert init_c.sens_reaction == [2]

    @pytest.mark.skipif(not found_cadet, reason="Skip if CADET is not installed.")
    def test_exchange_matrix_channels_are_mapped_to_core_slots(self):
        process = build_mct_channel_sensitivity_test_process()
        process.add_parameter_sensitivity(
            "column.exchange_matrix", components="0", channel_indices=(1, 2)
        )
        config = Cadet(install_path).get_sensitivity_config(
            process, process.parameter_sensitivities[0]
        )
        assert config.sens_name == ["EXCHANGE_MATRIX"]
        assert config.sens_partype == [2]
        assert config.sens_boundphase == [1]


# Salt does not bind and enters at the concentration the column starts with, so the pore
# salt concentration stays constant and every surface diffusion dependence law reduces to
# a constant factor on the surface diffusion. A run with the dependence must then match a
# run without it whose surface diffusion is scaled by that factor, computed here from the
# law. Unlike a check that the dependence changes the result, this also catches factors
# mapped to the wrong CADET-Core key.
SURFDIFF_C_SALT = 2.0
# Small enough that surface diffusion still limits uptake; from about 1e-10 on, the outlet
# no longer changes with it.
SURFDIFF_D = 1e-12

SURFACE_DIFFUSION_LAWS = {
    "LIQUID_SALT_EXPONENTIAL": (
        {
            "surface_diffusion_exponent_factor": [0.8],
            "surface_diffusion_exponent_multiplier": [0.6],
        },
        0.8 * np.exp(0.6 * SURFDIFF_C_SALT),
    ),
    "LIQUID_SALT_POWER": (
        {
            "surface_diffusion_power_factor": [1.5],
            "surface_diffusion_power_exponent": [1.2],
        },
        1.5 * SURFDIFF_C_SALT**1.2,
    ),
    "LIQUID_SALT_COLLOIDAL_AFFINITY": (
        {
            "surface_diffusion_logkeq_factor": [0.5],
            "surface_diffusion_logkeq_exponent": [1.5],
            "surface_diffusion_logkeq_constant": [0.2],
            "surface_diffusion_power_factor": [0.7],
            "surface_diffusion_power_exponent": [2.0],
            "surface_diffusion_exponent_factor": [0.3],
            "surface_diffusion_exponent_multiplier": [0.9],
        },
        # Sum of the power and exponential terms, as CADET-Core computes it.
        0.7 * (0.5 * SURFDIFF_C_SALT**1.5 + 0.2) ** 2.0
        + 0.3 * np.exp(0.9 * (0.5 * SURFDIFF_C_SALT**1.5 + 0.2)),
    ),
}


def simulate_protein_outlet(
    surface_diffusion: float,
    dependence: str = "NONE",
    factors: dict | None = None,
) -> np.ndarray:
    """Simulate a protein pulse at constant salt and return the protein outlet trace."""
    component_system = ComponentSystem(["Salt", "Protein"])

    binding_model = Langmuir(component_system, name="langmuir")
    binding_model.bound_states = [0, 1]
    binding_model.is_kinetic = True
    binding_model.adsorption_rate = [0, 2]
    binding_model.desorption_rate = [0, 1]
    binding_model.capacity = [0, 10]

    inlet = Inlet(component_system, name="inlet")
    inlet.flow_rate = 1e-7

    column = GeneralRateModel(component_system, name="column")
    column.binding_model = binding_model
    column.length = 0.05
    column.diameter = 0.01
    column.bed_porosity = 0.37
    column.particle_porosity = 0.5
    column.particle_radius = 5e-5
    column.axial_dispersion = 1e-7
    column.film_diffusion = [1e-5, 1e-5]
    column.pore_diffusion = [1e-10, 1e-11]
    column.surface_diffusion = [surface_diffusion]
    column.surface_diffusion_dependence = dependence
    if factors:
        column.parameters = factors
    column.c = [SURFDIFF_C_SALT, 0]
    column.discretization.ncol = 20
    column.discretization.npar = 5

    outlet = Outlet(component_system, name="outlet")

    flow_sheet = FlowSheet(component_system, name="flow_sheet")
    flow_sheet.add_unit(inlet)
    flow_sheet.add_unit(column)
    flow_sheet.add_unit(outlet)
    flow_sheet.add_connection(inlet, column)
    flow_sheet.add_connection(column, outlet)

    process = Process(flow_sheet, name="process")
    process.cycle_time = 600
    process.add_event("load", "flow_sheet.inlet.c", [SURFDIFF_C_SALT, 1], 0)
    process.add_event("wash", "flow_sheet.inlet.c", [SURFDIFF_C_SALT, 0], 60)

    results = Cadet(install_path).simulate(process)

    return results.solution.outlet.outlet.solution[:, 1]


@pytest.mark.skipif(not found_cadet, reason="Skip if CADET is not installed.")
@pytest.mark.parametrize("dependence", SURFACE_DIFFUSION_LAWS)
def test_surface_diffusion_dependence_reaches_cadet_core(dependence):
    factors, scale = SURFACE_DIFFUSION_LAWS[dependence]

    with_dependence = simulate_protein_outlet(SURFDIFF_D, dependence, factors)
    scaled = simulate_protein_outlet(SURFDIFF_D * scale)
    unscaled = simulate_protein_outlet(SURFDIFF_D)

    # Control: the scale must visibly change the outlet, or the match proves nothing.
    assert not np.allclose(unscaled, scaled, rtol=1e-2, atol=1e-4)
    np.testing.assert_allclose(with_dependence, scaled, rtol=1e-5, atol=1e-8)


@pytest.mark.skipif(not found_cadet, reason="Skip if CADET is not installed.")
def test_unit_config_leaves_unit_parameters_unchanged():
    component_system = ComponentSystem(2)
    unit = LumpedRateModelWithPores(component_system, name="unit")
    discretization_before = set(unit.discretization.parameters)

    Cadet(install_path).get_unit_config(unit)

    # Exporting adds CADET-Core keys (spatial_method, nbound) to the config; they must
    # not reach the unit, which would reject them when its parameters are copied.
    assert set(unit.discretization.parameters) == discretization_before
    copy = LumpedRateModelWithPores(component_system, name="copy")
    copy.parameters = unit.parameters


@pytest.mark.skipif(not found_cadet, reason="Skip if CADET is not installed.")
def test_return_config_leaves_recorder_parameters_unchanged():
    process = create_lwe("LumpedRateModelWithPores")
    unit = process.flow_sheet["LumpedRateModelWithPores"]
    recorder_before = dict(unit.solution_recorder.parameters)

    config = Cadet(install_path).get_process_config(process)
    unit_index = process.flow_sheet.get_unit_index(unit)
    config.input["return"][f"unit_{unit_index:03d}"]["write_solution_bulk"] = (
        not recorder_before["write_solution_bulk"]
    )
    config.input["return"][f"unit_{unit_index:03d}"]["extra_key"] = 1

    assert unit.solution_recorder.parameters == recorder_before


@pytest.mark.skipif(not found_cadet, reason="Skip if CADET is not installed.")
def test_mct_section_dependent_parameters_reach_config():
    process = create_lwe("MCT")
    mct = process.flow_sheet["MCT"]
    n_entries = mct.component_system.n_comp * mct.nchannel
    process.add_event("dispersion_low", "flow_sheet.MCT.axial_dispersion", 1e-7, 0)
    process.add_event("dispersion_high", "flow_sheet.MCT.axial_dispersion", 2e-7, 10)
    process.add_event("forward", "flow_sheet.MCT.flow_direction", 1, 0)
    process.add_event("backward", "flow_sheet.MCT.flow_direction", -1, 10)

    config = Cadet(install_path).get_process_config(process)
    unit_config = config.input.model.unit_001

    section_starts = process.section_times[:-1]
    expected_dispersion = [
        value
        for start in section_starts
        for value in n_entries * [1e-7 if start < 10 else 2e-7]
    ]
    expected_velocity = [1 if start < 10 else -1 for start in section_starts]
    npt.assert_allclose(unit_config.COL_DISPERSION, expected_dispersion)
    npt.assert_equal(unit_config.VELOCITY, expected_velocity)


def build_reaction_sensitivity_test_process() -> Process:
    """Return a process with two liquid and one solid particle reaction."""
    component_system = ComponentSystem(["A", "B"])

    particle_reaction = MassActionLawParticle(component_system)
    particle_reaction.add_liquid_reaction(["A", "B"], [-1, 1], k_fwd=1, k_bwd=1)
    particle_reaction.add_liquid_reaction(["A", "B"], [-1, 1], k_fwd=2, k_bwd=1)
    particle_reaction.add_solid_reaction(["A", "B"], [-1, 1], k_fwd=1, k_bwd=1)

    bulk_reaction = MassActionLaw(component_system)
    bulk_reaction.add_reaction(["A", "B"], [-1, 1], k_fwd=1, k_bwd=1)

    column = LumpedRateModelWithPores(component_system, "column")
    column.particle_reaction_model = particle_reaction
    column.bulk_reaction_model = bulk_reaction

    flow_sheet = FlowSheet(component_system)
    flow_sheet.add_unit(Inlet(component_system, "inlet"))
    flow_sheet.add_unit(column)
    flow_sheet.add_unit(Outlet(component_system, "outlet"))

    return Process(flow_sheet, "reaction_sensitivity")


class TestReactionIndexValidation:
    """Reaction indices are checked against the reaction list the parameter indexes."""

    @pytest.mark.parametrize(
        "parameter, reaction_index",
        [
            ("particle_reaction_model.k_fwd_liquid", 1),
            ("particle_reaction_model.k_fwd_solid", 0),
            ("bulk_reaction_model.k_fwd", 0),
        ],
    )
    def test_valid_index(self, parameter, reaction_index):
        process = build_reaction_sensitivity_test_process()
        process.add_parameter_sensitivity(
            f"column.{parameter}", reaction_indices=reaction_index
        )

    @pytest.mark.parametrize(
        "parameter, reaction_index",
        [
            ("particle_reaction_model.k_fwd_liquid", 2),
            ("particle_reaction_model.k_fwd_solid", 1),
            ("bulk_reaction_model.k_fwd", 1),
        ],
    )
    def test_index_out_of_range(self, parameter, reaction_index):
        process = build_reaction_sensitivity_test_process()
        with pytest.raises(ValueError, match="Reaction index"):
            process.add_parameter_sensitivity(
                f"column.{parameter}", reaction_indices=reaction_index
            )


def build_bound_state_sensitivity_test_process() -> Process:
    """Return a process whose protein has three bound states."""
    component_system = ComponentSystem(["Salt", "A"])

    column = LumpedRateModelWithPores(component_system, "column")
    column.binding_model = MultistateStericMassAction(
        component_system, bound_states=[1, 3]
    )

    flow_sheet = FlowSheet(component_system)
    flow_sheet.add_unit(Inlet(component_system, "inlet"))
    flow_sheet.add_unit(column)
    flow_sheet.add_unit(Outlet(component_system, "outlet"))

    return Process(flow_sheet, "bound_state_sensitivity")


class TestBoundStateIndexValidation:
    """Bound state indices are checked against the component's bound states."""

    @pytest.mark.parametrize(
        "component, bound_state", [("A", 2), ("Salt", 0), (None, 2)]
    )
    def test_valid_index(self, component, bound_state):
        process = build_bound_state_sensitivity_test_process()
        process.add_parameter_sensitivity(
            "column.binding_model.adsorption_rate",
            components=component,
            bound_state_indices=bound_state,
        )

    @pytest.mark.parametrize(
        "component, bound_state", [("A", 3), ("Salt", 1), (None, 3)]
    )
    def test_index_out_of_range(self, component, bound_state):
        process = build_bound_state_sensitivity_test_process()
        with pytest.raises(ValueError, match="Bound state index"):
            process.add_parameter_sensitivity(
                "column.binding_model.adsorption_rate",
                components=component,
                bound_state_indices=bound_state,
            )


if __name__ == "__main__":
    pytest.main([__file__])
