"""
Check that a cross-phase reaction conserves mass in CADET-Core.

The ion exchange H+(l) + B+(s) <=> H+(s) + B+(l) runs in a closed system: no film
diffusion for the particle model, and a negligible flow rate for the model without
pores. Binding is linear with zero rates, so only the reaction moves material.
A porosity away from 0.5 exposes a wrong phase ratio between the liquid and the solid
half of the reaction.
"""

import numpy as np
import pytest
from CADETProcess import CADETProcessError
from CADETProcess.processModel import (
    ComponentSystem,
    FlowSheet,
    Inlet,
    Linear,
    LumpedRateModelWithoutPores,
    LumpedRateModelWithPores,
    MassActionLawParticle,
    Outlet,
    Process,
)
from CADETProcess.simulator import Cadet

try:
    simulator = Cadet()
except FileNotFoundError:
    simulator = None

POROSITY = 0.33


def create_closed_exchange(unit_class):
    component_system = ComponentSystem(["H", "B"])

    binding_model = Linear(component_system)
    binding_model.is_kinetic = True
    binding_model.adsorption_rate = [0, 0]
    binding_model.desorption_rate = [0, 0]

    reaction_model = MassActionLawParticle(component_system)
    reaction_model.add_cross_phase_reaction(
        ["H", "B", "H", "B"], [-1, 1, 1, -1], [0, 0, 1, 1], k_fwd=1, k_bwd=1
    )

    inlet = Inlet(component_system, "inlet")
    column = unit_class(component_system, "column")
    column.length = 0.1
    column.diameter = 0.01
    column.axial_dispersion = 1e-7
    column.binding_model = binding_model
    column.particle_reaction_model = reaction_model
    column.q = [0, 1]
    column.solution_recorder.write_solution_solid = True

    if unit_class is LumpedRateModelWithoutPores:
        # Negligible convection keeps the last cell closed during the simulation.
        inlet.flow_rate = 1e-12
        column.total_porosity = POROSITY
        column.c = [1, 0]
        column.solution_recorder.write_solution_bulk = True
    else:
        inlet.flow_rate = 1e-6
        column.bed_porosity = 0.37
        column.particle_porosity = POROSITY
        column.particle_radius = 1e-5
        column.film_diffusion = [0, 0]
        column.c = [0, 0]
        column.cp = [1, 0]
        column.solution_recorder.write_solution_particle = True

    outlet = Outlet(component_system, "outlet")

    flow_sheet = FlowSheet(component_system)
    for unit in (inlet, column, outlet):
        flow_sheet.add_unit(unit)
    flow_sheet.add_connection(inlet, column)
    flow_sheet.add_connection(column, outlet)

    process = Process(flow_sheet, "closed_exchange")
    process.cycle_time = 20

    return process


def simulate_closed_exchange(unit_class):
    results = simulator.simulate(create_closed_exchange(unit_class))
    solution = results.solution.column

    # Last axial cell; each cell is closed, so any cell would do.
    q = solution.solid.solution[:, -1, :]
    if unit_class is LumpedRateModelWithoutPores:
        c = solution.bulk.solution[:, -1, :]
    else:
        c = solution.particle.solution[:, -1, :]

    return c, q


@pytest.mark.skipif(simulator is None, reason="CADET-Core is not installed")
@pytest.mark.parametrize(
    "unit_class", [LumpedRateModelWithPores, LumpedRateModelWithoutPores]
)
def test_cross_phase_reaction_conserves_mass(unit_class):
    c, q = simulate_closed_exchange(unit_class)
    total = POROSITY * c + (1 - POROSITY) * q

    # The reaction must have moved material for the check to mean anything.
    assert abs(q[-1, 1] - q[0, 1]) > 0.1
    # Solver tolerance leaves an error near 1e-6; the unscaled rates lose about 0.17.
    np.testing.assert_allclose(total[-1], total[0], rtol=0, atol=1e-5)


@pytest.mark.skipif(simulator is None, reason="CADET-Core is not installed")
def test_cross_phase_reaction_rejects_mixed_pore_accessibility():
    component_system = ComponentSystem(["H", "B"])

    reaction_model = MassActionLawParticle(component_system)
    reaction_model.add_cross_phase_reaction(
        ["H", "B", "H", "B"], [-1, 1, 1, -1], [0, 0, 1, 1], k_fwd=1, k_bwd=1
    )

    column = LumpedRateModelWithPores(component_system, "column")
    column.particle_porosity = POROSITY
    column.pore_accessibility = [1, 0.5]
    column.particle_reaction_model = reaction_model

    with pytest.raises(CADETProcessError, match="pore accessibility"):
        simulator.get_unit_config(column)


@pytest.mark.skipif(simulator is None, reason="CADET-Core is not installed")
@pytest.mark.parametrize(
    "parameter_path",
    [
        "column.particle_porosity",
        "column.particle_reaction_model.k_fwd_liquid",
        "column.particle_reaction_model.k_bwd_solid",
    ],
)
def test_cross_phase_reaction_rejects_porosity_dependent_sensitivity(parameter_path):
    process = create_closed_exchange(LumpedRateModelWithPores)
    process.add_parameter_sensitivity(parameter_path)

    with pytest.raises(CADETProcessError, match="not supported with cross-phase"):
        simulator.get_process_config(process)
