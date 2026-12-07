"""What happens to a value an optimizer proposes, one row per kind of proposal.

Each row runs the proposal through ``OptimizationProblem`` and checks three
things: whether the candidate is evaluated or fails, the value written into
the model, and the point recorded for it (``get_dependent_values``, through
which the optimizer stores its populations).  A recorded point must be the
evaluated one, never the raw proposal, unless the candidate failed.

The steps a proposal passes through are listed in the parameter space guide,
section "From a Proposed Point to a Written Value".
"""

from dataclasses import dataclass, field

import numpy as np
import pytest
from CADETProcess.dataStructure import Float, RangedFloat, Structure
from CADETProcess.optimization import OptimizationProblem


class Model(Structure):
    """Model with an unbounded value and a value with a physical range."""

    value = Float(default=0.0)
    other = Float(default=0.0)
    porosity = RangedFloat(lb=0, ub=1, default=0.5)


FAILED = "failed"


@dataclass
class Row:
    """One kind of proposal and what must happen to it."""

    variable: dict
    proposal: list
    outcome: str  # "evaluated" or FAILED
    written: float | None  # value the model receives; None when not evaluated
    recorded: list
    normalized: bool = False
    dependent: dict | None = field(default=None)
    path: str = "value"


ROWS = {
    "interior": Row(
        variable=dict(lb=0.0, ub=2.0),
        proposal=[1.234], outcome="evaluated", written=1.234, recorded=[1.234],
    ),
    "interior, rounded to significant digits": Row(
        variable=dict(lb=0.0, ub=2.0, significant_digits=2),
        proposal=[1.234], outcome="evaluated", written=1.2, recorded=[1.2],
    ),
    "exactly on a bound": Row(
        variable=dict(lb=0.0, ub=2.0),
        proposal=[2.0], outcome="evaluated", written=2.0, recorded=[2.0],
    ),
    "one ulp over a bound": Row(
        variable=dict(lb=0.0, ub=2.0),
        proposal=[np.nextafter(2.0, 3.0)], outcome="evaluated", written=2.0, recorded=[2.0],
    ),
    "upper bound of a log variable, denormalized": Row(
        # Denormalizing 1.0 gives 10.000000000000002: round-off, clipped.
        variable=dict(lb=1.0, ub=10.0, transform="log"),
        proposal=[1.0], normalized=True,
        outcome="evaluated", written=10.0, recorded=[10.0],
    ),
    "rounding would cross a bound": Row(
        variable=dict(lb=0.5, ub=1.06, significant_digits=2),
        proposal=[1.058], outcome="evaluated", written=1.0, recorded=[1.0],
    ),
    "integer variable, non-whole proposal": Row(
        variable=dict(lb=0, ub=10, parameter_type=int),
        proposal=[3.4], outcome="evaluated", written=3, recorded=[3],
    ),
    "just beyond the round-off margin": Row(
        variable=dict(lb=0.0, ub=2.0),
        proposal=[2.0 + 1e-6], outcome=FAILED, written=None, recorded=[2.0 + 1e-6],
    ),
    "far outside a bound": Row(
        variable=dict(lb=0.0, ub=1.0),
        proposal=[1.5], outcome=FAILED, written=None, recorded=[1.5],
    ),
    "inside the search space, refused by the model": Row(
        # Search range up to 1.2, but the model accepts a porosity up to 1.
        variable=dict(lb=0.2, ub=1.2), path="porosity",
        proposal=[1.1], outcome=FAILED, written=None, recorded=[1.1],
    ),
    "dependent value outside its bounds": Row(
        # d = 2 * x with d in [0, 3]: x = 1.8 is inside, d = 3.6 is not.
        variable=dict(lb=0.0, ub=2.0),
        dependent=dict(lb=0.0, ub=3.0, transform=lambda x: 2 * x),
        proposal=[1.8], outcome=FAILED, written=None, recorded=[1.8, 3.6],
    ),
}


def _problem(row: Row) -> tuple[OptimizationProblem, list]:
    """Problem over one variable whose objective records the written value."""
    problem = OptimizationProblem("preparation", use_diskcache=False)
    problem.add_evaluation_object(Model())
    problem.add_variable("x", parameter_path=row.path, **row.variable)
    if row.dependent is not None:
        dependent = dict(row.dependent)
        transform = dependent.pop("transform")
        problem.add_variable("d", parameter_path="other", **dependent)
        problem.add_variable_dependency("d", ["x"], transform=transform)
    written = []

    def objective(model):
        written.append(getattr(model, row.path))
        return 0.0

    problem.add_objective(objective)
    return problem, written


@pytest.mark.parametrize("row", ROWS.values(), ids=ROWS.keys())
def test_proposed_value(row: Row):
    problem, written = _problem(row)

    f = problem.evaluate_objectives(row.proposal, untransform=row.normalized)

    if row.outcome == FAILED:
        assert f == [np.inf]
        assert written == []
    else:
        assert f == [0.0]
        assert written == [row.written]
    recorded = problem.get_dependent_values(row.proposal, untransform=row.normalized)
    np.testing.assert_array_equal(recorded, row.recorded)


def test_refused_write_does_not_affect_the_next_evaluation():
    """A refusal can leave earlier values of the same candidate written; the
    next candidate writes every value again, so it sees none of them."""
    problem = OptimizationProblem("refusal", use_diskcache=False)
    problem.add_evaluation_object(Model())
    problem.add_variable("v", parameter_path="value", lb=0.0, ub=10.0)
    problem.add_variable("p", parameter_path="porosity", lb=0.2, ub=1.2)
    problem.add_objective(lambda model: model.value + model.porosity)

    assert problem.evaluate_objectives([7.0, 1.1]) == [np.inf]
    assert problem.evaluate_objectives([2.0, 0.5]) == [2.5]
