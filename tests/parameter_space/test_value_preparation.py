"""What happens to a value an optimizer proposes, one row per kind of proposal.

Each row runs the proposal through ``OptimizationProblem`` and checks three
things: whether the candidate is evaluated or fails, the value written into
the model, and the point recorded for it (``get_dependent_values``, through
which the optimizer stores its populations).  A recorded point must be the
evaluated one, never the raw proposal, unless the candidate failed.

The steps a proposal passes through are listed in the parameter space guide,
section "From a Proposed Point to a Written Value".
"""

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
import pytest
from CADETProcess.dataStructure import Float, RangedFloat, Structure
from CADETProcess.optimization import OptimizationProblem


class Model(Structure):
    """Model with an unbounded value and a value with a physical range."""

    value = Float(default=0.0)
    other = Float(default=0.0)
    third = Float(default=0.0)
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
    # Derived variables by name: path, bounds, inputs and transform.
    dependents: dict = field(default_factory=dict)
    path: str = "value"


# Besides evaluate_objectives, every OptimizationProblem method that resolves a
# proposed point through its own resolution helper; the nonlinear-constraint,
# meta-score and callback evaluations share evaluate_objectives' path.
OTHER_ENTRY_POINTS = [
    "get_dependent_values",
    "check_individual",
    "evaluate_bounds",
    "check_bounds",
    "evaluate_linear_constraints",
    "check_linear_constraints",
    "evaluate_linear_equality_constraints",
    "check_linear_equality_constraints",
]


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
        dependents={"d": dict(
            path="other", lb=0.0, ub=3.0, inputs=["x"], transform=lambda x: 2 * x
        )},
        proposal=[1.8], outcome=FAILED, written=None, recorded=[1.8, 3.6],
    ),
    "dependency undefined for a value outside its bounds, deep in a chain": Row(
        # y = x - 1 and z = sqrt(y), both in [0, 2]: x = 0.5 gives y = -0.5,
        # which must neither reach sqrt nor crash recording; z records as NaN.
        variable=dict(lb=0.1, ub=2.0),
        dependents={
            "y": dict(path="other", lb=0.0, ub=2.0, inputs=["x"],
                      transform=lambda x: x - 1.0),
            "z": dict(path="third", lb=0.0, ub=2.0, inputs=["y"],
                      transform=math.sqrt),
        },
        proposal=[0.5], outcome=FAILED, written=None, recorded=[0.5, -0.5, np.nan],
    ),
}


def _problem(row: Row) -> tuple[OptimizationProblem, list]:
    """Problem over one variable whose objective records the written value."""
    problem = OptimizationProblem("preparation", use_diskcache=False)
    problem.add_evaluation_object(Model())
    problem.add_variable("x", parameter_path=row.path, **row.variable)
    for name, dependent in row.dependents.items():
        problem.add_variable(
            name, parameter_path=dependent["path"],
            lb=dependent["lb"], ub=dependent["ub"],
        )
    for name, dependent in row.dependents.items():
        problem.add_variable_dependency(
            name, dependent["inputs"], transform=dependent["transform"]
        )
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


@pytest.mark.parametrize("method", OTHER_ENTRY_POINTS)
@pytest.mark.parametrize("row", ROWS.values(), ids=ROWS.keys())
def test_proposed_value_through_every_entry_point(row: Row, method: str):
    """Every method that resolves a proposal accepts every kind of proposal."""
    problem, _ = _problem(row)
    x = problem.untransform(row.proposal) if row.normalized else row.proposal
    getattr(problem, method)(x)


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


# ── Outcome contract over many proposals ─────────────────────────────────────
#
# The table above fixes what happens to each kind of proposal.  The test below
# does not predict outcomes; it checks, for many proposals per setup, the rule
# every outcome must satisfy: a candidate is either evaluated with every value
# written inside its bounds, or fails as a candidate with nothing written.  No
# dependency transform ever receives a value outside its bounds, and a
# proposal whose values all lie clearly inside the bounds is evaluated.


class Fields(Structure):
    """Model with unbounded fields and a field with a physical range."""

    a = Float(default=0.0)
    b = Float(default=0.0)
    c = Float(default=0.0)
    porosity = RangedFloat(lb=0, ub=1, default=0.5)


MODEL_LIMITS = {"porosity": (0.0, 1.0)}


@dataclass
class Setup:
    """Variables (name: ``add_variable`` keywords) and their dependencies."""

    variables: dict
    dependencies: dict = field(default_factory=dict)  # name: (inputs, transform)
    normalized: bool = False


SETUPS = {
    "plain": Setup(variables={"x": dict(parameter_path="a", lb=0.0, ub=2.0)}),
    "log, normalized": Setup(
        variables={"x": dict(parameter_path="a", lb=1.0, ub=10.0, normalization="log")},
        normalized=True,
    ),
    "significant digits": Setup(
        variables={
            "x": dict(parameter_path="a", lb=0.5, ub=1.06, significant_digits=2)
        },
    ),
    "integer": Setup(
        variables={"x": dict(parameter_path="a", lb=0, ub=10, parameter_type=int)},
    ),
    "search range wider than the model's": Setup(
        variables={"x": dict(parameter_path="porosity", lb=0.2, ub=1.2)},
    ),
    "dependency undefined outside the bounds": Setup(
        variables={
            "x": dict(parameter_path="a", lb=1.0, ub=3.0),
            "y": dict(parameter_path="b", lb=0.0, ub=1.0),
        },
        dependencies={"y": (["x"], lambda x: math.sqrt(x - 1.0))},
    ),
    "two-level chain": Setup(
        variables={
            "x": dict(parameter_path="a", lb=0.1, ub=2.0),
            "y": dict(parameter_path="b", lb=0.0, ub=2.0),
            "z": dict(parameter_path="c", lb=0.0, ub=2.0),
        },
        dependencies={
            "y": (["x"], lambda x: x - 1.0),
            "z": (["y"], math.sqrt),
        },
    ),
    "dependency with two inputs": Setup(
        variables={
            "x": dict(parameter_path="a", lb=0.0, ub=1.0),
            "w": dict(parameter_path="b", lb=0.0, ub=1.0),
            "y": dict(parameter_path="c", lb=0.0, ub=1.5),
        },
        dependencies={"y": (["x", "w"], lambda x, w: math.sqrt(x) + math.sqrt(w))},
    ),
}

N_RANDOM = 200
CLEARLY_INSIDE = 1e-6  # relative to the bound range


def _independent(setup: Setup) -> list[str]:
    return [n for n in setup.variables if n not in setup.dependencies]


def _levels(setup: Setup) -> dict[str, int]:
    """Dependency level per variable: 0 for independent, 1 + deepest input."""
    levels = {name: 0 for name in _independent(setup)}
    while len(levels) < len(setup.variables):
        for name, (inputs, _) in setup.dependencies.items():
            if name not in levels and all(i in levels for i in inputs):
                levels[name] = 1 + max(levels[i] for i in inputs)
    return levels


def _proposals(setup: Setup, rng: np.random.Generator) -> list[tuple]:
    """Every combination of edge values, then seeded random proposals."""
    per_variable = []
    for name in _independent(setup):
        kwargs = setup.variables[name]
        lb, ub = (0.0, 1.0) if setup.normalized else (kwargs["lb"], kwargs["ub"])
        span = ub - lb
        per_variable.append([
            lb, ub,
            np.nextafter(lb, -np.inf), np.nextafter(ub, np.inf),
            lb - 0.5e-9 * span, ub + 0.5e-9 * span,  # within the round-off margin
            lb - 2e-9 * span, ub + 2e-9 * span,  # just beyond it
            lb - 0.5 * span, ub + 0.5 * span,
            lb + 0.5 * span,
        ])
    edges = list(itertools.product(*per_variable))
    low = np.array([p[-3] for p in per_variable])
    high = np.array([p[-2] for p in per_variable])
    random = [tuple(row) for row in rng.uniform(low, high, (N_RANDOM, len(low)))]
    return list(dict.fromkeys(edges + random))


def _physical(setup: Setup, name: str, value: float) -> float:
    """Proposed value in physical units, computed without the code under test."""
    if not setup.normalized:
        return value
    kwargs = setup.variables[name]
    assert kwargs.get("normalization") == "log"
    return kwargs["lb"] * (kwargs["ub"] / kwargs["lb"]) ** value


def _clearly_inside(setup: Setup, proposal: tuple) -> bool:
    """Whether every value, derived ones included, lies clearly inside its bounds."""

    def inside(name: str, value: float) -> bool:
        kwargs = setup.variables[name]
        lb, ub = MODEL_LIMITS.get(kwargs["parameter_path"], (-np.inf, np.inf))
        lb, ub = max(lb, kwargs["lb"]), min(ub, kwargs["ub"])
        margin = CLEARLY_INSIDE * (ub - lb)
        return lb + margin < value < ub - margin

    values = {
        name: _physical(setup, name, value)
        for name, value in zip(_independent(setup), proposal)
    }
    if not all(inside(n, v) for n, v in values.items()):
        return False
    levels = _levels(setup)
    for name in sorted(setup.dependencies, key=levels.get):
        inputs, transform = setup.dependencies[name]
        values[name] = transform(*(values[i] for i in inputs))
        if not inside(name, values[name]):
            return False
    return True


def _contract_problem(setup: Setup) -> tuple[OptimizationProblem, dict, list]:
    """Problem whose objective logs writes and whose transforms log bad inputs."""
    problem = OptimizationProblem("contract", use_diskcache=False)
    problem.add_evaluation_object(Fields())
    for name, kwargs in setup.variables.items():
        problem.add_variable(name, **kwargs)

    levels = _levels(setup)
    bad_inputs = []

    def guarded(name, inputs, transform):
        def wrapper(*values):
            for i, v in zip(inputs, values):
                lb, ub = setup.variables[i]["lb"], setup.variables[i]["ub"]
                if not lb <= v <= ub:
                    bad_inputs.append(
                        f"level-{levels[name]} transform for {name!r} received "
                        f"{i}={v!r} outside [{lb}, {ub}]"
                    )
            return transform(*values)

        return wrapper

    for name, (inputs, transform) in setup.dependencies.items():
        problem.add_variable_dependency(
            name, inputs, transform=guarded(name, inputs, transform)
        )

    written = {}

    def objective(model):
        for kwargs in setup.variables.values():
            path = kwargs["parameter_path"]
            written[path] = getattr(model, path)
        return 0.0

    problem.add_objective(objective)
    return problem, written, bad_inputs


def _violations(setup: Setup, proposal: tuple) -> tuple[str, list[str]]:
    """Run one proposal; return its outcome and every broken rule."""
    problem, written, bad_inputs = _contract_problem(setup)
    raised = []
    for method in OTHER_ENTRY_POINTS:
        x = list(proposal)
        if setup.normalized:
            x = problem.untransform(x)
        try:
            getattr(problem, method)(x)
        except Exception as exc:
            raised.append(f"{method} raised {type(exc).__name__}: {exc}")
    try:
        f = problem.evaluate_objectives(list(proposal), untransform=setup.normalized)
    except Exception as exc:
        return "raised", [*bad_inputs, *raised, f"raised {type(exc).__name__}: {exc}"]

    broken = []
    if f == [np.inf]:
        if written:
            broken.append(f"failed candidate wrote {written}")
        if _clearly_inside(setup, proposal):
            broken.append("failed although every value is clearly inside its bounds")
        # Optimizers record failed candidates too; recording must not raise.
        try:
            problem.get_dependent_values(list(proposal), untransform=setup.normalized)
        except Exception as exc:
            broken.append(f"recording raised {type(exc).__name__}: {exc}")
        return "failed", [*bad_inputs, *raised, *broken]
    if f != [0.0]:
        return "other", [*bad_inputs, *raised, *broken, f"objective returned {f}"]

    for name, kwargs in setup.variables.items():
        path = kwargs["parameter_path"]
        value = written[path]
        lb, ub = MODEL_LIMITS.get(path, (-np.inf, np.inf))
        lb, ub = max(lb, kwargs["lb"]), min(ub, kwargs["ub"])
        if not lb <= value <= ub:
            broken.append(f"wrote {path}={value!r} for {name!r} outside [{lb}, {ub}]")
    recorded = problem.get_dependent_values(
        list(proposal), untransform=setup.normalized
    )
    expected = [written[kw["parameter_path"]] for kw in setup.variables.values()]
    if not np.array_equal(recorded, expected):
        broken.append(f"recorded {list(recorded)}, wrote {expected}")
    return "evaluated", [*bad_inputs, *raised, *broken]


@pytest.mark.parametrize("setup", SETUPS.values(), ids=SETUPS.keys())
def test_every_proposal_is_evaluated_inside_the_bounds_or_fails(setup: Setup):
    rng = np.random.default_rng(20261211)
    outcomes = []
    failures = []
    for proposal in _proposals(setup, rng):
        outcome, broken = _violations(setup, proposal)
        outcomes.append(outcome)
        failures += [f"proposal {list(proposal)}: {msg}" for msg in broken]

    assert not failures, (
        f"{len(failures)} broken rule(s), first ten:\n" + "\n".join(failures[:10])
    )
    # Guard against a vacuous pass: both outcomes occur in every setup.
    assert "evaluated" in outcomes
    assert "failed" in outcomes
