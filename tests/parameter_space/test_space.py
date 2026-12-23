from dataclasses import dataclass

import numpy as np
import pytest
from CADETProcess.parameter_space import (
    CallableMapper,
    ChoiceParameter,
    LinearConstraint,
    LinearEqualityConstraint,
    ParameterSpace,
    RangedParameter,
    TransformedSpace,
)

# ── fixtures ──────────────────────────────────────────────────────────────────


@dataclass
class Column:
    length: float = 0.1
    diameter: float = 0.01
    ncol: int = 10
    mode: str = "gradient"


@dataclass
class Feed:
    duration: float = 60.0
    concentration: float = 1.0


@pytest.fixture
def column():
    return Column()


@pytest.fixture
def feed():
    return Feed()


@pytest.fixture
def space_with_column(column):
    space = ParameterSpace()
    space.add_case(column)
    return space


# ── cases ─────────────────────────────────────────────────────────────────────


def test_add_case(column):
    space = ParameterSpace()
    space.add_case(column)
    assert column in space.cases


def test_add_duplicate_case_raises(column):
    space = ParameterSpace()
    space.add_case(column)
    with pytest.raises(ValueError, match="already registered"):
        space.add_case(column)


def test_cases_preserve_insertion_order(column, feed):
    space = ParameterSpace()
    space.add_case(column)
    space.add_case(feed)
    assert space.cases == [column, feed]


# ── add_parameter ─────────────────────────────────────────────────────────────


def test_add_parameter_with_path_writes(space_with_column, column):
    p = RangedParameter("length", float, lb=0.0, ub=1.0)
    space_with_column.add_parameter(p, path="length")
    space_with_column.set_values({"length": 0.5})
    assert column.length == pytest.approx(0.5)


def test_add_parameter_no_mapper(space_with_column):
    p = RangedParameter("length", float, lb=0.0, ub=1.0)
    space_with_column.add_parameter(p)  # no path or mapper — valid, no write
    space_with_column.set_values({"length": 0.5})  # should not raise


def test_add_parameter_duplicate_name_raises(space_with_column):
    p1 = RangedParameter("length", float, lb=0.0, ub=1.0)
    p2 = RangedParameter("length", float, lb=0.0, ub=2.0)
    space_with_column.add_parameter(p1, path="length")
    with pytest.raises(ValueError, match="already registered"):
        space_with_column.add_parameter(p2, path="length")


def test_add_parameter_path_and_mapper_raises(space_with_column):
    p = RangedParameter("length", float, lb=0.0, ub=1.0)
    mapper = CallableMapper([object()], fn=lambda o, v: None)
    with pytest.raises(ValueError, match="at most one"):
        space_with_column.add_parameter(p, path="length", mapper=mapper)


def test_add_parameter_targets_without_path_raises(space_with_column, column):
    p = RangedParameter("length", float, lb=0.0, ub=1.0)
    with pytest.raises(ValueError, match="requires 'path'"):
        space_with_column.add_parameter(p, targets=[column])


def test_add_parameter_accepts_unregistered_target(column):
    """An explicit target need not be a case (e.g. a broadcast target)."""
    space = ParameterSpace()
    space.add_case(column)
    unregistered = Column(length=0.99)  # distinct value ensures __eq__ differs
    p = RangedParameter("length", float, lb=0.0, ub=1.0)
    space.add_parameter(p, path="length", targets=[unregistered])
    space.set_values({"length": 0.7})
    assert unregistered.length == 0.7
    assert column.length != 0.7


def test_add_parameter_subset_of_cases(column, feed):
    space = ParameterSpace()
    space.add_case(column)
    space.add_case(feed)
    p = RangedParameter("length", float, lb=0.0, ub=1.0)
    space.add_parameter(p, path="length", targets=[column])
    space.set_values({"length": 0.7})
    assert column.length == pytest.approx(0.7)
    assert feed.duration == pytest.approx(60.0)  # untouched


def test_add_parameter_no_cases_registered_raises():
    space = ParameterSpace()
    p = RangedParameter("length", float, lb=0.0, ub=1.0)
    with pytest.raises(ValueError, match="No cases"):
        space.add_parameter(p, path="length")


def test_add_parameter_with_callable(space_with_column, column):
    calls = []
    p = RangedParameter("length", float, lb=0.0, ub=1.0)
    space_with_column.add_parameter_with_callable(
        p, fn=lambda obj, v: calls.append((obj, v))
    )
    space_with_column.set_values({"length": 0.3})
    assert calls == [(column, 0.3)]


# ── independent / dependent parameters ───────────────────────────────────────


def test_independent_parameters_without_dependencies(space_with_column):
    p = RangedParameter("length", float, lb=0.0, ub=1.0)
    space_with_column.add_parameter(p)
    assert space_with_column.independent_parameters == [p]
    assert space_with_column.dependent_parameters == []


def test_independent_and_dependent_split(space_with_column):
    a = RangedParameter("a", float, lb=0.0, ub=10.0)
    b = RangedParameter("b", float, lb=0.0, ub=10.0)
    c = RangedParameter("c", float, lb=0.0, ub=20.0)
    for p in (a, b, c):
        space_with_column.add_parameter(p)
    space_with_column.add_dependency(c, [a, b], transform=lambda x, y: x + y)
    assert space_with_column.independent_parameters == [a, b]
    assert space_with_column.dependent_parameters == [c]
    assert space_with_column.n_variables == 2


# ── add_dependency ────────────────────────────────────────────────────────────


def test_dependency_resolves_correctly(space_with_column, column):
    a = RangedParameter("a", float, lb=0.0, ub=10.0)
    b = RangedParameter("b", float, lb=0.0, ub=10.0)
    c = RangedParameter("c", float, lb=0.0, ub=20.0)
    space_with_column.add_parameter(a)
    space_with_column.add_parameter(b)
    space_with_column.add_parameter(c, path="length")
    space_with_column.add_dependency(c, [a, b], transform=lambda x, y: x + y)
    space_with_column.set_values({"a": 3.0, "b": 4.0})
    assert column.length == pytest.approx(7.0)


def test_dependency_chain(space_with_column, column):
    a = RangedParameter("a", float, lb=0.0, ub=10.0)
    b = RangedParameter("b", float, lb=0.0, ub=20.0)
    c = RangedParameter("c", float, lb=0.0, ub=20.0)
    for p in (a, b, c):
        space_with_column.add_parameter(p)
    space_with_column.add_parameter(
        RangedParameter("d", float, lb=0.0, ub=40.0), path="length"
    )
    d = space_with_column.parameters[-1]
    space_with_column.add_dependency(b, [a], transform=lambda x: x * 2)
    space_with_column.add_dependency(d, [b], transform=lambda x: x + 1)
    space_with_column.set_values({"a": 3.0, "c": 0.0})
    assert column.length == pytest.approx(7.0)  # b=6, d=7


def test_dependency_cycle_raises(space_with_column):
    a = RangedParameter("a", float, lb=0.0, ub=10.0)
    b = RangedParameter("b", float, lb=0.0, ub=10.0)
    space_with_column.add_parameter(a)
    space_with_column.add_parameter(b)
    space_with_column.add_dependency(b, [a], transform=lambda x: x)
    with pytest.raises(ValueError, match="[Cc]ycle"):
        space_with_column.add_dependency(a, [b], transform=lambda x: x)


def test_rejected_cyclic_dependency_leaves_space_unchanged(space_with_column):
    a = RangedParameter("a", float, lb=0.0, ub=10.0)
    b = RangedParameter("b", float, lb=0.0, ub=10.0)
    space_with_column.add_parameter(a)
    space_with_column.add_parameter(b)
    space_with_column.add_dependency(b, [a], transform=lambda x: x)
    with pytest.raises(ValueError, match="[Cc]ycle"):
        space_with_column.add_dependency(a, [b], transform=lambda x: x)
    assert space_with_column.independent_parameters == [a]
    assert space_with_column.resolve({"a": 2.0}) == {"a": 2.0, "b": 2.0}


def test_duplicate_dependency_raises(space_with_column):
    a = RangedParameter("a", float, lb=0.0, ub=10.0)
    b = RangedParameter("b", float, lb=0.0, ub=10.0)
    space_with_column.add_parameter(a)
    space_with_column.add_parameter(b)
    space_with_column.add_dependency(b, [a], transform=lambda x: x)
    with pytest.raises(ValueError, match="already has a dependency"):
        space_with_column.add_dependency(b, [a], transform=lambda x: x * 2)


def test_dependency_unregistered_parameter_raises(space_with_column):
    a = RangedParameter("a", float, lb=0.0, ub=10.0)
    b = RangedParameter("b", float, lb=0.0, ub=10.0)
    space_with_column.add_parameter(a)
    with pytest.raises(ValueError, match="not registered"):
        space_with_column.add_dependency(b, [a], transform=lambda x: x)


def test_dependency_rejects_unregistered_objects_with_registered_names():
    space = ParameterSpace()
    a = RangedParameter("a", float, lb=0.0, ub=10.0)
    b = RangedParameter("b", float, lb=0.0, ub=10.0)
    space.add_parameter(a)
    space.add_parameter(b)

    for dependent, independent in ((a, b), (b, a)):
        duplicate = RangedParameter(dependent.name, float, lb=0.0, ub=10.0)
        with pytest.raises(ValueError, match="not registered"):
            space.add_dependency(duplicate, [independent], transform=float)
        with pytest.raises(ValueError, match="not registered"):
            space.add_dependency(independent, [duplicate], transform=float)


def test_constraint_rejects_unregistered_object_with_registered_name():
    space = ParameterSpace()
    space.add_parameter(RangedParameter("a", float, lb=0.0, ub=10.0))
    duplicate = RangedParameter("a", float, lb=0.0, ub=10.0)
    with pytest.raises(ValueError, match="not registered"):
        space.add_linear_constraint(LinearConstraint([duplicate], lhs=[1.0], b=5.0))


# ── bounds ────────────────────────────────────────────────────────────────────


def test_lower_upper_bounds(space_with_column):
    space_with_column.add_parameter(RangedParameter("a", float, lb=1.0, ub=5.0))
    space_with_column.add_parameter(RangedParameter("b", float, lb=2.0, ub=8.0))
    np.testing.assert_array_equal(space_with_column.lower_bounds, [1.0, 2.0])
    np.testing.assert_array_equal(space_with_column.upper_bounds, [5.0, 8.0])


@pytest.mark.parametrize("x,kwargs,expected", [
    ([0.5], {}, True),
    ([-0.1], {}, False),
    ([1.1], {}, False),
    ([1.05], {"tol_bounds": 0.1}, True),
], ids=["within", "below", "above", "within_tolerance"])
def test_is_feasible_bounds(space_with_column, x, kwargs, expected):
    space_with_column.add_parameter(RangedParameter("a", float, lb=0.0, ub=1.0))
    assert space_with_column.is_feasible({"a": x[0]}, **kwargs) is expected


def test_is_feasible_after_denormalize(space_with_column):
    space_with_column.add_parameter(
        RangedParameter("a", float, lb=0.0, ub=10.0, normalization="linear")
    )
    ts = TransformedSpace(space_with_column)
    # 0.5 normalized → 5.0 physical, which is within [0, 10]
    assert space_with_column.is_feasible(ts.resolve(ts.denormalize([0.5])))
    # 1.5 normalized → 15.0 physical, which is outside [0, 10]
    assert not space_with_column.is_feasible(ts.resolve(ts.denormalize([1.5])))


# ── set_values ────────────────────────────────────────────────────────────────


def test_set_values_writes_to_object(space_with_column, column):
    space_with_column.add_parameter(
        RangedParameter("length", float, lb=0.0, ub=1.0), path="length"
    )
    space_with_column.set_values({"length": 0.42})
    assert column.length == pytest.approx(0.42)


def test_set_values_normalized_path_composes_through_decode(space_with_column, column):
    space_with_column.add_parameter(
        RangedParameter("length", float, lb=0.0, ub=4.0, normalization="linear"),
        path="length",
    )
    ts = TransformedSpace(space_with_column)
    # 0.5 normalized → 2.0 physical
    space_with_column.set_values(ts.decode(ts.denormalize([0.5])))
    assert column.length == pytest.approx(2.0)


def test_set_values_rejects_vector_pointing_at_decode(space_with_column):
    space_with_column.add_parameter(RangedParameter("a", float, lb=0.0, ub=1.0))
    with pytest.raises(TypeError, match="decode"):
        space_with_column.set_values([0.5])


def test_set_values_is_order_insensitive(space_with_column, column):
    space_with_column.add_parameter(
        RangedParameter("length", float, lb=0.0, ub=1.0), path="length"
    )
    space_with_column.add_parameter(
        RangedParameter("diameter", float, lb=0.0, ub=1.0), path="diameter"
    )
    space_with_column.set_values({"diameter": 0.02, "length": 0.5})
    assert column.length == pytest.approx(0.5)
    assert column.diameter == pytest.approx(0.02)


def test_set_values_unknown_name_raises(space_with_column):
    space_with_column.add_parameter(RangedParameter("a", float, lb=0.0, ub=1.0))
    with pytest.raises(ValueError, match="Unknown parameter names"):
        space_with_column.set_values({"a": 0.5, "porosity": 0.4})


def test_set_values_missing_independent_raises(space_with_column):
    space_with_column.add_parameter(RangedParameter("a", float, lb=0.0, ub=1.0))
    space_with_column.add_parameter(RangedParameter("b", float, lb=0.0, ub=1.0))
    with pytest.raises(ValueError, match="misses independent"):
        space_with_column.set_values({"a": 0.5})


def test_set_values_supplied_dependent_value_raises(space_with_column):
    a = RangedParameter("a", float, lb=0.0, ub=10.0)
    b = RangedParameter("b", float, lb=0.0, ub=10.0)
    space_with_column.add_parameter(a)
    space_with_column.add_parameter(b)
    space_with_column.add_dependency(b, [a], transform=lambda x: x * 0.5)
    with pytest.raises(ValueError, match="dependent"):
        space_with_column.set_values({"a": 4.0, "b": 2.0})


def test_set_values_invalid_dependent_value_writes_nothing(space_with_column, column):
    length = RangedParameter("length", float, lb=0.0, ub=10.0)
    diameter = RangedParameter("diameter", float, lb=0.0, ub=1.0)
    space_with_column.add_parameter(length, path="length")
    space_with_column.add_parameter(diameter, path="diameter")
    space_with_column.add_dependency(diameter, [length], transform=lambda x: x)
    with pytest.raises(ValueError):
        space_with_column.set_values({"length": 5.0})
    assert column.length == 0.1
    assert column.diameter == 0.01


def test_dependency_receives_rounded_value(space_with_column, column):
    a = RangedParameter("a", float, lb=0.0, ub=10.0, significant_digits=2)
    b = RangedParameter("b", float, lb=0.0, ub=100.0)
    space_with_column.add_parameter(a, path="length")
    space_with_column.add_parameter(b, path="diameter")
    space_with_column.add_dependency(b, [a], transform=lambda x: 2 * x)
    space_with_column.set_values({"a": 1.2345})
    assert column.length == 1.2
    assert column.diameter == 2.4


def test_dependency_chain_receives_rounded_dependent_value(space_with_column, column):
    a = RangedParameter("a", float, lb=0.0, ub=10.0)
    b = RangedParameter("b", float, lb=0.0, ub=10.0, significant_digits=2)
    c = RangedParameter("c", float, lb=0.0, ub=100.0)
    for p in (a, b, c):
        space_with_column.add_parameter(p)
    space_with_column.add_dependency(b, [a], transform=lambda x: x / 3)
    space_with_column.add_dependency(c, [b], transform=lambda x: 3 * x)
    resolved = space_with_column.resolve({"a": 1.0})
    assert resolved["b"] == 0.33
    assert resolved["c"] == pytest.approx(0.99)


def test_set_values_writes_categorical_through_mapper(space_with_column, column):
    space_with_column.add_parameter(
        ChoiceParameter("mode", ["gradient", "isocratic"]), path="mode"
    )
    space_with_column.set_values({"mode": "isocratic"})
    assert column.mode == "isocratic"


def test_set_values_invalid_categorical_choice_raises(space_with_column):
    space_with_column.add_parameter(
        ChoiceParameter("mode", ["gradient", "isocratic"]), path="mode"
    )
    with pytest.raises(ValueError, match="must be one of"):
        space_with_column.set_values({"mode": "step"})


def test_set_values_mixed_types_write_together(space_with_column, column):
    space_with_column.add_parameter(
        RangedParameter("length", float, lb=0.0, ub=1.0), path="length"
    )
    space_with_column.add_parameter(
        ChoiceParameter("mode", ["gradient", "isocratic"]), path="mode"
    )
    space_with_column.set_values({"length": 0.25, "mode": "gradient"})
    assert column.length == pytest.approx(0.25)
    assert column.mode == "gradient"


def test_set_values_validate_bounds_raises_on_violation(space_with_column):
    space_with_column.add_parameter(RangedParameter("a", float, lb=0.0, ub=1.0))
    with pytest.raises(ValueError, match="bound"):
        space_with_column.set_values({"a": 1.5}, validate_bounds=True)


def test_set_values_integer_whole_number_float(space_with_column, column):
    space_with_column.add_parameter(
        RangedParameter("ncol", int, lb=1, ub=100), path="ncol"
    )
    space_with_column.set_values({"ncol": 50.0})
    assert column.ncol == 50
    assert type(column.ncol) is int


def test_set_values_integer_not_rounded(space_with_column):
    space_with_column.add_parameter(
        RangedParameter("ncol", int, lb=1, ub=100), path="ncol"
    )
    with pytest.raises(TypeError):
        space_with_column.set_values({"ncol": 50.7})


def test_set_values_validate_catches_derived_out_of_bounds(space_with_column, column):
    a = RangedParameter("a", float, lb=0.0, ub=10.0)
    b = RangedParameter("b", float, lb=0.0, ub=5.0)  # derived, tight bound
    space_with_column.add_parameter(a)
    space_with_column.add_parameter(b, path="length")
    space_with_column.add_dependency(b, [a], transform=lambda x: x * 2)
    with pytest.raises(ValueError, match="outside"):
        space_with_column.set_values({"a": 4.0})  # b = 8.0 > 5.0


# ── resolve ───────────────────────────────────────────────────────────────────


def test_resolve_returns_registration_ordered_full_assignment(space_with_dependent):
    resolved = space_with_dependent.resolve({"a": 4.0})
    assert resolved == {"a": 4.0, "b": 2.0}
    assert list(resolved) == ["a", "b"]


def test_resolve_is_order_insensitive(space_two_vars):
    space, _, _ = space_two_vars
    assert list(space.resolve({"b": 0.7, "a": 0.3})) == ["a", "b"]


def test_resolve_unknown_name_raises(space_with_dependent):
    with pytest.raises(ValueError, match="Unknown parameter names"):
        space_with_dependent.resolve({"a": 4.0, "z": 1.0})


def test_resolve_missing_independent_raises(space_two_vars):
    space, _, _ = space_two_vars
    with pytest.raises(ValueError, match="'b'"):
        space.resolve({"a": 0.5})


def test_resolve_supplied_dependent_value_raises(space_with_dependent):
    with pytest.raises(ValueError, match="dependent"):
        space_with_dependent.resolve({"a": 4.0, "b": 2.0})


def test_resolve_rejects_vector_pointing_at_decode(space_two_vars):
    space, _, _ = space_two_vars
    with pytest.raises(TypeError, match="decode"):
        space.resolve([0.5, 0.5])


def test_resolve_dependency_chain(space_with_column):
    a = RangedParameter("a", float, lb=0.0, ub=10.0)
    b = RangedParameter("b", float, lb=0.0, ub=20.0)
    c = RangedParameter("c", float, lb=0.0, ub=40.0)
    for p in (a, b, c):
        space_with_column.add_parameter(p)
    space_with_column.add_dependency(b, [a], transform=lambda x: x * 2)
    space_with_column.add_dependency(c, [b], transform=lambda x: x + 1)
    assert space_with_column.resolve({"a": 3.0}) == {"a": 3.0, "b": 6.0, "c": 7.0}


# ── prepare ───────────────────────────────────────────────────────────────────


@pytest.fixture
def space_rounded_with_dependent():
    a = RangedParameter("a", float, lb=0.0, ub=10.0, significant_digits=2)
    b = RangedParameter("b", float, lb=0.0, ub=10.0)
    c = RangedParameter("c", float, lb=0.0, ub=10.0)
    space = ParameterSpace()
    for p in (a, b, c):
        space.add_parameter(p)
    space.add_dependency(c, [a], transform=lambda x: 2 * x)
    return space


def test_prepare_returns_rounded_independent_values(space_rounded_with_dependent):
    prepared = space_rounded_with_dependent.prepare({"b": 1.2345, "a": 1.234})
    assert prepared == {"a": 1.2, "b": 1.2345}


def test_prepare_is_idempotent_and_keeps_dependent_values(
    space_rounded_with_dependent,
):
    space = space_rounded_with_dependent
    assignment = {"a": 1.234, "b": 1.0}
    prepared = space.prepare(assignment)
    assert space.prepare(prepared) == prepared
    assert space.resolve(prepared) == space.resolve(assignment)


def test_prepare_rejects_dependent_value_outside_bounds(space_rounded_with_dependent):
    with pytest.raises(ValueError, match="'c'"):
        space_rounded_with_dependent.prepare({"a": 6.0, "b": 1.0})


# ── typed parameter subsets ──────────────────────────────────────────────────


def test_continuous_parameters():
    space = ParameterSpace()
    a = RangedParameter("a", float, lb=0, ub=1)
    b = RangedParameter("b", int, lb=0, ub=10)
    c = ChoiceParameter("c", ["x", "y"])
    space.add_parameter(a)
    space.add_parameter(b)
    space.add_parameter(c)
    assert space.continuous_parameters == [a]


def test_integer_parameters():
    space = ParameterSpace()
    a = RangedParameter("a", float, lb=0, ub=1)
    b = RangedParameter("b", int, lb=0, ub=10)
    space.add_parameter(a)
    space.add_parameter(b)
    assert space.integer_parameters == [b]


def test_categorical_parameters():
    space = ParameterSpace()
    a = RangedParameter("a", float, lb=0, ub=1)
    c = ChoiceParameter("c", ["x", "y"])
    space.add_parameter(a)
    space.add_parameter(c)
    assert space.categorical_parameters == [c]


def test_typed_subsets_exclude_dependent():
    space = ParameterSpace()
    a = RangedParameter("a", float, lb=0, ub=10)
    b = RangedParameter("b", float, lb=0, ub=10)
    space.add_parameter(a)
    space.add_parameter(b)
    space.add_dependency(b, [a], transform=lambda x: x)
    assert space.continuous_parameters == [a]


# ── evaluate_bounds ───────────────────────────────────────────────────────────


@pytest.fixture
def bounded_space(column):
    space = ParameterSpace()
    space.add_case(column)
    space.add_parameter(RangedParameter("a", float, lb=0.0, ub=1.0))
    return space


def test_evaluate_bounds_feasible_all_nonpositive(bounded_space):
    cv = bounded_space.evaluate_bounds({"a": 0.5})
    assert np.all(cv <= 0)


def test_evaluate_bounds_lower_violation(bounded_space):
    cv = bounded_space.evaluate_bounds({"a": -0.2})
    # lb - x = 0 - (-0.2) = 0.2 > 0
    assert cv[0] == pytest.approx(0.2)
    assert cv[1] <= 0  # x - ub = -0.2 - 1.0 < 0


def test_evaluate_bounds_upper_violation(bounded_space):
    cv = bounded_space.evaluate_bounds({"a": 1.2})
    assert cv[0] <= 0  # lb - x = 0 - 1.2 < 0
    # x - ub = 1.2 - 1.0 = 0.2 > 0
    assert cv[1] == pytest.approx(0.2)


def test_evaluate_bounds_includes_dependent_parameters(space_with_dependent):
    # Output is [lb - x, x - ub] over all numeric parameters, registration order.
    cv = space_with_dependent.evaluate_bounds(space_with_dependent.resolve({"a": 4.0}))
    np.testing.assert_allclose(cv, [-4.0, -2.0, -6.0, -3.0])


def test_evaluate_bounds_dependent_violation(column):
    space = ParameterSpace()
    space.add_case(column)
    a = RangedParameter("a", float, lb=0.0, ub=10.0)
    b = RangedParameter("b", float, lb=0.0, ub=3.0)  # tight upper bound
    space.add_parameter(a)
    space.add_parameter(b)
    space.add_dependency(b, [a], transform=lambda x: x * 0.5)
    # a=8.0 → b=4.0 > 3.0; resolve does not reject it, the residual measures it
    cv = space.evaluate_bounds(space.resolve({"a": 8.0}))
    assert cv[3] == pytest.approx(1.0)


def test_evaluate_bounds_rejects_vector(bounded_space):
    with pytest.raises(TypeError, match="named assignment"):
        bounded_space.evaluate_bounds([0.5])


def test_evaluate_bounds_rejects_unresolved_assignment(space_with_dependent):
    with pytest.raises(ValueError, match="misses parameters"):
        space_with_dependent.evaluate_bounds({"a": 4.0})


# ── evaluate_linear_constraints ───────────────────────────────────────────────


@pytest.fixture
def space_with_lincon(column):
    space = ParameterSpace()
    space.add_case(column)
    a = RangedParameter("a", float, lb=0.0, ub=1.0)
    b = RangedParameter("b", float, lb=0.0, ub=1.0)
    space.add_parameter(a)
    space.add_parameter(b)
    # a + b <= 1
    space.add_linear_constraint(LinearConstraint([a, b], lhs=[1.0, 1.0], b=1.0))
    return space


def test_evaluate_linear_constraints_feasible(space_with_lincon):
    # a=0.4, b=0.4 → 0.4 + 0.4 - 1.0 = -0.2 ≤ 0
    cv = space_with_lincon.evaluate_linear_constraints({"a": 0.4, "b": 0.4})
    assert cv == pytest.approx([-0.2])


def test_evaluate_linear_constraints_violated(space_with_lincon):
    # a=0.6, b=0.6 → 0.6 + 0.6 - 1.0 = 0.2 > 0
    cv = space_with_lincon.evaluate_linear_constraints({"a": 0.6, "b": 0.6})
    assert cv == pytest.approx([0.2])


def test_evaluate_linear_constraints_without_constraints(bounded_space):
    cv = bounded_space.evaluate_linear_constraints({"a": 0.5})
    assert cv.shape == (0,)


# ── evaluate_linear_equality_constraints ──────────────────────────────────────


@pytest.fixture
def space_with_lineqcon(column):
    space = ParameterSpace()
    space.add_case(column)
    a = RangedParameter("a", float, lb=0.0, ub=1.0)
    b = RangedParameter("b", float, lb=0.0, ub=1.0)
    space.add_parameter(a)
    space.add_parameter(b)
    # a + b = 1
    space.add_linear_equality_constraint(
        LinearEqualityConstraint([a, b], lhs=[1.0, 1.0], b=1.0)
    )
    return space


def test_evaluate_linear_equality_constraints_satisfied(space_with_lineqcon):
    cv = space_with_lineqcon.evaluate_linear_equality_constraints({"a": 0.3, "b": 0.7})
    assert cv == pytest.approx([0.0])


def test_evaluate_linear_equality_constraints_violated(space_with_lineqcon):
    cv = space_with_lineqcon.evaluate_linear_equality_constraints({"a": 0.3, "b": 0.5})
    # 0.3 + 0.5 - 1.0 = -0.2
    assert cv == pytest.approx([-0.2])


# ── mixed space: categorical, dependent, constraint ───────────────────────────


@pytest.fixture
def mixed_space(column):
    """Numeric, dependent and categorical parameters with a coupled constraint."""
    space = ParameterSpace()
    space.add_case(column)
    length = RangedParameter("length", float, lb=0.1, ub=1.0)
    volume = RangedParameter("volume", float, lb=0.0, ub=0.5)
    n = RangedParameter("n", int, lb=1, ub=10)
    resin = ChoiceParameter("resin", ["A", "B"])
    for p in (length, volume, n, resin):
        space.add_parameter(p)
    space.add_dependency(volume, [length], transform=lambda x: 0.6 * x)
    space.add_linear_constraint(
        LinearConstraint([length, volume], lhs=[1.0, 1.0], b=1.2)
    )
    return space


def test_named_checks_accept_categorical_values(mixed_space):
    full = mixed_space.resolve({"length": 0.5, "n": 3, "resin": "B"})
    np.testing.assert_allclose(
        mixed_space.evaluate_bounds(full), [-0.4, -0.3, -2.0, -0.5, -0.2, -7.0]
    )
    assert mixed_space.evaluate_linear_constraints(full) == pytest.approx([-0.4])
    assert mixed_space.is_feasible(full)


def test_is_feasible_rejects_violated_constraint_on_dependent(mixed_space):
    # length=0.8 → volume=0.48; both within bounds, but 0.8 + 0.48 > 1.2
    full = mixed_space.resolve({"length": 0.8, "n": 3, "resin": "B"})
    assert np.all(mixed_space.evaluate_bounds(full) <= 0)
    assert not mixed_space.is_feasible(full)


def test_is_feasible_rejects_bound_violation(mixed_space):
    full = mixed_space.resolve({"length": 0.5, "n": 11, "resin": "B"})
    assert not mixed_space.is_feasible(full)


def test_is_feasible_bound_tolerance(mixed_space):
    full = mixed_space.resolve({"length": 1.05, "n": 3, "resin": "A"})
    full["volume"] = 0.0  # keep the constraint satisfied; only length is out of bounds
    assert not mixed_space.is_feasible(full)
    assert not mixed_space.is_feasible(full, tol_lincon=0.1)
    assert mixed_space.is_feasible(full, tol_bounds=0.1)


def test_is_feasible_linear_constraint_tolerance(mixed_space):
    # length=0.8 → volume=0.48; 0.8 + 0.48 exceeds 1.2 by 0.08
    full = mixed_space.resolve({"length": 0.8, "n": 3, "resin": "B"})
    assert not mixed_space.is_feasible(full, tol_bounds=0.1)
    assert mixed_space.is_feasible(full, tol_lincon=0.1)


@pytest.mark.parametrize(
    "name, value",
    [("n", 2.5), ("n", True), ("resin", "C"), ("length", "long")],
)
def test_is_feasible_rejects_value_outside_domain(mixed_space, name, value):
    full = mixed_space.resolve({"length": 0.5, "n": 3, "resin": "B"})
    full[name] = value
    assert not mixed_space.is_feasible(full)


def test_is_feasible_equality_tolerance(space_with_lineqcon):
    assert space_with_lineqcon.is_feasible({"a": 0.3, "b": 0.7})
    assert not space_with_lineqcon.is_feasible({"a": 0.3, "b": 0.6})
    assert space_with_lineqcon.is_feasible({"a": 0.3, "b": 0.6}, tol_lineqcon=0.2)


def test_is_feasible_rejects_vector(mixed_space):
    with pytest.raises(TypeError, match="named assignment"):
        mixed_space.is_feasible([0.5, 0.3, 3, "B"])


# ── shared fixtures ──────────────────────────────────────────────────────────


@pytest.fixture
def space_with_dependent(column):
    space = ParameterSpace()
    space.add_case(column)
    a = RangedParameter("a", float, lb=0.0, ub=10.0)
    b = RangedParameter("b", float, lb=0.0, ub=5.0)
    space.add_parameter(a)
    space.add_parameter(b)
    space.add_dependency(b, [a], transform=lambda x: x * 0.5)
    return space


@pytest.fixture
def space_two_vars(column):
    space = ParameterSpace()
    space.add_case(column)
    a = RangedParameter("a", float, lb=0.0, ub=1.0)
    b = RangedParameter("b", float, lb=0.0, ub=1.0)
    space.add_parameter(a)
    space.add_parameter(b)
    return space, a, b


# ── spec ──────────────────────────────────────────────────────────────────────


def _flow_space(flow_ub=1e-5, transform=lambda flow: 2 * flow):
    space = ParameterSpace()
    flow = RangedParameter("flow_rate", lb=1e-6, ub=flow_ub, normalization="log")
    wash = RangedParameter("wash_flow_rate", lb=0.0, ub=1.0)
    resin = ChoiceParameter("resin", valid_values=["Capto S", "SP Sepharose"])
    for parameter in (flow, wash, resin):
        space.add_parameter(parameter)
    space.add_dependency(wash, [flow], transform=transform)
    space.add_linear_constraint(LinearConstraint([flow], lhs=[1.0], b=5e-6))
    return space


def test_spec_holds_domains_dependencies_and_constraints():
    spec = _flow_space().spec()

    assert spec.parameters["0"] == {
        "name": "flow_rate",
        "kind": "ranged",
        "parameter_type": "float",
        "lb": 1e-6,
        "ub": 1e-5,
        "normalization": "log",
    }
    assert spec.parameters["2"].valid_values == ["Capto S", "SP Sepharose"]
    assert spec.dependencies["0"] == {
        "dependent": "wash_flow_rate",
        "independent": ["flow_rate"],
    }
    np.testing.assert_allclose(spec.linear_constraints["0"].lhs, [1.0])
    assert spec.linear_constraints["0"].b == 5e-6


def test_spec_differs_with_bounds():
    assert _flow_space(flow_ub=1e-5).spec() != _flow_space(flow_ub=2e-5).spec()


def test_spec_ignores_dependency_transform():
    """Functions cannot be compared, so only the connected names count."""
    double = _flow_space(transform=lambda flow: 2 * flow).spec()
    triple = _flow_space(transform=lambda flow: 3 * flow).spec()

    assert double.dependencies == triple.dependencies
