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
    ([1.05], {"tol": 0.1}, True),
], ids=["within", "below", "above", "within_tolerance"])
def test_check_bounds(space_with_column, x, kwargs, expected):
    space_with_column.add_parameter(RangedParameter("a", float, lb=0.0, ub=1.0))
    assert space_with_column.check_bounds(x, **kwargs) is expected


def test_check_bounds_wrong_length_raises(space_with_column):
    space_with_column.add_parameter(RangedParameter("a", float, lb=0.0, ub=1.0))
    with pytest.raises(ValueError, match="Expected 1"):
        space_with_column.check_bounds([0.5, 0.5])


def test_check_bounds_normalized(space_with_column):
    space_with_column.add_parameter(
        RangedParameter("a", float, lb=0.0, ub=10.0, normalization="linear")
    )
    ts = TransformedSpace(space_with_column)
    # 0.5 normalized → 5.0 physical, which is within [0, 10]
    assert ts.check_bounds([0.5]) is True
    # 1.5 normalized → 15.0 physical, which is outside [0, 10]
    assert ts.check_bounds([1.5]) is False


# ── normalization ─────────────────────────────────────────────────────────────


def test_normalize_denormalize_roundtrip(space_with_column):
    space_with_column.add_parameter(
        RangedParameter("a", float, lb=0.0, ub=10.0, normalization="linear")
    )
    x = np.array([3.0])
    np.testing.assert_allclose(space_with_column.denormalize(space_with_column.normalize(x)), x)


def test_normalize_choice_parameter_unchanged(column):
    space = ParameterSpace()
    space.add_case(column)
    space.add_parameter(ChoiceParameter("mode", ["a", "b"]))
    x = np.array([0.0])
    np.testing.assert_array_equal(space.normalize(x), x)


def test_normalize_integer_parameter_unchanged(column):
    space = ParameterSpace()
    space.add_case(column)
    space.add_parameter(
        RangedParameter("n", int, lb=1, ub=100, normalization="linear")
    )
    x = np.array([50.0])
    np.testing.assert_array_equal(space.normalize(x), x)
    np.testing.assert_array_equal(space.denormalize(x), x)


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
    ts = space_with_column.transformed_space
    # 0.5 normalized → 2.0 physical
    space_with_column.set_values(ts.decode(space_with_column.denormalize([0.5])))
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
    cv = bounded_space.evaluate_bounds([0.5])
    assert np.all(cv <= 0)


def test_evaluate_bounds_lower_violation(bounded_space):
    cv = bounded_space.evaluate_bounds([-0.2])
    # lb - x = 0 - (-0.2) = 0.2 > 0
    assert cv[0] == pytest.approx(0.2)
    assert cv[1] <= 0  # x - ub = -0.2 - 1.0 < 0


def test_evaluate_bounds_upper_violation(bounded_space):
    cv = bounded_space.evaluate_bounds([1.2])
    assert cv[0] <= 0  # lb - x = 0 - 1.2 < 0
    # x - ub = 1.2 - 1.0 = 0.2 > 0
    assert cv[1] == pytest.approx(0.2)


def test_evaluate_bounds_includes_dependent_variables(space_with_column, column):
    # evaluate_bounds expects a full vector (independent + dependent);
    # the output shape is 2 * n_parameters, one pair per parameter.
    a = RangedParameter("a", float, lb=0.0, ub=10.0)
    b = RangedParameter("b", float, lb=0.0, ub=5.0)
    space_with_column.add_parameter(a)
    space_with_column.add_parameter(b)
    space_with_column.add_dependency(b, [a], transform=lambda x: x * 0.5)
    # Full resolved vector: a=4.0, b=2.0 — both within bounds
    cv = space_with_column.evaluate_bounds([4.0, 2.0])
    assert cv.shape == (4,)  # 2 * n_parameters
    assert np.all(cv <= 0)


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
    cv = space_with_lincon.evaluate_linear_constraints([0.4, 0.4])
    assert np.all(cv <= 0)


def test_evaluate_linear_constraints_violated(space_with_lincon):
    # a=0.6, b=0.6 → 0.6 + 0.6 - 1.0 = 0.2 > 0
    cv = space_with_lincon.evaluate_linear_constraints([0.6, 0.6])
    assert cv[0] == pytest.approx(0.2)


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
    cv = space_with_lineqcon.evaluate_linear_equality_constraints([0.3, 0.7])
    assert cv == pytest.approx([0.0])


def test_evaluate_linear_equality_constraints_violated(space_with_lineqcon):
    cv = space_with_lineqcon.evaluate_linear_equality_constraints([0.3, 0.5])
    # 0.3 + 0.5 - 1.0 = -0.2
    assert cv == pytest.approx([-0.2])


# ── evaluate_bounds: resolve_dependencies ────────────────────────────────────


def test_evaluate_bounds_resolve_dependencies_feasible(space_with_dependent):
    # Independent x=4.0 → b=2.0; both within [0,10] and [0,5]
    cv = space_with_dependent.evaluate_bounds([4.0], resolve_dependencies=True)
    assert np.all(cv <= 0)


def test_evaluate_bounds_resolve_dependencies_large_independent_feasible(space_with_dependent):
    # x=9.0 → b=4.5, within [0,5]; a=9.0 within [0,10]: no violation
    cv = space_with_dependent.evaluate_bounds([9.0], resolve_dependencies=True)
    assert np.all(cv <= 0)


def test_evaluate_bounds_resolve_dependencies_dependent_violation(space_with_dependent):
    # Build a space where the derived value violates its own bound.
    from dataclasses import dataclass

    @dataclass
    class Obj:
        val: float = 0.0

    obj = Obj()
    space = ParameterSpace()
    space.add_case(obj)
    a = RangedParameter("a", float, lb=0.0, ub=10.0)
    b = RangedParameter("b", float, lb=0.0, ub=3.0)  # tight upper bound
    space.add_parameter(a)
    space.add_parameter(b)
    space.add_dependency(b, [a], transform=lambda x: x * 0.5)
    # x=8.0 → b=4.0 > 3.0 → violation
    cv = space.evaluate_bounds([8.0], resolve_dependencies=True)
    assert any(cv > 0)


# ── evaluate_linear_constraints: resolve_dependencies ────────────────────────


def test_evaluate_linear_constraints_resolve_dependencies_feasible(space_with_lincon):
    # [0.4, 0.4]: independent-only; space expands and checks a+b <= 1 → 0.4+0.4-1 = -0.2
    cv = space_with_lincon.evaluate_linear_constraints([0.4, 0.4], resolve_dependencies=True)
    assert np.all(cv <= 0)


def test_evaluate_linear_constraints_resolve_dependencies_violated(space_with_lincon):
    cv = space_with_lincon.evaluate_linear_constraints([0.6, 0.6], resolve_dependencies=True)
    assert cv[0] == pytest.approx(0.2)


# ── evaluate_linear_equality_constraints: resolve_dependencies ────────────────


def test_evaluate_linear_equality_constraints_resolve_dependencies_satisfied(space_with_lineqcon):
    cv = space_with_lineqcon.evaluate_linear_equality_constraints(
        [0.3, 0.7], resolve_dependencies=True
    )
    assert cv == pytest.approx([0.0])


def test_evaluate_linear_equality_constraints_resolve_dependencies_violated(space_with_lineqcon):
    cv = space_with_lineqcon.evaluate_linear_equality_constraints(
        [0.3, 0.5], resolve_dependencies=True
    )
    assert cv == pytest.approx([-0.2])


# ── get_dependent_values ──────────────────────────────────────────────────────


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


def test_get_dependent_values_shape(space_with_dependent):
    x_full = space_with_dependent.get_dependent_values([4.0])
    assert x_full.shape == (2,)


def test_get_dependent_values_resolves_correctly(space_with_dependent):
    x_full = space_with_dependent.get_dependent_values([4.0])
    np.testing.assert_allclose(x_full, [4.0, 2.0])


def test_get_dependent_values_wrong_length_raises(space_with_dependent):
    with pytest.raises(ValueError):
        space_with_dependent.get_dependent_values([1.0, 2.0])


# ── check_bounds with resolve_dependencies ────────────────────────────────────


def test_check_bounds_resolve_dependencies(space_with_dependent):
    # Independent x=4.0 → b=2.0; both within bounds
    assert space_with_dependent.check_bounds([4.0], resolve_dependencies=True) is True


def test_check_bounds_resolve_dependencies_large_independent_feasible(space_with_dependent):
    # x=8.0 → b=4.0, within [0,5]; a=8.0 within [0,10]: still valid
    assert space_with_dependent.check_bounds([8.0], resolve_dependencies=True) is True


def test_check_bounds_full_vector_directly(space_with_dependent):
    assert space_with_dependent.check_bounds([4.0, 2.0]) is True
    assert space_with_dependent.check_bounds([4.0, 6.0]) is False  # b > 5.0


# ── validate_x ───────────────────────────────────────────────────────────────


@pytest.fixture
def space_two_vars(column):
    space = ParameterSpace()
    space.add_case(column)
    a = RangedParameter("a", float, lb=0.0, ub=1.0)
    b = RangedParameter("b", float, lb=0.0, ub=1.0)
    space.add_parameter(a)
    space.add_parameter(b)
    return space, a, b


def test_validate_x_valid(space_two_vars):
    space, _, _ = space_two_vars
    assert space.validate_x([0.5, 0.5]) is True


def test_validate_x_bounds_violation_warns_and_returns_false(space_two_vars):
    space, _, _ = space_two_vars
    with pytest.warns(UserWarning, match="bounds"):
        result = space.validate_x([1.5, 0.5])
    assert result is False


def test_validate_x_linear_inequality_violation(space_two_vars):
    space, a, b = space_two_vars
    space.add_linear_constraint(LinearConstraint([a, b], lhs=[1.0, 1.0], b=1.0))
    with pytest.warns(UserWarning, match="inequality"):
        result = space.validate_x([0.6, 0.6])
    assert result is False


def test_validate_x_linear_equality_violation(space_two_vars):
    space, a, b = space_two_vars
    space.add_linear_equality_constraint(
        LinearEqualityConstraint([a, b], lhs=[1.0, 1.0], b=1.0)
    )
    with pytest.warns(UserWarning, match="equality"):
        result = space.validate_x([0.3, 0.5])
    assert result is False


def test_validate_x_population_returns_bool_array(space_two_vars):
    space, _, _ = space_two_vars
    x = np.array([[0.5, 0.5], [1.5, 0.5]])
    with pytest.warns(UserWarning):
        result = space.validate_x(x)
    assert result.dtype == bool
    assert result[0] is np.bool_(True)
    assert result[1] is np.bool_(False)


def test_validate_x_resolve_dependencies(space_with_dependent):
    # Independent x=4.0 → b=2.0; both within bounds: valid
    assert space_with_dependent.validate_x([4.0], resolve_dependencies=True) is True
