from dataclasses import dataclass

import numpy as np
import pytest
from CADETProcess.parameter_space import (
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


@pytest.fixture
def column():
    return Column()


def _linear_space(column):
    space = ParameterSpace()
    space.add_case(column)
    space.add_parameter(
        RangedParameter("length", float, lb=0.0, ub=10.0, normalization="linear"),
        path="length",
    )
    return space


def _two_param_space(column):
    space = ParameterSpace()
    space.add_case(column)
    space.add_parameter(
        RangedParameter("length", float, lb=0.0, ub=10.0, normalization="linear"),
        path="length",
    )
    space.add_parameter(
        RangedParameter("diameter", float, lb=0.0, ub=1.0, normalization="linear"),
        path="diameter",
    )
    return space


# ── bounds ────────────────────────────────────────────────────────────────────


def test_lower_bounds_normalized(column):
    ts = TransformedSpace(_linear_space(column))
    np.testing.assert_array_equal(ts.lower_bounds, [0.0])


def test_upper_bounds_normalized(column):
    ts = TransformedSpace(_linear_space(column))
    np.testing.assert_array_equal(ts.upper_bounds, [1.0])


def test_bounds_unnormalized_parameter(column):
    space = ParameterSpace()
    space.add_case(column)
    space.add_parameter(RangedParameter("length", float, lb=2.0, ub=8.0), path="length")
    ts = TransformedSpace(space)
    np.testing.assert_array_equal(ts.lower_bounds, [2.0])
    np.testing.assert_array_equal(ts.upper_bounds, [8.0])


def test_bounds_two_params(column):
    ts = TransformedSpace(_two_param_space(column))
    np.testing.assert_array_equal(ts.lower_bounds, [0.0, 0.0])
    np.testing.assert_array_equal(ts.upper_bounds, [1.0, 1.0])


# ── normalized write composition ──────────────────────────────────────────────
# TransformedSpace has no write method; the normalized path composes explicitly.


def _write_normalized(space, x_norm):
    ts = TransformedSpace(space)
    space.set_values(ts.decode(ts.denormalize(x_norm)))


def test_normalized_write_denormalizes(column):
    space = _linear_space(column)
    _write_normalized(space, [0.5])
    assert column.length == pytest.approx(5.0)


def test_normalized_write_zero_maps_to_lb(column):
    space = _linear_space(column)
    _write_normalized(space, [0.0])
    assert column.length == pytest.approx(0.0)


def test_normalized_write_one_maps_to_ub(column):
    space = _linear_space(column)
    _write_normalized(space, [1.0])
    assert column.length == pytest.approx(10.0)


def test_transformed_space_has_no_write_method(column):
    ts = TransformedSpace(_linear_space(column))
    assert not hasattr(ts, "set_values")


# ── normalize / denormalize / resolve ─────────────────────────────────────────


def test_normalize_roundtrip(column):
    ts = TransformedSpace(_linear_space(column))
    np.testing.assert_allclose(ts.normalize([5.0]), [0.5])
    np.testing.assert_allclose(ts.denormalize([0.5]), [5.0])


@pytest.mark.parametrize("x_norm, inside", [(0.5, True), (-0.1, False), (1.1, False)])
def test_out_of_bounds_candidate_is_measured_not_rejected(column, x_norm, inside):
    # An optimizer step beyond the bounds denormalizes and resolves; the
    # violation is reported by the parameter space instead of raising.
    space = _linear_space(column)
    ts = TransformedSpace(space)
    full = ts.resolve(ts.denormalize([x_norm]))
    assert full["length"] == pytest.approx(10.0 * x_norm)
    assert space.is_feasible(full) is inside


def test_numeric_layout_skips_categorical_and_dependent(column):
    space = ParameterSpace()
    space.add_case(column)
    length = RangedParameter("length", float, lb=0.0, ub=10.0, normalization="linear")
    volume = RangedParameter("volume", float, lb=0.0, ub=10.0)
    n = RangedParameter("n", int, lb=1, ub=5)
    resin = ChoiceParameter("resin", ["A", "B"])
    for p in (length, volume, n, resin):
        space.add_parameter(p)
    space.add_dependency(volume, [length], transform=lambda x: 0.5 * x)
    space.add_linear_constraint(LinearConstraint([length, n], lhs=[1.0, 1.0], b=8.0))
    ts = TransformedSpace(space)

    np.testing.assert_allclose(ts.lower_bounds, [0.0, 1.0])
    np.testing.assert_allclose(ts.upper_bounds, [1.0, 5.0])
    assert ts.n_variables == 2
    assert ts.A.shape == (1, ts.n_variables)
    np.testing.assert_allclose(ts.normalize([5.0, 3]), [0.5, 3])
    assert ts.resolve([5.0, 3], categorical_values={"resin": "B"}) == {
        "length": 5.0, "volume": 2.5, "n": 3, "resin": "B",
    }


def test_transformed_space_has_no_checks(column):
    ts = TransformedSpace(_linear_space(column))
    for name in ("check_bounds", "validate_x", "get_dependent_values"):
        assert not hasattr(ts, name)


# ── no constraints → empty matrices ──────────────────────────────────────────


def test_no_constraints_returns_empty(column):
    ts = TransformedSpace(_linear_space(column))
    assert ts.A.shape == (0, 1)
    assert ts.b.shape == (0,)
    assert ts.A_eq.shape == (0, 1)
    assert ts.b_eq.shape == (0,)


# ── linear constraint transformation ─────────────────────────────────────────


def test_inequality_constraint_single_param(column):
    # x_phys <= 6  with lb=0, ub=10, span=10
    # → x_norm * 10 <= 6  → A=[10], b=[6]
    space = _linear_space(column)
    p = space.independent_parameters[0]
    space.add_linear_constraint(LinearConstraint([p], lhs=[1.0], b=6.0))
    ts = TransformedSpace(space)
    np.testing.assert_allclose(ts.A, [[10.0]])
    np.testing.assert_allclose(ts.b, [6.0])


def test_inequality_constraint_two_params(column):
    # p1 + p2 <= 8 with p1 in [0,10], p2 in [0,1]
    # → 10*x1 + 0*x1_adj + 1*x2 + 0*x2_adj <= 8 - 0 - 0
    # → A = [10, 1], b = [8]
    space = _two_param_space(column)
    p1, p2 = space.independent_parameters
    space.add_linear_constraint(LinearConstraint([p1, p2], lhs=[1.0, 1.0], b=8.0))
    ts = TransformedSpace(space)
    np.testing.assert_allclose(ts.A, [[10.0, 1.0]])
    np.testing.assert_allclose(ts.b, [8.0])


def test_inequality_constraint_nonzero_lb():
    # lb=2, ub=8, span=6; constraint: x_phys <= 5
    # → 6*x_norm + 2 <= 5 → 6*x_norm <= 3 → A=[6], b=[3]
    col = Column()
    space = ParameterSpace()
    space.add_case(col)
    space.add_parameter(
        RangedParameter("length", float, lb=2.0, ub=8.0, normalization="linear"),
        path="length",
    )
    p = space.independent_parameters[0]
    space.add_linear_constraint(LinearConstraint([p], lhs=[1.0], b=5.0))
    ts = TransformedSpace(space)
    np.testing.assert_allclose(ts.A, [[6.0]])
    np.testing.assert_allclose(ts.b, [3.0])


def test_equality_constraint_transformation(column):
    # p1 = 5.0  with lb=0, ub=10
    # → 10*x_norm = 5 → A_eq=[10], b_eq=[5]
    space = _linear_space(column)
    p = space.independent_parameters[0]
    space.add_linear_equality_constraint(
        LinearEqualityConstraint([p], lhs=[1.0], b=5.0)
    )
    ts = TransformedSpace(space)
    np.testing.assert_allclose(ts.A_eq, [[10.0]])
    np.testing.assert_allclose(ts.b_eq, [5.0])


def test_nonlinear_normalizer_raises(column):
    space = ParameterSpace()
    space.add_case(column)
    space.add_parameter(
        RangedParameter("length", float, lb=1.0, ub=100.0, normalization="log"),
        path="length",
    )
    p = space.independent_parameters[0]
    space.add_linear_constraint(LinearConstraint([p], lhs=[1.0], b=50.0))
    ts = TransformedSpace(space)
    with pytest.raises(ValueError, match="non-affine normalizer"):
        _ = ts.A


# ── roundtrip ─────────────────────────────────────────────────────────────────


def test_normalized_write_roundtrip(column):
    space = _two_param_space(column)
    _write_normalized(space, [0.3, 0.7])
    assert column.length == pytest.approx(3.0)
    assert column.diameter == pytest.approx(0.7)


# ── encode / decode ───────────────────────────────────────────────────────────


def _mixed_type_space(column):
    """Numeric, integer, and categorical parameters in registration order."""
    space = _two_param_space(column)
    space.add_parameter(ChoiceParameter("resin", valid_values=["A", "B"]))
    space.add_parameter(RangedParameter("n_plates", int, lb=1, ub=100))
    return space


def _dependent_space(column):
    space = _two_param_space(column)
    length, diameter = space.independent_parameters
    space.add_dependency(diameter, [length], lambda le: le / 10.0)
    return space


def test_encode_decode_roundtrip_numeric(column):
    ts = TransformedSpace(_two_param_space(column))
    assignment = {"length": 3.0, "diameter": 0.7}
    np.testing.assert_array_equal(ts.encode(assignment), [3.0, 0.7])
    assert ts.decode(ts.encode(assignment)) == assignment


def test_encode_orders_by_registration(column):
    ts = TransformedSpace(_two_param_space(column))
    np.testing.assert_array_equal(
        ts.encode({"diameter": 0.7, "length": 3.0}), [3.0, 0.7]
    )


def test_encode_drops_categorical_and_dependent_names(column):
    ts = TransformedSpace(_mixed_type_space(column))
    x = ts.encode({"length": 3.0, "diameter": 0.7, "n_plates": 30, "resin": "A"})
    np.testing.assert_array_equal(x, [3.0, 0.7, 30.0])

    ts_dep = TransformedSpace(_dependent_space(column))
    x_dep = ts_dep.encode({"length": 3.0, "diameter": 0.3})
    np.testing.assert_array_equal(x_dep, [3.0])


def test_encode_unknown_name_raises(column):
    ts = TransformedSpace(_two_param_space(column))
    with pytest.raises(ValueError, match="Unknown parameter names"):
        ts.encode({"length": 3.0, "diameter": 0.7, "porosity": 0.4})


def test_encode_missing_numeric_name_raises(column):
    ts = TransformedSpace(_two_param_space(column))
    with pytest.raises(ValueError, match="diameter"):
        ts.encode({"length": 3.0})


def test_decode_names_positions_by_registration(column):
    ts = TransformedSpace(_two_param_space(column))
    assert ts.decode([3.0, 0.7]) == {"length": 3.0, "diameter": 0.7}


def test_decode_rounds_integer_positions(column):
    ts = TransformedSpace(_mixed_type_space(column))
    assignment = ts.decode([3.0, 0.7, 29.6], categorical_values={"resin": "B"})
    assert assignment["n_plates"] == 30
    assert assignment["length"] == pytest.approx(3.0)


def test_decode_returns_canonical_python_types(column):
    # the named assignment is the canonical representation, so it carries
    # canonical types: int for integer parameters, float for continuous ones,
    # no numpy scalars
    ts = TransformedSpace(_mixed_type_space(column))
    assignment = ts.decode(
        np.array([3.0, 0.7, 29.6]), categorical_values={"resin": "B"}
    )
    assert type(assignment["n_plates"]) is int
    assert type(assignment["length"]) is float
    assert type(assignment["diameter"]) is float


def test_decode_length_mismatch_raises(column):
    ts = TransformedSpace(_two_param_space(column))
    with pytest.raises(ValueError, match="Expected 2 numeric values"):
        ts.decode([3.0])


def test_decode_without_categorical_values_raises(column):
    ts = TransformedSpace(_mixed_type_space(column))
    with pytest.raises(ValueError, match="resin"):
        ts.decode([3.0, 0.7, 30.0])


def test_decode_merges_categoricals_in_registration_order(column):
    ts = TransformedSpace(_mixed_type_space(column))
    assignment = ts.decode([3.0, 0.7, 30.0], categorical_values={"resin": "B"})
    assert assignment == {
        "length": 3.0, "diameter": 0.7, "resin": "B", "n_plates": 30.0
    }
    assert list(assignment) == ["length", "diameter", "resin", "n_plates"]


def test_decode_unknown_categorical_name_raises(column):
    ts = TransformedSpace(_two_param_space(column))
    with pytest.raises(ValueError, match="Unknown categorical parameter names"):
        ts.decode([3.0, 0.7], categorical_values={"resin": "A"})


def test_decode_excludes_dependent_parameters(column):
    ts = TransformedSpace(_dependent_space(column))
    assert ts.decode([3.0]) == {"length": 3.0}


# ── delegation ────────────────────────────────────────────────────────────────


def test_cases_delegates(column):
    space = _linear_space(column)
    ts = TransformedSpace(space)
    assert ts.cases == [column]


def test_n_variables_delegates(column):
    ts = TransformedSpace(_two_param_space(column))
    assert ts.n_variables == 2


def test_space_property(column):
    space = _linear_space(column)
    ts = TransformedSpace(space)
    assert ts.space is space
