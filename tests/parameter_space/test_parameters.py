import math

import numpy as np
import pytest
from CADETProcess.parameter_space import (
    ChoiceParameter,
    LinearConstraint,
    LinearEqualityConstraint,
    ParameterBase,
    ParameterDependency,
    RangedParameter,
)

# ── ParameterBase ─────────────────────────────────────────────────────────────


def test_parameter_base_is_abstract():
    with pytest.raises(TypeError, match="abstract"):
        ParameterBase(name="x")


@pytest.mark.parametrize("name", ["", None, 3])
def test_parameter_name_must_be_nonempty_string(name):
    with pytest.raises(ValueError, match="name"):
        RangedParameter(name=name, lb=0, ub=1)


# ── RangedParameter ───────────────────────────────────────────────────────────


@pytest.fixture
def int_param():
    return RangedParameter(name="n", parameter_type=int, lb=0, ub=10)


@pytest.fixture
def float_param():
    return RangedParameter(name="x", parameter_type=float, lb=0.0, ub=5.0)


@pytest.mark.parametrize("value", [0, 5, 10])
def test_ranged_int_accepts_valid(value, int_param):
    int_param.validate(value)


@pytest.mark.parametrize("value", [0.0, 5.0, 10.0])
def test_ranged_int_accepts_whole_number_float(value, int_param):
    assert int_param.validate(value) == int(value)
    assert type(int_param.validate(value)) is int


@pytest.mark.parametrize("value", [-1, 11])
def test_ranged_int_rejects_out_of_bounds(value, int_param):
    with pytest.raises(ValueError, match="outside"):
        int_param.validate(value)


@pytest.mark.parametrize("value", [3.5, "five", None])
def test_ranged_int_rejects_wrong_type(value, int_param):
    with pytest.raises(TypeError):
        int_param.validate(value)


def test_ranged_inverted_bounds_raises():
    with pytest.raises(ValueError, match="lower bound"):
        RangedParameter(name="bad", lb=10, ub=5)


def test_ranged_equal_bounds_raises():
    with pytest.raises(ValueError):
        RangedParameter(name="bad", lb=3.0, ub=3.0)


@pytest.mark.parametrize(
    "norm, lb, ub, value, expected",
    [
        ("linear", 0.0, 10.0, 5.0, 0.5),
        ("log", 1.0, 100.0, 10.0, 0.5),
        (None, 0.0, 10.0, 5.0, 5.0),
    ],
)
def test_normalize_roundtrip(norm, lb, ub, value, expected):
    p = RangedParameter(name="p", parameter_type=float, lb=lb, ub=ub, normalization=norm)
    assert p.normalize(value) == pytest.approx(expected, rel=1e-5)
    assert p.denormalize(p.normalize(value)) == pytest.approx(value, rel=1e-5)


@pytest.mark.parametrize("lb, ub", [(math.nan, 1.0), (0.0, math.nan)])
def test_nan_bounds_raise(lb, ub):
    with pytest.raises(ValueError, match="lower bound"):
        RangedParameter(name="p", lb=lb, ub=ub)


def test_nan_bound_update_keeps_parameter_unchanged(float_param):
    with pytest.raises(ValueError, match="lower bound"):
        float_param.ub = math.nan
    assert not math.isnan(float_param.ub)


def test_nan_value_is_rejected(float_param):
    with pytest.raises(ValueError, match="outside"):
        float_param.validate(math.nan)


@pytest.mark.parametrize("lb, ub", [(0.1, 0.9), (0.5, 3.5), (0, 2.5)])
def test_int_parameter_requires_whole_number_bounds(lb, ub):
    with pytest.raises(ValueError, match="whole numbers"):
        RangedParameter(name="n", parameter_type=int, lb=lb, ub=ub)


@pytest.mark.parametrize("lb, ub", [(0.0, 3.0), (np.int64(1), 4), (-math.inf, 3), (0, math.inf)])
def test_int_parameter_accepts_whole_or_infinite_bounds(lb, ub):
    RangedParameter(name="n", parameter_type=int, lb=lb, ub=ub)


def test_int_bound_update_requires_whole_number(int_param):
    with pytest.raises(ValueError, match="whole numbers"):
        int_param.ub = 5.5
    assert int_param.ub == 10


@pytest.mark.parametrize(
    "norm, lb, ub, value, expected",
    [
        ("linear", 0.0, 10.0, 11.0, 1.1),
        ("linear", 0.0, 10.0, -1.0, -0.1),
        ("log", 1.0, 100.0, 1000.0, 1.5),
        ("auto", 1.0, 10.0, 11.0, 10 / 9),
    ],
)
def test_normalize_outside_bounds_extrapolates(norm, lb, ub, value, expected):
    # Optimizer candidates can leave the bounds; normalization only converts
    # coordinates, and the violation is measured by ParameterSpace.evaluate_bounds.
    p = RangedParameter(name="p", parameter_type=float, lb=lb, ub=ub, normalization=norm)
    assert p.normalize(value) == pytest.approx(expected, rel=1e-5)
    assert p.denormalize(expected) == pytest.approx(value, rel=1e-5)


def test_normalization_requires_finite_bounds():
    with pytest.raises(ValueError, match="finite bounds"):
        RangedParameter(name="p", lb=0.0, ub=float("inf"), normalization="linear")


def test_unknown_normalization_raises():
    with pytest.raises(ValueError, match="unknown normalization"):
        RangedParameter(name="p", lb=0.0, ub=1.0, normalization="unknown")


@pytest.mark.parametrize("digits", [0, -1, 2.5, True])
def test_significant_digits_must_be_positive_int(digits):
    with pytest.raises(ValueError, match="significant_digits"):
        RangedParameter(name="p", lb=0.0, ub=1.0, significant_digits=digits)


def test_validate_returns_native_scalar(int_param):
    value = int_param.validate(np.int64(3))
    assert value == 3
    assert type(value) is int


# ── RangedParameter: changing bounds ──────────────────────────────────────────


@pytest.mark.parametrize("norm", ["linear", "log"])
def test_bound_update_rebuilds_normalizer(norm):
    p = RangedParameter(name="p", lb=1.0, ub=10.0, normalization=norm)
    p.ub = 100.0
    assert p.normalize(1.0) == pytest.approx(0.0)
    assert p.normalize(100.0) == pytest.approx(1.0)
    assert p.validate(50.0) == 50.0


def test_failed_bound_update_keeps_parameter_unchanged():
    p = RangedParameter(name="p", lb=0.0, ub=10.0, normalization="linear")
    with pytest.raises(ValueError, match="finite bounds"):
        p.ub = math.inf
    assert p.ub == 10.0
    assert p.normalize(10.0) == pytest.approx(1.0)


def test_bound_update_rejects_inverted_bounds():
    p = RangedParameter(name="p", lb=0.0, ub=10.0)
    with pytest.raises(ValueError, match="lower bound"):
        p.lb = 20.0
    assert p.lb == 0.0


@pytest.mark.parametrize(
    "attribute, value",
    [
        ("name", "other"),
        ("normalization", "log"),
        ("normalizer", None),
        ("parameter_type", int),
        ("significant_digits", 3),
    ],
)
def test_ranged_configuration_is_read_only(attribute, value):
    p = RangedParameter(name="p", lb=1.0, ub=10.0, normalization="linear")
    with pytest.raises(AttributeError):
        setattr(p, attribute, value)


@pytest.mark.parametrize("attribute", ["lb_input", "ub_input"])
def test_normalizer_bounds_are_read_only(attribute):
    """Bounds change through the parameter, which rebuilds its normalizer."""
    p = RangedParameter(name="p", lb=1.0, ub=10.0, normalization="linear")
    with pytest.raises(AttributeError):
        setattr(p.normalizer, attribute, 5.0)
    assert p.normalize(10.0) == pytest.approx(1.0)


# ── RangedParameter: quantize ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    "lb, ub, value, expected",
    [
        (0.5, 2.0, 1.234, 1.2),  # inside, ordinary rounding
        (0.5, 1.06, 1.058, 1.0),  # rounding would cross ub
        (0.5, 0.995, 0.9949, 0.99),  # crossing ub at a decade boundary
        (0.943, 2.0, 0.944, 0.95),  # rounding would cross lb
        (-2.0, -0.943, -0.944, -0.95),  # negative values, crossing ub
        (0.0, 1.0, 0.0, 0.0),
        (0.5, 1.1, 1.1, 1.1),  # bound on the grid
    ],
)
def test_quantize_snaps_inside_values_to_the_grid_inside_bounds(lb, ub, value, expected):
    parameter = RangedParameter("p", lb=lb, ub=ub, significant_digits=2)
    assert parameter.quantize(value) == expected


def test_quantize_leaves_values_outside_bounds_unrounded():
    parameter = RangedParameter("p", lb=0.5, ub=1.06, significant_digits=2)
    assert parameter.quantize(1.333) == 1.333
    assert parameter.quantize(0.4444) == 0.4444


def test_quantize_without_significant_digits_is_identity():
    parameter = RangedParameter("p", lb=0.0, ub=2.0)
    assert parameter.quantize(1.23456) == 1.23456


def test_clip_round_off_moves_round_off_overshoot_onto_the_bound():
    parameter = RangedParameter("p", lb=1.0, ub=10.0)
    assert parameter.clip_round_off(np.nextafter(10.0, 11.0)) == 10.0
    assert parameter.clip_round_off(1.0 - 1e-12) == 1.0
    assert parameter.clip_round_off(5.0) == 5.0


def test_clip_round_off_leaves_larger_overshoot_unchanged():
    parameter = RangedParameter("p", lb=1.0, ub=10.0)
    assert parameter.clip_round_off(10.0 + 1e-6) == 10.0 + 1e-6


def test_clip_round_off_measures_against_the_bound_for_infinite_range():
    parameter = RangedParameter("p", lb=1000.0)
    assert parameter.clip_round_off(1000.0 - 1e-8) == 1000.0
    assert parameter.clip_round_off(1000.0 - 1e-3) == 1000.0 - 1e-3


def test_clip_round_off_on_a_log_scale_is_relative_to_the_value():
    """Over many decades the physical range dwarfs a small lower bound; round-off
    there is relative to the bound, so half of it is a real excursion."""
    parameter = RangedParameter("k", lb=1e-6, ub=1e3, normalization="log")
    assert parameter.clip_round_off(1e-6 * (1 - 1e-15)) == 1e-6
    assert parameter.clip_round_off(1e3 * (1 + 1e-15)) == 1e3
    assert parameter.clip_round_off(5e-7) == 5e-7
    assert parameter.clip_round_off(-1.0) == -1.0


def test_quantize_does_not_clip():
    parameter = RangedParameter("p", lb=1.0, ub=10.0, significant_digits=2)
    overshoot = np.nextafter(10.0, 11.0)
    assert parameter.quantize(overshoot) == overshoot


def test_bounds_without_grid_value_raise_at_construction():
    with pytest.raises(ValueError, match="no value with 2 significant digits"):
        RangedParameter("p", lb=1.041, ub=1.049, significant_digits=2)


def test_bounds_without_grid_value_raise_when_changed():
    parameter = RangedParameter("p", lb=1.041, ub=2.0, significant_digits=2)
    with pytest.raises(ValueError, match="no value with 2 significant digits"):
        parameter.ub = 1.049
    assert parameter.ub == 2.0


# ── ChoiceParameter ───────────────────────────────────────────────────────────


@pytest.fixture
def mode_param():
    return ChoiceParameter(name="mode", valid_values=["fast", "slow", "medium"])


@pytest.mark.parametrize("value", ["fast", "slow", "medium"])
def test_choice_accepts_valid(value, mode_param):
    mode_param.validate(value)


@pytest.mark.parametrize("value", ["ultra", "", 5, None])
def test_choice_rejects_invalid(value, mode_param):
    with pytest.raises(ValueError, match="not a valid choice"):
        mode_param.validate(value)


def test_choice_returns_stored_value():
    p = ChoiceParameter(name="n", valid_values=[1, 2])
    value = p.validate(np.int64(2))
    assert type(value) is int


def test_choice_domain_is_independent_of_caller_list():
    choices = ["fast", "slow"]
    p = ChoiceParameter(name="mode", valid_values=choices)
    choices.clear()
    assert p.valid_values == ("fast", "slow")
    with pytest.raises(AttributeError):
        p.valid_values = ("fast",)


@pytest.mark.parametrize(
    "valid_values", [["fast", "fast", "slow"], [1, 2, np.int64(1)]]
)
def test_choice_rejects_duplicate_choices(valid_values):
    """Equal choices are duplicates by the same equality ``validate`` uses."""
    with pytest.raises(ValueError, match="duplicate choice"):
        ChoiceParameter(name="mode", valid_values=valid_values)


def test_choice_infers_scalar_type():
    parameter = ChoiceParameter("a", [np.int64(1), 2])
    assert parameter.parameter_type is int
    with pytest.raises(ValueError, match="expected int"):
        parameter.validate(True)


@pytest.mark.parametrize("choices", [[1, "1"], [1, True], [1, 1.0], [1.0, np.nan]])
def test_choice_rejects_inconsistent_or_nonfinite_choices(choices):
    with pytest.raises(ValueError):
        ChoiceParameter("a", choices)


def test_choice_accepts_a_fixed_boolean():
    parameter = ChoiceParameter("a", [True], parameter_type=bool)
    assert parameter.validate(np.bool_(True)) is True
    with pytest.raises(ValueError, match="not a valid choice"):
        parameter.validate(False)


def test_choice_checks_explicit_type_without_coercion():
    with pytest.raises(ValueError, match="expected str"):
        ChoiceParameter("a", [1, 2], parameter_type=str)


# ── LinearConstraint ──────────────────────────────────────────────────────────


def test_linear_constraint_scalar_lhs():
    p = RangedParameter(name="x", lb=0, ub=1)
    con = LinearConstraint(parameters=p, lhs=3.0, b=9.0)
    assert con.lhs == [3.0]
    assert con.b == 9.0


def test_linear_constraint_list_lhs():
    p1 = RangedParameter(name="x", lb=0, ub=1)
    p2 = RangedParameter(name="y", lb=0, ub=1)
    con = LinearConstraint(parameters=[p1, p2], lhs=[1.0, 2.0], b=5.0)
    assert con.lhs == [1.0, 2.0]


def test_linear_constraint_mismatched_lhs_raises():
    p = RangedParameter(name="x", lb=0, ub=1)
    with pytest.raises(ValueError, match="coefficients"):
        LinearConstraint(parameters=[p], lhs=[1.0, 2.0], b=0.0)


# ── LinearEqualityConstraint ──────────────────────────────────────────────────


def test_linear_equality_constraint_scalar_lhs():
    p = RangedParameter(name="x", lb=0, ub=1)
    con = LinearEqualityConstraint(parameters=p, lhs=4.0, b=4.0)
    assert con.lhs == [4.0]
    assert con.b == 4.0


def test_linear_equality_constraint_mismatched_raises():
    p = RangedParameter(name="x", lb=0, ub=1)
    with pytest.raises(ValueError, match="coefficients"):
        LinearEqualityConstraint(parameters=[p], lhs=[1.0, 2.0], b=0.0)


@pytest.mark.parametrize("cls", [LinearConstraint, LinearEqualityConstraint])
def test_linear_constraint_declaration_is_read_only(cls):
    a, b = RangedParameter(name="a", lb=0, ub=1), RangedParameter(name="b", lb=0, ub=1)
    con = cls(parameters=[a, b], lhs=[1.0, 2.0], b=1.0)
    con.parameters.append(RangedParameter(name="c", lb=0, ub=1))
    con.lhs.append(3.0)
    assert [p.name for p in con.parameters] == ["a", "b"]
    assert con.lhs == [1.0, 2.0]
    with pytest.raises(AttributeError):
        con.parameters = [a]
    with pytest.raises(AttributeError):
        con.lhs = [1.0]


# ── ParameterDependency ───────────────────────────────────────────────────────


def test_dependency_holds_fields():
    a = RangedParameter(name="a", lb=0, ub=10)
    b = RangedParameter(name="b", lb=0, ub=10)
    c = RangedParameter(name="c", lb=0, ub=20)
    fn = lambda x, y: x + y  # noqa: E731
    dep = ParameterDependency(
        dependent_parameter=c,
        independent_parameters=[a, b],
        transform=fn,
    )
    assert dep.dependent_parameter is c
    assert dep.independent_parameters == (a, b)
    assert dep.transform(3, 4) == 7
