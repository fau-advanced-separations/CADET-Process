import math
import warnings

import numpy as np
import pytest
from CADETProcess import CADETProcessError
from CADETProcess.dataStructure import Float, Structure
from CADETProcess.optimization import (
    COBYLA,
    SLSQP,
    U_NSGA3,
    OptimizationProblem,
    Population,
)

from tests.optimization.conftest import (
    EvaluationObject,
    LinearConstraintsSooTestProblem2,
    LinearEqualityConstraintsSooTestProblem,
    make_optimization_problem,
)

# ── Variables ─────────────────────────────────────────────────────────────────


@pytest.fixture
def op_basic():
    op = OptimizationProblem("simple", use_diskcache=False)
    op.add_variable("var_0", lb=0, ub=1)
    op.add_variable("var_1", lb=0, ub=10)
    return op


def test_variable_names(op_basic):
    assert op_basic.variable_names == ["var_0", "var_1"]
    with pytest.raises(CADETProcessError):
        op_basic.add_variable("var_0")


def test_bounds(op_basic):
    np.testing.assert_allclose(op_basic.lower_bounds, [0, 0])
    np.testing.assert_allclose(op_basic.upper_bounds, [1, 10])
    with pytest.raises(ValueError):
        op_basic.add_variable("spam", lb=0, ub=0)


# ── Linear constraints ────────────────────────────────────────────────────────


@pytest.fixture
def op_with_linear_constraint():
    return make_optimization_problem(n_lincon=1, use_diskcache=False)


def test_add_linear_constraints(op_with_linear_constraint):
    op = op_with_linear_constraint
    op.add_linear_constraint("var_0")
    op.add_linear_constraint(["var_0", "var_1"])
    op.add_linear_constraint(["var_0", "var_1"], [2, 2])
    op.add_linear_constraint(["var_0", "var_1"], [3, 3], 1)
    op.add_linear_constraint(["var_0", "var_1"], 4)

    A_expected = np.array([
        [1.0, -1.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [2.0, 2.0],
        [3.0, 3.0],
        [4.0, 4.0],
    ])
    np.testing.assert_allclose(op.A, A_expected)
    np.testing.assert_allclose(op.b, [0, 0, 0, 0, 1, 0])

    with pytest.raises(CADETProcessError):
        op.add_linear_constraint("inexistent")
    with pytest.raises(CADETProcessError):
        op.add_linear_constraint("var_0", [])


def test_add_linear_equality_constraints(op_with_linear_constraint):
    op = op_with_linear_constraint
    op.add_linear_equality_constraint("var_0")
    op.add_linear_equality_constraint(["var_0", "var_1"])
    op.add_linear_equality_constraint(["var_0", "var_1"], [2, 2])
    op.add_linear_equality_constraint(["var_0", "var_1"], [3, 3], 1)
    op.add_linear_equality_constraint(["var_0", "var_1"], 4)

    Aeq_expected = np.array([
        [1.0, 0.0],
        [1.0, 1.0],
        [2.0, 2.0],
        [3.0, 3.0],
        [4.0, 4.0],
    ])
    np.testing.assert_allclose(op.Aeq, Aeq_expected)
    np.testing.assert_allclose(op.beq, [0, 0, 0, 1, 0])

    with pytest.raises(CADETProcessError):
        op.add_linear_equality_constraint("inexistent")
    with pytest.raises(CADETProcessError):
        op.add_linear_equality_constraint("var_0", [])


def test_remove_linear_constraint():
    op = make_optimization_problem(n_lincon=1)
    assert op.n_linear_constraints == 1
    op.remove_linear_constraint(0)
    assert op.n_linear_constraints == 0


def test_remove_linear_equality_constraint():
    op = make_optimization_problem(n_lineqcon=1)
    assert op.n_linear_equality_constraints == 1
    op.remove_linear_equality_constraint(0)
    assert op.n_linear_equality_constraints == 0


# ── Chebyshev center and initial values ──────────────────────────────────────


def test_chebyshev_center_feasible(op_with_linear_constraint):
    op = op_with_linear_constraint
    x0 = op.get_chebyshev_center(include_dependent_variables=True)

    assert x0.shape == (2,)
    assert np.all(x0 >= op.lower_bounds)
    assert np.all(x0 <= op.upper_bounds)
    assert op.check_linear_constraints(x0)


def test_create_initial_values_invariants(op_with_linear_constraint):
    op = op_with_linear_constraint

    x = op.create_initial_values(10, seed=1)
    assert x.shape == (10, 2)
    assert np.all(x >= op.lower_bounds)
    assert np.all(x <= op.upper_bounds)
    for xi in x:
        assert op.check_linear_constraints(xi)

    # Deterministic: same seed gives same result.
    x_again = op.create_initial_values(10, seed=1)
    np.testing.assert_allclose(x, x_again)

    # Different seed gives different result.
    x_other = op.create_initial_values(10, seed=2)
    assert not np.allclose(x, x_other)


def test_create_initial_values_with_custom_sampler():
    from CADETProcess.parameter_space import LatinHypercubeSampler

    op = OptimizationProblem("box", use_diskcache=False)
    op.add_variable("x_0", lb=0, ub=8)
    op.add_variable("x_1", lb=0, ub=1)

    x = op.create_initial_values(8, seed=1, sampler=LatinHypercubeSampler())
    assert x.shape == (8, 2)
    assert np.all(x >= op.lower_bounds)
    assert np.all(x <= op.upper_bounds)
    # LHS stratification: one point per unit stratum along x_0
    assert sorted(int(np.floor(v)) for v in x[:, 0]) == list(range(8))


def test_create_initial_values_custom_sampler_rejects_linear_constraints(
    op_with_linear_constraint,
):
    from CADETProcess.parameter_space import SobolSampler

    with pytest.raises(ValueError, match="linear constraints"):
        op_with_linear_constraint.create_initial_values(4, seed=0, sampler=SobolSampler())


# ── Dependent variables ──────────────────────────────────────────────────────


@pytest.fixture
def op_with_dependent_variable():
    op = OptimizationProblem("simple", use_diskcache=False)
    op.add_variable("foo", lb=0, ub=1)
    op.add_variable("bar", lb=0, ub=1)
    op.add_variable("spam", lb=0, ub=1)
    op.add_variable("eggs", lb=0, ub=1)
    op.add_linear_constraint(["foo", "spam"], [-1, 1])
    op.add_linear_constraint(["foo", "eggs"], [-1, 1])
    op.add_linear_constraint(["eggs", "spam"], [-1, 1])
    op.add_variable_dependency("spam", "bar", lambda var: var)
    return op


def test_dependent_variable_names(op_with_dependent_variable):
    op = op_with_dependent_variable
    assert op.independent_variable_names == ["foo", "bar", "eggs"]
    assert op.dependent_variable_names == ["spam"]
    assert op.variable_names == ["foo", "bar", "spam", "eggs"]

    with pytest.raises(CADETProcessError):
        op.add_variable_dependency("inexistent", ["bar", "spam"], lambda x: x)
    with pytest.raises(CADETProcessError):
        op.add_variable_dependency("foo", ["inexistent", "spam"], lambda x: x)
    with pytest.raises(CADETProcessError):
        op.add_variable_dependency("spam", ["bar", "spam"], lambda x: x)
    with pytest.raises(CADETProcessError):
        op.add_variable_dependency("spam", ["bar", "spam"], transform=None)


def test_chebyshev_center_dependent_constraints_never_silently_violated(
    op_with_dependent_variable,
):
    # Constraints referencing the dependent 'spam' are dropped from the
    # polytope with a warning; the contract is that the returned center is
    # verified against them, so the outcome is either a feasible point or a
    # ValueError, never a silently infeasible point.  Which of the two occurs
    # depends on where the LP places the degenerate 'bar' coordinate.
    op = op_with_dependent_variable
    with pytest.warns(UserWarning, match="relaxed polytope"):
        try:
            x = op.get_chebyshev_center(include_dependent_variables=True)
        except ValueError:
            return
    assert op.check_individual(
        x, get_dependent_values=False, check_nonlinear_constraints=False
    )


def test_create_initial_values_with_dependent_variable(op_with_dependent_variable):
    op = op_with_dependent_variable

    # Without dependent values: shape is (n, n_independent).
    x_ind = op.create_initial_values(10, seed=1, include_dependent_variables=False)
    assert x_ind.shape == (10, 3)
    for xi in x_ind:
        assert op.check_linear_constraints(xi, get_dependent_values=True)

    # With dependent values: shape is (n, n_total).
    x_full = op.create_initial_values(10, seed=1, include_dependent_variables=True)
    assert x_full.shape == (10, 4)
    for xi in x_full:
        assert op.check_linear_constraints(xi, get_dependent_values=False)
    # spam (col 2) == bar (col 1).
    np.testing.assert_allclose(x_full[:, 2], x_full[:, 1])

    # Round-trip: independent values extracted from full match the independent-only call.
    x_ind_from_full = np.array([op.get_independent_values(xi) for xi in x_full])
    np.testing.assert_allclose(x_ind_from_full, x_ind)

    # Determinism.
    x_full_again = op.create_initial_values(10, seed=1, include_dependent_variables=True)
    np.testing.assert_allclose(x_full, x_full_again)

    # Different seed.
    x_other = op.create_initial_values(10, seed=2, include_dependent_variables=True)
    assert not np.allclose(x_full, x_other)


# ── evaluate_* with dependent variables (core regression) ────────────────────


@pytest.fixture
def op_dep_with_objective(eval_obj):
    """OP with one independent variable, one dependent (copies independent), and an objective."""
    op = OptimizationProblem("dep_obj", use_diskcache=False)
    op.add_evaluation_object(eval_obj)
    op.add_variable("scalar_param", lb=0, ub=10)
    op.add_variable("sized_list_param", lb=0, ub=10, indices=0)
    op.add_variable_dependency("sized_list_param", "scalar_param", lambda var: var)
    op.add_objective(lambda obj: obj.scalar_param, n_objectives=1)
    return op


def test_evaluate_objectives_with_dependent_variable(op_dep_with_objective):
    """Independent-only input (default) produces correct result, not bad metrics."""
    # scalar_param=3.0 → sized_list_param[0]=3.0; objective reads scalar_param
    np.testing.assert_allclose(op_dep_with_objective.evaluate_objectives([3.0]), [3.0])


def test_create_initial_values_into_evaluate_objectives(op_dep_with_objective):
    """create_initial_values() default returns independent-only; feeds into evaluate_objectives."""
    op = op_dep_with_objective
    x0 = op.create_initial_values(1, seed=1)[0]
    assert x0.shape == (1,)  # independent-only
    f = op.evaluate_objectives(x0)
    assert np.all(np.isfinite(f))


def test_evaluate_objectives_full_vector_matches_independent(op_dep_with_objective):
    """get_dependent_values=False accepts a full vector and gives the same result."""
    op = op_dep_with_objective
    x_ind = np.array([3.0])
    x_full = op.get_dependent_values(x_ind)
    f_ind = op.evaluate_objectives(x_ind)
    f_full = op.evaluate_objectives(x_full, get_dependent_values=False)
    np.testing.assert_allclose(f_ind, f_full)


def test_evaluate_meta_scores_with_dependent_variable(op_dep_with_objective):
    """Meta scores work correctly when the problem has dependent variables."""
    op = op_dep_with_objective
    op.add_meta_score(lambda obj: obj.scalar_param, name="meta", n_meta_scores=1)
    m = op.evaluate_meta_scores([3.0])
    np.testing.assert_allclose(m, [3.0])


def test_evaluate_meta_scores_full_vector_matches_independent(op_dep_with_objective):
    """get_dependent_values=False on meta scores gives same result as independent input."""
    op = op_dep_with_objective
    op.add_meta_score(lambda obj: obj.scalar_param, name="meta", n_meta_scores=1)
    x_ind = np.array([3.0])
    x_full = op.get_dependent_values(x_ind)
    np.testing.assert_allclose(
        op.evaluate_meta_scores(x_ind),
        op.evaluate_meta_scores(x_full, get_dependent_values=False),
    )


# ── check_* with dependent variables ─────────────────────────────────────────


def test_check_individual_independent_and_full_agree(op_with_dependent_variable):
    """check_individual(x_ind) and check_individual(x_full, get_dependent_values=False) agree."""
    op = op_with_dependent_variable
    x_ind = op.create_initial_values(1, seed=1)[0]
    x_full = op.get_dependent_values(x_ind)
    assert op.check_individual(x_ind) == op.check_individual(x_full, get_dependent_values=False)


def test_check_linear_constraints_dependent_var_independent_input(op_with_dependent_variable):
    """Default (independent-only) input expands to full before checking A @ x_full."""
    op = op_with_dependent_variable
    x_ind = op.create_initial_values(1, seed=1)[0]
    result = op.check_linear_constraints(x_ind)
    assert isinstance(result, bool)


def test_check_linear_constraints_full_vector_matches_independent(op_with_dependent_variable):
    """check_linear_constraints gives consistent result for both input formats."""
    op = op_with_dependent_variable
    x_ind = op.create_initial_values(1, seed=1)[0]
    x_full = op.get_dependent_values(x_ind)
    assert op.check_linear_constraints(x_ind) == op.check_linear_constraints(
        x_full, get_dependent_values=False
    )


def test_check_config_rejects_linear_constraints_on_dependent_variables(
    op_with_dependent_variable,
):
    """The optimizer-facing matrices would drop 'spam' and relax its constraints."""
    op = op_with_dependent_variable
    with pytest.warns(UserWarning, match="'spam' is not an independent variable"):
        assert not op.check_config()
    assert op.check_config(ignore_linear_constraints=True)


@pytest.mark.parametrize(
    "optimizer_class, expected",
    [
        # Consumes the relaxed matrices.
        (SLSQP, False),
        # Repairs against the full constraint set.
        (U_NSGA3, True),
    ],
)
def test_optimizer_check_linear_constraints_on_dependent_variables(
    op_with_dependent_variable, optimizer_class, expected
):
    optimizer = optimizer_class()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert optimizer.check_optimization_problem(op_with_dependent_variable) is expected


# ── evaluation failure handling ───────────────────────────────────────────────


def test_evaluate_objectives_metric_exception_returns_bad_metrics(caplog):
    """Exception raised inside an objective function logs a warning and returns bad metrics."""
    import logging

    op = OptimizationProblem("err", use_diskcache=False)
    op.add_variable("x", lb=0, ub=1, evaluation_objects=None)

    def objective(x):
        raise CADETProcessError("solver failed")

    op.add_objective(objective, n_objectives=1)
    with caplog.at_level(logging.WARNING):
        f = op.evaluate_objectives([0.5])
    assert not np.all(np.isfinite(f))
    assert any("Metric" in r.message or "failed" in r.message for r in caplog.records)


@pytest.mark.parametrize("minimize", [True, False])
def test_failed_objective_ranks_worst_in_both_directions(minimize):
    """A failure scores worst for the optimizer whether the objective is
    minimized or maximized (#489)."""
    op = OptimizationProblem("err", use_diskcache=False)
    op.add_variable("x", lb=0, ub=1, evaluation_objects=None)

    def objective(x):
        raise CADETProcessError("solver failed")

    op.add_objective(objective, minimize=minimize)
    np.testing.assert_equal(
        op.evaluate_objectives([0.5], ensure_minimization=True), [np.inf]
    )


def test_explicit_bad_metrics_of_maximized_objective_is_kept():
    op = OptimizationProblem("err", use_diskcache=False)
    op.add_variable("x", lb=0, ub=1, evaluation_objects=None)

    def objective(x):
        raise CADETProcessError("solver failed")

    op.add_objective(objective, minimize=False, bad_metrics=0)
    np.testing.assert_equal(op.evaluate_objectives([0.5]), [0])


@pytest.mark.parametrize("comparison_operator", ["le", "ge"])
def test_failed_nonlinear_constraint_is_infeasible(comparison_operator):
    op = OptimizationProblem("err", use_diskcache=False)
    op.add_variable("x", lb=0, ub=1, targets=None)

    def constraint(x):
        raise CADETProcessError("solver failed")

    op.add_nonlinear_constraint(
        constraint, bounds=0.95, comparison_operator=comparison_operator
    )

    np.testing.assert_equal(
        op.evaluate_nonlinear_constraints_violation([0.5]), [np.inf]
    )
    assert not op.check_nonlinear_constraints([0.5])


def test_explicit_bad_metrics_of_lower_bound_constraint_is_kept():
    op = OptimizationProblem("err", use_diskcache=False)
    op.add_variable("x", lb=0, ub=1, targets=None)

    def purity(x):
        raise CADETProcessError("solver failed")

    op.add_nonlinear_constraint(
        purity, bounds=0.95, comparison_operator="ge", bad_metrics=0
    )

    np.testing.assert_equal(op.evaluate_nonlinear_constraints([0.5]), [0])


def test_evaluate_objectives_programming_error_raises():
    """An unexpected exception in an objective surfaces instead of scoring bad."""
    op = OptimizationProblem("err", use_diskcache=False)
    op.add_variable("x", lb=0, ub=1, evaluation_objects=None)
    op.add_objective(lambda x: 1 / 0, n_objectives=1)
    with pytest.raises(ZeroDivisionError):
        op.evaluate_objectives([0.5])


def test_evaluate_objectives_decode_failure_returns_bad_metrics(caplog):
    """A row that cannot be decoded to an assignment yields bad metrics instead
    of aborting the population."""
    import logging

    op = OptimizationProblem("err", use_diskcache=False)
    op.add_variable("x", lb=0, ub=1, evaluation_objects=None)
    op.add_objective(lambda x: x[0], n_objectives=1)
    with caplog.at_level(logging.WARNING):
        f = op.evaluate_objectives([[0.5, 0.7]])  # two values, one variable
    assert not np.all(np.isfinite(f))
    assert any("Decoding failed" in r.message for r in caplog.records)


# ── Jacobian ──────────────────────────────────────────────────────────────────


def _make_jacobian_problem(objectives, n_objectives=1):
    """Build a minimal OP for Jacobian testing."""
    op = OptimizationProblem("jac", use_diskcache=False)
    if n_objectives == 1:
        # Infer variable count from the first test call.
        pass
    for name in ["x"] if n_objectives <= 1 else ["x_1", "x_2"]:
        op.add_variable(name)
    op.add_objective(objectives, n_objectives=n_objectives)
    return op


@pytest.mark.parametrize("x,expected_grad", [
    ([2], [[4]]),
    ([0], [[0]]),
])
def test_jacobian_single_obj_single_var(x, expected_grad):
    op = OptimizationProblem("jac", use_diskcache=False)
    op.add_variable("x")
    op.add_objective(lambda x: x[0] ** 2)
    np.testing.assert_allclose(op.objective_jacobian(x), expected_grad, atol=1e-2)


@pytest.mark.parametrize("x,expected_grad", [
    ([2, 2], [[-4, 4]]),
    ([0, 0], [[0, 0]]),
])
def test_jacobian_single_obj_two_vars(x, expected_grad):
    op = OptimizationProblem("jac", use_diskcache=False)
    op.add_variable("x_1")
    op.add_variable("x_2")
    op.add_objective(lambda x: x[1] ** 2 - x[0] ** 2)
    np.testing.assert_allclose(op.objective_jacobian(x), expected_grad, atol=1e-2)


@pytest.mark.parametrize("x,expected_grad", [
    ([2], [[4], [4]]),
    ([0], [[0], [0]]),
])
def test_jacobian_two_obj_single_var(x, expected_grad):
    op = OptimizationProblem("jac", use_diskcache=False)
    op.add_variable("x")
    op.add_objective(lambda x: [x[0] ** 2, x[0] ** 2], n_objectives=2)
    np.testing.assert_allclose(op.objective_jacobian(x), expected_grad, atol=1e-2)


@pytest.mark.parametrize("x,expected_grad", [
    ([2, 2], [[4, 0], [0, 4]]),
    ([0, 0], [[0, 0], [0, 0]]),
])
def test_jacobian_two_obj_two_var(x, expected_grad):
    op = OptimizationProblem("jac", use_diskcache=False)
    op.add_variable("x_1")
    op.add_variable("x_2")
    op.add_objective(lambda x: [x[0] ** 2, x[1] ** 2], n_objectives=2)
    np.testing.assert_allclose(op.objective_jacobian(x), expected_grad, atol=1e-2)


@pytest.fixture
def op_with_linear_transform():
    op = OptimizationProblem("linear_transform")
    op.add_variable("x", lb=-2, ub=2, normalization="linear")
    op.add_objective(lambda x: x[0] ** 2)
    op.add_nonlinear_constraint(
        lambda x: [x[0] ** 2 - 1], name="g", n_nonlinear_constraints=1,
    )
    return op


def test_objective_jacobian_physical_vs_transformed(op_with_linear_transform):
    # Physical: ∂(x²)/∂x at x=1 is 2.
    np.testing.assert_allclose(
        op_with_linear_transform.objective_jacobian([1.0]), [[2]], atol=1e-2,
    )
    # Transformed: x_t = 0.75 → x_p = 1.0; chain rule scales by (ub - lb) = 4.
    np.testing.assert_allclose(
        op_with_linear_transform.objective_jacobian([0.75], untransform=True),
        [[8]], atol=0.1,
    )


def test_nonlinear_constraint_jacobian_physical_vs_transformed(op_with_linear_transform):
    # g(x) = x² - 1; same gradient as the objective.
    np.testing.assert_allclose(
        op_with_linear_transform.nonlinear_constraint_jacobian([1.0]),
        [[2]], atol=1e-2,
    )
    np.testing.assert_allclose(
        op_with_linear_transform.nonlinear_constraint_jacobian([0.75], untransform=True),
        [[8]], atol=0.1,
    )


# ── Constraint transforms ─────────────────────────────────────────────────────


def _check_inequality_constraints(X, problem, transformed_space=False):
    A = problem.A_transformed if transformed_space else problem.A
    b = problem.b_transformed if transformed_space else problem.b
    lhs = np.array([A.dot(x) - b for x in X])
    return np.all(lhs <= 0, axis=1)


def _check_equality_constraints(X, problem, transformed_space=False):
    Aeq = problem.Aeq_transformed if transformed_space else problem.Aeq
    beq = problem.beq_transformed if transformed_space else problem.beq
    lhs = np.array([Aeq.dot(x) - beq for x in X])
    return np.all(np.abs(lhs) <= 1e-4, axis=1)


def _check_constraint_transform(problem, check_constraint_func):
    nvars = problem.n_independent_variables
    rng = np.random.default_rng(seed=72729)
    X = rng.uniform(0, 1, size=(100000, nvars))
    CV = check_constraint_func(X=X, problem=problem, transformed_space=True)
    X_valid = problem.untransform(X[CV])
    X_invalid = problem.untransform(X[~CV])
    assert np.all(check_constraint_func(X=X_valid, problem=problem, transformed_space=False))
    assert np.all(~check_constraint_func(X=X_invalid, problem=problem, transformed_space=False))


def test_linear_inequality_constrained_transform():
    _check_constraint_transform(
        LinearConstraintsSooTestProblem2(transform="linear", use_diskcache=False),
        _check_inequality_constraints,
    )


def test_linear_equality_constrained_transform():
    _check_constraint_transform(
        LinearEqualityConstraintsSooTestProblem(transform="linear", use_diskcache=False),
        _check_equality_constraints,
    )


# ── Evaluation object: variable mapping ───────────────────────────────────────


def test_variable_names_with_eval_obj(op_with_dep_var):
    op = op_with_dep_var
    assert op.variable_names == ["scalar_param", "sized_list_param"]

    with pytest.raises(CADETProcessError):
        op.add_variable("bar", lb=0, ub=1)

    op.add_variable("bar", evaluation_objects=None, lb=0, ub=1)
    assert op.variable_names == ["scalar_param", "sized_list_param", "bar"]


def test_set_variables_writes_to_eval_object(op_with_dep_var, eval_obj):
    op_with_dep_var.set_variables([0.5])
    assert eval_obj.scalar_param == pytest.approx(0.5)


def test_get_variable_value_round_trip(op_with_dep_var):
    op_with_dep_var.set_variables([0.7])
    assert op_with_dep_var.get_variable_value("scalar_param") == pytest.approx(0.7)


def test_get_variable_value_unregistered_raises(op_with_dep_var):
    with pytest.raises(KeyError):
        op_with_dep_var.get_variable_value("nonexistent")


def test_indexed_write_through_via_dependency(op_with_dep_var, eval_obj):
    """sized_list_param[0] is a dependent of scalar_param; both must update together."""
    op_with_dep_var.set_variables([3.0])
    assert eval_obj.sized_list_param[0] == pytest.approx(3.0)


def test_duplicate_variables(op_with_dep_var):
    op = op_with_dep_var
    op.check_duplicate_variables()

    op.add_variable("foo", evaluation_objects=None)
    with pytest.raises(CADETProcessError):
        op.add_variable("foo", evaluation_objects=None)

    with pytest.raises(CADETProcessError):
        op.add_variable("another_scalar_param", parameter_path="scalar_param")

    op.add_variable(
        "sized_list_index_1", parameter_path="sized_list_param", lb=0, ub=10, indices=1,
    )
    with pytest.raises(CADETProcessError):
        op.add_variable(
            "sized_list_index_1b", parameter_path="sized_list_param", lb=0, ub=10, indices=1,
        )


# ── Multiple evaluation objects ───────────────────────────────────────────────


@pytest.fixture
def op_with_multiple_eval_objects():
    def single_obj_1(eval_obj):
        return 0

    def single_obj_2(eval_obj):
        return 1

    def multi_obj(eval_obj):
        return [2, 3]

    eval_obj_1 = EvaluationObject(name="foo")
    eval_obj_2 = EvaluationObject(name="bar")
    op = OptimizationProblem("with_evaluator", use_diskcache=False)
    op.add_evaluation_object(eval_obj_1)
    op.add_evaluation_object(eval_obj_2)
    op.add_variable(
        "scalar_eval_obj_1", parameter_path="scalar_param", lb=0, ub=1,
        evaluation_objects=[eval_obj_1],
    )
    op.add_variable(
        "scalar_eval_obj_2", parameter_path="scalar_param", lb=0, ub=1,
        evaluation_objects=[eval_obj_2],
    )
    op.add_variable("scalar_both_eval_obj", parameter_path="scalar_param_2", lb=0, ub=1)
    op.add_objective(single_obj_1)
    op.add_objective(single_obj_2, evaluation_objects=eval_obj_1)
    op.add_objective(multi_obj, n_objectives=2)
    return op


def test_multi_eval_obj_evaluation(op_with_multiple_eval_objects):
    f = op_with_multiple_eval_objects.evaluate_objectives([1, 1, 1])
    np.testing.assert_allclose(f, [0, 0, 1, 2, 3, 2, 3])

    f_batch = op_with_multiple_eval_objects.evaluate_objectives([[1, 1, 1], [1, 1, 1]])
    np.testing.assert_allclose(f_batch, [[0, 0, 1, 2, 3, 2, 3], [0, 0, 1, 2, 3, 2, 3]])


def test_multi_eval_obj_names(op_with_multiple_eval_objects):
    assert op_with_multiple_eval_objects.objective_names == [
        "single_obj_1", "single_obj_2", "multi_obj",
    ]


def test_multi_eval_obj_labels(op_with_multiple_eval_objects):
    # Label order is contractual: per-eval-obj expansion is object-major,
    # matching the data order pinned by test_multi_eval_obj_evaluation.
    # In a multi-object problem every object-bound metric carries the object
    # prefix, including metrics bound to a single object (single_obj_2).
    expected = [
        "foo_single_obj_1",
        "bar_single_obj_1",
        "foo_single_obj_2",
        "foo_multi_obj_0",
        "foo_multi_obj_1",
        "bar_multi_obj_0",
        "bar_multi_obj_1",
    ]
    assert op_with_multiple_eval_objects.objective_labels == expected


# ── per_case facade: aggregation and domain normalization ───────────────────


@pytest.fixture
def op_two_objects_with_evaluator():
    """Two evaluation objects and a per-case evaluator distinguishing them."""
    obj_a = EvaluationObject(name="a")
    obj_b = EvaluationObject(name="bb")
    op = OptimizationProblem("aggregating", use_diskcache=False)
    op.add_evaluation_object(obj_a)
    op.add_evaluation_object(obj_b)
    op.add_variable("scalar_param", lb=0, ub=1)

    def simulate(eval_obj):
        # Distinguish objects through the name length: a -> 1x, bb -> 2x.
        return eval_obj.scalar_param * 10 * len(eval_obj.name)

    op.add_evaluator(simulate, name="simulate")
    return op, simulate, obj_a, obj_b


def test_aggregating_objective_reduces_moo_to_soo(op_two_objects_with_evaluator):
    # Success criterion: an aggregating objective registered as a collector
    # yields a single-objective problem despite multiple evaluation objects.
    op, simulate, _, _ = op_two_objects_with_evaluator
    op.add_objective(
        lambda sims: float(np.mean(sims)),
        name="mean_sim",
        requires=simulate,
        per_case=False,
    )

    assert op.n_objectives == 1
    assert op.objective_labels == ["mean_sim"]

    f = op.evaluate_objectives([0.5])

    # simulate -> [5.0, 10.0]; mean -> 7.5
    np.testing.assert_allclose(f, [7.5])


def test_worst_case_objective_uses_numpy_reduction(op_two_objects_with_evaluator):
    # The canonical worst-case aggregation uses np.max on the collector input.
    # pipefunc delivers the input as a MaskedArray; unconverted, np.max crashes
    # and the failure is swallowed into bad_metrics (inf) instead of the max.
    op, simulate, _, _ = op_two_objects_with_evaluator
    op.add_objective(
        lambda sims: float(np.max(sims)),
        name="worst_sim",
        requires=simulate,
        per_case=False,
    )

    assert op.n_objectives == 1

    # simulate -> [5.0, 10.0]; max -> 10.0 (not inf)
    f = op.evaluate_objectives([0.5])
    np.testing.assert_allclose(f, [10.0])


def test_per_case_objective_default_matches_legacy(op_two_objects_with_evaluator):
    op, simulate, _, _ = op_two_objects_with_evaluator
    op.add_objective(lambda sim: sim, name="sim_value", requires=simulate)

    assert op.n_objectives == 2

    f = op.evaluate_objectives([0.5])

    np.testing.assert_allclose(f, [5.0, 10.0])


def test_evaluation_objects_declaration_order_is_normalized():
    # Canonical order is a pure function of domain membership: [b, a] and
    # [a, b] declare the same domain and produce identical metric layouts.
    obj_a = EvaluationObject(name="a")
    obj_b = EvaluationObject(name="b")

    def build(order):
        op = OptimizationProblem("norm", use_diskcache=False)
        op.add_evaluation_object(obj_a)
        op.add_evaluation_object(obj_b)
        op.add_variable("scalar_param", lb=0, ub=1)
        op.add_objective(lambda eval_obj: 0.0, name="obj", evaluation_objects=order)
        return op

    reversed_decl = build([obj_b, obj_a])
    canonical_decl = build([obj_a, obj_b])

    assert reversed_decl.objective_labels == canonical_decl.objective_labels
    assert reversed_decl.objective_labels == ["a_obj", "b_obj"]
    assert reversed_decl.objectives[0].evaluation_objects == [obj_a, obj_b]


def test_per_case_and_mapspec_exclusive_on_facade(op_two_objects_with_evaluator):
    op, simulate, _, _ = op_two_objects_with_evaluator

    with pytest.raises(ValueError, match="mutually exclusive"):
        op.add_objective(
            lambda sims: 0.0,
            name="bad",
            requires=simulate,
            per_case=False,
            mapspec="simulate[case] -> bad[case]",
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        op.add_evaluator(
            lambda eval_obj: 0.0,
            name="bad_ev",
            per_case=True,
            mapspec="evaluation_contexts[case] -> bad_ev[case]",
        )


@pytest.mark.parametrize("kind", ["objective", "constraint", "meta_score", "callback"])
@pytest.mark.parametrize("mapping", ["root", "per_case"])
def test_explicit_mapspec_evaluates_on_all_leaf_kinds(
    op_two_objects_with_evaluator, kind, mapping
):
    op, simulate, _, _ = op_two_objects_with_evaluator
    calls = []

    def score(value):
        if mapping == "root":
            value = value.scalar_param * 10 * len(value.name)
        result = float(np.mean(value))
        calls.append(result)
        return result

    register = {
        "objective": op.add_objective,
        "constraint": op.add_nonlinear_constraint,
        "meta_score": op.add_meta_score,
        "callback": op.add_callback,
    }[kind]
    if mapping == "root":
        requires = None
        mapspec = "evaluation_contexts[case] -> score[case]"
    else:
        requires = simulate
        mapspec = "simulate[case] -> score[case]"
    register(score, name="score", requires=requires, mapspec=mapspec)

    expected = [5.0, 10.0]
    if kind == "callback":
        op.evaluate_callbacks(op.create_population([[0.5]]), current_iteration=0)
    else:
        evaluate = {
            "objective": op.evaluate_objectives,
            "constraint": op.evaluate_nonlinear_constraints,
            "meta_score": op.evaluate_meta_scores,
        }[kind]
        np.testing.assert_allclose(evaluate([0.5]), expected)
    np.testing.assert_allclose(calls, expected)


def test_root_per_case_false_error_names_the_objective(
    op_two_objects_with_evaluator,
):
    op, _, _, _ = op_two_objects_with_evaluator

    with pytest.raises(ValueError, match="'my_objective'"):
        op.add_objective(lambda eval_obj: 0.0, name="my_objective", per_case=False)


def test_aggregating_nonlinear_constraint_reduces_to_one(
    op_two_objects_with_evaluator,
):
    # A collector constraint reduces the per-case array to one value: one
    # aggregated constraint across objects instead of one per object.
    op, simulate, _, _ = op_two_objects_with_evaluator
    op.add_nonlinear_constraint(
        lambda sims: float(np.mean(sims)),
        name="agg_sim",
        requires=simulate,
        bounds=100,
        per_case=False,
    )

    assert op.n_nonlinear_constraints == 1
    assert op.nonlinear_constraint_labels == ["agg_sim"]

    # simulate -> [5.0, 10.0]; mean -> 7.5
    g = op.evaluate_nonlinear_constraints([0.5])
    np.testing.assert_allclose(g, [7.5])


def test_per_case_nonlinear_constraint_default_stays_per_case(
    op_two_objects_with_evaluator,
):
    op, simulate, _, _ = op_two_objects_with_evaluator
    op.add_nonlinear_constraint(
        lambda sim: sim, name="sim_value", requires=simulate, bounds=100,
    )

    assert op.n_nonlinear_constraints == 2

    g = op.evaluate_nonlinear_constraints([0.5])
    np.testing.assert_allclose(g, [5.0, 10.0])


def test_aggregating_meta_score_reduces_to_one(op_two_objects_with_evaluator):
    op, simulate, _, _ = op_two_objects_with_evaluator
    op.add_meta_score(
        lambda sims: float(np.mean(sims)),
        name="mean_meta",
        requires=simulate,
        per_case=False,
    )

    assert op.n_meta_scores == 1

    m = op.evaluate_meta_scores([0.5])
    np.testing.assert_allclose(m, [7.5])


def test_collector_callback_registers(op_two_objects_with_evaluator):
    # A collector callback (per_case=False) receives the whole per-case
    # array; assert it registers through the same threading as the metrics.
    op, simulate, _, _ = op_two_objects_with_evaluator
    op.add_callback(
        lambda sims: None, name="cb", requires=simulate, per_case=False,
    )
    assert op.n_callbacks == 1


@pytest.mark.parametrize("kind", ["constraint", "meta_score", "callback"])
def test_per_case_and_mapspec_exclusive_on_all_metric_kinds(
    op_two_objects_with_evaluator, kind
):
    op, simulate, _, _ = op_two_objects_with_evaluator
    register = {
        "constraint": op.add_nonlinear_constraint,
        "meta_score": op.add_meta_score,
        "callback": op.add_callback,
    }[kind]

    with pytest.raises(ValueError, match="mutually exclusive"):
        register(
            lambda sims: 0.0,
            name="bad",
            requires=simulate,
            per_case=False,
            mapspec="simulate[case] -> bad[case]",
        )


@pytest.mark.parametrize("kind", ["objective", "constraint", "meta_score", "callback"])
def test_per_object_rejected_on_all_metric_kinds(op_two_objects_with_evaluator, kind):
    # Unknown keywords are forwarded to the leaf callable, so the old
    # spelling would otherwise register and fail at every evaluation.
    op, simulate, _, _ = op_two_objects_with_evaluator
    register = {
        "objective": op.add_objective,
        "constraint": op.add_nonlinear_constraint,
        "meta_score": op.add_meta_score,
        "callback": op.add_callback,
    }[kind]

    with pytest.raises(TypeError, match="per_case"):
        register(lambda sims: 0.0, name="bad", requires=simulate, per_object=False)


@pytest.mark.parametrize("kind", ["objective", "constraint", "meta_score", "callback"])
def test_fan_in_rejects_evaluation_objects_subset(op_two_objects_with_evaluator, kind):
    # A collector (per_case=False) receives every registered case's value;
    # nothing narrows that to a declared subset before the reducer runs, so a
    # subset restriction combined with a fan-in must raise rather than
    # silently aggregate over every registered case instead of the subset.
    op, simulate, obj_a, _ = op_two_objects_with_evaluator
    register = {
        "objective": op.add_objective,
        "constraint": op.add_nonlinear_constraint,
        "meta_score": op.add_meta_score,
        "callback": op.add_callback,
    }[kind]
    kwargs = {"bounds": 100} if kind == "constraint" else {}

    with pytest.raises(CADETProcessError, match="does not support evaluation_objects"):
        register(
            lambda sims: 0.0,
            name="bad",
            requires=simulate,
            per_case=False,
            evaluation_objects=[obj_a],
            **kwargs,
        )


@pytest.fixture
def op_with_collector_evaluator(op_two_objects_with_evaluator):
    """Two evaluation objects and a collector evaluator reducing over them."""
    op, simulate, obj_a, obj_b = op_two_objects_with_evaluator

    def total(sims):
        return float(np.sum(np.asarray(sims, dtype=float)))

    op.add_evaluator(total, per_case=False)
    return op, [simulate, total], obj_a, obj_b


_LEAF_KINDS = ["objective", "constraint", "meta_score", "callback"]


def _register_leaf(op, kind):
    return {
        "objective": op.add_objective,
        "constraint": lambda *a, **kw: op.add_nonlinear_constraint(*a, bounds=100, **kw),
        "meta_score": op.add_meta_score,
        "callback": op.add_callback,
    }[kind]


@pytest.mark.parametrize(
    ("kind", "n_metrics", "evaluate"),
    [
        ("objective", "n_objectives", "evaluate_objectives"),
        ("constraint", "n_nonlinear_constraints", "evaluate_nonlinear_constraints"),
        ("meta_score", "n_meta_scores", "evaluate_meta_scores"),
    ],
)
def test_leaf_downstream_of_collector_is_inferred_fan_in(
    op_with_collector_evaluator, kind, n_metrics, evaluate
):
    # A leaf whose input is a collector output has no case axis to run over;
    # left unset, per_case is inferred and the leaf declares one metric, not
    # one per object whose shape check would fail on every evaluation.
    op, chain, _, _ = op_with_collector_evaluator
    _register_leaf(op, kind)(lambda total: total, name="leaf", requires=chain)

    assert getattr(op, n_metrics) == 1

    # simulate -> [5.0, 10.0]; total -> 15.0
    np.testing.assert_allclose(getattr(op, evaluate)([0.5]), [15.0])


@pytest.mark.parametrize("kind", _LEAF_KINDS)
def test_leaf_explicit_per_case_downstream_of_collector_raises(
    op_with_collector_evaluator, kind
):
    op, chain, _, _ = op_with_collector_evaluator

    with pytest.raises(ValueError, match="no case axis left"):
        _register_leaf(op, kind)(
            lambda total: total, name="leaf", requires=chain, per_case=True
        )


@pytest.mark.parametrize("kind", _LEAF_KINDS)
def test_inferred_fan_in_rejects_evaluation_objects_subset(
    op_with_collector_evaluator, kind
):
    # The subset guard applies to inferred fan-ins exactly as to declared ones.
    op, chain, obj_a, _ = op_with_collector_evaluator

    with pytest.raises(CADETProcessError, match="does not support evaluation_objects"):
        _register_leaf(op, kind)(
            lambda total: total, name="leaf", requires=chain, evaluation_objects=[obj_a]
        )


@pytest.mark.parametrize("declare_full_set", [False, True])
def test_fan_in_accepts_full_evaluation_object_set(
    op_two_objects_with_evaluator, declare_full_set
):
    # Both legitimate full-coverage spellings -- the implicit default (all
    # registered cases) and an explicit list naming every one of them -- must
    # keep working; only a genuine, proper subset is rejected.
    op, simulate, obj_a, obj_b = op_two_objects_with_evaluator
    kwargs = {"evaluation_objects": [obj_a, obj_b]} if declare_full_set else {}

    op.add_objective(
        lambda sims: float(np.mean(sims)),
        name="mean_sim",
        requires=simulate,
        per_case=False,
        **kwargs,
    )

    assert op.n_objectives == 1
    np.testing.assert_allclose(op.evaluate_objectives([0.5]), [7.5])


def test_add_evaluator_owns_no_evaluation_objects_declaration():
    # Domain declarations belong on the domain-owning leaves (objectives,
    # constraints, callbacks); evaluators derive their domain from demand.
    import inspect

    signature = inspect.signature(OptimizationProblem.add_evaluator)
    assert "evaluation_objects" not in signature.parameters


# ── Round-trip: set_variables → eval object → get_variable_value ─────────────


def test_set_variables_propagates_to_eval_object(op_scalar, eval_obj):
    op_scalar.set_variables([1.5])
    assert eval_obj.scalar_param == pytest.approx(1.5)


def test_get_variable_value_matches_eval_object(op_scalar, eval_obj):
    op_scalar.set_variables([0.8])
    assert op_scalar.get_variable_value("scalar_param") == pytest.approx(0.8)
    assert eval_obj.scalar_param == pytest.approx(0.8)


def test_get_variable_value_no_path_returns_none():
    op = OptimizationProblem("no_path")
    op.add_variable("abstract", lb=0, ub=1, evaluation_objects=None)
    op.set_variables([0.5])
    assert op.get_variable_value("abstract") is None


def test_get_variable_value_unknown_name_raises():
    op = OptimizationProblem("empty")
    with pytest.raises(KeyError):
        op.get_variable_value("ghost")


def test_indexed_variable_write_through():
    obj = EvaluationObject()
    op = OptimizationProblem("indexed")
    op.add_evaluation_object(obj)
    op.add_variable("sized_list_param", lb=0, ub=10, indices=0)
    op.set_variables([4.0])
    assert obj.sized_list_param[0] == pytest.approx(4.0)
    assert op.get_variable_value("sized_list_param") == pytest.approx(4.0)


# ── evaluate_meta_scores ──────────────────────────────────────────────────────


def test_evaluate_meta_scores_receives_eval_object(op_scalar, eval_obj):
    """Meta-score function receives the evaluation object, not raw x."""
    received = []

    def meta(obj):
        received.append(obj)
        return obj.scalar_param

    op_scalar.add_meta_score(meta, n_meta_scores=1)
    result = op_scalar.evaluate_meta_scores([0.7])

    assert len(received) == 1
    assert received[0] is eval_obj
    np.testing.assert_allclose(result, [0.7])


def test_evaluate_meta_scores_population_shape(op_scalar):
    """2-D input returns shape (n_individuals, n_meta_scores)."""
    op_scalar.add_meta_score(lambda obj: obj.scalar_param, n_meta_scores=1)
    result = op_scalar.evaluate_meta_scores([[0.5], [1.0]])
    assert result.shape == (2, 1)
    np.testing.assert_allclose(result, [[0.5], [1.0]])


def test_evaluate_meta_scores_no_meta_scores_returns_empty_columns():
    """No meta scores registered returns shape (n_individuals, 0)."""
    op = OptimizationProblem("no_meta")
    op.add_variable("v", lb=0, ub=1, evaluation_objects=None)
    result = op.evaluate_meta_scores([[0.5], [0.7]])
    assert result.shape == (2, 0)


# ── check_individual (feasibility) ────────────────────────────────────────────


def test_check_individual_feasible(op_with_linear_constraint):
    x0 = op_with_linear_constraint.create_initial_values(1, seed=1)[0]
    assert op_with_linear_constraint.check_individual(x0)


def test_check_individual_infeasible_bounds(op_with_linear_constraint):
    assert not op_with_linear_constraint.check_individual([-1, 0.5])


def test_check_individual_infeasible_lincon(op_with_linear_constraint):
    # x0 > x1 violates [1, -1] @ x <= 0
    assert not op_with_linear_constraint.check_individual([0.9, 0.1])


def test_check_individual_tolerances_are_separate(op_with_linear_constraint):
    # var_0 - var_1 <= 0 is exceeded by 0.05; both values are within bounds
    x = [0.55, 0.5]
    assert not op_with_linear_constraint.check_individual(x, cv_bounds_tol=0.1)
    assert op_with_linear_constraint.check_individual(x, cv_lincon_tol=0.1)


def test_check_individual_per_parameter_bounds_tolerance():
    op = make_optimization_problem()
    # var_0 exceeds its upper bound of 1 by 0.05
    assert op.check_individual([1.05, 0.5], cv_bounds_tol=[0.1, 0.0])
    assert not op.check_individual([1.05, 0.5], cv_bounds_tol=[0.0, 0.1])


def test_check_individual_equality_tolerance_default():
    """A rounding-level equality residual passes by default."""
    op = make_optimization_problem(n_lineqcon=1)
    assert op.check_individual([0.3, 0.1 + 0.2])
    assert not op.check_individual([0.3, 0.4])


def test_check_individual_with_nonlinear_constraint():
    op = OptimizationProblem("nlc", use_diskcache=False)
    op.add_variable("x", lb=0, ub=2)
    op.add_objective(lambda x: x[0] ** 2)
    op.add_nonlinear_constraint(
        lambda x: [x[0] - 1.5], name="g", n_nonlinear_constraints=1, bounds=0,
    )
    # feasible
    assert op.check_individual([1.0])
    # infeasible
    assert not op.check_individual([1.8])


def test_check_individual_nonlinear_constraint_exception():
    op = OptimizationProblem("nlc_exc", use_diskcache=False)
    op.add_variable("x", lb=0, ub=2, evaluation_objects=None)
    op.add_objective(lambda x: x[0])
    op.add_nonlinear_constraint(
        lambda x: (_ for _ in ()).throw(RuntimeError("boom")),
        name="g",
        n_nonlinear_constraints=1,
    )
    assert not op.check_individual([1.0])


# ── Evaluator registration ───────────────────────────────────────────────────


def test_add_evaluator_basic():
    op = OptimizationProblem("ev", use_diskcache=False)

    def my_evaluator(x):
        return x

    op.add_evaluator(my_evaluator)
    assert "my_evaluator" in op.evaluators_dict
    assert op.evaluators_dict_reference[my_evaluator] == "my_evaluator"


def test_add_evaluator_non_callable_raises():
    op = OptimizationProblem("ev", use_diskcache=False)
    with pytest.raises(TypeError):
        op.add_evaluator("not_callable")


def test_add_evaluator_duplicate_name_raises():
    op = OptimizationProblem("ev", use_diskcache=False)
    op.add_evaluator(lambda x: x, name="ev1")
    with pytest.raises(CADETProcessError):
        op.add_evaluator(lambda x: x, name="ev1")


def test_add_evaluator_invalid_name_raises_at_registration():
    """Rejected like a metric name, not later by the pipeline."""
    op = OptimizationProblem("ev", use_diskcache=False)
    with pytest.raises(CADETProcessError, match="pass name="):
        op.add_evaluator(lambda x: x, name="my ev")


def test_add_evaluator_name_shared_with_metric_raises():
    op = OptimizationProblem("ev", use_diskcache=False)
    op.add_variable("x", lb=0, ub=1)
    op.add_objective(lambda x: x, name="f")
    with pytest.raises(CADETProcessError, match="share one namespace"):
        op.add_evaluator(lambda x: x, name="f")


class _CallableEvaluationObject:
    """Callable so it is eligible as either an evaluator or an evaluation object."""

    def __call__(self, x):
        return x


def test_add_evaluator_rejects_registered_evaluation_object():
    """Invariant 8: an object is a fanned evaluation object xor an evaluator."""
    obj = _CallableEvaluationObject()
    op = OptimizationProblem("ev", use_diskcache=False)
    op.add_evaluation_object(obj)
    with pytest.raises(CADETProcessError):
        op.add_evaluator(obj)


def test_add_evaluation_object_rejects_registered_evaluator():
    """Invariant 8, mirrored: registering the evaluator side first."""
    obj = _CallableEvaluationObject()
    op = OptimizationProblem("ev", use_diskcache=False)
    op.add_evaluator(obj)
    with pytest.raises(CADETProcessError):
        op.add_evaluation_object(obj)


def test_add_evaluator_callable_class_name():
    class MyEvaluator:
        def __call__(self, x):
            return x

    op = OptimizationProblem("ev", use_diskcache=False)
    ev = MyEvaluator()
    op.add_evaluator(ev)
    # Callable instances default to their class name: names are pipeline
    # node names, and str(obj) embeds a memory address.
    assert "MyEvaluator" in op.evaluators_dict


def test_add_evaluator_with_args_kwargs():
    """Evaluator with fixed args/kwargs passes them through the chain."""
    def ev_with_args(eval_obj, scale, offset=0):
        return eval_obj.scalar_param * scale + offset

    obj = EvaluationObject()
    op = OptimizationProblem("ev", use_diskcache=False)
    op.add_evaluation_object(obj)
    op.add_variable("scalar_param", lb=0, ub=10)
    op.add_evaluator(ev_with_args, args=(2,), kwargs={"offset": 1})
    op.add_objective(lambda res: res, requires=ev_with_args)
    # scalar_param=3 → ev_with_args(obj, 2, offset=1) → 3*2+1 = 7
    result = op.evaluate_objectives([3.0])
    np.testing.assert_allclose(result, [7.0])


# ── Objective registration ───────────────────────────────────────────────────


def test_add_objective_non_callable_raises():
    op = OptimizationProblem("obj", use_diskcache=False)
    with pytest.raises(TypeError):
        op.add_objective("not_callable")


def test_add_objective_duplicate_name_raises():
    op = OptimizationProblem("obj", use_diskcache=False)
    op.add_variable("x", lb=0, ub=1, evaluation_objects=None)
    op.add_objective(lambda x: x[0], name="f")
    with pytest.raises(CADETProcessError, match="already registered"):
        op.add_objective(lambda x: x[0], name="f")


def test_add_objective_unknown_eval_obj_raises():
    obj = EvaluationObject()
    op = OptimizationProblem("obj", use_diskcache=False)
    with pytest.raises(CADETProcessError, match="Unknown EvaluationObject"):
        op.add_objective(lambda x: 0, evaluation_objects=obj)


def test_add_objective_unknown_evaluator_raises():
    op = OptimizationProblem("obj", use_diskcache=False)
    op.add_variable("x", lb=0, ub=1, evaluation_objects=None)

    def fake_evaluator(x):
        return x

    with pytest.raises(CADETProcessError, match="Unknown Evaluator"):
        op.add_objective(lambda x: 0, requires=fake_evaluator)


def test_add_objective_with_evaluator_chain():
    obj = EvaluationObject()
    op = OptimizationProblem("chain", use_diskcache=False)
    op.add_evaluation_object(obj)
    op.add_variable("scalar_param", lb=0, ub=2)

    def sim(eval_obj):
        return eval_obj.scalar_param * 2

    def score(sim_result):
        return sim_result + 1

    op.add_evaluator(sim)
    op.add_evaluator(score)
    op.add_objective(lambda res: res, requires=[sim, score])

    result = op.evaluate_objectives([1.0])
    np.testing.assert_allclose(result, [3.0])


def test_add_objective_with_eval_objects_minus_one():
    obj1 = EvaluationObject(name="a")
    obj2 = EvaluationObject(name="b")
    op = OptimizationProblem("all", use_diskcache=False)
    op.add_evaluation_object(obj1)
    op.add_evaluation_object(obj2)
    op.add_variable("scalar_param", lb=0, ub=2)
    op.add_objective(lambda eo: eo.scalar_param, evaluation_objects=-1)
    result = op.evaluate_objectives([1.5])
    np.testing.assert_allclose(result, [1.5, 1.5])


def test_case_dim_promoted_for_metric_registered_before_later_cases():
    # The idiomatic "register a case, then its objective" loop means the
    # first objective is built while only one case is registered: its
    # Metric must still gain a case dimension once later cases follow,
    # not stay frozen at the single-object shape it happened to see first.
    op = OptimizationProblem("interleaved", use_diskcache=False)

    def per_case_scores(eval_obj):
        return [eval_obj.scalar_param, eval_obj.scalar_param_2]

    eval_objs = []
    for label in ("a", "b"):
        eval_obj = EvaluationObject(name=label)
        eval_objs.append(eval_obj)
        op.add_evaluation_object(eval_obj)
        op.add_objective(
            per_case_scores,
            name=f"objective_{label}",
            evaluation_objects=[eval_obj],
            n_objectives=2,
        )
    op.add_variable("scalar_param", lb=0, ub=1)
    op.add_variable("scalar_param_2", lb=0, ub=1)

    metric_a = op._metric_space.metrics_dict["objective_a"]
    metric_b = op._metric_space.metrics_dict["objective_b"]
    assert metric_a.dims == ("case", "entry")
    assert metric_a.coords == {
        "case": [eval_objs[0]],
        "entry": ["objective_a_0", "objective_a_1"],
    }
    assert metric_b.dims == ("case", "entry")

    assert op.n_objectives == 4
    np.testing.assert_allclose(op.evaluate_objectives([0.5, 0.5]), [0.5, 0.5, 0.5, 0.5])


# ── Nonlinear constraint registration ────────────────────────────────────────


def test_add_nonlinear_constraint_non_callable_raises():
    op = OptimizationProblem("nlc", use_diskcache=False)
    with pytest.raises(TypeError):
        op.add_nonlinear_constraint("not_callable", n_nonlinear_constraints=1)


def test_add_nonlinear_constraint_unknown_eval_obj_raises():
    obj = EvaluationObject()
    op = OptimizationProblem("nlc", use_diskcache=False)
    with pytest.raises(CADETProcessError, match="Unknown EvaluationObject"):
        op.add_nonlinear_constraint(
            lambda x: [0], n_nonlinear_constraints=1, evaluation_objects=obj,
        )


def test_add_nonlinear_constraint_unknown_evaluator_raises():
    op = OptimizationProblem("nlc", use_diskcache=False)
    op.add_variable("x", lb=0, ub=1, evaluation_objects=None)

    def fake(x):
        return x

    with pytest.raises(CADETProcessError, match="Unknown Evaluator"):
        op.add_nonlinear_constraint(
            lambda x: [0], n_nonlinear_constraints=1, requires=fake,
        )


def test_evaluate_nonlinear_constraints_violation():
    op = OptimizationProblem("nlc", use_diskcache=False)
    op.add_variable("x", lb=0, ub=2, evaluation_objects=None)
    op.add_objective(lambda x: x[0])
    op.add_nonlinear_constraint(
        lambda x: [x[0] - 1], name="g", n_nonlinear_constraints=1, bounds=0,
    )
    cv = op.evaluate_nonlinear_constraints_violation([1.5])
    np.testing.assert_allclose(cv, [0.5])


# ── Callback registration ────────────────────────────────────────────────────


def test_add_callback_non_callable_raises():
    op = OptimizationProblem("cb", use_diskcache=False)
    with pytest.raises(TypeError):
        op.add_callback("not_callable")


def test_add_callback_duplicate_name_raises():
    op = OptimizationProblem("cb", use_diskcache=False)
    op.add_callback(lambda pop: None, name="cb1")
    with pytest.raises(CADETProcessError):
        op.add_callback(lambda pop: None, name="cb1")


def _make_dummy_population():
    """One-row population; the callback tests only count invocations."""
    from CADETProcess.metric_space import MetricSpace

    return Population(
        X={"dummy": [0.0]},
        metric_space=MetricSpace(),
    )


def test_evaluate_callbacks_frequency_skip():
    calls = []
    op = OptimizationProblem("cb", use_diskcache=False)
    op.add_callback(lambda result: calls.append(1), name="cb", frequency=3)
    pop = _make_dummy_population()
    op.evaluate_callbacks(population=pop, current_iteration=1)
    assert len(calls) == 0
    op.evaluate_callbacks(population=pop, current_iteration=3)
    assert len(calls) == 1


def test_evaluate_callbacks_population_deprecation():
    op = OptimizationProblem("cb", use_diskcache=False)
    op.add_callback(lambda result: None, name="cb")
    with pytest.warns(DeprecationWarning, match="Deprecated since v0.13"):
        op.evaluate_callbacks_population(population=_make_dummy_population(), current_iteration=0)


def test_evaluate_callbacks_cadet_error_logged(caplog):
    def callback(result):
        raise CADETProcessError("plot failed")

    op = OptimizationProblem("cb", use_diskcache=False)
    op.add_callback(callback, name="boom")
    op.evaluate_callbacks(population=_make_dummy_population(), current_iteration=0)
    assert "boom" in caplog.text


def test_evaluate_callbacks_programming_error_raises():
    op = OptimizationProblem("cb", use_diskcache=False)
    op.add_callback(lambda result: 1 / 0, name="boom")
    with pytest.raises(ZeroDivisionError):
        op.evaluate_callbacks(population=_make_dummy_population(), current_iteration=0)


def test_evaluate_callbacks_wrong_signature_raises():
    op = OptimizationProblem("cb", use_diskcache=False)
    op.add_callback(lambda: None, name="sig")
    with pytest.raises(TypeError):
        op.evaluate_callbacks(population=_make_dummy_population(), current_iteration=0)


# ── Evaluator chain failure handling ─────────────────────────────────────────


def test_evaluate_objectives_returns_bad_on_evaluator_failure():
    obj = EvaluationObject()
    op = OptimizationProblem("fail", use_diskcache=False)
    op.add_evaluation_object(obj)
    op.add_variable("scalar_param", lb=0, ub=2)

    def bad_evaluator(eval_obj):
        raise CADETProcessError("boom")

    op.add_evaluator(bad_evaluator)
    op.add_objective(
        lambda res: res, requires=bad_evaluator, bad_metrics=999,
    )
    result = op.evaluate_objectives([1.0])
    np.testing.assert_allclose(result, [999])


def test_evaluate_objectives_raises_on_evaluator_programming_error():
    obj = EvaluationObject()
    op = OptimizationProblem("fail", use_diskcache=False)
    op.add_evaluation_object(obj)
    op.add_variable("scalar_param", lb=0, ub=2)

    def bad_evaluator(eval_obj):
        raise RuntimeError("boom")

    op.add_evaluator(bad_evaluator)
    op.add_objective(lambda res: res, requires=bad_evaluator, bad_metrics=999)
    with pytest.raises(RuntimeError):
        op.evaluate_objectives([1.0])


def test_evaluate_objectives_inline_no_chain():
    """Objective without evaluator chain receives x directly."""
    op = OptimizationProblem("inline", use_diskcache=False)
    op.add_variable("x", lb=0, ub=1, evaluation_objects=None)
    op.add_objective(lambda x: x[0] ** 2)
    result = op.evaluate_objectives([0.5])
    np.testing.assert_allclose(result, [0.25])


# ── Variable edge cases ──────────────────────────────────────────────────────


def test_add_variable_parameter_path_without_eval_obj_raises():
    op = OptimizationProblem("path", use_diskcache=False)
    with pytest.raises(ValueError, match="parameter_path"):
        op.add_variable("x", parameter_path="some.path", evaluation_objects=None)


def test_remove_variable_raises():
    op = OptimizationProblem("rm", use_diskcache=False)
    op.add_variable("x", lb=0, ub=1, evaluation_objects=None)
    with pytest.raises(NotImplementedError):
        op.remove_variable("x")


# ── Variable types ────────────────────────────────────────────────────────────


def test_add_integer_variable():
    op = OptimizationProblem("int", use_diskcache=False)
    param = op.add_variable("n", lb=1, ub=10, parameter_type=int, evaluation_objects=None)
    assert param.parameter_type is int
    assert param.lb == 1
    assert param.ub == 10


def test_add_choice_variable():
    op = OptimizationProblem("choice", use_diskcache=False)
    param = op.add_choice_variable("mode", ["fast", "slow"], evaluation_objects=None)
    assert param.valid_values == ("fast", "slow")
    assert param.name == "mode"


def test_add_choice_variable_duplicate_raises():
    op = OptimizationProblem("dup", use_diskcache=False)
    op.add_choice_variable("mode", ["a", "b"], evaluation_objects=None)
    with pytest.raises(CADETProcessError, match="already exists"):
        op.add_choice_variable("mode", ["c", "d"], evaluation_objects=None)


def test_typed_variable_subsets():
    op = OptimizationProblem("types", use_diskcache=False)
    op.add_variable("x", lb=0, ub=1, evaluation_objects=None)
    op.add_variable("n", lb=1, ub=10, parameter_type=int, evaluation_objects=None)
    op.add_choice_variable("mode", ["a", "b"], evaluation_objects=None)

    assert len(op.continuous_variables) == 1
    assert op.continuous_variables[0].name == "x"
    assert op.n_continuous_variables == 1

    assert len(op.integer_variables) == 1
    assert op.integer_variables[0].name == "n"
    assert op.n_integer_variables == 1

    assert len(op.categorical_variables) == 1
    assert op.categorical_variables[0].name == "mode"
    assert op.n_categorical_variables == 1


def test_add_choice_variable_with_eval_object(eval_obj):
    op = OptimizationProblem("choice_eval", use_diskcache=False)
    op.add_evaluation_object(eval_obj)
    param = op.add_choice_variable(
        "scalar_param", [1.0, 2.0, 3.0],
    )
    assert param.valid_values == (1.0, 2.0, 3.0)


def test_optimizer_rejects_integer_variables():
    from CADETProcess.optimization.scipyAdapter import NelderMead

    op = OptimizationProblem("int_reject", use_diskcache=False)
    op.add_variable("n", lb=1, ub=10, parameter_type=int, evaluation_objects=None)
    op.add_objective(lambda x: x[0])

    optimizer = NelderMead()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = optimizer.check_optimization_problem(op)
    assert not result
    assert any("integer" in str(warning.message).lower() for warning in w)


def test_optimizer_rejects_categorical_variables():
    from CADETProcess.optimization.scipyAdapter import NelderMead

    op = OptimizationProblem("cat_reject", use_diskcache=False)
    op.add_choice_variable("mode", ["a", "b"], evaluation_objects=None)
    op.add_objective(lambda x: 0.0)

    optimizer = NelderMead()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = optimizer.check_optimization_problem(op)
    assert not result
    assert any("categorical" in str(warning.message).lower() for warning in w)


def test_optimizer_rejects_unbounded_parameters():
    from CADETProcess.optimization.scipyAdapter import NelderMead

    op = OptimizationProblem("unbound_reject", use_diskcache=False)
    op.add_variable("x", lb=0, ub=float("inf"), evaluation_objects=None)
    op.add_objective(lambda x: x[0])

    optimizer = NelderMead()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = optimizer.check_optimization_problem(op)
    assert not result
    assert any("unbounded" in str(warning.message).lower() for warning in w)


def test_optimizer_supporting_unbounded_requires_x0():
    from CADETProcess.optimization.optimizer import OptimizerBase

    class UnboundedOptimizer(OptimizerBase):
        supports_single_objective = True
        supports_bounds = True
        supports_unbounded_parameters = True

        def _run(self, op, x0, *args, **kwargs):
            pass

    op = OptimizationProblem("unbound_x0", use_diskcache=False)
    op.add_variable("x", lb=0, ub=float("inf"), evaluation_objects=None)
    op.add_objective(lambda x: x[0])

    optimizer = UnboundedOptimizer()
    with pytest.raises(ValueError, match="x0 must be provided"):
        optimizer.optimize(op, x0=None)


# ── Multi-criteria decision functions ─────────────────────────────────────────


def test_evaluate_multi_criteria_decision_functions_empty():
    op = OptimizationProblem("mcdf", use_diskcache=False)
    assert op.evaluate_multi_criteria_decision_functions() == []


def test_evaluate_multi_criteria_decision_functions():
    op = OptimizationProblem("mcdf", use_diskcache=False)
    op.add_multi_criteria_decision_function(lambda front: [0, 2])
    result = op.evaluate_multi_criteria_decision_functions(pareto_front="dummy")
    assert result == [0, 2]


# ── create_population ─────────────────────────────────────────────────────────


def test_create_population_basic():
    op = OptimizationProblem("pop", use_diskcache=False)
    op.add_variable("x", lb=0, ub=1, evaluation_objects=None)
    op.add_variable("y", lb=0, ub=1, evaluation_objects=None)
    pop = op.create_population([[0.2, 0.3], [0.4, 0.5]])
    assert len(pop) == 2


def test_create_population_with_transform():
    op = OptimizationProblem("pop", use_diskcache=False)
    op.add_variable("x", lb=-2, ub=2, normalization="linear")
    # x_t = 0.75 → x_p = 4*0.75 - 2 = 1.0
    pop = op.create_population([[0.75]], untransform=True)
    np.testing.assert_allclose(pop.x[0], [1.0], atol=1e-10)


def test_create_population_with_dependent_values():
    op = OptimizationProblem("pop", use_diskcache=False)
    op.add_variable("a", lb=0, ub=1)
    op.add_variable("b", lb=0, ub=1)
    op.add_variable_dependency("b", "a", lambda v: v * 2)
    pop = op.create_population([[0.3]], get_dependent_values=True)
    np.testing.assert_allclose(pop.x[0], [0.3, 0.6], atol=1e-10)


# ── String representations ───────────────────────────────────────────────────


def test_str_and_repr():
    op = OptimizationProblem("myname", use_diskcache=False)
    op.add_variable("x", lb=0, ub=1, evaluation_objects=None)
    assert str(op) == "myname"
    assert "myname" in repr(op)
    assert "n_variables=1" in repr(op)


# ── Property accessors ───────────────────────────────────────────────────────


def test_property_accessors(op_scalar):
    assert op_scalar.n_variables == 1
    assert op_scalar.n_independent_variables == 1
    assert op_scalar.n_dependent_variables == 0
    assert op_scalar.independent_variable_names == ["scalar_param"]
    assert op_scalar.dependent_variable_names == []
    assert len(op_scalar.independent_variables) == 1
    assert len(op_scalar.dependent_variables) == 0
    assert len(op_scalar.variables) == 1


# ── Callbacks ────────────────────────────────────────────────────────────────


def test_registered_dictionary_reaches_objective():
    problem = OptimizationProblem("dictionary_case")
    problem.add_evaluation_object({"target": 2.0})
    problem.add_variable("x", targets=None, lb=0, ub=10)

    def score(case):
        return case["target"]

    problem.add_objective(score)

    np.testing.assert_allclose(problem.evaluate_objectives([1.0]), [2.0])


@pytest.mark.parametrize("mode", ["root", "per_case", "collector"])
def test_registered_dictionary_reaches_callback(mode):
    case = {"target": 2.0}
    equal_case = {"target": 2.0}
    problem = OptimizationProblem("dictionary_callback")
    problem.add_variable("x", targets=None, lb=0, ub=10)
    calls = []

    def target(case):
        return case["target"]

    def record(value, evaluation_object):
        calls.append((value, evaluation_object))

    if mode == "root":
        problem.add_callback(record)
    else:
        problem.add_evaluator(target)
        problem.add_callback(record, requires=[target], per_case=mode == "per_case")

    problem.add_evaluation_object(case)
    if mode == "collector":
        with pytest.warns(UserWarning, match="already registered"):
            problem.add_evaluation_object(equal_case)

    problem.evaluate_callbacks(problem.create_population([[1.0]]), current_iteration=0)

    [(value, evaluation_object)] = calls
    if mode == "root":
        assert value is case
    elif mode == "per_case":
        assert value == 2.0
    else:
        assert value == [2.0, 2.0]
        [first, second] = evaluation_object
        assert first is case
        assert second is equal_case
        return
    assert evaluation_object is case


def test_evaluate_callbacks_called_per_individual(eval_obj, tmp_path):
    """evaluate_callbacks must call the callback once per individual per eval object.

    Before the fix, evaluate_callbacks passed the whole population as the first
    positional argument and never iterated per individual, so the callback was
    called with the wrong signature and always failed silently.
    """
    op = OptimizationProblem("cb_test", use_diskcache=False)
    op.add_evaluation_object(eval_obj)
    op.add_variable("scalar_param", lb=0, ub=1)

    def evaluator(evaluation_object):
        return evaluation_object.scalar_param * 2

    op.add_evaluator(evaluator)

    calls = []

    def callback(result, individual, evaluation_object, callbacks_dir):
        calls.append((result, individual, evaluation_object, callbacks_dir))

    op.add_callback(callback, requires=[evaluator])

    pop = op.create_population([[0.5]])

    op.evaluate_callbacks(pop, current_iteration=0, callbacks_dir=tmp_path)

    assert len(calls) == 1
    result, called_ind, called_eval_obj, called_dir = calls[0]
    np.testing.assert_allclose(called_ind.X["scalar_param"], 0.5)
    assert called_eval_obj is eval_obj
    assert called_dir == tmp_path
    np.testing.assert_allclose(result, 1.0)


def test_evaluate_callbacks_optional_args_injected_by_signature(eval_obj):
    """Callbacks that omit optional context args must still be called correctly."""
    op = OptimizationProblem("cb_minimal", use_diskcache=False)
    op.add_evaluation_object(eval_obj)
    op.add_variable("scalar_param", lb=0, ub=1)

    def evaluator(evaluation_object):
        return evaluation_object.scalar_param

    op.add_evaluator(evaluator)

    calls = []

    def callback(result):
        calls.append(result)

    op.add_callback(callback, requires=[evaluator])

    pop = op.create_population([[0.3]])

    op.evaluate_callbacks(pop, current_iteration=0)

    assert len(calls) == 1
    np.testing.assert_allclose(calls[0], 0.3)


def test_evaluate_callbacks_no_chain_sees_current_x(eval_obj):
    """No-chain callback must receive eval_obj with parameters set for individual.x.

    Regression: the pipeline refactor dropped set_values for the no-chain path,
    so eval_obj attributes reflected the previous individual's x instead.
    """
    op = OptimizationProblem("cb_no_chain", use_diskcache=False)
    op.add_evaluation_object(eval_obj)
    op.add_variable("scalar_param", lb=0, ub=1)

    seen_values = []

    def callback(result):
        seen_values.append(result.scalar_param)

    op.add_callback(callback)

    for x_val in [0.2, 0.7]:
        pop = op.create_population([[x_val]])
        op.evaluate_callbacks(pop, current_iteration=0)

    np.testing.assert_allclose(seen_values, [0.2, 0.7])


def test_evaluate_callbacks_callbacks_dir_passthrough(eval_obj, tmp_path):
    """callbacks_dir passed to evaluate_callbacks reaches the callback function."""
    op = OptimizationProblem("cb_dir", use_diskcache=False)
    op.add_evaluation_object(eval_obj)
    op.add_variable("scalar_param", lb=0, ub=1)

    received_dirs = []

    def callback(result, callbacks_dir):
        received_dirs.append(callbacks_dir)

    op.add_callback(callback)

    pop = op.create_population([[0.5]])

    op.evaluate_callbacks(pop, current_iteration=0, callbacks_dir=tmp_path)

    assert len(received_dirs) == 1
    assert received_dirs[0] == tmp_path


def test_evaluate_callbacks_without_dir_keeps_callback_default(eval_obj):
    """Without a callbacks directory, the callback's own default must apply.

    Regression: evaluate_callbacks passed callbacks_dir=None, overriding the
    default, so callbacks wrote to paths like ``None/plot.png``.
    """
    op = OptimizationProblem("cb_no_dir", use_diskcache=False)
    op.add_evaluation_object(eval_obj)
    op.add_variable("scalar_param", lb=0, ub=1)

    received_dirs = []

    def callback(result, callbacks_dir="./"):
        received_dirs.append(callbacks_dir)

    op.add_callback(callback)

    pop = op.create_population([[0.5]])

    op.evaluate_callbacks(pop, current_iteration=0)

    assert received_dirs == ["./"]


def test_evaluate_callbacks_pipeline_cache_reuse(eval_obj):
    """Evaluator runs once even when both an objective and a callback require it."""
    op = OptimizationProblem("cb_cache", use_diskcache=False)
    op.add_evaluation_object(eval_obj)
    op.add_variable("scalar_param", lb=0, ub=1)

    call_count = 0

    def evaluator(evaluation_object):
        nonlocal call_count
        call_count += 1
        return evaluation_object.scalar_param * 2

    op.add_evaluator(evaluator)
    op.add_objective(lambda result: result, requires=[evaluator])

    cb_results = []

    def callback(result):
        cb_results.append(result)

    op.add_callback(callback, requires=[evaluator])

    pop = op.create_population([[0.5]])

    op.evaluate_objectives([0.5])
    op.evaluate_callbacks(pop, current_iteration=0)

    # Evaluator must have run exactly once; callback gets the cached result.
    assert call_count == 1
    assert len(cb_results) == 1
    np.testing.assert_allclose(cb_results[0], 1.0)


# ── Population-derived cv fields (T7) ────────────────────────────────────────


def test_create_population_cv_bounds_feasible(op_basic):
    op_basic.add_objective(lambda x: x[0])
    pop = op_basic.create_population([[0.5, 5.0]], F=[[0.5]])
    assert np.all(pop.cv_bounds[0] <= 0)


def test_create_population_cv_bounds_upper_violated(op_basic):
    op_basic.add_objective(lambda x: x[0])
    n = op_basic.n_variables
    pop = op_basic.create_population([[1.5, 5.0]], F=[[1.5]])
    cv_bounds = pop.cv_bounds[0]
    assert cv_bounds[n + 0] > 0   # upper violation on var_0
    assert cv_bounds[n + 1] <= 0  # var_1 fine


def test_create_population_cv_lincon_violated(op_with_linear_constraint):
    # var_0=0.8 > var_1=0.3 violates var_0 - var_1 <= 0
    pop = op_with_linear_constraint.create_population([[0.8, 0.3]], F=[[0.8]])
    assert pop.cv_lincon[0, 0] > 0
    assert not pop.is_feasible()[0]


def test_create_population_cv_lincon_feasible(op_with_linear_constraint):
    pop = op_with_linear_constraint.create_population([[0.3, 0.5]], F=[[0.3]])
    assert pop.cv_lincon[0, 0] <= 0
    assert pop.is_feasible()[0]


# ── Metrics as pipeline nodes: Problem.evaluate on OptimizationProblem ────────


def test_problem_evaluate_returns_declared_metrics(eval_obj):
    """The inherited Problem.evaluate works: metrics are real backend outputs."""
    op = OptimizationProblem("node_wiring", use_diskcache=False)
    op.add_evaluation_object(eval_obj)
    op.add_variable("scalar_param", lb=0, ub=1)

    def evaluator(evaluation_object):
        return evaluation_object.scalar_param * 2

    op.add_evaluator(evaluator)
    op.add_objective(lambda result: result, name="doubled", requires=[evaluator])
    op.add_nonlinear_constraint(
        lambda result: result - 1, name="bounded", requires=[evaluator]
    )

    results = op.evaluate({"scalar_param": 0.25})

    assert results["doubled"] == pytest.approx(0.5)
    assert results["bounded"] == pytest.approx(-0.5)


def test_problem_evaluate_objectless(op_basic):
    """Free-variable problems evaluate through the pipeline end-to-end."""
    op_basic.add_objective(lambda x: x[0] ** 2, name="squared")

    var_names = [p.name for p in op_basic.parameter_space.independent_parameters]
    assignment = dict(zip(var_names, [0.5, 5.0]))

    results = op_basic.evaluate(assignment)

    assert results["squared"] == pytest.approx(0.25)


def test_objectless_objective_chain_runs_through_pipeline(op_basic):
    """Evaluator chains on free-variable problems receive x, not the assignment."""
    received = []

    def evaluator(x):
        received.append(np.asarray(x))
        return np.sum(x)

    op_basic.add_evaluator(evaluator)
    op_basic.add_objective(lambda total: total, name="total", requires=[evaluator])

    f = op_basic.evaluate_objectives([0.5, 5.0])

    np.testing.assert_allclose(f, [5.5])
    np.testing.assert_allclose(received[0], [0.5, 5.0])


def test_evaluate_objectives_does_not_trigger_callbacks(eval_obj):
    """Callback nodes are undeclared side effects; objective evaluation must
    never execute them."""
    op = OptimizationProblem("cb_discipline", use_diskcache=False)
    op.add_evaluation_object(eval_obj)
    op.add_variable("scalar_param", lb=0, ub=1)

    op.add_objective(lambda obj: obj.scalar_param, name="obj")

    cb_calls = []
    op.add_callback(lambda obj: cb_calls.append(obj), name="cb")

    op.evaluate_objectives([0.5])
    op.evaluate({"scalar_param": 0.5})

    assert cb_calls == []


def test_callback_subset_side_effect_only_for_bound_object():
    """A callback bound to one evaluation object never fires for the others."""
    obj_1 = EvaluationObject(name="foo")
    obj_2 = EvaluationObject(name="bar")
    op = OptimizationProblem("cb_subset", use_diskcache=False)
    op.add_evaluation_object(obj_1)
    op.add_evaluation_object(obj_2)
    op.add_variable("scalar_param", lb=0, ub=1)
    op.add_objective(lambda obj: obj.scalar_param, name="obj")

    seen = []
    op.add_callback(
        lambda obj: seen.append(str(obj)), name="cb", evaluation_objects=[obj_1]
    )

    pop = op.create_population([[0.5]])
    op.evaluate_callbacks(pop, current_iteration=0)

    assert seen == ["foo"]


def test_per_case_callback_receives_each_case_with_its_result(
    op_two_objects_with_evaluator,
):
    op, simulate, obj_a, obj_b = op_two_objects_with_evaluator
    calls = []
    op.add_callback(
        lambda sim, evaluation_object: calls.append((float(sim), evaluation_object)),
        name="cb",
        requires=simulate,
    )

    op.evaluate_callbacks(op.create_population([[0.5]]), current_iteration=0)

    # simulate -> a: 5.0, bb: 10.0
    assert calls == [(5.0, obj_a), (10.0, obj_b)]


def test_chained_callback_subset_runs_only_for_bound_object(
    op_two_objects_with_evaluator,
):
    op, simulate, obj_a, _ = op_two_objects_with_evaluator
    calls = []
    op.add_callback(
        lambda sim, evaluation_object: calls.append(evaluation_object),
        name="cb",
        requires=simulate,
        evaluation_objects=[obj_a],
    )

    op.evaluate_callbacks(op.create_population([[0.5]]), current_iteration=0)

    assert calls == [obj_a]


def test_fan_in_callback_receives_all_cases_in_one_call(op_two_objects_with_evaluator):
    # A fan-in callback runs once per individual over every case, exactly like
    # a fan-in objective; evaluation_object is then the list of cases.
    op, simulate, obj_a, obj_b = op_two_objects_with_evaluator
    calls = []
    op.add_callback(
        lambda sims, evaluation_object: calls.append(
            (np.asarray(sims, dtype=float).tolist(), evaluation_object)
        ),
        name="cb",
        requires=simulate,
        per_case=False,
    )

    op.evaluate_callbacks(op.create_population([[0.5], [0.1]]), current_iteration=0)

    assert calls == [([5.0, 10.0], [obj_a, obj_b]), ([1.0, 2.0], [obj_a, obj_b])]


def test_callback_downstream_of_collector_runs_once(op_with_collector_evaluator):
    op, chain, _, _ = op_with_collector_evaluator
    calls = []
    op.add_callback(lambda total: calls.append(float(total)), name="cb", requires=chain)

    op.evaluate_callbacks(op.create_population([[0.5]]), current_iteration=0)

    # simulate -> [5.0, 10.0]; total -> 15.0
    assert calls == [15.0]


# ── Special-container parameter paths (output_states) ─────────────────────────
#
# Regression: `flow_sheet.output_states` is a read-only computed property backed
# by an object-keyed dict; it is writable only through `set_output_state`.  A
# raw setattr/dict-key mapper writes a throwaway copy and the value is silently
# discarded, so an optimization variable targeting it never moves the model.
# The write must route through the `.parameters` setter chain instead.


def _split_process():
    """Minimal process: one Cstr splitting into two outlets (Anan's ZRM MRE)."""
    from CADETProcess.processModel import (
        ComponentSystem,
        Cstr,
        FlowSheet,
        Inlet,
        Outlet,
        Process,
    )

    component_system = ComponentSystem(["A"])
    flow_sheet = FlowSheet(component_system, "flow_sheet")

    inlet = Inlet(component_system, "inlet")
    inlet.flow_rate = 1
    inlet.c = [1]
    cstr = Cstr(component_system, "cstr")
    cstr.init_liquid_volume = 1
    outlet_1 = Outlet(component_system, "outlet_1")
    outlet_2 = Outlet(component_system, "outlet_2")

    for unit in (inlet, cstr, outlet_1, outlet_2):
        flow_sheet.add_unit(unit)
    flow_sheet.add_connection(inlet, cstr)
    flow_sheet.add_connection(cstr, outlet_1)
    flow_sheet.add_connection(cstr, outlet_2)

    process = Process(flow_sheet, "process")
    process.cycle_time = 20
    return process, flow_sheet, cstr


@pytest.mark.parametrize("register_case_first", [False, True])
def test_output_states_variable_writes_split_through_flow_sheet(register_case_first):
    process, flow_sheet, cstr = _split_process()

    op = OptimizationProblem("output_split", use_diskcache=False)
    if register_case_first:
        op.add_evaluation_object(process)
    op.add_variable(
        "output_split",
        parameter_path="flow_sheet.output_states.cstr",
        lb=0,
        ub=1,
        transform=None,
        pre_processing=lambda x: [1 - float(x), float(x)],
    )
    if not register_case_first:
        op.add_evaluation_object(process)

    op.parameter_space.set_values({"output_split": 0.3})

    np.testing.assert_allclose(flow_sheet.output_states[cstr], [0.7, 0.3])


def test_output_states_variable_rejects_invalid_split():
    process, flow_sheet, cstr = _split_process()

    op = OptimizationProblem("bad_split", use_diskcache=False)
    op.add_evaluation_object(process)
    op.add_variable(
        "output_split",
        parameter_path="flow_sheet.output_states.cstr",
        lb=0,
        ub=1,
        transform=None,
        pre_processing=lambda x: [float(x), float(x)],  # sums to 2x != 1
    )

    with pytest.raises(CADETProcessError):
        op.parameter_space.set_values({"output_split": 0.3})


# ── Mapper routing: `.parameters` view that does not reach the target ─────────
#
# Regression: `hasattr(obj, "parameters")` alone routed writes through
# NestedDictMapper, but a Structure's `.parameters` view only contains
# descriptor-registered / aggregated params.  A plain `__init__`-assigned
# sub-structure (e.g. `Cadet.time_integrator_parameters`) is invisible to it,
# so the write silently targets nothing and `parameters.setter` raises
# "Not a valid parameter." on the first write.  The routing must probe
# reachability, not just presence of the property, and fall back to
# DotPathMapper when the path is not actually in the view.


class _ChildStructure(Structure):
    value = Float(default=0)
    _parameters = ["value"]


class _ParentWithPlainSubstructure(Structure):
    """`.parameters` view stays empty for `child`: not descriptor- or
    aggregator-registered, just a plain `__init__`-assigned attribute."""

    def __init__(self):
        super().__init__()
        self.child = _ChildStructure()


def test_variable_falls_back_to_dotpath_when_parameters_view_does_not_reach_path():
    obj = _ParentWithPlainSubstructure()

    op = OptimizationProblem("t", use_diskcache=False)
    op.add_variable(
        "child_value",
        evaluation_objects=obj,
        parameter_path="child.value",
        lb=0,
        ub=10,
    )
    op.parameter_space.set_values({"child_value": 5})

    assert obj.child.value == 5


def test_variable_targets_object_not_registered_as_evaluation_object():
    """A broadcast target (e.g. a simulator) need not sit on the case axis."""
    target = _ParentWithPlainSubstructure()

    op = OptimizationProblem("t", use_diskcache=False)
    op.add_variable(
        "child_value",
        evaluation_objects=target,
        parameter_path="child.value",
        lb=0,
        ub=10,
    )
    op.parameter_space.set_values({"child_value": 5})

    assert target.child.value == 5
    assert target not in op.evaluation_objects


def test_duplicate_evaluation_object_name_warns():
    op = OptimizationProblem("duplicates", use_diskcache=False)
    op.add_evaluation_object(EvaluationObject(name="a"))
    with pytest.warns(UserWarning, match="named 'a' is already registered"):
        op.add_evaluation_object(EvaluationObject(name="a"))


def test_ambiguous_string_reference_raises():
    op = OptimizationProblem("ambiguous", use_diskcache=False)
    op.add_evaluation_object(EvaluationObject(name="a"))
    with pytest.warns(UserWarning):
        op.add_evaluation_object(EvaluationObject(name="a"))
    with pytest.raises(CADETProcessError, match="2 evaluation objects are named 'a'"):
        op.add_variable("scalar_param", targets="a", lb=0, ub=1)


def test_same_named_evaluation_objects_stay_distinct_in_metric_coordinates():
    op = OptimizationProblem("same names", use_diskcache=False)
    first, second = EvaluationObject(name="a"), EvaluationObject(name="a")
    with pytest.warns(UserWarning):
        op.add_evaluation_object(first)
        op.add_evaluation_object(second)
    op.add_variable("scalar_param", targets=[first, second], lb=0, ub=1)
    op.add_objective(
        lambda eval_obj: eval_obj.scalar_param,
        name="objective",
        evaluation_objects=[second, first],
    )
    metric = op._metric_space.metrics_dict["objective"]
    # Canonical order is registration order, whatever the declaration order.
    assert metric.coords["case"][0] is first
    assert metric.coords["case"][1] is second


def test_show_evaluation_progress_reaches_pipeline():
    op = OptimizationProblem("progress", use_diskcache=False, show_evaluation_progress=True)
    assert op._backend.show_progress


# ── Trial-point preparation (#51) ─────────────────────────────────────────────
# Bound handling per kind of proposed value is tabulated in
# tests/parameter_space/test_value_preparation.py.


def test_objective_with_wrong_number_of_values_raises():
    op = OptimizationProblem("count", use_diskcache=False)
    op.add_evaluation_object(EvaluationObject())
    op.add_variable("var_0", parameter_path="scalar_param", lb=0, ub=1)
    op.add_objective(
        lambda evaluation_object: [evaluation_object.scalar_param, 1.0], n_objectives=1
    )
    with pytest.raises(ValueError, match="Expected 1 values, got 2"):
        op.evaluate_objectives([0.5])


@pytest.mark.parametrize(
    "optimizer, x0, records_failures",
    [
        # COBYLA evaluates candidates below x = 1, so they fail and are recorded.
        (COBYLA(), [1.5], True),
        # pymoo's repair replaces infeasible individuals before evaluation.
        (U_NSGA3(pop_size=8, n_max_gen=3), None, False),
    ],
    ids=["COBYLA", "U_NSGA3"],
)
def test_optimizer_runs_with_dependency_undefined_outside_bounds(
    optimizer, x0, records_failures
):
    """A chain y = x - 1, z = sqrt(y) is undefined wherever y < 0.

    Every step of a run that resolves a proposal (feasibility check, pymoo's
    repair, evaluation, recording) must handle x < 1 without calling sqrt:
    the candidate fails, or is infeasible, and is recorded with z as NaN.
    """
    op = OptimizationProblem("chain", use_diskcache=False)
    op.add_variable("x", lb=0.1, ub=2.0)
    op.add_variable("y", lb=0.0, ub=2.0)
    op.add_variable("z", lb=0.0, ub=2.0)
    op.add_variable_dependency("y", ["x"], transform=lambda x: x - 1.0)
    op.add_variable_dependency("z", ["y"], transform=math.sqrt)
    # A fallback better than the optimum lures COBYLA below x = 1.
    op.add_objective(lambda x: x[0], bad_metrics=0.5)

    results = optimizer.optimize(op, x0=x0, save_results=False, use_checkpoint=False)

    np.testing.assert_allclose(results.x[0][:2], [1.0, 0.0], atol=1e-2)
    population = results.population_all
    unresolvable = np.isnan(population.x.astype(float)).any(axis=1)
    assert unresolvable.any() == records_failures
    np.testing.assert_array_equal(population.f[unresolvable].ravel(), 0.5)


# ── Objective shapes per case ─────────────────────────────────────────────────


def _op_with_cases(n_cases, objective, n_objectives=1):
    op = OptimizationProblem("shape", use_diskcache=False)
    cases = [EvaluationObject(name=f"case_{i}") for i in range(n_cases)]
    for case in cases:
        op.add_evaluation_object(case)
    op.add_variable("var_0", parameter_path="scalar_param", lb=0, ub=1)
    op.add_objective(objective, name="f", n_objectives=n_objectives)
    return op, cases


@pytest.mark.parametrize(
    "n_cases, n_values, declared_shape",
    [(1, 1, ()), (1, 3, (3,)), (2, 1, (2,)), (2, 3, (2, 3))],
)
def test_cases_add_only_the_case_axis_to_an_objective(
    n_cases, n_values, declared_shape
):
    """A single value stays a scalar per case; no length-one axis appears."""
    cases = []

    def objective(case):
        offset = 10 * next(i for i, c in enumerate(cases) if c is case)
        values = offset + np.arange(n_values, dtype=float)
        return float(values[0]) if n_values == 1 else values

    op, registered = _op_with_cases(n_cases, objective, n_objectives=n_values)
    cases.extend(registered)
    expected = (
        10 * np.arange(n_cases)[:, None] + np.arange(n_values)
    ).reshape(declared_shape)

    metric = next(m for m in op.metric_space.metrics if m.name == "f")
    result = op.evaluate({"var_0": 0.5})["f"]

    assert metric.shape == declared_shape
    assert np.shape(result) == declared_shape
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    "returned",
    [0.42, [0.42], np.array(0.42), np.array([0.42])],
    ids=["float", "list", "0d-array", "1d-array"],
)
def test_single_value_objective_accepts_scalar_or_one_element(returned):
    op, _ = _op_with_cases(2, lambda case: returned)

    result = op.evaluate({"var_0": 0.5})["f"]

    assert np.shape(result) == (2,)
    np.testing.assert_allclose(result, [0.42, 0.42])
    np.testing.assert_allclose(op.evaluate_objectives([0.5]), [0.42, 0.42])


def test_malformed_case_is_rejected_when_another_case_fails():
    """A fallback for one case must not let another case's extra values in."""
    cases = []

    def objective(case):
        if case is cases[0]:
            raise CADETProcessError("solver failed")
        return np.array([[1.0, 2.0]])

    op, registered = _op_with_cases(2, objective)
    cases.extend(registered)

    with pytest.raises(ValueError, match="case 'case_1': expected shape"):
        op.evaluate_objectives([0.5])
