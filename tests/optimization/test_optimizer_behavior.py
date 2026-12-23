from functools import partial

import numpy as np
import pytest
from CADETProcess.optimization import (
    COBYLA,
    COBYQA,
    LBFGSB,
    SLSQP,
    U_NSGA3,
    NelderMead,
    OptimizerBase,
    TrustConstr,
)
from CADETProcess.optimization.pymooAdapter import RepairIndividuals

skip_ipopt = False
try:
    from CADETProcess.optimization import IPOPT
except ImportError:
    skip_ipopt = True

from tests.optimization.conftest import (
    LinearConstraintsMooTestProblem,
    LinearConstraintsSooTestProblem,
    LinearConstraintsSooTestProblem2,
    LinearEqualityConstraintsSooTestProblem,
    LinearNonlinearConstraintsMooTestProblem,
    NonlinearConstraintsMooTestProblem,
    NonlinearConstraintsSooTestProblem,
    NonlinearLinearConstraintsSooTestProblem,
    Rosenbrock,
    TestProblem,
    make_optimization_problem,
)

# %% Optimizer Setup

SOO_TEST_KWARGS = {
    "atol": 0.05,   # allows absolute 0.05 deviation (low values) of solution or
    "rtol": 0.1,    # 0.1 alows 10% deviation of true solution
}

MOO_TEST_KWARGS = {
    "atol": 0.01,
    "rtol": 0.1,
    "mismatch_tol": 0.3333333333,  # 75 % of all solutions must lie on the pareto front
}

F_TOL = 0.001
X_TOL = 0.001

CV_BOUNDS_TOL = 1e-9
CV_LINCON_TOL = 1e-6
CV_LINEQCON_TOL = 1e-9
CV_NONLINCON_TOL = 0.0001

EXCLUDE_COMBINATIONS = [
    (
        U_NSGA3,
        LinearEqualityConstraintsSooTestProblem,
        "See also: https://jugit.fz-juelich.de/IBG-1/ModSim/hopsy/-/issues/152",
    )
]

# this helps to test optimizers for hard problems
NON_DEFAULT_PARAMETERS = [
    (U_NSGA3, NonlinearConstraintsMooTestProblem, {"pop_size": 300, "n_max_gen": 100, "n_ref_dirs": 100}),  # noqa: E501
    # At 20 generations this fixture misses the reference front with seeded repairs.
    (U_NSGA3, LinearNonlinearConstraintsMooTestProblem, {"n_max_gen": 50}),
    (U_NSGA3, Rosenbrock, {"pop_size": 300, "n_max_gen": 20}),
    # initial_tr_radius=1.0 fills the entire [0,1] normalized space; reduce to 0.01
    # so COBYQA takes small enough steps to follow the constraint-active path to the bound.
    (COBYQA, LinearConstraintsSooTestProblem, {"initial_tr_radius": 0.01}),
    (COBYQA, NonlinearLinearConstraintsSooTestProblem, {"initial_tr_radius": 0.01}),
]


def skip_if_combination_excluded(optimizer, problem):
    for o, p, r in EXCLUDE_COMBINATIONS:
        if isinstance(optimizer, o) and isinstance(problem, p):
            pytest.skip(reason=r)


def set_non_default_parameters(optimizer, problem):
    for o, p, params in NON_DEFAULT_PARAMETERS:
        if isinstance(optimizer, o) and isinstance(problem, p):
            # override default parameters of the optimizer
            for pk, pv in params.items():
                setattr(optimizer, pk, pv)

    if (
        isinstance(optimizer, COBYQA)
        and isinstance(problem, LinearConstraintsSooTestProblem)
        and problem.variables[0].normalization == "linear"
    ):
        # The normalized fixture stalls short of the optimum at radius 0.01.
        optimizer.initial_tr_radius = 0.03


class COBYLA(COBYLA):
    x_tol = X_TOL
    cv_nonlincon_tol = CV_NONLINCON_TOL


class COBYQA(COBYQA):
    x_tol = X_TOL
    cv_nonlincon_tol = CV_NONLINCON_TOL


class NelderMead(NelderMead):
    x_tol = X_TOL
    f_tol = F_TOL


class SLSQP(SLSQP):
    x_tol = X_TOL
    cv_lincon_tol = CV_LINCON_TOL


if not skip_ipopt:
    class IPOPT(IPOPT):
        tol = 1e-8
        cv_nonlincon_tol = CV_NONLINCON_TOL


class TrustConstr(TrustConstr):
    x_tol = X_TOL
    cv_nonlincon_tol = CV_NONLINCON_TOL


class U_NSGA3(U_NSGA3):
    f_tol = F_TOL
    x_tol = X_TOL
    cv_nonlincon_tol = CV_NONLINCON_TOL
    pop_size = 100
    n_max_gen = 20  # before used 100 generations --> this did not improve the fit


def test_pymoo_repair_replays_seeded_samples(monkeypatch):
    problem = LinearNonlinearConstraintsMooTestProblem(use_diskcache=False)
    proposal = np.asarray(problem.transform([[1.0, 0.0]]))
    sample = problem.create_initial_values
    seeds = []

    def record_seed(*args, seed=None, **kwargs):
        assert seed is not None
        seeds.append(seed)
        return sample(*args, seed=seed, **kwargs)

    monkeypatch.setattr(problem, "create_initial_values", record_seed)
    first = RepairIndividuals(U_NSGA3(), problem)
    second = RepairIndividuals(U_NSGA3(), problem)

    for _ in range(2):
        result = first._do(None, proposal.copy())
        replay = second._do(None, proposal.copy())
        np.testing.assert_array_equal(result, replay)
        assert not np.array_equal(result, proposal)

    assert seeds[0] == seeds[1]
    assert seeds[2] == seeds[3]
    assert seeds[0] != seeds[2]


# %% Test problem factory


@pytest.fixture(
    params=[
        # single objective problems
        Rosenbrock,
        LinearConstraintsSooTestProblem,
        LinearConstraintsSooTestProblem2,
        NonlinearConstraintsSooTestProblem,
        LinearEqualityConstraintsSooTestProblem,
        NonlinearLinearConstraintsSooTestProblem,
        # multi objective problems
        LinearConstraintsMooTestProblem,
        NonlinearConstraintsMooTestProblem,
        LinearNonlinearConstraintsMooTestProblem,
        # transformed problems
        partial(LinearConstraintsSooTestProblem, transform="linear"),
        partial(LinearEqualityConstraintsSooTestProblem, transform="linear"),
        partial(NonlinearLinearConstraintsSooTestProblem, transform="linear"),
    ]
)
def optimization_problem(request):
    return request.param(use_diskcache=False)


params = [
    COBYLA,
    COBYQA,
    SLSQP,
    LBFGSB,
    TrustConstr,
    NelderMead,
    U_NSGA3,
]

if not skip_ipopt:
    params.append(IPOPT)


@pytest.fixture(params=params)
def optimizer(request):
    optimizer = request.param()
    optimizer.progress_freqency = None
    return optimizer


# %% Tests
@pytest.mark.slow
def test_convergence(optimization_problem: TestProblem, optimizer: OptimizerBase):
    # only test problems that the optimizer can handle. The rest of the tests
    # will be marked as passed
    pytest.skip()

    if optimizer.check_optimization_problem(optimization_problem):
        results = optimizer.optimize(
            optimization_problem=optimization_problem,
            save_results=False,
        )
        if optimization_problem.n_objectives == 1:
            optimization_problem.test_if_solved(results, SOO_TEST_KWARGS)
        else:
            optimization_problem.test_if_solved(results, MOO_TEST_KWARGS)


@pytest.mark.slow
def test_from_initial_values(
    optimization_problem: TestProblem, optimizer: OptimizerBase
):
    if optimizer.check_optimization_problem(optimization_problem):
        skip_if_combination_excluded(optimizer, optimization_problem)
        set_non_default_parameters(optimizer, optimization_problem)

        results = optimizer.optimize(
            optimization_problem=optimization_problem,
            x0=optimization_problem.x0,
            save_results=False,
        )
        if optimization_problem.n_objectives == 1:
            optimization_problem.test_if_solved(results, SOO_TEST_KWARGS)
        else:
            optimization_problem.test_if_solved(results, MOO_TEST_KWARGS)


class AbortingCallback:
    """A callback that raises an exception after a specified number of calls."""

    def __init__(self, n_max_evals=2, abort=True):
        """Initialize callback with maximum number of evaluations and whether to abort."""
        self.n_calls = 0
        self.n_max_evals = n_max_evals
        self.abort = abort

    def reset(self):
        """Reset the number of calls to zero."""
        self.n_calls = 0

    def __call__(self, results):
        """Check the number of calls and raises an exception if the maximum has been reached."""
        if self.abort and self.n_calls >= self.n_max_evals:
            raise RuntimeError("Max number of evaluations reached. Aborting!")
        self.n_calls += 1


@pytest.mark.slow
def test_resume_from_checkpoint(
    optimization_problem: TestProblem, optimizer: OptimizerBase
):
    pytest.skip()

    # TODO: Do we need to run this for all problems?
    if optimizer.check_optimization_problem(optimization_problem):
        callback = AbortingCallback(n_max_evals=2, abort=True)
        optimization_problem.add_callback(callback)

        # TODO: How would this work for evaluation based optimizers (vs generation based)?
        optimizer.n_max_iter = 5
        if optimizer.is_population_based:
            optimizer.pop_size = 3

        try:
            opt_results = optimizer.optimize(
                optimization_problem,
                save_results=True,
                use_checkpoint=False,
            )
        except RuntimeError as e:
            if str(e) == "Max number of evaluations reached. Aborting!":
                pass
            else:
                raise e

        results_aborted = optimizer.results
        assert results_aborted.n_gen == 3
        assert callback.n_calls == 2

        callback.reset()
        callback.abort = False

        results_full = optimizer.optimize(
            optimization_problem,
            save_results=True,
            use_checkpoint=True,
        )

        # Assert all results are present
        assert results_full.n_gen == 5
        # np.testing.assertal
        np.testing.assert_almost_equal(
            results_full.populations[1].x, results_aborted.populations[1].x
        )
        # Assert callback was only called 3 times
        assert callback.n_calls == 3


if __name__ == "__main__":
    pytest.main([__file__])


def test_check_x0_absorbs_rounding_in_equality_residual():
    """var_0 - var_1 == 0 holds up to floating-point rounding at 0.3, 0.1 + 0.2."""
    problem = make_optimization_problem(n_lineqcon=1)
    flag, _ = SLSQP().check_x0(problem, [0.3, 0.1 + 0.2])
    assert flag
