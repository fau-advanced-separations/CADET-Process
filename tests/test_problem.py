import math
from dataclasses import dataclass

import numpy as np
import pytest
from CADETProcess import CADETProcessError
from CADETProcess.evaluation_pipeline import EvaluationFailure, EvaluationPipeline
from CADETProcess.metric_space import Metric, MetricSpace
from CADETProcess.parameter_space import ParameterSpace, RangedParameter
from CADETProcess.problem import EvaluationBackend, Problem

# ── Fixtures ──────────────────────────────────────────────────────────────────


@dataclass
class Model:
    """Minimal case: a single mutable value."""

    value: float = 0.0


class StubBackend:
    """Backend returning a fixed result dict; ignores targets."""

    def __init__(self, results):
        self.results = results

    def evaluate(self, assignment, output_names=None):
        return dict(self.results)


@pytest.fixture
def yield_and_purity_space():
    space = MetricSpace()
    space.add_objective(Metric("yield", n_metrics=2), minimize=False)
    space.add_constraint(Metric("purity"), bound=0.95, comparison_operator="ge")
    return space


# ── EvaluationBackend protocol ────────────────────────────────────────────────


def test_evaluation_pipeline_satisfies_backend_protocol():
    pipeline = EvaluationPipeline(ParameterSpace())
    assert isinstance(pipeline, EvaluationBackend)


def test_stub_backend_satisfies_backend_protocol():
    assert isinstance(StubBackend({}), EvaluationBackend)


def test_object_without_evaluate_rejected():
    with pytest.raises(TypeError, match="EvaluationBackend"):
        Problem(backend="not a backend")


# ── Construction ──────────────────────────────────────────────────────────────


def test_empty_problem_creates_fresh_spaces():
    problem = Problem()
    assert problem.parameter_space.n_parameters == 0
    assert problem.metric_space.n_metrics == 0
    assert problem.backend is None


def test_non_parameter_space_rejected():
    with pytest.raises(TypeError, match="ParameterSpace"):
        Problem(parameter_space="not a space")


def test_non_metric_space_rejected():
    with pytest.raises(TypeError, match="MetricSpace"):
        Problem(metric_space="not a space")


# ── Evaluation ────────────────────────────────────────────────────────────────


def test_evaluate_without_backend_raises(yield_and_purity_space):
    problem = Problem(metric_space=yield_and_purity_space)
    with pytest.raises(RuntimeError, match="backend"):
        problem.evaluate({})


def test_evaluate_without_declared_metrics_raises():
    """Nothing would run, so returning an empty result would hide the mistake."""
    problem = Problem(backend=StubBackend({"yield": 0.8}))
    with pytest.raises(ValueError, match="declares no metrics"):
        problem.evaluate({})


def test_evaluate_with_empty_output_names_returns_nothing(yield_and_purity_space):
    problem = Problem(
        metric_space=yield_and_purity_space, backend=StubBackend({"yield": 0.8})
    )
    assert problem.evaluate({}, output_names=[]) == {}


def test_evaluate_returns_declared_metrics_and_drops_intermediates(
    yield_and_purity_space,
):
    backend = StubBackend(
        {"yield": [0.8, 0.9], "purity": 0.99, "simulation_results": object()}
    )
    problem = Problem(metric_space=yield_and_purity_space, backend=backend)
    results = problem.evaluate({})
    assert list(results) == ["yield", "purity"]
    np.testing.assert_array_equal(results["yield"], [0.8, 0.9])


def test_evaluate_missing_declared_metric_raises(yield_and_purity_space):
    problem = Problem(
        metric_space=yield_and_purity_space,
        backend=StubBackend({"yield": [0.8, 0.9]}),
    )
    with pytest.raises(ValueError, match="purity"):
        problem.evaluate({})


def test_evaluate_wrong_shape_raises(yield_and_purity_space):
    problem = Problem(
        metric_space=yield_and_purity_space,
        backend=StubBackend({"yield": [0.8], "purity": 0.99}),
    )
    with pytest.raises(ValueError, match="shape"):
        problem.evaluate({})


def test_evaluation_failure_passes_through_unvalidated(yield_and_purity_space):
    failure = EvaluationFailure(stage="simulate", reason="diverged")
    problem = Problem(
        metric_space=yield_and_purity_space,
        backend=StubBackend({"yield": failure, "purity": 0.99}),
    )
    results = problem.evaluate({})
    assert results["yield"] is failure
    assert results["purity"] == pytest.approx(0.99)


def test_evaluate_with_real_pipeline_backend():
    """End-to-end: assignment reaches the model, pipeline output is validated."""
    model = Model()
    parameter_space = ParameterSpace()
    parameter_space.add_case(model)
    parameter_space.add_parameter(
        RangedParameter("v", float, lb=0.0, ub=1.0), path="value"
    )
    pipeline = EvaluationPipeline(parameter_space)
    pipeline.add_evaluator(lambda model: model.value * 2, output_name="doubled")

    metric_space = MetricSpace()
    metric_space.add_objective(Metric("doubled"))

    problem = Problem(parameter_space, metric_space, backend=pipeline)
    results = problem.evaluate({"v": 0.25})
    assert results["doubled"] == pytest.approx(0.5)


# ── Backend swap ──────────────────────────────────────────────────────────────


def test_with_evaluator_returns_new_problem_sharing_spaces(yield_and_purity_space):
    original_backend = StubBackend({"yield": [0.8, 0.9], "purity": 0.99})
    problem = Problem(
        metric_space=yield_and_purity_space, backend=original_backend, name="real"
    )
    surrogate = StubBackend({"yield": [0.7, 0.8], "purity": 0.9})

    swapped = problem.with_evaluator(surrogate)

    assert swapped is not problem
    assert swapped.backend is surrogate
    assert problem.backend is original_backend
    assert swapped.parameter_space is problem.parameter_space
    assert swapped.metric_space is problem.metric_space
    assert swapped.name == "real"


def test_with_evaluator_always_returns_plain_problem(yield_and_purity_space):
    class ProblemSubclass(Problem):
        pass

    subclassed = ProblemSubclass(metric_space=yield_and_purity_space)
    swapped = subclassed.with_evaluator(StubBackend({}))
    assert type(swapped) is Problem


# ── targets ───────────────────────────────────────────────────────────────────


def test_evaluate_targets_returns_requested_subset(yield_and_purity_space):
    backend = StubBackend({"yield": [0.8, 0.9], "purity": 0.99})
    problem = Problem(metric_space=yield_and_purity_space, backend=backend)
    results = problem.evaluate({}, output_names=["purity"])
    assert list(results) == ["purity"]


def test_evaluate_unknown_target_raises(yield_and_purity_space):
    problem = Problem(
        metric_space=yield_and_purity_space, backend=StubBackend({})
    )
    with pytest.raises(ValueError, match="Unknown output name"):
        problem.evaluate({}, output_names=["nope"])


def test_evaluate_passes_metric_names_as_backend_output_names(yield_and_purity_space):
    """Side-effect nodes not declared as metrics must never execute."""
    seen_output_names = []

    class RecordingBackend(StubBackend):
        def evaluate(self, assignment, output_names=None):
            seen_output_names.append(output_names)
            return dict(self.results)

    backend = RecordingBackend({"yield": [0.8, 0.9], "purity": 0.99})
    problem = Problem(metric_space=yield_and_purity_space, backend=backend)
    problem.evaluate({})
    assert seen_output_names == [["yield", "purity"]]


# ── per-case reduction (EvaluationPipeline multi-case convention) ────────────


class NamedModel:
    """Case with a stable name; dataclass repr would embed values."""

    def __init__(self, name, value=0.0):
        self.name = name
        self.value = value

    def __str__(self):
        return self.name


@pytest.fixture
def two_object_setup():
    m1, m2 = NamedModel("m1", 1.0), NamedModel("m2", 2.0)
    parameter_space = ParameterSpace()
    parameter_space.add_case(m1)
    parameter_space.add_case(m2)
    pipeline = EvaluationPipeline(parameter_space)
    return m1, m2, parameter_space, pipeline


def test_evaluate_reduces_per_case_results_case_major(two_object_setup):
    m1, m2, parameter_space, pipeline = two_object_setup
    pipeline.add_evaluator(lambda m: [m.value, m.value * 10], output_name="v")

    metric_space = MetricSpace()
    metric_space.add_objective(
        Metric(
            "v",

            coords={"case": [m1, m2], "entry": ["a", "b"]},
        )
    )
    problem = Problem(parameter_space, metric_space, backend=pipeline)

    results = problem.evaluate({})

    assert results["v"].shape == (2, 2)
    np.testing.assert_allclose(results["v"], [[1.0, 10.0], [2.0, 20.0]])


def test_evaluate_reduces_per_case_results_case_minor(two_object_setup):
    """Per-case results land along the case axis wherever it is declared."""
    m1, m2, parameter_space, pipeline = two_object_setup
    pipeline.add_evaluator(
        lambda m: [m.value, m.value * 10, m.value * 100], output_name="v"
    )

    metric_space = MetricSpace()
    metric_space.add_objective(
        Metric(
            "v",
            coords={"entry": ["a", "b", "c"], "case": [m1, m2]},
        )
    )
    problem = Problem(parameter_space, metric_space, backend=pipeline)

    results = problem.evaluate({})

    assert results["v"].shape == (3, 2)
    np.testing.assert_allclose(
        results["v"], [[1.0, 2.0], [10.0, 20.0], [100.0, 200.0]]
    )


def test_evaluate_reduces_square_per_case_results_case_minor(two_object_setup):
    """A square case-minor layout needs distinct values to expose misordering."""
    m1, m2, parameter_space, pipeline = two_object_setup
    pipeline.add_evaluator(lambda m: [m.value, m.value * 10], output_name="v")

    metric_space = MetricSpace()
    metric_space.add_objective(
        Metric("v", coords={"entry": ["a", "b"], "case": [m1, m2]})
    )
    problem = Problem(parameter_space, metric_space, backend=pipeline)

    results = problem.evaluate({})

    np.testing.assert_allclose(results["v"], [[1.0, 2.0], [10.0, 20.0]])


def _shape_problem(setup, returned, coords):
    m1, m2, parameter_space, pipeline = setup
    pipeline.add_evaluator(lambda m: np.asarray(returned), output_name="v")
    metric_space = MetricSpace()
    metric_space.add_objective(Metric("v", coords={**coords, "case": [m1, m2]}))
    return Problem(parameter_space, metric_space, backend=pipeline)


TIME_COMPONENT = {"time": ["t0", "t1"], "component": ["A", "B", "C"]}


@pytest.mark.parametrize(
    "returned, coords",
    [
        pytest.param(np.zeros((3, 2)), TIME_COMPONENT, id="transposed"),
        pytest.param(np.zeros(6), TIME_COMPONENT, id="flattened"),
        pytest.param(np.zeros((1, 2, 3)), TIME_COMPONENT, id="extra-singleton"),
        pytest.param(0.0, {"entry": ["a"]}, id="scalar-for-length-one"),
        pytest.param([0.0], {}, id="length-one-for-scalar"),
    ],
)
def test_evaluate_rejects_per_case_shape_mismatch(two_object_setup, returned, coords):
    """Per-case values are never reshaped, even when their sizes match."""
    problem = _shape_problem(two_object_setup, returned, coords)

    with pytest.raises(ValueError, match="expected shape"):
        problem.evaluate({})


def test_shape_mismatch_names_the_offending_case(two_object_setup):
    m1, m2, parameter_space, pipeline = two_object_setup
    pipeline.add_evaluator(
        lambda m: np.zeros((2, 3)) if m is m1 else np.zeros((3, 2)),
        output_name="v",
    )
    metric_space = MetricSpace()
    metric_space.add_objective(
        Metric("v", coords={**TIME_COMPONENT, "case": [m1, m2]})
    )
    problem = Problem(parameter_space, metric_space, backend=pipeline)

    with pytest.raises(
        ValueError,
        match=r"case 'm2': expected shape \(2, 3\) with dimensions "
        r"\('time', 'component'\), got shape \(3, 2\)",
    ):
        problem.evaluate({})


def test_shape_preserving_permutation_is_not_detected(two_object_setup):
    """Documents the limit of the check: a transposed square value passes."""
    returned = np.array([[1.0, 2.0], [3.0, 4.0]])
    coords = {"time": ["t0", "t1"], "component": ["A", "B"]}
    problem = _shape_problem(two_object_setup, returned.T, coords)

    results = problem.evaluate({})

    np.testing.assert_allclose(results["v"][..., 0], returned.T)


def test_evaluate_selects_declared_case_subset(two_object_setup):
    m1, m2, parameter_space, pipeline = two_object_setup
    pipeline.add_evaluator(lambda m: m.value, output_name="v")

    metric_space = MetricSpace()
    metric_space.add_objective(
        Metric(
            "v",
            coords={"case": [m2]},
        )
    )
    problem = Problem(parameter_space, metric_space, backend=pipeline)

    results = problem.evaluate({})

    np.testing.assert_allclose(results["v"], [2.0])


def test_evaluate_per_case_failure_passes_through_as_list(two_object_setup):
    m1, m2, parameter_space, pipeline = two_object_setup

    def failing_for_m1(m):
        if m.name == "m1":
            raise ValueError("m1 diverged")
        return m.value

    pipeline.add_evaluator(failing_for_m1, output_name="v")

    metric_space = MetricSpace()
    metric_space.add_objective(
        Metric(
            "v",
            coords={"case": [m1, m2]},
        )
    )
    problem = Problem(parameter_space, metric_space, backend=pipeline)

    results = problem.evaluate({})

    assert isinstance(results["v"], list)
    assert isinstance(results["v"][0], EvaluationFailure)
    assert results["v"][1] == pytest.approx(2.0)


def test_shape_is_checked_when_another_case_fails(two_object_setup):
    m1, m2, parameter_space, pipeline = two_object_setup

    def failing_for_m1(m):
        if m is m1:
            raise ValueError("m1 diverged")
        return np.array([1.0, 2.0])

    pipeline.add_evaluator(failing_for_m1, output_name="v")
    metric_space = MetricSpace()
    metric_space.add_objective(Metric("v", coords={"case": [m1, m2]}))
    problem = Problem(parameter_space, metric_space, backend=pipeline)

    with pytest.raises(ValueError, match=r"case 'm2': expected shape \(\)"):
        problem.evaluate({})


def test_unconvertible_value_names_the_offending_case(two_object_setup):
    m1, m2, parameter_space, pipeline = two_object_setup
    pipeline.add_evaluator(
        lambda m: [1.0, 2.0] if m is m1 else [[1.0], [2.0, 3.0]],
        output_name="v",
    )
    metric_space = MetricSpace()
    metric_space.add_objective(
        Metric("v", coords={"entry": ["a", "b"], "case": [m1, m2]})
    )
    problem = Problem(parameter_space, metric_space, backend=pipeline)

    with pytest.raises(
        ValueError, match="Metric 'v', case 'm2': value cannot be converted"
    ):
        problem.evaluate({})


def test_evaluate_per_case_failures_without_case_dim_raise(two_object_setup):
    """A metric without a case dimension rejects per-case failure lists."""
    m1, m2, parameter_space, pipeline = two_object_setup

    def always_failing(m):
        raise ValueError("diverged")

    pipeline.add_evaluator(always_failing, output_name="v")

    metric_space = MetricSpace()
    metric_space.add_objective(Metric("v", n_metrics=2))
    problem = Problem(parameter_space, metric_space, backend=pipeline)

    with pytest.raises(ValueError, match="case dimension"):
        problem.evaluate({})


# ── zero cases ────────────────────────────────────────────────────────────────


def test_evaluate_objectless_problem():
    """Free-variable problems evaluate through the pipeline: the assignment
    itself is the root."""
    from CADETProcess.parameter_space import RangedParameter

    parameter_space = ParameterSpace()
    parameter_space.add_parameter(RangedParameter("v", float, lb=0.0, ub=1.0))
    pipeline = EvaluationPipeline(parameter_space)
    pipeline.add_evaluator(lambda assignment: assignment["v"] ** 2, output_name="squared")

    metric_space = MetricSpace()
    metric_space.add_objective(Metric("squared"))

    problem = Problem(parameter_space, metric_space, backend=pipeline)
    results = problem.evaluate({"v": 0.5})
    assert results["squared"] == pytest.approx(0.25)


# ── evaluate_batch ────────────────────────────────────────────────────────────


class RecordingParallelBackend:
    """Parallelization backend fake recording the batches it dispatches."""

    def __init__(self):
        self.batches = []

    def evaluate(self, function, population):
        self.batches.append(list(population))
        return [function(individual) for individual in population]


@pytest.fixture
def squared_metric_problem():
    parameter_space = ParameterSpace()
    parameter_space.add_parameter(RangedParameter("v", float, lb=0.0, ub=1.0))
    pipeline = EvaluationPipeline(parameter_space)
    pipeline.add_evaluator(
        lambda assignment: assignment["v"] ** 2, output_name="squared"
    )
    metric_space = MetricSpace()
    metric_space.add_objective(Metric("squared"))
    return Problem(parameter_space, metric_space, backend=pipeline)


def test_evaluate_batch_returns_one_result_per_assignment_in_order(
    squared_metric_problem,
):
    results = squared_metric_problem.evaluate_batch([{"v": 0.2}, {"v": 0.5}])
    assert len(results) == 2
    assert results[0]["squared"] == pytest.approx(0.04)
    assert results[1]["squared"] == pytest.approx(0.25)


def test_evaluate_batch_failing_row_does_not_abort_batch(yield_and_purity_space):
    class ExplodingBackend:
        def evaluate(self, assignment, output_names=None):
            if assignment["v"] > 0.5:
                raise RuntimeError("boom")
            return {"yield": [0.8, 0.9], "purity": 0.99}

    parameter_space = ParameterSpace()
    parameter_space.add_parameter(RangedParameter("v", float, lb=0.0, ub=1.0))
    problem = Problem(
        parameter_space, yield_and_purity_space, backend=ExplodingBackend()
    )
    results = problem.evaluate_batch([{"v": 0.2}, {"v": 0.8}, {"v": 0.2}])
    np.testing.assert_array_equal(results[0]["yield"], [0.8, 0.9])
    np.testing.assert_array_equal(results[2]["yield"], [0.8, 0.9])
    assert list(results[1]) == ["yield", "purity"]
    for failure in results[1].values():
        assert isinstance(failure, EvaluationFailure)
        assert "boom" in failure.reason


def test_evaluate_batch_failing_row_reports_requested_targets_only(
    yield_and_purity_space,
):
    class ExplodingBackend:
        def evaluate(self, assignment, output_names=None):
            raise RuntimeError("boom")

    problem = Problem(
        metric_space=yield_and_purity_space, backend=ExplodingBackend()
    )
    results = problem.evaluate_batch([{}], output_names=["purity"])
    assert list(results[0]) == ["purity"]


def test_evaluate_batch_dispatches_rows_via_parallelization_backend(
    squared_metric_problem,
):
    backend = RecordingParallelBackend()
    assignments = [{"v": 0.2}, {"v": 0.5}]
    results = squared_metric_problem.evaluate_batch(
        assignments, parallelization_backend=backend
    )
    assert backend.batches == [assignments]
    assert results[1]["squared"] == pytest.approx(0.25)


def test_evaluate_batch_reuses_cache_across_sequential_calls():
    """A later batch must reuse results computed by an earlier one.

    Guards the in-process cache persistence that lets sequential batch
    evaluations reuse previously computed results.  This is the property that
    makes disabling the process-shared cache (``shared=False``) free of cost
    for sequential use.
    """
    call_count = 0

    def expensive(assignment):
        nonlocal call_count
        call_count += 1
        return assignment["v"] ** 2

    parameter_space = ParameterSpace()
    parameter_space.add_parameter(RangedParameter("v", float, lb=0.0, ub=1.0))
    pipeline = EvaluationPipeline(parameter_space)
    pipeline.add_evaluator(expensive, output_name="squared")
    metric_space = MetricSpace()
    metric_space.add_objective(Metric("squared"))
    problem = Problem(parameter_space, metric_space, backend=pipeline)

    problem.evaluate_batch([{"v": 0.2}, {"v": 0.5}])
    assert call_count == 2
    # Second batch: 0.2 repeats the first batch (cache hit), 0.7 is new.
    problem.evaluate_batch([{"v": 0.2}, {"v": 0.7}])
    assert call_count == 3


def test_evaluate_batch_unknown_target_raises_before_dispatch(
    yield_and_purity_space,
):
    problem = Problem(
        metric_space=yield_and_purity_space, backend=StubBackend({})
    )
    with pytest.raises(ValueError, match="Unknown output name"):
        problem.evaluate_batch([{}], output_names=["nope"])


def test_evaluate_batch_without_backend_raises(yield_and_purity_space):
    problem = Problem(metric_space=yield_and_purity_space)
    with pytest.raises(RuntimeError, match="backend"):
        problem.evaluate_batch([{}])


# ── case identity in per-case metrics ───────────────────────────────────────


class ValueEqCase:
    """Case whose ``==`` compares values, so ``==`` cannot tell cases apart."""

    def __init__(self, name, value):
        self.name = name
        self.value = value

    def __eq__(self, other):
        return isinstance(other, ValueEqCase) and self.value == other.value

    __hash__ = None

    def __str__(self):
        return self.name


def _case_value(case):
    """Module-level so that the standard ``pickle`` can serialize it."""
    return case.value


def _case_problem(cases, coords, evaluator=_case_value):
    """Problem with the given cases and one metric ``v`` over ``coords``."""
    parameter_space = ParameterSpace()
    for case in cases:
        parameter_space.add_case(case)
    pipeline = EvaluationPipeline(parameter_space)
    pipeline.add_evaluator(evaluator, output_name="v")
    metric_space = MetricSpace()
    metric_space.add_objective(Metric("v", coords={"case": coords}))
    return Problem(parameter_space, metric_space, backend=pipeline)


def test_same_named_cases_select_their_own_values():
    a1, a2 = NamedModel("a", 1.0), NamedModel("a", 2.0)
    problem = _case_problem([a1, a2], [a1, a2])
    np.testing.assert_allclose(problem.evaluate({})["v"], [1.0, 2.0])


def test_rename_after_registration_keeps_selection():
    m1, m2 = NamedModel("m1", 1.0), NamedModel("m2", 2.0)
    problem = _case_problem([m1, m2], [m1, m2])
    m1.name = "renamed"
    np.testing.assert_allclose(problem.evaluate({})["v"], [1.0, 2.0])


def test_rename_onto_another_cases_name_keeps_selection():
    m1, m2 = NamedModel("m1", 1.0), NamedModel("m2", 2.0)
    problem = _case_problem([m1, m2], [m1, m2])
    m1.name = "m2"
    np.testing.assert_allclose(problem.evaluate({})["v"], [1.0, 2.0])


def test_value_equal_cases_are_told_apart_by_identity():
    c1, c2 = ValueEqCase("c1", 1.0), ValueEqCase("c2", 1.0)
    assert c1 == c2
    problem = _case_problem([c1, c2], [c2])
    # Evaluate with different values to see which case was selected.
    c2.value = 5.0
    assert c1 != c2
    np.testing.assert_allclose(problem.evaluate({})["v"], [5.0])


def test_subset_in_reversed_order():
    m1, m2, m3 = (NamedModel(f"m{i}", float(i)) for i in (1, 2, 3))
    problem = _case_problem([m1, m2, m3], [m3, m1])
    np.testing.assert_allclose(problem.evaluate({})["v"], [3.0, 1.0])


def test_unregistered_case_is_rejected():
    m1, m2 = NamedModel("m1", 1.0), NamedModel("m2", 2.0)
    problem = _case_problem([m1, m2], [m1, NamedModel("m1", 1.0)])
    with pytest.raises(ValueError, match="not registered"):
        problem.evaluate({})


def test_repeated_case_is_rejected():
    m1, m2 = NamedModel("m1", 1.0), NamedModel("m2", 2.0)
    problem = _case_problem([m1, m2], [m1, m1])
    with pytest.raises(ValueError, match="more than once"):
        problem.evaluate({})


def test_wrong_length_backend_result_is_rejected():
    m1, m2 = NamedModel("m1", 1.0), NamedModel("m2", 2.0)
    problem = _case_problem([m1, m2], [m1, m2])
    metric = problem._metric_space.metrics[0]
    with pytest.raises(ValueError, match="per-case result"):
        problem._reduce_per_case(metric, [1.0])


def test_single_registered_case_is_checked_like_any_other():
    m1 = NamedModel("m1", 1.0)
    problem = _case_problem([m1], [m1])
    np.testing.assert_allclose(problem.evaluate({})["v"], [1.0])

    problem = _case_problem([m1], [NamedModel("m1", 1.0)])
    with pytest.raises(ValueError, match="not registered"):
        problem.evaluate({})


def test_single_registered_case_with_vector_value():
    m1 = NamedModel("m1", 1.0)
    parameter_space = ParameterSpace()
    parameter_space.add_case(m1)
    pipeline = EvaluationPipeline(parameter_space)
    pipeline.add_evaluator(lambda case: [case.value, 10 * case.value], output_name="v")
    metric_space = MetricSpace()
    metric_space.add_objective(
        Metric(
            "v", coords={"case": [m1], "entry": ["a", "b"]}
        )
    )
    problem = Problem(parameter_space, metric_space, backend=pipeline)
    np.testing.assert_allclose(problem.evaluate({})["v"], [[1.0, 10.0]])


def test_problem_pickles_with_case_identity():
    import pickle

    a1, a2 = NamedModel("a", 1.0), NamedModel("a", 2.0)
    problem = pickle.loads(pickle.dumps(_case_problem([a1, a2], [a2, a1])))
    np.testing.assert_allclose(problem.evaluate({})["v"], [2.0, 1.0])


def test_process_backend_keeps_case_identity():
    from CADETProcess.optimization import Joblib

    a1, a2 = NamedModel("a", 1.0), NamedModel("a", 2.0)
    problem = _case_problem([a1, a2], [a2, a1])
    results = problem.evaluate_batch(
        [{}, {}], parallelization_backend=Joblib(n_cores=2)
    )
    for result in results:
        np.testing.assert_allclose(result["v"], [2.0, 1.0])


# ── Assignment preparation ────────────────────────────────────────────────────


class RecordingBackend:
    """Backend recording every assignment it receives; returns constant output."""

    def __init__(self):
        self.received = []

    def evaluate(self, assignment, output_names=None):
        self.received.append(dict(assignment))
        return {"out": 0.0}


def test_every_backend_receives_the_prepared_assignment():
    """A pipeline and another backend evaluate the same rounded point, and the
    dependent value the pipeline writes follows from that point."""
    model = Model()
    parameter_space = ParameterSpace()
    parameter_space.add_case(model)
    v = RangedParameter("v", float, lb=0.0, ub=2.0, significant_digits=2)
    w = RangedParameter("w", float, lb=0.0, ub=4.0)
    parameter_space.add_parameter(v)
    parameter_space.add_parameter(w, path="value")
    parameter_space.add_dependency(w, [v], transform=lambda x: 2 * x)

    pipeline = EvaluationPipeline(parameter_space)
    pipeline.add_evaluator(lambda model: model.value, output_name="out")
    metric_space = MetricSpace()
    metric_space.add_metric(Metric("out"))
    problem = Problem(parameter_space, metric_space, backend=pipeline)
    recording = RecordingBackend()

    assert problem.evaluate({"v": 1.234})["out"] == pytest.approx(2.4)
    problem.with_evaluator(recording).evaluate({"v": 1.234})
    assert recording.received == [{"v": 1.2}]
    assert model.value == parameter_space.resolve(recording.received[0])["w"]


def test_evaluate_fails_candidate_outside_bounds_before_the_backend():
    """A value outside its bounds is a failed candidate (CADETProcessError),
    not a bug, and never reaches the backend."""
    parameter_space = ParameterSpace()
    parameter_space.add_parameter(RangedParameter("v", float, lb=0.0, ub=1.0))
    metric_space = MetricSpace()
    metric_space.add_metric(Metric("out"))
    recording = RecordingBackend()
    problem = Problem(parameter_space, metric_space, backend=recording)
    with pytest.raises(CADETProcessError, match="outside the parameter bounds"):
        problem.evaluate({"v": 1.5})
    assert recording.received == []


def test_evaluate_fails_candidate_outside_bounds_before_its_dependencies_run():
    """An independent value outside its bounds fails the candidate even when a
    dependency is undefined there (``w = sqrt(v)`` for ``v < 0``)."""
    parameter_space = ParameterSpace()
    v = RangedParameter("v", float, lb=0.1, ub=2.0)
    w = RangedParameter("w", float, lb=0.0, ub=2.0)
    parameter_space.add_parameter(v)
    parameter_space.add_parameter(w)
    parameter_space.add_dependency(w, [v], transform=math.sqrt)
    metric_space = MetricSpace()
    metric_space.add_metric(Metric("out"))
    recording = RecordingBackend()
    problem = Problem(parameter_space, metric_space, backend=recording)
    with pytest.raises(CADETProcessError, match="outside the parameter bounds"):
        problem.evaluate({"v": -0.1})
    assert recording.received == []


def test_evaluate_keeps_exception_of_dependency_inside_bounds():
    """A dependency raising for values inside the bounds is a bug and keeps
    its exception."""
    parameter_space = ParameterSpace()
    v = RangedParameter("v", float, lb=0.0, ub=2.0)
    w = RangedParameter("w", float, lb=0.0, ub=2.0)
    parameter_space.add_parameter(v)
    parameter_space.add_parameter(w)
    parameter_space.add_dependency(w, [v], transform=lambda x: 1 / x)
    metric_space = MetricSpace()
    metric_space.add_metric(Metric("out"))
    problem = Problem(parameter_space, metric_space, backend=RecordingBackend())
    with pytest.raises(ZeroDivisionError):
        problem.evaluate({"v": 0.0})


# ── Trial-point preparation (#51) ─────────────────────────────────────────────
# What happens to each kind of proposed value is tabulated in
# tests/parameter_space/test_value_preparation.py.


def _recording_problem(parameter):
    """Problem over one parameter whose pipeline records every simulated value."""
    model = Model()
    parameter_space = ParameterSpace()
    parameter_space.add_case(model)
    parameter_space.add_parameter(parameter, path="value")
    simulated = []

    def simulate(model):
        simulated.append(model.value)
        return model.value

    pipeline = EvaluationPipeline(parameter_space)
    pipeline.add_evaluator(simulate, output_name="out")
    metric_space = MetricSpace()
    metric_space.add_metric(Metric("out"))
    return Problem(parameter_space, metric_space, backend=pipeline), simulated


def test_proposals_rounding_to_one_value_share_the_cache():
    parameter = RangedParameter(
        "v", float, lb=0.0, ub=2.0, significant_digits=2
    )
    problem, simulated = _recording_problem(parameter)
    problem.evaluate({"v": 1.0001})
    problem.evaluate({"v": 1.0002})
    assert simulated == [1.0]
