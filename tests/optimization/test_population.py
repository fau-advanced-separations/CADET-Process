import numpy as np
import pytest
from cadet import H5
from CADETProcess import CADETProcessError
from CADETProcess.metric_space import Metric, MetricSpace
from CADETProcess.optimization import IndividualView, ParetoFront, Population
from CADETProcess.parameter_space import (
    ChoiceParameter,
    LinearConstraint,
    LinearEqualityConstraint,
    ParameterSpace,
    RangedParameter,
)


@pytest.fixture
def objective_space():
    """One scalar minimization objective."""
    space = MetricSpace()
    space.add_objective(Metric("f"))
    return space


@pytest.fixture
def constrained_space():
    """One objective plus one le-constraint with bound 1."""
    space = MetricSpace()
    space.add_objective(Metric("f"))
    space.add_constraint(Metric("g"), bound=1.0, comparison_operator="le")
    return space


@pytest.fixture
def mixed_space():
    """Maximization vector objective, ge-constraint, and a plain output."""
    space = MetricSpace()
    space.add_objective(Metric("yield", n_metrics=2), minimize=False)
    space.add_constraint(Metric("purity"), bound=0.95, comparison_operator="ge")
    space.add_metric(Metric("cost"))
    return space


@pytest.fixture
def population(objective_space):
    return Population(
        X={"var_0": [1.0, 2.0, 1.001], "var_1": [2.0, 3.0, 2.0]},
        metrics={"f": [-1.0, -2.0, -1.001]},
        metric_space=objective_space,
    )


@pytest.fixture
def constrained_population(constrained_space):
    return Population(
        X={"var_0": [1.0, 2.0], "var_1": [2.0, 3.0]},
        metrics={"f": [-1.0, -2.0], "g": [3.0, 0.0]},
        metric_space=constrained_space,
    )


@pytest.fixture
def mixed_population(mixed_space):
    return Population.from_records(
        [
            {
                "X": {"flow": 1.2, "resin": "A"},
                "metrics": {"yield": [0.8, 0.9], "purity": 0.97, "cost": 3.0},
            },
            {
                "X": {"flow": 1.5, "resin": "B"},
                "metrics": {"yield": [0.7, 0.95], "purity": 0.90, "cost": 2.0},
            },
        ],
        metric_space=mixed_space,
    )


# ── Construction and validation ──────────────────────────────────────────────


def test_metric_space_is_required():
    with pytest.raises(TypeError):
        Population(X={"x": [1.0]}, metric_space=None)


def test_undeclared_metric_raises(objective_space):
    with pytest.raises(ValueError, match="not declared"):
        Population(
            X={"x": [1.0]},
            metrics={"unknown": [1.0]},
            metric_space=objective_space,
        )


def test_metric_shape_mismatch_raises(mixed_space):
    with pytest.raises(ValueError, match="expected shape"):
        Population(
            X={"x": [1.0]},
            metrics={"yield": [[0.8, 0.9, 0.7]]},
            metric_space=mixed_space,
        )


def test_column_length_mismatch_raises(objective_space):
    with pytest.raises(ValueError, match="length"):
        Population(
            X={"a": [1.0, 2.0], "b": [1.0]},
            metric_space=objective_space,
        )


def test_metadata_restricted_to_universal_keys(objective_space):
    with pytest.raises(ValueError, match="generation"):
        Population(
            X={"x": [1.0]},
            metadata={"generation": [1]},
            metric_space=objective_space,
        )


def test_metadata_timestamp_roundtrip(objective_space):
    pop = Population(
        X={"x": [1.0]},
        metrics={"f": [0.5]},
        metadata={"timestamp": [123.0], "evaluation_time": [1.5]},
        metric_space=objective_space,
    )
    assert pop[0].metadata == {"timestamp": 123.0, "evaluation_time": 1.5}


def test_from_sample_creates_one_row(objective_space):
    pop = Population.from_sample(
        {"x": 1.0}, metrics={"f": 0.5}, metric_space=objective_space
    )
    assert len(pop) == 1
    np.testing.assert_allclose(pop.f, [[0.5]])


def test_empty_population_has_no_rows(objective_space):
    pop = Population.empty(metric_space=objective_space)
    assert len(pop) == 0


def test_columns_are_read_only(population):
    with pytest.raises(ValueError):
        population.X["var_0"][0] = 99.0
    with pytest.raises(ValueError):
        population.metrics["f"][0] = 99.0


# ── Indexing ──────────────────────────────────────────────────────────────────


def test_scalar_index_returns_view(population):
    view = population[0]
    assert isinstance(view, IndividualView)
    assert view.X == {"var_0": 1.0, "var_1": 2.0}
    np.testing.assert_allclose(view.metrics["f"], -1.0)


def test_slice_and_mask_return_population(population):
    assert isinstance(population[0:2], Population)
    assert len(population[0:2]) == 2
    mask = np.array([True, False, True])
    assert len(population[mask]) == 2
    assert len(population[[1]]) == 1


def test_view_as_population_is_one_row(population):
    one = population[1].as_population()
    assert isinstance(one, Population)
    assert len(one) == 1
    np.testing.assert_allclose(one.f, [[-2.0]])


def test_view_as_record_roundtrips(objective_space, population):
    record = population[0].as_record()
    rebuilt = Population.from_records([record], metric_space=objective_space)
    np.testing.assert_allclose(rebuilt.f, [[-1.0]])


def test_iteration_yields_views(population):
    views = list(population)
    assert len(views) == 3
    assert all(isinstance(v, IndividualView) for v in views)


# ── Identity (id) ─────────────────────────────────────────────────────────────


def test_id_matches_between_view_and_population(population):
    """IndividualView.id and Population.ids must agree for the same row."""
    for i, view in enumerate(population):
        assert view.id == population.ids[i]


def test_id_is_deterministic(objective_space):
    """Identical parameter values, even across separate populations, share an id."""
    pop_a = Population(
        X={"var_0": [1.0], "var_1": [2.0]},
        metrics={"f": [-1.0]},
        metric_space=objective_space,
    )
    pop_b = Population(
        X={"var_0": [1.0], "var_1": [2.0]},
        metrics={"f": [-9.0]},
        metric_space=objective_space,
    )
    assert pop_a[0].id == pop_b[0].id


def test_id_differs_for_different_rows(population):
    assert population[0].id != population[1].id


def test_id_short_is_prefix_of_id(population):
    view = population[0]
    assert view.id_short == view.id[:7]
    assert len(view.id_short) == 7


def test_id_handles_categorical_columns(mixed_population):
    """Object-dtype (categorical) parameter columns must not hash pointer bytes."""
    assert mixed_population[0].id != mixed_population[1].id


def test_id_is_deterministic_for_categorical_columns(mixed_space):
    """Same categorical value in two independently-built populations must
    yield the same id.

    A naive ``ndarray.tobytes()`` on an object-dtype row hashes Python object
    pointers rather than values, which would pass within a single population
    (same underlying objects) but fail here, since the two rows are distinct
    Python string objects with the same value.
    """
    pop_a = Population.from_records(
        [{"X": {"flow": 1.2, "resin": "A"},
          "metrics": {"yield": [0.8, 0.9], "purity": 0.97, "cost": 3.0}}],
        metric_space=mixed_space,
    )
    pop_b = Population.from_records(
        [{"X": {"flow": 1.2, "resin": "A"},
          "metrics": {"yield": [0.1, 0.2], "purity": 0.50, "cost": 9.0}}],
        metric_space=mixed_space,
    )
    assert pop_a[0].id == pop_b[0].id


# ── Value matching ────────────────────────────────────────────────────────────


def test_index_of_exact_match(population):
    assert population.index_of([2.0, 3.0]) == 1
    assert population.index_of({"var_0": 2.0, "var_1": 3.0}) == 1


def test_index_of_no_match_raises(population):
    with pytest.raises(KeyError):
        population.index_of([9.0, 9.0])


def test_contains_uses_exact_values(population):
    assert [1.0, 2.0] in population
    assert [1.0000001, 2.0] not in population


def test_drop_duplicates_keeps_first(objective_space):
    pop = Population(
        X={"x": [1.0, 2.0, 1.0]},
        metrics={"f": [0.1, 0.2, 0.3]},
        metric_space=objective_space,
    )
    deduped = pop.drop_duplicates()
    assert len(deduped) == 2
    np.testing.assert_allclose(deduped.metrics["f"], [0.1, 0.2])


# ── Concat ────────────────────────────────────────────────────────────────────


def test_concat_stacks_rows(population):
    combined = Population.concat([population, population[[0]]])
    assert len(combined) == 4
    np.testing.assert_allclose(combined.X["var_0"][-1], 1.0)


def test_concat_mismatched_columns_raises(objective_space):
    p1 = Population(X={"a": [1.0]}, metric_space=objective_space)
    p2 = Population(X={"b": [1.0]}, metric_space=objective_space)
    with pytest.raises(CADETProcessError):
        Population.concat([p1, p2])


def _single_row(metric_space):
    return Population(X={"a": [1.0]}, metrics={"f": [5.0]}, metric_space=metric_space)


def test_concat_accepts_equal_declarations_in_separate_spaces():
    first, second = MetricSpace(), MetricSpace()
    for space in (first, second):
        space.add_objective(Metric("f"), minimize=False)

    combined = Population.concat([_single_row(first), _single_row(second)])

    np.testing.assert_allclose(combined.f_minimized, [[-5.0], [-5.0]])


def test_concat_rejects_other_objective_direction():
    """A maximized row would be re-judged as minimized against the first space."""
    minimizing, maximizing = MetricSpace(), MetricSpace()
    minimizing.add_objective(Metric("f"))
    maximizing.add_objective(Metric("f"), minimize=False)

    with pytest.raises(CADETProcessError, match="not compatible"):
        Population.concat([_single_row(minimizing), _single_row(maximizing)])


def test_concat_rejects_other_constraint_bound():
    loose, tight = MetricSpace(), MetricSpace()
    loose.add_constraint(Metric("f"), bound=10.0)
    tight.add_constraint(Metric("f"), bound=1.0)

    with pytest.raises(CADETProcessError, match="not compatible"):
        Population.concat([_single_row(loose), _single_row(tight)])


def test_concat_rejects_other_parameter_bounds(objective_space):
    """Bound violations would be measured against the first space's bounds."""
    narrow, wide = ParameterSpace(), ParameterSpace()
    narrow.add_parameter(RangedParameter("a", lb=0.0, ub=1.0))
    wide.add_parameter(RangedParameter("a", lb=0.0, ub=10.0))

    def row(parameter_space):
        return Population(
            X={"a": [5.0]},
            metrics={"f": [1.0]},
            metric_space=objective_space,
            parameter_space=parameter_space,
        )

    with pytest.raises(CADETProcessError, match="Parameter spaces are not"):
        Population.concat([row(wide), row(narrow)])


def test_concat_compares_registered_cases_by_identity_and_order(objective_space):
    class Case:
        def __str__(self):
            return "Run"

    def row(*cases):
        space = ParameterSpace()
        space.add_parameter(RangedParameter("a", lb=0, ub=2))
        for case in cases:
            space.add_case(case)
        return Population(
            X={"a": [1.0]},
            metrics={"f": [1.0]},
            metric_space=objective_space,
            parameter_space=space,
        )

    first, second = Case(), Case()
    original = row(first, second)
    assert len(Population.concat([original, row(first, second)])) == 2

    for other in (row(Case(), second), row(second, first), row(first)):
        with pytest.raises(CADETProcessError, match="registered cases differ"):
            Population.concat([original, other])


def test_concat_rejects_integer_and_string_choices(objective_space):
    def row(choice):
        space = ParameterSpace()
        space.add_parameter(ChoiceParameter("a", [choice]))
        return Population(
            X={"a": [choice]},
            metrics={"f": [1.0]},
            metric_space=objective_space,
            parameter_space=space,
        )

    with pytest.raises(CADETProcessError, match="Parameter spaces are not"):
        Population.concat([row(1), row("1")])


@pytest.mark.parametrize(
    "choices", [["ä", "β"], [1, 2], [1.5, 2.5], [False, True]]
)
def test_population_round_trips_typed_choices(choices, objective_space, tmp_path):
    space = ParameterSpace()
    space.add_parameter(ChoiceParameter("a", choices))
    original = Population(
        X={"a": choices},
        metrics={"f": [1.0, 1.0]},
        metric_space=objective_space,
        parameter_space=space,
    )
    checkpoint = H5()
    checkpoint.filename = tmp_path / "population.h5"
    checkpoint.root = original.to_dict()
    checkpoint.save()
    if hasattr(checkpoint, "load_from_file"):
        checkpoint.load_from_file()
    else:
        checkpoint.load()

    restored = Population.from_dict(
        checkpoint.root, metric_space=objective_space, parameter_space=space
    )

    assert restored.X["a"].tolist() == choices
    assert [type(value) for value in restored.X["a"].tolist()] == [
        type(value) for value in choices
    ]
    assert restored.is_feasible().all()
    combined = Population.concat([restored[:1], restored[1:]])
    assert combined.x[:, 0].tolist() == choices
    assert combined.x_independent[:, 0].tolist() == choices
    assert not combined.is_similar(0, 1, tol=1.0)


def test_concat_rejects_integer_and_string_metric_coordinates():
    def row(coordinate):
        space = MetricSpace()
        space.add_objective(Metric("f", coords={"stage": [coordinate]}))
        return Population(X={"a": [1.0]}, metrics={"f": [[5.0]]}, metric_space=space)

    numeric = row(1)
    stored = numeric.to_dict()["metric_space"]["metrics"]["0"]
    assert stored["coords"] == {"stage": ["1"]}
    with pytest.raises(CADETProcessError, match="Metric spaces are not"):
        Population.concat([numeric, row("1")])


def test_concat_ignores_empty(objective_space, population):
    combined = Population.concat(
        [Population.empty(metric_space=objective_space), population]
    )
    assert len(combined) == 3


# ── Projections ───────────────────────────────────────────────────────────────


def test_x_projection_column_order(population):
    np.testing.assert_allclose(
        population.x,
        [[1.0, 2.0], [2.0, 3.0], [1.001, 2.0]],
    )


def test_x_projection_holds_categoricals(mixed_population):
    x = mixed_population.x
    assert x.dtype == object
    assert x[0, 1] == "A"


def test_f_direction_projections(mixed_population):
    # yield is a maximization objective: f is raw, f_minimized is negated
    np.testing.assert_allclose(mixed_population.f, [[0.8, 0.9], [0.7, 0.95]])
    np.testing.assert_allclose(
        mixed_population.f_minimized, [[-0.8, -0.9], [-0.7, -0.95]]
    )
    np.testing.assert_allclose(mixed_population.f_best, [0.8, 0.95])


def test_f_statistics(constrained_population):
    np.testing.assert_allclose(constrained_population.f_min, [-2.0])
    np.testing.assert_allclose(constrained_population.f_max, [-1.0])
    np.testing.assert_allclose(constrained_population.f_avg, [-1.5])


def test_g_and_cv_nonlincon(constrained_population):
    np.testing.assert_allclose(constrained_population.g, [[3.0], [0.0]])
    # le-constraint with bound 1: cv = g - 1
    np.testing.assert_allclose(
        constrained_population.cv_nonlincon, [[2.0], [-1.0]]
    )


def test_cv_nonlincon_ge_constraint(mixed_population):
    # ge-constraint with bound 0.95: cv = 0.95 - purity
    np.testing.assert_allclose(
        mixed_population.cv_nonlincon, [[-0.02], [0.05]], atol=1e-12
    )


def test_plain_metrics_are_unannotated_only(mixed_population):
    assert mixed_population.plain_metric_labels == ["cost"]
    np.testing.assert_allclose(mixed_population.plain_metrics, [[3.0], [2.0]])


def test_empty_projections_have_zero_width(objective_space):
    pop = Population(
        X={"x": [1.0]}, metrics={"f": [0.5]}, metric_space=objective_space
    )
    assert pop.g.shape == (1, 0)
    assert pop.cv_nonlincon.shape == (1, 0)
    assert pop.plain_metrics.shape == (1, 0)


# ── Feasibility ───────────────────────────────────────────────────────────────


def test_is_feasible_from_nonlinear_constraints(mixed_population):
    np.testing.assert_array_equal(
        mixed_population.is_feasible(), [True, False]
    )


def test_is_feasible_respects_tolerance(mixed_population):
    np.testing.assert_array_equal(
        mixed_population.is_feasible(cv_nonlincon_tol=0.1), [True, True]
    )


def test_feasible_infeasible_split(mixed_population):
    assert len(mixed_population.feasible) == 1
    assert len(mixed_population.infeasible) == 1
    assert mixed_population.feasible.X["resin"][0] == "A"


@pytest.fixture
def mixed_parameter_space():
    """Numeric, categorical and dependent parameters with linear constraints."""
    space = ParameterSpace()
    flow = RangedParameter("flow", lb=0.0, ub=2.0)
    resin = ChoiceParameter("resin", ["A", "B"])
    length = RangedParameter("length", lb=0.0, ub=1.0)
    volume = RangedParameter("volume", lb=0.0, ub=2.0)
    for p in (flow, resin, length, volume):
        space.add_parameter(p)
    space.add_dependency(volume, [length], lambda x: 2 * x)
    space.add_linear_constraint(
        LinearConstraint([flow, length], lhs=[1, 1], b=2.0)
    )
    space.add_linear_equality_constraint(
        LinearEqualityConstraint([flow, length], lhs=[1, -1], b=0.5)
    )
    return space


def test_parameter_side_violations_with_categorical(
    objective_space, mixed_parameter_space
):
    """Bounds and linear constraints are measured on named values."""
    pop = Population(
        X={
            "flow": [1.0, 2.5],
            "resin": ["A", "B"],
            "length": [0.5, 0.5],
            "volume": [1.0, 1.0],
        },
        metrics={"f": [0.0, 0.0]},
        metric_space=objective_space,
        parameter_space=mixed_parameter_space,
    )

    np.testing.assert_allclose(
        pop.cv_bounds,
        [
            [-1.0, -0.5, -1.0, -1.0, -0.5, -1.0],
            [-2.5, -0.5, -1.0, 0.5, -0.5, -1.0],
        ],
    )
    np.testing.assert_allclose(pop.cv_lincon, [[-0.5], [1.0]])
    np.testing.assert_allclose(pop.cv_lineqcon, [[0.0], [1.5]])
    np.testing.assert_array_equal(pop.is_feasible(), [True, False])


def test_is_feasible_rejects_values_outside_parameter_domain(objective_space):
    """An unknown category or a non-integer value is infeasible, as in ParameterSpace."""
    space = ParameterSpace()
    space.add_parameter(ChoiceParameter("resin", ["A", "B"]))
    space.add_parameter(RangedParameter("n_col", int, lb=1, ub=100))
    pop = Population(
        X={"resin": ["A", "C", "A"], "n_col": [25, 25, 25.5]},
        metrics={"f": [0.0, 0.0, 0.0]},
        metric_space=objective_space,
        parameter_space=space,
    )
    np.testing.assert_array_equal(pop.is_feasible(), [True, False, False])


# ── Dominance and similarity ──────────────────────────────────────────────────


def test_dominates_reads_direction_from_metric_space(mixed_space):
    pop = Population.from_records(
        [
            {"X": {"flow": 1.0, "resin": "A"},
             "metrics": {"yield": [0.9, 0.9], "purity": 0.99, "cost": 1.0}},
            {"X": {"flow": 2.0, "resin": "A"},
             "metrics": {"yield": [0.8, 0.8], "purity": 0.99, "cost": 1.0}},
        ],
        metric_space=mixed_space,
    )
    # Higher yield wins because the objective is a maximization.
    assert pop.dominates(0, 1)
    assert not pop.dominates(1, 0)


def test_feasible_dominates_infeasible(mixed_population):
    assert mixed_population.dominates(0, 1)
    assert not mixed_population.dominates(1, 0)


def test_no_domination_on_tradeoff(objective_space):
    space = MetricSpace()
    space.add_objective(Metric("f", n_metrics=2))
    pop = Population(
        X={"x": [1.0, 2.0]},
        metrics={"f": [[-1.0, -2.0], [-2.0, -1.0]]},
        metric_space=space,
    )
    assert not pop.dominates(0, 1)
    assert not pop.dominates(1, 0)


def test_is_similar_relative_tolerance(population):
    assert population.is_similar(0, 2, tol=1e-1)
    assert not population.is_similar(0, 2, tol=1e-8)
    assert not population.is_similar(0, 1, tol=1e-1)


def test_drop_similar_removes_near_duplicates(population):
    reduced = population.drop_similar(1e-1)
    assert len(reduced) == 2


# ── ParetoFront ───────────────────────────────────────────────────────────────


def test_pareto_front_keeps_nondominated(objective_space):
    front = ParetoFront(similarity_tol=0, metric_space=objective_space)
    pop = Population(
        X={"x": [1.0, 2.0]},
        metrics={"f": [-1.0, -2.0]},
        metric_space=objective_space,
    )
    new, significant = front.update_population(pop)
    assert significant
    assert len(front) == 1
    np.testing.assert_allclose(front.f, [[-2.0]])


def test_pareto_front_dominated_candidate_rejected(objective_space):
    front = ParetoFront(similarity_tol=0, metric_space=objective_space)
    front.update_population(
        Population(
            X={"x": [1.0]}, metrics={"f": [-2.0]}, metric_space=objective_space
        )
    )
    new, significant = front.update_population(
        Population(
            X={"x": [2.0]}, metrics={"f": [-1.0]}, metric_space=objective_space
        )
    )
    assert len(new) == 0
    assert len(front) == 1
    np.testing.assert_allclose(front.f, [[-2.0]])


def test_pareto_front_multi_objective_tradeoff_kept(mixed_space):
    front = ParetoFront(similarity_tol=0, metric_space=mixed_space)
    pop = Population.from_records(
        [
            {"X": {"flow": 1.0, "resin": "A"},
             "metrics": {"yield": [0.9, 0.7], "purity": 0.99, "cost": 1.0}},
            {"X": {"flow": 2.0, "resin": "B"},
             "metrics": {"yield": [0.7, 0.9], "purity": 0.99, "cost": 1.0}},
        ],
        metric_space=mixed_space,
    )
    front.update_population(pop)
    assert len(front) == 2


def test_pareto_front_exact_duplicate_not_added(objective_space):
    """Re-evaluating a front member must not grow the front.

    Scipy-family adapters report the final point through run_post_processing
    a second time; with similarity_tol=0 the near-duplicate check is disabled,
    so exact value matching must reject the duplicate on its own.
    """
    front = ParetoFront(similarity_tol=0, metric_space=objective_space)
    pop = Population(
        X={"x": [1.0]}, metrics={"f": [-2.0]}, metric_space=objective_space
    )
    front.update_population(pop)
    new, _ = front.update_population(pop)
    assert len(front) == 1
    assert len(new) == 0


def _tied_front(objective_space, similarity_tol):
    """Front fed two designs, x = -1 and x = -2, that tie exactly on f."""
    front = ParetoFront(similarity_tol=similarity_tol, metric_space=objective_space)
    front.update_population(
        Population(
            X={"x": [-1.0, -2.0]}, metrics={"f": [-3.0, -3.0]},
            metric_space=objective_space,
        )
    )
    return front


def test_pareto_front_keeps_designs_tied_on_objectives(objective_space):
    """Neither of two designs with equal objectives beats the other, so both
    are on the front."""
    front = _tied_front(objective_space, similarity_tol=0)
    np.testing.assert_array_equal(front.x.ravel(), [-1.0, -2.0])


def test_pareto_front_similarity_keeps_distinct_tied_designs(objective_space):
    """Similarity filtering removes near-identical designs, not different
    designs that happen to tie on the objective."""
    front = _tied_front(objective_space, similarity_tol=1e-1)
    front.remove_similar()
    np.testing.assert_array_equal(front.x.ravel(), [-1.0, -2.0])


def test_pareto_front_infeasible_fallback(constrained_space):
    """With only infeasible candidates, the least infeasible ones are kept."""
    front = ParetoFront(similarity_tol=0, metric_space=constrained_space)
    pop = Population(
        X={"x": [1.0, 2.0]},
        metrics={"f": [-1.0, -2.0], "g": [3.0, 2.0]},
        metric_space=constrained_space,
    )
    front.update_population(pop)
    assert len(front) == 1
    np.testing.assert_allclose(front.g, [[2.0]])


def test_pareto_front_merge_deduplicates(objective_space, population):
    front = ParetoFront(similarity_tol=0, metric_space=objective_space)
    front.merge(population)
    front.merge(population)
    assert len(front) == 3


# ── Serialization ─────────────────────────────────────────────────────────────


def test_to_dict_from_dict_roundtrip(mixed_population):
    data = mixed_population.to_dict()
    rebuilt = Population.from_dict(data)
    assert len(rebuilt) == 2
    np.testing.assert_allclose(rebuilt.f, mixed_population.f)
    np.testing.assert_allclose(
        rebuilt.cv_nonlincon, mixed_population.cv_nonlincon
    )
    assert rebuilt.metric_space.objective_names == ["yield"]
    assert list(rebuilt.X["resin"]) == ["A", "B"]


def test_from_dict_with_existing_metric_space(mixed_space, mixed_population):
    rebuilt = Population.from_dict(
        mixed_population.to_dict(), metric_space=mixed_space
    )
    assert rebuilt.metric_space is mixed_space


def test_from_dict_restores_declared_column_order(objective_space):
    """HDF5 hands columns back alphabetically; the spaces restore the order."""
    parameter_space = ParameterSpace()
    for name in ("var_1", "var_0"):
        parameter_space.add_parameter(RangedParameter(name, lb=0, ub=10))
    metric_space = MetricSpace()
    metric_space.add_objective(Metric("f"))
    metric_space.add_metric(Metric("cost"))
    data = {
        "X": {"var_0": [1.0], "var_1": [2.0]},
        "metrics": {"cost": [3.0], "f": [4.0]},
    }

    rebuilt = Population.from_dict(
        data, metric_space=metric_space, parameter_space=parameter_space
    )

    assert rebuilt.variable_names == ["var_1", "var_0"]
    np.testing.assert_allclose(rebuilt.x, [[2.0, 1.0]])
    assert list(rebuilt.metrics) == ["f", "cost"]


def test_from_dict_rejects_legacy_format(objective_space):
    with pytest.raises(CADETProcessError, match="predates"):
        Population.from_dict({"individuals": {}, "id": "0"})


def test_pareto_front_to_dict_roundtrip(objective_space):
    front = ParetoFront(similarity_tol=0.5, metric_space=objective_space)
    front.update_population(
        Population(
            X={"x": [1.0]}, metrics={"f": [-2.0]}, metric_space=objective_space
        )
    )
    rebuilt = ParetoFront.from_dict(front.to_dict())
    assert rebuilt.similarity_tol == 0.5
    np.testing.assert_allclose(rebuilt.f, [[-2.0]])


# ── Module-level pairwise plot ───────────────────────────────────────────────


def test_plot_pairwise_all_nonfinite_does_not_raise():
    """plot_pairwise must not crash when all values in a column are non-finite.

    Before the fix, _plot_pairwise_histogram called x.min() on an empty array
    after np.isfinite filtering, raising ValueError.
    """
    import matplotlib
    matplotlib.use("Agg")
    from CADETProcess.optimization.population import plot_pairwise

    data = np.full((4, 2), np.inf)
    plot_pairwise(data, variable_names=["f0", "f1"])


def test_metric_space_spec_restores_axis_order_from_sorted_coords():
    """HDF5 stores groups sorted by key; the stored dims restore the axis order."""
    space = MetricSpace()
    space.add_metric(Metric("v", coords={"stage": ["1", "2", "3"], "case": ["a", "b"]}))
    spec = space.spec()
    metric = spec["metrics"]["0"]
    metric["coords"] = dict(sorted(metric["coords"].items()))

    restored = Population._metric_space_from_spec(spec)

    assert restored.metrics_dict["v"].dims == ("stage", "case")
    assert restored.metrics_dict["v"].shape == (3, 2)


def test_is_feasible_absorbs_rounding_in_equality_residual(
    objective_space, mixed_parameter_space
):
    """flow - length == 0.5 holds up to floating-point rounding at 0.7, 0.2."""
    pop = Population(
        X={"flow": [0.7], "resin": ["A"], "length": [0.2], "volume": [0.4]},
        metrics={"f": [0.0]},
        metric_space=objective_space,
        parameter_space=mixed_parameter_space,
    )
    assert pop.cv_lineqcon[0, 0] > 0
    np.testing.assert_array_equal(pop.is_feasible(), [True])
