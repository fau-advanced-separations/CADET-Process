"""
=========================================
Problem (:mod:`CADETProcess.problem`)
=========================================

.. currentmodule:: CADETProcess.problem

``Problem`` is the general problem description, independent of any
optimizer: a ``ParameterSpace`` (input domain), a ``MetricSpace`` (output
declarations), and an ``EvaluationBackend`` that computes the declared
metrics for a named parameter assignment.  It is directly usable for
sensitivity analysis, design-space exploration, surrogate training, and
emulation; ``OptimizationProblem`` extends it with objective/constraint
policy.

Discipline rule: if a sampler or surrogate would not call it, it does not
go on ``Problem``.  Direction-aware evaluation, ``bad_metrics``
substitution, and callbacks belong to ``OptimizationProblem``.

.. autosummary::
    :toctree: generated/

    Problem
    EvaluationBackend

"""  # noqa

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Optional, Protocol, runtime_checkable

import numpy as np

from CADETProcess.evaluation_pipeline import EvaluationFailure
from CADETProcess.metric_space import MetricSpace
from CADETProcess.parameter_space import ParameterSpace

__all__ = ["EvaluationBackend", "Problem"]


@runtime_checkable
class EvaluationBackend(Protocol):
    """Protocol for anything that evaluates a named parameter assignment.

    Satisfied by both ``EvaluationPipeline`` and surrogate models.  The
    returned mapping must contain every metric declared in the problem's
    ``MetricSpace``; additional keys (pipeline intermediates) are allowed.
    """

    def evaluate(
        self,
        assignment: Mapping[str, Any],
        output_names: list[str] | None = None,
    ) -> dict[str, Any]:
        """Compute named outputs for a named parameter assignment.

        Backends may ignore *output_names* and compute everything;
        ``Problem.evaluate`` filters the result either way.
        """
        ...


class Problem:
    """General problem description: parameter space, metric space, backend.

    Concrete and directly usable; samplers and surrogates consume it
    without any optimizer policy.

    Parameters
    ----------
    parameter_space : ParameterSpace, optional
        Input domain.  A fresh empty space is created when omitted.
    metric_space : MetricSpace, optional
        Output declarations.  A fresh empty space is created when omitted.
    backend : EvaluationBackend, optional
        Computes the declared metrics for a named assignment.  ``evaluate``
        raises until a backend is set.
    name : str, optional
        Problem name; used in the string representation.

    Examples
    --------
    >>> problem = Problem(parameter_space, metric_space, backend=pipeline)
    >>> results = problem.evaluate({"length": 0.5})
    >>> surrogate_problem = problem.with_evaluator(surrogate)
    """

    def __init__(
        self,
        parameter_space: Optional[ParameterSpace] = None,
        metric_space: Optional[MetricSpace] = None,
        backend: Optional[EvaluationBackend] = None,
        name: Optional[str] = None,
    ) -> None:
        if parameter_space is None:
            parameter_space = ParameterSpace()
        elif not isinstance(parameter_space, ParameterSpace):
            raise TypeError(
                f"Expected ParameterSpace, got {type(parameter_space).__name__}."
            )
        if metric_space is None:
            metric_space = MetricSpace()
        elif not isinstance(metric_space, MetricSpace):
            raise TypeError(
                f"Expected MetricSpace, got {type(metric_space).__name__}."
            )
        if backend is not None and not isinstance(backend, EvaluationBackend):
            raise TypeError(
                f"Backend {type(backend).__name__} does not satisfy "
                f"EvaluationBackend: it has no evaluate method."
            )
        self._parameter_space = parameter_space
        self._metric_space = metric_space
        self._backend = backend
        self.name = name

    @property
    def parameter_space(self) -> ParameterSpace:
        """Input domain."""
        return self._parameter_space

    @property
    def metric_space(self) -> MetricSpace:
        """Output declarations and annotations."""
        return self._metric_space

    @property
    def backend(self) -> Optional[EvaluationBackend]:
        """Active evaluation backend; None until one is set."""
        return self._backend

    def with_evaluator(self, backend: EvaluationBackend) -> "Problem":
        """Return a new ``Problem`` with *backend* as evaluation backend.

        Non-mutating: the original problem keeps its backend and both share
        the same parameter and metric spaces.  Always returns a plain
        ``Problem``, never a subclass: a surrogate-backed problem carries no
        optimizer policy.
        """
        return Problem(
            parameter_space=self._parameter_space,
            metric_space=self._metric_space,
            backend=backend,
            name=self.name,
        )

    def evaluate(
        self,
        assignment: Mapping[str, Any],
        output_names: list[str] | None = None,
    ) -> dict[str, Any]:
        """Evaluate the declared metrics for a named parameter assignment.

        The assignment is prepared first (``ParameterSpace.prepare``): values
        are rounded to their significant digits and every value, including
        the resolved dependent ones, is validated.  Every backend receives
        the same prepared independent values, so a pipeline and a surrogate
        evaluate the same point.

        Delegates to the backend, then validates each declared metric
        against its declared shape.  Backend outputs that are not declared
        in the metric space (pipeline intermediates) are dropped; declared
        metric names are always passed to the backend as its output_names, so
        undeclared side-effect nodes (callbacks) never execute.
        ``EvaluationFailure`` values pass through unvalidated; substituting
        fallback values is optimizer policy and stays out of ``Problem``.

        A backend evaluating multiple cases returns per-case lists (the
        ``EvaluationPipeline`` convention).  Such values are reduced to the
        metric's declared shape here: the entries belonging to the metric's
        declared ``case`` coordinates are selected and stacked case-major.
        If any selected entry is an ``EvaluationFailure``, the selected
        per-case list passes through unvalidated instead.

        Parameters
        ----------
        assignment : Mapping
            Values for the independent parameters by name, in physical units.
        output_names : list[str], optional
            Declared metric names to evaluate.  `None` evaluates all
            declared metrics.  An empty list requests nothing and returns an
            empty dict.  A pipeline backend only executes the subgraph the
            requested metrics need.

        Returns
        -------
        dict[str, Any]
            Requested metrics in registration order; values are arrays in
            canonical shape, ``EvaluationFailure``, or a per-case list
            containing at least one ``EvaluationFailure``.

        Raises
        ------
        RuntimeError
            If no backend is set.
        CADETProcessError
            If a value lies outside its parameter's bounds by more than
            round-off: the candidate is outside the search space.
        ValueError
            If no metrics are declared and *output_names* is `None`,
            *output_names* contains an undeclared name, the assignment
            violates the input contract or a parameter's domain, the backend
            result misses a declared metric, or a value does not match its
            declared shape.
        """
        if self._backend is None:
            raise RuntimeError(
                "Problem has no evaluation backend.  Construct with backend=... "
                "or use with_evaluator."
            )
        metrics = self._metric_space.metrics
        if output_names is None and not metrics:
            raise ValueError(
                "The metric space declares no metrics, so there is nothing to "
                "evaluate; pass output_names=[] to request no outputs explicitly."
            )
        if output_names is not None:
            declared = {m.name for m in metrics}
            unknown = [t for t in output_names if t not in declared]
            if unknown:
                raise ValueError(f"Unknown output name(s): {unknown}")
            requested = set(output_names)
            metrics = [m for m in metrics if m.name in requested]
        if not metrics:
            return {}
        assignment = self._prepare(assignment)
        raw = self._backend.evaluate(assignment, output_names=[m.name for m in metrics])
        results: dict[str, Any] = {}
        for metric in metrics:
            if metric.name not in raw:
                raise ValueError(
                    f"Backend result is missing declared metric {metric.name!r}."
                )
            value = raw[metric.name]
            has_case_dim = (
                metric.coords is not None and "case" in metric.coords
            )
            if isinstance(value, EvaluationFailure):
                results[metric.name] = value
            elif has_case_dim and len(self._parameter_space.cases) == 1:
                # A single registered case returns its value unwrapped, so a
                # per-case vector is indistinguishable from a list of cases.
                results[metric.name] = self._reduce_per_case(metric, [value])
            elif has_case_dim and isinstance(value, list):
                results[metric.name] = self._reduce_per_case(metric, value)
            elif (
                isinstance(value, list)
                and any(isinstance(v, EvaluationFailure) for v in value)
            ):
                # Per-case failures for a metric that declares no case
                # dimension: the backend fanned out over cases the metric
                # does not know about.
                raise ValueError(
                    f"Metric {metric.name!r} declares no case "
                    f"dimension but the backend returned per-case results. "
                    f"Declare a case dimension on the metric to represent "
                    f"per-case failures."
                )
            else:
                results[metric.name] = metric.validate(value)
        return results

    def evaluate_batch(
        self,
        assignments: Sequence[Mapping[str, Any]],
        output_names: list[str] | None = None,
        parallelization_backend: Any = None,
    ) -> list[dict[str, Any]]:
        """Evaluate the declared metrics for a batch of named assignments.

        Uniform batch entry point: optimizers, samplers, and surrogate
        trainers all dispatch populations through this method.  Each
        assignment is evaluated via ``evaluate``; a row whose evaluation
        raises yields an ``EvaluationFailure`` for every requested target
        instead of aborting the batch.  Substituting fallback values for
        failures remains caller policy.

        Parameters
        ----------
        assignments : Sequence[Mapping]
            One named parameter assignment per row, in physical units.
        output_names : list[str], optional
            Declared metric names to evaluate.  `None` evaluates all
            declared metrics.
        parallelization_backend : ParallelizationBackendBase, optional
            When provided, rows are dispatched via ``backend.evaluate``.
            When None, evaluation is sequential.

        Returns
        -------
        list[dict[str, Any]]
            One result mapping per assignment, in input order.

        Raises
        ------
        RuntimeError
            If no backend is set.
        ValueError
            If *output_names* contains an undeclared name.
        """
        if self._backend is None:
            raise RuntimeError(
                "Problem has no evaluation backend.  Construct with backend=... "
                "or use with_evaluator."
            )
        declared = [m.name for m in self._metric_space.metrics]
        if output_names is not None:
            unknown = [t for t in output_names if t not in declared]
            if unknown:
                raise ValueError(f"Unknown output name(s): {unknown}")
        names = output_names if output_names is not None else declared

        def _evaluate_one(assignment: Mapping[str, Any]) -> dict[str, Any]:
            try:
                return self.evaluate(assignment, output_names=output_names)
            except Exception as e:
                return {
                    name: EvaluationFailure(stage=name, reason=str(e), exc=e)
                    for name in names
                }

        assignments = list(assignments)
        if parallelization_backend is None:
            return [_evaluate_one(assignment) for assignment in assignments]
        return list(parallelization_backend.evaluate(_evaluate_one, assignments))

    def _prepare(self, assignment: Mapping[str, Any]) -> dict[str, Any]:
        """Prepare *assignment*; a value outside its bounds fails the candidate.

        A value outside its bounds (round-off is already moved onto the bound
        by ``RangedParameter.clip_round_off``) means the candidate lies
        outside the search space, an expected outcome of a search rather than
        a bug, so it raises ``CADETProcessError`` and an optimizer scores the
        candidate as failed.  Each value is checked as it is resolved, before
        any dependency consumes it, since a dependency may be undefined
        outside the bounds (``sqrt`` of a negative value), also deep in a
        chain; an exception a dependency raises for values inside the bounds
        keeps its exception, as does every other rejection (unknown names,
        wrong types).
        """
        space = self._parameter_space
        space._resolve(assignment, outside="raise")
        return space.prepare(assignment)

    def _reduce_per_case(self, metric: Any, values: list[Any]) -> Any:
        """Reduce a per-case result list to the metric's declared shape.

        The list is indexed by the parameter space's registered cases; the
        metric's ``case`` coordinates are case objects and select the entries
        it covers.  Cases are matched by identity (``is``), never by name or
        equality, since names repeat and change after registration.
        Failures keep per-case granularity so the optimizer layer can
        substitute fallbacks per case.

        Each case's value must have exactly the metric's shape without the
        case axis, with its axes and entries in the declared order.  Values
        are never reshaped: equal sizes do not imply equal layouts.  A
        permutation that preserves the shape, such as a transposed square
        array or components in another order, cannot be detected and is the
        evaluator's responsibility.

        Raises
        ------
        ValueError
            If a declared case is not registered, a case is declared twice,
            *values* does not hold one entry per registered case, or a
            successful case's value cannot be converted to a float array or
            does not have the declared shape, also when another case failed.
        """
        cases = self._parameter_space.cases
        if len(values) != len(cases):
            raise ValueError(
                f"Metric {metric.name!r}: backend returned {len(values)} "
                f"per-case result(s) for {len(cases)} registered case(s)."
            )
        positions = []
        for coord in metric.coords["case"]:
            matches = [i for i, case in enumerate(cases) if case is coord]
            if not matches:
                raise ValueError(
                    f"Metric {metric.name!r}: declared case {str(coord)!r} "
                    f"({type(coord).__name__}) is not registered."
                )
            positions.append(matches[0])
        if len(set(positions)) != len(positions):
            raise ValueError(
                f"Metric {metric.name!r}: a case is declared more than once."
            )
        selected = [values[i] for i in positions]
        case_axis = list(metric.coords).index("case")
        case_shape = metric.shape[:case_axis] + metric.shape[case_axis + 1:]
        case_dims = tuple(d for d in metric.dims if d != "case")
        arrays = []
        for case, value in zip(metric.coords["case"], selected):
            if isinstance(value, EvaluationFailure):
                continue
            try:
                array = np.asarray(value, dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Metric {metric.name!r}, case {str(case)!r}: value cannot "
                    f"be converted to a float array: {exc}"
                ) from exc
            if array.shape != case_shape:
                raise ValueError(
                    f"Metric {metric.name!r}, case {str(case)!r}: expected "
                    f"shape {case_shape} with dimensions {case_dims}, got "
                    f"shape {array.shape}."
                )
            arrays.append(array)
        # Successful cases are checked first, so a failed case cannot hide a
        # malformed value from another case.
        if len(arrays) < len(selected):
            return selected
        return metric.validate(np.stack(arrays, axis=case_axis))

    def __str__(self) -> str:
        """Return the problem name, falling back to the class name."""
        return self.name if self.name is not None else type(self).__name__

    def __repr__(self) -> str:
        """Return a readable representation."""
        return (
            f"{type(self).__name__}(name={self.name!r}, "
            f"n_parameters={self._parameter_space.n_parameters}, "
            f"n_metrics={self._metric_space.n_metrics}, "
            f"backend={type(self._backend).__name__ if self._backend else None})"
        )
