"""OptimizationProblem: optimization policy on top of ParameterSpace.

Covers the parameter side (evaluation objects, variables, bounds, linear
constraints, dependencies, transforms, initial value sampling) and the
evaluation side (objectives, nonlinear constraints, callbacks, evaluators).
"""

from __future__ import annotations

import inspect
import logging
import math
import re
import shutil
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional

import numpy as np
import numpy.typing as npt

from CADETProcess import CADETProcessError, log
from CADETProcess.dataStructure.deprecation import deprecated, deprecated_alias
from CADETProcess.dataStructure.nested_dict import attribute_path_exists, check_nested
from CADETProcess.evaluation_pipeline import EvaluationFailure, EvaluationPipeline
from CADETProcess.evaluation_pipeline.pipeline import (
    _EVALUATION_CONTEXTS,
    _TRIAL_CONTEXT,
)
from CADETProcess.metric_space import Metric, MetricSpace
from CADETProcess.optimization.population import Population
from CADETProcess.parameter_space import ParameterSpace
from CADETProcess.parameter_space.constraints import (
    LinearConstraint,
    LinearEqualityConstraint,
)
from CADETProcess.parameter_space.mappers import (
    DotPathMapper,
    IndexedMapper,
    NestedDictMapper,
    ParameterMapperBase,
    make_preprocessing_mapper,
)
from CADETProcess.parameter_space.parameters import (
    ChoiceParameter,
    ParameterBase,
    RangedParameter,
)
from CADETProcess.parameter_space.transformed_space import TransformedSpace
from CADETProcess.problem import Problem

if TYPE_CHECKING:
    from CADETProcess.parameter_space.sampling import SamplerBase

__all__ = ["OptimizationProblem"]


# ── Metric annotation ─────────────────────────────────────────────────────


class _CallbackRecord:
    """Scheduling record for a callback.

    Callbacks are not metrics: they produce files, not values.  The record
    holds the callable, its wiring (evaluation objects, evaluator chain),
    and scheduling policy only.
    """

    def __init__(
        self,
        func: Callable,
        name: str,
        evaluation_objects: list | None = None,
        all_cases: bool = False,
        per_case: bool = True,
        evaluator_chain: list[str] | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        frequency: int = 1,
        callbacks_dir: Any = None,
        keep_progress: bool = False,
    ) -> None:
        self.func = func
        self.name = name
        self.evaluation_objects: list = list(evaluation_objects) if evaluation_objects else []
        self.all_cases = all_cases
        self.per_case = per_case
        self.evaluator_chain: list[str] = list(evaluator_chain) if evaluator_chain else []
        self.args = args if args else ()
        self.kwargs = kwargs if kwargs is not None else {}
        self.frequency = frequency
        self.callbacks_dir = callbacks_dir
        self.keep_progress = keep_progress
        # Per-call state (individual, callbacks_dir) set by evaluate_callbacks
        # just before triggering the pipeline node; the node reads it because
        # these values cannot travel through the DAG.
        self.runtime: dict[str, Any] = {}

    def cleanup(self, callbacks_dir: Any, current_iteration: int) -> None:
        """Remove stale callback files, optionally archiving progress snapshots."""
        if (
            not current_iteration % self.frequency == 0
            or current_iteration <= self.frequency
        ):
            return

        previous_iteration = current_iteration - self.frequency

        if self.callbacks_dir is not None:
            callbacks_dir = self.callbacks_dir

        if self.keep_progress:
            new_directory = callbacks_dir / "progress" / str(previous_iteration)
            new_directory.mkdir(exist_ok=True, parents=True)

        for file in callbacks_dir.iterdir():
            if not file.is_file():
                continue
            if self.keep_progress:
                shutil.copy(file, new_directory)
            file.unlink()

    def __str__(self) -> str:
        return self.name


class _MetricRecord:
    """Execution record binding an objective/constraint callable to its declaration.

    The declaration (name, shape, labels) is the ``Metric`` registered in the
    problem's ``MetricSpace``; direction and bounds live on the ``Objective``
    or ``Constraint`` annotation there.  This record holds only what
    evaluation needs: the callable, its evaluator chain, evaluation objects,
    and fallback values.

    ``n_metrics`` is the per-evaluation-object entry count (what the callable
    returns); the declaration's ``n_metrics`` is the total across evaluation
    objects, exposed here as ``n_total_metrics``.
    """

    def __init__(
        self,
        func: Callable,
        metric: Metric,
        annotation: Any,
        n_per_case: int,
        base_labels: list[str] | None = None,
        bad_metrics: float | npt.ArrayLike | None = None,
        evaluation_objects: list | None = None,
        all_cases: bool = False,
        per_case: bool = True,
        evaluator_chain: list[str] | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
    ) -> None:
        self.func = func
        self.metric = metric
        self.annotation = annotation
        self.n_metrics = n_per_case
        self.base_labels = list(base_labels) if base_labels is not None else None
        if bad_metrics is None:
            self.bad_metrics = np.full(n_per_case, np.inf)
        elif np.isscalar(bad_metrics):
            self.bad_metrics = np.full(n_per_case, float(bad_metrics))
        else:
            self.bad_metrics = np.asarray(bad_metrics, dtype=float)
        self.evaluation_objects: list = list(evaluation_objects) if evaluation_objects else []
        self.all_cases = all_cases
        self.per_case = per_case
        self.evaluator_chain: list[str] = list(evaluator_chain) if evaluator_chain else []
        self.args = args if args else ()
        self.kwargs = kwargs if kwargs is not None else {}

    @property
    def name(self) -> str:
        """Name of the underlying metric declaration."""
        return self.metric.name

    @property
    def labels(self) -> list[str]:
        """Expanded labels from the declaration; order matches the data."""
        return self.metric.labels

    @property
    def n_total_metrics(self) -> int:
        """Total metric count across all evaluation objects."""
        return self.metric.n_metrics

    @property
    def minimize(self) -> bool:
        """Direction from the Objective annotation."""
        return self.annotation.minimize

    @property
    def bounds(self) -> list[float]:
        """Expanded bounds from the Constraint annotation."""
        return list(self.annotation.bounds)

    @property
    def comparison_operator(self) -> str:
        """Comparison operator from the Constraint annotation."""
        return self.annotation.comparison_operator

    def __str__(self) -> str:
        return self.name


# ── Helpers ────────────────────────────────────────────────────────────────


_TRIAL_EVALUATOR_PREFIX = "_trial_evaluator_"


def _adapt_root_input(
    parameter_space: ParameterSpace,
    value: Any,
    trial_only: bool = False,
) -> Any:
    """Adapt a pipeline root input for user callables.

    An explicit trial root receives the full physical assignment in
    registration order, including dependent parameters. With registered
    cases, other root callables receive the case as supplied, including
    dictionaries. With no cases, convert the named assignment to a numeric
    vector of independent parameters in registration order. This conversion
    belongs to ``OptimizationProblem``.

    Module-level on purpose: node closures are pickled per node by pipefunc
    (fresh cloudpickle pass, no shared memo), so they must not capture the
    ``OptimizationProblem``, which references the pipeline and would recurse.
    """
    if trial_only:
        return np.array(list(value.values()), dtype=float)
    if not parameter_space.cases:
        return np.array(
            [value[p.name] for p in parameter_space.independent_parameters],
            dtype=float,
        )
    return value


def _sanitize_name(name: str) -> str:
    """Coerce *name* into a valid Python identifier.

    Names that are derived on the caller's behalf rather than supplied by the
    user still become pipeline node names, so they must be identifiers:
    ``"pulse 30 CV"`` becomes ``"pulse_30_CV"`` and a leading digit is
    prefixed with an underscore.  Names passed explicitly as ``name=`` are
    validated instead of rewritten, see ``_check_metric_name``.
    """
    return re.sub(r"\W|^(?=\d)", "_", name)


def _derive_name(func: Callable) -> str:
    """Derive a default node name for a callable.

    Metric, callback, and evaluator names are pipeline output names and must
    be valid Python identifiers.  Functions and methods use their ``__name__``
    (sanitized, so bare lambdas become ``_lambda_``); callable instances use
    their class name, since ``str(obj)`` typically embeds a memory address
    and would not be stable across runs.
    """
    if inspect.isfunction(func) or inspect.ismethod(func):
        name = func.__name__
    else:
        name = type(func).__name__
    return _sanitize_name(name)


def _approximate_jac(
    xk: npt.ArrayLike,
    f: Callable,
    epsilon: float | npt.ArrayLike = 1e-3,
    **kwargs: Any,
) -> np.ndarray:
    """Forward finite-difference Jacobian of a vector-valued function.

    Parameters
    ----------
    xk : array-like
        Point at which to evaluate the Jacobian.
    f : callable
        Function ``f(x, **kwargs)`` returning a 1-D array.
    epsilon : float or array-like
        Step size.  A scalar uses the same step for all dimensions.
    **kwargs
        Passed through to ``f``.

    Returns
    -------
    np.ndarray, shape (n_outputs, n_inputs)
    """
    xk = np.asarray(xk, dtype=float).ravel()
    f0 = np.atleast_1d(np.array(f(xk, **kwargs), dtype=float))
    jac = np.zeros((len(f0), len(xk)), dtype=float)
    ei = np.zeros(len(xk), dtype=float)
    for k in range(len(xk)):
        ei[k] = 1.0
        d = epsilon * ei
        try:
            fk = np.atleast_1d(np.array(f(xk + d, **kwargs), dtype=float))
            if not np.all(np.isfinite(fk)):
                raise ValueError("non-finite forward evaluation")
            jac[:, k] = (fk - f0) / d[k]
        except ValueError:
            try:
                fk = np.atleast_1d(np.array(f(xk - d, **kwargs), dtype=float))
                if not np.all(np.isfinite(fk)):
                    raise ValueError("non-finite backward evaluation")
                jac[:, k] = (f0 - fk) / d[k]
            except ValueError:
                jac[:, k] = 0.0
        ei[k] = 0.0
    return jac


# ── OptimizationProblem ────────────────────────────────────────────────────


class OptimizationProblem(Problem):
    """Optimization policy over ParameterSpace, MetricSpace, and EvaluationPipeline.

    Decides what to optimize: which callables are objectives, which are
    constraints, which are callbacks, and how failures are handled.
    Delegates parameter semantics (bounds, linear constraints,
    normalization, dependency resolution) to ``ParameterSpace``, output
    declarations and annotations (direction, constraint bounds) to
    ``MetricSpace``, and execution to ``EvaluationPipeline``.

    Parameters
    ----------
    name : str
        Problem name; used as a string representation.
    use_diskcache : bool
        When True (default) and *cache_directory* is set, evaluation results are
        cached to disk via pipefunc's disk backend and survive process restarts.
        When False, an in-memory hybrid cache is used regardless of *cache_directory*.
    cache_directory : str, optional
        Directory for the disk cache.  Has no effect when ``use_diskcache=False``.
        When not set, an in-memory hybrid cache is used.
    log_level : str
        Logging level for this problem's logger (e.g. ``"DEBUG"``, ``"INFO"``).
    show_evaluation_progress : bool, optional
        Display a progress bar for each internal evaluation. Defaults to False.
        Does not affect the optimizer's progress reporting (``progress_frequency``).
    """

    def __init__(
        self,
        name: str,
        use_diskcache: bool = True,
        cache_directory: Optional[str] = None,
        log_level: str = "INFO",
        show_evaluation_progress: bool = False,
    ) -> None:
        self.logger = log.get_logger(name, level=log_level)

        # Disk cache requires use_diskcache=True and an explicit directory.
        effective_cache_dir = cache_directory if use_diskcache else None

        parameter_space = ParameterSpace()
        super().__init__(
            parameter_space=parameter_space,
            metric_space=MetricSpace(),
            backend=EvaluationPipeline(
                parameter_space,
                cache_dir=effective_cache_dir,
                show_progress=show_evaluation_progress,
            ),
            name=name,
        )
        self._params: dict[str, ParameterBase] = {}
        self._path_registry: dict[tuple, str] = {}  # (path, obj_id, index_repr) → var_name

        # Evaluator registry: callable → name, name → wrapped callable, ordered list
        self._evaluator_names: dict[Callable, str] = {}        # func → output_name
        self._evaluator_func_by_name: dict[str, Callable] = {}  # output_name → wrapped callable
        self._evaluator_registry: list[tuple[str, Callable]] = []  # ordered (name, func)
        # output_name → (per_case, mapspec), forwarded to the pipeline when
        # the evaluator is lazily registered by _register_evaluator_chain.
        self._evaluator_node_options: dict[str, tuple[bool | None, str | None]] = {}

        self._all_case_variables: dict[str, tuple[str, Any, Callable | None]] = {}

        self._objectives: list[_MetricRecord] = []
        self._nonlinear_constraints: list[_MetricRecord] = []
        self._callbacks: list[_CallbackRecord] = []
        self._meta_scores: list[_MetricRecord] = []
        self._multi_criteria_decision_functions: list = []

    # ── Evaluation objects ─────────────────────────────────────────────────────

    def add_evaluation_object(self, obj: Any, **kwargs: Any) -> None:  # noqa: ARG002
        """Register an evaluation object and expand all-case registrations.

        Variables and leaves registered with ``-1`` include the new case.
        Metric counts and labels therefore grow during problem construction.

        Raises
        ------
        CADETProcessError
            If *obj* is already registered as an evaluator (a case cannot
            also be an evaluator), a new variable target has an invalid
            or conflicting path, or an explicit fan-in domain becomes a subset.
        """
        if any(obj is evaluator for evaluator in self.evaluators):
            raise CADETProcessError(
                f"{obj!r} is already registered as an evaluator and cannot "
                "also be an evaluation object."
            )
        if any(str(obj) == str(case) for case in self.evaluation_objects):
            warnings.warn(
                f"An evaluation object named {str(obj)!r} is already registered; "
                "metric labels will repeat and the name cannot select either, "
                "so refer to them by object.",
                stacklevel=2,
            )
        # Validate every new binding before changing the case list or mappers.
        cases = [*self.evaluation_objects, obj]
        mappers = {}
        # Integer object IDs do not survive pickling. Recover current target
        # identities from the mappers before checking the new bindings.
        path_registry = {}
        for (path, _, index_key), name in self._path_registry.items():
            mapper = self._parameter_space._mappers.get(name)
            if mapper is not None:
                for target in mapper.targets:
                    path_registry[(path, id(target), index_key)] = name
        for name, (path, indices, pre_processing) in self._all_case_variables.items():
            if not attribute_path_exists(obj, path):
                raise CADETProcessError(
                    f"'{path}' is not a valid parameter on {obj!r}"
                )
            key = (path, id(obj), repr(indices) if indices is not None else None)
            if key in path_registry and path_registry[key] != name:
                raise CADETProcessError(
                    f"Path '{path}' is already registered as variable "
                    f"'{path_registry[key]}'"
                )
            path_registry[key] = name
            if isinstance(self._params[name], ChoiceParameter):
                mappers[name] = DotPathMapper(cases, path)
            else:
                mappers[name] = self._make_variable_mapper(
                    cases, path, indices, pre_processing
                )
        records = (
            self._objectives + self._nonlinear_constraints
            + self._meta_scores + self._callbacks
        )
        for record in records:
            if not record.per_case and not record.all_cases and record.evaluation_objects:
                raise CADETProcessError(
                    f"Adding a case would restrict fan-in {record.name!r} to a subset. "
                    "Register the reducer with evaluation_objects=-1 (all cases)."
                )

        self._parameter_space.add_case(obj)
        self._parameter_space._mappers.update(mappers)
        self._path_registry = path_registry
        for record in records:
            if record.all_cases:
                record.evaluation_objects = list(cases)
        self._promote_pending_case_dims()

    def _promote_pending_case_dims(self) -> None:
        """Refresh case dimensions and all-case metric layouts during setup."""
        for record in self._objectives + self._nonlinear_constraints + self._meta_scores:
            if not record.per_case or not record.evaluation_objects:
                continue
            if not record.all_cases and record.metric.coords is not None:
                continue
            rebuilt = self._build_metric(
                record.name, record.n_metrics, record.base_labels,
                record.evaluation_objects,
            )
            is_constraint = record in self._nonlinear_constraints
            if is_constraint:
                bounds = np.tile(
                    record.annotation.bounds[:record.n_metrics],
                    max(len(record.evaluation_objects), 1),
                )
            record.metric.redeclare(rebuilt, allow_resize=record.all_cases)
            if is_constraint:
                # Bounds are checked against the metric, so assign them after
                # the metric has its new size.
                record.annotation.bounds = bounds

    @property
    def evaluation_objects(self) -> list[Any]:
        """Registered evaluation objects, in insertion order."""
        return self._parameter_space.cases

    @property
    def evaluation_objects_dict(self) -> dict[str, Any]:
        """Mapping of ``str(obj)`` → obj for all registered evaluation objects."""
        return {str(obj): obj for obj in self._parameter_space.cases}

    def _resolve_case_reference(self, ref: Any) -> Any:
        """Return the case a string reference names; objects pass through.

        Raises
        ------
        CADETProcessError
            If more than one registered case has that name.
        KeyError
            If no registered case has that name.
        """
        if not isinstance(ref, str):
            return ref
        matches = [case for case in self._parameter_space.cases if str(case) == ref]
        if len(matches) > 1:
            raise CADETProcessError(
                f"{len(matches)} evaluation objects are named {ref!r}; "
                "refer to the one you mean by object."
            )
        return self.evaluation_objects_dict[ref]

    # ── Variables ─────────────────────────────────────────────────────────────

    @deprecated_alias(
        deprecated_in="0.13",
        removed_in="0.14",
        transform="normalization",
        evaluation_objects="targets",
    )
    def add_variable(
        self,
        name: str,
        targets: Any = -1,
        parameter_path: Optional[str] = None,
        lb: float = -math.inf,
        ub: float = math.inf,
        parameter_type: type[int] | type[float] = float,
        normalization: Optional[str] = None,
        indices: Optional[Any] = None,
        significant_digits: Optional[int] = None,
        pre_processing: Optional[Callable] = None,
    ) -> RangedParameter:
        """Add an optimization variable.

        Parameters
        ----------
        name : str
            Variable name.
        targets : list, object, or -1
            Objects this variable writes to.  ``-1`` (default) targets all
            evaluation objects, including those added later; ``None`` creates a free variable
            with no write target.  A target need not be a registered
            evaluation object: an unregistered target is written once and
            never fanned over (e.g. a simulator's solver settings shared by
            every process).  ``evaluation_objects`` is a deprecated alias.
        parameter_path : str, optional
            Dot-separated path to the attribute on the target.
            Defaults to *name* when targets are present or *targets* is ``-1``.
        lb, ub : float
            Lower and upper bounds.
        parameter_type : {int, float}
            Scalar domain.  ``int`` restricts the variable to integral values.
        normalization : {'auto', 'log', 'linear', None}
            Normalization scheme applied to this variable.
        indices : int, tuple, numpy index expression, or list thereof, optional
            Target specific array entries; an ``IndexedMapper`` is used.
            A list names several entries that all receive the variable's
            value, e.g. ``[(0, 1, 0), (1, 0, 0)]``.
        significant_digits : int, optional
            Round the value to this many significant digits before writing.
        pre_processing : callable, optional
            Applied to the value just before the final write.
            Receives the scalar value and must return the value to set on the
            attribute (may change type or shape, e.g. ``lambda w: [w, 1-w]``).
            Uses a ``CallableMapper`` internally; incompatible with *indices*.
        """
        if name in self._params:
            raise CADETProcessError("Variable already exists")

        param = RangedParameter(
            name,
            parameter_type,
            lb=lb,
            ub=ub,
            normalization=normalization,
            significant_digits=significant_digits,
        )

        # Resolve current targets; retain all-case intent for later additions.
        if targets is None:
            eval_objs: list[Any] = []
        elif targets == -1:
            eval_objs = list(self._parameter_space.cases)
        elif not isinstance(targets, list):
            eval_objs = [targets]
        else:
            eval_objs = list(targets)

        # Resolve string references.
        eval_objs = [self._resolve_case_reference(o) for o in eval_objs]

        # An all-case binding can precede its first target.
        if parameter_path is None and (eval_objs or targets == -1):
            parameter_path = name
        if parameter_path is not None and not eval_objs and targets != -1:
            raise ValueError(
                "Cannot set parameter_path for a variable without targets."
            )

        # Validate path exists on each target.
        if eval_objs and parameter_path:
            for obj in eval_objs:
                if not attribute_path_exists(obj, parameter_path):
                    raise CADETProcessError(
                        f"'{parameter_path}' is not a valid parameter on {obj!r}"
                    )

        # Detect duplicate path / path+index registrations.
        if eval_objs and parameter_path:
            index_key = repr(indices) if indices is not None else None
            for obj in eval_objs:
                key = (parameter_path, id(obj), index_key)
                if key in self._path_registry:
                    existing = self._path_registry[key]
                    raise CADETProcessError(
                        f"Path '{parameter_path}' (index={indices!r}) is already "
                        f"registered as variable '{existing}'"
                    )
            for obj in eval_objs:
                key = (parameter_path, id(obj), index_key)
                self._path_registry[key] = name

        if parameter_path is None:
            self._parameter_space.add_parameter(param)
        else:
            mapper = self._make_variable_mapper(
                eval_objs, parameter_path, indices, pre_processing
            )
            self._parameter_space.add_parameter(param, mapper=mapper)
        if targets == -1:
            self._all_case_variables[name] = (parameter_path, indices, pre_processing)

        self._params[name] = param
        return param

    @deprecated_alias(evaluation_objects="targets")
    def add_choice_variable(
        self,
        name: str,
        valid_values: list[Any],
        targets: Any = -1,
        parameter_path: Optional[str] = None,
    ) -> ChoiceParameter:
        """Add a categorical variable with a finite set of allowed values.

        Parameters
        ----------
        name : str
            Variable name.
        valid_values : list
            Allowed choices.
        targets : list, object, or -1
            Objects this variable writes to.  ``-1`` (default) targets all
            evaluation objects, including those added later; ``None`` creates a free variable
            with no write target.  ``evaluation_objects`` is a deprecated
            alias.
        parameter_path : str, optional
            Dot-separated path to the attribute on the target.
            Defaults to *name* when targets are present or *targets* is ``-1``.
        """
        if name in self._params:
            raise CADETProcessError("Variable already exists")

        param = ChoiceParameter(name, valid_values)

        if targets is None:
            eval_objs: list[Any] = []
        elif targets == -1:
            eval_objs = list(self._parameter_space.cases)
        elif not isinstance(targets, list):
            eval_objs = [targets]
        else:
            eval_objs = list(targets)

        eval_objs = [self._resolve_case_reference(o) for o in eval_objs]

        if parameter_path is None and (eval_objs or targets == -1):
            parameter_path = name
        if parameter_path is not None and not eval_objs and targets != -1:
            raise ValueError(
                "Cannot set parameter_path for a variable without targets."
            )

        if eval_objs and parameter_path:
            for obj in eval_objs:
                if not attribute_path_exists(obj, parameter_path):
                    raise CADETProcessError(
                        f"'{parameter_path}' is not a valid parameter on {obj!r}"
                    )

        if eval_objs and parameter_path:
            index_key = None
            for obj in eval_objs:
                key = (parameter_path, id(obj), index_key)
                if key in self._path_registry:
                    existing = self._path_registry[key]
                    raise CADETProcessError(
                        f"Path '{parameter_path}' is already "
                        f"registered as variable '{existing}'"
                    )
            for obj in eval_objs:
                key = (parameter_path, id(obj), index_key)
                self._path_registry[key] = name

        if parameter_path is None:
            self._parameter_space.add_parameter(param)
        else:
            self._parameter_space.add_parameter(
                param, path=parameter_path, targets=eval_objs
            )
        if targets == -1:
            self._all_case_variables[name] = (parameter_path, None, None)

        self._params[name] = param
        return param

    @staticmethod
    def _make_variable_mapper(
        targets: list[Any],
        path: str,
        indices: Any = None,
        pre_processing: Callable | None = None,
    ) -> ParameterMapperBase:
        """Build the same write strategy at registration and on case expansion."""
        # Use the model's parameters setter when its nested view reaches the
        # path (e.g. flow_sheet.output_states is otherwise read-only).
        supports_parameters = targets and all(
            hasattr(obj, "parameters") and check_nested(obj.parameters, path)
            for obj in targets
        )
        if pre_processing is not None:
            if supports_parameters:
                return NestedDictMapper(targets, path, pre_processing=pre_processing)
            return make_preprocessing_mapper(targets, path, pre_processing)
        if indices is not None:
            return IndexedMapper(targets, path, indices)
        if supports_parameters:
            return NestedDictMapper(targets, path)
        return DotPathMapper(targets, path)

    def check_duplicate_variables(self) -> bool:
        """Return True. Duplicates are rejected eagerly at add_variable time."""
        return True

    def remove_variable(self, var_name: str) -> None:
        """Remove a variable. Not yet implemented in the OptimizationProblem."""
        raise NotImplementedError(
            "Variable removal is not yet supported in the OptimizationProblem."
        )

    @property
    def variables(self) -> list[ParameterBase]:
        """All registered parameters (independent + derived), in registration order."""
        return self._parameter_space.parameters

    @property
    def variable_names(self) -> list[str]:
        """Names of all parameters in registration order."""
        return [p.name for p in self._parameter_space.parameters]

    @property
    def variables_dict(self) -> dict:
        """All optimization variables indexed by name."""
        return self._params

    @property
    def n_variables(self) -> int:
        """Total number of parameters (independent + derived)."""
        return len(self._parameter_space.parameters)

    @property
    def independent_variables(self) -> list[ParameterBase]:
        """Parameters that are not derived from other parameters."""
        return self._parameter_space.independent_parameters

    @property
    def independent_variable_names(self) -> list[str]:
        """Names of independent parameters."""
        return [p.name for p in self._parameter_space.independent_parameters]

    @property
    def n_independent_variables(self) -> int:
        """Number of independent (optimizer-facing) parameters."""
        return self._parameter_space.n_variables

    @property
    def dependent_variables(self) -> list[ParameterBase]:
        """Parameters computed from other parameters."""
        return self._parameter_space.dependent_parameters

    @property
    def dependent_variable_names(self) -> list[str]:
        """Names of derived parameters."""
        return [p.name for p in self._parameter_space.dependent_parameters]

    @property
    def n_dependent_variables(self) -> int:
        """Number of derived parameters."""
        return len(self._parameter_space.dependent_parameters)

    @property
    def continuous_variables(self) -> list[RangedParameter]:
        """Independent continuous (float) variables."""
        return self._parameter_space.continuous_parameters

    @property
    def n_continuous_variables(self) -> int:
        """Number of independent continuous variables."""
        return len(self._parameter_space.continuous_parameters)

    @property
    def integer_variables(self) -> list[RangedParameter]:
        """Independent integer variables."""
        return self._parameter_space.integer_parameters

    @property
    def n_integer_variables(self) -> int:
        """Number of independent integer variables."""
        return len(self._parameter_space.integer_parameters)

    @property
    def categorical_variables(self) -> list[ChoiceParameter]:
        """Independent categorical variables."""
        return self._parameter_space.categorical_parameters

    @property
    def n_categorical_variables(self) -> int:
        """Number of independent categorical variables."""
        return len(self._parameter_space.categorical_parameters)

    # ── Dependencies ──────────────────────────────────────────────────────────

    def add_variable_dependency(
        self,
        dependent_variable: str | RangedParameter,
        independent_variables: str | list,
        transform: Callable,
    ) -> None:
        """Declare that *dependent_variable* is computed from *independent_variables*.

        Parameters
        ----------
        dependent_variable : str or RangedParameter
            The variable whose value will be derived.
        independent_variables : str or list
            One or more variable names (or objects) that feed the transform.
        transform : callable
            Called as ``transform(*values)``; must return the derived value.
        """
        if not callable(transform):
            raise CADETProcessError("transform must be callable")

        derived_name = (
            dependent_variable if isinstance(dependent_variable, str)
            else dependent_variable.name
        )
        derived = self._params.get(derived_name)
        if derived is None:
            raise CADETProcessError(f"Variable '{derived_name}' does not exist")

        if isinstance(independent_variables, str):
            independent_variables = [independent_variables]
        elif not isinstance(independent_variables, list):
            independent_variables = [independent_variables]

        ind_params: list[RangedParameter] = []
        for v in independent_variables:
            vname = v if isinstance(v, str) else v.name
            p = self._params.get(vname)
            if p is None:
                raise CADETProcessError(f"Variable '{vname}' does not exist")
            ind_params.append(p)

        try:
            self._parameter_space.add_dependency(derived, ind_params, transform)
        except ValueError as exc:
            raise CADETProcessError(str(exc)) from exc

    def get_dependent_values(
        self,
        x_independent: npt.ArrayLike,
        untransform: bool = False,
    ) -> np.ndarray:
        """Return a full parameter vector from independent values.

        Returns values for all parameters (independent + derived) in
        registration order.

        Parameters
        ----------
        x_independent : array-like
            Independent parameter values.  May be 1-D (single individual) or
            2-D (population, shape n_individuals × n_independent_vars).
        untransform : bool
            When True, denormalize *x_independent* from normalized coordinates
            before resolving dependencies.
        """
        X = np.array(x_independent)
        was_1d = X.ndim == 1
        X_2d = np.atleast_2d(X).astype(float)

        if untransform:
            X_2d = np.array([self.untransform(row) for row in X_2d])

        results = np.array([self._resolve_full_vector(row) for row in X_2d])

        if was_1d:
            return results[0]
        return results

    def _resolve_full_vector(self, x: npt.ArrayLike) -> np.ndarray:
        """Resolve a single independent vector to a full parameter vector.

        Converts *x* the way evaluation does (``decode``, which rounds integer
        parameters, then ``resolve``), so a recorded point is the evaluated
        one.  Bounds are not checked: recorded points may lie outside them.
        A dependent value whose inputs lie outside their bounds is NaN, and
        its transform is not called, since it may be undefined there.
        """
        space = self._parameter_space
        values = list(np.asarray(x, dtype=object).ravel())
        independent = space.independent_parameters
        if len(values) != len(independent):
            raise ValueError(f"Expected {len(independent)} values, got {len(values)}.")
        named = dict(zip((p.name for p in independent), values))
        categorical_names = {p.name for p in space.categorical_parameters}
        assignment = self.transformed_space.decode(
            [v for name, v in named.items() if name not in categorical_names],
            categorical_values={
                name: v for name, v in named.items() if name in categorical_names
            },
        )
        all_vals = space._resolve(assignment, outside="nan")
        return np.array([all_vals[p.name] for p in space.parameters])

    def _resolved_assignment(
        self, x: npt.ArrayLike, get_dependent_values: bool
    ) -> dict[str, Any]:
        """Convert a physical parameter vector to a resolved named assignment.

        With *get_dependent_values*, *x* holds the independent values in
        registration order and the dependent ones are resolved; otherwise *x*
        is a full vector over all parameters and is taken as-is.  A dependent
        value whose inputs lie outside their bounds is NaN, and its transform
        is not called, since it may be undefined there; checks then reject the
        point and violation measures return NaN for what cannot be computed.
        """
        values = list(np.asarray(x, dtype=object).ravel())
        space = self._parameter_space
        params = space.independent_parameters if get_dependent_values else space.parameters
        if len(values) != len(params):
            raise ValueError(f"Expected {len(params)} values, got {len(values)}.")
        assignment = {p.name: v for p, v in zip(params, values)}
        if not get_dependent_values:
            return assignment
        return space._resolve(assignment, outside="nan")

    def get_independent_values(self, x_all: npt.ArrayLike) -> np.ndarray:
        """Extract independent values from a full parameter vector."""
        x_all = np.asarray(x_all, dtype=float).ravel()
        ind_names = {p.name for p in self._parameter_space.independent_parameters}
        return np.array(
            [v for p, v in zip(self._parameter_space.parameters, x_all) if p.name in ind_names]
        )

    def set_variables(self, x: npt.ArrayLike) -> None:
        """Write *x* (independent values) into evaluation objects."""
        self._parameter_space.set_values(self.transformed_space.decode(x))

    def get_variable_value(self, name: str) -> Any:
        """Read the current value of variable *name* from its evaluation object.

        Returns ``None`` when the variable has no path (no evaluation object
        wired) or the mapper does not support read-back.

        Raises
        ------
        KeyError
            If no variable named *name* is registered.
        """
        return self._parameter_space.get_value(name)

    # ── Bounds ────────────────────────────────────────────────────────────────

    @property
    def lower_bounds(self) -> np.ndarray:
        """Lower bounds for all variables (independent + dependent); ``-inf`` when unbounded."""
        return self._parameter_space.lower_bounds

    @property
    def upper_bounds(self) -> np.ndarray:
        """Upper bounds for all variables (independent + dependent); ``+inf`` when unbounded."""
        return self._parameter_space.upper_bounds

    @property
    def lower_bounds_independent(self) -> np.ndarray:
        """Lower bounds for independent variables only; ``-inf`` when unbounded."""
        return self._parameter_space.lower_bounds_independent

    @property
    def upper_bounds_independent(self) -> np.ndarray:
        """Upper bounds for independent variables only; ``+inf`` when unbounded."""
        return self._parameter_space.upper_bounds_independent

    def evaluate_bounds(self, x: npt.ArrayLike, get_dependent_values: bool = True) -> np.ndarray:
        """Return ``[lb - x, x - ub]``; positive entries mean a bound violation.

        Parameters
        ----------
        x : array-like
            Independent parameter values by default.  Pass
            ``get_dependent_values=False`` when supplying a full parameter
            vector (independent + dependent).
        get_dependent_values : bool
            When True (default), resolve the full vector from independent
            values first.  When False, the input is used as-is.
        """
        return self._parameter_space.evaluate_bounds(
            self._resolved_assignment(x, get_dependent_values)
        )

    def check_bounds(
        self, x: npt.ArrayLike, tol: float | npt.ArrayLike = 0.0
    ) -> bool:
        """Return True if all parameters, resolved from independent *x*, satisfy their bounds.

        *tol* is a scalar or one value per parameter (registration order).
        """
        violations = self.evaluate_bounds(x, get_dependent_values=True)
        return bool(np.all(violations <= self._bounds_tolerance(tol)))

    def _bounds_tolerance(self, tol: float | npt.ArrayLike) -> np.ndarray:
        """Expand a scalar or per-parameter *tol* to the ``evaluate_bounds`` layout."""
        space = self._parameter_space
        tol_all = np.broadcast_to(np.asarray(tol, dtype=float), space.n_parameters)
        tol_numeric = np.array(
            [t for p, t in zip(space.parameters, tol_all) if isinstance(p, RangedParameter)]
        )
        return np.concatenate([tol_numeric, tol_numeric])

    # ── Linear constraints ─────────────────────────────────────────────────────

    def _resolve_constraint_params(
        self, opt_vars: str | list[str]
    ) -> list[RangedParameter]:
        if isinstance(opt_vars, str):
            opt_vars = [opt_vars]
        params = []
        for name in opt_vars:
            p = self._params.get(name)
            if p is None:
                raise CADETProcessError(f"Variable '{name}' does not exist")
            params.append(p)
        return params

    def add_linear_constraint(
        self,
        opt_vars: str | list[str],
        lhs: float | list[float] = 1,
        b: float = 0,
    ) -> None:
        """Add a linear inequality constraint: ``lhs · x <= b``.

        Parameters
        ----------
        opt_vars : str or list[str]
            Variable names involved in the constraint.
        lhs : float or list[float]
            Coefficients; a scalar is broadcast to all variables.
        b : float
            Right-hand side.
        """
        params = self._resolve_constraint_params(opt_vars)
        try:
            constraint = LinearConstraint(params, lhs, b)
        except ValueError as exc:
            raise CADETProcessError(str(exc)) from exc
        self._parameter_space.add_linear_constraint(constraint)

    def remove_linear_constraint(self, index: int) -> None:
        """Remove the linear inequality constraint at *index*."""
        self._parameter_space._linear_constraints.pop(index)

    def add_linear_equality_constraint(
        self,
        opt_vars: str | list[str],
        lhs: float | list[float] = 1,
        b: float = 0,
    ) -> None:
        """Add a linear equality constraint: ``lhs · x = b``."""
        params = self._resolve_constraint_params(opt_vars)
        try:
            constraint = LinearEqualityConstraint(params, lhs, b)
        except ValueError as exc:
            raise CADETProcessError(str(exc)) from exc
        self._parameter_space.add_linear_equality_constraint(constraint)

    def remove_linear_equality_constraint(self, index: int) -> None:
        """Remove the linear equality constraint at *index*."""
        self._parameter_space._linear_equality_constraints.pop(index)

    @property
    def linear_constraints(self) -> list[LinearConstraint]:
        """Registered linear inequality constraints."""
        return self._parameter_space.linear_constraints

    @property
    def n_linear_constraints(self) -> int:
        """Number of registered linear inequality constraints."""
        return len(self._parameter_space.linear_constraints)

    @property
    def linear_equality_constraints(self) -> list[LinearEqualityConstraint]:
        """Registered linear equality constraints."""
        return self._parameter_space.linear_equality_constraints

    @property
    def n_linear_equality_constraints(self) -> int:
        """Number of registered linear equality constraints."""
        return len(self._parameter_space.linear_equality_constraints)

    @property
    def A(self) -> np.ndarray:
        """Inequality constraint matrix over all parameters, shape (m, n_parameters)."""
        return self._parameter_space.A

    @property
    def b(self) -> np.ndarray:
        """Inequality constraint RHS, shape (m,)."""
        return self._parameter_space.b

    @property
    def Aeq(self) -> np.ndarray:
        """Equality constraint matrix over all parameters, shape (m, n_parameters)."""
        return self._parameter_space.A_eq

    @property
    def beq(self) -> np.ndarray:
        """Equality constraint RHS, shape (m,)."""
        return self._parameter_space.b_eq

    def evaluate_linear_constraints(
        self, x: npt.ArrayLike, get_dependent_values: bool = True
    ) -> np.ndarray:
        """Return ``A @ x - b`` for inequality constraints; positive = violation.

        Parameters
        ----------
        x : array-like
            Independent parameter values by default.  Pass
            ``get_dependent_values=False`` when supplying a full parameter
            vector (independent + dependent).
        get_dependent_values : bool
            When True (default), resolve the full vector from independent
            values first.  When False, the input is used as-is.
        """
        return self._parameter_space.evaluate_linear_constraints(
            self._resolved_assignment(x, get_dependent_values)
        )

    def check_linear_constraints(
        self,
        x: npt.ArrayLike,
        tol: float = 0.0,
        get_dependent_values: bool = True,
    ) -> bool:
        """Return True if *x* satisfies all inequality constraints.

        Parameters
        ----------
        x : array-like
            Independent parameter values by default.  Pass
            ``get_dependent_values=False`` when supplying a full parameter
            vector.
        tol : float
            Tolerance added to each bound.
        get_dependent_values : bool
            When True (default), resolve the full vector from independent
            values first.  When False, the input is used as-is.
        """
        if self._parameter_space.A.shape[0] == 0:
            return True
        return bool(
            np.all(
                self.evaluate_linear_constraints(x, get_dependent_values=get_dependent_values)
                <= tol
            )
        )

    def evaluate_linear_equality_constraints(
        self, x: npt.ArrayLike, get_dependent_values: bool = True
    ) -> np.ndarray:
        """Return ``Aeq @ x - b_eq`` for equality constraints; non-zero = violation.

        Parameters
        ----------
        x : array-like
            Independent parameter values by default.  Pass
            ``get_dependent_values=False`` when supplying a full parameter
            vector (independent + dependent).
        get_dependent_values : bool
            When True (default), resolve the full vector from independent
            values first.  When False, the input is used as-is.
        """
        return self._parameter_space.evaluate_linear_equality_constraints(
            self._resolved_assignment(x, get_dependent_values)
        )

    def check_linear_equality_constraints(
        self,
        x: npt.ArrayLike,
        tol: float = 1e-6,
        get_dependent_values: bool = True,
    ) -> bool:
        """Return True if *x* satisfies all equality constraints."""
        if self._parameter_space.A_eq.shape[0] == 0:
            return True
        return bool(
            np.all(
                np.abs(
                    self.evaluate_linear_equality_constraints(
                        x, get_dependent_values=get_dependent_values
                    )
                )
                <= tol
            )
        )

    # ── Parameter and transformed space ───────────────────────────────────────

    @property
    def transformed_space(self) -> TransformedSpace:
        """Normalized optimizer view of the parameter space.

        Built on each access; it stores only the space and derives everything
        from it, so it never goes stale.
        """
        return TransformedSpace(self._parameter_space)

    # ── Transform / normalization ─────────────────────────────────────────────

    def transform(self, x: npt.ArrayLike) -> np.ndarray:
        """Map independent values from physical to normalized coordinates."""
        x = np.asarray(x, dtype=float)
        ts = self.transformed_space
        if x.ndim == 2:
            return np.array([ts.normalize(row) for row in x])
        return ts.normalize(x)

    def untransform(self, x: npt.ArrayLike) -> np.ndarray:
        """Map independent values from normalized to physical coordinates."""
        x = np.asarray(x, dtype=float)
        ts = self.transformed_space
        if x.ndim == 2:
            return np.array([ts.denormalize(row) for row in x])
        return ts.denormalize(x)

    @property
    def A_transformed(self) -> np.ndarray:
        """Inequality constraint matrix in normalized coordinates."""
        return self.transformed_space.A

    @property
    def b_transformed(self) -> np.ndarray:
        """Inequality constraint RHS in normalized coordinates."""
        return self.transformed_space.b

    @property
    def Aeq_transformed(self) -> np.ndarray:
        """Equality constraint matrix in normalized coordinates."""
        return self.transformed_space.A_eq

    @property
    def beq_transformed(self) -> np.ndarray:
        """Equality constraint RHS in normalized coordinates."""
        return self.transformed_space.b_eq

    # ── Sampling ──────────────────────────────────────────────────────────────

    def get_chebyshev_center(
        self, include_dependent_variables: bool = True
    ) -> np.ndarray:
        """Compute the Chebyshev center of the independent-variable polytope.

        Raises
        ------
        ValueError
            If the problem has categorical variables, which have no center,
            or if any independent variable is unbounded.
        """
        from CADETProcess.parameter_space.sampling import chebyshev_center

        assignment = chebyshev_center(self._parameter_space)
        center = np.array(
            [assignment[p.name] for p in self._parameter_space.independent_parameters]
        )
        if include_dependent_variables:
            return self.get_dependent_values(center)
        return center

    def create_initial_values(
        self,
        n_samples: int = 1,
        seed: Optional[int] = None,
        burn_in: int = 100_000,
        include_dependent_variables: bool = False,
        sampler: Optional[SamplerBase] = None,
    ) -> np.ndarray:
        """Draw feasible initial values from the independent-variable polytope.

        Delegates to *sampler* (default: HopsySampler with pool_size=burn_in);
        encodes the resulting named assignments back to numeric vectors via
        TransformedSpace.encode.

        Parameters
        ----------
        sampler : SamplerBase, optional
            Sampling strategy, e.g. LatinHypercubeSampler or SobolSampler for
            box-bounded problems.  *burn_in* applies only to the default
            HopsySampler.

        Returns
        -------
        np.ndarray, shape (n_samples, n_variables or n_independent_variables)
        """
        from CADETProcess.parameter_space.sampling import HopsySampler

        if sampler is None:
            sampler = HopsySampler(pool_size=int(burn_in))
        assignments = sampler.sample(
            self._parameter_space,
            n_samples,
            seed=seed,
            include_dependent=False,
        )
        ts = self.transformed_space
        rows = []
        for a in assignments:
            x_ind = ts.encode(a)
            rows.append(
                self.get_dependent_values(x_ind) if include_dependent_variables else x_ind
            )
        return np.array(rows, ndmin=2)

    # ── Individual / config validation ────────────────────────────────────────

    def check_individual(
        self,
        x: npt.ArrayLike,
        check_nonlinear_constraints: bool = True,
        untransform: bool = False,
        get_dependent_values: bool = True,
        cv_bounds_tol: float | npt.ArrayLike = 0.0,
        cv_lincon_tol: float = 0.0,
        cv_lineqcon_tol: float = 1e-6,
        cv_nonlincon_tol: float = 0.0,
    ) -> bool:
        """Return True if *x* is feasible.

        Parameter domains, bounds and linear constraints are checked by
        ``ParameterSpace.is_feasible``; nonlinear constraints are evaluated here.

        Parameters
        ----------
        x : array-like
            Independent parameter values by default.  Pass
            ``get_dependent_values=False`` when supplying a full parameter
            vector (independent + dependent).
        untransform : bool
            When True, denormalize *x* from normalized coordinates first.
        get_dependent_values : bool
            When True (default), *x* contains independent values only and the
            full vector is resolved internally.  When False, *x* is treated as
            the full parameter vector.
        cv_bounds_tol, cv_lincon_tol, cv_lineqcon_tol, cv_nonlincon_tol : float
            Per-check violation tolerances.  *cv_bounds_tol* may also hold one
            value per parameter (registration order).  The default
            *cv_lineqcon_tol* absorbs floating-point rounding in equality
            residuals.
        """
        x = np.asarray(x, dtype=float).ravel()
        if untransform:
            x = self.untransform(x)
        assignment = self._resolved_assignment(x, get_dependent_values)
        if not self._parameter_space.is_feasible(
            assignment,
            tol_bounds=self._bounds_tolerance(cv_bounds_tol),
            tol_lincon=cv_lincon_tol,
            tol_lineqcon=cv_lineqcon_tol,
        ):
            return False
        if get_dependent_values:
            x = np.array(
                [assignment[p.name] for p in self._parameter_space.parameters]
            )
        if check_nonlinear_constraints and self._nonlinear_constraints:
            try:
                if not self.check_nonlinear_constraints(
                    x, cv_nonlincon_tol, get_dependent_values=False
                ):
                    return False
            except Exception:
                return False
        return True

    def check_config(self, ignore_linear_constraints: bool = False) -> bool:
        """
        Check if the OptimizationProblem is configured correctly.

        Parameters
        ----------
        ignore_linear_constraints : bool, optional
            If True, linear constraint checks are skipped. The default is False.

        Returns
        -------
        bool
            True if the OptimizationProblem is configured correctly, False otherwise.
        """
        flag = True

        if not ignore_linear_constraints:
            if not self.check_linear_constraints_dependency():
                flag = False

        return flag

    def check_linear_constraints_dependency(self) -> bool:
        """
        Check that variables used in linear constraints are independent.

        The optimizer-facing constraint matrices only span independent variables,
        so a dependent variable's coefficient would be dropped and the constraint
        silently relaxed.

        Returns
        -------
        bool
            True if all variables used in linear constraints are independent,
            False otherwise.

        Warns
        -----
        UserWarning
            If variables used in linear constraints are not independent.
        """
        flag = True

        dependent = {p.name for p in self._parameter_space.dependent_parameters}
        constraints = (
            self._parameter_space.linear_constraints
            + self._parameter_space.linear_equality_constraints
        )
        for constraint in constraints:
            for p in constraint.parameters:
                if p.name in dependent:
                    flag = False
                    warnings.warn(
                        f"'{p.name}' is not an independent variable and is used in "
                        f"a linear constraint. This is currently not supported; "
                        "express the constraint over independent variables or as "
                        "a nonlinear constraint."
                    )

        return flag

    # ── Evaluators ────────────────────────────────────────────────────────────

    @property
    def evaluators(self) -> list[Callable]:
        """Registered evaluators, in insertion order."""
        return [func for _, func in self._evaluator_registry]

    @property
    def evaluators_dict(self) -> dict[str, Callable]:
        """Mapping of evaluator name to callable."""
        return {name: func for name, func in self._evaluator_registry}

    @property
    def evaluators_dict_reference(self) -> dict[Callable, str]:
        """Mapping of callable to evaluator name."""
        return dict(self._evaluator_names)

    def add_evaluator(
        self,
        evaluator: Callable,
        name: Optional[str] = None,
        args: Optional[tuple] = None,
        kwargs: Optional[dict] = None,
        per_case: Optional[bool] = None,
        mapspec: Optional[str] = None,
    ) -> None:
        """Register a callable as a named evaluator for use in objective chains.

        Parameters
        ----------
        evaluator : callable
            The evaluator function.
        name : str, optional
            Name; defaults to ``evaluator.__name__`` for functions/methods.
        args : tuple, optional
            Fixed positional arguments appended after the request argument.
        kwargs : dict, optional
            Fixed keyword arguments passed to the evaluator.
        per_case : bool, optional
            Whether the evaluator runs once per evaluation object (the
            default semantic) or once, collecting the per-case results of
            its input as a list with one entry per object (``False``).
            Declaring ``False`` engages mapped execution.  A per-case
            evaluator feeding a ``False`` node must not return a ``list``,
            ``ndarray`` or ``dict``: pipefunc cannot cache such outputs on the
            mapped axis (pipefunc/pipefunc#987), so the collector fails on
            every call; return a ``tuple`` instead.  Mutually exclusive with
            `mapspec`.
            ``evaluation_objects`` cannot be declared here: domain
            declarations belong on the metric leaves (objectives,
            constraints, callbacks), from which each evaluator's domain is
            derived.
        mapspec : str, optional
            Escape hatch: a raw pipefunc axis-mapping string, passed to the
            pipeline verbatim.

        Raises
        ------
        TypeError
            If *evaluator* is not callable.
        ValueError
            If both *per_case* and *mapspec* are supplied.
        CADETProcessError
            If an evaluator with the same name already exists.
        CADETProcessError
            If *name* is not a valid Python identifier or is already registered
            as a metric.
        CADETProcessError
            If *evaluator* is already registered as an evaluation object
            (a case cannot also be an evaluator).
        """
        if not callable(evaluator):
            raise TypeError("Expected callable evaluator.")
        self._check_per_case_exclusive(per_case, mapspec)

        if any(evaluator is obj for obj in self.evaluation_objects):
            raise CADETProcessError(
                f"{evaluator!r} is already registered as an evaluation object "
                "and cannot also be an evaluator."
            )

        if name is None:
            name = _derive_name(evaluator)

        if name in self.evaluators_dict:
            raise CADETProcessError("Evaluator with same name already exists.")
        self._check_metric_name(name)

        # Build a wrapped callable that bakes in fixed args/kwargs.
        _args = args if args is not None else ()
        _kwargs = kwargs if kwargs is not None else {}
        if _args or _kwargs:
            def _wrapped(
                req: Any,
                _fn: Callable = evaluator,
                _a: tuple = _args,
                _kw: dict = _kwargs,
            ) -> Any:
                return _fn(req, *_a, **_kw)
        else:
            _wrapped = evaluator

        self._evaluator_registry.append((name, evaluator))
        self._evaluator_names[evaluator] = name
        self._evaluator_func_by_name[name] = _wrapped
        self._evaluator_node_options[name] = (per_case, mapspec)

    # ── Objectives ────────────────────────────────────────────────────────────

    @property
    def objectives(self) -> list[_MetricRecord]:
        """Registered objective records."""
        return self._objectives

    @property
    def objective_names(self) -> list[str]:
        """Names of all objectives, in registration order."""
        return self._metric_space.objective_names

    @property
    def objective_labels(self) -> list[str]:
        """Flat list of metric labels across all objectives.

        Order matches the objective vector: expansion over evaluation objects
        is object-major, ``[obj1_a, obj1_b, obj2_a, obj2_b]``.
        """
        return self._metric_space.objective_labels

    @property
    def n_objectives(self) -> int:
        """Total number of objective metrics across all objectives and eval objects."""
        return self._metric_space.n_objectives

    def _resolve_evaluation_objects(self, evaluation_objects: Any) -> list[Any]:
        """Resolve an ``evaluation_objects`` declaration to a canonical list.

        ``-1`` means all current and future objects; ``None`` means none (the metric
        operates on *x*).  The result is normalized to ``ParameterSpace``
        registration order regardless of declaration order: canonical order
        is a pure function of domain membership, so ``[B, A]`` and ``[A, B]``
        declare the same domain and produce identical metric layouts.
        """
        if evaluation_objects is None:
            return []
        registered = self.evaluation_objects
        if evaluation_objects == -1:
            return list(registered)
        if not isinstance(evaluation_objects, list):
            objs = [evaluation_objects]
        else:
            objs = list(evaluation_objects)
        # Identity, not equality: value-equal cases must stay distinct.
        positions = []
        for el in objs:
            matches = [i for i, case in enumerate(registered) if case is el]
            if not matches:
                raise CADETProcessError(f"Unknown EvaluationObject: {el!r}")
            positions.append(matches[0])
        return [objs[i] for i in sorted(range(len(objs)), key=positions.__getitem__)]

    def _check_fan_in_subset_supported(
        self, eval_objs: list[Any], fan_in: bool
    ) -> None:
        """Guard against a silently-wrong fan-in over a genuine case subset.

        A fan-in leaf (declared ``per_case=False`` or downstream of a
        collector) receives every registered case's value; nothing today
        narrows that array to ``evaluation_objects=``'s declared subset before
        the reducer runs, because per-node domain narrowing is not
        implemented.  Without this guard, a subset-scoped fan-in silently
        includes every other registered case in its reduction instead of
        raising.

        Raises
        ------
        CADETProcessError
            If *fan_in* is True and *eval_objs* is a genuine, proper subset
            of the registered evaluation objects.
        """
        if not fan_in or not eval_objs:
            return
        registered = self.evaluation_objects
        # Identity comparison, not equality/hashing: evaluation objects (a
        # Process, a FlowSheet, ...) are not required to be hashable, the same
        # convention ParameterSpace.add_case/case_uuid already use.
        is_full_set = len(eval_objs) == len(registered) and all(
            any(a is b for b in registered) for a in eval_objs
        )
        if not is_full_set:
            raise CADETProcessError(
                "per_case=False (fan-in) does not support evaluation_objects= "
                "restricted to a subset of registered cases: the reducer would "
                "receive every registered case's value regardless of this "
                "argument, not just the declared subset. Register the reducer "
                "with evaluation_objects=-1 (all cases), or register a separate "
                "OptimizationProblem per independent group of cases."
            )

    @staticmethod
    def _check_per_case_exclusive(
        per_case: Optional[bool], mapspec: Optional[str]
    ) -> None:
        """Reject supplying both the normal API and the escape hatch."""
        if per_case is not None and mapspec is not None:
            raise ValueError(
                "per_case and mapspec are mutually exclusive: per_case is "
                "the normal API, mapspec the raw escape hatch; supply one."
            )

    @staticmethod
    def _reject_per_object(kwargs: dict) -> None:
        """Reject the pre-release spelling of *per_case*.

        Leaf registration forwards unknown keywords to the leaf callable, so
        ``per_object`` would otherwise register silently and fail at every
        evaluation.
        """
        if "per_object" in kwargs:
            raise TypeError("per_object was renamed to per_case.")

    def _resolve_leaf_wiring(
        self,
        name: str,
        evaluation_objects: Any,
        requires: Any,
        per_case: Optional[bool],
        mapspec: Optional[str],
    ) -> tuple[list[Any], bool, list[str], list[str] | None]:
        """Resolve the wiring shared by every leaf kind.

        *name* is the leaf's registration name, used to label wiring errors.

        Objectives, nonlinear constraints, meta scores, and callbacks differ
        in what their output means, not in how they are wired; this is the
        one place their domain, evaluator chain, and per-case behavior are
        resolved, so the kinds cannot diverge.  Whether the leaf runs per
        object is asked of the pipeline, not re-derived here: an unset
        *per_case* downstream of a collector makes the leaf a fan-in.

        Returns
        -------
        eval_objs : list
            Declared evaluation objects, in canonical order.
        per_case : bool
            Whether the leaf runs once per evaluation object.
        evaluator_chain : list[str]
            Names of the required evaluators, upstream first.
        requires_node : list[str] or None
            The leaf node's direct input, None for a root leaf.
        """
        self._check_per_case_exclusive(per_case, mapspec)
        eval_objs = self._resolve_evaluation_objects(evaluation_objects)
        trial_only = evaluation_objects is None
        if trial_only and (per_case is True or mapspec is not None):
            raise ValueError(
                "per_case=True and mapspec require cases; evaluation_objects=None uses x."
            )

        # Resolve evaluator chain and lazily register in pipeline.
        if requires is None:
            req_list: list = []
        elif not isinstance(requires, list):
            req_list = [requires]
        else:
            req_list = list(requires)
        evaluator_chain: list[str] = []
        for req in req_list:
            if req not in self._evaluator_names:
                raise CADETProcessError(f"Unknown Evaluator: {req!r}")
            evaluator_chain.append(self._evaluator_names[req])
        if trial_only:
            for evaluator_name in evaluator_chain:
                evaluator_per_case, evaluator_mapspec = self._evaluator_node_options[
                    evaluator_name
                ]
                if evaluator_per_case is True or evaluator_mapspec is not None:
                    raise ValueError(
                        f"Evaluator {evaluator_name!r} requires cases and cannot run "
                        "with evaluation_objects=None."
                    )
        node_names = self._register_evaluator_chain(evaluator_chain, trial_only)
        if node_names:
            requires_node = [node_names[-1]]
        else:
            requires_node = [_TRIAL_CONTEXT] if trial_only else None
        resolved_per_case = self._backend.is_per_case(
            requires_node, per_case, mapspec, output_name=name
        )
        self._check_fan_in_subset_supported(eval_objs, fan_in=not resolved_per_case)
        return eval_objs, resolved_per_case, evaluator_chain, requires_node

    def _build_metric(
        self,
        name: str,
        n_per_case: int,
        base_labels: list[str] | None,
        eval_objs: list,
    ) -> Metric:
        """Build the Metric declaration, expanding over evaluation objects.

        In a multi-object problem every object-bound metric carries an
        explicit ``case`` dimension, even when bound to a single object:
        ``Problem.evaluate`` selects the metric's entries from the
        backend's per-case results by these coordinates.  Labels expand
        object-major, matching the flattening order in
        ``_postprocess_row``.
        """
        if base_labels is not None and len(base_labels) != n_per_case:
            raise CADETProcessError(f"Expected {n_per_case} labels.")
        if base_labels is None:
            if n_per_case == 1:
                base_labels = [name]
            else:
                base_labels = [f"{name}_{i}" for i in range(n_per_case)]
        if eval_objs and len(self.evaluation_objects) > 1:
            # Cases are declared as objects; names only label them for display,
            # since they can repeat and change after registration.
            if n_per_case == 1:
                coords = {"case": list(eval_objs)}
            else:
                coords = {"case": list(eval_objs), "entry": base_labels}
            labels = [f"{obj}_{label}" for obj in eval_objs for label in base_labels]
            return Metric(name, coords=coords, labels=labels)
        return Metric(name, n_metrics=n_per_case, labels=base_labels)

    def add_objective(
        self,
        objective: Callable,
        name: Optional[str] = None,
        n_objectives: int = 1,
        minimize: bool = True,
        bad_metrics: Optional[float | list[float]] = None,
        evaluation_objects: Any = -1,
        labels: Optional[list[str]] = None,
        requires: Any = None,
        per_case: Optional[bool] = None,
        mapspec: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Register an objective function.

        Parameters
        ----------
        objective : callable
            Objective function.  Receives an evaluation object (or *x* when
            no evaluation objects are registered) and must return a scalar or
            1-D array of length *n_objectives*.  A collector
            (``per_case=False``) instead receives the complete per-case
            array of its upstream evaluator's results.
        name : str, optional
            Name; defaults to ``objective.__name__``.
        n_objectives : int
            Number of metrics returned by the function.
        minimize : bool
            When False, the metric is a maximization objective.
        bad_metrics : float or list of floats, optional
            Fallback values returned on evaluation failure, in the
            objective's own direction. Defaults to the worst value: ``inf``
            when minimizing, ``-inf`` when maximizing.
        evaluation_objects : {-1, None, object, list}
            Which evaluation objects to use.  ``-1`` (default) uses all
            current and future objects. ``None`` runs once per trial with
            the physical parameter vector, including dependent values, as
            the first input to the evaluator chain or objective. Declaration
            order is normalized to registration order.
        labels : list[str], optional
            Metric labels; length must equal *n_objectives*.
        requires : callable or list of callables, optional
            Upstream evaluators whose output feeds this function.
        per_case : bool, optional
            Whether the objective runs once per evaluation object (the
            default semantic) or once over all of them (``False``), reducing
            the per-case list to *n_objectives* values, e.g. a weighted
            sum or worst case replacing a multi-objective formulation.
            A case-bound collector requires *requires*.  Left unset, it is
            inferred: downstream of a ``per_case=False`` evaluator the
            objective runs once, since there is no case axis left.
            Mutually exclusive with `mapspec`.
        mapspec : str, optional
            Escape hatch: a raw pipefunc axis-mapping string, passed to the
            pipeline verbatim.

        Raises
        ------
        TypeError
            If *objective* is not callable.
        ValueError
            If both *per_case* and *mapspec* are supplied, or if
            ``per_case=False`` is declared without *requires*.
        CADETProcessError
            If a referenced evaluation object or evaluator is not registered.
        """
        if not callable(objective):
            raise TypeError("Expected callable objective.")
        self._check_per_case_exclusive(per_case, mapspec)
        self._reject_per_object(kwargs)

        if name is None:
            name = _derive_name(objective)

        if name in self._metric_space.metrics_dict:
            raise CADETProcessError(
                f"Metric {name!r} is already registered. Objectives and "
                f"nonlinear constraints share one metric namespace; pass "
                f"name= to disambiguate."
            )
        self._check_metric_name(name)

        eval_objs, resolved_per_case, evaluator_chain, requires_node = (
            self._resolve_leaf_wiring(
                name, evaluation_objects, requires, per_case, mapspec
            )
        )

        # Declare the metric and annotate it with the direction; raises on
        # duplicate names (named storage requires unique metrics).  A fan-in
        # reduces over objects, so its metric declares no evaluation_object
        # dimension: it produces n_objectives values total.
        base_labels = labels if labels is not None else getattr(objective, "labels", None)
        metric_objs = eval_objs if resolved_per_case else []
        metric = self._build_metric(name, n_objectives, base_labels, metric_objs)
        annotation = self._metric_space.add_objective(metric, minimize=minimize)
        if bad_metrics is None and not minimize:
            # Maximized values are negated for the optimizer; -inf becomes
            # +inf there, so a failure ranks worst in both directions.
            bad_metrics = -np.inf

        # Register the objective itself as a pipeline node: the DAG owns the
        # computation, the annotation is a view over the output.
        self._backend.add_evaluator(
            self._make_metric_node(
                objective, n_objectives, args, kwargs,
                is_root=not evaluator_chain,
                trial_only=evaluation_objects is None,
            ),
            output_name=name,
            requires=requires_node,
            per_case=per_case,
            mapspec=mapspec,
        )

        record = _MetricRecord(
            objective,
            metric,
            annotation,
            n_per_case=n_objectives,
            base_labels=base_labels,
            bad_metrics=bad_metrics,
            evaluation_objects=eval_objs,
            all_cases=evaluation_objects == -1,
            per_case=resolved_per_case,
            evaluator_chain=evaluator_chain,
            args=args,
            kwargs=kwargs if kwargs else None,
        )
        self._objectives.append(record)

    # ── Nonlinear constraints ─────────────────────────────────────────────────

    @property
    def nonlinear_constraints(self) -> list[_MetricRecord]:
        """Registered nonlinear constraint records."""
        return self._nonlinear_constraints

    @property
    def nonlinear_constraint_names(self) -> list[str]:
        """Names of all nonlinear constraints."""
        return self._metric_space.constraint_names

    @property
    def nonlinear_constraint_labels(self) -> list[str]:
        """Flat list of labels across all nonlinear constraints.

        Order matches the constraint vector: expansion over evaluation
        objects is object-major.
        """
        return self._metric_space.constraint_labels

    @property
    def nonlinear_constraints_bounds(self) -> list[float]:
        """Flat list of per-metric bounds across all nonlinear constraints.

        Expanded across evaluation objects; length equals
        ``n_nonlinear_constraints``.
        """
        return list(self._metric_space.constraints_bounds)

    @property
    def n_nonlinear_constraints(self) -> int:
        """Total number of nonlinear constraint metrics."""
        return self._metric_space.n_constraints

    def add_nonlinear_constraint(
        self,
        nonlincon: Callable,
        name: Optional[str] = None,
        n_nonlinear_constraints: int = 1,
        bad_metrics: Optional[float | list[float]] = None,
        evaluation_objects: Any = -1,
        bounds: float | list[float] = 0,
        comparison_operator: str = "le",
        labels: Optional[list[str]] = None,
        requires: Any = None,
        per_case: Optional[bool] = None,
        mapspec: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Register a nonlinear constraint function.

        Parameters
        ----------
        nonlincon : callable
            Constraint function; must return *n_nonlinear_constraints* values.
        name : str, optional
            Name; defaults to ``nonlincon.__name__``.
        n_nonlinear_constraints : int
            Number of metrics returned.
        bad_metrics : float or list of floats, optional
            Fallback values on failure, before computing the violation.
            Defaults to ``inf`` for ``le`` and ``-inf`` for ``ge``.
        evaluation_objects : {-1, None, object, list}
            Evaluation objects to use. ``-1`` includes objects added later.
            ``None`` runs once per trial with the physical parameter vector,
            including dependent values, as the first input.
        bounds : float or list of floats
            Per-metric upper limits (for ``le``) or lower limits (for ``ge``).
        comparison_operator : {'le', 'ge'}
            Direction of the constraint.
        labels : list[str], optional
            Metric labels.
        requires : callable or list of callables, optional
            Upstream evaluators.
        per_case : bool, optional
            Whether the constraint runs once per evaluation object (the
            default) or once over all of them (``False``), reducing the
            per-case list to *n_nonlinear_constraints* values, e.g. a
            worst-case constraint across objects.  A case-bound collector
            requires *requires*.  Left unset, it is inferred as for `add_objective`.
            Mutually exclusive with `mapspec`.
        mapspec : str, optional
            Escape hatch: a raw pipefunc axis-mapping string, passed to the
            pipeline verbatim.

        Raises
        ------
        TypeError
            If *nonlincon* is not callable.
        CADETProcessError
            If a referenced evaluation object or evaluator is not registered,
            or if *bounds* has the wrong length.
        """
        if not callable(nonlincon):
            raise TypeError("Expected callable constraint function.")
        self._check_per_case_exclusive(per_case, mapspec)
        self._reject_per_object(kwargs)

        if name is None:
            name = _derive_name(nonlincon)

        if name in self._metric_space.metrics_dict:
            raise CADETProcessError(
                f"Metric {name!r} is already registered. Objectives and "
                f"nonlinear constraints share one metric namespace; pass "
                f"name= to disambiguate."
            )
        self._check_metric_name(name)

        # Normalize bounds.
        if isinstance(bounds, (int, float)):
            bounds_list = n_nonlinear_constraints * [float(bounds)]
        else:
            bounds_list = list(bounds)
        if len(bounds_list) != n_nonlinear_constraints:
            raise CADETProcessError(
                f"Expected {n_nonlinear_constraints} bounds, got {len(bounds_list)}"
            )

        eval_objs, resolved_per_case, evaluator_chain, requires_node = (
            self._resolve_leaf_wiring(
                name, evaluation_objects, requires, per_case, mapspec
            )
        )

        # Declare the metric and annotate it with operator and bounds; raises
        # on duplicate names (named storage requires unique metrics).  Bounds
        # tile object-major across evaluation objects, matching the labels.
        base_labels = labels if labels is not None else getattr(nonlincon, "labels", None)
        metric_objs = eval_objs if resolved_per_case else []
        metric = self._build_metric(name, n_nonlinear_constraints, base_labels, metric_objs)
        bounds_total = bounds_list * max(len(metric_objs), 1)
        annotation = self._metric_space.add_constraint(
            metric, bound=bounds_total, comparison_operator=comparison_operator
        )
        if bad_metrics is None and comparison_operator == "ge":
            bad_metrics = -np.inf

        # Register the constraint itself as a pipeline node.
        self._backend.add_evaluator(
            self._make_metric_node(
                nonlincon, n_nonlinear_constraints, args, kwargs,
                is_root=not evaluator_chain,
                trial_only=evaluation_objects is None,
            ),
            output_name=name,
            requires=requires_node,
            per_case=per_case,
            mapspec=mapspec,
        )

        record = _MetricRecord(
            nonlincon,
            metric,
            annotation,
            n_per_case=n_nonlinear_constraints,
            base_labels=base_labels,
            bad_metrics=bad_metrics,
            evaluation_objects=eval_objs,
            all_cases=evaluation_objects == -1,
            per_case=resolved_per_case,
            evaluator_chain=evaluator_chain,
            args=args,
            kwargs=kwargs if kwargs else None,
        )
        self._nonlinear_constraints.append(record)

    # ── Callbacks ─────────────────────────────────────────────────────────────

    @property
    def callbacks(self) -> list[_CallbackRecord]:
        """Registered callback records."""
        return self._callbacks

    @property
    def callback_names(self) -> list[str]:
        """Names of all callbacks."""
        return [cb.name for cb in self._callbacks]

    @property
    def n_callbacks(self) -> int:
        """Number of registered callbacks."""
        return len(self._callbacks)

    def add_callback(
        self,
        callback: Callable,
        name: Optional[str] = None,
        evaluation_objects: Any = -1,
        requires: Any = None,
        frequency: int = 1,
        callbacks_dir: Optional[str] = None,
        keep_progress: bool = False,
        per_case: Optional[bool] = None,
        mapspec: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Register a callback function.

        Parameters
        ----------
        callback : callable
            Callback function.
        name : str, optional
            Name; defaults to ``callback.__name__``.
        evaluation_objects : {-1, None, object, list}
            Evaluation objects to use. ``-1`` includes objects added later.
            ``None`` runs once per trial with the physical parameter vector,
            including dependent values, as the first input. The callback
            receives ``evaluation_object=None`` if it requests that argument.
        requires : callable or list of callables, optional
            Upstream evaluators.
        frequency : int
            Evaluate every *frequency* generations.
        callbacks_dir : str, optional
            Directory to store callback output.
        keep_progress : bool
            Retain progress files between calls.
        per_case : bool, optional
            Whether the callback runs once per evaluation object (the default)
            or once over all of them (``False``), receiving the per-case
            results as a list, e.g. to plot all objects together.  A case-bound
            collector requires *requires*.  Left unset, it is inferred as for
            `add_objective`.  Mutually exclusive with `mapspec`.
        mapspec : str, optional
            Escape hatch: a raw pipefunc axis-mapping string, passed to the
            pipeline verbatim.
        """
        if not callable(callback):
            raise TypeError("Expected callable callback.")
        if frequency < 1:
            raise ValueError(f"frequency must be a positive integer, got {frequency!r}")
        self._check_per_case_exclusive(per_case, mapspec)
        self._reject_per_object(kwargs)

        if name is None:
            name = _derive_name(callback)

        if name in self.callback_names:
            warnings.warn("Callback with same name already exists.")
            raise CADETProcessError("Callback with same name already exists.")
        self._check_metric_name(name)

        eval_objs, resolved_per_case, evaluator_chain, requires_node = (
            self._resolve_leaf_wiring(
                name, evaluation_objects, requires, per_case, mapspec
            )
        )

        record = _CallbackRecord(
            callback,
            name,
            evaluation_objects=eval_objs,
            all_cases=evaluation_objects == -1,
            per_case=resolved_per_case,
            evaluator_chain=evaluator_chain,
            args=args,
            kwargs=kwargs if kwargs else None,
            frequency=frequency,
            callbacks_dir=callbacks_dir,
            keep_progress=keep_progress,
        )

        # Register the callback itself as a pipeline node.  cache=False:
        # callbacks produce files, not values; repeated execution is the point.
        # A non-root callback also requires the case contexts, which follow
        # its mode: one case per call, or all of them for a fan-in.  A root
        # already receives its case; a raw mapspec is taken verbatim.
        trial_only = evaluation_objects is None
        with_cases = bool(evaluator_chain) and not trial_only and mapspec is None
        self._backend.add_evaluator(
            self._make_callback_node(
                record,
                is_root=not evaluator_chain,
                with_cases=with_cases,
                per_case=resolved_per_case,
                trial_only=trial_only,
            ),
            output_name=name,
            requires=(
                [*requires_node, _EVALUATION_CONTEXTS] if with_cases else requires_node
            ),
            cache=False,
            per_case=per_case,
            mapspec=mapspec,
        )

        self._callbacks.append(record)

    # ── Meta scores ───────────────────────────────────────────────────────────

    @property
    def meta_scores(self) -> list[_MetricRecord]:
        """Registered meta-score records."""
        return self._meta_scores

    @property
    def meta_score_names(self) -> list[str]:
        """Names of all meta scores."""
        return [ms.name for ms in self._meta_scores]

    @property
    def meta_score_labels(self) -> list[str]:
        """Flat list of labels across all meta scores."""
        labels = []
        for ms in self._meta_scores:
            labels += ms.labels
        return labels

    @property
    def n_meta_scores(self) -> int:
        """Total number of meta-score metrics across all eval objects."""
        return sum(ms.metric.n_metrics for ms in self._meta_scores)

    def add_meta_score(
        self,
        func: Callable,
        name: Optional[str] = None,
        n_meta_scores: int = 1,
        labels: Any = None,
        bad_metrics: Any = None,
        evaluation_objects: Any = -1,
        requires: Any = None,
        per_case: Optional[bool] = None,
        mapspec: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Register a meta-score function (post-objective ranking criterion).

        A meta score is a metric without direction annotation: it is
        declared on the ``MetricSpace`` like objectives and constraints,
        but carries no minimize/maximize or bound semantics.

        ``per_case=False`` makes the meta score a collector: it receives the
        per-case results as a list and reduces it to *n_meta_scores* values
        (e.g. aggregating a score across objects).  Left unset, it is
        inferred as for `add_objective`.  Mutually exclusive with `mapspec`.
        """
        if not callable(func):
            raise TypeError("Expected callable meta-score function.")
        self._check_per_case_exclusive(per_case, mapspec)
        self._reject_per_object(kwargs)

        if name is None:
            name = _derive_name(func)

        if name in self._metric_space.metrics_dict:
            raise CADETProcessError(
                f"Metric {name!r} is already registered. Objectives, "
                f"nonlinear constraints, and meta scores share one metric "
                f"namespace; pass name= to disambiguate."
            )
        self._check_metric_name(name)

        eval_objs, resolved_per_case, evaluator_chain, requires_node = (
            self._resolve_leaf_wiring(
                name, evaluation_objects, requires, per_case, mapspec
            )
        )

        # Declare the metric without direction or constraint annotation.
        base_labels = labels if labels is not None else getattr(func, "labels", None)
        metric_objs = eval_objs if resolved_per_case else []
        metric = self._build_metric(name, n_meta_scores, base_labels, metric_objs)
        self._metric_space.add_metric(metric)

        # Register the meta score itself as a pipeline node.
        self._backend.add_evaluator(
            self._make_metric_node(
                func, n_meta_scores, args, kwargs,
                is_root=not evaluator_chain,
                trial_only=evaluation_objects is None,
            ),
            output_name=name,
            requires=requires_node,
            per_case=per_case,
            mapspec=mapspec,
        )

        record = _MetricRecord(
            func,
            metric,
            annotation=None,
            n_per_case=n_meta_scores,
            base_labels=base_labels,
            bad_metrics=bad_metrics,
            evaluation_objects=eval_objs,
            all_cases=evaluation_objects == -1,
            per_case=resolved_per_case,
            evaluator_chain=evaluator_chain,
            args=args,
            kwargs=kwargs if kwargs else None,
        )
        self._meta_scores.append(record)

    # ── Multi-criteria decision functions ─────────────────────────────────────

    @property
    def multi_criteria_decision_functions(self) -> list:
        """Registered multi-criteria decision functions."""
        return self._multi_criteria_decision_functions

    @property
    def n_multi_criteria_decision_functions(self) -> int:
        """Number of registered multi-criteria decision functions."""
        return len(self._multi_criteria_decision_functions)

    def add_multi_criteria_decision_function(self, func: Any) -> None:
        """Register a multi-criteria decision function."""
        self._multi_criteria_decision_functions.append(func)

    # ── Core evaluation ───────────────────────────────────────────────────────

    def _make_metric_node(
        self,
        func: Callable,
        n_per_case: int,
        args: tuple,
        kwargs: dict,
        is_root: bool,
        trial_only: bool,
    ) -> Callable:
        """Build the pipeline node wrapping a metric callable.

        The node adapts the root input, bakes in fixed args/kwargs, coerces
        the result to a float array, and raises on length mismatch; the
        pipeline's failure-propagation wrapper turns that into an
        ``EvaluationFailure``.  Fallback substitution stays out of the node:
        ``bad_metrics`` is optimizer policy applied in post-processing.

        The closure captures the ``ParameterSpace``, never ``self``: node
        functions are pickled per node for parallel evaluation, and a
        reference to the problem would recurse through the pipeline.
        """
        space = self._parameter_space

        def metric_node(value: Any) -> np.ndarray:
            if is_root:
                value = _adapt_root_input(space, value, trial_only)
            result = np.atleast_1d(
                np.asarray(func(value, *args, **kwargs), dtype=float)
            )
            if len(result) != n_per_case:
                # A wrong count is a mistake in the metric, not a failed
                # candidate, so it must not be scored with bad_metrics.
                raise ValueError(
                    f"Expected {n_per_case} values, got {len(result)}."
                )
            # A single declared value is a scalar metric, shape ().
            return result[0] if n_per_case == 1 else result

        return metric_node

    def _make_callback_node(
        self,
        record: _CallbackRecord,
        is_root: bool,
        with_cases: bool,
        per_case: bool,
        trial_only: bool,
    ) -> Callable:
        """Build the pipeline node wrapping a callback callable.

        ``evaluation_object`` comes from the graph: a root receives its case
        as its value, and a node built *with_cases* receives the case
        contexts as a second input, one per call or all of them for a fan-in
        (then ``evaluation_object`` is the list of cases).  It is ``None``
        without cases.  The remaining runtime-only arguments (``individual``,
        ``callbacks_dir``) are the same for every case of one call; the node
        reads them from ``record.runtime``, set by ``evaluate_callbacks``.

        Captures the ``ParameterSpace`` and the record, never ``self`` (see
        ``_make_metric_node``).
        """
        space = self._parameter_space
        try:
            sig_params = set(inspect.signature(record.func).parameters)
        except (ValueError, TypeError):
            sig_params = set()

        def callback_node(value: Any, contexts: Any = None) -> Any:
            if is_root:
                evaluation_object = (
                    value if space.cases and not trial_only else None
                )
                value = _adapt_root_input(space, value, trial_only)
            elif not with_cases or not space.cases:
                evaluation_object = None
            elif per_case:
                evaluation_object = contexts.obj
            else:
                cases = [ctx.obj for ctx in contexts]
                evaluation_object = (
                    None if any(case is None for case in cases) else cases
                )
            kwargs = dict(record.kwargs)
            if "individual" in sig_params:
                kwargs["individual"] = record.runtime.get("individual")
            if "evaluation_object" in sig_params:
                kwargs["evaluation_object"] = evaluation_object
            # Without a directory, omit the argument so the callback's own
            # default applies instead of being overridden with None.
            callbacks_dir = record.runtime.get("callbacks_dir")
            if "callbacks_dir" in sig_params and callbacks_dir is not None:
                kwargs["callbacks_dir"] = callbacks_dir
            return record.func(value, *record.args, **kwargs)

        return callback_node

    def _check_metric_name(self, name: str) -> None:
        """Reject names that cannot become pipeline nodes.

        Metric and evaluator names share the pipeline's output namespace.
        """
        if not name.isidentifier():
            raise CADETProcessError(
                f"Name {name!r} is not a valid Python identifier; pass name=."
            )
        if name == _TRIAL_CONTEXT or name.startswith(_TRIAL_EVALUATOR_PREFIX):
            raise CADETProcessError(f"Name {name!r} is reserved for trial evaluation.")
        if name in self._backend.output_names:
            raise CADETProcessError(
                f"Name {name!r} is already registered as a pipeline node; "
                f"metrics and evaluators share one namespace."
            )

    def _register_evaluator_chain(
        self,
        evaluator_chain: list[str],
        trial_only: bool,
    ) -> list[str]:
        """Register and return graph names for the chain's input scope."""
        node_names = (
            [f"{_TRIAL_EVALUATOR_PREFIX}{name}" for name in evaluator_chain]
            if trial_only else evaluator_chain
        )
        previous = [_TRIAL_CONTEXT] if trial_only else None
        for i, (ev_name, node_name) in enumerate(zip(evaluator_chain, node_names)):
            if node_name not in self._backend.output_names:
                func = self._evaluator_func_by_name[ev_name]
                if i == 0:
                    # Capture the space without capturing the graph.
                    def func(
                        value: Any,
                        _fn: Callable = func,
                        _space: ParameterSpace = self._parameter_space,
                    ) -> Any:
                        return _fn(_adapt_root_input(_space, value, trial_only))
                per_case, mapspec = self._evaluator_node_options.get(ev_name, (None, None))
                self._backend.add_evaluator(
                    func, output_name=node_name, requires=previous,
                    per_case=per_case, mapspec=mapspec,
                )
            previous = [node_name]
        return node_names

    def _postprocess_row(
        self,
        results: dict[str, Any],
        target_functions: list[_MetricRecord],
        x: npt.ArrayLike,
    ) -> np.ndarray:
        """Apply optimizer policy to one ``evaluate_batch`` result row.

        Substitutes each metric's ``bad_metrics`` for failed metric/object
        blocks and flattens object-major.  Runs in the parent process, after
        batch dispatch; *x* is only used for log context.
        """

        def _raise_unexpected(failure: EvaluationFailure) -> None:
            # The pipeline turns every node exception into a failure value.
            # Only a CADETProcessError is an expected failure that earns
            # bad_metrics; anything else is a bug and must surface.
            if failure.exc is not None and not isinstance(
                failure.exc, CADETProcessError
            ):
                raise failure.exc

        def _bad_for(metric: _MetricRecord) -> np.ndarray:
            # Declaration-driven: total declared entries over per-case entries.
            return np.tile(metric.bad_metrics, metric.n_total_metrics // metric.n_metrics)

        rows = []
        for metric in target_functions:
            raw = results[metric.name]
            if isinstance(raw, EvaluationFailure):
                _raise_unexpected(raw)
                self.logger.warning(
                    "Metric '%s' failed at x=%s: %s.", metric.name, x, raw.reason
                )
                rows.append(_bad_for(metric))
            elif isinstance(raw, list):
                # Per-object passthrough: at least one object failed.
                blocks = []
                for value in raw:
                    if isinstance(value, EvaluationFailure):
                        _raise_unexpected(value)
                        self.logger.warning(
                            "Metric '%s' failed at x=%s: %s.",
                            metric.name, x, value.reason,
                        )
                        blocks.append(metric.bad_metrics)
                    else:
                        blocks.append(np.atleast_1d(np.asarray(value, dtype=float)))
                rows.append(np.concatenate(blocks))
            else:
                # Canonical (possibly multi-object) shape; ravel is object-major.
                rows.append(np.atleast_1d(np.asarray(raw, dtype=float)).ravel())

        return np.hstack(rows)

    def _evaluate_targets(
        self,
        X: npt.ArrayLike,
        target_functions: list[_MetricRecord],
        parallelization_backend: Any = None,
    ) -> np.ndarray:
        """Evaluate *target_functions* for each row of *X*.

        Decodes each row to a named assignment, dispatches the batch through
        the inherited ``Problem.evaluate_batch`` (the same entry point
        samplers and surrogate trainers use), and applies ``bad_metrics``
        substitution post-hoc via ``_postprocess_row``.

        Parameters
        ----------
        X : array-like, shape (n_individuals, n_variables)
            Population in physical (untransformed) space.
        parallelization_backend : ParallelizationBackendBase, optional
            When provided, rows are dispatched via ``backend.evaluate``.
            When None, evaluation is sequential.

        Returns
        -------
        np.ndarray, shape (n_individuals, n_metrics)
        """
        X = np.array(X, ndmin=2)
        if not target_functions:
            return np.empty((len(X), 0))

        names = [metric.name for metric in target_functions]
        decode = self.transformed_space.decode

        row_results: list[dict[str, Any] | None] = [None] * len(X)
        assignments = []
        valid = []
        for i, x in enumerate(X):
            try:
                assignments.append(decode(np.asarray(x, dtype=float).ravel()))
                valid.append(i)
            except Exception:
                self.logger.warning(
                    "Decoding failed at x=%s.", x, exc_info=True
                )
                row_results[i] = {
                    name: EvaluationFailure(stage=name, reason="decoding failed")
                    for name in names
                }
        batch = self.evaluate_batch(
            assignments,
            output_names=names,
            parallelization_backend=parallelization_backend,
        )
        for i, results in zip(valid, batch):
            row_results[i] = results

        rows = [
            self._postprocess_row(results, target_functions, x)
            for results, x in zip(row_results, X)
        ]
        return np.array(rows, ndmin=2)

    # ── Public evaluation API ─────────────────────────────────────────────────

    def evaluate_objectives(
        self,
        X: npt.ArrayLike,
        untransform: bool = False,
        ensure_minimization: bool = False,
        parallelization_backend: Any = None,
        get_dependent_values: bool = True,
    ) -> np.ndarray:
        """Evaluate all objectives for each individual in *X*.

        Parameters
        ----------
        X : array-like
            1-D (single individual) or 2-D (population) of independent
            parameter values in physical space (or normalized when
            ``untransform=True``).
        untransform : bool
            When True, denormalize *X* from normalized coordinates first.
        ensure_minimization : bool
            When True, negate maximization objectives.
        parallelization_backend : ParallelizationBackendBase, optional
            When provided, individuals are evaluated in parallel.
        get_dependent_values : bool
            When True (default), *X* contains independent values only and
            dependent values will be resolved internally.  When False, *X* is
            a full parameter vector; the independent part is extracted first.

        Returns
        -------
        np.ndarray
            1-D when *X* is 1-D; 2-D (n_individuals, n_metrics) otherwise.
        """
        X = np.array(X)
        X_2d = np.array(X, ndmin=2)

        if untransform:
            X_2d = np.array([self.untransform(x) for x in X_2d])

        if not get_dependent_values:
            X_2d = np.array([self.get_independent_values(x) for x in X_2d])

        Y = self._evaluate_targets(X_2d, self._objectives, parallelization_backend)
        Y_2d = Y.reshape(len(X_2d), -1)

        if ensure_minimization:
            Y_2d = self._apply_minimization_transform(Y_2d)

        if X.ndim == 1:
            return Y_2d[0]
        return Y_2d

    def evaluate_nonlinear_constraints(
        self,
        X: npt.ArrayLike,
        untransform: bool = False,
        parallelization_backend: Any = None,
        get_dependent_values: bool = True,
    ) -> np.ndarray:
        """Evaluate all nonlinear constraints for each individual in *X*.

        Parameters
        ----------
        X : array-like
            1-D (single individual) or 2-D (population) of independent
            parameter values in physical space (or normalized when
            ``untransform=True``).
        untransform : bool
            When True, denormalize *X* from normalized coordinates first.
        parallelization_backend : ParallelizationBackendBase, optional
            When provided, individuals are evaluated in parallel.
        get_dependent_values : bool
            When True (default), *X* contains independent values only and
            dependent values will be resolved internally.  When False, *X* is
            a full parameter vector; the independent part is extracted first.

        Returns
        -------
        np.ndarray
            1-D when *X* is 1-D; 2-D (n_individuals, n_metrics) otherwise.
        """
        X = np.array(X)
        X_2d = np.array(X, ndmin=2)

        if untransform:
            X_2d = np.array([self.untransform(x) for x in X_2d])

        if not get_dependent_values:
            X_2d = np.array([self.get_independent_values(x) for x in X_2d])

        Y = self._evaluate_targets(X_2d, self._nonlinear_constraints, parallelization_backend)
        Y_2d = Y.reshape(len(X_2d), -1)

        if X.ndim == 1:
            return Y_2d[0]
        return Y_2d

    def evaluate_nonlinear_constraints_violation(
        self,
        X: npt.ArrayLike,
        untransform: bool = False,
        parallelization_backend: Any = None,
        get_dependent_values: bool = True,
    ) -> np.ndarray:
        """Evaluate nonlinear constraint violation for each individual in *X*.

        Violation is positive when the constraint is breached.  For ``le``
        constraints: ``violation = f(x) - bound``; for ``ge``: ``violation =
        bound - f(x)``.

        Parameters
        ----------
        X : array-like
            Independent parameter values (or full vector when
            *get_dependent_values* is True, or normalized when *untransform* is
            True).
        get_dependent_values : bool
            When True, *X* is treated as a full parameter vector; the
            independent part is extracted before evaluation.

        Returns
        -------
        np.ndarray
            Same shape convention as ``evaluate_nonlinear_constraints``.
        """
        factors = []
        for constraint in self._metric_space.constraints:
            factor = -1 if constraint.comparison_operator == "ge" else 1
            factors += constraint.n_metrics * [factor]

        G = self.evaluate_nonlinear_constraints(
            X,
            untransform=untransform,
            parallelization_backend=parallelization_backend,
            get_dependent_values=get_dependent_values,
        )

        factors_arr = np.array(factors)
        G_transformed = np.multiply(factors_arr, G)
        bounds_transformed = np.multiply(factors_arr, self.nonlinear_constraints_bounds)
        return G_transformed - bounds_transformed

    def check_nonlinear_constraints(
        self,
        x: npt.ArrayLike,
        cv_nonlincon_tol: float | np.ndarray = 0.0,
        get_dependent_values: bool = True,
    ) -> bool:
        """Return True if *x* satisfies all nonlinear constraints.

        Parameters
        ----------
        x : array-like
            Independent parameter values by default.  Pass
            ``get_dependent_values=False`` when supplying a full parameter
            vector (independent + dependent).
        cv_nonlincon_tol : float or array-like
            Per-constraint violation tolerance.
        get_dependent_values : bool
            When True (default), *x* contains independent values only.
            When False, *x* is a full parameter vector; the independent part
            is extracted before evaluation.
        """
        x = np.asarray(x, dtype=float).ravel()
        cv = np.atleast_1d(
            np.array(
                self.evaluate_nonlinear_constraints_violation(
                    x, get_dependent_values=get_dependent_values
                ),
                dtype=float,
            )
        )

        if np.isscalar(cv_nonlincon_tol):
            cv_nonlincon_tol = np.repeat(float(cv_nonlincon_tol), self.n_nonlinear_constraints)

        if len(cv_nonlincon_tol) != self.n_nonlinear_constraints:
            raise ValueError(
                f"Length of cv_nonlincon_tol ({len(cv_nonlincon_tol)}) does not "
                f"match number of constraints ({self.n_nonlinear_constraints})."
            )

        return bool(np.all(cv <= cv_nonlincon_tol))

    def objective_jacobian(
        self,
        x: npt.ArrayLike,
        untransform: bool = False,
        ensure_minimization: bool = False,
        dx: float = 1e-3,
    ) -> np.ndarray:
        """Compute the Jacobian of the objectives via forward finite differences.

        Parameters
        ----------
        x : array-like
            Independent parameter values in physical space (or normalized when
            ``untransform=True``).
        untransform : bool, default=False
            When True, each finite-difference probe is untransformed before
            evaluation, so the returned Jacobian is with respect to the
            transformed variables.
        ensure_minimization : bool, default=False
            When True, negate maximization objectives.
        dx : float, default=1e-3
            Finite-difference step size.

        Returns
        -------
        np.ndarray, shape (n_objectives, n_variables)
        """
        x = np.asarray(x, dtype=float).ravel()
        return _approximate_jac(
            x,
            self.evaluate_objectives,
            dx,
            untransform=untransform,
            ensure_minimization=ensure_minimization,
        )

    def nonlinear_constraint_jacobian(
        self,
        x: npt.ArrayLike,
        untransform: bool = False,
        dx: float = 1e-3,
    ) -> np.ndarray:
        """Compute the Jacobian of the nonlinear constraints via finite differences.

        Parameters
        ----------
        x : array-like
            Independent parameter values in physical space (or normalized when
            ``untransform=True``).
        untransform : bool, default=False
            When True, each finite-difference probe is untransformed before
            evaluation.
        dx : float, default=1e-3
            Finite-difference step size.

        Returns
        -------
        np.ndarray, shape (n_nonlinear_constraints, n_variables)
        """
        x = np.asarray(x, dtype=float).ravel()
        return _approximate_jac(
            x,
            self.evaluate_nonlinear_constraints,
            dx,
            untransform=untransform,
        )

    # ── Minimization transform ─────────────────────────────────────────────────

    def _apply_minimization_transform(self, F: np.ndarray) -> np.ndarray:
        """Negate columns that correspond to maximization objectives."""
        return F * np.where(self._metric_space.minimize, 1.0, -1.0)

    def transform_maximization(self, F: Any, scores: Any = None) -> Any:
        """Negate maximization-objective columns in *F*.

        Parameters
        ----------
        F : array-like
            Objective values, shape (..., n_objectives).
        scores : {'objectives', 'meta_scores', None}
            Which metric type to apply the transform to.
        """
        if scores == "objectives":
            return self._apply_minimization_transform(np.array(F))
        return F

    # ── Callbacks evaluation ──────────────────────────────────────────────────

    def evaluate_callbacks(
        self,
        population: Any = None,
        current_iteration: int | Literal["final"] = 0,
        callbacks_dir: Any = None,
        parallelization_backend: Any = None,  # noqa: ARG002
    ) -> None:
        """Evaluate registered callbacks against a population.

        Parameters
        ----------
        population :
            Population or list of individuals passed to each callback.
            When None or no callbacks are registered the call is a no-op.
        current_iteration : int
            Current generation index; used to respect each callback's
            ``frequency`` setting.
        callbacks_dir : path-like, optional
            Base directory for callback output files.  Per-callback
            subdirectories are created automatically when more than one
            callback is registered.  A ``callbacks_dir`` set at registration
            time via ``add_callback`` overrides this value for that callback.
        parallelization_backend :
            Unused; retained for API compatibility with the optimizer.
        """
        if population is None or not self._callbacks:
            return
        _logger = logging.getLogger(__name__)
        independent_names = {
            p.name for p in self._parameter_space.independent_parameters
        }
        for cb in self._callbacks:
            if not (
                current_iteration == "final"
                or current_iteration % cb.frequency == 0
            ):
                continue

            # Resolve per-callback directory.
            if cb.callbacks_dir is not None:
                _cb_dir = Path(cb.callbacks_dir)
            elif callbacks_dir is not None:
                base = Path(callbacks_dir)
                _cb_dir = base / str(cb) if len(self._callbacks) > 1 else base
                _cb_dir.mkdir(exist_ok=True, parents=True)
            else:
                _cb_dir = None

            if _cb_dir is not None and current_iteration != "final":
                cb.cleanup(_cb_dir, current_iteration)

            for individual in population:
                assignment = {
                    name: value
                    for name, value in individual.X.items()
                    if name in independent_names
                }
                # One call per individual, like every other leaf kind: the
                # pipeline runs the callback once per case or once over all
                # of them, reusing chain results cached during objective and
                # constraint evaluation.  Restricting the call to the
                # callback's cases never runs its side effect outside them.
                cb.runtime = {"individual": individual, "callbacks_dir": _cb_dir}
                try:
                    result = self._backend.evaluate(
                        assignment,
                        output_names=[cb.name],
                        cases=cb.evaluation_objects or None,
                    )
                    values = result[cb.name]
                    if not isinstance(values, list):
                        values = [values]
                    for value in values:
                        if isinstance(value, EvaluationFailure):
                            # The pipeline turns every node exception into a
                            # failure; only a CADETProcessError is an expected
                            # callback failure, anything else is a bug in the
                            # callback and must surface.
                            if value.exc is not None and not isinstance(
                                value.exc, CADETProcessError
                            ):
                                raise value.exc
                            _logger.warning(
                                f"Callback {cb.name!r} failed at iteration"
                                f" {current_iteration}: {value.reason}"
                            )
                except CADETProcessError as exc:
                    _logger.warning(
                        f"Callback {cb.name!r} failed at iteration"
                        f" {current_iteration}: {exc}",
                        exc_info=True,
                    )
                finally:
                    cb.runtime = {}

    @deprecated(deprecated_in="0.13", removed_in="0.14", use="evaluate_callbacks")
    def evaluate_callbacks_population(self, *args: Any, **kwargs: Any) -> None:
        """Call ``evaluate_callbacks``; deprecated, use that method directly."""
        self.evaluate_callbacks(*args, **kwargs)

    # ── Meta scores evaluation ────────────────────────────────────────────────

    def evaluate_meta_scores(
        self,
        X: npt.ArrayLike,
        untransform: bool = False,
        parallelization_backend: Any = None,
        get_dependent_values: bool = True,
    ) -> np.ndarray:
        """Evaluate meta-score functions for each individual in *X*.

        Meta scores run through the same evaluation pipeline as objectives:
        parameter values are written into evaluation objects, the evaluator
        chain runs, and each meta-score function receives the chain output.

        Parameters
        ----------
        X : array-like
            1-D (single individual) or 2-D (population) of independent
            parameter values in physical space (or normalized when
            ``untransform=True``).
        untransform : bool
            When True, denormalize *X* from normalized coordinates first.
        parallelization_backend : ParallelizationBackendBase, optional
            When provided, individuals are evaluated in parallel.
        get_dependent_values : bool
            When True (default), *X* contains independent values only and
            dependent values will be resolved internally.  When False, *X* is
            a full parameter vector; the independent part is extracted first.

        Returns
        -------
        np.ndarray
            1-D when *X* is 1-D; 2-D (n_individuals, n_meta_scores) otherwise.
        """
        X = np.array(X)
        X_2d = np.array(X, ndmin=2)

        if untransform:
            X_2d = np.array([self.untransform(x) for x in X_2d])

        if not get_dependent_values:
            X_2d = np.array([self.get_independent_values(x) for x in X_2d])

        if not self._meta_scores:
            return np.zeros((len(X_2d), 0))

        Y = self._evaluate_targets(X_2d, self._meta_scores, parallelization_backend)
        Y_2d = Y.reshape(len(X_2d), -1)

        if X.ndim == 1:
            return Y_2d[0]
        return Y_2d

    def evaluate_multi_criteria_decision_functions(
        self, pareto_front: Any = None
    ) -> list:
        """Apply registered MCDFs to the Pareto front; return indices of selected individuals.

        Each registered function receives *pareto_front* (a ``Population``) and
        must return a sequence of indices selecting "best" individuals from it.
        When multiple functions are registered, results are concatenated (union).
        Returns an empty list when no functions are registered.

        Parameters
        ----------
        pareto_front : Population
            The current Pareto front.

        Returns
        -------
        list
            Indices into *pareto_front* for the selected individuals.
        """
        if not self._multi_criteria_decision_functions:
            return []
        selected: list = []
        for mcdf in self._multi_criteria_decision_functions:
            result = mcdf(pareto_front)
            if result is not None:
                selected.extend(result)
        return selected

    # ── Population creation ───────────────────────────────────────────────────

    def _metric_columns(
        self,
        records: list[_MetricRecord],
        values: npt.ArrayLike,
        n: int,
        kind: str,
    ) -> dict[str, np.ndarray]:
        """Split a flat value matrix into named metric columns.

        *values* has one row per individual; each record consumes
        ``metric.n_metrics`` columns and is reshaped to the metric's
        declared shape.
        """
        values = np.asarray(values, dtype=float).reshape(n, -1)
        n_total = sum(record.metric.n_metrics for record in records)
        if values.shape[1] != n_total:
            raise CADETProcessError(
                f"Expected {n_total} {kind} values per individual, "
                f"got {values.shape[1]}."
            )
        columns: dict[str, np.ndarray] = {}
        offset = 0
        for record in records:
            metric = record.metric
            block = values[:, offset:offset + metric.n_metrics]
            columns[metric.name] = block.reshape(n, *metric.shape)
            offset += metric.n_metrics
        return columns

    def create_population(
        self,
        X: npt.ArrayLike,
        F: npt.ArrayLike | None = None,
        G: npt.ArrayLike | None = None,
        M: npt.ArrayLike | None = None,
        untransform: bool = False,
        get_dependent_values: bool = False,
    ) -> Population:
        """Create a columnar ``Population`` from parameter and metric arrays.

        Parameters
        ----------
        X : array-like
            Parameter vectors, one row per individual.  Full vectors by
            default; pass ``get_dependent_values=True`` for
            independent-only rows and ``untransform=True`` for normalized
            coordinates.
        F, G, M : array-like, optional
            Objective, nonlinear-constraint, and meta-score values in
            physical direction, one row per individual, flattened in
            registration order.
        """
        X = np.array(X, ndmin=2)
        if untransform:
            X = np.array([self.untransform(x) for x in X])
        if get_dependent_values:
            X = np.array([self._resolve_full_vector(x) for x in X])

        n = len(X)
        if X.shape[1] != self.n_variables:
            raise CADETProcessError(
                f"Expected {self.n_variables} parameter values per individual, "
                f"got {X.shape[1]}."
            )

        X_columns = {
            name: X[:, i] for i, name in enumerate(self.variable_names)
        }

        metrics: dict[str, np.ndarray] = {}
        if F is not None:
            metrics.update(self._metric_columns(self._objectives, F, n, "objective"))
        if G is not None:
            metrics.update(
                self._metric_columns(
                    self._nonlinear_constraints, G, n, "nonlinear constraint"
                )
            )
        if M is not None:
            metrics.update(
                self._metric_columns(self._meta_scores, M, n, "meta score")
            )

        return Population(
            X=X_columns,
            metrics=metrics,
            metric_space=self._metric_space,
            parameter_space=self._parameter_space,
        )

    # ── String representations ────────────────────────────────────────────────

    def __str__(self) -> str:
        """Return the problem name."""
        return self.name

    def __repr__(self) -> str:
        """Return a short developer representation."""
        return (
            f"OptimizationProblem(name={self.name!r}, "
            f"n_variables={self.n_variables}, "
            f"n_independent_variables={self.n_independent_variables})"
        )
