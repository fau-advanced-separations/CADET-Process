from __future__ import annotations

import inspect
import re
import uuid as _uuid_mod
from collections.abc import Callable, Mapping
from functools import wraps
from pathlib import Path
from typing import Any

import numpy as np
from pipefunc import PipeFunc, Pipeline

from CADETProcess.CADETProcessError import CADETProcessError
from CADETProcess.parameter_space.space import ParameterSpace

from .errors import EvaluationFailure

__all__ = ["EvaluationPipeline"]

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# Output name of the ``set_values`` root node and the axis input name a mapped
# node consumes: ``evaluation_contexts[case] -> output[case]``.
_EVALUATION_CONTEXTS = "evaluation_contexts"
_TRIAL_CONTEXT = "_trial_context"
# The one mapped axis name.  All mapspec strings are generated through
# ``_generate_mapspec`` so the string form cannot drift; user-supplied
# ``mapspec=`` strings are the escape hatch and pass through verbatim.
_CASE_AXIS = "case"
# Stable UUID slot for the zero-case mode: cache entries are keyed on
# (x_key, uuid), and without a case the x_key alone identifies the
# evaluation.  A fixed constant keeps keys stable across processes.
_NO_CASE_UUID = "__no_case__"
# Whole-value root inputs to the ``set_values`` node on the mapped path: the
# per-call resolved case subset and the cache-busting nonce.  Both are
# consumed whole (never indexed by a mapspec), so ``pipeline.map`` treats them
# as scalar roots, not mapped axes.
_RUN_CASES_ARG = "cases"
_CACHE_NONCE_ARG = "cache_nonce"


class _EvaluationContext:
    """Stable, serializable cache key combining a parameter assignment and a case.

    Pipefunc caches by argument value.  Cases are mutable, so passing
    the raw object would produce stale cache hits whenever ``set_values`` mutates it.
    Wrapping ``(x_key, obj_uuid)`` gives a key that is:
    - correct: distinct for different x or different objects
    - stable: UUID survives pickling, so disk/shared-memory caches work across processes
    """

    __slots__ = ("x_key", "obj", "_uuid", "assignment")

    def __init__(
        self,
        x_key: tuple,
        obj: Any,
        obj_uuid: str,
        assignment: Mapping[str, Any] | None = None,
    ) -> None:
        self.x_key = x_key
        self.obj = obj
        self._uuid = obj_uuid
        self.assignment = assignment

    def __hash__(self) -> int:
        return hash((self.x_key, self._uuid))

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _EvaluationContext)
            and self.x_key == other.x_key
            and self._uuid == other._uuid
        )

    def __reduce__(self) -> tuple:
        # Only x_key and _uuid define identity (see __hash__/__eq__).
        # obj is runtime-only and may not be picklable (e.g. local lambdas in
        # event transforms).  Cross-process cache lookups only need the key.
        return (_EvaluationContext, (self.x_key, None, self._uuid))


def _validate_identifier(name: str) -> None:
    if not _IDENTIFIER_RE.match(name):
        raise ValueError(f"{name!r} is not a valid Python identifier")


def _resolve_cases(
    all_cases: list[Any], requested: list[Any] | None
) -> list[Any]:
    """Resolve a per-call case restriction against the registered set.

    `None` runs all registered cases in registration order.  A list restricts
    the run to those cases in request order; an unknown case or an empty list
    raises.  This is a whole-run restriction, distinct from mid-graph per-node
    subset routing: excluded cases never enter the graph.
    """
    if requested is None:
        return list(all_cases)
    if not requested:
        raise ValueError("cases must not be empty; pass None for all.")
    unknown = [o for o in requested if o not in all_cases]
    if unknown:
        raise ValueError(f"Unknown case(s): {unknown}")
    return list(requested)


def _find_failure(value: Any, collects: bool) -> EvaluationFailure | None:
    """Return a propagating failure found in *value*, else None.

    A scalar argument is a failure when it is itself an `EvaluationFailure`.
    A fan-in node (`collects`) also fails when any element of its mapped input
    array is one: a failed object must fail the aggregate (the `bad_metrics`
    default) rather than reach the user reducer as a sentinel among floats.
    The array scan is gated on `collects` so per-case nodes never iterate a
    large numeric data array looking for sentinels that cannot be there.
    """
    if isinstance(value, EvaluationFailure):
        return value
    if collects and isinstance(value, np.ndarray):
        for element in value.ravel():
            if isinstance(element, EvaluationFailure):
                return element
    return None


def _to_case_list(value: Any) -> Any:
    """Hand a `MaskedArray` collector input over as a list, else pass through.

    A `collects` fan-in receives its mapped axis as an object-dtype
    ``MaskedArray``; by the time the reducer runs, ``_find_failure`` has
    guaranteed no element is masked (a failed object was propagated already).
    Hand the reducer a plain list with one entry per case, the same type
    `EvaluationPipeline.evaluate` returns for a per-case target.  Neither
    the mask nor the object dtype is meaningful to the reducer: numpy's
    masked reductions (``np.max``/``np.min``) crash on an all-unmasked array,
    and ufuncs such as ``np.log`` reject object arrays, while numpy converts
    a list of floats to a numeric array on its own.
    """
    if isinstance(value, np.ma.MaskedArray):
        return list(np.asarray(value))
    return value


def _wrap_with_failure_propagation(
    func: Callable, stage: str, collects: bool = False
) -> Callable:
    """Return a wrapper that propagates EvaluationFailure and catches exceptions.

    If any argument is an `EvaluationFailure` (or, for a `collects` fan-in node,
    contains one in its mapped array), that failure is returned immediately
    without calling `func`.  Otherwise `func` is called normally; any exception
    is caught and returned as a new `EvaluationFailure`.

    A `CADETProcessError` is an expected failure (solver failure, validation
    rejection) and counts as deterministic (`recoverable=False`): it is cached,
    so a duplicate x does not repeat a simulation known to fail.  Any other
    exception defaults to `recoverable=True` (transient: do not cache), since a
    misclassified transient failure permanently poisons a legitimately good x,
    while the opposite mistake only costs an occasional re-crash at a duplicate
    x.  An exception can override either default by setting `recoverable`.
    """

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        for v in (*args, *kwargs.values()):
            failure = _find_failure(v, collects)
            if failure is not None:
                return failure
        if collects:
            args = tuple(_to_case_list(a) for a in args)
            kwargs = {k: _to_case_list(v) for k, v in kwargs.items()}
        try:
            return func(*args, **kwargs)
        except Exception as e:
            recoverable = getattr(
                e, "recoverable", not isinstance(e, CADETProcessError)
            )
            return EvaluationFailure(stage=stage, reason=str(e), exc=e, recoverable=recoverable)

    return wrapper


def _make_injection_wrapper(func: Callable, requires: list[str]) -> Callable:
    """Wrap `func` so its parameter names match `requires`.

    Pipefunc wires nodes by matching argument names to upstream `output_name` values.
    When a user function's argument names do not match the upstream output names,
    this wrapper creates an intermediate function whose signature does match,
    forwarding the arguments positionally to `func`.

    The `requires` entries must be valid Python identifiers.
    """
    for name in requires:
        _validate_identifier(name)

    @wraps(func)
    def wrapper(**kwargs: Any) -> Any:
        return func(*(kwargs[name] for name in requires))

    sig_params = [
        inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY)
        for name in requires
    ]
    wrapper.__signature__ = inspect.Signature(sig_params)
    return wrapper


def _make_root_wrapper(func: Callable, arg_name: str) -> Callable:
    """Pass the object or trial assignment carried by a root context.

    A failed parameter write delivers an `EvaluationFailure` in place of the
    context; it is passed on unchanged.
    """

    def wrapper(**kwargs: Any) -> Any:
        ctx: _EvaluationContext | EvaluationFailure = kwargs[arg_name]
        if isinstance(ctx, EvaluationFailure):
            return ctx
        return func(ctx.obj)

    wrapper.__signature__ = inspect.Signature(
        [inspect.Parameter(arg_name, inspect.Parameter.KEYWORD_ONLY)]
    )
    return wrapper


def _guard_recoverable_writes(cache: Any) -> None:
    """Patch *cache* so recoverable ``EvaluationFailure`` values are never written.

    pipefunc's per-node cache has no native hook to skip a write conditionally
    on the result value, so the cache's own ``put`` is wrapped in place.
    Recoverable (transient) failures must not be cached: caching one would
    permanently poison a legitimately good x across restarts.  Deterministic
    failures (``recoverable=False``) still cache normally, since re-running a
    deterministic crash just crashes again.
    """
    original_put = cache.put

    def put(key: Any, value: Any, *args: Any, **kwargs: Any) -> None:
        if isinstance(value, EvaluationFailure) and value.recoverable:
            return
        original_put(key, value, *args, **kwargs)

    cache.put = put


def _make_set_values_node(space: ParameterSpace, *, include_trial: bool = False) -> PipeFunc:
    """Build the unmapped root node that writes ``x`` and emits the context sequence.

    The node takes the assignment mapping ``x`` (the genuine graph root), writes
    it into every evaluation object via ``space.set_values``, and returns an
    ordered ``list[_EvaluationContext]`` carrying the live configured objects.
    Downstream mapped nodes introduce the ``case`` axis by indexing this
    sequence; the node itself is unmapped, so ``set_values`` runs once per call,
    not once per case (the single-write-path invariant).

    The closure captures only *space*, never the pipeline or ``OptimizationProblem``
    (the anti-recursion invariant), which is what the space-owned per-case UUID
    makes possible.

    ``cache=False``: the node mutates shared objects, so a cache hit would return
    stale-state references; re-running every call preserves current behavior and
    costs nothing (the simulation caches downstream).

    Two further whole-value root inputs carry per-call control that a baked
    closure cannot see: *cases* is the already-resolved run subset (excluded
    cases never enter the axis), and *cache_nonce* is appended to ``x_key``
    when set (``bypass_cache``) so every downstream node misses this run while
    other assignments' cache entries stay intact.
    """

    def set_values(
        x: Mapping[str, Any],
        cases: list[Any],
        cache_nonce: str | None,
    ) -> list[_EvaluationContext | EvaluationFailure]:
        try:
            if include_trial:
                assignment = space._set_values(x)
            else:
                space.set_values(x)
                assignment = None
        except CADETProcessError as e:
            # A refused write is an expected failure of the candidate: return
            # it like every other node does, one per case, rather than raise
            # through pipefunc, which reports a raise as a crash.
            failure = EvaluationFailure(
                stage=_EVALUATION_CONTEXTS, reason=str(e), exc=e, recoverable=False
            )
            return [failure] * max(len(cases), 1)
        x_key: tuple = tuple(
            (p.name, x[p.name]) for p in space.independent_parameters
        )
        if cache_nonce is not None:
            x_key = x_key + (cache_nonce,)
        if not cases:
            # Objectless mode is one sentinel context, not an empty axis: an
            # empty fan would leave a downstream scalar reducer with nothing.
            return [_EvaluationContext(x_key, dict(x), _NO_CASE_UUID, assignment)]
        return [
            _EvaluationContext(x_key, obj, space.case_uuid(obj), assignment)
            for obj in cases
        ]

    set_values.__signature__ = inspect.Signature(
        [
            inspect.Parameter("x", inspect.Parameter.POSITIONAL_OR_KEYWORD),
            inspect.Parameter(
                _RUN_CASES_ARG, inspect.Parameter.POSITIONAL_OR_KEYWORD
            ),
            inspect.Parameter(
                _CACHE_NONCE_ARG, inspect.Parameter.POSITIONAL_OR_KEYWORD
            ),
        ]
    )
    # Declare the axis-source mapspec explicitly (empty input axes, one
    # ``case`` output axis: ``set_values`` produces the whole sequence in one
    # call).  This is byte-for-byte what pipefunc would otherwise autogenerate,
    # but autogeneration fires a bare ``print`` on every pipeline build; setting
    # it here keeps the now-unconditional mapped path quiet.
    return PipeFunc(
        set_values,
        output_name=_EVALUATION_CONTEXTS,
        cache=False,
        mapspec=f"... -> {_EVALUATION_CONTEXTS}[{_CASE_AXIS}]",
    )


def _trial_context(evaluation_contexts: list[_EvaluationContext]) -> _EvaluationContext:
    """Expose the resolved assignment once, downstream of the parameter write."""
    context = evaluation_contexts[0]
    return _EvaluationContext(context.x_key, context.assignment, _NO_CASE_UUID)


class _NodeSpec:
    """Registration record for one evaluator; the PipeFunc is built later.

    Node construction is deferred to ``_get_pipeline`` because per-case
    semantics resolve against the whole graph: a collector
    (``per_case=False``) registered last leaves its downstream nodes without
    an axis to fan over, so effective mapspecs cannot be finalized at
    registration time.
    """

    __slots__ = ("func", "output_name", "requires", "cache", "per_case", "mapspec")

    def __init__(
        self,
        func: Callable,
        output_name: str,
        requires: list[str] | None,
        cache: bool,
        per_case: bool | None,
        mapspec: str | None,
    ) -> None:
        self.func = func
        self.output_name = output_name
        self.requires = requires
        self.cache = cache
        self.per_case = per_case
        self.mapspec = mapspec


def _generate_mapspec(
    output_name: str,
    requires: list[str] | None,
    axis_inputs: set[str],
) -> str:
    """Generate the mapspec string for a per-case node.

    The single point where mapspec strings are written, so the string form
    cannot drift as signatures evolve.  Inputs in *axis_inputs* carry the
    case axis and are indexed; other inputs (outputs of collectors) are
    consumed whole.  A root node (``requires is None``) fans over the
    ``evaluation_contexts`` sequence.
    """
    if requires is None:
        input_names = [_EVALUATION_CONTEXTS]
        axis_inputs = {_EVALUATION_CONTEXTS}
    else:
        input_names = requires
    inputs = ", ".join(
        f"{name}[{_CASE_AXIS}]" if name in axis_inputs else name
        for name in input_names
    )
    return f"{inputs} -> {output_name}[{_CASE_AXIS}]"


def _mapspec_output_has_axis(mapspec: str) -> bool:
    """Whether an explicit mapspec string produces an axis-bearing output."""
    _, _, rhs = mapspec.partition("->")
    return f"[{_CASE_AXIS}]" in rhs


def _check_node_options(
    output_name: str,
    requires: list[str] | None,
    per_case: bool | None,
    mapspec: str | None,
) -> None:
    """Reject node options that are contradictory regardless of the graph."""
    if per_case is not None and mapspec is not None:
        raise ValueError(
            "per_case and mapspec are mutually exclusive: per_case is "
            "the normal API, mapspec the raw escape hatch; supply one."
        )
    if per_case is False and requires is None:
        raise ValueError(
            f"per_case=False on root node {output_name!r}: a root has no "
            "mapped upstream to collect. Declare requires= or drop "
            "per_case."
        )


def _effective_mapspec(
    output_name: str,
    requires: list[str] | None,
    per_case: bool | None,
    mapspec: str | None,
    axis_bearing: Mapping[str, bool],
) -> str | None:
    """Resolve one node's effective mapspec; ``None`` marks a whole-value node.

    The single rule deciding whether a node runs once per case, shared by
    the build (`EvaluationPipeline._resolve_mapspecs`) and the
    registration-time query (`EvaluationPipeline.is_per_case`), so the
    metric layout declared at registration cannot disagree with execution.
    *axis_bearing* maps already-resolved producers to whether their output
    carries the case axis; requires missing from it are external inputs.

    Raises
    ------
    ValueError
        If ``per_case=True`` is declared on a node whose inputs all come
        from collectors: there is no axis left to run it per case.
    """
    if mapspec is not None:
        return mapspec
    if per_case is False:
        return None
    axis_inputs = {r for r in (requires or []) if axis_bearing.get(r, False)}
    if requires is None or axis_inputs:
        # Requiring the case contexts never decides the mode, it follows it:
        # a per-case node receives its own case, a whole-value node all.
        if requires is not None and _EVALUATION_CONTEXTS in requires:
            axis_inputs = axis_inputs | {_EVALUATION_CONTEXTS}
        return _generate_mapspec(output_name, requires, axis_inputs)
    if per_case is True:
        raise ValueError(
            f"per_case=True on {output_name!r}, but its inputs {requires} "
            "are all collector (per_case=False) outputs: there is no case "
            "axis left to run it per case. Drop per_case or declare it "
            "False."
        )
    # Downstream of collectors only: no axis to fan over.
    return None


def _has_axis(mapspec: str | None) -> bool:
    """Whether an effective mapspec (``None`` = whole value) carries the axis."""
    return mapspec is not None and _mapspec_output_has_axis(mapspec)


def _make_node(
    func: Callable,
    output_name: str,
    requires: list[str] | None,
    cache: bool = True,
    mapspec: str | None = None,
    collects: bool = False,
    trial_input: bool = False,
) -> PipeFunc:
    """Build a `PipeFunc` node with failure propagation and optional arg injection.

    A node with ``requires`` receives its named upstream outputs (single elements
    under a mapspec, whole values otherwise).  A root node (``requires is None``)
    consumes the ``evaluation_contexts`` axis. A root requesting ``_TRIAL_CONTEXT``
    consumes the physical assignment once, as a whole value.

    ``collects`` marks a mapped fan-in node (whole-value consumer of a mapped
    axis): its wrapper scans its input array and propagates a failure if any
    case failed, so a failed case fails the aggregate rather than reaching
    the user reducer as a sentinel among floats.
    """
    safe = _wrap_with_failure_propagation(func, stage=output_name, collects=collects)
    if trial_input:
        node_func = _make_root_wrapper(safe, _TRIAL_CONTEXT)
    elif requires is not None:
        node_func = _make_injection_wrapper(safe, requires)
    else:
        node_func = _make_root_wrapper(safe, _EVALUATION_CONTEXTS)
    return PipeFunc(node_func, output_name=output_name, cache=cache, mapspec=mapspec)


class EvaluationPipeline:
    """DAG-based evaluation engine backed by `pipefunc.Pipeline`.

    Parameterized by a `ParameterSpace`; cannot be constructed without one.
    `evaluate(assignment)` writes parameter values into mapped targets via
    `space.set_values`,
    then runs the registered node graph and returns all (or selected) named outputs.

    `pipefunc` is an internal implementation detail.  No `PipeFunc` or `Pipeline`
    objects appear in the public API.

    Parameters
    ----------
    space : ParameterSpace
        Owns the cases and parameter mappers. `evaluate` passes the named
        assignment to `space.set_values` before running the graph.
    show_progress : bool, optional
        Display progress for internal evaluation steps. Defaults to False.

    Examples
    --------
    >>> pipeline = EvaluationPipeline(space)
    >>> pipeline.add_evaluator(simulate, output_name="simulation_results")
    >>> pipeline.add_evaluator(
    ...     fractionate, output_name="fractionation_results",
    ...     requires=["simulation_results"],
    ... )
    >>> results = pipeline.evaluate({"length": 0.5})
    >>> results["fractionation_results"]
    """

    def __init__(
        self,
        space: ParameterSpace,
        cache_dir: str | Path | None = None,
        show_progress: bool = False,
    ) -> None:
        if not isinstance(space, ParameterSpace):
            raise TypeError(f"Expected ParameterSpace, got {type(space).__name__}")
        self._space = space
        self.show_progress = show_progress
        self._cache_dir: Path | None = Path(cache_dir) if cache_dir is not None else None
        self._specs: list[_NodeSpec] = []
        self._output_names: list[str] = []
        self._pipeline: Pipeline | None = None
        # Effective per-node mapspecs (explicit or generated), finalized at
        # build time; None entries are whole-value consumers.
        self._effective_mapspecs: dict[str, str | None] = {}

    def __getstate__(self) -> dict[str, Any]:
        """Drop the built pipeline; it is rebuilt lazily after unpickling.

        pipefunc pickles each node function in its own cloudpickle pass, so
        an unpickled built pipeline's ``set_values`` node would hold a private
        copy of the space, distinct from ``self._space`` and from the cases
        callers pass in.  Rebuilding from ``_specs`` binds it to the one copy.
        """
        state = self.__dict__.copy()
        state["_pipeline"] = None
        return state

    # ------------------------------------------------------------------
    # Registration

    def add_evaluator(
        self,
        func: Callable,
        output_name: str,
        requires: list[str] | None = None,
        cache: bool = True,
        per_case: bool | None = None,
        mapspec: str | None = None,
    ) -> None:
        """Register a callable as a named node in the evaluation DAG.

        Parameters
        ----------
        func : callable
            The function to register.  Its return value becomes the named output.
            When `requires` is None, `func`'s own argument names must match
            upstream `output_name` values so pipefunc can wire them.
            When `requires` is given, a wrapper is generated whose argument names
            match the `requires` list, so `func`'s argument names are irrelevant.
        output_name : str
            Name of this node's output in the DAG.  Must be a valid Python
            identifier and unique within this pipeline.
        requires : list[str], optional
            Ordered list of upstream output names to inject as positional arguments
            to `func`.  When given, `func` must accept ``len(requires)`` positional
            arguments.  When None, pipefunc wires `func` by its own argument names.
        cache : bool
            Whether to cache the output of this node.  Defaults to True.
            Pass False for nodes with side effects (e.g. callbacks) where
            repeated execution is intentional and results need not be stored.
        per_case : bool, optional
            Whether this node runs once per case (the default
            semantic) or once, collecting the per-case results of its inputs
            as a list with one entry per case (``False``, a whole-value
            consumer that may reduce it).  The effective mapspec strings are
            generated at build time through one central helper.  Left unset,
            it is inferred from the graph: the node runs per case unless all
            its inputs are collector outputs, in which case it runs once.
            ``True`` in that position raises at build time.  A per-case node
            feeding a collector must not return a ``list``, ``ndarray`` or
            ``dict``: pipefunc cannot cache such outputs on the mapped axis
            (pipefunc/pipefunc#987), so the collector fails on every call;
            return a ``tuple`` instead.  Mutually exclusive with `mapspec`.
        mapspec : str, optional
            Escape hatch: a raw pipefunc axis-mapping string, e.g.
            ``"evaluation_contexts[case] -> out[case]"``, passed through
            verbatim.  The graph always executes once via ``pipeline.map`` over
            the whole case axis.

        Raises
        ------
        TypeError
            If `func` is not callable.
        ValueError
            If `output_name` is already registered or is not a valid identifier,
            if any entry in `requires` is not a valid identifier, if both
            `per_case` and `mapspec` are supplied, or if ``per_case=False``
            is declared on a root node (nothing to collect).
        """
        if not callable(func):
            raise TypeError(f"Expected callable, got {type(func).__name__}")
        _validate_identifier(output_name)
        for required in requires or []:
            _validate_identifier(required)
        if output_name in self._output_names:
            raise ValueError(f"output_name {output_name!r} is already registered")
        _check_node_options(output_name, requires, per_case, mapspec)

        self._specs.append(
            _NodeSpec(func, output_name, requires, cache, per_case, mapspec)
        )
        self._output_names.append(output_name)
        self._pipeline = None  # invalidate cached pipeline

    # ------------------------------------------------------------------
    # Evaluation

    @property
    def output_names(self) -> list[str]:
        """list[str]: All registered output names, in registration order."""
        return list(self._output_names)

    def _resolve_mapspecs(self) -> dict[str, str | None]:
        """Finalize the effective mapspec for every node.

        Default (``per_case`` unset or True) nodes get generated mapspecs:
        roots fan over ``evaluation_contexts``; downstream nodes fan over
        whichever of their inputs carry the axis.  A node whose inputs all come
        from collectors has no axis to fan over and stays a whole-value node.
        Specs are processed producers-first so axis-bearing propagates through
        chains regardless of registration order.
        """
        effective: dict[str, str | None] = {}
        axis_bearing: dict[str, bool] = {}
        pending = list(self._specs)
        registered = {s.output_name for s in self._specs}
        while pending:
            progressed = False
            for spec in list(pending):
                deps = [
                    r for r in (spec.requires or []) if r in registered
                ]
                if any(d not in axis_bearing for d in deps):
                    continue  # a producer is not resolved yet
                resolved = _effective_mapspec(
                    spec.output_name,
                    spec.requires,
                    spec.per_case,
                    spec.mapspec,
                    axis_bearing,
                )
                effective[spec.output_name] = resolved
                axis_bearing[spec.output_name] = _has_axis(resolved)
                pending.remove(spec)
                progressed = True
            if not progressed:
                cycle = [s.output_name for s in pending]
                raise ValueError(f"Cyclic requires among nodes: {cycle}")
        return effective

    def is_per_case(
        self,
        requires: list[str] | None,
        per_case: bool | None = None,
        mapspec: str | None = None,
        output_name: str = "query",
    ) -> bool:
        """Whether a node with this wiring would run once per case.

        Resolves against the nodes registered so far with the same rule the
        build applies, so a caller can declare its output layout before
        registering the node.  Unset *per_case* is inferred from the graph:
        a node whose inputs are all collector outputs runs once.
        *output_name* only labels error messages; it is the name of the node
        the caller is about to register.

        Raises
        ------
        ValueError
            If the options are contradictory (see `add_evaluator`), or if
            ``per_case=True`` is declared downstream of collectors only.
        """
        _check_node_options(output_name, requires, per_case, mapspec)
        axis_bearing = {
            name: _has_axis(resolved)
            for name, resolved in self._resolve_mapspecs().items()
        }
        return _has_axis(
            _effective_mapspec(
                output_name, requires, per_case, mapspec, axis_bearing
            )
        )

    def _graph_nodes(self) -> list[PipeFunc]:
        """Build the pipefunc nodes, prepending the ``set_values`` root.

        The graph roots on ``x`` and fans the case axis off the
        ``evaluation_contexts`` sequence, so the ``set_values`` node must exist.
        """
        self._effective_mapspecs = self._resolve_mapspecs()
        include_trial = _TRIAL_CONTEXT not in self._output_names and any(
            s.requires == [_TRIAL_CONTEXT] for s in self._specs
        )
        nodes = [
            _make_node(
                s.func,
                s.output_name,
                s.requires,
                cache=s.cache,
                mapspec=self._effective_mapspecs[s.output_name],
                # A whole-value consumer (mapspec None, has upstreams) is a
                # fan-in: scan its input array for failed objects.
                collects=(
                    self._effective_mapspecs[s.output_name] is None
                    and s.requires is not None
                ),
                trial_input=include_trial and s.requires == [_TRIAL_CONTEXT],
            )
            for s in self._specs
        ]
        roots = [_make_set_values_node(self._space, include_trial=include_trial)]
        if include_trial:
            roots.append(PipeFunc(_trial_context, _TRIAL_CONTEXT, cache=False))
        return [*roots, *nodes]

    def _get_pipeline(self) -> Pipeline:
        """Return the cached pipeline, building it if necessary.

        The pipeline is rebuilt whenever ``add_evaluator`` is called after a
        previous build.  Within a stable registration phase the same instance
        is reused across ``evaluate`` calls.
        """
        if self._pipeline is None:
            if not self._specs:
                raise RuntimeError(
                    "No evaluators registered.  Call add_evaluator before evaluate."
                )
            nodes = self._graph_nodes()
            if self._cache_dir is not None:
                self._cache_dir.mkdir(parents=True, exist_ok=True)
                self._pipeline = Pipeline(
                    nodes,
                    cache_type="disk",
                    # lru_shared=False keeps the in-memory LRU a plain dict; the
                    # shared variant backs it with a multiprocessing.Manager
                    # process that is never torn down and deadlocks interpreter
                    # exit on Python 3.12.  A process-shared cache buys nothing
                    # here: parallelism is per-individual, so each worker holds
                    # its own pipeline copy.
                    cache_kwargs={
                        "cache_dir": str(self._cache_dir),
                        "lru_shared": False,
                    },
                    validate_type_annotations=False,
                )
            else:
                self._pipeline = Pipeline(
                    nodes,
                    cache_type="hybrid",
                    # shared=False: plain in-process dict instead of a
                    # Manager-backed one.  See the disk branch above.
                    cache_kwargs={"shared": False},
                    validate_type_annotations=False,
                )
            _guard_recoverable_writes(self._pipeline.cache)
        return self._pipeline

    def evaluate(
        self,
        assignment: Mapping[str, Any],
        output_names: list[str] | None = None,
        bypass_cache: bool = False,
        cases: list[Any] | None = None,
    ) -> dict[str, Any]:
        """Set parameter values and run the evaluation graph.

        The `Pipeline` instance is reused across calls.  Cache invalidation is
        handled by ``_EvaluationContext``: each call constructs a context keyed on
        ``(x_key, obj_uuid)``, where ``x_key`` is the registration-ordered
        ``(name, value)`` tuple of the independent assignment.  Results for
        different assignments are naturally distinct cache entries without manual
        cache clearing; assignments that only differ in a categorical value are
        distinct entries too.  Intermediate nodes shared by multiple requested outputs
        within a single call are computed only once.

        When the parameter space has no registered cases, the assignment
        itself takes the case's place: entry evaluators (those
        without ``requires``) receive the assignment mapping directly
        instead of a case, and the run follows the single-result return
        convention.

        Parameters
        ----------
        assignment : Mapping
            Values for the independent parameters by name, in physical units.
            Order-insensitive.  Numeric vectors are an encoding owned by
            ``TransformedSpace``; decode first:
            ``pipeline.evaluate(TransformedSpace(space).decode(x))``.
        output_names : list[str], optional
            Output names to compute.  `None` computes all registered outputs.
            Requesting a subset exploits pipefunc's lazy evaluation: only the
            subgraph needed for the requested outputs is executed.
        bypass_cache : bool
            When True, recompute every node for this call instead of reading
            cached results.  The cache is not cleared: entries of other calls
            stay intact and later calls without the flag still hit them.
            Useful for debugging to confirm that results are not stale.
        cases : list, optional
            Restrict the run to these registered cases.  `None` runs all
            registered cases.  The return convention follows the selected
            subset: one case gives plain values, several give lists.

        Returns
        -------
        dict[str, Any]
            Mapping from output name to result.  For a single case (or none
            registered) the values are plain results (or `EvaluationFailure`).
            For multiple cases the values are lists indexed by case.  Results
            may be `EvaluationFailure` instances when a node failed.
        """
        if not isinstance(assignment, Mapping):
            raise TypeError(
                "evaluate takes a named assignment (Mapping of parameter name "
                "to value); numeric vectors are an encoding owned by "
                "TransformedSpace — decode first: "
                "pipeline.evaluate(TransformedSpace(space).decode(x))."
            )

        if output_names is None:
            output_names = self._output_names
        else:
            unknown = [t for t in output_names if t not in self._output_names]
            if unknown:
                raise ValueError(f"Unknown target(s): {unknown}")

        return self._evaluate_mapped(
            assignment, output_names, bypass_cache, cases
        )

    def _evaluate_mapped(
        self,
        assignment: Mapping[str, Any],
        output_names: list[str],
        bypass_cache: bool,
        cases: list[Any] | None,
    ) -> dict[str, Any]:
        """Run a mapped graph once via ``pipeline.map`` over the case axis.

        The ``set_values`` node writes ``x`` and emits the ordered
        ``evaluation_contexts`` sequence; ``pipeline.map`` fans every mapped node
        over that axis.  Two kinds of target are reshaped differently:

        - A mapped target yields one value per case; it follows the loop's
          convention (one case, or none, unwraps to a plain value;
          several give a list).
        - An unmapped target returns one value as-is. It may reduce a per-case
          array or consume the trial assignment once.

        A failed case propagates its ``EvaluationFailure`` sentinel in the
        mapped array, and a fan-in node fails the aggregate rather than reducing
        over it (see ``_find_failure``); no ``MaskedArray`` is involved.

        Per-call control reaches the baked ``set_values`` root through two
        whole-value ``pipeline.map`` inputs: the resolved run subset restricts
        the case axis, and a cache nonce (set only when ``bypass_cache``)
        forces every node to miss this run.

        Sequential (``parallel=False``) is deliberate for the first increment;
        parallel mapped execution is deferred alongside ``map_async``.
        """
        effective_cases = _resolve_cases(self._space.cases, cases)
        cache_nonce = _uuid_mod.uuid4().hex if bypass_cache else None
        # ``output_names`` trims the run to the requested outputs (unrequested
        # callbacks never fire).  pipefunc builds the trimmed subpipeline over
        # the main pipeline's (failure-guarded) cache, so cache entries persist
        # across calls and shared upstream work is reused across target sets
        # (pipefunc/pipefunc#975, released in 0.93.1; the pinned floor).
        pipeline = self._get_pipeline()
        result = pipeline.map(
            {
                "x": dict(assignment),
                _RUN_CASES_ARG: effective_cases,
                _CACHE_NONCE_ARG: cache_nonce,
            },
            output_names=set(output_names),
            parallel=False,
            show_progress=self.show_progress,
        )

        mapspec_by_name = self._effective_mapspecs
        # Zero and one effective case both unwrap to a plain value;
        # base this on the effective (restricted) cases, not the full space.
        single = len(effective_cases) <= 1
        out: dict[str, Any] = {}
        for t in output_names:
            if mapspec_by_name[t] is None:
                # Whole-value fan-in: the node already reduced to one value.
                out[t] = result[t].output
            else:
                values = list(result[t].output)
                out[t] = values[0] if single else values
        return out
