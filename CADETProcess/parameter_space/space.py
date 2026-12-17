"""
ParameterSpace: parameter semantics, feasibility, and case ownership.

``ParameterSpace`` owns the cases and parameters. Mappers are wired
when parameters are added and stored internally; callers interact only with the
high-level API.

Named assignments
-----------------
Every method takes and returns named assignments, ``{"length": 0.5, "resin": "A"}``,
in physical units; numeric arrays are an encoding owned by ``TransformedSpace``.

* ``resolve`` takes the independent parameters, computes the dependent ones and
  rounds each value to its significant digits.  It writes nothing and checks
  no bounds, so an out-of-bounds candidate stays measurable.
* ``evaluate_bounds``, ``evaluate_linear_constraints``,
  ``evaluate_linear_equality_constraints`` and ``is_feasible`` take the resolved
  assignment returned by ``resolve``.
* ``set_values`` takes the independent parameters, resolves them, validates every
  value, and only then writes through the mappers.

An optimizer array enters through ``TransformedSpace``::

    ts = TransformedSpace(space)
    full = space.resolve(ts.decode(ts.denormalize(x_norm)))
    space.is_feasible(full)

Constraints are expressed in physical units and are not automatically
transformed. A linear physical constraint involving a variable with a nonlinear
normalizer becomes nonlinear in normalized coordinates. Such combinations raise
when transformed constraint matrices are assembled by ``TransformedSpace``; see
``CADETProcess.parameter_space.transformed_space``.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Optional

import numpy as np
import numpy.typing as npt
from addict import Dict

from CADETProcess.CADETProcessError import CADETProcessError
from CADETProcess.dataStructure.parameter import ParameterDomainError
from CADETProcess.parameter_space.constraints import (
    LinearConstraint,
    LinearEqualityConstraint,
)
from CADETProcess.parameter_space.dependencies import ParameterDependency
from CADETProcess.parameter_space.mappers import (
    CallableMapper,
    DotPathMapper,
    ParameterMapperBase,
)
from CADETProcess.parameter_space.parameters import (
    ChoiceParameter,
    ParameterBase,
    RangedParameter,
)

__all__ = ["ParameterSpace"]


class ParameterSpace:
    """Container for parameters, cases, constraints, and dependencies.

    The space is the interface between an optimizer (or sampler) and a set of model
    objects.  It has two responsibilities: defining the feasible domain and writing a
    parameter assignment into mapped targets.

    Typical usage::

        space = ParameterSpace()
        space.add_case(process)
        space.add_parameter(
            RangedParameter("length", float, lb=0.1, ub=1.0),
            path="column.length",
        )
        space.set_values({"length": 0.5})
    """

    def __init__(self) -> None:
        self._cases: list[Any] = []
        self._case_uuids: list[str] = []  # parallel to _cases; index-aligned, not id()-keyed
        self._parameters: list[ParameterBase] = []
        self._mappers: dict[str, ParameterMapperBase] = {}
        self._linear_constraints: list[LinearConstraint] = []
        self._linear_equality_constraints: list[LinearEqualityConstraint] = []
        self._dependencies: list[ParameterDependency] = []

    # ── Cases ─────────────────────────────────────────────────────────────────

    def add_case(self, obj: Any) -> None:
        """Register a case with the space.

        The pipeline uses this value as an input case. Subsequent
        ``add_parameter`` calls with a path and no explicit ``targets``
        include this case among their write targets.

        Parameters
        ----------
        obj : Any
            A picklable model object (process, flowsheet, …).

        Raises
        ------
        ValueError
            If *obj* is already registered.
        """
        if any(obj is existing for existing in self._cases):
            raise ValueError(f"{obj!r} is already registered as a case.")
        self._cases.append(obj)
        self._case_uuids.append(str(uuid.uuid4()))

    @property
    def cases(self) -> list[Any]:
        """Registered cases, in insertion order."""
        return list(self._cases)

    def case_uuid(self, obj: Any) -> str:
        """Return the stable UUID minted for a registered case.

        The UUID is a per-case identity assigned at registration.
        It keys the ``_EvaluationContext`` cache identity; registering it here
        keeps the space as its single owner.

        Looked up by identity scan against ``_cases``, not by ``id(obj)``: an
        ``id()``-keyed dict breaks across any pickle round trip (an unpickled
        object gets a new ``id()`` that no longer matches the dict's stale
        keys), which is fatal under process-based parallel backends (Joblib,
        Pathos) that pickle the whole space to each worker. ``_cases`` and
        ``_case_uuids`` are pickled and rebuilt together, so index alignment
        survives even though ``id()`` does not.

        Raises
        ------
        ValueError
            If *obj* is not a registered case.
        """
        for i, existing in enumerate(self._cases):
            if existing is obj:
                return self._case_uuids[i]
        raise ValueError(f"{obj!r} is not registered as a case with this space.")

    # ── Parameters ───────────────────────────────────────────────────────────

    def add_parameter(
        self,
        parameter: ParameterBase,
        *,
        path: Optional[str] = None,
        targets: Optional[list[Any]] = None,
        mapper: Optional[ParameterMapperBase] = None,
    ) -> None:
        """Register a parameter and wire its mapper.

        Exactly one of *path* or *mapper* may be supplied.  Supplying neither
        registers a parameter with no write target, which is valid for parameters
        that only participate in dependency transforms and whose value need not be
        written to any object.

        Parameters
        ----------
        parameter : ParameterBase
            The parameter to register.
        path : str, optional
            Dot-separated attribute/key path.  A ``DotPathMapper`` is created
            automatically and writes to *targets* (or all registered cases
            if not specified).
        targets : list, optional
            Objects this parameter writes to, defaulting to all registered
            cases if not specified.  Only valid together with *path*.  An
            object need not be registered via ``add_case``: a write target
            that is deliberately not a case (e.g. a simulator) is valid here.
        mapper : ParameterMapperBase, optional
            Pre-built mapper.  Use this (or ``add_parameter_with_callable``) when
            a dot-path is insufficient.

        Raises
        ------
        ValueError
            If a parameter with the same name is already registered.
        ValueError
            If both *path* and *mapper* are supplied.
        ValueError
            If *targets* is given without *path*.
        """
        if any(p.name == parameter.name for p in self._parameters):
            raise ValueError(
                f"A parameter named {parameter.name!r} is already registered."
            )
        if path is not None and mapper is not None:
            raise ValueError("Supply at most one of 'path' or 'mapper', not both.")
        if targets is not None and path is None:
            raise ValueError("'targets' requires 'path'.")

        if path is not None:
            resolved_targets = self._resolve_targets(targets)
            mapper = DotPathMapper(resolved_targets, path)

        self._parameters.append(parameter)
        if mapper is not None:
            self._mappers[parameter.name] = mapper

    def add_parameter_with_callable(
        self,
        parameter: ParameterBase,
        fn: Callable[[Any, Any], None],
        *,
        targets: Optional[list[Any]] = None,
    ) -> None:
        """Register a parameter whose write is handled by a callable.

        Convenience wrapper around ``add_parameter`` with a ``CallableMapper``.

        Parameters
        ----------
        parameter : ParameterBase
            The parameter to register.
        fn : Callable[[Any, Any], None]
            Called as ``fn(obj, value)`` for each target.
        targets : list, optional
            Subset of registered cases (or other objects) to target.
        """
        resolved_targets = self._resolve_targets(targets)
        self.add_parameter(parameter, mapper=CallableMapper(resolved_targets, fn))

    def _resolve_targets(self, targets: Optional[Any]) -> list[Any]:
        """Return the target list, defaulting to all registered cases.

        An explicit *targets* list is accepted as-is, including objects
        never passed to ``add_case``: a target that is deliberately not a
        case (e.g. a simulator receiving a broadcast solver setting) is
        intentional, not an oversight.  Only the no-argument default
        (defaulting to *every* registered case) needs the registry to be
        non-empty.
        """
        if targets is None:
            if not self._cases:
                raise ValueError(
                    "No cases are registered. "
                    "Call add_case() before add_parameter(), "
                    "or pass targets explicitly."
                )
            return list(self._cases)
        if not isinstance(targets, list):
            targets = [targets]
        return list(targets)

    @property
    def parameters(self) -> list[ParameterBase]:
        """All registered parameters, in insertion order."""
        return list(self._parameters)

    @property
    def n_parameters(self) -> int:
        """Total number of registered parameters (independent + dependent)."""
        return len(self._parameters)

    # ── Dependencies ──────────────────────────────────────────────────────────

    def add_dependency(
        self,
        dependent: ParameterBase,
        independent_parameters: list[ParameterBase],
        transform: Callable,
    ) -> None:
        """Declare that *dependent* is computed from *independent_parameters*.

        The optimizer sees only independent parameters; ``set_values`` resolves
        dependent parameters before writing.  Chains are supported; cycles raise
        at declaration time.

        Note: bounds and linear constraints on *dependent* cannot be enforced
        before the transform is evaluated.  They are checked lazily in
        ``set_values`` via each parameter's ``validate`` method.  See the module
        docstring for the recommended sampling pattern.

        Parameters
        ----------
        dependent : ParameterBase
            The parameter whose value is computed.
        independent_parameters : list[ParameterBase]
            Parameters whose values are passed to *transform*, in order.
        transform : Callable
            Called as ``transform(*values)``; must return the value for *dependent*.

        Raises
        ------
        ValueError
            If *dependent* already has a dependency declared.
        ValueError
            If any parameter is not registered with this space.
        ValueError
            If the dependency would introduce a cycle.
        """
        all_names = {p.name for p in self._parameters}
        for p in [dependent, *independent_parameters]:
            if p.name not in all_names:
                raise ValueError(
                    f"Parameter {p.name!r} is not registered with this space."
                )
        if any(d.dependent_parameter.name == dependent.name for d in self._dependencies):
            raise ValueError(
                f"Parameter {dependent.name!r} already has a dependency declared."
            )

        dependency = ParameterDependency(
            dependent_parameter=dependent,
            independent_parameters=list(independent_parameters),
            transform=transform,
        )
        dependencies = [*self._dependencies, dependency]
        self._check_no_cycles(dependencies)
        self._dependencies = dependencies

    @staticmethod
    def _check_no_cycles(dependencies: list[ParameterDependency]) -> None:
        """Raise ValueError if *dependencies* contain a cycle."""
        dep_map: dict[str, list[str]] = {
            d.dependent_parameter.name: [p.name for p in d.independent_parameters]
            for d in dependencies
        }
        visited: set[str] = set()
        in_stack: set[str] = set()

        def dfs(name: str) -> None:
            if name in in_stack:
                raise ValueError(
                    f"Cycle detected in parameter dependencies involving {name!r}."
                )
            if name in visited:
                return
            in_stack.add(name)
            for parent in dep_map.get(name, []):
                dfs(parent)
            in_stack.discard(name)
            visited.add(name)

        for name in dep_map:
            dfs(name)

    @property
    def dependent_parameters(self) -> list[ParameterBase]:
        """Parameters that are computed from others, in registration order."""
        dependent_names = {d.dependent_parameter.name for d in self._dependencies}
        return [p for p in self._parameters if p.name in dependent_names]

    @property
    def independent_parameters(self) -> list[ParameterBase]:
        """Parameters not dependent on others; these form the optimizer input."""
        dependent_names = {d.dependent_parameter.name for d in self._dependencies}
        return [p for p in self._parameters if p.name not in dependent_names]

    @property
    def n_variables(self) -> int:
        """Number of independent (optimizer-facing) variables."""
        return len(self.independent_parameters)

    @property
    def continuous_parameters(self) -> list[RangedParameter]:
        """Independent float-typed parameters."""
        return [
            p for p in self.independent_parameters
            if isinstance(p, RangedParameter) and p.parameter_type is float
        ]

    @property
    def integer_parameters(self) -> list[RangedParameter]:
        """Independent integer-typed parameters."""
        return [
            p for p in self.independent_parameters
            if isinstance(p, RangedParameter) and p.parameter_type is int
        ]

    @property
    def categorical_parameters(self) -> list[ChoiceParameter]:
        """Independent categorical (choice) parameters."""
        return [
            p for p in self.independent_parameters
            if isinstance(p, ChoiceParameter)
        ]

    def resolve(self, assignment: Mapping[str, Any]) -> dict[str, Any]:
        """Resolve a named independent assignment to the full parameter assignment.

        Dependent parameter values are computed from the independent values in
        topological order.  Each value first has round-off overshoots moved
        onto its bounds (``RangedParameter.clip_round_off``) and is then
        quantized onto its ``significant_digits`` grid
        (``RangedParameter.quantize``), before any dependency consumes it, so
        the resolved values satisfy the declared transforms.

        Parameters
        ----------
        assignment : Mapping
            Values for the independent parameters by name, in physical units.
            Order-insensitive; the result is ordered by registration.

        Returns
        -------
        dict
            Values for all parameters (independent and dependent), ordered by
            registration.

        Raises
        ------
        TypeError
            If *assignment* is not a Mapping.
        ValueError
            If *assignment* contains unknown names, misses an independent
            parameter, or supplies a value for a dependent parameter.
        RuntimeError
            If dependency declarations leave a parameter unresolvable.
        """
        return self._resolve(assignment)

    def _resolve(
        self, assignment: Mapping[str, Any], *, outside: Optional[str] = None
    ) -> dict[str, Any]:
        """``resolve``, plus a choice for values outside their bounds.

        Internal until the handling of failed candidates is decided: Problem
        fails a candidate with ``"raise"``, and the optimizer records one with
        ``"nan"``.  With either, no dependency receives a value outside the
        bounds, however deep in a chain, since it may be undefined there
        (``sqrt`` of a negative value).

        Parameters
        ----------
        assignment : Mapping
            As for ``resolve``.
        outside : {None, "raise", "nan"}, optional
            None passes a value outside its bounds on to the dependencies, as
            ``resolve`` does.  ``"raise"`` raises ``CADETProcessError`` for the
            first such value.  ``"nan"`` keeps the value but resolves every
            dependent parameter with an input outside its bounds to NaN
            without calling its transform; a NaN input counts as outside, so
            NaN propagates down a chain.  The default is None.

        Raises
        ------
        CADETProcessError
            If *outside* is ``"raise"`` and a value lies outside its bounds.
        Other exceptions as for ``resolve``.
        """
        if outside not in (None, "raise", "nan"):
            raise ValueError(
                f"outside must be None, 'raise' or 'nan', got {outside!r}."
            )
        if not isinstance(assignment, Mapping):
            raise TypeError(
                "resolve takes a named assignment (Mapping of parameter name to "
                "value); numeric vectors are an encoding owned by "
                "TransformedSpace — decode first: "
                "space.resolve(TransformedSpace(space).decode(x))."
            )
        independent = self.independent_parameters
        independent_names = {p.name for p in independent}
        registered_names = {p.name for p in self._parameters}
        unknown = [n for n in assignment if n not in registered_names]
        if unknown:
            raise ValueError(f"Unknown parameter names: {unknown!r}.")
        dependent_supplied = [n for n in assignment if n not in independent_names]
        if dependent_supplied:
            raise ValueError(
                f"Assignment supplies values for dependent parameters "
                f"{dependent_supplied!r}; dependent values are resolved, not set."
            )
        missing = [p.name for p in independent if p.name not in assignment]
        if missing:
            raise ValueError(
                f"Assignment misses independent parameters: {missing!r}."
            )

        parameters = {p.name: p for p in self._parameters}

        def is_outside(name: str) -> bool:
            parameter = parameters[name]
            # NaN fails the comparison, so it counts as outside.
            return isinstance(parameter, RangedParameter) and not (
                parameter.lb <= values[name] <= parameter.ub
            )

        def settle(name: str, value: Any) -> Any:
            parameter = parameters[name]
            value = self._round(parameter, value)
            if (
                outside == "raise"
                and isinstance(parameter, RangedParameter)
                and not parameter.lb <= value <= parameter.ub
            ):
                raise CADETProcessError(
                    f"Candidate outside the parameter bounds: {name}={value} "
                    f"not in [{parameter.lb}, {parameter.ub}]."
                )
            return value

        values: dict[str, Any] = {
            name: settle(name, value) for name, value in assignment.items()
        }
        changed = True
        while changed:
            changed = False
            for dep in self._dependencies:
                name = dep.dependent_parameter.name
                if name in values:
                    continue
                try:
                    args = [values[p.name] for p in dep.independent_parameters]
                except KeyError:
                    continue
                if outside == "nan" and any(
                    is_outside(p.name) for p in dep.independent_parameters
                ):
                    values[name] = np.nan
                else:
                    values[name] = settle(name, dep.transform(*args))
                changed = True
        unresolved = [p.name for p in self._parameters if p.name not in values]
        if unresolved:
            raise RuntimeError(
                f"Could not resolve parameter values for {unresolved!r}. "
                "Check dependency declarations."
            )
        return {p.name: values[p.name] for p in self._parameters}

    def prepare(self, assignment: Mapping[str, Any]) -> dict[str, Any]:
        """Return the independent values that an evaluation of *assignment* uses.

        Moves round-off overshoots onto the bounds
        (``RangedParameter.clip_round_off``), quantizes each value onto its
        parameter's ``significant_digits`` grid (``RangedParameter.quantize``),
        resolves
        the dependent parameters and validates every value, independent and
        dependent, without writing anything.  The result is what
        ``set_values`` writes for the independent parameters, so a backend
        receiving it sees the evaluated point rather than the proposal.
        Preparing a prepared assignment returns it unchanged, and resolving
        it reproduces the dependent values that were validated here.
        Linear constraints are not checked: an infeasible point can still be
        evaluated.

        Parameters
        ----------
        assignment : Mapping
            Values for the independent parameters by name, in physical units.

        Returns
        -------
        dict
            Prepared values for the independent parameters, ordered by
            registration.

        Raises
        ------
        TypeError
            If *assignment* is not a Mapping, or a parameter's ``validate``
            rejects its resolved value.
        ValueError
            If *assignment* violates the input contract of ``resolve``, or a
            parameter's ``validate`` rejects its resolved value.
        """
        all_values = self.resolve(assignment)
        validated = {p.name: p.validate(all_values[p.name]) for p in self._parameters}
        return {p.name: validated[p.name] for p in self.independent_parameters}

    @staticmethod
    def _round(parameter: ParameterBase, value: Any) -> Any:
        """Clip round-off onto the bounds, then quantize, for a ``RangedParameter``."""
        if isinstance(parameter, RangedParameter):
            return parameter.quantize(parameter.clip_round_off(value))
        return value

    # ── Constraints ───────────────────────────────────────────────────────────

    def _validate_constraint_parameters(
        self, constraint: LinearConstraint | LinearEqualityConstraint
    ) -> None:
        """Raise if any constrained parameter is not a registered RangedParameter."""
        registered = {p.name: p for p in self._parameters}
        for p in constraint.parameters:
            if p.name not in registered:
                raise ValueError(
                    f"Constraint parameter {p.name!r} is not registered with this space."
                )
            if not isinstance(registered[p.name], RangedParameter):
                raise TypeError(
                    f"Constraint parameter {p.name!r} is not a RangedParameter; "
                    "linear constraints require numeric parameters."
                )

    def add_linear_constraint(self, constraint: LinearConstraint) -> None:
        """Register a linear inequality constraint on independent parameters."""
        self._validate_constraint_parameters(constraint)
        self._linear_constraints.append(constraint)

    def add_linear_equality_constraint(
        self, constraint: LinearEqualityConstraint
    ) -> None:
        """Register a linear equality constraint on independent parameters."""
        self._validate_constraint_parameters(constraint)
        self._linear_equality_constraints.append(constraint)

    @property
    def linear_constraints(self) -> list[LinearConstraint]:
        """Registered linear inequality constraints."""
        return list(self._linear_constraints)

    @property
    def linear_equality_constraints(self) -> list[LinearEqualityConstraint]:
        """Registered linear equality constraints."""
        return list(self._linear_equality_constraints)

    def _assemble_physical_matrices(
        self,
        constraints: list[LinearConstraint] | list[LinearEqualityConstraint],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(A, b)`` in physical coordinates over *all* registered parameters.

        Columns correspond to ``self.parameters`` (independent + dependent, in
        registration order).  Coefficients are placed at each referenced
        parameter's column index; no coordinate transform is applied.

        Use ``_A_independent`` / ``_A_eq_independent`` to obtain the independent-
        variable slice suitable for polytope samplers such as hopsy.
        """
        n = self.n_parameters
        n_c = len(constraints)
        if n_c == 0:
            return np.zeros((0, n)), np.zeros(0)
        param_index = {p.name: i for i, p in enumerate(self._parameters)}
        A = np.zeros((n_c, n))
        b = np.empty(n_c)
        for row_idx, constraint in enumerate(constraints):
            for p, coeff in zip(constraint.parameters, constraint.lhs):
                A[row_idx, param_index[p.name]] += coeff
            b[row_idx] = constraint.b
        return A, b

    @property
    def _independent_indices(self) -> list[int]:
        """Column indices of independent parameters in ``self.parameters``."""
        ind_names = {p.name for p in self.independent_parameters}
        return [i for i, p in enumerate(self._parameters) if p.name in ind_names]

    @property
    def A(self) -> np.ndarray:
        """Linear inequality constraint matrix, shape ``(m, n_parameters)``.

        Columns follow ``parameters`` (registration order, independent and
        dependent); a categorical parameter has a zero column.  This is domain
        information, not the numeric layout of ``TransformedSpace``.
        """
        return self._assemble_physical_matrices(self._linear_constraints)[0]

    @property
    def b(self) -> np.ndarray:
        """Linear inequality constraint RHS in physical coordinates, shape ``(m,)``."""
        return self._assemble_physical_matrices(self._linear_constraints)[1]

    @property
    def _A_independent(self) -> np.ndarray:
        """Inequality constraint matrix, independent columns only, shape ``(m, n_variables)``."""
        return self.A[:, self._independent_indices]

    @property
    def A_eq(self) -> np.ndarray:
        """Linear equality constraint matrix, shape ``(m, n_parameters)``.

        Columns follow ``parameters`` (registration order, independent and
        dependent); a categorical parameter has a zero column.  This is domain
        information, not the numeric layout of ``TransformedSpace``.
        """
        return self._assemble_physical_matrices(self._linear_equality_constraints)[0]

    @property
    def b_eq(self) -> np.ndarray:
        """Linear equality constraint RHS in physical coordinates, shape ``(m,)``."""
        return self._assemble_physical_matrices(self._linear_equality_constraints)[1]

    @property
    def _A_eq_independent(self) -> np.ndarray:
        """Equality constraint matrix sliced to independent columns, shape ``(m, n_variables)``."""
        return self.A_eq[:, self._independent_indices]

    # ── Checks on resolved assignments ────────────────────────────────────────

    def _check_resolved(self, assignment: Mapping[str, Any], method: str) -> None:
        """Raise unless *assignment* names exactly the registered parameters."""
        if not isinstance(assignment, Mapping):
            raise TypeError(
                f"{method} takes a named assignment (Mapping of parameter name to "
                "value); numeric vectors are an encoding owned by TransformedSpace."
            )
        names = [p.name for p in self._parameters]
        unknown = [n for n in assignment if n not in names]
        if unknown:
            raise ValueError(f"Unknown parameter names: {unknown!r}.")
        missing = [n for n in names if n not in assignment]
        if missing:
            raise ValueError(
                f"Assignment misses parameters {missing!r}; "
                "pass space.resolve(assignment)."
            )

    @staticmethod
    def _evaluate_constraints(
        constraints: list[LinearConstraint] | list[LinearEqualityConstraint],
        assignment: Mapping[str, Any],
    ) -> np.ndarray:
        """Return ``lhs . x - b`` per constraint, reading only constrained values."""
        return np.array(
            [
                sum(
                    coeff * float(assignment[p.name])
                    for p, coeff in zip(c.parameters, c.lhs)
                )
                - c.b
                for c in constraints
            ],
            dtype=float,
        )

    def evaluate_linear_constraints(self, assignment: Mapping[str, Any]) -> np.ndarray:
        """Return ``A @ x - b`` per inequality constraint; positive means violated.

        Parameters
        ----------
        assignment : Mapping
            Resolved assignment of all parameters, as returned by ``resolve``.
            Only the constrained values are read, so categorical values may be
            present.

        Raises
        ------
        TypeError
            If *assignment* is not a Mapping.
        ValueError
            If *assignment* does not name exactly the registered parameters.
        """
        self._check_resolved(assignment, "evaluate_linear_constraints")
        return self._evaluate_constraints(self._linear_constraints, assignment)

    def evaluate_linear_equality_constraints(
        self, assignment: Mapping[str, Any]
    ) -> np.ndarray:
        """Return ``A_eq @ x - b_eq`` per equality constraint; non-zero means violated.

        Parameters
        ----------
        assignment : Mapping
            Resolved assignment of all parameters, as returned by ``resolve``.

        Raises
        ------
        TypeError
            If *assignment* is not a Mapping.
        ValueError
            If *assignment* does not name exactly the registered parameters.
        """
        self._check_resolved(assignment, "evaluate_linear_equality_constraints")
        return self._evaluate_constraints(self._linear_equality_constraints, assignment)

    def evaluate_bounds(self, assignment: Mapping[str, Any]) -> np.ndarray:
        """Return ``[lb - x, x - ub]`` over numeric parameters; positive means violated.

        Entries follow the registration order of the ``RangedParameter``
        instances, independent and dependent; categorical parameters have no
        bounds and no entries.

        Parameters
        ----------
        assignment : Mapping
            Resolved assignment of all parameters, as returned by ``resolve``.
            Values outside the bounds are accepted, so violations can be measured.

        Raises
        ------
        TypeError
            If *assignment* is not a Mapping.
        ValueError
            If *assignment* does not name exactly the registered parameters.
        """
        self._check_resolved(assignment, "evaluate_bounds")
        numeric = [p for p in self._parameters if isinstance(p, RangedParameter)]
        x = np.array([float(assignment[p.name]) for p in numeric], dtype=float)
        lb = np.array([p.lb for p in numeric], dtype=float)
        ub = np.array([p.ub for p in numeric], dtype=float)
        return np.concatenate([lb - x, x - ub])

    @staticmethod
    def _in_domain(parameter: ParameterBase, value: Any) -> bool:
        """Return whether *value* has a valid type or choice, ignoring bounds."""
        if isinstance(parameter, ChoiceParameter):
            return value in parameter.valid_values
        try:
            parameter.validate(value)
        except TypeError:
            return False
        except ValueError:
            # A RangedParameter raises ValueError only for its bounds, which
            # is_feasible checks separately with a tolerance.
            return isinstance(parameter, RangedParameter)
        return True

    def is_feasible(
        self,
        assignment: Mapping[str, Any],
        tol_bounds: float = 0.0,
        tol_lincon: float = 0.0,
        tol_lineqcon: float = 1e-6,
    ) -> bool:
        """Return whether a resolved assignment is valid and satisfies all constraints.

        Checks parameter domains (integer values, categorical choices), bounds,
        linear inequality and linear equality constraints.  Nonlinear constraints
        are evaluation outputs and not part of the parameter space.

        Parameters
        ----------
        assignment : Mapping
            Resolved assignment of all parameters, as returned by ``resolve``.
        tol_bounds : float
            Tolerance on the bounds (inclusive).
        tol_lincon : float
            Tolerance on the linear inequality constraints (inclusive).
        tol_lineqcon : float
            Tolerance on the absolute residuals of the linear equality
            constraints; the default absorbs floating-point rounding.

        Raises
        ------
        TypeError
            If *assignment* is not a Mapping.
        ValueError
            If *assignment* does not name exactly the registered parameters.
        """
        self._check_resolved(assignment, "is_feasible")
        if not all(self._in_domain(p, assignment[p.name]) for p in self._parameters):
            return False
        return bool(
            np.all(self.evaluate_bounds(assignment) <= tol_bounds)
            and np.all(self.evaluate_linear_constraints(assignment) <= tol_lincon)
            and np.all(
                np.abs(self.evaluate_linear_equality_constraints(assignment))
                <= tol_lineqcon
            )
        )

    # ── Bounds ────────────────────────────────────────────────────────────────

    @property
    def lower_bounds(self) -> np.ndarray:
        """Lower bounds for all parameters; ``-inf`` when unbounded.

        Entries follow ``parameters`` (registration order, independent and
        dependent); a categorical parameter has an infinite bound.  This is
        domain information, not the numeric layout of ``TransformedSpace``.
        """
        return np.array(
            [getattr(p, "lb", -np.inf) for p in self._parameters],
            dtype=float,
        )

    @property
    def upper_bounds(self) -> np.ndarray:
        """Upper bounds for all parameters; ``+inf`` when unbounded.

        Entries follow ``parameters`` (registration order, independent and
        dependent); a categorical parameter has an infinite bound.  This is
        domain information, not the numeric layout of ``TransformedSpace``.
        """
        return np.array(
            [getattr(p, "ub", np.inf) for p in self._parameters],
            dtype=float,
        )

    @property
    def lower_bounds_independent(self) -> np.ndarray:
        """Lower bounds for independent parameters only; ``-inf`` when unbounded.

        Entries follow ``independent_parameters``, categorical ones included
        with an infinite bound; not the numeric layout of ``TransformedSpace``.
        """
        return np.array(
            [getattr(p, "lb", -np.inf) for p in self.independent_parameters],
            dtype=float,
        )

    @property
    def upper_bounds_independent(self) -> np.ndarray:
        """Upper bounds for independent parameters only; ``+inf`` when unbounded.

        Entries follow ``independent_parameters``, categorical ones included
        with an infinite bound; not the numeric layout of ``TransformedSpace``.
        """
        return np.array(
            [getattr(p, "ub", np.inf) for p in self.independent_parameters],
            dtype=float,
        )

    # ── Writing ───────────────────────────────────────────────────────────────

    def set_values(
        self,
        assignment: Mapping[str, Any],
        *,
        validate_bounds: bool = False,
        tol: float | npt.ArrayLike = 0.0,
    ) -> None:
        """Resolve dependent parameters, validate, and write into the targets.

        Validates *all* parameters (including dependent) via their ``validate``
        method, so an out-of-bounds dependent value raises here, although
        ``resolve`` accepts it.  All values are validated before the first
        write, so a rejected value leaves every target unchanged.  Linear
        constraints are not checked; use ``is_feasible`` for that.

        Parameters
        ----------
        assignment : Mapping
            Values for the independent parameters by name, in physical units.
            Order-insensitive.  Numeric vectors are an encoding owned by
            ``TransformedSpace``; decode first:
            ``space.set_values(TransformedSpace(space).decode(x))``.
        validate_bounds : bool
            When True, check that the resolved values satisfy parameter bounds
            before writing.
        tol : float or array-like
            Per-parameter (or uniform) tolerance added to each bound when
            *validate_bounds* is True.

        Raises
        ------
        TypeError
            If *assignment* is not a Mapping, or a parameter's ``validate``
            rejects its resolved value.
        ValueError
            If *assignment* violates the input contract (unknown names, missing
            independent parameters, supplied dependent values), if
            *validate_bounds* is True and a bound is violated, or if a
            parameter's ``validate`` rejects its resolved value.
        CADETProcessError
            If a target refuses a value as outside its physical range
            (``ParameterDomainError``, e.g. a porosity above 1).  Values
            written before the refusal stay written; the next ``set_values``
            writes every value again.
        """
        self._set_values(assignment, validate_bounds=validate_bounds, tol=tol)

    def _set_values(
        self,
        assignment: Mapping[str, Any],
        *,
        validate_bounds: bool = False,
        tol: float | npt.ArrayLike = 0.0,
    ) -> dict[str, Any]:
        """Write parameters and return the resolved physical assignment."""
        if not isinstance(assignment, Mapping):
            raise TypeError(
                "set_values takes a named assignment (Mapping of parameter name "
                "to value); numeric vectors are an encoding owned by "
                "TransformedSpace — decode first: "
                "space.set_values(TransformedSpace(space).decode(x))."
            )
        all_values = self.resolve(assignment)
        if validate_bounds:
            tol_arr = np.broadcast_to(np.asarray(tol, dtype=float), self.n_parameters)
            for i, p in enumerate(self._parameters):
                if not isinstance(p, RangedParameter):
                    continue
                value = float(all_values[p.name])
                if not (p.lb - tol_arr[i] <= value <= p.ub + tol_arr[i]):
                    raise ValueError("Values violate bound constraints.")

        # Validate every value before the first write, so a rejected value
        # leaves the targets untouched.
        validated = {p.name: p.validate(all_values[p.name]) for p in self._parameters}

        for name, value in validated.items():
            if name in self._mappers:
                try:
                    self._mappers[name].set_value(value)
                except ParameterDomainError as exc:
                    # Inside the search space but outside what the model
                    # accepts: the candidate fails, it is not a bug.
                    raise CADETProcessError(
                        f"The model refuses {name}={value}: {exc}"
                    ) from exc

        return all_values

    def get_value(self, name: str) -> Any:
        """Read the current value of parameter *name* from its target.

        Returns ``None`` when no mapper is wired or the mapper does not support
        read-back.

        Raises
        ------
        KeyError
            If no parameter named *name* is registered.
        """
        self._get_parameter(name)  # raises KeyError if not found
        mapper = self._mappers.get(name)
        if mapper is None:
            return None
        return mapper.get_value()

    def set_value(self, name: str, value: Any) -> None:
        """Write *value* directly for a single parameter by name.

        Validates the value but does not resolve dependencies.  Use
        ``set_values`` to write a full independent assignment with dependency
        resolution.

        Raises
        ------
        KeyError
            If no parameter named *name* is registered.
        TypeError, ValueError
            If *value* fails the parameter's ``validate`` check.
        """
        p = self._get_parameter(name)
        value = p.validate(value)
        mapper = self._mappers.get(name)
        if mapper is not None:
            mapper.set_value(value)

    def _get_parameter(self, name: str) -> ParameterBase:
        """Return the parameter object for *name*, raising KeyError if absent."""
        for p in self._parameters:
            if p.name == name:
                return p
        raise KeyError(f"No parameter named {name!r}.")

    # ── Sampling ──────────────────────────────────────────────────────────────

    def sample(
        self,
        n: int,
        seed: Optional[int] = None,
        pool_size: int = 100_000,
        include_dependent: bool = False,
    ) -> list[dict[str, Any]]:
        """Draw *n* feasible samples as named assignments.

        Delegates to :class:`HopsySampler` with the given *pool_size*.
        See :class:`~CADETProcess.parameter_space.sampling.SamplerBase` for
        the full postprocessing contract (significant-digits snap, integer
        rounding, categorical merge, dependency resolution, validation).

        Parameters
        ----------
        n : int
            Number of feasible samples to return.
        seed : int, optional
            Random seed. A random 32-bit seed is drawn when not specified.
        pool_size : int
            MCMC steps used to build the candidate pool.
        include_dependent : bool
            When True each assignment includes resolved dependent parameters.

        Returns
        -------
        list[dict]
            *n* named assignments, each ordered by registration.

        Raises
        ------
        ValueError
            If *n* feasible samples cannot be found within the *pool_size* budget.
        """
        from CADETProcess.parameter_space.sampling import HopsySampler

        return HopsySampler(pool_size=pool_size).sample(
            self, n, seed=seed, include_dependent=include_dependent
        )

    def grid(
        self,
        levels: Mapping[str, int | Sequence[Any]],
        include_dependent: bool = False,
    ) -> list[dict[str, Any]]:
        """Return every combination of per-parameter levels (a full-factorial grid).

        A level is one value of a parameter on the grid.  For each numeric
        parameter, *levels* gives either a count, spaced evenly in the
        parameter's normalized coordinate (a log-normalized parameter gets
        log spacing, a count of one gives the normalized midpoint), or an
        explicit list of physical values.  A categorical parameter takes all
        its options unless *levels* lists a subset.

        The size of the grid is the product of the per-parameter level counts.
        Points are ordered by parameter registration order, the first
        parameter varying slowest.  Each point is postprocessed like a sample
        (integer rounding, significant-digits snap, dependency resolution,
        validation); a point that fails raises, so the grid is never truncated.

        Parameters
        ----------
        levels : Mapping[str, int | Sequence]
            Count or explicit values per independent parameter.  Every numeric
            independent parameter must be listed.
        include_dependent : bool
            When True each assignment includes resolved dependent parameters.

        Returns
        -------
        list[dict]
            Named assignments, each ordered by registration.

        Raises
        ------
        ValueError
            If the space has linear constraints, if *levels* names a parameter
            that is not independent or misses a numeric one, if a count is
            given for a categorical parameter or for an unbounded one, if
            levels collapse after rounding, or if an explicit value or a grid
            point is invalid.
        """
        from CADETProcess.parameter_space.sampling import _full_factorial

        return _full_factorial(self, levels, include_dependent=include_dependent)

    def spec(self) -> Dict:
        """Return the declaration as plain, storable values.

        Holds each parameter's name and domain (type, bounds, normalization
        and significant digits, or the choices as strings), each dependency
        as the names it connects, each linear constraint's parameter names,
        coefficients and right-hand side, and the case names.  Equal
        declarations give equal specs.  A dependency's transform is not part
        of it: functions cannot be compared or stored, so two dependencies
        over the same parameters give the same spec.
        """
        spec = Dict()
        for i, parameter in enumerate(self._parameters):
            entry = Dict(name=parameter.name)
            if isinstance(parameter, ChoiceParameter):
                entry.kind = "choice"
                entry.valid_values = [str(v) for v in parameter.valid_values]
            else:
                entry.kind = "ranged"
                entry.parameter_type = parameter.parameter_type.__name__
                entry.lb = parameter.lb
                entry.ub = parameter.ub
                if parameter.normalization is not None:
                    entry.normalization = parameter.normalization
                if parameter.significant_digits is not None:
                    entry.significant_digits = parameter.significant_digits
            spec.parameters[str(i)] = entry
        for i, dependency in enumerate(self._dependencies):
            spec.dependencies[str(i)] = Dict(
                dependent=dependency.dependent_parameter.name,
                independent=[p.name for p in dependency.independent_parameters],
            )
        for key, constraints in (
            ("linear_constraints", self._linear_constraints),
            ("linear_equality_constraints", self._linear_equality_constraints),
        ):
            for i, constraint in enumerate(constraints):
                spec[key][str(i)] = Dict(
                    parameters=[p.name for p in constraint.parameters],
                    lhs=np.asarray(constraint.lhs, dtype=float),
                    b=constraint.b,
                )
        if self._cases:
            spec.cases = [str(case) for case in self._cases]
        return spec

    def __repr__(self) -> str:
        """Return a readable representation."""
        return (
            f"ParameterSpace("
            f"n_variables={self.n_variables}, "
            f"n_parameters={self.n_parameters}, "
            f"cases={len(self._cases)})"
        )
