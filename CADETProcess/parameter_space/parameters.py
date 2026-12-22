"""Parameter classes for ParameterSpace.

``ParameterBase`` and its subclasses describe a single optimizable quantity:
its identity, domain, validation rules, and optional normalization.  They
carry no reference to evaluation objects and perform no writes.  The space
wires mappers and calls them.  A parameter is read-only once built, except
for the bounds of a ``RangedParameter``, whose setters keep the normalizer
consistent.
"""

from __future__ import annotations

import math
import numbers
from abc import ABC, abstractmethod
from typing import Any, Literal, Optional

import numpy as np

from CADETProcess.numerics import round_to_significant_digits
from CADETProcess.parameter_space.normalize import (
    AutoNormalizer,
    LinearNormalizer,
    LogNormalizer,
    NormalizerBase,
    NullNormalizer,
)

__all__ = [
    "ParameterBase",
    "RangedParameter",
    "ChoiceParameter",
]


class ParameterBase(ABC):
    """Base class for an optimizable parameter.

    Subclasses implement ``validate`` to enforce type and range constraints.

    Parameters
    ----------
    name : str
        Unique name used to identify this parameter within a ``ParameterSpace``.
    """

    def __init__(self, name: str) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("Parameter name must be a non-empty string.")
        self._name = name

    @property
    def name(self) -> str:
        """Name identifying this parameter within a ``ParameterSpace``."""
        return self._name

    @abstractmethod
    def validate(self, value: Any) -> Any:
        """Validate *value* and return its canonical representation.

        Raises ``TypeError`` or ``ValueError`` when *value* is invalid.
        """

    def __repr__(self) -> str:
        """Return a readable representation."""
        return f"{type(self).__name__}(name={self.name!r})"


class RangedParameter(ParameterBase):
    """Scalar parameter bounded by a lower and upper limit.

    Parameters
    ----------
    name : str
        Unique parameter name.
    parameter_type : {int, float}
        Scalar domain.  ``int`` accepts integral values only (no booleans);
        ``float`` accepts any real-valued scalar, including integers and NumPy
        real scalars.
    lb : float
        Lower bound (inclusive).  Defaults to ``-inf``.  Assignable after
        construction; the normalizer follows.
    ub : float
        Upper bound (inclusive).  Defaults to ``+inf``.  Assignable after
        construction; the normalizer follows.  Finite bounds of an ``int``
        parameter must be whole numbers.
    normalization : {"auto", "linear", "log"} or None
        Normalization scheme.  ``None`` means no normalization (identity).
        Requires finite bounds when set.
    significant_digits : int or None
        Resolution of the parameter: every evaluated value lies on the grid of
        numbers with this many significant digits (see ``quantize``).  The
        bounds must contain at least one grid value.
    """

    def __init__(
        self,
        name: str,
        parameter_type: type[int] | type[float] = float,
        lb: float = -math.inf,
        ub: float = math.inf,
        normalization: Literal["auto", "linear", "log"] | None = None,
        significant_digits: Optional[int] = None,
    ) -> None:
        super().__init__(name)
        if parameter_type not in (int, float):
            raise TypeError(
                f"Parameter {name!r}: parameter_type must be int or float, "
                f"got {parameter_type!r}."
            )
        if significant_digits is not None and (
            isinstance(significant_digits, bool)
            or not isinstance(significant_digits, numbers.Integral)
            or significant_digits < 1
        ):
            raise ValueError(
                f"Parameter {name!r}: significant_digits must be a positive "
                f"integer or None, got {significant_digits!r}."
            )
        self._parameter_type = parameter_type
        self._normalization = normalization
        self._significant_digits = significant_digits
        self._set_bounds(lb, ub)

    @property
    def parameter_type(self) -> type[int] | type[float]:
        """Scalar domain, ``int`` or ``float``."""
        return self._parameter_type

    @property
    def normalization(self) -> Literal["auto", "linear", "log"] | None:
        """Normalization scheme; ``None`` means identity."""
        return self._normalization

    @property
    def significant_digits(self) -> Optional[int]:
        """Significant digits values are rounded to before writing."""
        return self._significant_digits

    @property
    def normalizer(self) -> NormalizerBase:
        """Normalizer built from the current bounds."""
        return self._normalizer

    @property
    def lb(self) -> float:
        """Lower bound (inclusive)."""
        return self._lb

    @lb.setter
    def lb(self, value: float) -> None:
        self._set_bounds(value, self._ub)

    @property
    def ub(self) -> float:
        """Upper bound (inclusive)."""
        return self._ub

    @ub.setter
    def ub(self, value: float) -> None:
        self._set_bounds(self._lb, value)

    def _set_bounds(self, lb: float, ub: float) -> None:
        """Validate *lb* and *ub*, then store them with a matching normalizer.

        The normalizer is built before anything is stored, so a rejected
        update leaves the parameter unchanged.
        """
        # Written as a negation so that a NaN bound fails the check too.
        if not lb < ub:
            raise ValueError(
                f"Parameter {self.name!r}: lower bound must be < upper bound, "
                f"got lb={lb}, ub={ub}."
            )
        if self._parameter_type is int and not all(
            math.isinf(bound) or float(bound).is_integer() for bound in (lb, ub)
        ):
            raise ValueError(
                f"Parameter {self.name!r}: bounds of an int parameter must be "
                f"whole numbers, got lb={lb}, ub={ub}."
            )
        if (
            self._significant_digits is not None
            and math.isfinite(ub)
            and _largest_grid_value_at_most(ub, self._significant_digits) < lb
        ):
            raise ValueError(
                f"Parameter {self.name!r}: no value with "
                f"{self._significant_digits} significant digits lies within "
                f"[{lb}, {ub}]."
            )
        normalizer = self._build_normalizer(lb, ub)
        self._lb = lb
        self._ub = ub
        self._normalizer = normalizer

    def _build_normalizer(self, lb: float, ub: float) -> NormalizerBase:
        if self._normalization is None:
            return NullNormalizer(lb_input=lb, ub_input=ub)
        if not (math.isfinite(lb) and math.isfinite(ub)):
            raise ValueError(
                f"Parameter {self.name!r}: normalization requires finite bounds."
            )
        if self._normalization == "linear":
            return LinearNormalizer(lb_input=lb, ub_input=ub)
        if self._normalization == "log":
            return LogNormalizer(lb_input=lb, ub_input=ub)
        if self._normalization == "auto":
            return AutoNormalizer(lb_input=lb, ub_input=ub)
        raise ValueError(
            f"Parameter {self.name!r}: unknown normalization {self._normalization!r}."
        )

    def validate(self, value: Any) -> Any:
        """Validate type and bounds.

        Returns *value* as a native ``parameter_type`` scalar.

        Raises
        ------
        TypeError
            If *value* is not numerically compatible with ``parameter_type``
            (accepts NumPy scalar types via the ``numbers`` abstract base
            classes; rejects ``bool`` when ``parameter_type`` is ``int``).
        ValueError
            If *value* lies outside ``[lb, ub]``.
        """
        if self.parameter_type is int:
            ok = (
                not isinstance(value, bool)
                and isinstance(value, numbers.Real)
                and float(value).is_integer()
            )
        else:
            ok = isinstance(value, numbers.Real) and not isinstance(value, bool)
        if not ok:
            raise TypeError(
                f"Parameter {self.name!r}: expected {self.parameter_type.__name__}, "
                f"got {type(value).__name__}."
            )
        if not self.lb <= value <= self.ub:
            raise ValueError(
                f"Parameter {self.name!r}: value {value} outside [{self.lb}, {self.ub}]."
            )
        return self.parameter_type(value)

    def quantize(self, value: float) -> float:
        """Snap *value* onto the ``significant_digits`` grid, inside the bounds.

        A value inside the bounds goes to the nearest grid value inside the
        bounds: with ``ub=1.06`` and 2 digits, 1.058 becomes 1.0, not 1.1.  A
        value outside the bounds is returned unrounded, so an excursion stays
        visible to the caller instead of being pulled inside.  Without
        ``significant_digits``, *value* is returned unchanged.
        """
        digits = self._significant_digits
        if digits is None or not self.lb <= value <= self.ub:
            return value
        rounded = float(round_to_significant_digits(value, digits))
        if rounded > self.ub:
            return _largest_grid_value_at_most(self.ub, digits)
        if rounded < self.lb:
            return -_largest_grid_value_at_most(-self.lb, digits)
        return rounded

    def clip_round_off(self, value: float) -> float:
        """Move *value* onto a bound it overshoots by at most ``BOUND_MARGIN``.

        Absorbs floating-point round-off, such as 10.000000000000002 for
        ``ub=10`` after a log transform; a larger excursion is returned
        unchanged.  The overshoot is measured on the parameter's own scale:
        in normalized coordinates (bounds at 0 and 1) when the parameter has
        a normalization, so a log-scaled parameter spanning many decades does
        not treat a value far below a small lower bound as round-off;
        otherwise relative to the bound range, or to the bound's magnitude
        (at least 1) when the range is infinite.
        """
        if self.lb <= value <= self.ub:
            return value
        bound = self.ub if value > self.ub else self.lb
        if self._normalization is not None:
            with np.errstate(invalid="ignore", divide="ignore"):
                normalized = float(self.normalize(value))
            # NaN (a log scale below its domain) fails both comparisons.
            overshoot = max(normalized - 1.0, -normalized)
        else:
            span = self.ub - self.lb
            scale = span if math.isfinite(span) else max(1.0, abs(bound))
            overshoot = abs(value - bound) / scale
        if overshoot <= BOUND_MARGIN:
            return float(bound)
        return value

    def normalize(self, value: float) -> float:
        """Map *value* from physical units to the normalized coordinate.

        Values outside ``[lb, ub]`` are extrapolated, not rejected: an optimizer
        candidate may leave the bounds, and its violation is measured by
        ``ParameterSpace.evaluate_bounds``.  Use ``validate`` to check the bounds.
        """
        return self.normalizer._normalize(value)

    def denormalize(self, value: float) -> float:
        """Map *value* from the normalized coordinate back to physical units.

        Values outside the normalized bounds are extrapolated, not rejected.
        """
        return self.normalizer._denormalize(value)

    def __repr__(self) -> str:
        """Return a readable representation."""
        return (
            f"RangedParameter(name={self.name!r}, "
            f"parameter_type={self.parameter_type.__name__}, "
            f"lb={self.lb}, ub={self.ub})"
        )


BOUND_MARGIN = 1e-9
"""Largest overshoot of a bound treated as round-off, on the parameter's own scale.

Measured in normalized coordinates when the parameter has a normalization,
otherwise relative to the bound range (see ``RangedParameter.clip_round_off``).

Far above floating-point round-off (about 1e-16 relative) and far below any
excursion an optimizer makes on purpose.  Internal: it absorbs arithmetic
noise, so it is neither a solver tolerance nor a problem setting.
"""


def _largest_grid_value_at_most(bound: float, digits: int) -> float:
    """Return the largest number with *digits* significant digits <= *bound*."""
    if bound == 0:
        return 0.0
    step = 10.0 ** (math.floor(math.log10(abs(bound))) - digits + 1)
    k = math.floor(bound / step)
    # The division can land just below a whole number when *bound* is itself
    # a grid value; try the next one up first and keep it only if it fits.
    for candidate_k in (k + 1, k):
        candidate = float(round_to_significant_digits(candidate_k * step, digits))
        if candidate <= bound:
            return candidate
    return float(round_to_significant_digits((k - 1) * step, digits))


class ChoiceParameter(ParameterBase):
    """Parameter constrained to a finite set of allowed values.

    Parameters
    ----------
    name : str
        Unique parameter name.
    valid_values : list
        Distinct allowed choices of one supported scalar type.
    parameter_type : type, optional
        str, int, float or bool. Inferred from the first choice when omitted.
        NumPy scalar equivalents are accepted. Integers must fit in signed
        64 bits, floats must be finite float64 values, and strings cannot
        contain NUL characters.
    """

    def __init__(
        self, name: str, valid_values: list[Any], parameter_type: type | None = None
    ) -> None:
        super().__init__(name)
        if not valid_values:
            raise ValueError(f"Parameter {name!r}: valid_values must not be empty.")
        if parameter_type is None:
            parameter_type = self._scalar_type(valid_values[0])
        if parameter_type not in (str, int, float, bool):
            raise ValueError(f"Parameter {name!r}: expected str, int, float or bool.")
        self._parameter_type = parameter_type
        choices = []
        for choice in valid_values:
            value = self._typed_value(choice)
            if value in choices:
                raise ValueError(
                    f"Parameter {name!r}: duplicate choice {value!r} in "
                    f"valid_values {list(valid_values)!r}."
                )
            choices.append(value)
        self._valid_values = tuple(choices)

    @staticmethod
    def _scalar_type(value: Any) -> type:
        if isinstance(value, np.bool_):
            return bool
        if isinstance(value, np.integer):
            return int
        if isinstance(value, np.floating):
            return float
        if isinstance(value, np.str_):
            return str
        return type(value)

    def _typed_value(self, value: Any) -> Any:
        if self._scalar_type(value) is not self.parameter_type:
            raise ValueError(
                f"Parameter {self.name!r}: {value!r} is not a valid choice type; "
                f"expected {self.parameter_type.__name__}."
            )
        canonical = self.parameter_type(value)
        if self.parameter_type is float and (
            not math.isfinite(canonical) or canonical != value
        ):
            raise ValueError(f"Parameter {self.name!r}: expected a finite float64 value.")
        if self.parameter_type is int and not -(2**63) <= canonical < 2**63:
            raise ValueError(f"Parameter {self.name!r}: expected a signed 64-bit integer.")
        if self.parameter_type is str and "\0" in canonical:
            raise ValueError(f"Parameter {self.name!r}: string choices cannot contain NUL.")
        return canonical

    @property
    def parameter_type(self) -> type:
        """Scalar type shared by all choices."""
        return self._parameter_type

    @property
    def valid_values(self) -> tuple[Any, ...]:
        """Allowed choices."""
        return self._valid_values

    def validate(self, value: Any) -> Any:
        """Return the stored choice equal to *value*.

        Raises
        ------
        ValueError
            If *value* equals none of ``valid_values``.
        """
        value = self._typed_value(value)
        for choice in self._valid_values:
            if value == choice:
                return choice
        raise ValueError(
            f"Parameter {self.name!r}: {value!r} is not a valid choice; "
            f"must be one of {list(self._valid_values)!r}."
        )

    def __repr__(self) -> str:
        """Return a readable representation."""
        return f"ChoiceParameter(name={self.name!r}, valid_values={self.valid_values!r})"
