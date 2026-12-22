---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

(parameter_space_guide)=
# Parameter Spaces and Sampling

The {class}`~CADETProcess.parameter_space.ParameterSpace` defines a feasible domain and writes parameter values into model objects.
It is the foundation that {class}`~CADETProcess.optimization.OptimizationProblem` builds on, but it is also useful on its own: design-of-experiments studies, surrogate training data, and sensitivity screenings all need feasible parameter samples without any optimizer involved.
This guide shows how to build a space, assign values, evaluate grids, and draw samples with different strategies.

## Defining a Parameter Space

A parameter space connects parameter declarations to attributes of one or more targets.
Any Python object with writable attributes works; in practice this is usually a {class}`~CADETProcess.processModel.Process`.

```{code-cell} ipython3
from dataclasses import dataclass

from CADETProcess.parameter_space import ParameterSpace, RangedParameter


@dataclass
class Column:
    length: float = 0.5
    diameter: float = 0.05


column = Column()

space = ParameterSpace()
space.add_case(column)
space.add_parameter(
    RangedParameter("length", float, lb=0.1, ub=1.0), path="length"
)
space.add_parameter(
    RangedParameter("diameter", float, lb=0.01, ub=0.2), path="diameter"
)
space
```

Each {class}`~CADETProcess.parameter_space.RangedParameter` declares a name, a type, and bounds; the `path` tells the space where the value lives on each target.
Registered cases are the default targets; pass `targets=[...]` to write into other objects without registering additional cases.

## Named Assignments

Values are written as named assignments, plain dictionaries mapping parameter names to physical values.

```{code-cell} ipython3
space.set_values({"length": 0.75, "diameter": 0.04})
column
```

Reading goes through {meth}`~CADETProcess.parameter_space.ParameterSpace.get_value`.

```{code-cell} ipython3
space.get_value("length")
```

## Dependencies

A dependent parameter is computed from other parameters via a transform.
The assignment then only contains the independent parameters; the space resolves the rest.

```{code-cell} ipython3
length, diameter = space.independent_parameters
space.add_dependency(diameter, [length], transform=lambda le: le / 10)

space.set_values({"length": 0.6})
column
```

{meth}`~CADETProcess.parameter_space.ParameterSpace.resolve` returns the full assignment without writing anything.

```{code-cell} ipython3
space.resolve({"length": 0.6})
```

## Linear Constraints

Linear inequality constraints of the form $A x \le b$ restrict the feasible domain beyond the box bounds.

```{code-cell} ipython3
from CADETProcess.parameter_space import LinearConstraint

flow = ParameterSpace()
flow.add_case(Column())
q_load = RangedParameter("q_load", float, lb=0.0, ub=10.0)
q_elute = RangedParameter("q_elute", float, lb=0.0, ub=10.0)
flow.add_parameter(q_load, path="length")
flow.add_parameter(q_elute, path="diameter")

# q_load must not exceed q_elute
flow.add_linear_constraint(LinearConstraint([q_load, q_elute], lhs=[1, -1], b=0))
```

The combined coefficient matrix is available as {attr}`~CADETProcess.parameter_space.ParameterSpace.A`, the right-hand side as {attr}`~CADETProcess.parameter_space.ParameterSpace.b`; column order follows parameter registration order on the space, and each added constraint contributes one row.

```{code-cell} ipython3
flow.A, flow.b
```

{meth}`~CADETProcess.parameter_space.ParameterSpace.evaluate_linear_constraints` takes a resolved assignment, as returned by {meth}`~CADETProcess.parameter_space.ParameterSpace.resolve`, and returns `A @ x - b`; a positive entry means the constraint is violated by that amount.
{meth}`~CADETProcess.parameter_space.ParameterSpace.is_feasible` combines this with the bounds and parameter domains into one boolean.

```{code-cell} ipython3
point = flow.resolve({"q_load": 5, "q_elute": 3})
residual = flow.evaluate_linear_constraints(point)
assert residual[0] == 2
assert not flow.is_feasible(point)
residual
```

## Normalization

Samplers explore a parameter in whatever coordinates it is declared in.
With the default `normalization=None`, that is physical units; when parameters span several orders of magnitude, sampling directly in physical units starves the narrow dimensions (the same effect noted for the Chebyshev center below).
Passing `normalization="linear"`, `"log"`, or `"auto"` to {class}`~CADETProcess.parameter_space.RangedParameter` maps the parameter to $[0, 1]$ before sampling; `"auto"` switches between linear and log scaling based on the ratio of the bounds.

```{code-cell} ipython3
from CADETProcess.parameter_space import HopsySampler

wide = ParameterSpace()
wide.add_case(Column())
wide.add_parameter(RangedParameter("length", float, lb=0.1, ub=1.0), path="length")
wide.add_parameter(
    RangedParameter("diameter", float, lb=1e-8, ub=1e-4, normalization="log"),
    path="diameter",
)

HopsySampler(pool_size=2000).sample(wide, 5, seed=0)
```

See {ref}`variable_normalization_guide` for the full set of transforms; `RangedParameter.normalization` is the same mechanism used by {meth}`~CADETProcess.optimization.OptimizationProblem.add_variable`.

(proposed_point_guide)=
## From a Proposed Point to a Written Value

An optimizer, sampler, or surrogate proposes values; before anything is evaluated, every value passes through the same steps.
{meth}`~CADETProcess.problem.Problem.evaluate` applies them before any backend runs, so a pipeline and a surrogate always see the same point, and the optimizer records that point rather than the raw proposal.

1. **Clip round-off.** A value outside a bound by floating-point round-off is moved onto the bound, for example a log-scaled upper bound of 10 reproduced as 10.000000000000002. The margin is $10^{-9}$, measured on the parameter's normalized scale, or relative to its range without normalization. It is fixed, since it only absorbs arithmetic noise.
2. **Quantize.** With `significant_digits`, a value inside the bounds goes to the nearest value with that many digits that still lies inside the bounds. Bounds that contain no such value are rejected when the parameter is created.
3. **Resolve and check the bounds.** Dependent parameters are computed from the prepared values, each after all of its inputs. Every value, independent or dependent, is checked against its bounds as soon as it is known, and before any dependency uses it, since a dependency may be undefined outside the bounds, such as a square root of a negative value, also deep in a chain. A value outside its bounds makes the candidate a failed evaluation; the optimizer scores it with `bad_metrics` instead of stopping.
4. **Write.** The values are written into the targets. A value the model itself refuses as physically invalid, such as a porosity above 1, also makes the candidate a failed evaluation.

For a failed candidate, the optimizer records the proposed values. A dependent value whose inputs lie outside their bounds is recorded as NaN, since its dependency is not called.

Linear constraints do not block evaluation: an infeasible point can still be evaluated, and its violation is measured on the result.
{meth}`~CADETProcess.parameter_space.ParameterSpace.prepare` runs the steps before writing without writing anything:

```{code-cell} ipython3
rounded = ParameterSpace()
rounded.add_parameter(RangedParameter("q", float, lb=0.5, ub=1.06, significant_digits=2))

rounded.prepare({"q": 1.058})  # plain rounding would give 1.1, outside the bounds
```

A direct {meth}`~CADETProcess.parameter_space.ParameterSpace.set_values` with a value outside the bounds still raises `ValueError`, since outside an optimization such a value is usually a mistake.

## Grids

A grid takes a few values per parameter, called levels, and combines every level of each parameter with every level of the others.
{meth}`~CADETProcess.parameter_space.ParameterSpace.grid` takes, per parameter, either a count of levels or an explicit list of values.
A count is spaced evenly in the parameter's normalized coordinate, so the log-normalized `diameter` gets log-spaced levels.

```{code-cell} ipython3
points = wide.grid({"length": 3, "diameter": 3})
assert len(points) == 9
points[:3]
```

The first parameter varies slowest.
A list gives explicit values, and a list with a single value holds a parameter fixed while the others vary.

```{code-cell} ipython3
fixed = wide.grid({"length": [0.25, 0.5], "diameter": [1e-6]})
assert [p["diameter"] for p in fixed] == [1e-6, 1e-6]
fixed
```

Every numeric parameter must be listed, so a forgotten parameter raises instead of silently keeping its current value; a count of one gives the midpoint.
A categorical parameter takes all its options unless a subset is listed.
Each point is rounded, resolved and validated like a sample, and levels that coincide after rounding raise.
A grid requires a space without linear constraints.

## Sampling

A grid with $k$ levels on each of $d$ parameters has $k^d$ points, so five levels on six parameters already give 15 625 evaluations.
This exponential growth, the curse of dimensionality, makes grids impractical beyond a few parameters.
{meth}`~CADETProcess.parameter_space.ParameterSpace.sample` instead draws a chosen number of feasible points as named assignments, independent of the number of parameters.
All samples respect bounds, linear constraints, and dependencies; constraints referencing dependent parameters are enforced by rejection.

```{code-cell} ipython3
flow.sample(3, seed=42)
```

Passing a `seed` makes the draw reproducible; unseeded calls use a fresh random seed.

### Sampling Strategies

Three sampler backends are available, all sharing the same interface.

{class}`~CADETProcess.parameter_space.HopsySampler` draws uniformly from the constrained polytope via Markov chain Monte Carlo ([hopsy](https://modsim.github.io/hopsy/)).
It is the default used by `space.sample()` and the only correct choice when linear constraints are present.

{class}`~CADETProcess.parameter_space.LatinHypercubeSampler` and {class}`~CADETProcess.parameter_space.SobolSampler` produce space-filling designs for box-bounded spaces, the right tool for surrogate training data and design-of-experiments.
Both raise when linear constraints are present, because filtering a quasi-Monte-Carlo design destroys its uniformity guarantees.

```{code-cell} ipython3
from CADETProcess.parameter_space import HopsySampler, LatinHypercubeSampler

box = ParameterSpace()
box.add_case(Column())
box.add_parameter(RangedParameter("x_0", float, lb=0.0, ub=1.0), path="length")
box.add_parameter(RangedParameter("x_1", float, lb=0.0, ub=1.0), path="diameter")

uniform = HopsySampler(pool_size=2000).sample(box, 64, seed=0)
lhs = LatinHypercubeSampler().sample(box, 64, seed=0)
```

The difference is visible directly: uniform draws cluster and leave gaps, the Latin Hypercube covers every stratum exactly once per dimension.

```{code-cell} ipython3
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
for ax, samples, title in [
    (axes[0], uniform, "HopsySampler (uniform)"),
    (axes[1], lhs, "LatinHypercubeSampler"),
]:
    ax.scatter([s["x_0"] for s in samples], [s["x_1"] for s in samples])
    ax.set_title(title)
    ax.set_xlabel(r"$x_0$")
axes[0].set_ylabel(r"$x_1$")
fig.tight_layout()
```

### Integer and Categorical Parameters

Declare a bounded integer parameter with `RangedParameter(..., int, ...)`.
Sampled assignments contain integer values for that parameter.
Declare a finite set of alternatives with {class}`~CADETProcess.parameter_space.ChoiceParameter`, even when the alternatives are numbers.

All choices in a categorical parameter must have the same scalar type.
The supported types are `str`, `int`, `float`, and `bool`.
The type is inferred from the first choice unless `parameter_type` is supplied explicitly.
For example, `[1, 2]` declares integer choices and `["1", "2"]` declares string choices.
A mixed list such as `[1, "2"]` raises an error, even if a type is supplied explicitly.

Samplers draw choices alongside numerical parameters.
The quasi-Monte-Carlo samplers use one design dimension per categorical parameter to balance the category counts.
The bundled optimizers currently reject problems with independent integer or categorical variables.

```{code-cell} ipython3
from CADETProcess.parameter_space import ChoiceParameter

mixed = ParameterSpace()
mixed.add_case(Column())
mixed.add_parameter(RangedParameter("n_plates", int, lb=10, ub=100), path="length")
mixed.add_parameter(ChoiceParameter("resin", ["A", "B"]))

samples = LatinHypercubeSampler().sample(mixed, 10, seed=0)
samples[:3]
```

```{code-cell} ipython3
[s["resin"] for s in samples].count("A")
```

## Chebyshev Center

The Chebyshev center is the center of the largest ball inscribed in the constrained polytope, a robust interior starting point.

```{code-cell} ipython3
from CADETProcess.parameter_space import chebyshev_center

chebyshev_center(flow)
```

```{note}
The center is undefined for spaces with categorical parameters and raises in that case.
Linear constraints referencing dependent parameters cannot enter the polytope; they are dropped with a warning and the returned point is verified against them, so the result is either feasible or a `ValueError`.
```

```{note}
The center is the center of the largest inscribed ball, not the midpoint of the box bounds.
In an anisotropic space (e.g. one parameter spanning `1` to `600`, another spanning `1e-8` to `1e-4`), the ball's radius is capped by the narrowest dimension, leaving it free to slide along the wider ones: the center can land close to a bound on the wide dimension rather than near its middle.
```

## Use with OptimizationProblem

{meth}`~CADETProcess.optimization.OptimizationProblem.create_initial_values` accepts any sampler via the `sampler` argument, which is useful when the initial population doubles as a space-filling design.

```{code-cell} ipython3
from CADETProcess.optimization import OptimizationProblem

problem = OptimizationProblem("sampling_demo", use_diskcache=False)
problem.add_variable("x_0", lb=0, ub=8)
problem.add_variable("x_1", lb=0, ub=1)

problem.create_initial_values(8, seed=1, sampler=LatinHypercubeSampler())
```
