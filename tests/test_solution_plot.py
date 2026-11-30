"""Tests for plotting `SolutionIO` with secondary axes.

Not yet covered: the remaining `plot_*` methods of `solution.py` and `plotting.py`.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from CADETProcess.plotting import SecondaryAxis
from CADETProcess.processModel import ComponentSystem
from CADETProcess.solution import SolutionIO


@pytest.fixture
def solution():
    component_system = ComponentSystem(["A", "B", "C"])
    time = np.linspace(0, 10, 11)
    return SolutionIO("outlet", component_system, time, np.ones((11, 3)), np.ones(11))


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_each_secondary_axis_gets_its_own_label_and_limits(solution):
    """Labels and limits land on the twin axis of their `SecondaryAxis` (#488)."""
    fig, _ = solution.plot(
        secondary_axes=[
            SecondaryAxis(components=["B"], ylabel="B label", ylim=(0, 2)),
            SecondaryAxis(components=["C"], ylabel="C label", ylim=(0, 3)),
        ],
    )
    _, axis_b, axis_c = fig.axes
    assert axis_b.get_ylabel() == "B label"
    np.testing.assert_allclose(axis_b.get_ylim(), (0, 2))
    assert axis_c.get_ylabel() == "C label"
    np.testing.assert_allclose(axis_c.get_ylim(), (0, 3))


def test_secondary_axis_layout_applies_to_passed_axes(solution):
    fig, primary = plt.subplots()
    twin = primary.twinx()
    solution.plot(
        ax=(primary, twin),
        secondary_axes=[SecondaryAxis(components=["B"], ylabel="B label")],
    )
    assert twin.get_ylabel() == "B label"


def test_too_few_passed_axes_for_secondary_axes_raises(solution):
    fig, primary = plt.subplots()
    with pytest.raises(ValueError, match="one twin axis per"):
        solution.plot(
            ax=primary,
            secondary_axes=[SecondaryAxis(components=["B"])],
        )
