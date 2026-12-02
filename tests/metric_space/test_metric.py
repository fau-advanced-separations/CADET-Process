import numpy as np
import pytest
from CADETProcess.metric_space import Metric

# ── Declaration ───────────────────────────────────────────────────────────────


def test_scalar_metric_defaults_to_single_entry():
    m = Metric("yield")
    assert m.n_metrics == 1
    assert m.shape == ()
    assert m.labels == ["yield"]


def test_vector_metric_shape_follows_n_metrics():
    m = Metric("yield", n_metrics=3)
    assert m.shape == (3,)
    assert m.labels == ["yield_0", "yield_1", "yield_2"]


def test_axes_follow_coords_order():
    m = Metric("conc", coords={"stage": [1, 2, 3], "component": ["A", "B"]})
    assert m.dims == ("stage", "component")
    assert m.shape == (3, 2)
    assert m.n_metrics == 6


def test_dims_keyword_is_not_accepted():
    with pytest.raises(TypeError, match="dims"):
        Metric("yield", dims=("component",), coords={"component": ["A"]})


def test_coords_derive_shape_and_coord_labels():
    m = Metric("yield", coords={"component": ["A", "B"]})
    assert m.shape == (2,)
    assert m.n_metrics == 2
    assert m.labels == ["yield_A", "yield_B"]


def test_multidim_metric_flattens_entry_count():
    m = Metric(
        "conc",
        coords={"component": ["A", "B"], "stage": [1, 2, 3]},
    )
    assert m.shape == (2, 3)
    assert m.n_metrics == 6
    assert m.labels == [f"conc_{i}" for i in range(6)]


def test_explicit_labels_override_generated():
    m = Metric("yield", n_metrics=2, labels=["light", "heavy"])
    assert m.labels == ["light", "heavy"]


@pytest.mark.parametrize("name", ["", None, 42])
def test_invalid_name_raises(name):
    with pytest.raises(ValueError):
        Metric(name)


def test_zero_entries_raises():
    with pytest.raises(ValueError, match="n_metrics"):
        Metric("yield", n_metrics=0)


def test_label_count_mismatch_raises():
    with pytest.raises(ValueError, match="labels"):
        Metric("yield", n_metrics=2, labels=["only_one"])


def test_n_metrics_contradicting_coords_raises():
    with pytest.raises(ValueError, match="contradicts"):
        Metric("yield", n_metrics=3, coords={"component": ["A", "B"]})


# ── Redeclaration ─────────────────────────────────────────────────────────────


def test_redeclare_adopts_coords_in_place():
    m = Metric("yield")
    m.redeclare(Metric("yield", coords={"case": ["A"]}, labels=["A_yield"]))
    assert m.dims == ("case",)
    assert m.coords == {"case": ["A"]}
    assert m.shape == (1,)
    assert m.labels == ["A_yield"]


def test_redeclare_rejects_different_name():
    m = Metric("yield")
    with pytest.raises(ValueError, match="purity"):
        m.redeclare(Metric("purity"))


def test_redeclare_rejects_changed_entry_count():
    m = Metric("yield")
    other = Metric("yield", coords={"case": ["A", "B"]})
    with pytest.raises(ValueError, match="entry count"):
        m.redeclare(other)


def test_redeclare_can_explicitly_resize_during_setup():
    m = Metric("yield")
    m.redeclare(
        Metric("yield", coords={"case": ["A", "B"]}),
        allow_resize=True,
    )
    assert m.shape == (2,)
    assert m.n_metrics == 2
    assert m.labels == ["yield_A", "yield_B"]
    np.testing.assert_allclose(m.validate([0.2, 0.8]), [0.2, 0.8])


# ── Read-only declaration ─────────────────────────────────────────────────────


def test_editing_returned_coords_leaves_declaration_unchanged():
    m = Metric("purity", coords={"case": ["A", "B"], "component": ["X", "Y", "Z"]})
    coords = m.coords
    coords["case"].append("C")
    coords["case"] = coords.pop("case")
    assert m.coords == {"case": ["A", "B"], "component": ["X", "Y", "Z"]}
    assert m.dims == ("case", "component")
    assert m.shape == (2, 3)
    assert m.labels == [f"purity_{i}" for i in range(6)]


def test_coords_copy_keeps_coordinate_identity():
    first, second = object(), object()
    m = Metric("purity", coords={"case": [first, second]})
    assert m.coords["case"][0] is first
    assert m.coords["case"][1] is second


@pytest.mark.parametrize(
    "attribute, value",
    [("name", "other"), ("n_metrics", 3), ("coords", {"case": ["A"]}), ("dims", ("case",))],
)
def test_declaration_attributes_are_read_only(attribute, value):
    m = Metric("yield", coords={"case": ["A", "B"]})
    with pytest.raises(AttributeError):
        setattr(m, attribute, value)


# ── Shape validation ──────────────────────────────────────────────────────────


def test_scalar_accepts_python_scalar():
    m = Metric("yield")
    assert m.validate(0.5) == 0.5


def test_scalar_canonicalizes_length_one_vector():
    m = Metric("yield")
    assert m.validate([0.5]).shape == ()


def test_vector_accepts_declared_shape():
    m = Metric("yield", n_metrics=2)
    np.testing.assert_array_equal(m.validate([0.1, 0.2]), [0.1, 0.2])


def test_vector_rejects_wrong_length():
    m = Metric("yield", n_metrics=2)
    with pytest.raises(ValueError, match="shape"):
        m.validate([0.1, 0.2, 0.3])


def test_scalar_rejects_vector():
    m = Metric("yield")
    with pytest.raises(ValueError, match="shape"):
        m.validate([0.1, 0.2])


def test_multidim_rejects_flat_vector():
    m = Metric(
        "conc",
        coords={"component": ["A", "B"], "stage": [1, 2]},
    )
    with pytest.raises(ValueError, match="shape"):
        m.validate([1.0, 2.0, 3.0, 4.0])
    assert m.validate([[1.0, 2.0], [3.0, 4.0]]).shape == (2, 2)
