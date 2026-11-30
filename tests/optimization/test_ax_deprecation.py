import pytest


@pytest.mark.parametrize(
    "optimizer_name,strategy",
    [
        ("GPEI", "sobo"),
        ("BotorchModular", "sobo"),
        ("NEHVI", "mobo"),
        ("qNParEGO", "qparego"),
    ],
)
def test_ax_optimizer_warns_with_removal_version_and_replacement(
    optimizer_name, strategy
):
    ax_adapter = pytest.importorskip(
        "CADETProcess.optimization.axAdapter", exc_type=ImportError
    )
    optimizer_class = getattr(ax_adapter, optimizer_name)

    with pytest.warns(DeprecationWarning, match="Deprecated since v0.13") as warnings:
        optimizer = optimizer_class()

    message = str(warnings[0].message)
    assert "will be removed in v0.14" in message
    assert f'BoFire(strategy="{strategy}")' in message
    assert isinstance(optimizer, optimizer_class)
