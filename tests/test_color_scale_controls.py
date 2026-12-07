"""Tests for unified colorbar range modes, colormap selection, popover UI, Recipe & reports."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication

from surface_analyzer.app import SurfaceAnalyzerPro
from surface_analyzer.color_scale_widget import ColorScaleButton
from surface_analyzer.plotting import color_scale_domains, resolve_color_limits
from surface_analyzer.rendering.settings import normalize_color_scale, validate_display
from surface_analyzer.result_views import draw_four_views


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_resolve_color_limits_all_modes():
    vals = np.concatenate([np.linspace(-1.0, 1.0, 200), np.array([50.0])])
    lo_auto, hi_auto = resolve_color_limits(vals, mode="auto")
    assert (lo_auto, hi_auto) == pytest.approx((-1.0, 50.0))

    lo_s3, hi_s3 = resolve_color_limits(vals, mode="sigma3")
    assert lo_s3 >= -1.0 and hi_s3 < 50.0 and lo_s3 < hi_s3

    lo_sym, hi_sym = resolve_color_limits(vals, mode="symmetric")
    assert (lo_sym, hi_sym) == pytest.approx((-50.0, 50.0))

    lo_sym_m, hi_sym_m = resolve_color_limits(vals, mode="symmetric", half_span=2.5)
    assert (lo_sym_m, hi_sym_m) == pytest.approx((-2.5, 2.5))

    lo_cust, hi_cust = resolve_color_limits(vals, mode="custom", vmin=-0.5, vmax=0.8)
    assert (lo_cust, hi_cust) == pytest.approx((-0.5, 0.8))

    # Invalid custom falls back gracefully to auto bounds
    assert resolve_color_limits(vals, mode="custom", vmin=2.0, vmax=1.0) == pytest.approx((-1.0, 50.0))


def test_validate_display_backward_compat_and_validation():
    legacy = validate_display({"xy_mode": "height", "color_scale_mode": "global"})
    assert legacy["color_scale_mode"] == "global"
    assert legacy["color_scale"]["mode"] == "global"
    assert legacy["color_scale"]["cmap"] == "turbo"

    rich = validate_display({
        "xy_mode": "points",
        "color_scale": {"mode": "custom", "min": 1.0, "max": 5.0, "cmap": "coolwarm"},
    })
    assert rich["color_scale_mode"] == "custom"
    assert rich["color_scale"] == {"mode": "custom", "min": 1.0, "max": 5.0, "half_span": None, "cmap": "coolwarm"}

    with pytest.raises(ValueError):
        normalize_color_scale({"mode": "custom", "min": 5.0, "max": 1.0})
    with pytest.raises(ValueError):
        normalize_color_scale({"mode": "symmetric", "half_span": -1.0})
    with pytest.raises(ValueError):
        normalize_color_scale({"mode": "auto", "cmap": "nonexistent"})


def test_color_scale_button_shim_and_popover(qt_app):
    btn = ColorScaleButton(allow_global=True, default_cmap="turbo")
    assert btn.currentData() == "auto"
    assert btn.findData("global") == 1
    btn.setCurrentIndex(btn.findData("global"))
    assert btn.currentData() == "global"

    btn.set_data_context((-2.0, 3.0), "µm")
    btn.open_popover()
    pop = btn._popover
    pop._on_mode_clicked("custom")
    pop.edit_min.setText("-1.5")
    pop.edit_max.setText("2.5")
    pop._apply_custom()
    pop._on_cmap_clicked("viridis")
    cfg = btn.config()
    assert cfg["mode"] == "custom"
    assert cfg["min"] == pytest.approx(-1.5)
    assert cfg["max"] == pytest.approx(2.5)
    assert cfg["cmap"] == "viridis"
    assert "-1.5~2.5" in btn.text()

    pop._on_reset()
    assert btn.config() == {"mode": "auto", "min": None, "max": None, "half_span": None, "cmap": "turbo"}
    pop.close()
    btn.close()


def test_main_window_color_scale_recipe_and_report_integration(qt_app, tmp_path):
    csv_path = tmp_path / "plane.csv"
    yy, xx = np.mgrid[0:5, 0:5]
    z = 0.1 + 0.01 * xx + 0.005 * yy
    pd.DataFrame({"X": xx.ravel(), "Y": yy.ravel(), "Z": z.ravel()}).to_csv(csv_path, index=False)

    w = SurfaceAnalyzerPro(settings=QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    try:
        assert w.load_path(str(csv_path))
        w.cb_color_scale.set_config(
            {"mode": "custom", "min": 0.05, "max": 0.25, "half_span": None, "cmap": "coolwarm"},
            emit=True,
        )
        assert w._shared_color_limits == pytest.approx((0.05, 0.25))
        assert w.canvas.shared_colorbar is not None
        assert w.canvas.shared_colorbar.cmap.name == "coolwarm"

        recipe = w._current_recipe_dict()
        assert recipe["display"]["color_scale"]["mode"] == "custom"
        assert recipe["display"]["color_scale"]["cmap"] == "coolwarm"

        w.cb_color_scale.reset_default(emit=True)
        assert w.cb_color_scale.currentData() == "auto"
        from unittest.mock import patch
        from PyQt6.QtWidgets import QMessageBox
        with patch.object(QMessageBox, "information", return_value=QMessageBox.StandardButton.Ok):
            w.apply_recipe(recipe, remap_current_data=False)
        assert w.cb_color_scale.config()["mode"] == "custom"
        assert w.cb_color_scale.config()["cmap"] == "coolwarm"
        assert w.cb_color_scale.config()["min"] == pytest.approx(0.05)

        fig = w._render_current_single_report()
        try:
            assert any(ax.collections and ax.collections[0].cmap.name == "coolwarm" for ax in fig.axes)
        finally:
            fig.clear()
    finally:
        w.close()


def test_draw_four_views_applies_color_config():
    yy, xx = np.mgrid[0:4, 0:4]
    z = (xx + yy).astype(float)
    fig = Figure(figsize=(8, 6))
    axes = draw_four_views(
        fig, xx.ravel(), yy.ravel(), z.ravel(),
        quantity="image", unit="µm",
        color_config={"mode": "custom", "min": -2.0, "max": 8.0, "cmap": "viridis"},
    )
    sc = axes[1].collections[0]
    assert sc.cmap.name == "viridis"
    assert sc.get_clim() == pytest.approx((-2.0, 8.0))
    fig.clear()
