"""Regression tests for multi-section CMM exports with mid-body text titles."""

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd
import pytest
from PyQt6.QtWidgets import QApplication

from surface_analyzer.app import SurfaceAnalyzerPro


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_cmm_csv_header_data_then_named_sections_preserves_all_sections(qt_app, tmp_path):
    """表头 + 数据 + A面 + 数据 + B面 + 数据, where earlier section is smaller than later section."""
    path = tmp_path / "cmm_sections.csv"
    lines = [
        "X,Y,Z",
        "0.0,0.0,0.001",
        "1.0,0.0,0.002",
        "A面",
        "0.0,1.0,0.003",
        "1.0,1.0,0.004",
        "2.0,1.0,0.005",
        "3.0,1.0,0.006",
        "4.0,1.0,0.007",
        "B面",
        "0.0,2.0,0.008",
        "1.0,2.0,0.009",
        "2.0,2.0,0.010",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    window = SurfaceAnalyzerPro()
    try:
        window.input_layout_mode = "point_table"
        frame = window._read_table(str(path))
        assert list(frame.columns) == ["X", "Y", "Z"]
        assert len(frame) == 10
        assert window.import_info["bad_rows"] == 0
        assert window.import_info["section_header_rows_skipped"] == 2
        assert "跳过分段标题 2 行" in window.import_info["notes"]
        z_vals = pd.to_numeric(frame["Z"]).tolist()
        assert z_vals[0] == pytest.approx(0.001)
        assert z_vals[-1] == pytest.approx(0.010)
    finally:
        window.close()


def test_cmm_whitespace_header_before_first_section_and_long_titles(qt_app, tmp_path):
    """表头 + A面 + 数据 + 多词长标题 + 重复表头 + 数据."""
    path = tmp_path / "cmm_space.txt"
    lines = [
        "ZEISS CALYPSO Export",
        "X   Y   Z",
        "A面",
        "0.0   0.0   0.10",
        "1.0   0.0   0.11",
        "",
        "B面 - Top Surface Measurement (mm) Section 2",
        "X   Y   Z",
        "0.0   1.0   0.20",
        "1.0   1.0   0.21",
        "2.0   1.0   0.22",
        "3.0   1.0   0.23",
        "----------",
        "C面",
        "0.0   2.0   0.30",
        "1.0   2.0   0.31",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    window = SurfaceAnalyzerPro()
    try:
        window.input_layout_mode = "point_table"
        assert window.load_path(str(path))
        assert list(window.absolute_raw_df.columns) == ["X", "Y", "Z"]
        assert len(window.df_raw) == 8
        assert window.import_info["bad_rows"] == 0
        assert window.import_info["section_header_rows_skipped"] == 4
        z_raw = pd.to_numeric(window.absolute_raw_df["Z"])
        assert z_raw.min() == pytest.approx(0.10)
        assert z_raw.max() == pytest.approx(0.31)
    finally:
        window.close()


def test_cmm_excel_multisection_preserves_all_sections(qt_app, tmp_path):
    """Excel multi-section table: 表头 + 数据 + A面 + 数据 + B面 + 数据."""
    path = tmp_path / "cmm_sections.xlsx"
    rows = [
        ["X", "Y", "Z"],
        [0.0, 0.0, 0.01],
        [1.0, 0.0, 0.02],
        ["A面", None, None],
        [0.0, 1.0, 0.03],
        [1.0, 1.0, 0.04],
        [2.0, 1.0, 0.05],
        [3.0, 1.0, 0.06],
        ["B面", "第二测量面", None],
        ["X", "Y", "Z"],
        [0.0, 2.0, 0.07],
        [1.0, 2.0, 0.08],
    ]
    pd.DataFrame(rows).to_excel(path, index=False, header=False)

    window = SurfaceAnalyzerPro()
    try:
        window.input_layout_mode = "point_table"
        frame = window._read_table(str(path))
        assert list(frame.columns) == ["X", "Y", "Z"]
        assert len(frame) == 8
        assert window.import_info["section_header_rows_skipped"] == 3
        assert "跳过分段标题 3 行" in window.import_info["notes"]
        z_vals = pd.to_numeric(frame["Z"]).tolist()
        assert z_vals[0] == pytest.approx(0.01)
        assert z_vals[-1] == pytest.approx(0.08)
    finally:
        window.close()
