"""Regression tests for VIG automation fixes (1-6) and workflow upgrades (single-shot, multi-material, CLI)."""
from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path
from threading import Event
import time
import zipfile

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
import pandas as pd
import pytest
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication

from surface_analyzer.app import SurfaceAnalyzerPro
from surface_analyzer.cli import main as cli_main
from surface_analyzer.composite_recipe import build_composite, supported_suffixes
from surface_analyzer.file_workspace import fingerprint, read_group
from surface_analyzer.vig_automation import (
    KEYWORDS,
    changed_stages,
    checkpoint,
    group_path,
    matches_role,
    parse_material_codes,
    read_state,
    recent_material_dirs,
    resolve_candidate,
    run_material_once,
    vig_report_member,
)
from surface_analyzer.vig_automation_dialog import VigAutomationDialog


def _write_tilted_csv(path: Path, z0: float, sx: float = 0.0, sy: float = 0.0):
    x, y = np.meshgrid(np.arange(6.0) * 0.1, np.arange(5.0) * 0.1)
    z = z0 + sx * x + sy * y
    pd.DataFrame({'X (mm)': x.ravel(), 'Y (mm)': y.ravel(), 'Z (mm)': z.ravel()}).to_csv(path, index=False)
    return path, fingerprint(path)


def _install_vig(tmp_path: Path, monkeypatch):
    install = tmp_path / 'local' / 'SurfaceRxyZxyAnalyzer' / 'module_extensions' / 'vig-image'
    extension = Path(__file__).resolve().parents[1] / 'extensions' / 'vig-image'
    if not install.exists():
        shutil.copytree(extension, install)
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local'))


def test_fix4_default_keywords_and_outside_beam_aliases():
    assert KEYWORDS['mid'] == 'mid 束区'
    assert KEYWORDS['two'] == '2层 束区'
    assert matches_role('束区_mid_01', 'mid', KEYWORDS['mid'])
    assert matches_role('mid_束区_01', 'mid', KEYWORDS['mid'])
    assert matches_role('mid束区', 'mid', KEYWORDS['mid'])
    assert not matches_role('mid_束区外', 'mid', KEYWORDS['mid'])
    assert not matches_role('mid_非束区', 'mid', KEYWORDS['mid'])
    # Both 非束区 and 束区外 match _pre roles out of the box
    assert matches_role('mid_非束区_01', 'mid_pre', KEYWORDS['mid_pre'])
    assert matches_role('mid_束区外_01', 'mid_pre', KEYWORDS['mid_pre'])
    assert matches_role('束区外_2层', 'two_pre', KEYWORDS['two_pre'])
    assert not matches_role('mid_束区外_固化后', 'mid_pre', KEYWORDS['mid_pre'])


def test_fix1_recipe_persistence_missing_guard_and_direct_reader_dirty(tmp_path, monkeypatch):
    _install_vig(tmp_path, monkeypatch)
    app = QApplication.instance() or QApplication([])
    settings_path = tmp_path / 'settings.ini'
    w = SurfaceAnalyzerPro(settings=QSettings(str(settings_path), QSettings.Format.IniFormat))
    try:
        # Create a valid thickness recipe file using owner's real single-recipe schema
        recipe_file = tmp_path / 'gap2_custom.json'
        dummy_single = w._current_recipe_dict()
        dummy_single['column_mapping'] = {'x_col': 'X (mm)', 'y_col': 'Y (mm)', 'z_col': 'Z (mm)'}
        recipe = build_composite(
            'thickness',
            {'stack': {'single_recipe': dummy_single}, 'base1': {'single_recipe': dummy_single}, 'base2': {'single_recipe': dummy_single}},
            '两层固化测试', include_base2=True,
            registration={'mode': 'fixed', 'tolerance_mm': 0.01, 'offsets': {'base1': [0.0, 0.0], 'base2': [0.0, 0.0]}},
            export={'csv': False, 'report': False},
        )
        recipe_file.write_text(json.dumps(recipe, ensure_ascii=False), encoding='utf-8')

        d1 = VigAutomationDialog(w)
        d1.recipes['gap2'].addItem(recipe['name'], str(recipe_file))
        d1.recipes['gap2'].setCurrentIndex(d1.recipes['gap2'].count() - 1)
        d1.direct_z_unit.setCurrentIndex(d1.direct_z_unit.findData('µm'))
        d1.vig_mid_um.setValue(165.0)
        d1.vig_low_um.setValue(140.0)
        d1.vig_tol_mm.setValue(0.02)
        d1.root.setText(str(tmp_path))
        d1.code.setText('M001')
        # Save via validate
        d1._validate_and_load_settings()
        d1.close()

        # Reopen with recipe still present -> restored
        d2 = VigAutomationDialog(w)
        assert d2.recipes['gap2'].currentData() == str(recipe_file)
        assert d2.direct_z_unit.currentData() == 'µm'
        assert d2.vig_mid_um.value() == pytest.approx(165.0)
        assert d2.vig_low_um.value() == pytest.approx(140.0)
        assert d2.vig_tol_mm.value() == pytest.approx(0.02)
        d2.close()

        # Delete recipe file -> reopen must NOT silently fall back to 直接相减
        recipe_file.unlink()
        d3 = VigAutomationDialog(w)
        assert d3.recipes['gap2'].currentData() == str(recipe_file)
        assert '失效' in d3.recipes['gap2'].currentText()
        with pytest.raises(ValueError, match='失效'):
            d3._validate_and_load_settings()
        d3.close()

        # Direct reader change triggers changed_stages dirty check
        state = {
            'done': {'gap2': {'dependencies': ['two', 'mid', 'low'], 'zero_xy': False,
                              'direct_reader': '{"input": {}, "large_file": {"auto_sample": false, "mode": "full"}, "units": {"x_unit": "mm", "y_unit": "mm", "z_unit": "mm"}}'}},
            'plans': {'gap2': None},
            'gap_tolerances_mm': {'gap2': 0.0004},
        }
        new_reader = {'input': {}, 'units': {'x_unit': 'mm', 'y_unit': 'mm', 'z_unit': 'µm'}, 'large_file': {'auto_sample': False, 'mode': 'full'}}
        dirty = changed_stages(state, set(), {'gap2': None}, 0.0004, None, False, {}, reader=new_reader)
        assert 'gap2' in dirty
    finally:
        w.close()
        app.processEvents()


def test_fix2_and_fix3_nonmodal_no_slot_block_and_pre_only_no_premature_stop(tmp_path, monkeypatch):
    _install_vig(tmp_path, monkeypatch)
    app = QApplication.instance() or QApplication([])
    w = SurfaceAnalyzerPro(settings=QSettings(str(tmp_path / 's.ini'), QSettings.Format.IniFormat))
    try:
        # Fix 3a: open_vig_automation is non-modal and reuses the open dialog
        dlg = w.open_vig_automation()
        assert not dlg.isModal()
        assert w.open_vig_automation() is dlg

        # Fix 3b: Even if main window VIG page has old mid/low slots filled, vig_config is NOT silently cleared
        vig_mod = w._vig_composite_module()
        vig_mod.slots['mid'] = {'name': 'old_mid.csv'}
        dlg.root.setText(str(tmp_path))
        dlg.code.setText('A019')
        dlg._validate_and_load_settings()
        assert dlg.vig_config is not None
        assert dlg.vig_config['electrodes']['mid']['mode'] == 'fixed'

        # Fix 2: When only three_pre (束区外) arrived and gap3_pre is done without vig_config, watch mode must NOT stop
        folder = tmp_path / 'A019'
        folder.mkdir()
        target = group_path(folder)
        target.parent.mkdir(parents=True, exist_ok=True)
        pre_files = {
            'mid_pre': 'mid_束区外.csv',
            'low_pre': 'low_束区外.csv',
            'two_pre': '2层_束区外.csv',
            'three_pre': '3层_束区外.csv',
            'up_pre': 'up_束区外.csv',
        }
        mock_sources = {}
        for role, name in pre_files.items():
            p, stamp = _write_tilted_csv(folder / name, 0.2)
            dlg.stamps[p] = stamp
            mock_sources[role] = {'name': name, 'relative': name, 'stamp': list(stamp), 'sha256': 'ok'}
        dlg.watch_mode.setChecked(True)
        dlg.folder = folder
        dlg.vig_config = None
        dlg.plans = {k: None for k in ('gap2', 'gap3', 'gap2_pre', 'gap3_pre')}
        dlg.angle_recipes = {}
        dlg.gap_tolerance_mm = 0.001
        dlg.normalize_xy = False
        dlg.reader = dlg._build_direct_reader()
        dlg.running = True
        dlg.timer.start()
        monkeypatch.setattr(
            'surface_analyzer.vig_automation_dialog.read_state',
            lambda _t: {
                'version': 1, 'sources': mock_sources, 'plans': {k: None for k in ('gap2', 'gap3', 'gap2_pre', 'gap3_pre')},
                'gap_tolerances_mm': {'gap2_pre': 0.001, 'gap3_pre': 0.001},
                'reports_included': True, 'source_report_version': 4,
                'done': {
                    'gap2_pre': {'dependencies': ['two_pre', 'mid_pre', 'low_pre'], 'zero_xy': False, 'estimated': False, 'partial': False, 'warning': ''},
                    'gap3_pre': {'dependencies': ['three_pre', 'two_pre', 'up_pre'], 'zero_xy': False, 'correspondence_version': 1, 'estimated': False, 'partial': False, 'warning': ''},
                },
            },
        )
        dlg.scan_locked()
        deadline = time.time() + 5.0
        while (dlg._scan_thread is not None or dlg._scan_retaining_threads) and time.time() < deadline:
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()
        assert dlg.timer.isActive(), 'Watch mode must NOT stop prematurely when only three_pre arrived'
        assert 'VIG' in dlg.notice.text()
        dlg.stop()
        dlg.close()
    finally:
        w.close()
        app.processEvents()


def test_fix5_and_fix6_vig_summary_sign_exclusive_report_and_incremental_cache(tmp_path, monkeypatch):
    _install_vig(tmp_path, monkeypatch)
    folder = tmp_path / 'A020'
    folder.mkdir()
    plans = {k: None for k in ('gap2', 'gap3', 'gap2_pre', 'gap3_pre')}
    reader = {'input': {}, 'units': {'x_unit': 'mm', 'y_unit': 'mm', 'z_unit': 'mm'}, 'large_file': {'auto_sample': False, 'mode': 'full'}}
    # Tilted stack so VIG plane Rx/Ry are clearly non-zero!
    selected = {
        'mid': _write_tilted_csv(folder / '束区_mid.csv', 0.15),
        'low': _write_tilted_csv(folder / '束区_low.csv', 0.15),
        'two': _write_tilted_csv(folder / '束区_2层.csv', 0.48, sx=0.002, sy=-0.0015),
        'three': _write_tilted_csv(folder / '束区_3层.csv', 0.67, sx=0.005, sy=-0.003),
        'up': _write_tilted_csv(folder / '束区_up.csv', 0.15),
    }
    config = {
        'electrodes': {'mid': {'mode': 'fixed', 'value_um': 150.0}, 'low': {'mode': 'fixed', 'value_um': 150.0}, 'up': {'mode': 'file'}},
        'calculation': {'tolerance_mm': 0.01},
    }
    checkpoint(folder, selected, plans, reader, config, 'gap2', lambda *a: None, Event())
    selected_archived = dict.fromkeys(selected)
    checkpoint(folder, selected_archived, plans, reader, config, 'gap3', lambda *a: None, Event())
    checkpoint(folder, selected_archived, plans, reader, config, 'vig', lambda *a: None, Event())

    target = group_path(folder)
    state = read_state(target)
    # Fix 5a: vig_summary stored in state['done']['vig']
    vs = state['done']['vig']['vig_summary']
    assert abs(vs['rx_urad']) > 1.0 or abs(vs['ry_urad']) > 1.0
    assert vs['n_points'] == 30
    assert 'rms_um' in vs and 'std3_um' in vs and 'p97_half_um' in vs

    # Fix 5b: VIG exclusive report PNG present in archive
    with zipfile.ZipFile(target) as archive:
        names = set(archive.namelist())
        vig_png = vig_report_member('vig')
        assert vig_png in names
        with archive.open(vig_png) as fh:
            assert fh.read(8) == b'\x89PNG\r\n\x1a\n'
        # Fix 5c: summary.csv VIG row Rx/Ry match VIG engine (-image) sign
        with archive.open('summary.csv') as fh:
            rows = list(csv.reader(line.decode('utf-8-sig') for line in fh))
        header = rows[0]
        assert '3σ (µm)' in header
        std3_idx = header.index('3σ (µm)')
        quality_idx = header.index('结果质量')
        vig_row = next(r for r in rows[1:] if 'VIG像面' in r[1])
        assert float(vig_row[header.index('VIG Z (µm)')]) == pytest.approx(vs['z_um'])
        assert float(vig_row[3]) == pytest.approx(vs['rx_urad'], rel=1e-5, abs=1e-3)
        assert float(vig_row[4]) == pytest.approx(vs['ry_urad'], rel=1e-5, abs=1e-3)
        assert float(vig_row[std3_idx]) == pytest.approx(vs['std3_um'], rel=1e-5, abs=1e-3)
        assert 'VIG像面(-image口径)' in vig_row[quality_idx]

    # Fix 6a: report_cache persisted for incremental reuse
    assert 'report_cache' in state and 'mid' in state['report_cache']
    # Verify VIG automation exported CSV contains the complete manual VIG column set
    entries_out, _ = read_group(target, supported_suffixes())
    vig_entry = next(e for e in entries_out if e.role == 'vig')
    vig_csv_cols = list(pd.read_csv(vig_entry.path).columns)
    for col in (
        'X', 'Y', 'Z', 'VIG_up_um', 'VIG_low_um',
        'thickness_up_um', 'thickness_mid_um', 'thickness_low_um',
        'z_low_um', 'f_img_um', 'img_principle_z_um',
        'z_img_um', 'z_img2low_um', 'image_um', 'Resid_um',
    ):
        assert col in vig_csv_cols, f'Missing column {col} in VIG automation CSV: {vig_csv_cols}'


def test_workflow_upgrades_batch_recent_candidates_failure_isolation_and_cli(tmp_path, monkeypatch):
    _install_vig(tmp_path, monkeypatch)
    root = tmp_path / '产线数据'
    root.mkdir()
    old_done = root / 'OLD_HISTORY_001'
    old_done.mkdir()
    old_marker = old_done / 'untouched.txt'
    old_marker.write_text('do not touch', encoding='utf-8')
    os.utime(old_done, (time.time() - 3600, time.time() - 3600))

    mat_a = root / 'A101'
    mat_a.mkdir()
    _write_tilted_csv(mat_a / '束区_mid.csv', 0.15)
    _write_tilted_csv(mat_a / '束区_low.csv', 0.15)
    _write_tilted_csv(mat_a / '束区_2层_初测.csv', 0.47)
    _write_tilted_csv(mat_a / '束区_2层_复测.csv', 0.49)
    # Intentionally corrupt _pre file so gap2_pre fails while gap2 succeeds (failure isolation!)
    (mat_a / '束区外_mid.csv').write_text('not,valid\nabc,def\n', encoding='utf-8')
    (mat_a / '束区外_low.csv').write_text('not,valid\nabc,def\n', encoding='utf-8')
    (mat_a / '束区外_2层.csv').write_text('not,valid\nabc,def\n', encoding='utf-8')

    # Verify parse_material_codes & recent_material_dirs & resolve_candidate
    assert parse_material_codes('A101, A102；A101\nA103') == ['A101', 'A102', 'A103']
    recent = [name for name, _ in recent_material_dirs(root, limit=5)]
    assert recent[0] == 'A101'

    # Run headless single-shot with retest policy and failure isolation
    res = run_material_once(mat_a, candidate_policy='retest')
    assert 'gap2' in res['done']
    assert 'gap2_pre' in res['failed']
    # Historical untouched directory was never modified or archived
    assert not group_path(old_done).exists()

    # Verify CLI --vig-run end-to-end on clean material B202
    mat_b = root / 'B202'
    mat_b.mkdir()
    _write_tilted_csv(mat_b / '束区_mid.csv', 0.15)
    _write_tilted_csv(mat_b / '束区_low.csv', 0.15)
    _write_tilted_csv(mat_b / '束区_2层.csv', 0.48)
    out_json = tmp_path / 'cli_out.json'
    rc = cli_main(['--vig-run', '--vig-root', str(root), '--vig-code', 'B202', '--output-json', str(out_json)])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding='utf-8'))
    assert payload['ok'] is True
    assert 'gap2' in payload['results'][0]['done']
    assert not group_path(old_done).exists()


def test_single_shot_scan_retries_when_workspace_temporarily_busy(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    w = SurfaceAnalyzerPro(settings=QSettings(str(tmp_path / 's.ini'), QSettings.Format.IniFormat))
    try:
        dlg = VigAutomationDialog(w)
        dlg.running = True
        dlg.folder = tmp_path / 'M01'
        dlg.folder.mkdir()
        busy_calls = {'count': 0}
        scan_locked_called = {'count': 0}

        def fake_busy():
            busy_calls['count'] += 1
            return busy_calls['count'] == 1

        monkeypatch.setattr(w, '_workspace_busy', fake_busy)
        monkeypatch.setattr(dlg, 'scan_locked', lambda: scan_locked_called.__setitem__('count', scan_locked_called['count'] + 1))

        dlg.scan()
        assert scan_locked_called['count'] == 0
        deadline = time.time() + 1.0
        while scan_locked_called['count'] == 0 and time.time() < deadline:
            app.processEvents()
            time.sleep(0.02)
        assert scan_locked_called['count'] == 1
        dlg.stop()
        dlg.close()
    finally:
        w.close()
        app.processEvents()


def test_z_low_and_z_low_pre_sequential_stages_no_false_invalidation(tmp_path, monkeypatch):
    """Bug 1 regression: enabling both z_low and z_low_pre must never invalidate vig/vig_pre across stages."""
    _install_vig(tmp_path, monkeypatch)
    folder = tmp_path / 'ZLOW_BOTH'
    folder.mkdir()
    plans = {k: None for k in ('gap2', 'gap3', 'gap2_pre', 'gap3_pre')}
    reader = {'input': {}, 'units': {'x_unit': 'mm', 'y_unit': 'mm', 'z_unit': 'mm'}, 'large_file': {'auto_sample': False, 'mode': 'full'}}
    config = {
        'electrodes': {'mid': {'mode': 'fixed', 'value_um': 150.0}, 'low': {'mode': 'fixed', 'value_um': 150.0}, 'up': {'mode': 'file'}},
        'calculation': {'tolerance_mm': 0.01},
    }
    selected = {
        'two': _write_tilted_csv(folder / '束区_2层.csv', 0.48, sx=0.002),
        'three': _write_tilted_csv(folder / '束区_3层.csv', 0.67, sx=0.004),
        'up': _write_tilted_csv(folder / '束区_up.csv', 0.15),
        'z_low': _write_tilted_csv(folder / '束区_z_low.csv', 0.002, sx=0.0005),
        'four': _write_tilted_csv(folder / '束区_4层.csv', 0.85, sx=0.005),
        'sheet4': _write_tilted_csv(folder / '束区_MSD.csv', 0.12, sx=0.001),
        'two_pre': _write_tilted_csv(folder / '束区外_2层.csv', 0.48, sx=0.001),
        'three_pre': _write_tilted_csv(folder / '束区外_3层.csv', 0.67, sx=0.003),
        'up_pre': _write_tilted_csv(folder / '束区外_up.csv', 0.15),
        'z_low_pre': _write_tilted_csv(folder / '束区外_z_low.csv', 0.003, sy=0.0004),
    }

    # Execute gap3 -> vig -> gap4 -> gap3_pre -> vig_pre with stage-only selections (the exact Bug 1 pattern!)
    checkpoint(folder, {k: selected[k] for k in ('three', 'two', 'up')}, plans, reader, config, 'gap3', lambda *a: None, Event())
    checkpoint(folder, {'three': None, 'two': None, 'up': None, 'z_low': selected['z_low']}, plans, reader, config, 'vig', lambda *a: None, Event())
    checkpoint(folder, {'four': selected['four'], 'three': None, 'sheet4': selected['sheet4']}, plans, reader, config, 'gap4', lambda *a: None, Event())
    checkpoint(folder, {k: selected[k] for k in ('three_pre', 'two_pre', 'up_pre')}, plans, reader, config, 'gap3_pre', lambda *a: None, Event())
    checkpoint(folder, {'three_pre': None, 'two_pre': None, 'up_pre': None, 'z_low_pre': selected['z_low_pre']}, plans, reader, config, 'vig_pre', lambda *a: None, Event())

    target = group_path(folder)
    state = read_state(target)
    for stage_name in ('gap3', 'vig', 'gap4', 'gap3_pre', 'vig_pre'):
        assert stage_name in state['done'], f'{stage_name} was unexpectedly invalidated!'
    assert state['done']['vig']['z_low_role_used'] is True
    assert state['done']['vig_pre']['z_low_role_used'] is True
    history_dir = target.parent / '历史版本'
    assert not history_dir.exists() or list(history_dir.glob('*.zip')) == []


def test_run_material_once_forwards_role_recipes_registration_mode_and_z_low(tmp_path, monkeypatch):
    """Bug 2 + Optimization 4/6 regression: run_material_once forwards role_recipes, registration_mode, z_low and batches."""
    _install_vig(tmp_path, monkeypatch)
    app = QApplication.instance() or QApplication([])
    w = SurfaceAnalyzerPro(settings=QSettings(str(tmp_path / 's.ini'), QSettings.Format.IniFormat))
    try:
        zlow_recipe = w._current_recipe_dict()
        zlow_recipe['column_mapping'] = {'x_col': 'X (mm)', 'y_col': 'Y (mm)', 'z_col': 'Z (mm)'}
    finally:
        w.close()
        app.processEvents()

    folder = tmp_path / 'BATCH_ZLOW'
    folder.mkdir()
    _write_tilted_csv(folder / '束区_mid.csv', 0.15)
    _write_tilted_csv(folder / '束区_low.csv', 0.15)
    _write_tilted_csv(folder / '束区_2层.csv', 0.48, sx=0.002)
    _write_tilted_csv(folder / '束区_3层.csv', 0.67, sx=0.004)
    _write_tilted_csv(folder / '束区_up.csv', 0.15)
    zlow_path, _ = _write_tilted_csv(folder / '束区_z_low.csv', 0.002, sx=0.0005)
    _write_tilted_csv(folder / '束区_4层.csv', 0.85, sx=0.005)
    _write_tilted_csv(folder / '束区_MSD.csv', 0.12, sx=0.001)

    config = {
        'electrodes': {'mid': {'mode': 'fixed', 'value_um': 150.0}, 'low': {'mode': 'fixed', 'value_um': 150.0}, 'up': {'mode': 'file'}},
        'calculation': {'tolerance_mm': 0.01},
    }
    res = run_material_once(
        folder,
        vig_config=config,
        gap_tolerance_mm=0.01,
        role_recipes={'z_low': zlow_recipe},
        registration_mode='auto',
    )
    assert res['status'] == 'ok', f"unexpected failures: {res['failed']}"
    assert set(res['done']) >= {'gap2', 'gap3', 'vig', 'gap4'}
    state = read_state(group_path(folder))
    assert state['done']['gap3']['registration_mode'] == 'auto'
    assert state['done']['vig']['z_low_role_used'] is True
    assert state['done']['vig']['vig_summary']['z_low_source'] == 'slot'
    # Verify streaming SHA-256 matches standard sha256_file
    from surface_analyzer.workers import sha256_file
    assert state['sources']['z_low']['sha256'] == sha256_file(zlow_path)


def test_stage_progress_live_checklist_updates():
    from surface_analyzer.vig_automation_dialog import StageProgress
    app = QApplication.instance() or QApplication([])
    dlg = StageProgress(
        None,
        'M01 · 批量执行 2 个阶段',
        lambda: None,
        steps=[('gap2', '两层膜厚·束区内', 'running'), ('gap3', '三层膜厚·束区内', 'pending')],
        summary_header='当前物料：M01',
    )
    try:
        assert dlg.step_list.count() == 2
        assert '▶ 执行中' in dlg.step_list.item(0).text()
        dlg.report(40, '__STAGE__:gap2:done:两层膜厚·束区内 计算完成')
        dlg.report(45, '__STAGE__:gap3:running:正在计算 三层膜厚·束区内')
        assert '✓ 已完成' in dlg.step_list.item(0).text()
        assert '▶ 执行中' in dlg.step_list.item(1).text()
        assert '__STAGE__' not in dlg.log.toPlainText()
        assert '已完成 1 / 2 步' in dlg.step_summary.text()
    finally:
        dlg.close()
        app.processEvents()




def test_z_report_update_only_affects_image_stages():
    from surface_analyzer.vig_automation import reports_current
    state = dict(reports_included=True, source_report_version=4, done={'gap3_pre': {}})
    assert reports_current(state)
    state['done'] = {'vig_pre': {'vig_config': {}, 'vig_summary': {'rx_urad': 2.}}}
    assert not reports_current(state)
    assert 'vig_pre' in changed_stages(state, set(), {}, .001, {}, False, {})
    state['source_report_version'] = 5
    assert reports_current(state)
    assert not changed_stages(state, set(), {}, .001, {}, False, {})
