"""VIG source matching: literal AND terms without weakening role exclusions."""
import pytest
from surface_analyzer.vig_automation import matches_role,keyword_terms,candidates


@pytest.mark.parametrize('name,role,query,expected',[
    ('0050-mid束区孔位测试','mid','mid束区',True),
    ('0050-mid_束区孔位测试','mid','mid束区',False),
    ('0050-MID_孔位_束区测试','mid','mid 束区',True),
    ('束区_0050_mid孔位','mid','mid 束区',True),
    ('0050-mid_孔位测试','mid','mid 束区',False),
    ('0050-up_束区孔位测试','mid','mid 束区',False),
    ('0050-mid_束区孔位测试','mid','  MID\t束区\u3000mid ',True),
    ('0050-mid_非束区测试','mid','mid 束区',False),
    ('0050-mid_束区外测试','mid','mid 束区',False),
    ('0050-mid_束区固化前','mid','mid 束区',False),
    ('0050-mid_非束区固化前','mid_pre','mid 非束区',True),
    ('0050-mid_非束区固化后','mid_pre','mid 非束区',False),
    ('0050-mid_束区','mid','mid*束区',False),
    ('0050-mid*束区','mid','mid*束区',True),
    ('0050-mid束区','mid','   ',False),
])
def test_matching(name,role,query,expected):
    assert matches_role(name,role,query) is expected


def test_equivalent_combinations_have_same_identity():
    assert keyword_terms(' MID   束区 mid ')==keyword_terms('束区\u3000mid')
    assert keyword_terms('mid束区')!=keyword_terms('mid 束区')


def test_recursive_scan_uses_all_terms_not_directory_names(tmp_path):
    folder=tmp_path/'mid_束区目录';folder.mkdir()
    for name in ('束区_0050_MID测试.csv','mid_孔位.csv','mid_非束区.csv','mid_束区固化前.csv','up_束区.csv'):
        (folder/name).write_text('X,Y,Z\n0,0,0\n')
    result=candidates(tmp_path,{'mid':'mid 束区','mid_pre':'mid 非束区','up':'up 束区'})
    assert [p.name for p in result['mid']]==['束区_0050_MID测试.csv']
    assert [p.name for p in result['mid_pre']]==['mid_非束区.csv']
    assert [p.name for p in result['up']]==['up_束区.csv']


def test_keyword_dialog_saves_terms_and_rejects_equivalent_roles(tmp_path,monkeypatch):
    import os
    from pathlib import Path
    from PyQt6.QtCore import QSettings,QTimer,QEvent
    from PyQt6.QtWidgets import QApplication,QDialog,QLineEdit,QMessageBox
    from surface_analyzer.app import SurfaceAnalyzerPro
    from surface_analyzer.vig_automation_dialog import VigAutomationDialog
    app=QApplication.instance() or QApplication([])
    w=SurfaceAnalyzerPro(settings=QSettings(str(tmp_path/'settings.ini'),QSettings.Format.IniFormat))
    d=VigAutomationDialog(w)
    def fill(duplicate=False,mode='light'):
        dialog=next(x for x in app.topLevelWidgets() if isinstance(x,QDialog) and x.windowTitle()=='文件名关键词' and x.isVisible())
        fields=dialog.findChildren(QLineEdit)
        fields[0].setText('mid 束区')
        fields[1].setText('束区 MID' if duplicate else 'low 束区')
        if not duplicate and (target:=os.environ.get('VIG_KEYWORD_QA_SCREENSHOTS')):
            root=Path(target);root.mkdir(parents=True,exist_ok=True)
            app.processEvents();assert dialog.grab().save(str(root/f'keywords-{mode}.png'))
        dialog.accept()
    try:
        for mode in ('light','dark'):
            w.set_theme_preference(mode,persist=False)
            QTimer.singleShot(0,lambda mode=mode:fill(mode=mode))
            d.edit_keywords()
            assert d.keywords['mid']=='mid 束区'
            assert d.settings.value('vig_auto/keyword_mid')=='mid 束区'
        before=dict(d.keywords);warnings=[]
        monkeypatch.setattr(QMessageBox,'warning',lambda *args:warnings.append(args[2]))
        QTimer.singleShot(0,lambda:fill(duplicate=True))
        d.edit_keywords()
        assert d.keywords==before and warnings
    finally:
        d.close();d.deleteLater();w.close();w.deleteLater()
        app.sendPostedEvents(None,QEvent.Type.DeferredDelete);app.processEvents()


def test_keyword_dialog_lists_single_layer_recipes_from_library(tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings, QTimer, QEvent
    from PyQt6.QtWidgets import QApplication, QComboBox, QDialog
    from surface_analyzer.app import SurfaceAnalyzerPro
    from surface_analyzer.vig_automation_dialog import VigAutomationDialog

    app = QApplication.instance() or QApplication([])
    w = SurfaceAnalyzerPro(settings=QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat))
    fake_recipe_path = tmp_path / 'fizeau_zlow.json'
    fake_recipe_path.write_text('{}', encoding='utf-8')
    lib = w._recipe_library()
    monkeypatch.setattr(lib, 'entries', lambda: ([{'kind': '单层 Recipe', 'name': '菲索 z_low', 'path': fake_recipe_path}], []))
    d = VigAutomationDialog(w)
    found_items = []

    def inspect_and_select():
        dialog = next(x for x in app.topLevelWidgets() if isinstance(x, QDialog) and x.windowTitle() == '文件名关键词' and x.isVisible())
        combos = dialog.findChildren(QComboBox)
        assert combos, 'Expected per-role recipe QComboBox widgets'
        for idx in range(combos[0].count()):
            found_items.append((combos[0].itemText(idx), combos[0].itemData(idx)))
        idx = combos[0].findData(str(fake_recipe_path))
        assert idx > 0, f'Expected single-layer recipe in dropdown, got {found_items}'
        combos[0].setCurrentIndex(idx)
        dialog.accept()

    try:
        QTimer.singleShot(0, inspect_and_select)
        d.edit_keywords()
        assert d.role_recipe_paths['mid'] == str(fake_recipe_path)
    finally:
        d.close(); d.deleteLater(); w.close(); w.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete); app.processEvents()


def test_open_single_layer_recipe_without_name_and_skip_disabled_role_validation(tmp_path, monkeypatch):
    import json
    from PyQt6.QtCore import QSettings, QEvent
    from PyQt6.QtWidgets import QApplication, QComboBox, QFileDialog
    from surface_analyzer.app import SurfaceAnalyzerPro
    from surface_analyzer.vig_automation_dialog import VigAutomationDialog

    app = QApplication.instance() or QApplication([])
    w = SurfaceAnalyzerPro(settings=QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat))
    d = VigAutomationDialog(w)
    try:
        # 1. Single-layer recipe without top-level 'name' key must NOT crash open_recipe_file
        from PyQt6.QtWidgets import QMessageBox
        warnings = []
        monkeypatch.setattr(QMessageBox, 'warning', lambda *a, **kw: warnings.append(a))
        single = w._current_recipe_dict()
        single['column_mapping'] = {'x_col': 'X', 'y_col': 'Y', 'z_col': 'Z'}
        single.pop('name', None)
        single_path = tmp_path / 'my_fizeau_recipe.json'
        single_path.write_text(json.dumps(single, ensure_ascii=False), encoding='utf-8')
        combo = QComboBox()
        combo.addItem('直接模式', '')
        monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a, **kw: (str(single_path), 'Recipe (*.json)'))
        d.open_recipe_file(combo, angle=True)
        assert not warnings, f'Unexpected warning dialog: {warnings}'
        assert combo.currentData() == str(single_path)
        assert combo.currentText()

        # 2. Unchecked role with stale missing recipe in angle_selectors must NOT block validation
        d.root.setText(str(tmp_path))
        d.code.setText('M001')
        missing_path = str(tmp_path / 'deleted_recipe.json')
        d.angle_selectors['three'].addItem('已删除(失效)', missing_path)
        d.angle_selectors['three'].setCurrentIndex(d.angle_selectors['three'].count() - 1)
        d.enabled_roles['three'] = False
        d._validate_and_load_settings()
        assert 'three' not in d.angle_recipes
    finally:
        d.close(); d.deleteLater(); w.close(); w.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete); app.processEvents()
