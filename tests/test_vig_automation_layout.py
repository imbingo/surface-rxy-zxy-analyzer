"""Watch-mode UI must keep matching files visible while status text grows."""
import os
import shutil
import time
from pathlib import Path
from unittest.mock import patch
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import pytest
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication, QInputDialog
from surface_analyzer.app import SurfaceAnalyzerPro
from surface_analyzer.vig_automation_dialog import VigAutomationDialog


@pytest.mark.parametrize('size,theme', [((1100,700),'light'),((860,560),'light'),((1100,700),'dark')])
def test_watch_layout_stays_readable_with_waiting_and_conflicting_files(tmp_path,monkeypatch,size,theme):
    local=tmp_path/'local'
    shutil.copytree(Path(__file__).resolve().parents[1]/'extensions/vig-image',local/'SurfaceRxyZxyAnalyzer/module_extensions/vig-image')
    monkeypatch.setenv('LOCALAPPDATA',str(local))
    app=QApplication.instance() or QApplication([])
    w=SurfaceAnalyzerPro(settings=QSettings(str(tmp_path/'settings.ini'),QSettings.Format.IniFormat))
    w.set_theme_preference(theme,persist=False)
    w._workflow_notice=lambda *args:None
    folder=tmp_path/'测量数据'/'A017';folder.mkdir(parents=True)
    for name in ['mid束区.csv','low束区.csv','up束区_初测.csv','up束区_复测.csv','mid非束区.csv','low非束区.csv']:
        (folder/name).write_text('X(mm),Y(mm),Z(mm)\n0,0,.1\n1,0,.1\n0,1,.1\n',encoding='utf-8')
    d=VigAutomationDialog(w)
    def wait_scan():
        deadline=time.monotonic()+5.0
        while time.monotonic()<deadline:
            app.processEvents()
            if d._scan_thread is None and not d._scan_retaining_threads:
                return
            time.sleep(0.01)
        app.processEvents()
    def shot(name):
        if target:=os.environ.get('VIG_LAYOUT_SCREENSHOTS'):
            out=Path(target);out.mkdir(parents=True,exist_ok=True)
            app.processEvents();assert d.grab().save(str(out/name))
    try:
        d.root.setText(str(folder.parent));d.code.setText('A017')
        d.watch_mode.setChecked(True)
        d.resize(*size);d.show();app.processEvents()
        before=d.size();table_height=d.table.height()
        d.sections.setCurrentIndex(1)
        d.start.click();wait_scan();d.scan();wait_scan()
        assert d.timer.isActive() and not d.busy
        assert d.sections.currentIndex()==0
        assert d.size()==before
        assert d.table.height()==table_height and d.table.height()>=230
        assert d.root.isReadOnly() and d.root.isEnabled()
        assert d.start.isVisible() and d.start.mapTo(d,d.start.rect().bottomRight()).y()<d.height()
        assert d.table.rowCount()==16 and '待确认' in d.table.item(2,2).text()
        button=d.table.cellWidget(2,1);assert button is not None and button.isVisible()
        assert 'up束区_复测.csv' in button.toolTip()
        assert d.progress.isReadOnly() and '等待文件' in d.progress.text()
        shot(f'05-scanning-{size[0]}-{theme}.png')
        with patch.object(QInputDialog,'getItem',return_value=('up束区_复测.csv',True)):
            button.click();wait_scan()
        assert d.table.item(2,1).text()=='up束区_复测.csv'
        assert d.table.item(2,1).toolTip()=='up束区_复测.csv'
        d.progress.setText('\n'.join('很长的阶段进度与缺失文件说明 '+str(i) for i in range(100)))
        d.notice.setText('等待文件与输出路径：'+'很长的目录/'*300)
        app.processEvents()
        assert d.size()==before and d.table.height()==table_height
        d.progress.verticalScrollBar().setValue(45)
        value=d.progress.verticalScrollBar().value()
        d.progress.setText(d.progress.text())
        assert d.progress.verticalScrollBar().value()==value
        d.sections.setCurrentIndex(1);app.processEvents()
        assert d.zero_xy.isVisible() and not d.zero_xy.isEnabled()
        shot(f'06-settings-{size[0]}-{theme}.png')
        d.start.click();assert not d.timer.isActive()
        assert not d.root.isReadOnly() and d.zero_xy.isEnabled()
    finally:
        d.stop();wait_scan();d.close();w.close();d.deleteLater();w.deleteLater();app.processEvents()
