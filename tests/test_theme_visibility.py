"""Real control rendering and model contrast across light/dark theme switches."""
import os
from pathlib import Path
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import numpy as np
import pandas as pd
import pytest
from PyQt6.QtCore import Qt,QPoint
from PyQt6.QtGui import QColor,QPalette
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (QApplication,QCheckBox,QDialog,QVBoxLayout,QTableWidget,
    QTableWidgetItem,QStyle,QStyleOptionViewItem,QRadioButton)
from surface_analyzer import theme
from surface_analyzer.data_preview_dialog import PreviewModel
from surface_analyzer.worksheet import Worksheet
from surface_analyzer.worksheet_widgets import WorksheetModel,FormulaEdit,reference_color


def contrast(a,b):
    def lum(c):
        v=[c.redF(),c.greenF(),c.blueF()]
        v=[x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4 for x in v]
        return sum(x*w for x,w in zip(v,(.2126,.7152,.0722)))
    x,y=sorted([lum(a),lum(b)])
    return (y+.05)/(x+.05)


@pytest.fixture
def controls():
    app=QApplication.instance() or QApplication([])
    manager=theme.manager(app)
    d=QDialog();layout=QVBoxLayout(d)
    check=QCheckBox('Selected / unchecked');layout.addWidget(check)
    partial=QCheckBox('Partial');partial.setTristate(True);partial.setCheckState(Qt.CheckState.PartiallyChecked);layout.addWidget(partial)
    disabled=QCheckBox('Disabled selected');disabled.setChecked(True);disabled.setEnabled(False);layout.addWidget(disabled)
    radio=QRadioButton('Radio selected');radio.setChecked(True);layout.addWidget(radio)
    table=QTableWidget(1,1);table.setHorizontalHeaderLabels(['Run'])
    item=QTableWidgetItem('A017');item.setFlags(Qt.ItemFlag.ItemIsEnabled|Qt.ItemFlag.ItemIsSelectable|Qt.ItemFlag.ItemIsUserCheckable);item.setCheckState(Qt.CheckState.Checked);table.setItem(0,0,item);layout.addWidget(table)
    d.resize(420,320);d.show();app.processEvents()
    yield app,manager,d,check,table
    manager.set_preference('light');d.close();d.deleteLater();app.processEvents()


def test_check_marks_are_visible_and_interactive_after_theme_round_trip(controls):
    app,manager,d,check,table=controls
    for mode in ('light','dark','light'):
        manager.set_preference(mode);app.processEvents()
        check.setChecked(False);before=check.grab().toImage()
        QTest.mouseClick(check,Qt.MouseButton.LeftButton,pos=QPoint(8,check.height()//2))
        assert check.isChecked()
        after=check.grab().toImage()
        changed=sum(before.pixel(x,y)!=after.pixel(x,y) for x in range(16) for y in range(after.height()))
        assert changed>35 # the drawn check area changes, not just a focus outline
        table.setCurrentCell(0,0);table.setFocus();app.processEvents()
        QTest.keyClick(table,Qt.Key.Key_Space)
        assert table.item(0,0).checkState()==Qt.CheckState.Unchecked
        QTest.keyClick(table,Qt.Key.Key_Space)
        assert table.item(0,0).checkState()==Qt.CheckState.Checked
        # Check pixels in the actual selected cell contain both the mark and its fill.
        option=QStyleOptionViewItem();option.initFrom(table);option.rect=table.visualItemRect(table.item(0,0));option.features=QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator;option.checkState=Qt.CheckState.Checked
        rect=table.style().subElementRect(QStyle.SubElement.SE_ItemViewItemCheckIndicator,option,table)
        image=table.viewport().grab().toImage()
        scale=image.devicePixelRatio()
        colors=[image.pixelColor(x,y)
                for x in range(round((rect.left()+3)*scale),round((rect.right()-2)*scale))
                for y in range(round((rect.top()+3)*scale),round((rect.bottom()-2)*scale))]
        assert max(contrast(a,b) for a in colors for b in colors)>4.5
        if out:=os.environ.get('THEME_QA_SCREENSHOTS'):
            root=Path(out);root.mkdir(exist_ok=True,parents=True);assert d.grab().save(str(root/f'controls-{mode}.png'))


def test_light_palette_resets_dark_operating_system_indicator_roles():
    poisoned=theme.dark_palette(QPalette())
    light=theme.light_palette(poisoned)
    for group in (QPalette.ColorGroup.Active,QPalette.ColorGroup.Inactive):
        assert contrast(light.color(group,QPalette.ColorRole.Text),light.color(group,QPalette.ColorRole.Base))>4.5
        assert light.color(group,QPalette.ColorRole.Light).lightness()>220
        assert contrast(light.color(group,QPalette.ColorRole.Dark),light.color(group,QPalette.ColorRole.Base))>3


def test_preview_and_worksheet_remain_readable_when_open_during_switch(controls):
    app,manager,d,_,_=controls
    frame=pd.DataFrame({'X':[1.,2.],'Y':[3.,4.]})
    preview=PreviewModel(frame,roles={'X':'X'},dependencies={'Y'})
    sheet=Worksheet(frame,None,[])
    model=WorksheetModel(sheet,np.arange(2),pd.Series(['参与计算']*2),{'X':'X'})
    editor=FormulaEdit();editor.setText('=A1+B1')
    for mode in ('dark','light','dark','light'):
        manager.set_preference(mode);app.processEvents()
        palette=app.palette()
        bg=model.data(model.index(0,0),Qt.ItemDataRole.BackgroundRole)
        assert contrast(palette.color(QPalette.ColorRole.Text),bg)>4.5
        if mode == 'dark':
            assert contrast(palette.color(QPalette.ColorRole.Highlight),bg)>1.5
        bg=preview.data(preview.index(0,0),Qt.ItemDataRole.BackgroundRole)
        assert contrast(palette.color(QPalette.ColorRole.Text),bg)>4.5
        fg=preview.data(preview.index(0,1),Qt.ItemDataRole.ForegroundRole)
        assert contrast(fg,palette.color(QPalette.ColorRole.Base))>4.5
        formats=editor.document().firstBlock().layout().formats()
        assert formats and formats[0].format.foreground().color()==reference_color(0)
        assert all(contrast(f.format.foreground().color(),palette.color(QPalette.ColorRole.Base))>=3 for f in formats)
    editor.deleteLater()
