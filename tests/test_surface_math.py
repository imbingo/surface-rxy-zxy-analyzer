import numpy as np
import pytest
from surface_analyzer.generic_fit.surface_math import combine,match_exact
from test_generic_feature_workspace import workspace, add_points, wait, select


def surface(step):
    x,y=np.mgrid[-2:2.01:step,-2:2.01:step].reshape(2,-1)
    return np.c_[x,y,1+.01*x+.02*y]


def test_results_ui(workspace,tmp_path,monkeypatch):
    from PyQt6.QtWidgets import QDialog
    app,window,m=workspace
    for name,step in [('A',.5),('B',.25),('C',1)]:
        add_points(app,window,m,tmp_path,name,surface(step),'测点集')
    m.workflow.setCurrentIndex(2)
    from PyQt6.QtWidgets import QCheckBox
    def confirm(dialog):
        for b in dialog.findChildren(QCheckBox):
            b.setChecked(True)
        return 1
    monkeypatch.setattr(QDialog,'exec',confirm)
    for names,button in [(['A','B'],m.math_button),(['A','B','C'],m.math_button)]:
        select(m,names)
        assert button.isEnabled()
        button.click()
        wait(app,window)
        rec=m.records[m.selected()[0]]
        assert 'operation' in rec,m.note.text()
        assert rec['operation']['sources']==names
    m.preview.click()
    wait(app,window)
    assert len(window.df_raw)==25


def test_unique_match_only():
    a=surface(.5)
    b=surface(1)[::-1].copy()
    b[:,2]+=.1
    b=np.vstack([b,b[0]])
    result,ids,total=combine([a,b],'A − B')
    assert len(ids)==24 and total==0
    np.testing.assert_allclose(result[:,2],-.1)
    assert (match_exact(a,b)<0).sum()==57
    with pytest.raises(ValueError,match='XY'):
        combine([a,b+[.001,0,0]],'A − B')
