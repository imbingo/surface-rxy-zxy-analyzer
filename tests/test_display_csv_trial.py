import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from threading import Event
import numpy as np
import pytest
from surface_analyzer.optical_overlay import load_external_image
from surface_analyzer.generic_fit.multisurface import prepare, sample_colors, marker_area

@pytest.mark.parametrize('encoding,sep',[('utf-8-sig',','),('gb18030','\t'),('utf-8',';')])
def test_csv_headers_and_shape(tmp_path,encoding,sep):
    path=tmp_path/'灰度.CSV'
    path.write_text('仪器灰度输出\n说明\n'+sep.join(['0','10','20'])+'\n'+sep.join(['30','40','50'])+'\n',encoding=encoding)
    a,shape=load_external_image(path)
    assert shape==(3,2) and a.shape==(2,3)
    assert a[0,0]<a[1,2]
    assert not a.flags.writeable

def test_csv_bad_rows_and_cancel(tmp_path):
    path=tmp_path/'bad.csv';path.write_text('1,2,3\n4,5\n')
    with pytest.raises(ValueError,match='列'):load_external_image(path)
    path.write_text('1,2\n3,4\n')
    stop=Event();stop.set()
    with pytest.raises(Exception):load_external_image(path,cancel_event=stop)

def test_projection_colors_and_sparse_size():
    x,y=np.meshgrid(np.arange(8.),np.arange(8.))
    points=np.c_[x.ravel(),y.ravel(),(.01*x+.03*y+.001*x*y).ravel()]
    before=points.copy();surface=prepare(points)
    actual=surface['preview']
    expected=(actual[:,2]-surface['center'][2]-(actual[:,:2]-surface['center'][:2])@surface['slope'])*1000
    np.testing.assert_allclose(sample_colors(surface,.5,0),expected)
    np.testing.assert_allclose(sample_colors(surface,.5,2),actual[:,2]+.5)
    assert marker_area(10)>marker_area(10000)
    assert marker_area(10000,17)==17
    np.testing.assert_array_equal(points,before)


def test_actual_multisurface_projection_colors(tmp_path):
    from types import SimpleNamespace
    from PyQt6.QtWidgets import QApplication, QComboBox, QDoubleSpinBox
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from surface_analyzer.generic_fit.multisurface import MultiSurface
    app=QApplication.instance() or QApplication([])
    from matplotlib import rcParams
    rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans']
    panel=MultiSurface(SimpleNamespace(make_canvas=FigureCanvasQTAgg),QComboBox,QDoubleSpinBox)
    x,y=np.meshgrid(np.arange(6.),np.arange(5.))
    pts=np.c_[x.ravel(),y.ravel(),(.01*x+.02*y+.001*x*y).ravel()]
    surface=prepare(pts)
    panel.bind({'A':dict(snapshot=dict(xyz=pts),geometry=SimpleNamespace(kind='平面'),surface=surface)},['A'])
    panel.section.setCurrentIndex(6)
    panel.color.setCurrentIndex(2)
    panel.canvas.draw()
    from matplotlib.collections import PathCollection
    panels=[ax for ax in panel.fig.axes if ax is not panel.ax and ax.collections and isinstance(ax.collections[0],PathCollection)]
    assert len(panels)>=3
    for ax in panels:
        scatter=ax.collections[0]
        assert len(scatter.get_facecolors())==len(pts)
        assert np.unique(scatter.get_facecolors(),axis=0).shape[0]>1
    panel.point_size.setValue(25)
    panel.draw()
    panel.canvas.draw()
    for ax in panel.fig.axes:
        if ax is not panel.ax and ax.collections and isinstance(ax.collections[0],PathCollection):
            assert ax.collections[0].get_sizes()[0]==25
    from pathlib import Path
    Path('.qa').mkdir(exist_ok=True)
    panel.fig.savefig('.qa/csv-projection-trial.png',dpi=120)
    panel.close()
