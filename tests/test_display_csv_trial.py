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
