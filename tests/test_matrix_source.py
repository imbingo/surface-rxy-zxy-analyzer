import numpy as np
import pandas as pd
import pytest
from surface_analyzer.mixins.data_io import DataIOMixin
from surface_analyzer.matrix_source import ordinary
from surface_analyzer.format_extensions import ReadContext
from surface_analyzer.analysis_core import AnalysisCore
from surface_analyzer.native_plane import NativeMatrixSource

def test_origin_and_units():
    for dx,dy,scale in [(.005,-.007,.001),(.1,.1,1.),(.001,.002,1e-6)]:
        raw=np.random.default_rng(84).normal(size=(78,55))*1e-3
        raw[:,0]=np.nan
        raw[0,2]=0.
        m=NativeMatrixSource(raw,dx,dy,origin=(520.,-70.),scale=scale)
        df=m.expand()
        metrics=m.measure([],None,lambda *_:None)
        ref=AnalysisCore.compute_plane_metrics(df.X,df.Y,df.Z)
        for key in ('mean_z','rms','rx','ry','pv','ttv','std3','coeffs'):
            np.testing.assert_allclose(metrics[key],ref[key],atol=1e-9,rtol=0)
        assert len(df)==78*54
        assert m.measure([], (519,528,-80,-60),lambda *_:None)['n']==len(df)

def test_csv_excel(tmp_path):
    from surface_analyzer.app import SurfaceAnalyzerPro
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QApplication
    app=QApplication.instance() or QApplication([])
    host=SurfaceAnalyzerPro(settings=QSettings(str(tmp_path/'a.ini'),QSettings.Format.IniFormat))
    host.input_layout_mode='height_matrix'
    host.pitch_source='manual'
    host.height_matrix_pitch_x_um=10
    host.height_matrix_pitch_y_um=20
    host.height_matrix_z_unit='µm'
    path=tmp_path/'a.csv'
    path.write_text('NaN,0,1,2,3\nNaN,2,3,4,5\nNaN,3,4,5,6\nNaN,4,5,6,7\n')
    frame=host._read_table(path)
    assert host.import_info['source_grid']['shape']==[4,5]
    assert frame.X.min()==pytest.approx(.01) and frame.Z.min()==0.
    assert frame.Y.iloc[0]==pytest.approx(.06)
    path.write_text('Y/X(mm),5,6,7\n10,0,1,2\n12,1,2,3\n14,3,4,5\n16,4,5,6\n')
    frame=host._read_table(path)
    assert frame.X.min()==5 and frame.Y.max()==16
    raw=pd.DataFrame([[1,2,3],[5,6,7],[10,11,12],[15,16,17]])
    frame=host._read_excel_height_matrix(path,raw)
    assert frame.Y.iloc[0]==pytest.approx(.06)
    host.close()

def test_datx_nonzero_origin(tmp_path):
    import h5py
    from surface_analyzer.matrix_source import instrument
    from surface_analyzer.readers import datx
    path=tmp_path/'test.datx'
    with h5py.File(path,'w') as f:
        d=f.create_dataset('Data/Surface/1',data=np.arange(20,dtype=float).reshape(4,5))
        d.attrs['Coordinates']=np.array([(10,20,5,4)],dtype=[(key,'i4') for key in ('RowStart','ColumnStart','Width','Height')])
        d.attrs['Unit']='Microns'
        d.attrs['No Data']=19.
        f.create_group('Attributes').attrs['Data Context.Lateral Resolution']=np.array(
            [((b'Meters',),1e-5)],dtype=[('Converter',[('BaseUnit','S6')]),('Value','f8')])
    reader=DataIOMixin()
    reader.matrix_mode='auto'
    reader.import_info={}
    df=instrument(reader,path,'fizeau_datx',datx,ReadContext())
    assert reader.import_info['format_extension_layer'] == '1'
    with h5py.File(path, 'a') as f:
        f.create_dataset('Data/Surface/2', data=np.zeros((4,5)))
    selected = datx.read(path, ReadContext(layer_id='1'))
    assert selected['layer_id'] == '1' and selected['z'][0,1] == pytest.approx(.001)
    assert df.X.min()==pytest.approx(.2) and df.Y.min()==pytest.approx(.1)
    assert len(df)==19 and df.Z.max()==pytest.approx(.018)

def test_calibrated_sources_equivalent(tmp_path,monkeypatch):
    from surface_analyzer import matrix_source
    from surface_analyzer.readers import fizeau_asc,plux
    import zipfile
    reader=DataIOMixin()
    reader.matrix_mode='auto'
    reader.import_info={}
    z=np.arange(20,dtype='<f4').reshape(4,5)
    z[2,1]=40
    asc=tmp_path/'face.asc'
    header=['Zygo ASCII Data File - Format 2','0 3 0 0 "date"','0 0 0 0 0 0','2 3 5 4','""','""','""',
        '0 0.5 6.328e-7 0 1 0 0.0001 0','10 8']+['0 0 0 0']*5
    asc.write_text('\n'.join(header)+'\n#\n#\n'+' '.join(map(str,z.astype(int).ravel()))+'\n#\n')
    p=tmp_path/'face.plux'
    with zipfile.ZipFile(p,'w') as f:
        f.writestr('index.xml','<ROOT><GENERAL><IMAGE_SIZE_X>5</IMAGE_SIZE_X><IMAGE_SIZE_Y>4</IMAGE_SIZE_Y><FOV_X>5</FOV_X><FOV_Y>6</FOV_Y></GENERAL><LAYER_0><FILENAME_Z>z.raw</FILENAME_Z></LAYER_0></ROOT>')
        f.writestr('z.raw',z.tobytes())
    monkeypatch.setattr(matrix_source,'MAX_EXPAND',10)
    for path,kind,module in [(asc,'fizeau_asc',fizeau_asc),(p,'sensofar_plux',plux)]:
        source=matrix_source.instrument(reader,path,kind,module,ReadContext())
        assert isinstance(source,NativeMatrixSource)
        compact=source.measure([],None,lambda *_:None)
        df=source.expand()
        expanded=AnalysisCore.compute_plane_metrics(df.X,df.Y,df.Z)
        for key in ('pv','rms','ttv','rx','ry','std3','mean_z','coeffs'):
            np.testing.assert_allclose(compact[key],expanded[key],atol=1e-9,rtol=0)
        assert compact['peaks']['Zmax'][3:]==(2,1)

def test_low_memory_does_not_sample(monkeypatch):
    from surface_analyzer.readers import plux
    monkeypatch.setattr(plux,'available_memory',lambda:1024)
    with pytest.raises(ValueError,match='预算'):
        plux.check_budget(10952,10954,10952*10954,4)


def test_axis_boundaries_and_readonly(tmp_path):
    from surface_analyzer.app import SurfaceAnalyzerPro
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QApplication
    app=QApplication.instance() or QApplication([])
    w=SurfaceAnalyzerPro(settings=QSettings(str(tmp_path/'b.ini'),QSettings.Format.IniFormat))
    w.input_layout_mode='height_matrix'
    w.pitch_source='manual'
    w.height_matrix_z_unit='µm'
    v=np.array([[0., -1000.]])
    v.flags.writeable=False
    fixed=w._mask_matrix_missing_values(v)
    assert fixed[0,0]==0 and np.isnan(fixed[0,1]) and v[0,1]==-1000
    path=tmp_path/'matrix.csv'
    path.write_text('Pitch X(um),10\n4,0,2,4,9\n6,2,3,4,5\n8,3,4,5,6\n10,4,5,6,7\n')
    assert len(w._read_table(path))==20
    path.write_text('Y/X(mm),5,6,7,\n10,0,1,2,\n12,1,2,3,\n14,3,4,5,\n16,4,5,6,\n\n')
    df=w._read_table(path)
    assert len(df)==12 and df.X.min()==5 and df.Y.max()==16
    assert df.Z.max()==6 and w.import_info['matrix_z_unit']=='µm'
    assert w.load_path(path)
    assert w.df_raw.Z.max()==pytest.approx(.006)
    for manual,corner in [(False,'Y/X(mm)'),(True,'')]:
        w.matrix_axes=manual
        raw=pd.DataFrame([['Pitch X','10 um',None,None],[corner,2,4,6],
                          [10,'--',1,2],[11,3,0,''],[12,4,5,6]])
        frame=w._read_excel_height_matrix(path,raw)
        assert len(frame)==7 and frame.Z.min()==0
        assert frame.X.min()==2 and frame.Y.max()==12
    w.close()
