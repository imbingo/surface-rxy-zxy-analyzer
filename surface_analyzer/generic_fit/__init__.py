"""Built-in generic three-dimensional feature fitting and alignment."""

import numpy as np

from .engine import fit_center, fit_plane


def create_module(host):
    # Published V5.0.8 ignores unfamiliar manifest fields.
    if 'xyz_selection_v1' not in getattr(host, 'capabilities', ()):
        raise ValueError('主程序缺少 XYZ 点集快照接口，请使用支持 xyz_selection_v1 的版本。')
    from .module import GenericPlaneFitModule

    return GenericPlaneFitModule(host)


def self_check():
    fit = fit_plane([[2, 0, 0], [2, 3, 0], [2, 0, 4]])
    offsets = np.vstack((np.eye(3), -np.eye(3)))
    center = np.array([3., -2., 5.])
    sphere = fit_center(center + offsets, 'sphere')
    circle = fit_center(center + offsets[[0, 1, 3, 4]], 'circle')
    sphere_ok = bool(np.allclose(sphere['center_mm'], center) and np.isclose(sphere['radius_mm'], 1))
    circle_ok = bool(np.allclose(circle['center_mm'], center) and np.isclose(circle['radius_mm'], 1))
    removal_ok = _check_feature_removal()
    quality_ok = _check_quality()
    points_ok = _check_coordinate_points()
    return {'ok': points_ok and quality_ok and removal_ok and fit.rx_deg is None and fit.ry_deg == -90.0 and sphere_ok and circle_ok,
            'normal': fit.normal.tolist(), 'sphere_center_ok': sphere_ok, 'circle_center_ok': circle_ok,
            'feature_removal_ok': removal_ok, 'feature_coloring_ok': removal_ok, 'frame_library_ok': removal_ok,
            'fit_quality_ok': quality_ok, 'coordinate_points_ok': points_ok}

def _check_feature_removal():
    """Exercise the feature deletion shortcut in the installed host's Qt runtime."""
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from PyQt6.QtWidgets import QApplication, QWidget
    from .alignment import Feature
    from .module import GenericPlaneFitModule
    from .multisurface import prepare

    class RemovalCheckHost:
        @staticmethod
        def make_canvas(figure):
            return FigureCanvasQTAgg(figure)

        def fit_input_summary(self):
            return "check", "check · 3 点"

        def register_task_controls(self, controls):
            pass

        def refresh_module_chrome(self):
            pass

        def status(self, text):
            pass

    app = QApplication.instance() or QApplication([])
    sidebar = QWidget()
    module = GenericPlaneFitModule(RemovalCheckHost())
    module.build_sidebar(sidebar)
    panel = module.build_panel()
    try:
        points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        for name in ('A', 'B'):
            feature = Feature('平面', 'check', points.mean(axis=0), np.array([0., 0., 1.]), points)
            module.records[name] = dict(geometry=feature, snapshot={'xyz': points}, surface=prepare(points),
                                        fit=None, scope='当前有效点')
        module.refresh(select='A')
        module.table.selectAll()
        module.view.setCurrentText('多面形貌')
        module.layers.canvas.draw()
        if len(module.layers.items) != 2 or len(module.layers.ax.collections) != 2:
            raise ValueError('多面形貌叠加异常。')
        layers = module.layers
        if layers.color.currentText() != '坐标高度' or layers.height_mode.currentIndex() != 0:
            raise ValueError('多面形貌默认高度口径异常。')
        layers.color.setCurrentIndex(0)
        layers.scope.setCurrentIndex(1)
        layers.scale.set_config(dict(mode='custom', min=-2., max=2., cmap='viridis'), emit=True)
        layers.canvas.draw()
        if not np.allclose(layers.fig.axes[-1].get_ylim(), (-2., 2.)):
            raise ValueError('独立色标范围异常。')
        layers.layer.setCurrentIndex(1)
        if layers.scale.config()['mode'] != 'auto':
            raise ValueError('图层之间的色标设置未隔离。')
        layers.layer.setCurrentIndex(0)
        layers.color.setCurrentIndex(2)
        if layers.scale.config()['mode'] != 'auto':
            raise ValueError('高度与残差色标单位混用。')
        layers.color.setCurrentIndex(0)
        if layers.scale.config()['cmap'] != 'viridis':
            raise ValueError('图层色图恢复异常。')
        layers.scope.setCurrentIndex(0)
        for view, height in ((5, 0), (6, 1), (3, 2), (4, 0)):
            layers.section.setCurrentIndex(view)
            layers.height_mode.setCurrentIndex(height)
            layers.canvas.draw()
            if len(layers.fig.axes[1].collections) != 2:
                raise ValueError('多面形貌投影图层丢失。')
        module.view.setCurrentIndex(0)
        module.table.selectRow(0)
        module.sources[0].setCurrentText('A')
        module.origin.setCurrentText('A')
        module.build_frame()
        first_frame=module.frame['name']
        module.frame_name.setText('另一个坐标系')
        module.build_frame()
        module.frame_picker.activated.emit(module.frame_picker.findData(first_frame))
        if module.frame['name']!=first_frame or len(module.frames)!=2:
            raise ValueError('坐标系保存与切换失败。')
        module.table.selectRow(0)
        for mode in (1, 2, 0, 2):
            module.color_mode.setCurrentIndex(mode)
            app.processEvents()
            if len(module.figure.axes) != 3:
                raise ValueError('着色切换后绘图区域数量异常。')
        if module.colorbar is None:
            raise ValueError('拟合残差色标未显示。')
        module.delete_key.activated.emit()
        app.processEvents()
        if set(module.records) != {'B'} or not module.frame or module.frame['name'] != first_frame:
            raise ValueError('删除建系引用特征后状态未正确刷新。')
        module.table.selectRow(0)
        module.delete_key.activated.emit()
        module.table.selectAll()
        module.delete_key.activated.emit()
        app.processEvents()
        if len(module.frames) != 2:
            raise ValueError('删除测点不应清除坐标系快照。')
        for name in list(module.frames):
            module.frame_picker.activated.emit(module.frame_picker.findData(name))
            module.delete_frame()
        return not module.records and not module.frames and module.table.rowCount() == 0 and module.colorbar is None
    finally:
        module.figure.clear()
        panel.close()
        sidebar.close()
        panel.deleteLater()
        sidebar.deleteLater()
        app.processEvents()


def _check_quality():
    from .alignment import measured
    from .quality import evaluate
    t = np.linspace(-5., 5., 30)
    points = np.column_stack((t, .002*np.sin(t), .001*np.cos(t)))
    feature = measured('直线', dict(xyz=points, frame_id='check', import_info={}))
    reference = np.linalg.norm(np.cross(points-feature.point, feature.direction), axis=1)
    quality = evaluate(feature, points, len(points)+1)
    return bool(np.isclose(quality['rms_mm'], np.sqrt(np.mean(reference**2))) and
                np.isclose(quality['pv_mm'], np.ptp(reference)) and
                quality['rejected_count'] == 1)


def _check_coordinate_points():
    from .alignment import Feature, constructed, alignment
    points = [Feature('点', 'check', np.array(p,dtype=float))
              for p in ([0,0,0],[1,0,0],[0,1,0])]
    plane = constructed('三点平面', points)
    line = constructed('两点连线', points[:2])
    return all(np.isclose(np.linalg.det(alignment(plane.direction,line.direction,'+'+a,'+'+b)),1)
               for a,b in [('X','Y'),('Y','Z'),('Z','X')])
