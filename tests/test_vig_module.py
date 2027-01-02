from copy import deepcopy
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pandas as pd
from PyQt6.QtCore import QSettings, Qt, QTimer
from PyQt6.QtGui import QPalette
from PyQt6.QtWidgets import QApplication, QFileDialog, QLabel, QMessageBox
from matplotlib.figure import Figure

from surface_analyzer.app import SurfaceAnalyzerPro
from surface_analyzer.judgment import VERDICT_TEXT


class VigExtensionModuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.localdata = Path(self.temp.name) / 'local'
        extension = Path(__file__).parents[1] / 'extensions' / 'vig-image'
        install = (self.localdata / 'SurfaceRxyZxyAnalyzer'
                   / 'module_extensions' / 'vig-image')
        install.parent.mkdir(parents=True)
        shutil.copytree(extension, install)
        self.localdata_patcher = patch.dict(
            os.environ, {'LOCALAPPDATA': str(self.localdata)})
        self.localdata_patcher.start()
        self.settings = QSettings(
            str(Path(self.temp.name) / 'settings.ini'), QSettings.Format.IniFormat)
        self.window = SurfaceAnalyzerPro(settings=self.settings)
        self.module = next(m for m in self.window._extension_modules if m.key=='vig-image')
        self.window._confirm_estimated_metrics = lambda action: True
        self._load_layers()
        self.qt.processEvents()

    def tearDown(self):
        self.window.set_theme_preference('light', persist=False)
        self.window.close()
        self.window.deleteLater()
        self.qt.processEvents()
        self.localdata_patcher.stop()
        self.temp.cleanup()

    def _set_layer(self, name, z_mm):
        window = self.window
        window.current_source_name = name
        window.import_info['source_path'] = str(Path(self.temp.name) / name)
        window.df_raw = pd.DataFrame({
            'X': self.x, 'Y': self.y, 'Z': np.asarray(z_mm, dtype=float),
        })
        window.absolute_raw_df = window.df_raw.copy()
        window.active_idx = np.arange(len(self.x))
        window._analysis_z_full = None
        window._df_version += 1

    def _load_layers(self):
        x, y = np.meshgrid(
            np.array([-4.0, -1.2, 1.7, 5.0]),
            np.array([-3.5, 0.4, 4.1]))
        self.x, self.y = x.ravel(), y.ravel()
        self.vig_up = np.array(
            [40, 52, 40, 64, 52, 40, 76, 64, 52, 40, 76, 64], dtype=float)
        self.vig_low = np.array(
            [180, 160, 180, 196, 160, 180, 214, 196, 160, 180, 214, 196],
            dtype=float)
        self.t_up, self.t_mid, self.t_low = 120.0, 150.0, 80.0
        two = self.vig_low + self.t_mid + self.t_low
        three = self.vig_up + two + self.t_up
        self._set_layer('two.csv', two / 1000.0)
        self.assertTrue(self.module.write_slot('two'))
        self._set_layer('three.csv', three / 1000.0)
        self.assertTrue(self.module.write_slot('three'))
        self.two_record = self.module.slots['two']
        self.three_record = self.module.slots['three']

    def _compute(self):
        package = sys.modules['_surface_module_vig-image']
        return package.engine.compute_vig_image(
            self.two_record, self.three_record,
            {'up': self.t_up, 'mid': self.t_mid, 'low': self.t_low})

    def test_reuse_thickness_inputs_translates_to_two_layer_reference(self):
        module, window = self.module, self.window
        destination=os.environ.get('VIG_REUSE_QA_SCREENSHOTS')
        def capture(widget,name):
            if destination:
                target=Path(destination);target.mkdir(parents=True,exist_ok=True)
                self.qt.processEvents();widget.grab().save(str(target/name))
        if destination:
            from matplotlib import rcParams
            rcParams['font.sans-serif']=['Microsoft YaHei','Noto Sans CJK JP','DejaVu Sans']
            window.resize(1530,960);window.show();window.module_buttons[-1].click();self.qt.processEvents()
        self.assertFalse(module.reuse_registered_inputs())
        self.assertIs(module.slots['two'], self.two_record)

        window.data_stack = deepcopy(self.three_record)
        window.data_base1 = deepcopy(self.two_record)
        window.data_base1.update(x=self.x - .25, y=self.y + .15, offset_x=.25, offset_y=-.15,
                                 registration_mode='auto')
        window.data_base2 = deepcopy(self.two_record)
        window.data_base2.update(name='upper.csv', z=np.full_like(self.x, self.t_up / 1000),
                                 x=self.x + .4, y=self.y - .3, offset_x=-.4, offset_y=.3,
                                 registration_mode='manual')
        from threading import Event
        window.gap_result=window._compute_gap_payload(window.data_stack,window.data_base1,
            window.data_base2,.01,lambda *a:None,Event())
        previous_mid = module.slots['mid']
        previous_result = object()
        module.result = previous_result

        for button, accepted in (('No', False), ('Yes', True)):
            def choose():
                dialog = self.qt.activeModalWidget()
                if button=='Yes':capture(dialog,'reuse-confirmation.png')
                dialog.button(getattr(QMessageBox.StandardButton, button)).click()

            QTimer.singleShot(0, choose)
            self.assertIs(module.reuse_registered_inputs(), accepted)
            if accepted:
                deadline=time.monotonic()+30
                while window._task_thread is not None:
                    self.assertLess(time.monotonic(),deadline)
                    self.qt.processEvents();time.sleep(.005)
                self.qt.processEvents()
            if not accepted:
                self.assertIs(module.result, previous_result)
                self.assertIs(module.slots['three'], self.three_record)

        self.assertIsNone(module.result)
        self.assertIs(module.slots['mid'], previous_mid)
        self.assertFalse(module.btn_save_composite.isEnabled())
        for slot in ('two', 'three', 'up'):
            np.testing.assert_allclose(module.slots[slot]['x'], self.x)
            np.testing.assert_allclose(module.slots[slot]['y'], self.y)
        np.testing.assert_allclose(module.slots['up']['thickness_input']['applied_offset_mm'], [-.4, .3])
        np.testing.assert_allclose(window.data_base2['x'], self.x + .4)
        window.data_base2['z'][:] = 0
        np.testing.assert_allclose(module.slots['up']['z'], self.t_up / 1000)

        config = {'electrodes': {'up': {'mode': 'file'},
                  'mid': {'mode': 'fixed', 'value_um': self.t_mid},
                  'low': {'mode': 'fixed', 'value_um': self.t_low}},
                  'calculation': {'tolerance_mm': .01}}
        payload = module.compute_snapshot(module.slots, config)
        baseline = self._compute()
        self.assertEqual(payload['n_points'], len(self.x))
        np.testing.assert_allclose(payload['image'], baseline['image'])
        self.assertEqual(payload['input_traces']['up']['thickness_input']['registration_mode'], 'manual')
        module._apply_vig_payload(payload)
        self.assertTrue(any('thickness_input' in line for line in module._export_metadata()))
        self.assertIn('膜厚有效点 12',module.hint_label.text())
        self.assertFalse(module.tolerance_spin.isEnabled())
        capture(window,'reuse-result.png')
        window._invalidate_gap_result()
        capture(window,'reuse-invalidated.png')
        self.assertIsNone(module.result)
        with patch('PyQt6.QtWidgets.QMessageBox.warning') as warning:
            self.assertFalse(module.calculate_vig())
        self.assertIn('重新计算',warning.call_args.args[2])

    def test_calculation_confirmation_is_readable_in_both_themes(self):
        def luminance(color):
            channels = (color.redF(), color.greenF(), color.blueF())
            linear = [channel / 12.92 if channel <= .04045
                      else ((channel + .055) / 1.055) ** 2.4 for channel in channels]
            return sum(weight * channel for weight, channel in zip((.2126, .7152, .0722), linear))

        for theme in ('light', 'dark'):
            self.window.set_theme_preference(theme, persist=False)
            observed = []

            def inspect_and_decline():
                dialog = self.qt.activeModalWidget()
                if isinstance(dialog, QMessageBox):
                    body = next((label for label in dialog.findChildren(QLabel)
                                if '开始计算？' in label.text()), None)
                    if body is None:
                        dialog.reject()
                        return
                    foreground = body.palette().color(QPalette.ColorRole.WindowText)
                    background = dialog.palette().color(QPalette.ColorRole.Window)
                    observed.extend((dialog.parentWidget(), body.font().pixelSize(),
                                     sorted((luminance(foreground), luminance(background))),
                                     dialog.textFormat()))
                    dialog.button(QMessageBox.StandardButton.No).click()
                elif dialog is not None:
                    dialog.reject()

            QTimer.singleShot(0, inspect_and_decline)
            self.assertFalse(self.module.calculate_vig())
            parent, size, (low, high), text_format = observed
            self.assertIs(parent, self.module.btn_calculate)
            self.assertGreaterEqual(size, 14)
            self.assertGreaterEqual((high + .05) / (low + .05), 4.5)
            self.assertEqual(text_format, Qt.TextFormat.PlainText)
            self.assertFalse(self.module._task_running)

    def test_navigation_snapshot_defaults_and_result_cards(self):
        self.assertEqual(len(self.window.module_buttons), 5)
        self.window.module_buttons[4].click()
        self.qt.processEvents()
        self.assertEqual(self.window.module_caption.text(), 'VIG 像面分析')
        self.assertEqual(self.window.right_stack.currentIndex(), 4)
        self.assertEqual(self.module.thickness_spins['up'].value(), 150.0)
        self.assertEqual(self.module.tolerance_spin.value(), 0.01)
        self.assertEqual(self.module.clear_buttons['up'].minimumWidth(), 82)
        payload = self._compute()
        self.module._apply_vig_payload(payload)
        self.module.canvas.draw()
        self.assertEqual(payload['n_points'], 12)
        views = [axis for axis in self.module.figure.axes if (axis.get_gid() or '').startswith('result-')]
        self.assertEqual(len(views), 4)
        expected = (float(payload['image'].min()), float(payload['image'].max()))
        for axis in views:
            self.assertEqual(axis.collections[0].get_clim(), expected)
        self.assertEqual(self.module.colorbar.mappable.get_clim(), expected)
        self.assertEqual(self.module.colorbar.ax.get_ylabel(), 'image (µm)')
        self.assertAlmostEqual(
            float(self.module.metric_labels['rx'].text()), payload['plane']['rx'] * 1e6, places=3)
        self.assertAlmostEqual(
            float(self.module.metric_labels['ry'].text()), payload['plane']['ry'] * 1e6, places=3)
        self.assertIn('匹配 12/12', self.module.hint_label.text())
        self.module.host.set_setting('test_key', 'value')
        self.assertEqual(self.settings.value('extensions/vig-image/test_key'), 'value')

    def test_judgment_rx_ry_only_csv_origin_and_white_report_export(self):
        payload = self._compute()
        self.module._apply_vig_payload(payload)
        self.window.set_judgment_spec({'rx': 1e-9, 'ry': 1e-9, 'pv': 0.0, 'ttv': 0.0})
        result = self.module.host.current_judgment(
            self.module.key, {'rx': payload['plane']['rx'] * 1e6,
                              'ry': payload['plane']['ry'] * 1e6})
        self.assertEqual(result['verdict'], 'fail')
        self.assertEqual({item['key'] for item in result['items']}, {'rx', 'ry'})
        self.window.set_judgment_spec({'rx': 1e9, 'ry': 1e9, 'pv': 0.0})
        self.assertEqual(self.module.host.current_judgment(
            self.module.key, {'rx': 0.0, 'ry': 0.0})['verdict'], 'pass')
        self.window._set_export_origin_zero_active_points(True)  # legacy replay context
        csv_path = Path(self.temp.name) / 'vig.csv'
        report_path = Path(self.temp.name) / 'vig.png'
        with patch.object(QFileDialog, 'getSaveFileName',
                          side_effect=[(str(csv_path), 'CSV'), (str(report_path), 'PNG')]):
            self.module.export_vig_csv()
            self.module.export_vig_report()
        self.assertTrue(report_path.is_file())
        report = self.module._render_vig_report_figure()
        report.canvas.draw()
        left_text = next(
            text for text in report.axes[0].texts
            if text.get_gid() == 'vig-report-left-column')
        right_text = next(
            text for text in report.axes[0].texts
            if text.get_gid() == 'vig-report-right-column')
        renderer = report.canvas.get_renderer()
        left_bbox = left_text.get_window_extent(renderer)
        right_bbox = right_text.get_window_extent(renderer)
        figure_bbox = report.bbox
        self.assertLess(left_bbox.x1, right_bbox.x0)
        for bbox in (left_bbox, right_bbox):
            self.assertGreaterEqual(bbox.x0, figure_bbox.x0)
            self.assertGreaterEqual(bbox.y0, figure_bbox.y0)
            self.assertLessEqual(bbox.x1, figure_bbox.x1)
            self.assertLessEqual(bbox.y1, figure_bbox.y1)
        map_axis = next(axis for axis in report.axes
                        if axis.get_title() == 'VIG 像面 image 分布')
        report_xy = np.asarray(map_axis.collections[0].get_offsets())
        self.assertAlmostEqual(report_xy[:, 0].min(), -(self.x.max()-self.x.min())/2, delta=1e-12)
        self.assertAlmostEqual(report_xy[:, 1].min(), -(self.y.max()-self.y.min())/2, delta=1e-12)
        colorbar_axis = next(axis for axis in report.axes if hasattr(axis, '_colorbar'))
        self.assertEqual(colorbar_axis.get_ylabel(), 'image (µm)')
        self.assertEqual(len([a for a in report.axes if (a.get_gid() or '').startswith('result-')]), 4)
        self.assertGreaterEqual(colorbar_axis.get_position().y0, 0.)
        self.assertLessEqual(colorbar_axis.get_position().y1, 1.)
        entries = self.window._workspace_files
        self.assertEqual(entries[-1].result['metadata']['result_type'], 'VIG 像面')
        table = pd.read_csv(entries[-1].path)
        np.testing.assert_allclose(table['Z'], table['image_um'] / 1000.)
        report_text = '\n'.join(
            [axis.get_title() for axis in report.axes]
            + [text.get_text() for axis in report.axes for text in axis.texts])
        z_um = -payload['plane']['z'] * 1e6
        self.assertIn(f'Z {z_um:.5g} µm', report_text)
        self.assertEqual(self.module.metric_labels['z'].text(), f'{z_um:.5g}')
        self.assertAlmostEqual(z_um, float(np.mean(payload['image'])), places=6)
        for expected in (
                'VIG 像面报告', f'主程序 {self.window.APP_VERSION}', 'vig-image', '1.5.0',
                'two.csv', 'three.csv', 'XY 匹配容差', '匹配摘要',
                '导出坐标原点 有效扫描点集 XY 中心归零', '结果判定',
                '参与计算 12 点', 'Rx', 'P97/2', '合格'):
            self.assertIn(expected, report_text)
        self.window.set_judgment_spec({})
        unset_report = self.module._render_vig_report_figure()
        header_lines = [
            text.get_text()
            for text in unset_report.axes[0].texts
        ][-1].splitlines()
        self.assertIn('结果判定  尚未设置判定规格', header_lines)
        text = csv_path.read_text(encoding='utf-8-sig')
        self.assertIn('# 导出坐标原点: 有效扫描点集 XY 中心归零', text)
        data = pd.read_csv(csv_path, comment='#', encoding='utf-8-sig')
        self.assertEqual(list(data.columns), [
            'X_mm', 'Y_mm', 'VIG_up_um', 'VIG_low_um',
            'thickness_up_um', 'thickness_mid_um', 'thickness_low_um',
            'z_low_um', 'f_img_um', 'img_principle_z_um',
            'z_img_um', 'z_img2low_um', 'image_um', 'Resid_um'])
        self.assertAlmostEqual(data['X_mm'].min(), -(self.x.max()-self.x.min())/2, delta=1e-12)
        self.assertAlmostEqual(data['Y_mm'].min(), -(self.y.max()-self.y.min())/2, delta=1e-12)
        self.assertEqual(VERDICT_TEXT['fail'], '不合格')

    def test_theme_switch_and_per_point_thickness(self):
        record = dict(self.two_record)
        record['name'] = 'up electrode'
        record['z'] = np.full(len(self.x), self.t_up / 1000.0)
        self.module.slots['up'] = record
        self.module._sync_slot_labels()
        self.assertIn('电极厚度 固定/逐点', self.module.status_text())
        self.module.slots['mid'] = record
        self.module.slots['low'] = record
        self.module._sync_slot_labels()
        self.assertIn('电极厚度 逐点', self.module.status_text())
        self.module.slots['mid'] = None
        self.module.slots['low'] = None
        self.module._sync_slot_labels()
        payload = self._compute()
        self.module._apply_vig_payload(payload)
        self.window.set_theme_preference('dark', persist=False)
        self.qt.processEvents()
        self.module.canvas.draw()
        self.assertEqual(self.module.ax.collections[0].get_cmap().name, 'turbo')

    def test_export_write_errors_show_warnings_without_escaping(self):
        self.module._apply_vig_payload(self._compute())
        with (
                patch.object(
                    QFileDialog, 'getSaveFileName',
                    return_value=('blocked.csv', 'CSV')),
                patch('builtins.open', side_effect=PermissionError('denied')),
                patch.object(QMessageBox, 'warning') as warning):
            self.module.export_vig_csv()
        self.assertIn('VIG CSV 导出失败', warning.call_args.args[2])

        with (
                patch.object(
                    QFileDialog, 'getSaveFileName',
                    return_value=('blocked.png', 'PNG')),
                patch.object(Figure, 'savefig', side_effect=PermissionError('denied')),
                patch.object(QMessageBox, 'warning') as warning):
            self.module.export_vig_report()
        self.assertIn('VIG 报告图导出失败', warning.call_args.args[2])

    def test_parameter_changes_invalidate_result_and_exports(self):
        self.module._apply_vig_payload(self._compute())
        self.assertTrue(any(ready for _, _, ready in self.module.export_actions()))
        self.module.thickness_spins['up'].setValue(151.0)
        self.assertIsNone(self.module.result)
        self.assertFalse(any(ready for _, _, ready in self.module.export_actions()))
        self.assertEqual(
            self.settings.value('extensions/vig-image/thickness_up_um'), 151.0)

        self.module._apply_vig_payload(self._compute())
        self.module.tolerance_spin.setValue(0.02)
        self.assertIsNone(self.module.result)
        self.assertEqual(
            self.settings.value('extensions/vig-image/tolerance_mm'), 0.02)

    def test_estimated_input_quality_reaches_panel_report_csv_and_judgment(self):
        package = sys.modules['_surface_module_vig-image']
        estimated_two = dict(self.two_record)
        estimated_two['metric_quality'] = {
            'estimated': True, 'label': '抽样估计', 'warning': '上游为抽样估计数据。'}
        estimated_two['sampled'] = True
        payload = package.engine.compute_vig_image(
            estimated_two, self.three_record,
            {'up': self.t_up, 'mid': self.t_mid, 'low': self.t_low})
        self.assertTrue(payload['estimated'])
        self.assertTrue(payload['sampled'])
        self.assertTrue(payload['metric_quality']['estimated'])
        self.module._apply_vig_payload(payload)

        self.assertIn('不可直接用于产线放行', self.module.hint_label.text())
        self.assertIn('不可直接用于产线放行', '\n'.join(self.module._export_metadata()))
        judgment_label, = (self.window._judgment_widgets[self.module.key][1],)
        self.assertIn('抽样估计', judgment_label.text())
        self.assertIn('不可直接用于产线放行', judgment_label.parentWidget().toolTip())
        report = self.module._render_vig_report_figure()
        header_text = '\n'.join(
            text.get_text() for axis in report.axes for text in axis.texts)
        self.assertIn('不可直接用于产线放行', header_text)

    def test_report_renders_dollar_signs_in_layer_names_literally(self):
        package = sys.modules['_surface_module_vig-image']
        two = dict(self.two_record, name='TwoLayer_$10_$20_$30.csv')
        three = dict(self.three_record, name='a$b.csv')
        payload = package.engine.compute_vig_image(
            two, three, {'up': self.t_up, 'mid': self.t_mid, 'low': self.t_low})
        self.module._apply_vig_payload(payload)

        report = self.module._render_vig_report_figure()
        report.canvas.draw()
        left_text = next(
            text for text in report.axes[0].texts
            if text.get_gid() == 'vig-report-left-column')
        rendered_header = left_text.get_text()
        self.assertIn('TwoLayer_$10_$20_$30.csv', rendered_header)
        self.assertIn('a$b.csv', rendered_header)
        path = Path(self.temp.name) / 'literal-dollar-report.png'
        report.savefig(path, dpi=100, facecolor='white')
        self.assertTrue(path.is_file())


if __name__ == '__main__':
    unittest.main()
