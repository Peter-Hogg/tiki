"""Regression tests for the 15 code-audit defects (calibration, axes, threshold,
filters, bridge recording/reproducibility/checkpoints/permissions, and export).

Designed to run fast with napari's ViewerModel (no OpenGL context required).
"""

from __future__ import annotations

import numpy as np
import pytest
from napari.components import ViewerModel
from napari.layers import Image, Labels
from qtpy.QtWidgets import QApplication

from tiki import axes as axes_mod
from tiki import filters as filters_mod
from tiki import io as io_mod
from tiki import metadata as meta_mod
from tiki import ops, publish
from tiki.app import Tiki
from tiki.bridge import AgentBridge
from tiki.ledger import SessionLedger
from tiki.macros import MacroAPI, run_code
from tiki.threshold import ThresholdWindow
from tiki.widgets import ResultsTable


_QAPP = None


def _ensure_qapp():
    global _QAPP
    _QAPP = QApplication.instance() or QApplication([])
    return _QAPP


class _HeadlessWindows:
    def __init__(self):
        self.viewers: list[ViewerModel] = []
        self.active: ViewerModel | None = None

    def activate(self, v: ViewerModel) -> None:
        self.active = v

    def show_layer_controls(self, v: ViewerModel) -> None:
        pass

    def close(self, v: ViewerModel) -> None:
        if v in self.viewers:
            self.viewers.remove(v)
        if self.active is v:
            self.active = self.viewers[-1] if self.viewers else None


class _HeadlessApp:
    """Minimal Tiki-compatible harness backed by ViewerModel (no OpenGL needed)."""

    def __init__(self):
        _ensure_qapp()
        self.windows = _HeadlessWindows()
        self.results = ResultsTable()
        self.roi_manager = None
        self.recorder_window = None
        self.ledger = SessionLedger()
        self.undo_stack: list[tuple] = []
        self._status = ''
        self.status_label = type('L', (), {'text': lambda _s: self._status})()
        self.memory_settings = None

    def open_data(self, data, name: str, axes: axes_mod.AxesInfo | None = None, **kwargs):
        v = ViewerModel(title=name)
        info = axes or axes_mod.guess(tuple(data.shape))
        ly = v.add_image(data, name=name, metadata={'axes': info.to_dict()}, **kwargs)
        axes_mod.apply(v, ly, info)
        meta_mod.ensure_identity(ly)
        self.windows.viewers.append(v)
        self.windows.active = v
        return v

    def require_image(self):
        v = self.windows.active
        assert v is not None
        from tiki import roi as roi_mod

        return v, roi_mod.target_image(v)

    def set_tool(self, _name: str) -> None:
        pass

    def reapply_tool(self, _viewer) -> None:
        pass

    def status(self, msg: str) -> None:
        self._status = msg

    def show_results(self) -> None:
        pass

    def show_macro_recorder(self):
        from tiki.macros import MacroRecorderWindow

        if self.recorder_window is None:
            self.recorder_window = MacroRecorderWindow(self)
        return self.recorder_window

    def record(self, code: str) -> None:
        if self.recorder_window is not None and not self.recorder_window.paused:
            self.recorder_window.record(code)

    def push_undo_layer(self, label: str, viewer, layer) -> None:
        self.undo_stack.append((label, viewer, layer))

    def undo(self) -> None:
        from tiki.app import TikiError

        if not self.undo_stack:
            raise TikiError('nothing to undo')
        label, viewer, layer = self.undo_stack.pop()
        if layer in viewer.layers:
            viewer.layers.remove(layer)
        self.status(f'Undo {label}')

    def run_task(self, _title: str, _total: int, fn):
        return fn(lambda _done, _tot: True), False

    def math(self, op_name: str, value: float, whole_stack: bool = False):
        v, img = self.require_image()
        if op_name == 'Multiply':
            img.data = np.asarray(img.data, dtype=np.float32) * float(value)
        self.record(f'tiki.math({op_name!r}, {float(value)!r}, whole_stack={whole_stack!r})')
        return img

    def set_lut(self, name: str) -> None:
        from tiki import contrast

        _, img = self.require_image()
        contrast.apply_lut(img, name)


# 1. Mixed X/Y units in physical_scale_3d and OME-TIFF export
def test_mixed_xy_units_volume_and_ome_tiff(tmp_path):
    info = axes_mod.AxesInfo(
        [
            axes_mod.Axis('Z', 2, 1.0, 'µm'),
            axes_mod.Axis('Y', 8, 0.5, 'µm'),
            axes_mod.Axis('X', 8, 500.0, 'nm'),
        ],
        'test',
        True,
    )
    (sz, sy, sx), unit, _ = axes_mod.physical_scale_3d(info)
    assert unit == 'µm'
    assert np.isclose(sz, 1.0)
    assert np.isclose(sy, 0.5)
    assert np.isclose(sx, 0.5)

    labels = np.ones((2, 8, 8), dtype=np.int32)
    rows = ops.particle_table(labels, labels.astype(np.float32), scale=(sz, sy, sx))
    assert len(rows) == 1
    assert np.isclose(rows[0]['Volume'], 32.0)

    out = tmp_path / 'mixed_xy.ome.tif'
    io_mod.save_tiff(out, labels.astype(np.uint16), axes=info)
    _, meta = io_mod.read_image(out)
    reloaded = meta['axes']
    x_ax = reloaded.axes[reloaded.index('X')]
    # Physical X step must equal 0.5 µm (either 500 nm or 0.5 µm), never 500 µm
    assert np.isclose(axes_mod.convert_unit(x_ax.step, x_ax.unit, 'µm'), 0.5)


# 2. GUI vs Python threshold connectivity parity + Python undo registration
def test_threshold_gui_python_parity_and_undo():
    app = _HeadlessApp()
    data = np.zeros((2, 3, 8, 8), dtype=np.float32)
    data[0, :, 2:6, 2:6] = 100.0
    info = axes_mod.AxesInfo(
        [axes_mod.Axis('T', 2, 1.0, 's'), axes_mod.Axis('Z', 3, 1.0, 'µm'),
         axes_mod.Axis('Y', 8, 1.0, 'µm'), axes_mod.Axis('X', 8, 1.0, 'µm')],
        'test', True,
    )
    v = app.open_data(data, 'stack', axes=info)

    # GUI volume threshold with connect_z=False -> 3 separate 2D objects
    win = ThresholdWindow(app)
    win.set_target(v)
    win.lo_val, win.hi_val = 50.0, 200.0
    win.split.setChecked(True)
    win.connect_z.setChecked(False)
    idx_vol = win.scope.findData('volume')
    win.scope.setCurrentIndex(idx_vol)
    gui_layer = win.apply()
    assert gui_layer is not None
    gui_objs = int(gui_layer.data.max())

    # Python MacroAPI volume threshold with connect_z=False -> identical 3 objects
    v.layers.selection.active = v.layers['stack']
    app.undo_stack.clear()
    py_layer = MacroAPI(app).threshold(50.0, 200.0, scope='volume', split=True, connect_z=False)
    py_objs = int(py_layer.data.max())

    assert gui_objs == 3
    assert py_objs == 3
    assert np.array_equal(gui_layer.data, py_layer.data)

    # Python-created threshold layer is undoable via bridge
    b = AgentBridge(app, permission_mode='api')
    undo_res = b.handle('undo')
    assert undo_res['undone'] is True
    assert py_layer not in v.layers


# 3. Python add_image / add_labels preserve semantic axis metadata
def test_python_add_image_preserves_axis_metadata():
    app = _HeadlessApp()
    data = np.zeros((2, 3, 8, 8), dtype=np.float32)
    info = axes_mod.AxesInfo(
        [axes_mod.Axis('T', 2, 2.0, 's'), axes_mod.Axis('Z', 3, 5.0, 'µm'),
         axes_mod.Axis('Y', 8, 0.2, 'µm'), axes_mod.Axis('X', 8, 0.2, 'µm')],
        'test', True,
    )
    app.open_data(data, 'src', axes=info)
    derived = MacroAPI(app).add_image(data + 1.0, name='derived')
    derived_info = axes_mod.get(derived)
    assert derived_info.roles == 'TZYX'
    assert [a.step for a in derived_info.axes] == [2.0, 5.0, 0.2, 0.2]
    assert axes_mod.stack_axis(derived_info, prefer='ZT') == 1  # Z, not T


# 4. Agent structured action records once (no double recording)
def test_agent_action_records_once():
    app = _HeadlessApp()
    app.open_data(np.ones((8, 8), dtype=np.float32), 'img')
    rec = app.show_macro_recorder()
    rec.paused = False
    b = AgentBridge(app, permission_mode='api')
    b.handle('action', {'method': 'math', 'params': {'op_name': 'Multiply', 'value': 2}})
    code = rec.code()
    assert code.count('tiki.math(') == 1
    top_layer = app.windows.active.layers[-1]
    assert float(top_layer.data.max()) == 2.0

    # Replay from fresh ones produces 2.0, not 4.0
    app.windows.active.layers.clear()
    app.windows.active.add_image(np.ones((8, 8), dtype=np.float32), name='img')
    ok, _out, _ns = run_code(app, code, pause_recorder=True)
    assert ok is True
    assert float(app.windows.active.layers[-1].data.max()) == 2.0


# 5. Unified ledger shared even when empty at bridge startup
def test_bridge_shares_empty_app_ledger():
    app = _HeadlessApp()
    assert len(app.ledger) == 0
    b = AgentBridge(app, permission_mode='readonly')
    assert b._ledger is app.ledger


# 6. Non-canonical ZTYX volume extraction keeps Z scale (not T scale)
def test_noncanonical_ztyx_volume_geometry():
    app = _HeadlessApp()
    data = np.ones((3, 4, 8, 8), dtype=np.float32)
    info = axes_mod.AxesInfo(
        [axes_mod.Axis('Z', 3, 5.0, 'µm'), axes_mod.Axis('T', 4, 2.0, 's'),
         axes_mod.Axis('Y', 8, 0.5, 'µm'), axes_mod.Axis('X', 8, 0.5, 'µm')],
        'test', True,
    )
    v = app.open_data(data, 'ztyx', axes=info)
    out = filters_mod.run_filter(app, 'gaussian', v, v.layers['ztyx'], {'sigma': 1.0}, whole_stack=False, three_d=True)
    assert out is not None
    assert out.data.shape == (3, 8, 8)
    assert axes_mod.get(out).roles == 'ZYX'
    assert np.isclose(out.scale[0], 5.0)


# 7. Single-volume filter does not allocate or retain full 4D output
def test_single_volume_filter_no_4d_retention():
    app = _HeadlessApp()
    data = np.ones((5, 3, 8, 8), dtype=np.float32)
    info = axes_mod.AxesInfo(
        [axes_mod.Axis('T', 5, 1.0, 's'), axes_mod.Axis('Z', 3, 1.0, 'µm'),
         axes_mod.Axis('Y', 8, 1.0, 'µm'), axes_mod.Axis('X', 8, 1.0, 'µm')],
        'test', True,
    )
    v = app.open_data(data, 'tzyx', axes=info)
    out = filters_mod.run_filter(app, 'gaussian', v, v.layers['tzyx'], {'sigma': 1.0}, whole_stack=False, three_d=True)
    assert out is not None
    assert out.data.shape == (3, 8, 8)
    assert out.data.base is None or out.data.base.shape != (5, 3, 8, 8)


# 8. Checkpoint restore preserves layer units, blending, and Results column_units
def test_checkpoint_restores_units_blending_and_results_units():
    app = _HeadlessApp()
    data = np.ones((2, 3, 8, 8), dtype=np.float32)
    info = axes_mod.AxesInfo(
        [axes_mod.Axis('T', 2, 2.0, 's'), axes_mod.Axis('Z', 3, 1.0, 'µm'),
         axes_mod.Axis('Y', 8, 0.5, 'µm'), axes_mod.Axis('X', 8, 0.5, 'µm')],
        'test', True,
    )
    v = app.open_data(data, 'src', axes=info)
    v.layers['src'].blending = 'additive'
    app.results.add_row({'Area': 5.0})
    app.results.set_units({'Area': 'µm²'})

    b = AgentBridge(app, permission_mode='api')
    b.handle('checkpoint', {'action': 'save', 'name': 'cp1'})

    v.layers['src'].blending = 'translucent'
    app.results.clear()
    b.handle('checkpoint', {'action': 'restore', 'name': 'cp1'})

    restored = v.layers['src']
    assert restored.blending == 'additive'
    assert tuple(str(u) for u in restored.units) == ('second', 'micrometer', 'micrometer', 'micrometer')
    assert app.results.column_units == {'Area': 'µm²'}


# 9. Agent tiki_view colormap targets requested layer, not active layer
def test_agent_view_colormap_targets_requested_layer():
    app = _HeadlessApp()
    v = app.open_data(np.ones((8, 8), dtype=np.float32), 'source')
    other = v.add_image(np.ones((8, 8), dtype=np.float32), name='other')
    v.layers.selection.active = other

    b = AgentBridge(app, permission_mode='readonly')
    b.handle('view', {'layer': 'source', 'colormap': 'Fire'})
    assert v.layers['source'].colormap.name.lower() == 'fire'
    assert v.layers['other'].colormap.name.lower() == 'gray'


# 10. Read-only mode blocks macro(save) and results(clear)
def test_readonly_blocks_macro_save_and_results_clear(tmp_path):
    app = _HeadlessApp()
    app.open_data(np.ones((8, 8), dtype=np.float32), 'src')
    app.results.add_row({'Area': 10.0})
    target = tmp_path / 'existing.py'
    target.write_text('# original\n', encoding='utf-8')

    b = AgentBridge(app, permission_mode='readonly')
    with pytest.raises(PermissionError):
        b.handle('macro', {'action': 'save', 'code': '# overwritten', 'path': str(target)})
    with pytest.raises(PermissionError):
        b.handle('results', {'action': 'clear'})
    assert target.read_text(encoding='utf-8') == '# original\n'
    assert len(app.results.rows) == 1


# 11. In-place NumPy edits & failed exec after mutation are tracked
def test_inplace_and_partial_failed_exec_mutations_tracked():
    app = _HeadlessApp()
    v = app.open_data(np.ones((8, 8), dtype=np.float32), 'source')
    b = AgentBridge(app, permission_mode='exec')

    rev_before = meta_mod.layer_ref(v.layers['source'])['revision']
    r1 = b.handle('exec', {'code': 'tiki.image()[:] = 7', 'record': False})
    assert r1['diff']['layers_modified'] == ['source']
    assert meta_mod.layer_ref(v.layers['source'])['revision'] > rev_before
    assert r1['reproducibility']['unrecorded_mutations'] == 1
    assert b._ledger.events[-1]['mutated'] is True

    r2 = b.handle('exec', {'code': 'tiki.add_image(tiki.image() * 2, name="partial")\nraise RuntimeError("boom")'})
    assert r2['ok'] is False
    assert 'partial' in v.layers
    assert r2['reproducibility']['unrecorded_mutations'] == 2
    assert b._ledger.events[-1]['mutated'] is True


# 12. No-op macro does not clear unrecorded-mutation warnings
def test_noop_macro_does_not_clear_unrecorded_warning():
    app = _HeadlessApp()
    app.open_data(np.ones((8, 8), dtype=np.float32), 'source')
    b = AgentBridge(app, permission_mode='exec')

    b.handle('exec', {'code': 'tiki.add_image(tiki.image() * 2, name="unrec")', 'record': False})
    b.handle('macro', {'action': 'replace', 'code': 'pass\n'})
    ver = b.handle('macro', {'action': 'verify', 'run': True})
    assert ver['reproducibility']['reproducible'] is False
    assert ver['reproducibility']['unrecorded_mutations'] == 1


# 13. Agent image statistics use world-to-data coordinates on calibrated stacks
def test_calibrated_agent_plane_uses_world_coordinates():
    app = _HeadlessApp()
    src = np.stack([np.full((8, 8), float(i), dtype=np.float32) for i in range(3)])
    other = np.zeros((11, 8, 8), dtype=np.float32)
    v = ViewerModel(title='cal')
    ly_src = v.add_image(src, name='source', scale=(5.0, 1.0, 1.0))
    v.add_image(other, name='fine', scale=(1.0, 1.0, 1.0))
    v.dims.set_point(0, 5.0)  # world z=5 -> source index 1 (mean 1.0), fine index 5
    app.windows.viewers.append(v)
    app.windows.active = v

    b = AgentBridge(app, permission_mode='readonly')
    st = b.handle('state')
    src_info = next(ly for ly in st['windows'][0]['layers'] if ly['name'] == 'source')
    assert np.isclose(src_info['stats']['mean'], 1.0)
    assert ly_src is not None


# 14. Export renderer respects translucent/opaque blending modes
def test_export_blending_respects_opaque_top_layer():
    v = ViewerModel(title='blend')
    v.add_image(np.full((8, 8), 255, dtype=np.uint8), name='bottom', contrast_limits=(0, 255), blending='translucent')
    v.add_image(np.zeros((8, 8), dtype=np.uint8), name='top', contrast_limits=(0, 255), blending='translucent_no_depth', opacity=1.0)
    rgb = publish.render_plane_rgb(v)
    assert tuple(int(c) for c in rgb[0, 0]) == (0, 0, 0)

    # Additive blending still sums channels
    v.layers['top'].blending = 'additive'
    rgb_add = publish.render_plane_rgb(v)
    assert tuple(int(c) for c in rgb_add[0, 0]) == (255, 255, 255)


# 15. Unrelated macro must NOT clear unrecorded-mutation warnings
def test_unrelated_macro_does_not_clear_unrecorded_warning():
    app = _HeadlessApp()
    app.open_data(np.ones((8, 8), dtype=np.float32), 'source')
    b = AgentBridge(app, permission_mode='exec')

    b.handle('exec', {'code': 'tiki.add_image(np.ones((8, 8), np.float32), name="unrecorded")', 'record': False})
    b.handle('macro', {'action': 'replace', 'code': 'tiki.add_image(np.zeros((8, 8), np.float32), name="unrelated")\n'})
    ver = b.handle('macro', {'action': 'verify', 'run': True})
    assert ver['reproducibility']['reproducible'] is False
    assert ver['reproducibility']['macro_verified'] is False
    assert ver['reproducibility']['unrecorded_mutations'] == 1


# 16. Large-array (>32 MiB) unrecorded exec conservatively invalidates provenance
def test_large_array_unrecorded_exec_invalidates_provenance():
    app = _HeadlessApp()
    big = np.ones((129, 256, 256), dtype=np.float32)  # > 32 MiB
    app.open_data(big, 'source')
    b = AgentBridge(app, permission_mode='exec')

    b.handle('macro', {'action': 'replace', 'code': 'pass\n'})
    b.handle('macro', {'action': 'verify', 'run': True})

    r = b.handle('exec', {'code': 'tiki.image()[0, 0, 0] = 7.0', 'record': False})
    assert r['diff']['untracked_layers'] == ['source']
    assert r['reproducibility']['reproducible'] is False
    assert r['reproducibility']['unrecorded_mutations'] == 1
    assert b._ledger.events[-1]['mutated'] is True


# 17. RGB thresholding matches between GUI and Python MacroAPI
def test_rgb_threshold_gui_python_parity():
    app = _HeadlessApp()
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    rgb[2:6, 2:6, 0] = 240  # mean intensity = 80
    v = ViewerModel(title='rgb')
    ly = v.add_image(rgb, name='rgb', rgb=True)
    app.windows.viewers.append(v)
    app.windows.active = v

    win = ThresholdWindow(app)
    win.set_target(v)
    win.lo_val, win.hi_val = 50.0, 100.0
    win.split.setChecked(True)
    gui_layer = win.apply()
    assert gui_layer is not None

    v.layers.selection.active = ly
    py_layer = MacroAPI(app).threshold(50.0, 100.0, scope='plane', split=True)
    assert gui_layer.data.shape == (8, 8)
    assert py_layer.data.shape == (8, 8)
    assert int(gui_layer.data.max()) == 1
    assert int(py_layer.data.max()) == 1
    assert np.array_equal(gui_layer.data, py_layer.data)


# 18. Explicit-step export respects per-layer calibration (world-to-data)
def test_explicit_step_export_respects_calibration():
    src = np.stack([np.full((8, 8), float(i), dtype=np.float32) for i in range(3)])
    fine = np.zeros((11, 8, 8), dtype=np.float32)
    v = ViewerModel(title='cal')
    v.add_image(src, name='source', scale=(5.0, 1.0, 1.0), contrast_limits=(0.0, 2.0))
    v.add_image(fine, name='fine', scale=(1.0, 1.0, 1.0), visible=False)
    v.dims.set_point(0, 5.0)

    rgb_display = publish.render_plane_rgb(v)
    rgb_step = publish.render_plane_rgb(v, step=tuple(v.dims.current_step))
    assert tuple(int(c) for c in rgb_display[0, 0]) == (128, 128, 128)
    assert tuple(int(c) for c in rgb_step[0, 0]) == (128, 128, 128)

