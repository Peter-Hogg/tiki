"""Window > Tile, Cascade, and Synchronize Windows (ImageJ-style).

Synchronizes camera pan/zoom and Z/T slice sliders across selected napari
windows, with an optional toggle to sync display LUT/contrast as well.
"""

from __future__ import annotations

import math

import numpy as np
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from . import axes as axes_mod
from . import roi as roi_mod
from . import style


def _camera(viewer):
    scene = getattr(viewer, 'scene', None)
    return scene.camera if scene is not None and hasattr(scene, 'camera') else viewer.camera


def _available_rect(toolbar_window=None):
    """Screen area available for laying out image windows."""
    screen = None
    if toolbar_window is not None:
        try:
            screen = toolbar_window.screen()
        except Exception:
            screen = None
    if screen is None:
        app = QApplication.instance()
        screen = app.primaryScreen() if app is not None else None
    if screen is None:
        from qtpy.QtCore import QRect

        return QRect(0, 0, 1280, 800)
    avail = screen.availableGeometry()
    # If the TIKI toolbar sits near the top of the screen, place windows below it
    if toolbar_window is not None:
        try:
            tb = toolbar_window.frameGeometry()
            if tb.height() > 0 and tb.top() <= avail.top() + 120 and tb.bottom() < avail.top() + avail.height() // 3:
                top = max(avail.top(), tb.bottom() + 6)
                avail.setTop(top)
        except Exception:
            pass
    return avail


def tile_windows(viewers: list, toolbar_window=None) -> int:
    """Arrange open napari windows in a non-overlapping grid."""
    qwins = []
    for v in viewers:
        qw = getattr(getattr(v, 'window', None), '_qt_window', None)
        if qw is not None:
            qwins.append(qw)
    n = len(qwins)
    if n == 0:
        return 0
    rect = _available_rect(toolbar_window)
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    cell_w = max(200, rect.width() // cols)
    cell_h = max(180, rect.height() // rows)
    for idx, qw in enumerate(qwins):
        r, c = divmod(idx, cols)
        x = rect.left() + c * cell_w
        y = rect.top() + r * cell_h
        from . import focus as focus_mod

        if not focus_mod.is_suppressed():
            qw.showNormal()
        qw.setGeometry(x, y, cell_w, cell_h)
        focus_mod.raise_window(qw)
    return n


def cascade_windows(viewers: list, toolbar_window=None) -> int:
    """Arrange open napari windows diagonally cascaded across the screen."""
    qwins = []
    for v in viewers:
        qw = getattr(getattr(v, 'window', None), '_qt_window', None)
        if qw is not None:
            qwins.append(qw)
    n = len(qwins)
    if n == 0:
        return 0
    rect = _available_rect(toolbar_window)
    win_w = max(320, int(rect.width() * 0.62))
    win_h = max(260, int(rect.height() * 0.68))
    step = 32
    max_x_off = max(rect.width() - win_w, 0)
    max_y_off = max(rect.height() - win_h, 0)
    for idx, qw in enumerate(qwins):
        dx = (idx * step) % (max_x_off + 1) if max_x_off > 0 else 0
        dy = (idx * step) % (max_y_off + 1) if max_y_off > 0 else 0
        from . import focus as focus_mod

        if not focus_mod.is_suppressed():
            qw.showNormal()
        qw.setGeometry(rect.left() + dx, rect.top() + dy, win_w, win_h)
        focus_mod.raise_window(qw)
    return n


class SynchronizeWindowsDialog(QWidget):
    """Floating ImageJ-style Synchronize Windows controller."""

    def __init__(self, tiki):
        super().__init__(None, Qt.Window)
        style.apply(self)
        self.tiki = tiki
        self.setWindowTitle('Synchronize Windows')
        self.resize(340, 360)

        self._syncing = False
        self._conns: dict[int, list[tuple]] = {}
        self._synced_viewers: list = []

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('Select windows to synchronize:'))

        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.MultiSelection)
        self.list.itemSelectionChanged.connect(self._apply_selection)
        layout.addWidget(self.list, 1)

        btn_row = QHBoxLayout()
        sync_all_btn = QPushButton('Synchronize All')
        sync_all_btn.clicked.connect(self.synchronize_all)
        unsync_btn = QPushButton('Unsynchronize All')
        unsync_btn.clicked.connect(self.unsynchronize_all)
        btn_row.addWidget(sync_all_btn)
        btn_row.addWidget(unsync_btn)
        layout.addLayout(btn_row)

        self.sync_camera_cb = QCheckBox('Sync Pan && Zoom (Camera)', checked=True)
        self.sync_slices_cb = QCheckBox('Sync Z / T Slices', checked=True)
        self.sync_display_cb = QCheckBox('Sync Display (LUT && Contrast)', checked=False)
        self.sync_display_cb.toggled.connect(self._on_display_toggled)
        layout.addWidget(self.sync_camera_cb)
        layout.addWidget(self.sync_slices_cb)
        layout.addWidget(self.sync_display_cb)

        self.status_lbl = QLabel('Select 2 or more windows above.')
        self.status_lbl.setWordWrap(True)
        layout.addWidget(self.status_lbl)

        self.tiki.windows.windows_changed.connect(self.refresh_windows)
        self.refresh_windows()

    # ------------------------------------------------------------ public API

    def refresh_windows(self) -> None:
        """Rebuild the window list while preserving currently synced selections."""
        prev_synced = set(id(v) for v in self._synced_viewers)
        self.list.blockSignals(True)
        try:
            self.list.clear()
            for v in self.tiki.windows.viewers:
                item = QListWidgetItem(v.title)
                item.setData(Qt.UserRole, v)
                self.list.addItem(item)
                if id(v) in prev_synced:
                    item.setSelected(True)
        finally:
            self.list.blockSignals(False)
        self._apply_selection()

    def synchronize_all(self) -> None:
        self.list.blockSignals(True)
        try:
            for i in range(self.list.count()):
                self.list.item(i).setSelected(True)
        finally:
            self.list.blockSignals(False)
        self._apply_selection()

    def unsynchronize_all(self) -> None:
        self.list.blockSignals(True)
        try:
            self.list.clearSelection()
        finally:
            self.list.blockSignals(False)
        self._apply_selection()

    def set_synced_viewers(self, viewers: list) -> None:
        """Programmatically select a specific list of viewers to sync."""
        wanted = {id(v) for v in viewers}
        self.list.blockSignals(True)
        try:
            for i in range(self.list.count()):
                item = self.list.item(i)
                item.setSelected(id(item.data(Qt.UserRole)) in wanted)
        finally:
            self.list.blockSignals(False)
        self._apply_selection()

    # ------------------------------------------------------------ sync engine

    def _disconnect_all(self) -> None:
        for conns in self._conns.values():
            for ev, cb in conns:
                try:
                    ev.disconnect(cb)
                except Exception:
                    pass
        self._conns.clear()

    def _apply_selection(self) -> None:
        self._disconnect_all()
        live = set(self.tiki.windows.viewers)
        selected = []
        for item in self.list.selectedItems():
            v = item.data(Qt.UserRole)
            if v in live:
                selected.append(v)
        self._synced_viewers = selected
        if len(selected) >= 2:
            for v in selected:
                cam = _camera(v)
                cb_center = lambda _ev=None, src=v: self._on_camera_changed(src)
                cb_zoom = lambda _ev=None, src=v: self._on_camera_changed(src)
                cb_step = lambda _ev=None, src=v: self._on_step_changed(src)
                cam.events.center.connect(cb_center)
                cam.events.zoom.connect(cb_zoom)
                v.dims.events.current_step.connect(cb_step)
                self._conns[id(v)] = [
                    (cam.events.center, cb_center),
                    (cam.events.zoom, cb_zoom),
                    (v.dims.events.current_step, cb_step),
                ]
            self.status_lbl.setText(f'Synchronizing {len(selected)} windows.')
        else:
            self.status_lbl.setText('Select 2 or more windows above.')

    def _on_display_toggled(self, checked: bool) -> None:
        if checked and len(self._synced_viewers) >= 2:
            src = self.tiki.windows.active
            if src not in self._synced_viewers:
                src = self._synced_viewers[0]
            self._sync_display_from(src)

    def _sync_display_from(self, source) -> None:
        src_img = roi_mod.target_image(source)
        if src_img is None:
            return
        cmap = src_img.colormap
        clim = tuple(src_img.contrast_limits)
        gamma = float(src_img.gamma)
        for v in self._synced_viewers:
            if v is source:
                continue
            dst_img = roi_mod.target_image(v)
            if dst_img is None or dst_img.rgb:
                continue
            try:
                dst_img.colormap = cmap
                dst_img.contrast_limits = clim
                dst_img.gamma = gamma
            except Exception:
                pass

    def _on_camera_changed(self, source) -> None:
        if self._syncing or not self.sync_camera_cb.isChecked():
            return
        self._syncing = True
        try:
            src_cam = _camera(source)
            src_center = tuple(src_cam.center)
            src_zoom = float(src_cam.zoom)
            for v in self._synced_viewers:
                if v is source:
                    continue
                try:
                    dst_cam = _camera(v)
                    dst_center = list(dst_cam.center)
                    if len(dst_center) == len(src_center):
                        dst_cam.center = src_center
                    elif len(dst_center) >= 2 and len(src_center) >= 2:
                        dst_center[-2:] = list(src_center[-2:])
                        dst_cam.center = tuple(dst_center)
                    dst_cam.zoom = src_zoom
                except Exception:
                    pass
        finally:
            self._syncing = False

    def _on_step_changed(self, source) -> None:
        if self._syncing or not self.sync_slices_cb.isChecked():
            return
        self._syncing = True
        try:
            src_step = tuple(int(s) for s in source.dims.current_step)
            src_img = roi_mod.target_image(source)
            src_info = axes_mod.get(src_img) if src_img is not None else None
            src_roles: dict[str, int] = {}
            if src_info is not None and src_img is not None:
                offset = source.dims.ndim - src_img.ndim
                for ax_i in range(src_img.ndim - 2):
                    role = src_info.axes[ax_i].role
                    d = offset + ax_i
                    if role in ('T', 'Z', 'C') and 0 <= d < len(src_step):
                        src_roles[role] = src_step[d]

            src_lead = src_step[:-2]
            for v in self._synced_viewers:
                if v is source:
                    continue
                try:
                    dst_step = list(v.dims.current_step)
                    nsteps = v.dims.nsteps
                    changed = False
                    dst_img = roi_mod.target_image(v)
                    dst_info = axes_mod.get(dst_img) if dst_img is not None else None
                    if src_roles and dst_info is not None and dst_img is not None:
                        offset = v.dims.ndim - dst_img.ndim
                        for ax_i in range(dst_img.ndim - 2):
                            role = dst_info.axes[ax_i].role
                            d = offset + ax_i
                            if role in src_roles and 0 <= d < len(dst_step):
                                hi = max(int(nsteps[d]) - 1, 0)
                                dst_step[d] = int(np.clip(src_roles[role], 0, hi))
                                changed = True
                    if not changed and src_lead and v.dims.ndim > 2:
                        # Fallback: align leading non-spatial axes from the right
                        dst_lead_len = v.dims.ndim - 2
                        k = min(len(src_lead), dst_lead_len)
                        for i in range(1, k + 1):
                            d = dst_lead_len - i
                            hi = max(int(nsteps[d]) - 1, 0)
                            dst_step[d] = int(np.clip(src_lead[-i], 0, hi))
                        changed = True
                    if changed:
                        v.dims.current_step = tuple(dst_step)
                except Exception:
                    pass
        finally:
            self._syncing = False

    def closeEvent(self, event) -> None:
        self._disconnect_all()
        try:
            self.tiki.windows.windows_changed.disconnect(self.refresh_windows)
        except Exception:
            pass
        super().closeEvent(event)
