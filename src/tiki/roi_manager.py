"""Analyze > Tools > ROI Manager, with Labels conversion and multi-ROI traces.

Like ImageJ's, the manager is global: its ROIs can be measured or plotted
on whichever image window is current. Selecting an entry makes it the
current selection in that window.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from napari.layers import Labels, Shapes
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QListWidget,
    QMenu,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from . import axes as axes_mod
from . import ops, style
from . import roi as roi_mod
from . import rois as R

OVERLAY_NAME = 'ROI Manager'
OVERLAY_COLOR = 'cyan'


class RoiManager(QWidget):
    def __init__(self, tiki):
        super().__init__(None, Qt.Window)
        style.apply(self)
        self.tiki = tiki
        self.rois: list[R.Roi] = []
        self._syncing = False
        self.setWindowTitle('ROI Manager')
        self.resize(330, 420)

        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list.itemSelectionChanged.connect(self._on_selection)
        self.list.itemDoubleClicked.connect(lambda _item: self._run('Rename', self.rename))

        buttons = QVBoxLayout()
        for text, slot, tip in (
            ('Add [Ctrl+T]', self.add_current, 'Add the current selection'),
            ('Update', self.update_selected, 'Replace the selected entry with the current selection'),
            ('Delete', self.delete, 'Delete selected entries (all if none selected)'),
            ('Rename…', self.rename, ''),
            ('Measure', self.measure, 'Measure selected (or all) ROIs on the current slice'),
            ('Multi Measure', self.multi_measure, 'Measure selected (or all) ROIs across every slice/frame'),
            ('Multi Plot', self.multi_plot, 'Mean trace of each ROI through the stack'),
            ('From Labels', self.from_labels, 'One ROI per object in the Labels layer (current slice)'),
            ('To Labels', self.to_labels, 'Rasterise ROIs into a new Labels layer'),
            ('Open…', self.open, 'Read ImageJ .roi / .zip'),
            ('Save…', self.save, 'Write ImageJ .roi / .zip'),
            ('Deselect', self.list.clearSelection, ''),
        ):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, s=slot, t=text: self._run(t.split(' [')[0], s))
            buttons.addWidget(b)

        more_btn = QPushButton('More ▸')
        more_btn.setToolTip('Boolean ROI operations (OR, AND, XOR)')
        more_menu = QMenu(more_btn)
        for label, op in (
            ('OR (Combine)', 'or'),
            ('AND (Intersect)', 'and'),
            ('XOR (Difference)', 'xor'),
        ):
            act = more_menu.addAction(label)
            act.triggered.connect(lambda _=False, o=op, lbl=label: self._run(lbl, lambda: self.combine(o)))
        more_btn.setMenu(more_menu)
        buttons.addWidget(more_btn)
        self.show_all = QCheckBox('Show All', checked=True)
        self.show_all.toggled.connect(lambda _: self.refresh_overlay())
        self.show_labels = QCheckBox('Labels', checked=True)
        self.show_labels.toggled.connect(lambda _: self.refresh_overlay())
        buttons.addWidget(self.show_all)
        buttons.addWidget(self.show_labels)
        buttons.addStretch()

        row = QHBoxLayout(self)
        row.addWidget(self.list, 1)
        row.addLayout(buttons)

    def _run(self, name, slot):
        self.tiki._run(name, slot)

    # ----------------------------------------------------------- helpers

    def _error(self, message):
        from .app import TikiError

        raise TikiError(message)

    def _targets(self) -> list[int]:
        """Selected rows, or every row if none are selected (ImageJ's rule)."""
        rows = sorted(i.row() for i in self.list.selectedIndexes())
        return rows or list(range(len(self.rois)))

    def _refresh_list(self, select: list[int] | None = None) -> None:
        self._syncing = True
        try:
            self.list.clear()
            for r in self.rois:
                self.list.addItem(r.name)
            for i in select or []:
                if 0 <= i < self.list.count():
                    self.list.item(i).setSelected(True)
        finally:
            self._syncing = False
        self.refresh_overlay()

    def add(self, rois: list[R.Roi]) -> None:
        start = len(self.rois)
        for r in rois:
            if not r.name:
                r.name = r.default_name(len(self.rois) + 1)
            self.rois.append(r)
        self._refresh_list()
        self.list.scrollToBottom()
        self.tiki.status(f'ROI Manager: {len(self.rois)} ROIs (+{len(self.rois) - start})')

    def _current_roi(self) -> R.Roi:
        viewer = self.tiki.windows.active
        if viewer is None:
            self._error('no image open')
        if self.tiki.tool == 'point':
            pts = roi_mod.points_layer(viewer, create=False)
            if pts is not None and len(pts.data):
                return R.Roi('', 'point', np.asarray(pts.data, dtype=float)[:, -2:].copy())
        current = roi_mod.current_shape(roi_mod.roi_layer(viewer, create=False))
        if current is None:
            pts = roi_mod.points_layer(viewer, create=False)
            if pts is not None and len(pts.data):
                return R.Roi('', 'point', np.asarray(pts.data, dtype=float)[:, -2:].copy())
            self._error('draw a selection first')
        verts, kind = current
        return R.Roi('', kind, np.asarray(verts)[:, -2:].copy())

    # ----------------------------------------------------------- actions

    def add_current(self) -> None:
        roi = self._current_roi()
        roi.name = roi.default_name(len(self.rois) + 1)
        self.add([roi])

    def update_selected(self) -> None:
        rows = sorted(i.row() for i in self.list.selectedIndexes())
        if len(rows) != 1:
            self._error('select exactly one entry to update')
        old = self.rois[rows[0]]
        new = self._current_roi()
        new.name = old.name
        new.position = old.position
        new.meta = dict(old.meta)
        self.rois[rows[0]] = new
        self._refresh_list(select=rows)

    def delete(self) -> None:
        rows = sorted(i.row() for i in self.list.selectedIndexes())
        if not rows:
            if not self.rois:
                return
            if QMessageBox.question(self, 'ROI Manager', f'Delete all {len(self.rois)} ROIs?') != QMessageBox.Yes:
                return
            rows = list(range(len(self.rois)))
        for i in reversed(rows):
            del self.rois[i]
        self._refresh_list()

    def rename(self) -> None:
        rows = sorted(i.row() for i in self.list.selectedIndexes())
        if len(rows) != 1:
            self._error('select one entry to rename')
        name, ok = QInputDialog.getText(self, 'Rename', 'Name:', text=self.rois[rows[0]].name)
        if ok and name:
            self.rois[rows[0]].name = name
            self._refresh_list(select=rows)

    def measure(self) -> None:
        viewer, image = self.tiki.require_image()
        if not self.rois:
            self._error('the ROI Manager is empty')
        plane = roi_mod.current_plane(viewer, image)
        index = roi_mod.current_index(viewer, image)
        scale_yx = (float(image.scale[-2]), float(image.scale[-1]))
        info = axes_mod.get(image)
        u = axes_mod.spatial_unit(info)
        new_units = {'Area': f'{u}²', 'Length': u, 'X': u, 'Y': u, 'Perim.': u, 'Feret': u} if u else {}
        self.tiki._sync_result_units(new_units)
        for i in self._targets():
            roi = self.rois[i]
            row = {'Label': image.name, 'ROI': roi.name}
            if image.ndim > 2:
                row['Slice'] = ','.join(str(j + 1) for j in index[:-2])
            row |= ops.mask_stats(
                plane,
                roi.mask(plane.shape),
                roi_mod.pixel_area(image),
                scale=scale_yx,
                include=self.tiki.measurements,
            )
            if roi.kind in ('line', 'path'):
                verts = np.asarray(roi.yx)[:, -2:] * np.asarray(scale_yx)
                row['Length'] = float(np.linalg.norm(np.diff(verts, axis=0), axis=1).sum())
                if roi.kind == 'path' and len(roi.yx) == 3:
                    row['Angle'] = ops.measure_angle(roi.yx, scale=scale_yx)
            self.tiki.results.add_row(row)
        self.tiki.show_results()

    def multi_measure(self) -> None:
        """Measure selected (or all) ROIs across every slice/frame of the active image."""
        viewer, image = self.tiki.require_image()
        if not self.rois:
            self._error('the ROI Manager is empty')
        if image.ndim <= 2:
            self.measure()
            return
        targets = self._targets()
        target_rois = [self.rois[i] for i in targets]
        shape2d = roi_mod.spatial_shape(image)
        scale_yx = (float(image.scale[-2]), float(image.scale[-1]))
        px_area = roi_mod.pixel_area(image)
        info = axes_mod.get(image)
        u = axes_mod.spatial_unit(info)
        new_units = {'Area': f'{u}²', 'Length': u, 'X': u, 'Y': u, 'Perim.': u, 'Feret': u} if u else {}
        self.tiki._sync_result_units(new_units)

        masks = [roi.mask(shape2d) for roi in target_rois]
        lengths = [
            float(np.linalg.norm(np.diff(np.asarray(roi.yx)[:, -2:] * np.asarray(scale_yx), axis=0), axis=1).sum())
            if roi.kind in ('line', 'path')
            else None
            for roi in target_rois
        ]
        angles = [
            ops.measure_angle(roi.yx, scale=scale_yx) if (roi.kind == 'path' and len(roi.yx) == 3) else None
            for roi in target_rois
        ]
        lead_shape = image.data.shape[: image.ndim - 2]
        indices = list(np.ndindex(*lead_shape))
        include = set(self.tiki.measurements)
        img_name = image.name
        is_rgb = bool(image.rgb)
        data = image.data

        def _compute(tick):
            out_rows: list[dict] = []
            total = len(indices)
            for s_idx, lead in enumerate(indices):
                plane = np.asarray(data[lead])
                if is_rgb:
                    plane = plane[..., :3].mean(axis=-1)
                slice_label = ','.join(str(j + 1) for j in lead)
                for roi, mask, length, angle in zip(target_rois, masks, lengths, angles):
                    row = {'Label': img_name, 'ROI': roi.name, 'Slice': slice_label}
                    row |= ops.mask_stats(plane, mask, px_area, scale=scale_yx, include=include)
                    if length is not None:
                        row['Length'] = length
                    if angle is not None:
                        row['Angle'] = angle
                    out_rows.append(row)
                if not tick(s_idx + 1, total):
                    return None
            return out_rows

        rows, cancelled = self.tiki.run_task('Multi Measure', len(indices), _compute)
        if cancelled or not rows:
            self.tiki.status('Multi Measure cancelled')
            return
        self.tiki.results.add_rows(rows)
        self.tiki.show_results()
        self.tiki.status(f'Multi Measure: {len(target_rois)} ROIs × {len(indices)} slices ({len(rows)} rows)')

    def combine(self, op: str) -> list[R.Roi]:
        """Apply boolean ``op`` ('or', 'and', 'xor') to selected (or all) ROIs."""
        viewer, image = self.tiki.require_image()
        rows = self._targets()
        if len(rows) < 2:
            self._error(f'{op.upper()} needs at least two ROIs selected (or in the manager)')
        shape2d = roi_mod.spatial_shape(image)
        selected_rois = [self.rois[i] for i in rows]
        combined = R.combine_rois(selected_rois, op, shape2d)
        if not combined:
            self._error(f'{op.upper()} produced an empty selection (no matching pixels)')
        self.add(combined)
        # Also display the first resulting polygon as the live selection on the image
        layer = self.tiki.roi_layer(viewer)
        layer.data = []
        for r in combined:
            layer.add(r.yx, shape_type=r.kind)
        self.tiki.status(f'ROI Manager {op.upper()}: combined {len(rows)} ROIs → {len(combined)} ROI(s)')
        return combined

    def multi_plot(self) -> None:
        viewer, image = self.tiki.require_image()
        rows = self._targets()
        if not rows:
            self._error('the ROI Manager is empty')
        shape2d = roi_mod.spatial_shape(image)
        masks = [self.rois[i].mask(shape2d) for i in rows]
        self.tiki.show_traces(viewer, image, [self.rois[i].name for i in rows], masks=masks)

    def from_labels(self) -> None:
        viewer, image = self.tiki.require_image()
        layer = self.tiki.labels_layer(viewer)
        plane = self.tiki.labels_plane(viewer, layer)
        rois = R.rois_from_labels(plane)
        if not rois:
            self._error(f'"{layer.name}" has no objects on this slice')
        self.add(rois)

    def to_labels(self) -> None:
        viewer, image = self.tiki.require_image()
        rows = self._targets()
        if not rows:
            self._error('the ROI Manager is empty')
        data = R.labels_from_rois([self.rois[i] for i in rows], roi_mod.spatial_shape(image))
        layer = Labels(data, name='ROI Manager labels', opacity=0.6, **_plane_kw(image))
        viewer.add_layer(layer)
        self.tiki.reapply_tool(viewer)
        self.tiki.status(f'{len(rows)} ROIs → Labels layer "{layer.name}" (ids in list order)')

    def open(self, path: str | None = None) -> None:
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, 'Open ROIs', str(Path.home()), 'ImageJ ROIs (*.roi *.zip)')
            if not path:
                return
        rois, skipped = R.load_imagej(path)
        self.add(rois)
        if skipped:
            self.tiki.status(f'Opened {len(rois)} ROIs; skipped {skipped} unsupported (composite/text) ROIs')

    def save(self, path: str | None = None) -> None:
        if not self.rois:
            self._error('the ROI Manager is empty')
        rows = self._targets()
        if path is None:
            default = 'RoiSet.zip' if len(rows) > 1 else f'{self.rois[rows[0]].name}.roi'
            path, _ = QFileDialog.getSaveFileName(self, 'Save ROIs', default, 'ImageJ ROIs (*.zip *.roi)')
            if not path:
                return
        saved = R.save_imagej(path, [self.rois[i] for i in rows])
        self.tiki.status(f'Saved {len(rows)} ROIs to {saved}')

    # ------------------------------------------------------- selection

    def _on_selection(self) -> None:
        if self._syncing:
            return
        rows = sorted(i.row() for i in self.list.selectedIndexes())
        viewer = self.tiki.windows.active
        img = roi_mod.target_image(viewer) if viewer is not None else None
        if len(rows) == 1 and viewer is not None and img is not None:
            roi = self.rois[rows[0]]
            if roi.kind == 'point':
                pts = roi_mod.points_layer(viewer)
                pts.data = np.asarray(roi.yx, dtype=float)[:, -2:].copy()
            else:
                layer = self.tiki.roi_layer(viewer)
                layer.data = []
                layer.add(roi.yx, shape_type=roi.kind)
            hpos = roi.meta.get('hyperstack_pos') if isinstance(roi.meta, dict) else None
            step = list(viewer.dims.current_step)
            nsteps = viewer.dims.nsteps
            changed = False
            if isinstance(hpos, dict) and hpos:
                info = axes_mod.get(img)
                dim_offset = viewer.dims.ndim - img.ndim
                for role, pos_val in hpos.items():
                    ax_idx = info.index(role)
                    if ax_idx is not None and ax_idx < img.ndim - 2:
                        d = dim_offset + ax_idx
                        if 0 <= d < len(step):
                            hi = max(int(nsteps[d]) - 1, 0) if d < len(nsteps) else max(int(pos_val), 0)
                            step[d] = int(np.clip(int(pos_val), 0, hi))
                            changed = True
            elif roi.position is not None:
                lead = viewer.dims.ndim - 2
                if len(roi.position) <= lead:
                    offset = lead - len(roi.position)
                    for i, pos_val in enumerate(roi.position):
                        d = offset + i
                        hi = max(int(nsteps[d]) - 1, 0) if d < len(nsteps) else max(int(pos_val), 0)
                        step[d] = int(np.clip(int(pos_val), 0, hi))
                    changed = True
            if changed:
                viewer.dims.current_step = tuple(step)
        self.refresh_overlay()

    # ---------------------------------------------------------- overlay

    def refresh_overlay(self, viewer=None) -> None:
        """Draw all manager ROIs (cyan, named) on the current image window."""
        viewer = viewer or self.tiki.windows.active
        for v in self.tiki.windows.viewers:
            if v is not viewer and OVERLAY_NAME in v.layers:
                v.layers.remove(OVERLAY_NAME)
        if viewer is None:
            return
        image = roi_mod.target_image(viewer)
        shapes = [r for r in self.rois if r.kind != 'point']
        if not self.isVisible() or not self.show_all.isChecked() or image is None or not shapes:
            if OVERLAY_NAME in viewer.layers:
                viewer.layers.remove(OVERLAY_NAME)
            return
        data = [r.yx for r in shapes]
        kinds = [r.kind for r in shapes]
        features = {'name': [r.name for r in shapes]}
        text = {'string': '{name}', 'color': OVERLAY_COLOR, 'size': 8, 'anchor': 'upper_left'} \
            if self.show_labels.isChecked() else None
        selected = viewer.layers.selection.active
        if OVERLAY_NAME in viewer.layers:
            viewer.layers.remove(OVERLAY_NAME)
        layer = Shapes(data, shape_type=kinds, name=OVERLAY_NAME, features=features, text=text,
                       edge_color=OVERLAY_COLOR, face_color='transparent', edge_width=1,
                       **_plane_kw(image))
        viewer.add_layer(layer)
        roi = roi_mod.roi_layer(viewer, create=False)
        if roi is not None:  # the live selection stays on top
            viewer.layers.move(viewer.layers.index(roi), len(viewer.layers))
        if selected is not None and selected in viewer.layers:
            viewer.layers.selection.active = selected

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh_overlay()

    def hideEvent(self, event):
        super().hideEvent(event)
        for v in self.tiki.windows.viewers:
            if OVERLAY_NAME in v.layers:
                v.layers.remove(OVERLAY_NAME)


def _plane_kw(image) -> dict:
    from . import axes as axes_mod

    return axes_mod.geometry(image, ndim=2)
