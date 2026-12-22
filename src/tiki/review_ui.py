"""Non-blocking Qt windows for human-in-the-loop feedback & candidate comparison.

Both ``HumanFeedbackWindow`` and ``CandidateComparisonWindow`` are non-modal so
the Qt event loop stays responsive and the scientist can freely pan, zoom,
scrub Z/T slices, draw ROIs, place points, or paint label corrections in any
open napari image window while responding to an agent.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import hitl as hitl_mod
from . import interaction as inter_mod
from . import style


class HumanFeedbackWindow(QMainWindow):
    """Non-modal scientific feedback panel for structured annotations, object triage & approvals."""

    def __init__(self, app, store: inter_mod.FeedbackStore):
        super().__init__(app)
        self._app = app
        self._store = store
        self.setWindowTitle('TIKI — Scientific Feedback & Review')
        self.resize(840, 580)
        style.apply(self)

        root = QWidget(self)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        hdr = QLabel(
            'Inspect images freely in napari, draw Points/ROIs or paint Labels as requested, '
            'classify objects below when listed, then submit your structured response.',
            root,
        )
        hdr.setWordWrap(True)
        hdr.setStyleSheet('color: #374151; font-size: 12px;')
        layout.addWidget(hdr)

        splitter = QSplitter(Qt.Horizontal, root)

        # Left: pending & recent requests list
        left = QWidget(splitter)
        llay = QVBoxLayout(left)
        llay.setContentsMargins(0, 0, 0, 0)
        llay.addWidget(QLabel('Requests', left))
        self.request_list = QListWidget(left)
        self.request_list.currentRowChanged.connect(self._on_select_request)
        llay.addWidget(self.request_list, 1)
        splitter.addWidget(left)

        # Right: active request details, per-object table, & annotation controls
        right = QWidget(splitter)
        rlay = QVBoxLayout(right)
        rlay.setContentsMargins(4, 0, 0, 0)
        rlay.setSpacing(6)

        self.prompt_label = QLabel('Select a request on the left.', right)
        self.prompt_label.setWordWrap(True)
        self.prompt_label.setStyleSheet('font-weight: 600; font-size: 13px;')
        rlay.addWidget(self.prompt_label)

        self.meta_label = QLabel('', right)
        self.meta_label.setStyleSheet('color: #6b7280; font-size: 11px;')
        rlay.addWidget(self.meta_label)

        # Per-object classification table (shown automatically for classify_objects requests)
        self.object_table_label = QLabel(
            'Objects to classify (click row to zoom in napari; keys: 1=Pos  2=FP  3=Merged  4=Split  5=Artefact  U=Uncertain  Space=Next):',
            right,
        )
        self.object_table_label.setWordWrap(True)
        self.object_table_label.setStyleSheet('font-weight: 600; font-size: 11px;')
        self.object_table_label.setVisible(False)
        rlay.addWidget(self.object_table_label)

        self.object_table = QTableWidget(0, 5, right)
        self.object_table.setHorizontalHeaderLabels(['Label ID', 'Area (px)', 'Centroid (y, x)', 'Why Flagged', 'Classification'])
        self.object_table.verticalHeader().setVisible(False)
        self.object_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.object_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self.object_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.object_table.setSelectionMode(QTableWidget.SingleSelection)
        self.object_table.currentCellChanged.connect(self._on_object_row_changed)
        self.object_table.setMaximumHeight(185)
        self.object_table.setVisible(False)
        rlay.addWidget(self.object_table)
        self._object_combos: dict[int, QComboBox] = {}
        self._object_rows: list[dict[str, Any]] = []

        cat_row = QHBoxLayout()
        cat_row.addWidget(QLabel('Category:', right))
        self.category_combo = QComboBox(right)
        for cat in inter_mod.ANNOTATION_CATEGORIES:
            self.category_combo.addItem(cat.replace('_', ' '), cat)
        cat_row.addWidget(self.category_combo, 1)

        self.custom_cat_edit = QLineEdit(right)
        self.custom_cat_edit.setPlaceholderText('Custom category (optional)')
        cat_row.addWidget(self.custom_cat_edit, 1)
        rlay.addLayout(cat_row)

        choice_row = QHBoxLayout()
        choice_row.addWidget(QLabel('Choice:', right))
        self.choice_combo = QComboBox(right)
        choice_row.addWidget(self.choice_combo, 1)
        self.arm_btn = QPushButton('Arm Drawing Tool', right)
        self.arm_btn.setToolTip('Switch to the target window and arm a color-coded napari annotation layer.')
        self.arm_btn.clicked.connect(self._on_arm_tool)
        choice_row.addWidget(self.arm_btn)
        self.capture_btn = QPushButton('Capture Points / ROIs', right)
        self.capture_btn.clicked.connect(self._on_capture_annotations)
        choice_row.addWidget(self.capture_btn)
        self.export_btn = QPushButton('Export…', right)
        self.export_btn.setToolTip('Export human annotations to GeoJSON, CSV, or calibrated Labels TIFF.')
        self.export_btn.clicked.connect(self._on_export_annotations)
        choice_row.addWidget(self.export_btn)
        rlay.addLayout(choice_row)

        self.comment_edit = QPlainTextEdit(right)
        self.comment_edit.setPlaceholderText('Optional scientific notes, biological rationale, or region comments…')
        self.comment_edit.setMaximumHeight(100)
        rlay.addWidget(self.comment_edit)

        self.captured_label = QLabel('Captured annotations: 0', right)
        self.captured_label.setStyleSheet('color: #1f2937; font-size: 11px;')
        rlay.addWidget(self.captured_label)

        btn_row = QHBoxLayout()
        self.approve_btn = QPushButton('Submit / Approve', right)
        self.approve_btn.clicked.connect(lambda: self._resolve('completed', approved=True))
        self.uncertain_btn = QPushButton('Mark Uncertain', right)
        self.uncertain_btn.clicked.connect(lambda: self._resolve('uncertain', approved=False))
        self.defer_btn = QPushButton('Defer', right)
        self.defer_btn.clicked.connect(lambda: self._resolve('deferred', approved=False))
        self.cancel_btn = QPushButton('Reject / Cancel', right)
        self.cancel_btn.clicked.connect(lambda: self._resolve('cancelled', approved=False))
        for b in (self.approve_btn, self.uncertain_btn, self.defer_btn, self.cancel_btn):
            btn_row.addWidget(b)
        rlay.addLayout(btn_row)
        rlay.addStretch(1)

        splitter.addWidget(right)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        layout.addWidget(splitter, 1)

        self.setCentralWidget(root)
        self._request_ids: list[str] = []
        self._store.add_listener(self.refresh)
        self.refresh()

    def _current_request(self) -> inter_mod.FeedbackRequest | None:
        row = self.request_list.currentRow()
        if 0 <= row < len(self._request_ids):
            try:
                return self._store.get_request(self._request_ids[row])
            except Exception:
                return None
        return None

    def refresh(self) -> None:
        cur_id = self._current_request().request_id if self._current_request() else None
        self.request_list.blockSignals(True)
        self.request_list.clear()
        self._request_ids = []
        reqs = list(reversed(self._store.list_requests()))
        select_row = -1
        for i, req in enumerate(reqs):
            tag = f'[{req.status.upper()}] {req.request_type}: {req.prompt[:42]}'
            item = QListWidgetItem(tag)
            self.request_list.addItem(item)
            self._request_ids.append(req.request_id)
            if req.request_id == cur_id:
                select_row = i
        self.request_list.blockSignals(False)
        if select_row >= 0:
            self.request_list.setCurrentRow(select_row)
        elif self._request_ids:
            self.request_list.setCurrentRow(0)
        self._on_select_request(self.request_list.currentRow())

    def select_request(self, request_id: str) -> None:
        self.refresh()
        if request_id in self._request_ids:
            self.request_list.setCurrentRow(self._request_ids.index(request_id))

    def _populate_object_table(self, req: inter_mod.FeedbackRequest | None) -> None:
        self.object_table.blockSignals(True)
        self.object_table.setRowCount(0)
        self._object_combos.clear()
        self._object_rows = []
        objs = list((req.metadata or {}).get('objects') or []) if req is not None else []
        if not objs and req is not None and req.target_label_ids:
            objs = [{'label_id': lid, 'area_px': '-', 'centroid_yx': None} for lid in req.target_label_ids]
        visible = bool(objs)
        self.object_table_label.setVisible(visible)
        self.object_table.setVisible(visible)
        if not visible:
            self.object_table.blockSignals(False)
            return
        cats = list(req.allowed_categories or inter_mod.ANNOTATION_CATEGORIES)
        existing = dict(req.object_classifications or {})
        self.object_table.setRowCount(len(objs))
        for row, obj in enumerate(objs):
            lid = int(obj['label_id'])
            self._object_rows.append(obj)
            self.object_table.setItem(row, 0, QTableWidgetItem(str(lid)))
            self.object_table.setItem(row, 1, QTableWidgetItem(str(obj.get('area_px', '-'))))
            cent = obj.get('centroid_yx')
            c_txt = f'({cent[0]:.1f}, {cent[1]:.1f})' if isinstance(cent, (list, tuple)) and len(cent) >= 2 else '-'
            self.object_table.setItem(row, 2, QTableWidgetItem(c_txt))
            reasons = obj.get('reasons') or []
            r_txt = ', '.join(str(r) for r in reasons) if reasons else '-'
            self.object_table.setItem(row, 3, QTableWidgetItem(r_txt))
            combo = QComboBox(self.object_table)
            combo.addItem('(unclassified)', '')
            for cat in cats:
                combo.addItem(cat.replace('_', ' '), cat)
            prev = existing.get(str(lid), '')
            idx = combo.findData(prev)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            self.object_table.setCellWidget(row, 4, combo)
            self._object_combos[lid] = combo
        self.object_table.blockSignals(False)
        if objs:
            self.object_table.setCurrentCell(0, 0)

    def _zoom_to_object_row(self, row: int) -> None:
        if not (0 <= row < len(self._object_rows)):
            return
        obj = self._object_rows[row]
        req = self._current_request()
        cent = obj.get('centroid_yx')
        lid = int(obj['label_id'])
        try:
            viewer, img, lbl = hitl_mod._resolve_viewer_and_layers(
                self._app,
                window=req.window_title if req and req.window_title else None,
                labels_layer=req.layer_name if req and req.layer_name else None,
            )
            if lbl is not None:
                lbl.selected_label = lid
            if isinstance(cent, (list, tuple)) and len(cent) >= 2:
                ref_ly = lbl if lbl is not None else img
                scale = tuple(float(s) for s in (ref_ly.scale[-2:] if ref_ly is not None else (1.0, 1.0)))
                cam = getattr(getattr(viewer, 'scene', None), 'camera', None) or viewer.camera
                cur_center = list(cam.center)
                cur_center[-2] = float(cent[0]) * scale[0]
                cur_center[-1] = float(cent[1]) * scale[1]
                cam.center = tuple(cur_center)
        except Exception:
            pass

    def _on_object_row_changed(self, row: int, _col: int, _prev_row: int, _prev_col: int) -> None:
        self._zoom_to_object_row(row)

    def classify_current_object_shortcut(self, category: str) -> bool:
        """Apply ``category`` to the selected object table row and advance to the next row."""
        if not self.object_table.isVisible() or not self._object_rows:
            return False
        row = self.object_table.currentRow()
        if row < 0:
            row = 0
        lid = int(self._object_rows[row]['label_id'])
        combo = self._object_combos.get(lid)
        if combo is None:
            return False
        idx = combo.findData(category)
        if idx < 0:
            return False
        combo.setCurrentIndex(idx)
        next_row = min(row + 1, len(self._object_rows) - 1)
        if next_row != row:
            self.object_table.setCurrentCell(next_row, 0)
        return True

    def keyPressEvent(self, event) -> None:  # noqa: N802
        focus_w = self.focusWidget()
        if not isinstance(focus_w, (QLineEdit, QPlainTextEdit)) and self.object_table.isVisible() and self._object_rows:
            key = event.key()
            key_map = {
                Qt.Key_1: 'positive_example',
                Qt.Key_2: 'false_positive',
                Qt.Key_3: 'merged_objects',
                Qt.Key_4: 'split_object',
                Qt.Key_5: 'artefact',
                Qt.Key_U: 'uncertain',
            }
            if key in key_map:
                if self.classify_current_object_shortcut(key_map[key]):
                    event.accept()
                    return
            elif key == Qt.Key_Space:
                row = self.object_table.currentRow()
                next_row = (row + 1) % len(self._object_rows)
                self.object_table.setCurrentCell(next_row, 0)
                event.accept()
                return
        super().keyPressEvent(event)

    def _on_arm_tool(self) -> None:
        req = self._current_request()
        if req is None:
            return
        cat = str(self.category_combo.currentData() or 'positive_example')
        res = hitl_mod.prepare_annotation_layer(self._app, req, category=cat)
        if res.get('armed') and hasattr(self._app, 'status'):
            self._app.status(f"Armed {res.get('tool')} on {res.get('layer')} ({res.get('window')})")

    def _on_export_annotations(self) -> None:
        req = self._current_request()
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            'Export Human Annotations',
            'annotations.geojson',
            'GeoJSON (*.geojson);;CSV Table (*.csv);;Calibrated Labels TIFF (*.tif)',
        )
        if not path:
            return
        fmt = 'csv' if 'CSV' in selected_filter or path.lower().endswith('.csv') else (
            'labels_tiff' if 'TIFF' in selected_filter or path.lower().endswith(('.tif', '.tiff')) else 'geojson'
        )
        res = hitl_mod.export_annotations(
            self._app,
            path,
            fmt=fmt,
            request_id=req.request_id if req else None,
        )
        if hasattr(self._app, 'status'):
            self._app.status(f"Exported annotations ({res['format']}) to {res['path']}")

    def collect_object_classifications(self) -> dict[str, str]:
        """Return ``{str(label_id): category}`` for all classified rows in the object table."""
        out: dict[str, str] = {}
        for lid, combo in self._object_combos.items():
            val = str(combo.currentData() or '').strip()
            if val:
                out[str(lid)] = val
        return out

    def _on_select_request(self, row: int) -> None:
        req = self._current_request()
        self._populate_object_table(req)
        if req is None:
            self.prompt_label.setText('No active feedback requests.')
            self.meta_label.setText('')
            self.choice_combo.clear()
            self.captured_label.setText('Captured annotations: 0')
            return
        self.prompt_label.setText(req.prompt)
        self.meta_label.setText(
            f'ID: {req.request_id}  •  Type: {req.request_type}  •  Status: {req.status}  •  '
            f'Layer: {req.layer_name or "-"} (rev {req.layer_revision})'
        )
        self.choice_combo.clear()
        if req.choices:
            self.choice_combo.addItems(req.choices)
            self.choice_combo.setEnabled(True)
        else:
            self.choice_combo.addItem('(free-form / visual annotation)')
            self.choice_combo.setEnabled(False)
        self.captured_label.setText(f'Captured annotations: {len(req.annotations)}')

    def _on_capture_annotations(self) -> None:
        req = self._current_request()
        viewer = self._app.windows.active
        if viewer is None:
            return
        cat = str(self.category_combo.currentData() or 'positive_example')
        custom = self.custom_cat_edit.text().strip() or None
        comment = self.comment_edit.toPlainText().strip()
        anns = inter_mod.collect_current_viewer_annotations(
            self._app,
            viewer,
            category=cat,
            custom_category=custom,
            comment=comment,
            analysis_step=req.analysis_step if req else '',
            request_id=req.request_id if req else None,
        )
        for ann in anns:
            self._store.add_annotation(ann)
        self.refresh()

    def _resolve(self, status: str, *, approved: bool) -> None:
        req = self._current_request()
        if req is None:
            return
        choice = self.choice_combo.currentText() if req.choices else None
        comment = self.comment_edit.toPlainText().strip()
        obj_cls = self.collect_object_classifications()
        viewer = self._app.windows.active
        anns: list[inter_mod.StructuredAnnotation] = []
        if status == 'completed' and viewer is not None:
            cat = str(self.category_combo.currentData() or 'positive_example')
            fresh = inter_mod.collect_current_viewer_annotations(
                self._app,
                viewer,
                category=cat,
                custom_category=self.custom_cat_edit.text().strip() or None,
                comment=comment,
                analysis_step=req.analysis_step,
                request_id=req.request_id,
            )
            # Deduplicate against annotations already manually captured on this request
            existing_sigs = {
                (a.get('category'), a.get('kind'), str(a.get('coordinates')))
                for a in (req.annotations or [])
            }
            anns = [
                a for a in fresh
                if (a.category, a.kind, str(a.coordinates)) not in existing_sigs
            ]
        self._store.resolve_request(
            req.request_id,
            status=status,
            approved=approved,
            decision=status,
            selected_choice=choice,
            object_classifications=obj_cls if obj_cls else None,
            annotations=anns,
            comment=comment,
        )
        self.comment_edit.clear()
        self.refresh()


class CandidateComparisonWindow(QMainWindow):
    """Non-modal side-by-side candidate viewer with synchronized zoom, opacity, and diff maps.

    Updates overlay opacity in-place (preserving zoomed axes with zero figure
    teardown) and restores synchronized zoom/pan when toggling the disagreement map.
    """

    def __init__(
        self,
        app,
        store: inter_mod.FeedbackStore,
        request_id: str,
        raw_plane: np.ndarray,
        candidate_planes: list[np.ndarray],
        candidate_records: list[dict[str, Any]],
        *,
        title: str = 'TIKI — Candidate Comparison',
    ):
        super().__init__(app)
        self._app = app
        self._store = store
        self._request_id = request_id
        self._raw = np.asarray(raw_plane)
        self._planes = [np.asarray(p) for p in candidate_planes]
        self._records = list(candidate_records)
        self._opacity = 0.55
        self._show_diff = False
        self._syncing_axes = False
        self._axes: list[Any] = []
        self._overlay_artists: list[Any] = []
        self._overlay_bases: list[tuple[np.ndarray, np.ndarray]] = [
            self._build_overlay_base(p) for p in self._planes
        ]
        self._diff_map = inter_mod.compute_difference_map(self._planes)
        self._summary = inter_mod.summarize_candidate_planes(self._planes)

        self.setWindowTitle(title)
        self.resize(1040, 680)
        style.apply(self)

        root = QWidget(self)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # Controls bar
        bar = QHBoxLayout()
        bar.addWidget(QLabel('Overlay opacity:', root))
        self.opacity_slider = QSlider(Qt.Horizontal, root)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(int(self._opacity * 100))
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)
        self.opacity_slider.setFixedWidth(140)
        bar.addWidget(self.opacity_slider)

        self.diff_checkbox = QCheckBox('Show Disagreement Map', root)
        self.diff_checkbox.setEnabled(self._diff_map is not None)
        self.diff_checkbox.toggled.connect(self._on_diff_toggled)
        bar.addWidget(self.diff_checkbox)

        self.mark_region_cb = QCheckBox('Click to Mark Region Note', root)
        self.mark_region_cb.setToolTip('When checked, clicking any candidate panel records a spatial region_feedback annotation at that (y, x) location')
        bar.addWidget(self.mark_region_cb)

        self.reset_zoom_btn = QPushButton('Reset Synced Zoom', root)
        self.reset_zoom_btn.clicked.connect(self._reset_zoom)
        bar.addWidget(self.reset_zoom_btn)
        bar.addStretch(1)

        bar.addWidget(QLabel('Select candidate:', root))
        self.pick_combo = QComboBox(root)
        for i, rec in enumerate(self._records, 1):
            self.pick_combo.addItem(f"#{i}: {rec.get('label', rec.get('layer_name', f'Candidate {i}'))}", i)
        bar.addWidget(self.pick_combo)
        layout.addLayout(bar)

        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
        from matplotlib.figure import Figure

        self._fig = Figure(figsize=(9.5, 4.2), tight_layout=True)
        self._canvas = FigureCanvasQTAgg(self._fig)
        self._canvas.mpl_connect('button_press_event', self._on_canvas_click)
        self._region_annotations: list[inter_mod.StructuredAnnotation] = []
        self._toolbar = NavigationToolbar2QT(self._canvas, root)
        layout.addWidget(self._toolbar)
        layout.addWidget(self._canvas, 3)

        # Summary & ranking table
        self.table = QTableWidget(len(self._records), 6, root)
        self.table.setHorizontalHeaderLabels(['#', 'Candidate', 'Objects', 'FG %', 'Median Area (px)', 'Rank'])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self._rank_spins: list[QSpinBox] = []
        cand_stats = self._summary.get('candidates') or []
        for idx, rec in enumerate(self._records):
            st = cand_stats[idx] if idx < len(cand_stats) else {}
            self.table.setItem(idx, 0, QTableWidgetItem(f'#{idx + 1}'))
            self.table.setItem(idx, 1, QTableWidgetItem(str(rec.get('label') or rec.get('layer_name', ''))))
            self.table.setItem(idx, 2, QTableWidgetItem(str(st.get('num_objects', '-'))))
            fg = st.get('foreground_fraction')
            self.table.setItem(idx, 3, QTableWidgetItem(f'{fg * 100:.1f}%' if isinstance(fg, (int, float)) else '-'))
            med = st.get('area_median_px')
            self.table.setItem(idx, 4, QTableWidgetItem(f'{med:.1f}' if isinstance(med, (int, float)) else '-'))
            spin = QSpinBox(root)
            spin.setRange(1, max(1, len(self._records)))
            spin.setValue(idx + 1)
            self._rank_spins.append(spin)
            self.table.setCellWidget(idx, 5, spin)
        self.table.setMaximumHeight(140)
        layout.addWidget(self.table, 1)

        self.comment_edit = QLineEdit(root)
        self.comment_edit.setPlaceholderText('Optional region-specific notes or rationale (e.g. "#2 splits dense cluster cleanly")…')
        layout.addWidget(self.comment_edit)

        action_row = QHBoxLayout()
        self.accept_btn = QPushButton('Accept Selected Candidate', root)
        self.accept_btn.clicked.connect(self._on_accept)
        self.rank_btn = QPushButton('Submit Ranking Only', root)
        self.rank_btn.clicked.connect(self._on_submit_ranking)
        self.reject_all_btn = QPushButton('Reject All Candidates', root)
        self.reject_all_btn.clicked.connect(self._on_reject_all)
        self.uncertain_btn = QPushButton('Uncertain / Defer', root)
        self.uncertain_btn.clicked.connect(self._on_uncertain)
        for b in (self.accept_btn, self.rank_btn, self.reject_all_btn, self.uncertain_btn):
            action_row.addWidget(b)
        layout.addLayout(action_row)

        self.setCentralWidget(root)
        self._redraw()

    def _build_overlay_base(self, plane: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Precompute ``(rgba_buffer, fg_mask)`` once so opacity changes are O(1) in-place."""
        arr = np.asarray(plane)
        h, w = arr.shape[:2]
        rgba = np.zeros((h, w, 4), dtype=np.float32)
        if np.issubdtype(arr.dtype, np.integer):
            mask = arr > 0
            if np.any(mask):
                ids = arr[mask].astype(np.int64)
                rgba[mask, 0] = (((ids * 67 + 90) % 200) + 55) / 255.0
                rgba[mask, 1] = (((ids * 131 + 140) % 200) + 55) / 255.0
                rgba[mask, 2] = (((ids * 197 + 40) % 200) + 55) / 255.0
        else:
            mask = np.ones((h, w), dtype=bool)
            lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
            norm = (arr.astype(np.float32) - lo) / max(hi - lo, 1e-12)
            rgba[..., 0] = np.clip(norm, 0, 1)
            rgba[..., 1] = np.clip(norm * 0.5, 0, 1)
        return rgba, mask

    def _overlay_rgba(self, idx: int) -> np.ndarray:
        rgba, mask = self._overlay_bases[idx]
        rgba[..., 3] = 0.0
        rgba[mask, 3] = self._opacity
        return rgba

    def _sync_limits(self, source_ax) -> None:
        if self._syncing_axes:
            return
        self._syncing_axes = True
        try:
            xlim = source_ax.get_xlim()
            ylim = source_ax.get_ylim()
            for ax in self._axes:
                if ax is not source_ax:
                    ax.set_xlim(xlim)
                    ax.set_ylim(ylim)
            self._canvas.draw_idle()
        finally:
            self._syncing_axes = False

    def _redraw(self, *, preserve_limits: tuple[tuple[float, float], tuple[float, float]] | None = None) -> None:
        self._fig.clear()
        self._axes = []
        self._overlay_artists = []
        n = len(self._planes)
        extra = 1 if (self._show_diff and self._diff_map is not None) else 0
        total = max(1, n + extra)
        raw_disp = self._raw
        if raw_disp.ndim == 2:
            lo, hi = np.nanpercentile(raw_disp.astype(np.float64), [1, 99]) if raw_disp.size else (0, 1)
            if hi <= lo:
                hi = lo + 1.0
        else:
            lo, hi = None, None

        for i in range(n):
            ax = self._fig.add_subplot(1, total, i + 1)
            if raw_disp.ndim == 2:
                ax.imshow(raw_disp, cmap='gray', vmin=lo, vmax=hi)
            else:
                ax.imshow(raw_disp)
            art = ax.imshow(self._overlay_rgba(i))
            self._overlay_artists.append(art)
            rec = self._records[i] if i < len(self._records) else {}
            st = (self._summary.get('candidates') or [{}])[i] if i < len(self._summary.get('candidates') or []) else {}
            n_obj = st.get('num_objects')
            subtitle = f' ({n_obj} obj)' if n_obj is not None else ''
            ax.set_title(f"#{i + 1}: {rec.get('label', f'Cand {i + 1}')}{subtitle}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            self._axes.append(ax)

        if extra and self._diff_map is not None:
            ax = self._fig.add_subplot(1, total, total)
            if self._diff_map.dtype == np.uint8:
                rgb = np.zeros(self._diff_map.shape + (3,), dtype=np.float32)
                rgb[self._diff_map == 1] = (0.2, 0.85, 0.35)
                rgb[self._diff_map == 2] = (0.95, 0.2, 0.75)
                ax.imshow(rgb)
                ax.set_title('Disagreement (magenta)', fontsize=9)
            else:
                ax.imshow(self._diff_map, cmap='magma')
                ax.set_title('Candidate Std Dev', fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            self._axes.append(ax)

        if preserve_limits is not None:
            xlim, ylim = preserve_limits
            self._syncing_axes = True
            try:
                for ax in self._axes:
                    ax.set_xlim(xlim)
                    ax.set_ylim(ylim)
            finally:
                self._syncing_axes = False

        for ax in self._axes:
            ax.callbacks.connect('xlim_changed', self._sync_limits)
            ax.callbacks.connect('ylim_changed', self._sync_limits)
        self._canvas.draw_idle()

    def _on_opacity_changed(self, value: int) -> None:
        """Update overlay alpha in-place without rebuilding axes or losing zoom."""
        self._opacity = float(value) / 100.0
        for i, art in enumerate(self._overlay_artists):
            art.set_data(self._overlay_rgba(i))
        self._canvas.draw_idle()

    def _on_diff_toggled(self, checked: bool) -> None:
        """Toggle disagreement panel while preserving the current zoomed view."""
        saved = (self._axes[0].get_xlim(), self._axes[0].get_ylim()) if self._axes else None
        self._show_diff = bool(checked)
        self._redraw(preserve_limits=saved)

    def record_region_click(self, candidate_idx: int, y: float, x: float, note: str = '') -> inter_mod.StructuredAnnotation:
        """Record a spatial region-specific feedback annotation on a candidate panel."""
        rec = self._records[candidate_idx] if 0 <= candidate_idx < len(self._records) else {}
        ann = inter_mod.StructuredAnnotation(
            category='incorrect_boundary',
            kind='region_feedback',
            window_title=rec.get('window_title'),
            layer_id=rec.get('layer_id'),
            layer_name=rec.get('layer_name'),
            layer_revision=rec.get('layer_revision'),
            coordinates=[[float(y), float(x)]],
            comment=note or self.comment_edit.text().strip() or f'Region flagged on candidate #{candidate_idx + 1}',
            request_id=self._request_id,
        )
        self._region_annotations.append(ann)
        self._store.add_annotation(ann)
        if 0 <= candidate_idx < len(self._axes):
            self._axes[candidate_idx].plot([x], [y], marker='+', color='#facc15', markersize=10, markeredgewidth=1.8)
            self._canvas.draw_idle()
        return ann

    def _on_canvas_click(self, event) -> None:
        if not self.mark_region_cb.isChecked():
            return
        if event.inaxes is None or event.xdata is None or event.ydata is None:
            return
        if event.inaxes in self._axes[: len(self._records)]:
            idx = self._axes.index(event.inaxes)
            self.record_region_click(idx, float(event.ydata), float(event.xdata))

    def _reset_zoom(self) -> None:
        if not self._axes:
            return
        h, w = self._raw.shape[:2]
        self._syncing_axes = True
        try:
            for ax in self._axes:
                ax.set_xlim(-0.5, w - 0.5)
                ax.set_ylim(h - 0.5, -0.5)
            self._canvas.draw_idle()
        finally:
            self._syncing_axes = False

    def _current_ranking(self) -> list[int]:
        pairs = [(spin.value(), idx + 1) for idx, spin in enumerate(self._rank_spins)]
        pairs.sort(key=lambda p: (p[0], p[1]))
        return [cand_num for _, cand_num in pairs]

    def _on_accept(self) -> None:
        chosen = int(self.pick_combo.currentData() or 1)
        self._store.resolve_request(
            self._request_id,
            status='completed',
            approved=True,
            decision='accepted',
            selected_candidate=chosen,
            ranking=self._current_ranking(),
            comment=self.comment_edit.text().strip(),
        )
        self.close()

    def _on_submit_ranking(self) -> None:
        ranking = self._current_ranking()
        self._store.resolve_request(
            self._request_id,
            status='completed',
            approved=True,
            decision='ranked',
            selected_candidate=ranking[0] if ranking else None,
            ranking=ranking,
            comment=self.comment_edit.text().strip(),
        )
        self.close()

    def _on_reject_all(self) -> None:
        self._store.resolve_request(
            self._request_id,
            status='completed',
            approved=False,
            decision='rejected_all',
            selected_candidate=None,
            ranking=[],
            comment=self.comment_edit.text().strip(),
        )
        self.close()

    def _on_uncertain(self) -> None:
        self._store.resolve_request(
            self._request_id,
            status='uncertain',
            approved=False,
            decision='uncertain',
            comment=self.comment_edit.text().strip(),
        )
        self.close()
