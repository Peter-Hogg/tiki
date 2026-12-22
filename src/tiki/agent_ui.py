"""Agent Activity, Reproducibility, Working Memory, Contracts & Autonomy UI."""

from __future__ import annotations

import json
from typing import Any

from qtpy.QtCore import Qt
from qtpy.QtGui import QColor, QFont
from qtpy.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from . import autonomy as autonomy_mod
from . import contracts as contracts_mod
from . import reproducibility as repro_mod
from . import style

_MODE_LABELS = [
    ('readonly', 'Read-Only (inspect & view)'),
    ('api', 'TIKI API Only (no arbitrary Python)'),
    ('exec', 'Full Python Execution'),
]


def _format_diff(diff: dict[str, Any] | None) -> str:
    if not diff:
        return ''
    parts: list[str] = []
    added = diff.get('layers_added') or []
    removed = diff.get('layers_removed') or []
    w_added = diff.get('windows_added') or []
    rois_d = int(diff.get('rois_delta') or 0)
    rows_d = int(diff.get('results_rows_delta') or 0)
    if w_added:
        parts.append(f'+win({", ".join(w_added)})')
    if added:
        parts.append(f'+layer({", ".join(added)})')
    if removed:
        parts.append(f'-layer({", ".join(removed)})')
    if rois_d:
        parts.append(f'{rois_d:+d} ROI')
    if rows_d:
        parts.append(f'{rows_d:+d} rows')
    return '; '.join(parts)


def _format_entry_detail(entry: dict[str, Any]) -> str:
    sections: list[str] = []
    detail = entry.get('detail') or entry.get('summary') or ''
    if detail:
        sections.append(str(detail))
    output = entry.get('output')
    if output:
        sections.append(f'--- Output ---\n{output}')
    error = entry.get('error')
    if error:
        sections.append(f'--- Error ---\n{error}')
    return '\n\n'.join(sections)


class AgentActivityWindow(QMainWindow):
    """Live audit trail, reproducibility manager, working memory, contracts & autonomy controls."""

    def __init__(self, app):
        super().__init__(app)
        self._app = app
        self._entries: list[dict[str, Any]] = []
        self.setWindowTitle('TIKI — Agent Activity & Scientific Provenance')
        self.resize(900, 580)
        style.apply(self)

        root = QWidget(self)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # Top control bar (kept backwards-compatible with existing attribute names!)
        bar = QHBoxLayout()
        bar.setSpacing(6)

        self.status_label = QLabel('Bridge: off', self)
        self.status_label.setStyleSheet('font-weight: 600;')
        bar.addWidget(self.status_label)
        bar.addStretch(1)

        bar.addWidget(QLabel('Permissions:', self))
        self.mode_combo = QComboBox(self)
        for key, label in _MODE_LABELS:
            self.mode_combo.addItem(label, key)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        bar.addWidget(self.mode_combo)

        bar.addWidget(QLabel('Autonomy:', self))
        self.autonomy_combo = QComboBox(self)
        for amode in autonomy_mod.AUTONOMY_MODES:
            self.autonomy_combo.addItem(amode.title(), amode)
        self.autonomy_combo.currentIndexChanged.connect(self._on_autonomy_changed)
        bar.addWidget(self.autonomy_combo)

        self.pause_btn = QPushButton('Pause Agent', self)
        self.pause_btn.setCheckable(True)
        self.pause_btn.toggled.connect(self._on_pause_toggled)
        bar.addWidget(self.pause_btn)

        self.undo_btn = QPushButton('Undo Last', self)
        self.undo_btn.clicked.connect(self._on_undo)
        bar.addWidget(self.undo_btn)

        self.clear_btn = QPushButton('Clear', self)
        self.clear_btn.clicked.connect(self._on_clear)
        bar.addWidget(self.clear_btn)

        layout.addLayout(bar)

        self.repro_banner = QLabel('', self)
        self.repro_banner.setStyleSheet(
            'background: #fef3c7; color: #92400e; border: 1px solid #f59e0b; '
            'border-radius: 3px; padding: 4px 8px; font-size: 11px;'
        )
        self.repro_banner.setVisible(False)
        layout.addWidget(self.repro_banner)

        self.tabs = QTabWidget(self)
        layout.addWidget(self.tabs, 1)

        mono = QFont('Monospace')
        mono.setStyleHint(QFont.Monospace)
        mono.setPointSize(9)

        # Tab 1: Activity Log (preserves self.table & self.detail_view)
        tab_act = QWidget(self)
        act_lay = QVBoxLayout(tab_act)
        act_lay.setContentsMargins(4, 4, 4, 4)
        splitter = QSplitter(Qt.Vertical, tab_act)

        self.table = QTableWidget(0, 7, tab_act)
        self.table.setHorizontalHeaderLabels(['Time', 'Client', 'Tool', 'Summary', 'Changes', 'ms', 'Status'])
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.Interactive)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(6, QHeaderView.ResizeToContents)
        self.table.currentCellChanged.connect(self._on_row_selected)
        splitter.addWidget(self.table)

        detail_box = QWidget(tab_act)
        detail_layout = QVBoxLayout(detail_box)
        detail_layout.setContentsMargins(0, 4, 0, 0)
        detail_layout.setSpacing(3)
        self.detail_label = QLabel('Command / Code Inspector', detail_box)
        self.detail_label.setStyleSheet('font-weight: 600; color: #4b5563;')
        detail_layout.addWidget(self.detail_label)

        self.detail_view = QPlainTextEdit(detail_box)
        self.detail_view.setReadOnly(True)
        self.detail_view.setPlaceholderText('Select a row above to inspect the exact command, Python code, and output.')
        self.detail_view.setFont(mono)
        detail_layout.addWidget(self.detail_view, 1)
        splitter.addWidget(detail_box)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        act_lay.addWidget(splitter, 1)
        self.tabs.addTab(tab_act, 'Activity Log')

        # Tab 2: Workflow & Reproducibility
        tab_wf = QWidget(self)
        wf_lay = QVBoxLayout(tab_wf)
        wf_bar = QHBoxLayout()
        self.replay_btn = QPushButton('Verify Fresh Replay', tab_wf)
        self.replay_btn.clicked.connect(self._on_verify_replay)
        self.distill_btn = QPushButton('Distill Clean Macro', tab_wf)
        self.distill_btn.clicked.connect(self._on_distill_macro)
        self.methods_btn = QPushButton('Generate Draft Methods', tab_wf)
        self.methods_btn.clicked.connect(self._on_draft_methods)
        self.export_py_btn = QPushButton('Export Python…', tab_wf)
        self.export_py_btn.clicked.connect(self._on_export_python)
        self.export_bundle_btn = QPushButton('Export Bundle…', tab_wf)
        self.export_bundle_btn.clicked.connect(self._on_export_bundle)
        self.manual_check_btn = QPushButton('Check Manual Edits', tab_wf)
        self.manual_check_btn.clicked.connect(self._on_check_manual)
        for btn in (
            self.replay_btn,
            self.distill_btn,
            self.methods_btn,
            self.export_py_btn,
            self.export_bundle_btn,
            self.manual_check_btn,
        ):
            wf_bar.addWidget(btn)
        wf_bar.addStretch(1)
        wf_lay.addLayout(wf_bar)
        self.workflow_view = QPlainTextEdit(tab_wf)
        self.workflow_view.setReadOnly(True)
        self.workflow_view.setFont(mono)
        wf_lay.addWidget(self.workflow_view, 1)
        self.tabs.addTab(tab_wf, 'Workflow & Provenance')

        # Tab 3: Scientific Working Memory
        tab_mem = QWidget(self)
        mem_lay = QVBoxLayout(tab_mem)
        mem_bar = QHBoxLayout()
        mem_refresh = QPushButton('Refresh Memory', tab_mem)
        mem_refresh.clicked.connect(self.refresh_memory)
        mem_open_fb = QPushButton('Open Feedback Panel…', tab_mem)
        mem_open_fb.clicked.connect(lambda: self._app.show_feedback_window())
        mem_bar.addWidget(mem_refresh)
        mem_bar.addWidget(mem_open_fb)
        mem_bar.addStretch(1)
        mem_lay.addLayout(mem_bar)
        self.memory_view = QPlainTextEdit(tab_mem)
        self.memory_view.setReadOnly(True)
        self.memory_view.setFont(mono)
        mem_lay.addWidget(self.memory_view, 1)
        self.tabs.addTab(tab_mem, 'Working Memory')

        # Tab 4: Scientific Contracts
        tab_con = QWidget(self)
        con_lay = QVBoxLayout(tab_con)
        con_bar = QHBoxLayout()
        con_bar.addWidget(QLabel('Template:', tab_con))
        self.contract_combo = QComboBox(tab_con)
        for name in sorted(contracts_mod.BUILTIN_CONTRACTS):
            self.contract_combo.addItem(name, name)
        con_bar.addWidget(self.contract_combo)
        self.validate_contract_btn = QPushButton('Validate Active Window', tab_con)
        self.validate_contract_btn.clicked.connect(self._on_validate_contract)
        con_bar.addWidget(self.validate_contract_btn)
        con_bar.addStretch(1)
        con_lay.addLayout(con_bar)
        self.contract_report_view = QPlainTextEdit(tab_con)
        self.contract_report_view.setReadOnly(True)
        self.contract_report_view.setFont(mono)
        con_lay.addWidget(self.contract_report_view, 1)
        self.tabs.addTab(tab_con, 'Scientific Contracts')

        self.setCentralWidget(root)
        self.sync_controls()
        self.reload()
        self.refresh_memory()

    def sync_controls(self) -> None:
        b = self._app.agent_bridge
        if b is None or not b.is_running:
            self.status_label.setText('Bridge: off')
            self.pause_btn.setEnabled(False)
            self.pause_btn.blockSignals(True)
            self.pause_btn.setChecked(False)
            self.pause_btn.setText('Pause Agent')
            self.pause_btn.blockSignals(False)
        else:
            if b.paused:
                self.status_label.setText(f'Bridge: PAUSED ({b.connected_client or "waiting"})')
            elif b.is_connected:
                self.status_label.setText(f'Connected: {b.connected_client}')
            else:
                self.status_label.setText(f'Listening ({b.socket_name})')
            self.pause_btn.setEnabled(True)
            self.pause_btn.blockSignals(True)
            self.pause_btn.setChecked(b.paused)
            self.pause_btn.setText('Resume Agent' if b.paused else 'Pause Agent')
            self.pause_btn.blockSignals(False)

        mode = b.permission_mode if b is not None else 'readonly'
        idx = self.mode_combo.findData(mode)
        if idx >= 0:
            self.mode_combo.blockSignals(True)
            self.mode_combo.setCurrentIndex(idx)
            self.mode_combo.blockSignals(False)

        acfg = getattr(self._app, 'autonomy_config', None)
        amode = acfg.mode if acfg is not None else 'collaborative'
        aidx = self.autonomy_combo.findData(amode)
        if aidx >= 0:
            self.autonomy_combo.blockSignals(True)
            self.autonomy_combo.setCurrentIndex(aidx)
            self.autonomy_combo.blockSignals(False)

        if b is not None and b.unrecorded_mutations:
            n_unrec = len(b.unrecorded_mutations)
            self.repro_banner.setText(
                f'Warning: {n_unrec} unrecorded mutation(s) in live session '
                '(not in Macro Recorder). Replace & verify the macro before relying on reproducibility.'
            )
            self.repro_banner.setVisible(True)
        else:
            self.repro_banner.setVisible(False)

    def refresh_memory(self) -> None:
        mem = getattr(self._app, 'analysis_memory', None)
        if mem is not None:
            self.memory_view.setPlainText(mem.to_markdown())

    def reload(self) -> None:
        self.table.setRowCount(0)
        self._entries.clear()
        self.detail_view.clear()
        b = self._app.agent_bridge
        if b is None:
            return
        for entry in b.activity_log:
            self.append_entry(entry)

    def append_entry(self, entry: dict[str, Any]) -> None:
        self._entries.append(entry)
        row = self.table.rowCount()
        self.table.insertRow(row)
        ok = bool(entry.get('ok', True))
        status_text = 'OK' if ok else (entry.get('error') or 'Error')
        values = [
            str(entry.get('timestamp', '')),
            str(entry.get('client', '')),
            str(entry.get('method', '')),
            str(entry.get('summary', '')),
            _format_diff(entry.get('diff')),
            f"{entry.get('duration_ms', 0):.0f}",
            status_text,
        ]
        for col, text in enumerate(values):
            item = QTableWidgetItem(text)
            if col == 5:
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            if col == 6:
                item.setForeground(QColor('#15803d' if ok else '#b91c1c'))
                item.setToolTip(status_text)
            self.table.setItem(row, col, item)
        self.table.scrollToBottom()
        if self.table.currentRow() < 0:
            self.table.selectRow(row)
        self.sync_controls()

    def _on_row_selected(self, row: int, _col: int, _prev_row: int, _prev_col: int) -> None:
        if 0 <= row < len(self._entries):
            entry = self._entries[row]
            self.detail_label.setText(
                f"Command / Code Inspector — [{entry.get('timestamp', '')}] {entry.get('method', '')}"
            )
            self.detail_view.setPlainText(_format_entry_detail(entry))
        else:
            self.detail_label.setText('Command / Code Inspector')
            self.detail_view.clear()

    def _on_mode_changed(self, idx: int) -> None:
        mode = self.mode_combo.itemData(idx)
        if mode:
            self._app.set_agent_permission_mode(str(mode))

    def _on_autonomy_changed(self, idx: int) -> None:
        amode = self.autonomy_combo.itemData(idx)
        if amode and hasattr(self._app, 'set_agent_autonomy_mode'):
            self._app.set_agent_autonomy_mode(str(amode))

    def _on_pause_toggled(self, checked: bool) -> None:
        self._app.set_agent_paused(bool(checked))
        self.sync_controls()

    def _on_undo(self) -> None:
        self._app._run('Undo', self._app.undo)

    def _on_clear(self) -> None:
        b = self._app.agent_bridge
        if b is not None:
            b._activity.clear()
        self._entries.clear()
        self.table.setRowCount(0)
        self.detail_view.clear()

    def _on_verify_replay(self) -> None:
        res = repro_mod.verify_workflow_replay(self._app)
        self.workflow_view.setPlainText(json.dumps(res, indent=2))
        self.sync_controls()

    def _on_distill_macro(self) -> None:
        res = repro_mod.distill_clean_macro(self._app)
        self.workflow_view.setPlainText(
            f"# Distilled {res['steps_kept']} step(s) (dropped: {res['dropped']})\n\n{res['code']}"
        )

    def _on_draft_methods(self) -> None:
        self.workflow_view.setPlainText(repro_mod.generate_draft_methods(self._app))

    def _on_check_manual(self) -> None:
        res = repro_mod.detect_manual_interventions(self._app)
        self.workflow_view.setPlainText(json.dumps(res, indent=2))

    def _on_export_python(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, 'Export Executable Python', 'tiki_workflow.py', 'Python (*.py)')
        if not path:
            return
        res = repro_mod.export_executable_python(self._app, path=path)
        self.workflow_view.setPlainText(f"Exported to {res['path']}\n\n{res['code']}")

    def _on_export_bundle(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, 'Select Reproducibility Bundle Folder')
        if not folder:
            return
        res = repro_mod.export_reproducibility_bundle(self._app, folder, run_replay=False)
        self.workflow_view.setPlainText(json.dumps(res, indent=2))

    def _on_validate_contract(self) -> None:
        name = str(self.contract_combo.currentData() or 'nuclear_segmentation')
        try:
            report = contracts_mod.validate_session_contract(self._app, name)
            self.contract_report_view.setPlainText(report.to_markdown())
        except Exception as exc:
            self.contract_report_view.setPlainText(f'Validation error: {exc}')
