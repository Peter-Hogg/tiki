"""The TIKI toolbar: ImageJ's main window, driving napari image windows."""

from __future__ import annotations

import hashlib
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
from napari.layers import Image, Labels, Points, Shapes
from qtpy.QtCore import QEventLoop, Qt, QThread, QTimer, Signal
from qtpy.QtGui import QKeySequence
from qtpy.QtWidgets import (
    QAction,
    QActionGroup,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from . import axes as axes_mod
from . import autonomy as autonomy_mod
from . import focus as focus_mod
from . import interaction as inter_mod
from . import io, nd, ops, recent, style
from . import memory as memory_mod
from . import metadata as meta_mod
from . import reproducibility as repro_mod
from . import roi as roi_mod
from . import settings as settings_mod
from .icons import tool_icon
from .ledger import SessionLedger
from .manager import WindowManager
from .widgets import ProfileWindow, ResultsTable

# name, tooltip, napari mode, layer kind
TOOLS = [
    ('rectangle', 'Rectangle', 'add_rectangle', 'shapes'),
    ('oval', 'Oval', 'add_ellipse', 'shapes'),
    ('polygon', 'Polygon (double-click to close)', 'add_polygon', 'shapes'),
    ('freehand', 'Freehand', 'add_polygon_lasso', 'shapes'),
    ('line', 'Straight line', 'add_line', 'shapes'),
    ('polyline', 'Segmented line (double-click to finish)', 'add_path', 'shapes'),
    ('angle', 'Angle (click 3 points: arm 1, vertex, arm 2)', 'pan_zoom', 'angle'),
    ('wand', 'Magic Wand (click to flood-select; Edit ▸ Selection ▸ Wand Tolerance…)', 'pan_zoom', 'wand'),
    ('point', 'Point', 'add', 'points'),
    ('select', 'Move / edit ROI', 'select', 'shapes'),
    ('hand', 'Scrolling tool (pan & zoom)', 'pan_zoom', None),
    ('brush', 'Paint labels (brush size in the layer controls)', 'paint', 'labels'),
    ('eraser', 'Erase labels', 'erase', 'labels'),
]
DRAW_MODES = {'add_rectangle', 'add_ellipse', 'add_polygon', 'add_polygon_lasso', 'add_line', 'add_path'}

STATUS_HOLD_MS = 4000


class TikiError(Exception):
    """An expected problem the user can fix (no image open, wrong ROI type...).

    ``fix`` names a command that resolves it (e.g. ``'properties'``); the
    error dialog then offers a button for it.
    """

    def __init__(self, message: str, fix: str | None = None):
        super().__init__(message)
        self.fix = fix


FIXES = {'properties': ('Open Properties…', 'properties'), 'split': ('Split Channels', 'split_channels')}


class Tiki(QMainWindow):
    FOLDER_SEQUENCE_MIN = 4

    def __init__(self):
        super().__init__()
        focus_mod.install_event_filter()
        io.enable_dask_cache()
        style.apply(self)
        self.setWindowTitle('TIKI')
        self.setAcceptDrops(True)
        self.tool = 'hand'  # nothing gets drawn until a drawing tool is picked
        self.results = ResultsTable()
        self.profiles: list[ProfileWindow] = []
        self._message_until = 0.0
        self._actions: dict[str, QAction] = {}
        self._action_slots: dict[str, tuple[str, object]] = {}
        self.contrast_window = None
        self.threshold_window = None
        self.roi_manager = None
        self.console_window = None
        self.recorder_window = None
        self.sync_window = None
        self.agent_bridge = None
        self.agent_activity_window = None
        self.feedback_window = None
        self._agent_bridge_action = None
        self._agent_exec_action = None
        self._no_focus_action = None
        self._agent_mode_actions: dict[str, QAction] = {}
        self._autonomy_mode_actions: dict[str, QAction] = {}
        self._angle_points: list[tuple[float, float]] = []
        self.traces: list = []  # open TracesWindows (exported by Send to Notebook)
        self._last_roi: tuple[np.ndarray, str] | None = None
        self._undo_stack: list[dict] = []
        self.memory_settings = settings_mod.load()
        self.autonomy_config = settings_mod.to_autonomy_config(self.memory_settings)
        self.UNDO_MAX = self.memory_settings.undo_max_steps
        self.UNDO_MAX_BYTES = self.memory_settings.undo_max_bytes
        self.ledger = SessionLedger()
        self.feedback_store = inter_mod.FeedbackStore(session_id=self.ledger.session_id, ledger=self.ledger)
        self.analysis_memory = memory_mod.AnalysisMemory(
            session_id=self.ledger.session_id,
            ledger=self.ledger,
            feedback_store=self.feedback_store,
        )
        self.branch_manager = repro_mod.BranchManager()
        self._ledger_in_bridge_call = False
        self._hooked_viewers: set[int] = set()
        self._hooked_label_layers: set[int] = set()
        self._hooked_annotation_layers: set[int] = set()
        self._last_focused_window: str | None = None
        self._pending_paint: dict[int, dict] = {}
        self._paint_flush_timer = QTimer(self)
        self._paint_flush_timer.setSingleShot(True)
        self._paint_flush_timer.setInterval(250)
        self._paint_flush_timer.timeout.connect(self.flush_paint_strokes)
        self.wand_tolerance: float = 10.0
        self.measurements: set[str] = set(ops.DEFAULT_MEASUREMENTS)

        self._build_menus()
        self.windows = WindowManager(
            reserved_shortcuts=[a.shortcut().toString() for a in self._actions.values() if not a.shortcut().isEmpty()]
        )
        self.windows.active_changed.connect(self._on_active_changed)
        self.windows.windows_changed.connect(self._prune_undo_stack)
        self.windows.windows_changed.connect(self._sync_viewer_hooks)
        self.windows.cursor_moved.connect(self._on_cursor)
        self.windows.ndisplay_changed.connect(self._on_ndisplay)
        self.windows.files_dropped.connect(self.open_dropped)
        self._build_toolbar()
        self.status('TIKI Is Kinda ImageJ — File ▸ Open or drop an image here')

    # ------------------------------------------------------------------ UI

    def _build_toolbar(self) -> None:
        central = QWidget()
        row = QHBoxLayout(central)
        row.setContentsMargins(4, 2, 4, 2)
        row.setSpacing(1)
        self.tool_group = QActionGroup(self)
        self.tool_group.setExclusive(True)
        for name, tip, _mode, _kind in TOOLS:
            action = QAction(tool_icon(name), tip, self, checkable=True)
            action.setData(name)
            action.triggered.connect(lambda _=False, n=name: self.set_tool(n))
            self.tool_group.addAction(action)
            button = QToolButton()
            button.setDefaultAction(action)
            button.setAutoRaise(True)
            button.setFixedSize(30, 30)
            row.addWidget(button)
            if name == self.tool:
                action.setChecked(True)
        row.addStretch()
        self.submit_selection_btn = QToolButton()
        self.submit_selection_btn.setText('Send Selection')
        self.submit_selection_btn.setAutoRaise(True)
        self.submit_selection_btn.setCursor(Qt.PointingHandCursor)
        self.submit_selection_btn.setToolTip(
            'Send the active window, drawn ROI/Points, or selected label to the Agent\n'
            '(also copies a compact pointer to the clipboard)'
        )
        self.submit_selection_btn.setStyleSheet(
            'QToolButton { color: #1d4ed8; font-weight: 600; font-size: 11px; '
            'padding: 2px 8px; border-radius: 10px; background: #eff6ff; border: 1px solid #bfdbfe; }'
            'QToolButton:hover { background: #dbeafe; }'
        )
        self.submit_selection_btn.clicked.connect(lambda: self._run('Send Selection to Agent', self.submit_selection_to_agent))
        self.submit_selection_btn.setVisible(False)
        row.addWidget(self.submit_selection_btn)
        self.agent_indicator = QToolButton()
        self.agent_indicator.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.agent_indicator.setAutoRaise(True)
        self.agent_indicator.setCursor(Qt.PointingHandCursor)
        self.agent_indicator.setContextMenuPolicy(Qt.CustomContextMenu)
        self.agent_indicator.customContextMenuRequested.connect(self._show_agent_indicator_menu)
        self.agent_indicator.clicked.connect(lambda: self._run('Agent Bridge', self.toggle_agent_bridge))
        self._update_agent_indicator()
        row.addWidget(self.agent_indicator)
        self.setCentralWidget(central)
        self.status_label = QLabel()
        self.status_label.setMinimumWidth(420)
        self.statusBar().addWidget(self.status_label, 1)
        self.statusBar().setSizeGripEnabled(False)
        self.resize(560, self.sizeHint().height())

    def _add(self, menu: QMenu, text: str, slot, shortcut: str | None = None) -> QAction:
        action = menu.addAction(text)
        action.triggered.connect(lambda _=False: self._run(text, slot))
        if shortcut:
            action.setShortcut(QKeySequence(shortcut))
            action.setShortcutContext(Qt.ApplicationShortcut)
        key = f'{menu.title()}>{text}'.replace('&', '')
        self._actions[key] = action
        self._action_slots[key] = (text, slot)
        return action

    def _build_menus(self) -> None:
        from .contrast import LUTS

        mb = self.menuBar()
        m = mb.addMenu('&File')
        self._add(m, 'Open…', self.open_dialog, 'Ctrl+O')
        self.recent_menu = m.addMenu('Open Recent')
        self.recent_menu.aboutToShow.connect(self._fill_recent_menu)
        imp = m.addMenu('Import')
        self._add(imp, 'Image Sequence…', lambda: self._process('sequence_dialog'), 'Ctrl+Shift+I')
        self._add(imp, 'OME-Zarr (.zarr)…', lambda: self._process('open_zarr_dialog'))
        samples = m.addMenu('Open Samples')
        self._add(samples, 'Synthetic movie', self.open_sample_movie)
        samples.addSeparator()
        self._add(samples, 'Cells 3D (2-ch Z-stack)', lambda: self._open_skimage('cells3d'))
        self._add(samples, 'Human Mitosis (2D nuclei)', lambda: self._open_skimage('human_mitosis'))
        self._add(samples, 'Mouse Kidney (3-ch Z-stack)', lambda: self._open_skimage('kidney'))
        self._add(samples, 'Lily Confocal (4-ch)', lambda: self._open_skimage('lily'))
        self._add(samples, 'Brain MRI (Z-stack)', lambda: self._open_skimage('brain'))
        self._add(samples, 'Cell (brightfield 2D)', lambda: self._open_skimage('cell'))
        self._add(samples, 'Immunohistochemistry (RGB)', lambda: self._open_skimage('immunohistochemistry'))
        self._add(samples, 'Retina (RGB)', lambda: self._open_skimage('retina'))
        self._add(samples, 'Microaneurysms (2D)', lambda: self._open_skimage('microaneurysms'))
        samples.addSeparator()
        self._add(samples, 'Blobs', lambda: self._open_skimage('binary_blobs'))
        self._add(samples, 'Camera', lambda: self._open_skimage('camera'))
        m.addSeparator()
        self._add(m, 'Close', self.close_active, 'Ctrl+W')
        self._add(m, 'Close All', self.windows_close_all, 'Ctrl+Shift+W')
        self._add(m, 'Save As TIFF…', self.save_as, 'Ctrl+S')
        export = m.addMenu('Export')
        self._add(export, 'Snapshot (PNG / SVG)…', lambda: self._publish('snapshot_dialog'))
        self._add(export, 'Export Movie (MP4 / GIF / AVI)…', lambda: self._publish('export_movie_dialog'))
        export.addSeparator()
        self._add(export, 'Send to Notebook…', self.send_to_notebook, 'Ctrl+Shift+N')
        m.addSeparator()
        self._add(m, 'Quit', self.close, 'Ctrl+Q')

        m = mb.addMenu('&Edit')
        self._add(m, 'Undo', self.undo, 'Ctrl+Z')
        m.addSeparator()
        sel = m.addMenu('Selection')
        self._add(sel, 'Select All', self.select_all, 'Ctrl+A')
        self._add(sel, 'Select None', self.select_none, 'Ctrl+Shift+A')
        self._add(sel, 'Restore Selection', self.restore_selection, 'Ctrl+Shift+R')
        sel.addSeparator()
        self._add(sel, 'Enlarge / Shrink…', lambda: self._process('enlarge_dialog'))
        self._add(sel, 'Make Band…', lambda: self._process('make_band_dialog'))
        self._add(sel, 'Wand Tolerance…', self.set_wand_tolerance)
        m.addSeparator()
        self._add(m, 'Clear', lambda: self._process('clear_selection', outside=False))
        self._add(m, 'Clear Outside', lambda: self._process('clear_selection', outside=True))
        m.addSeparator()
        self._add(m, 'Invert', self.invert)
        m.addSeparator()
        opts = m.addMenu('Options')
        self._add(opts, 'Memory / Limits…', self.memory_options_dialog)

        m = mb.addMenu('&Image')
        img_type = m.addMenu('Type')
        self._add(img_type, '8-bit', lambda: self.convert_type('uint8'))
        self._add(img_type, '16-bit', lambda: self.convert_type('uint16'))
        self._add(img_type, '32-bit', lambda: self.convert_type('float32'))
        self._add(img_type, 'RGB Color', self.flatten_rgb)
        adjust = m.addMenu('Adjust')
        self._add(adjust, 'Brightness/Contrast…', self.brightness_contrast, 'Ctrl+Shift+C')
        self._add(adjust, 'Threshold…', self.threshold, 'Ctrl+Shift+T')
        self._add(adjust, 'Enhance Contrast', self.enhance_contrast, 'Ctrl+Shift+E')
        self._add(adjust, 'Reset Display Range', self.reset_contrast)
        self._add(adjust, 'Sync Display Across Windows', self.sync_display)
        adjust.addSeparator()
        self._add(adjust, 'Size…', lambda: self._process('resize_dialog'))
        luts = m.addMenu('Lookup Tables')
        for lut_name in LUTS:
            self._add(luts, lut_name, lambda n=lut_name: self.set_lut(n))
        m.addSeparator()
        self._add(m, 'Show Info…', self.show_info, 'Ctrl+I')
        self._add(m, 'Properties…', self.properties, 'Ctrl+Shift+P')
        color = m.addMenu('Color')
        self._add(color, 'Split Channels', self.split_channels)
        self._add(color, 'Merge Channels', self.merge_channels)
        self._add(color, 'Channels Tool…', self.channels_tool, 'Ctrl+Shift+Z')
        transform = m.addMenu('Transform')
        self._add(transform, 'Flip Horizontally', lambda: self.flip('horizontal'))
        self._add(transform, 'Flip Vertically', lambda: self.flip('vertical'))
        self._add(transform, 'Rotate 90° Right', lambda: self.rotate_90(-1))
        self._add(transform, 'Rotate 90° Left', lambda: self.rotate_90(1))
        self._add(transform, 'Rotate…', lambda: self._process('rotate_dialog'))
        self._add(m, 'Crop', self.crop, 'Ctrl+Shift+X')
        self._add(m, 'Duplicate…', lambda: self._process('duplicate_dialog'), 'Ctrl+Shift+D')
        stacks = m.addMenu('Stacks')
        self._add(stacks, 'Z Project…', self.z_project_dialog)
        self._add(stacks, 'Make Substack…', lambda: self._process('duplicate_dialog', substack_only=True))
        self._add(stacks, 'Stack to Hyperstack…', lambda: self._process('stack_to_hyperstack_dialog'))
        self._add(stacks, 'Hyperstack to Stack', lambda: self._process('hyperstack_to_stack_command'))
        self._add(stacks, 'Make Montage…', lambda: self._publish('make_montage_dialog'))
        self._add(stacks, 'Orthogonal Views', lambda: self._publish('orthogonal_views'), 'Ctrl+Shift+H')
        self._add(stacks, 'Bin…', lambda: self._process('bin_dialog'))
        self._add(stacks, 'Plot Z-axis Profile', self.plot_z_profile, 'Ctrl+Shift+Y')
        self._add(stacks, 'Kymograph / Reslice…', lambda: self._process('kymograph_dialog'))
        self._add(stacks, 'Correlation Image', lambda: self._process('correlation_image'))
        self._add(stacks, 'Concatenate…', lambda: self._process('concatenate_dialog'))
        self._add(stacks, 'Images to Stack…', lambda: self._process('images_to_stack_dialog'))
        self._add(stacks, 'Reverse', lambda: self._process('reverse_stack_command'))
        self._add(stacks, 'Remove Slices…', lambda: self._process('remove_slices_dialog'))
        stacks.addSeparator()
        self._add(stacks, 'Split Channels ', self.split_channels)  # same command as Image ▸ Color

        m = mb.addMenu('&Process')
        self._add(m, 'Smooth', lambda: self._process('smooth_command'), 'Ctrl+Shift+S')
        self._add(m, 'Sharpen', lambda: self._process('sharpen_command'))
        self._add(m, 'Find Edges', lambda: self._process('find_edges_command'))
        self._add(m, 'Edge Detection…', lambda: self._process('edge_detection_dialog'))
        self._add(m, 'Find Maxima…', lambda: self._process('find_maxima_dialog'))
        m.addSeparator()
        filt = m.addMenu('Filters')
        self._add(filt, 'Convolve…', lambda: self._process('convolve_dialog'))
        filt.addSeparator()
        self._add(filt, 'Gaussian Blur…', lambda: self.filter_dialog('gaussian'))
        self._add(filt, 'Mean…', lambda: self.filter_dialog('mean'))
        self._add(filt, 'Median…', lambda: self.filter_dialog('median'))
        self._add(filt, 'Minimum…', lambda: self.filter_dialog('minimum'))
        self._add(filt, 'Maximum…', lambda: self.filter_dialog('maximum'))
        self._add(filt, 'Variance…', lambda: self.filter_dialog('variance'))
        self._add(filt, 'Top Hat…', lambda: self.filter_dialog('tophat'))
        self._add(filt, 'Unsharp Mask…', lambda: self.filter_dialog('unsharp'))
        self._add(filt, 'Frangi Vesselness…', lambda: self.filter_dialog('frangi'))
        noise_menu = m.addMenu('Noise')
        self._add(noise_menu, 'Despeckle', lambda: self._fft_noise('despeckle_command'))
        self._add(noise_menu, 'Remove Outliers…', lambda: self._fft_noise('remove_outliers_dialog'))
        self._add(noise_menu, 'Remove NaNs…', lambda: self._fft_noise('remove_nans_dialog'))
        noise_menu.addSeparator()
        self._add(noise_menu, 'Add Noise', lambda: self._fft_noise('add_noise_command'))
        self._add(noise_menu, 'Add Specified Noise…', lambda: self._fft_noise('add_specified_noise_dialog'))
        self._add(noise_menu, 'Salt and Pepper', lambda: self._fft_noise('salt_and_pepper_command'))
        fft_menu = m.addMenu('FFT')
        self._add(fft_menu, 'FFT', lambda: self._fft_noise('fft_command'))
        self._add(fft_menu, 'Inverse FFT', lambda: self._fft_noise('inverse_fft_command'))
        self._add(fft_menu, 'Bandpass Filter…', lambda: self._fft_noise('bandpass_dialog'))
        self._add(m, 'Subtract Background…', lambda: self.filter_dialog('background'))
        self._add(m, 'Math…', lambda: self._process('math_dialog'))
        m.addSeparator()
        self._add(m, 'ΔF/F…', lambda: self._process('dff_dialog'))
        self._add(m, 'Bleach Correction…', lambda: self._process('bleach_dialog'))
        self._add(m, 'Motion Correction…', lambda: self._process('motion_correct_dialog'))
        self._add(m, 'Registration…', lambda: self._registration('registration_dialog'))
        self._add(m, 'Image Calculator…', lambda: self._process('calculator_dialog'))
        labels_menu = m.addMenu('Labels')
        self._add(labels_menu, 'AI Segmentation…', lambda: self._ai_seg('ai_segmentation_dialog'))
        self._add(labels_menu, 'Interactive SAM…', self.show_sam_window)
        labels_menu.addSeparator()
        self._add(labels_menu, 'Watershed…', lambda: self._process('watershed_dialog'))
        self._add(labels_menu, 'Fill Holes', lambda: self._process('fill_holes_command'))
        self._add(labels_menu, 'Morphology…', lambda: self._process('morphology_dialog'))
        labels_menu.addSeparator()
        self._add(labels_menu, 'Distance Map', lambda: self._process('distance_map_command'))
        self._add(labels_menu, 'Skeletonize', lambda: self._process('skeletonize_command'))
        self._add(labels_menu, 'Outline', lambda: self._process('outline_command'))
        self._add(labels_menu, 'Voronoi…', lambda: self._process('voronoi_dialog'))
        batch_menu = m.addMenu('Batch')
        self._add(batch_menu, 'Convert…', lambda: self._batch('batch_convert_dialog'))
        self._add(batch_menu, 'Run Macro…', lambda: self._batch('batch_macro_dialog'))

        m = mb.addMenu('&Analyze')
        self._add(m, 'Measure', self.measure, 'Ctrl+M')
        self._add(m, 'Analyze Particles…', self.analyze_particles)
        self._add(m, 'Histogram', self.histogram, 'Ctrl+H')
        self._add(m, 'Colocalization…', lambda: self._coloc('colocalization_dialog'))
        self._add(m, 'Set Scale…', lambda: self._process('set_scale_dialog'))
        self._add(m, 'Set Measurements…', lambda: self._process('set_measurements_dialog'))
        self._add(m, 'Clear Results', self.results.clear)
        self._add(m, 'Show Results', self.show_results)
        m.addSeparator()
        self._add(m, 'Plot Profile', self.plot_line_profile, 'Ctrl+K')
        self._add(m, 'Surface Plot…', lambda: self._publish('surface_plot_dialog'))
        traces = m.addMenu('Traces')
        self._add(traces, 'From ROI Manager', self.traces_from_manager)
        self._add(traces, 'From Labels', self.traces_from_labels)
        tools = m.addMenu('Tools')
        self._add(tools, 'ROI Manager…', self.show_roi_manager)
        self._add(tools, 'Add to Manager', self.add_to_manager, 'Ctrl+T')
        tools.addSeparator()
        self._add(tools, 'Scale Bar…', lambda: self._publish('snapshot_dialog', focus_scale_bar=True))

        m = mb.addMenu('&Plugins')
        self._add(m, 'Python Console…', self.show_console, 'Ctrl+Shift+J')
        bridge_act = QAction('Agent Bridge (MCP / Live API)', self)
        bridge_act.setCheckable(True)
        bridge_act.setToolTip('Listen on a local user-only socket so AI agents (tiki-mcp) can inspect and drive this session')
        bridge_act.toggled.connect(lambda checked: self._run('Agent Bridge', lambda: self.toggle_agent_bridge(checked)))
        m.addAction(bridge_act)
        self._agent_bridge_action = bridge_act
        self._actions['Plugins>Agent Bridge'] = bridge_act
        self._action_slots['Plugins>Agent Bridge'] = ('Agent Bridge', self.toggle_agent_bridge)

        exec_act = QAction('Allow Agent Python Execution', self)
        exec_act.setCheckable(True)
        exec_act.setToolTip('Allow connected agents to run Python code (tiki_exec) with your user permissions; off = read-only until approved')
        exec_act.toggled.connect(lambda checked: self._run('Allow Agent Python Execution', lambda: self.set_agent_exec_allowed(checked)))
        m.addAction(exec_act)
        self._agent_exec_action = exec_act
        self._actions['Plugins>Allow Agent Python Execution'] = exec_act
        self._action_slots['Plugins>Allow Agent Python Execution'] = ('Allow Agent Python Execution', self.set_agent_exec_allowed)

        perm_menu = m.addMenu('Agent Permissions')
        perm_group = QActionGroup(self)
        perm_group.setExclusive(True)
        for mode_key, mode_label in (
            ('readonly', 'Read-Only (inspect & view)'),
            ('api', 'TIKI API Only (no arbitrary Python)'),
            ('exec', 'Full Python Execution'),
        ):
            act = QAction(mode_label, self, checkable=True)
            if mode_key == 'readonly':
                act.setChecked(True)
            act.triggered.connect(lambda _=False, mk=mode_key: self._run('Agent Permissions', lambda: self.set_agent_permission_mode(mk)))
            perm_group.addAction(act)
            perm_menu.addAction(act)
            self._agent_mode_actions[mode_key] = act
        self._add(m, 'Agent Activity Log…', self.show_agent_activity)
        self._add(m, 'Scientific Feedback & Reviews…', self.show_feedback_window)
        self._add(m, 'Setup MCP Client…', self.show_mcp_setup)
        autonomy_menu = m.addMenu('Scientific Autonomy')
        autonomy_group = QActionGroup(self)
        autonomy_group.setExclusive(True)
        for amode in autonomy_mod.AUTONOMY_MODES:
            act = QAction(amode.title(), self, checkable=True)
            act.setToolTip(autonomy_mod.AUTONOMY_DESCRIPTIONS[amode])
            act.setChecked(amode == self.autonomy_config.mode)
            act.triggered.connect(
                lambda _=False, am=amode: self._run('Scientific Autonomy', lambda: self.set_agent_autonomy_mode(am))
            )
            autonomy_group.addAction(act)
            autonomy_menu.addAction(act)
            self._autonomy_mode_actions[amode] = act
        m.addSeparator()
        macros = m.addMenu('Macros')
        self.macros_menu = macros
        self._add(macros, 'Record…', self.show_macro_recorder)
        macros.addSeparator()
        self._add(macros, 'New Macro…', self.new_macro, 'Ctrl+Shift+M')
        self._add(macros, 'Edit Macro…', self.edit_macro)
        self._add(macros, 'Run Macro…', self.run_macro_file)
        self._add(macros, 'Show Macros Folder', self.show_macros_folder)
        self._macro_fixed = len(macros.actions())
        macros.aboutToShow.connect(self._fill_macros_menu)
        m.addSeparator()
        self.napari_plugins_menu = m.addMenu('Napari Plugins')
        self.napari_plugins_menu.aboutToShow.connect(self._fill_napari_plugins_menu)

        self.window_menu = mb.addMenu('&Window')
        self.window_menu.aboutToShow.connect(self._fill_window_menu)
        for w_label, w_slot in (
            ('Tile', self.tile_windows),
            ('Cascade', self.cascade_windows),
            ('Synchronize Windows…', self.show_sync_windows),
        ):
            act = QAction(w_label, self)
            act.triggered.connect(lambda _=False, lbl=w_label, sl=w_slot: self._run(lbl, sl))
            key = f'Window>{w_label}'
            self._actions[key] = act
            self._action_slots[key] = (w_label, w_slot)

        no_focus_act = QAction("Don't Steal Focus (Background Mode)", self)
        no_focus_act.setCheckable(True)
        no_focus_act.setChecked(focus_mod.get_global_no_focus())
        no_focus_act.setToolTip('Open and update TIKI windows without stealing OS keyboard focus from other apps')
        no_focus_act.toggled.connect(lambda checked: self._run("Don't Steal Focus", lambda: self.set_no_focus(checked)))
        self._no_focus_action = no_focus_act
        self._actions["Window>Don't Steal Focus"] = no_focus_act
        self._action_slots["Window>Don't Steal Focus"] = ("Don't Steal Focus", self.set_no_focus)

        m = mb.addMenu('&Help')
        self._add(m, 'Find Commands…', self.find_commands, 'Ctrl+L')
        self._add(m, 'Check for Updates…', self.check_for_updates)
        self._add(m, 'About TIKI', self.about)

    def _fill_window_menu(self) -> None:
        menu = self.window_menu
        menu.clear()
        menu.addAction(self._actions['Window>Tile'])
        menu.addAction(self._actions['Window>Cascade'])
        menu.addAction(self._actions['Window>Synchronize Windows…'])
        if self._no_focus_action is not None:
            self._no_focus_action.blockSignals(True)
            self._no_focus_action.setChecked(focus_mod.get_global_no_focus())
            self._no_focus_action.blockSignals(False)
            menu.addAction(self._no_focus_action)
        menu.addSeparator()
        toggle = menu.addAction('Show Layer List')
        toggle.triggered.connect(self.toggle_layer_list)
        controls = menu.addAction('Show Layer Controls')
        controls.triggered.connect(self.toggle_layer_controls)
        menu.addAction('Show Results').triggered.connect(self.show_results)
        menu.addSeparator()
        if not self.windows.viewers:
            menu.addAction('(no images)').setEnabled(False)
        for viewer in self.windows.viewers:
            action = menu.addAction(viewer.title)
            action.setCheckable(True)
            action.setChecked(viewer is self.windows.active)
            action.triggered.connect(lambda _=False, v=viewer: self.windows.activate(v))

    # ------------------------------------------------------------- status

    def status(self, text: str, hold: bool = True) -> None:
        self.status_label.setText(text)
        if hold:
            self._message_until = time.monotonic() + STATUS_HOLD_MS / 1000

    def _run(self, name: str, slot) -> None:
        """Run a menu command; problems become a message box, never a crash.

        PyQt6 aborts the whole process on an exception escaping a slot, so
        nothing is re-raised here.
        """
        name = name.rstrip('…')
        try:
            slot()
        except TikiError as exc:
            self.report(name, str(exc), fix=exc.fix)
        except Exception as exc:
            tb = traceback.format_exc()
            traceback.print_exc()
            details = format_error_report(name, exc, tb)
            self.report(
                name,
                f'{type(exc).__name__}: {exc}\n\nClick "Show Details" or "Copy Error Details" to share this error.',
                error=True,
                details=details,
            )

    def run_command(self, command: str, raise_errors: bool = False):
        """Run a registered menu command by menu path or leaf label."""
        raw = command.strip().lower()
        wanted = command.rstrip('.…').strip().lower()
        matched = None
        for path, (text, slot) in self._action_slots.items():
            if path.lower() == raw:
                matched = (text, slot)
                break
        if matched is None:
            for path, (text, slot) in self._action_slots.items():
                if path.split('>')[-1].rstrip('.…').strip().lower() == wanted:
                    matched = (text, slot)
                    break
        if matched is None:
            raise ValueError(f'no TIKI command called {command!r}')
        text, slot = matched
        if raise_errors:
            return slot()
        return self._run(text, slot)

    def report(
        self,
        title: str,
        message: str,
        error: bool = False,
        fix: str | None = None,
        details: str | None = None,
    ) -> None:
        """Show a problem the way ImageJ does: a small dialog plus the status bar.

        With ``fix`` the dialog gets a button that runs the fixing command.
        With ``details`` the dialog shows a collapsible traceback and a
        "Copy Error Details" button (useful when launched without a terminal).
        """
        self.status(f'{title}: {message.splitlines()[0]}')
        if fix in FIXES:
            label, method = FIXES[fix]
            box = QMessageBox(QMessageBox.Warning, title, message, QMessageBox.Close, self)
            button = box.addButton(label, QMessageBox.ActionRole)
            box.exec_()
            if box.clickedButton() is button:
                self._run(label, getattr(self, method))
            return
        if details:
            box = QMessageBox(QMessageBox.Critical if error else QMessageBox.Warning, title, message, QMessageBox.Close, self)
            box.setDetailedText(details)
            copy_btn = box.addButton('Copy Error Details', QMessageBox.ActionRole)
            box.exec_()
            if box.clickedButton() is copy_btn:
                QApplication.clipboard().setText(details)
                self.status('Copied error details to clipboard')
            return
        box = QMessageBox.critical if error else QMessageBox.warning
        box(self, title, message)

    def _on_cursor(self, viewer, position) -> None:
        if time.monotonic() < self._message_until:
            return
        image = roi_mod.target_image(viewer)
        if image is None:
            return
        ndim = image.ndim
        if ndim < 2:
            return
        coords = image.world_to_data(position[-ndim:])
        if not np.all(np.isfinite(coords)):
            return
        shape = image.data.shape[:ndim]
        idx = tuple(int(np.floor(c + 0.5)) for c in coords)
        info = axes_mod.get(image)
        x_ax = info.axes[-1]
        y_ax = info.axes[-2]
        x_str = f'x={idx[-1]} ({idx[-1] * x_ax.step:.4g} {x_ax.unit})' if (x_ax.step and x_ax.unit) else f'x={idx[-1]}'
        y_str = f'y={idx[-2]} ({idx[-2] * y_ax.step:.4g} {y_ax.unit})' if (y_ax.step and y_ax.unit) else f'y={idx[-2]}'
        parts = [x_str, y_str]
        for d in range(ndim - 2):
            ax = info.axes[d]
            name = roi_mod.axis_name(viewer, image, d)
            if ax.role in ('T', 'Z') and ax.step and ax.unit:
                parts.append(f'{name}={idx[d]} ({idx[d] * ax.step:.4g} {ax.unit})')
            else:
                parts.append(f'{name}={idx[d]}')
        if all(0 <= i < s for i, s in zip(idx, shape)):
            value = np.asarray(image.data[idx])
            if value.ndim == 0:
                v = value.item()
                parts.append(f'value={v:.4g}' if isinstance(v, float) else f'value={v}')
            else:
                parts.append('value=' + ','.join(str(x) for x in value.tolist()))
        self.status_label.setText(f'{viewer.title}   ' + '  '.join(parts))

    # ----------------------------------------------------------------- tools

    def set_tool(self, name: str) -> None:
        if name != 'angle':
            self._angle_points.clear()
        self.tool = name
        for action in self.tool_group.actions():
            action.setChecked(action.data() == name)
        if self.windows.active is not None:
            self.apply_tool(self.windows.active)
        tip = next(t for n, t, _, _ in TOOLS if n == name)
        self.status(tip)

    def apply_tool(self, viewer) -> None:
        """Put ``viewer`` in the mode for the current tool (ImageJ tools are global).

        In 3D view the mouse rotates the volume, so drawing tools stand down
        (otherwise a drag meant to rotate draws shapes in 3D space).
        """
        if roi_mod.target_image(viewer) is None:
            return
        _, _, mode, kind = next(t for t in TOOLS if t[0] == self.tool)
        if viewer.dims.ndisplay == 3:
            for layer in viewer.layers:
                if isinstance(layer, (Shapes, Points, Labels)) and layer.mode != 'pan_zoom':
                    layer.mode = 'pan_zoom'
            viewer.layers.selection.active = roi_mod.target_image(viewer)
            return
        if kind == 'shapes':
            layer = self._roi(viewer)
        elif kind == 'angle':
            for name in (roi_mod.ROI_NAME, roi_mod.POINTS_NAME):
                if name in viewer.layers:
                    viewer.layers[name].mode = 'pan_zoom'
            if self._on_angle_click not in viewer.mouse_drag_callbacks:
                viewer.mouse_drag_callbacks.append(self._on_angle_click)
            viewer.layers.selection.active = roi_mod.target_image(viewer)
            return
        elif kind == 'wand':
            for name in (roi_mod.ROI_NAME, roi_mod.POINTS_NAME):
                if name in viewer.layers:
                    viewer.layers[name].mode = 'pan_zoom'
            if self._on_wand_click not in viewer.mouse_drag_callbacks:
                viewer.mouse_drag_callbacks.append(self._on_wand_click)
            viewer.layers.selection.active = roi_mod.target_image(viewer)
            return
        elif kind == 'points':
            layer = roi_mod.points_layer(viewer)
        elif kind == 'labels':
            layer = self._labels_for_painting(viewer)
            self.windows.show_layer_controls(viewer)
        else:
            for name in (roi_mod.ROI_NAME, roi_mod.POINTS_NAME):
                if name in viewer.layers:
                    viewer.layers[name].mode = 'pan_zoom'
            return
        viewer.layers.selection.active = layer
        layer.mode = mode

    def _on_angle_click(self, viewer, event):
        if self.tool != 'angle' or viewer.dims.ndisplay == 3:
            return
        if getattr(event, 'button', 1) != 1:
            return
        image = roi_mod.target_image(viewer)
        if image is None:
            return
        start_pos = tuple(event.pos) if hasattr(event, 'pos') else None
        coords = image.world_to_data(event.position[-image.ndim :])
        y, x = float(coords[-2]), float(coords[-1])
        moved = False
        yield
        while getattr(event, 'type', '') == 'mouse_move':
            if start_pos is not None and hasattr(event, 'pos'):
                dx = event.pos[0] - start_pos[0]
                dy = event.pos[1] - start_pos[1]
                if dx * dx + dy * dy > 16:
                    moved = True
            yield
        if moved:
            return
        self._run('Angle', lambda: self.angle_click(viewer, y, x))

    def angle_click(self, viewer, y: float, x: float) -> float | None:
        """Record one click of the 3-point Angle tool (arm 1, vertex, arm 2).

        Returns the measured angle in degrees on the 3rd click, else ``None``.
        """
        image = roi_mod.target_image(viewer)
        if image is None:
            raise TikiError('no image open')
        self._angle_points.append((float(y), float(x)))
        layer = self._roi(viewer)
        if len(self._angle_points) == 1:
            prev = roi_mod.current_shape(layer)
            if prev is not None:
                self._last_roi = (prev[0].copy(), prev[1])
            layer.data = []
            self.status(f'Angle: arm 1 at ({x:.1f}, {y:.1f}) — click vertex (2/3)')
            return None
        if len(self._angle_points) == 2:
            pts = np.asarray(self._angle_points, dtype=float)
            layer.data = []
            layer.add_paths([pts])
            self.status(f'Angle: vertex at ({x:.1f}, {y:.1f}) — click arm 2 (3/3)')
            return None
        pts = np.asarray(self._angle_points[:3], dtype=float)
        self._angle_points.clear()
        layer.data = []
        layer.add_paths([pts])
        scale_yx = (float(image.scale[-2]), float(image.scale[-1]))
        deg = ops.measure_angle(pts, scale=scale_yx)
        self.status(f'Angle: {deg:.2f}° (Ctrl+M to add to Results)')
        return deg

    def _on_wand_click(self, viewer, event):
        if self.tool != 'wand' or viewer.dims.ndisplay == 3:
            return
        if getattr(event, 'button', 1) != 1:
            return
        image = roi_mod.target_image(viewer)
        if image is None:
            return
        start_pos = tuple(event.pos) if hasattr(event, 'pos') else None
        coords = image.world_to_data(event.position[-image.ndim :])
        y, x = int(np.floor(coords[-2] + 0.5)), int(np.floor(coords[-1] + 0.5))
        mods = set(getattr(event, 'modifiers', ()))
        moved = False
        yield
        while getattr(event, 'type', '') == 'mouse_move':
            if start_pos is not None and hasattr(event, 'pos'):
                dx = event.pos[0] - start_pos[0]
                dy = event.pos[1] - start_pos[1]
                if dx * dx + dy * dy > 16:
                    moved = True
            yield
        if moved:
            return
        self._run('Magic Wand', lambda: self.wand_select(viewer, y, x, add='Shift' in mods))

    def wand_select(self, viewer, y: int, x: int, add: bool = False):
        image = roi_mod.target_image(viewer)
        if image is None:
            raise TikiError('no image open')
        plane = roi_mod.current_plane(viewer, image)
        if not (0 <= y < plane.shape[0] and 0 <= x < plane.shape[1]):
            return None
        mask = ops.wand_mask(plane, y, x, tolerance=self.wand_tolerance)
        poly = ops.mask_to_polygon(mask)
        if poly is None:
            self.status(f'Magic Wand: region at ({x}, {y}) is too small to outline')
            return None
        layer = self._roi(viewer)
        if not add:
            prev = roi_mod.current_shape(layer)
            if prev is not None:
                self._last_roi = (prev[0].copy(), prev[1])
            layer.data = []
        layer.add_polygons([poly])
        self.status(f'Magic Wand (tol={self.wand_tolerance:g}): {int(mask.sum())} px at ({x}, {y})')
        return poly

    def set_wand_tolerance(self) -> None:
        from qtpy.QtWidgets import QInputDialog

        val, ok = QInputDialog.getDouble(
            self,
            'Wand Tolerance',
            'Tolerance (intensity difference from clicked pixel):',
            self.wand_tolerance,
            0.0,
            1e9,
            2,
        )
        if ok:
            self.wand_tolerance = float(val)
            self.status(f'Magic Wand tolerance = {self.wand_tolerance:g}')

    def _labels_for_painting(self, viewer) -> Labels:
        """The selected Labels layer, else the topmost one, else a new empty one."""
        active = viewer.layers.selection.active
        if isinstance(active, Labels) and active.name not in roi_mod.PREVIEW_NAMES:
            return active
        labels = [ly for ly in viewer.layers if isinstance(ly, Labels) and ly.name not in roi_mod.PREVIEW_NAMES]
        if labels:
            return labels[-1]
        image = roi_mod.target_image(viewer)
        shape = image.data.shape[: image.ndim]
        geometry = axes_mod.geometry(image)
        if np.prod(shape) * 2 > 1 * 2**30:  # >1 GB for a whole movie: paint one plane
            shape, geometry = shape[-2:], axes_mod.geometry(image, ndim=2)
            self.status('Movie too large for full-size labels; painting a single 2D plane')
        layer = Labels(np.zeros(shape, np.uint16), name='labels', opacity=0.6, **geometry)
        viewer.add_layer(layer)
        roi = roi_mod.roi_layer(viewer, create=False)
        if roi is not None:
            viewer.layers.move(viewer.layers.index(roi), len(viewer.layers))
        return layer

    def _roi(self, viewer) -> Shapes:
        existed = roi_mod.roi_layer(viewer, create=False) is not None
        layer = roi_mod.roi_layer(viewer)
        if not existed:
            layer.mouse_drag_callbacks.append(self._replace_previous_roi)
        return layer

    def _replace_previous_roi(self, layer, event):
        """ImageJ keeps one selection: a new ROI replaces the old (Shift adds)."""
        if layer.mode not in DRAW_MODES:
            return
        keep_all = 'Shift' in event.modifiers
        yield
        while event.type == 'mouse_move':
            yield
        if not keep_all:
            QTimer.singleShot(0, lambda: self._prune(layer))

    def _prune(self, layer: Shapes) -> None:
        if layer._is_creating or layer.nshapes < 2:
            return
        if layer.nshapes >= 2:
            self._last_roi = (np.asarray(layer.data[-2]).copy(), layer.shape_type[-2])
        layer.selected_data = set(range(layer.nshapes - 1))
        layer.remove_selected()

    def _on_ndisplay(self, viewer) -> None:
        self.apply_tool(viewer)
        if viewer.dims.ndisplay == 3:
            image = roi_mod.target_image(viewer)
            note = ''
            if image is not None and axes_mod.get(image).z_assumed:
                note = ' z-step unknown, so voxels are drawn as cubes: set it in Image ▸ Properties.'
            self.status('3D view: drag to rotate, shift-drag to pan; drawing tools work in 2D.' + note)
            self._message_until = time.monotonic() + 8

    def _on_active_changed(self, viewer) -> None:
        if viewer is not None:
            self.apply_tool(viewer)
            if viewer.title != self._last_focused_window:
                self._last_focused_window = viewer.title
                self.record_human_event(
                    action='focus_window',
                    mutated=False,
                    params={'window': viewer.title},
                )
        if self.contrast_window is not None and self.contrast_window.isVisible():
            self.contrast_window.set_target(viewer)
        if self.threshold_window is not None and self.threshold_window.isVisible():
            self.threshold_window.set_target(viewer)
        if self.roi_manager is not None and self.roi_manager.isVisible():
            self.roi_manager.refresh_overlay(viewer)
        self._refresh_channels_tool(viewer)

    # ------------------------------------------------------------ helpers

    def require_image(self):
        viewer, image = self.windows.active_image()
        if image is None:
            raise TikiError('no image open')
        return viewer, image

    def open_data(self, data, name, **kwargs):
        viewer = self.windows.new_window(data, name, **kwargs)
        self.apply_tool(viewer)
        return viewer

    def current_roi(self, viewer):
        return roi_mod.current_shape(roi_mod.roi_layer(viewer, create=False))

    # ------------------------------------------------------------- File

    def open_scene_entry(self, data, meta: dict, scene_idx: int | None = None, raise_errors: bool = False):
        """Open one loaded ``(data, meta)`` entry in a new window and return the viewer."""
        metadata = {'path': meta['path']}
        if scene_idx is not None:
            metadata['scene'] = scene_idx
        for key in ('imagej_luts', 'channel_names', 'acquisition', 'raw_metadata', 'container_key'):
            if meta.get(key) is not None:
                metadata[key] = meta[key]
        info = meta['axes']
        open_kw: dict = {'axes': info, 'metadata': metadata}
        rgb = data.ndim == len(info.axes) + 1 and data.shape[-1] in (3, 4)
        if meta.get('first_plane') is not None and not rgb:
            open_kw['contrast_limits'] = ops.saturated_limits(meta['first_plane'])
        luts = meta.get('imagej_luts')
        if info.index('C') is None and not rgb and luts and len(luts) == 1:
            lut = np.asarray(luts[0], dtype=float)
            if lut.shape == (3, 256):
                ramp = np.arange(256, dtype=float)
                if not all(np.allclose(lut[ch], ramp, atol=1.5) for ch in range(3)):
                    from napari.utils.colormaps import Colormap

                    rgba = np.column_stack([np.clip(lut.T / 255.0, 0.0, 1.0), np.ones(256)])
                    open_kw['colormap'] = Colormap(rgba, name='imagej_lut')
        viewer = self.open_data(data, meta['name'], **open_kw)
        msg = f'Opened {meta["name"]}: {info.describe()} {data.dtype} [{info.source}]'
        if info.notes:
            msg += ' — ' + '; '.join(info.notes)
        if not info.confident:
            msg += ' — check Image ▸ Properties (Ctrl+Shift+P)'
        self.status(msg)
        if not info.confident or info.notes:
            self._message_until = time.monotonic() + 10
        if 'warning' in meta:
            if raise_errors:
                self.status(f'{meta["name"]}: {meta["warning"]}')
            else:
                self.report('Open', f'{meta["name"]}: {meta["warning"]}')
        return viewer

    def open_paths(self, paths, raise_errors: bool = False) -> list:
        opened: list = []
        for path in paths:
            p = Path(path)
            try:
                use_bg = p.is_dir() or (p.is_file() and p.stat().st_size > 16 * 2**20)
            except OSError:
                use_bg = False
            try:
                if use_bg:
                    loaded, cancelled = self.run_task(
                        f'Opening {p.name}', 0, lambda _tick, _p=path: io.read_multi(_p)
                    )
                else:
                    loaded, cancelled = io.read_multi(path), False
            except Exception as exc:
                if raise_errors:
                    raise
                traceback.print_exc()
                self.report('Open', f'Could not open {p.name}:\n{exc}')
                continue
            if cancelled:
                self.status(f'Cancelled opening {p.name}')
                continue
            for scene_idx, (data, meta) in enumerate(loaded):
                v = self.open_scene_entry(
                    data,
                    meta,
                    scene_idx=scene_idx if len(loaded) > 1 else None,
                    raise_errors=raise_errors,
                )
                opened.append(v)
            self.record(f'tiki.open({str(path)!r})')
            recent.add(path)
        return opened

    def open_sequence(self, folder_or_paths, **kwargs):
        t0 = time.perf_counter()
        data, meta = io.read_sequence(folder_or_paths, **kwargs)
        info = meta['axes']
        open_kw: dict = {'axes': info, 'metadata': {'path': meta['path']}}
        if not meta.get('rgb'):
            open_kw['contrast_limits'] = ops.saturated_limits(meta['first_plane'])
        viewer = self.open_data(data, meta['name'], **open_kw)
        msg = (
            f'Opened sequence {meta["name"]}: {info.describe()} {data.dtype} '
            f'({meta["n_files"]} files, lazy) in {time.perf_counter() - t0:.2f} s'
        )
        if not info.confident:
            msg += ' — check Image ▸ Properties (Ctrl+Shift+P)'
        self.status(msg)
        if not info.confident:
            self._message_until = time.monotonic() + 10
        return viewer

    def open_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, 'Open', str(Path.home()), io.OPEN_FILTER)
        if paths:
            self.open_paths(paths)

    def open_sample_movie(self) -> None:
        self.open_data(io.synthetic_movie(), 'synthetic_movie.tif')

    def _open_skimage(self, name: str) -> None:
        from skimage import data

        loader_name = 'binary_blobs' if name == 'blobs' else name
        loader = getattr(data, loader_name, None)
        if loader is None:
            raise TikiError(f'Sample dataset {name!r} is not available in this scikit-image version.')
        self.status(f'Loading sample: {name}…')
        try:
            arr, cancelled = self.run_task(f'Loading {name}', 1, lambda _tick: loader())
        except Exception as exc:
            raise TikiError(
                f'Could not load sample {name!r}.\n\n'
                f'Larger scikit-image biology datasets download once from the internet (and are cached locally).\n\n'
                f'Details: {exc}'
            ) from exc
        if cancelled:
            return

        kw: dict = {}
        # Provide physical axes / channel order for 3D & multichannel biology samples
        if loader_name == 'cells3d' and arr.ndim == 4:
            # (60, 2, 256, 256) ZCYX — 0.29 µm Z, 0.26 µm XY (Allen Institute)
            kw['axes'] = axes_mod.AxesInfo(
                [
                    axes_mod.Axis('Z', arr.shape[0], 0.29, 'µm'),
                    axes_mod.Axis('C', arr.shape[1]),
                    axes_mod.Axis('Y', arr.shape[2], 0.26, 'µm'),
                    axes_mod.Axis('X', arr.shape[3], 0.26, 'µm'),
                ],
                source='skimage',
                confident=True,
            )
        elif loader_name == 'kidney' and arr.ndim == 4:
            # (16, 512, 512, 3) ZYXC -> (16, 3, 512, 512) ZCYX so Split Channels works
            arr = np.moveaxis(arr, -1, 1)
            kw['axes'] = axes_mod.AxesInfo(
                [
                    axes_mod.Axis('Z', arr.shape[0]),
                    axes_mod.Axis('C', arr.shape[1]),
                    axes_mod.Axis('Y', arr.shape[2]),
                    axes_mod.Axis('X', arr.shape[3]),
                ],
                source='skimage',
                confident=True,
            )
        elif loader_name == 'lily' and arr.ndim == 3 and arr.shape[-1] == 4:
            # (922, 922, 4) YXC -> (4, 922, 922) CYX (4-channel confocal)
            arr = np.moveaxis(arr, -1, 0)
            kw['axes'] = axes_mod.AxesInfo(
                [
                    axes_mod.Axis('C', arr.shape[0]),
                    axes_mod.Axis('Y', arr.shape[1]),
                    axes_mod.Axis('X', arr.shape[2]),
                ],
                source='skimage',
                confident=True,
            )
        elif loader_name == 'brain' and arr.ndim == 3:
            kw['axes'] = axes_mod.AxesInfo(
                [
                    axes_mod.Axis('Z', arr.shape[0]),
                    axes_mod.Axis('Y', arr.shape[1]),
                    axes_mod.Axis('X', arr.shape[2]),
                ],
                source='skimage',
                confident=True,
            )
        elif loader_name == 'binary_blobs':
            arr = (arr.astype(np.uint8)) * 255

        self.open_data(arr, f'{loader_name}.tif', **kw)
        if loader_name in ('cells3d', 'kidney', 'lily'):
            self.split_channels()
        self.status(f'Opened sample {loader_name} ({arr.shape}, {arr.dtype})')

    def close_active(self) -> None:
        viewer = self.windows.active
        if viewer is not None:
            self.windows.close(viewer)

    def windows_close_all(self) -> None:
        self.windows.close_all()

    @staticmethod
    def _plane_count(data, axes_info=None, rgb: bool = False) -> int:
        shape = tuple(int(s) for s in data.shape)
        plane_ndim = 3 if rgb else 2
        if axes_info is not None:
            is_rgb = len(shape) == len(axes_info.axes) + 1 and shape[-1] in (3, 4)
            plane_ndim = 3 if is_rgb else 2
        lead = shape[:-plane_ndim] if len(shape) > plane_ndim else ()
        return max(1, int(np.prod(lead))) if lead else 1

    def save_layer(self, path: str | Path, layer=None, viewer=None, merge_split: bool = False) -> Path | None:
        from . import contrast

        class _StackedChannels:
            """Lazy view that stacks split-channel layers along ``axis`` without copying."""

            def __init__(self, layers, axis: int):
                self._layers = layers
                self._axis = axis
                base = tuple(int(s) for s in layers[0].data.shape)
                self.shape = base[:axis] + (len(layers),) + base[axis:]
                self.dtype = np.result_type(*(ly.data.dtype for ly in layers))
                self.ndim = len(self.shape)

            def __getitem__(self, idx):
                if not isinstance(idx, tuple):
                    idx = (idx,)
                ch = idx[self._axis]
                rest = idx[: self._axis] + idx[self._axis + 1 :]
                return self._layers[ch].data[rest]

        viewer = viewer or self.windows.active
        if viewer is None:
            raise TikiError('no image open')
        dst = Path(path)
        if merge_split:
            parts = sorted(
                [ly for ly in viewer.layers if isinstance(ly, Image) and 'split_from' in ly.metadata],
                key=lambda ly: ly.metadata.get('channel', 0),
            )
            if not parts:
                raise TikiError('this window has no split channels to merge')
            original = parts[0].metadata['split_from']
            info = axes_mod.get(original)
            c = info.index('C')
            if c is None or len(parts) != original.data.shape[c]:
                data = _StackedChannels(parts, axis=0)
                p_info = axes_mod.get(parts[0])
                info = axes_mod.AxesInfo(
                    [axes_mod.Axis('C', len(parts))] + list(p_info.axes),
                    p_info.source,
                    p_info.confident,
                )
            else:
                data = _StackedChannels(parts, axis=c)
                info = axes_mod.fit(info, data.shape)
            luts = [contrast.layer_lut_bytes(ly) for ly in parts]
            ch_names = [ly.metadata.get('channel_name') or '' for ly in parts]
            total = self._plane_count(data, info)
            _, cancelled = self.run_task(
                f'Saving {dst.name}',
                total,
                lambda tick: io.save_tiff(
                    path,
                    data,
                    axes=info,
                    luts=luts,
                    channel_names=ch_names if any(ch_names) else None,
                    progress=tick,
                ),
            )
            if cancelled:
                self.status(f'Cancelled saving {dst.name}')
                return None
            self.record(f'tiki.save_tiff({str(path)!r}, merge_split=True)')
            self.status(f'Saved hyperstack {path}')
            return dst

        if layer is None:
            active = viewer.layers.selection.active
            if isinstance(active, (Image, Labels)) and active.name not in roi_mod.PREVIEW_NAMES:
                layer = active
            else:
                layer = roi_mod.target_image(viewer)
        if layer is None:
            raise TikiError('no image or labels layer to save')

        if isinstance(layer, Labels):
            info = None
            if layer.metadata.get('axes'):
                info = axes_mod.get(layer)
            else:
                ref = roi_mod.target_image(viewer)
                shape = tuple(layer.data.shape[: layer.ndim])
                if ref is not None:
                    ref_info = axes_mod.get(ref)
                    if len(ref_info.axes) >= layer.ndim:
                        cand = axes_mod.AxesInfo(
                            [axes_mod.Axis(a.role, n, a.step, a.unit)
                             for a, n in zip(ref_info.axes[-layer.ndim :], shape)],
                            ref_info.source,
                            ref_info.confident,
                        )
                        if not cand.problems(shape):
                            info = cand
                if info is None:
                    info = axes_mod.guess(shape)
            total = self._plane_count(layer.data, info)
            _, cancelled = self.run_task(
                f'Saving {dst.name}',
                total,
                lambda tick: io.save_tiff(path, layer.data, axes=info, progress=tick),
            )
            if cancelled:
                self.status(f'Cancelled saving {dst.name}')
                return None
            self.status(f'Saved labels "{layer.name}" to {path}')
            return dst

        info = axes_mod.get(layer)
        luts = None
        if info.index('C') is None and not layer.rgb and layer.colormap.name != 'gray':
            luts = [contrast.layer_lut_bytes(layer)]
        ch_names = layer.metadata.get('channel_names')
        if not ch_names and layer.metadata.get('channel_name'):
            ch_names = [layer.metadata['channel_name']]
        total = self._plane_count(layer.data, info, rgb=bool(layer.rgb))
        _, cancelled = self.run_task(
            f'Saving {dst.name}',
            total,
            lambda tick: io.save_tiff(
                path, layer.data, axes=info, luts=luts, channel_names=ch_names, progress=tick
            ),
        )
        if cancelled:
            self.status(f'Cancelled saving {dst.name}')
            return None
        self.record(f'tiki.save_tiff({str(path)!r})')
        self.status(f'Saved {path}')
        return dst

    @staticmethod
    def _default_tiff_name(layer) -> str:
        raw = layer.metadata.get('path') or layer.name or 'image'
        p = Path(raw)
        return p.with_suffix('.tif').name if p.name else 'image.tif'

    def save_as(self) -> None:
        viewer = self.windows.active
        if viewer is None:
            raise TikiError('no image open')
        savable = [
            ly for ly in viewer.layers
            if isinstance(ly, (Image, Labels)) and ly.name not in roi_mod.PREVIEW_NAMES
        ]
        if not savable:
            raise TikiError('no image or labels layer to save')
        parts = [ly for ly in savable if isinstance(ly, Image) and 'split_from' in ly.metadata]
        merge_split = False
        chosen = savable[-1]

        if parts or len(savable) > 1:
            dlg = QDialog(self)
            style.apply(dlg)
            dlg.setWindowTitle('Save As TIFF')
            form = QFormLayout(dlg)
            what = QComboBox()
            if parts:
                orig = parts[0].metadata['split_from']
                what.addItem(f'Merged hyperstack ({orig.name}, {len(parts)} channels)', ('merge', orig))
            active = viewer.layers.selection.active
            for ly in savable:
                kind = 'Labels' if isinstance(ly, Labels) else 'Image'
                what.addItem(f'{ly.name} ({kind})', ('layer', ly))
            if not parts and active in savable:
                idx = next(i for i in range(what.count()) if what.itemData(i) == ('layer', active))
                what.setCurrentIndex(idx)
            form.addRow('Save:', what)
            buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            buttons.accepted.connect(dlg.accept)
            buttons.rejected.connect(dlg.reject)
            form.addRow(buttons)
            if dlg.exec_() != QDialog.Accepted:
                return
            mode, target = what.currentData()
            if mode == 'merge':
                merge_split = True
                default_name = self._default_tiff_name(target)
            else:
                chosen = target
                default_name = self._default_tiff_name(chosen)
        else:
            chosen = savable[0]
            default_name = self._default_tiff_name(chosen)

        path, _ = QFileDialog.getSaveFileName(
            self, 'Save As TIFF', default_name, 'TIFF (*.tif *.tiff);;OME-TIFF (*.ome.tif)'
        )
        if path:
            self.save_layer(path, layer=chosen, viewer=viewer, merge_split=merge_split)

    # ------------------------------------------------------------- Edit

    def select_all(self) -> None:
        viewer, image = self.require_image()
        h, w = roi_mod.spatial_shape(image)
        layer = self._roi(viewer)
        corners = [[-0.5, -0.5], [-0.5, w - 0.5], [h - 0.5, w - 0.5], [h - 0.5, -0.5]]
        layer.data = []
        layer.add_rectangles(np.array([corners], dtype=float))

    def select_none(self) -> None:
        viewer = self.windows.active
        layer = roi_mod.roi_layer(viewer, create=False) if viewer else None
        if layer is not None and layer.nshapes:
            cur = roi_mod.current_shape(layer)
            if cur is not None:
                self._last_roi = (cur[0].copy(), cur[1])
            layer.data = []

    UNDO_MAX = 10
    UNDO_MAX_BYTES = 256 * 2**20

    @staticmethod
    def _estimate_nbytes(data) -> int | None:
        nb = getattr(data, 'nbytes', None)
        if isinstance(nb, (int, np.integer)):
            return int(nb)
        shape = getattr(data, 'shape', None)
        dtype = getattr(data, 'dtype', None)
        if shape is not None and dtype is not None:
            try:
                return int(np.prod(shape)) * int(np.dtype(dtype).itemsize)
            except Exception:
                return None
        return None

    def _snapshot_layer_state(self, label: str, viewer, layer, in_place: bool = False) -> dict | None:
        raw = layer.data
        est = self._estimate_nbytes(raw)
        if est is not None and est > self.UNDO_MAX_BYTES:
            return None
        if hasattr(raw, 'compute') and not in_place:
            snapshot = raw
            snap_bytes = 0
        else:
            arr = np.asarray(raw)
            if arr.nbytes > self.UNDO_MAX_BYTES:
                return None
            snapshot = arr.copy()
            snap_bytes = int(arr.nbytes)
        return {
            'kind': 'data',
            'label': label,
            'viewer': viewer,
            'layer': layer,
            'data': snapshot,
            'bytes': snap_bytes,
            'axes': axes_mod.get(layer).to_dict(),
            'had_modified': 'modified' in layer.metadata,
            'modified': layer.metadata.get('modified'),
        }

    def push_undo_data(self, label: str, viewer, layer, in_place: bool = False) -> bool:
        """Snapshot ``layer.data`` and axes before an edit without materializing oversized lazy arrays."""
        meta_mod.ensure_identity(layer)
        rev_before = meta_mod.get_revision(layer)
        entry = self._snapshot_layer_state(label, viewer, layer, in_place=in_place)
        if entry is None:
            self._undo_stack.append(
                {'kind': 'too_large', 'label': label, 'viewer': viewer, 'layer': layer, 'bytes': 0}
            )
            self._trim_undo_stack()
            ok = False
        else:
            self._undo_stack.append(entry)
            self._trim_undo_stack()
            ok = True
        rev_after = meta_mod.bump_revision(layer)
        self.record_human_event(
            action=label,
            mutated=True,
            layers=[meta_mod.layer_ref(layer)],
            extra={
                'revision_before': rev_before,
                'revision_after': rev_after,
                'window': getattr(viewer, 'title', None),
            },
        )
        return ok

    def push_undo_layer(self, label: str, viewer, layer) -> None:
        """Register a newly created layer so Edit ▸ Undo removes it."""
        meta_mod.ensure_identity(layer)
        self._attach_layer_hooks(layer)
        self._undo_stack.append(
            {'kind': 'layer', 'label': label, 'viewer': viewer, 'layer': layer, 'bytes': 0}
        )
        self._trim_undo_stack()
        self.record_human_event(
            action=label,
            mutated=True,
            layers=[meta_mod.layer_ref(layer)],
            extra={'window': getattr(viewer, 'title', None)},
        )

    # ------------------------------------------------------ provenance hooks

    def record_human_event(
        self,
        *,
        action: str,
        ok: bool = True,
        mutated: bool = False,
        layers: list[dict] | None = None,
        params: dict | None = None,
        error: str | None = None,
        extra: dict | None = None,
    ) -> dict | None:
        """Record a human GUI event in ``self.ledger`` (skipped during bridge RPC calls)."""
        if self._ledger_in_bridge_call:
            return None
        return self.ledger.record(
            actor='human',
            source='gui',
            action=action,
            ok=ok,
            mutated=mutated,
            layers=layers,
            params=params,
            error=error,
            extra=extra,
        )

    def _sync_viewer_hooks(self) -> None:
        open_ids = {id(v) for v in self.windows.viewers}
        self._hooked_viewers &= open_ids
        for viewer in self.windows.viewers:
            vid = id(viewer)
            for ly in viewer.layers:
                if ly.name not in roi_mod.PREVIEW_NAMES:
                    self._attach_layer_hooks(ly)
            if vid not in self._hooked_viewers:
                self._hooked_viewers.add(vid)
                viewer.layers.events.inserted.connect(self._on_layer_inserted)

    def _on_layer_inserted(self, event) -> None:
        ly = getattr(event, 'value', None)
        if ly is not None and getattr(ly, 'name', None) not in roi_mod.PREVIEW_NAMES:
            self._attach_layer_hooks(ly)

    def _attach_layer_hooks(self, layer) -> None:
        from napari.layers import Points, Shapes

        meta_mod.ensure_identity(layer)
        lid = id(layer)
        if isinstance(layer, Labels):
            if lid not in self._hooked_label_layers:
                self._hooked_label_layers.add(lid)
                paint_emitter = getattr(getattr(layer, 'events', None), 'paint', None)
                if paint_emitter is not None:
                    paint_emitter.connect(lambda ev, ly=layer: self._on_labels_paint(ly, ev))
        elif isinstance(layer, (Shapes, Points)):
            if lid not in self._hooked_annotation_layers:
                self._hooked_annotation_layers.add(lid)
                data_emitter = getattr(getattr(layer, 'events', None), 'data', None)
                if data_emitter is not None:
                    data_emitter.connect(lambda _ev, ly=layer: self._on_canvas_annotation_changed(ly))

    def _on_canvas_annotation_changed(self, layer) -> None:
        """Record human ROI / Points drawing events so agents immediately see what the user selected."""
        if self._ledger_in_bridge_call:
            return
        from napari.layers import Points, Shapes

        win_title = None
        for v in self.windows.viewers:
            if layer in v.layers:
                win_title = v.title
                break
        if isinstance(layer, Shapes):
            n = int(getattr(layer, 'nshapes', len(layer.data)))
            info: dict = {'window': win_title, 'layer': layer.name, 'count': n}
            if n > 0:
                idx = max(layer.selected_data) if getattr(layer, 'selected_data', None) else (n - 1)
                idx = min(max(0, int(idx)), n - 1)
                verts = np.asarray(layer.data[idx], dtype=float)
                if verts.ndim == 2 and verts.shape[0] > 0 and verts.shape[1] >= 2:
                    ys, xs = verts[:, -2], verts[:, -1]
                    info['shape_type'] = str(layer.shape_type[idx])
                    info['bbox_yx'] = [int(np.floor(ys.min())), int(np.floor(xs.min())), int(np.ceil(ys.max())), int(np.ceil(xs.max()))]
                    info['centroid_yx'] = [round(float(ys.mean()), 1), round(float(xs.mean()), 1)]
            self.record_human_event(
                action='roi_drawn',
                mutated=False,
                layers=[meta_mod.layer_ref(layer)],
                params=info,
            )
        elif isinstance(layer, Points):
            pts = np.asarray(layer.data, dtype=float)
            n = int(len(pts))
            info = {'window': win_title, 'layer': layer.name, 'count': n}
            if n > 0 and pts.ndim == 2 and pts.shape[1] >= 2:
                info['last_point_yx'] = [round(float(pts[-1, -2]), 1), round(float(pts[-1, -1]), 1)]
            self.record_human_event(
                action='points_placed',
                mutated=False,
                layers=[meta_mod.layer_ref(layer)],
                params=info,
            )

    def _on_labels_paint(self, layer, event) -> None:
        atoms = getattr(event, 'value', None)
        if not atoms:
            return
        lid = id(layer)
        buf = self._pending_paint.get(lid)
        if buf is None:
            buf = {
                'layer': layer,
                'atoms': [],
                'tool': str(getattr(layer, 'mode', 'paint')),
            }
            self._pending_paint[lid] = buf
        if isinstance(atoms, (list, tuple)):
            buf['atoms'].extend(atoms)
        else:
            buf['atoms'].append(atoms)
        self._paint_flush_timer.start()

    def flush_paint_strokes(self) -> None:
        """Coalesce buffered Labels paint atoms into one ledger event per layer."""
        if not self._pending_paint:
            return
        pending = list(self._pending_paint.values())
        self._pending_paint.clear()
        for buf in pending:
            layer = buf['layer']
            atoms = buf['atoms']
            if not atoms:
                continue
            data = getattr(layer, 'data', None)
            if not isinstance(data, np.ndarray):
                # Still bump revision & record minimal event without materializing lazy arrays
                rev_before = meta_mod.get_revision(layer)
                rev_after = meta_mod.bump_revision(layer, manual=True)
                self.record_human_event(
                    action='label_paint',
                    mutated=True,
                    layers=[meta_mod.layer_ref(layer)],
                    extra={
                        'tool': buf['tool'],
                        'revision_before': rev_before,
                        'revision_after': rev_after,
                    },
                )
                continue

            ndim = data.ndim
            mins = [data.shape[d] for d in range(ndim)]
            maxs = [0 for _ in range(ndim)]
            label_value = None
            changed_pixels = 0
            valid_atoms = []

            for atom in atoms:
                slice_key = getattr(atom, 'slice_key', None)
                mask = getattr(atom, 'mask', None)
                old_vals = getattr(atom, 'old_values', None)
                new_val = getattr(atom, 'new_value', None)
                if slice_key is None or mask is None or old_vals is None:
                    continue
                if new_val is not None:
                    try:
                        label_value = int(new_val)
                    except (TypeError, ValueError):
                        label_value = str(new_val)
                # Normalize slice_key to (start, stop) per axis
                norm_slices: list[tuple[int, int]] = []
                for d, sk in enumerate(slice_key):
                    if isinstance(sk, slice):
                        s0, s1, _ = sk.indices(data.shape[d])
                    else:
                        idx = int(sk)
                        s0, s1 = idx, idx + 1
                    norm_slices.append((s0, s1))
                    if s0 < mins[d]:
                        mins[d] = s0
                    if s1 > maxs[d]:
                        maxs[d] = s1
                changed_pixels += int(np.count_nonzero(mask))
                valid_atoms.append((norm_slices, mask, old_vals))

            if not valid_atoms or any(maxs[d] <= mins[d] for d in range(ndim)):
                continue

            bbox_slices = tuple(slice(mins[d], maxs[d]) for d in range(ndim))
            after_region = np.array(data[bbox_slices], copy=True)
            before_region = after_region.copy()
            # Rewind atoms in reverse order to reconstruct exact before_region
            for norm_slices, mask, old_vals in reversed(valid_atoms):
                rel = tuple(
                    slice(norm_slices[d][0] - mins[d], norm_slices[d][1] - mins[d])
                    for d in range(ndim)
                )
                sub = before_region[rel]
                try:
                    sub[mask] = old_vals
                except Exception:
                    pass

            before_hash = hashlib.sha256(np.ascontiguousarray(before_region).tobytes()).hexdigest()
            after_hash = hashlib.sha256(np.ascontiguousarray(after_region).tobytes()).hexdigest()
            rev_before = meta_mod.get_revision(layer)
            rev_after = meta_mod.bump_revision(layer, manual=True)
            self.record_human_event(
                action='label_paint',
                mutated=True,
                layers=[meta_mod.layer_ref(layer)],
                extra={
                    'tool': buf['tool'],
                    'label_value': label_value,
                    'bbox': [[int(mins[d]), int(maxs[d])] for d in range(ndim)],
                    'changed_pixels': int(changed_pixels),
                    'before_hash': before_hash,
                    'after_hash': after_hash,
                    'revision_before': rev_before,
                    'revision_after': rev_after,
                },
            )

    def _trim_undo_stack(self) -> None:
        while len(self._undo_stack) > self.UNDO_MAX:
            self._undo_stack.pop(0)
        total_bytes = sum(e.get('bytes', 0) for e in self._undo_stack)
        while total_bytes > self.UNDO_MAX_BYTES and self._undo_stack:
            total_bytes -= self._undo_stack.pop(0).get('bytes', 0)

    def _prune_undo_stack(self) -> None:
        open_viewers = set(self.windows.viewers)
        if not self._undo_stack:
            return
        self._undo_stack = [e for e in self._undo_stack if e['viewer'] in open_viewers]

    @staticmethod
    def _restore_data_entry(v, e: dict) -> None:
        ly = e['layer']
        if ly not in v.layers:
            return
        ly.data = e['data']
        if e.get('axes'):
            axes_mod.apply(v, ly, axes_mod.AxesInfo.from_dict(e['axes']))
        if e.get('had_modified'):
            ly.metadata['modified'] = e.get('modified')
        else:
            ly.metadata.pop('modified', None)

    def undo(self) -> None:
        """Undo the last Labels paint stroke, destructive crop, or added layer."""
        self.flush_paint_strokes()
        viewer = self.windows.active
        if viewer is not None:
            active = viewer.layers.selection.active
            if isinstance(active, Labels) and len(getattr(active, '_undo_history', ())):
                active.undo()
                self.status(f'Undo paint on "{active.name}"')
                return

        while self._undo_stack:
            idx = len(self._undo_stack) - 1
            if viewer is not None:
                for k in range(len(self._undo_stack) - 1, -1, -1):
                    if self._undo_stack[k]['viewer'] is viewer:
                        idx = k
                        break
            entry = self._undo_stack.pop(idx)
            v = entry['viewer']
            if v not in self.windows.viewers:
                continue
            if entry['kind'] == 'too_large':
                raise TikiError(f'Cannot undo {entry["label"]}: image exceeded undo memory limit')
            if entry['kind'] == 'batch':
                sub_entries = [s for s in entry.get('entries', ()) if s['layer'] in v.layers]
                if not sub_entries:
                    continue
                for s in sub_entries:
                    self._restore_data_entry(v, s)
                v.reset_view()
                self.status(f'Undo {entry["label"]}')
                return
            ly = entry['layer']
            if ly not in v.layers:
                continue
            if entry['kind'] == 'data':
                self._restore_data_entry(v, entry)
                v.reset_view()
            else:
                v.layers.remove(ly)
                self.reapply_tool(v)
            self.status(f'Undo {entry["label"]}')
            return

        raise TikiError('nothing to undo')

    def apply_memory_settings(
        self,
        cfg: settings_mod.MemorySettings,
        *,
        persist: bool = True,
    ) -> settings_mod.MemorySettings:
        """Apply Undo and Agent Checkpoint memory budgets live (and optionally save to disk)."""
        if persist:
            settings_mod.save(cfg)
            cfg = settings_mod.load()
        self.memory_settings = cfg
        self.autonomy_config = settings_mod.to_autonomy_config(cfg)
        self.UNDO_MAX = cfg.undo_max_steps
        self.UNDO_MAX_BYTES = cfg.undo_max_bytes
        self._trim_undo_stack()
        for am, act in self._autonomy_mode_actions.items():
            act.blockSignals(True)
            act.setChecked(am == self.autonomy_config.mode)
            act.blockSignals(False)
        if self.agent_bridge is not None:
            self.agent_bridge.apply_checkpoint_budget(
                max_bytes=cfg.checkpoint_max_bytes,
                max_count=cfg.checkpoint_max_count,
                disk_spill_bytes=cfg.checkpoint_disk_spill_bytes,
            )
            self.agent_bridge._autonomy = self.autonomy_config
        if self.agent_activity_window is not None:
            self.agent_activity_window.sync_controls()
        return cfg

    def memory_options_dialog(self) -> None:
        """Edit ▸ Options ▸ Memory & Limits… — configure Undo and Checkpoint budgets."""
        cfg = self.memory_settings
        dlg = QDialog(self)
        dlg.setWindowTitle('Memory & Limits')
        layout = QVBoxLayout(dlg)

        form = QFormLayout()

        undo_mb = QSpinBox(dlg)
        undo_mb.setRange(16, 65536)
        undo_mb.setSingleStep(64)
        undo_mb.setSuffix(' MB')
        undo_mb.setValue(cfg.undo_max_mb)
        form.addRow('Undo memory budget:', undo_mb)

        undo_steps = QSpinBox(dlg)
        undo_steps.setRange(1, 100)
        undo_steps.setValue(cfg.undo_max_steps)
        form.addRow('Max undo steps:', undo_steps)

        cp_mb = QSpinBox(dlg)
        cp_mb.setRange(32, 65536)
        cp_mb.setSingleStep(64)
        cp_mb.setSuffix(' MB')
        cp_mb.setValue(cfg.checkpoint_max_mb)
        form.addRow('Checkpoint RAM budget:', cp_mb)

        cp_count = QSpinBox(dlg)
        cp_count.setRange(1, 50)
        cp_count.setValue(cfg.checkpoint_max_count)
        form.addRow('Max checkpoints:', cp_count)

        spill_mb = QSpinBox(dlg)
        spill_mb.setRange(0, 4096)
        spill_mb.setSingleStep(16)
        spill_mb.setSuffix(' MB')
        spill_mb.setSpecialValueText('0 MB (always disk)')
        spill_mb.setToolTip(
            'Checkpoint layers larger than this threshold are saved as temporary .npy files on disk '
            'instead of RAM. Set to 0 MB to spill all checkpoint arrays to disk.'
        )
        spill_mb.setValue(cfg.checkpoint_disk_spill_mb)
        form.addRow('Checkpoint disk-spill threshold:', spill_mb)

        autonomy_box = QComboBox(dlg)
        for amode in autonomy_mod.AUTONOMY_MODES:
            autonomy_box.addItem(amode.title(), amode)
        aidx = autonomy_box.findData(cfg.autonomy_mode)
        if aidx >= 0:
            autonomy_box.setCurrentIndex(aidx)
        form.addRow('Scientific autonomy mode:', autonomy_box)

        agent_rt = QSpinBox(dlg)
        agent_rt.setRange(5, 3600)
        agent_rt.setSuffix(' s')
        agent_rt.setValue(cfg.agent_max_runtime_s)
        form.addRow('Agent max runtime:', agent_rt)

        agent_ram = QSpinBox(dlg)
        agent_ram.setRange(64, 131072)
        agent_ram.setSingleStep(128)
        agent_ram.setSuffix(' MB')
        agent_ram.setValue(cfg.agent_max_ram_mb)
        form.addRow('Agent RAM budget:', agent_ram)

        agent_cands = QSpinBox(dlg)
        agent_cands.setRange(1, 200)
        agent_cands.setValue(cfg.agent_max_candidates)
        form.addRow('Agent max candidates:', agent_cands)

        agent_snap = QSpinBox(dlg)
        agent_snap.setRange(128, 4096)
        agent_snap.setSingleStep(128)
        agent_snap.setSuffix(' px')
        agent_snap.setValue(cfg.agent_max_snapshot_size)
        form.addRow('Agent max snapshot size:', agent_snap)

        agent_out = QSpinBox(dlg)
        agent_out.setRange(16, 65536)
        agent_out.setSingleStep(64)
        agent_out.setSuffix(' MB')
        agent_out.setValue(cfg.agent_max_output_mb)
        form.addRow('Agent max output size:', agent_out)

        layout.addLayout(form)

        undo_used = sum(e.get('bytes', 0) for e in self._undo_stack) / (2**20)
        cp_ram = 0.0
        cp_disk = 0.0
        if self.agent_bridge is not None:
            usage = self.agent_bridge.checkpoint_usage()
            cp_ram = usage['ram_bytes'] / (2**20)
            cp_disk = usage['disk_bytes'] / (2**20)
        usage_label = QLabel(
            f'Current usage — Undo: {undo_used:.1f} MB ({len(self._undo_stack)} steps), '
            f'Checkpoints: {cp_ram:.1f} MB RAM / {cp_disk:.1f} MB disk',
            dlg,
        )
        usage_label.setStyleSheet('color: #555; font-size: 11px;')
        layout.addWidget(usage_label)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults,
            dlg,
        )
        defaults = settings_mod.MemorySettings()

        def _reset_defaults() -> None:
            undo_mb.setValue(defaults.undo_max_mb)
            undo_steps.setValue(defaults.undo_max_steps)
            cp_mb.setValue(defaults.checkpoint_max_mb)
            cp_count.setValue(defaults.checkpoint_max_count)
            spill_mb.setValue(defaults.checkpoint_disk_spill_mb)
            idx = autonomy_box.findData(defaults.autonomy_mode)
            if idx >= 0:
                autonomy_box.setCurrentIndex(idx)
            agent_rt.setValue(defaults.agent_max_runtime_s)
            agent_ram.setValue(defaults.agent_max_ram_mb)
            agent_cands.setValue(defaults.agent_max_candidates)
            agent_snap.setValue(defaults.agent_max_snapshot_size)
            agent_out.setValue(defaults.agent_max_output_mb)

        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(_reset_defaults)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)

        if dlg.exec_() == QDialog.Accepted:
            updated = settings_mod.MemorySettings(
                undo_max_mb=undo_mb.value(),
                undo_max_steps=undo_steps.value(),
                checkpoint_max_mb=cp_mb.value(),
                checkpoint_max_count=cp_count.value(),
                checkpoint_disk_spill_mb=spill_mb.value(),
                autonomy_mode=str(autonomy_box.currentData() or defaults.autonomy_mode),
                agent_max_runtime_s=agent_rt.value(),
                agent_max_ram_mb=agent_ram.value(),
                agent_max_gpu_mb=cfg.agent_max_gpu_mb,
                agent_max_candidates=agent_cands.value(),
                agent_max_snapshot_size=agent_snap.value(),
                agent_max_output_mb=agent_out.value(),
            )
            self.apply_memory_settings(updated, persist=True)
            self.status(
                f'Memory limits updated (Undo {updated.undo_max_mb} MB, '
                f'Checkpoints {updated.checkpoint_max_mb} MB RAM / spill >{updated.checkpoint_disk_spill_mb} MB)'
            )

    def restore_selection(self) -> None:
        viewer, _ = self.require_image()
        if self._last_roi is None:
            raise TikiError('no previous selection to restore')
        verts, kind = self._last_roi
        layer = self._roi(viewer)
        cur = roi_mod.current_shape(layer)
        if cur is not None:
            self._last_roi = (cur[0].copy(), cur[1])
        layer.data = []
        layer.add(verts, shape_type=kind)
        self.status(f'Restored {kind} selection')

    def invert(self):
        viewer, image = self.require_image()
        total = int(np.prod(image.data.shape[: image.ndim - 2])) if image.ndim > 2 else 1
        out, cancelled = self.run_task(
            'Invert', total, lambda tick: ops.invert_image(image.data, rgb=bool(image.rgb), progress=tick)
        )
        if cancelled:
            self.status('Invert cancelled')
            return None
        info = axes_mod.fit(axes_mod.get(image), out.shape[:-1] if image.rgb else out.shape)
        kw: dict = {'axes': info, 'rgb': bool(image.rgb)}
        if not image.rgb:
            kw['colormap'] = image.colormap
        v = self.open_data(out, f'Inv_{image.name}', **kw)
        self.record("tiki.run('Invert')")
        self.status(f'Inverted {image.name}')
        return v

    # ------------------------------------------------------------- Image

    def flip(self, axis: str = 'horizontal'):
        viewer, image = self.require_image()
        out = ops.flip_image(image.data, axis=axis, rgb=bool(image.rgb))
        info = axes_mod.fit(axes_mod.get(image), out.shape[:-1] if image.rgb else out.shape)
        kw: dict = {'axes': info}
        if not image.rgb:
            kw['colormap'] = image.colormap
        tag = 'FlipH' if axis == 'horizontal' else 'FlipV'
        v = self.open_data(out, f'{tag}_{image.name}', **kw)
        self.record(f"tiki.run({'Flip Horizontally' if axis == 'horizontal' else 'Flip Vertically'!r})")
        self.status(f'Flipped {image.name} ({axis})')
        return v

    def rotate_90(self, k: int = -1):
        viewer, image = self.require_image()
        out = ops.rotate_90(image.data, k=k, rgb=bool(image.rgb))
        info = axes_mod.get(image)
        new_axes = [axes_mod.Axis(a.role, a.size, a.step, a.unit) for a in info.axes]
        # Swapping spatial height/width swaps Y and X sizes and steps
        y_ax, x_ax = new_axes[-2], new_axes[-1]
        new_axes[-2] = axes_mod.Axis('Y', out.shape[-3 if image.rgb else -2], x_ax.step, x_ax.unit)
        new_axes[-1] = axes_mod.Axis('X', out.shape[-2 if image.rgb else -1], y_ax.step, y_ax.unit)
        new_info = axes_mod.AxesInfo(new_axes, info.source, info.confident, list(info.notes))
        kw: dict = {'axes': new_info}
        if not image.rgb:
            kw['colormap'] = image.colormap
        tag = 'Rot90R' if k < 0 else 'Rot90L'
        v = self.open_data(out, f'{tag}_{image.name}', **kw)
        self.record(f"tiki.run({'Rotate 90° Right' if k < 0 else 'Rotate 90° Left'!r})")
        self.status(f'Rotated {image.name} 90° {"right" if k < 0 else "left"}')
        return v

    def convert_type(self, target_dtype: str):
        viewer, image = self.require_image()
        if image.rgb and target_dtype != 'uint8':
            raise TikiError('RGB images can only be converted via Image ▸ Type ▸ 8-bit or split first')
        scale_range = None
        if not image.rgb and target_dtype in ('uint8', 'uint16'):
            scale_range = tuple(map(float, image.contrast_limits))
        total = int(np.prod(image.data.shape[: image.ndim - 2])) if image.ndim > 2 else 1
        out, cancelled = self.run_task(
            f'Convert to {target_dtype}',
            total,
            lambda tick: ops.convert_type(image.data, target_dtype, scale_range=scale_range, progress=tick),
        )
        if cancelled:
            self.status('Type conversion cancelled')
            return None
        info = axes_mod.fit(axes_mod.get(image), out.shape[:-1] if image.rgb else out.shape)
        kw: dict = {'axes': info}
        if not image.rgb:
            kw['colormap'] = image.colormap
        v = self.open_data(out, f'{target_dtype}_{image.name}', **kw)
        label = {'uint8': '8-bit', 'uint16': '16-bit', 'float32': '32-bit'}.get(target_dtype)
        if label:
            self.record(f'tiki.run({label!r})')
        self.status(f'Converted {image.name} to {target_dtype}')
        return v

    def flatten_rgb(self):
        viewer, image = self.require_image()
        visible = [
            ly for ly in viewer.layers
            if isinstance(ly, Image) and ly.visible and ly.name not in roi_mod.PREVIEW_NAMES and not ly.rgb
        ]
        if not visible:
            raise TikiError('no visible greyscale image layers to flatten into RGB')
        ref_shape = visible[0].data.shape
        same = [ly for ly in visible if ly.data.shape == ref_shape]
        if any(axes_mod.get(ly).index('C') is not None for ly in same):
            raise TikiError('split channels first before flattening to RGB', fix='split')
        total = int(np.prod(ref_shape[:-2])) if len(ref_shape) > 2 else 1
        specs = [(ly.data, ly.colormap, tuple(map(float, ly.contrast_limits))) for ly in same]
        rgb, cancelled = self.run_task('RGB Color', total, lambda tick: ops.composite_rgb(specs, progress=tick))
        if cancelled:
            self.status('RGB conversion cancelled')
            return None
        info = axes_mod.fit(axes_mod.get(same[0]), rgb.shape[:-1])
        v = self.open_data(rgb, f'RGB_{viewer.title}', axes=info, rgb=True)
        self.status(f'Flattened {len(same)} layer(s) to RGB')
        return v

    def _set_dock(self, dock_name: str) -> None:
        viewer = self.windows.active
        if viewer is None:
            raise TikiError('no image open')
        dock = getattr(viewer.window._qt_viewer, dock_name)
        dock.setVisible(not dock.isVisible())

    def toggle_layer_controls(self) -> None:
        viewer, image = self.require_image()
        viewer.layers.selection.active = image
        self._set_dock('dockLayerControls')

    def toggle_layer_list(self) -> None:
        self._set_dock('dockLayerList')

    def properties(self) -> None:
        from .properties import PropertiesDialog

        viewer, image = self.require_image()
        dlg = PropertiesDialog(self, viewer, image)
        if dlg.exec_() == QDialog.Accepted:
            info = dlg.apply()
            self.status(f'{image.name}: {info.describe()}')

    def split_channels(self) -> None:
        from . import channels

        viewer, image = self.require_image()
        if axes_mod.get(image).index('C') is None:
            imgs = [ly for ly in viewer.layers if isinstance(ly, Image) and ly.name not in roi_mod.PREVIEW_NAMES]
            if len(imgs) > 1:
                for ly in imgs:
                    kw: dict = {'axes': axes_mod.get(ly), 'rgb': bool(ly.rgb)}
                    if not ly.rgb:
                        kw['colormap'] = ly.colormap
                        kw['contrast_limits'] = tuple(map(float, ly.contrast_limits))
                    self.open_data(ly.data, ly.name, **kw)
                self.status(f'Opened {len(imgs)} channels in separate windows')
                return
        layers = channels.split(viewer, image)
        self.reapply_tool(viewer)
        self._refresh_channels_tool(viewer)
        self.record("tiki.run('Split Channels')")
        self.status(f'Split {image.name} into {len(layers)} channel layers (run Split Channels again for separate windows)')

    def merge_channels(self):
        from . import channels

        viewer = self.windows.active
        if viewer is not None and any(
            isinstance(ly, Image) and 'split_from' in ly.metadata for ly in viewer.layers
        ):
            layer = channels.merge(viewer)
            self.reapply_tool(viewer)
            self._refresh_channels_tool(viewer)
            self.record("tiki.run('Merge Channels')")
            self.status(f'Merged channels back into {layer.name}')
            return layer
        return self._process('merge_channels_dialog')

    def channels_tool(self) -> None:
        from .channels import ChannelsTool

        if getattr(self, 'channels_window', None) is None:
            self.channels_window = ChannelsTool(self)
        self.channels_window.refresh()
        focus_mod.show_window(self.channels_window, raise_window=True)

    def _refresh_channels_tool(self, viewer=None) -> None:
        win = getattr(self, 'channels_window', None)
        if win is not None and win.isVisible():
            win.refresh(viewer)

    def brightness_contrast(self) -> None:
        from .contrast import BrightnessContrastWindow

        viewer, _ = self.require_image()
        if self.contrast_window is None:
            self.contrast_window = BrightnessContrastWindow(self)
        win = self.contrast_window
        focus_mod.show_window(win, raise_window=True)
        win.set_target(viewer)

    def set_lut(self, name: str) -> None:
        from . import contrast

        viewer, image = self.require_image()
        contrast.apply_lut(image, name)
        self._refresh_channels_tool(viewer)
        self.record(f'tiki.set_lut({name!r})')
        self.status(f'{image.name}: LUT → {name}')

    def threshold(self) -> None:
        from .threshold import ThresholdWindow

        viewer, image = self.require_image()
        if self.threshold_window is None:
            self.threshold_window = ThresholdWindow(self)
        win = self.threshold_window
        focus_mod.show_window(win, raise_window=True)
        win.set_target(viewer)
        win.update_preview()

    def enhance_contrast(self) -> None:
        viewer, image = self.require_image()
        current = self.current_roi(viewer)
        plane = roi_mod.current_plane(viewer, image)
        if current is not None and current[1] not in ('line', 'path'):
            plane = plane[roi_mod.shape_mask(*current, plane.shape)]
        lo, hi = ops.saturated_limits(plane)
        image.contrast_limits_range = (min(lo, image.contrast_limits_range[0]), max(hi, image.contrast_limits_range[1]))
        image.contrast_limits = (lo, hi)
        self.record("tiki.run('Enhance Contrast')")
        self.status(f'Display range {lo:.4g}–{hi:.4g} (0.35% saturated)')

    def reset_contrast(self) -> None:
        viewer, image = self.require_image()
        image.reset_contrast_limits()
        self.record("tiki.run('Reset Display Range')")

    def sync_display(self, viewer=None) -> int:
        from . import contrast

        if viewer is None:
            viewer, _ = self.require_image()
        return contrast.sync_display_across_windows(self, viewer)

    def show_info(self):
        from .widgets import InfoWindow

        viewer, image = self.require_image()
        win = InfoWindow(viewer, image)
        self.keep_window(win)
        focus_mod.show_window(win, raise_window=True)
        return win

    def _roi_box(self, viewer, image):
        current = self.current_roi(viewer)
        if current is None or current[1] in ('line', 'path'):
            return None
        return roi_mod.shape_box(current[0], roi_mod.spatial_shape(image))

    def duplicate(self, image=None, title: str | None = None, crop: bool = True,
                  stack: bool = True, ranges: dict | None = None):
        viewer, active = self.require_image()
        image = image or active
        box = self._roi_box(viewer, image) if crop else None
        info = axes_mod.get(image)
        specs: dict = {}
        if not stack and image.ndim > 2:
            idx = roi_mod.current_index(viewer, image)
            for d in range(image.ndim - 2):
                specs[d] = idx[d]
        elif ranges:
            specs = dict(ranges)
        result, dropped, mults = ops.substack(
            image.data, specs=specs, box=box, squeeze_single=True, rgb=bool(image.rgb)
        )
        new_axes = []
        for d, ax in enumerate(info.axes):
            if d in dropped:
                continue
            out_d = len(new_axes)
            step = ax.step * mults[d] if (ax.step and d in mults) else ax.step
            new_axes.append(axes_mod.Axis(ax.role, result.shape[out_d], step, ax.unit))
        new_info = axes_mod.AxesInfo(new_axes, info.source, info.confident, list(info.notes))
        expected_shape = result.shape[:-1] if image.rgb and result.ndim == len(new_axes) + 1 else result.shape
        if new_info.problems(expected_shape):
            new_info = axes_mod.fit(info, expected_shape)
        stem = Path(image.name).stem
        open_kw: dict = {'axes': new_info}
        if not image.rgb:
            open_kw['colormap'] = image.colormap
        if hasattr(result, 'compute') and not image.rgb:
            plane = np.asarray(result[(0,) * max(0, result.ndim - 2)])
            open_kw['contrast_limits'] = ops.saturated_limits(plane)
        return self.open_data(result, title or f'{stem}-1.tif', **open_kw)

    def crop(self) -> None:
        viewer, image = self.require_image()
        box = self._roi_box(viewer, image)
        if box is None:
            raise TikiError('Crop needs an area selection')
        y0, y1, x0, x1 = box
        if y1 <= y0 or x1 <= x0:
            raise TikiError('Selection is outside the image')
        split_origin = image.metadata.get('split_from')
        if split_origin is not None:
            targets = [
                ly for ly in viewer.layers
                if isinstance(ly, Image) and ly.metadata.get('split_from') is split_origin
            ]
        else:
            targets = [image]
        if len(targets) == 1:
            self.push_undo_data('Crop', viewer, image)
        else:
            snaps = [self._snapshot_layer_state('Crop', viewer, ly) for ly in targets]
            total_b = sum(s['bytes'] for s in snaps if s is not None)
            if all(s is not None for s in snaps) and total_b <= self.UNDO_MAX_BYTES:
                self._undo_stack.append(
                    {'kind': 'batch', 'label': 'Crop', 'viewer': viewer, 'entries': snaps, 'bytes': total_b}
                )
            else:
                self._undo_stack.append(
                    {'kind': 'too_large', 'label': 'Crop', 'viewer': viewer, 'layer': image, 'bytes': 0}
                )
            self._trim_undo_stack()
            for ly in targets:
                meta_mod.bump_revision(ly)
            self.record_human_event(
                action='Crop',
                mutated=True,
                layers=[meta_mod.layer_ref(ly) for ly in targets],
                extra={'window': getattr(viewer, 'title', None)},
            )
        for ly in targets:
            ly.data = np.array(ops.crop_to_box(ly.data, box, rgb=bool(ly.rgb)))
            ly.metadata['modified'] = True
            expected_shape = ly.data.shape[:-1] if ly.rgb else ly.data.shape
            ly.metadata['axes'] = axes_mod.fit(axes_mod.get(ly), expected_shape).to_dict()
        self.select_none()
        viewer.reset_view()
        self.record("tiki.run('Crop')")
        self.status(f'Cropped {image.name} → {image.data.shape}')

    def z_project_dialog(self) -> None:
        from .layer_select import LayerCombo

        viewer, image = self.require_image()
        dlg = QDialog(self)
        dlg.setWindowTitle('ZProjection')
        form = QFormLayout(dlg)
        image_box = LayerCombo(viewer, Image, current=image)
        form.addRow('Image:', image_box)
        axis_box = QComboBox()
        start, stop = QSpinBox(), QSpinBox()
        method = QComboBox()
        method.addItems(list(ops.PROJECTIONS))
        note = QLabel('')
        note.setStyleSheet('color: #b00020;')

        def update_range(_=None):
            img = image_box.layer()
            if img is None or axis_box.currentData() is None:
                return
            n = img.data.shape[axis_box.currentData()]
            for spin in (start, stop):
                spin.setRange(1, n)
            start.setValue(1)
            stop.setValue(n)

        def update_axes(_=None):
            img = image_box.layer()
            axis_box.blockSignals(True)
            axis_box.clear()
            if img is not None:
                info = axes_mod.get(img)
                for d in range(img.ndim - 2):
                    if info.axes[d].role == 'C':
                        continue  # never average channels together
                    axis_box.addItem(f'{roi_mod.axis_name(viewer, img, d)} ({img.data.shape[d]})', d)
                default = axes_mod.stack_axis(info, prefer='ZT')
                if default is not None and axis_box.findData(default) >= 0:
                    axis_box.setCurrentIndex(axis_box.findData(default))
            axis_box.blockSignals(False)
            ok = axis_box.count() > 0
            note.setText('' if ok else 'This image has no stack axis to project along.')
            buttons.button(QDialogButtonBox.Ok).setEnabled(ok)
            update_range()

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        image_box.layer_changed.connect(update_axes)
        axis_box.currentIndexChanged.connect(update_range)
        update_axes()
        form.addRow('Project along:', axis_box)
        form.addRow('Start slice:', start)
        form.addRow('Stop slice:', stop)
        form.addRow('Projection type:', method)
        form.addRow(note)
        form.addRow(buttons)
        if dlg.exec_() != QDialog.Accepted:
            return
        self.z_project(image_box.layer(), ops.PROJECTIONS[method.currentText()], axis_box.currentData(),
                       start.value() - 1, stop.value())

    def z_project(self, image: Image, method: str, axis: int = 0, start: int = 0, stop: int | None = None):
        t0 = time.perf_counter()
        n = image.data.shape[axis]
        s0 = max(0, int(start))
        s1 = n if stop is None else min(n, int(stop))
        if s1 <= s0:
            raise TikiError('Z Project start slice must be less than or equal to stop slice')
        sl = [slice(None)] * image.data.ndim
        sl[axis] = slice(s0, s1)
        data = image.data[tuple(sl)]
        result = ops.z_project(data, method, axis)
        if image.rgb and np.issubdtype(result.dtype, np.floating):
            if np.issubdtype(image.data.dtype, np.uint8) and method in ('mean', 'median', 'std'):
                result = np.clip(np.round(result), 0, 255).astype(np.uint8)
            else:
                fin = result[np.isfinite(result)]
                rmax = float(fin.max()) if fin.size else 1.0
                if rmax > 1.0:
                    result = np.clip(result / rmax, 0.0, 1.0).astype(np.float32)
        prefix = {'max': 'MAX', 'mean': 'AVG', 'sum': 'SUM', 'std': 'STD', 'median': 'MED', 'min': 'MIN'}[method]
        fit_shape = data.shape[:-1] if image.rgb else data.shape
        info = axes_mod.fit(axes_mod.get(image), fit_shape).without(axis)
        viewer = self.open_data(result, f'{prefix}_{image.name}', axes=info, rgb=bool(image.rgb))
        self.record(f'tiki.z_project({method!r}, axis={axis!r}, start={s0!r}, stop={s1!r})')
        self.status(f'Z Project ({method}) in {time.perf_counter() - t0:.2f} s')
        return viewer

    def plot_z_profile(self) -> None:
        viewer, image = self.require_image()
        axis = self._stack_axis(viewer, image)
        self._roi(viewer)
        window = ProfileWindow(viewer, image, axis)
        window.destroyed.connect(lambda _=None, w=window: self.profiles.remove(w) if w in self.profiles else None)
        window.setAttribute(Qt.WA_DeleteOnClose)
        self.profiles.append(window)
        focus_mod.show_window(window)
        # drawing the ROI needs the image window, not the plot, to be on top
        self.windows.activate(viewer)

    # ----------------------------------------------------------- Analyze

    def _sync_result_units(self, units: dict[str, str], reset: bool = False) -> None:
        if reset or not self.results.rows:
            self.results.set_units(units, replace=True)
            return
        if not units:
            if self.results.column_units:
                self.results.clear_units()
            return
        prev_x = self.results.column_units.get('X')
        new_x = units.get('X')
        if prev_x is None:
            self.results.clear_units()
        elif prev_x != new_x:
            self.results.clear_units()
            self.status(f'Note: Results mix {prev_x} and {new_x}; column units cleared')
        else:
            self.results.set_units(units, replace=False)

    def measure(self) -> None:
        viewer, image = self.require_image()
        plane = roi_mod.current_plane(viewer, image)
        index = roi_mod.current_index(viewer, image)
        base = {'Label': image.name}
        if image.ndim > 2:
            base['Slice'] = ','.join(str(i + 1) for i in index[:-2])

        info = axes_mod.get(image)
        scale_yx = (float(image.scale[-2]), float(image.scale[-1]))
        unit = axes_mod.spatial_unit(info)
        new_units = {'Area': f'{unit}²', 'Length': unit, 'X': unit, 'Y': unit, 'Perim.': unit, 'Feret': unit} if unit else {}
        self._sync_result_units(new_units)

        points = roi_mod.points_layer(viewer, create=False)
        if self.tool == 'point' and points is not None and len(points.data):
            sy, sx = scale_yx
            for p in points.data:
                y, x = (int(np.floor(c + 0.5)) for c in p[-2:])
                if 0 <= y < plane.shape[0] and 0 <= x < plane.shape[1]:
                    x_val = x if (unit is None and sx == 1.0) else float(x * sx)
                    y_val = y if (unit is None and sy == 1.0) else float(y * sy)
                    self.results.add_row(base | {'X': x_val, 'Y': y_val, 'Value': float(plane[y, x])})
            self.show_results()
            return

        current = self.current_roi(viewer)
        mask = None if current is None else roi_mod.shape_mask(*current, plane.shape)
        row = base | ops.mask_stats(plane, mask, roi_mod.pixel_area(image), scale=scale_yx, include=self.measurements)
        if current is not None and current[1] in ('line', 'path'):
            verts = np.asarray(current[0])[:, -2:] * np.asarray(scale_yx)
            row['Length'] = float(np.linalg.norm(np.diff(verts, axis=0), axis=1).sum())
            if current[1] == 'path' and len(current[0]) == 3:
                row['Angle'] = ops.measure_angle(current[0], scale=scale_yx)
        self.results.add_row(row)
        self.record("tiki.run('Measure')")
        self.show_results()

    def show_results(self) -> None:
        focus_mod.show_window(self.results, raise_window=True)

    def plot_line_profile(self):
        from .widgets import LineProfileWindow

        viewer, image = self.require_image()
        current = self.current_roi(viewer)
        if current is None or current[1] not in ('line', 'path'):
            raise TikiError('Plot Profile needs a straight line or segmented line selection')
        self._roi(viewer)
        win = LineProfileWindow(viewer, image)
        self.keep_window(win)
        focus_mod.show_window(win)
        self.windows.activate(viewer)
        return win

    # ----------------------------------------------- ROI Manager & traces

    def roi_layer(self, viewer) -> Shapes:
        return self._roi(viewer)

    def reapply_tool(self, viewer) -> None:
        """After adding a layer: keep the live ROI on top and the current tool armed."""
        roi = roi_mod.roi_layer(viewer, create=False)
        if roi is not None:
            viewer.layers.move(viewer.layers.index(roi), len(viewer.layers))
        self.apply_tool(viewer)

    def labels_layer(self, viewer) -> Labels:
        """The selected Labels layer, else the topmost one (previews excluded)."""
        active = viewer.layers.selection.active
        if isinstance(active, Labels) and active.name not in roi_mod.PREVIEW_NAMES:
            return active
        labels = [ly for ly in viewer.layers if isinstance(ly, Labels) and ly.name not in roi_mod.PREVIEW_NAMES]
        if not labels:
            raise TikiError('no Labels layer in this window (use Image ▸ Adjust ▸ Threshold… and Apply)')
        return labels[-1]

    def labels_plane(self, viewer, layer: Labels) -> np.ndarray:
        """The 2D labels on the current slice (a 2D layer is used as is)."""
        data = layer.data
        if data.ndim == 2:
            return np.asarray(data)
        point = layer.world_to_data(viewer.dims.point[-layer.ndim:])
        idx = tuple(int(np.clip(np.round(point[d]), 0, data.shape[d] - 1)) for d in range(data.ndim - 2))
        return np.asarray(data[idx])

    def show_roi_manager(self):
        from .roi_manager import RoiManager

        if self.roi_manager is None:
            self.roi_manager = RoiManager(self)
        focus_mod.show_window(self.roi_manager, raise_window=True)
        return self.roi_manager

    def add_to_manager(self) -> None:
        self.show_roi_manager().add_current()

    def _stack_axis(self, viewer, image) -> int:
        """Axis for profiles/traces: T if there is one, else Z, else an unknown stack axis."""
        if image.ndim < 3:
            raise TikiError('this needs a stack or movie, not a single image')
        axis = axes_mod.stack_axis(axes_mod.get(image))
        if axis is None:
            raise TikiError('this image has no T or Z axis to run along (only channels?)', fix='properties')
        return axis

    def show_traces(self, viewer, image, names, masks=None, labels=None):
        """Compute traces (masks list or a 2D labels image) and open a TracesWindow."""
        from .widgets import TracesWindow

        axis = self._stack_axis(viewer, image)
        index = roi_mod.current_index(viewer, image)
        data = image.data
        n_t = data.shape[axis]
        t0 = time.perf_counter()
        def _compute_traces(tick):
            if labels is not None:
                ids, tr = ops.label_traces(data, axis, index, labels, progress=tick)
                return [f'label {int(i)}' for i in ids], tr
            return names, ops.roi_traces(data, axis, index, masks, progress=tick)

        res, cancelled = self.run_task('Traces', n_t, _compute_traces)
        if cancelled:
            self.status('Traces cancelled')
            return None
        names, traces = res
        if len(names) == 0:
            raise TikiError('nothing to plot')
        info = axes_mod.get(image)
        win = TracesWindow(
            f'Traces — {image.name}', names, traces, viewer, image, axis,
            xlabel=roi_mod.axis_name(viewer, image, axis),
            step=info.axes[axis].step, unit=info.display_unit(axis),
        )
        win.setAttribute(Qt.WA_DeleteOnClose)
        self.traces.append(win)
        self.profiles.append(win)
        win.destroyed.connect(lambda _=None, w=win: [lst.remove(w) for lst in (self.traces, self.profiles) if w in lst])
        focus_mod.show_window(win)
        self.status(f'{len(names)} traces x {n_t} frames in {time.perf_counter() - t0:.1f} s')
        return win

    def traces_from_manager(self) -> None:
        self.show_roi_manager().multi_plot()

    def traces_from_labels(self) -> None:
        viewer, image = self.require_image()
        layer = self.labels_layer(viewer)
        self.show_traces(viewer, image, [], labels=self.labels_plane(viewer, layer))

    def progress(self, title: str, total: int):
        return _Progress(self, title, total)

    def run_task(self, title: str, total: int, fn, *, parent=None):
        """Run pure-compute ``fn(tick)`` on a background QThread with a modal progress dialog.

        Returns ``(result, cancelled)`` and re-raises any exception from ``fn`` on
        the main thread. Eliminates ``QApplication.processEvents()`` re-entrancy
        while keeping the UI responsive and Cancel immediate.
        """
        app = QApplication.instance()
        if app is None or QThread.currentThread() is not app.thread():
            return fn(lambda _done, _tot: True), False

        from qtpy.QtWidgets import QProgressDialog

        cancel_event = threading.Event()
        init_max = max(int(total), 0)
        dialog = QProgressDialog(f'{title}…', 'Cancel', 0, init_max, parent or self)
        dialog.setWindowTitle(title)
        dialog.setWindowModality(Qt.ApplicationModal)
        dialog.setMinimumDuration(400)
        dialog.canceled.connect(cancel_event.set)

        worker = _TaskWorker(fn, cancel_event, parent=self)
        loop = QEventLoop(self)
        done_flag = [False]

        def _on_progress(done: int, tot: int) -> None:
            if tot <= 0:
                if dialog.maximum() != 0:
                    dialog.setMaximum(0)
                return
            dialog.setMaximum(tot)
            dialog.setValue(min(done, tot))

        def _on_status(text: str) -> None:
            dialog.setLabelText(text)

        def _on_finished() -> None:
            done_flag[0] = True
            loop.quit()

        worker.progressed.connect(_on_progress, Qt.QueuedConnection)
        worker.status_changed.connect(_on_status, Qt.QueuedConnection)
        worker.finished.connect(_on_finished, Qt.QueuedConnection)

        show_timer = QTimer(self)
        show_timer.setSingleShot(True)
        show_timer.setInterval(400)
        show_timer.timeout.connect(lambda: focus_mod.show_window(dialog) if not done_flag[0] else None)
        show_timer.start()

        worker.start()
        if not done_flag[0]:
            loop.exec()
        worker.wait()
        was_cancelled = cancel_event.is_set()
        show_timer.stop()
        try:
            dialog.canceled.disconnect(cancel_event.set)
        except Exception:
            pass
        dialog.reset()
        dialog.close()
        dialog.deleteLater()
        worker.deleteLater()

        if worker.error is not None:
            raise worker.error
        return worker.result, was_cancelled

    # ------------------------------------------------- Analyze Particles

    def analyze_particles(self) -> None:
        from .layer_select import LayerCombo

        viewer, image = self.require_image()
        self.labels_layer(viewer)  # fails gently if there are no labels at all
        dlg = QDialog(self)
        dlg.setWindowTitle('Analyze Particles')
        form = QFormLayout(dlg)
        labels_box = LayerCombo(viewer, Labels)
        image_box = LayerCombo(viewer, Image, current=image)
        form.addRow('Labels:', labels_box)
        form.addRow('Measure intensity in:', image_box)
        scope = QComboBox()
        three_d = QCheckBox('Measure objects in 3D (volume, z centroid)', checked=True)
        min_size = QDoubleSpinBox()
        min_size.setRange(0.0, 1e9)
        min_size.setDecimals(0)
        max_size = QDoubleSpinBox()
        max_size.setRange(0.0, 1e9)
        max_size.setDecimals(0)
        max_size.setSpecialValueText('∞')
        phys_box = QCheckBox('Use physical units for size filter', checked=True)
        state = {'has_z': False, 'unit': None, 'unit_size': 1.0}

        def refresh_scopes(_=None):
            img = image_box.layer()
            info = axes_mod.get(img) if img is not None else None
            current = scope.currentData()
            scope.clear()
            for key, label in nd.scopes(info) if info else []:
                scope.addItem(label, key)
            if current and scope.findData(current) >= 0:
                scope.setCurrentIndex(scope.findData(current))
            state['has_z'] = info is not None and info.index('Z') is not None
            three_d.setVisible(state['has_z'])
            state['unit'] = axes_mod.spatial_unit(info) if info is not None else None
            phys_box.setVisible(bool(state['unit']))
            update_units()

        def update_units(_=None):
            img = image_box.layer()
            is_3d = state['has_z'] and three_d.isChecked() and scope.currentData() != nd.PLANE
            u = state['unit']
            if img is not None and u:
                (sz, sy, sx), _, _ = axes_mod.physical_scale_3d(axes_mod.get(img))
                state['unit_size'] = (sz * sy * sx) if is_3d else (sy * sx)
            else:
                state['unit_size'] = 1.0
            use_phys = bool(u and phys_box.isChecked())
            suffix = (f' {u}³' if is_3d else f' {u}²') if use_phys else (' voxels' if is_3d else ' px')
            decimals = 4 if use_phys else 0
            for spin in (min_size, max_size):
                spin.setSuffix(suffix)
                spin.setDecimals(decimals)

        image_box.layer_changed.connect(refresh_scopes)
        scope.currentIndexChanged.connect(update_units)
        three_d.toggled.connect(update_units)
        phys_box.toggled.connect(update_units)
        refresh_scopes()
        form.addRow('Measure:', scope)
        form.addRow(three_d)
        form.addRow(phys_box)
        form.addRow('Min size:', min_size)
        form.addRow('Max size:', max_size)
        exclude = QCheckBox('Exclude on edges')
        clear = QCheckBox('Clear results', checked=True)
        form.addRow(exclude)
        form.addRow(clear)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        form.addRow(buttons)
        if dlg.exec_() != QDialog.Accepted:
            return
        if labels_box.layer() is None or image_box.layer() is None:
            raise TikiError('choose a Labels layer and an image')
        unit_size = state['unit_size'] if (state['unit'] and phys_box.isChecked()) else 1.0
        min_px = (min_size.value() / unit_size) if min_size.value() > 0 else 0
        max_px = (max_size.value() / unit_size) if max_size.value() > 0 else None
        self.particles(viewer, image_box.layer(), labels_box.layer(), min_px, exclude.isChecked(),
                       clear.isChecked(), scope.currentData() or nd.PLANE,
                       state['has_z'] and three_d.isChecked(), max_size=max_px)

    def particles(self, viewer, image, layer, min_size=0, exclude_edges=False, clear=True,
                  scope: str = 'plane', three_d: bool = True, whole_stack: bool | None = None,
                  max_size: float | None = None):
        """Measure every object of Labels ``layer`` in ``image`` (plane, volume or whole stack)."""
        from skimage.segmentation import clear_border

        if whole_stack is not None:  # older keyword
            scope = nd.WHOLE if whole_stack else nd.PLANE
        info = axes_mod.get(image)
        if info.index('C') is not None:
            raise TikiError(f'{image.name} has a channel axis: split channels and measure one channel',
                            fix='split')
        labels = layer.data
        ln, ndim = labels.ndim, image.ndim
        if ln > ndim:
            raise TikiError(f'"{layer.name}" has more axes than "{image.name}"')
        z = info.index('Z')
        labels_have_z = z is not None and ln >= ndim - z
        by_volume = three_d and labels_have_z and scope != nd.PLANE
        if scope == nd.VOLUME and not labels_have_z:
            raise TikiError(f'"{layer.name}" is a single plane; measure "This plane" or threshold the volume')
        shape = tuple(image.data.shape[:ndim])
        blocks = nd.blocks(info, shape, roi_mod.current_index(viewer, image), scope, by_volume)
        phys_3d, phys_unit, _ = axes_mod.physical_scale_3d(info)
        if clear:
            self.results.clear()
        p_units: dict[str, str] = {}
        if phys_unit:
            if by_volume:
                p_units = {'Volume': f'{phys_unit}³', 'X': phys_unit, 'Y': phys_unit, 'Z': phys_unit}
            else:
                p_units = {
                    'Area': f'{phys_unit}²', 'X': phys_unit, 'Y': phys_unit,
                    'Perim.': phys_unit, 'Feret': phys_unit,
                }
        self._sync_result_units(p_units, reset=clear)
        total = 0
        pending_rows: list[dict] = []
        with self.progress('Analyze Particles', len(blocks)) as tick:
            for n, block in enumerate(blocks):
                lab = np.asarray(labels[nd.for_layer(block, ln)])
                img = np.asarray(image.data[block])
                if image.rgb:
                    img = img[..., :3].mean(-1)
                if lab.shape != img.shape:  # e.g. 2D labels against a volume: measure plane by plane
                    lab = np.broadcast_to(lab, img.shape)
                if lab.max() == 1 and lab.dtype in (np.bool_, np.uint8):  # a 0/1 mask: split into objects first
                    lab = ops.label_objects(lab > 0)
                if exclude_edges:
                    lab = clear_border(lab)
                if lab.min() < 0:
                    lab = np.where(lab > 0, lab, 0)
                want_min = min_size > 1 or (0 < min_size <= 1 and phys_unit)
                want_max = max_size is not None and max_size > 0
                if want_min or want_max:
                    sizes = np.bincount(lab.ravel())
                    keep = np.ones_like(sizes, dtype=bool)
                    keep[0] = False
                    if want_min:
                        keep &= sizes >= min_size
                    if want_max:
                        keep &= sizes <= max_size
                    lab = np.where(keep[lab], lab, 0)
                block_scale = [image.scale[d] for d, b in enumerate(block) if not isinstance(b, int)]
                if phys_unit:
                    scale_arg = phys_3d if (lab.ndim == 3 and by_volume) else phys_3d[1:]
                else:
                    scale_arg = block_scale[-2:] if (lab.ndim == 3 and not by_volume) else block_scale
                if lab.ndim == 3 and not by_volume:  # labels with Z, measured slice by plane
                    rows = []
                    for k in range(lab.shape[0]):
                        for row in ops.particle_table(lab[k], img[k], scale_arg[-2:]):
                            rows.append({'z': k + 1} | row)
                else:
                    rows = ops.particle_table(lab, img, scale_arg)
                where = nd.block_label(info, block)
                for row in rows:
                    if where:
                        row = {'Slice': where} | row
                    pending_rows.append(row)
                    total += 1
                if tick(n + 1, len(blocks)) is False:
                    break
        if pending_rows:
            self.results.add_rows(pending_rows)
        self.show_results()
        self.record(
            f'tiki.analyze_particles(min_size={min_size!r}, max_size={max_size!r}, '
            f'exclude_edges={exclude_edges!r}, clear={clear!r}, scope={scope!r}, three_d={three_d!r})'
        )
        self.status(f'Analyze Particles: {total} {"3D " if by_volume else ""}objects from "{layer.name}"')
        return total

    # --------------------------------------------------- Process filters

    def filter_dialog(self, key: str) -> None:
        from .filters import FilterDialog, run_filter

        viewer, image = self.require_image()
        dlg = FilterDialog(self, key, viewer, image)
        if dlg.exec_() != QDialog.Accepted:
            return
        run_filter(self, key, viewer, dlg.image, dlg.values(),
                   dlg.use_whole_stack(), dlg.use_3d())

    # ---------------------------------------------------- Send to notebook

    def send_to_notebook(self, folder: str | None = None) -> str:
        from .export import export_session

        viewer, image = self.require_image()
        if folder is None:
            src = image.metadata.get('path')
            start = Path(src).parent if src else Path.home()
            base = QFileDialog.getExistingDirectory(self, 'Export session into folder', str(start))
            if not base:
                return ''
            folder = str(Path(base) / f'{Path(image.name).stem}_tiki')
        manager = self.roi_manager.rois if self.roi_manager is not None else []
        traces = [(w.windowTitle(), w.names, w.traces) for w in self.traces if w.viewer is viewer]
        out, snippet = export_session(folder, viewer, image, manager, traces,
                                      self.results.rows, self.results.columns,
                                      results_units=self.results.column_units)
        quiet = getattr(self, '_quiet_export', False)
        # Clipboard access can block indefinitely on headless Linux. Quiet
        # mode is used by tests and programmatic callers, which already get
        # the snippet as the return value.
        if not quiet:
            QApplication.clipboard().setText(snippet)
        self.status(f'Exported to {out}' + ('' if quiet else '; loader code copied to clipboard'))
        if not quiet:
            QMessageBox.information(
                self, 'Send to Notebook',
                f'Wrote {out}\n\nPaste into a notebook (already on your clipboard):\n\n'
                f'exec(open({str(out / "load_session.py")!r}).read())\n\nor open load_session.py.',
            )
        return snippet

    # ---------------------------------------------------------------- Macros

    def new_macro(self, path=None):
        from .macros import MacroEditor

        editor = MacroEditor(self, path)
        self.keep_window(editor)
        focus_mod.show_window(editor)
        return editor

    def edit_macro(self):
        from . import macros

        macros.MACROS_DIR.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getOpenFileName(self, 'Edit macro', str(macros.MACROS_DIR), 'Python (*.py)')
        if path:
            self.new_macro(path)

    def run_macro_file(self, path: str | None = None) -> bool:
        from . import macros

        if path is None:
            macros.MACROS_DIR.mkdir(parents=True, exist_ok=True)
            path, _ = QFileDialog.getOpenFileName(self, 'Run macro', str(macros.MACROS_DIR), 'Python (*.py)')
            if not path:
                return False
        code = Path(path).read_text()
        ok, out, _ = macros.run_code(self, code, str(path))
        if out:
            self.log(f'── {Path(path).name}\n{out}')
        if not ok:
            raise TikiError(f'macro {Path(path).name} stopped:\n\n{out.strip()[-1500:]}')
        self.status(f'Macro {Path(path).name} finished')
        return ok

    def show_log(self):
        from .macros import LogWindow

        if getattr(self, 'log_window', None) is None:
            self.log_window = LogWindow()
        focus_mod.show_window(self.log_window, raise_window=True)
        return self.log_window

    def log(self, text: str) -> None:
        self.show_log().append(text)

    def show_macro_recorder(self):
        from .macros import MacroRecorderWindow

        if self.recorder_window is None:
            self.recorder_window = MacroRecorderWindow(self)
        focus_mod.show_window(self.recorder_window, raise_window=True)
        return self.recorder_window

    def record(self, code: str) -> None:
        if self.recorder_window is not None and not self.recorder_window.paused:
            self.recorder_window.record(code)

    def show_console(self):
        from .console import PythonConsoleWindow

        if self.console_window is None:
            self.console_window = PythonConsoleWindow(self)
        focus_mod.show_window(self.console_window, raise_window=True, activate=True)
        focus_mod.focus_widget(self.console_window.input)
        return self.console_window

    def _agent_dot_icon(self, fill: str, border: str):
        from qtpy.QtGui import QColor, QIcon, QPainter, QPen, QPixmap

        size = 12
        pm = QPixmap(size, size)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        p.setBrush(QColor(fill))
        p.setPen(QPen(QColor(border), 1.4))
        p.drawEllipse(2, 2, size - 4, size - 4)
        p.end()
        return QIcon(pm)

    def _agent_mode_label(self, b) -> str:
        if b is None:
            return 'Read-only'
        if b.paused:
            return 'Paused'
        return {
            'readonly': 'Read-only (asks before edits)',
            'api': 'TIKI API only (no arbitrary Python)',
            'exec': 'Full Python execution',
        }.get(b.permission_mode, b.permission_mode)

    def submit_selection_to_agent(self) -> dict | None:
        """Send the active window's current ROI/Points/label selection to the Agent and clipboard."""
        from napari.layers import Labels, Points, Shapes

        viewer = self.windows.active
        if viewer is None:
            self.status('No active image window to send to Agent')
            return None

        shapes_summary: list[dict] = []
        points_summary: list[dict] = []
        selected_label: int | None = None
        sel_ly = viewer.layers.selection.active
        if isinstance(sel_ly, Labels) and sel_ly.name not in roi_mod.PREVIEW_NAMES:
            try:
                selected_label = int(sel_ly.selected_label)
            except Exception:
                selected_label = None

        for ly in viewer.layers:
            if ly.name in roi_mod.PREVIEW_NAMES:
                continue
            if isinstance(ly, Shapes) and getattr(ly, 'nshapes', len(ly.data)) > 0:
                n = int(getattr(ly, 'nshapes', len(ly.data)))
                sel_set = set(getattr(ly, 'selected_data', ()) or ())
                for i in range(min(n, 20)):
                    verts = np.asarray(ly.data[i], dtype=float)
                    if verts.ndim == 2 and verts.shape[0] > 0 and verts.shape[1] >= 2:
                        ys, xs = verts[:, -2], verts[:, -1]
                        shapes_summary.append({
                            'layer': ly.name,
                            'index': i,
                            'shape_type': str(ly.shape_type[i]),
                            'bbox_yx': [int(np.floor(ys.min())), int(np.floor(xs.min())), int(np.ceil(ys.max())), int(np.ceil(xs.max()))],
                            'centroid_yx': [round(float(ys.mean()), 1), round(float(xs.mean()), 1)],
                            'selected': i in sel_set,
                        })
            elif isinstance(ly, Points) and len(ly.data) > 0:
                pts = np.asarray(ly.data, dtype=float)
                points_summary.append({
                    'layer': ly.name,
                    'count': int(len(pts)),
                    'coords_yx': [[round(float(p[-2]), 1), round(float(p[-1]), 1)] for p in pts[-20:] if p.size >= 2],
                })

        # Also capture structured annotations onto any pending feedback request (or session store)
        pending_reqs = [r for r in self.feedback_store.list_requests() if r.status in ('pending', 'in_progress')]
        target_req_id = pending_reqs[-1].request_id if pending_reqs else None
        captured = inter_mod.collect_current_viewer_annotations(
            self,
            viewer,
            category='positive_example',
            comment='Submitted via toolbar Send Selection button',
            request_id=target_req_id,
        )
        for ann in captured:
            self.feedback_store.add_annotation(ann)

        payload = {
            'window': viewer.title,
            'current_step': [int(s) for s in viewer.dims.current_step],
            'shapes': shapes_summary,
            'points': points_summary,
            'selected_label': selected_label,
            'captured_annotations': len(captured),
            'request_id': target_req_id,
        }
        self.record_human_event(
            action='submit_selection',
            mutated=False,
            params=payload,
        )

        # Build a concise one-line pointer and copy to clipboard for effortless pasting in chat
        parts = [viewer.title]
        if shapes_summary:
            s0 = shapes_summary[-1]
            parts.append(f"{s0['shape_type']} ROI bbox={s0['bbox_yx']} center={s0['centroid_yx']}")
        if points_summary:
            total_pts = sum(p['count'] for p in points_summary)
            parts.append(f'{total_pts} point(s)')
        if selected_label is not None and selected_label > 0:
            parts.append(f'label #{selected_label}')
        pointer = f"[TIKI selection: {' | '.join(parts)}]"
        try:
            cb = QApplication.clipboard()
            if cb is not None:
                cb.setText(pointer)
        except Exception:
            pass
        self.status(f'Sent selection on {viewer.title} to Agent (copied pointer to clipboard)')
        return payload

    def _update_agent_indicator(self) -> None:
        btn = getattr(self, 'agent_indicator', None)
        if btn is None:
            return
        b = self.agent_bridge
        mode = self._agent_mode_label(b)
        sub_btn = getattr(self, 'submit_selection_btn', None)
        if sub_btn is not None:
            sub_btn.setVisible(bool(b is not None and b.is_running))
        if b is not None and b.is_connected:
            client = b.connected_client or 'Connected'
            label = client if len(client) <= 16 else client[:15] + '…'
            if b.paused:
                btn.setIcon(self._agent_dot_icon('#eab308', '#a16207'))
                btn.setText(f' {label} (paused)')
            else:
                btn.setIcon(self._agent_dot_icon('#22c55e', '#15803d'))
                btn.setText(f' {label}')
            btn.setStyleSheet(
                'QToolButton { color: #15803d; font-weight: 600; font-size: 11px; '
                'padding: 2px 7px; border-radius: 10px; background: #ecfdf5; border: 1px solid #bbf7d0; }'
                'QToolButton:hover { background: #dcfce7; }'
            )
            btn.setToolTip(
                f'Agent connected: {client}\nMode: {mode}\nSocket: {b.socket_name}\n'
                'Click to stop Agent Bridge; right-click for Activity Log & Permissions'
            )
            btn.setProperty('agentState', 'connected')
        elif b is not None and b.is_running:
            btn.setIcon(self._agent_dot_icon('#f97316', '#c2410c'))
            btn.setText(' Agent')
            btn.setStyleSheet(
                'QToolButton { color: #c2410c; font-weight: 600; font-size: 11px; '
                'padding: 2px 7px; border-radius: 10px; background: #fff7ed; border: 1px solid #fed7aa; }'
                'QToolButton:hover { background: #ffedd5; }'
            )
            btn.setToolTip(
                f'Agent Bridge ON ({mode})\nSocket: {b.socket_name}\n'
                'Waiting for agent… Click to stop; right-click for Activity Log & Permissions'
            )
            btn.setProperty('agentState', 'ready')
        else:
            btn.setIcon(self._agent_dot_icon('#e5e7eb', '#9ca3af'))
            btn.setText(' Agent')
            btn.setStyleSheet(
                'QToolButton { color: #6b7280; font-size: 11px; '
                'padding: 2px 7px; border-radius: 10px; border: 1px solid transparent; }'
                'QToolButton:hover { background: #f3f4f6; border: 1px solid #d1d5db; }'
            )
            btn.setToolTip('Agent Bridge off — click to enable live MCP / AI agent control')
            btn.setProperty('agentState', 'off')
        if self._agent_exec_action is not None:
            checked = bool(b is not None and b.allow_exec)
            self._agent_exec_action.blockSignals(True)
            self._agent_exec_action.setChecked(checked)
            self._agent_exec_action.blockSignals(False)
        cur_mode = b.permission_mode if b is not None else 'readonly'
        for mk, act in self._agent_mode_actions.items():
            act.blockSignals(True)
            act.setChecked(mk == cur_mode)
            act.blockSignals(False)
        if self.agent_activity_window is not None:
            self.agent_activity_window.sync_controls()

    def _show_agent_indicator_menu(self, pos) -> None:
        from qtpy.QtWidgets import QMenu

        menu = QMenu(self)
        menu.addAction('Agent Activity Log…', self.show_agent_activity)
        menu.addAction('Setup MCP Client…', self.show_mcp_setup)
        menu.addSeparator()
        b = self.agent_bridge
        if b is not None and b.is_running:
            pause_label = 'Resume Agent' if b.paused else 'Pause Agent'
            menu.addAction(pause_label, lambda: self.set_agent_paused(not b.paused))
            perm = menu.addMenu('Permissions')
            for mk, act in self._agent_mode_actions.items():
                perm.addAction(act)
            menu.addSeparator()
            menu.addAction('Stop Agent Bridge', self.stop_agent_bridge)
        else:
            menu.addAction('Start Agent Bridge', self.start_agent_bridge)
        menu.exec_(self.agent_indicator.mapToGlobal(pos))

    def show_mcp_setup(self):
        from . import mcp_setup

        return mcp_setup.show_mcp_setup_dialog(self)

    def show_agent_activity(self):
        from .agent_ui import AgentActivityWindow

        if self.agent_activity_window is None:
            self.agent_activity_window = AgentActivityWindow(self)
        self.agent_activity_window.sync_controls()
        self.agent_activity_window.reload()
        focus_mod.show_window(self.agent_activity_window, raise_window=True)
        return self.agent_activity_window

    def show_feedback_window(self, request_id: str | None = None):
        from .review_ui import HumanFeedbackWindow

        if self.feedback_window is None:
            self.feedback_window = HumanFeedbackWindow(self, self.feedback_store)
        if request_id is not None:
            self.feedback_window.select_request(request_id)
        else:
            self.feedback_window.refresh()
        focus_mod.show_window(self.feedback_window, raise_window=True)
        return self.feedback_window

    def set_agent_autonomy_mode(self, mode: str) -> str:
        mode_l = str(mode).strip().lower()
        if mode_l not in autonomy_mod.AUTONOMY_MODES:
            raise ValueError(f'autonomy mode must be one of {autonomy_mod.AUTONOMY_MODES}')
        updated = settings_mod.MemorySettings(
            **{**self.memory_settings.__dict__, 'autonomy_mode': mode_l}
        )
        self.apply_memory_settings(updated, persist=True)
        self.status(f'Scientific autonomy mode: {mode_l.title()}')
        return mode_l

    def _on_agent_activity(self, entry: dict) -> None:
        if self.agent_activity_window is not None:
            self.agent_activity_window.append_entry(entry)

    def _confirm_agent_api(self, client: str, call: str) -> bool:
        """Prompt the user once before allowing TIKI API actions (tiki_action) without arbitrary Python."""
        ans = QMessageBox.question(
            self,
            'Allow Agent TIKI API Actions?',
            f'Agent "{client}" is requesting to run a TIKI API action:\n\n'
            f'  {call}\n\n'
            'Allow TIKI API actions (no arbitrary Python execution) for this session?',
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return ans == QMessageBox.Yes

    def _confirm_agent_exec(self, client: str, code: str) -> bool:
        """Prompt the user once before allowing an agent to run Python via tiki_exec."""
        snippet = '\n'.join(code.strip().splitlines()[:8])
        if len(code.strip().splitlines()) > 8:
            snippet += '\n…'
        ans = QMessageBox.question(
            self,
            'Allow Agent Python Execution?',
            f'Agent "{client}" is requesting to run Python code in this TIKI session.\n\n'
            'Warning: Python code runs with full access to your user account '
            '(files, environment, and open windows).\n\n'
            f'First request:\n{snippet}\n\n'
            'Allow Python execution for this Agent Bridge session?',
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return ans == QMessageBox.Yes

    def _ask_user_from_agent(self, client: str, message: str, choices: list[str] | None) -> str:
        """Show an interactive handoff dialog from a connected agent."""
        from qtpy.QtWidgets import QInputDialog

        if choices:
            item, ok = QInputDialog.getItem(
                self,
                f'Agent Request ({client})',
                message,
                choices,
                0,
                False,
            )
            return str(item) if ok else ''
        text, ok = QInputDialog.getText(
            self,
            f'Agent Request ({client})',
            message,
        )
        return str(text) if ok else ''

    def set_agent_permission_mode(self, mode: str) -> str:
        if self.agent_bridge is None:
            self.start_agent_bridge(permission_mode=mode)
            return mode
        self.agent_bridge.permission_mode = mode
        self._update_agent_indicator()
        self.status(f'Agent permissions: {self._agent_mode_label(self.agent_bridge)}')
        return mode

    def set_agent_paused(self, paused: bool) -> bool:
        if self.agent_bridge is None:
            return False
        self.agent_bridge.paused = bool(paused)
        self._update_agent_indicator()
        self.status('Agent Bridge paused' if paused else 'Agent Bridge resumed')
        return self.agent_bridge.paused

    def set_agent_exec_allowed(self, allowed: bool | None = None) -> bool:
        if self.agent_bridge is None:
            want = True if allowed is None else bool(allowed)
            if want:
                self.start_agent_bridge(allow_exec=True)
            return want
        want = (not self.agent_bridge.allow_exec) if allowed is None else bool(allowed)
        self.agent_bridge.allow_exec = want
        self._update_agent_indicator()
        self.status('Agent Python execution enabled' if want else 'Agent Bridge set to read-only mode')
        return want

    def start_agent_bridge(
        self,
        name: str | None = None,
        *,
        allow_exec: bool = False,
        permission_mode: str | None = None,
    ):
        from .bridge import AgentBridge

        if self.agent_bridge is None or (name and self.agent_bridge.socket_name != name):
            if self.agent_bridge is not None:
                self.agent_bridge.stop()
            self.agent_bridge = AgentBridge(
                self,
                name=name,
                on_status_change=self._update_agent_indicator,
                allow_exec=allow_exec,
                permission_mode=permission_mode,
                confirm_exec=self._confirm_agent_exec,
                confirm_api=self._confirm_agent_api,
                ask_user=self._ask_user_from_agent,
                on_activity=self._on_agent_activity,
            )
        else:
            if permission_mode is not None:
                self.agent_bridge.permission_mode = permission_mode
            elif allow_exec:
                self.agent_bridge.allow_exec = True
        sock = self.agent_bridge.start()
        if self._agent_bridge_action is not None:
            self._agent_bridge_action.blockSignals(True)
            self._agent_bridge_action.setChecked(True)
            self._agent_bridge_action.blockSignals(False)
        self._update_agent_indicator()
        self.status(f'Agent Bridge listening ({sock}) — connect via tiki-mcp')
        return self.agent_bridge

    def stop_agent_bridge(self) -> None:
        if self.agent_bridge is not None:
            self.agent_bridge.stop()
        if self._agent_bridge_action is not None:
            self._agent_bridge_action.blockSignals(True)
            self._agent_bridge_action.setChecked(False)
            self._agent_bridge_action.blockSignals(False)
        self._update_agent_indicator()
        self.status('Agent Bridge stopped')

    def toggle_agent_bridge(self, enabled: bool | None = None) -> bool:
        want = (not (self.agent_bridge is not None and self.agent_bridge.is_running)) if enabled is None else bool(enabled)
        if want:
            self.start_agent_bridge()
            return True
        self.stop_agent_bridge()
        return False

    def show_macros_folder(self) -> None:
        from qtpy.QtCore import QUrl
        from qtpy.QtGui import QDesktopServices

        from . import macros

        macros.MACROS_DIR.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(macros.MACROS_DIR)))
        self.status(f'Macros folder: {macros.MACROS_DIR} (every .py here appears in Plugins ▸ Macros)')

    def _fill_macros_menu(self) -> None:
        from . import macros

        menu = self.macros_menu
        for action in menu.actions()[self._macro_fixed:]:
            menu.removeAction(action)
        found = macros.list_macros()
        menu.addSeparator()
        if not found:
            menu.addAction('(save macros to the macros folder to list them here)').setEnabled(False)
        for path in found:
            name = path.stem.replace('_', ' ')
            action = menu.addAction(name)
            action.setToolTip(str(path))
            action.triggered.connect(lambda _=False, p=str(path): self._run(p, lambda: self.run_macro_file(p)))

    # ------------------------------------------- Process extras & helpers

    def _process(self, name: str, **kwargs):
        from . import process

        return getattr(process, name)(self, **kwargs)

    def _fft_noise(self, name: str, **kwargs):
        from . import fft_noise

        return getattr(fft_noise, name)(self, **kwargs)

    def _coloc(self, name: str, **kwargs):
        from . import coloc

        return getattr(coloc, name)(self, **kwargs)

    def _batch(self, name: str, **kwargs):
        from . import batch

        return getattr(batch, name)(self, **kwargs)

    def _publish(self, name: str, **kwargs):
        from . import publish

        return getattr(publish, name)(self, **kwargs)

    def _ai_seg(self, name: str, **kwargs):
        from . import ai_seg

        return getattr(ai_seg, name)(self, **kwargs)

    def _registration(self, name: str, **kwargs):
        from . import registration

        return getattr(registration, name)(self, **kwargs)

    def tile_windows(self) -> int:
        from . import sync_windows

        n = sync_windows.tile_windows(self.windows.viewers, toolbar_window=self)
        if n == 0:
            raise TikiError('no image windows open to tile')
        self.status(f'Tiled {n} window(s)')
        return n

    def cascade_windows(self) -> int:
        from . import sync_windows

        n = sync_windows.cascade_windows(self.windows.viewers, toolbar_window=self)
        if n == 0:
            raise TikiError('no image windows open to cascade')
        self.status(f'Cascaded {n} window(s)')
        return n

    def set_no_focus(self, enabled: bool | None = None) -> bool:
        """Toggle global non-focus-stealing (background) mode for TIKI windows."""
        want = (not focus_mod.get_global_no_focus()) if enabled is None else bool(enabled)
        focus_mod.set_global_no_focus(want)
        if self._no_focus_action is not None:
            self._no_focus_action.blockSignals(True)
            self._no_focus_action.setChecked(want)
            self._no_focus_action.blockSignals(False)
        self.status("Don't Steal Focus: ON (background mode)" if want else "Don't Steal Focus: OFF")
        return want

    def show_sync_windows(self):
        from .sync_windows import SynchronizeWindowsDialog

        if self.sync_window is None:
            self.sync_window = SynchronizeWindowsDialog(self)
        self.sync_window.refresh_windows()
        focus_mod.show_window(self.sync_window, raise_window=True, activate=True)
        return self.sync_window

    def show_sam_window(self):
        from .sam import SamWindow

        win = getattr(self, 'sam_window', None)
        if win is None:
            win = SamWindow(self)
            self.sam_window = win
        win.attach(self.windows.active)
        focus_mod.show_window(win, raise_window=True, activate=True)
        return win

    def _fill_napari_plugins_menu(self) -> None:
        menu = self.napari_plugins_menu
        menu.clear()
        by_plugin: dict[str, list[tuple[str, str]]] = {}
        try:
            import npe2

            pm = npe2.PluginManager.instance()
            pm.discover()
            for w in pm.iter_widgets():
                manifest = pm.get_manifest(w.plugin_name)
                label = (getattr(manifest, 'display_name', None) or w.plugin_name) if manifest else w.plugin_name
                by_plugin.setdefault(label, []).append((w.plugin_name, w.display_name))
        except Exception:
            pass

        external = {k: v for k, v in by_plugin.items() if k.lower() != 'napari'}
        shown = external or by_plugin
        if not shown:
            empty = menu.addAction('(No napari plugin widgets found)')
            empty.setEnabled(False)
        else:
            for plugin_label in sorted(shown, key=str.lower):
                widgets = sorted(shown[plugin_label], key=lambda item: item[1].lower())
                if len(widgets) == 1:
                    pname, wname = widgets[0]
                    act = menu.addAction(f'{plugin_label}: {wname}')
                    act.triggered.connect(lambda _c=False, p=pname, w=wname: self._open_napari_plugin_widget(p, w))
                else:
                    sub = menu.addMenu(plugin_label)
                    for pname, wname in widgets:
                        act = sub.addAction(wname)
                        act.triggered.connect(lambda _c=False, p=pname, w=wname: self._open_napari_plugin_widget(p, w))

        menu.addSeparator()
        manage = menu.addAction('Install / Manage Plugins…')
        manage.triggered.connect(self._manage_napari_plugins)

    def _open_napari_plugin_widget(self, plugin_name: str, widget_name: str) -> None:
        viewer = self.windows.active
        if viewer is None:
            viewer = self.windows.new_window(None, name='Untitled')
        try:
            viewer.window.add_plugin_dock_widget(plugin_name, widget_name)
        except Exception as exc:
            self.report('Napari Plugin', f'Could not open {plugin_name} ({widget_name}):\n{exc}')
            return
        qwin = getattr(viewer.window, '_qt_window', None)
        if qwin is not None:
            focus_mod.show_window(qwin, raise_window=True, activate=True)
        self.status(f'Opened plugin widget: {plugin_name} — {widget_name}')

    def _manage_napari_plugins(self) -> None:
        try:
            from napari_plugin_manager.qt_plugin_dialog import QtPluginDialog

            dlg = QtPluginDialog(self)
            dlg.exec_()
            return
        except Exception:
            pass
        QMessageBox.information(
            self,
            'Napari Plugins',
            'Any napari plugin installed in TIKI\'s Python environment appears automatically under '
            'Plugins ▸ Napari Plugins.\n\n'
            'Install plugins from the command line, e.g.:\n'
            '  pip install cellpose-napari\n'
            '  pip install napari-plugin-manager',
        )

    def keep_window(self, win) -> None:
        """Keep a floating plot alive until it is closed (and close it with TIKI)."""
        win.setAttribute(Qt.WA_DeleteOnClose)
        self.profiles.append(win)
        win.destroyed.connect(lambda _=None, w=win: self.profiles.remove(w) if w in self.profiles else None)

    def histogram(self) -> None:
        from .widgets import HistogramWindow

        viewer, image = self.require_image()
        plane = roi_mod.current_plane(viewer, image)
        current = self.current_roi(viewer)
        where = 'whole plane'
        if current is not None and current[1] not in ('line', 'path'):
            plane = plane[roi_mod.shape_mask(*current, plane.shape)]
            where = 'selection'
        stats = ops.histogram_stats(plane)
        if stats['n'] == 0:
            raise TikiError('no finite pixel values to histogram')
        idx = roi_mod.current_index(viewer, image)[:-2]
        pos = f' ({nd.block_label(axes_mod.get(image), idx + (slice(None), slice(None)))})' if idx else ''
        win = HistogramWindow(f'Histogram of {image.name}{pos}, {where}', stats)
        self.keep_window(win)
        focus_mod.show_window(win)

    def _fill_recent_menu(self) -> None:
        menu = self.recent_menu
        menu.clear()
        items = recent.load()
        if not items:
            menu.addAction('(none yet)').setEnabled(False)
            return
        for path in items:
            action = menu.addAction(Path(path).name)
            action.setToolTip(path)
            action.setStatusTip(path)
            exists = Path(path).exists()
            action.setEnabled(exists)
            if not exists:
                action.setText(f'{Path(path).name} (missing)')
            action.triggered.connect(lambda _=False, p=path: self._run('Open', lambda: self.open_paths([p])))
        menu.addSeparator()
        menu.addAction('Clear List').triggered.connect(recent.clear)

    # -------------------------------------------------------------- Help

    def find_commands(self) -> None:
        dlg = CommandFinder(self._actions, self)
        dlg.exec_()

    def check_for_updates(self) -> None:
        from . import updates

        updates.check_for_updates_dialog(self)

    def about(self) -> None:
        from . import updates

        QMessageBox.about(
            self,
            'About TIKI',
            f'TIKI Is Kinda ImageJ (v{updates.current_version()})\n\n'
            'An ImageJ-style toolbar for napari image windows.',
        )

    # ------------------------------------------------------------ Qt events

    def dragEnterEvent(self, event):
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if not paths:
            return
        event.acceptProposedAction()
        kinds = io.sort_dropped(paths)
        parts = [f'{len(v)} {k[:-1] if len(v) == 1 else k}' for k, v in kinds.items() if v and k != 'skipped']
        self.status('Drop to open ' + (', '.join(parts) if parts else 'nothing TIKI can read'), hold=False)

    def dragLeaveEvent(self, event):
        self.status('', hold=False)

    def dropEvent(self, event):
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        event.acceptProposedAction()
        self.open_dropped(paths)

    def _ask_folder_drop(self, folder: Path, count: int) -> str:
        box = QMessageBox(
            QMessageBox.Question,
            'Open Folder',
            f'"{folder.name}" contains {count} image files.\n\nOpen them as one lazy stack or as separate windows?',
            QMessageBox.Cancel,
            self,
        )
        as_stack = box.addButton('Open as Stack', QMessageBox.AcceptRole)
        options = box.addButton('Sequence Options…', QMessageBox.ActionRole)
        separate = box.addButton('Separate Windows', QMessageBox.ActionRole)
        box.setDefaultButton(as_stack)
        box.exec_()
        clicked = box.clickedButton()
        if clicked is as_stack:
            return 'stack'
        if clicked is options:
            return 'options'
        if clicked is separate:
            return 'separate'
        return 'cancel'

    def open_dropped(self, paths) -> None:
        """Open whatever was dropped, ImageJ-style: images (and folders of images)
        in new windows, .roi/.zip into the ROI Manager, .py macros in the editor."""
        focus_mod.raise_window(self)
        remaining = []
        opened_sequence = False
        for raw in paths:
            p = Path(raw)
            if p.is_dir() and p.suffix.lower() != '.zarr':
                seq_files = io.find_sequence_files(p)
                if len(seq_files) >= self.FOLDER_SEQUENCE_MIN:
                    mode = self._ask_folder_drop(p, len(seq_files))
                    if mode == 'stack':
                        self._run('Open Sequence', lambda p=p: self.open_sequence(p))
                        opened_sequence = True
                        continue
                    if mode == 'options':
                        self._run('Import Image Sequence', lambda p=p: self._process('sequence_dialog', folder=p))
                        opened_sequence = True
                        continue
                    if mode == 'cancel':
                        continue
            remaining.append(raw)

        kinds = io.sort_dropped(remaining)
        if kinds['images']:
            self._run('Open', lambda: self.open_paths([str(p) for p in kinds['images']]))
        for p in kinds['rois']:
            self._run('Open ROIs', lambda p=p: self.show_roi_manager().open(str(p)))
        for p in kinds['macros']:
            self._run('Open Macro', lambda p=p: self.new_macro(str(p)))
        if kinds['skipped']:
            names = ', '.join(p.name for p in kinds['skipped'][:5])
            self.report('Open', f'TIKI cannot open: {names}\n\nSupported: images (.tif, .tiff, .czi, .nd2, .lif, '
                        '.zarr, .h5, .mat, .npy, .png, .jpg), folders of images, ImageJ ROIs (.roi, .zip) and macros (.py).')
        if not opened_sequence and not any(kinds.values()):
            self.status('Nothing to open')

    def closeEvent(self, event):
        self.flush_paint_strokes()
        for w in list(self.profiles):
            if not w.close():
                event.ignore()
                return
        srv = getattr(self, '_instance_server', None)
        if srv is not None:
            srv.close()
        if self.agent_bridge is not None:
            self.agent_bridge.stop()
        self.windows.close_all()
        self.results.close()
        for w in (self.contrast_window, self.threshold_window, self.roi_manager, self.console_window,
                  self.recorder_window, self.sync_window, self.agent_activity_window, self.feedback_window,
                  getattr(self, 'channels_window', None),
                  getattr(self, 'sam_window', None),
                  getattr(self, 'log_window', None), getattr(self.results, '_summary_win', None)):
            if w is not None:
                w.close()
        event.accept()
        QApplication.instance().quit()


def format_error_report(context: str, exc: BaseException, tb_text: str) -> str:
    """Format an unexpected error with environment info for easy copy/paste."""
    import platform

    from . import updates

    try:
        import napari

        napari_ver = getattr(napari, '__version__', 'unknown')
    except Exception:
        napari_ver = 'unknown'
    header = '\n'.join([
        f'Command: {context}',
        f'TIKI: {updates.current_version()}',
        f'napari: {napari_ver}',
        f'Python: {platform.python_version()} ({platform.platform()})',
        f'Error: {type(exc).__name__}: {exc}',
        '',
    ])
    return header + tb_text.strip() + '\n'


def install_excepthook(tiki: Tiki) -> None:
    """Catch errors outside menu commands (mouse callbacks, timers, live plots).

    Without this PyQt6 calls abort() on any exception raised inside Qt.
    """
    in_hook = {'active': False}

    def hook(exc_type, exc, tb):
        tb_text = ''.join(traceback.format_exception(exc_type, exc, tb))
        traceback.print_exception(exc_type, exc, tb)
        if in_hook['active']:
            return
        in_hook['active'] = True
        try:
            details = format_error_report('Unexpected error', exc, tb_text)
            tiki.report(
                'Unexpected Error',
                f'{exc_type.__name__}: {exc}\n\nClick "Show Details" or "Copy Error Details" to share this error.',
                error=True,
                details=details,
            )
        except Exception:
            try:
                tiki.status(f'Error: {exc_type.__name__}: {exc}')
            except Exception:
                pass
        finally:
            in_hook['active'] = False

    sys.excepthook = hook


class _TaskWorker(QThread):
    """Run a pure-Python/NumPy callable ``fn(tick)`` off the Qt GUI thread."""

    progressed = Signal(int, int)
    status_changed = Signal(str)

    def __init__(self, fn, cancel_event: threading.Event, parent=None):
        super().__init__(parent)
        self._fn = fn
        self._cancel = cancel_event
        self.result = None
        self.error: BaseException | None = None
        self._last_emit = 0.0
        self._last_label_emit = 0.0
        self._tick_cb = self._make_tick()

    def _make_tick(self):
        worker = self

        class _Tick:
            def __call__(self, done: int, total: int) -> bool:
                if worker._cancel.is_set():
                    return False
                now = time.monotonic()
                if total > 0 and (done >= total or (now - worker._last_emit) >= 0.03):
                    worker._last_emit = now
                    worker.progressed.emit(int(done), int(total))
                return not worker._cancel.is_set()

            def set_label(self, text: str) -> None:
                now = time.monotonic()
                if (now - worker._last_label_emit) >= 0.1:
                    worker._last_label_emit = now
                    worker.status_changed.emit(text)

        return _Tick()

    def run(self) -> None:
        try:
            self.result = self._fn(self._tick_cb)
        except BaseException as exc:
            self.error = exc


class _Progress:
    """``with tiki.progress(title, total) as tick:`` - tick(done, total) -> keep going?"""

    def __init__(self, parent, title: str, total: int):
        from qtpy.QtWidgets import QProgressDialog

        self.cancelled = False
        self.dialog = QProgressDialog(f'{title}…', 'Cancel', 0, max(total, 1), parent)
        self.dialog.setWindowTitle(title)
        self.dialog.setWindowModality(Qt.WindowModal)
        self.dialog.setMinimumDuration(400)

    def __enter__(self):
        return self

    def __call__(self, done: int, total: int) -> bool:
        self.dialog.setMaximum(max(total, 1))
        self.dialog.setValue(done)
        QApplication.processEvents()
        self.cancelled = self.dialog.wasCanceled()
        return not self.cancelled

    def __exit__(self, *exc):
        self.dialog.reset()
        self.dialog.close()
        return False


class CommandFinder(QDialog):
    """ImageJ's Find Commands (Ctrl+L): type to filter, Enter to run."""

    def __init__(self, actions: dict[str, QAction], parent=None):
        super().__init__(parent)
        self.setWindowTitle('Find Commands')
        self.resize(380, 360)
        self.actions = actions
        self.query = QLineEdit(placeholderText='Search commands…')
        self.list = QListWidget()
        layout = QVBoxLayout(self)
        layout.addWidget(self.query)
        layout.addWidget(self.list)
        self.query.textChanged.connect(self.refresh)
        self.query.returnPressed.connect(self.run_current)
        self.list.itemActivated.connect(lambda _item: self.run_current())
        self.refresh('')

    def refresh(self, text: str) -> None:
        self.list.clear()
        words = text.lower().split()
        for path, action in sorted(self.actions.items(), key=lambda kv: kv[0].split('>')[-1]):
            if all(w in path.lower() for w in words):
                label = path.split('>')[-1] + f'    ({path.split(">")[0]})'
                if not action.shortcut().isEmpty():
                    label += f'   {action.shortcut().toString()}'
                item = QListWidgetItem(label)
                item.setData(Qt.UserRole, path)
                self.list.addItem(item)
        if self.list.count():
            self.list.setCurrentRow(0)

    def run_current(self) -> None:
        item = self.list.currentItem()
        if item is None:
            return
        action = self.actions[item.data(Qt.UserRole)]
        self.accept()
        action.trigger()
