"""Live Agent Bridge: user-only local JSON-RPC server inside a running TIKI session.

Allows external agents (via ``tiki-mcp`` or CLI) to inspect open windows,
layers, metadata, ROIs, and Results, capture visual snapshots of the canvas,
execute Python against ``MacroAPI`` on the Qt main thread so changes appear
live in napari, and record clean steps into the Macro Recorder.
"""

from __future__ import annotations

import ast
import base64
import copy
import hashlib
import hmac
import inspect
import io
import json
import os
import re
import secrets
import socket
import sys
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from . import focus as focus_mod
from .bridge_scientific import ScientificBridgeMixin


PERMISSION_MODES = ('readonly', 'api', 'exec')

SAFE_API_METHODS: tuple[str, ...] = (
    'filter',
    'threshold',
    'auto_threshold',
    'watershed',
    'fill_holes',
    'clear_border_labels',
    'split_channels',
    'z_project',
    'analyze_particles',
    'find_maxima',
    'edge_detection',
    'morphology_labels',
    'voronoi',
    'math',
    'resize',
    'convolve',
    'remove_nans',
    'remove_outliers',
    'bandpass_filter',
    'set_lut',
    'set_scale',
    'add_roi',
    'rois_from_labels',
    'measure',
    'measure_rows',
    'activate',
    'summarize_annotation_intensities',
    'apply_object_feedback',
    'filter_objects_by_examples',
    'annotations_to_reference_mask',
    'select_uncertain_objects',
    'highlight_objects',
    'export_annotations',
    'open',
    'save_tiff',
)


def _estimate_array_bytes(data: Any) -> int:
    """Estimate array size in bytes without materializing lazy/dask arrays."""
    shape = getattr(data, 'shape', None)
    dtype = getattr(data, 'dtype', None)
    if shape is not None and dtype is not None:
        try:
            itemsize = int(np.dtype(dtype).itemsize)
            n = 1
            for dim in shape:
                n *= int(dim)
            return max(0, n * itemsize)
        except Exception:
            pass
    nbytes = getattr(data, 'nbytes', None)
    if isinstance(nbytes, (int, np.integer)):
        return int(nbytes)
    return 0


def _is_lazy_array(data: Any) -> bool:
    """Return True for lazy / out-of-core arrays (e.g. dask, zarr, custom lazy wrappers)."""
    if isinstance(data, np.ndarray):
        return False
    return bool(
        callable(getattr(data, 'compute', None))
        or hasattr(data, 'dask')
        or hasattr(data, 'chunks')
    )


def _fmt_bytes(n: int) -> str:
    val = float(max(0, n))
    for unit in ('B', 'KB', 'MB', 'GB', 'TB'):
        if val < 1024.0 or unit == 'TB':
            return f'{val:.1f} {unit}' if unit != 'B' else f'{int(val)} B'
        val /= 1024.0
    return f'{val:.1f} TB'


def _diff_has_changes(diff: dict[str, Any] | None) -> bool:
    if not diff:
        return False
    return bool(
        diff.get('layers_added')
        or diff.get('layers_removed')
        or diff.get('layers_modified')
        or diff.get('untracked_layers')
        or diff.get('windows_added')
        or diff.get('windows_removed')
        or diff.get('rois_delta')
        or diff.get('results_rows_delta')
    )


def _strip_napari_suffix(name: str) -> str:
    """Remove napari's automatic deduplication suffix like ``' [1]'``."""
    return re.sub(r'\s*\[\d+\]$', '', name)


def _verify_accounts_for_unrecorded(
    unrecorded: list[dict[str, Any]],
    verify_diff: dict[str, Any],
    after_hashes: dict[str, str],
) -> bool:
    """Return True only if ``verify_diff`` reproduces every recorded unrecorded mutation."""
    if not unrecorded:
        return True
    if not _diff_has_changes(verify_diff):
        return False
    v_added = list(verify_diff.get('layers_added') or [])
    v_modified = set(verify_diff.get('layers_modified') or [])
    v_added_bases = {_strip_napari_suffix(n): n for n in v_added}
    for entry in unrecorded:
        if entry.get('untracked_layers'):
            return False
        added_hashes = entry.get('added_hashes') or {}
        for name in entry.get('layers_added') or []:
            base = _strip_napari_suffix(name)
            matched = v_added_bases.get(base)
            if matched is None:
                return False
            exp_hash = added_hashes.get(name)
            got_hash = after_hashes.get(matched)
            if exp_hash is not None and got_hash is not None and exp_hash != got_hash:
                return False
        for name in entry.get('layers_modified') or []:
            if name not in v_modified and _strip_napari_suffix(name) not in v_added_bases:
                return False
        if (entry.get('rois_delta') or 0) > 0 and (verify_diff.get('rois_delta') or 0) <= 0:
            return False
        if (entry.get('results_rows_delta') or 0) > 0 and (verify_diff.get('results_rows_delta') or 0) <= 0:
            return False
    return True


_MAX_FINGERPRINT_BYTES = 32 * (2**20)


def _layer_data_fingerprint(layer: Any) -> str | None:
    """Fast content hash for concrete in-memory NumPy arrays (skips lazy Dask/Zarr)."""
    data = getattr(layer, 'data', None)
    if not isinstance(data, np.ndarray) or data.nbytes > _MAX_FINGERPRINT_BYTES:
        return None
    buf = data if data.flags.c_contiguous else np.ascontiguousarray(data)
    return hashlib.blake2b(buf, digest_size=8).hexdigest()


class BridgeError(RuntimeError):
    """Raised when the TIKI Agent Bridge returns an error."""

    def __init__(self, message: str, *, structured: dict[str, Any] | None = None):
        super().__init__(message)
        self.structured = structured


class BridgeNotRunningError(BridgeError):
    """Raised when no TIKI Agent Bridge socket is reachable."""


def bridge_socket_name() -> str:
    """Per-user, per-display local socket name for the Agent Bridge."""
    override = os.environ.get('TIKI_BRIDGE_SOCKET')
    if override:
        return override
    uid = os.getuid() if hasattr(os, 'getuid') else os.environ.get('USERNAME', 'user')
    display = os.environ.get('WAYLAND_DISPLAY') or os.environ.get('DISPLAY') or 'default'
    safe_display = re.sub(r'[^A-Za-z0-9_.-]', '_', display)
    return f'tiki-agent-{uid}-{safe_display}'


def token_path(socket_name: str) -> Path:
    """Path to the user-only (0600) per-session bearer token file for ``socket_name``."""
    cfg = Path(os.environ.get('TIKI_CONFIG_DIR') or (Path.home() / '.config' / 'tiki'))
    safe = re.sub(r'[^A-Za-z0-9_.-]', '_', socket_name)
    return cfg / f'bridge_{safe}.token'


def _write_token_file(path: Path, token: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == 'posix':
        try:
            os.chmod(path.parent, 0o700)
        except OSError:
            pass
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, (token + '\n').encode('utf-8'))
        finally:
            os.close(fd)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    else:
        path.write_text(token + '\n', encoding='utf-8')


def _read_token_file(socket_name: str) -> str | None:
    env_tok = os.environ.get('TIKI_BRIDGE_TOKEN')
    if env_tok:
        return env_tok.strip()
    p = token_path(socket_name)
    try:
        if p.is_file():
            return p.read_text(encoding='utf-8').strip() or None
    except OSError:
        return None
    return None


def _json_safe(obj: Any) -> Any:
    """Convert numpy scalars/arrays and Paths into JSON-serializable values."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
            return None
        return obj
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return str(obj)


def _encode_png(rgb_or_rgba: np.ndarray, max_size: int = 1024) -> tuple[bytes, int, int]:
    """Encode an HxWx3 or HxWx4 uint8 array to PNG bytes, optionally downscaling."""
    arr = np.asarray(rgb_or_rgba)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    try:
        from PIL import Image as PilImage

        img = PilImage.fromarray(arr)
        if max_size and max_size > 0 and max(img.size) > max_size:
            img.thumbnail((int(max_size), int(max_size)), PilImage.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format='PNG', compress_level=1)
        w, h = img.size
        return buf.getvalue(), w, h
    except Exception:
        from matplotlib import image as mpl_image

        h, w = arr.shape[:2]
        if max_size and max_size > 0 and max(h, w) > max_size:
            step = max(1, int(np.ceil(max(h, w) / max_size)))
            arr = arr[::step, ::step]
            h, w = arr.shape[:2]
        buf = io.BytesIO()
        mpl_image.imsave(buf, arr, format='png')
        return buf.getvalue(), int(w), int(h)


def _capture_viewer_array(viewer) -> np.ndarray:
    """Capture the current viewer canvas as a uint8 RGB/RGBA array."""
    from napari.layers import Labels

    from . import publish
    from . import roi as roi_mod

    use_qt_screenshot = os.environ.get('QT_QPA_PLATFORM') != 'offscreen'
    if use_qt_screenshot:
        try:
            shot = viewer.screenshot(canvas_only=True, flash=False)
            if isinstance(shot, np.ndarray) and shot.ndim == 3 and shot.shape[0] > 0 and shot.shape[1] > 0:
                return shot
        except Exception:
            pass

    rgb = publish.render_plane_rgb(viewer)
    # Composite visible Labels layers so offscreen snapshots still show segmentations.
    step = tuple(viewer.dims.current_step)
    out = rgb.astype(np.float32)
    h, w = out.shape[:2]
    for ly in viewer.layers:
        if not isinstance(ly, Labels) or not ly.visible or ly.name in roi_mod.PREVIEW_NAMES:
            continue
        plane = _extract_layer_2d_plane(ly, viewer)
        if plane.shape[:2] != (h, w):
            continue
        mask = plane > 0
        if not np.any(mask):
            continue
        opacity = float(getattr(ly, 'opacity', 0.6))
        # Deterministic bright per-label tinting for headless preview
        ids = plane[mask].astype(np.int64)
        tint = np.stack([
            ((ids * 67 + 90) % 200) + 55,
            ((ids * 131 + 140) % 200) + 55,
            ((ids * 197 + 40) % 200) + 55,
        ], axis=-1).astype(np.float32)
        out[mask] = out[mask] * (1.0 - opacity) + tint * opacity
    return np.clip(out, 0, 255).astype(np.uint8)


def _extract_2d_plane(data: Any, step: tuple[int, ...], *, is_rgb: bool = False) -> np.ndarray:
    """Slice a 2D (or 2D+RGB) plane from an N-D array at ``step``."""
    ndim = len(data.shape) - (1 if is_rgb else 0)
    if ndim <= 2:
        return np.asarray(data)
    offset = len(step) - ndim
    idx = tuple(
        int(np.clip(step[offset + d] if 0 <= offset + d < len(step) else 0, 0, data.shape[d] - 1))
        for d in range(ndim - 2)
    )
    return np.asarray(data[idx])


def _extract_layer_2d_plane(layer: Any, viewer: Any) -> np.ndarray:
    """Slice the currently displayed 2D (or 2D+RGB) plane of ``layer`` using world-to-data coordinates."""
    from . import roi as roi_mod

    data = getattr(layer, 'data', None)
    is_rgb = bool(getattr(layer, 'rgb', False))
    ndim = len(data.shape) - (1 if is_rgb else 0)
    if ndim <= 2:
        return np.asarray(data)
    if hasattr(layer, 'world_to_data') and hasattr(viewer, 'dims') and hasattr(viewer.dims, 'point'):
        try:
            idx = roi_mod.current_index(viewer, layer)
            return np.asarray(data[idx[:-2]])
        except Exception:
            pass
    step = tuple(int(s) for s in viewer.dims.current_step)
    return _extract_2d_plane(data, step, is_rgb=is_rgb)


_STATS_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}


def _compute_image_stats(layer, viewer) -> dict[str, Any] | None:
    """Fast cached intensity summary on the active 2D plane of an Image layer."""
    data = getattr(layer, 'data', None)
    if data is None or not hasattr(data, 'shape') or data.size == 0:
        return None
    try:
        meta = getattr(layer, 'metadata', None) or {}
        rev = int(meta.get('tiki_revision', 0))
        step = tuple(int(s) for s in viewer.dims.current_step) if viewer is not None and hasattr(viewer, 'dims') else ()
        cache_key = (id(data), getattr(data, 'shape', ()), rev, step)
        cached = _STATS_CACHE.get(cache_key)
        if cached is not None:
            return dict(cached)

        plane = _extract_layer_2d_plane(layer, viewer)
        # Fast strided subsample for large planes (>250k elements) so tiki_state stays <5ms
        raw_arr = np.asarray(plane)
        if raw_arr.size > 262_144 and raw_arr.ndim >= 2:
            stride = max(1, int(np.ceil(np.sqrt(raw_arr.size / 262_144))))
            sample = raw_arr[::stride, ::stride]
        else:
            sample = raw_arr
        arr = np.asarray(sample, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return None
        p1, p5, p50, p95, p99 = np.percentile(finite, [1, 5, 50, 95, 99])
        stats: dict[str, Any] = {
            'scope': 'plane' if len(data.shape) > (3 if getattr(layer, 'rgb', False) else 2) else 'full',
            'min': float(np.min(finite)),
            'max': float(np.max(finite)),
            'mean': float(np.mean(finite)),
            'std': float(np.std(finite)),
            'p1': float(p1),
            'p5': float(p5),
            'p50': float(p50),
            'p95': float(p95),
            'p99': float(p99),
            'nonzero_frac': float(np.count_nonzero(finite) / finite.size),
        }
        orig_dtype = getattr(plane, 'dtype', None)
        if orig_dtype is not None and np.issubdtype(orig_dtype, np.integer):
            dtype_max = float(np.iinfo(orig_dtype).max)
            stats['saturated_frac'] = float(np.count_nonzero(finite >= dtype_max) / finite.size)
        if len(_STATS_CACHE) >= 64:
            _STATS_CACHE.pop(next(iter(_STATS_CACHE)))
        _STATS_CACHE[cache_key] = stats
        return dict(stats)
    except Exception:
        return None


def _introspect_macro_api() -> str:
    """Dynamically build an up-to-date reference of MacroAPI methods and tiki.ops functions."""
    from . import macros, ops

    lines = ['MacroAPI (`tiki` object in macros and tiki_exec):']
    for name, member in inspect.getmembers(macros.MacroAPI, predicate=inspect.isfunction):
        if name.startswith('_'):
            continue
        try:
            sig = str(inspect.signature(member))
            # Strip leading 'self, ' or 'self'
            sig = re.sub(r'^\(self,\s*', '(', sig)
            sig = re.sub(r'^\(self\)$', '()', sig)
        except Exception:
            sig = '(...)'
        doc = (inspect.getdoc(member) or '').splitlines()
        summary = doc[0] if doc else ''
        lines.append(f'  tiki.{name}{sig}' + (f'  — {summary}' if summary else ''))

    ops_funcs = [
        name for name, obj in inspect.getmembers(ops, predicate=inspect.isfunction)
        if not name.startswith('_') and getattr(obj, '__module__', '') == ops.__name__
    ]
    if ops_funcs:
        lines.append('')
        lines.append('tiki.ops functions: ' + ', '.join(sorted(ops_funcs)))
    return '\n'.join(lines)


def _render_contours_rgb(viewer) -> np.ndarray:
    """Render raw image plane with crisp 1px colored contours for visible Labels layers."""
    from napari.layers import Labels

    from . import publish
    from . import roi as roi_mod

    rgb = np.asarray(publish.render_plane_rgb(viewer), dtype=np.uint8).copy()
    step = tuple(int(s) for s in viewer.dims.current_step)
    h, w = rgb.shape[:2]
    for ly in viewer.layers:
        if not isinstance(ly, Labels) or not ly.visible or ly.name in roi_mod.PREVIEW_NAMES:
            continue
        plane = _extract_2d_plane(ly.data, step)
        if plane.shape[:2] != (h, w):
            continue
        # 4-connected boundary pixels where a non-zero label differs from any neighbor
        edge = np.zeros((h, w), dtype=bool)
        if h > 1:
            diff_y = plane[1:, :] != plane[:-1, :]
            edge[1:, :] |= diff_y & (plane[1:, :] > 0)
            edge[:-1, :] |= diff_y & (plane[:-1, :] > 0)
        if w > 1:
            diff_x = plane[:, 1:] != plane[:, :-1]
            edge[:, 1:] |= diff_x & (plane[:, 1:] > 0)
            edge[:, :-1] |= diff_x & (plane[:, :-1] > 0)
        # Also mark image border pixels that are inside a label
        edge[0, :] |= plane[0, :] > 0
        edge[-1, :] |= plane[-1, :] > 0
        edge[:, 0] |= plane[:, 0] > 0
        edge[:, -1] |= plane[:, -1] > 0
        if not np.any(edge):
            continue
        ids = plane[edge].astype(np.int64)
        rgb[edge, 0] = (((ids * 67 + 120) % 155) + 100).astype(np.uint8)
        rgb[edge, 1] = (((ids * 131 + 180) % 155) + 100).astype(np.uint8)
        rgb[edge, 2] = (((ids * 197 + 60) % 155) + 100).astype(np.uint8)
    return rgb


def _render_side_by_side_rgb(viewer) -> np.ndarray:
    """Render raw image on the left and label contours overlay on the right."""
    from . import publish

    raw = np.asarray(publish.render_plane_rgb(viewer), dtype=np.uint8)
    overlay = _render_contours_rgb(viewer)
    h = raw.shape[0]
    divider = np.full((h, 2, 3), 255, dtype=np.uint8)
    return np.concatenate([raw, divider, overlay], axis=1)


def _render_montage_rgb(viewer, n_slices: int = 6) -> np.ndarray:
    """Render up to ``n_slices`` evenly spaced slices along the stack axis as a grid."""
    from . import publish

    n_slices = max(1, min(int(n_slices or 6), 16))
    orig_step = tuple(int(s) for s in viewer.dims.current_step)
    nsteps = tuple(int(s) for s in viewer.dims.nsteps)
    # Pick first non-spatial axis with >1 steps
    stack_axis = None
    for d in range(max(0, len(nsteps) - 2)):
        if nsteps[d] > 1:
            stack_axis = d
            break
    if stack_axis is None:
        return _render_contours_rgb(viewer)

    total = nsteps[stack_axis]
    count = min(n_slices, total)
    indices = sorted({int(round(i)) for i in np.linspace(0, total - 1, count)})
    tiles: list[np.ndarray] = []
    try:
        for idx in indices:
            viewer.dims.set_current_step(stack_axis, idx)
            tiles.append(_render_contours_rgb(viewer))
    finally:
        viewer.dims.set_current_step(stack_axis, orig_step[stack_axis])

    if not tiles:
        return np.asarray(publish.render_plane_rgb(viewer), dtype=np.uint8)
    th, tw = tiles[0].shape[:2]
    cols = int(np.ceil(np.sqrt(len(tiles))))
    rows = int(np.ceil(len(tiles) / cols))
    pad = 2
    grid = np.full((rows * th + (rows - 1) * pad, cols * tw + (cols - 1) * pad, 3), 30, dtype=np.uint8)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        y0 = r * (th + pad)
        x0 = c * (tw + pad)
        grid[y0 : y0 + th, x0 : x0 + tw] = tile[:th, :tw, :3]
    return grid


def _crop_rgb(arr: np.ndarray, bbox: list[int] | tuple[int, int, int, int]) -> np.ndarray:
    """Crop an HxWxC array to ``[y0, x0, y1, x1]`` with bounds clamping."""
    if len(bbox) != 4:
        raise ValueError('bbox must be a 4-element list [y0, x0, y1, x1]')
    h, w = arr.shape[:2]
    y0, x0, y1, x1 = (int(v) for v in bbox)
    y0 = max(0, min(y0, h - 1))
    x0 = max(0, min(x0, w - 1))
    y1 = max(y0 + 1, min(y1, h))
    x1 = max(x0 + 1, min(x1, w))
    return arr[y0:y1, x0:x1]


# ------------------------------------------------------------------ server


class AgentBridge(ScientificBridgeMixin):
    """User-only local JSON-RPC server attached to a running :class:`Tiki` app."""

    ACTIVE_TIMEOUT_S = 60.0

    def __init__(
        self,
        app,
        name: str | None = None,
        on_status_change=None,
        *,
        allow_exec: bool = False,
        permission_mode: str | None = None,
        confirm_exec=None,
        confirm_api=None,
        ask_user=None,
        on_activity=None,
    ):
        self.app = app
        self.socket_name = name or bridge_socket_name()
        self._on_status_change = on_status_change
        if permission_mode is not None:
            if permission_mode not in PERMISSION_MODES:
                raise ValueError(f'permission_mode must be one of {PERMISSION_MODES}')
            self._permission_mode = permission_mode
        else:
            self._permission_mode = 'exec' if allow_exec else 'readonly'
        self._confirm_exec = confirm_exec
        self._confirm_api = confirm_api
        self._ask_user = ask_user
        self._on_activity = on_activity
        from .ledger import SessionLedger

        self.paused = False
        self._activity: deque[dict[str, Any]] = deque(maxlen=200)
        existing_ledger = getattr(app, 'ledger', None)
        self._ledger: SessionLedger = existing_ledger if existing_ledger is not None else SessionLedger()
        from . import autonomy as autonomy_mod
        from . import interaction as inter_mod
        from . import memory as memory_mod
        from . import reproducibility as repro_mod
        from . import sampling as sampling_mod

        self._feedback_store = getattr(app, 'feedback_store', None) or inter_mod.FeedbackStore(
            session_id=self._ledger.session_id, ledger=self._ledger
        )
        self._memory = getattr(app, 'analysis_memory', None) or memory_mod.AnalysisMemory(
            session_id=self._ledger.session_id,
            ledger=self._ledger,
            feedback_store=self._feedback_store,
        )
        self._branches = getattr(app, 'branch_manager', None) or repro_mod.BranchManager()
        self._autonomy = getattr(app, 'autonomy_config', None) or autonomy_mod.AutonomyConfig()
        self._tile_registry = sampling_mod.TileRegistry()
        self._unrecorded_mutations: list[dict[str, Any]] = []
        self._verified_macro_hash: str | None = None
        self._activity_seq = 0
        self._checkpoints: dict[str, dict[str, Any]] = {}
        self._auto_baselines: dict[str, dict[str, Any]] = {}
        self._checkpoint_dir: tempfile.TemporaryDirectory | None = None
        mem_cfg = getattr(app, 'memory_settings', None)
        self._checkpoint_max_bytes: int = (
            int(mem_cfg.checkpoint_max_bytes) if mem_cfg is not None else 512 * (2**20)
        )
        self._checkpoint_max_count: int = (
            int(mem_cfg.checkpoint_max_count) if mem_cfg is not None else 10
        )
        self._checkpoint_disk_spill_bytes: int = (
            int(mem_cfg.checkpoint_disk_spill_bytes) if mem_cfg is not None else 64 * (2**20)
        )
        self._server = None
        self._active_conns: set = set()
        self._pending: deque[tuple[Any, bytes]] = deque()
        self._draining = False
        self._namespace: dict[str, Any] = {}
        self.connected_client: str | None = None
        self.last_activity: float = 0.0
        self._idle_timer = None
        self.token: str | None = None
        self._token_file: Path | None = None

    @property
    def permission_mode(self) -> str:
        return self._permission_mode

    @permission_mode.setter
    def permission_mode(self, mode: str) -> None:
        if mode not in PERMISSION_MODES:
            raise ValueError(f'permission_mode must be one of {PERMISSION_MODES}')
        self._permission_mode = mode
        self._notify_status()

    @property
    def allow_exec(self) -> bool:
        return self._permission_mode == 'exec'

    @allow_exec.setter
    def allow_exec(self, value: bool) -> None:
        self._permission_mode = 'exec' if value else 'readonly'

    @property
    def activity_log(self) -> list[dict[str, Any]]:
        return list(self._activity)

    @property
    def ledger(self) -> list[dict[str, Any]]:
        """Immutable append-only audit ledger for the entire session (human + agent)."""
        return self._ledger.events

    @property
    def ledger_path(self) -> Path:
        return self._ledger.path

    @property
    def unrecorded_mutations(self) -> list[dict[str, Any]]:
        return list(self._unrecorded_mutations)

    def _current_macro_text(self) -> str:
        from . import macros

        rec = self.app.recorder_window
        return rec.code() if rec is not None else macros.MacroRecorderWindow.HEADER

    def _macro_hash(self, text: str) -> str:
        return hashlib.sha256(text.encode('utf-8')).hexdigest()

    def _reproducibility_status(self) -> dict[str, Any]:
        cur_hash = self._macro_hash(self._current_macro_text())
        macro_verified = bool(self._verified_macro_hash is not None and self._verified_macro_hash == cur_hash)
        n_unrec = len(self._unrecorded_mutations)
        reproducible = bool(macro_verified and n_unrec == 0)
        if n_unrec > 0:
            warning: str | None = (
                f'Live session contains {n_unrec} unrecorded mutation(s); '
                'replace and verify the macro before reporting this workflow as reproducible.'
            )
        elif not macro_verified:
            warning = 'Macro has not been verified yet (run tiki_macro(action="verify", run=True)).'
        else:
            warning = None
        return {
            'reproducible': reproducible,
            'macro_verified': macro_verified,
            'unrecorded_mutations': n_unrec,
            'ledger_entries': len(self._ledger),
            'ledger_path': str(self._ledger.path),
            'warning': warning,
        }

    def checkpoint_usage(self) -> dict[str, Any]:
        ram_bytes = sum(int(cp.get('ram_bytes', 0)) for cp in self._checkpoints.values())
        disk_bytes = sum(int(cp.get('disk_bytes', 0)) for cp in self._checkpoints.values())
        return {
            'count': len(self._checkpoints),
            'max_count': self._checkpoint_max_count,
            'ram_bytes': ram_bytes,
            'max_ram_bytes': self._checkpoint_max_bytes,
            'disk_bytes': disk_bytes,
            'disk_spill_bytes': self._checkpoint_disk_spill_bytes,
        }

    def _cleanup_checkpoint_entry(self, cp: dict[str, Any]) -> None:
        for entry in cp.get('layers', ()):
            p = entry.get('disk_path')
            if p:
                try:
                    Path(p).unlink(missing_ok=True)
                except OSError:
                    pass

    def _evict_checkpoints(self, reserve_ram_bytes: int = 0) -> None:
        while len(self._checkpoints) > self._checkpoint_max_count:
            oldest = next(iter(self._checkpoints))
            self._cleanup_checkpoint_entry(self._checkpoints.pop(oldest))
        while self._checkpoints:
            ram = sum(int(cp.get('ram_bytes', 0)) for cp in self._checkpoints.values())
            if ram + reserve_ram_bytes <= self._checkpoint_max_bytes:
                break
            oldest = next(iter(self._checkpoints))
            self._cleanup_checkpoint_entry(self._checkpoints.pop(oldest))

    def apply_checkpoint_budget(
        self,
        *,
        max_bytes: int | None = None,
        max_count: int | None = None,
        disk_spill_bytes: int | None = None,
    ) -> None:
        if max_bytes is not None:
            self._checkpoint_max_bytes = max(1, int(max_bytes))
        if max_count is not None:
            self._checkpoint_max_count = max(1, int(max_count))
        if disk_spill_bytes is not None:
            self._checkpoint_disk_spill_bytes = max(0, int(disk_spill_bytes))
        self._evict_checkpoints()

    @property
    def is_running(self) -> bool:
        return self._server is not None and self._server.isListening()

    @property
    def is_connected(self) -> bool:
        if not self.is_running:
            return False
        if self._active_conns:
            return True
        return bool(self.connected_client) and (time.monotonic() - self.last_activity) <= self.ACTIVE_TIMEOUT_S

    def _notify_status(self) -> None:
        if self._on_status_change is not None:
            try:
                self._on_status_change()
            except Exception:
                pass

    def _record_client(self, client: str | None) -> None:
        name = (str(client).strip() if client else '') or 'Agent'
        self.connected_client = name
        self.last_activity = time.monotonic()
        self._notify_status()

    def start(self) -> str:
        """Start listening on the user-only local socket; returns the socket name."""
        if self.is_running:
            return self.socket_name
        from qtpy.QtCore import QTimer
        from qtpy.QtNetwork import QLocalServer

        QLocalServer.removeServer(self.socket_name)
        server = QLocalServer(self.app)
        opt = getattr(QLocalServer, 'UserAccessOption', None) or QLocalServer.SocketOption.UserAccessOption
        server.setSocketOptions(opt)

        def process_queue() -> None:
            if self._draining:
                return
            self._draining = True
            try:
                while self._pending:
                    conn, raw = self._pending.popleft()
                    resp = self._dispatch_raw(raw)
                    self._send_response(conn, resp)
            finally:
                self._draining = False

        def enqueue(conn, raw: bytes) -> None:
            self._pending.append((conn, raw))
            if not self._draining:
                QTimer.singleShot(0, process_queue)

        def on_connection() -> None:
            while server.hasPendingConnections():
                conn = server.nextPendingConnection()
                if conn is None:
                    continue
                self._active_conns.add(conn)
                self._notify_status()
                buf = bytearray()

                def drain(c=conn, b=buf) -> None:
                    while b'\n' in b:
                        line, _, rest = b.partition(b'\n')
                        b.clear()
                        b.extend(rest)
                        if line.strip():
                            enqueue(c, bytes(line))

                def read(c=conn, b=buf) -> None:
                    b.extend(bytes(c.readAll()))
                    drain(c, b)

                def cleanup(c=conn, b=buf) -> None:
                    b.extend(bytes(c.readAll()))
                    drain(c, b)
                    self._active_conns.discard(c)
                    c.deleteLater()
                    self._notify_status()

                conn.readyRead.connect(read)
                conn.disconnected.connect(cleanup)
                if conn.bytesAvailable():
                    read()

        server.newConnection.connect(on_connection)
        if not server.listen(self.socket_name):
            err = server.errorString()
            server.deleteLater()
            raise BridgeError(f'Could not start Agent Bridge on {self.socket_name!r}: {err}')
        self._server = server
        self.token = secrets.token_urlsafe(32)
        self._token_file = token_path(self.socket_name)
        _write_token_file(self._token_file, self.token)
        timer = QTimer(self.app)
        timer.setInterval(5000)
        timer.timeout.connect(self._check_idle)
        timer.start()
        self._idle_timer = timer
        self._notify_status()
        return self.socket_name

    def _check_idle(self) -> None:
        if self.connected_client and not self.is_connected:
            self.connected_client = None
            self._notify_status()

    def stop(self) -> None:
        """Stop listening and close active client connections."""
        if self._idle_timer is not None:
            try:
                self._idle_timer.stop()
                self._idle_timer.deleteLater()
            except RuntimeError:
                pass
            self._idle_timer = None
        if self._server is not None:
            try:
                self._server.close()
                self._server.deleteLater()
            except RuntimeError:
                pass
            self._server = None
        for conn in list(self._active_conns):
            try:
                conn.disconnectFromServer()
                conn.deleteLater()
            except RuntimeError:
                pass
        self._active_conns.clear()
        self._pending.clear()
        self.connected_client = None
        self.last_activity = 0.0
        self.token = None
        if self._token_file is not None:
            try:
                self._token_file.unlink(missing_ok=True)
            except OSError:
                pass
            self._token_file = None
        for cp in list(self._checkpoints.values()):
            self._cleanup_checkpoint_entry(cp)
        self._checkpoints.clear()
        for cp in list(self._auto_baselines.values()):
            self._cleanup_checkpoint_entry(cp)
        self._auto_baselines.clear()
        if self._checkpoint_dir is not None:
            try:
                self._checkpoint_dir.cleanup()
            except OSError:
                pass
            self._checkpoint_dir = None
        try:
            from qtpy.QtNetwork import QLocalServer

            QLocalServer.removeServer(self.socket_name)
        except Exception:
            pass
        self._notify_status()

    def _send_response(self, conn, payload: dict[str, Any]) -> None:
        try:
            if conn not in self._active_conns:
                return
            data = json.dumps(_json_safe(payload)).encode('utf-8') + b'\n'
            conn.write(data)
            conn.flush()
        except RuntimeError:
            self._active_conns.discard(conn)

    def _dispatch_raw(self, raw: bytes) -> dict[str, Any]:
        req_id = None
        try:
            req = json.loads(raw.decode('utf-8'))
            if not isinstance(req, dict):
                return {'id': None, 'ok': False, 'error': 'request must be a JSON object'}
            req_id = req.get('id')
            if self.token is not None:
                provided = str(req.get('token') or '')
                if not hmac.compare_digest(provided, self.token):
                    return {
                        'id': req_id,
                        'ok': False,
                        'error': 'Unauthorized: invalid or missing Agent Bridge session token',
                    }
            method = str(req.get('method', ''))
            params = req.get('params') or {}
            if not isinstance(params, dict):
                return {'id': req_id, 'ok': False, 'error': 'params must be a JSON object'}
            self._record_client(req.get('client'))
            result = self.handle(method, params)
            return {'id': req_id, 'ok': True, 'result': result}
        except Exception as exc:
            from . import errors as err_mod

            active = self.app.windows.active
            cur_state = {
                'active_window': active.title if active is not None else None,
                'windows': [v.title for v in self.app.windows.viewers],
                'permission_mode': self._permission_mode,
                'autonomy_mode': self._autonomy.mode,
            }
            structured = err_mod.classify_exception(
                exc,
                current_state=cur_state,
                method=locals().get('method'),
            ).to_dict()
            return {
                'id': req_id,
                'ok': False,
                'error': f'{type(exc).__name__}: {exc}',
                'error_detail': structured,
            }

    # -- permissions, state diff & activity logging ---------------------------

    def _require_not_paused(self, action_desc: str) -> None:
        if self.paused:
            raise PermissionError(
                f'Agent Bridge is paused by the user in TIKI; cannot run {action_desc}. '
                'Resume the agent in Plugins > Agent Activity Log.'
            )

    def _require_permission(self, level: str, preview: str) -> None:
        self._require_not_paused(preview)
        rank = {'readonly': 0, 'api': 1, 'exec': 2}
        if rank[self._permission_mode] >= rank[level]:
            return
        if level == 'api':
            approved = False
            if self._confirm_api is not None:
                approved = bool(self._confirm_api(self.connected_client or 'Agent', preview))
            elif self._confirm_exec is not None:
                approved = bool(self._confirm_exec(self.connected_client or 'Agent', preview))
            if not approved:
                raise PermissionError(
                    'TIKI API actions (tiki_action) require "TIKI API Only" or "Full Python" permission mode. '
                    'Enable it under Plugins > Agent Permissions in TIKI (or approve the prompt).'
                )
            self._permission_mode = 'api'
            self._notify_status()
            return
        if level == 'exec':
            approved = False
            if self._confirm_exec is not None:
                approved = bool(self._confirm_exec(self.connected_client or 'Agent', preview))
            if not approved:
                raise PermissionError(
                    'Python execution (tiki_exec) is disabled in read-only mode. '
                    'Enable Plugins > Allow Agent Python Execution in TIKI (or approve the prompt).'
                )
            self._permission_mode = 'exec'
            self._notify_status()

    def _capture_state_marker(self) -> dict[str, Any]:
        from napari.layers import Image, Labels

        from . import roi as roi_mod

        wins = [v.title for v in self.app.windows.viewers]
        active = self.app.windows.active
        layers = (
            [ly.name for ly in active.layers if ly.name not in roi_mod.PREVIEW_NAMES]
            if active is not None
            else []
        )
        layer_hashes: dict[str, str] = {}
        all_layer_hashes: dict[tuple[str, str], str] = {}
        untracked_layers: list[str] = []
        for v in self.app.windows.viewers:
            for ly in v.layers:
                if ly.name in roi_mod.PREVIEW_NAMES:
                    continue
                if isinstance(ly, (Image, Labels)):
                    fp = _layer_data_fingerprint(ly)
                    if fp is not None:
                        all_layer_hashes[(v.title, ly.name)] = fp
                        if v is active:
                            layer_hashes[ly.name] = fp
                    else:
                        untracked_layers.append(ly.name)
        rois = len(self.app.roi_manager.rois) if self.app.roi_manager is not None else 0
        rows = len(self.app.results.rows)
        return {
            'windows': wins,
            'layers': layers,
            'layer_hashes': layer_hashes,
            'all_layer_hashes': all_layer_hashes,
            'untracked_layers': untracked_layers,
            'rois': rois,
            'results_rows': rows,
        }

    def _diff_state_markers(self, before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
        before_all = before.get('all_layer_hashes') or {}
        after_all = after.get('all_layer_hashes') or {}
        modified: list[str] = []
        for key, fp in after_all.items():
            if key in before_all and before_all[key] != fp:
                name = key[1] if isinstance(key, tuple) else str(key)
                if name not in modified:
                    modified.append(name)
        return {
            'windows_added': [w for w in after['windows'] if w not in before['windows']],
            'windows_removed': [w for w in before['windows'] if w not in after['windows']],
            'layers_added': [l for l in after['layers'] if l not in before['layers']],
            'layers_removed': [l for l in before['layers'] if l not in after['layers']],
            'layers_modified': modified,
            'rois_delta': after['rois'] - before['rois'],
            'results_rows_delta': after['results_rows'] - before['results_rows'],
        }

    def _summarize_call(self, method: str, params: dict[str, Any]) -> str:
        if method == 'exec':
            if params.get('comment'):
                return str(params['comment'])
            first = str(params.get('code', '')).strip().splitlines()[0] if params.get('code') else ''
            return first[:72] + ('…' if len(first) > 72 else '')
        if method == 'action':
            steps = params.get('steps')
            if isinstance(steps, list) and steps:
                names = [str(s.get('method', '?')) for s in steps[:4] if isinstance(s, dict)]
                suffix = f', +{len(steps) - 4}' if len(steps) > 4 else ''
                return f'pipeline[{len(steps)}]: ' + ' -> '.join(names) + suffix
            m = params.get('method', '')
            kw = params.get('params') or {}
            args_str = ', '.join(f'{k}={v!r}' for k, v in list(kw.items())[:4])
            return f'tiki.{m}({args_str})'
        if method == 'view':
            keys = [k for k in params if params[k] is not None]
            return 'view(' + ', '.join(keys) + ')'
        if method == 'snapshot':
            mode = params.get('mode', 'canvas')
            return f'snapshot({mode})'
        if method == 'macro':
            return f'macro({params.get("action", "get")})'
        if method == 'checkpoint':
            return f'checkpoint({params.get("action", "list")}, {params.get("name", "")})'
        if method == 'compare':
            return f'compare({params.get("layer_a")!r}, {params.get("layer_b")!r})'
        if method == 'ask_user':
            msg = str(params.get('message', ''))
            return f'ask_user: {msg[:60]}'
        return method

    def _format_call_detail(self, method: str, params: dict[str, Any]) -> str:
        if method == 'exec':
            code = str(params.get('code', '')).rstrip()
            comment = params.get('comment')
            return f'# {comment}\n{code}' if comment else code
        if method == 'action':
            steps = params.get('steps')
            if isinstance(steps, list) and steps:
                lines = []
                for step in steps:
                    if isinstance(step, dict):
                        m = step.get('method', '')
                        kw = step.get('params') or {}
                        args_repr = ', '.join(f'{k}={v!r}' for k, v in kw.items())
                        lines.append(f'tiki.{m}({args_repr})')
                body = '\n'.join(lines)
                comment = params.get('comment')
                return f'# {comment}\n{body}' if comment else body
            m = params.get('method', '')
            kw = params.get('params') or {}
            args_repr = ', '.join(f'{k}={v!r}' for k, v in kw.items())
            call = f'tiki.{m}({args_repr})'
            comment = params.get('comment')
            return f'# {comment}\n{call}' if comment else call
        if method == 'macro' and params.get('code'):
            return f"# macro({params.get('action', 'get')})\n{str(params['code']).rstrip()}"
        if not params:
            return f'{method}()'
        try:
            return f'{method}({json.dumps(_json_safe(params), indent=2)})'
        except Exception:
            return f'{method}({params!r})'

    def _active_layer_refs(self) -> list[dict[str, Any]]:
        from . import metadata as meta_mod
        from . import roi as roi_mod

        active = self.app.windows.active
        if active is None:
            return []
        return [
            meta_mod.layer_ref(ly)
            for ly in active.layers
            if ly.name not in roi_mod.PREVIEW_NAMES
        ]

    def _log_activity(
        self,
        method: str,
        params: dict[str, Any],
        *,
        ok: bool,
        duration_ms: float,
        error: str | None = None,
        diff: dict[str, Any] | None = None,
        output: str | None = None,
    ) -> None:
        if method in ('ping', 'activity'):
            return
        from .ledger import _sanitize_value

        safe_params = _sanitize_value(params) if isinstance(params, dict) else {}
        self._activity_seq += 1
        entry = {
            'id': self._activity_seq,
            'timestamp': time.strftime('%H:%M:%S'),
            'client': self.connected_client or 'Agent',
            'method': method,
            'summary': self._summarize_call(method, safe_params),
            'detail': self._format_call_detail(method, safe_params),
            'output': (output or '').strip() or None,
            'ok': ok,
            'error': error,
            'duration_ms': round(duration_ms, 1),
            'diff': diff if ok else None,
        }
        self._activity.append(entry)
        action_name = (
            ('action:pipeline' if params.get('steps') else f"action:{params.get('method', '')}")
            if method == 'action'
            else method
        )
        mutated = bool(
            _diff_has_changes(diff)
            or (
                ok
                and (
                    (method == 'action' and params.get('method') in ('set_scale', 'save_tiff'))
                    or (method == 'results' and params.get('action') == 'clear')
                    or method == 'undo'
                )
            )
        )
        self._ledger.record(
            actor=self.connected_client or 'Agent',
            source='bridge',
            action=action_name,
            ok=ok,
            mutated=mutated,
            layers=self._active_layer_refs(),
            params=params,
            diff=diff if (ok or _diff_has_changes(diff)) else None,
            error=error,
            duration_ms=duration_ms,
            extra={'summary': entry['summary'], 'output': entry['output']},
        )
        if self._on_activity is not None:
            try:
                self._on_activity(entry)
            except Exception:
                pass

    # -- RPC handlers (called on Qt main thread) ------------------------------

    def handle(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Dispatch a single RPC method synchronously on the Qt main thread."""
        params = params or {}
        handlers = {
            'ping': self._handle_ping,
            'state': self._handle_state,
            'snapshot': self._handle_snapshot,
            'view': self._handle_view,
            'action': self._handle_action,
            'exec': self._handle_exec,
            'macro': self._handle_macro,
            'results': self._handle_results,
            'undo': self._handle_undo,
            'checkpoint': self._handle_checkpoint,
            'compare': self._handle_compare,
            'ask_user': self._handle_ask_user,
            'activity': self._handle_activity,
            'request_annotation': self._handle_request_annotation,
            'review_objects': self._handle_review_objects,
            'review_candidates': self._handle_review_candidates,
            'get_feedback': self._handle_get_feedback,
            'validate_contract': self._handle_validate_contract,
            'memory': self._handle_memory,
            'explore_parameters': self._handle_explore_parameters,
            'workflow': self._handle_workflow,
            'autonomy': self._handle_autonomy,
        }
        fn = handlers.get(method)
        if fn is None:
            raise ValueError(f'unknown method {method!r}; available: {sorted(handlers)}')
        if hasattr(self.app, 'flush_paint_strokes'):
            self.app.flush_paint_strokes()
        t0 = time.monotonic()
        prev_flag = getattr(self.app, '_ledger_in_bridge_call', False)
        self.app._ledger_in_bridge_call = True
        try:
            with focus_mod.suppressed():
                result = fn(**params)
        except Exception as exc:
            self.app._ledger_in_bridge_call = prev_flag
            self._log_activity(
                method,
                params,
                ok=False,
                duration_ms=(time.monotonic() - t0) * 1000.0,
                error=f'{type(exc).__name__}: {exc}',
            )
            raise
        finally:
            self.app._ledger_in_bridge_call = prev_flag
        self._log_activity(
            method,
            params,
            ok=bool(result.get('ok', True)) if isinstance(result, dict) else True,
            duration_ms=(time.monotonic() - t0) * 1000.0,
            diff=result.get('diff') if isinstance(result, dict) else None,
            output=result.get('output') if isinstance(result, dict) else None,
        )
        return result

    def _handle_ping(self) -> dict[str, Any]:
        from . import updates

        active = self.app.windows.active
        return {
            'version': updates.current_version(),
            'pid': os.getpid(),
            'socket': self.socket_name,
            'permission_mode': self._permission_mode,
            'allow_exec': self.allow_exec,
            'paused': self.paused,
            'active_window': active.title if active is not None else None,
            'windows': [v.title for v in self.app.windows.viewers],
        }

    def _layer_info(self, layer, viewer=None, *, include_stats: bool = True) -> dict[str, Any]:
        from napari.layers import Image, Labels, Points, Shapes

        from . import axes as axes_mod
        from . import metadata as meta_mod

        ident = meta_mod.ensure_identity(layer)
        info: dict[str, Any] = {
            'layer_id': ident['layer_id'],
            'revision': int(ident['revision']),
            'manually_modified': bool(ident.get('manually_modified', False)),
            'name': layer.name,
            'type': type(layer).__name__,
            'visible': bool(layer.visible),
            'opacity': float(layer.opacity),
            'ndim': int(layer.ndim),
            'scale': [float(s) for s in layer.scale],
        }
        data = getattr(layer, 'data', None)
        if hasattr(data, 'shape'):
            info['shape'] = [int(s) for s in data.shape]
        if hasattr(data, 'dtype'):
            info['dtype'] = str(data.dtype)
        if isinstance(layer, Image):
            ax = axes_mod.get(layer)
            info['axes'] = ax.roles
            info['units'] = [a.unit for a in ax.axes]
            info['steps'] = [a.step for a in ax.axes]
            info['contrast_limits'] = [float(x) for x in layer.contrast_limits]
            info['colormap'] = getattr(layer.colormap, 'name', str(layer.colormap))
            info['rgb'] = bool(layer.rgb)
            info['lazy'] = _is_lazy_array(data)
            info['estimated_bytes'] = _estimate_array_bytes(data)
            ch_names = (layer.metadata or {}).get('channel_names')
            if ch_names:
                info['channel_names'] = list(ch_names)
            src = (layer.metadata or {}).get('source')
            if src:
                info['source'] = str(src)
            if include_stats and viewer is not None:
                stats = _compute_image_stats(layer, viewer)
                if stats is not None:
                    info['stats'] = stats
        elif isinstance(layer, Labels):
            if hasattr(data, 'size') and data.size <= 4_000_000:
                uniq = np.unique(np.asarray(data))
                info['num_labels'] = int(np.count_nonzero(uniq))
            elif hasattr(data, 'shape'):
                info['num_labels'] = None
        elif isinstance(layer, (Shapes, Points)):
            info['count'] = len(data) if data is not None else 0
        return info

    def _active_layer_revision(self, viewer=None) -> tuple[str | None, int | None]:
        """Return ``(layer_name, revision)`` for the active/target layer of ``viewer``."""
        from . import metadata as meta_mod
        from . import roi as roi_mod

        v = viewer if viewer is not None else self.app.windows.active
        if v is None:
            return None, None
        target_ly = v.layers.selection.active
        if target_ly is None or target_ly.name in roi_mod.PREVIEW_NAMES:
            target_ly = roi_mod.target_image(v)
        if target_ly is None:
            return None, None
        return target_ly.name, int(meta_mod.get_revision(target_ly))

    def _ensure_auto_baseline(self, viewer) -> None:
        """Capture an automatic pre-mutation baseline snapshot of ``viewer`` once per window.

        Respects lazy/memory budgets so large Dask/Zarr datasets are never silently materialized.
        """
        if viewer is None or viewer.title in self._auto_baselines:
            return
        from napari.layers import Image, Labels

        from . import roi as roi_mod

        budget = min(max(self._checkpoint_max_bytes // 2, 16 * (2**20)), 128 * (2**20))
        total_est = 0
        for ly in viewer.layers:
            if ly.name in roi_mod.PREVIEW_NAMES:
                continue
            if isinstance(ly, (Image, Labels)):
                est = _estimate_array_bytes(ly.data)
                if _is_lazy_array(ly.data) and est > budget:
                    self._auto_baselines[viewer.title] = {
                        'window': viewer.title,
                        'layers': [],
                        'partial': False,
                        'skipped': True,
                        'reason': f'lazy layer {ly.name!r} ({_fmt_bytes(est)}) exceeds auto-baseline budget ({_fmt_bytes(budget)})',
                    }
                    return
                total_est += est
        if total_est > budget:
            self._auto_baselines[viewer.title] = {
                'window': viewer.title,
                'layers': [],
                'partial': False,
                'skipped': True,
                'reason': f'window layers ({_fmt_bytes(total_est)}) exceed auto-baseline budget ({_fmt_bytes(budget)})',
            }
            return
        try:
            saved_layers, ram_bytes, disk_bytes = self._snapshot_viewer_layers(
                viewer,
                allow_disk_spill=True,
                ram_budget_remaining=budget,
            )
            self._auto_baselines[viewer.title] = {
                'window': viewer.title,
                'layers': saved_layers,
                'partial': False,
                'skipped': False,
                'ram_bytes': ram_bytes,
                'disk_bytes': disk_bytes,
            }
        except Exception as exc:
            self._auto_baselines[viewer.title] = {
                'window': viewer.title,
                'layers': [],
                'partial': False,
                'skipped': True,
                'reason': str(exc),
            }

    def _capture_session_rollback(self, viewer) -> dict[str, Any] | None:
        """Capture a lightweight rollback snapshot of ``viewer``, ROIs, Results, and recorder."""
        if viewer is None:
            return None
        from napari.layers import Image, Labels

        from . import roi as roi_mod

        budget = min(max(self._checkpoint_max_bytes // 2, 16 * (2**20)), 128 * (2**20))
        for ly in viewer.layers:
            if ly.name not in roi_mod.PREVIEW_NAMES and isinstance(ly, (Image, Labels)):
                if _is_lazy_array(ly.data) and _estimate_array_bytes(ly.data) > budget:
                    return None
        try:
            saved_layers, _, _ = self._snapshot_viewer_layers(
                viewer, allow_disk_spill=True, ram_budget_remaining=budget
            )
        except Exception:
            return None
        rec = getattr(self.app, 'recorder_window', None)
        return {
            'viewer': viewer,
            'layers': saved_layers,
            'rois': copy.deepcopy(list(self.app.roi_manager.rois)) if self.app.roi_manager is not None else [],
            'results_rows': copy.deepcopy(list(self.app.results.rows)),
            'results_units': dict(self.app.results.column_units),
            'recorder_code': rec.code() if rec is not None else None,
        }

    def _restore_session_rollback(self, snap: dict[str, Any] | None) -> bool:
        """Restore a rollback snapshot captured by ``_capture_session_rollback``."""
        if snap is None:
            return False
        from qtpy.QtWidgets import QApplication

        try:
            v = snap['viewer']
            if v in self.app.windows.viewers:
                self._restore_viewer_layers(v, snap['layers'], partial=False)
                self.app.reapply_tool(v)
            if self.app.roi_manager is not None:
                self.app.roi_manager.clear()
                if snap['rois']:
                    self.app.roi_manager.add(copy.deepcopy(snap['rois']))
            self.app.results.clear()
            if snap['results_rows']:
                self.app.results.add_rows(copy.deepcopy(snap['results_rows']))
            if snap['results_units']:
                self.app.results.set_units(dict(snap['results_units']), replace=True)
            rec = getattr(self.app, 'recorder_window', None)
            if rec is not None and snap.get('recorder_code') is not None:
                rec.set_code(snap['recorder_code'])
            QApplication.processEvents()
            return True
        finally:
            self._cleanup_checkpoint_entry({'layers': snap.get('layers', [])})

    def _live_focus_summary(self, active) -> dict[str, Any]:
        """Summarize live human/agent attention: active canvas ROI/Points selection and attributed recent events."""
        from napari.layers import Labels, Points, Shapes

        from . import roi as roi_mod

        shapes_out: list[dict[str, Any]] = []
        points_out: list[dict[str, Any]] = []
        selected_label: int | None = None
        if active is not None:
            sel_ly = active.layers.selection.active
            if isinstance(sel_ly, Labels) and sel_ly.name not in roi_mod.PREVIEW_NAMES:
                try:
                    selected_label = int(sel_ly.selected_label)
                except Exception:
                    selected_label = None
            for ly in active.layers:
                if ly.name in roi_mod.PREVIEW_NAMES:
                    continue
                if isinstance(ly, Shapes) and getattr(ly, 'nshapes', len(ly.data)) > 0:
                    sel_set = set(getattr(ly, 'selected_data', ()) or ())
                    n = int(getattr(ly, 'nshapes', len(ly.data)))
                    for i in range(min(n, 20)):
                        verts = np.asarray(ly.data[i], dtype=float)
                        if verts.ndim == 2 and verts.shape[0] > 0 and verts.shape[1] >= 2:
                            ys, xs = verts[:, -2], verts[:, -1]
                            shapes_out.append({
                                'layer': ly.name,
                                'index': i,
                                'shape_type': str(ly.shape_type[i]),
                                'bbox_yx': [int(np.floor(ys.min())), int(np.floor(xs.min())), int(np.ceil(ys.max())), int(np.ceil(xs.max()))],
                                'centroid_yx': [round(float(ys.mean()), 1), round(float(xs.mean()), 1)],
                                'selected': i in sel_set,
                            })
                elif isinstance(ly, Points) and len(ly.data) > 0:
                    pts = np.asarray(ly.data, dtype=float)
                    recent = [
                        [round(float(p[-2]), 1), round(float(p[-1]), 1)]
                        for p in pts[-20:]
                        if p.size >= 2
                    ]
                    points_out.append({
                        'layer': ly.name,
                        'count': int(len(pts)),
                        'recent_coords_yx': recent,
                    })

        def _compact_event_detail(ev: dict[str, Any]) -> str:
            extra_sum = (ev.get('extra') or {}).get('summary')
            if extra_sum:
                return str(extra_sum)[:120]
            p = ev.get('params') or {}
            if isinstance(p, dict):
                win = p.get('window')
                if ev.get('action') == 'submit_selection':
                    n_s = len(p.get('shapes') or [])
                    n_p = len(p.get('points') or [])
                    return f'{win or ""}: {n_s} shape(s), {n_p} point layer(s)'.strip(': ')
                if ev.get('action') == 'roi_drawn':
                    return f"{win or ''} {p.get('shape_type', 'roi')} bbox={p.get('bbox_yx')}".strip()
                if ev.get('action') == 'points_placed':
                    return f"{win or ''} {p.get('count', 0)} pt(s) last={p.get('last_point_yx')}".strip()
                if win:
                    return str(win)
            return ''

        recent_events: list[dict[str, Any]] = []
        last_human_event: dict[str, Any] | None = None
        last_submitted_selection: dict[str, Any] | None = None
        for ev in self._ledger.events[-20:]:
            actor = str(ev.get('actor', ''))
            source = str(ev.get('source', ''))
            role = 'human' if (actor == 'human' or source in ('gui', 'human_feedback')) else 'agent'
            compact_item = {
                'seq': ev.get('seq'),
                'timestamp': ev.get('timestamp'),
                'actor_role': role,
                'action': ev.get('action'),
                'detail': _compact_event_detail(ev),
            }
            if role == 'human':
                last_human_event = compact_item
                if ev.get('action') == 'submit_selection':
                    last_submitted_selection = {
                        'seq': ev.get('seq'),
                        'timestamp': ev.get('timestamp'),
                        'actor_role': role,
                        'action': ev.get('action'),
                        'params': ev.get('params'),
                    }
            recent_events.append(compact_item)

        return {
            'active_window': active.title if active is not None else None,
            'canvas_selection': {
                'shapes': shapes_out,
                'points': points_out,
                'selected_label': selected_label,
            },
            'last_submitted_selection': last_submitted_selection,
            'last_human_event': last_human_event,
            'recent_events': recent_events[-6:],
        }

    def _handle_state(
        self,
        include_commands: bool = False,
        include_stats: bool = True,
        window: str | int | None = None,
    ) -> dict[str, Any]:
        from . import roi as roi_mod
        from .macros import MacroAPI

        active = self.app.windows.active
        viewers = [MacroAPI(self.app).viewer(window)] if window is not None else list(self.app.windows.viewers)
        windows = []
        for viewer in viewers:
            layers = [
                self._layer_info(ly, viewer=viewer, include_stats=include_stats)
                for ly in viewer.layers
                if ly.name not in roi_mod.PREVIEW_NAMES
            ]
            windows.append({
                'title': viewer.title,
                'active': viewer is active,
                'ndisplay': int(viewer.dims.ndisplay),
                'current_step': [int(s) for s in viewer.dims.current_step],
                'nsteps': [int(s) for s in viewer.dims.nsteps],
                'axis_labels': [str(a) for a in viewer.dims.axis_labels],
                'layers': layers,
            })

        rois = []
        if self.app.roi_manager is not None:
            for i, r in enumerate(self.app.roi_manager.rois):
                yx = np.asarray(r.yx, dtype=float)
                bbox = None
                if yx.ndim == 2 and len(yx) > 0:
                    bbox = [
                        float(np.min(yx[:, 0])),
                        float(np.min(yx[:, 1])),
                        float(np.max(yx[:, 0])),
                        float(np.max(yx[:, 1])),
                    ]
                rois.append({
                    'index': i,
                    'name': r.name,
                    'kind': r.kind,
                    'n_points': int(len(r.yx)),
                    'bbox': bbox,
                })

        res = self.app.results
        rec = self.app.recorder_window
        active_layer, active_revision = self._active_layer_revision(active)
        state: dict[str, Any] = {
            'active_window': active.title if active is not None else None,
            'active_layer': active_layer,
            'active_revision': active_revision,
            'live_focus': self._live_focus_summary(active),
            'permission_mode': self._permission_mode,
            'allow_exec': self.allow_exec,
            'paused': self.paused,
            'windows': windows,
            'rois': rois,
            'checkpoints': sorted(self._checkpoints.keys()),
            'auto_baselines': sorted(
                k for k, v in self._auto_baselines.items() if not v.get('skipped')
            ),
            'checkpoint_budget': self.checkpoint_usage(),
            'results': {
                'columns': list(res.columns),
                'units': dict(res.column_units),
                'row_count': len(res.rows),
                'recent_rows': list(res.rows[-5:]),
            },
            'recorder': {
                'open': rec is not None and rec.isVisible(),
                'paused': bool(rec.paused) if rec is not None else False,
                'lines': len(rec.code().splitlines()) if rec is not None else 0,
            },
            'reproducibility': self._reproducibility_status(),
            'autonomy': self._autonomy.to_dict(),
            'pending_feedback_count': sum(
                1 for r in self._feedback_store.list_requests() if r.status in ('pending', 'in_progress')
            ),
            'working_memory': {
                'active_entries': self._memory.compact_summary()['active_entries'],
                'human_confirmed_count': self._memory.compact_summary()['human_confirmed_count'],
                'agent_inferred_count': self._memory.compact_summary()['agent_inferred_count'],
            },
        }
        if include_commands:
            state['commands'] = sorted(self.app._actions.keys())
            state['safe_api_methods'] = list(SAFE_API_METHODS)
            state['macro_api'] = _introspect_macro_api()
        return state

    def _handle_snapshot(
        self,
        window: str | int | None = None,
        max_size: int = 1024,
        save_path: str | None = None,
        mode: str = 'canvas',
        bbox: list[int] | None = None,
        roi_index: int | None = None,
        montage_slices: int = 6,
        layers: list[str] | None = None,
        strategy: str = 'uniform',
        n_samples: int = 6,
        tile_size: int = 128,
        seed: int = 42,
        max_pixels: int = 1_048_576,
        max_memory_mb: float | None = None,
        max_duration_s: float = 10.0,
        compare_layers: list[str] | None = None,
        tile_id: str | None = None,
    ) -> dict[str, Any]:
        from napari.layers import Labels

        from . import axes as axes_mod
        from . import metadata as meta_mod
        from . import roi as roi_mod
        from . import sampling as sampling_mod
        from .macros import MacroAPI

        eff_max_size = self._autonomy.check_snapshot_size(int(max_size or 1024))
        api = MacroAPI(self.app)

        # Follow-up high-resolution crop by tile_id from a previous sampled contact sheet
        if tile_id is not None:
            tile = self._tile_registry.get(str(tile_id))
            viewer = api.viewer(window if window is not None else tile.window_title)
            img = roi_mod.target_image(viewer)
            if tile.layer_name:
                for ly in viewer.layers:
                    if ly.name == tile.layer_name:
                        img = ly
                        break
            if img is None:
                raise KeyError(f'No image layer available for tile_id={tile_id!r}')
            raw_crop = sampling_mod._read_crop_lazy_safe(
                img.data,
                tuple(tile.slice_index),
                tuple(tile.bbox),  # type: ignore[arg-type]
                is_rgb=bool(getattr(img, 'rgb', False)),
            )
            lbl_ly = next(
                (ly for ly in reversed(list(viewer.layers)) if isinstance(ly, Labels) and ly.visible and ly.name not in roi_mod.PREVIEW_NAMES),
                None,
            )
            lbl_crop = (
                sampling_mod._read_crop_lazy_safe(lbl_ly.data, tuple(tile.slice_index), tuple(tile.bbox))  # type: ignore[arg-type]
                if lbl_ly is not None
                else None
            )
            clim = tuple(float(x) for x in img.contrast_limits) if hasattr(img, 'contrast_limits') else None
            arr = sampling_mod._to_rgb_tile(raw_crop, clim=clim, labels_crop=lbl_crop)
            png_bytes, width, height = _encode_png(arr, max_size=eff_max_size)
            out_path = None
            if save_path:
                p = Path(save_path).expanduser().resolve()
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(png_bytes)
                out_path = str(p)
            return {
                'window': viewer.title,
                'mode': 'tile_crop',
                'tile': tile.to_dict(),
                'width': width,
                'height': height,
                'mime_type': 'image/png',
                'base64': base64.b64encode(png_bytes).decode('ascii'),
                'path': out_path,
            }

        viewer = api.viewer(window)
        mode_str = str(mode or 'canvas').lower()
        if mode_str == 'sample':
            img = roi_mod.target_image(viewer)
            if img is None:
                raise RuntimeError(f'No image layer open in window {viewer.title!r}')
            lbl_data = None
            cmp_data = None
            if compare_layers and len(compare_layers) >= 2:
                for ly in viewer.layers:
                    if ly.name == compare_layers[0]:
                        lbl_data = ly.data
                    elif ly.name == compare_layers[1]:
                        cmp_data = ly.data
            else:
                lbl_ly = next(
                    (ly for ly in reversed(list(viewer.layers)) if isinstance(ly, Labels) and ly.visible and ly.name not in roi_mod.PREVIEW_NAMES),
                    None,
                )
                if lbl_ly is not None:
                    lbl_data = lbl_ly.data
            ident = meta_mod.ensure_identity(img)
            mem_cap = float(max_memory_mb) if max_memory_mb is not None else float(self._autonomy.budgets.max_ram_mb)
            sampled = sampling_mod.sample_dataset(
                img.data,
                strategy=strategy,
                n_samples=n_samples,
                tile_size=tile_size,
                seed=seed,
                axes=axes_mod.get(img),
                current_step=tuple(int(s) for s in viewer.dims.current_step),
                is_rgb=bool(getattr(img, 'rgb', False)),
                contrast_limits=tuple(float(x) for x in img.contrast_limits),
                labels_data=lbl_data,
                compare_labels_data=cmp_data,
                window_title=viewer.title,
                layer_name=img.name,
                layer_id=ident['layer_id'],
                layer_revision=int(ident['revision']),
                max_pixels=int(max_pixels),
                max_memory_mb=mem_cap,
                max_duration_s=min(float(max_duration_s), float(self._autonomy.budgets.max_runtime_s)),
            )
            self._tile_registry.register(sampled['tiles'])
            png_bytes, width, height = _encode_png(sampled['image_rgb'], max_size=eff_max_size)
            out_path = None
            if save_path:
                p = Path(save_path).expanduser().resolve()
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(png_bytes)
                out_path = str(p)
            return {
                'window': viewer.title,
                'mode': 'sample',
                'strategy': sampled['strategy'],
                'selection_bias': sampled['selection_bias'],
                'unbiased': sampled['unbiased'],
                'seed': sampled['seed'],
                'lazy_input': sampled['lazy_input'],
                'materialized_full_dataset': sampled['materialized_full_dataset'],
                'n_tiles': sampled['n_tiles'],
                'tiles': [t.to_dict() for t in sampled['tiles']],
                'duration_ms': sampled['duration_ms'],
                'width': width,
                'height': height,
                'mime_type': 'image/png',
                'base64': base64.b64encode(png_bytes).decode('ascii'),
                'path': out_path,
            }

        if mode_str not in ('canvas', 'contours', 'side_by_side', 'montage'):
            raise ValueError(f'unknown snapshot mode {mode!r}; expected canvas, contours, side_by_side, montage, or sample')

        # Optionally isolate requested layers for this snapshot only
        saved_vis: list[tuple[Any, bool]] = []
        if layers is not None:
            want = set(layers)
            for ly in viewer.layers:
                if ly.name in roi_mod.PREVIEW_NAMES:
                    continue
                saved_vis.append((ly, bool(ly.visible)))
                ly.visible = ly.name in want

        try:
            if mode_str == 'contours':
                arr = _render_contours_rgb(viewer)
            elif mode_str == 'side_by_side':
                arr = _render_side_by_side_rgb(viewer)
            elif mode_str == 'montage':
                arr = _render_montage_rgb(viewer, n_slices=montage_slices)
            else:
                # When cropping by bbox/roi_index, use plane-space rendering so coordinates match pixels 1:1
                if bbox is not None or roi_index is not None:
                    arr = _render_contours_rgb(viewer)
                else:
                    arr = _capture_viewer_array(viewer)
        finally:
            for ly, vis in saved_vis:
                ly.visible = vis

        crop_box = bbox
        if roi_index is not None:
            if self.app.roi_manager is None or not (0 <= int(roi_index) < len(self.app.roi_manager.rois)):
                raise IndexError(f'roi_index {roi_index} out of range')
            r = self.app.roi_manager.rois[int(roi_index)]
            yx = np.asarray(r.yx, dtype=float)
            pad = 16
            crop_box = [
                int(np.floor(np.min(yx[:, 0]))) - pad,
                int(np.floor(np.min(yx[:, 1]))) - pad,
                int(np.ceil(np.max(yx[:, 0]))) + pad,
                int(np.ceil(np.max(yx[:, 1]))) + pad,
            ]

        if crop_box is not None and mode_str != 'montage':
            arr = _crop_rgb(arr, crop_box)

        png_bytes, width, height = _encode_png(arr, max_size=eff_max_size)
        out_path = None
        if save_path:
            p = Path(save_path).expanduser().resolve()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(png_bytes)
            out_path = str(p)
        return {
            'window': viewer.title,
            'mode': mode_str,
            'width': width,
            'height': height,
            'mime_type': 'image/png',
            'base64': base64.b64encode(png_bytes).decode('ascii'),
            'path': out_path,
        }

    def _handle_view(
        self,
        window: str | int | None = None,
        step: list[int] | None = None,
        axis_step: dict[str, int] | None = None,
        ndisplay: int | None = None,
        layer: str | int | None = None,
        visible: bool | None = None,
        opacity: float | None = None,
        contrast_limits: list[float] | None = None,
        auto_contrast: bool = False,
        colormap: str | None = None,
        reset_view: bool = False,
    ) -> dict[str, Any]:
        """Safe, read-only-compatible UI navigation (sliders, visibility, contrast, LUT, 2D/3D)."""
        from napari.layers import Image
        from qtpy.QtWidgets import QApplication

        from . import roi as roi_mod
        from .macros import MacroAPI

        api = MacroAPI(self.app)
        viewer = api.viewer(window)
        if window is not None:
            self.app.windows.set_active(viewer)

        if ndisplay is not None:
            if int(ndisplay) not in (2, 3):
                raise ValueError('ndisplay must be 2 or 3')
            viewer.dims.ndisplay = int(ndisplay)

        if step is not None:
            for d, val in enumerate(step):
                if 0 <= d < viewer.dims.ndim:
                    viewer.dims.set_current_step(d, int(val))

        if axis_step is not None:
            labels = [str(a).upper() for a in viewer.dims.axis_labels]
            for ax_name, val in axis_step.items():
                key = str(ax_name).upper()
                if key not in labels:
                    raise KeyError(f'no axis {ax_name!r}; available axes: {labels}')
                viewer.dims.set_current_step(labels.index(key), int(val))

        target_ly = None
        if layer is not None or any(
            x is not None for x in (visible, opacity, contrast_limits, colormap)
        ) or auto_contrast:
            if layer is None:
                target_ly = roi_mod.target_image(viewer)
                if target_ly is None and len(viewer.layers) > 0:
                    target_ly = viewer.layers[-1]
            elif isinstance(layer, int):
                vis_layers = [ly for ly in viewer.layers if ly.name not in roi_mod.PREVIEW_NAMES]
                target_ly = vis_layers[layer]
            else:
                for ly in viewer.layers:
                    if ly.name == layer:
                        target_ly = ly
                        break
                if target_ly is None:
                    raise KeyError(f'no layer named {layer!r}')

            if visible is not None:
                target_ly.visible = bool(visible)
            if opacity is not None:
                target_ly.opacity = float(np.clip(float(opacity), 0.0, 1.0))
            if isinstance(target_ly, Image):
                if auto_contrast:
                    stats = _compute_image_stats(target_ly, viewer)
                    if stats is not None and stats['p99'] > stats['p1']:
                        target_ly.contrast_limits = (stats['p1'], stats['p99'])
                    elif stats is not None and stats['max'] > stats['min']:
                        target_ly.contrast_limits = (stats['min'], stats['max'])
                if contrast_limits is not None:
                    if len(contrast_limits) != 2:
                        raise ValueError('contrast_limits must be [low, high]')
                    target_ly.contrast_limits = (float(contrast_limits[0]), float(contrast_limits[1]))
                if colormap is not None:
                    from . import contrast

                    try:
                        contrast.apply_lut(target_ly, str(colormap))
                    except Exception:
                        target_ly.colormap = str(colormap)
                    if hasattr(self.app, '_refresh_channels_tool'):
                        self.app._refresh_channels_tool(viewer)

        if reset_view:
            viewer.reset_view()

        QApplication.processEvents()
        return {
            'window': viewer.title,
            'ndisplay': int(viewer.dims.ndisplay),
            'current_step': [int(s) for s in viewer.dims.current_step],
            'layer': self._layer_info(target_ly, viewer=viewer, include_stats=False) if target_ly is not None else None,
        }

    def _prepare_target_window_and_revision(
        self,
        window: str | int | None = None,
        expected_revision: int | None = None,
    ) -> None:
        """Select explicit target window (preventing wrong-window edits) and verify expected layer revision."""
        from . import errors as err_mod
        from . import metadata as meta_mod
        from . import roi as roi_mod
        from .macros import MacroAPI

        if window is not None:
            viewer = MacroAPI(self.app).viewer(window)
            self.app.windows.set_active(viewer)
        if expected_revision is not None:
            active = self.app.windows.active
            if active is None:
                raise err_mod.TikiAgentError(
                    err_mod.WINDOW_NOT_FOUND,
                    'No active image window open to verify expected_revision.',
                )
            target_ly = active.layers.selection.active
            if target_ly is None or target_ly.name in roi_mod.PREVIEW_NAMES:
                target_ly = roi_mod.target_image(active)
            if target_ly is None:
                raise err_mod.TikiAgentError(
                    err_mod.LAYER_NOT_FOUND,
                    f'No active layer in window {active.title!r} to verify expected_revision.',
                )
            cur_rev = meta_mod.get_revision(target_ly)
            if cur_rev != int(expected_revision):
                raise err_mod.TikiAgentError(
                    err_mod.STALE_REVISION,
                    f'Layer {target_ly.name!r} revision changed ({expected_revision} -> {cur_rev}); aborting stale edit.',
                    expected=int(expected_revision),
                    actual=cur_rev,
                    current_state={'window': active.title, 'layer': target_ly.name, 'revision': cur_rev},
                    corrective_actions=[
                        'Call tiki_state() to inspect the updated layer state and revision before retrying.',
                    ],
                )

    def _handle_action(
        self,
        method: str | None = None,
        params: dict[str, Any] | None = None,
        record: bool = True,
        comment: str | None = None,
        approved_request_id: str | None = None,
        window: str | int | None = None,
        expected_revision: int | None = None,
        steps: list[dict[str, Any]] | None = None,
        rollback_on_error: bool = True,
        keep_intermediates: bool = True,
        output_name: str | None = None,
        replace_output: bool = False,
    ) -> dict[str, Any]:
        """Tier-2 safe TIKI API call: invoke one or a multi-step pipeline of whitelisted MacroAPI methods.

        When ``steps`` is provided, executes all steps sequentially in a single round-trip with
        upfront validation and automatic atomic rollback on failure (``rollback_on_error=True``).
        """
        from qtpy.QtWidgets import QApplication

        from . import errors as err_mod
        from .macros import MacroAPI

        # Multi-step atomic pipeline mode
        if steps is not None:
            if not isinstance(steps, list) or len(steps) == 0:
                raise err_mod.TikiAgentValueError(
                    err_mod.INVALID_PARAMETER,
                    'steps must be a non-empty list of {"method": ..., "params": {...}} objects.',
                    expected='list[dict]',
                    actual=type(steps).__name__,
                )
            normalized: list[tuple[str, dict[str, Any], str | int | None, str | None, str]] = []
            for idx, spec in enumerate(steps):
                if not isinstance(spec, dict) or not spec.get('method'):
                    raise err_mod.TikiAgentValueError(
                        err_mod.INVALID_PARAMETER,
                        f'steps[{idx}] must be a dict with a "method" key.',
                        expected={'method': '<SAFE_API_METHODS>', 'params': {}},
                        actual=spec,
                    )
                m = str(spec['method']).strip()
                if m not in SAFE_API_METHODS:
                    raise err_mod.TikiAgentValueError(
                        err_mod.INVALID_PARAMETER,
                        f'steps[{idx}].method {m!r} is not in SAFE_API_METHODS',
                        expected=list(SAFE_API_METHODS),
                        actual=m,
                        corrective_actions=[f'Choose one of: {", ".join(SAFE_API_METHODS)}'],
                    )
                kw = dict(spec.get('params') or {})
                args_repr = ', '.join(f'{k}={v!r}' for k, v in kw.items())
                normalized.append((m, kw, spec.get('window', window), spec.get('comment'), f'tiki.{m}({args_repr})'))

            summary_desc = '; '.join(item[4] for item in normalized)
            self._require_permission('api', summary_desc)
            if any(
                item[0]
                not in (
                    'measure',
                    'measure_rows',
                    'activate',
                    'summarize_annotation_intensities',
                    'select_uncertain_objects',
                    'highlight_objects',
                )
                for item in normalized
            ):
                self._enforce_autonomy_gate(
                    'consequential_action',
                    summary_desc,
                    approved_request_id=approved_request_id,
                )
            self._prepare_target_window_and_revision(window=window, expected_revision=expected_revision)
            self._ensure_auto_baseline(self.app.windows.active)

            rollback_snap = (
                self._capture_session_rollback(self.app.windows.active) if rollback_on_error else None
            )
            before = self._capture_state_marker()
            api = MacroAPI(self.app)
            rec_win = getattr(self.app, 'recorder_window', None)
            was_paused = getattr(rec_win, 'paused', False) if rec_win is not None else False
            if rec_win is not None:
                rec_win.paused = True
            completed_calls: list[str] = []
            step_results: list[Any] = []
            created_layers: list[tuple[Any, Any]] = []
            try:
                for idx, (m, kw, step_win, _step_comment, call_line) in enumerate(normalized):
                    if step_win is not None:
                        v = api.viewer(step_win)
                        self.app.windows.set_active(v)
                        self._ensure_auto_baseline(v)
                    cur_v = self.app.windows.active
                    pre_ids = {id(ly) for ly in cur_v.layers} if cur_v is not None else set()
                    fn = getattr(api, m)
                    try:
                        ret = fn(**kw)
                    except TypeError as exc:
                        sig = inspect.signature(fn)
                        valid_params = [p for p in sig.parameters if p != 'self']
                        rolled_back = self._restore_session_rollback(rollback_snap) if rollback_on_error else False
                        rollback_snap = None
                        raise err_mod.TikiAgentError(
                            err_mod.INVALID_PARAMETER,
                            f'Pipeline step {idx} (tiki.{m}) invalid arguments: {exc}',
                            expected={'signature': f'tiki.{m}{sig}', 'valid_params': valid_params},
                            actual=list(kw.keys()),
                            current_state={
                                'failed_step_index': idx,
                                'failed_method': m,
                                'completed_steps': completed_calls,
                                'rolled_back': rolled_back,
                            },
                            corrective_actions=[f'Fix step {idx} params to match tiki.{m}{sig} and retry.'],
                            cause=exc,
                        ) from exc
                    except Exception as exc:
                        rolled_back = self._restore_session_rollback(rollback_snap) if rollback_on_error else False
                        rollback_snap = None
                        if isinstance(exc, err_mod.TikiAgentError):
                            exc.structured.current_state.update({
                                'failed_step_index': idx,
                                'failed_method': m,
                                'completed_steps': completed_calls,
                                'rolled_back': rolled_back,
                            })
                            raise
                        raise err_mod.TikiAgentError(
                            err_mod.classify_exception(exc).code,
                            f'Pipeline step {idx} (tiki.{m}) failed: {exc}',
                            current_state={
                                'failed_step_index': idx,
                                'failed_method': m,
                                'completed_steps': completed_calls,
                                'rolled_back': rolled_back,
                            },
                            corrective_actions=['Inspect the failed step parameters and current window state before retrying.'],
                            cause=exc,
                        ) from exc
                    if cur_v is not None:
                        for ly in cur_v.layers:
                            if id(ly) not in pre_ids:
                                created_layers.append((cur_v, ly))
                    completed_calls.append(call_line)
                    ret_summary = getattr(ret, 'name', None) or getattr(ret, 'title', None)
                    if ret_summary is None and isinstance(ret, (int, float, bool, str, list, dict)):
                        ret_summary = ret
                    step_results.append(_json_safe(ret_summary))

                # Optional workspace hygiene: drop intermediate layers and/or rename/replace final output
                final_layer_name = None
                if created_layers:
                    final_v, final_ly = created_layers[-1]
                    if not keep_intermediates and len(created_layers) > 1:
                        for v_i, ly_i in created_layers[:-1]:
                            if ly_i is not final_ly and ly_i in v_i.layers:
                                v_i.layers.remove(ly_i)
                    if output_name and final_ly in final_v.layers:
                        want_name = str(output_name).strip()
                        if replace_output and want_name in final_v.layers and final_v.layers[want_name] is not final_ly:
                            existing_ly = final_v.layers[want_name]
                            if type(existing_ly) is type(final_ly):
                                existing_ly.data = np.array(final_ly.data, copy=True)
                                existing_ly.metadata = copy.deepcopy(dict(final_ly.metadata or {}))
                                final_v.layers.remove(final_ly)
                                final_ly = existing_ly
                            else:
                                final_v.layers.remove(existing_ly)
                                final_ly.name = want_name
                        else:
                            final_ly.name = want_name
                    final_layer_name = final_ly.name
                    if step_results:
                        step_results[-1] = final_layer_name
            finally:
                if rec_win is not None:
                    rec_win.paused = was_paused
                if rollback_snap is not None:
                    self._cleanup_checkpoint_entry({'layers': rollback_snap.get('layers', [])})

            QApplication.processEvents()
            after = self._capture_state_marker()
            diff = self._diff_state_markers(before, after)

            recorded = False
            if record:
                rec = self.app.show_macro_recorder()
                if not rec.paused:
                    block_lines: list[str] = []
                    distinct_step_wins = {item[2] for item in normalized if item[2] is not None}
                    last_win = None
                    for _m, _kw, step_win, step_comment, call_line in normalized:
                        if step_comment:
                            block_lines.append(f'# {step_comment}')
                        if len(distinct_step_wins) > 1 and step_win is not None and step_win != last_win:
                            block_lines.append(f'tiki.activate({step_win!r})')
                            last_win = step_win
                        block_lines.append(call_line)
                    rec.record_block('\n'.join(block_lines), comment=comment)
                    recorded = True
            if not recorded and _diff_has_changes(diff):
                after_hashes = after.get('layer_hashes') or {}
                self._unrecorded_mutations.append({
                    'timestamp': time.strftime('%H:%M:%S'),
                    'kind': 'action',
                    'call': summary_desc[:120],
                    'reason': 'record=False' if not record else 'recorder_paused',
                    'layers_added': list(diff.get('layers_added') or []),
                    'layers_modified': list(diff.get('layers_modified') or []),
                    'added_hashes': {n: after_hashes[n] for n in diff.get('layers_added') or [] if n in after_hashes},
                    'rois_delta': int(diff.get('rois_delta') or 0),
                    'results_rows_delta': int(diff.get('results_rows_delta') or 0),
                })

            active = self.app.windows.active
            active_layer, active_revision = self._active_layer_revision(active)
            return {
                'ok': True,
                'method': 'pipeline',
                'steps_executed': len(completed_calls),
                'calls': completed_calls,
                'results': step_results,
                'recorded': recorded,
                'diff': diff,
                'active_window': active.title if active is not None else None,
                'active_layer': active_layer,
                'active_revision': active_revision,
                'layers': after['layers'],
                'reproducibility': self._reproducibility_status(),
            }

        # Single-method mode
        if not method:
            raise err_mod.TikiAgentValueError(
                err_mod.INVALID_PARAMETER,
                'Either method or steps is required for tiki_action.',
                expected=list(SAFE_API_METHODS),
                actual=None,
            )
        method_name = str(method).strip()
        if method_name not in SAFE_API_METHODS:
            raise err_mod.TikiAgentValueError(
                err_mod.INVALID_PARAMETER,
                f'method {method_name!r} is not in SAFE_API_METHODS',
                expected=list(SAFE_API_METHODS),
                actual=method_name,
                corrective_actions=[f'Choose one of: {", ".join(SAFE_API_METHODS)}'],
            )
        kwargs = dict(params or {})
        args_repr = ', '.join(f'{k}={v!r}' for k, v in kwargs.items())
        call_line = f'tiki.{method_name}({args_repr})'
        self._require_permission('api', call_line)
        if method_name not in (
            'measure',
            'measure_rows',
            'activate',
            'summarize_annotation_intensities',
            'select_uncertain_objects',
            'highlight_objects',
        ):
            self._enforce_autonomy_gate(
                'consequential_action',
                call_line,
                approved_request_id=approved_request_id,
            )
        prev_active = self.app.windows.active
        self._prepare_target_window_and_revision(window=window, expected_revision=expected_revision)
        if method_name not in (
            'activate',
            'open',
            'summarize_annotation_intensities',
            'select_uncertain_objects',
            'highlight_objects',
            'export_annotations',
        ):
            self._ensure_auto_baseline(self.app.windows.active)

        before = self._capture_state_marker()
        api = MacroAPI(self.app)
        fn = getattr(api, method_name)
        rec_win = getattr(self.app, 'recorder_window', None)
        was_paused = getattr(rec_win, 'paused', False) if rec_win is not None else False
        if rec_win is not None:
            rec_win.paused = True
        try:
            try:
                ret = fn(**kwargs)
            except TypeError as exc:
                sig = inspect.signature(fn)
                valid_params = [p for p in sig.parameters if p != 'self']
                raise err_mod.TikiAgentError(
                    err_mod.INVALID_PARAMETER,
                    f'Invalid arguments for tiki.{method_name}: {exc}',
                    expected={'signature': f'tiki.{method_name}{sig}', 'valid_params': valid_params},
                    actual=list(kwargs.keys()),
                    corrective_actions=[f'Retry tiki_action(method={method_name!r}, params=...) matching signature tiki.{method_name}{sig}.'],
                    cause=exc,
                ) from exc
        finally:
            if rec_win is not None:
                rec_win.paused = was_paused
        QApplication.processEvents()
        after = self._capture_state_marker()
        diff = self._diff_state_markers(before, after)

        recorded = False
        if record:
            rec = self.app.show_macro_recorder()
            if not rec.paused:
                switched_window = (
                    window is not None
                    and prev_active is not None
                    and len(self.app.windows.viewers) > 1
                    and self.app.windows.active is not prev_active
                    and method_name != 'activate'
                )
                rec_block = f'tiki.activate({self.app.windows.active.title!r})\n{call_line}' if switched_window else call_line
                rec.record_block(rec_block, comment=comment)
                recorded = True
        if not recorded and (
            _diff_has_changes(diff)
            or method_name
            not in (
                'measure',
                'measure_rows',
                'activate',
                'summarize_annotation_intensities',
                'select_uncertain_objects',
                'highlight_objects',
                'export_annotations',
            )
        ):
            after_hashes = after.get('layer_hashes') or {}
            self._unrecorded_mutations.append({
                'timestamp': time.strftime('%H:%M:%S'),
                'kind': 'action',
                'call': call_line,
                'reason': 'record=False' if not record else 'recorder_paused',
                'layers_added': list(diff.get('layers_added') or []),
                'layers_modified': list(diff.get('layers_modified') or []),
                'added_hashes': {n: after_hashes[n] for n in diff.get('layers_added') or [] if n in after_hashes},
                'rois_delta': int(diff.get('rois_delta') or 0),
                'results_rows_delta': int(diff.get('results_rows_delta') or 0),
            })

        active = self.app.windows.active
        active_layer, active_revision = self._active_layer_revision(active)
        ret_summary = getattr(ret, 'name', None) or getattr(ret, 'title', None)
        if ret_summary is None and isinstance(ret, (int, float, bool, str, list, dict)):
            ret_summary = ret
        return {
            'ok': True,
            'method': method_name,
            'call': call_line,
            'result': _json_safe(ret_summary),
            'recorded': recorded,
            'diff': diff,
            'active_window': active.title if active is not None else None,
            'active_layer': active_layer,
            'active_revision': active_revision,
            'layers': after['layers'],
            'reproducibility': self._reproducibility_status(),
        }

    def _handle_exec(
        self,
        code: str,
        record: bool = True,
        comment: str | None = None,
        reset_namespace: bool = False,
        approved_request_id: str | None = None,
        window: str | int | None = None,
        expected_revision: int | None = None,
        rollback_on_error: bool = False,
    ) -> dict[str, Any]:
        from qtpy.QtWidgets import QApplication

        from . import macros

        if not isinstance(code, str) or not code.strip():
            raise ValueError('code must be a non-empty Python string')
        self._require_permission('exec', code)
        self._enforce_autonomy_gate('exec_code', 'tiki_exec', approved_request_id=approved_request_id)
        self._prepare_target_window_and_revision(window=window, expected_revision=expected_revision)
        self._ensure_auto_baseline(self.app.windows.active)
        if reset_namespace:
            self._namespace.clear()

        rollback_snap = (
            self._capture_session_rollback(self.app.windows.active) if rollback_on_error else None
        )
        before = self._capture_state_marker()
        ok, output, ns = macros.run_code(
            self.app,
            code,
            filename='<agent>',
            namespace=self._namespace,
            pause_recorder=True,
        )
        self._namespace = ns

        rolled_back = False
        if not ok and rollback_on_error and rollback_snap is not None:
            rolled_back = self._restore_session_rollback(rollback_snap)
            rollback_snap = None
        elif rollback_snap is not None:
            self._cleanup_checkpoint_entry({'layers': rollback_snap.get('layers', [])})
            rollback_snap = None

        recorded = False
        if ok and record:
            rec = self.app.show_macro_recorder()
            if not rec.paused:
                rec.record_block(code, comment=comment)
                recorded = True

        QApplication.processEvents()
        after = self._capture_state_marker()
        diff = self._diff_state_markers(before, after)
        active = self.app.windows.active
        active_layer, active_revision = self._active_layer_revision(active)
        if diff.get('layers_modified'):
            from . import metadata as meta_mod

            for v in self.app.windows.viewers:
                for ly in v.layers:
                    if ly.name in diff['layers_modified']:
                        meta_mod.bump_revision(ly)
        untracked = sorted(set(before.get('untracked_layers') or ()) | set(after.get('untracked_layers') or ()))
        if not recorded and untracked and not _diff_has_changes(diff):
            diff['untracked_layers'] = untracked
        if not recorded and _diff_has_changes(diff):
            self._verified_macro_hash = None
            if not ok:
                reason = 'exec_failed_after_mutation'
            elif diff.get('untracked_layers'):
                reason = 'untracked_large_or_lazy_layer'
            else:
                reason = 'record=False' if not record else 'recorder_paused'
            after_hashes = after.get('layer_hashes') or {}
            self._unrecorded_mutations.append({
                'timestamp': time.strftime('%H:%M:%S'),
                'kind': 'exec',
                'call': code.strip().splitlines()[0][:120],
                'reason': reason,
                'layers_added': list(diff.get('layers_added') or []),
                'layers_modified': list(diff.get('layers_modified') or []),
                'untracked_layers': list(diff.get('untracked_layers') or []),
                'added_hashes': {n: after_hashes[n] for n in diff.get('layers_added') or [] if n in after_hashes},
                'rois_delta': int(diff.get('rois_delta') or 0),
                'results_rows_delta': int(diff.get('results_rows_delta') or 0),
            })
        out_exec: dict[str, Any] = {
            'ok': ok,
            'output': output,
            'recorded': recorded,
            'rolled_back': rolled_back,
            'diff': diff,
            'active_window': active.title if active is not None else None,
            'active_layer': active_layer,
            'active_revision': active_revision,
            'windows': [v.title for v in self.app.windows.viewers],
            'layers': after['layers'],
            'reproducibility': self._reproducibility_status(),
        }
        if ok and recorded:
            from . import reproducibility as repro_mod

            unbound = repro_mod.find_unbound_names(self._current_macro_text())
            if unbound:
                out_exec['unbound_names'] = unbound
                out_exec['reproducibility_warning'] = (
                    f'Recorded macro references unrecorded session variable(s) {unbound}; '
                    'fresh replay will fail with NameError unless those definitions are included in the macro.'
                )
        return out_exec

    def _ensure_checkpoint_dir(self) -> Path:
        if self._checkpoint_dir is None:
            self._checkpoint_dir = tempfile.TemporaryDirectory(prefix='tiki-checkpoints-')
        return Path(self._checkpoint_dir.name)

    def _snapshot_viewer_layers(
        self,
        viewer,
        *,
        layer_names: list[str] | None = None,
        allow_disk_spill: bool = True,
        ram_budget_remaining: int | None = None,
    ) -> tuple[list[dict[str, Any]], int, int]:
        """Serialize a viewer's layers, spilling large Image/Labels arrays to temporary .npy files."""
        from napari.layers import Image, Labels, Points, Shapes

        from . import roi as roi_mod

        want = set(layer_names) if layer_names is not None else None
        saved_layers: list[dict[str, Any]] = []
        ram_bytes = 0
        disk_bytes = 0

        if want is not None:
            existing = {ly.name for ly in viewer.layers if ly.name not in roi_mod.PREVIEW_NAMES}
            missing = sorted(want - existing)
            if missing:
                raise KeyError(f'layer(s) not found in {viewer.title!r}: {missing}')

        for ly in viewer.layers:
            if ly.name in roi_mod.PREVIEW_NAMES:
                continue
            if want is not None and ly.name not in want:
                continue
            entry: dict[str, Any] = {
                'type': type(ly).__name__,
                'name': ly.name,
                'visible': bool(ly.visible),
                'opacity': float(ly.opacity),
                'blending': str(getattr(ly, 'blending', 'translucent')),
                'scale': tuple(float(s) for s in ly.scale),
                'translate': tuple(float(t) for t in ly.translate),
                'metadata': copy.deepcopy(dict(ly.metadata or {})),
            }
            units = getattr(ly, 'units', None)
            if units is not None:
                entry['units'] = tuple(str(u) for u in units)
            if isinstance(ly, (Image, Labels)):
                est = _estimate_array_bytes(ly.data)
                if _is_lazy_array(ly.data) and est > self._checkpoint_max_bytes:
                    raise MemoryError(
                        f'Checkpoint requires materializing a {_fmt_bytes(est)} lazy array (layer {ly.name!r}). '
                        f'Current checkpoint budget: {_fmt_bytes(self._checkpoint_max_bytes)}. '
                        'Checkpoint not created; source data was not computed.'
                    )
                spill_by_size = est > self._checkpoint_disk_spill_bytes
                spill_by_budget = (
                    ram_budget_remaining is not None and (ram_bytes + est) > ram_budget_remaining
                )
                if allow_disk_spill and (spill_by_size or spill_by_budget):
                    spill_dir = self._ensure_checkpoint_dir()
                    npy_path = spill_dir / f'cp_{secrets.token_hex(8)}.npy'
                    arr = np.asarray(ly.data)
                    np.save(npy_path, arr)
                    actual = int(arr.nbytes)
                    entry['storage'] = 'disk'
                    entry['disk_path'] = str(npy_path)
                    entry['bytes'] = actual
                    disk_bytes += actual
                else:
                    arr = np.array(ly.data, copy=True)
                    actual = int(arr.nbytes)
                    entry['storage'] = 'memory'
                    entry['data'] = arr
                    entry['bytes'] = actual
                    ram_bytes += actual
                if isinstance(ly, Image):
                    entry['contrast_limits'] = tuple(float(x) for x in ly.contrast_limits)
                    entry['colormap'] = getattr(ly.colormap, 'name', str(ly.colormap))
                    entry['rgb'] = bool(ly.rgb)
            elif isinstance(ly, (Shapes, Points)):
                entry['storage'] = 'memory'
                entry['data'] = copy.deepcopy(ly.data)
                entry['bytes'] = 0
                if isinstance(ly, Shapes):
                    entry['shape_type'] = list(ly.shape_type)
            saved_layers.append(entry)
        return saved_layers, ram_bytes, disk_bytes

    def _restore_viewer_layers(
        self,
        viewer,
        entries: list[dict[str, Any]],
        *,
        partial: bool = False,
    ) -> None:
        from . import roi as roi_mod

        entries_by_name = {entry['name']: entry for entry in entries}

        # Remove only layers that are absent from the snapshot or whose immutable kind/rgb changed.
        # Updating matching layers in place avoids VisPy cross-context GLIR shader thrashing when
        # multiple napari viewer windows are open simultaneously.
        for ly in list(viewer.layers):
            if ly.name in roi_mod.PREVIEW_NAMES:
                continue
            target = entries_by_name.get(ly.name)
            if target is None:
                if not partial:
                    viewer.layers.remove(ly)
                continue
            if type(ly).__name__ != target['type']:
                viewer.layers.remove(ly)
                continue
            if target['type'] == 'Image' and bool(getattr(ly, 'rgb', False)) != bool(target.get('rgb', False)):
                viewer.layers.remove(ly)
                continue
            if target['type'] == 'Shapes':
                # Recreate Shapes only if data or shape types actually changed
                same_types = list(getattr(ly, 'shape_type', [])) == list(target.get('shape_type', []))
                same_len = len(ly.data) == len(target['data'])
                same_data = same_types and same_len and all(
                    np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(ly.data, target['data'])
                )
                if not same_data:
                    viewer.layers.remove(ly)

        existing_by_name = {
            ly.name: ly for ly in viewer.layers if ly.name not in roi_mod.PREVIEW_NAMES
        }

        for entry in entries:
            kind = entry['type']
            common = {
                'name': entry['name'],
                'visible': entry['visible'],
                'opacity': entry['opacity'],
                'scale': entry['scale'],
                'translate': entry['translate'],
                'metadata': copy.deepcopy(entry['metadata']),
            }
            if 'blending' in entry:
                common['blending'] = entry['blending']
            if entry.get('units') is not None:
                common['units'] = entry['units']

            existing = existing_by_name.get(entry['name'])
            if existing is not None and type(existing).__name__ == kind:
                if kind in ('Image', 'Labels'):
                    if entry.get('storage') == 'disk':
                        arr = np.load(entry['disk_path'], allow_pickle=False)
                    else:
                        arr = np.array(entry['data'], copy=True)
                    cur_data = existing.data
                    unchanged = (
                        not _is_lazy_array(cur_data)
                        and hasattr(cur_data, 'shape')
                        and cur_data.shape == arr.shape
                        and cur_data.dtype == arr.dtype
                        and cur_data.size <= 16_000_000
                        and np.array_equal(cur_data, arr)
                    )
                    if not unchanged:
                        existing.data = arr
                    if kind == 'Image':
                        cur_cl = tuple(float(x) for x in existing.contrast_limits)
                        want_cl = tuple(float(x) for x in entry['contrast_limits'])
                        if cur_cl != want_cl:
                            existing.contrast_limits = want_cl
                        cur_cm = getattr(existing.colormap, 'name', str(existing.colormap))
                        if cur_cm != entry['colormap']:
                            existing.colormap = entry['colormap']
                elif kind == 'Points':
                    want_pts = np.asarray(entry['data'])
                    if not np.array_equal(np.asarray(existing.data), want_pts):
                        existing.data = copy.deepcopy(entry['data'])

                if bool(existing.visible) != bool(entry['visible']):
                    existing.visible = bool(entry['visible'])
                if float(existing.opacity) != float(entry['opacity']):
                    existing.opacity = float(entry['opacity'])
                if tuple(float(s) for s in existing.scale) != tuple(float(s) for s in entry['scale']):
                    existing.scale = entry['scale']
                if tuple(float(t) for t in existing.translate) != tuple(float(t) for t in entry['translate']):
                    existing.translate = entry['translate']
                if 'blending' in entry and str(getattr(existing, 'blending', '')) != str(entry['blending']):
                    existing.blending = entry['blending']
                if entry.get('units') is not None:
                    try:
                        if tuple(str(u) for u in (getattr(existing, 'units', None) or ())) != tuple(entry['units']):
                            existing.units = entry['units']
                    except Exception:
                        pass
                existing.metadata = copy.deepcopy(entry['metadata'])
                continue

            if kind in ('Image', 'Labels'):
                if entry.get('storage') == 'disk':
                    arr = np.load(entry['disk_path'], allow_pickle=False)
                else:
                    arr = np.array(entry['data'], copy=True)
                if kind == 'Image':
                    viewer.add_image(
                        arr,
                        contrast_limits=entry['contrast_limits'],
                        colormap=entry['colormap'],
                        rgb=entry['rgb'],
                        **common,
                    )
                else:
                    viewer.add_labels(arr, **common)
            elif kind == 'Points':
                viewer.add_points(copy.deepcopy(entry['data']), **common)
            elif kind == 'Shapes':
                viewer.add_shapes(
                    copy.deepcopy(entry['data']),
                    shape_type=entry.get('shape_type', 'polygon'),
                    **common,
                )

        if not partial:
            # Restore original layer stacking order if it diverged
            desired = [entry['name'] for entry in entries]
            current = [ly.name for ly in viewer.layers if ly.name not in roi_mod.PREVIEW_NAMES]
            if current != desired:
                for target_pos, name in enumerate(desired):
                    non_preview = [ly.name for ly in viewer.layers if ly.name not in roi_mod.PREVIEW_NAMES]
                    if name not in non_preview:
                        continue
                    cur_names = [ly.name for ly in viewer.layers]
                    src_idx = cur_names.index(name)
                    # Map target_pos among non-preview layers to full viewer.layers index
                    non_prev_indices = [i for i, ly in enumerate(viewer.layers) if ly.name not in roi_mod.PREVIEW_NAMES]
                    if target_pos < len(non_prev_indices):
                        dst_idx = non_prev_indices[target_pos]
                        if src_idx != dst_idx:
                            viewer.layers.move(src_idx, dst_idx)

    def _handle_macro(
        self,
        action: str = 'get',
        code: str | None = None,
        path: str | None = None,
        run: bool = False,
        restore: bool = True,
        branch_name: str | None = None,
        checkpoint_name: str | None = None,
        description: str = '',
        seeds: dict[str, int] | None = None,
        parameters: dict[str, Any] | None = None,
        apply: bool = False,
        run_replay: bool = False,
        preserve_windows: bool | None = None,
        input_dir: str | None = None,
        output_dir: str | None = None,
        pattern: str = '*',
        recursive: bool = False,
        auto_save: bool = False,
        approved_request_id: str | None = None,
        allow_manual_caveat: bool = False,
    ) -> dict[str, Any]:
        from qtpy.QtWidgets import QApplication

        from . import macros

        action = str(action).lower()
        if action in (
            'manifest',
            'draft_methods',
            'manual_interventions',
            'export_python',
            'export_bundle',
            'distill',
            'replay',
            'batch_run',
            'branches',
            'create_branch',
            'switch_branch',
        ):
            return self._handle_workflow(
                action=action,
                code=code,
                path=path,
                branch_name=branch_name,
                checkpoint_name=checkpoint_name,
                description=description,
                seeds=seeds,
                parameters=parameters,
                apply=apply,
                run_replay=run_replay,
                preserve_windows=preserve_windows,
                input_dir=input_dir,
                output_dir=output_dir,
                pattern=pattern,
                recursive=recursive,
                auto_save=auto_save,
                approved_request_id=approved_request_id,
                allow_manual_caveat=allow_manual_caveat,
            )
        if action == 'get':
            rec = self.app.recorder_window
            return {
                'open': rec is not None and rec.isVisible(),
                'paused': bool(rec.paused) if rec is not None else False,
                'code': rec.code() if rec is not None else macros.MacroRecorderWindow.HEADER,
                'reproducibility': self._reproducibility_status(),
            }
        if action == 'verify':
            rec = self.app.recorder_window
            text = code if code is not None else (rec.code() if rec is not None else '')
            if not text.strip():
                return {'valid': False, 'syntax_ok': False, 'error': 'macro is empty', 'unknown_tiki_attrs': []}
            try:
                tree = ast.parse(text, filename='<macro-verify>')
            except SyntaxError as exc:
                return {
                    'valid': False,
                    'syntax_ok': False,
                    'error': f'SyntaxError at line {exc.lineno}: {exc.msg}',
                    'unknown_tiki_attrs': [],
                }
            known_attrs = {name for name in dir(macros.MacroAPI) if not name.startswith('_')}
            unknown: list[str] = []
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == 'tiki'
                    and node.attr not in known_attrs
                ):
                    if node.attr not in unknown:
                        unknown.append(node.attr)
            from . import reproducibility as repro_mod

            unbound = repro_mod.find_unbound_names(text)
            res: dict[str, Any] = {
                'valid': len(unknown) == 0 and len(unbound) == 0,
                'syntax_ok': True,
                'unknown_tiki_attrs': unknown,
                'unbound_names': unbound,
                'lines': len(text.splitlines()),
                'ran': False,
            }
            if run:
                self._require_permission('exec', text)
                before = self._capture_state_marker()
                # Snapshot live session so fresh-namespace verification can restore it cleanly.
                snap_viewers: list[tuple[Any, list[dict[str, Any]]]] = []
                orig_viewers = list(self.app.windows.viewers)
                orig_active = self.app.windows.active
                orig_rois = (
                    copy.deepcopy(list(self.app.roi_manager.rois))
                    if self.app.roi_manager is not None
                    else []
                )
                orig_results = copy.deepcopy(list(self.app.results.rows))
                orig_results_units = dict(self.app.results.column_units)
                if restore:
                    for v in orig_viewers:
                        layers_snap, _, _ = self._snapshot_viewer_layers(
                            v,
                            allow_disk_spill=True,
                            ram_budget_remaining=self._checkpoint_max_bytes,
                        )
                        snap_viewers.append((v, layers_snap))
                try:
                    ok, output, _ = macros.run_code(
                        self.app,
                        text,
                        filename='<macro-verify>',
                        namespace={},
                        pause_recorder=True,
                    )
                    QApplication.processEvents()
                    after = self._capture_state_marker()
                finally:
                    if restore:
                        orig_set = set(orig_viewers)
                        for v in list(self.app.windows.viewers):
                            if v not in orig_set:
                                try:
                                    v.close()
                                except Exception:
                                    pass
                        for v, layers_snap in snap_viewers:
                            if v in self.app.windows.viewers:
                                self._restore_viewer_layers(v, layers_snap, partial=False)
                                self.app.reapply_tool(v)
                            self._cleanup_checkpoint_entry({'layers': layers_snap})
                        if self.app.roi_manager is not None:
                            self.app.roi_manager.clear()
                            if orig_rois:
                                self.app.roi_manager.add(copy.deepcopy(orig_rois))
                        self.app.results.clear()
                        if orig_results:
                            self.app.results.add_rows(copy.deepcopy(orig_results))
                        if orig_results_units:
                            self.app.results.set_units(dict(orig_results_units), replace=True)
                        if orig_active is not None and orig_active in self.app.windows.viewers:
                            self.app.windows.activate(orig_active)
                        QApplication.processEvents()
                res['ran'] = True
                res['ok'] = ok
                res['output'] = output
                res['diff'] = self._diff_state_markers(before, after)
                res['valid'] = bool(ok and len(unknown) == 0)
                res['execution_mode'] = 'fresh_namespace_restored' if restore else 'fresh_namespace_live'
                res['restored'] = bool(restore)
                res['note'] = (
                    'Executed in a fresh Python namespace against the live TIKI session'
                    + (' and restored windows, layers, ROIs, and Results afterward.' if restore else '.')
                    + ' Filesystem side effects (such as save_tiff) are not sandboxed.'
                )
                if res['valid']:
                    verified_hash = self._macro_hash(text)
                    reproduced = _verify_accounts_for_unrecorded(
                        self._unrecorded_mutations,
                        res['diff'],
                        after.get('layer_hashes') or {},
                    )
                    if reproduced:
                        self._verified_macro_hash = verified_hash
                        if verified_hash == self._macro_hash(self._current_macro_text()):
                            self._unrecorded_mutations.clear()
                    else:
                        res['note'] += (
                            ' Warning: macro did not reproduce existing unrecorded mutations, so '
                            'provenance warnings were not cleared.'
                        )
                res['reproducibility'] = self._reproducibility_status()
            return res

        self._require_not_paused(f'macro({action})')
        if action in ('append', 'replace', 'clear', 'save'):
            self._require_permission('api', f'macro.{action}({path or ""})')
        if action == 'append':
            if not code:
                raise ValueError('code is required for macro action="append"')
            rec = self.app.show_macro_recorder()
            rec.record_block(code)
            return {'code': rec.code()}
        if action == 'replace':
            rec = self.app.show_macro_recorder()
            rec.set_code(code or macros.MacroRecorderWindow.HEADER)
            return {'code': rec.code()}
        if action == 'clear':
            rec = self.app.recorder_window
            if rec is not None:
                rec.clear()
                return {'code': rec.code()}
            return {'code': macros.MacroRecorderWindow.HEADER}
        if action == 'open_editor':
            rec = self.app.recorder_window
            text = code if code is not None else (rec.code() if rec is not None else macros.MacroRecorderWindow.HEADER)
            editor = macros.MacroEditor(self.app)
            editor._load_text(text, None)
            self.app.keep_window(editor)
            focus_mod.show_window(editor, raise_window=True)
            return {'opened': True, 'lines': len(text.splitlines())}
        if action == 'save':
            rec = self.app.recorder_window
            text = code if code is not None else (rec.code() if rec is not None else '')
            if not text.strip():
                raise ValueError('nothing to save (macro is empty)')
            if path:
                target = Path(path).expanduser()
                if not target.is_absolute():
                    macros.MACROS_DIR.mkdir(parents=True, exist_ok=True)
                    target = macros.MACROS_DIR / target
            else:
                macros.MACROS_DIR.mkdir(parents=True, exist_ok=True)
                target = macros.MACROS_DIR / 'agent_macro.py'
            if target.suffix != '.py':
                target = target.with_suffix('.py')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding='utf-8')
            self.app.status(f'Saved macro {target}')
            return {'path': str(target), 'lines': len(text.splitlines())}
        raise ValueError(f'unknown macro action {action!r}')

    def _handle_results(self, action: str = 'get') -> dict[str, Any]:
        res = self.app.results
        if action == 'clear':
            self._require_not_paused('results(clear)')
            self._require_permission('api', 'results.clear()')
            res.clear()
            return {'cleared': True, 'row_count': 0}
        if action != 'get':
            raise ValueError(f'unknown results action {action!r}')
        summary_cols, summary_rows = res.summary_rows() if res.rows else ([], [])
        return {
            'columns': list(res.columns),
            'units': dict(res.column_units),
            'row_count': len(res.rows),
            'rows': list(res.rows),
            'summary_columns': summary_cols,
            'summary': summary_rows,
        }

    def _handle_undo(self) -> dict[str, Any]:
        from .app import TikiError

        self._require_not_paused('undo')
        self._require_permission('api', 'undo()')
        try:
            self.app.undo()
            return {'undone': True, 'status': self.app.status_label.text()}
        except TikiError as exc:
            return {'undone': False, 'error': str(exc)}

    def _handle_checkpoint(
        self,
        action: str = 'list',
        name: str | None = None,
        window: str | int | None = None,
        layers: list[str] | None = None,
    ) -> dict[str, Any]:
        """Save/restore named snapshots of layers, ROIs, and Results for branch-and-compare."""
        from qtpy.QtWidgets import QApplication

        from .macros import MacroAPI

        act = str(action).lower()
        if act == 'list':
            return {
                'checkpoints': [
                    {
                        'name': k,
                        'window': v['window'],
                        'layers': [ly['name'] for ly in v['layers']],
                        'partial': bool(v.get('partial', False)),
                        'ram_bytes': int(v.get('ram_bytes', 0)),
                        'disk_bytes': int(v.get('disk_bytes', 0)),
                        'roi_count': len(v['rois']),
                        'results_rows': len(v['results_rows']),
                    }
                    for k, v in self._checkpoints.items()
                ],
                'budget': self.checkpoint_usage(),
            }

        if not name or not str(name).strip():
            raise ValueError(f'name is required for checkpoint action={act!r}')
        key = str(name).strip()

        if act == 'delete':
            old = self._checkpoints.pop(key, None)
            if old is not None:
                self._cleanup_checkpoint_entry(old)
            return {'deleted': old is not None, 'name': key, 'budget': self.checkpoint_usage()}

        if act == 'save':
            api = MacroAPI(self.app)
            viewer = api.viewer(window)
            layer_filter = [str(n) for n in layers] if layers is not None else None

            # Estimate bytes before allocating copies so we can evict or spill cleanly.
            existing_cp = self._checkpoints.get(key)
            existing_ram = int(existing_cp.get('ram_bytes', 0)) if existing_cp else 0
            used_ram = sum(int(cp.get('ram_bytes', 0)) for cp in self._checkpoints.values()) - existing_ram
            ram_budget_remaining = max(0, self._checkpoint_max_bytes - used_ram)

            saved_layers, ram_bytes, disk_bytes = self._snapshot_viewer_layers(
                viewer,
                layer_names=layer_filter,
                allow_disk_spill=True,
                ram_budget_remaining=ram_budget_remaining,
            )

            rois = (
                copy.deepcopy(list(self.app.roi_manager.rois))
                if self.app.roi_manager is not None
                else []
            )
            results_rows = copy.deepcopy(list(self.app.results.rows))
            results_units = dict(self.app.results.column_units)

            if existing_cp is not None:
                self._cleanup_checkpoint_entry(self._checkpoints.pop(key))
            # Make room for the new checkpoint under count and RAM budgets
            while len(self._checkpoints) >= self._checkpoint_max_count:
                oldest = next(iter(self._checkpoints))
                self._cleanup_checkpoint_entry(self._checkpoints.pop(oldest))
            self._evict_checkpoints(reserve_ram_bytes=ram_bytes)

            self._checkpoints[key] = {
                'window': viewer.title,
                'layers': saved_layers,
                'partial': layer_filter is not None,
                'ram_bytes': ram_bytes,
                'disk_bytes': disk_bytes,
                'rois': rois,
                'results_rows': results_rows,
                'results_units': results_units,
            }
            storage = (
                'disk' if disk_bytes > 0 and ram_bytes == 0
                else ('mixed' if disk_bytes > 0 and ram_bytes > 0 else 'memory')
            )
            return {
                'saved': True,
                'name': key,
                'window': viewer.title,
                'layers': [ly['name'] for ly in saved_layers],
                'partial': layer_filter is not None,
                'storage': storage,
                'ram_bytes': ram_bytes,
                'disk_bytes': disk_bytes,
                'roi_count': len(rois),
                'results_rows': len(results_rows),
                'budget': self.checkpoint_usage(),
            }

        if act == 'restore':
            self._require_permission('api', f'checkpoint.restore({key!r})')
            cp = self._checkpoints.get(key)
            if cp is None:
                raise KeyError(f'no checkpoint named {key!r}; available: {sorted(self._checkpoints)}')
            api = MacroAPI(self.app)
            viewer = api.viewer(window if window is not None else cp['window'])
            self._restore_viewer_layers(viewer, cp['layers'], partial=bool(cp.get('partial', False)))
            if not cp.get('partial', False):
                if self.app.roi_manager is not None:
                    self.app.roi_manager.clear()
                    if cp['rois']:
                        self.app.roi_manager.add(copy.deepcopy(cp['rois']))
                self.app.results.clear()
                if cp['results_rows']:
                    self.app.results.add_rows(copy.deepcopy(cp['results_rows']))
                if cp.get('results_units'):
                    self.app.results.set_units(dict(cp['results_units']), replace=True)
            self.app.reapply_tool(viewer)
            QApplication.processEvents()
            return {
                'restored': True,
                'name': key,
                'window': viewer.title,
                'layers': [ly['name'] for ly in cp['layers']],
                'partial': bool(cp.get('partial', False)),
                'roi_count': len(cp['rois']),
                'results_rows': len(cp['results_rows']),
            }

        raise ValueError(f'unknown checkpoint action {action!r}; expected save, restore, list, or delete')

    def _handle_compare(
        self,
        layer_a: str | int,
        layer_b: str | int,
        window: str | int | None = None,
        include_instance_metrics: bool = True,
        reference_is_ground_truth: bool = False,
    ) -> dict[str, Any]:
        """Quantitatively compare two Labels layers or two Image layers in a window."""
        from napari.layers import Image, Labels

        from . import explore as explore_mod
        from . import roi as roi_mod
        from .macros import MacroAPI

        api = MacroAPI(self.app)
        viewer = api.viewer(window)
        vis_layers = [ly for ly in viewer.layers if ly.name not in roi_mod.PREVIEW_NAMES]

        def _resolve(ref):
            if isinstance(ref, int):
                return vis_layers[ref]
            for ly in vis_layers:
                if ly.name == ref:
                    return ly
            raise KeyError(f'no layer named {ref!r}; layers: {[ly.name for ly in vis_layers]}')

        la, lb = _resolve(layer_a), _resolve(layer_b)
        a = _extract_layer_2d_plane(la, viewer)
        b = _extract_layer_2d_plane(lb, viewer)
        if a.shape != b.shape:
            raise ValueError(f'layer shapes differ: {la.name} {a.shape} vs {lb.name} {b.shape}')

        if isinstance(la, Labels) and isinstance(lb, Labels):
            def _label_summary(arr: np.ndarray) -> dict[str, Any]:
                vals, counts = np.unique(arr, return_counts=True)
                fg = vals > 0
                counts = counts[fg]
                if counts.size == 0:
                    return {'num_labels': 0, 'fg_pixels': 0, 'area_min': 0, 'area_median': 0.0, 'area_mean': 0.0, 'area_max': 0}
                return {
                    'num_labels': int(counts.size),
                    'fg_pixels': int(counts.sum()),
                    'area_min': int(counts.min()),
                    'area_median': float(np.median(counts)),
                    'area_mean': float(np.mean(counts)),
                    'area_max': int(counts.max()),
                }

            ma, mb = a > 0, b > 0
            inter = int(np.count_nonzero(ma & mb))
            union = int(np.count_nonzero(ma | mb))
            fg_sum = int(np.count_nonzero(ma)) + int(np.count_nonzero(mb))
            out: dict[str, Any] = {
                'kind': 'labels',
                'layer_a': la.name,
                'layer_b': lb.name,
                'stats_a': _label_summary(a),
                'stats_b': _label_summary(b),
                'foreground_iou': float(inter / union) if union > 0 else 1.0,
                'foreground_dice': float(2.0 * inter / fg_sum) if fg_sum > 0 else 1.0,
                'pixel_agreement': float(np.mean(ma == mb)),
                'metric_kind': 'ground_truth' if reference_is_ground_truth else 'inter_layer_agreement_not_ground_truth',
            }
            if not reference_is_ground_truth:
                out['accuracy_note'] = (
                    'Agreement between two segmentation layers measures inter-method consistency only '
                    'and does NOT establish biological ground-truth accuracy.'
                )
            if include_instance_metrics:
                out['instance_metrics'] = explore_mod.evaluate_segmentation(a, reference=b)
                if not reference_is_ground_truth:
                    out['instance_metrics']['metric_kind'] = 'inter_layer_agreement_not_ground_truth'
            return out

        if isinstance(la, Image) and isinstance(lb, Image):
            fa = a.astype(np.float64)
            fb = b.astype(np.float64)
            diff = fa - fb
            sa, sb = float(np.std(fa)), float(np.std(fb))
            corr = float(np.corrcoef(fa.ravel(), fb.ravel())[0, 1]) if (sa > 0 and sb > 0) else 1.0
            return {
                'kind': 'image',
                'layer_a': la.name,
                'layer_b': lb.name,
                'mae': float(np.mean(np.abs(diff))),
                'rmse': float(np.sqrt(np.mean(diff ** 2))),
                'max_abs_diff': float(np.max(np.abs(diff))),
                'pearson_r': corr,
            }

        raise TypeError(f'cannot compare {type(la).__name__} with {type(lb).__name__}')

    def _handle_ask_user(
        self,
        message: str,
        choices: list[str] | None = None,
    ) -> dict[str, Any]:
        """Interactive handoff: ask the user a question or invite them to annotate in TIKI."""
        if not isinstance(message, str) or not message.strip():
            raise ValueError('message must be a non-empty string')
        if self._ask_user is None:
            raise RuntimeError('interactive ask_user is not available in this TIKI session')
        reply = self._ask_user(self.connected_client or 'Agent', message.strip(), list(choices) if choices else None)
        active = self.app.windows.active
        rois = len(self.app.roi_manager.rois) if self.app.roi_manager is not None else 0
        return {
            'response': reply,
            'active_window': active.title if active is not None else None,
            'roi_count': rois,
            'layers': [ly.name for ly in active.layers] if active is not None else [],
        }

    def _handle_activity(
        self,
        action: str = 'get',
        limit: int = 50,
        include_ledger: bool = False,
    ) -> dict[str, Any]:
        act = str(action).lower()
        if act == 'clear':
            # Only clears the visible activity buffer; the session ledger remains immutable.
            self._activity.clear()
            return {
                'cleared': True,
                'count': 0,
                'ledger_count': len(self._ledger),
                'reproducibility': self._reproducibility_status(),
            }
        if act != 'get':
            raise ValueError(f'unknown activity action {action!r}')
        n = max(1, int(limit))
        entries = list(self._activity)[-n:]
        res: dict[str, Any] = {
            'count': len(self._activity),
            'ledger_count': len(self._ledger),
            'entries': entries,
            'reproducibility': self._reproducibility_status(),
        }
        if include_ledger:
            res['ledger'] = self._ledger.events[-n:]
            res['ledger_path'] = str(self._ledger.path)
            res['unrecorded_mutations'] = list(self._unrecorded_mutations)
        return res


# ------------------------------------------------------------------ client


def _not_running_error(target: str) -> BridgeNotRunningError:
    return BridgeNotRunningError(
        f'No running TIKI Agent Bridge found on {target!r}. '
        'Enable Plugins > Agent Bridge in TIKI, or launch with `tiki --agent-bridge`.'
    )


def _discover_unix_sockets(target: str, explicit: bool) -> list[Path]:
    """Return candidate user-owned Unix socket paths to try connecting to."""
    dirs: list[Path] = [Path(tempfile.gettempdir())]
    slash_tmp = Path('/tmp')
    if slash_tmp.exists() and slash_tmp.resolve() != dirs[0].resolve():
        dirs.append(slash_tmp)

    candidates: list[Path] = []
    seen: set[Path] = set()
    for d in dirs:
        primary = d / target
        if primary.exists() and primary not in seen:
            candidates.append(primary)
            seen.add(primary)
    if not explicit and hasattr(os, 'getuid'):
        prefix = f'tiki-agent-{os.getuid()}-'
        others: list[Path] = []
        for d in dirs:
            for p in d.glob(f'{prefix}*'):
                if p not in seen:
                    others.append(p)
                    seen.add(p)
        others.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)
        candidates.extend(others)
    return candidates


def send_request(
    method: str,
    params: dict[str, Any] | None = None,
    *,
    name: str | None = None,
    timeout: float = 30.0,
    client: str | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    """Send a JSON-RPC request to a running TIKI Agent Bridge and return ``result``."""
    target = name or bridge_socket_name()

    def _build_payload(sock_name: str) -> bytes:
        tok = token if token is not None else _read_token_file(sock_name)
        body: dict[str, Any] = {'id': 1, 'method': method, 'params': params or {}}
        if client:
            body['client'] = str(client)
        if tok:
            body['token'] = tok
        return json.dumps(body).encode('utf-8') + b'\n'

    if os.name == 'posix' and hasattr(socket, 'AF_UNIX'):
        explicit = bool(name or os.environ.get('TIKI_BRIDGE_SOCKET'))
        candidates = _discover_unix_sockets(target, explicit=explicit)
        if not candidates:
            raise _not_running_error(target)
        raw = b''
        last_err: OSError | None = None
        for sock_path in candidates:
            connected = False
            try:
                if hasattr(os, 'getuid') and sock_path.stat().st_uid != os.getuid():
                    continue
                payload = _build_payload(sock_path.name)
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.settimeout(timeout)
                    s.connect(str(sock_path))
                    connected = True
                    s.sendall(payload)
                    chunks: list[bytes] = []
                    while True:
                        chunk = s.recv(65536)
                        if not chunk:
                            break
                        chunks.append(chunk)
                        if b'\n' in chunk:
                            break
                raw = b''.join(chunks).split(b'\n', 1)[0]
                last_err = None
                break
            except TimeoutError as exc:
                if connected:
                    raise BridgeError(
                        f'Timed out waiting for response from TIKI Agent Bridge on {target!r}'
                    ) from exc
                last_err = exc
                continue
            except OSError as exc:
                last_err = exc
                continue
        if last_err is not None or not raw:
            if last_err is not None:
                raise _not_running_error(target) from last_err
            raise BridgeError('TIKI Agent Bridge closed the connection without a response')
    else:
        from qtpy.QtNetwork import QLocalSocket

        payload = _build_payload(target)
        sock = QLocalSocket()
        sock.connectToServer(target)
        if not sock.waitForConnected(500):
            raise _not_running_error(target)
        sock.write(payload)
        sock.flush()
        sock.waitForBytesWritten(1000)
        buf = bytearray()
        ms = int(timeout * 1000)
        while b'\n' not in buf:
            if not sock.waitForReadyRead(ms):
                break
            buf.extend(bytes(sock.readAll()))
        sock.disconnectFromServer()
        raw = bytes(buf).split(b'\n', 1)[0]

    if not raw.strip():
        raise BridgeError('TIKI Agent Bridge closed the connection without a response')
    resp = json.loads(raw.decode('utf-8'))
    if not resp.get('ok'):
        raise BridgeError(
            resp.get('error', 'unknown bridge error'),
            structured=resp.get('error_detail'),
        )
    return resp.get('result', {})


# ------------------------------------------------------------------ CLI


def main(argv: list[str] | None = None) -> int:
    """Minimal CLI for talking to a running TIKI Agent Bridge: ``python -m tiki.bridge ...``."""
    import argparse

    parser = argparse.ArgumentParser(prog='tiki-bridge', description='Talk to a running TIKI Agent Bridge.')
    parser.add_argument('--socket', default=None, help='override bridge socket name')
    parser.add_argument('--client', default='CLI', help='client name shown in TIKI toolbar indicator')
    parser.add_argument('--timeout', type=float, default=60.0, help='RPC timeout in seconds')
    sub = parser.add_subparsers(dest='cmd', required=True)
    sub.add_parser('ping')
    st = sub.add_parser('state')
    st.add_argument('--commands', action='store_true')
    ex = sub.add_parser('exec')
    ex.add_argument('code', help='Python code to execute (or "-" for stdin)')
    ex.add_argument('--no-record', action='store_true')
    ex.add_argument('--comment', default=None)
    sn = sub.add_parser('snapshot')
    sn.add_argument('--window', default=None)
    sn.add_argument('--mode', choices=['canvas', 'contours', 'side_by_side', 'montage'], default='canvas')
    sn.add_argument('--max-size', type=int, default=1024)
    sn.add_argument('--out', default=None, help='save PNG to path')
    mc = sub.add_parser('macro')
    mc.add_argument('action', choices=['get', 'clear', 'open_editor', 'save', 'verify'], default='get', nargs='?')
    mc.add_argument('--path', default=None)
    mc.add_argument('--run', action='store_true', help='execute macro in fresh namespace when verifying')
    rs = sub.add_parser('results')
    rs.add_argument('action', choices=['get', 'clear'], default='get', nargs='?')
    sub.add_parser('undo')
    cp = sub.add_parser('compare')
    cp.add_argument('layer_a')
    cp.add_argument('layer_b')
    cp.add_argument('--window', default=None)
    act = sub.add_parser('activity')
    act.add_argument('action', choices=['get', 'clear'], default='get', nargs='?')

    args = parser.parse_args(argv)
    try:
        if args.cmd == 'ping':
            res = send_request('ping', name=args.socket, client=args.client, timeout=args.timeout)
        elif args.cmd == 'state':
            res = send_request(
                'state', {'include_commands': args.commands}, name=args.socket, client=args.client, timeout=args.timeout
            )
        elif args.cmd == 'exec':
            code = sys.stdin.read() if args.code == '-' else args.code
            res = send_request(
                'exec',
                {'code': code, 'record': not args.no_record, 'comment': args.comment},
                name=args.socket,
                client=args.client,
                timeout=args.timeout,
            )
        elif args.cmd == 'snapshot':
            res = send_request(
                'snapshot',
                {'window': args.window, 'mode': args.mode, 'max_size': args.max_size, 'save_path': args.out},
                name=args.socket,
                client=args.client,
                timeout=args.timeout,
            )
            if args.out:
                res = {k: v for k, v in res.items() if k != 'base64'}
        elif args.cmd == 'macro':
            res = send_request(
                'macro',
                {'action': args.action, 'path': args.path, 'run': args.run},
                name=args.socket,
                client=args.client,
                timeout=args.timeout,
            )
        elif args.cmd == 'results':
            res = send_request('results', {'action': args.action}, name=args.socket, client=args.client, timeout=args.timeout)
        elif args.cmd == 'undo':
            res = send_request('undo', name=args.socket, client=args.client, timeout=args.timeout)
        elif args.cmd == 'compare':
            res = send_request(
                'compare',
                {'layer_a': args.layer_a, 'layer_b': args.layer_b, 'window': args.window},
                name=args.socket,
                client=args.client,
                timeout=args.timeout,
            )
        elif args.cmd == 'activity':
            res = send_request('activity', {'action': args.action}, name=args.socket, client=args.client, timeout=args.timeout)
        else:
            return 2
    except BridgeError as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(res, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
