"""Live Agent Bridge: user-only local JSON-RPC server inside a running TIKI session.

Allows external agents (via ``tiki-mcp`` or CLI) to inspect open windows,
layers, metadata, ROIs, and Results, capture visual snapshots of the canvas,
execute Python against ``MacroAPI`` on the Qt main thread so changes appear
live in napari, and record clean steps into the Macro Recorder.
"""

from __future__ import annotations

import base64
import hmac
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


class BridgeError(RuntimeError):
    """Raised when the TIKI Agent Bridge returns an error."""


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
        img.save(buf, format='PNG', optimize=True)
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
        data = ly.data
        if data.ndim > 2:
            offset = len(step) - data.ndim
            idx = tuple(
                int(np.clip(step[offset + d] if 0 <= offset + d < len(step) else 0, 0, data.shape[d] - 1))
                for d in range(data.ndim - 2)
            )
            plane = np.asarray(data[idx])
        else:
            plane = np.asarray(data)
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


# ------------------------------------------------------------------ server


class AgentBridge:
    """User-only local JSON-RPC server attached to a running :class:`Tiki` app."""

    ACTIVE_TIMEOUT_S = 60.0

    def __init__(
        self,
        app,
        name: str | None = None,
        on_status_change=None,
        *,
        allow_exec: bool = False,
        confirm_exec=None,
    ):
        self.app = app
        self.socket_name = name or bridge_socket_name()
        self._on_status_change = on_status_change
        self.allow_exec = bool(allow_exec)
        self._confirm_exec = confirm_exec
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
            return {'id': req_id, 'ok': False, 'error': f'{type(exc).__name__}: {exc}'}

    # -- RPC handlers (called on Qt main thread) ------------------------------

    def handle(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Dispatch a single RPC method synchronously on the Qt main thread."""
        params = params or {}
        handlers = {
            'ping': self._handle_ping,
            'state': self._handle_state,
            'snapshot': self._handle_snapshot,
            'exec': self._handle_exec,
            'macro': self._handle_macro,
            'results': self._handle_results,
            'undo': self._handle_undo,
        }
        fn = handlers.get(method)
        if fn is None:
            raise ValueError(f'unknown method {method!r}; available: {sorted(handlers)}')
        return fn(**params)

    def _handle_ping(self) -> dict[str, Any]:
        from . import updates

        active = self.app.windows.active
        return {
            'version': updates.current_version(),
            'pid': os.getpid(),
            'socket': self.socket_name,
            'allow_exec': self.allow_exec,
            'active_window': active.title if active is not None else None,
            'windows': [v.title for v in self.app.windows.viewers],
        }

    def _layer_info(self, layer) -> dict[str, Any]:
        from napari.layers import Image, Labels, Points, Shapes

        from . import axes as axes_mod

        info: dict[str, Any] = {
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
            src = (layer.metadata or {}).get('source')
            if src:
                info['source'] = str(src)
        elif isinstance(layer, Labels):
            if hasattr(data, 'size') and data.size <= 4_000_000:
                uniq = np.unique(np.asarray(data))
                info['num_labels'] = int(np.count_nonzero(uniq))
            elif hasattr(data, 'shape'):
                info['num_labels'] = None
        elif isinstance(layer, (Shapes, Points)):
            info['count'] = len(data) if data is not None else 0
        return info

    def _handle_state(self, include_commands: bool = False) -> dict[str, Any]:
        from . import macros
        from . import roi as roi_mod

        active = self.app.windows.active
        windows = []
        for viewer in self.app.windows.viewers:
            layers = [
                self._layer_info(ly)
                for ly in viewer.layers
                if ly.name not in roi_mod.PREVIEW_NAMES
            ]
            windows.append({
                'title': viewer.title,
                'active': viewer is active,
                'ndisplay': int(viewer.dims.ndisplay),
                'current_step': [int(s) for s in viewer.dims.current_step],
                'axis_labels': [str(a) for a in viewer.dims.axis_labels],
                'layers': layers,
            })

        rois = []
        if self.app.roi_manager is not None:
            for i, r in enumerate(self.app.roi_manager.rois):
                rois.append({
                    'index': i,
                    'name': r.name,
                    'kind': r.kind,
                    'n_points': int(len(r.yx)),
                })

        res = self.app.results
        rec = self.app.recorder_window
        state: dict[str, Any] = {
            'active_window': active.title if active is not None else None,
            'allow_exec': self.allow_exec,
            'windows': windows,
            'rois': rois,
            'results': {
                'columns': list(res.columns),
                'units': dict(res.column_units),
                'row_count': len(res.rows),
                'recent_rows': list(res.rows[-20:]),
            },
            'recorder': {
                'open': rec is not None and rec.isVisible(),
                'paused': bool(rec.paused) if rec is not None else False,
                'lines': len(rec.code().splitlines()) if rec is not None else 0,
            },
        }
        if include_commands:
            state['commands'] = sorted(self.app._actions.keys())
            state['macro_api'] = macros.MacroAPI.__doc__ or ''
        return state

    def _handle_snapshot(
        self,
        window: str | int | None = None,
        max_size: int = 1024,
        save_path: str | None = None,
    ) -> dict[str, Any]:
        from .macros import MacroAPI

        api = MacroAPI(self.app)
        viewer = api.viewer(window)
        arr = _capture_viewer_array(viewer)
        png_bytes, width, height = _encode_png(arr, max_size=int(max_size or 0))
        out_path = None
        if save_path:
            p = Path(save_path).expanduser().resolve()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(png_bytes)
            out_path = str(p)
        return {
            'window': viewer.title,
            'width': width,
            'height': height,
            'mime_type': 'image/png',
            'base64': base64.b64encode(png_bytes).decode('ascii'),
            'path': out_path,
        }

    def _handle_exec(
        self,
        code: str,
        record: bool = True,
        comment: str | None = None,
        reset_namespace: bool = False,
    ) -> dict[str, Any]:
        from qtpy.QtWidgets import QApplication

        from . import macros

        if not isinstance(code, str) or not code.strip():
            raise ValueError('code must be a non-empty Python string')
        if not self.allow_exec:
            approved = False
            if self._confirm_exec is not None:
                approved = bool(self._confirm_exec(self.connected_client or 'Agent', code))
            if not approved:
                raise PermissionError(
                    'Python execution (tiki_exec) is disabled in read-only mode. '
                    'Enable Plugins > Allow Agent Python Execution in TIKI (or approve the prompt).'
                )
            self.allow_exec = True
            self._notify_status()
        if reset_namespace:
            self._namespace.clear()

        ok, output, ns = macros.run_code(
            self.app,
            code,
            filename='<agent>',
            namespace=self._namespace,
            pause_recorder=True,
        )
        self._namespace = ns

        recorded = False
        if ok and record:
            rec = self.app.show_macro_recorder()
            if not rec.paused:
                rec.record_block(code, comment=comment)
                recorded = True

        QApplication.processEvents()
        active = self.app.windows.active
        return {
            'ok': ok,
            'output': output,
            'recorded': recorded,
            'active_window': active.title if active is not None else None,
            'windows': [v.title for v in self.app.windows.viewers],
            'layers': [ly.name for ly in active.layers] if active is not None else [],
        }

    def _handle_macro(
        self,
        action: str = 'get',
        code: str | None = None,
        path: str | None = None,
    ) -> dict[str, Any]:
        from . import macros

        action = str(action).lower()
        if action == 'get':
            rec = self.app.recorder_window
            return {
                'open': rec is not None and rec.isVisible(),
                'paused': bool(rec.paused) if rec is not None else False,
                'code': rec.code() if rec is not None else macros.MacroRecorderWindow.HEADER,
            }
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
            editor.show()
            editor.raise_()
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

        try:
            self.app.undo()
            return {'undone': True, 'status': self.app.status_label.text()}
        except TikiError as exc:
            return {'undone': False, 'error': str(exc)}


# ------------------------------------------------------------------ client


def _not_running_error(target: str) -> BridgeNotRunningError:
    return BridgeNotRunningError(
        f'No running TIKI Agent Bridge found on {target!r}. '
        'Enable Plugins > Agent Bridge in TIKI, or launch with `tiki --agent-bridge`.'
    )


def _discover_unix_sockets(target: str, explicit: bool) -> list[Path]:
    """Return candidate user-owned Unix socket paths to try connecting to."""
    tmp = Path(tempfile.gettempdir())
    primary = tmp / target
    candidates: list[Path] = []
    if primary.exists():
        candidates.append(primary)
    if not explicit and hasattr(os, 'getuid'):
        prefix = f'tiki-agent-{os.getuid()}-'
        others = [p for p in tmp.glob(f'{prefix}*') if p != primary]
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
            try:
                if hasattr(os, 'getuid') and sock_path.stat().st_uid != os.getuid():
                    continue
                payload = _build_payload(sock_path.name)
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.settimeout(timeout)
                    s.connect(str(sock_path))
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
        raise BridgeError(resp.get('error', 'unknown bridge error'))
    return resp.get('result', {})


# ------------------------------------------------------------------ CLI


def main(argv: list[str] | None = None) -> int:
    """Minimal CLI for talking to a running TIKI Agent Bridge: ``python -m tiki.bridge ...``."""
    import argparse

    parser = argparse.ArgumentParser(prog='tiki-bridge', description='Talk to a running TIKI Agent Bridge.')
    parser.add_argument('--socket', default=None, help='override bridge socket name')
    parser.add_argument('--client', default='CLI', help='client name shown in TIKI toolbar indicator')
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
    sn.add_argument('--max-size', type=int, default=1024)
    sn.add_argument('--out', default=None, help='save PNG to path')
    mc = sub.add_parser('macro')
    mc.add_argument('action', choices=['get', 'clear', 'open_editor', 'save'], default='get', nargs='?')
    mc.add_argument('--path', default=None)
    rs = sub.add_parser('results')
    rs.add_argument('action', choices=['get', 'clear'], default='get', nargs='?')
    sub.add_parser('undo')

    args = parser.parse_args(argv)
    try:
        if args.cmd == 'ping':
            res = send_request('ping', name=args.socket, client=args.client)
        elif args.cmd == 'state':
            res = send_request('state', {'include_commands': args.commands}, name=args.socket, client=args.client)
        elif args.cmd == 'exec':
            code = sys.stdin.read() if args.code == '-' else args.code
            res = send_request(
                'exec',
                {'code': code, 'record': not args.no_record, 'comment': args.comment},
                name=args.socket,
                client=args.client,
            )
        elif args.cmd == 'snapshot':
            res = send_request(
                'snapshot',
                {'window': args.window, 'max_size': args.max_size, 'save_path': args.out},
                name=args.socket,
                client=args.client,
            )
            if args.out:
                res = {k: v for k, v in res.items() if k != 'base64'}
        elif args.cmd == 'macro':
            res = send_request('macro', {'action': args.action, 'path': args.path}, name=args.socket, client=args.client)
        elif args.cmd == 'results':
            res = send_request('results', {'action': args.action}, name=args.socket, client=args.client)
        elif args.cmd == 'undo':
            res = send_request('undo', name=args.socket, client=args.client)
        else:
            return 2
    except BridgeError as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(res, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
