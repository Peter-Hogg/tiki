"""Tests for the live Agent Bridge (src/tiki/bridge.py) and MCP server (src/tiki/mcp_server.py)."""

from __future__ import annotations

import base64
import io
import json
import threading
import uuid

import numpy as np
import pytest

from tiki import bridge, mcp_server
from tiki.app import Tiki


@pytest.fixture
def tiki_app(qtbot):
    app = Tiki()
    qtbot.addWidget(app)
    yield app
    app.stop_agent_bridge()
    app.windows.close_all()
    app.results.close()
    for w in (app.recorder_window, app.roi_manager, app.console_window):
        if w is not None:
            w.close()


def _open_sample_image(app: Tiki) -> np.ndarray:
    data = np.zeros((64, 64), dtype=np.uint16)
    data[16:32, 16:32] = 500
    data[40:54, 38:52] = 900
    app.open_data(data, 'cells.tif')
    return data


def test_bridge_lifecycle_and_ping(tiki_app):
    sock = f'tiki-test-{uuid.uuid4().hex[:8]}'
    b = tiki_app.start_agent_bridge(name=sock)
    assert b.is_running
    assert tiki_app._agent_bridge_action.isChecked()

    pong = b.handle('ping')
    assert pong['socket'] == sock
    assert pong['windows'] == []
    assert pong['active_window'] is None

    tiki_app.stop_agent_bridge()
    assert not b.is_running
    assert not tiki_app._agent_bridge_action.isChecked()


def test_bridge_state_and_results(tiki_app):
    _open_sample_image(tiki_app)
    b = tiki_app.start_agent_bridge(name=f'tiki-test-{uuid.uuid4().hex[:8]}')

    st = b.handle('state', {'include_commands': True})
    assert st['active_window'] == 'cells.tif'
    assert len(st['windows']) == 1
    win = st['windows'][0]
    assert win['active'] is True
    assert len(win['layers']) == 1
    assert win['layers'][0]['name'] == 'cells.tif'
    assert win['layers'][0]['type'] == 'Image'
    assert win['layers'][0]['shape'] == [64, 64]
    assert 'commands' in st and len(st['commands']) > 10
    assert 'MacroAPI' in st['macro_api'] or 'tiki.image' in st['macro_api']

    # Add a measurement via exec and inspect results
    tiki_app.results.add_row({'Label': 'cells.tif', 'Area': 256.0, 'Mean': 500.0})
    res = b.handle('results', {'action': 'get'})
    assert res['row_count'] == 1
    assert res['rows'][0]['Area'] == 256.0

    cleared = b.handle('results', {'action': 'clear'})
    assert cleared['cleared'] is True
    assert b.handle('results', {'action': 'get'})['row_count'] == 0


def test_bridge_exec_records_macro_and_persists_namespace(tiki_app):
    _open_sample_image(tiki_app)
    b = tiki_app.start_agent_bridge(name=f'tiki-test-{uuid.uuid4().hex[:8]}', allow_exec=True)

    # 1. Successful step is executed live and recorded with comment
    r1 = b.handle('exec', {
        'code': 'thresh = 200\nlayer = tiki.threshold(thresh, 2000, split=True)\nprint("ok")',
        'comment': 'Segment bright cells',
    })
    assert r1['ok'] is True
    assert 'ok' in r1['output']
    assert r1['recorded'] is True
    assert any('labels' in name for name in r1['layers'])

    # 2. Persistent namespace remembers `thresh`
    r2 = b.handle('exec', {'code': 'print(thresh + 50)', 'record': False})
    assert r2['ok'] is True
    assert '250' in r2['output']
    assert r2['recorded'] is False

    # 3. Failed step is NOT recorded in MacroRecorderWindow
    r3 = b.handle('exec', {'code': '1 / 0', 'comment': 'should not record'})
    assert r3['ok'] is False
    assert r3['recorded'] is False
    assert 'ZeroDivisionError' in r3['output']

    macro_state = b.handle('macro', {'action': 'get'})
    assert '# Segment bright cells' in macro_state['code']
    assert 'tiki.threshold(thresh, 2000, split=True)' in macro_state['code']
    assert '1 / 0' not in macro_state['code']


def test_bridge_macro_replace_save_and_open_editor(tiki_app, tmp_path):
    b = tiki_app.start_agent_bridge(name=f'tiki-test-{uuid.uuid4().hex[:8]}')
    clean_script = '# Clean pipeline\ntiki.threshold(200, 2000)\ntiki.analyze_particles()\n'

    replaced = b.handle('macro', {'action': 'replace', 'code': clean_script})
    assert replaced['code'] == clean_script

    out_file = tmp_path / 'cell_pipeline.py'
    saved = b.handle('macro', {'action': 'save', 'path': str(out_file)})
    assert saved['path'] == str(out_file)
    assert out_file.read_text(encoding='utf-8') == clean_script

    opened = b.handle('macro', {'action': 'open_editor'})
    assert opened['opened'] is True


def test_bridge_snapshot_returns_valid_png(tiki_app, tmp_path):
    _open_sample_image(tiki_app)
    b = tiki_app.start_agent_bridge(name=f'tiki-test-{uuid.uuid4().hex[:8]}', allow_exec=True)
    b.handle('exec', {'code': 'tiki.threshold(200, 2000)', 'record': False})

    png_path = tmp_path / 'snap.png'
    snap = b.handle('snapshot', {'max_size': 32, 'save_path': str(png_path)})
    assert snap['window'] == 'cells.tif'
    assert snap['mime_type'] == 'image/png'
    assert snap['width'] <= 32 and snap['height'] <= 32
    raw = base64.b64decode(snap['base64'])
    assert raw.startswith(b'\x89PNG\r\n\x1a\n')
    assert png_path.read_bytes() == raw


def test_bridge_socket_roundtrip_and_mcp_server(tiki_app, qtbot):
    _open_sample_image(tiki_app)
    sock = f'tiki-test-{uuid.uuid4().hex[:8]}'
    tiki_app.start_agent_bridge(name=sock)

    def _run_in_thread(fn):
        box: dict = {}

        def worker():
            try:
                box['result'] = fn()
            except BaseException as exc:
                box['error'] = exc

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        qtbot.waitUntil(lambda: not t.is_alive(), timeout=5000)
        if 'error' in box:
            raise box['error']
        return box['result']

    # Direct socket ping with client name updates the toolbar indicator to connected
    assert tiki_app.agent_indicator.property('agentState') == 'ready'
    pong = _run_in_thread(lambda: bridge.send_request('ping', name=sock, timeout=3.0, client='Antigravity'))
    assert pong['active_window'] == 'cells.tif'
    assert tiki_app.agent_indicator.property('agentState') == 'connected'
    assert 'Antigravity' in tiki_app.agent_indicator.text()

    # MCP protocol handshake captures clientInfo.name + tools/list
    session_state: dict = {}
    init_resp = mcp_server.handle_jsonrpc_message(
        {'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {'clientInfo': {'name': 'Claude'}}},
        session_state=session_state,
    )
    assert init_resp['result']['serverInfo']['name'] == 'tiki-mcp'
    assert session_state['client_name'] == 'Claude'
    assert mcp_server.handle_jsonrpc_message({'jsonrpc': '2.0', 'method': 'notifications/initialized'}) is None

    tools_resp = mcp_server.handle_jsonrpc_message({'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'})
    names = {t['name'] for t in tools_resp['result']['tools']}
    assert {'tiki_state', 'tiki_snapshot', 'tiki_exec', 'tiki_results', 'tiki_macro', 'tiki_undo'} <= names

    # MCP tool call over real local socket: tiki_snapshot returns an image block & updates client label
    snap_resp = _run_in_thread(
        lambda: mcp_server.handle_jsonrpc_message(
            {
                'jsonrpc': '2.0',
                'id': 3,
                'method': 'tools/call',
                'params': {'name': 'tiki_snapshot', 'arguments': {'max_size': 48}},
            },
            socket_name=sock,
            session_state=session_state,
        )
    )
    assert snap_resp['result']['isError'] is False
    assert 'Claude' in tiki_app.agent_indicator.text()
    content = snap_resp['result']['content']
    assert any(c['type'] == 'image' and c['mimeType'] == 'image/png' for c in content)

    # stdio loop test (initialize + ping)
    in_buf = io.StringIO(
        json.dumps({'jsonrpc': '2.0', 'id': 10, 'method': 'ping'}) + '\n'
    )
    out_buf = io.StringIO()
    assert mcp_server.serve_stdio(in_buf, out_buf, socket_name=sock) == 0
    assert json.loads(out_buf.getvalue().strip())['result'] == {}

    # Stopping bridge produces a clear BridgeNotRunningError / MCP isError and resets indicator
    tiki_app.stop_agent_bridge()
    assert tiki_app.agent_indicator.property('agentState') == 'off'
    with pytest.raises(bridge.BridgeNotRunningError):
        bridge.send_request('ping', name=sock, timeout=1.0)
    err_resp = mcp_server.handle_jsonrpc_message(
        {'jsonrpc': '2.0', 'id': 4, 'method': 'tools/call', 'params': {'name': 'tiki_state', 'arguments': {}}},
        socket_name=sock,
    )
    assert err_resp['result']['isError'] is True
    assert 'Agent Bridge' in err_resp['result']['content'][0]['text']


def test_bridge_token_auth_and_readonly_exec_guard(tiki_app, qtbot, tmp_path, monkeypatch):
    import os
    import stat

    monkeypatch.setenv('TIKI_CONFIG_DIR', str(tmp_path))
    _open_sample_image(tiki_app)
    sock = f'tiki-test-{uuid.uuid4().hex[:8]}'
    b = tiki_app.start_agent_bridge(name=sock)  # allow_exec=False by default

    # Token file exists with 0600 permissions on POSIX
    tfile = bridge.token_path(sock)
    assert tfile.is_file()
    if os.name == 'posix':
        assert stat.S_IMODE(tfile.stat().st_mode) == 0o600

    def _run_in_thread(fn):
        box: dict = {}

        def worker():
            try:
                box['result'] = fn()
            except BaseException as exc:
                box['error'] = exc

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        qtbot.waitUntil(lambda: not t.is_alive(), timeout=5000)
        if 'error' in box:
            raise box['error']
        return box['result']

    # Wrong token is rejected
    with pytest.raises(bridge.BridgeError, match='Unauthorized'):
        _run_in_thread(lambda: bridge.send_request('ping', name=sock, timeout=2.0, token='wrong-token'))

    # Read-only mode: ping works with valid auto-loaded token, exec is denied if confirm returns False
    pong = _run_in_thread(lambda: bridge.send_request('ping', name=sock, timeout=2.0))
    assert pong['allow_exec'] is False

    b._confirm_exec = lambda _client, _code: False
    with pytest.raises(PermissionError, match='read-only'):
        b.handle('exec', {'code': 'print("blocked")'})
    assert b.allow_exec is False

    # Approving confirmation unlocks allow_exec for the session and syncs menu action
    b._confirm_exec = lambda _client, _code: True
    res = b.handle('exec', {'code': 'print("approved")', 'record': False})
    assert res['ok'] is True
    assert 'approved' in res['output']
    assert b.allow_exec is True
    assert tiki_app._agent_exec_action.isChecked()

    # Stopping bridge removes the token file
    tiki_app.stop_agent_bridge()
    assert not tfile.exists()
