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
        qtbot.waitUntil(lambda: not t.is_alive(), timeout=15000)
        if 'error' in box:
            raise box['error']
        return box['result']

    # Wrong token is rejected
    with pytest.raises(bridge.BridgeError, match='Unauthorized'):
        _run_in_thread(lambda: bridge.send_request('ping', name=sock, timeout=10.0, token='wrong-token'))

    # Read-only mode: ping works with valid auto-loaded token, exec is denied if confirm returns False
    pong = _run_in_thread(lambda: bridge.send_request('ping', name=sock, timeout=10.0))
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


def test_state_intensity_stats_and_dynamic_macro_api(tiki_app):
    _open_sample_image(tiki_app)
    b = tiki_app.start_agent_bridge(name=f'tiki-test-{uuid.uuid4().hex[:8]}')

    st = b.handle('state', {'include_commands': True, 'include_stats': True})
    ly = st['windows'][0]['layers'][0]
    assert 'stats' in ly
    assert ly['stats']['min'] == 0.0
    assert ly['stats']['max'] == 900.0
    assert ly['stats']['p99'] >= 500.0
    assert 0.0 < ly['stats']['nonzero_frac'] < 0.5
    assert ly['stats']['saturated_frac'] == 0.0

    # Dynamic introspection includes newer MacroAPI methods & tiki.ops
    api_doc = st['macro_api']
    assert 'tiki.filter(' in api_doc
    assert 'tiki.threshold(' in api_doc
    assert 'tiki.analyze_particles(' in api_doc
    assert 'tiki.ops functions:' in api_doc
    assert 'filter' in st['safe_api_methods']


def test_snapshot_modes_crops_and_layer_isolation(tiki_app):
    # 3D stack (Z, Y, X) for montage + contours + side_by_side + bbox/roi crop
    stack = np.zeros((5, 64, 64), dtype=np.uint16)
    for z in range(5):
        stack[z, 16:32, 16:32] = 200 + z * 100
    tiki_app.open_data(stack, 'stack.tif')
    b = tiki_app.start_agent_bridge(name=f'tiki-test-{uuid.uuid4().hex[:8]}', allow_exec=True)
    b.handle('exec', {'code': 'tiki.threshold(150, 2000, scope="plane")', 'record': False})
    b.handle('exec', {'code': 'tiki.add_roi([[16, 16], [16, 32], [32, 32], [32, 16]], name="cell1")', 'record': False})

    # Contours mode
    s_contours = b.handle('snapshot', {'mode': 'contours', 'max_size': 128})
    assert s_contours['mode'] == 'contours'
    assert base64.b64decode(s_contours['base64']).startswith(b'\x89PNG\r\n\x1a\n')

    # Side-by-side is ~2x wider than raw plane (64 + 2 + 64 = 130)
    s_sbs = b.handle('snapshot', {'mode': 'side_by_side', 'max_size': 256})
    assert s_sbs['width'] == 130 and s_sbs['height'] == 64

    # Montage across Z slices produces a multi-tile grid wider than a single 64px slice
    s_mont = b.handle('snapshot', {'mode': 'montage', 'montage_slices': 4, 'max_size': 512})
    assert s_mont['width'] > 64 and s_mont['height'] > 64

    # Pixel bbox crop
    s_crop = b.handle('snapshot', {'bbox': [10, 10, 30, 34], 'max_size': 256})
    assert s_crop['width'] == 24 and s_crop['height'] == 20

    # ROI crop
    s_roi = b.handle('snapshot', {'roi_index': 0, 'max_size': 256})
    assert s_roi['width'] <= 64 and s_roi['height'] <= 64

    # Layer isolation restores original visibility afterwards
    viewer = tiki_app.windows.active
    orig_vis = [bool(ly.visible) for ly in viewer.layers]
    b.handle('snapshot', {'layers': ['stack.tif'], 'max_size': 64})
    assert [bool(ly.visible) for ly in viewer.layers] == orig_vis


def test_safe_view_tiered_permissions_action_and_pause(tiki_app):
    stack = np.zeros((4, 48, 48), dtype=np.uint16)
    stack[:, 12:28, 12:28] = 600
    tiki_app.open_data(stack, 'vol.tif')
    b = tiki_app.start_agent_bridge(name=f'tiki-test-{uuid.uuid4().hex[:8]}')  # readonly by default

    # tiki_view works in readonly mode without enabling exec
    v = b.handle('view', {
        'step': [2, 0, 0],
        'auto_contrast': True,
        'opacity': 0.85,
        'colormap': 'Fire',
    })
    assert v['current_step'][0] == 2
    assert v['layer']['opacity'] == pytest.approx(0.85)

    # tiki_action blocked in readonly when confirm_api rejects
    b._confirm_api = lambda _c, _call: False
    with pytest.raises(PermissionError, match='TIKI API'):
        b.handle('action', {'method': 'threshold', 'params': {'lower': 200, 'upper': 1000}})

    # Approving confirm_api upgrades to 'api' mode (still NOT 'exec'!)
    b._confirm_api = lambda _c, _call: True
    act = b.handle('action', {
        'method': 'threshold',
        'params': {'lower': 200, 'upper': 1000},
        'comment': 'API threshold',
    })
    assert act['ok'] is True
    assert b.permission_mode == 'api'
    assert b.allow_exec is False
    assert act['recorded'] is True
    assert len(act['diff']['layers_added']) == 1

    # Full exec still requires exec permission
    b._confirm_exec = lambda _c, _code: False
    with pytest.raises(PermissionError):
        b.handle('exec', {'code': 'print("nope")'})

    # Pausing blocks mutating actions even in 'api' mode
    tiki_app.set_agent_paused(True)
    with pytest.raises(PermissionError, match='paused'):
        b.handle('action', {'method': 'filter', 'params': {'key': 'gaussian', 'sigma': 1.0}})
    tiki_app.set_agent_paused(False)


def test_checkpoint_compare_macro_verify_ask_user_and_activity_ui(tiki_app):
    _open_sample_image(tiki_app)
    b = tiki_app.start_agent_bridge(
        name=f'tiki-test-{uuid.uuid4().hex[:8]}',
        permission_mode='exec',
    )

    # Save baseline checkpoint
    cp = b.handle('checkpoint', {'action': 'save', 'name': 'raw'})
    assert cp['saved'] is True
    assert cp['layers'] == ['cells.tif']

    # Create two slightly different label segmentations and compare them
    b.handle('exec', {'code': 'tiki.threshold(200, 2000, split=True)', 'record': False})
    b.handle('exec', {'code': 'tiki.threshold(600, 2000, split=True)', 'record': False})
    layers = [ly.name for ly in tiki_app.windows.active.layers]
    lbl_layers = [n for n in layers if 'labels' in n]
    assert len(lbl_layers) == 2

    cmp_res = b.handle('compare', {'layer_a': lbl_layers[0], 'layer_b': lbl_layers[1]})
    assert cmp_res['kind'] == 'labels'
    assert cmp_res['stats_a']['num_labels'] == 2
    assert cmp_res['stats_b']['num_labels'] == 1
    assert 0.0 < cmp_res['foreground_iou'] < 1.0
    assert 0.0 < cmp_res['foreground_dice'] < 1.0

    # Restore baseline checkpoint
    restored = b.handle('checkpoint', {'action': 'restore', 'name': 'raw'})
    assert restored['restored'] is True
    assert [ly.name for ly in tiki_app.windows.active.layers] == ['cells.tif']

    # Macro verify: catches unknown tiki attr & syntax error, passes clean script in fresh namespace
    bad_syntax = b.handle('macro', {'action': 'verify', 'code': 'def broken(:'})
    assert bad_syntax['valid'] is False and bad_syntax['syntax_ok'] is False

    bad_attr = b.handle('macro', {'action': 'verify', 'code': 'tiki.nonexistent_method()'})
    assert bad_attr['valid'] is False
    assert 'nonexistent_method' in bad_attr['unknown_tiki_attrs']

    good = b.handle('macro', {'action': 'verify', 'code': 'tiki.threshold(200, 2000)\n', 'run': True})
    assert good['valid'] is True and good['ran'] is True and good['ok'] is True

    # Interactive ask_user handoff
    b._ask_user = lambda client, msg, choices: choices[0] if choices else 'done'
    ans = b.handle('ask_user', {'message': 'Pick method', 'choices': ['Otsu', 'Watershed']})
    assert ans['response'] == 'Otsu'

    # Activity log & Activity UI window (including command/code detail inspector)
    act_log = b.handle('activity', {'action': 'get'})
    assert act_log['count'] >= 5
    exec_entries = [e for e in act_log['entries'] if e['method'] == 'exec']
    assert exec_entries and 'tiki.threshold(' in exec_entries[0]['detail']

    win = tiki_app.show_agent_activity()
    assert win.table.rowCount() >= 5
    exec_row = next(i for i, e in enumerate(win._entries) if e['method'] == 'exec')
    win.table.selectRow(exec_row)
    assert 'tiki.threshold(' in win.detail_view.toPlainText()
    win.close()


def test_mcp_resources_prompts_and_new_tools(tiki_app, qtbot):
    _open_sample_image(tiki_app)
    tiki_app.results.add_row({'Label': 'cells.tif', 'Area': 256.0})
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

    # Capabilities advertise tools, resources, prompts
    init = mcp_server.handle_jsonrpc_message({'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {}})
    caps = init['result']['capabilities']
    assert 'tools' in caps and 'resources' in caps and 'prompts' in caps

    # tools/list includes all new tools
    tools = {t['name'] for t in mcp_server.handle_jsonrpc_message({'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'})['result']['tools']}
    assert {'tiki_view', 'tiki_action', 'tiki_checkpoint', 'tiki_compare', 'tiki_ask_user'} <= tools

    # resources/list & resources/read
    rlist = mcp_server.handle_jsonrpc_message({'jsonrpc': '2.0', 'id': 3, 'method': 'resources/list'})['result']['resources']
    uris = {r['uri'] for r in rlist}
    assert {'tiki://state', 'tiki://macro', 'tiki://results.csv', 'tiki://api'} <= uris

    csv_resp = _run_in_thread(
        lambda: mcp_server.handle_jsonrpc_message(
            {'jsonrpc': '2.0', 'id': 4, 'method': 'resources/read', 'params': {'uri': 'tiki://results.csv'}},
            socket_name=sock,
        )
    )
    csv_text = csv_resp['result']['contents'][0]['text']
    assert 'Label,Area' in csv_text and '256.0' in csv_text

    api_resp = _run_in_thread(
        lambda: mcp_server.handle_jsonrpc_message(
            {'jsonrpc': '2.0', 'id': 5, 'method': 'resources/read', 'params': {'uri': 'tiki://api'}},
            socket_name=sock,
        )
    )
    assert 'tiki.filter(' in api_resp['result']['contents'][0]['text']

    # prompts/list & prompts/get
    plist = mcp_server.handle_jsonrpc_message({'jsonrpc': '2.0', 'id': 6, 'method': 'prompts/list'})['result']['prompts']
    pnames = {p['name'] for p in plist}
    assert 'segment_and_measure' in pnames
    pget = mcp_server.handle_jsonrpc_message(
        {'jsonrpc': '2.0', 'id': 7, 'method': 'prompts/get', 'params': {'name': 'segment_and_measure', 'arguments': {'target': 'nuclei'}}}
    )
    assert 'nuclei' in pget['result']['messages'][0]['content']['text']


def test_api_tier_cannot_escalate_via_run_command(tiki_app):
    """P0 regression: API-tier agents must not be able to toggle Python exec via tiki.run."""
    assert 'run' not in bridge.SAFE_API_METHODS
    _open_sample_image(tiki_app)
    b = tiki_app.start_agent_bridge(
        name=f'tiki-test-{uuid.uuid4().hex[:8]}',
        permission_mode='api',
    )
    with pytest.raises(ValueError, match='not in SAFE_API_METHODS'):
        b.handle('action', {
            'method': 'run',
            'params': {'command': 'Plugins>Allow Agent Python Execution'},
        })
    assert b.permission_mode == 'api'
    assert b.allow_exec is False
    b._confirm_exec = lambda _c, _code: False
    with pytest.raises(PermissionError):
        b.handle('exec', {'code': '1 + 1'})


def test_macro_verify_restores_live_session(tiki_app):
    """P1 regression: macro verify(run=True) must not mutate the live session by default."""
    _open_sample_image(tiki_app)
    tiki_app.results.add_row({'Label': 'baseline', 'Area': 42.0})
    b = tiki_app.start_agent_bridge(
        name=f'tiki-test-{uuid.uuid4().hex[:8]}',
        permission_mode='exec',
    )
    before_layers = [ly.name for ly in tiki_app.windows.active.layers]
    res = b.handle('macro', {
        'action': 'verify',
        'code': 'tiki.threshold(200, 2000, split=True)\ntiki.measure()\n',
        'run': True,
    })
    assert res['valid'] is True
    assert res['ran'] is True
    assert res['ok'] is True
    assert res['restored'] is True
    assert res['execution_mode'] == 'fresh_namespace_restored'
    assert res['diff']['layers_added']
    assert res['diff']['results_rows_delta'] > 0
    # Live session is untouched after verification
    assert [ly.name for ly in tiki_app.windows.active.layers] == before_layers
    assert len(tiki_app.results.rows) == 1
    assert tiki_app.results.rows[0]['Label'] == 'baseline'


def test_checkpoint_budget_selective_layers_disk_spill_and_settings(tiki_app, tmp_path, monkeypatch):
    """P1: MemorySettings persistence, checkpoint RAM budget, disk spill, and selective-layer checkpoints."""
    from pathlib import Path
    from tiki import settings as settings_mod

    monkeypatch.setenv('TIKI_CONFIG_DIR', str(tmp_path))
    cfg = settings_mod.MemorySettings(
        undo_max_mb=128,
        undo_max_steps=5,
        checkpoint_max_mb=64,
        checkpoint_max_count=3,
        checkpoint_disk_spill_mb=0,  # force disk spill for all arrays
    )
    tiki_app.apply_memory_settings(cfg, persist=True)
    reloaded = settings_mod.load()
    assert reloaded.undo_max_mb == 128
    assert reloaded.undo_max_steps == 5
    assert reloaded.checkpoint_max_mb == 64
    assert reloaded.checkpoint_disk_spill_mb == 0
    assert tiki_app.UNDO_MAX == 5
    assert tiki_app.UNDO_MAX_BYTES == 128 * (2**20)
    assert 'Options>Memory / Limits…' in tiki_app._actions

    _open_sample_image(tiki_app)
    b = tiki_app.start_agent_bridge(
        name=f'tiki-test-{uuid.uuid4().hex[:8]}',
        permission_mode='exec',
    )
    # 1. Disk-spilled full checkpoint
    cp = b.handle('checkpoint', {'action': 'save', 'name': 'spilled'})
    assert cp['saved'] is True
    assert cp['storage'] == 'disk'
    assert cp['ram_bytes'] == 0
    assert cp['disk_bytes'] > 0
    disk_path = Path(b._checkpoints['spilled']['layers'][0]['disk_path'])
    assert disk_path.exists()

    # Mutate and restore from disk-backed checkpoint
    b.handle('exec', {'code': 'tiki.threshold(200, 2000, split=True)', 'record': False})
    assert len(tiki_app.windows.active.layers) == 2
    b.handle('checkpoint', {'action': 'restore', 'name': 'spilled'})
    assert [ly.name for ly in tiki_app.windows.active.layers] == ['cells.tif']

    # 2. Selective-layer checkpoint preserves unrelated layers on restore
    b.handle('exec', {'code': 'tiki.threshold(200, 2000, split=True)', 'record': False})
    lbl_name = [ly.name for ly in tiki_app.windows.active.layers if ly.name != 'cells.tif'][0]
    part = b.handle('checkpoint', {'action': 'save', 'name': 'only_img', 'layers': ['cells.tif']})
    assert part['partial'] is True
    assert part['layers'] == ['cells.tif']
    b.handle('checkpoint', {'action': 'restore', 'name': 'only_img'})
    names_after = {ly.name for ly in tiki_app.windows.active.layers}
    assert 'cells.tif' in names_after and lbl_name in names_after

    # 3. Deleting checkpoint cleans up its temp .npy file
    b.handle('checkpoint', {'action': 'delete', 'name': 'spilled'})
    assert not disk_path.exists()

    # 4. Tight RAM budget evicts oldest in-memory checkpoints when spill threshold is high
    b.apply_checkpoint_budget(max_bytes=10_000, max_count=10, disk_spill_bytes=100_000)
    b.handle('checkpoint', {'action': 'save', 'name': 'c1', 'layers': ['cells.tif']})
    b.handle('checkpoint', {'action': 'save', 'name': 'c2', 'layers': ['cells.tif']})
    assert 'c2' in b._checkpoints
    assert b.checkpoint_usage()['ram_bytes'] <= 10_000


def test_reproducibility_tracking_and_immutable_ledger(tiki_app):
    """P1: Unrecorded mutations are warned, ledger is immutable, and reproducible requires verified macro."""
    _open_sample_image(tiki_app)
    b = tiki_app.start_agent_bridge(
        name=f'tiki-test-{uuid.uuid4().hex[:8]}',
        permission_mode='exec',
    )

    # Unrecorded mutation flags reproducibility warning
    r = b.handle('exec', {'code': 'tiki.threshold(200, 2000, split=True)', 'record': False})
    assert r['reproducibility']['reproducible'] is False
    assert r['reproducibility']['unrecorded_mutations'] == 1
    assert r['reproducibility']['warning']

    # Clearing visible activity log does NOT erase the immutable ledger
    cleared = b.handle('activity', {'action': 'clear'})
    assert cleared['count'] == 0
    assert cleared['ledger_count'] >= 1
    act = b.handle('activity', {'action': 'get', 'include_ledger': True})
    assert act['count'] == 0
    assert len(act['ledger']) >= 1
    assert len(act['unrecorded_mutations']) == 1

    # Replacing macro alone does NOT mark it reproducible until verified
    clean_code = 'tiki.threshold(200, 2000, split=True)\n'
    b.handle('macro', {'action': 'replace', 'code': clean_code})
    st = b.handle('state')
    assert st['reproducibility']['reproducible'] is False

    # Verifying the recorder macro marks workflow reproducible and clears unrecorded warning
    ver = b.handle('macro', {'action': 'verify', 'run': True})
    assert ver['valid'] is True
    assert ver['reproducibility']['reproducible'] is True
    assert ver['reproducibility']['macro_verified'] is True
    assert ver['reproducibility']['unrecorded_mutations'] == 0
    assert ver['reproducibility']['warning'] is None


def test_mcp_protocol_version_negotiation():
    """P2: MCP initialize negotiates supported versions instead of echoing arbitrary strings."""
    # Supported version is accepted as-is
    for ver in mcp_server.SUPPORTED_PROTOCOL_VERSIONS:
        resp = mcp_server.handle_jsonrpc_message({
            'jsonrpc': '2.0',
            'id': 1,
            'method': 'initialize',
            'params': {'protocolVersion': ver},
        })
        assert resp['result']['protocolVersion'] == ver

    # Unsupported version is NOT echoed; server returns a supported version
    bad = mcp_server.handle_jsonrpc_message({
        'jsonrpc': '2.0',
        'id': 2,
        'method': 'initialize',
        'params': {'protocolVersion': '1999-01-01'},
    })
    assert bad['result']['protocolVersion'] != '1999-01-01'
    assert bad['result']['protocolVersion'] in mcp_server.SUPPORTED_PROTOCOL_VERSIONS

    # Missing version falls back to DEFAULT_PROTOCOL_VERSION
    missing = mcp_server.handle_jsonrpc_message({
        'jsonrpc': '2.0',
        'id': 3,
        'method': 'initialize',
        'params': {},
    })
    assert missing['result']['protocolVersion'] == mcp_server.DEFAULT_PROTOCOL_VERSION


def test_checkpoint_refuses_oversized_lazy_array_without_computing(tiki_app):
    """Step 1: Oversized lazy/dask arrays must be refused before any materialization."""
    _open_sample_image(tiki_app)
    b = tiki_app.start_agent_bridge(
        name=f'tiki-test-{uuid.uuid4().hex[:8]}',
        permission_mode='exec',
    )
    b.apply_checkpoint_budget(max_bytes=32 * (2**20), max_count=5, disk_spill_bytes=8 * (2**20))

    computed = {'called': False}

    class _FakeLazyArray:
        shape = (100, 1024, 1024)  # 200 MB of uint16 (> 32 MB budget)
        dtype = np.dtype('uint16')
        ndim = 3
        chunks = (1, 1024, 1024)

        def compute(self):
            computed['called'] = True
            raise AssertionError('lazy array must not be materialized')

        def __array__(self, dtype=None):
            computed['called'] = True
            raise AssertionError('lazy array must not be materialized via np.asarray')

    # Monkeypatch layer._data directly so napari does not touch the fake array during setup
    ly = tiki_app.windows.active.layers[0]
    orig_data = ly._data
    ly._data = _FakeLazyArray()
    try:
        with pytest.raises(MemoryError, match='source data was not computed'):
            b.handle('checkpoint', {'action': 'save', 'name': 'huge_lazy'})
        assert computed['called'] is False
        assert 'huge_lazy' not in b._checkpoints
    finally:
        ly._data = orig_data


def test_ledger_persistence_crash_recovery_and_redaction(tiki_app, tmp_path, monkeypatch):
    """Step 1: JSONL ledger persists with 0600 perms, redacts secrets, survives UI clear & partial crash lines."""
    import os
    from tiki import ledger as ledger_mod

    monkeypatch.setenv('TIKI_CONFIG_DIR', str(tmp_path))
    tiki_app.ledger = ledger_mod.SessionLedger()
    _open_sample_image(tiki_app)
    b = tiki_app.start_agent_bridge(
        name=f'tiki-test-{uuid.uuid4().hex[:8]}',
        permission_mode='exec',
    )

    # 1. Successful agent action + failed agent action (failed must not claim mutation)
    b.handle('exec', {'code': 'tiki.threshold(200, 2000, split=True)', 'record': False})
    b.handle('exec', {'code': '1 / 0', 'record': False})
    with pytest.raises(ValueError):
        b.handle('action', {'method': 'run', 'params': {'command': 'Quit', 'token': 'super-secret-token'}})

    # 2. UI Clear empties activity buffer, NOT the JSONL provenance ledger
    win = tiki_app.show_agent_activity()
    win._on_clear()
    win.close()
    assert len(b.activity_log) == 0
    assert len(b.ledger) >= 3

    # 3. Verify JSONL on disk: user-only permissions, no secrets, monotonic seq, failed actions accurate
    lpath = b.ledger_path
    assert lpath.exists()
    if os.name == 'posix':
        assert (lpath.stat().st_mode & 0o777) == 0o600
    raw_text = lpath.read_text(encoding='utf-8')
    assert 'super-secret-token' not in raw_text

    # 4. Simulate a crash leaving a truncated final JSONL line
    with lpath.open('a', encoding='utf-8') as fh:
        fh.write('{"seq": 999, "truncated_by_crash": ')

    events, skipped = ledger_mod.read_jsonl(lpath)
    assert skipped == 1
    assert len(events) == len(b.ledger)
    seqs = [e['seq'] for e in events]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)

    failed = [e for e in events if not e['ok']]
    assert len(failed) >= 2
    assert all(e['mutated'] is False for e in failed)


def test_human_mutations_coalesced_paint_and_revision_semantics(tiki_app, tmp_path, monkeypatch):
    """Step 1: Stable layer_id across renames, revision semantics, human crop/scale/coalesced paint events."""
    from tiki import ledger as ledger_mod
    from tiki import metadata as meta_mod
    from tiki.macros import MacroAPI

    monkeypatch.setenv('TIKI_CONFIG_DIR', str(tmp_path))
    tiki_app.ledger = ledger_mod.SessionLedger()
    _open_sample_image(tiki_app)
    viewer = tiki_app.windows.active
    img_ly = viewer.layers[0]

    lid = meta_mod.get_layer_id(img_ly)
    assert meta_mod.get_revision(img_ly) == 0

    # Visual-only changes must NOT bump revision or change layer_id
    img_ly.name = 'renamed_cells'
    img_ly.visible = False
    img_ly.visible = True
    img_ly.opacity = 0.5
    img_ly.contrast_limits = (10.0, 800.0)
    viewer.camera.zoom = 2.0
    assert meta_mod.get_layer_id(img_ly) == lid
    assert meta_mod.get_revision(img_ly) == 0

    # 1. Human scale change bumps revision and records ledger event with stable layer_id
    MacroAPI(tiki_app).set_scale(0.5, 0.5, unit='µm')
    assert meta_mod.get_layer_id(img_ly) == lid
    assert meta_mod.get_revision(img_ly) == 1
    scale_events = [e for e in tiki_app.ledger.events if e['action'] == 'Set Scale']
    assert len(scale_events) == 1
    assert scale_events[0]['actor'] == 'human'
    assert scale_events[0]['layers'][0]['layer_id'] == lid

    # 2. Human crop bumps revision and records ledger event with same layer_id
    tiki_app._roi(viewer).add(np.array([[10, 10], [10, 40], [40, 40], [40, 10]]), shape_type='rectangle')
    tiki_app.crop()
    assert meta_mod.get_layer_id(img_ly) == lid
    assert meta_mod.get_revision(img_ly) == 2
    crop_events = [e for e in tiki_app.ledger.events if e['action'] == 'Crop']
    assert len(crop_events) == 1
    assert crop_events[0]['layers'][0]['layer_id'] == lid

    # 3. Coalesced Labels paint stroke: multiple paint steps -> ONE ledger event + manually_modified=True
    lbl_ly = viewer.add_labels(np.zeros((30, 30), dtype=np.int32), name='masks')
    lbl_id = meta_mod.get_layer_id(lbl_ly)
    assert meta_mod.get_revision(lbl_ly) == 0
    assert meta_mod.is_manually_modified(lbl_ly) is False

    lbl_ly.brush_size = 3
    lbl_ly.paint((10, 10), 1)
    lbl_ly.paint((10, 12), 1)
    lbl_ly.paint((10, 14), 1)
    tiki_app.flush_paint_strokes()

    assert meta_mod.get_layer_id(lbl_ly) == lbl_id
    assert meta_mod.get_revision(lbl_ly) == 1
    assert meta_mod.is_manually_modified(lbl_ly) is True
    paint_events = [e for e in tiki_app.ledger.events if e['action'] == 'label_paint']
    assert len(paint_events) == 1
    pe = paint_events[0]
    assert pe['actor'] == 'human'
    assert pe['mutated'] is True
    assert pe['layers'][0]['layer_id'] == lbl_id
    assert pe['revision_before'] == 0 and pe['revision_after'] == 1
    assert pe['label_value'] == 1
    assert pe['changed_pixels'] > 0
    assert pe['before_hash'] != pe['after_hash']
    assert len(pe['bbox']) == 2
