"""Qt + napari integration and GUI smoke tests for TIKI scientific agent infrastructure.

Covers live AgentBridge RPCs, MCP tool/resource/prompt schemas, async human
annotation requests & cancellation/deferral/timeout semantics, active window
switching during interaction, stale annotation revision detection, disconnect &
reconnect persistence, candidate comparison UI, workflow replay & restoration
after failure, and resource budget enforcement.
"""

from __future__ import annotations

import base64
import json
import uuid

import numpy as np
import pytest

from tiki import axes as axes_mod
from tiki import bridge, errors, interaction, mcp_server, metadata, settings
from tiki.app import Tiki


@pytest.fixture
def tiki_app(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv('TIKI_CONFIG_DIR', str(tmp_path))
    app = Tiki()
    qtbot.addWidget(app)
    yield app
    app.stop_agent_bridge()
    app.windows.close_all()
    app.results.close()
    for w in (
        app.recorder_window,
        app.roi_manager,
        app.console_window,
        app.agent_activity_window,
        app.feedback_window,
    ):
        if w is not None:
            w.close()


def _open_calibrated_nuclei(app: Tiki, name: str = 'nuclei.tif') -> np.ndarray:
    data = np.zeros((64, 64), dtype=np.uint16)
    data[12:28, 12:28] = 800
    data[36:52, 36:52] = 950
    ax = axes_mod.AxesInfo(
        [axes_mod.Axis('Y', 64, 0.5, 'µm'), axes_mod.Axis('X', 64, 0.5, 'µm')],
        source='test',
        confident=True,
    )
    app.open_data(data, name, axes=ax)
    return data


# ------------------------------------------------------------------ MCP discovery & schemas


def test_mcp_tool_resource_prompt_discovery_and_schema_validation():
    init = mcp_server.handle_jsonrpc_message({'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {}})
    assert 'tiki://skills' in init['result']['instructions']

    tools_resp = mcp_server.handle_jsonrpc_message({'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'})
    tools = tools_resp['result']['tools']
    names = {t['name'] for t in tools}
    assert {
        'tiki_state',
        'tiki_snapshot',
        'tiki_view',
        'tiki_action',
        'tiki_exec',
        'tiki_results',
        'tiki_macro',
        'tiki_checkpoint',
        'tiki_compare',
        'tiki_request_annotation',
        'tiki_review_candidates',
        'tiki_get_feedback',
        'tiki_validate_contract',
        'tiki_memory',
        'tiki_explore_parameters',
        'tiki_ask_user',
        'tiki_undo',
    } == names

    # Validate every tool inputSchema is well-formed JSON Schema object
    for t in tools:
        schema = t['inputSchema']
        assert schema['type'] == 'object'
        assert isinstance(schema.get('properties', {}), dict)

    # Resources include protocol and all 12 scientific skills (readable offline!)
    res_list = mcp_server.handle_jsonrpc_message({'jsonrpc': '2.0', 'id': 3, 'method': 'resources/list'})
    uris = {r['uri'] for r in res_list['result']['resources']}
    assert 'tiki://protocol' in uris
    assert 'tiki://skills' in uris
    assert 'tiki://skills/nuclear-cellular-segmentation' in uris
    assert 'tiki://memory' in uris
    assert 'tiki://feedback' in uris
    assert 'tiki://workflow/manifest' in uris

    sk_read = mcp_server.handle_jsonrpc_message(
        {'jsonrpc': '2.0', 'id': 4, 'method': 'resources/read', 'params': {'uri': 'tiki://skills/colocalization'}}
    )
    assert 'Manders' in sk_read['result']['contents'][0]['text']

    prompts_resp = mcp_server.handle_jsonrpc_message({'jsonrpc': '2.0', 'id': 5, 'method': 'prompts/list'})
    pnames = {p['name'] for p in prompts_resp['result']['prompts']}
    assert {'scientific_protocol', 'load_skill', 'compare_segmentation_candidates', 'validate_and_export_workflow'} <= pnames


# ------------------------------------------------------------------ human feedback, staleness, disconnects


def test_human_feedback_timeout_cancellation_staleness_and_reconnect_persistence(tiki_app):
    _open_calibrated_nuclei(tiki_app, 'win_a.tif')
    b = tiki_app.start_agent_bridge(name=f'tiki-test-{uuid.uuid4().hex[:8]}', permission_mode='exec')

    # 1. Timeout NEVER counts as approval!
    req = b.handle(
        'request_annotation',
        {
            'request_type': 'batch_approval',
            'prompt': 'Approve batch execution?',
            'wait': True,
            'timeout_s': 0.05,
            'show_ui': True,
        },
    )
    assert req['timed_out'] is True
    assert req['approved'] is False
    assert req['status'] == 'pending'
    req_id = req['request_id']

    # 2. Switch active window during interaction — original request keeps win_a layer identity
    _open_calibrated_nuclei(tiki_app, 'win_b.tif')
    assert tiki_app.windows.active.title == 'win_b.tif'

    # 3. Scientist adds a structured annotation & cancels via FeedbackStore
    win_a = tiki_app.windows.viewers[0]
    ly_a = win_a.layers[0]
    ctx = interaction.capture_layer_context(win_a, ly_a)
    ann = interaction.StructuredAnnotation(
        category='false_positive',
        kind='point',
        coordinates=[[20.0, 20.0]],
        window_title=ctx['window_title'],
        layer_id=ctx['layer_id'],
        layer_name=ctx['layer_name'],
        layer_revision=ctx['layer_revision'],
        axis_assignments=ctx['axis_assignments'],
        physical_calibration=ctx['physical_calibration'],
        comment='Debris spot',
        request_id=req_id,
    )
    tiki_app.feedback_store.resolve_request(req_id, status='cancelled', annotations=[ann], comment='Need better threshold')

    # 4. Agent disconnects (bridge stops & restarts) — feedback remains persisted & retrievable!
    tiki_app.stop_agent_bridge()
    b2 = tiki_app.start_agent_bridge(name=f'tiki-test-{uuid.uuid4().hex[:8]}', permission_mode='exec')
    fetched = b2.handle('get_feedback', {'request_id': req_id})
    assert fetched['status'] == 'cancelled'
    assert fetched['approved'] is False
    assert len(fetched['annotations']) == 1
    assert fetched['annotations'][0]['staleness']['stale'] is False

    # 5. Bump source layer revision -> annotation is flagged STALE!
    metadata.bump_revision(ly_a)
    fetched_stale = b2.handle('get_feedback', {'request_id': req_id})
    assert fetched_stale['staleness']['stale'] is True
    assert fetched_stale['annotations'][0]['staleness']['stale'] is True


# ------------------------------------------------------------------ candidate comparison UI


def test_candidate_comparison_window_and_decisions(tiki_app):
    _open_calibrated_nuclei(tiki_app, 'nuclei.tif')
    b = tiki_app.start_agent_bridge(name=f'tiki-test-{uuid.uuid4().hex[:8]}', permission_mode='exec')

    # Create 2 candidate Labels layers
    b.handle('exec', {'code': 'tiki.threshold(300, 2000, split=True)', 'record': False})
    b.handle('exec', {'code': 'tiki.threshold(700, 2000, split=True)', 'record': False})
    viewer = tiki_app.windows.active
    lbl_names = [ly.name for ly in viewer.layers if type(ly).__name__ == 'Labels']
    assert len(lbl_names) == 2

    res = b.handle(
        'review_candidates',
        {
            'candidates': [
                {'layer': lbl_names[0], 'label': 'Low threshold', 'parameters': {'lower': 300}},
                {'layer': lbl_names[1], 'label': 'High threshold', 'parameters': {'lower': 700}},
            ],
            'wait': False,
            'show_ui': True,
        },
    )
    assert res['status'] == 'pending'
    assert res['disagreement']['available'] is True
    assert len(res['candidates']) == 2

    # Smoke-test CandidateComparisonWindow controls: opacity & diff toggle MUST preserve zoomed view!
    comp_wins = [w for w in tiki_app.profiles if w.__class__.__name__ == 'CandidateComparisonWindow']
    assert len(comp_wins) == 1
    cw = comp_wins[0]
    cw._axes[0].set_xlim(10.0, 40.0)
    cw._axes[0].set_ylim(45.0, 15.0)
    cw.opacity_slider.setValue(80)
    assert cw._axes[0].get_xlim() == pytest.approx((10.0, 40.0))
    assert cw._axes[0].get_ylim() == pytest.approx((45.0, 15.0))
    cw.diff_checkbox.setChecked(True)
    assert len(cw._axes) == 3
    assert cw._axes[0].get_xlim() == pytest.approx((10.0, 40.0))
    assert cw._axes[2].get_xlim() == pytest.approx((10.0, 40.0))
    region_ann = cw.record_region_click(0, 22.5, 24.0, note='Touch boundary needs split')
    assert region_ann.kind == 'region_feedback'
    assert region_ann.coordinates == [[22.5, 24.0]]
    cw._on_reject_all()

    done = b.handle('get_feedback', {'request_id': res['request_id']})
    assert done['status'] == 'completed'
    assert done['approved'] is False
    assert done['decision'] == 'rejected_all'


# ------------------------------------------------------------------ sampling, tile_id, budgets, replay


def test_bridge_sampling_tile_crop_budget_and_workflow_replay(tiki_app):
    _open_calibrated_nuclei(tiki_app, 'nuclei.tif')
    b = tiki_app.start_agent_bridge(name=f'tiki-test-{uuid.uuid4().hex[:8]}', permission_mode='exec')

    # 1. Sampled contact sheet + tile_id follow-up crop
    snap = b.handle('snapshot', {'mode': 'sample', 'strategy': 'random', 'n_samples': 4, 'tile_size': 32, 'seed': 5})
    assert snap['mode'] == 'sample'
    assert snap['unbiased'] is True
    assert len(snap['tiles']) == 4
    raw_png = base64.b64decode(snap['base64'])
    assert raw_png.startswith(b'\x89PNG\r\n\x1a\n')

    tid = snap['tiles'][0]['tile_id']
    crop = b.handle('snapshot', {'tile_id': tid, 'max_size': 256})
    assert crop['mode'] == 'tile_crop'
    assert crop['tile']['tile_id'] == tid

    # 2. Resource budget enforcement (max_snapshot_size)
    tiki_app.apply_memory_settings(
        settings.MemorySettings(agent_max_snapshot_size=256, agent_max_candidates=4),
        persist=False,
    )
    with pytest.raises(errors.TikiAgentError) as exc_budget:
        b.handle('snapshot', {'max_size': 1024})
    assert exc_budget.value.code == errors.RESOURCE_BUDGET_EXCEEDED

    # 3. Checkpoint -> record pipeline -> workflow replay & restoration after failed replay
    b.handle('checkpoint', {'action': 'save', 'name': 'raw'})
    b.handle('action', {'method': 'threshold', 'params': {'lower': 400, 'upper': 2000, 'split': True}, 'record': True})
    b.handle('action', {'method': 'analyze_particles', 'params': {}, 'record': True})

    # Validate contract via bridge
    c_rep = b.handle('validate_contract', {'contract': 'nuclear_segmentation'})
    assert c_rep['passed'] is True
    assert c_rep['human_review_pending'] is True

    # Workflow manifest + draft methods + fresh replay verification
    manifest = b.handle('workflow', {'action': 'manifest'})
    assert 'activity_history' in manifest
    assert 'accepted_workflow' in manifest
    assert 'scientific_provenance' in manifest

    methods = b.handle('workflow', {'action': 'draft_methods'})
    assert 'TIKI' in methods['methods']

    replay_ok = b.handle('workflow', {'action': 'replay', 'checkpoint_name': 'raw'})
    assert replay_ok['verified'] is True
    assert replay_ok['restored'] is True

    # Failed replay MUST restore live state cleanly
    layers_before = [ly.name for ly in tiki_app.windows.active.layers]
    replay_fail = b.handle('workflow', {'action': 'replay', 'code': 'tiki.threshold(10, 20)\nraise RuntimeError("boom")', 'checkpoint_name': 'raw'})
    assert replay_fail['verified'] is False
    assert replay_fail['restored'] is True
    assert [ly.name for ly in tiki_app.windows.active.layers] == layers_before


def test_agent_activity_window_scientific_tabs_smoke(tiki_app):
    _open_calibrated_nuclei(tiki_app, 'nuclei.tif')
    b = tiki_app.start_agent_bridge(name=f'tiki-test-{uuid.uuid4().hex[:8]}', permission_mode='api')
    b.handle('memory', {'action': 'add', 'category': 'objective', 'content': 'Count DAPI nuclei', 'origin': 'agent_inferred'})
    win = tiki_app.show_agent_activity()
    assert win.tabs.count() == 4
    win.refresh_memory()
    assert 'Count DAPI nuclei' in win.memory_view.toPlainText()
    win._on_draft_methods()
    assert 'TIKI' in win.workflow_view.toPlainText()
    win._on_validate_contract()
    assert 'Scientific Contract' in win.contract_report_view.toPlainText()


def test_structured_errors_review_objects_explore_branches_and_multidim(tiki_app, qtbot):
    # 1. Multidimensional TZYX image sampling (z_montage, t_montage, temporal_outliers)
    tzyx = np.full((6, 4, 48, 48), 100, dtype=np.uint16)
    tzyx[4] = 900  # temporal outlier frame at T=4
    ax_4d = axes_mod.AxesInfo(
        [
            axes_mod.Axis('T', 6, 0.5, 's'),
            axes_mod.Axis('Z', 4, 2.0, 'µm'),
            axes_mod.Axis('Y', 48, 0.5, 'µm'),
            axes_mod.Axis('X', 48, 0.5, 'µm'),
        ],
        source='test',
        confident=True,
    )
    tiki_app.open_data(tzyx, 'movie4d.tif', axes=ax_4d)
    sock = f'tiki-test-{uuid.uuid4().hex[:8]}'
    b = tiki_app.start_agent_bridge(name=sock, permission_mode='exec')

    tout = b.handle('snapshot', {'mode': 'sample', 'strategy': 'temporal_outliers', 'n_samples': 2, 'tile_size': 32})
    assert tout['tiles'][0]['axis_positions']['T'] == 4

    # 2. Switch to 2D calibrated nuclei for explore + review_objects + branches + manual edit detection
    _open_calibrated_nuclei(tiki_app, 'nuclei2.tif')
    exp = b.handle(
        'explore_parameters',
        {
            'operation': 'threshold_segmentation',
            'strategy': 'grid',
            'param_space': {'sigma': [1.0], 'threshold_scale': [0.9, 1.1]},
            'max_candidates': 4,
            'add_top_k_layers': 2,
            'include_gallery': True,
        },
    )
    assert exp['evaluated'] == 2
    assert len(exp['added_layers']) == 2
    assert exp['metric_kind'] == 'proxy_unvalidated'
    assert exp['gallery_base64'] is not None

    # Review objects via unified request_annotation + per-object classification table in HumanFeedbackWindow
    rev = b.handle(
        'request_annotation',
        {'request_type': 'classify_objects', 'prompt': 'Check segmented nuclei', 'wait': False, 'show_ui': True},
    )
    assert rev['request_type'] == 'classify_objects'
    assert len(rev['target_label_ids']) >= 1
    fb_win = tiki_app.feedback_window
    assert fb_win is not None
    fb_win.select_request(rev['request_id'])
    assert fb_win.object_table.isVisible()
    first_lid = rev['target_label_ids'][0]
    combo = fb_win._object_combos[first_lid]
    combo.setCurrentIndex(combo.findData('merged_objects'))
    fb_win._resolve('completed', approved=True)
    resolved_obj = b.handle('get_feedback', {'request_id': rev['request_id']})
    assert resolved_obj['status'] == 'completed'
    assert resolved_obj['object_classifications'][str(first_lid)] == 'merged_objects'

    # Unified tiki_macro workflow branching & manual intervention detection
    br = b.handle('macro', {'action': 'create_branch', 'branch_name': 'alt_watershed', 'description': 'Test branch'})
    assert br['created'] is True
    assert b.handle('macro', {'action': 'branches'})['current_branch'] == 'alt_watershed'

    # Mark a layer manually modified and verify manual_interventions flags it non-batch-safe
    lbl_ly = next(ly for ly in tiki_app.windows.active.layers if type(ly).__name__ == 'Labels')
    metadata.bump_revision(lbl_ly, manual=True)
    mi = b.handle('macro', {'action': 'manual_interventions'})
    assert mi['has_manual_interventions'] is True
    assert mi['batch_safe'] is False

    # Assistant autonomy mode genuinely enforces pre-approval on consequential actions & exec
    tiki_app.set_agent_autonomy_mode('assistant')
    with pytest.raises(errors.TikiAgentError) as exc_auto:
        b.handle('action', {'method': 'threshold', 'params': {'lower': 300, 'upper': 2000}, 'record': False})
    assert exc_auto.value.code == errors.MANUAL_REVIEW_REQUIRED
    with pytest.raises(errors.TikiAgentError) as exc_exec_auto:
        b.handle('exec', {'code': 'x = 1', 'record': False})
    assert exc_exec_auto.value.code == errors.MANUAL_REVIEW_REQUIRED
    # Passing a completed approved_request_id satisfies the Assistant autonomy gate!
    ok_gated = b.handle('exec', {'code': 'x = 42\nprint(x)', 'record': False, 'approved_request_id': rev['request_id']})
    assert ok_gated['ok'] is True
    assert '42' in ok_gated['output']
    tiki_app.set_agent_autonomy_mode('collaborative')

    # Structured error over raw _dispatch_raw preserves code & corrective actions
    bad_resp = b._dispatch_raw(
        json.dumps({'id': 99, 'token': b.token, 'method': 'snapshot', 'params': {'max_size': 99999}}).encode('utf-8')
    )
    assert bad_resp['ok'] is False
    assert bad_resp['error_detail']['code'] == errors.RESOURCE_BUDGET_EXCEEDED
    assert len(bad_resp['error_detail']['corrective_actions']) >= 1


def test_robust_llm_control_guards_distill_unbound_and_repro_bundle(tiki_app, tmp_path):
    # Open two windows to verify explicit window targeting + expected_revision guard
    yy, xx = np.mgrid[0:64, 0:64]
    data_a = np.zeros((64, 64), dtype=np.uint16)
    data_a[((yy - 22) ** 2 + (xx - 22) ** 2) <= 8**2] = 900
    data_a[((yy - 44) ** 2 + (xx - 44) ** 2) <= 8**2] = 950
    data_a[0:6, 0:6] = 900  # border object to verify clear_border_labels
    ax = axes_mod.AxesInfo(
        [axes_mod.Axis('Y', 64, 0.5, 'µm'), axes_mod.Axis('X', 64, 0.5, 'µm')],
        source='test',
        confident=True,
    )
    tiki_app.open_data(data_a, 'sample_a.tif', axes=ax)
    _open_calibrated_nuclei(tiki_app, 'sample_b.tif')
    assert tiki_app.windows.active.title == 'sample_b.tif'

    b = tiki_app.start_agent_bridge(name=f'tiki-test-{uuid.uuid4().hex[:8]}', permission_mode='exec')

    # 1. Self-correcting signature error on bad kwarg name
    with pytest.raises(errors.TikiAgentError) as exc_sig:
        b.handle('action', {'method': 'auto_threshold', 'params': {'bogus_kwarg': 123}, 'window': 'sample_a.tif'})
    assert exc_sig.value.code == errors.INVALID_PARAMETER
    assert 'method' in exc_sig.value.structured.expected['valid_params']

    # 2. Optimistic concurrency expected_revision guard blocks stale edit
    with pytest.raises(errors.TikiAgentError) as exc_rev:
        b.handle('action', {'method': 'auto_threshold', 'params': {'method': 'Otsu'}, 'window': 'sample_a.tif', 'expected_revision': 99})
    assert exc_rev.value.code == errors.STALE_REVISION

    # 3. Full zero-tiki_exec segmentation pipeline purely via safe tiki_action + explicit window targeting!
    b.handle('checkpoint', {'action': 'save', 'name': 'raw', 'window': 'sample_a.tif'})
    r1 = b.handle('action', {'method': 'auto_threshold', 'params': {'method': 'Otsu', 'split': True}, 'window': 'sample_a.tif', 'expected_revision': 0})
    assert r1['active_window'] == 'sample_a.tif'
    b.handle('action', {'method': 'fill_holes', 'params': {}, 'window': 'sample_a.tif'})
    b.handle('action', {'method': 'watershed', 'params': {'min_distance': 4.0}, 'window': 'sample_a.tif'})
    b.handle('action', {'method': 'clear_border_labels', 'params': {}, 'window': 'sample_a.tif'})
    b.handle('action', {'method': 'analyze_particles', 'params': {}, 'window': 'sample_a.tif'})

    # Border object removed -> exactly 2 interior objects measured
    res_tbl = b.handle('results', {'action': 'get'})
    assert res_tbl['row_count'] == 2

    # 4. Distill clean macro drops earlier failed attempt cleanly and verifies via fresh replay with exact numeric Results check!
    distilled = b.handle('macro', {'action': 'distill', 'apply': True})
    assert distilled['applied_to_recorder'] is True
    assert distilled['steps_kept'] == 5
    assert distilled['unbound_names'] == []
    assert 'auto_threshold' in distilled['code']
    assert 'clear_border_labels' in distilled['code']

    replay = b.handle('macro', {'action': 'replay', 'checkpoint_name': 'raw', 'seeds': {'numpy': 42, 'python': 42}})
    assert replay['verified'] is True
    assert replay['results_comparison']['matched'] is True
    assert replay['results_comparison']['expected_rows'] == 2

    # 5. One-call reproducibility bundle export
    bundle_dir = tmp_path / 'repro_bundle'
    bundle = b.handle('macro', {'action': 'export_bundle', 'path': str(bundle_dir), 'seeds': {'numpy': 42}, 'run_replay': True, 'checkpoint_name': 'raw'})
    assert bundle['replay_verified'] is True
    assert (bundle_dir / 'workflow.py').is_file()
    assert (bundle_dir / 'workflow_manifest.json').is_file()
    assert (bundle_dir / 'methods.md').is_file()
    assert (bundle_dir / 'replay_verification.json').is_file()
    assert '_tiki_np.random.seed(42)' in (bundle_dir / 'workflow.py').read_text(encoding='utf-8')

    # 6. Hidden session-namespace variable detection in tiki_exec + macro verify
    b.handle('exec', {'code': 'secret_thr = 500', 'record': False})
    leaky = b.handle('exec', {'code': 'tiki.threshold(secret_thr, 2000)', 'record': True})
    assert 'secret_thr' in leaky.get('unbound_names', [])
    assert 'reproducibility_warning' in leaky
    ver = b.handle('macro', {'action': 'verify'})
    assert ver['valid'] is False
    assert 'secret_thr' in ver['unbound_names']


def test_atomic_pipeline_rollback_auto_baseline_checkpoint_distill_and_batch_cli(tiki_app, tmp_path):
    from tiki import io as tiki_io
    from tiki import reproducibility as repro_mod

    yy, xx = np.mgrid[0:64, 0:64]
    img = np.zeros((64, 64), dtype=np.uint16)
    img[((yy - 20) ** 2 + (xx - 20) ** 2) <= 7**2] = 900
    img[((yy - 44) ** 2 + (xx - 44) ** 2) <= 7**2] = 950
    ax = axes_mod.AxesInfo(
        [axes_mod.Axis('Y', 64, 0.5, 'µm'), axes_mod.Axis('X', 64, 0.5, 'µm')],
        source='test',
        confident=True,
    )
    tiki_app.open_data(img, 'auto_base.tif', axes=ax)
    b = tiki_app.start_agent_bridge(name=f'tiki-test-{uuid.uuid4().hex[:8]}', permission_mode='exec')

    # 1. tiki_state(window=...) + top-level active_layer/active_revision
    st = b.handle('state', {'window': 'auto_base.tif', 'include_stats': False})
    assert len(st['windows']) == 1
    assert st['active_layer'] == 'auto_base.tif'
    assert st['active_revision'] == 0

    # 2. Mid-pipeline failure in tiki_action(steps=...) atomically rolls back step 0
    with pytest.raises(errors.TikiAgentError) as exc_pipe:
        b.handle('action', {
            'steps': [
                {'method': 'auto_threshold', 'params': {'method': 'Otsu'}},
                {'method': 'watershed', 'params': {'bad_param': 99}},
            ],
            'window': 'auto_base.tif',
            'rollback_on_error': True,
        })
    assert exc_pipe.value.code == errors.INVALID_PARAMETER
    assert exc_pipe.value.structured.current_state['failed_step_index'] == 1
    assert exc_pipe.value.structured.current_state['rolled_back'] is True
    assert [ly.name for ly in tiki_app.windows.active.layers] == ['auto_base.tif']

    # 3. Mid-script exception in tiki_exec atomically rolls back partial layer mutation
    bad_exec = b.handle('exec', {
        'code': 'tiki.auto_threshold("Otsu")\nraise RuntimeError("boom after mutate")',
        'rollback_on_error': True,
    })
    assert bad_exec['ok'] is False
    assert bad_exec['rolled_back'] is True
    assert [ly.name for ly in tiki_app.windows.active.layers] == ['auto_base.tif']
    assert len(b.unrecorded_mutations) == 0

    # 4. Single-turn multi-step pipeline WITHOUT manual 'raw' checkpoint -> auto-baseline enables clean replay!
    pipe_res = b.handle('action', {
        'steps': [
            {'method': 'auto_threshold', 'params': {'method': 'Otsu', 'split': True}},
            {'method': 'fill_holes', 'params': {}},
            {'method': 'watershed', 'params': {'min_distance': 4.0}},
            {'method': 'analyze_particles', 'params': {}},
        ],
        'window': 'auto_base.tif',
        'expected_revision': 0,
    })
    assert pipe_res['ok'] is True
    assert pipe_res['steps_executed'] == 4
    assert pipe_res['active_layer'] is not None
    assert 'auto_base.tif' in b.handle('state', {'include_stats': False})['auto_baselines']

    replay_auto = b.handle('macro', {'action': 'replay'})
    assert replay_auto['verified'] is True
    assert replay_auto['baseline_source'] == 'auto_baseline'
    assert replay_auto['results_comparison']['matched'] is True
    assert replay_auto['results_comparison']['expected_rows'] == 2

    # 5. Checkpoint-aware distill drops exploratory branches reverted by checkpoint(restore)
    b.handle('checkpoint', {'action': 'save', 'name': 'branch_base'})
    b.handle('action', {'method': 'auto_threshold', 'params': {'method': 'Li'}})
    b.handle('checkpoint', {'action': 'restore', 'name': 'branch_base'})
    distilled = b.handle('macro', {'action': 'distill', 'apply': True})
    assert distilled['dropped']['reverted_by_checkpoint'] == 1
    assert "'Li'" not in distilled['code']
    assert "'Otsu'" in distilled['code']
    assert distilled['batch_portable'] is True

    # 6. Export bundle includes REPRODUCE.txt and CLI command; batch_run requires approval in collaborative mode
    ds_dir = tmp_path / 'dataset'
    ds_dir.mkdir()
    tiki_io.save_tiff(ds_dir / 'img1.tif', img, axes=ax)
    tiki_io.save_tiff(ds_dir / 'img2.tif', img, axes=ax)

    out_batch = tmp_path / 'batch_out'
    with pytest.raises(errors.TikiAgentError) as exc_batch:
        b.handle('macro', {'action': 'batch_run', 'input_dir': str(ds_dir), 'output_dir': str(out_batch)})
    assert exc_batch.value.code == errors.MANUAL_REVIEW_REQUIRED

    # Approve via feedback request and run batch_run
    req = b.handle('request_annotation', {
        'request_type': 'batch_approval',
        'prompt': 'Approve batch folder run?',
        'show_ui': False,
        'wait': False,
    })
    b._feedback_store.resolve_request(req['request_id'], status='completed', approved=True)
    batch_res = b.handle('macro', {
        'action': 'batch_run',
        'input_dir': str(ds_dir),
        'output_dir': str(out_batch),
        'approved_request_id': req['request_id'],
    })
    assert batch_res['ok'] is True
    assert batch_res['processed'] == 2
    assert (out_batch / 'Results.csv').is_file()

    # 7. Headless CLI runner replays exported workflow.py cleanly on the folder
    bundle_dir = tmp_path / 'bundle'
    bundle = b.handle('macro', {'action': 'export_bundle', 'path': str(bundle_dir), 'seeds': {'numpy': 7}})
    assert (bundle_dir / 'REPRODUCE.txt').is_file()
    assert '--run-macro workflow.py' in bundle['cli_replay_command']

    cli_out = tmp_path / 'cli_out'
    cli_res = repro_mod.run_workflow_cli(
        bundle_dir / 'workflow.py',
        [ds_dir],
        output_dir=cli_out,
        seed=7,
        app=tiki_app,
    )
    assert cli_res['ok'] is True
    assert cli_res['processed'] == 2
    assert cli_res['results_csv'] is not None
    assert (cli_out / 'Results.csv').is_file()


def test_hitl_annotation_helpers_active_learning_shortcuts_and_exports(tiki_app, tmp_path):
    from napari.layers import Labels, Points

    from tiki import hitl as hitl_mod
    from tiki import io as tiki_io

    yy, xx = np.mgrid[0:100, 0:100]
    img = np.full((100, 100), 20, dtype=np.uint16)
    lbl = np.zeros((100, 100), dtype=np.int32)

    # Object 1 & 2: clean bright round nuclei (radius 8)
    m1 = ((yy - 20) ** 2 + (xx - 20) ** 2) <= 8**2
    m2 = ((yy - 20) ** 2 + (xx - 60) ** 2) <= 8**2
    # Object 3: merged peanut of two overlapping nuclei (low solidity + large area)
    m3 = (((yy - 68) ** 2 + (xx - 30) ** 2) <= 9**2) | (((yy - 68) ** 2 + (xx - 45) ** 2) <= 9**2)
    # Object 4: tiny dim false-positive artefact (radius 3)
    m4 = ((yy - 72) ** 2 + (xx - 80) ** 2) <= 3**2

    img[m1] = 900
    img[m2] = 920
    img[m3] = 880
    img[m4] = 240
    lbl[m1] = 1
    lbl[m2] = 2
    lbl[m3] = 3
    lbl[m4] = 4

    ax = axes_mod.AxesInfo(
        [axes_mod.Axis('Y', 100, 0.5, 'µm'), axes_mod.Axis('X', 100, 0.5, 'µm')],
        source='test',
        confident=True,
    )
    v = tiki_app.open_data(img, 'hitl_sample.tif', axes=ax)
    v.add_layer(Labels(lbl, name='hitl_sample.tif labels', metadata={'axes': ax.to_dict()}, scale=(0.5, 0.5)))

    b = tiki_app.start_agent_bridge(name=f'tiki-test-{uuid.uuid4().hex[:8]}', permission_mode='api')

    # 1. Active-learning select_uncertain_objects flags merged peanut (#3) & tiny dim artefact (#4)
    unc = b.handle('action', {'method': 'select_uncertain_objects', 'params': {'max_objects': 4}, 'record': False})
    ranked_objs = unc['result']['objects']
    top2_ids = {ranked_objs[0]['label_id'], ranked_objs[1]['label_id']}
    assert top2_ids == {3, 4}
    obj3 = next(o for o in ranked_objs if o['label_id'] == 3)
    assert any('merge' in r for r in obj3['reasons'])

    # 2. classify_objects uses active learning by default + highlights callouts on canvas (excluded from state)
    rev = b.handle('request_annotation', {
        'request_type': 'classify_objects',
        'prompt': 'Triage flagged objects',
        'auto_arm': True,
        'show_ui': True,
        'wait': False,
    })
    assert rev['selection_strategy'] == 'active_learning_uncertain'
    assert hitl_mod.AI_FOCUS_POINTS_NAME in v.layers
    # Temporary preview overlay must NOT pollute tiki_state layer list
    st_layers = [ly['name'] for ly in b.handle('state', {'include_stats': False})['windows'][0]['layers']]
    assert hitl_mod.AI_FOCUS_POINTS_NAME not in st_layers

    # 3. HumanFeedbackWindow keyboard shortcuts + click-to-zoom classify objects cleanly
    fb_win = tiki_app.feedback_window
    fb_win.select_request(rev['request_id'])
    assert fb_win.object_table.isVisible()
    for r_idx, row_obj in enumerate(fb_win._object_rows):
        fb_win.object_table.setCurrentCell(r_idx, 0)
        lid = int(row_obj['label_id'])
        if lid == 3:
            assert fb_win.classify_current_object_shortcut('merged_objects') is True
        elif lid == 4:
            assert fb_win.classify_current_object_shortcut('false_positive') is True
        elif lid == 1:
            assert fb_win.classify_current_object_shortcut('positive_example') is True
    fb_win._resolve('completed', approved=True)

    # 4. apply_object_feedback drops FP (#4) and splits merged peanut (#3) locally -> 4 clean objects
    applied = b.handle('action', {
        'method': 'apply_object_feedback',
        'params': {'request_id': rev['request_id'], 'labels_layer': 'hitl_sample.tif labels', 'min_distance': 5.0},
    })
    res_app = applied['result']
    assert res_app['removed_ids'] == [4]
    assert '3' in res_app['split_objects']
    assert len(res_app['split_objects']['3']) == 2
    assert res_app['objects_after'] == 4

    # 5. filter_objects_by_examples trains few-shot classifier from human examples (#1 pos vs #4 FP)
    filt = b.handle('action', {
        'method': 'filter_objects_by_examples',
        'params': {'request_id': rev['request_id'], 'labels_layer': 'hitl_sample.tif labels'},
    })
    assert 1 in filt['result']['kept_ids']
    assert 2 in filt['result']['kept_ids']
    assert 4 in filt['result']['rejected_ids']

    # 6. Auto-armed color-coded annotation layer + multi-category auto-capture + intensity summary
    pt_req = b.handle('request_annotation', {
        'request_type': 'points',
        'prompt': 'Mark positive nuclei and background',
        'auto_arm': True,
        'show_ui': True,
        'wait': False,
    })
    assert pt_req['armed_tool']['armed'] is True
    armed_name = pt_req['armed_tool']['layer']
    assert armed_name in v.layers
    v.layers[armed_name].data = np.array([[20.0, 20.0], [20.0, 60.0]])
    # Also add a color-coded background annotation layer
    bg_ly = Points(
        np.array([[5.0, 5.0], [95.0, 95.0]]),
        name='TIKI Annotation: background',
        metadata={'tiki_annotation_category': 'background'},
        scale=(0.5, 0.5),
    )
    v.add_layer(bg_ly)
    fb_win.select_request(pt_req['request_id'])
    fb_win._resolve('completed', approved=True)

    got_fb = b.handle('get_feedback', {'request_id': pt_req['request_id'], 'summarize_intensities': True})
    assert got_fb['status'] == 'completed'
    cats_captured = {a['category'] for a in got_fb['annotations']}
    assert {'positive_example', 'background'} <= cats_captured
    isumm = got_fb['intensity_summary']
    assert isumm['suggested_threshold'] is not None
    assert 50.0 < isumm['suggested_threshold'] < 850.0
    assert isumm['separation_margin'] > 500.0

    # 7. annotations_to_reference_mask produces calibrated Labels layer for parameter exploration
    ref_res = b.handle('action', {
        'method': 'annotations_to_reference_mask',
        'params': {'request_id': pt_req['request_id'], 'point_radius': 4},
    })
    assert ref_res['result']['object_count'] == 2
    assert ref_res['result']['output_layer'] in v.layers

    # 8. Export annotations to GeoJSON, CSV, and calibrated Labels TIFF
    gj_path = tmp_path / 'anns.geojson'
    csv_path = tmp_path / 'anns.csv'
    tif_path = tmp_path / 'anns_mask.tif'
    ex_gj = b.handle('get_feedback', {
        'request_id': pt_req['request_id'],
        'export_path': str(gj_path),
        'export_format': 'geojson',
    })
    assert ex_gj['exported']['feature_count'] >= 2
    gj_data = json.loads(gj_path.read_text(encoding='utf-8'))
    assert gj_data['type'] == 'FeatureCollection'

    b.handle('action', {'method': 'export_annotations', 'params': {'path': str(csv_path), 'fmt': 'csv', 'request_id': rev['request_id']}, 'record': False})
    assert 'object_classification' in csv_path.read_text(encoding='utf-8')

    b.handle('action', {'method': 'export_annotations', 'params': {'path': str(tif_path), 'fmt': 'labels_tiff', 'request_id': pt_req['request_id']}, 'record': False})
    loaded_mask, _ = tiki_io.read_multi(tif_path)[0]
    assert int(np.count_nonzero(np.unique(loaded_mask) > 0)) >= 2

    # 9. Clearing visual callouts removes temporary preview layers cleanly
    b.handle('action', {'method': 'highlight_objects', 'params': {'clear': True}, 'record': False})
    assert hitl_mod.AI_FOCUS_POINTS_NAME not in v.layers


def test_live_focus_human_agent_attribution_and_clean_pipeline_output(tiki_app):
    from napari.layers import Shapes

    yy, xx = np.mgrid[0:64, 0:64]
    img = np.zeros((64, 64), dtype=np.uint16)
    img[((yy - 24) ** 2 + (xx - 24) ** 2) <= 8**2] = 900
    img[((yy - 44) ** 2 + (xx - 44) ** 2) <= 8**2] = 950
    v = tiki_app.open_data(img, 'focus_test.tif')
    b = tiki_app.start_agent_bridge(name=f'tiki-test-{uuid.uuid4().hex[:8]}', permission_mode='api')

    # Simulate human drawing an ellipse ROI on the canvas (outside bridge call -> actor='human')
    roi_ly = Shapes(name='ROI')
    v.add_layer(roi_ly)
    roi_ly.add_ellipses(np.array([[[16, 16], [16, 32], [32, 32], [32, 16]]], dtype=float))

    # Run a clean 3-step pipeline with keep_intermediates=False & output_name='clean_nuclei'
    res1 = b.handle('action', {
        'steps': [
            {'method': 'auto_threshold', 'params': {'method': 'Otsu'}},
            {'method': 'fill_holes', 'params': {}},
            {'method': 'watershed', 'params': {'min_distance': 4.0}},
        ],
        'window': 'focus_test.tif',
        'keep_intermediates': False,
        'output_name': 'clean_nuclei',
        'replace_output': True,
        'record': False,
    })
    assert res1['results'][-1] == 'clean_nuclei'
    # Re-running with replace_output=True updates in place without creating duplicates
    b.handle('action', {
        'steps': [
            {'method': 'auto_threshold', 'params': {'method': 'Otsu'}},
            {'method': 'watershed', 'params': {'min_distance': 5.0}},
        ],
        'window': 'focus_test.tif',
        'keep_intermediates': False,
        'output_name': 'clean_nuclei',
        'replace_output': True,
        'record': False,
    })
    layer_names = [ly.name for ly in v.layers]
    assert layer_names.count('clean_nuclei') == 1
    assert not any('filled' in n for n in layer_names)

    # tiki_state surfaces live_focus with canvas_selection AND human vs agent attribution
    st = b.handle('state', {'window': 'focus_test.tif'})
    lf = st['live_focus']
    assert lf['active_window'] == 'focus_test.tif'
    assert len(lf['canvas_selection']['shapes']) == 1
    assert lf['canvas_selection']['shapes'][0]['shape_type'] == 'ellipse'
    assert lf['canvas_selection']['shapes'][0]['bbox_yx'] == [16, 16, 32, 32]
    assert lf['last_human_event'] is not None
    assert lf['last_human_event']['actor_role'] == 'human'
    assert lf['last_human_event']['action'] == 'roi_drawn'
    roles = {ev['actor_role'] for ev in lf['recent_events']}
    assert {'human', 'agent'} <= roles

    # Toolbar 'Send Selection' button submits selection cleanly and exposes it in live_focus
    assert not tiki_app.submit_selection_btn.isHidden()
    sent = tiki_app.submit_selection_to_agent()
    assert sent is not None and sent['window'] == 'focus_test.tif'
    assert len(sent['shapes']) == 1
    st2 = b.handle('state', {'window': 'focus_test.tif'})
    sub = st2['live_focus']['last_submitted_selection']
    assert sub is not None
    assert sub['actor_role'] == 'human'
    assert sub['action'] == 'submit_selection'
    assert sub['params']['window'] == 'focus_test.tif'





