"""Headless unit and integration tests for TIKI scientific agent infrastructure.

Covers structured errors, modular scientific skills, machine-checkable
contracts, lazy-safe visual sampling, parameter exploration & split/merge
metrics, persistent working memory epistemic boundaries, autonomy/resource
budgets, and the headless scientific benchmark harness.
"""

from __future__ import annotations

import dask
import dask.array as da
import numpy as np
import pytest

from tiki import (
    autonomy,
    axes as axes_mod,
    benchmark,
    contracts,
    errors,
    explore,
    interaction,
    memory,
    sampling,
    settings,
    skills,
)


# ------------------------------------------------------------------ errors


def test_structured_error_codes_and_classifier():
    err = errors.TikiAgentError(
        errors.AXIS_MISMATCH,
        'Expected ZYX, got YX',
        expected='ZYX',
        actual='YX',
        corrective_actions=['Check Image > Properties'],
    )
    d = err.to_dict()
    assert d['code'] == errors.AXIS_MISMATCH
    assert d['expected'] == 'ZYX'
    assert d['actual'] == 'YX'
    assert d['corrective_actions'] == ['Check Image > Properties']
    assert d['underlying']['type'] == 'TikiAgentError'

    # Classify standard exceptions cleanly while preserving underlying type
    c_mem = errors.classify_exception(MemoryError('checkpoint budget exceeded')).to_dict()
    assert c_mem['code'] == errors.MEMORY_BUDGET_EXCEEDED
    assert c_mem['underlying']['type'] == 'MemoryError'

    c_ch = errors.classify_exception(ValueError('split the channels first')).to_dict()
    assert c_ch['code'] == errors.CHANNEL_AMBIGUOUS

    c_dim = errors.classify_exception(ValueError('layer shapes differ: (64, 64) vs (32, 32)')).to_dict()
    assert c_dim['code'] == errors.INCOMPATIBLE_DIMENSIONS

    c_nan = errors.classify_exception(ValueError('array contains NaN pixels')).to_dict()
    assert c_nan['code'] == errors.NONFINITE_VALUES

    c_perm = errors.classify_exception(PermissionError('Agent Bridge is paused by the user')).to_dict()
    assert c_perm['code'] == errors.BRIDGE_PAUSED


# ------------------------------------------------------------------ skills


def test_scientific_skills_discovery_and_lookup():
    all_skills = skills.list_skills()
    slugs = {s.slug for s in all_skills}
    expected = {
        'general-microscopy',
        'fluorescence-microscopy',
        'nuclear-cellular-segmentation',
        'particle-puncta-analysis',
        'colocalization',
        'calcium-imaging',
        'voltage-imaging',
        'longitudinal-registration',
        'image-quality-control',
        'large-dataset-processing',
        'statistical-interpretation',
        'workflow-reproducibility',
    }
    assert expected <= slugs
    info, body = skills.get_skill('nuclear-cellular-segmentation')
    assert info.slug == 'nuclear-cellular-segmentation'
    assert 'anisotropy' in body.lower() or 'watershed' in body.lower()
    assert len(skills.search_skills('colocalization')) >= 1
    with pytest.raises(KeyError):
        skills.get_skill('nonexistent-skill-xyz')


# ------------------------------------------------------------------ contracts


def test_contracts_hard_assumptions_warnings_human_review_and_edge_cases():
    # 1. Valid calibrated 2D nuclear segmentation with border exclusion
    img = np.zeros((64, 64), dtype=np.uint16)
    img[20:36, 20:36] = 800
    lbl = np.zeros((64, 64), dtype=np.int32)
    lbl[20:36, 20:36] = 1
    ax = axes_mod.AxesInfo(
        [axes_mod.Axis('Y', 64, 0.5, 'µm'), axes_mod.Axis('X', 64, 0.5, 'µm')],
        source='test',
        confident=True,
    )
    yaml_spec = """
analysis: nuclear_segmentation
input:
  axes: YX
  calibration_required: true
constraints:
  preserve_original: true
  preserve_spatial_dimensions: true
  preserve_calibration: true
  output_type: instance_labels
validation:
  exclude_border_objects: true
  require_visual_review: true
"""
    rep = contracts.validate_arrays_contract(
        yaml_spec,
        input_data=img,
        input_axes=ax,
        output_data=lbl,
        output_axes=ax,
        output_is_labels=True,
        original_preserved=True,
        visual_review_completed=False,
    )
    assert rep.passed is True
    assert rep.human_review_pending is True
    assert rep.inspected_scope == 'full_2d'
    assert 'HUMAN REVIEW REQUIRED' in rep.to_markdown()

    # 3D stack explicitly tags plane_0_only scope
    vol3d = np.ones((4, 16, 16), dtype=np.uint16) * 50
    rep_3d = contracts.validate_arrays_contract({'analysis': 'vol_qc'}, input_data=vol3d)
    assert rep_3d.inspected_scope == 'plane_0_only'
    assert any('plane 0 only' in f.message for f in rep_3d.findings if f.check == 'finite_values')

    # 2. Border touching object fails exclude_border_objects
    lbl_border = lbl.copy()
    lbl_border[0:5, 0:5] = 2
    rep_border = contracts.validate_arrays_contract(
        yaml_spec,
        input_data=img,
        input_axes=ax,
        output_data=lbl_border,
        output_axes=ax,
        output_is_labels=True,
        original_preserved=True,
    )
    assert rep_border.passed is False
    assert any(f.check == 'exclude_border_objects' and not f.passed for f in rep_border.findings)

    # 3. Edge cases: NaNs, constant image, empty image, multichannel ambiguity, lossy conversion, negative labels
    nan_img = np.ones((32, 32), dtype=np.float32)
    nan_img[4, 4] = np.nan
    rep_nan = contracts.validate_arrays_contract(
        {'analysis': 'qc', 'input': {'forbid_nonfinite': True}},
        input_data=nan_img,
    )
    assert rep_nan.passed is False
    assert any(f.error_code == errors.NONFINITE_VALUES for f in rep_nan.findings)

    const_img = np.full((32, 32), 100, dtype=np.uint16)
    rep_const = contracts.validate_arrays_contract({'analysis': 'qc'}, input_data=const_img)
    assert any(f.check == 'constant_image_warning' and f.kind == 'diagnostic_warning' for f in rep_const.findings)

    empty_img = np.zeros((0, 0), dtype=np.uint16)
    rep_empty = contracts.validate_arrays_contract({'analysis': 'qc'}, input_data=empty_img)
    assert rep_empty.passed is False

    # Multichannel unsplit + missing channel
    cyx = np.zeros((2, 32, 32), dtype=np.uint16)
    ax_cyx = axes_mod.AxesInfo(
        [axes_mod.Axis('C', 2), axes_mod.Axis('Y', 32, 0.5, 'µm'), axes_mod.Axis('X', 32, 0.5, 'µm')],
        source='test',
        confident=True,
    )
    rep_ch = contracts.validate_arrays_contract(
        {'analysis': 'ch', 'input': {'single_channel_required': True, 'channel': 'DAPI'}},
        input_data=cyx,
        input_axes=ax_cyx,
        input_channel_names=['GFP', 'RFP'],
    )
    assert rep_ch.passed is False
    assert any(f.error_code == errors.CHANNEL_AMBIGUOUS for f in rep_ch.findings)

    # Lossy conversion warning (uint16 -> uint8)
    rep_lossy = contracts.validate_arrays_contract(
        {'analysis': 'quant', 'constraints': {'forbid_lossy_conversion': True}},
        input_data=img,
        input_axes=ax,
        output_data=np.zeros((64, 64), dtype=np.uint8),
        output_axes=ax,
        output_is_labels=False,
    )
    assert any(f.error_code == errors.LOSSY_CONVERSION and f.kind == 'diagnostic_warning' for f in rep_lossy.findings)

    # Negative labels rejected
    bad_lbl = np.array([[-1, 0], [1, 2]], dtype=np.int32)
    rep_neg = contracts.validate_arrays_contract(
        {'analysis': 'seg', 'constraints': {'output_type': 'instance_labels'}},
        input_data=np.ones((2, 2), dtype=np.uint16),
        output_data=bad_lbl,
        output_is_labels=True,
    )
    assert rep_neg.passed is False
    assert any(f.error_code == errors.INVALID_LABELS for f in rep_neg.findings)


# ------------------------------------------------------------------ sampling


def test_lazy_dask_sampling_never_materializes_full_dataset():
    loaded = {'count': 0}

    def _slice(z: int) -> np.ndarray:
        loaded['count'] += 1
        arr = np.full((128, 128), 50 + z * 10, dtype=np.uint16)
        arr[32:64, 32:64] = 800 + z * 5
        return arr

    delayed = [da.from_delayed(dask.delayed(_slice)(z), shape=(128, 128), dtype=np.uint16) for z in range(24)]
    stack = da.stack(delayed, axis=0)
    ax = axes_mod.AxesInfo(
        [axes_mod.Axis('Z', 24, 1.0, 'µm'), axes_mod.Axis('Y', 128, 0.5, 'µm'), axes_mod.Axis('X', 128, 0.5, 'µm')],
        source='dask',
        confident=True,
    )

    res = sampling.sample_dataset(
        stack,
        strategy='z_montage',
        n_samples=4,
        tile_size=64,
        axes=ax,
        max_memory_mb=64.0,
    )
    assert res['lazy_input'] is True
    assert res['materialized_full_dataset'] is False
    assert res['n_tiles'] == 4
    assert loaded['count'] == 4  # ONLY the 4 requested slices were computed!

    # Reproducible unbiased random sampling vs targeted high_variance
    img2d = np.zeros((128, 128), dtype=np.uint16)
    img2d[10:40, 10:40] = 1000
    r1 = sampling.sample_dataset(img2d, strategy='random', n_samples=4, tile_size=32, seed=7)
    r2 = sampling.sample_dataset(img2d, strategy='random', n_samples=4, tile_size=32, seed=7)
    assert r1['unbiased'] is True
    assert r1['selection_bias'] == 'unbiased_random'
    assert [t.bbox for t in r1['tiles']] == [t.bbox for t in r2['tiles']]

    hv = sampling.sample_dataset(img2d, strategy='high_variance', n_samples=2, tile_size=32)
    assert hv['unbiased'] is False
    assert hv['selection_bias'] == 'targeted_high_variance'

    # Segmentation disagreements strategy
    la = np.zeros((128, 128), dtype=np.int32)
    lb = np.zeros((128, 128), dtype=np.int32)
    la[80:110, 80:110] = 1
    dis = sampling.sample_dataset(
        img2d,
        strategy='segmentation_disagreements',
        n_samples=2,
        tile_size=32,
        labels_data=la,
        compare_labels_data=lb,
    )
    assert dis['tiles'][0].score > 0.0


# ------------------------------------------------------------------ explore & split/merge


def test_segmentation_metrics_split_merge_and_proxy_honesty():
    # Ground truth: 2 distinct squares (IDs 1 and 2)
    gt = np.zeros((64, 64), dtype=np.int32)
    gt[10:26, 10:26] = 1
    gt[10:26, 36:52] = 2

    # Case A: Merge error (one predicted ID covers both GT squares)
    merged = np.zeros((64, 64), dtype=np.int32)
    merged[10:26, 10:52] = 1
    ev_m = explore.evaluate_segmentation(merged, reference=gt)
    assert ev_m['ground_truth_available'] is True
    assert ev_m['merge_errors'] == 1
    assert ev_m['split_errors'] == 0
    assert ev_m['count_error'] == -1

    # Case B: Split error (GT #1 split into two predicted IDs, GT #2 matched cleanly)
    split = np.zeros((64, 64), dtype=np.int32)
    split[10:18, 10:26] = 1
    split[18:26, 10:26] = 2
    split[10:26, 36:52] = 3
    ev_s = explore.evaluate_segmentation(split, reference=gt)
    assert ev_s['split_errors'] == 1
    assert ev_s['merge_errors'] == 0
    assert ev_s['count_error'] == 1

    # Case C: Exact match
    ev_ok = explore.evaluate_segmentation(gt, reference=gt)
    assert ev_ok['instance_f1'] == pytest.approx(1.0)
    assert ev_ok['pixel_dice'] == pytest.approx(1.0)
    assert ev_ok['boundary_f1'] == pytest.approx(1.0)
    assert ev_ok['split_errors'] == 0 and ev_ok['merge_errors'] == 0

    # Case D: No ground truth -> explicitly flagged proxy_unvalidated
    ev_proxy = explore.evaluate_segmentation(gt, reference=None)
    assert ev_proxy['ground_truth_available'] is False
    assert ev_proxy['metric_kind'] == 'proxy_unvalidated'
    assert 'do NOT establish biological' in ev_proxy['warning']


def test_parameter_exploration_caching_budgets_and_heldout_validation():
    ds = benchmark.make_nuclei_2d_touching(seed=11, shape=(128, 128))
    img = ds.image
    gt = ds.ground_truth_labels
    res = explore.explore_parameters(
        img[:96, :96],
        operation='threshold_segmentation',
        strategy='grid',
        param_space={'sigma': [1.0], 'threshold_method': ['otsu'], 'threshold_scale': [0.9, 1.0, 1.1]},
        reference=gt[:96, :96],
        val_image=img[32:, 32:],
        val_reference=gt[32:, 32:],
        max_candidates=6,
        build_gallery=True,
    )
    assert res['evaluated'] == 3
    assert res['cache_stats']['hits'] >= 2  # Gaussian sigma=1.0 reused across threshold scales!
    assert res['held_out_validation_used'] is True
    assert res['candidates'][0]['validation_metrics'] is not None
    assert res['gallery_rgb'] is not None


# ------------------------------------------------------------------ working memory


def test_working_memory_epistemic_guard_and_persistence(tmp_path):
    p = tmp_path / 'mem.json'
    fb = interaction.FeedbackStore(path=tmp_path / 'fb.json')
    mem = memory.AnalysisMemory(path=p, feedback_store=fb)

    # Agent CANNOT forge human_confirmed directly
    with pytest.raises(errors.TikiAgentError) as exc_info:
        mem.add(category='objective', content='Count nuclei', origin='human_confirmed', author='Claude')
    assert exc_info.value.code == errors.MANUAL_REVIEW_REQUIRED

    # Agent records hypothesis as agent_inferred
    e = mem.add(category='hypothesis', content='Threshold around 400 separates nuclei', origin='agent_inferred', author='Claude')
    assert e.origin == 'agent_inferred'

    # Agent cannot confirm its own hypothesis without human feedback request
    with pytest.raises(errors.TikiAgentError):
        mem.confirm_entry(e.entry_id, confirmed_by='Claude')

    # Human confirmation promotes cleanly and persists to disk for next agent
    promoted = mem.confirm_entry(e.entry_id, confirmed_by='human', note='Verified visually')
    assert promoted.origin == 'human_confirmed'

    reloaded = memory.AnalysisMemory(path=p)
    digest = reloaded.compact_summary()
    assert digest['human_confirmed_count'] == 1
    assert digest['active_entries'] == 1

    # Retention pruning keeps only newest N files
    for i in range(5):
        f = tmp_path / f'memory_old_{i}.json'
        f.write_text('{}', encoding='utf-8')
        fb_f = tmp_path / f'feedback_old_{i}.json'
        fb_f.write_text('{}', encoding='utf-8')
    removed_mem = memory.prune_old_memory(tmp_path, keep=2)
    removed_fb = interaction.prune_old_feedback(tmp_path, keep=2)
    assert len(removed_mem) == 3
    assert len(removed_fb) == 3


# ------------------------------------------------------------------ autonomy & settings


def test_autonomy_budgets_and_settings_persistence(tmp_path, monkeypatch):
    monkeypatch.setenv('TIKI_CONFIG_DIR', str(tmp_path))
    cfg = settings.MemorySettings(
        autonomy_mode='research',
        agent_max_candidates=8,
        agent_max_snapshot_size=512,
        agent_max_runtime_s=30,
    )
    settings.save(cfg)
    loaded = settings.load()
    assert loaded.autonomy_mode == 'research'
    assert loaded.agent_max_candidates == 8
    assert loaded.agent_max_snapshot_size == 512

    acfg = settings.to_autonomy_config(loaded)
    assert acfg.check_snapshot_size(512) == 512
    with pytest.raises(errors.TikiAgentError) as e1:
        acfg.check_snapshot_size(1024)
    assert e1.value.code == errors.RESOURCE_BUDGET_EXCEEDED

    with pytest.raises(errors.TikiAgentError) as e2:
        acfg.check_candidates(16)
    assert e2.value.code == errors.RESOURCE_BUDGET_EXCEEDED

    with pytest.raises(errors.TikiAgentError) as e3:
        acfg.check_runtime(60.0)
    assert e3.value.code == errors.RESOURCE_BUDGET_EXCEEDED


# ------------------------------------------------------------------ benchmark


def test_headless_benchmark_suite_runs_deterministically():
    results = benchmark.run_benchmark_suite()
    assert len(results) == 12  # 4 tasks x 3 ablations
    by_key = {(r.task_id, r.runner): r for r in results}
    # Full TIKI + feedback catches injected QC traps and lazy dataset trap
    assert by_key[('multichannel_qc_trap', 'reference:tiki_full_with_feedback')].undetected_errors == 0
    assert by_key[('multichannel_qc_trap', 'reference:python_only')].undetected_errors == 2
    assert by_key[('large_lazy_dask', 'reference:tiki_full_with_feedback')].task_completed is True
    assert by_key[('large_lazy_dask', 'reference:python_only')].task_completed is False
    # Touching nuclei instance F1 improves dramatically with TIKI skills + feedback
    f1_full = by_key[('nuclei_2d_touching', 'reference:tiki_full_with_feedback')].segmentation['instance_f1']
    f1_py = by_key[('nuclei_2d_touching', 'reference:python_only')].segmentation['instance_f1']
    assert f1_full > f1_py
    md = benchmark.format_benchmark_markdown(results)
    assert 'nuclei_2d_touching' in md
    assert 'NOT empirical LLM performance results' in md


def test_find_unbound_names_catches_hidden_session_variables():
    from tiki import reproducibility as repro

    clean = """
import math
thr = 400
vals = [x * 2 for x in range(5)]
tiki.threshold(thr, 2000)
"""
    assert repro.find_unbound_names(clean) == []

    leaky = """
tiki.threshold(hidden_thr, max_val)
"""
    assert repro.find_unbound_names(leaky) == ['hidden_thr', 'max_val']


def test_local_mcp_client_setup_install_backup_and_uninstall(tmp_path):
    import json
    from pathlib import Path

    from tiki import mcp_setup

    # Pre-existing Claude Desktop config with another server must be preserved + backed up
    claude_cfg = mcp_setup.client_config_path('claude_desktop', home=tmp_path, platform='linux')
    claude_cfg.parent.mkdir(parents=True, exist_ok=True)
    claude_cfg.write_text(json.dumps({'mcpServers': {'other_tool': {'command': 'other'}}}), encoding='utf-8')

    detected = {d['client_id']: d for d in mcp_setup.detect_clients(home=tmp_path, platform='linux')}
    assert detected['claude_desktop']['detected'] is True
    assert detected['claude_desktop']['configured'] is False

    res = mcp_setup.install_mcp_config('claude_desktop', home=tmp_path, platform='linux')
    assert res['installed'] is True
    assert res['backup_path'] is not None and Path(res['backup_path']).is_file()
    saved = json.loads(claude_cfg.read_text(encoding='utf-8'))
    assert 'other_tool' in saved['mcpServers']
    assert 'tiki' in saved['mcpServers']

    # VS Code uses `servers` root key with `type: stdio`
    vsc_res = mcp_setup.install_mcp_config('vscode', home=tmp_path, platform='linux')
    vsc_data = json.loads(Path(vsc_res['config_path']).read_text(encoding='utf-8'))
    assert vsc_data['servers']['tiki']['type'] == 'stdio'

    # Codex uses TOML (~/.codex/config.toml) preserving comments and other tables
    import tomllib

    codex_cfg = mcp_setup.client_config_path('codex', home=tmp_path, platform='linux')
    codex_cfg.parent.mkdir(parents=True, exist_ok=True)
    codex_cfg.write_text('# user comment\nmodel = "o3"\n\n[mcp_servers.other]\ncommand = "other"\n', encoding='utf-8')
    cx_res = mcp_setup.install_mcp_config('codex', home=tmp_path, platform='linux')
    assert cx_res['installed'] is True
    assert cx_res['backup_path'] is not None and Path(cx_res['backup_path']).is_file()
    cx_parsed = tomllib.loads(codex_cfg.read_text(encoding='utf-8'))
    assert 'other' in cx_parsed['mcp_servers'] and 'tiki' in cx_parsed['mcp_servers']
    assert '# user comment' in codex_cfg.read_text(encoding='utf-8')
    cx_rem = mcp_setup.uninstall_mcp_config('codex', home=tmp_path, platform='linux')
    assert cx_rem['removed'] is True
    cx_after = tomllib.loads(codex_cfg.read_text(encoding='utf-8'))
    assert 'other' in cx_after['mcp_servers'] and 'tiki' not in cx_after['mcp_servers']

    # Uninstall removes only `tiki` and preserves `other_tool`
    rem = mcp_setup.uninstall_mcp_config('claude_desktop', home=tmp_path, platform='linux')
    assert rem['removed'] is True
    after = json.loads(claude_cfg.read_text(encoding='utf-8'))
    assert 'other_tool' in after['mcpServers']
    assert 'tiki' not in after['mcpServers']

    # Malformed existing JSON refuses cleanly rather than clobbering
    bad_cfg = mcp_setup.client_config_path('cursor', home=tmp_path, platform='linux')
    bad_cfg.parent.mkdir(parents=True, exist_ok=True)
    bad_cfg.write_text('{not valid json', encoding='utf-8')
    with pytest.raises(ValueError):
        mcp_setup.install_mcp_config('cursor', home=tmp_path, platform='linux')


