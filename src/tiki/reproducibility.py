"""Reproducible workflow management: Activity History vs. Workflow vs. Provenance.

Separates:
  A. Complete activity history (SessionLedger events)
  B. Accepted executable workflow (clean Python macro + reusable batch rules)
  C. Scientific provenance (versions, seeds, calibration, inputs, manual edits)

Provides workflow manifests, executable Python export, draft Methods text
generation, manual-intervention detection, branch management, revision
comparison, and fresh-state replay verification with output comparison.
"""

from __future__ import annotations

import ast
import builtins
import copy
import hashlib
import json
import platform
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import axes as axes_mod
from . import errors as err_mod
from . import metadata as meta_mod


def _utc_now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


_MACRO_PREDEFINED_NAMES: frozenset[str] = frozenset(dir(builtins)) | frozenset({
    'tiki',
    'np',
    '__name__',
    '__file__',
    'input_path',
    'output_dir',
    'scene_index',
    'scene_count',
    'scene_name',
})


def find_unbound_names(code: str, *, extra_defined: set[str] | frozenset[str] | None = None) -> list[str]:
    """Statically detect names referenced in ``code`` that are never defined in ``code``.

    Catches hidden session-namespace variables (e.g. a variable assigned in an
    unrecorded ``tiki_exec`` call) that would raise ``NameError`` on fresh replay.
    """
    try:
        tree = ast.parse(code, filename='<macro-scope>')
    except SyntaxError:
        return []

    defined: set[str] = set(_MACRO_PREDEFINED_NAMES)
    if extra_defined:
        defined.update(extra_defined)
    unbound: list[str] = []

    def _bind_target(target: ast.AST, scope: set[str]) -> None:
        if isinstance(target, ast.Name):
            scope.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                _bind_target(elt, scope)
        elif isinstance(target, ast.Starred):
            _bind_target(target.value, scope)

    def _visit(node: ast.AST, scope: set[str]) -> None:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                name = alias.asname or alias.name.split('.')[0]
                if name != '*':
                    scope.add(name)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope.add(node.name)
            fn_scope = set(scope)
            for arg in (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
                + ([node.args.vararg] if node.args.vararg else [])
                + ([node.args.kwarg] if node.args.kwarg else [])
            ):
                fn_scope.add(arg.arg)
            for d in list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]:
                _visit(d, scope)
            for stmt in node.body:
                _visit(stmt, fn_scope)
            return
        if isinstance(node, ast.ClassDef):
            scope.add(node.name)
            for b in node.bases:
                _visit(b, scope)
            cls_scope = set(scope)
            for stmt in node.body:
                _visit(stmt, cls_scope)
            return
        if isinstance(node, ast.Lambda):
            l_scope = set(scope)
            for arg in (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
                + ([node.args.vararg] if node.args.vararg else [])
                + ([node.args.kwarg] if node.args.kwarg else [])
            ):
                l_scope.add(arg.arg)
            _visit(node.body, l_scope)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            c_scope = set(scope)
            for gen in node.generators:
                _visit(gen.iter, c_scope)
                _bind_target(gen.target, c_scope)
                for cond in gen.ifs:
                    _visit(cond, c_scope)
            if isinstance(node, ast.DictComp):
                _visit(node.key, c_scope)
                _visit(node.value, c_scope)
            else:
                _visit(node.elt, c_scope)
            return
        if isinstance(node, ast.Assign):
            _visit(node.value, scope)
            for t in node.targets:
                if isinstance(t, (ast.Attribute, ast.Subscript)):
                    _visit(t, scope)
                else:
                    _bind_target(t, scope)
            return
        if isinstance(node, ast.AnnAssign):
            if node.value is not None:
                _visit(node.value, scope)
            if isinstance(node.target, ast.Name):
                scope.add(node.target.id)
            else:
                _visit(node.target, scope)
            return
        if isinstance(node, ast.AugAssign):
            _visit(node.value, scope)
            _visit(node.target, scope)
            return
        if isinstance(node, (ast.For, ast.AsyncFor)):
            _visit(node.iter, scope)
            _bind_target(node.target, scope)
            for stmt in node.body + node.orelse:
                _visit(stmt, scope)
            return
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                _visit(item.context_expr, scope)
                if item.optional_vars is not None:
                    _bind_target(item.optional_vars, scope)
            for stmt in node.body:
                _visit(stmt, scope)
            return
        if isinstance(node, ast.ExceptHandler):
            h_scope = set(scope)
            if node.name:
                h_scope.add(node.name)
            for stmt in node.body:
                _visit(stmt, h_scope)
            return
        if isinstance(node, ast.NamedExpr):
            _visit(node.value, scope)
            _bind_target(node.target, scope)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in scope and node.id not in unbound:
                unbound.append(node.id)
            return
        for child in ast.iter_child_nodes(node):
            _visit(child, scope)

    for stmt in tree.body:
        _visit(stmt, defined)
    return unbound


def distill_clean_macro(app: Any, *, preserve_windows: bool | None = None) -> dict[str, Any]:
    """Reconstruct a minimal, clean executable workflow from successful non-undone ledger events.

    Drops read-only queries, failed calls, mutations reverted by ``undo``, and
    abandoned exploratory branches rolled back via ``checkpoint(action="restore")``.
    Emits ``tiki.activate(...)`` only when steps span multiple distinct windows
    (or when ``preserve_windows=True``), keeping single-window workflows batch-portable.
    """
    from . import macros

    ledger = getattr(app, 'ledger', None)
    events = list(ledger.events) if ledger is not None else []
    kept_steps: list[dict[str, Any]] = []
    checkpoint_marks: dict[str, int] = {}
    dropped_counts = {
        'failed': 0,
        'readonly': 0,
        'undone': 0,
        'reverted_by_checkpoint': 0,
        'manual_non_replayable': 0,
    }

    for ev in events:
        if not ev.get('ok', True):
            dropped_counts['failed'] += 1
            continue
        action = str(ev.get('action', ''))
        source = str(ev.get('source', ''))
        params = ev.get('params') or {}

        if action == 'undo' or action == 'Undo':
            if kept_steps:
                kept_steps.pop()
                dropped_counts['undone'] += 1
            continue

        if source == 'bridge' and action == 'checkpoint':
            cp_act = str(params.get('action', '')).lower()
            cp_name = str(params.get('name') or 'default')
            if cp_act == 'save' and not params.get('layers'):
                checkpoint_marks[cp_name] = len(kept_steps)
            elif cp_act == 'restore' and cp_name in checkpoint_marks:
                mark = checkpoint_marks[cp_name]
                if len(kept_steps) > mark:
                    dropped_counts['reverted_by_checkpoint'] += len(kept_steps) - mark
                    del kept_steps[mark:]
                # Invalidate checkpoint marks that pointed past the restored point
                for k in list(checkpoint_marks):
                    if checkpoint_marks[k] > mark:
                        del checkpoint_marks[k]
            else:
                dropped_counts['readonly'] += 1
            continue

        if source == 'bridge' and action.startswith('action:'):
            if params.get('record') is False:
                continue
            target_win = params.get('window')
            steps_list = params.get('steps')
            if isinstance(steps_list, list) and steps_list:
                for step in steps_list:
                    if not isinstance(step, dict) or not step.get('method'):
                        continue
                    m = str(step['method']).strip()
                    kw = step.get('params') or {}
                    args_repr = ', '.join(f'{k}={v!r}' for k, v in kw.items())
                    kept_steps.append({
                        'seq': ev.get('seq'),
                        'kind': 'action',
                        'window': step.get('window', target_win),
                        'comment': step.get('comment') or params.get('comment'),
                        'code': f'tiki.{m}({args_repr})',
                    })
            else:
                method = action.split(':', 1)[1]
                kw = params.get('params') or {}
                args_repr = ', '.join(f'{k}={v!r}' for k, v in kw.items())
                kept_steps.append({
                    'seq': ev.get('seq'),
                    'kind': 'action',
                    'window': target_win,
                    'comment': params.get('comment'),
                    'code': f'tiki.{method}({args_repr})',
                })
        elif source == 'bridge' and action == 'exec':
            if params.get('record') is False:
                continue
            code = str(params.get('code', '')).strip()
            if code:
                kept_steps.append({
                    'seq': ev.get('seq'),
                    'kind': 'exec',
                    'window': params.get('window'),
                    'comment': params.get('comment'),
                    'code': code,
                })
        elif source == 'gui' and ev.get('mutated'):
            dropped_counts['manual_non_replayable'] += 1
        else:
            dropped_counts['readonly'] += 1

    distinct_windows = {s['window'] for s in kept_steps if s.get('window') is not None}
    emit_activate = bool(preserve_windows) if preserve_windows is not None else (len(distinct_windows) > 1)

    lines = [macros.MacroRecorderWindow.HEADER.rstrip(), '']
    last_win = None
    for step in kept_steps:
        if step.get('comment'):
            lines.append(f"# {step['comment']}")
        if emit_activate and step.get('window') is not None and step['window'] != last_win:
            lines.append(f"tiki.activate({step['window']!r})")
            last_win = step['window']
        lines.append(step['code'])
    manual = detect_manual_interventions(app)
    if manual['has_manual_interventions']:
        lines.append('')
        lines.append(f"# NOTE: {manual['summary']}")
    code = '\n'.join(lines).rstrip() + '\n'
    unbound = find_unbound_names(code)
    return {
        'code': code,
        'steps_kept': len(kept_steps),
        'dropped': dropped_counts,
        'distinct_windows': sorted(str(w) for w in distinct_windows),
        'batch_portable': (not emit_activate) and (not manual['has_manual_interventions']) and (not unbound),
        'unbound_names': unbound,
        'manual_interventions': manual,
    }


def collect_software_versions() -> dict[str, str]:
    """Collect versions of TIKI and core scientific Python packages without heavy imports."""
    versions: dict[str, str] = {
        'python': platform.python_version(),
        'platform': platform.platform(),
    }
    try:
        from . import updates

        versions['tiki'] = updates.current_version()
    except Exception:
        versions['tiki'] = '0.1.0'

    for mod_name in ('numpy', 'scipy', 'skimage', 'napari', 'tifffile', 'dask', 'zarr'):
        try:
            mod = __import__(mod_name)
            versions[mod_name] = str(getattr(mod, '__version__', 'unknown'))
        except Exception:
            pass
    return versions


def _file_sha256_prefix(path_str: str | None, max_bytes: int = 8 * 2**20) -> str | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_file():
        return None
    try:
        h = hashlib.sha256()
        remaining = max_bytes
        with p.open('rb') as fh:
            while remaining > 0:
                chunk = fh.read(min(65536, remaining))
                if not chunk:
                    break
                h.update(chunk)
                remaining -= len(chunk)
        return h.hexdigest()[:16]
    except OSError:
        return None


def detect_manual_interventions(app: Any) -> dict[str, Any]:
    """Identify image-specific, non-replayable manual interventions in the live session."""
    manual_events: list[dict[str, Any]] = []
    ledger = getattr(app, 'ledger', None)
    if ledger is not None:
        for ev in ledger.events:
            action = str(ev.get('action', ''))
            actor = str(ev.get('actor', ''))
            if action in ('label_paint', 'Clear', 'Clear Outside') or (
                actor == 'human' and ev.get('source') == 'gui' and ev.get('mutated')
            ):
                manual_events.append({
                    'seq': ev.get('seq'),
                    'timestamp': ev.get('timestamp'),
                    'action': action,
                    'actor': actor,
                    'layers': ev.get('layers') or [],
                    'replayable_in_batch': False,
                })

    manually_modified_layers: list[dict[str, Any]] = []
    for v in getattr(getattr(app, 'windows', None), 'viewers', ()):
        for ly in v.layers:
            if meta_mod.is_manually_modified(ly):
                manually_modified_layers.append({
                    'window': v.title,
                    **meta_mod.layer_ref(ly),
                    'replayable_in_batch': False,
                })

    image_specific_rois: list[dict[str, Any]] = []
    roi_mgr = getattr(app, 'roi_manager', None)
    if roi_mgr is not None:
        for i, r in enumerate(roi_mgr.rois):
            image_specific_rois.append({
                'index': i,
                'name': r.name,
                'kind': r.kind,
                'replayable_in_batch': False,
                'note': 'Hand-drawn ROI coordinates are tied to a specific image geometry unless derived algorithmically.',
            })

    has_non_replayable = bool(manual_events or manually_modified_layers)
    return {
        'has_manual_interventions': has_non_replayable,
        'batch_safe': not has_non_replayable,
        'manual_events': manual_events,
        'manually_modified_layers': manually_modified_layers,
        'image_specific_rois': image_specific_rois,
        'summary': (
            f'{len(manual_events)} manual GUI edit(s) and {len(manually_modified_layers)} '
            'manually modified layer(s) detected; treat these as image-specific rather than unattended batch rules.'
            if has_non_replayable
            else 'No non-replayable manual pixel/label edits detected.'
        ),
    }


@dataclass
class AnalysisBranch:
    """Named analysis branch referencing a saved checkpoint and macro state."""

    name: str
    parent_branch: str | None = None
    checkpoint_name: str | None = None
    description: str = ''
    macro_code: str = ''
    created_at: str = field(default_factory=_utc_now)
    parameters: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BranchManager:
    """Tracks alternative analysis branches on top of TIKI checkpoints."""

    def __init__(self) -> None:
        self._branches: dict[str, AnalysisBranch] = {
            'main': AnalysisBranch(name='main', description='Default session branch'),
        }
        self.current_branch: str = 'main'

    def create_branch(
        self,
        name: str,
        *,
        checkpoint_name: str | None = None,
        description: str = '',
        macro_code: str = '',
        parameters: dict[str, Any] | None = None,
    ) -> AnalysisBranch:
        key = str(name).strip()
        if not key:
            raise err_mod.TikiAgentError(err_mod.INVALID_PARAMETER, 'Branch name must be non-empty.')
        branch = AnalysisBranch(
            name=key,
            parent_branch=self.current_branch,
            checkpoint_name=checkpoint_name,
            description=description,
            macro_code=macro_code,
            parameters=dict(parameters or {}),
        )
        self._branches[key] = branch
        self.current_branch = key
        return branch

    def switch_branch(self, name: str) -> AnalysisBranch:
        key = str(name).strip()
        if key not in self._branches:
            raise err_mod.TikiAgentError(
                err_mod.INVALID_PARAMETER,
                f'Unknown branch {key!r}; available: {sorted(self._branches)}',
            )
        self.current_branch = key
        return self._branches[key]

    def list_branches(self) -> dict[str, Any]:
        return {
            'current_branch': self.current_branch,
            'branches': [b.to_dict() for b in self._branches.values()],
        }


def _collect_input_identities(app: Any) -> list[dict[str, Any]]:
    from napari.layers import Image

    from . import roi as roi_mod

    inputs: list[dict[str, Any]] = []
    for v in getattr(getattr(app, 'windows', None), 'viewers', ()):
        for ly in v.layers:
            if not isinstance(ly, Image) or ly.name in roi_mod.PREVIEW_NAMES:
                continue
            meta = dict(getattr(ly, 'metadata', {}) or {})
            ax = axes_mod.get(ly)
            src_path = meta.get('path') or meta.get('source')
            inputs.append({
                'window': v.title,
                'layer_name': ly.name,
                **meta_mod.layer_ref(ly),
                'shape': [int(s) for s in ly.data.shape],
                'dtype': str(ly.data.dtype),
                'axes': ax.roles,
                'steps': [a.step for a in ax.axes],
                'units': [a.unit for a in ax.axes],
                'source_path': str(src_path) if src_path else None,
                'source_sha256_prefix': _file_sha256_prefix(str(src_path)) if src_path else None,
                'channel_names': list(meta.get('channel_names') or []),
            })
    return inputs


def build_workflow_manifest(
    app: Any,
    *,
    seeds: dict[str, int] | None = None,
    model_identities: list[dict[str, Any]] | None = None,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a complete structured manifest separating History, Workflow, and Provenance."""
    from . import macros

    bridge = getattr(app, 'agent_bridge', None)
    rec = getattr(app, 'recorder_window', None)
    macro_code = rec.code() if rec is not None else macros.MacroRecorderWindow.HEADER
    ledger = getattr(app, 'ledger', None)
    memory = getattr(app, 'analysis_memory', None)
    feedback = getattr(app, 'feedback_store', None)
    branches = getattr(app, 'branch_manager', None)
    manual = detect_manual_interventions(app)
    repro_status = bridge._reproducibility_status() if bridge is not None else {
        'reproducible': False,
        'macro_verified': False,
        'unrecorded_mutations': 0,
    }

    return {
        'schema_version': 1,
        'generated_at': _utc_now(),
        'activity_history': {
            'session_id': ledger.session_id if ledger is not None else None,
            'ledger_path': str(ledger.path) if ledger is not None else None,
            'event_count': len(ledger) if ledger is not None else 0,
            'recent_actions': [
                {'seq': e.get('seq'), 'actor': e.get('actor'), 'action': e.get('action'), 'ok': e.get('ok')}
                for e in (ledger.events[-20:] if ledger is not None else [])
            ],
        },
        'accepted_workflow': {
            'macro_code': macro_code,
            'macro_sha256': hashlib.sha256(macro_code.encode('utf-8')).hexdigest(),
            'macro_lines': len(macro_code.splitlines()),
            'parameters': dict(parameters or {}),
            'batch_safe': manual['batch_safe'],
            'reusable_batch_rules': not manual['has_manual_interventions'],
            'verification': repro_status,
        },
        'scientific_provenance': {
            'software_versions': collect_software_versions(),
            'inputs': _collect_input_identities(app),
            'random_seeds': dict(seeds or {}),
            'model_identities': list(model_identities or []),
            'manual_interventions': manual,
            'working_memory': memory.compact_summary() if memory is not None else None,
            'human_feedback_summary': {
                'total_requests': len(feedback.list_requests()),
                'total_annotations': len(feedback.list_annotations()),
            } if feedback is not None else None,
            'branches': branches.list_branches() if branches is not None else None,
        },
    }


def export_executable_python(
    app: Any,
    *,
    path: str | Path | None = None,
    seeds: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Export the accepted workflow as an executable Python script with provenance header."""
    manifest = build_workflow_manifest(app, seeds=seeds)
    vers = manifest['scientific_provenance']['software_versions']
    manual = manifest['scientific_provenance']['manual_interventions']
    repro = manifest['accepted_workflow']['verification']
    code = manifest['accepted_workflow']['macro_code']

    header_lines = [
        '"""TIKI Reproducible Workflow Export',
        f"Generated: {manifest['generated_at']}",
        f"TIKI: {vers.get('tiki', 'unknown')} | Python: {vers.get('python', 'unknown')} | "
        f"napari: {vers.get('napari', 'unknown')} | NumPy: {vers.get('numpy', 'unknown')} | "
        f"scikit-image: {vers.get('skimage', 'unknown')}",
        f"Verified replay: {bool(repro.get('macro_verified', False))} | "
        f"Batch-safe (no manual edits): {manual['batch_safe']}",
    ]
    if seeds:
        header_lines.append(f'Random seeds: {json.dumps(seeds, sort_keys=True)}')
    if manual['has_manual_interventions']:
        header_lines.append(f"WARNING: {manual['summary']}")
    header_lines.append('"""')
    header_lines.append('')
    if seeds:
        header_lines.append('import random as _tiki_random')
        header_lines.append('import numpy as _tiki_np')
        if 'python' in seeds:
            header_lines.append(f"_tiki_random.seed({int(seeds['python'])})")
        if 'numpy' in seeds:
            header_lines.append(f"_tiki_np.random.seed({int(seeds['numpy'])})")
        header_lines.append('')
    full_script = '\n'.join(header_lines) + code.rstrip() + '\n'

    out_path = None
    if path is not None:
        p = Path(path).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(full_script, encoding='utf-8')
        out_path = str(p)
    return {
        'path': out_path,
        'code': full_script,
        'batch_safe': manual['batch_safe'],
        'manual_interventions': manual,
    }


def generate_draft_methods(
    app: Any,
    *,
    seeds: dict[str, int] | None = None,
) -> str:
    """Generate a concise, honest scientific Methods draft from live session provenance."""
    manifest = build_workflow_manifest(app, seeds=seeds)
    prov = manifest['scientific_provenance']
    vers = prov['software_versions']
    inputs = prov['inputs']
    manual = prov['manual_interventions']
    repro = manifest['accepted_workflow']['verification']
    memory = prov.get('working_memory') or {}

    parts: list[str] = []
    parts.append(
        f"Image analysis was performed in TIKI (v{vers.get('tiki', '0.1.0')}; Python {vers.get('python', '')}, "
        f"napari {vers.get('napari', 'N/A')}, NumPy {vers.get('numpy', 'N/A')}, "
        f"SciPy {vers.get('scipy', 'N/A')}, scikit-image {vers.get('skimage', 'N/A')})."
    )

    if inputs:
        inp = inputs[0]
        cal_parts = []
        for role, step, unit in zip(inp['axes'], inp['steps'], inp['units']):
            if step and role in ('T', 'Z', 'Y', 'X'):
                cal_parts.append(f'{role}={step:.4g} {unit or ""}'.strip())
        cal_str = f" with physical calibration ({', '.join(cal_parts)})" if cal_parts else ' (uncalibrated, pixel units)'
        parts.append(
            f"Primary input data ({inp['layer_name']}, shape {tuple(inp['shape'])}, axes {inp['axes']}, "
            f"dtype {inp['dtype']}){cal_str} were preserved unmodified throughout processing."
        )

    by_cat = memory.get('by_category') or {}
    if by_cat.get('objective'):
        objs = '; '.join(item['content'] for item in by_cat['objective'])
        parts.append(f'Analysis objective: {objs}.')
    if by_cat.get('accepted_parameters'):
        params_txt = '; '.join(item['content'] for item in by_cat['accepted_parameters'])
        parts.append(f'Accepted processing parameters: {params_txt}.')
    if by_cat.get('accepted_assumption'):
        assump_txt = '; '.join(item['content'] for item in by_cat['accepted_assumption'])
        parts.append(f'Explicit analysis assumptions: {assump_txt}.')

    if seeds:
        parts.append(f"Stochastic operations used fixed random seeds ({', '.join(f'{k}={v}' for k, v in seeds.items())}).")

    if manual['has_manual_interventions']:
        parts.append(
            f"Manual scientist interventions were performed ({len(manual['manual_events'])} GUI edit event(s), "
            f"{len(manual['manually_modified_layers'])} manually modified layer(s)) and are recorded separately "
            'from automated batch-reproducible steps.'
        )
    else:
        parts.append('No manual pixel or label edits were applied; all processing steps are automated.')

    if repro.get('reproducible'):
        parts.append('The final Python workflow passed fresh-namespace replay verification.')
    else:
        warn = repro.get('warning') or 'fresh replay verification was not completed'
        parts.append(f'Reproducibility caveat: {warn}')

    if by_cat.get('uncertainty'):
        unc_txt = '; '.join(item['content'] for item in by_cat['uncertainty'])
        parts.append(f'Reported limitations / uncertainties: {unc_txt}.')

    return ' '.join(parts)


def _compare_results_tables(
    expected_rows: list[dict[str, Any]],
    replayed_rows: list[dict[str, Any]],
    *,
    rtol: float = 1e-4,
    atol: float = 1e-6,
) -> dict[str, Any]:
    """Compare Results tables row-by-row and column-by-column (numeric tolerance)."""
    if len(expected_rows) != len(replayed_rows):
        return {
            'matched': False,
            'expected_rows': len(expected_rows),
            'replayed_rows': len(replayed_rows),
            'max_rel_diff': None,
            'mismatches': [f'Row count differs ({len(replayed_rows)} vs expected {len(expected_rows)}).'],
        }
    mismatches: list[str] = []
    max_rel = 0.0
    for r_idx, (er, rr) in enumerate(zip(expected_rows, replayed_rows)):
        for col, ev in er.items():
            if col not in rr:
                mismatches.append(f'Row {r_idx} missing column {col!r}')
                continue
            rv = rr[col]
            if isinstance(ev, (int, float, np.number)) and isinstance(rv, (int, float, np.number)):
                ef, rf = float(ev), float(rv)
                if np.isnan(ef) and np.isnan(rf):
                    continue
                if not np.isclose(ef, rf, rtol=rtol, atol=atol):
                    rel = abs(rf - ef) / max(abs(ef), 1e-12)
                    max_rel = max(max_rel, rel)
                    mismatches.append(f'Row {r_idx} col {col!r}: replayed {rf:.6g} vs expected {ef:.6g}')
                else:
                    rel = abs(rf - ef) / max(abs(ef), 1e-12)
                    max_rel = max(max_rel, rel)
    return {
        'matched': len(mismatches) == 0,
        'expected_rows': len(expected_rows),
        'replayed_rows': len(replayed_rows),
        'max_rel_diff': round(max_rel, 8),
        'mismatches': mismatches[:20],
    }


def verify_workflow_replay(
    app: Any,
    *,
    code: str | None = None,
    checkpoint_name: str | None = None,
    seeds: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Replay the accepted workflow in a fresh namespace and compare meaningful outputs.

    Captures current outputs relative to the baseline checkpoint (e.g. ``'raw'``),
    statically checks for unbound variables, optionally pins deterministic seeds,
    executes ``code`` in a fresh namespace, compares both label outputs AND numeric
    Results table values, and unconditionally restores the live session afterward.
    """
    from napari.layers import Labels
    from qtpy.QtWidgets import QApplication

    from . import macros
    from . import roi as roi_mod

    bridge = getattr(app, 'agent_bridge', None)
    rec = getattr(app, 'recorder_window', None)
    script = code if code is not None else (rec.code() if rec is not None else '')
    if not script.strip():
        return {
            'verified': False,
            'complete': False,
            'error': 'Macro is empty; nothing to replay.',
            'discrepancies': ['Empty workflow script.'],
        }

    unbound = find_unbound_names(script)
    baseline_layer_names: set[str] = set()
    cp_key = None
    baseline_cp: dict[str, Any] | None = None
    baseline_source = 'none'
    baseline_skipped_reason: str | None = None
    active = app.windows.active
    if bridge is not None:
        cp_key = checkpoint_name or ('raw' if 'raw' in bridge._checkpoints else None)
        if cp_key and cp_key in bridge._checkpoints:
            baseline_cp = bridge._checkpoints[cp_key]
            baseline_source = 'checkpoint'
            baseline_layer_names = {entry['name'] for entry in baseline_cp['layers']}
        elif active is not None and hasattr(bridge, '_auto_baselines'):
            auto_cp = bridge._auto_baselines.get(active.title)
            if auto_cp is not None:
                if auto_cp.get('skipped'):
                    baseline_skipped_reason = str(auto_cp.get('reason') or 'auto-baseline skipped')
                else:
                    baseline_cp = auto_cp
                    cp_key = f'auto_baseline:{active.title}'
                    baseline_source = 'auto_baseline'
                    baseline_layer_names = {entry['name'] for entry in baseline_cp['layers']}

    # Capture expected live derived outputs BEFORE replay (excluding untouched baseline layers)
    expected_labels: dict[str, np.ndarray] = {}
    if active is not None:
        for ly in active.layers:
            if isinstance(ly, Labels) and ly.name not in roi_mod.PREVIEW_NAMES:
                if not baseline_layer_names or ly.name not in baseline_layer_names:
                    expected_labels[ly.name] = np.array(ly.data, copy=True)
    expected_results_rows = copy.deepcopy(list(app.results.rows))
    expected_results_count = len(expected_results_rows)

    manual = detect_manual_interventions(app)
    discrepancies: list[str] = []
    if unbound:
        discrepancies.append(f'Unbound variable(s) referenced in macro (hidden session state): {unbound}')

    if bridge is None:
        if seeds:
            if 'python' in seeds:
                random.seed(int(seeds['python']))
            if 'numpy' in seeds:
                np.random.seed(int(seeds['numpy']))
        ok, output, _ = macros.run_code(app, script, filename='<replay-verify>', namespace={}, pause_recorder=True)
        return {
            'verified': bool(ok and not unbound and not manual['has_manual_interventions']),
            'complete': not manual['has_manual_interventions'],
            'ok': ok,
            'output': output,
            'unbound_names': unbound,
            'baseline_source': baseline_source,
            'discrepancies': discrepancies if ok else discrepancies + [output.strip() or 'Replay raised an error'],
            'manual_interventions': manual,
        }

    # Snapshot full live state so we unconditionally restore
    orig_viewers = list(app.windows.viewers)
    orig_active = app.windows.active
    orig_rois = copy.deepcopy(list(app.roi_manager.rois)) if app.roi_manager is not None else []
    orig_results = copy.deepcopy(list(app.results.rows))
    orig_units = dict(app.results.column_units)
    snap_viewers: list[tuple[Any, list[dict[str, Any]]]] = []
    for v in orig_viewers:
        layers_snap, _, _ = bridge._snapshot_viewer_layers(
            v, allow_disk_spill=True, ram_budget_remaining=bridge._checkpoint_max_bytes
        )
        snap_viewers.append((v, layers_snap))

    replay_labels: dict[str, np.ndarray] = {}
    replay_results_rows: list[dict[str, Any]] = []
    ok = False
    output = ''
    try:
        if baseline_cp is not None:
            target_v = next((v for v in app.windows.viewers if v.title == baseline_cp['window']), orig_active)
            if target_v is not None:
                bridge._restore_viewer_layers(
                    target_v, baseline_cp['layers'], partial=bool(baseline_cp.get('partial', False))
                )
                app.windows.set_active(target_v)
        app.results.clear()
        if seeds:
            if 'python' in seeds:
                random.seed(int(seeds['python']))
            if 'numpy' in seeds:
                np.random.seed(int(seeds['numpy']))
        ok, output, _ = macros.run_code(app, script, filename='<replay-verify>', namespace={}, pause_recorder=True)
        QApplication.processEvents()
        cur_active = app.windows.active
        if cur_active is not None:
            for ly in cur_active.layers:
                if isinstance(ly, Labels) and ly.name not in roi_mod.PREVIEW_NAMES:
                    if not baseline_layer_names or ly.name not in baseline_layer_names:
                        replay_labels[ly.name] = np.array(ly.data, copy=True)
        replay_results_rows = copy.deepcopy(list(app.results.rows))
    finally:
        orig_set = set(orig_viewers)
        for v in list(app.windows.viewers):
            if v not in orig_set:
                try:
                    v.close()
                except Exception:
                    pass
        for v, layers_snap in snap_viewers:
            if v in app.windows.viewers:
                bridge._restore_viewer_layers(v, layers_snap, partial=False)
                app.reapply_tool(v)
            bridge._cleanup_checkpoint_entry({'layers': layers_snap})
        if app.roi_manager is not None:
            app.roi_manager.clear()
            if orig_rois:
                app.roi_manager.add(copy.deepcopy(orig_rois))
        app.results.clear()
        if orig_results:
            app.results.add_rows(copy.deepcopy(orig_results))
        if orig_units:
            app.results.set_units(dict(orig_units), replace=True)
        if orig_active is not None and orig_active in app.windows.viewers:
            app.windows.activate(orig_active)
        QApplication.processEvents()

    # Compare meaningful outputs
    label_comparisons: list[dict[str, Any]] = []
    results_comparison = (
        _compare_results_tables(expected_results_rows, replay_results_rows)
        if expected_results_count > 0
        else {'matched': True, 'expected_rows': 0, 'replayed_rows': len(replay_results_rows), 'max_rel_diff': 0.0, 'mismatches': []}
    )
    if not ok:
        discrepancies.append(f'Fresh replay execution failed: {output.strip()}')
    else:
        for name, exp_arr in expected_labels.items():
            cand_arr = replay_labels.get(name)
            if cand_arr is None:
                for rname, rarr in replay_labels.items():
                    if rname.split(' [')[0] == name.split(' [')[0]:
                        cand_arr = rarr
                        break
            if cand_arr is None:
                discrepancies.append(f'Expected Labels layer {name!r} was not reproduced on replay.')
                continue
            if cand_arr.shape != exp_arr.shape:
                discrepancies.append(f'Replayed Labels layer {name!r} shape {cand_arr.shape} != expected {exp_arr.shape}.')
                continue
            exp_fg, got_fg = exp_arr > 0, cand_arr > 0
            inter = int(np.count_nonzero(exp_fg & got_fg))
            union = int(np.count_nonzero(exp_fg | got_fg))
            iou = float(inter / union) if union > 0 else 1.0
            exp_n = int(np.count_nonzero(np.unique(exp_arr) > 0))
            got_n = int(np.count_nonzero(np.unique(cand_arr) > 0))
            label_comparisons.append({
                'layer': name,
                'expected_objects': exp_n,
                'replayed_objects': got_n,
                'foreground_iou': iou,
                'exact_match': bool(np.array_equal(exp_arr, cand_arr)),
            })
            if iou < 0.999 or exp_n != got_n:
                discrepancies.append(
                    f'Labels layer {name!r} diverged on replay (IoU={iou:.4f}, objects {got_n} vs expected {exp_n}).'
                )
        if not results_comparison['matched']:
            discrepancies.extend(results_comparison['mismatches'])

    if manual['has_manual_interventions']:
        discrepancies.append('Session contains non-replayable manual edits; replay verification is incomplete for manual changes.')

    verified = bool(ok and len(discrepancies) == 0)
    if verified:
        bridge._verified_macro_hash = bridge._macro_hash(script)
        if bridge._verified_macro_hash == bridge._macro_hash(bridge._current_macro_text()):
            bridge._unrecorded_mutations.clear()

    return {
        'verified': verified,
        'complete': not manual['has_manual_interventions'],
        'ok': ok,
        'output': output,
        'unbound_names': unbound,
        'baseline_checkpoint': cp_key,
        'baseline_source': baseline_source,
        'baseline_skipped_reason': baseline_skipped_reason,
        'label_comparisons': label_comparisons,
        'results_comparison': results_comparison,
        'expected_results_rows': expected_results_count,
        'replayed_results_rows': len(replay_results_rows),
        'discrepancies': discrepancies,
        'manual_interventions': manual,
        'restored': True,
    }


def export_reproducibility_bundle(
    app: Any,
    folder: str | Path,
    *,
    seeds: dict[str, int] | None = None,
    parameters: dict[str, Any] | None = None,
    run_replay: bool = False,
    checkpoint_name: str | None = None,
) -> dict[str, Any]:
    """Export a self-contained reproducibility folder (script, manifest, methods, memory, feedback, replay)."""
    out_dir = Path(folder).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}

    replay_res = None
    if run_replay:
        replay_res = verify_workflow_replay(app, checkpoint_name=checkpoint_name, seeds=seeds)
        rp = out_dir / 'replay_verification.json'
        rp.write_text(json.dumps(replay_res, indent=2), encoding='utf-8')
        written['replay_verification'] = str(rp)

    py_res = export_executable_python(app, path=out_dir / 'workflow.py', seeds=seeds)
    written['workflow_python'] = str(out_dir / 'workflow.py')

    manifest = build_workflow_manifest(app, seeds=seeds, parameters=parameters)
    if replay_res is not None:
        manifest['accepted_workflow']['replay_verification'] = replay_res
    seed_flag = f" --seed {int(seeds['numpy'])}" if seeds and 'numpy' in seeds else ''
    cli_cmd = f'tiki --headless --run-macro workflow.py <input_image_or_folder> --output-dir ./replayed_outputs{seed_flag}'
    manifest['accepted_workflow']['cli_replay_command'] = cli_cmd
    mp = out_dir / 'workflow_manifest.json'
    mp.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    written['manifest'] = str(mp)

    methods_txt = generate_draft_methods(app, seeds=seeds)
    meth_p = out_dir / 'methods.md'
    meth_p.write_text('# Draft Methods\n\n' + methods_txt + '\n', encoding='utf-8')
    written['methods'] = str(meth_p)

    repro_p = out_dir / 'REPRODUCE.txt'
    repro_p.write_text(
        'TIKI Reproducibility Bundle\n'
        '===========================\n\n'
        'Replay this workflow headlessly on a single image or a folder of images:\n\n'
        f'  {cli_cmd}\n\n'
        'Files included:\n'
        '  - workflow.py            Executable TIKI Python workflow\n'
        '  - workflow_manifest.json Versions, inputs, parameters, and verification status\n'
        '  - methods.md             Draft Methods paragraph\n'
        '  - working_memory.json    Scientific working memory (objectives, assumptions, caveats)\n'
        '  - feedback.json          Human review decisions and structured annotations\n'
        + ('  - replay_verification.json Fresh-namespace replay comparison report\n' if replay_res is not None else ''),
        encoding='utf-8',
    )
    written['reproduce_guide'] = str(repro_p)

    mem = getattr(app, 'analysis_memory', None)
    if mem is not None:
        mem_p = out_dir / 'working_memory.json'
        mem.export_json(path=mem_p)
        written['working_memory'] = str(mem_p)

    fb = getattr(app, 'feedback_store', None)
    if fb is not None:
        fb_p = out_dir / 'feedback.json'
        fb_p.write_text(json.dumps(fb.export_summary(app=app), indent=2), encoding='utf-8')
        written['feedback'] = str(fb_p)

    return {
        'folder': str(out_dir),
        'files': written,
        'cli_replay_command': cli_cmd,
        'batch_safe': py_res['batch_safe'],
        'replay_verified': bool(replay_res['verified']) if replay_res is not None else None,
    }


def run_workflow_cli(
    script_path: str | Path,
    inputs: list[str | Path],
    *,
    output_dir: str | Path | None = None,
    results_csv: str | Path | None = None,
    pattern: str = '*',
    recursive: bool = False,
    auto_save: bool = False,
    seed: int | None = None,
    app: Any | None = None,
) -> dict[str, Any]:
    """Execute a saved TIKI workflow script headlessly on file(s) or a folder of images."""
    from . import batch, macros

    script_p = Path(script_path).expanduser()
    if not script_p.is_file():
        raise FileNotFoundError(f'Workflow script not found: {script_p}')
    code = script_p.read_text(encoding='utf-8')
    unbound = find_unbound_names(code)

    if seed is not None:
        random.seed(int(seed))
        np.random.seed(int(seed))

    owned_app = False
    if app is None:
        import os

        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        os.environ['TIKI_NO_FOCUS'] = '1'
        from napari.qt import get_qapp

        from .app import Tiki

        get_qapp()
        app = Tiki()
        owned_app = True

    out_root = Path(output_dir).expanduser() if output_dir else None
    if out_root is not None:
        out_root.mkdir(parents=True, exist_ok=True)

    processed = 0
    errors_list: list[dict[str, str]] = []
    saved_csv: str | None = None
    try:
        in_paths = [Path(p).expanduser() for p in inputs]
        if len(in_paths) == 1 and in_paths[0].is_dir():
            ok_count, errs = batch.batch_macro(
                app,
                in_paths[0],
                code,
                output_dir=out_root,
                pattern=pattern,
                recursive=recursive,
                auto_save=auto_save,
                save_results_csv=True,
                close_after=True,
            )
            processed = int(ok_count)
            errors_list = [{'path': str(p), 'error': str(e)} for p, e in errs]
            if out_root is not None and (out_root / 'Results.csv').is_file():
                saved_csv = str(out_root / 'Results.csv')
        elif in_paths:
            for src in in_paths:
                if not src.exists():
                    errors_list.append({'path': str(src), 'error': 'File not found'})
                    continue
                opened = app.open_paths([str(src)], raise_errors=False)
                if not opened:
                    errors_list.append({'path': str(src), 'error': 'Failed to open image'})
                    continue
                ok, output, _ = macros.run_code(
                    app, code, filename=str(script_p), namespace={}, pause_recorder=True
                )
                if ok:
                    processed += 1
                    if auto_save and out_root is not None:
                        dst = out_root / f'{src.stem}_out.tif'
                        app.save_layer(dst)
                else:
                    errors_list.append({'path': str(src), 'error': output.strip() or 'Execution failed'})
                for v in opened:
                    try:
                        v.close()
                    except Exception:
                        pass
        else:
            ok, output, _ = macros.run_code(
                app, code, filename=str(script_p), namespace={}, pause_recorder=True
            )
            if ok:
                processed = 1
            else:
                errors_list.append({'path': str(script_p), 'error': output.strip() or 'Execution failed'})

        csv_target = Path(results_csv).expanduser() if results_csv else (
            (out_root / 'Results.csv') if (out_root is not None and saved_csv is None and app.results.rows) else None
        )
        if csv_target is not None and app.results.rows:
            import csv as _csv

            csv_target.parent.mkdir(parents=True, exist_ok=True)
            with csv_target.open('w', newline='', encoding='utf-8') as fh:
                writer = _csv.writer(fh)
                writer.writerow(app.results._header_labels())
                for row in app.results.rows:
                    writer.writerow([row.get(k, '') for k in app.results.columns])
            saved_csv = str(csv_target)

        return {
            'ok': len(errors_list) == 0,
            'script': str(script_p),
            'processed': processed,
            'errors': errors_list,
            'unbound_names': unbound,
            'results_rows': len(app.results.rows),
            'results_csv': saved_csv,
            'output_dir': str(out_root) if out_root is not None else None,
        }
    finally:
        if owned_app:
            try:
                app.windows.close_all()
                app.results.close()
                app.close()
            except Exception:
                pass
