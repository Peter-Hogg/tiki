"""Machine-checkable scientific contracts for runtime bioimage validation.

Validates JSON/YAML-compatible analysis contracts against live TIKI sessions or
headless NumPy/lazy arrays. Strictly distinguishes:

- ``hard_requirement``: computational invariants that must hold
- ``scientific_assumption``: explicit modeling/acquisition assumptions
- ``diagnostic_warning``: non-fatal quality or provenance warnings
- ``human_review_required``: biological expectations requiring scientist review

Never mutates image arrays or manipulates processing parameters.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import axes as axes_mod
from . import errors as err_mod
from . import metadata as meta_mod

FINDING_KINDS: tuple[str, ...] = (
    'hard_requirement',
    'scientific_assumption',
    'diagnostic_warning',
    'human_review_required',
)

BUILTIN_CONTRACTS: dict[str, dict[str, Any]] = {
    'nuclear_segmentation': {
        'analysis': 'nuclear_segmentation',
        'input': {
            'calibration_required': True,
            'forbid_nonfinite': True,
            'max_saturated_frac': 0.01,
            'single_channel_required': True,
        },
        'constraints': {
            'preserve_original': True,
            'preserve_spatial_dimensions': True,
            'preserve_calibration': True,
            'forbid_lossy_conversion': True,
            'output_type': 'instance_labels',
        },
        'validation': {
            'exclude_border_objects': False,
            'require_visual_review': True,
            'require_recorded_macro': False,
        },
    },
    'fluorescence_quantification': {
        'analysis': 'fluorescence_quantification',
        'input': {
            'calibration_required': True,
            'forbid_nonfinite': True,
            'max_saturated_frac': 0.005,
        },
        'constraints': {
            'preserve_original': True,
            'preserve_calibration': True,
            'forbid_lossy_conversion': True,
        },
        'validation': {
            'require_nonempty_results': True,
            'require_visual_review': True,
        },
    },
    'colocalization': {
        'analysis': 'colocalization',
        'input': {
            'calibration_required': False,
            'forbid_nonfinite': True,
            'max_saturated_frac': 0.01,
        },
        'constraints': {
            'preserve_original': True,
            'preserve_spatial_dimensions': True,
            'preserve_calibration': True,
        },
        'validation': {
            'require_visual_review': True,
        },
    },
    'calcium_imaging': {
        'analysis': 'calcium_imaging',
        'input': {
            'required_axes': ['T', 'Y', 'X'],
            'calibration_required': True,
            'forbid_nonfinite': True,
        },
        'constraints': {
            'preserve_original': True,
            'preserve_calibration': True,
            'forbid_lossy_conversion': True,
        },
        'validation': {
            'require_visual_review': True,
        },
    },
}


@dataclass
class ContractFinding:
    """Single structured check outcome from a scientific contract evaluation."""

    check: str
    kind: str  # hard_requirement | scientific_assumption | diagnostic_warning | human_review_required
    passed: bool
    message: str
    error_code: str | None = None
    expected: Any = None
    actual: Any = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ContractReport:
    """Full structured validation report for a scientific contract."""

    analysis: str
    passed: bool
    human_review_pending: bool
    inspected_scope: str = 'full_2d'  # 'full_2d' | 'plane_0_only'
    findings: list[ContractFinding] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    summary: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        grouped: dict[str, list[dict[str, Any]]] = {k: [] for k in FINDING_KINDS}
        for f in self.findings:
            grouped.setdefault(f.kind, []).append(f.to_dict())
        return {
            'analysis': self.analysis,
            'passed': self.passed,
            'human_review_pending': self.human_review_pending,
            'inspected_scope': self.inspected_scope,
            'timestamp': self.timestamp,
            'summary': dict(self.summary),
            'findings_by_kind': grouped,
            'findings': [f.to_dict() for f in self.findings],
        }

    def to_markdown(self) -> str:
        status = 'PASSED' if self.passed else 'FAILED'
        if self.passed and self.human_review_pending:
            status = 'PASSED (HUMAN REVIEW REQUIRED)'
        lines = [f'### Scientific Contract: `{self.analysis}` — **{status}**', '']
        for kind in FINDING_KINDS:
            items = [f for f in self.findings if f.kind == kind]
            if not items:
                continue
            lines.append(f'#### {kind.replace("_", " ").title()}')
            for f in items:
                icon = 'PASS' if f.passed else ('REVIEW' if kind == 'human_review_required' else 'FAIL' if kind == 'hard_requirement' else 'WARN')
                code = f' [{f.error_code}]' if f.error_code else ''
                lines.append(f'- **[{icon}] `{f.check}`{code}**: {f.message}')
            lines.append('')
        return '\n'.join(lines).strip()


def load_contract(spec_or_path: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Load a scientific contract from a dict, template name, JSON/YAML string, or file path."""
    if isinstance(spec_or_path, dict):
        return dict(spec_or_path)
    if isinstance(spec_or_path, Path):
        text = spec_or_path.read_text(encoding='utf-8')
        return _parse_json_or_yaml(text)
    if isinstance(spec_or_path, str):
        key = spec_or_path.strip()
        if key in BUILTIN_CONTRACTS:
            return json.loads(json.dumps(BUILTIN_CONTRACTS[key]))
        if '\n' not in key and len(key) < 512:
            try:
                p = Path(key)
                if p.is_file():
                    return _parse_json_or_yaml(p.read_text(encoding='utf-8'))
            except OSError:
                pass
        return _parse_json_or_yaml(key)
    raise err_mod.TikiAgentError(
        err_mod.INVALID_PARAMETER,
        f'Unsupported contract specification type: {type(spec_or_path).__name__}',
        corrective_actions=['Provide a dict, JSON/YAML string, file path, or built-in template name.'],
    )


def _parse_json_or_yaml(text: str) -> dict[str, Any]:
    s = text.strip()
    if not s:
        raise err_mod.TikiAgentError(err_mod.INVALID_PARAMETER, 'Contract specification is empty.')
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    try:
        import yaml

        obj = yaml.safe_load(s)
        if isinstance(obj, dict):
            return obj
    except Exception as exc:
        raise err_mod.TikiAgentError(
            err_mod.INVALID_PARAMETER,
            f'Could not parse contract as JSON or YAML: {exc}',
            cause=exc,
        ) from exc
    raise err_mod.TikiAgentError(err_mod.INVALID_PARAMETER, 'Contract root must be a JSON/YAML mapping.')


def _is_lazy(data: Any) -> bool:
    if isinstance(data, np.ndarray):
        return False
    return bool(callable(getattr(data, 'compute', None)) or hasattr(data, 'dask') or hasattr(data, 'chunks'))


def _sample_plane(data: Any, *, is_rgb: bool = False) -> np.ndarray:
    """Extract a representative 2D plane without materializing lazy stacks."""
    shape = getattr(data, 'shape', ())
    ndim = len(shape) - (1 if is_rgb else 0)
    if ndim <= 2:
        return np.asarray(data)
    idx = (0,) * (ndim - 2)
    return np.asarray(data[idx])


def _is_lossy_dtype_pair(in_dtype: np.dtype, out_dtype: np.dtype) -> bool:
    """Detect potentially lossy intensity down-conversion (e.g., uint16/float -> uint8)."""
    if np.issubdtype(in_dtype, np.floating) and np.issubdtype(out_dtype, np.integer):
        return True
    if np.issubdtype(in_dtype, np.integer) and np.issubdtype(out_dtype, np.integer):
        return out_dtype.itemsize < in_dtype.itemsize
    if in_dtype == np.float64 and out_dtype == np.float16:
        return True
    return False


def _border_touching_labels(arr: np.ndarray) -> list[int]:
    """Return non-zero label IDs touching the outer spatial border of a 2D or 3D label array."""
    a = np.asarray(arr)
    if a.ndim < 2 or a.size == 0:
        return []
    border_vals: list[np.ndarray] = [
        a[..., 0, :].ravel(),
        a[..., -1, :].ravel(),
        a[..., :, 0].ravel(),
        a[..., :, -1].ravel(),
    ]
    if a.ndim >= 3:
        border_vals.append(a[0].ravel())
        border_vals.append(a[-1].ravel())
    merged = np.concatenate(border_vals)
    uniq = np.unique(merged)
    return [int(v) for v in uniq if int(v) > 0]


def validate_arrays_contract(
    spec: dict[str, Any] | str | Path,
    *,
    input_data: Any = None,
    input_axes: axes_mod.AxesInfo | None = None,
    input_rgb: bool = False,
    input_channel_names: list[str] | None = None,
    input_revision: int = 0,
    input_metadata: dict[str, Any] | None = None,
    output_data: Any = None,
    output_axes: axes_mod.AxesInfo | None = None,
    output_scale: tuple[float, ...] | list[float] | None = None,
    output_is_labels: bool = False,
    original_preserved: bool | None = None,
    visual_review_completed: bool = False,
    unrecorded_mutations: int = 0,
    macro_verified: bool | None = None,
    results_row_count: int = 0,
) -> ContractReport:
    """Evaluate a scientific contract on pure array/axes/provenance inputs (GUI-free)."""
    contract = load_contract(spec)
    analysis = str(contract.get('analysis') or 'custom_analysis')
    in_cfg = dict(contract.get('input') or {})
    con_cfg = dict(contract.get('constraints') or {})
    val_cfg = dict(contract.get('validation') or {})
    findings: list[ContractFinding] = []

    def add(
        check: str,
        kind: str,
        passed: bool,
        message: str,
        *,
        error_code: str | None = None,
        expected: Any = None,
        actual: Any = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        findings.append(
            ContractFinding(
                check=check,
                kind=kind,
                passed=passed,
                message=message,
                error_code=error_code,
                expected=expected,
                actual=actual,
                details=details or {},
            )
        )

    # 1. Input existence & shape
    if input_data is None:
        add(
            'input_present',
            'hard_requirement',
            False,
            'No input image data available to validate.',
            error_code=err_mod.LAYER_NOT_FOUND,
        )
    else:
        in_shape = tuple(int(s) for s in input_data.shape)
        in_dtype = np.dtype(input_data.dtype)
        in_spatial = in_shape[:-1][-2:] if (input_rgb and len(in_shape) >= 3) else in_shape[-2:]
        if input_axes is None:
            input_axes = axes_mod.guess(in_shape, rgb=input_rgb)

        # Axes checks
        exp_axes = in_cfg.get('axes')
        if exp_axes:
            exp_s = str(exp_axes).upper()
            ok = input_axes.roles.upper() == exp_s
            add(
                'input_axes',
                'hard_requirement',
                ok,
                f'Input axes {input_axes.roles!r} match expected {exp_s!r}.' if ok else f'Input axes {input_axes.roles!r} do not match expected {exp_s!r}.',
                error_code=None if ok else err_mod.AXIS_MISMATCH,
                expected=exp_s,
                actual=input_axes.roles,
            )

        req_axes = in_cfg.get('required_axes')
        if req_axes:
            missing_ax = [str(r).upper() for r in req_axes if input_axes.index(str(r).upper()) is None]
            ok = len(missing_ax) == 0
            add(
                'required_axes',
                'hard_requirement',
                ok,
                f'All required axes {list(req_axes)} present.' if ok else f'Missing required axis role(s): {missing_ax}.',
                error_code=None if ok else err_mod.AXIS_MISMATCH,
                expected=list(req_axes),
                actual=input_axes.roles,
            )

        if '?' in input_axes.roles:
            add(
                'unknown_axes',
                'scientific_assumption',
                False,
                f'Input has unassigned axis role(s) in {input_axes.roles!r}; confirm axis meaning before projecting or measuring.',
                error_code=err_mod.AXIS_MISMATCH,
                actual=input_axes.roles,
            )

        # Channel checks
        c_idx = input_axes.index('C')
        if in_cfg.get('single_channel_required') and c_idx is not None and in_shape[c_idx] > 1:
            add(
                'single_channel_required',
                'hard_requirement',
                False,
                f'Input has {in_shape[c_idx]} unsplit channels along C axis; split or select one channel first.',
                error_code=err_mod.CHANNEL_AMBIGUOUS,
                expected='single channel (no C axis > 1)',
                actual=f'C={in_shape[c_idx]}',
            )

        req_ch = in_cfg.get('channel')
        if req_ch:
            ch_names = [str(n) for n in (input_channel_names or [])]
            if ch_names:
                matched = any(str(req_ch).lower() in n.lower() for n in ch_names)
                add(
                    'channel_identity',
                    'hard_requirement',
                    matched,
                    f'Requested channel {req_ch!r} matched metadata channels {ch_names}.'
                    if matched
                    else f'Requested channel {req_ch!r} not found in metadata channels {ch_names}.',
                    error_code=None if matched else err_mod.CHANNEL_AMBIGUOUS,
                    expected=req_ch,
                    actual=ch_names,
                )
            else:
                add(
                    'channel_identity',
                    'scientific_assumption',
                    False,
                    f'Contract specifies channel {req_ch!r}, but no channel names exist in image metadata; scientist confirmation recommended.',
                    error_code=err_mod.CHANNEL_AMBIGUOUS,
                    expected=req_ch,
                    actual=[],
                )

        # Calibration checks
        sp_unit = axes_mod.spatial_unit(input_axes)
        y_idx, x_idx = input_axes.index('Y'), input_axes.index('X')
        xy_calibrated = bool(
            y_idx is not None and x_idx is not None
            and input_axes.axes[y_idx].step and input_axes.axes[x_idx].step
        )
        if in_cfg.get('calibration_required'):
            add(
                'calibration_required',
                'hard_requirement',
                xy_calibrated,
                f'Physical spatial calibration present ({sp_unit or "calibrated"}).'
                if xy_calibrated
                else 'Physical pixel calibration is missing (required by contract).',
                error_code=None if xy_calibrated else err_mod.CALIBRATION_MISSING,
                expected='calibrated Y/X steps',
                actual=[a.step for a in input_axes.axes],
            )
        elif not xy_calibrated:
            add(
                'calibration_missing_warning',
                'diagnostic_warning',
                False,
                'Image has no physical pixel calibration; measurements will be in pixel units.',
                error_code=err_mod.CALIBRATION_MISSING,
            )

        exp_unit = in_cfg.get('unit')
        if exp_unit and sp_unit and axes_mod._unit(exp_unit) != axes_mod._unit(sp_unit):
            add(
                'physical_unit_match',
                'diagnostic_warning',
                False,
                f'Spatial unit is {sp_unit!r}, contract expected {exp_unit!r}.',
                expected=exp_unit,
                actual=sp_unit,
            )

        if input_axes.z_assumed:
            add(
                'z_step_assumed_isotropic',
                'scientific_assumption',
                False,
                'Z step is uncalibrated and assumed equal to XY pixel size; verify true axial spacing before 3D volume quantification.',
            )

        # Data type check
        allowed_dtypes = in_cfg.get('dtypes')
        if allowed_dtypes:
            allowed_s = [str(d) for d in allowed_dtypes]
            ok = str(in_dtype) in allowed_s
            add(
                'input_dtype',
                'hard_requirement',
                ok,
                f'Input dtype {in_dtype} is allowed.' if ok else f'Input dtype {in_dtype} not in allowed {allowed_s}.',
                expected=allowed_s,
                actual=str(in_dtype),
            )

        # Plane-level numeric hygiene (lazy-safe!)
        eff_ndim = len(in_shape) - (1 if input_rgb else 0)
        inspected_scope = 'plane_0_only' if eff_ndim > 2 else 'full_2d'
        scope_note = ' (plane 0 only — lazy-safe check; full stack not scanned)' if inspected_scope == 'plane_0_only' else ''
        plane = _sample_plane(input_data, is_rgb=input_rgb)
        if plane.size == 0:
            add(
                'non_empty_input',
                'hard_requirement',
                False,
                'Input image plane is empty (0 pixels).',
                error_code=err_mod.INCOMPATIBLE_DIMENSIONS,
            )
        else:
            fplane = np.asarray(plane, dtype=np.float64)
            nonfinite = int(np.count_nonzero(~np.isfinite(fplane)))
            if in_cfg.get('forbid_nonfinite', True):
                add(
                    'finite_values',
                    'hard_requirement',
                    nonfinite == 0,
                    f'No NaN/Inf values detected{scope_note}.'
                    if nonfinite == 0
                    else f'Found {nonfinite} non-finite (NaN/Inf) pixel(s){scope_note}.',
                    error_code=None if nonfinite == 0 else err_mod.NONFINITE_VALUES,
                    expected=0,
                    actual=nonfinite,
                    details={'scope': inspected_scope},
                )
            finite = fplane[np.isfinite(fplane)]
            if finite.size > 0 and float(np.std(finite)) == 0.0:
                add(
                    'constant_image_warning',
                    'diagnostic_warning',
                    False,
                    f'Inspected plane is constant (all pixels = {float(finite[0]):.4g}).',
                )
            if np.issubdtype(in_dtype, np.integer) and finite.size > 0:
                dmax = float(np.iinfo(in_dtype).max)
                sat_frac = float(np.count_nonzero(finite >= dmax) / finite.size)
                max_sat = float(in_cfg.get('max_saturated_frac', 0.01))
                if sat_frac > max_sat:
                    add(
                        'saturation_clipping',
                        'diagnostic_warning',
                        False,
                        f'Saturated pixel fraction ({sat_frac:.4%}) exceeds diagnostic threshold ({max_sat:.4%}).',
                        expected=f'<= {max_sat:.4%}',
                        actual=sat_frac,
                    )

        # Missing acquisition metadata warning
        if in_cfg.get('require_metadata') and not input_metadata:
            add(
                'metadata_present',
                'diagnostic_warning',
                False,
                'Acquisition metadata dictionary is empty.',
            )

    # 2. Original observation preservation
    if con_cfg.get('preserve_original'):
        if original_preserved is None:
            ok = input_revision == 0
            msg = (
                'Original image layer revision is 0 (unmodified).'
                if ok
                else f'Original image layer revision is {input_revision} (modified in place).'
            )
        else:
            ok = bool(original_preserved)
            msg = 'Original image layer preserved intact.' if ok else 'Original image observation was modified or removed.'
        add(
            'preserve_original',
            'hard_requirement',
            ok,
            msg,
            error_code=None if ok else err_mod.STALE_REVISION,
            expected='original unmodified (revision 0)',
            actual=input_revision,
        )

    # 3. Output constraints
    expected_out_type = con_cfg.get('output_type')
    if output_data is None:
        if expected_out_type or con_cfg.get('require_output'):
            add(
                'output_present',
                'hard_requirement',
                False,
                f'Expected output ({expected_out_type or "layer"}) is missing.',
                error_code=err_mod.LAYER_NOT_FOUND,
                expected=expected_out_type or 'output layer',
                actual=None,
            )
    else:
        out_shape = tuple(int(s) for s in output_data.shape)
        out_dtype = np.dtype(output_data.dtype)
        out_spatial = out_shape[-2:] if len(out_shape) >= 2 else out_shape

        if input_data is not None and con_cfg.get('preserve_spatial_dimensions'):
            ok = tuple(in_spatial) == tuple(out_spatial)
            add(
                'preserve_spatial_dimensions',
                'hard_requirement',
                ok,
                f'Output spatial shape {out_spatial} matches input {in_spatial}.'
                if ok
                else f'Output spatial shape {out_spatial} differs from input {in_spatial}.',
                error_code=None if ok else err_mod.INCOMPATIBLE_DIMENSIONS,
                expected=list(in_spatial),
                actual=list(out_spatial),
            )

        if input_axes is not None and (output_axes is not None or output_scale is not None) and con_cfg.get('preserve_calibration'):
            in_y, in_x = input_axes.index('Y'), input_axes.index('X')
            in_sy = input_axes.axes[in_y].step if in_y is not None else None
            in_sx = input_axes.axes[in_x].step if in_x is not None else None
            out_sy = None
            out_sx = None
            if output_axes is not None:
                out_y, out_x = output_axes.index('Y'), output_axes.index('X')
                out_sy = output_axes.axes[out_y].step if out_y is not None else None
                out_sx = output_axes.axes[out_x].step if out_x is not None else None
            if (out_sy is None or out_sx is None) and output_scale is not None and len(output_scale) >= 2:
                out_sy = out_sy if out_sy is not None else float(output_scale[-2])
                out_sx = out_sx if out_sx is not None else float(output_scale[-1])
            cal_ok = True
            if in_sy and (not out_sy or not np.isclose(in_sy, out_sy, rtol=1e-3)):
                cal_ok = False
            if in_sx and (not out_sx or not np.isclose(in_sx, out_sx, rtol=1e-3)):
                cal_ok = False
            add(
                'preserve_calibration',
                'hard_requirement',
                cal_ok,
                'Output preserves physical Y/X calibration.'
                if cal_ok
                else f'Calibration drift: input ({in_sy}, {in_sx}) vs output ({out_sy}, {out_sx}).',
                error_code=None if cal_ok else err_mod.CALIBRATION_MISSING,
                expected=[in_sy, in_sx],
                actual=[out_sy, out_sx],
            )

        # Lossy conversion check (only for continuous Image outputs, not Labels)
        if (
            input_data is not None
            and not output_is_labels
            and con_cfg.get('forbid_lossy_conversion')
            and _is_lossy_dtype_pair(np.dtype(input_data.dtype), out_dtype)
        ):
            add(
                'lossy_conversion',
                'diagnostic_warning',
                False,
                f'Output dtype {out_dtype} is narrower/lossy compared to input dtype {input_data.dtype}.',
                error_code=err_mod.LOSSY_CONVERSION,
                expected=str(input_data.dtype),
                actual=str(out_dtype),
            )

        # Output type & label integrity
        if expected_out_type in ('instance_labels', 'binary_mask', 'labels'):
            is_int = np.issubdtype(out_dtype, np.integer) or out_dtype == np.bool_
            out_plane = _sample_plane(output_data)
            neg_ok = True if out_dtype == np.bool_ else bool(np.min(out_plane) >= 0) if out_plane.size else True
            type_ok = bool(output_is_labels and is_int and neg_ok)
            add(
                'output_type_labels',
                'hard_requirement',
                type_ok,
                f'Output is a valid non-negative integer Labels layer ({out_dtype}).'
                if type_ok
                else f'Expected valid non-negative integer Labels output (got labels={output_is_labels}, dtype={out_dtype}).',
                error_code=None if type_ok else err_mod.INVALID_LABELS,
                expected=expected_out_type,
                actual=f'labels={output_is_labels}, dtype={out_dtype}',
            )
            if type_ok:
                uniq = np.unique(out_plane)
                n_obj = int(np.count_nonzero(uniq > 0))
                if expected_out_type == 'binary_mask' and np.any(uniq > 1):
                    add(
                        'binary_mask_values',
                        'hard_requirement',
                        False,
                        f'Binary mask contains label values > 1 (max={int(uniq.max())}).',
                        error_code=err_mod.INVALID_LABELS,
                    )
                if val_cfg.get('exclude_border_objects'):
                    touching = _border_touching_labels(out_plane)
                    ok = len(touching) == 0
                    add(
                        'exclude_border_objects',
                        'hard_requirement',
                        ok,
                        'No border-touching objects detected.'
                        if ok
                        else f'{len(touching)} object(s) touch image border (IDs: {touching[:10]}).',
                        error_code=None if ok else err_mod.CONTRACT_VIOLATION,
                        expected=0,
                        actual=len(touching),
                        details={'border_label_ids': touching[:50]},
                    )
                min_obj = val_cfg.get('min_objects')
                max_obj = val_cfg.get('max_objects')
                if min_obj is not None and n_obj < int(min_obj):
                    add(
                        'expected_object_count_min',
                        'human_review_required',
                        False,
                        f'Detected {n_obj} object(s), below biological expectation ({min_obj}); scientist review required (do not blindly re-tune parameters).',
                        error_code=err_mod.MANUAL_REVIEW_REQUIRED,
                        expected=f'>= {min_obj}',
                        actual=n_obj,
                    )
                if max_obj is not None and n_obj > int(max_obj):
                    add(
                        'expected_object_count_max',
                        'human_review_required',
                        False,
                        f'Detected {n_obj} object(s), above biological expectation ({max_obj}); scientist review required.',
                        error_code=err_mod.MANUAL_REVIEW_REQUIRED,
                        expected=f'<= {max_obj}',
                        actual=n_obj,
                    )

    # 4. Output completeness & provenance
    if val_cfg.get('require_nonempty_results'):
        ok = results_row_count > 0
        add(
            'results_completeness',
            'hard_requirement',
            ok,
            f'Results table has {results_row_count} row(s).' if ok else 'Results table is empty.',
            error_code=None if ok else err_mod.CONTRACT_VIOLATION,
            expected='> 0 rows',
            actual=results_row_count,
        )

    if unrecorded_mutations > 0:
        add(
            'unrecorded_changes',
            'diagnostic_warning',
            False,
            f'Session contains {unrecorded_mutations} unrecorded mutation(s) absent from the Macro Recorder.',
        )

    if val_cfg.get('require_recorded_macro') and macro_verified is False:
        add(
            'macro_verified',
            'diagnostic_warning',
            False,
            'Workflow macro has not passed fresh replay verification yet.',
        )

    if val_cfg.get('require_visual_review') and not visual_review_completed:
        add(
            'require_visual_review',
            'human_review_required',
            False,
            'Contract requires explicit visual review by a human scientist before accepting results.',
            error_code=err_mod.MANUAL_REVIEW_REQUIRED,
        )

    hard_failures = [f for f in findings if f.kind == 'hard_requirement' and not f.passed]
    review_pending = any(f.kind == 'human_review_required' and not f.passed for f in findings)
    summary = {
        'total_checks': len(findings),
        'hard_passed': sum(1 for f in findings if f.kind == 'hard_requirement' and f.passed),
        'hard_failed': len(hard_failures),
        'assumptions': sum(1 for f in findings if f.kind == 'scientific_assumption'),
        'warnings': sum(1 for f in findings if f.kind == 'diagnostic_warning' and not f.passed),
        'human_review_items': sum(1 for f in findings if f.kind == 'human_review_required' and not f.passed),
    }
    return ContractReport(
        analysis=analysis,
        passed=len(hard_failures) == 0,
        human_review_pending=review_pending,
        inspected_scope=locals().get('inspected_scope', 'full_2d'),
        findings=findings,
        summary=summary,
    )


def validate_session_contract(
    app: Any,
    spec: dict[str, Any] | str | Path,
    *,
    window: str | int | None = None,
    input_layer: str | int | None = None,
    output_layer: str | int | None = None,
) -> ContractReport:
    """Validate a scientific contract against a live TIKI session."""
    from napari.layers import Image, Labels

    from . import roi as roi_mod
    from .macros import MacroAPI

    api = MacroAPI(app)
    viewer = api.viewer(window)
    vis_layers = [ly for ly in viewer.layers if ly.name not in roi_mod.PREVIEW_NAMES]

    def _find_layer(ref, *, prefer_cls=None, from_end=False):
        if ref is None:
            pool = [ly for ly in vis_layers if prefer_cls is None or isinstance(ly, prefer_cls)]
            if not pool:
                return None
            return pool[-1] if from_end else pool[0]
        if isinstance(ref, int):
            return vis_layers[ref]
        for ly in vis_layers:
            if ly.name == ref:
                return ly
        raise err_mod.TikiAgentError(
            err_mod.LAYER_NOT_FOUND,
            f'Layer {ref!r} not found in window {viewer.title!r}',
            expected=[ly.name for ly in vis_layers],
            actual=ref,
        )

    in_ly = _find_layer(input_layer, prefer_cls=Image, from_end=False)
    contract = load_contract(spec)
    out_type = (contract.get('constraints') or {}).get('output_type')
    if output_layer is not None:
        out_ly = _find_layer(output_layer)
    elif out_type in ('instance_labels', 'binary_mask', 'labels'):
        out_ly = _find_layer(None, prefer_cls=Labels, from_end=True)
    else:
        non_input = [ly for ly in vis_layers if ly is not in_ly and isinstance(ly, (Image, Labels))]
        out_ly = non_input[-1] if non_input else None

    b = getattr(app, 'agent_bridge', None)
    n_unrec = len(b.unrecorded_mutations) if b is not None else 0
    macro_verified = bool(b._reproducibility_status().get('macro_verified', False)) if b is not None else False
    store = getattr(app, 'feedback_store', None)
    visual_reviewed = False
    if store is not None:
        for req in store.list_requests(status='completed'):
            if req.approved and req.request_type in ('boundary_review', 'compare_candidates', 'batch_approval', 'mask_correction'):
                visual_reviewed = True
                break

    in_meta = dict(getattr(in_ly, 'metadata', {}) or {}) if in_ly is not None else {}
    return validate_arrays_contract(
        contract,
        input_data=in_ly.data if in_ly is not None else None,
        input_axes=axes_mod.get(in_ly) if in_ly is not None else None,
        input_rgb=bool(getattr(in_ly, 'rgb', False)) if in_ly is not None else False,
        input_channel_names=in_meta.get('channel_names'),
        input_revision=meta_mod.get_revision(in_ly) if in_ly is not None else 0,
        input_metadata=in_meta.get('acquisition'),
        output_data=out_ly.data if out_ly is not None else None,
        output_axes=axes_mod.get(out_ly) if out_ly is not None else None,
        output_scale=tuple(float(s) for s in out_ly.scale) if out_ly is not None else None,
        output_is_labels=isinstance(out_ly, Labels) if out_ly is not None else False,
        original_preserved=(in_ly is not None and meta_mod.get_revision(in_ly) == 0),
        visual_review_completed=visual_reviewed,
        unrecorded_mutations=n_unrec,
        macro_verified=macro_verified,
        results_row_count=len(app.results.rows) if getattr(app, 'results', None) is not None else 0,
    )
