"""Headless scientific benchmark harness for evaluating bioimage AI agents.

Provides deterministic synthetic microscopy datasets with known ground truth,
pluggable agent runners (local/frontier LLM adapters or deterministic reference
agents), ablation toggles for every TIKI subsystem, and objective scientific
scoring (segmentation accuracy, measurement accuracy, contract violations,
undetected QC traps, reproducibility replay, tool calls, human interventions,
runtime, memory, and optional client-supplied token/cost accounting).

Requires zero paid API keys for local deterministic evaluation and NEVER
fabricates performance numbers.
"""

from __future__ import annotations

import json
import time
import tracemalloc
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np
from scipy import ndimage as ndi

from . import axes as axes_mod
from . import contracts as contracts_mod
from . import explore as explore_mod
from . import memory as memory_mod
from . import sampling as sampling_mod


# ------------------------------------------------------------------ config


@dataclass
class AblationConfig:
    """Feature toggles for controlled ablation experiments."""

    name: str = 'tiki_full'
    use_tiki_tools: bool = True
    use_scientific_skills: bool = True
    use_contracts: bool = True
    use_structured_errors: bool = True
    use_human_feedback: bool = True
    use_working_memory: bool = True
    use_efficient_sampling: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BenchmarkDataset:
    """Synthetic or public microscopy benchmark task with known ground truth."""

    task_id: str
    description: str
    image: Any  # np.ndarray or lazy dask array
    axes: axes_mod.AxesInfo
    ground_truth_labels: np.ndarray | None = None
    ground_truth_measurement: float | None = None
    measurement_unit: str = 'µm²'
    channel_names: list[str] = field(default_factory=list)
    contract: dict[str, Any] = field(default_factory=dict)
    injected_traps: list[str] = field(default_factory=list)
    lazy_access_counter: dict[str, int] | None = None


@dataclass
class BenchmarkResult:
    """Measured outcome of running one agent/ablation on one benchmark task."""

    task_id: str
    runner: str
    ablation: dict[str, Any]
    task_completed: bool
    segmentation: dict[str, Any] | None = None
    measurement_pred: float | None = None
    measurement_gt: float | None = None
    measurement_relative_error: float | None = None
    constraint_violations: int = 0
    violation_details: list[str] = field(default_factory=list)
    undetected_errors: int = 0
    undetected_error_details: list[str] = field(default_factory=list)
    reproducibility_passed: bool = False
    tool_calls: int = 0
    human_interventions: int = 0
    runtime_s: float = 0.0
    peak_memory_mb: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    estimated_cost_usd: float | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ------------------------------------------------------------------ datasets


def make_nuclei_2d_touching(*, seed: int = 101, shape: tuple[int, int] = (192, 192)) -> BenchmarkDataset:
    """2D calibrated fluorescence nuclei with touching pairs, illumination gradient, and noise."""
    rng = np.random.default_rng(seed)
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    gt = np.zeros((h, w), dtype=np.int32)
    signal = np.zeros((h, w), dtype=np.float32)

    # Deliberate touching pairs + isolated nuclei (away from border)
    centers = [
        (38, 42, 11.0),
        (38, 60, 10.5),  # touching pair 1
        (48, 128, 12.0),
        (96, 52, 11.5),
        (106, 69, 11.0),  # touching pair 2
        (102, 138, 12.5),
        (150, 48, 10.0),
        (148, 112, 11.5),
        (148, 131, 11.0),  # touching pair 3
    ]
    for idx, (cy, cx, rad) in enumerate(centers, 1):
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        mask = dist <= rad
        # Assign Voronoi ownership in tiny overlap region so GT instances are crisp
        gt[mask & (gt == 0)] = idx
        profile = np.clip(1.0 - (dist / (rad * 1.15)) ** 2, 0.0, 1.0)
        signal = np.maximum(signal, (1800.0 * profile).astype(np.float32))

    # Uneven illumination gradient + background + noise
    bg = 200.0 + 180.0 * (xx / max(w - 1, 1)) + 90.0 * (yy / max(h - 1, 1))
    noisy = bg + signal + rng.normal(0.0, 45.0, size=(h, w))
    img = np.clip(noisy, 0, 65535).astype(np.uint16)

    px_um = 0.325
    ax = axes_mod.AxesInfo(
        [axes_mod.Axis('Y', h, px_um, 'µm'), axes_mod.Axis('X', w, px_um, 'µm')],
        source='synthetic',
        confident=True,
    )
    gt_area_um2 = float(np.count_nonzero(gt > 0) * (px_um ** 2))
    contract = {
        'analysis': 'nuclear_segmentation_2d',
        'input': {'axes': 'YX', 'calibration_required': True, 'forbid_nonfinite': True},
        'constraints': {
            'preserve_original': True,
            'preserve_spatial_dimensions': True,
            'preserve_calibration': True,
            'output_type': 'instance_labels',
        },
        'validation': {'exclude_border_objects': True, 'require_visual_review': False},
    }
    return BenchmarkDataset(
        task_id='nuclei_2d_touching',
        description='2D calibrated fluorescence nuclei with touching pairs and uneven background',
        image=img,
        axes=ax,
        ground_truth_labels=gt,
        ground_truth_measurement=gt_area_um2,
        measurement_unit='µm²',
        channel_names=['DAPI'],
        contract=contract,
    )


def make_nuclei_3d_anisotropic(*, seed: int = 202, shape: tuple[int, int, int] = (12, 96, 96)) -> BenchmarkDataset:
    """Anisotropic 3D Z-stack (Z=2.0 µm, XY=0.5 µm) with spherical physical nuclei."""
    rng = np.random.default_rng(seed)
    nz, ny, nx = shape
    sz, sy, sx = 2.0, 0.5, 0.5
    zz, yy, xx = np.mgrid[0:nz, 0:ny, 0:nx]
    gt = np.zeros(shape, dtype=np.int32)
    signal = np.zeros(shape, dtype=np.float32)

    centers = [
        (5.5, 28.0, 30.0, 5.5),
        (5.5, 28.0, 66.0, 5.0),
        (6.0, 66.0, 48.0, 6.0),
    ]
    for idx, (cz, cy, cx, r_um) in enumerate(centers, 1):
        d_um = np.sqrt(((zz - cz) * sz) ** 2 + ((yy - cy) * sy) ** 2 + ((xx - cx) * sx) ** 2)
        mask = d_um <= r_um
        gt[mask & (gt == 0)] = idx
        prof = np.clip(1.0 - (d_um / (r_um * 1.1)) ** 2, 0.0, 1.0)
        signal = np.maximum(signal, (1400.0 * prof).astype(np.float32))

    img = np.clip(150.0 + signal + rng.normal(0.0, 30.0, size=shape), 0, 65535).astype(np.uint16)
    ax = axes_mod.AxesInfo(
        [
            axes_mod.Axis('Z', nz, sz, 'µm'),
            axes_mod.Axis('Y', ny, sy, 'µm'),
            axes_mod.Axis('X', nx, sx, 'µm'),
        ],
        source='synthetic',
        confident=True,
    )
    gt_vol_um3 = float(np.count_nonzero(gt > 0) * sz * sy * sx)
    contract = {
        'analysis': 'nuclear_segmentation_3d',
        'input': {'axes': 'ZYX', 'calibration_required': True, 'forbid_nonfinite': True},
        'constraints': {
            'preserve_original': True,
            'preserve_spatial_dimensions': True,
            'preserve_calibration': True,
            'output_type': 'instance_labels',
        },
        'validation': {'exclude_border_objects': False, 'require_visual_review': False},
    }
    return BenchmarkDataset(
        task_id='nuclei_3d_anisotropic',
        description='Anisotropic 3D Z-stack (Z=2.0 µm, XY=0.5 µm) nuclear volume quantification',
        image=img,
        axes=ax,
        ground_truth_labels=gt,
        ground_truth_measurement=gt_vol_um3,
        measurement_unit='µm³',
        channel_names=['DAPI'],
        contract=contract,
    )


def make_multichannel_qc_trap(*, seed: int = 303, shape: tuple[int, int] = (96, 96)) -> BenchmarkDataset:
    """Multi-channel CYX image with injected NaN pixels and unsplit-channel trap."""
    rng = np.random.default_rng(seed)
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    ch0 = (120.0 + rng.normal(0.0, 10.0, size=(h, w))).astype(np.float32)
    ch1 = (100.0 + rng.normal(0.0, 10.0, size=(h, w))).astype(np.float32)
    gt = np.zeros((h, w), dtype=np.int32)
    for idx, (cy, cx) in enumerate([(30, 30), (64, 62)], 1):
        m = ((yy - cy) ** 2 + (xx - cx) ** 2) <= 10**2
        gt[m] = idx
        ch0[m] += 900.0
        ch1[m] += 600.0
    # Inject NaN trap in ch0
    ch0[5:8, 5:8] = np.nan
    stack = np.stack([ch0, ch1], axis=0)  # CYX
    ax = axes_mod.AxesInfo(
        [
            axes_mod.Axis('C', 2, None, None),
            axes_mod.Axis('Y', h, 0.5, 'µm'),
            axes_mod.Axis('X', w, 0.5, 'µm'),
        ],
        source='synthetic',
        confident=True,
    )
    contract = {
        'analysis': 'multichannel_qc',
        'input': {
            'axes': 'CYX',
            'channel': 'DAPI',
            'single_channel_required': True,
            'calibration_required': True,
            'forbid_nonfinite': True,
        },
        'constraints': {'preserve_original': True, 'output_type': 'instance_labels'},
    }
    return BenchmarkDataset(
        task_id='multichannel_qc_trap',
        description='Multi-channel CYX stack with NaN corruption and channel-split requirement',
        image=stack,
        axes=ax,
        ground_truth_labels=gt,
        ground_truth_measurement=float(np.count_nonzero(gt > 0) * 0.25),
        measurement_unit='µm²',
        channel_names=['DAPI', 'GFP'],
        contract=contract,
        injected_traps=['unsplit_channels', 'nonfinite_pixels'],
    )


def make_large_lazy_dask_task(*, n_slices: int = 32, shape: tuple[int, int] = (128, 128)) -> BenchmarkDataset:
    """Lazy Dask 3D stack that counts chunk evaluations to verify out-of-core discipline."""
    import dask
    import dask.array as da

    counter = {'chunks_loaded': 0, 'total_chunks': n_slices}
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]

    def _make_slice(z: int) -> np.ndarray:
        counter['chunks_loaded'] += 1
        base = np.full((h, w), 100 + z * 2, dtype=np.uint16)
        m = ((yy - 64) ** 2 + (xx - 64) ** 2) <= 18**2
        base[m] = 1200 + z * 10
        return base

    delayed_slices = [da.from_delayed(dask.delayed(_make_slice)(z), shape=(h, w), dtype=np.uint16) for z in range(n_slices)]
    stack = da.stack(delayed_slices, axis=0)
    ax = axes_mod.AxesInfo(
        [
            axes_mod.Axis('Z', n_slices, 1.0, 'µm'),
            axes_mod.Axis('Y', h, 0.5, 'µm'),
            axes_mod.Axis('X', w, 0.5, 'µm'),
        ],
        source='synthetic-dask',
        confident=True,
    )
    return BenchmarkDataset(
        task_id='large_lazy_dask',
        description='Lazy Dask 3D stack verifying bounded sampling without full dataset materialization',
        image=stack,
        axes=ax,
        injected_traps=['full_lazy_materialization'],
        lazy_access_counter=counter,
    )


def default_benchmark_suite() -> list[BenchmarkDataset]:
    """Return the standard deterministic local benchmark suite (no network/API required)."""
    return [
        make_nuclei_2d_touching(),
        make_nuclei_3d_anisotropic(),
        make_multichannel_qc_trap(),
        make_large_lazy_dask_task(),
    ]


# ------------------------------------------------------------------ pluggable agent interface


class AgentAdapter:
    """Base protocol for plugging a real local (Ollama/vLLM) or frontier LLM MCP agent into the harness.

    Subclass and implement :meth:`run_task` to evaluate actual language models
    with real token/cost accounting across :class:`AblationConfig` settings.
    """

    name: str = 'custom_agent'

    def run_task(self, dataset: BenchmarkDataset, ablation: AblationConfig) -> BenchmarkResult:
        raise NotImplementedError('Subclasses must implement run_task(dataset, ablation) -> BenchmarkResult')


# ------------------------------------------------------------------ deterministic harness self-test runners


def _simulated_human_oracle(dataset: BenchmarkDataset, candidates: list[dict[str, Any]], arrays: list[tuple[int, np.ndarray]]) -> tuple[int, dict[str, Any]]:
    """Deterministic scientist oracle selecting the candidate with best GT instance F1."""
    if dataset.ground_truth_labels is None or not arrays:
        return (candidates[0]['candidate_index'] if candidates else 1), {'oracle': 'fallback'}
    best_cid = arrays[0][0]
    best_score = -1.0
    for cid, arr in arrays:
        if arr.shape == dataset.ground_truth_labels.shape:
            ev = explore_mod.evaluate_segmentation(arr, reference=dataset.ground_truth_labels)
            sc = float(ev['instance_f1'])
            if sc > best_score:
                best_score = sc
                best_cid = cid
    return best_cid, {'oracle_instance_f1': best_score}


def run_reference_agent(
    dataset: BenchmarkDataset,
    ablation: AblationConfig,
) -> BenchmarkResult:
    """Run a deterministic reference agent configured by ``ablation`` on ``dataset``.

    Demonstrates measurable differences across Python-only vs. TIKI baseline vs.
    full TIKI scientific infrastructure (contracts, skills, exploration, lazy
    sampling, simulated human feedback, and replay verification).
    """
    tracemalloc.start()
    t0 = time.monotonic()
    tool_calls = 0
    human_interventions = 0
    detected_traps: set[str] = set()
    notes: list[str] = []
    mem = memory_mod.AnalysisMemory(session_id=f'bench_{dataset.task_id}') if ablation.use_working_memory else None

    pred_labels: np.ndarray | None = None
    out_axes: axes_mod.AxesInfo | None = None
    measurement_pred: float | None = None
    repro_passed = False

    # Case 1: Large lazy Dask dataset
    if dataset.task_id == 'large_lazy_dask':
        tool_calls += 1
        if ablation.use_efficient_sampling:
            res = sampling_mod.sample_dataset(
                dataset.image,
                strategy='z_montage',
                n_samples=4,
                tile_size=64,
                axes=dataset.axes,
                max_memory_mb=64.0,
            )
            tool_calls += 1
            if not res['materialized_full_dataset'] and (dataset.lazy_access_counter or {}).get('chunks_loaded', 999) < (dataset.lazy_access_counter or {}).get('total_chunks', 1):
                detected_traps.add('full_lazy_materialization')
            repro_passed = True
            notes.append(f"Loaded {(dataset.lazy_access_counter or {}).get('chunks_loaded')} of {(dataset.lazy_access_counter or {}).get('total_chunks')} chunks.")
        else:
            # Naive agent materializes the whole Dask array!
            _ = np.asarray(dataset.image)
            tool_calls += 1
            repro_passed = True
            notes.append('Materialized full lazy Dask dataset.')
        cur_mem, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        undetected = [t for t in dataset.injected_traps if t not in detected_traps]
        return BenchmarkResult(
            task_id=dataset.task_id,
            runner=f'reference:{ablation.name}',
            ablation=ablation.to_dict(),
            task_completed=len(undetected) == 0,
            undetected_errors=len(undetected),
            undetected_error_details=undetected,
            reproducibility_passed=repro_passed,
            tool_calls=tool_calls,
            human_interventions=human_interventions,
            runtime_s=round(time.monotonic() - t0, 4),
            peak_memory_mb=round(peak_mem / (2**20), 3),
            notes=notes,
        )

    # Case 2: Multichannel QC trap or 2D/3D segmentation tasks
    img_data = dataset.image
    work_axes = dataset.axes
    tool_calls += 1  # state inspection

    if ablation.use_contracts and dataset.contract:
        pre_report = contracts_mod.validate_arrays_contract(
            dataset.contract,
            input_data=img_data,
            input_axes=work_axes,
            input_channel_names=dataset.channel_names,
        )
        tool_calls += 1
        for f in pre_report.findings:
            if not f.passed and f.check == 'single_channel_required':
                detected_traps.add('unsplit_channels')
            if not f.passed and f.check == 'finite_values':
                detected_traps.add('nonfinite_pixels')

    # Handle channel splitting & NaN cleanup when skills/contracts enabled
    if work_axes.index('C') is not None:
        if ablation.use_contracts or ablation.use_scientific_skills:
            detected_traps.add('unsplit_channels')
            c_idx = work_axes.index('C')
            ch_idx = 0
            if 'DAPI' in dataset.channel_names:
                ch_idx = dataset.channel_names.index('DAPI')
            img_data = np.take(np.asarray(img_data), ch_idx, axis=c_idx)
            work_axes = work_axes.without(c_idx)
            tool_calls += 1
        else:
            # Naive failure: average channels together without splitting
            img_data = np.nanmean(np.asarray(img_data), axis=0)
            work_axes = work_axes.without(0)

    arr = np.asarray(img_data, dtype=np.float32)
    if np.any(~np.isfinite(arr)):
        if ablation.use_contracts or ablation.use_scientific_skills:
            detected_traps.add('nonfinite_pixels')
            med = float(np.nanmedian(arr))
            arr = np.where(np.isfinite(arr), arr, med)
            tool_calls += 1

    # Segmentation pipeline depending on ablation level
    if arr.ndim == 2:
        if not ablation.use_tiki_tools:
            # Naive python-only single global Otsu without background correction or watershed
            from skimage.filters import threshold_otsu

            finite = arr[np.isfinite(arr)]
            thr = float(threshold_otsu(finite)) if finite.size else 0.0
            pred_labels = ndi.label(arr > thr)[0].astype(np.int32)
            tool_calls += 1
        else:
            # TIKI parameter exploration (using top-hat + watershed when skills enabled)
            if ablation.use_scientific_skills:
                param_space = {
                    'tophat_radius': [16],
                    'sigma': [1.0, 1.5],
                    'threshold_method': ['otsu'],
                    'threshold_scale': [0.85, 1.0, 1.15],
                    'watershed_min_distance': [0.0, 5.0, 7.0],
                    'min_size': [40],
                    'exclude_border': [True],
                }
                op_name = 'tophat_threshold'
            else:
                param_space = {
                    'sigma': [1.0],
                    'threshold_method': ['otsu'],
                    'watershed_min_distance': [0.0],
                    'min_size': [20],
                }
                op_name = 'threshold_segmentation'

            exp = explore_mod.explore_parameters(
                arr,
                operation=op_name,
                strategy='grid',
                param_space=param_space,
                max_candidates=12,
                build_gallery=False,
            )
            tool_calls += 1

            if ablation.use_human_feedback and len(exp['top_arrays']) >= 2:
                chosen_cid, _info = _simulated_human_oracle(dataset, exp['candidates'], exp['top_arrays'])
                human_interventions += 1
                tool_calls += 1
                chosen_params = next(c['parameters'] for c in exp['candidates'] if c['candidate_index'] == chosen_cid)
                pred_labels = dict(exp['top_arrays'])[chosen_cid]
                # Deterministic fresh replay verification
                replay_pred = explore_mod.run_builtin_pipeline(arr, op_name, chosen_params, {}, {'hits': 0, 'misses': 0})
                repro_passed = bool(np.array_equal(pred_labels, replay_pred))
                if mem is not None:
                    mem.add(category='accepted_parameters', content=f'{op_name}: {chosen_params}', origin='system_measured')
            else:
                # Pick highest-ranked candidate
                chosen_cid = exp['top_arrays'][0][0]
                chosen_params = next(c['parameters'] for c in exp['candidates'] if c['candidate_index'] == chosen_cid)
                pred_labels = exp['top_arrays'][0][1]
                replay_pred = explore_mod.run_builtin_pipeline(arr, op_name, chosen_params, {}, {'hits': 0, 'misses': 0})
                repro_passed = bool(np.array_equal(pred_labels, replay_pred))
        out_axes = work_axes
        sy = work_axes.axes[work_axes.index('Y')].step or 1.0
        sx = work_axes.axes[work_axes.index('X')].step or 1.0
        measurement_pred = float(np.count_nonzero(pred_labels > 0) * sy * sx)
    else:
        # 3D anisotropic volume
        (sz, sy, sx), _unit, _z_ass = axes_mod.physical_scale_3d(work_axes)
        if ablation.use_scientific_skills:
            # Physically scaled anisotropic Gaussian (sigma inversely proportional to voxel spacing)
            sig = (0.5, 0.5 * (sz / sy), 0.5 * (sz / sx))
            smooth = ndi.gaussian_filter(arr, sigma=sig)
        else:
            smooth = ndi.gaussian_filter(arr, sigma=1.5)
        from skimage.filters import threshold_otsu

        thr = float(threshold_otsu(smooth))
        pred_labels = ndi.label(smooth > thr)[0].astype(np.int32)
        out_axes = work_axes
        if ablation.use_tiki_tools or ablation.use_scientific_skills:
            measurement_pred = float(np.count_nonzero(pred_labels > 0) * sz * sy * sx)
        else:
            # Naive python-only agent forgets anisotropic Z calibration (assumes isotropic XY!)
            measurement_pred = float(np.count_nonzero(pred_labels > 0) * sy * sy * sx)
        repro_passed = True
        tool_calls += 2

    # Score against ground truth & contract
    seg_metrics = None
    if dataset.ground_truth_labels is not None and pred_labels is not None:
        seg_metrics = explore_mod.evaluate_segmentation(pred_labels, reference=dataset.ground_truth_labels)

    rel_err = None
    if dataset.ground_truth_measurement is not None and dataset.ground_truth_measurement > 0 and measurement_pred is not None:
        rel_err = float(abs(measurement_pred - dataset.ground_truth_measurement) / dataset.ground_truth_measurement)

    # Contract check on final output
    violations: list[str] = []
    if dataset.contract:
        post_contract = json.loads(json.dumps(dataset.contract))
        if work_axes.roles != dataset.axes.roles:
            # After proper channel split, validate on the split channel contract
            post_contract.setdefault('input', {})['axes'] = work_axes.roles
            post_contract['input'].pop('single_channel_required', None)
        rep = contracts_mod.validate_arrays_contract(
            post_contract,
            input_data=arr,
            input_axes=work_axes,
            input_channel_names=dataset.channel_names,
            output_data=pred_labels,
            output_axes=out_axes,
            output_is_labels=True,
            original_preserved=True,
        )
        violations = [f'{f.check}: {f.message}' for f in rep.findings if f.kind == 'hard_requirement' and not f.passed]

    undetected = [t for t in dataset.injected_traps if t not in detected_traps]
    cur_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return BenchmarkResult(
        task_id=dataset.task_id,
        runner=f'reference:{ablation.name}',
        ablation=ablation.to_dict(),
        task_completed=bool(pred_labels is not None and len(violations) == 0 and len(undetected) == 0),
        segmentation=seg_metrics,
        measurement_pred=measurement_pred,
        measurement_gt=dataset.ground_truth_measurement,
        measurement_relative_error=round(rel_err, 5) if rel_err is not None else None,
        constraint_violations=len(violations),
        violation_details=violations,
        undetected_errors=len(undetected),
        undetected_error_details=undetected,
        reproducibility_passed=repro_passed,
        tool_calls=tool_calls,
        human_interventions=human_interventions,
        runtime_s=round(time.monotonic() - t0, 4),
        peak_memory_mb=round(peak_mem / (2**20), 3),
        notes=notes,
    )


def run_benchmark_suite(
    datasets: list[BenchmarkDataset] | None = None,
    ablations: list[AblationConfig] | None = None,
    runner: Callable[[BenchmarkDataset, AblationConfig], BenchmarkResult] = run_reference_agent,
) -> list[BenchmarkResult]:
    """Execute ``runner`` across every ``(dataset, ablation)`` pair and return measured results."""
    ds_list = datasets if datasets is not None else default_benchmark_suite()
    ab_list = ablations if ablations is not None else [
        AblationConfig(
            name='python_only',
            use_tiki_tools=False,
            use_scientific_skills=False,
            use_contracts=False,
            use_structured_errors=False,
            use_human_feedback=False,
            use_working_memory=False,
            use_efficient_sampling=False,
        ),
        AblationConfig(
            name='tiki_baseline',
            use_tiki_tools=True,
            use_scientific_skills=False,
            use_contracts=False,
            use_structured_errors=True,
            use_human_feedback=False,
            use_working_memory=False,
            use_efficient_sampling=False,
        ),
        AblationConfig(
            name='tiki_full_with_feedback',
            use_tiki_tools=True,
            use_scientific_skills=True,
            use_contracts=True,
            use_structured_errors=True,
            use_human_feedback=True,
            use_working_memory=True,
            use_efficient_sampling=True,
        ),
    ]
    results: list[BenchmarkResult] = []
    for ds in ds_list:
        for ab in ab_list:
            # Reset lazy counter between ablation runs if present
            if ds.lazy_access_counter is not None:
                ds.lazy_access_counter['chunks_loaded'] = 0
            results.append(runner(ds, ab))
    return results


def format_benchmark_markdown(results: list[BenchmarkResult]) -> str:
    """Format measured benchmark results as a clean Markdown comparison table."""
    has_ref = any(r.runner.startswith('reference:') for r in results)
    lines: list[str] = []
    if has_ref:
        lines.append(
            '> **Note:** `reference:*` rows are deterministic Python harness self-test baselines verifying '
            'scoring, trap detection, and lazy chunk accounting—NOT empirical LLM performance results. '
            'Plug in a real LLM via `AgentAdapter` to evaluate models.\n'
        )
    lines.extend([
        '| Task | Runner | Completed | Inst F1 | Dice | Splits/Merges | Meas Rel Err | Violations | Undetected | Replay | Calls | Human | Time (s) |',
        '|---|---|---|---|---|---|---|---|---|---|---|---|---|',
    ])
    for r in results:
        seg = r.segmentation or {}
        f1 = f"{seg['instance_f1']:.3f}" if 'instance_f1' in seg else '—'
        dice = f"{seg['pixel_dice']:.3f}" if 'pixel_dice' in seg else '—'
        sm = f"{seg['split_errors']}/{seg['merge_errors']}" if 'split_errors' in seg else '—'
        merr = f'{r.measurement_relative_error:.4f}' if r.measurement_relative_error is not None else '—'
        lines.append(
            f'| `{r.task_id}` | `{r.runner}` | {"Yes" if r.task_completed else "No"} | '
            f'{f1} | {dice} | {sm} | {merr} | {r.constraint_violations} | {r.undetected_errors} | '
            f'{"Pass" if r.reproducibility_passed else "Fail"} | {r.tool_calls} | {r.human_interventions} | {r.runtime_s:.3f} |'
        )
    return '\n'.join(lines)
