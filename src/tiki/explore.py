"""Budgeted parameter exploration, segmentation metrics, and candidate galleries.

Built on TIKI's pure-NumPy image operations so exploration works both headlessly
(benchmarks, scripts) and inside live napari sessions. Supports grid search,
seeded random search, explicit candidate lists, intermediate result caching,
runtime/memory/candidate budgets, ground-truth instance metrics (with split and
merge error counts), clearly labeled unvalidated proxy metrics, and separate
held-out validation regions/datasets.
"""

from __future__ import annotations

import itertools
import time
from typing import Any, Callable

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from skimage import filters as sk_filters
from skimage import morphology as sk_morph
from skimage import segmentation as sk_seg

from . import errors as err_mod
from . import sampling


# ------------------------------------------------------------------ metrics


def _binary_boundary(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if m.size == 0 or not np.any(m):
        return np.zeros_like(m, dtype=bool)
    eroded = ndi.binary_erosion(m)
    return m ^ eroded


def _label_boundaries(labels: np.ndarray) -> np.ndarray:
    arr = np.asarray(labels)
    if arr.ndim != 2 or arr.size == 0:
        return _binary_boundary(arr > 0)
    h, w = arr.shape
    edge = np.zeros((h, w), dtype=bool)
    if h > 1:
        dy = arr[1:, :] != arr[:-1, :]
        edge[1:, :] |= dy & (arr[1:, :] > 0)
        edge[:-1, :] |= dy & (arr[:-1, :] > 0)
    if w > 1:
        dx = arr[:, 1:] != arr[:, :-1]
        edge[:, 1:] |= dx & (arr[:, 1:] > 0)
        edge[:, :-1] |= dx & (arr[:, :-1] > 0)
    return edge


def evaluate_segmentation(
    pred: np.ndarray,
    *,
    reference: np.ndarray | None = None,
    raw_image: np.ndarray | None = None,
    iou_threshold: float = 0.5,
    boundary_tolerance_px: int = 1,
) -> dict[str, Any]:
    """Evaluate a predicted instance label array against ground truth or proxy metrics.

    Never presents proxy metrics as ground-truth accuracy: the return payload
    explicitly sets ``ground_truth_available`` and ``metric_kind``.
    """
    p = np.asarray(pred)
    if p.size == 0:
        raise err_mod.TikiAgentError(err_mod.INVALID_LABELS, 'Predicted label array is empty.')
    if not (np.issubdtype(p.dtype, np.integer) or p.dtype == np.bool_):
        raise err_mod.TikiAgentError(
            err_mod.INVALID_LABELS,
            f'Predicted labels must be integer or boolean, got {p.dtype}.',
        )
    if p.dtype == np.bool_:
        p = ndi.label(p)[0]
    if np.min(p) < 0:
        raise err_mod.TikiAgentError(err_mod.INVALID_LABELS, 'Predicted labels contain negative IDs.')

    p_vals, p_counts = np.unique(p, return_counts=True)
    p_fg_mask = p_vals > 0
    p_ids = p_vals[p_fg_mask]
    p_areas = p_counts[p_fg_mask]
    n_pred = int(p_ids.size)
    fg_frac = float(np.mean(p > 0))

    if reference is None:
        # Unvalidated proxy metrics ONLY
        area_med = float(np.median(p_areas)) if n_pred else 0.0
        area_mean = float(np.mean(p_areas)) if n_pred else 0.0
        area_std = float(np.std(p_areas)) if n_pred else 0.0
        area_cv = float(area_std / area_mean) if area_mean > 0 else 0.0
        border_ids = set()
        if p.ndim >= 2:
            for sl in (p[..., 0, :], p[..., -1, :], p[..., :, 0], p[..., :, -1]):
                border_ids.update(int(x) for x in np.unique(sl) if int(x) > 0)
        border_frac = float(len(border_ids) / n_pred) if n_pred else 0.0
        contrast_ratio = None
        if raw_image is not None and np.asarray(raw_image).shape[: p.ndim] == p.shape:
            raw = np.asarray(raw_image, dtype=np.float64)
            if raw.ndim > p.ndim:
                raw = raw[..., :3].mean(axis=-1)
            fg_vals = raw[p > 0]
            bg_vals = raw[p == 0]
            fg_vals = fg_vals[np.isfinite(fg_vals)]
            bg_vals = bg_vals[np.isfinite(bg_vals)]
            if fg_vals.size > 0 and bg_vals.size > 0:
                bg_std = float(np.std(bg_vals))
                contrast_ratio = float((np.mean(fg_vals) - np.mean(bg_vals)) / max(bg_std, 1e-6))
        return {
            'ground_truth_available': False,
            'metric_kind': 'proxy_unvalidated',
            'warning': (
                'Ground truth is unavailable. These are unvalidated proxy metrics and '
                'do NOT establish biological segmentation accuracy.'
            ),
            'num_objects': n_pred,
            'foreground_fraction': fg_frac,
            'area_median_px': area_med,
            'area_mean_px': area_mean,
            'area_cv': area_cv,
            'border_object_fraction': border_frac,
            'fg_bg_contrast_snr': contrast_ratio,
        }

    # --- Ground-truth evaluation ---
    gt = np.asarray(reference)
    if gt.shape != p.shape:
        raise err_mod.TikiAgentError(
            err_mod.INCOMPATIBLE_DIMENSIONS,
            f'Predicted labels shape {p.shape} does not match reference shape {gt.shape}.',
            expected=list(gt.shape),
            actual=list(p.shape),
        )
    if gt.dtype == np.bool_:
        gt = ndi.label(gt)[0]

    ma, mb = p > 0, gt > 0
    inter = int(np.count_nonzero(ma & mb))
    union = int(np.count_nonzero(ma | mb))
    fg_sum = int(np.count_nonzero(ma)) + int(np.count_nonzero(mb))
    pixel_iou = float(inter / union) if union > 0 else 1.0
    pixel_dice = float(2.0 * inter / fg_sum) if fg_sum > 0 else 1.0

    g_vals, g_counts = np.unique(gt, return_counts=True)
    g_fg = g_vals > 0
    g_ids = g_vals[g_fg]
    g_areas = g_counts[g_fg]
    n_gt = int(g_ids.size)

    # Fast contingency matrix via flat pair hashing
    p_idx_map = {int(v): i for i, v in enumerate(p_ids)}
    g_idx_map = {int(v): i for i, v in enumerate(g_ids)}
    overlap = np.zeros((n_gt, n_pred), dtype=np.int64)
    if n_gt > 0 and n_pred > 0:
        both = ma & mb
        if np.any(both):
            gt_b = gt[both].ravel()
            pr_b = p[both].ravel()
            # Map IDs to dense indices
            g_max = int(g_ids.max()) + 1
            p_max = int(p_ids.max()) + 1
            if g_max < 200_000 and p_max < 200_000:
                g_lut = np.full(g_max, -1, dtype=np.int64)
                p_lut = np.full(p_max, -1, dtype=np.int64)
                g_lut[g_ids] = np.arange(n_gt)
                p_lut[p_ids] = np.arange(n_pred)
                gi = g_lut[gt_b]
                pi = p_lut[pr_b]
                np.add.at(overlap, (gi, pi), 1)
            else:
                for gv, pv in zip(gt_b.tolist(), pr_b.tolist()):
                    overlap[g_idx_map[gv], p_idx_map[pv]] += 1

    iou_mat = np.zeros((n_gt, n_pred), dtype=np.float64)
    if n_gt > 0 and n_pred > 0:
        union_mat = g_areas[:, None] + p_areas[None, :] - overlap
        valid_u = union_mat > 0
        iou_mat[valid_u] = overlap[valid_u] / union_mat[valid_u]

    # One-to-one instance matching (Hungarian algorithm maximizing IoU)
    matched_ious: list[float] = []
    if n_gt > 0 and n_pred > 0:
        row_ind, col_ind = linear_sum_assignment(-iou_mat)
        for r, c in zip(row_ind.tolist(), col_ind.tolist()):
            val = float(iou_mat[r, c])
            if val >= float(iou_threshold):
                matched_ious.append(val)

    tp = len(matched_ious)
    fp = n_pred - tp
    fn = n_gt - tp
    inst_prec = float(tp / n_pred) if n_pred > 0 else (1.0 if n_gt == 0 else 0.0)
    inst_rec = float(tp / n_gt) if n_gt > 0 else (1.0 if n_pred == 0 else 0.0)
    inst_f1 = float(2.0 * inst_prec * inst_rec / (inst_prec + inst_rec)) if (inst_prec + inst_rec) > 0 else 0.0

    # Split and merge error detection:
    # A GT object is "split" if >= 2 predicted objects each have >= 20% of their area inside that GT object
    # A pred object is a "merge" if it covers >= 20% of each of >= 2 distinct GT objects
    split_errors = 0
    merge_errors = 0
    if n_gt > 0 and n_pred > 0:
        pred_frac_in_gt = overlap / np.maximum(p_areas[None, :], 1)
        gt_frac_in_pred = overlap / np.maximum(g_areas[:, None], 1)
        sig_for_split = (pred_frac_in_gt >= 0.25) & (overlap >= 4)
        split_errors = int(np.count_nonzero(np.sum(sig_for_split, axis=1) >= 2))
        sig_for_merge = (gt_frac_in_pred >= 0.25) & (overlap >= 4)
        merge_errors = int(np.count_nonzero(np.sum(sig_for_merge, axis=0) >= 2))

    # Boundary agreement (symmetric boundary F1 within tolerance px)
    b_pred = _label_boundaries(p)
    b_gt = _label_boundaries(gt)
    if np.any(b_pred) and np.any(b_gt):
        tol = max(0, int(boundary_tolerance_px))
        if tol > 0:
            struct = ndi.generate_binary_structure(b_pred.ndim, 1)
            b_gt_dil = ndi.binary_dilation(b_gt, structure=struct, iterations=tol)
            b_pred_dil = ndi.binary_dilation(b_pred, structure=struct, iterations=tol)
        else:
            b_gt_dil = b_gt
            b_pred_dil = b_pred
        b_prec = float(np.count_nonzero(b_pred & b_gt_dil) / np.count_nonzero(b_pred))
        b_rec = float(np.count_nonzero(b_gt & b_pred_dil) / np.count_nonzero(b_gt))
        boundary_f1 = float(2.0 * b_prec * b_rec / (b_prec + b_rec)) if (b_prec + b_rec) > 0 else 0.0
    elif not np.any(b_pred) and not np.any(b_gt):
        boundary_f1 = 1.0
    else:
        boundary_f1 = 0.0

    return {
        'ground_truth_available': True,
        'metric_kind': 'ground_truth',
        'pixel_dice': pixel_dice,
        'pixel_iou': pixel_iou,
        'iou_threshold': float(iou_threshold),
        'instance_tp': tp,
        'instance_fp': fp,
        'instance_fn': fn,
        'instance_precision': inst_prec,
        'instance_recall': inst_rec,
        'instance_f1': inst_f1,
        'mean_matched_iou': float(np.mean(matched_ious)) if matched_ious else 0.0,
        'split_errors': split_errors,
        'merge_errors': merge_errors,
        'count_gt': n_gt,
        'count_pred': n_pred,
        'count_error': int(n_pred - n_gt),
        'abs_count_error': int(abs(n_pred - n_gt)),
        'boundary_f1': boundary_f1,
    }


# ------------------------------------------------------------------ pipelines


def _auto_threshold(arr: np.ndarray, method: str) -> float:
    m = str(method).lower()
    finite = arr[np.isfinite(arr)]
    if finite.size == 0 or float(np.std(finite)) == 0.0:
        return float(finite[0]) if finite.size else 0.0
    fn_map = {
        'otsu': sk_filters.threshold_otsu,
        'li': sk_filters.threshold_li,
        'triangle': sk_filters.threshold_triangle,
        'yen': sk_filters.threshold_yen,
        'isodata': sk_filters.threshold_isodata,
        'mean': sk_filters.threshold_mean,
    }
    fn = fn_map.get(m, sk_filters.threshold_otsu)
    return float(fn(finite))


def run_builtin_pipeline(
    image: np.ndarray,
    operation: str,
    params: dict[str, Any],
    cache: dict[tuple[Any, ...], Any],
    cache_stats: dict[str, int],
) -> np.ndarray:
    """Execute one built-in TIKI segmentation candidate with intermediate caching."""
    arr = np.asarray(image, dtype=np.float32)
    op = str(operation or 'threshold_segmentation').lower()

    def _cached(key: tuple[Any, ...], fn: Callable[[], Any]) -> Any:
        if key in cache:
            cache_stats['hits'] += 1
            return cache[key]
        cache_stats['misses'] += 1
        val = fn()
        cache[key] = val
        return val

    if op == 'tophat_threshold':
        radius = int(max(1, round(float(params.get('tophat_radius', 8)))))
        sigma = float(params.get('sigma', 1.0))
        top = _cached(('tophat', radius), lambda: sk_morph.white_tophat(arr, sk_morph.disk(radius) if arr.ndim == 2 else sk_morph.ball(radius)))
        smooth = _cached(('tophat_gauss', radius, sigma), lambda: ndi.gaussian_filter(top, sigma=sigma) if sigma > 0 else top)
    elif op == 'dog_puncta':
        s_lo = float(params.get('sigma_low', 1.0))
        s_hi = float(params.get('sigma_high', 3.0))
        g_lo = _cached(('gauss', s_lo), lambda: ndi.gaussian_filter(arr, sigma=s_lo) if s_lo > 0 else arr)
        g_hi = _cached(('gauss', s_hi), lambda: ndi.gaussian_filter(arr, sigma=s_hi) if s_hi > 0 else arr)
        smooth = g_lo - g_hi
    elif op == 'threshold_segmentation':
        sigma = float(params.get('sigma', 1.0))
        smooth = _cached(('gauss', sigma), lambda: ndi.gaussian_filter(arr, sigma=sigma) if sigma > 0 else arr)
    else:
        raise err_mod.TikiAgentError(
            err_mod.INVALID_PARAMETER,
            f'Unknown exploration operation {operation!r}',
            expected=['threshold_segmentation', 'tophat_threshold', 'dog_puncta'],
            actual=operation,
        )

    method = str(params.get('threshold_method', 'otsu')).lower()
    if method == 'manual' and 'threshold' in params:
        thr = float(params['threshold'])
    else:
        base_thr = _cached(('thr', id(smooth), method), lambda: _auto_threshold(smooth, method))
        thr = base_thr * float(params.get('threshold_scale', 1.0))

    mask = smooth > thr
    if params.get('fill_holes', True):
        mask = ndi.binary_fill_holes(mask)

    min_size = int(params.get('min_size', 0))
    watershed_dist = float(params.get('watershed_min_distance', 0.0))
    if watershed_dist > 0 and np.any(mask):
        dist = ndi.distance_transform_edt(mask)
        size = max(3, int(round(watershed_dist * 2)) | 1)
        local_max = (dist == ndi.maximum_filter(dist, size=size)) & mask & (dist > 0)
        markers, _ = ndi.label(local_max)
        labels = sk_seg.watershed(-dist, markers, mask=mask).astype(np.int32)
    else:
        labels = ndi.label(mask)[0].astype(np.int32)

    if min_size > 0 and np.any(labels):
        vals, counts = np.unique(labels, return_counts=True)
        drop = vals[(vals > 0) & (counts < min_size)]
        if drop.size > 0:
            labels[np.isin(labels, drop)] = 0
            labels = sk_seg.relabel_sequential(labels)[0].astype(np.int32)

    if params.get('exclude_border', False) and np.any(labels):
        labels = sk_seg.clear_border(labels).astype(np.int32)
        labels = sk_seg.relabel_sequential(labels)[0].astype(np.int32)

    return labels


# ------------------------------------------------------------------ engine


def _expand_candidates(
    *,
    strategy: str,
    param_space: dict[str, Any] | None,
    explicit_candidates: list[dict[str, Any]] | None,
    max_candidates: int,
    seed: int,
) -> list[dict[str, Any]]:
    strat = str(strategy or 'grid').lower()
    if strat == 'explicit':
        if not explicit_candidates:
            raise err_mod.TikiAgentError(err_mod.INVALID_PARAMETER, 'explicit strategy requires non-empty candidates list.')
        return [dict(c) for c in explicit_candidates[:max_candidates]]

    if not param_space or not isinstance(param_space, dict):
        raise err_mod.TikiAgentError(err_mod.INVALID_PARAMETER, f'{strat} strategy requires a param_space dictionary.')

    if strat == 'grid':
        keys = list(param_space.keys())
        val_lists = [v if isinstance(v, (list, tuple)) else [v] for v in param_space.values()]
        combos = [dict(zip(keys, vals)) for vals in itertools.product(*val_lists)]
        return combos[:max_candidates]

    if strat == 'random':
        rng = np.random.default_rng(int(seed))
        out: list[dict[str, Any]] = []
        for _ in range(max_candidates):
            cand: dict[str, Any] = {}
            for k, spec in param_space.items():
                if isinstance(spec, dict) and 'min' in spec and 'max' in spec:
                    lo, hi = float(spec['min']), float(spec['max'])
                    val = float(rng.uniform(lo, hi))
                    cand[k] = int(round(val)) if spec.get('type') == 'int' else round(val, 4)
                elif isinstance(spec, (list, tuple)) and len(spec) > 0:
                    idx = int(rng.integers(0, len(spec)))
                    cand[k] = spec[idx]
                else:
                    cand[k] = spec
            out.append(cand)
        return out

    raise err_mod.TikiAgentError(
        err_mod.INVALID_PARAMETER,
        f'Unknown search strategy {strategy!r}; expected grid, random, or explicit.',
    )


def explore_parameters(
    image: np.ndarray,
    *,
    operation: str = 'threshold_segmentation',
    strategy: str = 'grid',
    param_space: dict[str, Any] | None = None,
    explicit_candidates: list[dict[str, Any]] | None = None,
    reference: np.ndarray | None = None,
    val_image: np.ndarray | None = None,
    val_reference: np.ndarray | None = None,
    pipeline_fn: Callable[[np.ndarray, dict[str, Any], dict[Any, Any]], np.ndarray] | None = None,
    max_candidates: int = 16,
    max_runtime_s: float = 30.0,
    max_memory_mb: float = 256.0,
    seed: int = 42,
    keep_top_arrays: int = 4,
    build_gallery: bool = True,
    progress_cb: Callable[[int, int], bool | None] | None = None,
    cancel_cb: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run budgeted parameter exploration and return ranked results + optional gallery."""
    t0 = time.monotonic()
    arr = np.asarray(image)
    max_cands = max(1, int(max_candidates))
    candidates_params = _expand_candidates(
        strategy=strategy,
        param_space=param_space,
        explicit_candidates=explicit_candidates,
        max_candidates=max_cands,
        seed=seed,
    )

    # Check rough memory footprint before launching sweep
    est_one_bytes = int(arr.size) * 4
    max_mem_bytes = int(max(1.0, float(max_memory_mb)) * (2**20))
    if est_one_bytes * 2 > max_mem_bytes:
        raise err_mod.TikiAgentError(
            err_mod.MEMORY_BUDGET_EXCEEDED,
            f'Exploration region ({est_one_bytes / (2**20):.1f} MB per label map) exceeds max_memory_mb={max_memory_mb:.1f} MB.',
            corrective_actions=['Crop to a smaller representative region before running parameter exploration.'],
        )

    cache: dict[tuple[Any, ...], Any] = {}
    cache_stats = {'hits': 0, 'misses': 0}
    results: list[dict[str, Any]] = []
    label_arrays: list[tuple[int, np.ndarray]] = []
    cancelled = False
    budget_stopped_reason: str | None = None

    for idx, params in enumerate(candidates_params, 1):
        if cancel_cb is not None and cancel_cb():
            cancelled = True
            break
        if (time.monotonic() - t0) > float(max_runtime_s):
            budget_stopped_reason = f'runtime budget exceeded ({max_runtime_s:.1f}s)'
            break
        # Estimate cache + stored array memory
        stored_bytes = sum(a.nbytes for _, a in label_arrays) + sum(
            v.nbytes for v in cache.values() if isinstance(v, np.ndarray)
        )
        if stored_bytes > max_mem_bytes:
            cache.clear()

        ct0 = time.monotonic()
        if pipeline_fn is not None:
            pred = np.asarray(pipeline_fn(arr, params, cache))
        else:
            pred = run_builtin_pipeline(arr, operation, params, cache, cache_stats)
        c_ms = (time.monotonic() - ct0) * 1000.0

        metrics = evaluate_segmentation(pred, reference=reference, raw_image=arr)
        val_metrics = None
        if val_image is not None:
            val_cache: dict[tuple[Any, ...], Any] = {}
            val_stats = {'hits': 0, 'misses': 0}
            if pipeline_fn is not None:
                vpred = np.asarray(pipeline_fn(np.asarray(val_image), params, val_cache))
            else:
                vpred = run_builtin_pipeline(np.asarray(val_image), operation, params, val_cache, val_stats)
            val_metrics = evaluate_segmentation(vpred, reference=val_reference, raw_image=np.asarray(val_image))

        # Sorting key: instance_f1 when GT exists; otherwise simple object count sanity (explicitly NOT accuracy!)
        if metrics.get('ground_truth_available'):
            rank_score = float(metrics['instance_f1']) * 0.7 + float(metrics['pixel_dice']) * 0.3
            rank_basis = 'ground_truth_composite_f1_dice'
        else:
            # Neutral diagnostic ranking by FG/BG contrast SNR when available (explicitly flagged as proxy)
            snr = metrics.get('fg_bg_contrast_snr')
            rank_score = float(snr) if (snr is not None and metrics['num_objects'] > 0) else -1.0
            rank_basis = 'unvalidated_proxy_fg_bg_snr'

        results.append({
            'candidate_index': idx,
            'operation': operation,
            'parameters': dict(params),
            'duration_ms': round(c_ms, 2),
            'metrics': metrics,
            'validation_metrics': val_metrics,
            'rank_score': round(rank_score, 4),
            'rank_basis': rank_basis,
        })
        label_arrays.append((idx, pred))

        if progress_cb is not None and progress_cb(idx, len(candidates_params)) is False:
            cancelled = True
            break

    # Sort best-first
    results.sort(key=lambda r: r['rank_score'], reverse=True)
    top_ids = {r['candidate_index'] for r in results[: max(1, int(keep_top_arrays))]}
    arr_by_id = {cid: a for cid, a in label_arrays if cid in top_ids}
    top_arrays = [
        (r['candidate_index'], arr_by_id[r['candidate_index']])
        for r in results[: max(1, int(keep_top_arrays))]
        if r['candidate_index'] in arr_by_id
    ]

    gallery_rgb = None
    if build_gallery and top_arrays and arr.ndim == 2:
        tiles = [sampling._to_rgb_tile(arr, labels_crop=lbl) for _, lbl in top_arrays]
        labels_txt = [f'#{cid}' for cid, _ in top_arrays]
        gallery_rgb = sampling._compose_contact_sheet(tiles, labels_txt)

    return {
        'operation': operation,
        'strategy': strategy,
        'seed': int(seed),
        'evaluated': len(results),
        'requested': len(candidates_params),
        'cancelled': cancelled,
        'budget_stopped_reason': budget_stopped_reason,
        'ground_truth_used': reference is not None,
        'held_out_validation_used': val_image is not None,
        'metric_kind': 'ground_truth' if reference is not None else 'proxy_unvalidated',
        'accuracy_disclaimer': (
            None
            if reference is not None
            else 'No ground-truth annotations provided. Rankings reflect proxy diagnostics only, NOT established biological accuracy.'
        ),
        'cache_stats': cache_stats,
        'duration_ms': round((time.monotonic() - t0) * 1000.0, 2),
        'candidates': results,
        'top_arrays': top_arrays,
        'gallery_rgb': gallery_rgb,
    }
