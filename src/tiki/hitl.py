"""Human-in-the-loop (HITL) annotation helpers, active learning, callouts, and exports.

Closes the loop between human scientist feedback in napari and reproducible AI
analysis without requiring LLMs to write brittle ad-hoc NumPy glue code:

1. Annotation-to-action helpers:
   - ``summarize_annotation_intensities`` (foreground vs background intensity & threshold suggestion)
   - ``apply_object_feedback`` (drop FPs/artefacts, local watershed split on merges, merge splits)
   - ``filter_objects_by_examples`` (lightweight few-shot ridge/LDA classifier + uncertainty ranking)
   - ``annotations_to_reference_mask`` (convert annotations into a calibrated reference Labels layer)
2. Active-learning object selection & visual callouts:
   - ``select_uncertain_objects`` (prioritize merges, outliers, dim objects, and candidate disagreements)
   - ``highlight_objects`` (numbered canvas markers, focus bbox, and Z/T navigation)
   - ``prepare_annotation_layer`` (zero-setup color-coded napari annotation layer & tool arming)
3. Reusable standard exports:
   - ``export_annotations`` (GeoJSON FeatureCollection, CSV table, or calibrated Labels TIFF)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi
from skimage import measure
from skimage.draw import disk as draw_disk
from skimage.feature import peak_local_max
from skimage.segmentation import watershed as sk_watershed

from . import axes as axes_mod
from . import errors as err_mod
from . import interaction as inter_mod
from . import io as io_mod
from . import metadata as meta_mod
from . import roi as roi_mod

ANNOTATION_LAYER_PREFIX = 'TIKI Annotation'
AI_FOCUS_POINTS_NAME = 'ai focus'
AI_FOCUS_BOXES_NAME = 'ai focus boxes'

CATEGORY_COLORS: dict[str, str] = {
    'positive_example': '#22c55e',
    'negative_example': '#ef4444',
    'false_positive': '#ef4444',
    'false_negative': '#06b6d4',
    'merged_objects': '#a855f7',
    'split_object': '#ec4899',
    'incorrect_boundary': '#f97316',
    'background': '#3b82f6',
    'artefact': '#eab308',
    'uncertain': '#94a3b8',
    'custom': '#14b8a6',
}


def _resolve_viewer_and_layers(
    app: Any,
    *,
    window: str | int | None = None,
    image_layer: str | int | None = None,
    labels_layer: str | int | None = None,
) -> tuple[Any, Any | None, Any | None]:
    from napari.layers import Image, Labels

    from .macros import MacroAPI

    api = MacroAPI(app)
    viewer = api.viewer(window)

    img = None
    if image_layer is not None:
        img = api.layer(image_layer, window=viewer.title)
    else:
        img = roi_mod.target_image(viewer)

    lbl = None
    if labels_layer is not None:
        if isinstance(labels_layer, int):
            lbls = [ly for ly in viewer.layers if isinstance(ly, Labels) and ly.name not in roi_mod.PREVIEW_NAMES]
            lbl = lbls[labels_layer]
        else:
            lbl = next(
                (ly for ly in viewer.layers if isinstance(ly, Labels) and ly.name == str(labels_layer)),
                None,
            )
            if lbl is None:
                raise err_mod.TikiAgentError(
                    err_mod.LAYER_NOT_FOUND,
                    f'No Labels layer named {labels_layer!r} in window {viewer.title!r}.',
                    actual=labels_layer,
                    corrective_actions=['Check available Labels layers with tiki_state().'],
                )
    else:
        lbl = next(
            (ly for ly in reversed(list(viewer.layers)) if isinstance(ly, Labels) and ly.name not in roi_mod.PREVIEW_NAMES),
            None,
        )
    return viewer, img, lbl


def _plane_2d(viewer: Any, layer: Any) -> np.ndarray:
    from . import bridge as bridge_mod

    arr = bridge_mod._extract_layer_2d_plane(layer, viewer)
    if getattr(layer, 'rgb', False) and arr.ndim == 3 and arr.shape[-1] in (3, 4):
        return arr[..., :3].astype(np.float64).mean(axis=-1)
    return np.asarray(arr)


def _get_feedback_store(app: Any) -> inter_mod.FeedbackStore:
    store = getattr(app, 'feedback_store', None)
    if store is None and getattr(app, 'agent_bridge', None) is not None:
        store = getattr(app.agent_bridge, '_feedback_store', None)
    if store is None:
        raise RuntimeError('FeedbackStore is not initialized on this TIKI session')
    return store


def _collect_request_annotations_and_classes(
    app: Any,
    request_id: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str], inter_mod.FeedbackRequest | None]:
    store = _get_feedback_store(app)
    if request_id is not None:
        req = store.get_request(str(request_id))
        anns = store.list_annotations(request_id=req.request_id)
        if not anns and req.annotations:
            anns = list(req.annotations)
        return anns, dict(req.object_classifications or {}), req
    anns = store.list_annotations()
    merged_cls: dict[str, str] = {}
    for r in store.list_requests():
        merged_cls.update(r.object_classifications or {})
    return anns, merged_cls, None


# ------------------------------------------------------------------ 1. Annotation -> Action helpers


def _annotation_mask(ann: dict[str, Any], shape: tuple[int, int], *, point_radius: int = 2) -> np.ndarray:
    """Rasterize a single StructuredAnnotation dict onto a 2D boolean mask of ``shape``."""
    h, w = int(shape[0]), int(shape[1])
    mask = np.zeros((h, w), dtype=bool)
    coords = ann.get('coordinates') or []
    kind = str(ann.get('kind', 'point'))
    if not coords:
        return mask
    arr = np.asarray(coords, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    if kind == 'point':
        for pt in arr:
            if pt.size < 2:
                continue
            y, x = int(round(float(pt[-2]))), int(round(float(pt[-1])))
            if point_radius <= 0:
                if 0 <= y < h and 0 <= x < w:
                    mask[y, x] = True
            else:
                rr, cc = draw_disk((y, x), radius=float(point_radius) + 0.5, shape=(h, w))
                mask[rr, cc] = True
    elif kind.startswith('roi:'):
        stype = kind.split(':', 1)[1]
        yx = arr[:, -2:]
        try:
            mask |= roi_mod.shape_mask(yx, stype, (h, w))
        except Exception:
            for pt in yx:
                y, x = int(round(float(pt[0]))), int(round(float(pt[1])))
                if 0 <= y < h and 0 <= x < w:
                    mask[y, x] = True
    return mask


def summarize_annotation_intensities(
    app: Any,
    *,
    request_id: str | None = None,
    window: str | int | None = None,
    layer: str | int | None = None,
    patch_radius: int = 2,
) -> dict[str, Any]:
    """Sample image intensities at annotated foreground/background/artefact sites and suggest a threshold."""
    viewer, img, _ = _resolve_viewer_and_layers(app, window=window, image_layer=layer)
    if img is None:
        raise err_mod.TikiAgentError(err_mod.LAYER_NOT_FOUND, 'No target Image layer available.')
    plane = _plane_2d(viewer, img).astype(np.float64, copy=False)
    anns, _cls, _req = _collect_request_annotations_and_classes(app, request_id=request_id)

    by_category: dict[str, list[np.ndarray]] = {}
    for ann in anns:
        cat = str(ann.get('category', 'positive_example'))
        m = _annotation_mask(ann, plane.shape[:2], point_radius=int(patch_radius))
        if np.any(m):
            vals = plane[m]
            vals = vals[np.isfinite(vals)]
            if vals.size > 0:
                by_category.setdefault(cat, []).append(vals)

    stats: dict[str, dict[str, Any]] = {}
    for cat, chunks in by_category.items():
        all_v = np.concatenate(chunks)
        p10, p50, p90 = np.percentile(all_v, [10, 50, 90])
        stats[cat] = {
            'n_annotations': len(chunks),
            'n_pixels': int(all_v.size),
            'min': float(np.min(all_v)),
            'p10': float(p10),
            'median': float(p50),
            'mean': float(np.mean(all_v)),
            'std': float(np.std(all_v)),
            'p90': float(p90),
            'max': float(np.max(all_v)),
        }

    fg_chunks = by_category.get('positive_example', []) + by_category.get('false_negative', [])
    bg_chunks = by_category.get('background', []) + by_category.get('negative_example', []) + by_category.get('false_positive', [])

    suggested_threshold: float | None = None
    contrast_snr: float | None = None
    separation_margin: float | None = None
    note = ''
    if fg_chunks and bg_chunks:
        fg = np.concatenate(fg_chunks)
        bg = np.concatenate(bg_chunks)
        fg_med, bg_med = float(np.median(fg)), float(np.median(bg))
        fg_p10, bg_p90 = float(np.percentile(fg, 10)), float(np.percentile(bg, 90))
        bg_std = float(np.std(bg))
        contrast_snr = float((fg_med - bg_med) / max(bg_std, 1e-6))
        separation_margin = float(fg_p10 - bg_p90)
        # Variance-aware midpoint between foreground p10/median and background p90/median
        if fg_p10 > bg_p90:
            suggested_threshold = float(0.5 * (fg_p10 + bg_p90))
            note = 'Clean intensity separation between annotated foreground (p10) and background (p90).'
        else:
            suggested_threshold = float(0.5 * (fg_med + bg_med))
            note = (
                'Foreground and background intensity tails overlap; midpoint threshold is a starting point only — '
                'consider pre-filtering or morphological/shape filtering.'
            )
    elif fg_chunks:
        fg = np.concatenate(fg_chunks)
        bg_est = float(np.percentile(plane[np.isfinite(plane)], 25))
        fg_p10 = float(np.percentile(fg, 10))
        suggested_threshold = float(0.5 * (fg_p10 + bg_est))
        note = 'No explicit background annotations provided; estimated background from image 25th percentile.'
    else:
        note = 'No foreground annotations found for this request.'

    return {
        'window': viewer.title,
        'layer': img.name,
        'request_id': request_id,
        'categories': stats,
        'suggested_threshold': suggested_threshold,
        'contrast_snr': contrast_snr,
        'separation_margin': separation_margin,
        'note': note,
    }


def apply_object_feedback(
    app: Any,
    *,
    request_id: str | None = None,
    labels_layer: str | int | None = None,
    window: str | int | None = None,
    min_distance: float = 4.0,
    output_name: str | None = None,
) -> dict[str, Any]:
    """Apply scientist object classifications & point/ROI feedback to create a corrected Labels layer.

    - Removes ``false_positive`` and ``artefact`` objects.
    - Runs local distance-transform watershed splitting ONLY on ``merged_objects``
      (using user click coordinates as exact seeds when provided inside the merged object).
    - Merges ``split_object`` labels linked by an ROI/annotation or touching each other.
    """
    from napari.layers import Labels

    viewer, _img, lbl = _resolve_viewer_and_layers(app, window=window, labels_layer=labels_layer)
    if lbl is None:
        raise err_mod.TikiAgentError(
            err_mod.LAYER_NOT_FOUND,
            f'No Labels layer found in window {viewer.title!r} to apply object feedback.',
            corrective_actions=['Create a segmentation Labels layer before applying object feedback.'],
        )

    anns, obj_cls, _req = _collect_request_annotations_and_classes(app, request_id=request_id)
    plane = _plane_2d(viewer, lbl).astype(np.int32, copy=True)
    orig_ids = [int(v) for v in np.unique(plane) if int(v) > 0]
    next_id = (max(orig_ids) + 1) if orig_ids else 1

    # Gather per-category target IDs and point coordinates from both object_classifications and annotations
    remove_ids: set[int] = set()
    merge_split_ids: set[int] = set()  # labels marked as merged_objects -> need splitting
    split_groups: list[list[int]] = []  # groups of labels marked split_object -> need merging
    user_seed_pts_by_label: dict[int, list[tuple[int, int]]] = {}

    for lid_str, cat in obj_cls.items():
        try:
            lid = int(lid_str)
        except (TypeError, ValueError):
            continue
        if cat in ('false_positive', 'artefact', 'negative_example'):
            remove_ids.add(lid)
        elif cat == 'merged_objects':
            merge_split_ids.add(lid)
        elif cat == 'split_object':
            split_groups.append([lid])

    h, w = plane.shape[:2]
    for ann in anns:
        cat = str(ann.get('category', ''))
        hit_ids = [int(x) for x in (ann.get('label_ids') or []) if int(x) > 0]
        if cat in ('false_positive', 'artefact', 'negative_example'):
            remove_ids.update(hit_ids)
        elif cat == 'merged_objects':
            merge_split_ids.update(hit_ids)
            if str(ann.get('kind', '')) == 'point':
                for pt in (ann.get('coordinates') or []):
                    if len(pt) >= 2:
                        y, x = int(round(float(pt[-2]))), int(round(float(pt[-1])))
                        if 0 <= y < h and 0 <= x < w:
                            lid = int(plane[y, x])
                            if lid > 0:
                                user_seed_pts_by_label.setdefault(lid, []).append((y, x))
        elif cat == 'split_object' and len(hit_ids) >= 2:
            split_groups.append(hit_ids)

    # 1. Remove false positives and artefacts
    actually_removed: list[int] = []
    for lid in sorted(remove_ids):
        m = plane == lid
        if np.any(m):
            plane[m] = 0
            actually_removed.append(lid)

    # 2. Split merged objects locally (never touching other labels)
    actually_split: dict[int, list[int]] = {}
    for lid in sorted(merge_split_ids):
        mask = plane == lid
        if not np.any(mask):
            continue
        dist = ndi.distance_transform_edt(mask)
        seeds = np.zeros_like(plane, dtype=np.int32)
        pts = user_seed_pts_by_label.get(lid) or []
        if len(pts) >= 2:
            for k, (py, px) in enumerate(pts, 1):
                seeds[py, px] = k
        else:
            coords = peak_local_max(
                dist,
                min_distance=max(1, int(round(float(min_distance)))),
                labels=mask.astype(np.uint8),
            )
            if len(coords) < 2 and float(min_distance) > 2.0:
                coords = peak_local_max(dist, min_distance=2, labels=mask.astype(np.uint8))
            for k, (py, px) in enumerate(coords, 1):
                seeds[int(py), int(px)] = k
        if int(seeds.max()) < 2:
            continue
        ws = sk_watershed(-dist, seeds, mask=mask)
        parts = [int(p) for p in np.unique(ws) if int(p) > 0]
        if len(parts) < 2:
            continue
        new_ids: list[int] = [lid]
        plane[mask] = 0
        plane[ws == parts[0]] = lid
        for p in parts[1:]:
            plane[ws == p] = next_id
            new_ids.append(next_id)
            next_id += 1
        actually_split[lid] = new_ids

    # 3. Merge split objects (explicit multi-hit groups, plus touching singleton split_object IDs)
    single_splits = [g[0] for g in split_groups if len(g) == 1]
    multi_groups = [g for g in split_groups if len(g) >= 2]
    if len(single_splits) >= 2:
        # Pair touching labels among singleton split_object classifications
        remaining = set(single_splits)
        while remaining:
            seed = min(remaining)
            remaining.remove(seed)
            group = [seed]
            dil = ndi.binary_dilation(plane == seed)
            touching = [other for other in list(remaining) if np.any(dil & (plane == other))]
            for other in touching:
                remaining.remove(other)
                group.append(other)
            if len(group) >= 2:
                multi_groups.append(group)

    merged_groups: list[dict[str, Any]] = []
    for grp in multi_groups:
        present = [gid for gid in grp if np.any(plane == gid)]
        if len(present) < 2:
            continue
        keep = min(present)
        for gid in present:
            if gid != keep:
                plane[plane == gid] = keep
        merged_groups.append({'kept_id': keep, 'merged_ids': present})

    # Write corrected Labels layer preserving calibration/geometry
    geom = axes_mod.geometry(lbl, ndim=2)
    info = axes_mod.get(lbl)
    meta = {'axes': axes_mod.fit(info, plane.shape).to_dict()}
    out_layer_name = output_name or f'{lbl.name} corrected'
    new_ly = Labels(plane, name=out_layer_name, opacity=float(lbl.opacity), metadata=meta, **geom)
    viewer.add_layer(new_ly)
    if hasattr(app, 'push_undo_layer'):
        app.push_undo_layer('Apply Object Feedback', viewer, new_ly)
    after_ids = [int(v) for v in np.unique(plane) if int(v) > 0]
    return {
        'window': viewer.title,
        'source_layer': lbl.name,
        'output_layer': new_ly.name,
        'request_id': request_id,
        'removed_ids': actually_removed,
        'split_objects': {str(k): v for k, v in actually_split.items()},
        'merged_groups': merged_groups,
        'objects_before': len(orig_ids),
        'objects_after': len(after_ids),
    }


def _extract_object_features(label_plane: np.ndarray, intensity_plane: np.ndarray | None) -> tuple[list[int], np.ndarray, list[dict[str, Any]]]:
    """Compute interpretable morphological & intensity features for every object in a 2D label plane."""
    props = measure.regionprops(label_plane, intensity_image=intensity_plane)
    ids: list[int] = []
    feats: list[list[float]] = []
    summaries: list[dict[str, Any]] = []
    for p in props:
        area = float(p.area)
        perim = float(getattr(p, 'perimeter', 0.0) or 0.0)
        circ = float(4.0 * np.pi * area / max(perim * perim, 1e-6)) if perim > 0 else 1.0
        sol = float(getattr(p, 'solidity', 1.0) or 1.0)
        ecc = float(getattr(p, 'eccentricity', 0.0) or 0.0)
        if intensity_plane is not None:
            vals = intensity_plane[p.slice][p.image]
            mean_i = float(np.mean(vals)) if vals.size else 0.0
            max_i = float(np.max(vals)) if vals.size else 0.0
            std_i = float(np.std(vals)) if vals.size else 0.0
        else:
            mean_i, max_i, std_i = 0.0, 0.0, 0.0
        ids.append(int(p.label))
        feats.append([area, sol, ecc, circ, mean_i, max_i, std_i])
        cy, cx = p.centroid
        y0, x0, y1, x1 = p.bbox
        summaries.append({
            'label_id': int(p.label),
            'area_px': int(p.area),
            'solidity': round(sol, 4),
            'eccentricity': round(ecc, 4),
            'circularity': round(circ, 4),
            'mean_intensity': round(mean_i, 4),
            'centroid_yx': [round(float(cy), 2), round(float(cx), 2)],
            'bbox': [int(y0), int(x0), int(y1), int(x1)],
        })
    X = np.asarray(feats, dtype=np.float64) if feats else np.zeros((0, 7), dtype=np.float64)
    return ids, X, summaries


def filter_objects_by_examples(
    app: Any,
    *,
    request_id: str | None = None,
    labels_layer: str | int | None = None,
    image_layer: str | int | None = None,
    window: str | int | None = None,
    confidence_margin: float = 0.15,
    apply_filter: bool = True,
    output_name: str | None = None,
) -> dict[str, Any]:
    """Few-shot object filter trained on human positive vs negative/false-positive examples.

    Uses a standardized L2-regularized linear classifier over morphological + intensity
    regionprops features (zero external ML dependencies) and returns ``uncertain_ids``
    closest to the decision boundary for active-learning review.
    """
    from napari.layers import Labels

    viewer, img, lbl = _resolve_viewer_and_layers(
        app, window=window, image_layer=image_layer, labels_layer=labels_layer
    )
    if lbl is None:
        raise err_mod.TikiAgentError(err_mod.LAYER_NOT_FOUND, f'No Labels layer found in {viewer.title!r}.')

    lbl_plane = _plane_2d(viewer, lbl).astype(np.int32, copy=False)
    img_plane = _plane_2d(viewer, img).astype(np.float64, copy=False) if img is not None else None
    if img_plane is not None and img_plane.shape[:2] != lbl_plane.shape[:2]:
        img_plane = None

    ids, X, summaries = _extract_object_features(lbl_plane, img_plane)
    if not ids:
        return {
            'window': viewer.title,
            'labels_layer': lbl.name,
            'kept_ids': [],
            'rejected_ids': [],
            'uncertain_ids': [],
            'note': 'Labels layer contains zero foreground objects.',
        }

    anns, obj_cls, _req = _collect_request_annotations_and_classes(app, request_id=request_id)
    pos_ids: set[int] = set()
    neg_ids: set[int] = set()
    for lid_str, cat in obj_cls.items():
        try:
            lid = int(lid_str)
        except (TypeError, ValueError):
            continue
        if cat == 'positive_example':
            pos_ids.add(lid)
        elif cat in ('negative_example', 'false_positive', 'artefact'):
            neg_ids.add(lid)
    for ann in anns:
        cat = str(ann.get('category', ''))
        lids = [int(x) for x in (ann.get('label_ids') or []) if int(x) > 0]
        if cat == 'positive_example':
            pos_ids.update(lids)
        elif cat in ('negative_example', 'false_positive', 'artefact'):
            neg_ids.update(lids)

    id_to_idx = {lid: i for i, lid in enumerate(ids)}
    train_pos = sorted(lid for lid in pos_ids if lid in id_to_idx)
    train_neg = sorted(lid for lid in neg_ids if lid in id_to_idx and lid not in pos_ids)
    if not train_pos or not train_neg:
        raise err_mod.TikiAgentError(
            err_mod.INVALID_PARAMETER,
            'filter_objects_by_examples requires at least 1 positive_example and 1 negative_example/false_positive label.',
            expected={'positive_examples': '>= 1', 'negative_or_fp_examples': '>= 1'},
            actual={'positive_examples': len(train_pos), 'negative_or_fp_examples': len(train_neg)},
            corrective_actions=[
                'Ask the scientist to mark at least one positive example and one false positive / artefact via tiki_request_annotation().',
            ],
        )

    # Standardize features across all objects so small training sets remain numerically stable
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z = (X - mu) / sd

    train_idx = [id_to_idx[lid] for lid in train_pos] + [id_to_idx[lid] for lid in train_neg]
    y_train = np.array([1.0] * len(train_pos) + [-1.0] * len(train_neg), dtype=np.float64)
    Z_tr = Z[train_idx]
    # Add bias column & solve regularized ridge regression (Z^T Z + lambda I) w = Z^T y
    A = np.hstack([Z_tr, np.ones((len(train_idx), 1), dtype=np.float64)])
    reg = np.eye(A.shape[1], dtype=np.float64) * 1.0
    reg[-1, -1] = 1e-4
    w = np.linalg.solve(A.T @ A + reg, A.T @ y_train)

    A_all = np.hstack([Z, np.ones((len(ids), 1), dtype=np.float64)])
    raw_scores = A_all @ w
    probs = 1.0 / (1.0 + np.exp(-np.clip(2.0 * raw_scores, -20.0, 20.0)))

    kept_ids: list[int] = []
    rejected_ids: list[int] = []
    uncertain: list[tuple[float, int]] = []
    scored_objects: list[dict[str, Any]] = []
    for lid, prob, summ in zip(ids, probs, summaries):
        p_val = float(prob)
        # Always honor explicit human labels
        if lid in pos_ids:
            keep = True
        elif lid in neg_ids:
            keep = False
        else:
            keep = p_val >= 0.5
        if keep:
            kept_ids.append(lid)
        else:
            rejected_ids.append(lid)
        dist_boundary = abs(p_val - 0.5)
        if lid not in pos_ids and lid not in neg_ids and dist_boundary <= float(confidence_margin):
            uncertain.append((dist_boundary, lid))
        scored_objects.append({
            **summ,
            'score': round(p_val, 4),
            'predicted': 'keep' if keep else 'reject',
            'human_labeled': lid in pos_ids or lid in neg_ids,
        })

    uncertain.sort(key=lambda t: t[0])
    uncertain_ids = [lid for _, lid in uncertain]

    out_layer_name = None
    if apply_filter:
        out_arr = np.where(np.isin(lbl_plane, kept_ids), lbl_plane, 0).astype(np.int32)
        geom = axes_mod.geometry(lbl, ndim=2)
        info = axes_mod.get(lbl)
        meta = {'axes': axes_mod.fit(info, out_arr.shape).to_dict()}
        out_layer_name = output_name or f'{lbl.name} filtered'
        new_ly = Labels(out_arr, name=out_layer_name, opacity=float(lbl.opacity), metadata=meta, **geom)
        viewer.add_layer(new_ly)
        if hasattr(app, 'push_undo_layer'):
            app.push_undo_layer('Filter Objects by Examples', viewer, new_ly)

    return {
        'window': viewer.title,
        'labels_layer': lbl.name,
        'output_layer': out_layer_name,
        'trained_on': {'positive_ids': train_pos, 'negative_ids': train_neg},
        'kept_count': len(kept_ids),
        'rejected_count': len(rejected_ids),
        'kept_ids': kept_ids,
        'rejected_ids': rejected_ids,
        'uncertain_ids': uncertain_ids,
        'objects': scored_objects,
        'disclaimer': (
            'Few-shot linear classifier trained on user-supplied examples; inspect uncertain_ids '
            'and rejected objects visually before accepting biological counts.'
        ),
    }


def annotations_to_reference_mask(
    app: Any,
    *,
    request_id: str | None = None,
    window: str | int | None = None,
    labels_layer: str | int | None = None,
    output_name: str | None = None,
    point_radius: int = 4,
) -> dict[str, Any]:
    """Convert human ROI/point annotations or classified objects into a calibrated reference Labels layer."""
    from napari.layers import Labels

    viewer, img, lbl = _resolve_viewer_and_layers(app, window=window, labels_layer=labels_layer)
    ref_ly = img if img is not None else lbl
    if ref_ly is None:
        raise err_mod.TikiAgentError(err_mod.LAYER_NOT_FOUND, 'No image or labels layer available for reference geometry.')
    base_plane = _plane_2d(viewer, ref_ly)
    h, w = base_plane.shape[:2]

    anns, obj_cls, _req = _collect_request_annotations_and_classes(app, request_id=request_id)
    out = np.zeros((h, w), dtype=np.int32)
    next_id = 1

    # Start from positive classified objects if a labels layer is present
    if lbl is not None and obj_cls:
        lbl_plane = _plane_2d(viewer, lbl).astype(np.int32, copy=False)
        if lbl_plane.shape[:2] == (h, w):
            for lid_str, cat in obj_cls.items():
                if cat == 'positive_example':
                    try:
                        lid = int(lid_str)
                    except (TypeError, ValueError):
                        continue
                    m = lbl_plane == lid
                    if np.any(m):
                        out[m] = next_id
                        next_id += 1

    # Add positive ROI/point annotations as distinct instance IDs
    for ann in anns:
        cat = str(ann.get('category', 'positive_example'))
        if cat not in ('positive_example', 'false_negative'):
            continue
        kind = str(ann.get('kind', 'point'))
        coords = ann.get('coordinates') or []
        if kind == 'point':
            for pt in coords:
                if len(pt) < 2:
                    continue
                y, x = int(round(float(pt[-2]))), int(round(float(pt[-1])))
                rr, cc = draw_disk((y, x), radius=float(point_radius) + 0.5, shape=(h, w))
                if rr.size > 0:
                    out[rr, cc] = next_id
                    next_id += 1
        else:
            m = _annotation_mask(ann, (h, w), point_radius=point_radius)
            if np.any(m):
                out[m] = next_id
                next_id += 1

    geom = axes_mod.geometry(ref_ly, ndim=2)
    info = axes_mod.get(ref_ly)
    meta = {'axes': axes_mod.fit(info, out.shape).to_dict(), 'reference_request_id': request_id}
    name = output_name or f'{ref_ly.name} reference'
    layer = Labels(out, name=name, opacity=0.6, metadata=meta, **geom)
    viewer.add_layer(layer)
    if hasattr(app, 'push_undo_layer'):
        app.push_undo_layer('Annotations to Reference Mask', viewer, layer)
    n_objs = int(np.count_nonzero(np.unique(out) > 0))
    return {
        'window': viewer.title,
        'output_layer': layer.name,
        'object_count': n_objs,
        'request_id': request_id,
    }


# ------------------------------------------------------------------ 2. Active learning & visual callouts


def select_uncertain_objects(
    app: Any,
    *,
    labels_layer: str | int | None = None,
    image_layer: str | int | None = None,
    compare_layer: str | int | None = None,
    window: str | int | None = None,
    max_objects: int = 12,
) -> dict[str, Any]:
    """Prioritize the most informative / uncertain objects for scientist review.

    Scores each object by morphological merge risk (low solidity, large area outlier),
    extreme eccentricity, tiny noise outlier, low intensity contrast, and optional
    disagreement against a second candidate segmentation layer ``compare_layer``.
    """
    viewer, img, lbl = _resolve_viewer_and_layers(
        app, window=window, image_layer=image_layer, labels_layer=labels_layer
    )
    if lbl is None:
        raise err_mod.TikiAgentError(err_mod.LAYER_NOT_FOUND, f'No Labels layer found in {viewer.title!r}.')

    lbl_plane = _plane_2d(viewer, lbl).astype(np.int32, copy=False)
    img_plane = _plane_2d(viewer, img).astype(np.float64, copy=False) if img is not None else None
    if img_plane is not None and img_plane.shape[:2] != lbl_plane.shape[:2]:
        img_plane = None

    comp_plane = None
    if compare_layer is not None:
        _, _, comp_ly = _resolve_viewer_and_layers(app, window=viewer.title, labels_layer=compare_layer)
        if comp_ly is not None:
            cp = _plane_2d(viewer, comp_ly).astype(np.int32, copy=False)
            if cp.shape[:2] == lbl_plane.shape[:2]:
                comp_plane = cp

    ids, X, summaries = _extract_object_features(lbl_plane, img_plane)
    if not ids:
        return {
            'window': viewer.title,
            'labels_layer': lbl.name,
            'total_objects': 0,
            'selected_ids': [],
            'objects': [],
        }

    areas = X[:, 0]
    med_area = float(np.median(areas)) if areas.size else 1.0
    means = X[:, 4]
    low_int_cut = float(np.percentile(means, 15)) if img_plane is not None and means.size else None

    ranked: list[dict[str, Any]] = []
    for i, summ in enumerate(summaries):
        lid = summ['label_id']
        score = 0.0
        reasons: list[str] = []
        area = float(areas[i])
        sol = float(X[i, 1])
        ecc = float(X[i, 2])

        if sol < 0.85:
            score += (0.85 - sol) * 4.0
            reasons.append('low_solidity_possible_merge')
        if med_area > 0 and area > 1.8 * med_area:
            score += min(2.0, (area / med_area) - 1.5)
            reasons.append('large_area_possible_merge')
        if ecc > 0.85:
            score += (ecc - 0.85) * 3.0
            reasons.append('high_eccentricity')
        if med_area > 0 and area < 0.35 * med_area:
            score += 1.0
            reasons.append('small_area_possible_noise')
        if low_int_cut is not None and float(means[i]) <= low_int_cut:
            score += 0.8
            reasons.append('low_intensity_dim')

        if comp_plane is not None:
            m = lbl_plane == lid
            comp_fg = comp_plane > 0
            inter = int(np.count_nonzero(m & comp_fg))
            union = int(np.count_nonzero(m | (comp_fg & ndi.binary_dilation(m, iterations=2))))
            local_iou = float(inter / max(union, 1))
            if local_iou < 0.7:
                score += (1.0 - local_iou) * 3.0
                reasons.append(f'candidate_disagreement(iou={local_iou:.2f})')

        if not reasons:
            reasons.append('typical_object')
        ranked.append({
            **summ,
            'uncertainty_score': round(float(score), 4),
            'reasons': reasons,
        })

    ranked.sort(key=lambda d: (-d['uncertainty_score'], d['label_id']))
    cap = max(1, int(max_objects))
    selected = ranked[:cap]
    return {
        'window': viewer.title,
        'labels_layer': lbl.name,
        'compare_layer': str(compare_layer) if compare_layer is not None else None,
        'total_objects': len(ids),
        'selected_ids': [o['label_id'] for o in selected],
        'objects': selected,
    }


def highlight_objects(
    app: Any,
    *,
    label_ids: list[int] | None = None,
    bbox: list[int] | None = None,
    labels_layer: str | int | None = None,
    window: str | int | None = None,
    axis_step: dict[str, int] | None = None,
    clear: bool = False,
    zoom: bool = True,
) -> dict[str, Any]:
    """Draw temporary visual callouts (numbered rings / focus box) on the napari canvas and navigate there."""
    from napari.layers import Points, Shapes

    viewer, img, lbl = _resolve_viewer_and_layers(app, window=window, labels_layer=labels_layer)
    app.windows.set_active(viewer)

    # Clear existing AI focus overlays
    for name in (AI_FOCUS_POINTS_NAME, AI_FOCUS_BOXES_NAME):
        if name in viewer.layers:
            viewer.layers.remove(viewer.layers[name])

    if clear:
        return {'window': viewer.title, 'cleared': True, 'highlighted_ids': []}

    # Optional Z/T axis navigation
    if axis_step:
        labels_ax = [str(a).upper() for a in viewer.dims.axis_labels]
        step = list(viewer.dims.current_step)
        for ax_name, idx in axis_step.items():
            key = str(ax_name).upper()
            if key in labels_ax:
                pos = labels_ax.index(key)
                n_s = int(viewer.dims.nsteps[pos])
                step[pos] = int(np.clip(int(idx), 0, max(0, n_s - 1)))
        viewer.dims.current_step = tuple(step)

    ref_ly = img if img is not None else lbl
    plane_kw = roi_mod.plane_kwargs(ref_ly)
    highlighted: list[dict[str, Any]] = []
    centers: list[list[float]] = []

    if label_ids and lbl is not None:
        lbl_plane = _plane_2d(viewer, lbl).astype(np.int32, copy=False)
        for lid in [int(x) for x in label_ids]:
            ys, xs = np.nonzero(lbl_plane == lid)
            if ys.size == 0:
                continue
            cy, cx = float(ys.mean()), float(xs.mean())
            centers.append([cy, cx])
            highlighted.append({
                'label_id': lid,
                'centroid_yx': [round(cy, 2), round(cx, 2)],
                'bbox': [int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1],
            })
        if centers:
            pts_ly = Points(
                np.asarray(centers, dtype=float),
                name=AI_FOCUS_POINTS_NAME,
                size=14,
                face_color='transparent',
                border_color='#22d3ee',
                symbol='ring',
                text={'string': [f'#{h["label_id"]}' for h in highlighted], 'color': '#22d3ee', 'size': 11},
                **plane_kw,
            )
            viewer.add_layer(pts_ly)

    if bbox is not None and len(bbox) == 4:
        y0, x0, y1, x1 = (float(v) for v in bbox)
        rect = np.array([[y0, x0], [y0, x1], [y1, x1], [y1, x0]], dtype=float)
        box_ly = Shapes(
            [rect],
            shape_type='rectangle',
            name=AI_FOCUS_BOXES_NAME,
            edge_color='#facc15',
            edge_width=2,
            face_color='transparent',
            **plane_kw,
        )
        viewer.add_layer(box_ly)
        if not centers:
            centers.append([0.5 * (y0 + y1), 0.5 * (x0 + x1)])

    # Pan camera gently to the first highlighted target (without failing headless)
    if zoom and centers:
        try:
            cy, cx = centers[0]
            scale = tuple(float(s) for s in (ref_ly.scale[-2:] if ref_ly is not None else (1.0, 1.0)))
            cam = getattr(getattr(viewer, 'scene', None), 'camera', None) or viewer.camera
            cur_center = list(cam.center)
            cur_center[-2] = cy * scale[0]
            cur_center[-1] = cx * scale[1]
            cam.center = tuple(cur_center)
        except Exception:
            pass

    return {
        'window': viewer.title,
        'highlighted_ids': [h['label_id'] for h in highlighted],
        'targets': highlighted,
        'bbox': list(bbox) if bbox is not None else None,
    }


def prepare_annotation_layer(
    app: Any,
    req: inter_mod.FeedbackRequest,
    *,
    category: str | None = None,
) -> dict[str, Any]:
    """Zero-setup napari tool arming: activate target window/layer and select a color-coded drawing tool."""
    from napari.layers import Labels, Points, Shapes

    if not app.windows.viewers:
        return {'armed': False, 'reason': 'no_open_windows'}
    try:
        viewer, img, lbl = _resolve_viewer_and_layers(
            app,
            window=req.window_title or None,
            labels_layer=req.layer_name if req.request_type in ('mask_correction', 'classify_objects') else None,
        )
    except Exception:
        viewer = app.windows.active
        img = roi_mod.target_image(viewer) if viewer is not None else None
        lbl = None
    if viewer is None:
        return {'armed': False, 'reason': 'no_active_viewer'}

    app.windows.set_active(viewer)
    cat = category or (
        'background'
        if req.request_type == 'background'
        else ('artefact' if req.request_type == 'artefact' else (req.allowed_categories[0] if req.allowed_categories else 'positive_example'))
    )
    color = CATEGORY_COLORS.get(cat, '#22c55e')
    plane_kw = roi_mod.plane_kwargs(img if img is not None else lbl)

    if req.request_type in ('points', 'background', 'artefact'):
        lname = f'{ANNOTATION_LAYER_PREFIX}: {cat}'
        ly = viewer.layers[lname] if lname in viewer.layers and isinstance(viewer.layers[lname], Points) else None
        if ly is None:
            ly = Points(
                np.empty((0, 2), dtype=float),
                name=lname,
                size=10,
                face_color=color,
                border_color='white',
                metadata={'tiki_annotation_category': cat, 'tiki_request_id': req.request_id},
                **plane_kw,
            )
            viewer.add_layer(ly)
        else:
            ly.metadata['tiki_annotation_category'] = cat
            ly.metadata['tiki_request_id'] = req.request_id
        viewer.layers.selection.active = ly
        try:
            ly.mode = 'add'
        except Exception:
            pass
        return {'armed': True, 'window': viewer.title, 'layer': ly.name, 'tool': 'points:add', 'category': cat}

    if req.request_type in ('roi', 'boundary_review'):
        lname = f'{ANNOTATION_LAYER_PREFIX} ROI: {cat}'
        ly = viewer.layers[lname] if lname in viewer.layers and isinstance(viewer.layers[lname], Shapes) else None
        if ly is None:
            ly = Shapes(
                name=lname,
                edge_color=color,
                edge_width=2,
                face_color='transparent',
                metadata={'tiki_annotation_category': cat, 'tiki_request_id': req.request_id},
                **plane_kw,
            )
            viewer.add_layer(ly)
        else:
            ly.metadata['tiki_annotation_category'] = cat
            ly.metadata['tiki_request_id'] = req.request_id
        viewer.layers.selection.active = ly
        try:
            ly.mode = 'add_polygon'
        except Exception:
            pass
        return {'armed': True, 'window': viewer.title, 'layer': ly.name, 'tool': 'shapes:add_polygon', 'category': cat}

    if req.request_type == 'mask_correction' and lbl is not None and isinstance(lbl, Labels):
        viewer.layers.selection.active = lbl
        try:
            lbl.mode = 'paint'
        except Exception:
            pass
        return {'armed': True, 'window': viewer.title, 'layer': lbl.name, 'tool': 'labels:paint', 'category': cat}

    if req.request_type == 'classify_objects' and req.target_label_ids:
        highlight_objects(
            app,
            label_ids=list(req.target_label_ids[:15]),
            labels_layer=lbl.name if lbl is not None else None,
            window=viewer.title,
            zoom=False,
        )
        return {'armed': True, 'window': viewer.title, 'layer': lbl.name if lbl else None, 'tool': 'classify_objects', 'category': cat}

    return {'armed': False, 'window': viewer.title, 'reason': f'no_canvas_tool_for_{req.request_type}'}


# ------------------------------------------------------------------ 3. Standard Annotation Exports


def export_annotations(
    app: Any,
    path: str | Path,
    *,
    fmt: str = 'geojson',
    request_id: str | None = None,
    labels_layer: str | int | None = None,
    window: str | int | None = None,
    point_radius: int = 4,
) -> dict[str, Any]:
    """Export human annotations and object classifications to GeoJSON, CSV, or calibrated Labels TIFF."""
    out_path = Path(path).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fmt_l = str(fmt or 'geojson').strip().lower()
    if fmt_l not in ('geojson', 'csv', 'labels_tiff'):
        raise err_mod.TikiAgentValueError(
            err_mod.INVALID_PARAMETER,
            f'Unsupported export format {fmt!r}.',
            expected=['geojson', 'csv', 'labels_tiff'],
            actual=fmt,
        )

    anns, obj_cls, req = _collect_request_annotations_and_classes(app, request_id=request_id)

    if fmt_l == 'geojson':
        features: list[dict[str, Any]] = []
        for ann in anns:
            coords = ann.get('coordinates') or []
            kind = str(ann.get('kind', 'point'))
            geom: dict[str, Any]
            if kind == 'point':
                pts_xy = [[float(p[-1]), float(p[-2])] for p in coords if len(p) >= 2]
                if len(pts_xy) == 1:
                    geom = {'type': 'Point', 'coordinates': pts_xy[0]}
                else:
                    geom = {'type': 'MultiPoint', 'coordinates': pts_xy}
            else:
                ring = [[float(p[-1]), float(p[-2])] for p in coords if len(p) >= 2]
                if ring and ring[0] != ring[-1]:
                    ring.append(ring[0])
                geom = {'type': 'Polygon', 'coordinates': [ring]} if len(ring) >= 4 else {'type': 'LineString', 'coordinates': ring}
            features.append({
                'type': 'Feature',
                'id': ann.get('annotation_id'),
                'geometry': geom,
                'properties': {
                    'category': ann.get('category'),
                    'custom_category': ann.get('custom_category'),
                    'kind': kind,
                    'window_title': ann.get('window_title'),
                    'layer_name': ann.get('layer_name'),
                    'layer_id': ann.get('layer_id'),
                    'layer_revision': ann.get('layer_revision'),
                    'z_position': ann.get('z_position'),
                    'timepoint': ann.get('timepoint'),
                    'physical_calibration': ann.get('physical_calibration'),
                    'label_ids': ann.get('label_ids') or [],
                    'comment': ann.get('comment', ''),
                    'timestamp': ann.get('timestamp'),
                    'request_id': ann.get('request_id'),
                },
            })
        payload = {
            'type': 'FeatureCollection',
            'tiki_metadata': {
                'request_id': request_id,
                'object_classifications': obj_cls,
                'coordinate_order': 'GeoJSON [x, y] pixel coordinates',
            },
            'features': features,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding='utf-8')
        return {
            'path': str(out_path),
            'format': 'geojson',
            'feature_count': len(features),
            'object_classification_count': len(obj_cls),
        }

    if fmt_l == 'csv':
        rows: list[list[Any]] = []
        for ann in anns:
            coords = ann.get('coordinates') or []
            if str(ann.get('kind', 'point')) == 'point':
                for pt in coords:
                    y = float(pt[-2]) if len(pt) >= 2 else ''
                    x = float(pt[-1]) if len(pt) >= 2 else ''
                    rows.append([
                        'point',
                        ann.get('annotation_id', ''),
                        ann.get('category', ''),
                        ann.get('custom_category') or '',
                        y,
                        x,
                        ann.get('z_position') if ann.get('z_position') is not None else '',
                        ann.get('timepoint') if ann.get('timepoint') is not None else '',
                        ';'.join(str(v) for v in (ann.get('label_ids') or [])),
                        ann.get('layer_name', ''),
                        ann.get('comment', ''),
                        ann.get('timestamp', ''),
                    ])
            else:
                arr = np.asarray(coords, dtype=float)
                cy = float(np.mean(arr[:, -2])) if arr.ndim == 2 and arr.shape[0] > 0 else ''
                cx = float(np.mean(arr[:, -1])) if arr.ndim == 2 and arr.shape[0] > 0 else ''
                rows.append([
                    ann.get('kind', 'roi'),
                    ann.get('annotation_id', ''),
                    ann.get('category', ''),
                    ann.get('custom_category') or '',
                    cy,
                    cx,
                    ann.get('z_position') if ann.get('z_position') is not None else '',
                    ann.get('timepoint') if ann.get('timepoint') is not None else '',
                    ';'.join(str(v) for v in (ann.get('label_ids') or [])),
                    ann.get('layer_name', ''),
                    ann.get('comment', ''),
                    ann.get('timestamp', ''),
                ])
        for lid_str, cat in obj_cls.items():
            rows.append([
                'object_classification',
                request_id or '',
                cat,
                '',
                '',
                '',
                '',
                '',
                str(lid_str),
                req.layer_name if req is not None else '',
                req.comment if req is not None else '',
                req.updated_at if req is not None else '',
            ])
        with out_path.open('w', newline='', encoding='utf-8') as fh:
            writer = csv.writer(fh)
            writer.writerow([
                'kind', 'id', 'category', 'custom_category', 'y', 'x', 'z', 't',
                'label_ids', 'layer_name', 'comment', 'timestamp',
            ])
            writer.writerows(rows)
        return {
            'path': str(out_path),
            'format': 'csv',
            'row_count': len(rows),
            'object_classification_count': len(obj_cls),
        }

    # fmt_l == 'labels_tiff'
    viewer, img, lbl = _resolve_viewer_and_layers(app, window=window, labels_layer=labels_layer)
    ref_ly = lbl if lbl is not None else img
    if ref_ly is None:
        raise err_mod.TikiAgentError(err_mod.LAYER_NOT_FOUND, 'No image or labels layer open to export calibrated Labels TIFF.')
    if lbl is not None and not anns:
        mask_arr = _plane_2d(viewer, lbl).astype(np.int32, copy=False)
        info = axes_mod.fit(axes_mod.get(lbl), mask_arr.shape)
    else:
        base = _plane_2d(viewer, ref_ly)
        mask_arr = np.zeros(base.shape[:2], dtype=np.int32)
        next_id = 1
        for ann in anns:
            m = _annotation_mask(ann, mask_arr.shape, point_radius=point_radius)
            if np.any(m):
                mask_arr[m] = next_id
                next_id += 1
        info = axes_mod.fit(axes_mod.get(ref_ly), mask_arr.shape)
    io_mod.save_tiff(out_path, mask_arr, axes=info)
    return {
        'path': str(out_path),
        'format': 'labels_tiff',
        'shape': list(mask_arr.shape),
        'object_count': int(np.count_nonzero(np.unique(mask_arr) > 0)),
    }
