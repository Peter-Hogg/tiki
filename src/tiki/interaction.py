"""Structured human-in-the-loop interaction, annotations, and candidate reviews.

Provides persistent, revision-aware human annotations, asynchronous feedback
requests that never block the Qt event loop or interpret timeouts as approval,
and zero-copy candidate comparison sessions for side-by-side biological review.
"""

from __future__ import annotations

import copy
import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import axes as axes_mod
from . import errors as err_mod
from . import metadata as meta_mod

ANNOTATION_CATEGORIES: tuple[str, ...] = (
    'positive_example',
    'negative_example',
    'false_positive',
    'false_negative',
    'merged_objects',
    'split_object',
    'incorrect_boundary',
    'background',
    'artefact',
    'uncertain',
    'custom',
)

REQUEST_TYPES: tuple[str, ...] = (
    'points',
    'roi',
    'background',
    'artefact',
    'mask_correction',
    'classify_objects',
    'compare_candidates',
    'boundary_review',
    'batch_approval',
    'clarify_assumption',
)

REQUEST_STATUSES: tuple[str, ...] = (
    'pending',
    'in_progress',
    'completed',
    'cancelled',
    'deferred',
    'uncertain',
)

TERMINAL_STATUSES: frozenset[str] = frozenset({'completed', 'cancelled', 'deferred', 'uncertain'})


def _utc_now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


DEFAULT_RETENTION_SESSIONS = 50


def feedback_dir() -> Path:
    cfg = Path(os.environ.get('TIKI_CONFIG_DIR') or (Path.home() / '.config' / 'tiki'))
    return cfg / 'feedback'


def prune_old_feedback(
    directory: Path | None = None,
    *,
    keep: int = DEFAULT_RETENTION_SESSIONS,
    exclude: Path | None = None,
) -> list[Path]:
    """Delete oldest persisted feedback session JSON files beyond ``keep``."""
    d = directory or feedback_dir()
    if not d.exists():
        return []
    files = sorted(
        (p for p in d.glob('feedback_*.json') if exclude is None or p.resolve() != exclude.resolve()),
        key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
        reverse=True,
    )
    removed: list[Path] = []
    for stale in files[max(0, int(keep)):]:
        try:
            stale.unlink(missing_ok=True)
            removed.append(stale)
        except OSError:
            pass
    return removed


def capture_layer_context(viewer: Any, layer: Any | None) -> dict[str, Any]:
    """Capture revision, axes, current Z/T position, and physical calibration for a layer."""
    if viewer is None:
        return {
            'window_title': None,
            'layer_id': None,
            'layer_name': None,
            'layer_revision': None,
            'axis_assignments': None,
            'current_step': [],
            'timepoint': None,
            'z_position': None,
            'physical_calibration': {},
        }

    from . import roi as roi_mod

    target = layer
    if target is None:
        target = roi_mod.target_image(viewer)
        if target is None and len(viewer.layers) > 0:
            target = viewer.layers[-1]

    step = [int(s) for s in getattr(viewer.dims, 'current_step', ())]
    ctx: dict[str, Any] = {
        'window_title': str(getattr(viewer, 'title', '')),
        'layer_id': None,
        'layer_name': None,
        'layer_revision': None,
        'axis_assignments': None,
        'current_step': step,
        'timepoint': None,
        'z_position': None,
        'physical_calibration': {},
    }
    if target is None:
        return ctx

    ident = meta_mod.ensure_identity(target)
    ctx['layer_id'] = str(ident['layer_id'])
    ctx['layer_name'] = str(getattr(target, 'name', ''))
    ctx['layer_revision'] = int(ident['revision'])

    ax = axes_mod.get(target)
    ctx['axis_assignments'] = ax.roles
    ctx['physical_calibration'] = {
        'roles': ax.roles,
        'steps': [a.step for a in ax.axes],
        'units': [a.unit for a in ax.axes],
        'scale': [float(s) for s in getattr(target, 'scale', ax.scale)],
    }

    # Align current_step to layer axes
    n_ax = len(ax.axes)
    offset = max(0, len(step) - n_ax)
    t_idx = ax.index('T')
    z_idx = ax.index('Z')
    if t_idx is not None and (offset + t_idx) < len(step):
        ctx['timepoint'] = int(step[offset + t_idx])
    if z_idx is not None and (offset + z_idx) < len(step):
        ctx['z_position'] = int(step[offset + z_idx])
    return ctx


@dataclass
class StructuredAnnotation:
    """Revision-aware, physically calibrated human annotation."""

    category: str
    kind: str = 'point'
    annotation_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    custom_category: str | None = None
    window_title: str | None = None
    layer_id: str | None = None
    layer_name: str | None = None
    layer_revision: int | None = None
    coordinates: list[Any] = field(default_factory=list)
    axis_assignments: str | None = None
    current_step: list[int] = field(default_factory=list)
    timepoint: int | None = None
    z_position: int | None = None
    physical_calibration: dict[str, Any] = field(default_factory=dict)
    label_ids: list[int] = field(default_factory=list)
    comment: str = ''
    timestamp: str = field(default_factory=_utc_now)
    analysis_step: str = ''
    request_id: str | None = None
    author: str = 'human'

    def __post_init__(self) -> None:
        cat = str(self.category).strip().lower()
        if cat not in ANNOTATION_CATEGORIES:
            self.custom_category = self.custom_category or self.category
            self.category = 'custom'
        else:
            self.category = cat

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StructuredAnnotation:
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in allowed}
        return cls(**filtered)


@dataclass
class CandidateRecord:
    """Lightweight metadata for one candidate result (never copies large image arrays)."""

    candidate_index: int
    label: str
    window_title: str
    layer_name: str
    layer_id: str | None = None
    layer_revision: int | None = None
    source_layer_name: str | None = None
    source_layer_id: str | None = None
    source_revision: int | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CandidateRecord:
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in allowed})


@dataclass
class FeedbackRequest:
    """Lifecycle record for an interactive human-in-the-loop request."""

    request_type: str
    prompt: str
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: str = 'pending'
    client: str = 'Agent'
    analysis_step: str = ''
    window_title: str | None = None
    layer_id: str | None = None
    layer_name: str | None = None
    layer_revision: int | None = None
    allowed_categories: list[str] = field(default_factory=lambda: list(ANNOTATION_CATEGORIES))
    choices: list[str] = field(default_factory=list)
    target_label_ids: list[int] = field(default_factory=list)
    candidates: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)
    # Response fields populated by the scientist
    approved: bool | None = None
    decision: str | None = None
    selected_choice: str | None = None
    selected_candidate: int | None = None
    ranking: list[int] = field(default_factory=list)
    object_classifications: dict[str, str] = field(default_factory=dict)
    annotations: list[dict[str, Any]] = field(default_factory=list)
    comment: str = ''

    def __post_init__(self) -> None:
        if self.request_type not in REQUEST_TYPES:
            raise err_mod.TikiAgentError(
                err_mod.INVALID_PARAMETER,
                f'Invalid request_type {self.request_type!r}',
                expected=list(REQUEST_TYPES),
                actual=self.request_type,
                corrective_actions=[f'Use one of: {", ".join(REQUEST_TYPES)}'],
            )
        if self.status not in REQUEST_STATUSES:
            self.status = 'pending'

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeedbackRequest:
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in allowed})


def check_staleness(
    app: Any,
    *,
    layer_id: str | None,
    layer_name: str | None,
    recorded_revision: int | None,
    window_title: str | None = None,
) -> dict[str, Any]:
    """Check whether a referenced layer still exists at the same data revision."""
    if layer_id is None and layer_name is None:
        return {
            'stale': False,
            'layer_present': False,
            'recorded_revision': recorded_revision,
            'current_revision': None,
            'reason': None,
        }
    found_layer = None
    found_window = None
    for v in getattr(getattr(app, 'windows', None), 'viewers', ()):
        for ly in v.layers:
            ident = meta_mod.ensure_identity(ly)
            if layer_id and ident['layer_id'] == layer_id:
                found_layer = ly
                found_window = v.title
                break
        if found_layer is not None:
            break
    if found_layer is None and layer_name:
        for v in getattr(getattr(app, 'windows', None), 'viewers', ()):
            if window_title and v.title != window_title:
                continue
            for ly in v.layers:
                if ly.name == layer_name:
                    found_layer = ly
                    found_window = v.title
                    break
            if found_layer is not None:
                break
    if found_layer is None:
        return {
            'stale': True,
            'layer_present': False,
            'recorded_revision': recorded_revision,
            'current_revision': None,
            'reason': 'Referenced layer or window is no longer open.',
        }
    cur_rev = meta_mod.get_revision(found_layer)
    if recorded_revision is not None and cur_rev != int(recorded_revision):
        return {
            'stale': True,
            'layer_present': True,
            'window_title': found_window,
            'layer_name': found_layer.name,
            'recorded_revision': int(recorded_revision),
            'current_revision': cur_rev,
            'reason': f'Layer data revision changed ({recorded_revision} -> {cur_rev}).',
        }
    return {
        'stale': False,
        'layer_present': True,
        'window_title': found_window,
        'layer_name': found_layer.name,
        'recorded_revision': recorded_revision,
        'current_revision': cur_rev,
        'reason': None,
    }


def summarize_candidate_planes(
    planes: list[np.ndarray],
) -> dict[str, Any]:
    """Compute per-candidate summary counts/areas and pairwise disagreement stats."""
    summaries: list[dict[str, Any]] = []
    fg_masks: list[np.ndarray] = []
    for idx, plane in enumerate(planes):
        arr = np.asarray(plane)
        if np.issubdtype(arr.dtype, np.integer):
            vals, counts = np.unique(arr, return_counts=True)
            fg = vals > 0
            fg_counts = counts[fg]
            mask = arr > 0
            fg_masks.append(mask)
            summaries.append({
                'candidate_index': idx + 1,
                'kind': 'labels',
                'num_objects': int(fg_counts.size),
                'foreground_pixels': int(fg_counts.sum()) if fg_counts.size else 0,
                'foreground_fraction': float(np.mean(mask)) if mask.size else 0.0,
                'area_min_px': int(fg_counts.min()) if fg_counts.size else 0,
                'area_median_px': float(np.median(fg_counts)) if fg_counts.size else 0.0,
                'area_max_px': int(fg_counts.max()) if fg_counts.size else 0,
            })
        else:
            finite = arr[np.isfinite(arr)]
            summaries.append({
                'candidate_index': idx + 1,
                'kind': 'image',
                'min': float(np.min(finite)) if finite.size else None,
                'max': float(np.max(finite)) if finite.size else None,
                'mean': float(np.mean(finite)) if finite.size else None,
                'std': float(np.std(finite)) if finite.size else None,
            })

    disagreement: dict[str, Any] = {'available': False}
    if len(fg_masks) >= 2 and all(m.shape == fg_masks[0].shape for m in fg_masks):
        stack = np.stack(fg_masks, axis=0)
        votes = stack.sum(axis=0)
        any_fg = votes > 0
        all_fg = votes == len(fg_masks)
        disagree = any_fg & (~all_fg)
        pairwise = []
        for i in range(len(fg_masks)):
            for j in range(i + 1, len(fg_masks)):
                inter = int(np.count_nonzero(fg_masks[i] & fg_masks[j]))
                union = int(np.count_nonzero(fg_masks[i] | fg_masks[j]))
                pairwise.append({
                    'pair': [i + 1, j + 1],
                    'foreground_iou': float(inter / union) if union > 0 else 1.0,
                    'disagree_pixels': int(np.count_nonzero(fg_masks[i] != fg_masks[j])),
                })
        disagreement = {
            'available': True,
            'unanimous_foreground_pixels': int(np.count_nonzero(all_fg)),
            'disagreement_pixels': int(np.count_nonzero(disagree)),
            'disagreement_fraction_of_union': (
                float(np.count_nonzero(disagree) / np.count_nonzero(any_fg))
                if np.any(any_fg)
                else 0.0
            ),
            'pairwise': pairwise,
        }
    return {'candidates': summaries, 'disagreement': disagreement}


def compute_difference_map(planes: list[np.ndarray]) -> np.ndarray | None:
    """Return a 2D map showing agreement/disagreement across candidate label planes.

    Values:
      0 = unanimous background
      1 = unanimous foreground
      2 = disagreement between candidates (only subset predicts foreground)
    """
    if len(planes) < 2:
        return None
    shape0 = np.asarray(planes[0]).shape[:2]
    if any(np.asarray(p).shape[:2] != shape0 for p in planes):
        return None
    if all(np.issubdtype(np.asarray(p).dtype, np.integer) for p in planes):
        masks = [np.asarray(p) > 0 for p in planes]
        votes = np.sum(masks, axis=0)
        diff = np.zeros(shape0, dtype=np.uint8)
        diff[votes == len(masks)] = 1
        diff[(votes > 0) & (votes < len(masks))] = 2
        return diff
    # Continuous images: normalized per-pixel std across candidates
    stack = np.stack([np.asarray(p, dtype=np.float32) for p in planes], axis=0)
    return np.std(stack, axis=0)


class FeedbackStore:
    """Persistent store of human-in-the-loop requests, annotations, and candidate reviews.

    Survives agent disconnects/reconnects by persisting JSON on disk under
    ``~/.config/tiki/feedback/``.
    """

    def __init__(self, *, session_id: str | None = None, path: str | Path | None = None, ledger: Any = None):
        self.session_id = session_id or uuid.uuid4().hex
        self._ledger = ledger
        if path is not None:
            self.path = Path(path)
        else:
            self.path = feedback_dir() / f'feedback_{self.session_id[:16]}.json'
        self._requests: dict[str, FeedbackRequest] = {}
        self._annotations: list[StructuredAnnotation] = []
        self._listeners: list[Any] = []
        if self.path.exists():
            self._load()

    def add_listener(self, cb) -> None:
        if cb not in self._listeners:
            self._listeners.append(cb)

    def _notify(self) -> None:
        for cb in list(self._listeners):
            try:
                cb()
            except Exception:
                pass

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                'schema_version': 1,
                'session_id': self.session_id,
                'updated_at': _utc_now(),
                'requests': [r.to_dict() for r in self._requests.values()],
                'annotations': [a.to_dict() for a in self._annotations],
            }
            tmp = self.path.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(payload, indent=2), encoding='utf-8')
            os.replace(tmp, self.path)
            prune_old_feedback(self.path.parent, exclude=self.path)
        except OSError:
            pass

    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding='utf-8'))
            if not isinstance(raw, dict):
                return
            self._requests = {
                r['request_id']: FeedbackRequest.from_dict(r)
                for r in raw.get('requests', [])
                if isinstance(r, dict) and r.get('request_id')
            }
            self._annotations = [
                StructuredAnnotation.from_dict(a)
                for a in raw.get('annotations', [])
                if isinstance(a, dict)
            ]
        except Exception:
            pass

    def create_request(self, req: FeedbackRequest) -> FeedbackRequest:
        self._requests[req.request_id] = req
        self._save()
        if self._ledger is not None:
            self._ledger.record(
                actor=req.client,
                source='interaction',
                action=f'request:{req.request_type}',
                ok=True,
                mutated=False,
                params={'request_id': req.request_id, 'prompt': req.prompt[:200], 'analysis_step': req.analysis_step},
            )
        self._notify()
        return req

    def get_request(self, request_id: str) -> FeedbackRequest:
        req = self._requests.get(request_id)
        if req is None:
            raise err_mod.TikiAgentError(
                err_mod.REQUEST_NOT_FOUND,
                f'No feedback request found with id {request_id!r}',
                actual=request_id,
                corrective_actions=['Call tiki_get_feedback() without request_id to list available requests.'],
            )
        return req

    def list_requests(self, *, status: str | None = None) -> list[FeedbackRequest]:
        reqs = list(self._requests.values())
        if status is not None:
            reqs = [r for r in reqs if r.status == status]
        return reqs

    def add_annotation(self, ann: StructuredAnnotation) -> StructuredAnnotation:
        self._annotations.append(ann)
        if ann.request_id and ann.request_id in self._requests:
            req = self._requests[ann.request_id]
            req.annotations.append(ann.to_dict())
            req.updated_at = _utc_now()
        self._save()
        if self._ledger is not None:
            self._ledger.record(
                actor=ann.author,
                source='human_feedback',
                action=f'annotation:{ann.category}',
                ok=True,
                mutated=False,
                params={
                    'annotation_id': ann.annotation_id,
                    'request_id': ann.request_id,
                    'layer_id': ann.layer_id,
                    'layer_revision': ann.layer_revision,
                    'label_ids': ann.label_ids,
                },
            )
        self._notify()
        return ann

    def resolve_request(
        self,
        request_id: str,
        *,
        status: str,
        approved: bool | None = None,
        decision: str | None = None,
        selected_choice: str | None = None,
        selected_candidate: int | None = None,
        ranking: list[int] | None = None,
        object_classifications: dict[str, str] | None = None,
        annotations: list[StructuredAnnotation] | None = None,
        comment: str = '',
    ) -> FeedbackRequest:
        """Record a scientist's response (completed, cancelled, deferred, or uncertain)."""
        if status not in REQUEST_STATUSES:
            raise ValueError(f'invalid status {status!r}')
        req = self.get_request(request_id)
        req.status = status
        # Never interpret cancellation/deferral/uncertainty as approval
        if status in ('cancelled', 'deferred', 'uncertain'):
            req.approved = False
        elif approved is not None:
            req.approved = bool(approved)
        if decision is not None:
            req.decision = str(decision)
        if selected_choice is not None:
            req.selected_choice = str(selected_choice)
        if selected_candidate is not None:
            req.selected_candidate = int(selected_candidate)
        if ranking is not None:
            req.ranking = [int(x) for x in ranking]
        if object_classifications is not None:
            req.object_classifications = {str(k): str(v) for k, v in object_classifications.items()}
        if comment:
            req.comment = str(comment)
        if annotations:
            for ann in annotations:
                ann.request_id = request_id
                self._annotations.append(ann)
                req.annotations.append(ann.to_dict())
        req.updated_at = _utc_now()
        self._save()
        if self._ledger is not None:
            self._ledger.record(
                actor='human',
                source='human_feedback',
                action=f'resolve:{req.request_type}:{status}',
                ok=status == 'completed',
                mutated=False,
                params={
                    'request_id': request_id,
                    'status': status,
                    'approved': req.approved,
                    'decision': req.decision,
                    'selected_candidate': req.selected_candidate,
                    'n_annotations': len(req.annotations),
                },
            )
        self._notify()
        return req

    def list_annotations(
        self,
        *,
        app: Any = None,
        category: str | None = None,
        layer_id: str | None = None,
        request_id: str | None = None,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for ann in self._annotations:
            if category and ann.category != category:
                continue
            if layer_id and ann.layer_id != layer_id:
                continue
            if request_id and ann.request_id != request_id:
                continue
            d = ann.to_dict()
            if app is not None:
                d['staleness'] = check_staleness(
                    app,
                    layer_id=ann.layer_id,
                    layer_name=ann.layer_name,
                    recorded_revision=ann.layer_revision,
                    window_title=ann.window_title,
                )
            out.append(d)
        return out

    def export_summary(self, app: Any = None) -> dict[str, Any]:
        reqs = []
        for r in self._requests.values():
            d = r.to_dict()
            if app is not None and (r.layer_id or r.layer_name):
                d['staleness'] = check_staleness(
                    app,
                    layer_id=r.layer_id,
                    layer_name=r.layer_name,
                    recorded_revision=r.layer_revision,
                    window_title=r.window_title,
                )
            reqs.append(d)
        return {
            'session_id': self.session_id,
            'path': str(self.path),
            'pending_count': sum(1 for r in self._requests.values() if r.status in ('pending', 'in_progress')),
            'total_requests': len(self._requests),
            'total_annotations': len(self._annotations),
            'requests': reqs,
            'annotations': self.list_annotations(app=app),
        }


def collect_current_viewer_annotations(
    app: Any,
    viewer: Any,
    *,
    category: str = 'positive_example',
    custom_category: str | None = None,
    comment: str = '',
    analysis_step: str = '',
    request_id: str | None = None,
) -> list[StructuredAnnotation]:
    """Extract structured annotations from the viewer's current Points, ROI Shapes, or Labels."""
    from napari.layers import Labels, Points, Shapes

    from . import roi as roi_mod

    img = roi_mod.target_image(viewer)
    ctx = capture_layer_context(viewer, img)
    labels_ly = None
    for ly in reversed(list(viewer.layers)):
        if isinstance(ly, Labels) and ly.name not in roi_mod.PREVIEW_NAMES:
            labels_ly = ly
            break

    label_plane = None
    if labels_ly is not None:
        try:
            idx = roi_mod.current_index(viewer, labels_ly)
            label_plane = np.asarray(labels_ly.data[idx[:-2]]) if labels_ly.ndim > 2 else np.asarray(labels_ly.data)
        except Exception:
            label_plane = None

    collected: list[StructuredAnnotation] = []

    def _collect_points_layer(pts_ly: Any, *, layer_cat: str) -> None:
        if pts_ly is None or len(pts_ly.data) == 0:
            return
        coords = np.asarray(pts_ly.data, dtype=float)
        hit_labels: list[int] = []
        if label_plane is not None and label_plane.ndim == 2:
            h, w = label_plane.shape
            for pt in coords:
                y, x = int(round(pt[-2])), int(round(pt[-1]))
                if 0 <= y < h and 0 <= x < w:
                    lid = int(label_plane[y, x])
                    if lid > 0 and lid not in hit_labels:
                        hit_labels.append(lid)
        collected.append(
            StructuredAnnotation(
                category=layer_cat,
                custom_category=custom_category,
                kind='point',
                window_title=ctx['window_title'],
                layer_id=ctx['layer_id'],
                layer_name=ctx['layer_name'],
                layer_revision=ctx['layer_revision'],
                coordinates=coords.tolist(),
                axis_assignments=ctx['axis_assignments'],
                current_step=ctx['current_step'],
                timepoint=ctx['timepoint'],
                z_position=ctx['z_position'],
                physical_calibration=copy.deepcopy(ctx['physical_calibration']),
                label_ids=hit_labels,
                comment=comment,
                analysis_step=analysis_step,
                request_id=request_id,
            )
        )

    def _collect_shapes_layer(shapes_ly: Any, *, layer_cat: str) -> None:
        if shapes_ly is None or shapes_ly.nshapes == 0:
            return
        for i in range(shapes_ly.nshapes):
            verts = np.asarray(shapes_ly.data[i], dtype=float)
            stype = str(shapes_ly.shape_type[i])
            hit_labels = []
            if label_plane is not None and label_plane.ndim == 2:
                try:
                    m = roi_mod.shape_mask(verts, stype, label_plane.shape)
                    lids = np.unique(label_plane[m])
                    hit_labels = [int(x) for x in lids if int(x) > 0]
                except Exception:
                    hit_labels = []
            collected.append(
                StructuredAnnotation(
                    category=layer_cat,
                    custom_category=custom_category,
                    kind=f'roi:{stype}',
                    window_title=ctx['window_title'],
                    layer_id=ctx['layer_id'],
                    layer_name=ctx['layer_name'],
                    layer_revision=ctx['layer_revision'],
                    coordinates=verts.tolist(),
                    axis_assignments=ctx['axis_assignments'],
                    current_step=ctx['current_step'],
                    timepoint=ctx['timepoint'],
                    z_position=ctx['z_position'],
                    physical_calibration=copy.deepcopy(ctx['physical_calibration']),
                    label_ids=hit_labels,
                    comment=comment,
                    analysis_step=analysis_step,
                    request_id=request_id,
                )
            )

    # 1. Standard TIKI Points & ROI Shapes layers
    _collect_points_layer(roi_mod.points_layer(viewer, create=False), layer_cat=category)
    _collect_shapes_layer(roi_mod.roi_layer(viewer, create=False), layer_cat=category)

    # 2. Dedicated color-coded "TIKI Annotation*" layers (preserves per-layer category metadata)
    for ly in viewer.layers:
        if ly.name in roi_mod.PREVIEW_NAMES:
            continue
        meta_cat = (ly.metadata or {}).get('tiki_annotation_category') if isinstance(ly.metadata, dict) else None
        if not meta_cat and not str(ly.name).startswith('TIKI Annotation'):
            continue
        eff_cat = str(meta_cat) if meta_cat in ANNOTATION_CATEGORIES else category
        if isinstance(ly, Points):
            _collect_points_layer(ly, layer_cat=eff_cat)
        elif isinstance(ly, Shapes):
            _collect_shapes_layer(ly, layer_cat=eff_cat)

    return collected
