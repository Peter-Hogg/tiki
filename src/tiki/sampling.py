"""Efficient, lazy-safe visual sampling & numbered contact sheets for AI agents.

Allows agents to inspect large or multidimensional microscopy datasets without
materializing lazy Dask/Zarr/memmap stacks or exceeding pixel/memory/time
budgets. Generates numbered contact sheets with machine-readable coordinate
mappings and persistent tile IDs for high-resolution follow-up crops.
"""

from __future__ import annotations

import time
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from . import axes as axes_mod
from . import errors as err_mod

SAMPLING_STRATEGIES: tuple[str, ...] = (
    'uniform',
    'random',
    'representative',
    'high_variance',
    'low_contrast',
    'temporal_outliers',
    'segmentation_disagreements',
    'failure_cases',
    'z_montage',
    't_montage',
)

SELECTION_BIAS_MAP: dict[str, str] = {
    'uniform': 'systematic_uniform',
    'random': 'unbiased_random',
    'representative': 'stratified_representative',
    'high_variance': 'targeted_high_variance',
    'low_contrast': 'targeted_low_contrast',
    'temporal_outliers': 'targeted_temporal_outlier',
    'segmentation_disagreements': 'targeted_disagreement',
    'failure_cases': 'targeted_failure_case',
    'z_montage': 'systematic_z_montage',
    't_montage': 'systematic_t_montage',
}


@dataclass
class SampleTile:
    """Machine-readable provenance and coordinate mapping for one contact-sheet tile."""

    tile_id: str
    tile_number: int
    strategy: str
    selection_bias: str
    window_title: str | None
    layer_name: str | None
    layer_id: str | None
    layer_revision: int | None
    slice_index: list[int]
    axis_positions: dict[str, int]
    bbox: list[int]  # [y0, x0, y1, x1] in full-resolution image pixel coords
    score: float | None = None
    reason: str = ''

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TileRegistry:
    """Bounded LRU registry mapping ``tile_id`` -> :class:`SampleTile` for follow-up crops."""

    def __init__(self, max_entries: int = 256):
        self._max = max(16, int(max_entries))
        self._tiles: OrderedDict[str, SampleTile] = OrderedDict()

    def register(self, tiles: list[SampleTile]) -> None:
        for t in tiles:
            self._tiles[t.tile_id] = t
            self._tiles.move_to_end(t.tile_id)
        while len(self._tiles) > self._max:
            self._tiles.popitem(last=False)

    def get(self, tile_id: str) -> SampleTile:
        tile = self._tiles.get(tile_id)
        if tile is None:
            raise err_mod.TikiAgentError(
                err_mod.INVALID_PARAMETER,
                f'Unknown or expired tile_id {tile_id!r}',
                actual=tile_id,
                corrective_actions=[
                    'Use a tile_id returned by a recent tiki_snapshot(mode="sample") call.',
                    'Or pass an explicit bbox=[y0, x0, y1, x1] to tiki_snapshot().',
                ],
            )
        return tile


def is_lazy_array(data: Any) -> bool:
    if isinstance(data, np.ndarray):
        return False
    return bool(callable(getattr(data, 'compute', None)) or hasattr(data, 'dask') or hasattr(data, 'chunks'))


def _estimate_plane_bytes(data: Any, *, is_rgb: bool = False) -> int:
    shape = getattr(data, 'shape', ())
    dtype = np.dtype(getattr(data, 'dtype', np.float32))
    if len(shape) < 2:
        return 0
    if is_rgb and len(shape) >= 3:
        return int(shape[-3]) * int(shape[-2]) * int(shape[-1]) * int(dtype.itemsize)
    return int(shape[-2]) * int(shape[-1]) * int(dtype.itemsize)


def _read_plane_lazy_safe(data: Any, prefix_idx: tuple[int, ...], *, is_rgb: bool = False) -> np.ndarray:
    """Read ONLY a single 2D (or 2D+RGB) plane from an N-D lazy or concrete array."""
    ndim = len(data.shape) - (1 if is_rgb else 0)
    if ndim <= 2:
        return np.asarray(data)
    sl = tuple(int(np.clip(prefix_idx[d] if d < len(prefix_idx) else 0, 0, data.shape[d] - 1)) for d in range(ndim - 2))
    return np.asarray(data[sl])


def _read_crop_lazy_safe(
    data: Any,
    prefix_idx: tuple[int, ...],
    bbox: tuple[int, int, int, int],
    *,
    is_rgb: bool = False,
) -> np.ndarray:
    """Read ONLY a 2D spatial crop from an N-D lazy or concrete array without computing the full plane."""
    y0, x0, y1, x1 = (int(v) for v in bbox)
    ndim = len(data.shape) - (1 if is_rgb else 0)
    if ndim <= 2:
        return np.asarray(data[y0:y1, x0:x1])
    sl = tuple(int(np.clip(prefix_idx[d] if d < len(prefix_idx) else 0, 0, data.shape[d] - 1)) for d in range(ndim - 2))
    return np.asarray(data[sl + (slice(y0, y1), slice(x0, x1))])


def _to_rgb_tile(
    raw_crop: np.ndarray,
    *,
    clim: tuple[float, float] | None = None,
    labels_crop: np.ndarray | None = None,
    compare_crop: np.ndarray | None = None,
) -> np.ndarray:
    """Render a 2D crop into uint8 RGB, optionally overlaying label contours or disagreement."""
    arr = np.asarray(raw_crop)
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
        rgb = np.clip(arr[..., :3], 0, 255).astype(np.uint8) if arr.dtype == np.uint8 else _scale_to_u8(arr[..., :3], clim)
    else:
        g = _scale_to_u8(arr, clim)
        rgb = np.stack([g, g, g], axis=-1)

    if labels_crop is not None and labels_crop.shape[:2] == rgb.shape[:2]:
        _overlay_label_contours(rgb, np.asarray(labels_crop))

    if compare_crop is not None and labels_crop is not None and compare_crop.shape[:2] == rgb.shape[:2]:
        disagree = (np.asarray(labels_crop) > 0) != (np.asarray(compare_crop) > 0)
        if np.any(disagree):
            rgb[disagree, 0] = 255
            rgb[disagree, 1] = 40
            rgb[disagree, 2] = 210
    return rgb


def _scale_to_u8(arr: np.ndarray, clim: tuple[float, float] | None) -> np.ndarray:
    f = np.asarray(arr, dtype=np.float64)
    finite = f[np.isfinite(f)]
    if finite.size == 0:
        return np.zeros(f.shape, dtype=np.uint8)
    if clim is not None and clim[1] > clim[0]:
        lo, hi = float(clim[0]), float(clim[1])
    else:
        lo, hi = np.percentile(finite, [1, 99])
        if hi <= lo:
            lo, hi = float(np.min(finite)), float(np.max(finite))
        if hi <= lo:
            hi = lo + 1.0
    norm = np.clip((np.nan_to_num(f, nan=lo) - lo) / (hi - lo), 0.0, 1.0)
    return (norm * 255.0).astype(np.uint8)


def _overlay_label_contours(rgb: np.ndarray, plane: np.ndarray) -> None:
    h, w = plane.shape[:2]
    edge = np.zeros((h, w), dtype=bool)
    if h > 1:
        dy = plane[1:, :] != plane[:-1, :]
        edge[1:, :] |= dy & (plane[1:, :] > 0)
        edge[:-1, :] |= dy & (plane[:-1, :] > 0)
    if w > 1:
        dx = plane[:, 1:] != plane[:, :-1]
        edge[:, 1:] |= dx & (plane[:, 1:] > 0)
        edge[:, :-1] |= dx & (plane[:, :-1] > 0)
    if not np.any(edge):
        return
    ids = plane[edge].astype(np.int64)
    rgb[edge, 0] = (((ids * 67 + 120) % 155) + 100).astype(np.uint8)
    rgb[edge, 1] = (((ids * 131 + 180) % 155) + 100).astype(np.uint8)
    rgb[edge, 2] = (((ids * 197 + 60) % 155) + 100).astype(np.uint8)


def _stamp_badge(tile_rgb: np.ndarray, label: str) -> np.ndarray:
    """Burn a crisp numbered badge onto the top-left corner of a tile."""
    out = tile_rgb.copy()
    try:
        from PIL import Image, ImageDraw

        im = Image.fromarray(out)
        draw = ImageDraw.Draw(im)
        pad = 3
        box_w = min(out.shape[1] - 1, max(22, len(label) * 7 + 8))
        box_h = min(out.shape[0] - 1, 16)
        draw.rectangle([0, 0, box_w, box_h], fill=(15, 23, 42))
        draw.text((pad, 2), label, fill=(250, 204, 21))
        return np.asarray(im, dtype=np.uint8)
    except Exception:
        # Pure-NumPy dark header bar fallback
        bh = min(12, out.shape[0])
        bw = min(28, out.shape[1])
        out[:bh, :bw] = (15, 23, 42)
        return out


def _compose_contact_sheet(tiles_rgb: list[np.ndarray], labels: list[str], *, pad: int = 4) -> np.ndarray:
    """Tile RGB crops of equal (or resized) dimensions into a numbered contact sheet."""
    if not tiles_rgb:
        return np.zeros((32, 32, 3), dtype=np.uint8)
    th = max(t.shape[0] for t in tiles_rgb)
    tw = max(t.shape[1] for t in tiles_rgb)
    n = len(tiles_rgb)
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    grid = np.full((rows * th + (rows - 1) * pad, cols * tw + (cols - 1) * pad, 3), 24, dtype=np.uint8)
    for idx, (tile, lbl) in enumerate(zip(tiles_rgb, labels)):
        stamped = _stamp_badge(tile, lbl)
        r, c = divmod(idx, cols)
        y0 = r * (th + pad)
        x0 = c * (tw + pad)
        h, w = min(th, stamped.shape[0]), min(tw, stamped.shape[1])
        grid[y0 : y0 + h, x0 : x0 + w] = stamped[:h, :w, :3]
    return grid


def _candidate_grid_boxes(h: int, w: int, tile_size: int) -> list[tuple[int, int, int, int]]:
    ts_y = min(max(16, int(tile_size)), h)
    ts_x = min(max(16, int(tile_size)), w)
    ys = list(range(0, max(1, h - ts_y + 1), ts_y))
    xs = list(range(0, max(1, w - ts_x + 1), ts_x))
    if ys[-1] + ts_y < h:
        ys.append(max(0, h - ts_y))
    if xs[-1] + ts_x < w:
        xs.append(max(0, w - ts_x))
    return [(y, x, min(h, y + ts_y), min(w, x + ts_x)) for y in ys for x in xs]


def sample_dataset(
    data: Any,
    *,
    strategy: str = 'uniform',
    n_samples: int = 6,
    tile_size: int = 128,
    seed: int = 42,
    axes: axes_mod.AxesInfo | None = None,
    current_step: tuple[int, ...] = (),
    is_rgb: bool = False,
    contrast_limits: tuple[float, float] | None = None,
    labels_data: Any = None,
    compare_labels_data: Any = None,
    window_title: str | None = None,
    layer_name: str | None = None,
    layer_id: str | None = None,
    layer_revision: int | None = None,
    max_pixels: int = 1_048_576,
    max_memory_mb: float = 128.0,
    max_duration_s: float = 10.0,
) -> dict[str, Any]:
    """Generate a lazy-safe sampled contact sheet and coordinate manifest.

    Returns a dict with ``image_rgb`` (uint8 HxWx3 contact sheet), ``tiles``
    (list of :class:`SampleTile`), ``strategy``, ``selection_bias``, and budget
    diagnostics.
    """
    t0 = time.monotonic()
    strat = str(strategy or 'uniform').lower()
    if strat not in SAMPLING_STRATEGIES:
        raise err_mod.TikiAgentError(
            err_mod.INVALID_PARAMETER,
            f'Unknown sampling strategy {strategy!r}',
            expected=list(SAMPLING_STRATEGIES),
            actual=strategy,
            corrective_actions=[f'Choose one of: {", ".join(SAMPLING_STRATEGIES)}'],
        )

    n_samples = max(1, min(int(n_samples), 16))
    shape = tuple(int(s) for s in data.shape)
    ndim = len(shape) - (1 if is_rgb else 0)
    if ndim < 2:
        raise err_mod.TikiAgentError(
            err_mod.INCOMPATIBLE_DIMENSIONS,
            f'Cannot visually sample {ndim}-D data (need at least 2 spatial dimensions).',
        )
    h, w = shape[ndim - 2], shape[ndim - 1]
    if axes is None:
        axes = axes_mod.guess(shape, rgb=is_rgb)

    # Budget check BEFORE reading data
    plane_bytes = _estimate_plane_bytes(data, is_rgb=is_rgb)
    max_mem_bytes = int(max(1.0, float(max_memory_mb)) * (2**20))
    lazy = is_lazy_array(data)
    if lazy and plane_bytes > max_mem_bytes:
        # Still safe if we only read crops of tile_size x tile_size!
        crop_bytes = int(min(tile_size, h)) * int(min(tile_size, w)) * int(np.dtype(data.dtype).itemsize) * (3 if is_rgb else 1)
        if crop_bytes * n_samples > max_mem_bytes:
            raise err_mod.TikiAgentError(
                err_mod.MEMORY_BUDGET_EXCEEDED,
                f'Requested {n_samples} tiles exceed max_memory_mb={max_memory_mb:.1f} MB.',
                expected=f'<= {max_memory_mb:.1f} MB',
                actual=f'{(crop_bytes * n_samples) / (2**20):.1f} MB',
                corrective_actions=['Reduce n_samples or tile_size, or increase max_memory_mb.'],
            )

    # Cap tile_size so total contact-sheet pixels stay under max_pixels
    eff_tile = min(max(16, int(tile_size)), max(h, w))
    while (eff_tile * eff_tile * n_samples) > int(max_pixels) and eff_tile > 32:
        eff_tile = max(32, int(eff_tile * 0.8))

    lead = ndim - 2
    offset = max(0, len(current_step) - ndim)
    base_prefix = tuple(
        int(np.clip(current_step[offset + d] if (offset + d) < len(current_step) else 0, 0, shape[d] - 1))
        for d in range(lead)
    )

    def _axis_pos(prefix: tuple[int, ...]) -> dict[str, int]:
        out: dict[str, int] = {}
        for d, val in enumerate(prefix):
            role = axes.axes[d].role if d < len(axes.axes) else f'dim{d}'
            out[role if role != '?' else f'dim{d}'] = int(val)
        return out

    def _check_time() -> None:
        if (time.monotonic() - t0) > float(max_duration_s):
            raise err_mod.TikiAgentError(
                err_mod.RESOURCE_BUDGET_EXCEEDED,
                f'Sampling exceeded max_duration_s={max_duration_s:.1f}s.',
                corrective_actions=['Reduce n_samples or tile_size, or increase max_duration_s.'],
            )

    rng = np.random.default_rng(int(seed))
    tiles_rgb: list[np.ndarray] = []
    tile_labels: list[str] = []
    tiles_meta: list[SampleTile] = []
    bias_tag = SELECTION_BIAS_MAP[strat]

    # --- Stack-level strategies (z_montage, t_montage, temporal_outliers) ---
    if strat in ('z_montage', 't_montage', 'temporal_outliers'):
        preferred_role = 'Z' if strat == 'z_montage' else 'T'
        ax_idx = axes.index(preferred_role)
        if ax_idx is None or ax_idx >= lead:
            # Fallback to first non-spatial axis with size > 1
            ax_idx = next((d for d in range(lead) if shape[d] > 1), None)
        if ax_idx is None:
            # 2D fallback: single full-plane tile
            selected_prefixes = [(base_prefix, 0.0, 'Single 2D plane')]
        elif strat == 'temporal_outliers':
            total_frames = shape[ax_idx]
            # Sample up to 64 evenly spaced candidate frames lazily to score temporal deviation
            probe_count = min(total_frames, 64)
            probe_indices = sorted({int(round(i)) for i in np.linspace(0, total_frames - 1, probe_count)})
            means: list[tuple[int, float]] = []
            # Downsample stride for fast lazy scoring
            stride_y = max(1, h // 64)
            stride_x = max(1, w // 64)
            for fi in probe_indices:
                _check_time()
                pref = tuple(fi if d == ax_idx else base_prefix[d] for d in range(lead))
                sl = pref + (slice(0, h, stride_y), slice(0, w, stride_x))
                sub = np.asarray(data[sl], dtype=np.float64)
                means.append((fi, float(np.nanmean(sub)) if sub.size else 0.0))
            med = float(np.median([m for _, m in means])) if means else 0.0
            scored = sorted(
                [(fi, abs(m - med)) for fi, m in means],
                key=lambda item: item[1],
                reverse=True,
            )[:n_samples]
            selected_prefixes = [
                (
                    tuple(fi if d == ax_idx else base_prefix[d] for d in range(lead)),
                    float(sc),
                    f'Frame {fi} deviation {sc:.3g} from median',
                )
                for fi, sc in scored
            ]
        else:
            total_slices = shape[ax_idx]
            idxs = sorted({int(round(i)) for i in np.linspace(0, total_slices - 1, min(n_samples, total_slices))})
            selected_prefixes = [
                (
                    tuple(si if d == ax_idx else base_prefix[d] for d in range(lead)),
                    float(si),
                    f'{axes.axes[ax_idx].role}={si}',
                )
                for si in idxs
            ]

        for num, (pref, sc, reason) in enumerate(selected_prefixes, 1):
            _check_time()
            # Downscale slice cleanly if larger than eff_tile
            stride = max(1, int(np.ceil(max(h, w) / eff_tile)))
            sl_crop = pref + (slice(0, h, stride), slice(0, w, stride)) if lead > 0 else (slice(0, h, stride), slice(0, w, stride))
            raw_crop = np.asarray(data[sl_crop])
            lbl_crop = None
            if labels_data is not None:
                l_lead = len(labels_data.shape) - 2
                l_sl = (pref[-l_lead:] if l_lead > 0 else ()) + (slice(0, h, stride), slice(0, w, stride))
                lbl_crop = np.asarray(labels_data[l_sl])
            tiles_rgb.append(_to_rgb_tile(raw_crop, clim=contrast_limits, labels_crop=lbl_crop))
            tile_labels.append(f'#{num}')
            tiles_meta.append(
                SampleTile(
                    tile_id=f'tile_{uuid.uuid4().hex[:8]}',
                    tile_number=num,
                    strategy=strat,
                    selection_bias=bias_tag,
                    window_title=window_title,
                    layer_name=layer_name,
                    layer_id=layer_id,
                    layer_revision=layer_revision,
                    slice_index=[int(x) for x in pref],
                    axis_positions=_axis_pos(pref),
                    bbox=[0, 0, h, w],
                    score=sc,
                    reason=reason,
                )
            )
    else:
        # --- Spatial patch strategies ---
        ts_y = min(eff_tile, h)
        ts_x = min(eff_tile, w)
        selected_boxes: list[tuple[tuple[int, int, int, int], float | None, str]] = []

        if strat == 'random':
            max_y = max(0, h - ts_y)
            max_x = max(0, w - ts_x)
            for k in range(n_samples):
                y0 = int(rng.integers(0, max_y + 1)) if max_y > 0 else 0
                x0 = int(rng.integers(0, max_x + 1)) if max_x > 0 else 0
                selected_boxes.append(((y0, x0, y0 + ts_y, x0 + ts_x), None, f'Unbiased random sample (seed={seed})'))
        elif strat == 'uniform':
            grid = _candidate_grid_boxes(h, w, eff_tile)
            idxs = sorted({int(round(i)) for i in np.linspace(0, len(grid) - 1, min(n_samples, len(grid)))})
            selected_boxes = [(grid[i], None, 'Uniform spatial grid tile') for i in idxs]
        else:
            # Score candidate grid boxes without materializing huge lazy stacks
            grid = _candidate_grid_boxes(h, w, eff_tile)
            # Limit grid probe count for huge images
            if len(grid) > 64:
                probe_idxs = sorted({int(round(i)) for i in np.linspace(0, len(grid) - 1, 64)})
                grid = [grid[i] for i in probe_idxs]
            scored_boxes: list[tuple[tuple[int, int, int, int], float, str]] = []
            for box in grid:
                _check_time()
                crop = _read_crop_lazy_safe(data, base_prefix, box, is_rgb=is_rgb)
                f = np.asarray(crop, dtype=np.float64)
                if f.ndim == 3:
                    f = f[..., :3].mean(axis=-1)
                finite = f[np.isfinite(f)]
                if strat == 'high_variance':
                    sc = float(np.var(finite)) if finite.size else 0.0
                    scored_boxes.append((box, sc, f'Local variance={sc:.3g}'))
                elif strat == 'low_contrast':
                    if finite.size:
                        p5, p95 = np.percentile(finite, [5, 95])
                        sc = float(p95 - p5)
                    else:
                        sc = float('inf')
                    scored_boxes.append((box, sc, f'Local p95-p5 contrast={sc:.3g}'))
                elif strat == 'representative':
                    sc = float(np.mean(finite)) if finite.size else 0.0
                    scored_boxes.append((box, sc, f'Mean intensity={sc:.3g}'))
                elif strat == 'segmentation_disagreements':
                    if labels_data is None or compare_labels_data is None:
                        raise err_mod.TikiAgentError(
                            err_mod.INVALID_PARAMETER,
                            'segmentation_disagreements strategy requires two Labels layers (labels_data and compare_labels_data).',
                            corrective_actions=['Pass compare_layers=[layer_a, layer_b] when using strategy="segmentation_disagreements".'],
                        )
                    la = _read_crop_lazy_safe(labels_data, base_prefix, box)
                    lb = _read_crop_lazy_safe(compare_labels_data, base_prefix, box)
                    sc = float(np.mean((la > 0) != (lb > 0)))
                    scored_boxes.append((box, sc, f'Disagreement fraction={sc:.3f}'))
                elif strat == 'failure_cases':
                    if labels_data is not None:
                        la = _read_crop_lazy_safe(labels_data, base_prefix, box)
                        vals, counts = np.unique(la, return_counts=True)
                        fg_counts = counts[vals > 0]
                        if fg_counts.size == 0:
                            sc = 0.0
                        else:
                            # Highlight extreme size dispersion, tiny fragments, or border contacts
                            tiny = int(np.count_nonzero(fg_counts < 12))
                            spread = float(fg_counts.max() / max(float(np.median(fg_counts)), 1.0))
                            sc = float(tiny + spread)
                        scored_boxes.append((box, sc, f'Candidate failure score={sc:.2f}'))
                    else:
                        # Without labels, score non-finite / saturation / extreme intensity anomalies
                        nonfin = int(np.count_nonzero(~np.isfinite(f)))
                        sc = float(nonfin * 100.0 + (np.std(finite) if finite.size else 0.0))
                        scored_boxes.append((box, sc, f'Anomaly score={sc:.2f}'))

            if strat == 'low_contrast':
                scored_boxes.sort(key=lambda item: item[1])
                selected_boxes = scored_boxes[:n_samples]
            elif strat == 'representative':
                scored_boxes.sort(key=lambda item: item[1])
                idxs = sorted({int(round(i)) for i in np.linspace(0, len(scored_boxes) - 1, min(n_samples, len(scored_boxes)))})
                selected_boxes = [scored_boxes[i] for i in idxs]
            else:
                scored_boxes.sort(key=lambda item: item[1], reverse=True)
                selected_boxes = scored_boxes[:n_samples]

        for num, (box, sc, reason) in enumerate(selected_boxes, 1):
            _check_time()
            raw_crop = _read_crop_lazy_safe(data, base_prefix, box, is_rgb=is_rgb)
            lbl_crop = _read_crop_lazy_safe(labels_data, base_prefix, box) if labels_data is not None else None
            cmp_crop = _read_crop_lazy_safe(compare_labels_data, base_prefix, box) if compare_labels_data is not None else None
            tiles_rgb.append(
                _to_rgb_tile(raw_crop, clim=contrast_limits, labels_crop=lbl_crop, compare_crop=cmp_crop)
            )
            tile_labels.append(f'#{num}')
            tiles_meta.append(
                SampleTile(
                    tile_id=f'tile_{uuid.uuid4().hex[:8]}',
                    tile_number=num,
                    strategy=strat,
                    selection_bias=bias_tag,
                    window_title=window_title,
                    layer_name=layer_name,
                    layer_id=layer_id,
                    layer_revision=layer_revision,
                    slice_index=[int(x) for x in base_prefix],
                    axis_positions=_axis_pos(base_prefix),
                    bbox=[int(v) for v in box],
                    score=sc,
                    reason=reason,
                )
            )

    contact_rgb = _compose_contact_sheet(tiles_rgb, tile_labels)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    return {
        'image_rgb': contact_rgb,
        'strategy': strat,
        'selection_bias': bias_tag,
        'unbiased': bias_tag == 'unbiased_random',
        'seed': int(seed) if strat == 'random' else None,
        'lazy_input': lazy,
        'materialized_full_dataset': False,
        'n_tiles': len(tiles_meta),
        'tiles': tiles_meta,
        'duration_ms': round(elapsed_ms, 2),
    }
