"""Process > Registration: 2D window-to-window and multi-channel chromatic registration.

Supports subpixel Translation, Rigid (translation + rotation), Similarity
(translation + rotation + scale), and full 2D Affine alignment using pure
SciPy + scikit-image with zero extra dependencies.
"""

from __future__ import annotations

import numpy as np
from napari.layers import Image
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
)
from scipy.ndimage import affine_transform, gaussian_filter
from scipy.optimize import minimize

from . import axes as axes_mod
from . import ops, style
from . import roi as roi_mod

REGISTRATION_MODES = (
    ('translation', 'Translation (subpixel shift)'),
    ('rigid', 'Rigid (translation + rotation)'),
    ('similarity', 'Similarity (translation + rotation + scale)'),
    ('affine', 'Affine (translation + rotation + scale + shear)'),
)

REF_PROJECTIONS = (
    ('current', 'Current slice'),
    ('max', 'Max projection'),
    ('mean', 'Mean projection'),
)

INTERP_ORDERS = (
    (1, 'Linear (fast)'),
    (3, 'Cubic (sharp)'),
    (0, 'Nearest (masks / labels)'),
)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    """Normalized cross-correlation between two same-shape 2D arrays."""
    a0 = np.asarray(a, dtype=np.float64)
    b0 = np.asarray(b, dtype=np.float64)
    a0 = a0 - a0.mean()
    b0 = b0 - b0.mean()
    denom = float(np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(a0 * b0) / denom)


def _build_inv_matrix(
    center_yx: tuple[float, float],
    angle_deg: float = 0.0,
    scale_y: float = 1.0,
    scale_x: float = 1.0,
    shift_yx: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Build 3x3 inverse homogeneous matrix mapping fixed (y, x) -> moving (y, x)."""
    cy, cx = float(center_yx[0]), float(center_yx[1])
    dy, dx = float(shift_yx[0]), float(shift_yx[1])
    theta = np.deg2rad(-float(angle_deg))
    c, s = float(np.cos(theta)), float(np.sin(theta))
    r_inv = np.array([[c, -s], [s, c]], dtype=np.float64)
    sy = max(abs(float(scale_y)), 1e-4)
    sx = max(abs(float(scale_x)), 1e-4)
    a_mat = np.diag([1.0 / sy, 1.0 / sx]) @ r_inv
    c_vec = np.array([cy, cx], dtype=np.float64)
    shift_vec = np.array([dy, dx], dtype=np.float64)
    offset = c_vec - a_mat @ (c_vec + shift_vec)
    m = np.eye(3, dtype=np.float64)
    m[:2, :2] = a_mat
    m[:2, 2] = offset
    return m


def _warp_2d(
    moving: np.ndarray,
    m_inv: np.ndarray,
    output_shape: tuple[int, int],
    *,
    order: int = 1,
) -> np.ndarray:
    return affine_transform(
        np.asarray(moving, dtype=np.float32),
        m_inv[:2, :2],
        offset=m_inv[:2, 2],
        output_shape=output_shape,
        order=order,
        mode='constant',
        cval=0.0,
    )


def _estimate_polar_init(fixed: np.ndarray, moving: np.ndarray, allow_scale: bool) -> list[tuple[float, float]]:
    """Estimate candidate (angle_deg, scale) pairs via log-polar FFT magnitude."""
    from skimage.filters import window
    from skimage.registration import phase_cross_correlation
    from skimage.transform import warp_polar

    h, w = fixed.shape
    f_win = (fixed - fixed.mean()) * window('hann', (h, w))
    m_win = (moving - moving.mean()) * window('hann', (h, w))
    f_mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(f_win))))
    m_mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(m_win))))

    radius = max(16, min(h, w) // 2)
    f_pol = warp_polar(f_mag, radius=radius, output_shape=(360, radius), scaling='log')
    m_pol = warp_polar(m_mag, radius=radius, output_shape=(360, radius), scaling='log')

    # Restrict to mid-band radial frequencies to avoid DC and Nyquist noise
    r0 = max(2, radius // 8)
    r1 = max(r0 + 8, int(radius * 0.85))
    shifts, _, _ = phase_cross_correlation(f_pol[:, r0:r1], m_pol[:, r0:r1], upsample_factor=4, normalization=None)
    d_angle = float(shifts[0])
    d_logr = float(shifts[1])
    klog = radius / np.log(radius)
    est_scale = float(np.exp(d_logr / klog)) if allow_scale else 1.0
    if not (0.5 <= est_scale <= 2.0):
        est_scale = 1.0

    # Test baseline 0 deg plus +/- angle and 180-deg ambiguity from FFT symmetry
    raw_angles = [0.0, d_angle, -d_angle, d_angle + 180.0, -d_angle + 180.0]
    candidates: list[tuple[float, float]] = []
    seen = set()
    for ang in raw_angles:
        wrapped = ((ang + 180.0) % 360.0) - 180.0
        key = (round(wrapped, 1), round(est_scale, 3))
        if key not in seen:
            seen.add(key)
            candidates.append((wrapped, est_scale if wrapped != 0.0 else 1.0))
            if allow_scale and wrapped == 0.0 and abs(est_scale - 1.0) > 0.01:
                candidates.append((0.0, est_scale))
    return candidates


def estimate_registration(
    fixed: np.ndarray,
    moving: np.ndarray,
    mode: str = 'translation',
    *,
    upsample_factor: int = 10,
) -> dict:
    """Estimate a 2D transform aligning ``moving`` onto ``fixed``.

    Returns a dictionary containing:
    - ``mode``: transform model name
    - ``matrix``: 3x3 inverse homogeneous matrix mapping fixed (y, x) -> moving (y, x)
    - ``shift_yx``: ``(dy, dx)`` in pixels
    - ``angle_deg``: estimated rotation in degrees
    - ``scale_yx``: ``(sy, sx)`` scale factors
    - ``ncc_before``, ``ncc_after``: normalized cross-correlation before/after alignment
    """
    from skimage.registration import phase_cross_correlation

    mode_key = mode.strip().lower()
    if mode_key not in ('translation', 'rigid', 'similarity', 'affine'):
        raise ValueError(f'unknown registration mode {mode!r}')

    f_img = np.asarray(fixed, dtype=np.float32)
    m_img = np.asarray(moving, dtype=np.float32)
    if f_img.ndim != 2 or m_img.ndim != 2:
        raise ValueError('estimate_registration requires 2D fixed and moving images')

    out_shape = f_img.shape
    center_yx = ((out_shape[0] - 1) / 2.0, (out_shape[1] - 1) / 2.0)

    # Pad/crop moving to fixed shape only for initial NCC / phase correlation if shapes differ
    m_same = _warp_2d(m_img, np.eye(3, dtype=np.float64), out_shape, order=1)
    ncc_before = _ncc(f_img, m_same)

    if mode_key == 'translation':
        shift, _, _ = phase_cross_correlation(
            f_img, m_same, upsample_factor=max(1, int(upsample_factor)), normalization=None
        )
        dy, dx = float(shift[0]), float(shift[1])
        m_inv = _build_inv_matrix(center_yx, 0.0, 1.0, 1.0, (dy, dx))
        warped = _warp_2d(m_img, m_inv, out_shape, order=1)
        return {
            'mode': mode_key,
            'matrix': m_inv,
            'shift_yx': (dy, dx),
            'angle_deg': 0.0,
            'scale_yx': (1.0, 1.0),
            'ncc_before': ncc_before,
            'ncc_after': _ncc(f_img, warped),
        }

    allow_scale = mode_key in ('similarity', 'affine')
    # Downsample for fast optimization if image is large
    max_dim = max(out_shape)
    ds = max(1, int(np.ceil(max_dim / 256)))
    if ds > 1:
        f_opt = gaussian_filter(f_img, sigma=0.5 * ds)[::ds, ::ds]
        m_opt = gaussian_filter(m_img, sigma=0.5 * ds)[::ds, ::ds]
        m_opt_same = _warp_2d(m_opt, np.eye(3, dtype=np.float64), f_opt.shape, order=1)
    else:
        f_opt = f_img
        m_opt = m_img
        m_opt_same = m_same

    c_opt = ((f_opt.shape[0] - 1) / 2.0, (f_opt.shape[1] - 1) / 2.0)
    candidates = _estimate_polar_init(f_opt, m_opt_same, allow_scale=allow_scale)

    best_score = -2.0
    best_params = (0.0, 1.0, 0.0, 0.0)  # angle_deg, scale, dy_opt, dx_opt
    for ang, sc in candidates:
        m_rot = _build_inv_matrix(c_opt, ang, sc, sc, (0.0, 0.0))
        w_rot = _warp_2d(m_opt, m_rot, f_opt.shape, order=1)
        sh, _, _ = phase_cross_correlation(f_opt, w_rot, upsample_factor=4, normalization=None)
        dy_c, dx_c = float(sh[0]), float(sh[1])
        m_try = _build_inv_matrix(c_opt, ang, sc, sc, (dy_c, dx_c))
        w_try = _warp_2d(m_opt, m_try, f_opt.shape, order=1)
        score = _ncc(f_opt, w_try)
        if score > best_score:
            best_score = score
            best_params = (ang, sc, dy_c, dx_c)

    ang0, sc0, dy0, dx0 = best_params

    # Smooth slightly for cleaner optimization landscape
    f_sm = gaussian_filter(f_opt, sigma=1.0)
    m_sm = gaussian_filter(m_opt, sigma=1.0)

    if mode_key == 'rigid':
        def loss_rigid(x):
            m_t = _build_inv_matrix(c_opt, x[0], 1.0, 1.0, (x[1], x[2]))
            return 1.0 - _ncc(f_sm, _warp_2d(m_sm, m_t, f_opt.shape, order=1))

        res = minimize(loss_rigid, [ang0, dy0, dx0], method='Powell', options={'xtol': 1e-2, 'ftol': 1e-4, 'maxiter': 80})
        ang_f, dy_f, dx_f = float(res.x[0]), float(res.x[1]) * ds, float(res.x[2]) * ds
        m_inv = _build_inv_matrix(center_yx, ang_f, 1.0, 1.0, (dy_f, dx_f))
        scale_yx = (1.0, 1.0)
        shift_yx = (dy_f, dx_f)
        angle_deg = ang_f

    elif mode_key == 'similarity':
        def loss_sim(x):
            if x[1] < 0.25 or x[1] > 4.0:
                return 2.0
            m_t = _build_inv_matrix(c_opt, x[0], x[1], x[1], (x[2], x[3]))
            return 1.0 - _ncc(f_sm, _warp_2d(m_sm, m_t, f_opt.shape, order=1))

        res = minimize(loss_sim, [ang0, sc0, dy0, dx0], method='Powell', options={'xtol': 1e-2, 'ftol': 1e-4, 'maxiter': 100})
        ang_f, sc_f, dy_f, dx_f = float(res.x[0]), float(res.x[1]), float(res.x[2]) * ds, float(res.x[3]) * ds
        m_inv = _build_inv_matrix(center_yx, ang_f, sc_f, sc_f, (dy_f, dx_f))
        scale_yx = (sc_f, sc_f)
        shift_yx = (dy_f, dx_f)
        angle_deg = ang_f

    else:  # affine
        # First refine similarity, then relax to full 6-DOF affine matrix around center
        def loss_sim(x):
            if x[1] < 0.25 or x[1] > 4.0:
                return 2.0
            m_t = _build_inv_matrix(c_opt, x[0], x[1], x[1], (x[2], x[3]))
            return 1.0 - _ncc(f_sm, _warp_2d(m_sm, m_t, f_opt.shape, order=1))

        res_s = minimize(loss_sim, [ang0, sc0, dy0, dx0], method='Powell', options={'xtol': 2e-2, 'ftol': 1e-4, 'maxiter': 60})
        m_init = _build_inv_matrix(c_opt, float(res_s.x[0]), float(res_s.x[1]), float(res_s.x[1]), (float(res_s.x[2]), float(res_s.x[3])))
        a0 = m_init[:2, :2].ravel()
        t0 = m_init[:2, 2]
        p0 = np.array([a0[0], a0[1], a0[2], a0[3], t0[0], t0[1]], dtype=np.float64)

        def loss_aff(p):
            m_t = np.eye(3, dtype=np.float64)
            m_t[:2, :2] = [[p[0], p[1]], [p[2], p[3]]]
            m_t[:2, 2] = [p[4], p[5]]
            det = p[0] * p[3] - p[1] * p[2]
            if det < 0.1 or det > 10.0:
                return 2.0
            return 1.0 - _ncc(f_sm, _warp_2d(m_sm, m_t, f_opt.shape, order=1))

        res_a = minimize(loss_aff, p0, method='Powell', options={'xtol': 1e-3, 'ftol': 1e-4, 'maxiter': 120})
        p = res_a.x
        # Rescale translation from downsampled grid back to full resolution
        m_inv = np.eye(3, dtype=np.float64)
        m_inv[:2, :2] = [[p[0], p[1]], [p[2], p[3]]]
        m_inv[:2, 2] = [p[4] * ds, p[5] * ds]
        # Extract approximate forward shift, angle, scale for reporting
        try:
            m_fwd = np.linalg.inv(m_inv)
            a_fwd = m_fwd[:2, :2]
            sy_est = float(np.hypot(a_fwd[0, 0], a_fwd[1, 0]))
            sx_est = float(np.hypot(a_fwd[0, 1], a_fwd[1, 1]))
            angle_deg = float(np.degrees(np.arctan2(a_fwd[1, 0], a_fwd[0, 0])))
            c_vec = np.array([center_yx[0], center_yx[1], 1.0])
            c_mapped = m_fwd @ c_vec
            shift_yx = (float(c_mapped[0] - center_yx[0]), float(c_mapped[1] - center_yx[1]))
            scale_yx = (sy_est, sx_est)
        except np.linalg.LinAlgError:
            angle_deg = float(res_s.x[0])
            scale_yx = (float(res_s.x[1]), float(res_s.x[1]))
            shift_yx = (float(res_s.x[2]) * ds, float(res_s.x[3]) * ds)

    # Final subpixel translation polish on full-res image for rigid/similarity
    if mode_key in ('rigid', 'similarity'):
        w_full = _warp_2d(m_img, m_inv, out_shape, order=1)
        sh_f, _, _ = phase_cross_correlation(
            f_img, w_full, upsample_factor=max(1, int(upsample_factor)), normalization=None
        )
        if np.hypot(sh_f[0], sh_f[1]) < 3.0:
            new_shift = (shift_yx[0] + float(sh_f[0]), shift_yx[1] + float(sh_f[1]))
            m_cand = _build_inv_matrix(center_yx, angle_deg, scale_yx[0], scale_yx[1], new_shift)
            if _ncc(f_img, _warp_2d(m_img, m_cand, out_shape, order=1)) >= _ncc(f_img, w_full):
                m_inv = m_cand
                shift_yx = new_shift

    warped = _warp_2d(m_img, m_inv, out_shape, order=1)
    return {
        'mode': mode_key,
        'matrix': m_inv,
        'shift_yx': shift_yx,
        'angle_deg': angle_deg,
        'scale_yx': scale_yx,
        'ncc_before': ncc_before,
        'ncc_after': _ncc(f_img, warped),
    }


def apply_registration(
    data: np.ndarray,
    reg: dict,
    output_shape: tuple[int, int] | None = None,
    *,
    order: int = 1,
    progress=None,
) -> np.ndarray:
    """Apply a 2D registration transform to a 2D image or plane-by-plane across an N-D stack."""
    arr = np.asarray(data)
    m_inv = np.asarray(reg['matrix'], dtype=np.float64)
    out_hw = tuple(output_shape) if output_shape is not None else tuple(arr.shape[-2:])
    out_dtype = arr.dtype
    is_int = np.issubdtype(out_dtype, np.integer)
    info = np.iinfo(out_dtype) if is_int else None

    def _cast(plane_f: np.ndarray) -> np.ndarray:
        if is_int:
            return np.clip(np.rint(plane_f), info.min, info.max).astype(out_dtype)
        return plane_f.astype(out_dtype)

    if arr.ndim == 2:
        warped = _warp_2d(arr, m_inv, out_hw, order=order)
        if progress is not None:
            progress(1, 1)
        return _cast(warped)

    lead_shape = arr.shape[:-2]
    out = np.empty(lead_shape + out_hw, dtype=out_dtype)
    indices = list(np.ndindex(*lead_shape))
    total = len(indices)
    for i, idx in enumerate(indices):
        warped = _warp_2d(arr[idx], m_inv, out_hw, order=order)
        out[idx] = _cast(warped)
        if progress is not None and progress(i + 1, total) is False:
            return None
    return out


# ------------------------------------------------------------------ UI


def _reference_plane(viewer, image: Image, ref_mode: str) -> np.ndarray:
    if image.ndim <= 2 or ref_mode == 'current':
        return roi_mod.current_plane(viewer, image)
    arr = np.asarray(image.data)
    if image.rgb:
        arr = arr[..., :3].mean(axis=-1)
    axes_to_proj = tuple(range(arr.ndim - 2))
    if ref_mode == 'max':
        return np.asarray(arr.max(axis=axes_to_proj))
    return np.asarray(arr.mean(axis=axes_to_proj))


def _all_image_choices(tiki) -> list[tuple[str, object, Image]]:
    choices = []
    for v in tiki.windows.viewers:
        for ly in v.layers:
            if isinstance(ly, Image) and ly.name not in roi_mod.PREVIEW_NAMES:
                label = f'{v.title} — {ly.name}' if ly.name != v.title else v.title
                choices.append((label, v, ly))
    return choices


def registration_dialog(tiki):
    """Process > Registration…: align a Moving image/channel to a Fixed reference."""
    from .app import TikiError

    choices = _all_image_choices(tiki)
    if len(choices) < 2:
        raise TikiError('Registration needs at least two open images or split channels')

    active_v, active_img = tiki.windows.active_image()
    dlg = QDialog(tiki)
    style.apply(dlg)
    dlg.setWindowTitle('Registration (Window / Chromatic Alignment)')
    form = QFormLayout(dlg)

    fixed_box = QComboBox()
    moving_box = QComboBox()
    for label, v, ly in choices:
        fixed_box.addItem(label, (v, ly))
        moving_box.addItem(label, (v, ly))

    # Default Fixed to active image, Moving to a different layer/window
    fixed_idx = 0
    for i, (_, v, ly) in enumerate(choices):
        if v is active_v and ly is active_img:
            fixed_idx = i
            break
    fixed_box.setCurrentIndex(fixed_idx)
    moving_box.setCurrentIndex((fixed_idx + 1) % len(choices))

    mode_box = QComboBox()
    for key, label in REGISTRATION_MODES:
        mode_box.addItem(label, key)

    ref_box = QComboBox()
    for key, label in REF_PROJECTIONS:
        ref_box.addItem(label, key)

    interp_box = QComboBox()
    for order, label in INTERP_ORDERS:
        interp_box.addItem(label, order)

    add_to_fixed = QCheckBox('Add aligned layer to Fixed window (overlay)', checked=True)
    log_results = QCheckBox('Log shift / rotation / NCC to Results table', checked=True)

    form.addRow('Fixed (reference):', fixed_box)
    form.addRow('Moving (to align):', moving_box)
    form.addRow('Transform:', mode_box)
    form.addRow('Stack reference:', ref_box)
    form.addRow('Interpolation:', interp_box)
    form.addRow(add_to_fixed)
    form.addRow(log_results)
    hint = QLabel('Works across open windows or between split channels in the same window.')
    hint.setWordWrap(True)
    form.addRow(hint)

    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    form.addRow(buttons)

    if dlg.exec_() != QDialog.Accepted:
        return None

    fixed_v, fixed_img = fixed_box.currentData()
    moving_v, moving_img = moving_box.currentData()
    if fixed_v is moving_v and fixed_img is moving_img:
        raise TikiError('Fixed and Moving images must be different')

    mode_key = mode_box.currentData()
    ref_mode = ref_box.currentData()
    order = int(interp_box.currentData())

    fixed_plane = _reference_plane(fixed_v, fixed_img, ref_mode)
    moving_plane = _reference_plane(moving_v, moving_img, ref_mode)
    moving_data = np.asarray(moving_img.data)
    if moving_img.rgb:
        moving_data = moving_data[..., :3].mean(axis=-1)

    total_planes = 1 if moving_data.ndim == 2 else int(np.prod(moving_data.shape[:-2]))

    def _run_reg(tick):
        tick.set_label(f'Estimating {mode_key} transform…') if hasattr(tick, 'set_label') else None
        reg = estimate_registration(fixed_plane, moving_plane, mode=mode_key)
        tick.set_label('Warping image…') if hasattr(tick, 'set_label') else None
        aligned = apply_registration(moving_data, reg, output_shape=fixed_plane.shape, order=order, progress=tick)
        if aligned is None:
            return None
        return reg, aligned

    res, cancelled = tiki.run_task('Registration', total_planes, _run_reg)
    if cancelled or res is None:
        tiki.status('Registration cancelled')
        return None

    reg, aligned = res
    dy, dx = reg['shift_yx']
    ang = reg['angle_deg']
    sy, sx = reg['scale_yx']
    name = f'{moving_img.name} (aligned)'

    if add_to_fixed.isChecked():
        info = axes_mod.fit(axes_mod.get(moving_img), aligned.shape)
        # Align spatial scale to fixed image when adding into fixed window
        kw = dict(
            name=name,
            metadata={'axes': info.to_dict()},
            colormap=moving_img.colormap,
            blending='additive' if fixed_img.blending == 'additive' or moving_img.blending == 'additive' else 'translucent',
            **axes_mod.geometry(fixed_img, ndim=aligned.ndim),
        )
        layer = Image(aligned, **kw)
        fixed_v.add_layer(layer)
        tiki.reapply_tool(fixed_v)
        tiki.push_undo_layer(name, fixed_v, layer)
        tiki.windows.activate(fixed_v)
        out_obj = layer
    else:
        info = axes_mod.fit(axes_mod.get(moving_img), aligned.shape)
        out_obj = tiki.open_data(
            aligned,
            name,
            axes=info,
            colormap=moving_img.colormap,
            contrast_limits=ops.saturated_limits(aligned if aligned.ndim == 2 else aligned[(0,) * (aligned.ndim - 2)]),
        )

    if log_results.isChecked():
        tiki.results.add_row(
            {
                'Fixed': fixed_img.name,
                'Moving': moving_img.name,
                'Mode': mode_key,
                'Shift_Y (px)': dy,
                'Shift_X (px)': dx,
                'Angle (°)': ang,
                'Scale_Y': sy,
                'Scale_X': sx,
                'NCC_before': reg['ncc_before'],
                'NCC_after': reg['ncc_after'],
            }
        )
        tiki.show_results()

    tiki.status(
        f'Registered ({mode_key}): dy={dy:+.2f} px, dx={dx:+.2f} px, '
        f'angle={ang:+.2f}°, NCC {reg["ncc_before"]:.3f} → {reg["ncc_after"]:.3f}'
    )
    return out_obj
