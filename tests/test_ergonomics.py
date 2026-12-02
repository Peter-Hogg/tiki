"""Tests for Everyday ImageJ / Workflow Ergonomics features:
1. Synchronize Windows + Tile / Cascade
2. ROI Manager Boolean Ops (OR / AND / XOR) & Multi-Measure
3. 3-Point Angle Tool & 3D Surface Plot
4. Window-to-Window / Chromatic Registration
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import affine_transform, gaussian_filter, shift as nd_shift

from tiki import ops, publish, registration, roi, rois
from tiki.app import Tiki, TikiError


@pytest.fixture
def tiki(qtbot):
    t = Tiki()
    t.windows.shown_controls = []
    t.windows.show_layer_controls = lambda v, visible=True: t.windows.shown_controls.append(v)
    t.set_tool('rectangle')
    qtbot.addWidget(t)
    t.show()
    yield t
    t.windows.close_all()


def _rect_roi(name: str, y0: float, y1: float, x0: float, x1: float) -> rois.Roi:
    pts = np.array([[y0, x0], [y0, x1], [y1, x1], [y1, x0]], dtype=float)
    return rois.Roi(name, 'rectangle', pts)


# ---------------------------------------------- 1. Synchronize Windows / Tile


def test_tile_and_cascade_windows(tiki):
    with pytest.raises(TikiError):
        tiki.tile_windows()
    with pytest.raises(TikiError):
        tiki.cascade_windows()

    v1 = tiki.open_data(np.zeros((32, 32), np.uint8), 'a.tif')
    v2 = tiki.open_data(np.zeros((32, 32), np.uint8), 'b.tif')
    v3 = tiki.open_data(np.zeros((32, 32), np.uint8), 'c.tif')

    assert tiki.tile_windows() == 3
    g1 = v1.window._qt_window.geometry()
    g2 = v2.window._qt_window.geometry()
    assert (g1.x(), g1.y()) != (g2.x(), g2.y())

    assert tiki.cascade_windows() == 3
    c1 = v1.window._qt_window.geometry()
    c2 = v2.window._qt_window.geometry()
    assert c2.x() >= c1.x() and c2.y() >= c1.y()
    assert v3 in tiki.windows.viewers


def test_synchronize_windows_camera_and_slices(tiki):
    s1 = np.arange(10 * 32 * 32, dtype=np.uint16).reshape(10, 32, 32)
    s2 = np.arange(6 * 32 * 32, dtype=np.uint16).reshape(6, 32, 32)
    v1 = tiki.open_data(s1, 'stack1.tif')
    v2 = tiki.open_data(s2, 'stack2.tif')

    sync_dlg = tiki.show_sync_windows()
    sync_dlg.synchronize_all()
    assert len(sync_dlg._synced_viewers) == 2

    # Camera zoom & center sync
    v1.camera.zoom = 2.5
    v1.camera.center = (0.0, 12.0, 18.0)
    assert np.isclose(v2.camera.zoom, 2.5)
    assert np.allclose(v2.camera.center[-2:], (12.0, 18.0))

    # Slice step sync (clamped to v2's range 0..5)
    v1.dims.current_step = (4, 0, 0)
    assert v2.dims.current_step[0] == 4

    v1.dims.current_step = (9, 0, 0)
    assert v2.dims.current_step[0] == 5

    # Unsynchronize stops propagation
    sync_dlg.unsynchronize_all()
    v1.dims.current_step = (1, 0, 0)
    assert v2.dims.current_step[0] == 5
    sync_dlg.close()


# ----------------------------------------- 2. ROI Manager Boolean & Multi-Measure


def test_combine_rois_pure():
    shape = (64, 64)
    r1 = _rect_roi('R1', 10, 30, 10, 30)  # 20x20 = 400 px
    r2 = _rect_roi('R2', 20, 40, 20, 40)  # overlaps 10x10 = 100 px

    res_or = rois.combine_rois([r1, r2], 'or', shape, tolerance=0.0)
    assert len(res_or) == 1
    assert abs(int(res_or[0].mask(shape).sum()) - 700) <= 5

    res_and = rois.combine_rois([r1, r2], 'and', shape, tolerance=0.0)
    assert len(res_and) == 1
    assert abs(int(res_and[0].mask(shape).sum()) - 100) <= 5

    res_xor = rois.combine_rois([r1, r2], 'xor', shape, tolerance=0.0)
    assert len(res_xor) == 2  # two disconnected L-shaped corners
    total_xor = sum(int(r.mask(shape).sum()) for r in res_xor)
    assert abs(total_xor - 600) <= 10

    # Disjoint ROIs: AND -> empty, OR -> 2 components
    r3 = _rect_roi('R3', 45, 55, 45, 55)
    assert rois.combine_rois([r1, r3], 'and', shape) == []
    assert len(rois.combine_rois([r1, r3], 'or', shape)) == 2


def test_roi_manager_boolean_and_multi_measure(tiki):
    stack = np.zeros((4, 64, 64), dtype=np.float32)
    for t in range(4):
        stack[t, 10:30, 10:30] = 10.0 * (t + 1)
        stack[t, 20:40, 20:40] += 5.0 * (t + 1)
    tiki.open_data(stack, 'stack.tif')

    mgr = tiki.show_roi_manager()
    mgr.add([_rect_roi('R1', 10, 30, 10, 30), _rect_roi('R2', 20, 40, 20, 40)])

    # Boolean AND in manager
    added = mgr.combine('and')
    assert len(added) == 1
    assert len(mgr.rois) == 3

    # Multi-measure selected/all ROIs across all 4 slices
    tiki.results.clear()
    mgr.list.clearSelection()
    mgr.multi_measure()
    # 3 ROIs x 4 slices = 12 rows
    assert len(tiki.results.rows) == 12
    # Check slice 4 on the AND overlap region (value = 10*4 + 5*4 = 60)
    and_rows = [r for r in tiki.results.rows if r['ROI'] == added[0].name]
    assert len(and_rows) == 4
    assert np.isclose(and_rows[0]['Mean'], 15.0, atol=1.0)
    assert np.isclose(and_rows[3]['Mean'], 60.0, atol=1.0)


# ----------------------------------------- 3. Angle Tool & 3D Surface Plot


def test_measure_angle_pure():
    # 90 degrees
    assert np.isclose(ops.measure_angle([[0, 10], [0, 0], [10, 0]]), 90.0)
    # 45 degrees
    assert np.isclose(ops.measure_angle([[0, 10], [0, 0], [10, 10]]), 45.0)
    # 180 degrees (collinear)
    assert np.isclose(ops.measure_angle([[0, -10], [0, 0], [0, 10]]), 180.0)
    # Anisotropic scale: (dy=1, dx=0) with sy=2, (dy=1, dx=2) with sx=1 -> v1=(2,0), v2=(2,2) -> 45 deg
    assert np.isclose(ops.measure_angle([[1, 0], [0, 0], [1, 2]], scale=(2.0, 1.0)), 45.0)
    # Zero-length arm -> nan
    assert np.isnan(ops.measure_angle([[0, 0], [0, 0], [10, 0]]))


def test_angle_tool_and_measure_gui(tiki):
    img = np.zeros((64, 64), dtype=np.uint8)
    v = tiki.open_data(img, 'angle_test.tif')
    tiki.set_tool('angle')

    assert tiki.angle_click(v, 10.0, 30.0) is None
    assert tiki.angle_click(v, 10.0, 10.0) is None
    deg = tiki.angle_click(v, 30.0, 10.0)
    assert np.isclose(deg, 90.0)

    tiki.results.clear()
    tiki.measure()
    assert len(tiki.results.rows) == 1
    assert np.isclose(tiki.results.rows[0]['Angle'], 90.0)
    assert np.isclose(tiki.results.rows[0]['Length'], 40.0)


def test_surface_plot_mesh_and_gui(tiki):
    yy, xx = np.mgrid[0:64, 0:64]
    plane = np.exp(-((yy - 32) ** 2 + (xx - 32) ** 2) / 100.0).astype(np.float32)
    verts, faces, vals = ops.surface_plot_mesh(plane, z_scale=1.5, downsample=2, smooth_sigma=0.5)
    assert verts.shape == (32 * 32, 3)
    assert faces.shape == (31 * 31 * 2, 3)
    assert vals.shape == (32 * 32,)
    assert verts[:, 0].max() > 0

    tiki.open_data(plane, 'gauss.tif')
    sv = publish.create_surface_plot(tiki, z_scale=1.0, downsample=2)
    assert sv.dims.ndisplay == 3
    assert len(sv.layers) == 1
    assert sv.layers[0].__class__.__name__ == 'Surface'


# ----------------------------------------- 4. Window / Chromatic Registration


def _synthetic_texture(size: int = 128, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), dtype=np.float32)
    for _ in range(25):
        y = rng.integers(24, size - 24)
        x = rng.integers(24, size - 24)
        amp = rng.uniform(0.5, 1.5)
        img[y, x] += amp * 50.0
    img = gaussian_filter(img, sigma=2.5)
    # Add asymmetric structure so rotation is unambiguous
    img[30:42, 35:80] += 0.8
    img[42:75, 35:46] += 0.6
    return gaussian_filter(img, sigma=1.2)


def test_registration_translation_subpixel():
    fixed = _synthetic_texture(128)
    # Create moving shifted by (-4.5, +3.25) so aligning moving->fixed requires (+4.5, -3.25)
    moving = nd_shift(fixed, (-4.5, 3.25), order=3, mode='constant', cval=0.0)
    reg = registration.estimate_registration(fixed, moving, mode='translation', upsample_factor=20)
    dy, dx = reg['shift_yx']
    assert abs(dy - 4.5) < 0.15
    assert abs(dx - (-3.25)) < 0.15
    assert reg['ncc_after'] > 0.99
    assert reg['ncc_after'] > reg['ncc_before']

    aligned = registration.apply_registration(moving, reg, output_shape=fixed.shape, order=3)
    assert aligned.shape == fixed.shape
    assert aligned.dtype == moving.dtype


def test_registration_rigid_rotation_and_shift():
    fixed = _synthetic_texture(128)
    center = ((fixed.shape[0] - 1) / 2.0, (fixed.shape[1] - 1) / 2.0)
    # Warp fixed -> moving using true inverse for (+12 deg, shift=(+5, -4))
    # If moving is generated by applying inverse of (-12 deg, shift=(-5, +4)),
    # then registering moving -> fixed should recover (+12 deg, shift=(+5, -4)).
    m_make = registration._build_inv_matrix(center, angle_deg=-12.0, shift_yx=(-5.0, 4.0))
    moving = affine_transform(fixed, m_make[:2, :2], offset=m_make[:2, 2], output_shape=fixed.shape, order=3)

    reg = registration.estimate_registration(fixed, moving, mode='rigid')
    assert reg['ncc_after'] > 0.97
    assert reg['ncc_after'] > reg['ncc_before'] + 0.2
    assert abs(reg['angle_deg'] - 12.0) < 1.0


def test_registration_similarity_and_affine_and_stack():
    fixed = _synthetic_texture(128)
    center = ((fixed.shape[0] - 1) / 2.0, (fixed.shape[1] - 1) / 2.0)
    m_make = registration._build_inv_matrix(center, angle_deg=-8.0, scale_y=0.94, scale_x=0.94, shift_yx=(3.0, -4.0))
    moving = affine_transform(fixed, m_make[:2, :2], offset=m_make[:2, 2], output_shape=fixed.shape, order=3)

    reg_sim = registration.estimate_registration(fixed, moving, mode='similarity')
    assert reg_sim['ncc_after'] > 0.96

    reg_aff = registration.estimate_registration(fixed, moving, mode='affine')
    assert reg_aff['ncc_after'] > 0.96

    # Stack application preserves shape and integer dtype
    stack = np.stack([moving, moving * 0.5, moving * 0.8], axis=0)
    stack_u16 = np.clip(stack * 1000, 0, 65535).astype(np.uint16)
    aligned_stack = registration.apply_registration(stack_u16, reg_sim, output_shape=fixed.shape)
    assert aligned_stack.shape == (3, 128, 128)
    assert aligned_stack.dtype == np.uint16
