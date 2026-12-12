"""Critical-point ties and cubic refinement on the original grid."""

from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import root

from freegsnke import critical


@pytest.mark.parametrize("rx,zx", [(8.5, 0.0), (8.0, 0.5), (8.5, 0.5)])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_equal_grid_minima_keep_one_xpoint(rx, zx, sign):
    r, z = np.meshgrid(np.arange(17.0), np.arange(17.0) - 8, indexing="ij")
    psi = sign * ((r - rx) ** 2 - (z - zx) ** 2)

    op, xp = critical.scan_for_crit(r, z, psi)

    assert op.shape == (0, 3)
    assert xp.shape == (1, 3)
    np.testing.assert_allclose(xp[0], [rx, zx, 0.0], atol=1e-12, rtol=0)


@pytest.mark.parametrize("scale,offset", [(1.0, 0.0), (-1.0, 0.0), (2.0, 7.0)])
def test_cubic_field_has_exact_refined_critical_points(scale, offset):
    r, z = np.meshgrid(np.linspace(0.3, 1.4, 33), np.linspace(-1, 1, 49), indexing="ij")
    rx, a = 0.873, 0.37
    psi = scale * ((r - rx) ** 2 + z**3 / 3 - a * a * z) + offset

    op, xp = critical.fastcrit(r, z, psi, None)

    assert op.shape == xp.shape == (1, 3)
    np.testing.assert_allclose(
        op[0], [rx, a, offset - scale * 2 * a**3 / 3], atol=1e-11, rtol=0
    )
    np.testing.assert_allclose(
        xp[0], [rx, -a, offset + scale * 2 * a**3 / 3], atol=1e-11, rtol=0
    )


@pytest.mark.parametrize("rx", [0.32, 1.38])
def test_patch_is_shifted_inside_domain_near_radial_edges(rx):
    r, z = np.meshgrid(np.linspace(0.3, 1.4, 33), np.linspace(-1, 1, 49), indexing="ij")
    a = 0.37
    psi = (r - rx) ** 2 + z**3 / 3 - a * a * z
    i = int(np.argmin(abs(r[:, 0] - rx)))
    j = int(np.argmin(abs(z[0, :] + a)))
    seed = np.array([[rx + 0.001, -a + 0.001, 0.0, i, j]])

    op, xp = critical._refine_critical_patches(r, z, psi, np.empty((0, 5)), seed)

    assert op.shape == (0, 3)
    np.testing.assert_allclose(xp, [[rx, -a, 2 * a**3 / 3]], atol=1e-11, rtol=0)


def test_empty_candidates_and_small_grids_keep_return_shapes():
    r, z = np.meshgrid(np.arange(5.0), np.arange(5.0), indexing="ij")
    empty = np.empty((0, 5))
    op, xp = critical._refine_critical_patches(r, z, r - z, empty, empty)
    assert op.shape == xp.shape == (0, 3)
    psi = (r - 2) ** 2 - (z - 2) ** 2
    seeds = critical._scan_critical_seeds(r, z, psi)
    op, xp = critical._refine_critical_patches(r, z, psi, *seeds)
    np.testing.assert_array_equal(xp, [[2.0, 2.0, 0.0]])


@pytest.fixture()
def captured_switch():
    path = Path(__file__).parent / "data/critical_patch_switch.npz"
    with np.load(path) as data:
        r, z = np.meshgrid(data["r"], data["z"], indexing="ij")
        return r, z, data["left"], data["right"]


def test_captured_seed_switch_has_small_position_and_flux_jumps(captured_switch):
    r, z, left, right = captured_switch
    target = np.array([0.924, 1.136])
    points = []
    indices = []
    assert np.linalg.norm(right - left) / np.linalg.norm(left) < 1e-14
    for psi in [left, right]:
        _, seeds = critical._scan_critical_seeds(r, z, psi)
        indices.append(
            seeds[np.argmin(np.linalg.norm(seeds[:, :2] - target, axis=1)), 3:].astype(
                int
            )
        )
        _, xp = critical.fastcrit(r, z, psi, None)
        points.append(xp[np.argmin(np.linalg.norm(xp[:, :2] - target, axis=1))])
    np.testing.assert_array_equal(indices, [[28, 49], [29, 49]])
    # Original quadratic windows jump by 1.82 mm and 1.48e-5 Wb/(2 pi).
    assert np.linalg.norm(points[1][:2] - points[0][:2]) < 3e-6
    assert abs(points[1][2] - points[0][2]) < 1e-8


@pytest.mark.parametrize("side", [2, 3], ids=["left", "right"])
@pytest.mark.parametrize("kind", [0, 1], ids=["axis", "xpoint"])
def test_patch_matches_independent_scipy_spline(captured_switch, side, kind):
    r, z = captured_switch[:2]
    psi = captured_switch[side]
    target = np.array([0.995, 0.011]) if kind == 0 else np.array([0.924, 1.136])
    seeds = critical._scan_critical_seeds(r, z, psi)
    seed = seeds[kind][np.argmin(np.linalg.norm(seeds[kind][:, :2] - target, axis=1))]
    lo = np.clip(seed[3:].astype(int) - 3, 0, np.array(r.shape) - 7)
    i, j = lo
    spline = RectBivariateSpline(
        r[i : i + 7, 0], z[0, j : j + 7], psi[i : i + 7, j : j + 7]
    )
    gradient = lambda x: np.array([spline.ev(*x, dx=1), spline.ev(*x, dy=1)])
    solved = root(gradient, seed[:2], tol=1e-11)
    assert np.linalg.norm(gradient(solved.x)) < 1e-11
    refined = critical._refine_critical_patches(r, z, psi, *seeds)[kind]
    actual = refined[np.argmin(np.linalg.norm(refined[:, :2] - target, axis=1))]
    np.testing.assert_allclose(actual[:2], solved.x, atol=1e-10, rtol=0)
    assert actual[2] == pytest.approx(float(spline.ev(*solved.x)), rel=0, abs=1e-12)
