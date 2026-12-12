"""
Copyright 2020-2021 Ben Dudson, University of York. Email: benjamin.dudson@york.ac.uk
Copyright 2026 Nicola C. Amorisco

Derived from FreeGS through FreeGS4E.

SPDX-License-Identifier: LGPL-3.0-or-later

This file is part of FreeGSNKE.

FreeGSNKE is free software: you can redistribute it and/or modify
it under the terms of the GNU Lesser General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

FreeGSNKE is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Lesser General Public License for more details.

You should have received a copy of the GNU Lesser General Public License
along with FreeGSNKE.  If not, see <http://www.gnu.org/licenses/>.
"""

import numpy as np
import pytest

from freegsnke import critical


def test_one_opoint():
    nx = 65
    ny = 65

    r1d = np.linspace(1.0, 2.0, nx)
    z1d = np.linspace(-1.0, 1.0, nx)
    r2d, z2d = np.meshgrid(r1d, z1d, indexing="ij")

    r0 = 1.5
    z0 = 0.0

    # This has one O-point at (r0,z0) and no x-points
    def psi_func(R, Z):
        return np.exp(-((R - r0) ** 2 + (Z - z0) ** 2) / 0.3**2)

    opoints, xpoints = critical.find_critical(r2d, z2d, psi_func(r2d, z2d))

    assert len(xpoints) == 0
    assert len(opoints) == 1
    assert np.isclose(opoints[0][0], r0, atol=1.0 / nx)
    assert np.isclose(opoints[0][1], z0, atol=1.0 / ny)


def test_one_xpoint():
    nx = 65
    ny = 65

    r1d = np.linspace(1.0, 2.0, nx)
    z1d = np.linspace(-1.0, 1.0, nx)
    r2d, z2d = np.meshgrid(r1d, z1d, indexing="ij")

    r0 = 1.5
    z0 = 0.0

    # This has one X-point at (r0,z0) and no O-points
    def psi_func(R, Z):
        return (R - r0) ** 2 - (Z - z0) ** 2

    # Low-level scanning remains meaningful for vacuum fields without an axis.
    opoints, xpoints = critical.scan_for_crit(r2d, z2d, psi_func(r2d, z2d))
    assert len(opoints) == 0
    assert len(xpoints) == 1
    assert np.isclose(xpoints[0][0], r0, atol=1.0 / nx)
    assert np.isclose(xpoints[0][1], z0, atol=1.0 / ny)

    # The equilibrium-oriented wrapper requires an O-point to order and filter
    # candidate X-points relative to the magnetic axis.
    with pytest.raises(ValueError, match="No opoints found"):
        critical.find_critical(r2d, z2d, psi_func(r2d, z2d))


def test_doublet():
    nx = 65
    ny = 65

    r1d = np.linspace(1.0, 2.0, nx)
    z1d = np.linspace(-1.0, 1.0, nx)
    r2d, z2d = np.meshgrid(r1d, z1d, indexing="ij")

    r0 = 1.5
    z0 = 0.1

    # This has two O-points, and one x-point at (r0, z0)
    def psi_func(R, Z):
        return np.exp(-((R - r0) ** 2 + (Z - z0 - 0.3) ** 2) / 0.3**2) + np.exp(
            -((R - r0) ** 2 + (Z - z0 + 0.3) ** 2) / 0.3**2
        )

    opoints, xpoints = critical.find_critical(r2d, z2d, psi_func(r2d, z2d))

    assert len(xpoints) == 1
    assert len(opoints) == 2
    assert np.isclose(xpoints[0][0], r0, atol=1.0 / nx)
    assert np.isclose(xpoints[0][1], z0, atol=1.0 / ny)


def test_mask_zero_psi_bndry():
    nx = 65
    ny = 65

    r1d = np.linspace(1.0, 2.0, nx)
    z1d = np.linspace(-1.0, 1.0, nx)
    r2d, z2d = np.meshgrid(r1d, z1d, indexing="ij")

    r0 = 1.5
    z0 = 0.0

    # This has one O-point at (r0,z0) and no x-points
    # Range from around -0.5 to +0.5
    def psi_func(R, Z):
        return np.exp(-((R - r0) ** 2 + (Z - z0) ** 2) / 0.3**2) - 0.5

    psi = psi_func(r2d, z2d)

    opoints, xpoints = critical.find_critical(r2d, z2d, psi)

    assert len(xpoints) == 0
    assert len(opoints) == 1
    assert np.isclose(opoints[0][0], r0, atol=1.0 / nx)
    assert np.isclose(opoints[0][1], z0, atol=1.0 / ny)

    mask = critical.core_mask(r2d, z2d, psi, opoints, xpoints, psi_bndry=0.0)
    inside_mask = critical.inside_mask(r2d, z2d, psi, opoints, xpoints, psi_bndry=0.0)
    inside_mask_without_guard = critical.inside_mask(
        r2d, z2d, psi, opoints, xpoints, psi_bndry=0.0, use_geom=False
    )

    # Some of the mask must equal 1, some 0
    assert np.any(np.equal(mask, 1))
    assert np.any(np.equal(mask, 0))
    assert np.array_equal(inside_mask, inside_mask_without_guard)


def test_inside_mask_single_xpoint_does_not_apply_double_null_guard():
    nx = 21
    ny = 41

    r1d = np.linspace(0.5, 1.5, nx)
    z1d = np.linspace(-1.0, 1.0, ny)
    r2d, z2d = np.meshgrid(r1d, z1d, indexing="ij")

    psi = (r2d - 1.0) ** 2 + z2d**2
    opoints = np.array([[1.0, 0.0, 0.0]])
    xpoints = np.array([[1.0, -0.8, 0.64]])

    mask = critical.inside_mask(r2d, z2d, psi, opoints, xpoints)

    assert mask.shape == psi.shape
    assert mask.dtype == bool
    assert np.any(mask)


def test_geom_inside_mask_with_horizontally_aligned_xpoint():
    r1d = np.linspace(0.5, 1.5, 21)
    z1d = np.linspace(-1.0, 1.0, 41)
    r2d, z2d = np.meshgrid(r1d, z1d, indexing="ij")
    opoints = np.array([[1.5, 0.0, 1.0]])
    xpoints = np.array([[1.0, 0.0, 0.0]])

    mask = critical.geom_inside_mask(r2d, z2d, opoints, xpoints)

    assert np.array_equal(mask, r2d > 1.0)


@pytest.mark.parametrize("core_sign", [-1, 1])
def test_subgrid_xpoint_motion_preserves_current_source(core_sign):
    r = np.linspace(0.3, 1.3, 17)
    z = np.linspace(-1.2, 1.2, 25)
    R, Z = np.meshgrid(r, z, indexing="ij")
    midpoint = 0.5 * (r[8] + r[9])
    a = 0.7
    sources = []
    for shift in [-1e-10, 1e-10]:
        rx = midpoint + shift
        psi = (R - rx) ** 2 + (Z**2 - a**2) ** 2
        opoint = np.array([[rx, core_sign * a, 0.0]])
        xpoint = np.array([[rx, 0.0, a**4]])
        mask = critical.inside_mask(R, Z, psi, opoint, xpoint)
        iz = int(np.argmin(abs(z - core_sign * 0.1)))
        # Both cells are inside the core, on opposite edges of the moving box.
        assert mask[7, iz] and mask[10, iz]
        # Restoring the box must not include the private-flux lobe.
        assert not np.any(mask[:, core_sign * z < -0.05])
        sources.append(mask * np.clip(1 - psi / a**4, 0, None))
    assert np.max(abs(sources[1] - sources[0])) < 1e-8


@pytest.mark.parametrize("excluded_value", [1.0, 2.0])
def test_xpoint_restoration_respects_the_limiter_mask(excluded_value):
    r = np.linspace(0.3, 1.3, 17)
    z = np.linspace(-1.2, 0.8, 21)
    R, Z = np.meshgrid(r, z, indexing="ij")
    rx = 0.5 * (r[8] + r[9])
    a = 0.7
    psi = (R - rx) ** 2 + (Z**2 - a**2) ** 2
    excluded = np.zeros_like(psi)
    iz = int(np.argmin(abs(z + 0.1)))
    # One cell inside the temporary box, one elsewhere in the core.
    excluded[7, iz] = excluded[8, 5] = excluded_value
    original_excluded = excluded.copy()
    mask = critical.inside_mask(
        R,
        Z,
        psi,
        np.array([[rx, -a, 0.0]]),
        np.array([[rx, 0.0, a**4]]),
        mask_outside_limiter=excluded,
    )
    assert not np.any(mask[excluded > 0])
    assert np.any(mask)
    assert mask.dtype == bool
    np.testing.assert_array_equal(excluded, original_excluded)
