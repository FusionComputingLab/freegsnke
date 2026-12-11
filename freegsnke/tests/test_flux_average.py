"""
Tests of flux-surface averages (``Equilibrium.flux_averaged_function``).

Copyright 2025 UKAEA, UKRI-STFC, and The Authors, as per the COPYRIGHT and README files.

This file is part of FreeGSNKE.

FreeGSNKE is free software: you can redistribute it and/or modify
it under the terms of the GNU Lesser General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

FreeGSNKE is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU Lesser General Public License for more details.

You should have received a copy of the GNU Lesser General Public License
along with FreeGSNKE. If not, see <http://www.gnu.org/licenses/>.
"""

import pickle
from pathlib import Path

import numpy as np
import pytest

from freegsnke import GSstaticsolver, build_machine, equilibrium_update
from freegsnke.jtor_update import ConstrainPaxisIp

REPO_ROOT = Path(__file__).resolve().parents[2]
MASTU_CONFIG_DIR = REPO_ROOT / "machine_configs" / "MAST-U"
EXAMPLE_DATA_DIR = REPO_ROOT / "examples" / "data"


@pytest.fixture(scope="module")
def base_eq():
    tokamak = build_machine.tokamak(
        active_coils_path=str(MASTU_CONFIG_DIR / "MAST-U_like_active_coils.pickle"),
        passive_coils_path=str(MASTU_CONFIG_DIR / "MAST-U_like_passive_coils.pickle"),
        limiter_path=str(MASTU_CONFIG_DIR / "MAST-U_like_limiter.pickle"),
        wall_path=str(MASTU_CONFIG_DIR / "MAST-U_like_wall.pickle"),
    )
    eq = equilibrium_update.Equilibrium(
        tokamak=tokamak, Rmin=0.1, Rmax=2.0, Zmin=-2.2, Zmax=2.2, nx=65, ny=129
    )
    eq.tokamak_psi = eq.tokamak.getPsitokamak(eq._vgreen)
    return eq


@pytest.fixture
def mastu_eq(base_eq):
    return base_eq.create_auxiliary_equilibrium()


def test_flux_average_circular_plasma(mastu_eq):
    """
    Circular flux surfaces of radius r = a sqrt(psi_N) about (R0, 0), with psi quadratic in r.

    Then B_pol is proportional to r / R, and <f> = (closed integral of f R dl) / (closed integral
    of R dl). For f = 1/R^2 this gives <1/R^2> = 1 / (R0 sqrt(R0^2 - r^2)).
    """
    R0, a = 0.9, 0.4
    eq = mastu_eq
    target = 1.0 - ((eq.R - R0) ** 2 + eq.Z**2) / a**2
    eq.set_plasma_psi(target - eq.tokamak.getPsitokamak(eq._vgreen))
    eq.psi_axis, eq.psi_bndry = 1.0, 0.0

    psi_n = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    average, used = eq.flux_averaged_function(lambda R, Z: 1.0 / R**2, psi_n)

    assert np.array_equal(used, psi_n)
    exact = 1.0 / (R0 * np.sqrt(R0**2 - a**2 * psi_n))
    assert np.allclose(average, exact, rtol=1e-3)

    # a constant averages to itself
    ones, _ = eq.flux_averaged_function(lambda R, Z: np.ones_like(R), psi_n)
    assert np.allclose(ones, 1.0, rtol=1e-12)


def _solve_diverted(eq, *, with_passive_currents=False):
    profiles = ConstrainPaxisIp(
        eq=eq, paxis=8e3, Ip=6e5, fvac=0.5, alpha_m=1.8, alpha_n=1.2
    )
    with open(EXAMPLE_DATA_DIR / "simple_diverted_currents_PaxisIp.pk", "rb") as f:
        for coil, current in pickle.load(f).items():
            eq.tokamak.set_coil_current(coil, current)
    if with_passive_currents:
        # Physically plausible vessel eddy currents during a transient/VDE:
        # an up-down dipole (+/-150 A) plus a -50 A inductive offset gives
        # +100 A (Z >= 0) and -200 A (Z < 0), totalling -6.9 kA (~1% of Ip).
        # Every passive element stays well above Coil.psi's 1e-5 A cutoff and
        # breaks up-down symmetry without driving the plasma onto the limiter.
        for label, coil in eq.tokamak.coils[eq.tokamak.n_active_coils :]:
            current = 150.0 * np.copysign(1.0, float(np.mean(coil.Z))) - 50.0
            eq.tokamak.set_coil_current(label, current)
    GSstaticsolver.NKGSsolver(eq).solve(
        eq=eq, profiles=profiles, constrain=None, target_relative_tolerance=1e-9
    )
    return profiles


def _assert_matches_psi_from_greens(eq, monkeypatch):
    psi_n = np.linspace(0.1, 0.9, 9)
    for f in (lambda R, Z: 1.0 / R**2, lambda R, Z: R * Z**2):
        grid, _ = eq.flux_averaged_function(f, psi_n)
        with monkeypatch.context() as mp:
            mp.setattr(eq, "psi", lambda: eq.psiRZ(R=eq.R, Z=eq.Z))
            reference, _ = eq.flux_averaged_function(f, psi_n)
        assert np.all(np.isfinite(reference))
        assert np.allclose(grid, reference, rtol=1e-10, atol=0)


def test_flux_average_matches_psi_from_greens(mastu_eq, monkeypatch):
    """On a solved diverted equilibrium, grid ``psi()`` matches recomputed ``psiRZ`` averages."""
    _solve_diverted(mastu_eq, with_passive_currents=False)
    _assert_matches_psi_from_greens(mastu_eq, monkeypatch)


def test_flux_average_with_passive_currents_matches_psi_from_greens(
    mastu_eq, monkeypatch
):
    """With non-zero passive currents, grid ``psi()`` still matches recomputed ``psiRZ`` averages."""
    profiles = _solve_diverted(mastu_eq, with_passive_currents=True)
    assert not profiles.flag_limiter
    passive_currents = mastu_eq.tokamak.current_vec[mastu_eq.tokamak.n_active_coils :]
    assert np.all(np.abs(passive_currents) > 1e-5)
    assert abs(mastu_eq.magneticAxis()[1]) > 1e-2
    _assert_matches_psi_from_greens(mastu_eq, monkeypatch)
