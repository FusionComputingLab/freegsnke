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
from freegsnke.build_machine import copy_tokamak
from freegsnke.jtor_update import ConstrainPaxisIp

REPO_ROOT = Path(__file__).resolve().parents[2]
MASTU_CONFIG_DIR = REPO_ROOT / "machine_configs" / "MAST-U"
EXAMPLE_DATA_DIR = REPO_ROOT / "examples" / "data"


@pytest.fixture(scope="module")
def _mastu_machine_template():
    return build_machine.tokamak(
        active_coils_path=str(MASTU_CONFIG_DIR / "MAST-U_like_active_coils.pickle"),
        passive_coils_path=str(MASTU_CONFIG_DIR / "MAST-U_like_passive_coils.pickle"),
        limiter_path=str(MASTU_CONFIG_DIR / "MAST-U_like_limiter.pickle"),
        wall_path=str(MASTU_CONFIG_DIR / "MAST-U_like_wall.pickle"),
    )


@pytest.fixture
def mastu_machine(_mastu_machine_template):
    return copy_tokamak(_mastu_machine_template)


def test_flux_average_circular_plasma(mastu_machine):
    """
    Circular flux surfaces of radius r = a sqrt(psi_N) about (R0, 0), with psi quadratic in r.

    Then B_pol is proportional to r / R, and <f> = (closed integral of f R dl) / (closed integral
    of R dl). For f = 1/R^2 this gives <1/R^2> = 1 / (R0 sqrt(R0^2 - r^2)).
    """
    R0, a = 0.9, 0.4
    eq = equilibrium_update.Equilibrium(
        tokamak=mastu_machine, Rmin=0.1, Rmax=2.0, Zmin=-2.2, Zmax=2.2, nx=65, ny=129
    )
    target = 1.0 - ((eq.R - R0) ** 2 + eq.Z**2) / a**2
    eq.plasma_psi = target - eq.tokamak.getPsitokamak(eq._vgreen)
    eq.psi_axis, eq.psi_bndry = 1.0, 0.0

    psi_n = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    average, used = eq.flux_averaged_function(lambda R, Z: 1.0 / R**2, psi_n)

    assert np.array_equal(used, psi_n)
    exact = 1.0 / (R0 * np.sqrt(R0**2 - a**2 * psi_n))
    assert np.allclose(average, exact, rtol=1e-3)

    # a constant averages to itself
    ones, _ = eq.flux_averaged_function(lambda R, Z: np.ones_like(R), psi_n)
    assert np.allclose(ones, 1.0, rtol=1e-12)


def test_flux_average_matches_psi_from_greens(mastu_machine, monkeypatch):
    """On a solved diverted equilibrium, grid ``psi()`` matches recomputed ``psiRZ`` averages."""
    eq = equilibrium_update.Equilibrium(
        tokamak=mastu_machine, Rmin=0.1, Rmax=2.0, Zmin=-2.2, Zmax=2.2, nx=65, ny=129
    )
    profiles = ConstrainPaxisIp(
        eq=eq, paxis=8e3, Ip=6e5, fvac=0.5, alpha_m=1.8, alpha_n=1.2
    )
    with open(EXAMPLE_DATA_DIR / "simple_diverted_currents_PaxisIp.pk", "rb") as f:
        for coil, current in pickle.load(f).items():
            eq.tokamak.set_coil_current(coil, current)
    GSstaticsolver.NKGSsolver(eq).solve(
        eq=eq, profiles=profiles, constrain=None, target_relative_tolerance=1e-9
    )

    psi_n = np.linspace(0.1, 0.9, 9)
    for f in (lambda R, Z: 1.0 / R**2, lambda R, Z: R * Z**2):
        grid, _ = eq.flux_averaged_function(f, psi_n)
        with monkeypatch.context() as mp:
            mp.setattr(eq, "psi", lambda: eq.psiRZ(R=eq.R, Z=eq.Z))
            reference, _ = eq.flux_averaged_function(f, psi_n)
        assert np.all(np.isfinite(reference))
        assert np.allclose(grid, reference, rtol=1e-10, atol=0)
