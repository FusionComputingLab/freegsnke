"""Geometry invariants for the machine descriptions added in PR #151."""

import pickle
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Polygon

from freegsnke import build_machine

MACHINE_CONFIGS_DIR = Path(__file__).resolve().parents[2] / "machine_configs"

NEW_MACHINES = ("DIII-D", "EAST", "KSTAR", "MAST")
NON_OVERLAPPING_MACHINES = ("DIII-D", "EAST", "KSTAR")


def _load_pickle(path: Path) -> object:
    """Load a pickled machine-configuration component."""
    with path.open("rb") as handle:
        return pickle.load(handle)


@pytest.mark.parametrize("machine", NEW_MACHINES)
@pytest.mark.parametrize("component", ["limiter", "wall"])
def test_new_machine_boundary_is_closed_and_valid(machine: str, component: str) -> None:
    """Boundary vertices must form a closed, non-self-intersecting polygon."""
    boundary = _load_pickle(
        MACHINE_CONFIGS_DIR / machine / f"{machine}_{component}.pickle"
    )
    points = np.array([[point["R"], point["Z"]] for point in boundary])
    np.testing.assert_array_equal(points[0], points[-1])
    polygon = Polygon(points)
    assert polygon.is_valid
    assert polygon.area > 0


@pytest.mark.parametrize("machine", NON_OVERLAPPING_MACHINES)
def test_new_machine_elements_do_not_overlap(machine: str) -> None:
    """Active-active, passive-passive, and active-passive pairs must not overlap."""
    machine_dir = MACHINE_CONFIGS_DIR / machine
    active_path = machine_dir / f"{machine}_active_coils.pickle"
    passive_path = machine_dir / f"{machine}_passive_coils.pickle"
    limiter_path = machine_dir / f"{machine}_limiter.pickle"
    wall_path = machine_dir / f"{machine}_wall.pickle"

    active_data = _load_pickle(active_path)
    passive_data = _load_pickle(passive_path) if passive_path.exists() else []
    assert build_machine.check_for_overlapping_elements(active_data, passive_data) == []

    tokamak = build_machine.tokamak(
        active_coils_path=str(active_path),
        passive_coils_path=str(passive_path) if passive_path.exists() else None,
        limiter_path=str(limiter_path),
        wall_path=str(wall_path),
        strict_overlap_check=True,
    )
    assert tokamak.n_active_coils > 0
    assert tokamak.n_coils >= tokamak.n_active_coils


def test_mast_passive_polygons_valid_and_tokamak_builds() -> None:
    """MAST passive polygons are valid and the full tokamak builds without error."""
    machine_dir = MACHINE_CONFIGS_DIR / "MAST"
    passives = _load_pickle(machine_dir / "MAST_passive_coils.pickle")
    for part in passives:
        polygon = Polygon(np.column_stack((part["R"], part["Z"])))
        assert polygon.is_valid and polygon.area > 0, part["name"]

    with pytest.warns(UserWarning, match="Overlapping coil elements detected"):
        tokamak = build_machine.tokamak(
            active_coils_path=str(machine_dir / "MAST_active_coils.pickle"),
            passive_coils_path=str(machine_dir / "MAST_passive_coils.pickle"),
            limiter_path=str(machine_dir / "MAST_limiter.pickle"),
            wall_path=str(machine_dir / "MAST_wall.pickle"),
        )
    assert tokamak.n_active_coils > 0
    assert tokamak.n_coils > tokamak.n_active_coils
