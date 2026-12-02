"""Native-grid cleanup after core-mask restoration and geometric cuts."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from freegsnke import critical, limiter_func


@pytest.mark.parametrize(
    "case", ["island", "diagonal", "excluded_axis", "empty", "connected"]
)
def test_cleanup_retains_only_the_axis_region(monkeypatch, case):
    r, z = np.meshgrid(np.arange(9.0), np.arange(9.0), indexing="ij")
    mask = np.zeros(r.shape, dtype=bool)
    expected = np.zeros_like(mask)
    axis = np.array([[2.0, 2.0, 0.0]])
    if case != "empty":
        mask[1:4, 1:4] = True
        expected[1:4, 1:4] = True
    if case in ("island", "excluded_axis"):
        # The detached region is larger: selecting the largest is incorrect.
        mask[5:9, 5:9] = True
    if case == "diagonal":
        mask[4, 4] = True  # Diagonal contact is not four-connected.
    if case == "excluded_axis":
        mask[2, 2] = expected[2, 2] = False
    monkeypatch.setattr(critical, "inside_mask_", lambda *args: mask.copy())

    actual = critical.inside_mask(
        r, z, np.zeros_like(r), axis, psi_bndry=1.0, use_geom=False
    )

    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == bool


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_geometric_cut_removes_a_disconnected_lobe(sign):
    r, z = np.meshgrid(np.linspace(-1, 1, 41), np.linspace(-1, 1, 41), indexing="ij")
    # A U-shaped region is connected around the left of the domain. The existing
    # X-point half-plane cut removes that connection and leaves two lobes.
    arms = (r > -0.8) & (r < 0.8) & (np.abs(z) > 0.4) & (np.abs(z) < 0.8)
    bridge = (r > -0.8) & (r < -0.4) & (np.abs(z) < 0.8)
    psi = sign * np.where(arms | bridge, 0.0, 2.0)
    axis = np.array([[0.5, 0.6, 0.0]])
    xpoint = np.array([[0.0, 0.6, sign]])
    raw = critical.inside_mask_(r, z, psi, axis, xpoint)
    expected = raw & (r > 0) & (z > 0)
    assert np.any(raw & (r > 0) & (z < 0))

    actual = critical.inside_mask(r, z, psi, axis, xpoint)

    np.testing.assert_array_equal(actual, expected)


def test_saved_restored_fragments_do_not_trigger_limiter_contact(monkeypatch):
    # Captured t=0.346 s NT field. The fixture records the native-grid mask
    # after PR158 restoration and the existing geometric cuts, before cleanup.
    # Supplying that intermediate mask isolates this fix from PR158 and from
    # critical-point selection. Limiter sampling uses the unchanged main code.
    path = Path(__file__).parent / "data/coarse_mask_cleanup.npz"
    with np.load(path) as data:
        r, z = np.meshgrid(data["r"], data["z"], indexing="ij")
        raw = data["raw_mask"]
        psi = data["psi"]
        axis, xpoint = data["opoint"], data["xpoint"]
        wall = SimpleNamespace(R=data["limiter_R"], Z=data["limiter_Z"])
    handler = limiter_func.Limiter_handler(SimpleNamespace(R=r, Z=z), wall)
    monkeypatch.setattr(critical, "inside_mask_", lambda *args: raw.copy())
    cleaned = critical.inside_mask(r, z, psi, axis, xpoint, use_geom=False)
    np.testing.assert_array_equal(np.argwhere(raw & ~cleaned), [[27, 14], [28, 14]])

    before = handler.core_mask_limiter(
        psi, xpoint[0, 2], raw, handler.mask_outside_limiter
    )
    after = handler.core_mask_limiter(
        psi, xpoint[0, 2], cleaned, handler.mask_outside_limiter
    )

    assert before[2]
    assert not after[2]
    assert after[0] == xpoint[0, 2]
