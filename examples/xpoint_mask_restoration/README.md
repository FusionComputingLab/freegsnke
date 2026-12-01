# Restoring the temporary X-point mask barrier

`critical.inside_mask_` marks a 3×3 box around each X-point with `2` while
flood-filling from the magnetic axis. This prevents the fill reaching the
private-flux region through the X-point. The former restoration step required
`mask == 1`, although these blocked cells still carried `2`. It therefore left
holes in the core mask. When the nearest grid index of an X-point changed, the
hole moved by one cell and could abruptly remove or restore finite current.

The correction restores cells with normalized flux `psi_n < 1`, matching the
existing `core_mask` implementation. The limiter exclusion is reapplied after
restoration, and `inside_mask` retains its existing private-flux geometry filters.
The mask is still recomputed for every flux field.

## Reproduce

From the repository root, with FreeGSNKE installed:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg \
    python examples/xpoint_mask_restoration/reproduce.py
```

This takes seconds, uses no worker pool, and writes the two PNGs and
`measurements.json` alongside the script. Use `--output-dir PATH` to write
elsewhere. No UDA access, machine configuration, nonlinear equilibrium solve,
or pulse rerun is required. The NPZ contains numeric arrays and JSON metadata;
it is loaded with `allow_pickle=False`.

## Analytic example: why smaller perturbations do not help

The test field is `psi = (R - Rx)^2 + (Z^2 - a^2)^2`, with magnetic axis
`(Rx, -a)`, X-point `(Rx, 0)`, and boundary flux `a^4`. This is an analytic
mask test, not a self-consistent GS equilibrium. The source proxy is
`mask * max(1 - psi_n, 0)`.

The upper panels move the X-point by ±10⁻¹⁰ m about the midpoint between two
radial grid points. Red dashed boxes indicate the temporary flood-fill barriers;
the red cross marks the X-point. The private-flux lobe above it remains excluded.
The bottom panel reduces the displacement: the previous mask retains a finite
source jump, while the restored mask gives a difference proportional to the
displacement. Dividing the former by the displacement contaminates a numerical
derivative increasingly strongly as the displacement decreases.

![Moving mask hole and source continuity](analytic_mask_jump.png)

## Saved simulation example: 54114 replay at 0.3944 s

`simulation_bracket.npz` contains two GS **trial** flux fields bracketing the
nearest-grid transition during the 54114 replay with a +0.1% initial plasma-current
perturbation. They are not experimental reconstructions or accepted converged
equilibria. Their relative plasma-flux difference is 8.58×10⁻¹⁸.

The fixture includes the grid, per-field critical points, limiter exclusion,
Lao85 profile coefficients, plasma current, and original/restored current-density
arrays. Critical points are held at their stored per-field values to isolate mask
construction from critical-point finding. The script recomputes both masks and
the Ip-normalized Lao85 sources, then checks them against the recorded arrays.
The previous rule is emulated by clearing its temporary X-point boxes; that
emulation is checked against the source arrays from the original implementation.

![Current-density discontinuity in the saved simulation](simulation_mask_jump.png)

Both panels use the same colour scale. The maximum current-density difference
is **41,214.6 A/m²** with the previous rule and **3.54×10⁻¹⁰ A/m²** after restoration.
The black cross is the X-point and the contour is the boundary-flux contour
interpolated from the coarse grid. It is only a visual guide near the saddle.
Fixture provenance is included in its JSON metadata and in `measurements.json`.

This demonstrates one numerical discontinuity; it does not establish that every
convergence failure or negative growth timescale has this cause. The change does
not add convergence handling or alter the dynamics/linearization algorithms.

## Numerical regression references

The full solver suite initially passed 367 tests and failed two stored-reference
checks (11 skips and one expected failure). Both checks pass when only the
original mask rule is reinstated, establishing that the correction causes the
reference changes. The affected references are refreshed without relaxing their
tolerances:

- The LU dynamics timescale changes from 0.0590001 s to 0.0588974 s (0.174%).
- The inverse equilibrium has a maximum coil-current change of 66.84 A, a radial
  axis shift of 0.993 mm, and X-points closer to the requested `(0.6, ±1.1)` m:
  about 0.58 mm away, compared with 3.2 mm previously. All coil limits remain
  satisfied, and its GS relative residual is 8.41×10⁻⁷ against a 10⁻⁶ target.

The inverse current/flux arrays and expected critical-point positions now describe
the restored mask. Its regression also explicitly checks solver convergence.
After those reference-only updates, all 15 affected critical-point, growth-rate
and inverse-solve checks pass. Black/isort checks pass and docstring coverage is
100%. The full suite was not repeated after changing the test references.
