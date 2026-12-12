"""Reproduce the moving X-point mask hole without UDA or a pulse simulation.

Run from the repository root after installing FreeGSNKE:
    python examples/xpoint_mask_restoration/reproduce.py
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle

from freegsnke import critical, jtor

HERE = Path(__file__).resolve().parent


def previous_mask_rule(R, Z, mask, xpoints):
    """Emulate the previous restoration rule on the otherwise unchanged mask.

    The flood fill cannot visit cells marked 2. Requiring their marker to be 1
    therefore clears the whole temporary box. The supplied fixture checks this
    emulation against current densities evaluated with the original code.
    """
    mask = mask.copy()
    for rx, zx, _ in xpoints:
        i = int(np.argmin(abs(R[:, 0] - rx)))
        k = int(np.argmin(abs(Z[0, :] - zx)))
        mask[max(0, i - 1) : i + 2, max(0, k - 1) : k + 2] = False
    return mask


def analytic_example(destination):
    """Show the hole moving and the resulting non-vanishing source jump."""
    r = np.linspace(0.3, 1.3, 17)
    z = np.linspace(-1.2, 0.8, 21)
    R, Z = np.meshgrid(r, z, indexing="ij")
    midpoint, a = 0.5 * (r[8] + r[9]), 0.7

    def evaluate(shift):
        rx = midpoint + shift
        psi = (R - rx) ** 2 + (Z**2 - a**2) ** 2
        opoints = np.array([[rx, -a, 0.0]])
        xpoints = np.array([[rx, 0.0, a**4]])
        fixed = critical.inside_mask(R, Z, psi, opoints, xpoints)
        previous = previous_mask_rule(R, Z, fixed, xpoints)
        source = np.clip(1 - psi / a**4, 0, None)
        return source * previous, source * fixed, psi

    left, right = evaluate(-1e-10), evaluate(1e-10)
    fig = plt.figure(figsize=(13, 9), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 0.85])
    titles = [
        "Previous: X-point left of midpoint",
        "Previous: X-point right of midpoint",
        "Restored: both positions agree",
    ]
    for index, (source, title) in enumerate(zip([left[0], right[0], left[1]], titles)):
        ax = fig.add_subplot(grid[0, index])
        image = ax.pcolormesh(
            R, Z, source, shading="nearest", vmin=0, vmax=0.12, cmap="viridis"
        )
        ax.contour(R, Z, left[2], levels=[a**4], colors="white", linewidths=1)
        ax.plot(midpoint, 0, "rx", ms=9, mew=2)
        ax.set(
            xlim=(0.64, 1.03),
            ylim=(-0.26, 0.16),
            aspect="equal",
            xlabel="R (m)",
            ylabel="Z (m)",
            title=title,
        )
        if index < 2:
            ix = 8 + index
            ax.add_patch(
                Rectangle(
                    (r[ix - 1] - np.diff(r)[0] / 2, -0.15),
                    3 * np.diff(r)[0],
                    0.3,
                    fill=False,
                    edgecolor="red",
                    linestyle="--",
                    linewidth=1.5,
                )
            )
    fig.colorbar(
        image, ax=fig.axes, label="Masked source proxy: max(1 − ψₙ, 0)", shrink=0.8
    )
    ax = fig.add_subplot(grid[1, :])
    shifts = np.logspace(-2, -12, 31)
    jumps = []
    for shift in shifts:
        minus, plus = evaluate(-shift), evaluate(shift)
        jumps.append([float(np.max(abs(plus[k] - minus[k]))) for k in (0, 1)])
    jumps = np.asarray(jumps)
    ax.loglog(shifts, jumps[:, 0], "o-", color="0.4", label="Previous mask")
    ax.loglog(shifts, jumps[:, 1], "o-", color="tab:blue", label="Restored mask")
    ax.set(
        xlabel="X-point displacement either side of grid midpoint, h (m)",
        ylabel="Maximum source difference\nbetween −h and +h",
    )
    ax.grid(alpha=0.25, which="both")
    ax.legend()
    fig.suptitle(
        "A temporary flood-fill barrier became a moving hole in the plasma", fontsize=19
    )
    fig.savefig(destination / "analytic_mask_jump.png", dpi=160)
    plt.close(fig)
    return {
        "smallest_displacement_m": float(shifts[-1]),
        "previous_source_jump": float(jumps[-1, 0]),
        "restored_source_jump": float(jumps[-1, 1]),
    }


def simulation_example(destination):
    """Recompute Lao85 sources for two saved trial fields at the mask jump."""
    with np.load(HERE / "simulation_bracket.npz", allow_pickle=False) as data:
        R, Z = data["R"], data["Z"]
        sources = [[], []]
        for side in ("left", "right"):
            fixed = critical.inside_mask(
                R,
                Z,
                data[f"{side}_psi"],
                data[f"{side}_opoints"],
                data[f"{side}_xpoints"],
                mask_outside_limiter=data["outside_limiter"],
                psi_bndry=float(data[f"{side}_psi_boundary"]),
            )
            previous = previous_mask_rule(R, Z, fixed, data[f"{side}_xpoints"])
            for index, (mask, label) in enumerate(
                ((previous, "original"), (fixed, "restored"))
            ):
                profile = jtor.Lao85(
                    Ip=float(data["Ip"]),
                    fvac=float(data["fvac"]),
                    alpha=data["alpha"],
                    beta=data["beta"],
                    Raxis=float(data["Raxis"]),
                )
                source = profile.Jtor_part2(
                    R,
                    Z,
                    data[f"{side}_psi"],
                    float(data[f"{side}_opoints"][0, 2]),
                    float(data[f"{side}_psi_boundary"]),
                    mask,
                )
                np.testing.assert_allclose(
                    source, data[f"{side}_{label}_source"], rtol=1e-11, atol=1e-7
                )
                sources[index].append(source)
        jumps = [pair[1] - pair[0] for pair in sources]
        fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
        norm = TwoSlopeNorm(vmin=-45, vcenter=0, vmax=45)
        report = {}
        for ax, jump, title in zip(
            axes, jumps, ["Previous mask", "Restored X-point cells"]
        ):
            image = ax.pcolormesh(
                R, Z, jump / 1000, shading="nearest", cmap="RdBu_r", norm=norm
            )
            ax.contour(
                R,
                Z,
                data["left_psi"],
                levels=[float(data["left_psi_boundary"])],
                colors="0.3",
                linewidths=1.1,
            )
            ax.plot(*data["left_xpoints"][0, :2], "kx", ms=9, mew=1.8)
            for r in R[:, 0] + (R[1, 0] - R[0, 0]) / 2:
                ax.axvline(r, color="0.6", lw=0.6, alpha=0.4)
            for z in Z[0] + (Z[0, 1] - Z[0, 0]) / 2:
                ax.axhline(z, color="0.6", lw=0.6, alpha=0.4)
            maximum = float(np.max(abs(jump)))
            report[title] = {"max_current_density_jump_A_per_m2": maximum}
            ax.set(
                xlim=(0.81, 1.05),
                ylim=(0.97, 1.205),
                aspect="equal",
                xlabel="R (m)",
                ylabel="Z (m)",
                title=title,
            )
            ax.text(
                0.03,
                0.04,
                f"max |ΔJφ| = {maximum:.3g} A/m²",
                transform=ax.transAxes,
                fontsize=12,
                bbox=dict(facecolor="white", alpha=0.9, edgecolor="none"),
            )
        fig.colorbar(image, ax=axes, label="Change in Jφ (kA/m²)", shrink=0.8)
        gap = float(data["relative_plasma_flux_gap"])
        fig.suptitle(
            "54114 replay, t = 0.3944 s: two GS trial fields\n"
            f"Relative plasma-flux difference {gap:.2g}; identical colour scales",
            fontsize=18,
        )
        fig.savefig(destination / "simulation_mask_jump.png", dpi=160)
        plt.close(fig)
        report["relative_plasma_flux_difference"] = gap
        report["provenance"] = json.loads(str(data["metadata"]))
        return report


def main():
    """Write both explanatory figures and their numerical measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    destination = parser.parse_args().output_dir
    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 13})
    report = {
        "analytic": analytic_example(destination),
        "simulation": simulation_example(destination),
    }
    (destination / "measurements.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
