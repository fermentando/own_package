"""Measured cloud growth time against r_cl / (n M), with the two analytic estimates.

n is the effective hot-gas number density at injection, n_hot(z) / lambda_units_cgs: rescaling the
cooling by lambda_units (t_cool -> lambda_units t_cool) is the same as lowering the density by it.
At fixed T_cl, t_cool is proportional to 1/n, so the turbulent-mixing estimate
  t_1 = chi (t_cool r_cl / (M c_s,hot))^(1/2) = chi (t_cool n r_cl / (n M c_s,hot))^(1/2)
is a single line of slope 1/2 in r_cl / (n M) for all runs, while the gravity-limited estimate
  t_2 = sqrt(alpha H / g)   (alpha = (2/5)^2 gives (2/5) c_s,hot / g)
does not depend on it: if t_2 controls the evolution, the points lie on a flat line. t_2 is drawn
for each H present among the runs. Undriven runs (M = 0) have no finite r_cl / (n M) and are left out.

Measured t_grow, exclusions and hand-set windows are taken as in tgrow_vs_mach.py; points are
coloured by the measured injection Mach number.
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
from pathlib import Path

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

from cooling import get_c_s, get_t_cool_cgs
from tgrow_vs_height import DEFAULT_REFERENCE, PLOTS_DIR, load_box, load_rows
from tgrow_vs_mach import DEFAULT_CACHE, DEFAULT_SETTINGS

GRAVITY_STYLES = ("--", "-.", ":", (0, (5, 1, 1, 1, 1, 1)), (0, (8, 3)))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS,
                        help="Exclusions and t_grow fit windows exported from the .html page")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE,
                        help="Run whose chi, T_cl and c_s,hot set the turbulent line")
    parser.add_argument("--alpha", type=float, default=(2 / 5)**2)
    parser.add_argument("--tmax", type=float, default=1e4, help="Points above this t_grow [Myr] are not drawn")
    parser.add_argument("--output", type=Path, default=figure_dir(__file__, "tgrow_fit") / "tgrow_vs_rcl_over_nM.png")
    return parser.parse_args()


def main():
    args = parse_args()
    plt.style.use("custom_plot")
    ref = load_box(args.reference)
    rows = []
    for row in load_rows(args, ref):
        if row["mach"] < 1e-3:  # undriven (m0) runs, as in mach_support_regime_plane.py
            print(f"{row['name']}: M = 0, no finite r_cl/(n M), not plotted")
            continue
        row["x"] = row["r_cl_pc"] / (row["n_eff"] * row["mach"])
        print(f"{row['name']}: n_eff = {row['n_eff']:.3g} cm^-3, r_cl/(n M) = {row['x']:.3g} pc cm^3")
        rows.append(row)

    # t_cool n at fixed T_cl, evaluated at the reference cloud density.
    t_cool_n = get_t_cool_cgs(ref.cloud_rho, ref.T_cloud, ref.mbar) * ref.env_rho / ref.mbar
    cs_hot = get_c_s(ref.T_base)

    fig, ax = plt.subplots(figsize=(10, 6.5), constrained_layout=True)
    cmap = plt.get_cmap("plasma")
    norm = plt.Normalize(0.0, max(row["mach"] for row in rows))
    x_values = np.array([row["x"] for row in rows])
    x_grid = np.logspace(np.log10(0.3 * x_values.min()), np.log10(3.0 * x_values.max()), 200)

    tgrow_turb = ref.chi * np.sqrt(t_cool_n * x_grid * u.pc.to("cm") / cs_hot) / u.Myr.to("s")
    ax.plot(x_grid, tgrow_turb, color="C0", lw=2.0,
            label=rf"$t_1=\chi(t_{{\rm cool}}r_{{\rm cl}}/\mathcal{{M}}c_{{s,\rm hot}})^{{1/2}}$, $\chi={ref.chi:g}$, "
                  rf"$T_{{\rm cl}}={ref.T_cloud:.0e}$ K")
    for style, H_kpc in zip(GRAVITY_STYLES, sorted({round(row["H_kpc"], 2) for row in rows})):
        tgrow_gravity = next(row["tgrow_gravity"] for row in rows if round(row["H_kpc"], 2) == H_kpc)
        ax.axhline(tgrow_gravity, color="0.3", linestyle=style, lw=1.5,
                   label=rf"$t_2=(\alpha H/g)^{{1/2}}$, $H={H_kpc:.3g}$ kpc")

    for row in rows:
        colour = cmap(norm(row["mach"]))
        # Same conventions as tgrow_vs_mach.py: open = unconstrained fit, hatched = hand-set window.
        constrained = row["manual"] or (np.isfinite(row["error"]) and row["error"] < row["tgrow"])
        if constrained and not row["manual"]:
            ax.errorbar(row["x"], row["tgrow"], yerr=row["error"],
                        fmt="none", ecolor=colour, elinewidth=1.2, capsize=3, zorder=2)
        ax.scatter(row["x"], row["tgrow"], marker="o", s=70, zorder=3,
                   facecolors=colour if constrained else "white",
                   edgecolors="black" if constrained else colour, linewidths=0.7 if constrained else 2.0,
                   hatch="////" if row["manual"] else None)
        ax.annotate(row["name"], (row["x"], row["tgrow"]), xytext=(5, 3), textcoords="offset points", fontsize=6.5)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(x_grid[0], x_grid[-1])
    ax.set_xlabel(r"$r_{\rm cl}/(n_{\rm eff}\,\mathcal{M})$ [pc cm$^{3}$],  $n_{\rm eff}=n_{\rm hot}/\lambda_{\rm units}$")
    ax.set_ylabel(r"$t_{\rm grow}$ [Myr]")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="upper left")
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.01)
    colorbar.set_label(r"measured $\mathcal{M}$ at injection")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
