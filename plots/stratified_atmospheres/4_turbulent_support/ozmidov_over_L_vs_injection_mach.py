#!/usr/bin/env python3
"""Ozmidov scale over driving scale versus injection Mach, all cloud-size families in one panel.

Runs: the analysis set of hot_scale_height_vs_injection_mach.py, every group in GROUPS.

l_O = (eps / N^3)^{1/2} with the Kolmogorov eps = (M c_s)^3 / L of froude_ozmidov_vs_injection_mach.py,
L = L_x1 / kpeak, and N = sqrt((gamma-1)/gamma) sqrt(g/H_iso) of the initial isothermal atmosphere.
l_O / L = Fr_L^{3/2}: below 1, buoyancy acts on the cascade between l_O and L; above 1, the whole
cascade is unstratified. Marker shape is the cloud radius, colour L / H_iso.
With --n-fit, N is the measured N^2 = g (1/H_rho - 1/(gamma H_P)) of the hot gas from the fitted scale
heights, as in froude_ozmidov_vs_injection_mach.py: filled markers N at injection, open markers N on
snapshot 0; short boxes only get the snapshot-0 marker.
With --froude, the y axis is the driving-scale Froude number Fr_L = u_L / (N L) = (l_O / L)^{2/3} instead;
with --froude cl, the cloud-scale Fr(r_cl) = u(r_cl) / (N r_cl) = (l_O / r_cl)^{2/3}, u(r_cl) = M c_s (r_cl/L)^{1/3}.
With --colour infall, points take the <v_infall> / (g t_grow) colours of mach_support_overview.py (red stays up,
blue falls) instead of L / H_iso. --dark uses the dark theme of mach_support_overview.py (default output gets _dark).
"""

import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

import utils as ut
from froude_ozmidov_vs_injection_mach import (DEFAULT_CACHE, buoyancy_frequency, cloud_froude_and_ozmidov,
                                              isothermal_buoyancy_frequency, measure_run)
from hot_scale_height_vs_injection_mach import GROUPS, load_results, short_box  # noqa: E402
FIGURES_DIR = figure_dir(__file__)

MARKERS = {5: "D", 50: "s", 500: "o", 5000: "^"}  # cloud radius [pc]
# Foreground (lines, labels, legend), marker edges and reference lines; --dark matches mach_support_overview.py.
DARK_BACKGROUND = "none"  # transparent, so the slide background shows through
LIGHT = {"fg": "black", "edge": "black", "ref": "grey"}
DARK = {"fg": "0.88", "edge": "0.9", "ref": "0.6"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--output", type=Path, help="Default: figures/<script>[_Nfit].png")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--hot-cut", type=float, default=5.0e5, help="Hot-phase temperature cut [K]")
    parser.add_argument("--force", action="store_true", help="Ignore the cache")
    parser.add_argument("--n-fit", action="store_true", help="N from the fitted scale heights instead of H_iso")
    parser.add_argument("--froude", nargs="?", const="L", choices=("L", "cl"),
                        help="Plot Fr_L (L, the default) or Kolmogorov Fr(r_cl) (cl) instead of l_O / L")
    parser.add_argument("--colour", choices=("LH", "infall"), default="LH",
                        help="Colour by L / H_iso or by <v_infall> / (g t_grow) as in mach_support_overview.py")
    parser.add_argument("--dark", action="store_true", help="Dark background (default output gets _dark)")
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def infall_ratios():
    """<v_infall> / (g t_grow) per resolved run path, with the settings of mach_support_overview.py."""
    import mach_support_overview as overview
    import mach_support_regime_plane as plane
    settings = argparse.Namespace(paths=plane.DEFAULT_PATHS_FILE, cache=plane.DEFAULT_CACHE,
                                   settings=overview.DEFAULT_SETTINGS, h_factor=overview.H_FACTOR)
    return {str(Path(row["run"]).resolve()): row["ratio"] for row in overview.overview_rows(settings)}, overview


def infall_colours(points, overview):
    """The overview's log two-slope vlag_r scale; ratios below RATIO_FLOOR (incl. <= 0) in the bottom colour."""
    import seaborn as sns
    ratios = [p["ratio"] for p in points if p["ratio"] is not None]
    norm = overview.log_two_slope_norm(overview.RATIO_FLOOR, overview.RATIO_CENTRE, max(1.0, max(ratios)))
    cmap = sns.color_palette(overview.CMAP, as_cmap=True).copy()
    cmap.set_under(cmap(0.0))
    for point in points:
        ratio = point["ratio"]
        point["colour"] = "0.6" if ratio is None else cmap(norm(ratio if ratio >= overview.RATIO_FLOOR
                                                                else 0.5 * overview.RATIO_FLOOR))
    return norm, cmap


def main():
    args = parse_args()
    try:
        plt.style.use("custom_plot")
    except OSError:
        pass
    theme = DARK if args.dark else LIGHT
    if args.dark:
        plt.rcParams.update({key: DARK_BACKGROUND for key in ("figure.facecolor", "axes.facecolor", "savefig.facecolor",
                                                              "legend.facecolor")})
        plt.rcParams.update({key: theme["fg"] for key in ("text.color", "axes.labelcolor", "axes.edgecolor",
                                                          "xtick.color", "ytick.color", "grid.color")})
        plt.rcParams["legend.edgecolor"] = "0.4"

    ratios, overview = infall_ratios() if args.colour == "infall" else ({}, None)
    points = []
    for group in GROUPS:
        args.group = group
        for run, row in load_results(args, measure_run).items():
            if row["mach"] <= 0:
                continue
            h_iso = row["H_input_cm"] / row["gamma"]
            names = ("initial",) if not args.n_fit or short_box(row) else ("initial", "injection")
            lo_over_l, froude = {}, {}
            for name in names:
                n = buoyancy_frequency(row, name) if args.n_fit else isothermal_buoyancy_frequency(row)
                froude[name], ozmidov = cloud_froude_and_ozmidov(row, n)
                lo_over_l[name] = ozmidov / row["L_drive_cm"]
            if args.froude == "cl":
                y = froude
            elif args.froude == "L":
                y = {name: value ** (2 / 3) for name, value in lo_over_l.items()}
            else:
                y = lo_over_l
            points.append({"r_cl_pc": int(float(f"{row['r_cl_cm'] / ut.constants.pc_to_cm:.1g}")),
                           "label": "/".join(Path(run).parts[-2:]), "mach": row["mach"],
                           "l_over_h": row["L_drive_cm"] / h_iso, "lo_over_l": lo_over_l, "y": y, "froude": froude,
                           "ratio": ratios.get(str(Path(run).resolve()))})
            if args.colour == "infall" and points[-1]["ratio"] is None:
                print(f"{points[-1]['label']}: not in the overview, drawn grey")

    fig, ax = plt.subplots(figsize=(7, 5.5), constrained_layout=True)
    if args.colour == "infall":
        norm, cmap = infall_colours(points, overview)
    else:
        norm = LogNorm(min(p["l_over_h"] for p in points), max(p["l_over_h"] for p in points))
        cmap = plt.get_cmap("viridis")
        for point in points:
            point["colour"] = cmap(norm(point["l_over_h"]))
    for point in sorted(points, key=lambda p: (p["r_cl_pc"], p["mach"])):
        colour, marker, lo_over_l, y = point["colour"], MARKERS[point["r_cl_pc"]], point["lo_over_l"], point["y"]
        if not args.n_fit:
            ax.scatter(point["mach"], y["initial"], marker=marker, color=colour, edgecolor=theme["edge"], lw=0.6,
                       s=55, zorder=4)
        else:
            ax.scatter(point["mach"], y["initial"], marker=marker, facecolor="none", edgecolor=colour,
                       lw=1.2, s=45, zorder=3)
            if "injection" in y:
                ax.plot([point["mach"]] * 2, [y["initial"], y["injection"]], color=colour, lw=1,
                        alpha=0.5)
                ax.scatter(point["mach"], y["injection"], marker=marker, color=colour, edgecolor=theme["edge"],
                           lw=0.6, s=55, zorder=4)
        values = ", ".join(f"l_O/L({name})={lo_over_l[name]:.3g}, Fr(r_cl)({name})={point['froude'][name]:.3g}"
                           for name in lo_over_l)
        print(f"r_cl={point['r_cl_pc']:>4} pc {point['label']:<34} M_inj={point['mach']:.3g}, "
              f"L/H_iso={point['l_over_h']:.3g}, {values}")

    ax.axhline(1.0, color=theme["ref"], lw=1, ls="--", label={"L": r"${\rm Fr}_L = 1$", "cl": r"${\rm Fr}(r_{\rm cl}) = 1$"}.get(args.froude, r"$\ell_O = L$"))
    if args.n_fit:
        ax.scatter([], [], marker="o", color="grey", edgecolor=theme["edge"], lw=0.6, label=r"$N$ at injection")
        ax.scatter([], [], marker="o", facecolor="none", edgecolor="grey", label=r"$N$ at snapshot 0")
    for radius in sorted({p["r_cl_pc"] for p in points}):
        ax.scatter([], [], marker=MARKERS[radius], facecolor="none", edgecolor=theme["fg"],
                   label=rf"$r_{{\rm cl}} = {radius}$ pc")
    if args.colour == "infall":
        colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, extend="min", extendfrac=0.05)
        colorbar.set_label(r"$\langle v_{\rm infall}\rangle / v_{\rm terminal}$")  # v_terminal = g t_grow
        ticks = [t for t in (0.1, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0) if norm.vmin <= t <= norm.vmax]
        colorbar.set_ticks(ticks)
        colorbar.set_ticklabels([f"{t:g}" for t in ticks])
        colorbar.ax.minorticks_off()
        colorbar.ax.text(1.25, -0.045, r"$\leq 0$", transform=colorbar.ax.transAxes, ha="left", va="center")
    else:
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label=r"$L / H_{\rm iso}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    if args.froude:  # straight on log-log axes: y = 1/x; keep the data limits
        x_limits, y_limits = ax.get_xlim(), ax.get_ylim()
        ax.axline((1.0, 1.0), (10.0, 0.1), color=theme["fg"], lw=1, ls="-.", label=r"${\rm Fr} = 1/\mathcal{M}$")
        ax.set_xlim(x_limits)
        ax.set_ylim(y_limits)
    ax.set_xlabel(r"$\mathcal{M}$")
    n_label = r" ($N$ from fitted $H_\rho$, $H_P$)" if args.n_fit else ""
    y_label = {"L": r"${\rm Fr}_L = u_L / (N L) = (\ell_O / L)^{2/3}$",
               "cl": r"${\rm Fr}(r_{\rm cl}) = u(r_{\rm cl}) / (N r_{\rm cl}) = (\ell_O / r_{\rm cl})^{2/3}$"
               }.get(args.froude, r"$\ell_O / L = {\rm Fr}_L^{3/2}$")
    ax.set_ylabel(y_label + n_label)
    ax.grid(alpha=0.22, which="both")
    ax.legend(fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    stem = f"froude_{args.froude}_vs_injection_mach" if args.froude else Path(__file__).stem
    suffix = ("_Nfit" if args.n_fit else "") + ("_infall" if args.colour == "infall" else "") + ("_dark" if args.dark else "")
    output = args.output or FIGURES_DIR / f"{stem}{suffix}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    print(f"Saved to: {output}")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
