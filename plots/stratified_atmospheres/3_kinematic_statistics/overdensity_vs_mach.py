"""Cold-gas overdensity against injection Mach number, from the snapshot columns of a tgrow_vs_mach.py --html page.

At the snapshot each run's cold-gas columns use (--area-tgrow t_grow after the fit start or injection), cold gas
T < sqrt(T_cloud T_hot), every cold cell is compared with the hot gas at its own height, chi = rho / rho_hot(y), with
rho_hot(y) the mean density of the hot gas (T > HOT_FRACTION T_hot) in its x2 cell layer (tgrow_vs_mach.cold_surface):
    left:  mass-weighted mean of chi (the page's overdensity column)
    right: volume-weighted median of chi (the median over the cold cells)
Markers and colours as in the t_grow-Mach panel; the comparison runs are red.
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

import tgrow_vs_mach as tv  # noqa: E402

FIGURES = figure_dir(__file__)
TGROW_PAGE = step_figure_dir("5_growth", "tgrow_fit") / "tgrow_vs_mach.html"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--page", type=Path, default=TGROW_PAGE,
                        help="tgrow_vs_mach.py --html page whose snapshot columns to plot")
    parser.add_argument("--output", type=Path, default=None, help="default: <page>_overdensity.png")
    return parser.parse_args()


def page_points(page):
    text = page.read_text()
    start = text.index("const DATA = ") + len("const DATA = ")
    data, _ = json.JSONDecoder().raw_decode(text[start:])
    return data


def main():
    args = parse_args()
    data = page_points(args.page)
    points = [p for p in data["points"] if p.get("area") and p["area"]["late"].get("overdensity_median_volume")]
    if not points:
        raise SystemExit(f"{args.page} has no rho_hot(y) overdensities; rerun tgrow_vs_mach.py --html")
    ratio = np.array([p["rcl_over_H"] for p in points])
    norm, cmap = LogNorm(ratio.min(), ratio.max()), plt.get_cmap("viridis")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True, constrained_layout=True)
    for ax, key, title in ((axes[0], "overdensity", r"mass-weighted mean $\chi = \rho/\rho_{\rm hot}(y)$"),
                           (axes[1], "overdensity_median_volume", r"volume-weighted median $\chi = \rho/\rho_{\rm hot}(y)$")):
        for p in points:
            value = p["area"]["late"][key]
            colour = tv.COMPARE_COLOUR if p.get("compare") else cmap(norm(p["rcl_over_H"]))
            reached = p["area"]["reached"]
            ax.scatter(p["mach"], value, marker=tv.GROUP_MARKERS[p["group"]], s=80, zorder=3,
                       facecolors=colour if reached else "white", edgecolors="black" if reached else colour,
                       linewidths=0.7 if reached else 2.0)
            ax.annotate(p["label"], (p["mach"], value), xytext=(5, 3), textcoords="offset points", fontsize=6.5)
        ax.axhline(100, color="0.4", ls=":", lw=1.2, label=r"$\chi = 100$ (initial)")
        ax.axhline(1, color="0.4", ls="--", lw=0.8)
        ax.set_yscale("log")
        ax.set_xlabel(r"$\mathcal{M}_{\rm inj}$")
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel(r"$\chi$  ($\rho_{\rm hot}(y)$: mean of $T > 0.5\,T_{\rm hot}$ in the cell's $x_2$ layer)")
    for group, marker in tv.GROUP_MARKERS.items():
        if any(p["group"] == group for p in points):
            axes[0].scatter([], [], marker=marker, color="0.6", edgecolors="black", label=tv.GROUP_LABELS[group])
    axes[0].scatter([], [], marker="o", facecolors="white", edgecolors="0.4", linewidths=2.0,
                    label=rf"no snapshot within 0.5 $t_{{\rm grow}}$ of {data['area_tgrow']:g} $t_{{\rm grow}}$")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes[1], pad=0.02).set_label(r"$r_{\rm cl}/H$")
    fig.suptitle(f"Cold gas (T < " + r"$\sqrt{T_{\rm cl}T_{\rm hot}}$" + f") at {data['area_tgrow']:g} " + r"$t_{\rm grow}$"
                 + " after the fit start (r500, r5000) or injection")
    output = args.output or args.page.with_name(args.page.stem + "_overdensity.png")
    fig.savefig(output, dpi=200)
    print(f"Saved {output}")
    for p in sorted(points, key=lambda p: p["mach"]):
        late = p["area"]["late"]
        print(f"{p['label']:32s} M={p['mach']:.2f}  mass mean={late['overdensity']:.3g} (shell {late['overdensity_shell']:.3g})"
              f"  volume median={late['overdensity_median_volume']:.3g}  v_mix={late['v_mix'] or float('nan'):.3g}")


if __name__ == "__main__":
    main()
