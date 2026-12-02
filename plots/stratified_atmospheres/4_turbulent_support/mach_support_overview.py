"""Overview of the Mach-dependence runs in the (xi, M Fr (r_c/L)^{-1/3}) plane.

The <v_infall> panel of mach_support_regime_plane.py, for presentation: points are coloured by
<v_infall> / (g t_grow) on a logarithmic scale (zero or negative infall at the bottom of the
colour bar), marked by cloud size r_cl/H, and the plane is split by the cube-root line
("eddy trapping") into a no-infall half above and an infall half below; the linear model
Fr = chi r_c/L is the "infall drag" line.

Runs, exclusions and <v_infall> windows are those of mach_support_regime_plane.py with the
settings exported from its .html page.

H: the formula H = gamma k T / (mbar g) overestimates the hot-gas scale height of the initial
isothermal atmosphere by gamma (measured -dy/dln rho = 0.604 H_formula at t = 0 in m0.21/r10_k1p5),
so every run uses H = --h-factor * H_formula (Fr and y scale with H, r_cl/H with 1/H; xi does not
depend on H). Runs in MEASURED_H instead use their hot-gas density scale height measured at the
injection snapshot, with a dashed marker at their --h-factor position.
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
from collections import defaultdict
from pathlib import Path

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import FuncNorm

import mach_support_regime_plane as plane

HERE = Path(__file__).resolve().parent
DEFAULT_SETTINGS = HERE.parent / "common" / "details_run_overview_plot.json"
DEFAULT_OUTPUT = figure_dir(__file__) / "mach_support_overview.png"

CMAP = "vlag_r"  # seaborn's red-white-blue: red no infall, blue infall at g t_grow
RED, BLUE = sns.color_palette("deep")[3], sns.color_palette("deep")[0]
REGION_ALPHA = 0.10
RATIO_FLOOR = 0.03  # bottom of the colour bar in <v_infall> / (g t_grow); smallest real ratio is ~0.045
RATIO_CENTRE = 0.5  # white middle of the (logarithmic) colour bar
GREEN = sns.color_palette("deep")[2]  # L = chi r_cl lines

# --dark: background, foreground (lines, labels, marker edges) and lighter region colours.
DARK_BACKGROUND = "none"  # transparent, so the slide background shows through
DARK = {"fg": "0.88", "edge": "0.9", "legend_bar": "0.35", "region_alpha": 0.16,
        "red": sns.color_palette("muted")[3], "blue": sns.color_palette("muted")[0], "green": sns.color_palette("muted")[2]}
LIGHT = {"fg": "0.2", "edge": "black", "legend_bar": "0.85", "region_alpha": REGION_ALPHA,
         "red": RED, "blue": BLUE, "green": GREEN}

# Cloud-size markers by r_cl/H: bin edges and markers, smallest clouds first. The families sit at
# r_cl/H = 7e-4 (r10), 7e-3 (r50) and 7e-2 (r500, r5000); L_drive-scan runs fall in between.
SIZE_EDGES = (2.3e-3, 2.3e-2)
SIZE_MARKERS = ("s", "^", "o")

H_FACTOR = 0.6  # 1 / gamma: isothermal scale height kT / (mbar g) over the gamma k T / (mbar g) formula
# Hot-gas (T > 5e5 K) density scale height -dy/dln<rho> over H_formula, measured at the last
# snapshot before injection, fitted over the box outside the sponge layers.
MEASURED_H = {}

# Proposed runs, drawn as dashed open markers: label, target M_inj, kpeak, r_cl / H_formula. For the
# standard box (L_x1 = 48 r_cl) r_cl/L = kpeak/48, so xi = M (kpeak/48)^{2/3} and y = xi M H/r_cl.
CANDIDATES = [
    # ("m0.11/r10_k8", 0.1, 8.0, 5.0 / 6918.3),  # same (xi, y) via kpeak = 8 instead of Sigma
    # ("m0.275/r10_Sigma314", 0.25, 2.0, 5.0 / 2750.0),  # run: kpeak = 2, Sigma = 2.52 x 125 -> H / 2.52
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", default=plane.DEFAULT_PATHS_FILE, help="Run list (only used when recomputing)")
    parser.add_argument("--cache", type=Path, default=plane.DEFAULT_CACHE, help="Shared measurement cache")
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS,
                        help="Exclusions and <v_infall> windows exported from the .html page")
    parser.add_argument("--cube-root-const", type=float, default=1.0)
    parser.add_argument("--no-candidates", action="store_true", help="Do not draw CANDIDATES")
    parser.add_argument("--h-factor", type=float, default=H_FACTOR, help="H / H_formula for every run")
    parser.add_argument("--dark", action="store_true", help="Dark background (default output gets _dark)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        args.output = DEFAULT_OUTPUT.with_stem(DEFAULT_OUTPUT.stem + "_dark") if args.dark else DEFAULT_OUTPUT
    return args


def overview_rows(args):
    """Plotted runs with xi, y, <v_infall> / (g t_grow) and r_cl/H, after the settings."""
    settings = plane.load_settings(args.settings)
    rows = []
    for item in plane.load_or_measure(args.paths, args.cache, recompute=False):
        if item["run"] in settings["excluded"]:
            continue
        coordinates = plane.plane_coordinates(item)
        if coordinates["mach"] < 1e-3:  # undriven runs: xi = y = 0
            continue
        h_factor = MEASURED_H.get(item["run"], args.h_factor)
        coordinates = {**coordinates, "froude": coordinates["froude"] * h_factor, "y": coordinates["y"] * h_factor,
                       "r_over_H": coordinates["r_over_H"] / h_factor,
                       "y_constant_h": coordinates["y"] * args.h_factor, "measured_h": item["run"] in MEASURED_H}
        override = settings["overrides"].get(item["run"], {})
        velocity = (plane.window_mean_velocity(item, override["vwin"]) if override.get("vwin")
                    else float(item["mean_infall_velocity_kms"]))
        tgrow_myr = override.get("tgrow_myr") or float(item["tgrow_myr"])
        g_tgrow = coordinates["g"] * tgrow_myr * u.Myr.to("s") / 1e5  # km/s
        rows.append({**coordinates, "run": item["run"], "label": "/".join(Path(item["run"]).parts[-2:]),
                     "velocity": velocity, "g_tgrow": g_tgrow, "ratio": velocity / g_tgrow})
        print(f"{rows[-1]['label']}: <v>={velocity:.3g} km/s, g t_grow={g_tgrow:.3g} km/s "
              f"(t_grow={tgrow_myr:.3g} Myr), ratio={rows[-1]['ratio']:.3g}, r_cl/H={coordinates['r_over_H']:.3g}")
    return rows


def size_bin(r_over_h):
    return int(np.searchsorted(SIZE_EDGES, r_over_h))


def power_of_ten(value):
    """Nearest power of ten, e.g. 7e-4 -> 10^-3."""
    return rf"$10^{{{int(np.round(np.log10(value)))}}}$"


def log_two_slope_norm(vmin, centre, vmax):
    """Logarithmic colour scale with `centre` in the middle: vmin..centre and centre..vmax each fill
    half the colour bar (TwoSlopeNorm in log space)."""
    a, c, b = np.log(vmin), np.log(centre), np.log(vmax)

    def forward(v):
        logv = np.log(np.asarray(v, dtype=float))
        return np.where(logv < c, 0.5 * (logv - a) / (c - a), 0.5 + 0.5 * (logv - c) / (b - c))

    def inverse(t):
        t = np.asarray(t, dtype=float)
        return np.exp(np.where(t < 0.5, a + 2.0 * t * (c - a), c + (2.0 * t - 1.0) * (b - c)))

    return FuncNorm((forward, inverse), vmin=vmin, vmax=vmax)


def size_legend(ax, rows, theme):
    """Tiny bar of r_cl/H with a tick at each size bin and that bin's marker under the tick."""
    values = np.array([row["r_over_H"] for row in rows])
    bins = np.array([size_bin(value) for value in values])
    centres = [(index, float(np.exp(np.mean(np.log(values[bins == index]))))) for index in range(len(SIZE_MARKERS))
               if np.any(bins == index)]
    bar = ax.inset_axes([0.60, 0.12, 0.36, 0.018])
    bar.set_xscale("log")
    bar.set_xlim(0.4 * min(c for _, c in centres), 2.5 * max(c for _, c in centres))
    bar.set_ylim(0, 1)
    bar.axvspan(*bar.get_xlim(), color=theme["legend_bar"], zorder=0)
    bar.set_yticks([])
    bar.grid(False)
    bar.minorticks_off()
    bar.tick_params(axis="x", which="both", direction="inout", top=False, bottom=True, labelbottom=False,
                    labeltop=True, labelsize=11, length=6, pad=1)
    bar.set_xticks([c for _, c in centres])
    bar.set_xticklabels([power_of_ten(c) for _, c in centres])
    bar.set_title(r"$r_{\rm cl}/H$", fontsize=13, pad=14)
    for index, centre in centres:
        bar.plot(centre, -2.6, marker=SIZE_MARKERS[index], ms=9, color="0.7", mec=theme["edge"], mew=0.8,
                 clip_on=False, transform=bar.get_xaxis_transform())
    return bar


def label_along(ax, x, line, text, colour, offset, ha="left", va="bottom", bbox=None):
    """Text along the line y = line(x) at x, rotated to its on-screen slope."""
    xs = np.array([x, 1.2 * x])
    screen = ax.transData.transform(np.column_stack([xs, line(xs)]))
    angle = np.degrees(np.arctan2(*(screen[1] - screen[0])[::-1]))
    return ax.annotate(text, (x, line(x)), xytext=offset, textcoords="offset points", rotation=angle,
                rotation_mode="anchor", color=colour, fontsize=15, ha=ha, va=va, bbox=bbox)


def draw(args):
    """The overview figure and its artists by group, for building it up step by step (mach_support_overview_slides.py):
    axis_labels, regions, region_labels, trapping, drag, stokes, points, colorbar, size_legend."""
    groups = defaultdict(list)
    plt.style.use("custom_plot")
    theme = DARK if args.dark else LIGHT
    if args.dark:
        plt.rcParams.update({key: DARK_BACKGROUND for key in ("figure.facecolor", "axes.facecolor", "savefig.facecolor")})
        plt.rcParams.update({key: theme["fg"] for key in ("text.color", "axes.labelcolor", "axes.edgecolor",
                                                          "xtick.color", "ytick.color")})
    rows = overview_rows(args)

    xi = np.array([row["xi"] for row in rows])
    y = np.array([row["y"] for row in rows])
    ratio = np.array([row["ratio"] for row in rows])
    chi = float(np.median([row["chi"] for row in rows]))

    # Geometric colour scale; zero and negative infall sit below vmin, drawn in the bottom colour.
    # So do runs whose cold mass never grows (t_grow ~ 1e12 Myr, ratio ~ 1e-12 at <v> ~ 0).
    norm = log_two_slope_norm(RATIO_FLOOR, RATIO_CENTRE, max(1.0, ratio.max()))
    cmap = sns.color_palette(CMAP, as_cmap=True).copy()
    cmap.set_under(cmap(0.0))
    colour_values = np.where(ratio >= RATIO_FLOOR, ratio, 0.5 * RATIO_FLOOR)
    for row in rows:
        if 0 < row["ratio"] < RATIO_FLOOR:
            print(f"{row['label']}: ratio {row['ratio']:.2g} below {RATIO_FLOOR:g}, shown in the <= 0 colour")

    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    x_range = (0.5 * xi.min(), 2.0 * xi.max())
    y_range = (0.3 * y.min(), 3.0 * y.max())
    cube_root = args.cube_root_const

    groups["regions"] += [ax.axhspan(cube_root, y_range[1], color=theme["red"], alpha=theme["region_alpha"], lw=0, zorder=0),
                          ax.axhspan(y_range[0], cube_root, color=theme["blue"], alpha=theme["region_alpha"], lw=0, zorder=0)]
    groups["trapping"].append(ax.axhline(cube_root, color=theme["fg"], ls="--", lw=2, zorder=1))
    x_line = np.geomspace(*x_range, 200)
    groups["drag"] += ax.plot(x_line, chi * x_line, color=theme["fg"], ls="-", lw=2, zorder=1)  # Fr = chi r_c/L: y = chi xi
    # L = chi r_cl: y = chi^{2/3} xi^2 / (r_cl/H), one line per cloud-size family (r_cl/H shared by
    # at least plane.L_CHI_MIN_RUNS runs), each marked with that family's symbol where it leaves the top.
    r_over_h = [float(f"{row['r_over_H']:.3g}") for row in rows]
    families = [value for value in sorted(set(r_over_h)) if r_over_h.count(value) >= plane.L_CHI_MIN_RUNS]
    l_chi = lambda x, value: chi**(2.0 / 3.0) * x**2 / value
    for value in families:
        groups["stokes"] += ax.plot(x_line, l_chi(x_line, value), color=theme["green"], ls=":", lw=2.2, zorder=1)
        # near the top of the panel, or slid down the line to stay inside the right edge
        x_mark = min(np.sqrt(y_range[1] / 2.5 * value / chi**(2.0 / 3.0)), x_range[1] / 1.15)
        if x_range[0] < x_mark:
            groups["stokes"] += ax.plot(x_mark, l_chi(x_mark, value), marker=SIZE_MARKERS[size_bin(value)], ms=8,
                                        color="0.7", mec=theme["green"], mew=1.5, ls="", zorder=2)

    for index, marker in enumerate(SIZE_MARKERS):
        selected = np.array([size_bin(row["r_over_H"]) == index for row in rows])
        if np.any(selected):
            scatter = ax.scatter(xi[selected], y[selected], c=colour_values[selected], cmap=cmap, norm=norm,
                                 marker=marker, s=110, linewidths=0.9, edgecolors=theme["edge"], zorder=3)
            groups["points"].append(scatter)
    for label, mach, kpeak, r_over_h_formula in ([] if args.no_candidates else CANDIDATES):
        r_over_h = r_over_h_formula / args.h_factor
        x_value = mach * (kpeak / 48.0) ** (2.0 / 3.0)
        y_value = x_value * mach / r_over_h
        groups["points"].append(ax.scatter(x_value, y_value, marker=SIZE_MARKERS[size_bin(r_over_h)], s=110,
                                           facecolors="none", edgecolors=theme["fg"], linewidths=1.4, linestyles="--",
                                           zorder=3))
        groups["points"].append(ax.annotate(rf"proposed: {label}" "\n" rf"($\mathcal{{M}}={mach:g}$, $k={kpeak:g}$)", (x_value, y_value),
                    xytext=(0, -14), textcoords="offset points", fontsize=10, ha="center", va="top"))
        print(f"candidate {label}: xi={x_value:.4g}, y={y_value:.4g}, r_cl/H={r_over_h:.3g}")
    for row, x_value, y_value in zip(rows, xi, y):
        if row["measured_h"]:  # dashed ghost at the --h-factor position
            marker = SIZE_MARKERS[size_bin(row["r_over_H"])]
            groups["points"].append(ax.scatter(x_value, row["y_constant_h"], marker=marker, s=110, facecolors="none",
                                               edgecolors="0.4", linewidths=1.2, linestyles="--", zorder=2))
            groups["points"].append(ax.annotate(rf"measured $H$" "\n" rf"(dashed: ${args.h_factor:g}\,H$)", (x_value, y_value), xytext=(-10, 0),
                        textcoords="offset points", fontsize=10, ha="right", va="center"))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*x_range)
    ax.set_ylim(*y_range)
    ax.set_xlabel(r"$\xi = \mathcal{M}\,(r_{\rm cl}/L)^{2/3}$")
    ax.set_ylabel(r"$\mathcal{M}\,\mathrm{Fr}\,(r_{\rm cl}/L)^{-1/3}$")
    ax.grid(False)
    groups["axis_labels"] += [ax.xaxis.label, ax.yaxis.label]

    colorbar = fig.colorbar(scatter, ax=ax, pad=0.02, extend="min", extendfrac=0.05)
    colorbar.set_label(r"$\langle v_{\rm infall}\rangle / v_{\rm terminal}$")  # v_terminal = g t_grow
    ticks = [t for t in (0.1, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0) if norm.vmin <= t <= norm.vmax]
    colorbar.set_ticks(ticks)
    colorbar.set_ticklabels([f"{t:g}" for t in ticks])
    colorbar.ax.minorticks_off()
    colorbar.ax.text(1.25, -0.045, r"$\leq 0$", transform=colorbar.ax.transAxes, ha="left", va="center", fontsize=18)
    groups["colorbar"].append(colorbar.ax)

    fig.canvas.draw()  # line labels need the final axes geometry for their angle
    groups["trapping"].append(label_along(ax, x_range[1] / 1.08, lambda x: np.full_like(x, cube_root),
                                          "``eddy'' trapping", theme["fg"], (0, -5), ha="right", va="top"))
    # below the line: the right-most L = chi r_cl line crosses just above it
    groups["drag"].append(label_along(ax, x_range[1] / 1.08, lambda x: chi * x, "infall drag", theme["fg"], (0, -5),
                                      ha="right", va="top"))
    if families:  # on the top-left L = chi r_cl line, ending below its size marker
        top_left = families[0]
        groups["stokes"].append(label_along(ax, np.sqrt(y_range[1] / 8.0 * top_left / chi**(2.0 / 3.0)),
                                            lambda x: l_chi(x, top_left), "``Stokes'' drag", theme["green"], (0, 4),
                                            ha="right"))
    groups["region_labels"] += [
        ax.text(0.03, 0.96, r"\textbf{no infall}", transform=ax.transAxes, color=theme["red"], fontsize=24, ha="left", va="top"),
        ax.text(0.03, 0.04, r"\textbf{infall}", transform=ax.transAxes, color=theme["blue"], fontsize=24, ha="left", va="bottom")]
    groups["size_legend"].append(size_legend(ax, rows, theme))
    return fig, groups


def main():
    args = parse_args()
    fig, _ = draw(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
