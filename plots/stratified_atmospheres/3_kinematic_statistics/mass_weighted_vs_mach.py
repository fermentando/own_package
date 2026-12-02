"""Mass-weighted cold-gas quantities against injection Mach number, in one figure.

Three panels from the per-run data embedded in the interactive page written by
tgrow_vs_mach.py --html (no snapshot is re-read):
  l_mass / l_cool, with l_mass = m_cold / (<rho_cold>_mass A_cold) and l_cool = c_s,cold (t_cool r_cl / (M c_s,hot))^1/2
  (= c_s,cold t_2 / chi, t_cool at the initial cloud density and T_cloud);
  the mass-weighted cold-gas overdensity <rho / rho_hot(y)>_mass;
  chi_mass l_mass / v_mix, with the fitted t_grow for comparison.
Straight lines log10(l_mass / l_cool) = a + b M are fitted in each r_cl/H band (see FIT_BANDS).
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

PLOTS_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA = step_figure_dir("5_growth", "tgrow_fit") / "tgrow_vs_mach.html"
DEFAULT_OUTPUT = figure_dir(__file__) / "mass_weighted_vs_mach.png"
GROUP_MARKERS = {"r50_r10": "s", "r500": "o", "r5000": "D"}
GROUP_LABELS = {"r50_r10": r"$r_{\rm cl}=5$--$50$ pc", "r500": r"$r_{\rm cl}=500$ pc", "r5000": r"$r_{\rm cl}=5000$ pc"}
COMPARE_COLOUR = "#d62728"
MYR_PER_PC_OVER_KMS = 3.0857e13 / 3.15576e13
# Runs (label = last two path components) left out of every panel.
DEFAULT_EXCLUDE = ["m2/r500_lambda0p005_centre_so", "m2/r500_noreflection", "m0.8/r500_t1e4", "m0.8/r500_t1e5",
                   "m1.8/r5000"]
# r_cl/H bands for the l_mass / l_cool fits: (label, r_cl/H range, marker group or None for all groups).
FIT_BANDS = [
    (r"$r_{\rm cl}/H \approx 10^{-3}$", (5e-4, 2e-3), None),
    (r"$r_{\rm cl}/H \approx 7\times10^{-3}$ (squares)", (5e-3, 1e-2), "r50_r10"),
    (r"$r_{\rm cl}/H \approx 0.07$", (6.5e-2, 1e-1), None),
]
# Left out of the fits only (still plotted): the M = 0.1 r_cl = 500 pc runs, and m2/r500_Fr0p1_v2, measured at the
# nearest snapshot (none within 0.5 t_grow of the target time).
FIT_EXCLUDE_PREFIXES = ("m0.1/r500", "m2/r500_Fr0p1_v2")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA,
                        help="Page written by tgrow_vs_mach.py --html (its embedded DATA is read)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--exclude", nargs="*", default=DEFAULT_EXCLUDE, metavar="LABEL",
                        help="Runs (e.g. m0.8/r500_t1e4) left out of every panel")
    parser.add_argument("--labels", action="store_true", help="Annotate the points with their run labels")
    return parser.parse_args()


def load_points(path):
    match = re.search(r"^const DATA = (\{.*\});$", path.read_text(), re.M)
    if not match:
        raise ValueError(f"no embedded DATA in {path}")
    return json.loads(match.group(1))["points"]


def ell_over_cool(p):
    late = p["area"]["late"] if p["area"] else {}
    return late["ell_mass_pc"] / p["ell_cool_mass_pc"] if late.get("ell_mass_pc") and p.get("ell_cool_mass_pc") else None


def overdensity(p):
    return p["area"]["late"].get("overdensity") if p["area"] else None


def chi_time(p):
    late = p["area"]["late"] if p["area"] else {}
    if not (late.get("ell_mass_pc") and late.get("v_mix") and late.get("overdensity")):
        return None
    return late["overdensity"] * late["ell_mass_pc"] / late["v_mix"] * MYR_PER_PC_OVER_KMS


def scatter(ax, points, of, norm, cmap, labels):
    """Points coloured by r_cl/H (comparison runs in COMPARE_COLOUR); open where no snapshot lay within
    0.5 t_grow of the target time and the nearest was used."""
    for p in points:
        y = of(p)
        if y is None:
            continue
        colour = COMPARE_COLOUR if p["compare"] else cmap(norm(p["rcl_over_H"]))
        filled = p["area"]["reached"]
        ax.scatter(p["mach"], y, marker=GROUP_MARKERS[p["group"]], s=60, zorder=3,
                   facecolors=colour if filled else "white", edgecolors="black" if filled else colour,
                   linewidths=0.7 if filled else 2.0)
        if labels:
            ax.annotate(p["label"], (p["mach"], y), xytext=(4, 3), textcoords="offset points", fontsize=6)


def fit_bands(ax, points, norm, cmap):
    """log10(l_mass / l_cool) = a + b M through the driven runs of each FIT_BANDS band."""
    for name, (low, high), group in FIT_BANDS:
        used = [p for p in points if not p["compare"] and p["mach"] > 1e-3 and low < p["rcl_over_H"] < high
                and (group is None or p["group"] == group) and not p["label"].startswith(FIT_EXCLUDE_PREFIXES)
                and ell_over_cool(p)]
        if len(used) < 2:
            continue
        mach = np.array([p["mach"] for p in used])
        slope, intercept = np.polyfit(mach, np.log10([ell_over_cool(p) for p in used]), 1)
        line = np.linspace(mach.min(), mach.max(), 50)
        ax.plot(line, 10 ** (intercept + slope * line), color=cmap(norm(np.sqrt(low * high))), lw=2, zorder=2,
                label=rf"{name}: $\log_{{10}} = {intercept:.2f} {slope:+.2f}\,\mathcal{{M}}$ ({len(used)} runs)")
        print(f"{name}: log10(l_mass/l_cool) = {intercept:.3f} + {slope:.3f} M from "
              + ", ".join(p["label"] for p in used))


def main():
    args = parse_args()
    points = [p for p in load_points(args.data) if p["label"] not in args.exclude and p["area"]]
    missing = set(args.exclude) - {p["label"] for p in load_points(args.data)}
    if missing:
        print(f"warning: not in {args.data.name}: {', '.join(sorted(missing))}")
    ratio = np.array([p["rcl_over_H"] for p in points])
    norm, cmap = LogNorm(ratio.min(), ratio.max()), plt.get_cmap("viridis")

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True)
    panels = (
        (ell_over_cool, r"$l_{\rm mass} / c_{s,\rm cold}\,(t_{\rm cool,cl}\, r_{\rm cl} / \mathcal{M} c_{s,\rm hot})^{1/2}$",
         (1.0, r"$l_{\rm mass} = l_{\rm cool}$")),
        (overdensity, r"mass-weighted $\langle \rho / \rho_{\rm hot}(y) \rangle$", (100.0, r"$\chi = 100$ (initial)")),
        (chi_time, r"$\chi_{\rm mass}\, l_{\rm mass} / v_{\rm mix}$ [Myr]", None),
    )
    for ax, (of, ylabel, reference) in zip(axes, panels):
        scatter(ax, points, of, norm, cmap, args.labels)
        if reference:
            ax.axhline(reference[0], color="0.35", ls="--", lw=1, zorder=1, label=reference[1])
        ax.set_yscale("log")
        ax.set_xlabel(r"$\mathcal{M}_{\rm inj}$")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3, which="both")
    fit_bands(axes[0], points, norm, cmap)
    shown = [p for p in points if chi_time(p) is not None]
    axes[2].scatter([p["mach"] for p in shown], [p["tgrow"] for p in shown], marker="_", s=150, color="0.5",
                    linewidths=2, zorder=2, label=r"fitted $t_{\rm grow}$")
    for ax in axes:
        ax.legend(fontsize=8, loc="best")
    # Marker key below the panels, where it hides no point.
    key = [plt.scatter([], [], marker=marker, color="0.6", edgecolors="black", label=GROUP_LABELS[group])
           for group, marker in GROUP_MARKERS.items() if any(p["group"] == group and not p["compare"] for p in points)]
    key += [plt.scatter([], [], marker=GROUP_MARKERS[p["group"]], color=COMPARE_COLOUR, edgecolors="black",
                        label=p["label"]) for p in points if p["compare"]]
    key.append(plt.scatter([], [], marker="o", facecolors="white", edgecolors="0.4", linewidths=2.0,
                           label="nearest snapshot used (none within $0.5\\,t_{\\rm grow}$)"))
    fig.legend(handles=key, loc="outside lower center", ncol=len(key), fontsize=9, frameon=False)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, pad=0.01).set_label(r"$r_{\rm cl}/H$")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
