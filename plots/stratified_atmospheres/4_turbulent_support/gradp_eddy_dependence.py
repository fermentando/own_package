"""Dependence of grad P_eddy / F_grav on Mach, H/L and r_c/L, one parameter at a time.

grad P_eddy / F_grav is variance_gradient_over_g from the fitted-t_grow regime-plane cache
(|d<w'^2>/dx2| / |g| in the central r_cl^2 column, hot gas, snapshots ~30-39). Each panel
varies one parameter and connects runs whose other two parameters are fixed: H/L and r_c/L
must match exactly (they are set by the setup) and Mach is treated as fixed within a group
when all its runs lie within MACH_TOLERANCE of each other. Undriven runs (M = 0) are left out.
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import pickle
import re
from pathlib import Path

import h5py

import matplotlib.pyplot as plt
import numpy as np

import utils as ut

ut.AthenaPKInputFileReader.save = lambda self: None  # never rewrite run inputs

from mach_support_regime_plane import measured_coordinates  # noqa: E402

PLOTS_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = Path.home() / "Analysis" / "mach_support_10snap_vs_infall_tgrowfit.pkl"
# Support terms of the varying_L_over_r runs (H/L = 5.77, r_c/L = 0.08-1.25), same measurement.
DEFAULT_EXTRA = Path.home() / "Analysis" / "varying_L_over_r_support.pkl"
MACH_EXPONENT = 2.0
# Support measured ~30-40 t_eddy into decaying turbulence (driving overshoot), unlike the others
# (3-4 t_eddy): shown, but kept out of the r_c/L series fits.
DECAYING_RUNS = ("m2/r500_Fr0p1_v2",)  # last panel shows grad P / F_grav / M^MACH_EXPONENT to remove the Mach drift
MACH_TOLERANCE = 1.25  # max/min Mach within a "fixed Mach" group
GROUP_MARKERS = {"r50_r10": "s", "r500": "o", "r5000": "D", "varying_L": "^"}
PARAMETERS = {
    "mach": r"$\mathcal{M}_{\rm inj}$",
    "h_over_l": r"$H/L$",
    "rc_over_l": r"$r_{\rm c}/L$",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--extra", type=Path, default=DEFAULT_EXTRA)
    parser.add_argument("--output", type=Path,
                        default=figure_dir(__file__) / "gradp_eddy_vs_mach_HL_rcL.png")
    return parser.parse_args()


def mach_clusters(rows):
    """Split rows (sorted by Mach) into groups whose Mach values agree within MACH_TOLERANCE."""
    rows = sorted(rows, key=lambda row: row["mach"])
    clusters, current = [], []
    for row in rows:
        if current and row["mach"] > MACH_TOLERANCE * current[0]["mach"]:
            clusters.append(current)
            current = []
        current.append(row)
    if current:
        clusters.append(current)
    return clusters


def controlled_series(rows, varying):
    """Groups in which only `varying` changes (H/L, r_c/L exact; Mach within tolerance)."""
    fixed_setup = [key for key in ("h_over_l", "rc_over_l") if key != varying]
    groups = {}
    for row in rows:
        groups.setdefault(tuple(round(row[key], 4) for key in fixed_setup), []).append(row)
    series = []
    for key, members in groups.items():
        candidates = [members] if varying == "mach" else mach_clusters(members)
        for candidate in candidates:
            if len({round(row[varying], 4) for row in candidate}) >= 2:
                series.append((dict(zip(fixed_setup, key)), sorted(candidate, key=lambda row: row[varying])))
    return series


def mach_drive(run):
    snapshot = sorted(Path(run).glob("out/parthenon.prim.[0-9]*.phdf"))[0]
    with h5py.File(snapshot, "r") as handle:
        text = handle["Input"].attrs["File"]
    text = text.decode() if isinstance(text, bytes) else str(text)
    return float(re.search(r"^\s*Mach_drive\s*=\s*(\S+)", text, flags=re.MULTILINE).group(1))


def plot_size_panel(ax, rows):
    """grad P / F_grav / M^MACH_EXPONENT against r_c/L for runs sharing H/L and Mach_drive."""
    groups = {}
    for row in rows:
        if row["name"] in DECAYING_RUNS:
            continue
        groups.setdefault((round(row["h_over_l"], 4), row["mach_drive"]), []).append(row)
    for row in rows:
        if row["name"] in DECAYING_RUNS:
            ax.scatter(row["rc_over_l"], row["gradp"] / row["mach"]**MACH_EXPONENT, marker="o", s=70,
                       facecolors="white", edgecolors="0.3", linewidths=1.8, zorder=3,
                       label=rf"{row['name'].replace('_', '-')}: sampled in decaying turbulence, not fitted")
    index = 0
    for (h_over_l, drive), members in sorted(groups.items()):
        if len({round(row["rc_over_l"], 4) for row in members}) < 2:
            continue
        members = sorted(members, key=lambda row: row["rc_over_l"])
        x = np.array([row["rc_over_l"] for row in members])
        y = np.array([row["gradp"] / row["mach"]**MACH_EXPONENT for row in members])
        slope = np.polyfit(np.log10(x), np.log10(y), 1)[0]
        colour = f"C{index % 10}"
        index += 1
        machs = [row["mach"] for row in members]
        ax.plot(x, y, "-", color=colour, lw=1.5, alpha=0.8,
                label=rf"$H/L={h_over_l:.3g}$, $\mathcal{{M}}_{{\rm drive}}={drive:g}$ "
                      rf"($\mathcal{{M}}={min(machs):.2f}$-${max(machs):.2f}$): slope ${slope:.2f}$")
        for row, y_value in zip(members, y):
            ax.scatter(row["rc_over_l"], y_value, marker=GROUP_MARKERS[row["group"]], s=60,
                       color=colour, edgecolors="black", linewidths=0.6, zorder=3)
        print(f"   r_c/L series H/L={h_over_l:.3g}, Mach_drive={drive:g}: slope {slope:.2f}; "
              + ", ".join(f"{row['name']} ({row['rc_over_l']:.3g} -> {v:.3g})" for row, v in zip(members, y)))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(PARAMETERS["rc_over_l"])
    ax.set_ylabel(rf"$\left.\nabla P_{{\rm eddy}}\right|_{{r_{{\rm cloud}}}}/F_{{\rm grav}}\,/\,\mathcal{{M}}^{{{MACH_EXPONENT:g}}}$")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, loc="best")
    ax.set_title(rf"varying $r_{{\rm c}}/L$ at fixed $H/L$ (Mach divided out)", fontsize=12)


def series_label(fixed, members, varying):
    parts = []
    if "h_over_l" in fixed:
        parts.append(rf"$H/L={fixed['h_over_l']:.3g}$")
    if "rc_over_l" in fixed:
        parts.append(rf"$r_{{\rm c}}/L={fixed['rc_over_l']:.3g}$")
    if varying != "mach":
        machs = [row["mach"] for row in members]
        parts.append(rf"$\mathcal{{M}}\approx{np.mean(machs):.2f}$")
    return ", ".join(parts)


def main():
    args = parse_args()
    with args.cache.open("rb") as handle:
        results = pickle.load(handle)
    if args.extra.is_file():
        with args.extra.open("rb") as handle:
            results = results + [{**item, "cloud_size_group": "varying_L"} for item in pickle.load(handle)]
    rows = []
    for item in results:
        coordinates = measured_coordinates(item["run"])
        if coordinates["mach"] <= 1e-3:
            continue
        rows.append({
            "name": "/".join(Path(item["run"]).parts[-2:]), "group": item["cloud_size_group"],
            "mach": coordinates["mach"], "h_over_l": coordinates["froude"] / coordinates["mach"],
            "rc_over_l": coordinates["size_ratio"], "gradp": float(item["variance_gradient_over_g"]),
            "mach_drive": mach_drive(item["run"]),
        })

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), constrained_layout=True)
    axes[1].sharey(axes[0])
    plot_size_panel(axes[2], rows)
    for ax, varying in zip(axes[:2], ("mach", "h_over_l")):
        series = controlled_series(rows, varying)
        print(f"{varying}: {len(series)} controlled series")
        for index, (fixed, members) in enumerate(series):
            colour = f"C{index % 10}"
            x = [row[varying] for row in members]
            y = [row["gradp"] for row in members]
            ax.plot(x, y, "-", color=colour, lw=1.5, alpha=0.8, label=series_label(fixed, members, varying))
            for row in members:
                ax.scatter(row[varying], row["gradp"], marker=GROUP_MARKERS[row["group"]], s=60,
                           color=colour, edgecolors="black", linewidths=0.6, zorder=3)
            print("   " + series_label(fixed, members, varying).replace("$", "") + ": "
                  + ", ".join(f"{row['name']} ({row[varying]:.3g} -> {row['gradp']:.3g})" for row in members))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(PARAMETERS[varying])
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7.5, loc="best")
        ax.set_title(f"varying {PARAMETERS[varying]}, others fixed", fontsize=12)
    axes[0].set_ylabel(r"$\left.\nabla P_{\rm eddy}\right|_{r_{\rm cloud}}/F_{\rm grav}$")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
