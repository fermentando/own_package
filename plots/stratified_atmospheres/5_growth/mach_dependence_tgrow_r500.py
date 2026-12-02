#!/usr/bin/env python3
"""Plot the standalone r500 growth-time evolution panel versus injection Mach."""

import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import sys
from pathlib import Path

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

from tgrow_by_radius_mach import (
    RADIUS_GROUPS,
    extract_curve,
    read_paths,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths_file", type=Path, help="Text file with one simulation path per line"
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help=(
            "Output figure path. Default: "
            "~/Figures/StratifiedAtmospheres/5_growth/<paths_file>_tgrow_r500.png"
        ),
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=10,
        help="Rolling-average window for mass and tgrow (default: 10)",
    )
    parser.add_argument(
        "--min-time",
        type=float,
        default=0.0,
        help="Ignore samples earlier than this many code-time units after injection",
    )
    parser.add_argument(
        "--max-time",
        type=float,
        default=None,
        help="Ignore samples later than this many code-time units after injection",
    )
    parser.add_argument(
        "--time-unit",
        choices=("myr", "code"),
        default="myr",
        help="Units for the plotted growth time (default: myr)",
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def default_output(paths_file):
    return figure_dir(__file__) / f"{paths_file.expanduser().stem}_tgrow_r500.png"


def plot_r500(results, output, time_unit):
    mach_values = np.asarray([result["mach"] for result in results], dtype=float)
    finite_mach = mach_values[np.isfinite(mach_values)]
    if finite_mach.size == 0:
        raise SystemExit("No finite Mach values found for color mapping.")
    vmin = float(np.min(finite_mach))
    vmax = float(np.max(finite_mach))
    if np.isclose(vmin, vmax):
        vmin -= 0.5
        vmax += 0.5
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("viridis")

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for result in results:
        if result["group"] != "r500":
            continue
        ax.plot(
            result["time"],
            result["tgrow"],
            color=cmap(norm(result["mach"])),
            alpha=0.85,
            linewidth=3,
        )

    ylabel_unit = "Myr" if time_unit == "myr" else "code units"
    ax.set_xlabel(r"$t$ [Myr]")
    ax.set_ylabel(r"$t_{\rm grow}=m/\dot{m}$" + f" [{ylabel_unit}]")
    ax.set_xlim(left=0, right=400)
    ax.set_ylim(bottom=1, top=1e3)
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.axhline(
        80 * 1e5 / 1e-8 / u.Myr.to("s"),
        color="k",
        linestyle="--",
        alpha=0.5,
        label=r"$t_{\rm grow,\,analytic}$",
    )

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label(r"$\mathcal{M}_{\rm inj}$")
    fig.savefig(output, dpi=300, bbox_inches="tight", transparent=True)
    return fig


def main():
    args = parse_args()
    try:
        plt.style.use("custom_plot")
    except OSError:
        pass

    paths = read_paths(args.paths_file)
    if not paths:
        raise SystemExit("No simulation paths found in paths file.")

    results = []
    for run_dir in paths:
        try:
            curve = extract_curve(run_dir, args)
            if curve is None:
                print(
                    f"Skipping {run_dir}: radius is not one of "
                    f"{', '.join(RADIUS_GROUPS)}"
                )
                continue
            results.append(curve)
        except Exception as exc:
            print(f"Skipping {run_dir}: {exc}", file=sys.stderr)

    if not any(result["group"] == "r500" for result in results):
        raise SystemExit("No valid r500 runs to plot.")

    output = args.output or default_output(args.paths_file)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig = plot_r500(results, output, args.time_unit)
    print(f"Saved to: {output}")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
