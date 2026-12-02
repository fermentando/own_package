#!/usr/bin/env python3
"""Plot acceleration versus injection Mach for all r500 runs in a path list."""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tgrow_by_radius_mach import find_input_file, radius_group, read_paths
from velocity_acceleration_evolution import analyze_run


DEFAULT_PATHS = Path(
    "/viper/ptmp/ferhi/InfallTurbulent/mach_dependence.txt"
)
DEFAULT_OUTPUT = Path("acceleration_vs_injection_mach_r500.png")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths_file",
        nargs="?",
        type=Path,
        default=DEFAULT_PATHS,
        help=f"Path list (default: {DEFAULT_PATHS})",
    )
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--smooth-window", type=int, default=10)
    parser.add_argument("--tmin", type=float, default=0.0)
    parser.add_argument("--tmax", type=float, default=10.0)
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        plt.style.use("custom_plot")
    except OSError:
        pass

    results = []
    for run in read_paths(args.paths_file):
        try:
            input_file = find_input_file(run)
            group = radius_group(run, input_file)
            if group not in ("r500", "r50/r10"):
                continue
            results.append(
                (group, run, analyze_run(str(run), args.smooth_window))
            )
        except Exception as exc:
            print(f"Skipping {run}: {exc}", file=sys.stderr)

    if not results:
        raise SystemExit("No valid r500 or r50/r10 runs found.")

    fig, ax = plt.subplots(figsize=(8, 5.5), constrained_layout=True)
    rng = np.random.default_rng(0)
    category_colors = {"r500": "grey", "r50/r10": "tab:blue"}
    labeled_categories = set()
    for run_index, (group, run, result) in enumerate(results):
        time = result["time_tsc"]
        acceleration = result["acceleration_y_cgs"]
        mask = (
            (time >= args.tmin)
            & (time <= args.tmax)
            & np.isfinite(time)
            & np.isfinite(acceleration)
        )
        mach = result["mach"]
        point_count = np.count_nonzero(mask)
        if point_count == 0:
            continue
        jitter_width = max(0.005, 0.01 * abs(mach))
        scattered_mach = mach + rng.normal(0.0, jitter_width, point_count)
        scatter_alpha = min(1.0, 100.0 / point_count)
        ax.scatter(
            scattered_mach,
            acceleration[mask],
            color=category_colors[group],
            alpha=scatter_alpha,
            s=18,
            linewidths=0,
            label=group if group not in labeled_categories else None,
        )
        labeled_categories.add(group)
        mean_acceleration = np.mean(acceleration[mask])
        ax.scatter(
            mach,
            mean_acceleration,
            color="tab:red",
            edgecolor="black",
            marker="D",
            s=65,
            linewidth=0.8,
            zorder=3,
            label="Run average" if run_index == 0 else None,
        )
        print(
            f"{run}: group={group}, Mach={mach:.6g}, points={np.count_nonzero(mask)}, "
            f"mean acceleration={mean_acceleration:.6g}"
        )

    ax.set_xlabel("Mach number at injection")
    ax.set_ylabel(
        r"$|d\mathbf{v}/dt|/(10^{-8}\ {\rm cm\ s^{-2}})$"
    )
    ax.grid(alpha=0.22, which="both")
    ax.legend()
    ax.set_ylim(0.01,10)
    ax.set_yscale("log")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    print(f"Saved to: {args.output}")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
