#!/usr/bin/env python3
"""Plot the cold-gas mean x2 velocity from primitive snapshots 30 onward."""

import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yt


SNAPSHOT_RE = re.compile(r"parthenon\..*?(\d+)\.phdf$")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dir",
        nargs="?",
        type=Path,
        default=Path.cwd(),
        help="Run directory containing out/ (default: current directory).",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=30,
        help="First snapshot number to include (default: 30).",
    )
    parser.add_argument(
        "--temperature-cut",
        type=float,
        default=1.0e5,
        help="Select gas below this temperature in K (default: 1e5).",
    )
    parser.add_argument(
        "--weight",
        choices=("mass", "volume"),
        default="mass",
        help="Weight used for the average velocity (default: mass).",
    )
    parser.add_argument(
        "--time-unit",
        default="Myr",
        help="yt-compatible output time unit (default: Myr).",
    )
    parser.add_argument(
        "--velocity-unit",
        default="km/s",
        help="yt-compatible velocity unit (default: km/s).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=figure_dir(__file__) / "cold_x2_velocity_vs_time.png",
        help="Output figure (default: ~/Figures/StratifiedAtmospheres/2_cold_gas_dynamics/).",
    )
    parser.add_argument(
        "--table",
        type=Path,
        default=None,
        help="Optional text table (default: output name with .txt suffix).",
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def snapshot_number(path):
    match = SNAPSHOT_RE.search(path.name)
    return int(match.group(1)) if match else None


def find_snapshots(run_dir, start):
    snapshots = []
    for path in (run_dir / "out").glob("parthenon.*.phdf"):
        number = snapshot_number(path)
        if number is not None and number >= start:
            snapshots.append((number, path))
    snapshots.sort(key=lambda item: item[0])
    return snapshots


def first_available_field(ds, candidates):
    available = set(ds.field_list) | set(ds.derived_field_list)
    for field in candidates:
        if field in available:
            return field
    raise KeyError(
        "None of the requested fields are available: "
        + ", ".join(str(field) for field in candidates)
    )


def cold_mean_velocity(snapshot, temperature_cut, weight, time_unit, velocity_unit):
    ds = yt.load(str(snapshot))
    temperature_field = first_available_field(
        ds, (("gas", "temperature"),)
    )
    velocity_field = first_available_field(
        ds,
        (
            ("gas", "velocity_y"),
            ("gas", "velocity_x2"),
            ("gas", "vel2"),
        ),
    )
    weight_field = first_available_field(
        ds,
        (
            (("gas", "cell_mass"), ("gas", "mass"))
            if weight == "mass"
            else (("index", "cell_volume"), ("gas", "cell_volume"))
        ),
    )

    data = ds.all_data()
    temperature = data[temperature_field].to_value("K")
    cold = np.isfinite(temperature) & (temperature < temperature_cut)
    cold_cell_count = int(np.count_nonzero(cold))
    if cold_cell_count == 0:
        return ds.current_time.to_value(time_unit), np.nan, 0

    velocity = data[velocity_field].to_value(velocity_unit)
    weights = data[weight_field]
    valid = cold & np.isfinite(velocity) & np.isfinite(weights)
    if not np.any(valid):
        return ds.current_time.to_value(time_unit), np.nan, cold_cell_count
    weight_sum = np.sum(weights[valid])
    mean_velocity = np.sum(velocity[valid] * weights[valid]) / weight_sum
    return (
        ds.current_time.to_value(time_unit),
        float(mean_velocity),
        cold_cell_count,
    )


def main():
    args = parse_args()
    run_dir = args.run_dir.resolve()
    snapshots = find_snapshots(run_dir, args.start)
    if not snapshots:
        raise SystemExit(
            f"No numbered parthenon.*.phdf snapshots >= {args.start} "
            f"were found in {run_dir / 'out'}"
        )

    rows = []
    for number, snapshot in snapshots:
        print(f"Processing snapshot {number}: {snapshot}", flush=True)
        time, mean_velocity, cold_cell_count = cold_mean_velocity(
            snapshot,
            args.temperature_cut,
            args.weight,
            args.time_unit,
            args.velocity_unit,
        )
        rows.append((number, time, mean_velocity, cold_cell_count))
        print(
            f"  time={time:.6g} {args.time_unit}, "
            f"<v_x2>={mean_velocity:.6g} {args.velocity_unit}, "
            f"cold cells={cold_cell_count}",
            flush=True,
        )

    results = np.asarray(rows, dtype=float)
    table = args.table or args.output.with_suffix(".txt")
    table.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        table,
        results,
        header=(
            f"snapshot time[{args.time_unit}] "
            f"mean_x2_velocity[{args.velocity_unit}] cold_cell_count"
        ),
    )

    fig, ax = plt.subplots(figsize=(7.2, 5.2), constrained_layout=True)
    ax.plot(results[:, 1], results[:, 2], marker="o", lw=1.8)
    ax.axhline(0.0, color="0.4", ls=":", lw=1.2)
    ax.set_xlabel(f"time [{args.time_unit}]")
    ax.set_ylabel(
        rf"$\langle v_2\rangle_{{T<{args.temperature_cut:.0e}\,\rm K}}$ "
        f"[{args.velocity_unit}]"
    )
    ax.grid(alpha=0.25)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, bbox_inches="tight")
    print(f"Saved figure: {args.output}")
    print(f"Saved table:  {table}")
    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
