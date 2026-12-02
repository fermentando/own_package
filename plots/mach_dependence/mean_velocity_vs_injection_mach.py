#!/usr/bin/env python3
"""Plot mean cold-gas velocity versus the measured Mach number at injection."""

import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from stratified_box import StratifiedBox


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path_list", type=Path, help="Text file containing one run directory per line")
    parser.add_argument("-o", "--output", type=Path, default=Path("mean_velocity_vs_injection_mach.png"))
    parser.add_argument(
        "--evolution-output",
        type=Path,
        default=Path("infall_velocity_evolution.png"),
        help="Output for the raw infall velocity curves",
    )
    parser.add_argument(
        "--fraction-output",
        type=Path,
        default=Path("infalling_fraction_vs_injection_mach.png"),
        help="Output for the converged/infalling fraction versus Mach",
    )
    parser.add_argument(
        "--cv-output",
        type=Path,
        default=Path("late_time_cv_vs_injection_mach.png"),
        help="Output for the late-time coefficient of variation diagnostic",
    )
    parser.add_argument(
        "--velocity-component",
        choices=("x1", "x2", "x3"),
        default="x2",
        help="Cold-gas velocity component to use (default: x2)",
    )
    parser.add_argument(
        "--until",
        type=float,
        default=None,
        metavar="TIME",
        help="Use data only up to this absolute simulation time (default: all post-injection data)",
    )
    parser.add_argument(
        "--also-radius",
        action="append",
        default=[],
        metavar="RADIUS",
        help=(
            "Also try sibling run directories with this radius label, e.g. r50 or r10. "
            "Can be passed more than once."
        ),
    )
    parser.add_argument(
        "--settle-growth-times",
        type=float,
        default=3.0,
        metavar="N",
        help="Discard raw samples with t < N * tgrow (default: 1)",
    )
    parser.add_argument(
        "--trim-end-fraction",
        type=float,
        default=0.05,
        metavar="F",
        help="Fraction of the end of each run to discard before analysis (default: 0.05)",
    )
    parser.add_argument(
        "--tail-fraction",
        type=float,
        default=0.25,
        metavar="F",
        help="Fraction of the trimmed post-transient history used for convergence classification (default: 0.25)",
    )
    parser.add_argument(
        "--cv-threshold",
        type=float,
        default=0.25,
        metavar="CV",
        help="Classify as converged/infalling when late-time std/abs(mean) is below this value (default: 0.25)",
    )
    parser.add_argument(
        "--cv-floor",
        type=float,
        default=1.0,
        metavar="KM_S",
        help="Minimum denominator for late-time CV in km/s (default: 1)",
    )
    parser.add_argument("--title", default=None)
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def read_paths(filename):
    paths = []
    for raw_line in filename.expanduser().read_text().splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if line:
            paths.append(Path(line).expanduser())
    return paths


def input_value(filename, key):
    pattern = re.compile(rf"^\s*{re.escape(key)}\s*=\s*([^#\s]+)")
    for line in filename.read_text().splitlines():
        match = pattern.match(line)
        if match:
            return float(match.group(1))
    raise ValueError(f"{key!r} not found in {filename}")


def history_columns(filename):
    with filename.open() as stream:
        for line in stream:
            if line.startswith("# [1]="):
                return re.findall(r"\[\d+\]=(\S+)", line)
    raise ValueError(f"history column header not found in {filename}")


def radius_label(run_dir, input_file):
    for part in reversed(run_dir.parts):
        if re.fullmatch(r"r\d+(?:\.\d+)?(?:_.+)?", part):
            return part.split("_", 1)[0]
    try:
        radius = input_value(input_file, "r_cloud_inserted")
    except (FileNotFoundError, ValueError):
        return "unknown radius"
    return f"r{radius:g}"


def normalize_radius_label(radius):
    radius = str(radius)
    return radius if radius.startswith("r") else f"r{radius}"


def expand_radius_paths(paths, radius_labels):
    expanded = []
    seen = set()
    targets = [normalize_radius_label(radius) for radius in radius_labels]
    for path in paths:
        candidates = [path]
        parts = list(path.parts)
        radius_index = None
        for index in range(len(parts) - 1, -1, -1):
            if re.fullmatch(r"r\d+(?:\.\d+)?(?:_.+)?", parts[index]):
                radius_index = index
                break
        if radius_index is not None:
            for target in targets:
                target_parts = parts.copy()
                target_parts[radius_index] = target
                candidates.append(Path(*target_parts))
        for candidate in candidates:
            key = str(candidate)
            if key not in seen:
                seen.add(key)
                expanded.append(candidate)
    return expanded


def extract_point(run_dir, component, until, settle_growth_times, trim_end_fraction, tail_fraction, cv_threshold, cv_floor):
    input_file = run_dir / "strat.in"
    if not input_file.is_file():
        input_file = run_dir / "turbulence.in"
    history_file = run_dir / "out" / "parthenon.out1.hst"

    columns = history_columns(history_file)
    data = np.atleast_2d(np.loadtxt(history_file))
    col = {name: data[:, index] for index, name in enumerate(columns)}

    injection_time = input_value(input_file, "inject_once_at_time")
    sim = StratifiedBox(str(input_file), dir=str(run_dir))
    injection_index = int(np.argmin(np.abs(col["time"] - injection_time)))

    volume = np.prod(
        [
            input_value(input_file, f"x{axis}max") - input_value(input_file, f"x{axis}min")
            for axis in (1, 2, 3)
        ]
    )
    mach_at_injection = col["Ms"][injection_index] / volume

    momentum_name = {"x1": "Mcx1", "x2": "Mcx2", "x3": "Mcx3"}[component]
    mask = (col["time"] >= injection_time) & (col["mc"] > 0.0)
    if until is not None:
        mask &= col["time"] <= until
    if not np.any(mask):
        raise ValueError("no cold-gas history samples in the requested post-injection interval")
    if not 0.0 <= trim_end_fraction < 1.0:
        raise ValueError("trim-end-fraction must be in [0, 1)")

    kept_indices = np.flatnonzero(mask)
    if trim_end_fraction > 0.0:
        trim_count = int(np.floor(trim_end_fraction * kept_indices.size))
        if trim_count > 0:
            kept_indices = kept_indices[:-trim_count]
    if kept_indices.size < 2:
        raise ValueError("fewer than two samples remain after trimming end of run")

    time = col["time"][kept_indices]
    velocity_code = col[momentum_name][kept_indices] / col["mc"][kept_indices]
    code_velocity_kms = (
        input_value(input_file, "code_length_cgs")
        / input_value(input_file, "code_time_cgs")
        / 1.0e5
    )
    # Infall is toward -x2, so report it as a positive speed.
    velocity_kms = -velocity_code * code_velocity_kms
    tgrow = float(sim.t_sc) / float(sim.code_time_cgs)
    time_since_injection = time - injection_time
    terminal_mask = time_since_injection >= settle_growth_times * tgrow
    terminal_time = time_since_injection[terminal_mask] / tgrow
    terminal_velocity = velocity_kms[terminal_mask]
    if terminal_velocity.size < 2:
        raise ValueError(f"fewer than two raw samples after {settle_growth_times:g} tgrow")
    if not 0.0 < tail_fraction <= 1.0:
        raise ValueError("tail-fraction must be in (0, 1]")

    tail_size = max(2, int(np.ceil(tail_fraction * terminal_velocity.size)))
    late_velocity = terminal_velocity[-tail_size:]
    late_mean = float(np.mean(late_velocity))
    late_std = float(np.std(late_velocity))
    late_cv = late_std / max(abs(late_mean), cv_floor)
    converged = bool(late_cv < cv_threshold)
    q16, median, q84 = np.quantile(terminal_velocity, [0.16, 0.5, 0.84])
    vmin = float(np.min(terminal_velocity))
    vmax = float(np.max(terminal_velocity))

    return {
        "mach": float(mach_at_injection),
        "mean_velocity": float(np.mean(terminal_velocity)),
        "velocity_std": float(np.std(terminal_velocity)),
        "median_velocity": float(median),
        "q16_velocity": float(q16),
        "q84_velocity": float(q84),
        "min_velocity": vmin,
        "max_velocity": vmax,
        "late_mean": late_mean,
        "late_std": late_std,
        "late_cv": float(late_cv),
        "converged": converged,
        "radius": radius_label(run_dir, input_file),
        "run_dir": run_dir,
        "raw_time": time_since_injection / tgrow,
        "raw_velocity": velocity_kms,
        "terminal_time": terminal_time,
        "terminal_velocity": terminal_velocity,
    }


def main():
    args = parse_args()
    points = []
    for run_dir in expand_radius_paths(read_paths(args.path_list), args.also_radius):
        try:
            point = extract_point(
                run_dir,
                args.velocity_component,
                args.until,
                args.settle_growth_times,
                args.trim_end_fraction,
                args.tail_fraction,
                args.cv_threshold,
                args.cv_floor,
            )
        except Exception as error:
            print(f"warning: skipping {run_dir}: {error}", file=sys.stderr)
            continue
        points.append(point)
        print(
            f"{run_dir}: {point['radius']}, Mach={point['mach']:.4g}, "
            f"<v_infall>={point['mean_velocity']:.4g} +/- "
            f"{point['velocity_std']:.4g} km/s (stddev, raw samples, "
            f"t/tgrow >= {args.settle_growth_times:g}, "
            f"trim_end={args.trim_end_fraction:g}), "
            f"range=[{point['min_velocity']:.4g}, {point['max_velocity']:.4g}] km/s, "
            f"CV_late={point['late_cv']:.4g}, "
            f"class={'infalling' if point['converged'] else 'oscillating'}"
        )

    if not points:
        raise SystemExit("No valid runs were found.")

    points.sort(key=lambda point: (point["radius"], point["mach"]))
    radii = sorted({point["radius"] for point in points})
    class_colors = {True: "tab:blue", False: "tab:red"}
    class_labels = {True: "infalling/converged", False: "oscillating"}
    marker_cycle = ["o", "s", "^", "D", "P", "X", "v", "<", ">"]
    markers = {radius: marker_cycle[index % len(marker_cycle)] for index, radius in enumerate(radii)}

    fig, ax = plt.subplots(figsize=(7, 5))
    for point in points:
        color = class_colors[point["converged"]]
        marker = markers[point["radius"]]
        if point["converged"]:
            ax.scatter(
                point["mach"],
                point["late_mean"],
                s=70,
                color=color,
                marker=marker,
                edgecolor="k",
                linewidth=0.7,
                alpha=0.95,
            )
        else:
            ax.vlines(
                point["mach"],
                point["q16_velocity"],
                point["q84_velocity"],
                color=color,
                linewidth=4.0,
                alpha=0.35,
            )
            ax.vlines(
                point["mach"],
                point["min_velocity"],
                point["max_velocity"],
                color=color,
                linewidth=1.2,
                alpha=0.8,
            )
            ax.scatter(
                point["mach"],
                point["median_velocity"],
                s=70,
                color=color,
                marker=marker,
                edgecolor="k",
                linewidth=0.7,
                alpha=0.95,
            )
    for converged, label in class_labels.items():
        ax.scatter([], [], color=class_colors[converged], marker="o", label=label)
    for radius in radii:
        ax.scatter([], [], color="0.5", marker=markers[radius], edgecolor="k", label=radius)
    ax.axhline(0.0, color="k", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Mach number at injection")
    ax.set_ylabel("Infalling speed [km s^-1]")
    if args.title:
        ax.set_title(args.title)
    ax.grid(alpha=0.3)
    ax.legend(title="Class / radius", fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output, dpi=300)
    print(f"Saved {args.output}")

    cv_fig, cv_ax = plt.subplots(figsize=(7, 5))
    for point in points:
        cv_ax.scatter(
            point["mach"],
            point["late_cv"],
            s=58,
            color=class_colors[point["converged"]],
            marker=markers[point["radius"]],
            edgecolor="k",
            linewidth=0.7,
        )
    cv_ax.axhline(args.cv_threshold, color="k", linestyle="--", linewidth=1.0, label=f"threshold={args.cv_threshold:g}")
    cv_ax.set_xlabel("Mach number at injection")
    cv_ax.set_ylabel("Late-time CV = std(v_late) / abs(mean(v_late))")
    cv_ax.set_yscale("log")
    cv_ax.grid(alpha=0.3)
    cv_ax.legend(fontsize=8)
    cv_fig.tight_layout()
    cv_fig.savefig(args.cv_output, dpi=300)
    print(f"Saved {args.cv_output}")

    mach_values = sorted({round(point["mach"], 6) for point in points})
    fraction = []
    counts = []
    for mach_value in mach_values:
        group = [point for point in points if round(point["mach"], 6) == mach_value]
        fraction.append(np.mean([point["converged"] for point in group]))
        counts.append(len(group))
    fraction_fig, fraction_ax = plt.subplots(figsize=(7, 5))
    fraction_ax.plot(mach_values, fraction, "o-", color="tab:blue")
    for mach_value, frac, count in zip(mach_values, fraction, counts):
        fraction_ax.annotate(str(count), (mach_value, frac), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    fraction_ax.set_xlabel("Mach number at injection")
    fraction_ax.set_ylabel("Fraction infalling/converged")
    fraction_ax.set_ylim(-0.05, 1.05)
    fraction_ax.grid(alpha=0.3)
    fraction_fig.tight_layout()
    fraction_fig.savefig(args.fraction_output, dpi=300)
    print(f"Saved {args.fraction_output}")

    evolution_fig, evolution_ax = plt.subplots(figsize=(9, 6))
    for point in points:
        evolution_ax.plot(
            point["raw_time"],
            point["raw_velocity"],
            linewidth=1.0,
            alpha=0.8,
            color=class_colors[point["converged"]],
            linestyle="-" if point["converged"] else "--",
            label=f"{class_labels[point['converged']]}, {point['radius']}, M={point['mach']:.3g}",
        )
    evolution_ax.axhline(0.0, color="k", linewidth=0.8, alpha=0.5)
    evolution_ax.axvspan(
        args.settle_growth_times,
        max(point["raw_time"][-1] for point in points),
        color="0.7",
        alpha=0.25,
        label="analysis interval",
    )
    for point in points:
        evolution_ax.axvspan(
            point["terminal_time"][-max(2, int(np.ceil(args.tail_fraction * point["terminal_time"].size)))],
            point["terminal_time"][-1],
            color=class_colors[point["converged"]],
            alpha=0.04,
        )
    evolution_ax.set_xlabel("Time since injection [tgrow]")
    evolution_ax.set_ylabel("Infalling speed [km s^-1]")
    evolution_ax.grid(alpha=0.3)
    evolution_ax.legend(fontsize=6, ncol=2)
    evolution_fig.tight_layout()
    evolution_fig.savefig(args.evolution_output, dpi=300)
    print(f"Saved {args.evolution_output}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
