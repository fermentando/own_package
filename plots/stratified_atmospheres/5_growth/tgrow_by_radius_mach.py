#!/usr/bin/env python3
"""Plot cold-gas growth time evolution in radius-group panels."""

import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import os
import re
import sys
from pathlib import Path

import astropy.units as u

TEXBIN = "/u/ferhi/Packages/texlive/2025/bin/x86_64-linux"
os.environ["PATH"] = TEXBIN + os.pathsep + os.environ["PATH"]

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "athenapk"))

from stratified_box import StratifiedBox
from turbulent_box import TurbulentBox


RADIUS_GROUPS = ("r5000", "r500", "r50/r10", "r5", "r0.5")
EVOLUTION_GROUPS = ("r5000", "r500", "r50/r10")
AVERAGE_START_MYR = {
    "r5000": 100.0,
    "r500": 100.0,
    "r50/r10": 0.0,
    "r5": 0.0,
    "r0.5": 0.0,
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths_file", type=Path, help="Text file with one simulation path per line")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output figure path. Default: ~/Figures/StratifiedAtmospheres/5_growth/<paths_file>_tgrow_by_radius.png",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=10,
        help="Rolling-average window for the mass history and plotted tgrow curve",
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
        help="Units for the plotted growth time; x-axis is always normalized by sim.t_sc",
    )
    parser.add_argument("--show", action="store_true", help="Show the figure after saving")
    return parser.parse_args()


def read_paths(paths_file):
    paths = []
    for raw_line in paths_file.expanduser().read_text().splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if line:
            paths.append(Path(line).expanduser())
    return paths


def input_value(filename, key):
    pattern = re.compile(rf"^\s*{re.escape(key)}\s*=\s*([^#\s]+)")
    for line in Path(filename).read_text().splitlines():
        match = pattern.match(line)
        if match:
            return float(match.group(1))
    raise ValueError(f"{key!r} not found in {filename}")


def history_columns(filename):
    with Path(filename).open() as stream:
        for line in stream:
            if line.startswith("# [1]="):
                return re.findall(r"\[\d+\]=(\S+)", line)
    raise ValueError(f"history column header not found in {filename}")


def load_sim(run_dir, input_file):
    if input_file.name == "strat.in":
        return StratifiedBox(str(input_file), dir=str(run_dir))
    return TurbulentBox(str(input_file), dir=str(run_dir))


def find_input_file(run_dir):
    for name in ("strat.in", "turbulence.in"):
        input_file = run_dir / name
        if input_file.is_file():
            return input_file
    raise FileNotFoundError(f"no strat.in or turbulence.in found in {run_dir}")


def injection_time(input_file, sim):
    for block in ("problem/stratified_box", "problem/turbulence"):
        try:
            return float(sim.reader.get(block, "inject_once_at_time"))
        except Exception:
            pass
    return input_value(input_file, "inject_once_at_time")


def box_volume(input_file):
    return np.prod(
        [
            input_value(input_file, f"x{axis}max") - input_value(input_file, f"x{axis}min")
            for axis in (1, 2, 3)
        ]
    )


def radius_value(run_dir, input_file):
    for part in reversed(run_dir.parts):
        match = re.fullmatch(r"r(\d+(?:\.\d+)?)(?:_.+)?", part)
        if match:
            return float(match.group(1))
    return input_value(input_file, "r_cloud_inserted")


def radius_group(run_dir, input_file):
    radius = radius_value(run_dir, input_file)
    if np.isclose(radius, 5000.0):
        return "r5000"
    if np.isclose(radius, 500.0):
        return "r500"
    if np.isclose(radius, 50.0) or np.isclose(radius, 10.0):
        return "r50/r10"
    if np.isclose(radius, 5.0):
        return "r5"
    if np.isclose(radius, 0.5):
        return "r0.5"
    return None


def smooth(values, window):
    if window <= 1 or len(values) < 2:
        return values
    window = min(window, len(values))
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="same")


def rolling_average(time, values, window):
    if window <= 1 or len(values) < 2:
        return time, values
    window = min(window, len(values))
    kernel = np.ones(window) / window
    averaged = np.convolve(values, kernel, mode="valid")
    offset = window // 2
    return time[offset:offset + averaged.size], averaged


def growth_time_curve(time, mass, smooth_window):
    mass_for_derivative = smooth(mass, smooth_window)
    mdot = np.gradient(mass_for_derivative, time)
    with np.errstate(divide="ignore", invalid="ignore"):
        tgrow = mass / mdot
    valid = np.isfinite(tgrow) & (tgrow > 0)
    if not np.any(valid):
        raise ValueError("no finite positive m/mdot samples")
    return time[valid], tgrow[valid]


def average_after_one_tgrow(time, tgrow):
    first_tgrow = float(np.median(tgrow))
    keep = (time >= 1 * first_tgrow) & (time < 10 * first_tgrow)
    if not np.any(keep):
        raise ValueError("no tgrow samples after one tgrow has elapsed")
    return float(np.mean(tgrow[keep])), float(np.std(tgrow[keep])), int(np.count_nonzero(keep))


def average_after_time(time_myr, tgrow, start_myr):
    keep = time_myr >= start_myr
    if not np.any(keep):
        raise ValueError(f"no tgrow samples at or after {start_myr:g} Myr")
    return (
        float(np.mean(tgrow[keep])),
        float(np.std(tgrow[keep])),
        int(np.count_nonzero(keep)),
    )


def extract_curve(run_dir, args):
    input_file = find_input_file(run_dir)
    radius = radius_value(run_dir, input_file)
    if np.isclose(radius, 10.0):
        radius = 50.0
    group = radius_group(run_dir, input_file)
    if group is None:
        return None

    sim = load_sim(run_dir, input_file)
    history_file = run_dir / "out" / "parthenon.out1.hst"
    columns = history_columns(history_file)
    data = np.atleast_2d(np.loadtxt(history_file))
    col = {name: data[:, index] for index, name in enumerate(columns)}

    t_inj = injection_time(input_file, sim)
    injection_index = int(np.argmin(np.abs(col["time"] - t_inj)))
    mach = float(col["Ms"][injection_index] / box_volume(input_file))

    mask = (col["time"] >= t_inj + args.min_time) & (col["mc"] > 0)
    if args.max_time is not None:
        mask &= col["time"] <= t_inj + args.max_time
    indices = np.flatnonzero(mask)
    if indices.size < 3:
        raise ValueError("fewer than three post-injection cold-gas samples")

    time = col["time"][indices] - t_inj
    mass = col["mc"][indices]
    time_code, tgrow_code = growth_time_curve(time, mass, args.smooth_window)
    time_code, tgrow_code = rolling_average(time_code, tgrow_code, args.smooth_window)
    time_myr = time_code * sim.code_time_cgs / u.Myr.to("s")
    time_tsc = time_myr / (sim.t_sc / u.Myr.to("s"))
    if args.time_unit == "myr":
        tgrow_factor = sim.code_time_cgs / u.Myr.to("s")
    else:
        tgrow_factor = 1.0
    tgrow = tgrow_code * tgrow_factor
    avg_tgrow, std_tgrow, avg_samples = average_after_time(
        time_myr, tgrow, AVERAGE_START_MYR[group]
    )

    return {
        "run": run_dir,
        "group": group,
        "radius": radius,
        "mach": mach,
        "time": time_tsc,
        "tgrow": tgrow,
        "avg_tgrow": avg_tgrow,
        "std_tgrow": std_tgrow,
        "avg_samples": avg_samples,
        "n_samples": int(tgrow_code.size),
        "g": sim.g,
    }


def default_output(paths_file):
    stem = paths_file.expanduser().stem
    return figure_dir(__file__) / f"{stem}_tgrow_by_radius.png"



def plot_results(results, output, time_unit):
    fig = plt.figure(figsize=(15, 8.0), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, height_ratios=(1.0, 0.9))
    axes = [fig.add_subplot(grid[0, column]) for column in range(3)]
    average_ax = fig.add_subplot(grid[1, 0:2])
    radius_ax = fig.add_subplot(grid[1, 2])
    titles = {
        "r5000": r"$r_{\rm cl}=5000$",
        "r500": r"$r_{\rm cl}=500$",
        "r50/r10": r"$r_{\rm cl}=50/10$",
        "r5": r"$r_{\rm cl}=5$",
        "r0.5": r"$r_{\rm cl}=0.5$",
    }
    mach_values = np.array([result["mach"] for result in results])
    finite_mach = mach_values[np.isfinite(mach_values)]
    if finite_mach.size == 0:
        raise SystemExit("No finite Mach values found for color mapping.")
    vmin = float(np.nanmin(finite_mach))
    vmax = float(np.nanmax(finite_mach))
    if np.isclose(vmin, vmax):
        vmin -= 0.5
        vmax += 0.5
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("viridis")

    for ax, group in zip(axes, EVOLUTION_GROUPS):
        group_results = [result for result in results if result["group"] == group]
        for result in group_results:
            tgrow = result["tgrow"]
            time = result["time"]
            print(f"Plotting {result['run']}: group={group}, Mach={result['mach']:.4g}, n={result['n_samples']}")
            if 'm0.5/r5000' in str(result['run']):
                tgrow = tgrow[result['time'] < 6]
                time = result["time"][result['time'] < 6]
            ax.plot(
                time,
                tgrow,
                color=cmap(norm(result["mach"])),
                alpha=0.85,
                linewidth=3,
            )
        ax.set_title(titles[group])
        ax.set_xlabel(r"$(t-t_{\rm inj})/t_{\rm sc}$")
        ax.grid(alpha=0.3)
        reference_growth = 80 * 1e5 / result["g"] / u.Myr.to("s")
        print(f"Reference growth time for {group}: {reference_growth:.3g} Myr")
        ax.set_ylim(bottom=reference_growth/10, top=reference_growth * 100)
        ax.set_yscale("log")
        ax.axhline(reference_growth, color="k", linestyle="--", alpha=0.5, label=r"$t_{\rm grow,\,analytic}$")

    ylabel_unit = "Myr" if time_unit == "myr" else "code units"
    axes[0].set_ylabel(r"$t_{\rm grow}=m/\dot{m}$" + f" [{ylabel_unit}]")
    axes[1].set_xlim(right=12)
    for ax in axes:
        ax.set_xlim(left=0)
    markers = {
        "r5000": "P",
        "r500": "o",
        "r50/r10": "s",
        "r5": "^",
        "r0.5": "D",
    }
    for group in RADIUS_GROUPS:
        group_results = sorted(
            (result for result in results if result["group"] == group),
            key=lambda result: result["mach"],
        )
        if not group_results:
            continue
        start_myr = AVERAGE_START_MYR[group]
        time_label = (
            rf"$t\geq {start_myr:g}$ Myr"
            if start_myr > 0
            else "all post-injection times"
        )
        average_ax.errorbar(
            [result["mach"] for result in group_results],
            [result["avg_tgrow"] for result in group_results],
            yerr=[result["std_tgrow"] for result in group_results],
            marker=markers[group],
            markersize=7,
            linewidth=2,
            capsize=4,
            label=f"{titles[group]}, {time_label}",
        )
    average_ax.set_xlabel(r"$\mathcal{M}_{\rm inj}$")
    average_ax.set_ylabel(r"$\langle t_{\rm grow}\rangle$" + f" [{ylabel_unit}]")
    average_ax.set_yscale("log")
    average_ax.grid(alpha=0.3)
    handles, labels = average_ax.get_legend_handles_labels()
    #fig.legend(
    #    handles,
    #    labels,
    #    loc="lower center",
    #    bbox_to_anchor=(0.5, -0.02),
    #    ncol=len(handles),
    #)

    radii = sorted({result["radius"] for result in results})
    median_tgrow = []
    lower_error = []
    upper_error = []
    for radius in radii:
        radius_results = [
            result for result in results if np.isclose(result["radius"], radius)
        ]
        values = np.array([result["avg_tgrow"] for result in radius_results])
        median = float(np.median(values))
        median_tgrow.append(median)
        if values.size > 1:
            low, high = np.percentile(values, [16, 84])
            lower_error.append(median - low)
            upper_error.append(high - median)
        else:
            uncertainty = radius_results[0]["std_tgrow"]
            lower_error.append(min(uncertainty, 0.99 * median))
            upper_error.append(uncertainty)

    radius_ax.errorbar(
        radii,
        median_tgrow,
        yerr=np.array([lower_error, upper_error]),
        marker="o",
        markersize=7,
        linewidth=2,
        capsize=4,
        label="Simulation median",
    )
    radii = np.asarray(radii)
    median_tgrow = np.asarray(median_tgrow)
    slope = 15.0 / 32.0
    normalization = np.exp(np.mean(np.log(median_tgrow) - slope * np.log(radii)))
    reference_radii = np.geomspace(radii.min(), radii.max(), 200)
    radius_ax.plot(
        reference_radii,
        normalization * reference_radii**slope,
        "k--",
        label=r"$t_{\rm grow}\propto r^{15/32}$",
    )
    radius_ax.set_xlabel(r"$r_{\rm cl}$")
    radius_ax.set_ylabel(
        r"${\rm median}(\langle t_{\rm grow}\rangle)$" + f" [{ylabel_unit}]"
    )
    radius_ax.set_xscale("log")
    radius_ax.set_yscale("log")
    radius_ax.grid(alpha=0.3)
    radius_ax.legend()

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, pad=0.02)
    cbar.set_label(r"$\mathcal{M}_{\rm inj}$")
    fig.savefig(output, dpi=300, bbox_inches="tight")
    return fig

def main():
    args = parse_args()
    paths = read_paths(args.paths_file)
    if not paths:
        raise SystemExit("No simulation paths found in paths file.")

    try:
        plt.style.use("custom_plot")
    except OSError:
        pass

    results = []
    for run_dir in paths:
        try:
            curve = extract_curve(run_dir, args)
            if curve is None:
                print(f"Skipping {run_dir}: radius is not one of {', '.join(RADIUS_GROUPS)}")
                continue
            results.append(curve)
            print(
                f"{run_dir}: group={curve['group']} Mach={curve['mach']:.4g} "
                f"n={curve['n_samples']}"
            )
        except Exception as exc:
            print(f"Skipping {run_dir}: {exc}")

    if not results:
        raise SystemExit("No valid runs to plot.")

    output = args.output or default_output(args.paths_file)
    output.parent.mkdir(parents=True, exist_ok=True)
    plot_results(results, output, args.time_unit)
    print(f"Saved to: {output}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
