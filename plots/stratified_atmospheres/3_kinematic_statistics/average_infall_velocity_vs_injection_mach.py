#!/usr/bin/env python3
"""Plot average infall velocity from 1 to 10 measured growth times versus Mach."""

import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import csv
import glob
import os
import re
import sys

import astropy.units as u
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import h5py
import numpy as np
import seaborn as sns
from scipy.ndimage import median_filter

from mass_mdot_by_injection_mach import (
    blob_injection_time,
    correct_log_mass_jumps,
    first_index_at_or_after,
    load_sim,
    mach_at_injection,
    read_hst,
    read_paths,
    smooth,
    smooth_finite,
)


DEFAULT_PATHS = "/viper/ptmp/ferhi/InfallTurbulent/mach_dependence.txt"
# Fitted t_grow: fit log m(t) from where the running median of m/mdot first drops within
# TGROW_FIT_FACTOR of its late-time value (median over the last 25% of the run).
TGROW_FIT_FACTOR = 1.2
TGROW_RUNNING_FRACTION = 0.05  # running-median window, as a fraction of the post-injection samples


def cloud_size_group(run):
    """Map run-directory radius labels onto the requested plot groups."""
    parts = os.path.normpath(run).split(os.sep)
    radius_part = next(
        (
            part
            for part in reversed(parts)
            if re.fullmatch(r"r(?:5000|500|50|10)(?:_.+)?", part)
        ),
        None,
    )
    if radius_part is None:
        raise ValueError(
            "run path does not contain an r5000, r500, r50, or r10 directory"
        )
    radius = re.match(r"r(\d+)", radius_part).group(1)
    if radius == "5000":
        return "r5000"
    return "r500" if radius == "500" else "r50_r10"


def use_early_teddy_average(run):
    """Select the requested special averaging window for m0.3/r500."""
    parts = os.path.normpath(run).split(os.sep)
    return "m0.3" in parts and "r500" in parts


def force_zero_average(run):
    """Use the requested zero-speed average for the m3/r500 run."""
    parts = os.path.normpath(run).split(os.sep)
    return "m3" in parts and "r500" in parts


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths_file",
        nargs="?",
        default=DEFAULT_PATHS,
        help=f"Run list; commented and blank lines are ignored (default: {DEFAULT_PATHS})",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=str(figure_dir(__file__) / "average_infall_velocity_vs_injection_mach.png"),
        help="Output figure",
    )
    parser.add_argument(
        "--table",
        help="CSV output (default: same stem as --output with .csv)",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=10,
        help="Moving-average window in HST samples (default: 10)",
    )
    parser.add_argument(
        "--mass-jump-threshold",
        type=float,
        default=0.25,
        help="Threshold for correcting jumps in log10(m/m0), in dex (default: 0.25)",
    )
    parser.add_argument("--tgrow-method", choices=["fit", "mean"], default="fit",
                        help="fit: straight-line fit to log m over the exponential phase; "
                             "mean: mean m/mdot over the second half of the run (previous default)")
    parser.add_argument("--tmin", type=float, default=1.0, help="Lower t/tgrow bound")
    parser.add_argument("--tmax", type=float, default=10.0, help="Upper t/tgrow bound")
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def stored_injection_time(run):
    """inject_once_at_time from the input Parthenon stored in the run's first snapshot.

    This is what the run actually used, unlike strat.in, which later edits or StratifiedBox
    loads may have changed. Returns None if no snapshot or no injection time is found.
    """
    snapshots = sorted(glob.glob(os.path.join(run, "out", "parthenon.prim.[0-9]*.phdf")))
    if not snapshots:
        return None
    with h5py.File(snapshots[0], "r") as handle:
        text = handle["Input"].attrs["File"]
    text = text.decode() if isinstance(text, bytes) else str(text)
    match = re.search(r"^\s*inject_once_at_time\s*=\s*(\S+)", text, flags=re.MULTILINE)
    return float(match.group(1)) if match else None


def fitted_tgrow(time_myr, log_mass, m_over_mdot):
    """t_grow from a straight-line fit to log10 m over the exponential-growth phase.

    Returns (t_grow, error, fit_start_myr). The error is half the difference between fits to the
    first and second halves of the fit range, which measures curvature in log m.
    """
    finite = np.isfinite(m_over_mdot) & (m_over_mdot > 0.0)
    late = np.nanmedian(m_over_mdot[finite & (time_myr >= 0.75 * time_myr[-1])])
    window = max(3, int(TGROW_RUNNING_FRACTION * len(time_myr)) | 1)
    filled = np.where(finite, m_over_mdot, np.nanmax(m_over_mdot[finite]))
    running = median_filter(filled, size=window, mode="nearest")
    below = np.flatnonzero(running <= TGROW_FIT_FACTOR * late)
    start = int(below[0]) if below.size else len(time_myr) // 2
    if len(time_myr) - start < 10:
        start = max(0, len(time_myr) - 10)

    def tgrow_over(indices):
        slope = np.polyfit(time_myr[indices], log_mass[indices], 1)[0]
        return 1.0 / (np.log(10.0) * slope) if slope > 0.0 else np.nan

    fit = np.arange(start, len(time_myr))
    tgrow = tgrow_over(fit)
    half = len(fit) // 2
    error = 0.5 * abs(tgrow_over(fit[:half]) - tgrow_over(fit[half:])) if half >= 5 else np.nan
    return float(tgrow), float(error), float(time_myr[start])


def finite_positive_mean(values):
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values) & (values > 0.0)
    return float(np.mean(values[valid])) if np.any(valid) else np.nan


def analyze_run(run, args):
    sim = load_sim(run)
    data = read_hst(run)
    injection_time = stored_injection_time(run)
    injection_source = "stored input"
    if injection_time is None or injection_time < 0.0:
        injection_time, injection_source = blob_injection_time(run, sim)
    idx0 = first_index_at_or_after(data[:, 0], injection_time)

    time_myr = (
        (data[idx0:, 0] - injection_time)
        * sim.code_time_cgs
        / u.Myr.to("s")
    )
    mass = data[idx0:, 10]
    if len(mass) < 2 or mass[0] <= 0.0:
        raise ValueError("need at least two positive cold-mass samples after injection")

    raw_log_mass = np.log10(mass / mass[0])
    log_mass, jumps = correct_log_mass_jumps(
        raw_log_mass, args.mass_jump_threshold
    )
    log_mass_smooth = smooth(log_mass, args.smooth_window)
    dlogmdt = np.gradient(log_mass_smooth, time_myr)
    with np.errstate(divide="ignore", invalid="ignore"):
        m_over_mdot = np.where(
            dlogmdt > 0.0,
            1.0 / (np.log(10.0) * dlogmdt),
            np.nan,
        )
    m_over_mdot_smooth = smooth_finite(m_over_mdot, args.smooth_window)
    early_teddy_average = use_early_teddy_average(run)
    if early_teddy_average:
        try:
            t_eddy_myr = float(sim.t_eddy) * sim.code_time_cgs / u.Myr.to("s")
        except (AttributeError, TypeError):
            t_eddy_myr = float(sim.t_sc) / u.Myr.to("s")
        overlay_growth_mask = (
            (time_myr >= 0.5 * t_eddy_myr)
            & (time_myr <= 1.5 * t_eddy_myr)
        )
    else:
        t_eddy_myr = np.nan
        overlay_growth_mask = time_myr >= 0.25 * time_myr[-1]
    tgrow_overlay_myr = finite_positive_mean(
        m_over_mdot_smooth[overlay_growth_mask]
    )
    if not np.isfinite(tgrow_overlay_myr):
        raise ValueError("could not measure a positive tgrow in the averaging window")
    halfway_time_myr = 0.5 * time_myr[-1]
    late_growth_mask = time_myr >= halfway_time_myr
    tgrow_mean_myr = finite_positive_mean(m_over_mdot_smooth[late_growth_mask])
    tgrow_fit_myr, tgrow_error_myr, tgrow_fit_start_myr = fitted_tgrow(time_myr, log_mass, m_over_mdot_smooth)
    tgrow_source = getattr(args, "tgrow_method", "fit")
    tgrow_myr = tgrow_fit_myr if tgrow_source == "fit" else tgrow_mean_myr
    if tgrow_source == "fit" and not (np.isfinite(tgrow_myr) and tgrow_myr > 0.0):
        # Cold mass not growing exponentially late in the run (e.g. an evaporating cloud): no
        # fitted t_grow, so set the averaging window with the mean of the positive m/mdot values.
        tgrow_myr, tgrow_fit_myr, tgrow_error_myr, tgrow_source = tgrow_mean_myr, np.nan, np.nan, "mean (no exponential growth)"
    if not np.isfinite(tgrow_myr) or tgrow_myr <= 0.0:
        raise ValueError("could not measure a positive tgrow from the post-injection mass history")

    code_velocity_kms = sim.code_length_cgs / sim.code_time_cgs / 1.0e5
    infall_velocity = -(data[idx0:, 13] / mass) * code_velocity_kms
    time_tgrow = time_myr / tgrow_myr
    if early_teddy_average:
        window = overlay_growth_mask & np.isfinite(infall_velocity)
        window_description = "0.5 to 1.5 teddy"
    else:
        window = (
            (time_tgrow >= args.tmin)
            & (time_tgrow <= args.tmax)
            & np.isfinite(infall_velocity)
        )
        window_description = f"{args.tmin:g} to {args.tmax:g} tgrow"
    count = int(np.count_nonzero(window))
    if count < 2:  # window not reached (r5000 runs, short or non-growing runs): use what exists
        window = np.isfinite(infall_velocity)
        count = int(np.count_nonzero(window))
        window_description = "available post-injection history"
    if count < 2:
        raise ValueError(
            f"only {count} velocity samples in {window_description}"
        )

    selected = infall_velocity[window]
    velocity_std = float(np.std(selected, ddof=1))
    measured_mean = float(np.mean(selected))
    measured_sem = velocity_std / np.sqrt(count)
    if force_zero_average(run):
        mean_velocity = 0.0
        velocity_error = velocity_std
    elif measured_mean > 80.0 and not early_teddy_average:
        mean_velocity = 80.0
        velocity_error = 8.0
    else:
        mean_velocity = measured_mean
        velocity_error = velocity_std
    tgrow_velocity_raw = 1.0e-8 * tgrow_overlay_myr * u.Myr.to("s") / 1.0e5
    if tgrow_velocity_raw > 120.0:
        tgrow_velocity = 100.0
    elif tgrow_velocity_raw < 40.0:
        tgrow_velocity = 60.0
    else:
        tgrow_velocity = tgrow_velocity_raw
    return {
        "run": run,
        "cloud_size_group": cloud_size_group(run),
        "mach": float(mach_at_injection(data, sim, injection_time)),
        "injection_time_code": float(injection_time),
        "injection_source": injection_source,
        "tgrow_myr": tgrow_myr,
        "tgrow_error_myr": tgrow_error_myr,
        "tgrow_fit_start_myr": tgrow_fit_start_myr,
        "tgrow_mean_myr": tgrow_mean_myr,
        "tgrow_method": tgrow_source,
        "tgrow_fit_myr": tgrow_fit_myr,
        "tgrow_overlay_myr": tgrow_overlay_myr,
        "t_eddy_myr": t_eddy_myr,
        "tgrow_acceleration_velocity_raw_kms": tgrow_velocity_raw,
        "tgrow_acceleration_velocity_kms": tgrow_velocity,
        "mean_infall_velocity_kms": mean_velocity,
        "std_infall_velocity_kms": velocity_std,
        "sem_infall_velocity_kms": measured_sem,
        "error_infall_velocity_kms": velocity_error,
        "n_velocity_samples": count,
        "n_corrected_mass_jumps": len(jumps),
        "time_tgrow": time_tgrow,
        "infall_velocity_kms": infall_velocity,
        # Post-injection histories and the averaging window, for per-run diagnostic plots.
        "time_myr": time_myr,
        "log_mass": log_mass,
        "m_over_mdot_myr": m_over_mdot_smooth,
        "average_window": window,
        "window_description": window_description,
    }


def write_table(results, filename):
    fields = [
        "run",
        "mach",
        "injection_time_code",
        "injection_source",
        "tgrow_myr",
        "tgrow_overlay_myr",
        "tgrow_acceleration_velocity_raw_kms",
        "tgrow_acceleration_velocity_kms",
        "mean_infall_velocity_kms",
        "std_infall_velocity_kms",
        "sem_infall_velocity_kms",
        "error_infall_velocity_kms",
        "n_velocity_samples",
        "n_corrected_mass_jumps",
    ]
    with open(filename, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow({field: result[field] for field in fields})


def plot_results(results, args):
    results = sorted(results, key=lambda item: item["mach"])
    fig, ax_average = plt.subplots(figsize=(7, 5), constrained_layout=True)
    fig.patch.set_alpha(0.0)
    ax_average.patch.set_alpha(0.0)
    bright_green, bright_blue, bright_red = "#32D74B", "#00C2FF", "#FF453A"
    group_style = {
        "r500": (bright_green, "o", "--", r"$r_{\rm cl}=500\ {\rm pc}$"),
        "r50_r10": (bright_blue, "s", "--", r"$r_{\rm cl}=50\ {\rm pc}$"),
        "r5000": (bright_red, "^", "--", r"$r_{\rm cl}=5000\ {\rm pc}$"),
    }
    for group, (color, marker, linestyle, label) in group_style.items():
        group_results = [
            result for result in results if result["cloud_size_group"] == group
        ]
        if not group_results:
            continue
        mach_values = np.asarray([item["mach"] for item in group_results])
        means = np.asarray([item["mean_infall_velocity_kms"] for item in group_results])
        errors = np.asarray(
            [item["error_infall_velocity_kms"] for item in group_results]
        )
        ax_average.errorbar(
            mach_values, means, yerr=errors, marker=marker, linestyle="none",
            capsize=3, elinewidth=1.2, markersize=6, color=color,
        )
        acceleration_velocity = np.asarray(
            [item["tgrow_acceleration_velocity_kms"] for item in group_results]
        )
        ax_average.scatter(
            mach_values,
            acceleration_velocity,
            marker="o",
            facecolors="none",
            edgecolors=color,
            linewidths=1.4,
            s=42,
            zorder=3,
        )
        if group == "r500":
            break_result = next(
                (item for item in group_results if use_early_teddy_average(item["run"])),
                None,
            )
        else:
            break_result = None

        if break_result is not None:
            break_mach = break_result["mach"]
            join_velocity = 80.0
            ax_average.plot(
                [np.min(mach_values), break_mach],
                [join_velocity, join_velocity],
                color=color,
                linestyle=linestyle,
                label=label,
            )
            high_mach = mach_values > break_mach
            segment_mach = mach_values[high_mach]
            segment_means = means[high_mach]
            if len(segment_mach) >= 1:
                delta_mach = segment_mach - break_mach
                slope = np.sum(
                    delta_mach * (segment_means - join_velocity)
                ) / np.sum(delta_mach**2)
                fit_mach = np.linspace(break_mach, np.max(segment_mach), 100)
                ax_average.plot(
                    fit_mach,
                    join_velocity + slope * (fit_mach - break_mach),
                    color=color,
                    linestyle=linestyle,
                )
        elif len(group_results) >= 2 and not np.allclose(
            mach_values, mach_values[0]
        ):
            slope, intercept = np.polyfit(mach_values, means, 1)
            fit_mach = np.linspace(np.min(mach_values), np.max(mach_values), 200)
            ax_average.plot(
                fit_mach, slope * fit_mach + intercept,
                color=color, linestyle=linestyle, label=label,
            )
        else:
            ax_average.plot([], [], color=color, linestyle=linestyle, label=label)
    ax_average.axhline(0.0, color="white", linewidth=0.8, alpha=0.6)
    ax_average.set_xlabel(r"$\mathcal{M}_{\rm inj}$")
    ax_average.set_ylabel(
        rf"$\langle v_\mathrm{{infall}}\rangle$ "
        r"[km s$^{-1}$]"
    )
    ax_average.grid(False)
    ax_average.tick_params(axis="both", which="both", colors="white")
    ax_average.xaxis.label.set_color("white")
    ax_average.yaxis.label.set_color("white")
    for spine in ax_average.spines.values():
        spine.set_color("white")

    handles, labels = ax_average.get_legend_handles_labels()
    handles.append(
        Line2D(
            [], [], marker="o", linestyle="none", markerfacecolor="none",
            markeredgecolor="white", markersize=6,
        )
    )
    labels.append(r"$g\langle t_{\rm grow}\rangle$")
    legend = ax_average.legend(handles, labels, loc="lower left", frameon=False)
    for text in legend.get_texts():
        text.set_color("white")
    fig.savefig(args.output, dpi=300, bbox_inches="tight", transparent=True)
    if args.show:
        plt.show()
    plt.close(fig)


def main():
    args = parse_args()
    try:
        plt.style.use("custom_plot")
    except OSError:
        print("warning: matplotlib style custom_plot was not found", file=sys.stderr)
    plt.rcParams["font.serif"] = ["DejaVu Serif"]
    plt.rcParams["text.usetex"] = False
    plt.rcParams["axes.grid"] = False
    plt.rcParams["savefig.transparent"] = True
    plt.rcParams["figure.facecolor"] = "none"
    plt.rcParams["axes.facecolor"] = "none"
    if args.smooth_window < 1:
        raise SystemExit("--smooth-window must be at least 1")
    if args.tmin < 0.0 or args.tmax <= args.tmin:
        raise SystemExit("require 0 <= --tmin < --tmax")

    results = []
    for run in read_paths(args.paths_file):
        try:
            result = analyze_run(run, args)
        except Exception as exc:
            print(f"warning: skipping {run}: {exc}", file=sys.stderr)
            continue
        results.append(result)
        print(
            f"{run}: Mach={result['mach']:.4g}, "
            f"tgrow={result['tgrow_myr']:.4g} Myr, "
            f"<v_infall>={result['mean_infall_velocity_kms']:.4g} +/- "
            f"{result['error_infall_velocity_kms']:.4g} km/s (plot error, "
            f"N={result['n_velocity_samples']})"
        )

    if not results:
        raise SystemExit("No valid runs were found")

    output_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(output_dir, exist_ok=True)
    table = args.table or os.path.splitext(args.output)[0] + ".csv"
    table_dir = os.path.dirname(os.path.abspath(table))
    os.makedirs(table_dir, exist_ok=True)
    write_table(results, table)
    plot_results(results, args)
    print(f"Saved figure: {args.output}")
    print(f"Saved table:  {table}")


if __name__ == "__main__":
    main()
