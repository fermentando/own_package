"""Cold-gas VSF inertial-range slope against the mean infall speed, for the regime-plane runs.

For each run the cold VSF is taken at --t-over-tnorm x t_norm after injection, with
t_norm = 100 r_cl / (M c_s,hot) and M the measured Mach number at injection, or at the run's
last snapshot if it ends earlier (undriven runs, M = 0, always use their last snapshot).
The slope is fitted over 1 r_cl (8 cells) to L_drive / 2. Its error bar is the standard
deviation of the slope over N_NEIGHBOURS consecutive snapshots around that time; the
<v_infall> error bar is the analysis' plot error. VSF and fit come from
vsf_infall_comparison.py; <v_infall> from the mach_support_regime_plane cache
(~/Analysis/mach_support_10snap_vs_infall.pkl), whose run list is used by default.
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import csv
import glob
import importlib.util
import os
import pickle
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

PLOTS_DIR = Path(__file__).resolve().parents[1]
DRIVER = PLOTS_DIR / "2_cold_gas_dynamics" / "vsf_infall_comparison.py"
DEFAULT_CACHE = Path.home() / "Analysis" / "mach_support_10snap_vs_infall.pkl"
N_NEIGHBOURS = 5
EXCLUDED_RUNS = ("m0.5/r5000", "m0.8/r500_t1e5")  # dropped from the default run list
FAST_FRACTION = 0.4    # runs ending faster than this x c_s,hot use their last N_FINAL snapshots
N_FINAL = 3
MIN_FIT_SPAN = 3.0
GROUP_MARKERS = {"r50_r10": "s", "r500": "o", "r5000": "D"}
GROUP_LABELS = {"r50_r10": r"$r_{\rm cl}=5$--$50$ pc", "r500": r"$r_{\rm cl}=500$ pc", "r5000": r"$r_{\rm cl}=5000$ pc"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", help="Default: every run in the regime-plane cache")
    parser.add_argument("--t-over-tnorm", type=float, default=1.4)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--outdir", type=Path, default=step_figure_dir("2_cold_gas_dynamics", "vsf_infall_comparison"))
    return parser.parse_args()


def load_driver():
    spec = importlib.util.spec_from_file_location("vsf_infall_comparison", DRIVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def post_injection_snapshot_times(driver, run, injection_time):
    snapshots = sorted(glob.glob(os.path.join(run, "out", "parthenon.prim.[0-9]*.phdf")))
    times = np.array([driver.snapshot_time(snapshot) for snapshot in snapshots]) - injection_time
    return times[times >= 0.0]


def final_infall_speed(item):
    """Mean infall speed over the last 10% of the analysis' velocity series [km/s, > 0 = falling]."""
    velocity = np.asarray(item["infall_velocity_kms"], dtype=float)
    velocity = velocity[np.isfinite(velocity)]
    return float(np.mean(velocity[-max(1, len(velocity) // 10):]))


def measure_run(driver, vsf_module, run, args, fast):
    """Slope and its scatter: over the last N_FINAL snapshots for fast fallers, otherwise over
    N_NEIGHBOURS snapshots around t_over_tnorm x t_norm (or the run's end)."""
    props = driver.run_properties(run, 0.0)
    params = props["params"]
    injection_time = float(params["problem/stratified_box/inject_once_at_time"])
    x1_length = float(params["parthenon/mesh/x1max"]) - float(params["parthenon/mesh/x1min"])
    driving_length_rcl = x1_length / float(params["problem/turbulence/kpeak"]) / props["r_cloud"]
    fit_range = [1.0, 0.5 * driving_length_rcl]

    times = post_injection_snapshot_times(driver, run, injection_time)
    if fast:
        window = times[-N_FINAL:]
        centre, start = len(times) - 1, len(times) - len(window)
    else:
        target = min(args.t_over_tnorm * props["t_norm"], times.max())
        centre = int(np.argmin(np.abs(times - target)))
        start = int(np.clip(centre - N_NEIGHBOURS // 2, 0, max(0, len(times) - N_NEIGHBOURS)))
        window = times[start:start + N_NEIGHBOURS]

    settings = SimpleNamespace(
        runs=[run], labels=["/".join(Path(run).parts[-2:])], fit_range=fit_range, temp_cut=1e5,
        loader="lean", n_jobs=args.n_jobs, outdir=args.outdir,
    )
    fits = {}
    for time in window:
        try:
            fits[time] = driver.compute_time(settings, vsf_module, round(float(time), 3))[run]
        except ValueError as error:  # generate_bins: too few cold cells (cloud evaporated)
            print(f"  t - t_inj = {time:.3f} Myr: no cold-gas VSF ({error})")
    if not fits:
        return None
    central = fits[min(fits, key=lambda time: abs(time - window[centre - start]))]
    reliable = [fit["slope"] for fit in fits.values() if fit["reliable"]]
    return {
        "props": props,
        "injection_time": injection_time,
        "fit_range": fit_range,
        "time": central["time"],
        "t_scaled": central["time"] / props["t_norm"],
        "at_target": fast or args.t_over_tnorm * props["t_norm"] <= times.max(),
        "fast": fast,
        "slope": central["slope"],
        # A fit range under a factor MIN_FIT_SPAN in l (e.g. kpeak = 20: 1-1.2 r_cl) is not an inertial range.
        "reliable": central["reliable"] and fit_range[1] / fit_range[0] >= MIN_FIT_SPAN,
        "slope_error": float(np.std(reliable, ddof=1)) if len(reliable) >= 2 else np.nan,
        "n_window": len(window),
        "n_reliable": len(reliable),
    }


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    driver = load_driver()
    vsf_module = driver.load_module(driver.VSF_SCRIPT)
    with args.cache.open("rb") as handle:
        cache = {str(Path(item["run"]).resolve()): item for item in pickle.load(handle)}
    runs = args.runs or [run for run in cache if "/".join(Path(run).parts[-2:]) not in EXCLUDED_RUNS]

    points = []
    for run in runs:
        item = cache[str(Path(run).resolve())]
        name = "/".join(Path(run).parts[-2:])
        cs_hot = driver.run_properties(run, 0.0)["cs_hot_kms"]
        final_speed = final_infall_speed(item)
        measured = measure_run(driver, vsf_module, run, args, fast=final_speed >= FAST_FRACTION * cs_hot)
        if measured is None:
            print(f"{name}: no cold gas left to measure a VSF near the target time, skipped")
            continue
        # The cached <v_infall> was measured relative to the injection time in strat.in;
        # flag runs where that differs from the time the run actually used.
        injection_mismatch = not np.isclose(item["injection_time_code"], measured["injection_time"], rtol=1e-3)
        point = {
            "name": name, "group": item["cloud_size_group"],
            "velocity": item["mean_infall_velocity_kms"], "velocity_error": item["error_infall_velocity_kms"],
            "injection_mismatch": injection_mismatch, "final_speed": final_speed, **measured,
        }
        points.append(point)
        print(
            f"{name}: <v> = {point['velocity']:.1f} +/- {point['velocity_error']:.1f} km/s, "
            f"slope = {point['slope']:.3f} +/- {point['slope_error']:.3f} "
            f"({point['n_reliable']}/{point['n_window']} snapshots, fit {measured['fit_range'][0]:g}-{measured['fit_range'][1]:.3g} r_cl) "
            f"at {point['time']:.1f} Myr = {point['t_scaled']:.2f} t_norm"
            + (f" [fast faller: final {final_speed:.0f} km/s, last {N_FINAL} snapshots]" if point["fast"]
               else ("" if point["at_target"] else " [last snapshots]"))
            + ("" if point["reliable"] else " [fit unreliable]")
            + (f" [v_infall used injection t={item['injection_time_code']:.4g}, run injected at {measured['injection_time']:.4g}]"
               if injection_mismatch else "")
        )

    write_table(args, points)
    plot(args, points)


def write_table(args, points):
    output = args.outdir / f"vsf_slope_vs_infall_all_t{args.t_over_tnorm:g}tnorm.csv"
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run", "v_infall_kms", "v_infall_error_kms", "slope", "slope_error", "time_myr",
                         "t_over_tnorm", "at_target", "fit_reliable", "fit_lmin_rcl", "fit_lmax_rcl",
                         "injection_mismatch"])
        for p in points:
            writer.writerow([p["name"], p["velocity"], p["velocity_error"], f"{p['slope']:.4f}",
                             f"{p['slope_error']:.4f}", f"{p['time']:.3f}", f"{p['t_scaled']:.3f}",
                             p["at_target"], p["reliable"], *p["fit_range"], p["injection_mismatch"]])
    print(f"Saved {output}")


def plot(args, points):
    fig, ax = plt.subplots(figsize=(8.5, 6), constrained_layout=True)
    finite = [p["t_scaled"] for p in points if np.isfinite(p["t_scaled"])]
    norm = plt.Normalize(0.0, max(finite + [args.t_over_tnorm]))
    cmap = plt.get_cmap("viridis")
    for p in points:
        if not np.isfinite(p["slope"]):
            continue
        colour = cmap(norm(p["t_scaled"])) if p["reliable"] else "0.6"
        ax.errorbar(
            p["velocity"], p["slope"], xerr=p["velocity_error"],
            yerr=None if np.isnan(p["slope_error"]) else p["slope_error"],
            fmt="none", ecolor=colour, elinewidth=1.0, capsize=2.5, alpha=0.8, zorder=2,
        )
        ax.scatter(
            p["velocity"], p["slope"], s=90, marker=GROUP_MARKERS[p["group"]], zorder=3,
            facecolors=colour if p["at_target"] else "white",
            edgecolors=("red" if p["injection_mismatch"] else "C0" if p["fast"]
                        else "black" if p["at_target"] else colour),
            linewidths=2.0 if (p["injection_mismatch"] or p["fast"] or not p["at_target"]) else 0.8,
        )
        ax.annotate(p["name"], (p["velocity"], p["slope"]), xytext=(5, 4), textcoords="offset points", fontsize=7)
    ax.axhline(1 / 3, color="0.3", ls=":", lw=1.2, label="1/3 (Kolmogorov)")
    ax.axhline(1 / 2, color="0.3", ls="--", lw=1.2, label="1/2 (Burgers)")
    for group, marker in GROUP_MARKERS.items():
        if any(p["group"] == group for p in points):
            ax.scatter([], [], marker=marker, facecolors="0.6", edgecolors="black", label=GROUP_LABELS[group])
    ax.scatter([], [], marker="o", facecolors="0.6", edgecolors="C0", linewidths=2.0,
               label=rf"final $v_{{\rm infall}} \geq {FAST_FRACTION:g}\,c_{{\rm s,hot}}$: last {N_FINAL} snapshots")
    ax.scatter([], [], marker="o", facecolors="white", edgecolors="0.4", linewidths=2.0,
               label=rf"ends before ${args.t_over_tnorm:g}\,t_{{\rm norm}}$: last snapshots")
    if any(p["injection_mismatch"] for p in points):
        ax.scatter([], [], marker="o", facecolors="0.6", edgecolors="red", linewidths=2.0,
                   label=r"$\langle v_{\rm infall}\rangle$ uses wrong injection time")
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.02)
    colorbar.set_label(r"$(t - t_{\rm inj})\,/\,[100\,r_{\rm cl}/(\mathcal{M}\,c_{\rm s,hot})]$")
    ax.set_xlabel(r"$\langle v_{\rm infall}\rangle\ [\mathrm{km\,s^{-1}}]$")
    ax.set_ylabel(r"cold VSF slope over $r_{\rm cl}$ -- $L_{\rm drive}/2$")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    output = args.outdir / f"vsf_slope_vs_infall_all_t{args.t_over_tnorm:g}tnorm.png"
    fig.savefig(output, dpi=300)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
