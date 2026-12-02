#!/usr/bin/env python3
"""Hot-gas density scale height at injection over the isothermal H, versus injection Mach.

For every run of one cloud-size family (--group) in the analysis set (the runs of
mach_support_regime_plane.py's cache minus the exclusions of details_run_overview_plot.json), the hot (T > --hot-cut) cells of the last snapshot at or
before the blob injection are averaged over x1-x3, and H_meas = -1 / (dln<rho_hot>/dx2) is the
least-squares slope of ln<rho_hot> over the box outside the turbulence sponge layers. It is
compared with the isothermal H_iso = k T_base / (mbar g) = StratifiedBox.H / gamma and fitted
with 1 + B M^p. Open markers show the same measurement on snapshot 0 (initial atmosphere), so the
state the run started from can be told apart from what the driving does.
"""

import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import json
import pickle
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

import utils as ut
from adjust_ics import StratifiedBox
from hot_flux_divergence_vs_injection_mach import injection_mach, snapshot_number, snapshot_time_code
from mass_mdot_by_injection_mach import blob_injection_time
from tgrow_by_radius_mach import find_input_file, radius_group

HERE = Path(__file__).resolve().parent
ANALYSIS_CACHE = Path.home() / "Analysis" / "mach_support_10snap_vs_infall_tgrowfit.pkl"  # mach_support_regime_plane
ANALYSIS_SETTINGS = HERE.parent / "common" / "details_run_overview_plot.json"
GROUPS = ("r500", "r50/r10", "r5000")
FIGURES_DIR = figure_dir(__file__)
DEFAULT_CACHE = HERE.parent / "data" / "hot_scale_height_cache.json"
# Left out of the fit: the first starts from an already puffed-up atmosphere (H = 1.63 H_iso at
# t = 0), the second is injected at snapshot 3, before the driving has reshaped the atmosphere.
FIT_EXCLUDED = {"m1.2/r500_intermediate", "m2/r500_Fr0p1_v2"}
# Boxes shorter than this in x2 (in H_iso; r10: 0.12) span too little of the atmosphere for the
# turbulent profile to give a scale height, so they are left out of the H plot.
MIN_BOX_OVER_H = 0.5


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--group", choices=GROUPS, default="r500", help="Cloud-size family")
    parser.add_argument("-o", "--output", type=Path, help="Default: figures/<script>_<group>.png")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--hot-cut", type=float, default=5.0e5, help="Hot-phase temperature cut [K]")
    parser.add_argument("--force", action="store_true", help="Ignore the cache")
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def hot_profiles(path, sim, hot_cut):
    """x2 cell centres [cm] and mean hot-gas density and pressure per x2 row of the root grid."""
    with h5py.File(path, "r") as handle:
        prim = handle["prim"]
        logical_locations = handle["LogicalLocations"][()]
        block_n3, block_n2, block_n1 = map(int, handle["Info"].attrs["MeshBlockSize"])
        root_n2 = int(handle["Info"].attrs["RootGridSize"][1])
        if "Levels" in handle and np.any(handle["Levels"][()] != 0):
            raise ValueError("AMR levels are not supported by the x2 block mapping")
        density_unit = sim.code_mass_cgs / sim.code_length_cgs**3
        pressure_unit = density_unit * (sim.code_length_cgs / sim.code_time_cgs) ** 2
        count = np.zeros(root_n2)
        sum_rho = np.zeros(root_n2)
        sum_pressure = np.zeros(root_n2)
        for block_index, location in enumerate(logical_locations):
            rows = slice(block_n2 * int(location[1]), block_n2 * (int(location[1]) + 1))
            rho = prim[block_index, 0] * density_unit
            pressure = prim[block_index, 4] * pressure_unit
            temperature = pressure / rho / ut.constants.kb * ut.constants.mu * ut.constants.mh
            hot = temperature > hot_cut
            count[rows] += np.sum(hot, axis=(0, 2))
            sum_rho[rows] += np.sum(np.where(hot, rho, 0.0), axis=(0, 2))
            sum_pressure[rows] += np.sum(np.where(hot, pressure, 0.0), axis=(0, 2))
    x2_min = float(sim.reader.get("parthenon/mesh", "x2min"))
    x2_max = float(sim.reader.get("parthenon/mesh", "x2max"))
    x2 = (x2_min + (np.arange(root_n2) + 0.5) * (x2_max - x2_min) / root_n2) * sim.code_length_cgs
    with np.errstate(divide="ignore", invalid="ignore"):
        return x2, np.where(count > 0, sum_rho / count, np.nan), np.where(count > 0, sum_pressure / count, np.nan)


def fitted_scale_height(x2, rho, sim):
    """-1 / slope of ln rho (or any other profile) over x2 outside the sponge layers [cm]."""
    x2_min = float(sim.reader.get("parthenon/mesh", "x2min")) * sim.code_length_cgs
    x2_max = float(sim.reader.get("parthenon/mesh", "x2max")) * sim.code_length_cgs
    sponge = float(sim.reader.get("problem/turbulence", "sponge_width", default=0.0)) * sim.code_length_cgs
    valid = (x2 > x2_min + sponge) & (x2 < x2_max - sponge) & np.isfinite(rho) & (rho > 0)
    slope = np.polyfit(x2[valid], np.log(rho[valid]), 1)[0]
    return -1.0 / slope


def initial_and_injection_snapshots(run, sim):
    """Snapshot 0, the last snapshot at or before the blob injection, its time and the injection time."""
    injection_time, source = blob_injection_time(str(run), sim)
    snapshots = sorted(Path(run).glob("out/parthenon.prim.[0-9]*.phdf"), key=snapshot_number)
    times = np.array([snapshot_time_code(path) for path in snapshots])
    before = np.flatnonzero(times <= injection_time * (1 + 1e-6))
    if before.size == 0:
        raise ValueError(f"no snapshot at or before injection t={injection_time:.4g}")
    return snapshots[0], snapshots[before[-1]], float(times[before[-1]]), injection_time, source


def measure_run(run, hot_cut):
    input_file = find_input_file(run)
    sim = StratifiedBox(str(input_file), dir=str(run))
    initial_snapshot, injection_snapshot, snapshot_time, injection_time, source = \
        initial_and_injection_snapshots(run, sim)
    x2, rho, _ = hot_profiles(initial_snapshot, sim, hot_cut)
    h_initial = fitted_scale_height(x2, rho, sim)
    x2, rho, _ = hot_profiles(injection_snapshot, sim, hot_cut)
    h_injection = fitted_scale_height(x2, rho, sim)
    return {
        "mach": injection_mach(Path(run), input_file, injection_time),
        "H_input_cm": float(sim.H), "gamma": float(sim.gamma),
        "H_initial_cm": float(h_initial), "H_injection_cm": float(h_injection),
        "injection_snapshot": injection_snapshot.name, "injection_time": float(injection_time),
        "snapshot_time": snapshot_time, "injection_source": source,
    }


def analysis_runs(group):
    """Runs of the analysis set in one cloud-size family."""
    with ANALYSIS_CACHE.open("rb") as handle:
        items = pickle.load(handle)
    excluded = set(json.loads(ANALYSIS_SETTINGS.read_text())["excluded"])
    runs = [Path(item["run"]) for item in items if item["run"] not in excluded]
    return [run for run in runs if radius_group(run, find_input_file(run)) == group]


def box_height_cm(run):
    sim = StratifiedBox(str(find_input_file(run)), dir=str(run))
    x2_min = float(sim.reader.get("parthenon/mesh", "x2min"))
    x2_max = float(sim.reader.get("parthenon/mesh", "x2max"))
    return (x2_max - x2_min) * sim.code_length_cgs


def short_box(row):
    return row["L_y_cm"] < MIN_BOX_OVER_H * row["H_input_cm"] / row["gamma"]


def load_results(args, measure):
    """{run: measure(run, hot_cut)} for the --group runs, cached in args.cache by run and hot cut."""
    cache = {}
    if args.cache.is_file() and not args.force:
        cache = json.loads(args.cache.read_text())
    key_prefix = f"hot>{args.hot_cut:.3g}|"
    results = {}
    for run in analysis_runs(args.group):
        try:
            key = key_prefix + str(run)
            if key not in cache:
                cache[key] = measure(run, args.hot_cut)
                args.cache.parent.mkdir(parents=True, exist_ok=True)
                args.cache.write_text(json.dumps(cache, indent=1))
            if "L_y_cm" not in cache[key]:
                cache[key]["L_y_cm"] = box_height_cm(run)
                args.cache.write_text(json.dumps(cache, indent=1))
            results[str(run)] = cache[key]
        except Exception as exc:
            print(f"Skipping {run}: {exc}", file=sys.stderr)
    if not results:
        raise SystemExit(f"No valid {args.group} runs found.")
    return results


def output_path(args, script):
    return args.output or FIGURES_DIR / f"{Path(script).stem}_{args.group.replace('/', '_')}.png"


def run_colours(count):
    cmap = plt.get_cmap("tab10" if count <= 10 else "tab20")
    return [cmap(index % cmap.N) for index in range(count)]


def main():
    args = parse_args()
    try:
        plt.style.use("custom_plot")
    except OSError:
        pass
    results = load_results(args, measure_run)

    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    machs, ratios = [], []
    ordered = sorted(results.items(), key=lambda item: item[1]["mach"])
    for run, row in ordered:
        if short_box(row):
            print(f"Not plotted, box L_y = {row['L_y_cm'] * row['gamma'] / row['H_input_cm']:.2g} H_iso: {run}")
    ordered = [(run, row) for run, row in ordered if not short_box(row)]
    for colour, (run, row) in zip(run_colours(len(ordered)), ordered):
        label = "/".join(Path(run).parts[-2:])
        h_iso = row["H_input_cm"] / row["gamma"]
        ratio_initial = row["H_initial_cm"] / h_iso
        ratio_injection = row["H_injection_cm"] / h_iso
        excluded = label in FIT_EXCLUDED
        if not excluded:
            machs.append(row["mach"])
            ratios.append(ratio_injection)
        ax.plot([row["mach"]] * 2, [ratio_initial, ratio_injection], color=colour, lw=1, alpha=0.5)
        ax.scatter(row["mach"], ratio_initial, facecolor="none", edgecolor=colour, s=45, zorder=3)
        ax.scatter(row["mach"], ratio_injection, color=colour, edgecolor="black", lw=0.6, s=55, zorder=4,
                   alpha=0.4 if excluded else 1.0, label=label + (" (not fitted)" if excluded else ""))
        print(f"{label}: M_inj={row['mach']:.3g}, H_iso={h_iso / ut.constants.pc_to_cm:.4g} pc, "
              f"H(t=0)/H_iso={ratio_initial:.3f}, H(inj, {row['injection_snapshot']})/H_iso={ratio_injection:.3f}")

    # Least-squares H / H_iso = 1 + B M^p
    machs, ratios = np.array(machs), np.array(ratios)
    model = lambda mach, amplitude, power: 1.0 + amplitude * mach**power
    (amplitude, power), covariance = curve_fit(model, machs, ratios, p0=(1.0, 2.0))
    amplitude_error, power_error = np.sqrt(np.diag(covariance))
    rms = np.sqrt(np.mean((ratios - model(machs, amplitude, power)) ** 2))
    print(f"fit H/H_iso = 1 + ({amplitude:.3f} +- {amplitude_error:.3f}) M^({power:.3f} +- {power_error:.3f}), "
          f"rms residual = {rms:.3f}")
    mach_grid = np.linspace(0.0, 1.05 * max(row["mach"] for _, row in ordered), 200)
    ax.plot(mach_grid, model(mach_grid, amplitude, power), color="black", lw=1.2, ls=":",
            label=rf"$1 + {amplitude:.2f}\,\mathcal{{M}}^{{{power:.2f}}}$")

    ax.axhline(1.0, color="grey", lw=1, ls="--", label=r"$H_{\rm iso}=kT/(\bar m g)$")
    ax.scatter([], [], facecolor="none", edgecolor="grey", label="snapshot 0")
    ax.set_xlabel(r"$\mathcal{M}$ at injection")
    ax.set_ylabel(r"$H_{\rm hot,\,meas} / H_{\rm iso}$")
    ax.grid(alpha=0.22)
    ax.legend(fontsize=8, ncol=2)
    output = output_path(args, __file__)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    print(f"Saved to: {output}")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
