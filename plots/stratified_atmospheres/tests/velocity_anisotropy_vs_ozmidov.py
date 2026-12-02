#!/usr/bin/env python3
"""Hot-gas velocity anisotropy of the driven atmosphere versus l_O / L (test T1 of ANISOTROPY_TESTS.md).

Runs: the analysis set of hot_scale_height_vs_injection_mach.py, every group in GROUPS.

The last --n-snap snapshots at or before the blob injection (snapshot 0 excluded) are used, so
the turbulence is measured without cloud or wake. Per x2 row of the root grid, the hot
(T > --hot-cut) velocity variances sigma_i^2 = <v_i^2> - <v_i>^2 are taken over x1-x3 (the row
mean removes bulk and infall flows), and

    A(x2) = 2 sigma_2^2 / (sigma_1^2 + sigma_3^2),

x2 being the direction of gravity. The global A uses the variances averaged over the rows outside
the turbulence sponge layers and over the snapshots. A_acc is the same ratio for the driving
acceleration `acc`, the anisotropy put in by the forcing itself. l_O / L comes from
froude_ozmidov_vs_injection_mach.py (N from H_iso, or the fitted scale heights with --n-fit).
Expectation: A ~ A_acc for l_O / L > 1, A < A_acc for l_O / L < 1.

Left: A vs l_O / L, marker shape the cloud radius, colour L / H_iso, small grey markers A_acc.
Right: A(x2) profiles against (x2 - x2_mid) / H_iso, coloured by l_O / L.
"""

import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import json
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

import utils as ut
from adjust_ics import StratifiedBox
from froude_ozmidov_vs_injection_mach import (DEFAULT_CACHE as FROUDE_CACHE, buoyancy_frequency,
                                              cloud_froude_and_ozmidov, isothermal_buoyancy_frequency,
                                              measure_run as froude_measure_run)
from hot_flux_divergence_vs_injection_mach import snapshot_number, snapshot_time_code
from hot_scale_height_vs_injection_mach import GROUPS, analysis_runs, box_height_cm, short_box  # noqa: E402
FIGURES_DIR = figure_dir(__file__)
from mass_mdot_by_injection_mach import blob_injection_time
from ozmidov_over_L_vs_injection_mach import MARKERS
from tgrow_by_radius_mach import find_input_file

# StratifiedBox rewrites strat.in when loaded; analysis must never change a run's inputs.
ut.AthenaPKInputFileReader.save = lambda self: None

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--output", type=Path, help="Default: figures/<script>[_Nfit].png")
    parser.add_argument("--cache", type=Path, help="Default: data/velocity_anisotropy_n<n-snap>.json")
    parser.add_argument("--hot-cut", type=float, default=5.0e5, help="Hot-phase temperature cut [K]")
    parser.add_argument("--n-snap", type=int, default=5, help="Snapshots at or before injection to average")
    parser.add_argument("--force", action="store_true", help="Ignore the anisotropy cache")
    parser.add_argument("--n-fit", action="store_true", help="N from the fitted scale heights instead of H_iso")
    parser.add_argument("--cached-only", action="store_true", help="Plot only runs already in the cache")
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def pre_injection_snapshots(run, sim, count):
    """The last `count` snapshots at or before the blob injection, snapshot 0 excluded."""
    injection_time, _ = blob_injection_time(str(run), sim)
    snapshots = sorted(Path(run).glob("out/parthenon.prim.[0-9]*.phdf"), key=snapshot_number)[1:]
    before = [path for path in snapshots if snapshot_time_code(path) <= injection_time * (1 + 1e-6)]
    if not before:
        raise ValueError(f"no snapshot after 0 and at or before injection t={injection_time:.4g}")
    return before[-count:]


def row_moments(path, sim, hot_cut):
    """Per x2 row of the root grid: hot cell count, sums of v_i and v_i^2, and of acc_i and acc_i^2 (all cells)."""
    with h5py.File(path, "r") as handle:
        prim, acc = handle["prim"], handle["acc"] if "acc" in handle else None
        logical_locations = handle["LogicalLocations"][()]
        block_n2 = int(handle["Info"].attrs["MeshBlockSize"][1])
        root_n2 = int(handle["Info"].attrs["RootGridSize"][1])
        if "Levels" in handle and np.any(handle["Levels"][()] != 0):
            raise ValueError("AMR levels are not supported by the x2 block mapping")
        density_unit = sim.code_mass_cgs / sim.code_length_cgs**3
        pressure_unit = density_unit * (sim.code_length_cgs / sim.code_time_cgs) ** 2
        count, acc_count = np.zeros(root_n2), np.zeros(root_n2)
        sum_v, sum_v2 = np.zeros((3, root_n2)), np.zeros((3, root_n2))
        sum_a, sum_a2 = np.zeros((3, root_n2)), np.zeros((3, root_n2))
        for block_index, location in enumerate(logical_locations):
            rows = slice(block_n2 * int(location[1]), block_n2 * (int(location[1]) + 1))
            block = prim[block_index]
            temperature = (block[4] * pressure_unit) / (block[0] * density_unit) / ut.constants.kb \
                * ut.constants.mu * ut.constants.mh
            hot = temperature > hot_cut
            count[rows] += np.sum(hot, axis=(0, 2))
            for component in range(3):
                velocity = np.where(hot, block[1 + component], 0.0)
                sum_v[component, rows] += np.sum(velocity, axis=(0, 2))
                sum_v2[component, rows] += np.sum(velocity**2, axis=(0, 2))
            if acc is not None:
                block_acc = acc[block_index]
                acc_count[rows] += block_acc[0].shape[0] * block_acc[0].shape[2]
                sum_a[:, rows] += np.sum(block_acc, axis=(1, 3))
                sum_a2[:, rows] += np.sum(block_acc**2, axis=(1, 3))
    with np.errstate(divide="ignore", invalid="ignore"):
        variance = np.where(count > 0, sum_v2 / count - (sum_v / count) ** 2, np.nan)
        acc_variance = np.where(acc_count > 0, sum_a2 / acc_count - (sum_a / acc_count) ** 2, np.nan)
    return variance, acc_variance


def anisotropy(variance):
    return 2.0 * variance[1] / (variance[0] + variance[2])


def measure_run(run, hot_cut, n_snap):
    sim = StratifiedBox(str(find_input_file(run)), dir=str(run))
    return measure_snapshots(sim, pre_injection_snapshots(run, sim, n_snap), hot_cut)


def measure_snapshots(sim, snapshots, hot_cut):
    """A, A_acc, sigma_i and the A(x2) profile, averaged over `snapshots` and the rows outside the sponges."""
    moments = [row_moments(path, sim, hot_cut) for path in snapshots]
    variance = np.nanmean([item[0] for item in moments], axis=0)
    acc_variance = np.nanmean([item[1] for item in moments], axis=0)

    x2_min = float(sim.reader.get("parthenon/mesh", "x2min")) * sim.code_length_cgs
    x2_max = float(sim.reader.get("parthenon/mesh", "x2max")) * sim.code_length_cgs
    sponge = float(sim.reader.get("problem/turbulence", "sponge_width", default=0.0)) * sim.code_length_cgs
    x2 = x2_min + (np.arange(variance.shape[1]) + 0.5) * (x2_max - x2_min) / variance.shape[1]
    inside = (x2 > x2_min + sponge) & (x2 < x2_max - sponge)
    mean_variance = np.nanmean(variance[:, inside], axis=1)
    mean_acc_variance = np.nanmean(acc_variance[:, inside], axis=1)
    velocity_unit = sim.code_length_cgs / sim.code_time_cgs
    return {
        "snapshots": [path.name for path in snapshots],
        "A": float(anisotropy(mean_variance)), "A_acc": float(anisotropy(mean_acc_variance)),
        "sigma_cgs": [float(value) for value in np.sqrt(mean_variance) * velocity_unit],
        "x2_mid_cm": 0.5 * (x2_min + x2_max), "x2_cm": x2[inside].tolist(),
        "A_profile": anisotropy(variance[:, inside]).tolist(),
    }


def load_cache(path, force):
    return {} if force or not path.is_file() else json.loads(path.read_text())


def main():
    args = parse_args()
    try:
        plt.style.use("custom_plot")
    except OSError:
        pass
    cache_path = args.cache or DATA_DIR / f"velocity_anisotropy_n{args.n_snap}.json"
    cache = load_cache(cache_path, args.force)
    froude_cache = load_cache(FROUDE_CACHE, False)
    key_prefix = f"hot>{args.hot_cut:.3g}|"

    points = []
    for group in GROUPS:
        for run in analysis_runs(group):
            key = key_prefix + str(run)
            if args.cached_only and key not in cache:
                continue
            try:
                if key not in froude_cache:
                    froude_cache[key] = froude_measure_run(run, args.hot_cut)
                    FROUDE_CACHE.write_text(json.dumps(froude_cache, indent=1))
                if key not in cache:
                    print(f"Measuring {run}", file=sys.stderr)
                    cache[key] = measure_run(run, args.hot_cut, args.n_snap)
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(json.dumps(cache, indent=1))
            except Exception as exc:
                print(f"Skipping {run}: {exc}", file=sys.stderr)
                continue
            row, measured = froude_cache[key], cache[key]
            if row["mach"] <= 0:
                continue
            if "L_y_cm" not in row:
                row["L_y_cm"] = box_height_cm(run)
            use_fit = args.n_fit and not short_box(row)
            n = buoyancy_frequency(row, "injection") if use_fit else isothermal_buoyancy_frequency(row)
            _, ozmidov = cloud_froude_and_ozmidov(row, n)
            h_iso = row["H_input_cm"] / row["gamma"]
            sigma = np.sqrt(np.sum(np.square(measured["sigma_cgs"])))
            points.append({"label": "/".join(Path(run).parts[-2:]), "mach": row["mach"],
                           "r_cl_pc": int(float(f"{row['r_cl_cm'] / ut.constants.pc_to_cm:.1g}")),
                           "lo_over_l": ozmidov / row["L_drive_cm"], "l_over_h": row["L_drive_cm"] / h_iso,
                           "h_iso": h_iso, "sigma_over_mcs": sigma / (row["mach"] * row["cs_cgs"]), **measured})

    fig, (ax, ax_profile) = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    norm = LogNorm(min(p["l_over_h"] for p in points), max(p["l_over_h"] for p in points))
    profile_norm = LogNorm(min(p["lo_over_l"] for p in points), max(p["lo_over_l"] for p in points))
    cmap, profile_cmap = plt.get_cmap("viridis"), plt.get_cmap("coolwarm")
    for point in sorted(points, key=lambda p: (p["r_cl_pc"], p["lo_over_l"])):
        marker = MARKERS[point["r_cl_pc"]]
        ax.scatter(point["lo_over_l"], point["A"], marker=marker, color=cmap(norm(point["l_over_h"])),
                   edgecolor="black", lw=0.6, s=55, zorder=4)
        ax.scatter(point["lo_over_l"], point["A_acc"], marker=marker, facecolor="none", edgecolor="grey",
                   lw=0.8, s=25, zorder=3)
        ax_profile.plot((np.array(point["x2_cm"]) - point["x2_mid_cm"]) / point["h_iso"], point["A_profile"],
                        color=profile_cmap(profile_norm(point["lo_over_l"])), lw=1, alpha=0.8)
        sigma = ", ".join(f"{value / 1e5:.3g}" for value in point["sigma_cgs"])
        print(f"r_cl={point['r_cl_pc']:>4} pc {point['label']:<34} M_inj={point['mach']:.3g}, "
              f"l_O/L={point['lo_over_l']:.3g}, A={point['A']:.3f}, A_acc={point['A_acc']:.3f}, "
              f"sigma_1,2,3=({sigma}) km/s, |sigma|/(M c_s)={point['sigma_over_mcs']:.3g}, "
              f"snapshots {point['snapshots'][0]}..{point['snapshots'][-1]}")

    ax.axhline(1.0, color="grey", lw=1, ls="--", label="isotropic")
    ax.axvline(1.0, color="grey", lw=1, ls=":", label=r"$\ell_O = L$")
    ax.scatter([], [], marker="o", facecolor="none", edgecolor="grey", s=25, label=r"$A_{\rm acc}$ (forcing)")
    for radius in sorted({p["r_cl_pc"] for p in points}):
        ax.scatter([], [], marker=MARKERS[radius], facecolor="none", edgecolor="black",
                   label=rf"$r_{{\rm cl}} = {radius}$ pc")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label=r"$L / H_{\rm iso}$")
    n_label = r"$N$ from fitted $H_\rho$, $H_P$" if args.n_fit else r"$N$ from $H_{\rm iso}$"
    ax.set_xscale("log")
    ax.set_xlabel(r"$\ell_O / L$" + f" ({n_label})")
    ax.set_ylabel(r"$A = 2\sigma_2^2 / (\sigma_1^2 + \sigma_3^2)$")
    ax.grid(alpha=0.22, which="both")
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13))

    ax_profile.axhline(1.0, color="grey", lw=1, ls="--")
    fig.colorbar(plt.cm.ScalarMappable(norm=profile_norm, cmap=profile_cmap), ax=ax_profile,
                 label=r"$\ell_O / L$")
    ax_profile.set_xlabel(r"$(x_2 - x_{2,\rm mid}) / H_{\rm iso}$")
    ax_profile.set_ylabel(r"$A(x_2)$")
    ax_profile.grid(alpha=0.22)

    output = args.output or FIGURES_DIR / f"{Path(__file__).stem}{'_Nfit' if args.n_fit else ''}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    print(f"Saved to: {output}")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
