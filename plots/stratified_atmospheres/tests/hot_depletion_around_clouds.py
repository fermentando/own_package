#!/usr/bin/env python3
"""Hot-gas density and pressure around the growing cloud vs distance to the cold gas (test D1 of DEPLETION_TESTS.md).

Hypothesis: once the cold gas spans R ~ H, growth is limited by how fast the atmosphere refills the
region the cloud has drained (t_grow ~ sqrt(H / g)), not by the mixing layer. If so, the large
(r500) clouds should sit in a hot-gas deficit that extends out to ~R, which the small (r10)
clouds do not show.

Per snapshot (uniform root grid only):
  cold  T < --cold-cut, hot T > --hot-cut;
  d     distance of every cell to the nearest cold cell (Euclidean distance transform);
  R_eff (3 V_cold / 4 pi)^(1/3), R_ext the rms distance of the cold cells from their centre of mass;
  q / q_far(x2) for q = rho, P, T of the hot cells, averaged in bins of d, with q_far the hot row
  mean over cells with d > --far r_cl (same snapshot, so the atmosphere's own evolution drops out).
Null: the same profile with the d map rolled horizontally by half the box (three shifts), i.e.
what turbulence alone gives around a random spot at the same height with the same geometry.
At the r_cl scale the driven atmosphere fluctuates by ~35% in rho and P, so a single profile is
only meaningful against this null.

Snapshots are the ones nearest to t_inj + n t_grow (n in --n-tgrow), with t_grow from the
tgrow_vs_mach.py cache / hand-set overrides.

Columns 1-3: <rho/rho_far> and <P/P_far> vs d / R_eff for the r500, r50 and r10 runs (alpha = time),
grey band the null range. Column 4: mean deficit 1 - <q/q_far> over d < R_eff vs V_cold / V_0,
with the null range as error bars. Results cached under data/hot_depletion_around_clouds.json.
"""

import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from scipy.ndimage import distance_transform_edt

import utils as ut
import mach_support_regime_plane as plane
from adjust_ics import StratifiedBox
from hot_flux_divergence_vs_injection_mach import snapshot_number, snapshot_time_code
FIGURES_DIR = figure_dir(__file__)
from mass_mdot_by_injection_mach import blob_injection_time
from tgrow_by_radius_mach import find_input_file
from tgrow_vs_mach import DEFAULT_CACHE, DEFAULT_SETTINGS

# StratifiedBox rewrites strat.in when loaded; analysis must never change a run's inputs.
ut.AthenaPKInputFileReader.save = lambda self: None

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
BASE = Path("/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100")
DEFAULT_RUNS = [BASE / name for name in (
    "m0/r500", "m0.3/r500", "m0.5/r500", "m0.8/r500", "m1.2/r500_intermediate",
    "m0/r50", "m0.3/r50", "m0.8/r50",
    "m0/r10", "m0.3/r10", "m0.6/r10",
)]
FAMILIES = (500, 50, 5)
QUANTITIES = ("rho", "p", "t")
# Bin edges of d in units of the inserted cloud radius (box half-width is 24 r_cl).
D_EDGES_RCL = np.concatenate([[0.0], np.logspace(-1, np.log10(30.0), 25)])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="*", default=DEFAULT_RUNS)
    parser.add_argument("-o", "--output", type=Path, default=FIGURES_DIR / "hot_depletion_around_clouds.png")
    parser.add_argument("--cache", type=Path, default=DATA_DIR / "hot_depletion_around_clouds.json")
    parser.add_argument("--hot-cut", type=float, default=5.0e5, help="Hot-phase temperature cut [K]")
    parser.add_argument("--cold-cut", type=float, default=1.0e5, help="Cold-phase temperature cut [K]")
    parser.add_argument("--far", type=float, default=8.0, help="Far-field reference: d > far r_cl")
    parser.add_argument("--n-tgrow", type=float, nargs="+", default=[1, 2, 3, 4],
                        help="Snapshots nearest to t_inj + n t_grow")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true", help="Ignore the cache")
    parser.add_argument("--cached-only", action="store_true", help="Plot only runs already in the cache")
    return parser.parse_args()


def tgrow_by_run():
    with DEFAULT_CACHE.open("rb") as handle:
        results = pickle.load(handle)
    overrides = plane.load_settings(DEFAULT_SETTINGS)["overrides"]
    return {item["run"]: float(overrides.get(item["run"], {}).get("tgrow_myr") or item["tgrow_myr"])
            for item in results}


def load_fields(path, sim):
    """Global rho and P [code units] and T [K] on the root grid, indexed [x3, x2, x1]."""
    with h5py.File(path, "r") as handle:
        if "Levels" in handle and np.any(handle["Levels"][()] != 0):
            raise ValueError("AMR levels are not supported")
        n1, n2, n3 = (int(n) for n in handle["Info"].attrs["RootGridSize"])
        b1, b2, b3 = (int(n) for n in handle["Info"].attrs["MeshBlockSize"])
        rho, pressure = np.empty((n3, n2, n1), np.float32), np.empty((n3, n2, n1), np.float32)
        prim = handle["prim"]
        for index, location in enumerate(handle["LogicalLocations"][()]):
            i, j, k = (int(value) for value in location)
            cells = (slice(b3 * k, b3 * (k + 1)), slice(b2 * j, b2 * (j + 1)), slice(b1 * i, b1 * (i + 1)))
            rho[cells], pressure[cells] = prim[index, 0], prim[index, 4]
    density_unit = sim.code_mass_cgs / sim.code_length_cgs**3
    pressure_unit = density_unit * (sim.code_length_cgs / sim.code_time_cgs) ** 2
    temperature = (pressure / rho) * np.float32(pressure_unit / density_unit * ut.constants.mu * ut.constants.mh
                                                / ut.constants.kb)
    return rho, pressure, temperature


def hot_row_mean(field, hot):
    """Mean of `field` over the hot cells of each x2 row."""
    count = np.sum(hot, axis=(0, 2))
    with np.errstate(invalid="ignore"):
        return np.where(count > 0, np.sum(np.where(hot, field, 0.0), axis=(0, 2), dtype=np.float64) / count, np.nan)


def binned_profiles(ratios, distance_rcl, hot):
    """Mean of each ratio over the hot cells in each d bin, and the cell count per bin."""
    n_bins = len(D_EDGES_RCL) - 1
    bins = np.where(hot, np.digitize(distance_rcl, D_EDGES_RCL[1:-1]), n_bins).astype(np.int32).ravel()
    count = np.bincount(bins, minlength=n_bins + 1)[:n_bins]
    profiles = {}
    with np.errstate(invalid="ignore"):
        for name, ratio in ratios.items():
            total = np.bincount(bins, weights=ratio.ravel(), minlength=n_bins + 1)[:n_bins]
            profiles[name] = np.where(count > 0, total / count, np.nan).tolist()
    return profiles, count.tolist()


def measure_snapshot(path, run, hot_cut, cold_cut, far):
    sim = StratifiedBox(str(find_input_file(run)), dir=str(run))
    r_cl = sim.r_cloud_inserted
    x1min, x2min = (float(sim.reader.get("parthenon/mesh", f"x{n}min")) for n in (1, 2))
    rho, pressure, temperature = load_fields(path, sim)
    dx = (float(sim.reader.get("parthenon/mesh", "x1max")) - x1min) / rho.shape[2]
    cold = temperature < cold_cut
    hot = temperature > hot_cut
    if not cold.any():
        raise ValueError("no cold gas")
    distance_rcl = distance_transform_edt(~cold).astype(np.float32) * np.float32(dx / r_cl)
    cold_cells = np.argwhere(cold)
    centre = cold_cells.mean(axis=0)
    r_ext = float(np.sqrt(np.mean(np.sum((cold_cells - centre) ** 2, axis=1)))) * dx
    v_cold = float(cold.sum()) * dx**3
    del cold_cells, cold

    far_hot = hot & (distance_rcl > far)
    ratios = {name: (field / hot_row_mean(field, far_hot)[None, :, None]).astype(np.float32)
              for name, field in (("rho", rho), ("p", pressure), ("t", temperature))}
    del far_hot, rho, pressure, temperature
    out = {"snapshot": path.name, "r_eff": (3.0 * v_cold / (4.0 * np.pi)) ** (1.0 / 3.0), "r_ext": r_ext,
           "v_cold_over_v0": v_cold / (4 / 3 * np.pi * r_cl**3), "centre_x2": x2min + (centre[1] + 0.5) * dx,
           "far_hot_fraction": float(np.mean(distance_rcl > far))}
    out["profiles"], out["count"] = binned_profiles(ratios, distance_rcl, hot)
    n3, _, n1 = hot.shape
    out["null"] = []
    for shift in ((n3 // 2, 0), (0, n1 // 2), (n3 // 2, n1 // 2)):
        rolled = np.roll(distance_rcl, shift, axis=(0, 2))
        out["null"].append(binned_profiles(ratios, rolled, hot)[0])
    return out


def select_snapshots(run, sim, tgrow_myr, n_tgrow):
    injection_time, _ = blob_injection_time(str(run), sim)
    snapshots = sorted(Path(run).glob("out/parthenon.prim.[0-9]*.phdf"), key=snapshot_number)
    times = np.array([snapshot_time_code(path) for path in snapshots])
    tgrow_code = tgrow_myr * 3.15576e13 / sim.code_time_cgs
    chosen = []
    for n in n_tgrow:
        target = injection_time + n * tgrow_code
        if target > times[-1] + 0.5 * tgrow_code:
            continue
        index = int(np.argmin(np.abs(times - target)))
        if times[index] > injection_time and index not in chosen:
            chosen.append(index)
    return [(snapshots[i], (times[i] - injection_time) / tgrow_code) for i in chosen]


def inner_deficit(values, d_over_r):
    """1 - mean over the d bins inside R_eff."""
    return 1.0 - float(np.nanmean(np.asarray(values, dtype=float)[d_over_r < 1.0]))


def main():
    args = parse_args()
    try:
        plt.style.use("custom_plot")
    except OSError:
        pass
    cache = {} if args.force or not args.cache.is_file() else json.loads(args.cache.read_text())
    key_prefix = f"hot>{args.hot_cut:.3g}|cold<{args.cold_cut:.3g}|far{args.far:g}|"
    tgrow = tgrow_by_run()

    jobs, runs_info = [], {}
    for run in args.runs:
        sim = StratifiedBox(str(find_input_file(run)), dir=str(run))
        name = "/".join(run.parts[-2:])
        runs_info[name] = {"r_cl": sim.r_cloud_inserted, "H": sim.H / sim.code_length_cgs, "snapshots": []}
        for path, n in select_snapshots(run, sim, tgrow[str(run)], args.n_tgrow):
            key = key_prefix + str(path)
            if key not in cache and not args.cached_only:
                jobs.append((key, path, run, n))
            runs_info[name]["snapshots"].append(key)

    if jobs:
        print(f"Measuring {len(jobs)} snapshots", file=sys.stderr)
        with ProcessPoolExecutor(args.workers) as pool:
            futures = {pool.submit(measure_snapshot, path, run, args.hot_cut, args.cold_cut, args.far): (key, path, n)
                       for key, path, run, n in jobs}
            for future, (key, path, n) in futures.items():
                try:
                    cache[key] = {**future.result(), "n_tgrow": n}
                except Exception as exc:
                    print(f"Skipping {path}: {exc}", file=sys.stderr)
                    continue
                print(f"done {path}", file=sys.stderr)
                args.cache.parent.mkdir(parents=True, exist_ok=True)
                args.cache.write_text(json.dumps(cache, indent=1))

    d_centres_rcl = 0.5 * (D_EDGES_RCL[1:] + D_EDGES_RCL[:-1])
    machs = {name: float(name.split("/")[0][1:]) for name in runs_info}
    norm = Normalize(0.0, max(machs.values()))
    cmap = plt.get_cmap("plasma")
    fig = plt.figure(figsize=(21, 9), constrained_layout=True)
    grid = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.15])
    axes = np.empty((2, 3), dtype=object)
    for row in range(2):
        for column in range(3):
            axes[row, column] = fig.add_subplot(grid[row, column], sharey=axes[row, 0] if column else None)
    summary_axes = [fig.add_subplot(grid[row, 3]) for row in range(2)]

    for column, family in enumerate(FAMILIES):
        null_curves = {"rho": [], "p": []}
        for name, info in runs_info.items():
            if round(info["r_cl"]) != family:
                continue
            colour = cmap(norm(machs[name]))
            for key in info["snapshots"]:
                if key not in cache:
                    continue
                item = cache[key]
                d_over_r = d_centres_rcl * info["r_cl"] / item["r_eff"]
                alpha = 0.3 + 0.7 * min(item["n_tgrow"], 4) / 4
                for row, quantity in enumerate(("rho", "p")):
                    axes[row, column].plot(d_over_r, item["profiles"][quantity], color=colour, alpha=alpha, lw=1.3)
                    null_curves[quantity] += [(d_over_r, null[quantity]) for null in item["null"]]
                    deficit = inner_deficit(item["profiles"][quantity], d_over_r)
                    nulls = [inner_deficit(null[quantity], d_over_r) for null in item["null"]]
                    summary_axes[row].errorbar(item["v_cold_over_v0"], deficit,
                                               yerr=[[max(deficit - min(nulls), 0)], [max(max(nulls) - deficit, 0)]],
                                               fmt={500: "o", 50: "s", 5: "^"}[family], color=colour, mec="black",
                                               mew=0.5, ms=7, alpha=alpha, elinewidth=0.8, capsize=2)
                    summary_axes[row].plot(item["v_cold_over_v0"], np.mean(nulls), marker="_", color="grey", ms=10)
                d_t = inner_deficit(item["profiles"]["t"], d_over_r)
                print(f"{name:<24} r_cl/H={info['r_cl'] / info['H']:.2g} n={item['n_tgrow']:.2f} t_grow "
                      f"V/V0={item['v_cold_over_v0']:7.3g} R_eff/H={item['r_eff'] / info['H']:.3g} "
                      f"R_ext/H={item['r_ext'] / info['H']:.3g}  deficit(d<R_eff): "
                      + "  ".join(f"{q}={inner_deficit(item['profiles'][q], d_over_r):+.3f} "
                                  f"[null {np.mean([inner_deficit(n[q], d_over_r) for n in item['null']]):+.3f} "
                                  f"+/- {np.std([inner_deficit(n[q], d_over_r) for n in item['null']]):.3f}]"
                                  for q in QUANTITIES))
        for row, quantity in enumerate(("rho", "p")):
            ax = axes[row, column]
            for d_over_r, null in null_curves[quantity]:
                ax.plot(d_over_r, null, color="grey", alpha=0.25, lw=0.7, zorder=0)
            ax.axhline(1.0, color="black", lw=0.8, ls="--")
            ax.axvline(1.0, color="black", lw=0.8, ls=":")
            ax.set_xscale("log")
            ax.set_xlim(0.03, 100)
            ax.grid(alpha=0.22, which="both")
            ax.set_xlabel(r"$d / R_{\rm eff}$")
        axes[0, column].set_title(rf"$r_{{\rm cl}} = {family}$ pc, $r_{{\rm cl}}/H = {family / 6920:.1e}$")
    axes[0, 0].set_ylabel(r"$\langle\rho_{\rm hot}/\rho_{\rm far}(x_2)\rangle$")
    axes[1, 0].set_ylabel(r"$\langle P_{\rm hot}/P_{\rm far}(x_2)\rangle$")
    axes[0, 0].plot([], [], color="grey", lw=0.7, label="null: $d$ map shifted by half the box")
    axes[0, 0].legend(fontsize=8, loc="lower right")

    for row, label in enumerate((r"\rho", "P")):
        ax = summary_axes[row]
        ax.axhline(0.0, color="black", lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.grid(alpha=0.22, which="both")
        ax.set_xlabel(r"$V_{\rm cold} / V_0$")
        ax.set_ylabel(rf"$1 - \langle {label}/{label}_{{\rm far}}\rangle_{{d<R_{{\rm eff}}}}$ (bars: null range)")
    for family, marker in zip(FAMILIES, ("o", "s", "^")):
        summary_axes[0].scatter([], [], marker=marker, facecolor="none", edgecolor="black", label=f"r_cl = {family} pc")
    summary_axes[0].legend(fontsize=8)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=summary_axes, label=r"$\mathcal{M}_{\rm drive}$ (run name)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
