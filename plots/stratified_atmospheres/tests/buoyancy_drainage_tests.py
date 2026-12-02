#!/usr/bin/env python3
"""Buoyancy frequency and mixed-gas drainage in the t_grow fit window (tests D3, D4 of DEPLETION_TESTS.md).

The non-falling clouds grow on the same ~ c_s / g time as the falling ones, so the time is set by the
stratified hot gas or the mixing-layer gas. In the isothermal atmosphere t_1 = c_iso / g = 0.63 / N_0,
N_0^2 = (1 - 1/gamma) g^2 / c_iso^2, so the two cannot be separated from the input alone.

D3, measured N: row mean hot (T > --hot-cut) rho and P vs x2, ln K = ln P - gamma ln rho, fitted with a line
over |x2 - x2_cold| < --n-window H (capped at 30% of the box height), N^2 = (g / gamma) d ln K / dx2. If
buoyancy sets t_grow, t_grow N should be tighter across runs than t_grow / t_1.

D4, drainage: the passive scalar (prim output s, 1 in the injected cloud, 0 elsewhere; zero everywhere in the
older runs, flagged) and the mixed gas (--cold-cut < T < --mix-cut; 3-5e5 K is mostly background atmosphere). Box rolled in x1, x3 to centre the cold (T < --cold-cut) gas, d = distance to the
nearest cold cell, s_hat = grad d, u = (v - V_cold) . s_hat in the cold-gas frame:
  F_mix(d)  net outward mixed-gas flux through the shell at d (co-area sum / delta d), also through the
            downward- and upward-facing parts (s_hat_2 < -cos 45, > cos 45); in units of the history mdot_cold;
  M_mix(<d) mixed mass inside d, t_drain = M_mix(<d) / F_mix(d) against t_grow;
  dv_2      mass-weighted v_2 - V_2,cold of the mixed gas within 2 R_eff (negative: sinks past the cloud),
            and the offset of its centroid from the cold-mass centroid [pc];
  t_res     M_mix(<2 R_eff) / mdot_cold, the time the mixed gas would take to cool onto the cloud;
  f_orig    cloud-material fraction of each phase.
Drainage-limited growth needs F_mix ~ mdot (mixed gas leaves as fast as cold gas forms) with t_drain ~ t_grow.

Snapshots: --n-snap evenly spaced in each run's t_grow fit window (fit start to min(end, start + 3 t_grow)),
for the runs of tgrow_vs_mach.py (same exclusions and hand-set t_grow). Per-snapshot results are cached in
data/buoyancy_drainage/; the figure only reads the cache.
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
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from scipy.ndimage import distance_transform_edt

import mach_support_regime_plane as plane
import tgrow_vs_mach as tvm
import utils as ut
from cooling import get_c_s
from hot_depletion_around_clouds import hot_row_mean
from hot_flux_divergence_vs_injection_mach import snapshot_number, snapshot_time_code
from hot_inflow_shells import circular_centre, code_units
from mdot_by_surface_orientation import MU_VERTICAL, cold_mass_rate

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "buoyancy_drainage"
FIGURES_DIR = figure_dir(__file__)
GAMMA = 5.0 / 3.0
MYR = 3.15576e13
# Shells in cells: the mixed layer is only a few cells thick at every r_cl.
D_EDGES_CELLS = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0])
FLUX_D_CELLS = (2.0, 4.0, 8.0)  # outer edges of the shells used for the summary F_mix / mdot and t_drain
STALL_VELOCITY = 1.0  # km/s, as in mach_support_regime_plane.py


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-snap", type=int, default=3, help="Snapshots per run in the t_grow fit window")
    parser.add_argument("--cold-cut", type=float, default=2.0e4, help="Cold-phase temperature cut [K]")
    parser.add_argument("--hot-cut", type=float, default=5.0e5, help="Hot-phase temperature cut [K] (D3 profile)")
    parser.add_argument("--mix-cut", type=float, default=3.0e5, help="Upper temperature of the mixed gas [K]")
    parser.add_argument("--n-window", type=float, default=0.25, help="Half-width of the ln K fit [H]")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--runs", nargs="*", help="Only these runs (default: all of tgrow_vs_mach.py)")
    parser.add_argument("--plot-only", action="store_true", help="Do not measure missing snapshots")
    parser.add_argument("-o", "--output", type=Path, default=FIGURES_DIR / "buoyancy_drainage_tests.png")
    return parser.parse_args()


def load_prim(path):
    """rho, v1, v2, v3, P, scalar on the root grid [code units], indexed [x3, x2, x1]."""
    with h5py.File(path, "r") as handle:
        if "Levels" in handle and np.any(handle["Levels"][()] != 0):
            raise ValueError("AMR levels are not supported")
        n1, n2, n3 = (int(n) for n in handle["Info"].attrs["RootGridSize"])
        b1, b2, b3 = (int(n) for n in handle["Info"].attrs["MeshBlockSize"])
        prim = handle["prim"]
        if prim.shape[1] < 6:
            raise ValueError("no passive scalar in the output")
        fields = np.empty((6, n3, n2, n1), np.float32)
        for index, location in enumerate(handle["LogicalLocations"][()]):
            i, j, k = (int(value) for value in location)
            fields[:, b3 * k:b3 * (k + 1), b2 * j:b2 * (j + 1), b1 * i:b1 * (i + 1)] = prim[index, :6]
    return fields


def run_rows():
    """Runs of tgrow_vs_mach.py: t_grow (hand-set where given), fit window [Myr after injection], <v_infall>."""
    results = pickle.load(open(tvm.DEFAULT_CACHE, "rb"))
    settings = plane.load_settings(tvm.DEFAULT_SETTINGS)
    rows = []
    for item in results:
        if item["run"] in settings["excluded"]:
            continue
        override = settings["overrides"].get(item["run"], {})
        manual = bool(override.get("tgrow_myr"))
        if not manual and not np.isfinite(item.get("tgrow_fit_myr", item["tgrow_myr"])):
            continue
        tgrow = float(override["tgrow_myr"]) if manual else float(item["tgrow_myr"])
        fit = override.get("fit") if manual else None
        start = float(fit[0]) if fit else float(item.get("tgrow_fit_start_myr", 0.0))
        stop = float(fit[1]) if fit else start + 3.0 * tgrow
        velocity = (plane.window_mean_velocity(item, override["vwin"]) if override.get("vwin")
                    else float(item["mean_infall_velocity_kms"]))
        rows.append({"run": item["run"], "name": "/".join(Path(item["run"]).parts[-2:]),
                     "group": item["cloud_size_group"], "mach": float(item["mach"]), "tgrow": tgrow,
                     "window": [start, stop], "velocity": velocity,
                     "injection_time_code": float(item["injection_time_code"])})
    return rows


def window_snapshots(row, sim, count):
    """Up to `count` snapshots evenly spaced in the fit window, or the one nearest its middle."""
    to_myr = sim.code_time_cgs / MYR
    snapshots = sorted(Path(row["run"]).glob("out/parthenon.prim.[0-9]*.phdf"), key=snapshot_number)
    times = np.array([(snapshot_time_code(p) - row["injection_time_code"]) * to_myr for p in snapshots])
    last = times.max()
    start, stop = row["window"][0], min(row["window"][1], last)
    inside = np.flatnonzero((times >= start) & (times <= stop))
    if inside.size == 0:
        inside = [int(np.argmin(np.abs(times - 0.5 * (start + stop))))]
    picks = sorted({int(inside[int(round(f))]) for f in np.linspace(0, len(inside) - 1, count)})
    return [(snapshots[i], float(times[i])) for i in picks]


def cache_file(row, path):
    return DATA_DIR / f"{row['name'].replace('/', '_')}_{snapshot_number(path):05d}.json"


def measure_snapshot(task):
    row, path, t_after, args = task
    run = Path(row["run"])
    sim = plane.StratifiedBox(str(run / "strat.in"), dir=str(run))
    reader = sim.reader
    x2min, x2max = (float(reader.get("parthenon/mesh", f"x2{e}")) for e in ("min", "max"))
    length_cgs = sim.code_length_cgs

    fields = load_prim(path)
    temperature = fields[4] / fields[0] * code_units(sim)
    cold = temperature < args.cold_cut
    hot = temperature > args.hot_cut
    if not np.any(cold):
        raise ValueError(f"{path}: no cold gas")
    n2 = fields.shape[2]
    dx = (x2max - x2min) / n2
    x2 = x2min + (np.arange(n2) + 0.5) * dx

    # D3: entropy gradient of the row mean hot gas around the cold-gas height.
    rho_row, p_row = hot_row_mean(fields[0], hot), hot_row_mean(fields[4], hot)
    cold_mass_rows = np.sum(np.where(cold, fields[0], 0.0), axis=(0, 2), dtype=np.float64)
    x2_cold = float(np.sum(cold_mass_rows * x2) / np.sum(cold_mass_rows))
    half_width = min(args.n_window * sim.H / length_cgs, 0.3 * (x2max - x2min))
    window = (np.abs(x2 - x2_cold) < half_width) & np.isfinite(rho_row) & np.isfinite(p_row)
    log_k = np.log(p_row) - GAMMA * np.log(rho_row)
    slope = np.polyfit(x2[window] * length_cgs, log_k[window], 1)[0]  # d ln K / dx2 [cm^-1]
    g = abs(float(sim.g))
    n2_measured = g / GAMMA * slope
    c_iso = get_c_s(sim.T_base) / np.sqrt(GAMMA)
    n_nominal = np.sqrt(1.0 - 1.0 / GAMMA) * g / c_iso
    log_rho_slope = np.polyfit(x2[window] * length_cgs, np.log(rho_row[window]), 1)[0]

    # D4: mixed gas around the cold gas, in the cold-gas frame.
    shift = tuple(cold.shape[a] // 2 - circular_centre(cold, a) for a in (0, 2))
    fields = np.roll(fields, shift, axis=(1, 3))
    cold, hot, temperature = (np.roll(a, shift, axis=(0, 2)) for a in (cold, hot, temperature))
    rho, v1, v2, v3, _, scalar = fields
    mixed = ~cold & (temperature < args.mix_cut)
    cold_mass = float(np.sum(rho[cold], dtype=np.float64))
    v_cold = [float(np.sum(rho[cold] * v[cold], dtype=np.float64) / cold_mass) for v in (v1, v2, v3)]
    cells = float(np.count_nonzero(cold))
    r_eff = (3.0 * cells / (4.0 * np.pi)) ** (1.0 / 3.0)  # [cells]

    distance = distance_transform_edt(~cold).astype(np.float32)
    s3, s2, s1 = np.gradient(distance)
    norm = np.sqrt(s1**2 + s2**2 + s3**2)
    norm[norm == 0] = 1.0
    s1, s2, s3 = s1 / norm, s2 / norm, s3 / norm
    del norm
    u = (v1 - v_cold[0]) * s1 + (v2 - v_cold[1]) * s2 + (v3 - v_cold[2]) * s3

    edges = D_EDGES_CELLS
    bins = np.digitize(distance, edges) - 1
    select = mixed & (bins >= 0) & (bins < len(edges) - 1)
    b = bins[select]
    n_bins = len(edges) - 1
    width = np.diff(edges)  # [cells]
    flux_density = (rho * u)[select].astype(np.float64)
    down, up = (s2[select] < -MU_VERTICAL), (s2[select] > MU_VERTICAL)
    cell_volume = dx**3

    def shell_sum(values, mask=None):
        return np.bincount(b, weights=values if mask is None else np.where(mask, values, 0.0),
                           minlength=n_bins)[:n_bins]

    flux = shell_sum(flux_density) * cell_volume / (width * dx)  # code mass / code time
    flux_down = shell_sum(flux_density, down) * cell_volume / (width * dx)
    flux_up = shell_sum(flux_density, up) * cell_volume / (width * dx)
    mixed_mass_shell = shell_sum(rho[select].astype(np.float64)) * cell_volume
    mixed_mass_inside = np.cumsum(mixed_mass_shell)  # inside each outer edge

    near = mixed & (distance < 2.0 * r_eff)
    near_mass = float(np.sum(rho[near], dtype=np.float64))
    cold_rows = np.nonzero(cold)[1]
    centre2 = float(np.sum(rho[cold] * cold_rows, dtype=np.float64) / cold_mass)
    if near_mass > 0:
        dv2 = float(np.sum(rho[near] * (v2[near] - v_cold[1]), dtype=np.float64) / near_mass)
        rows_near = np.nonzero(near)[1]
        offset = float(np.sum(rho[near] * (rows_near - centre2), dtype=np.float64) / near_mass) * dx
    else:
        dv2, offset = np.nan, np.nan

    def origin(mask):
        mass = float(np.sum(rho[mask], dtype=np.float64))
        return float(np.sum(rho[mask] * scalar[mask], dtype=np.float64)) / mass if mass > 0 and has_scalar else np.nan

    has_scalar = bool(np.any(scalar > 0))

    # History mdot averaged over +-0.1 t_grow around the snapshot.
    times = np.array([-1.0, 0.0, 1.0]) * 0.1 * row["tgrow"] * MYR / sim.code_time_cgs + snapshot_time_code(path)
    mdot = float(cold_mass_rate(run, times)[1])
    to_kms = sim.code_length_cgs / sim.code_time_cgs / 1e5
    result = {
        "run": row["run"], "snapshot": path.name, "t_after_myr": t_after,
        "cuts": [args.cold_cut, args.hot_cut, args.mix_cut], "has_scalar": has_scalar,
        "x2_cold": x2_cold, "window_half_width": half_width, "N2_measured": n2_measured, "N_nominal": n_nominal,
        "H_rho_measured_cm": -1.0 / log_rho_slope if log_rho_slope < 0 else np.nan, "H_cm": sim.H, "g": g,
        "c_iso": c_iso, "r_eff_code": r_eff * dx, "m_cold": cold_mass * cell_volume,
        "m_mixed": float(np.sum(rho[mixed], dtype=np.float64)) * cell_volume, "mdot_history": mdot,
        "d_edges_cells": D_EDGES_CELLS.tolist(), "F_mix": flux.tolist(), "F_mix_down": flux_down.tolist(),
        "F_mix_up": flux_up.tolist(), "M_mix_inside": mixed_mass_inside.tolist(),
        "dv2_mixed_kms": dv2 * to_kms, "offset_mixed_pc": offset, "m_mixed_near": near_mass * cell_volume, "v_cold_kms": [v * to_kms for v in v_cold],
        "f_orig_cold": origin(cold), "f_orig_mixed": origin(mixed), "f_orig_hot": origin(hot),
        "cloud_material": {phase: float(np.sum(rho[mask] * scalar[mask], dtype=np.float64)) * cell_volume
                           for phase, mask in (("cold", cold), ("mixed", mixed), ("hot", hot))},
    }
    output = cache_file(row, path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=1))
    print(f"{row['name']} {path.name}: t-t_inj={t_after:.0f} Myr N/N0={np.sign(n2_measured) * np.sqrt(abs(n2_measured)) / n_nominal:.3g} "
          f"F_mix(3-4 cells)/mdot={flux[3] / mdot:.3g} dv2_mix={dv2 * to_kms:.3g} km/s", flush=True)
    return result


def summarise(row, results, sim_time_unit):
    """Mean over the run's snapshots of the D3 and D4 numbers, times in Myr."""
    def mean(values):
        values = np.asarray(values, dtype=float)
        return float(np.nanmean(values)) if np.any(np.isfinite(values)) else np.nan

    n2 = mean([r["N2_measured"] for r in results])
    n0 = results[0]["N_nominal"]
    edges = np.asarray(results[0]["d_edges_cells"])
    summary = {"N_over_N0": np.sign(n2) * np.sqrt(abs(n2)) / n0, "N0_per_myr": n0 * MYR,
               "tgrow_N": row["tgrow"] * MYR * np.sqrt(max(n2, 0.0)),
               "tgrow_N0": row["tgrow"] * MYR * n0,
               "tgrow_over_t1": row["tgrow"] * MYR * results[0]["g"] / results[0]["c_iso"],
               "dv2_mixed_kms": mean([r["dv2_mixed_kms"] for r in results]),
               "offset_mixed_pc": mean([r["offset_mixed_pc"] for r in results]),
               "offset_over_reff": mean([r["offset_mixed_pc"] / r["r_eff_code"] for r in results]),
               "tres_over_tgrow": mean([r["m_mixed_near"] / r["mdot_history"] * sim_time_unit / MYR / row["tgrow"]
                                        for r in results]),
               "f_orig_cold": mean([r["f_orig_cold"] for r in results]),
               "mixed_over_cold": mean([r["m_mixed"] / r["m_cold"] for r in results])}
    for d in FLUX_D_CELLS:
        i = int(np.flatnonzero(np.isclose(edges[1:], d))[0])
        f = [r["F_mix"][i] / r["mdot_history"] for r in results]
        down = [r["F_mix_down"][i] / r["mdot_history"] for r in results]
        drain = [r["M_mix_inside"][i] / r["F_mix"][i] * sim_time_unit / MYR / row["tgrow"]
                 if r["F_mix"][i] > 0 else np.nan for r in results]
        summary[f"F_over_mdot_{d:g}"] = mean(f)
        summary[f"Fdown_over_mdot_{d:g}"] = mean(down)
        summary[f"tdrain_over_tgrow_{d:g}"] = mean(drain)
    return summary


def main():
    args = parse_args()
    rows = run_rows()
    if args.runs:
        rows = [row for row in rows if row["name"] in args.runs or row["run"] in args.runs]
    tasks, per_run = [], {}
    for row in rows:
        sim = plane.StratifiedBox(str(Path(row["run"]) / "strat.in"), dir=row["run"])
        row["time_unit"] = sim.code_time_cgs
        row["r_over_H"] = sim.r_cloud_inserted * sim.code_length_cgs / sim.H
        per_run[row["name"]] = window_snapshots(row, sim, args.n_snap)
        for path, t_after in per_run[row["name"]]:
            if not cache_file(row, path).is_file() and not args.plot_only:
                tasks.append((row, path, t_after, args))
    print(f"{len(rows)} runs, {len(tasks)} snapshots to measure")
    if tasks:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for future in [pool.submit(measure_snapshot, task) for task in tasks]:
                try:
                    future.result()
                except Exception as exc:
                    print(f"warning: {exc}", file=sys.stderr)

    table = []
    for row in rows:
        results = [json.loads(cache_file(row, p).read_text()) for p, _ in per_run[row["name"]]
                   if cache_file(row, p).is_file()]
        if not results:
            continue
        mismatched = [r["snapshot"] for r in results if r["cuts"] != [args.cold_cut, args.hot_cut, args.mix_cut]]
        if mismatched:
            print(f"warning: {row['name']}: cached with other cuts: {mismatched}")
        table.append({**row, **summarise(row, results, row["time_unit"]), "n": len(results)})

    stalled = np.array([row["velocity"] < STALL_VELOCITY for row in table])
    print(f"\n{'run':32s} {'v':>6s} {'N/N0':>6s} {'tg/t1':>6s} {'tg N0':>6s} {'tg N':>6s} "
          f"{'F2/md':>6s} {'F4/md':>6s} {'Fdn4':>6s} {'td4/tg':>6s} {'tres/tg':>7s} {'dv2mix':>7s} {'off/R':>6s} {'Mmix/Mc':>7s} {'f_orig':>6s}")
    for row, s in sorted(zip(table, stalled), key=lambda p: (p[0]["r_over_H"], p[0]["mach"])):
        print(f"{row['name']:32s} {row['velocity']:6.1f} {row['N_over_N0']:6.2f} {row['tgrow_over_t1']:6.2f} "
              f"{row['tgrow_N0']:6.2f} {row['tgrow_N']:6.2f} {row['F_over_mdot_2']:6.2f} {row['F_over_mdot_4']:6.2f} "
              f"{row['Fdown_over_mdot_4']:6.2f} {row['tdrain_over_tgrow_4']:6.2f} {row['tres_over_tgrow']:7.3f} {row['dv2_mixed_kms']:7.1f} "
              f"{row['offset_over_reff']:6.2f} {row['mixed_over_cold']:7.3f} {row['f_orig_cold']:6.2f}"
              + ("  STALL" if s else ""))
    for group in sorted({row["group"] for row in table}):
        sel = [row for row in table if row["group"] == group and np.isfinite(row["tgrow_N"]) and row["tgrow_N"] > 0]
        if len(sel) > 2:
            spread = lambda key: float(np.std(np.log10([row[key] for row in sel])))
            print(f"{group}: scatter (dex) of t_grow/t_1 {spread('tgrow_over_t1'):.3f}, "
                  f"of t_grow N {spread('tgrow_N'):.3f} ({len(sel)} runs)")

    plot(table, stalled, args.output)


def plot(table, stalled, output):
    norm = TwoSlopeNorm(vcenter=0.3, vmin=0.0, vmax=1.0)
    v_exp = np.sqrt(3.0 / 5.0) * get_c_s(1e6) / 1e5
    colour = [row["velocity"] / v_exp for row in table]
    r_over_h = np.array([row["r_over_H"] for row in table])
    panels = [
        ("N_over_N0", r"measured $N / N_0$ at the cold-gas height", "linear"),
        ("tgrow_N", r"$t_{\rm grow}\,N$ (measured $N$)", "log"),
        ("F_over_mdot_4", r"$F_{\rm mix}(d = 3$--$4$ cells$) / \dot m_{\rm cold}$ (cold frame)", "symlog"),
        ("dv2_mixed_kms", r"$\langle v_2 \rangle_{\rm mix} - V_{2,\rm cold}$ within $2R_{\rm eff}$ [km/s]", "symlog"),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 5.0), constrained_layout=True)
    for ax, (key, label, scale) in zip(axes, panels):
        values = np.array([row[key] for row in table])
        for row, x, y, c, s in zip(table, r_over_h, values, colour, stalled):
            sc = ax.scatter(x, y, c=[c], cmap=plane.VINFALL_CMAP, norm=norm, marker=plane.GROUP_MARKERS[row["group"]],
                            s=95 if s else 55, edgecolors="C3" if s else "black", linewidths=2.0 if s else 0.6, zorder=3)
            ax.annotate(row["name"], (x, y), xytext=(4, 2), textcoords="offset points", fontsize=5.5,
                        color="C3" if s else "0.3")
        if key == "tgrow_N":
            ax.scatter(r_over_h, [row["tgrow_N0"] for row in table], marker="_", s=80, color="0.5", zorder=2)
        reference = {"N_over_N0": 1.0, "tgrow_N": None, "F_over_mdot_4": 1.0, "dv2_mixed_kms": 0.0}[key]
        if reference is not None:
            ax.axhline(reference, color="0.5", ls=":", lw=1.2)
        ax.set_xscale("log")
        if scale == "symlog":
            ax.set_yscale("symlog", linthresh=1.0 if key == "dv2_mixed_kms" else 0.1)
        else:
            ax.set_yscale(scale)
        ax.set_xlabel(r"$r_{\rm cl}/H$")
        ax.set_title(label, fontsize=10)
        ax.grid(alpha=0.25, which="both")
    axes[1].legend(handles=[Line2D([], [], marker="_", ls="", color="0.5", markersize=10, label=r"$t_{\rm grow}N_0$ (input)"),
                            Line2D([], [], marker="o", ls="", markerfacecolor="0.8", markeredgecolor="C3",
                                   markeredgewidth=2.0, markersize=8, label="stalled")], fontsize=8)
    colorbar = fig.colorbar(sc, ax=axes, pad=0.01, extend="both")
    colorbar.set_label(r"$\langle v_{\rm infall}\rangle / v_{\rm exp}$")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
