#!/usr/bin/env python3
"""Cold-gas growth split by the orientation of the cloud surface (vertical vs horizontal normals).

Test of the 1/N picture: if growth is fed by buoyant (vertical) motions, the condensation should
happen mostly on the top/bottom surfaces (normal close to x2). If the side surfaces (normal close to
the horizontal plane) dominate, that picture is ruled out.

Per snapshot (uniform root grid only), with the local surface normal n = grad(f) / |grad f| (outward,
cold -> hot) of f = Gaussian-smoothed (--sigma cells) indicator of T < --t-surf, and mu = n_2:
  cooling   dm/dt_i = rho^2 Lambda(T) / (n_H^2 normalisation) dV / (5/2 k (T_hot - T_cold) / mu m_H)
            over the mixing-layer cooling cells (--t-cool-min < T < Tceil), each assigned the mu of its own
            cell (the cold phase just above Tfloor radiates 85-99% of the total but is not condensing gas);
  area      |grad f| dV (integrates to the area of the T = t_surf surface);
  kinematic -rho (v - V_cold) . n |grad f| dV, the net Eulerian mass flux into the smoothed surface in
            the frame of the cold gas (ignores the motion of the surface itself, so only a cross-check).
"Vertical" is |mu| > cos 45 deg (top: mu > 0, bottom: mu < 0). For an isotropic surface the vertical
area fraction is 1 - 1/sqrt(2) = 0.29, so the ratio of dm/dt fraction to area fraction is what matters.
Also: total cooling dm/dt vs the history-file d m_cold / dt (calibration of the estimator).

Left: dm/dt and area per unit mu (normalised) vs mu, one line per snapshot. Middle: vertical fraction
of dm/dt (cooling, kinematic) and of area vs t - t_inj. Right: cooling dm/dt vs d m_c / dt.
Results cached under data/mdot_by_surface_orientation.json.
"""

import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

import utils as ut
from adjust_ics import StratifiedBox
from hot_flux_divergence_vs_injection_mach import snapshot_number, snapshot_time_code
FIGURES_DIR = figure_dir(__file__)
from mass_mdot_by_injection_mach import blob_injection_time
from tgrow_by_radius_mach import find_input_file, history_columns

# StratifiedBox rewrites strat.in when loaded; analysis must never change a run's inputs.
ut.AthenaPKInputFileReader.save = lambda self: None

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_RUN = Path("/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100/m0.5/r500")
MU_EDGES = np.linspace(-1.0, 1.0, 21)
MU_VERTICAL = 1.0 / np.sqrt(2.0)
MARGIN = 12  # cells kept above/below the cold gas in x2


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, nargs="?", default=DEFAULT_RUN)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--cache", type=Path, default=DATA_DIR / "mdot_by_surface_orientation.json")
    parser.add_argument("--t-surf", type=float, default=1.0e5, help="Temperature of the cloud surface [K]")
    parser.add_argument("--t-hot", type=float, default=1.0e6, help="Hot-phase temperature for the enthalpy [K]")
    parser.add_argument("--t-cool-min", type=float, default=2.0e4,
                        help="Lowest temperature of the cooling cells counted [K]")
    parser.add_argument("--sigma", type=float, default=1.5, help="Smoothing of the cold indicator [cells]")
    parser.add_argument("--first", type=int, default=1, help="First snapshot after injection to use")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--force", action="store_true", help="Ignore the cache")
    return parser.parse_args()


def load_cooling_table(reader):
    table = np.loadtxt(reader.get("cooling", "table_filename"))
    return table[:, 0], table[:, 1]


def load_fields(path):
    """rho, v1, v2, v3, P on the root grid [code units], indexed [x3, x2, x1]."""
    with h5py.File(path, "r") as handle:
        if "Levels" in handle and np.any(handle["Levels"][()] != 0):
            raise ValueError("AMR levels are not supported")
        n1, n2, n3 = (int(n) for n in handle["Info"].attrs["RootGridSize"])
        b1, b2, b3 = (int(n) for n in handle["Info"].attrs["MeshBlockSize"])
        fields = np.empty((5, n3, n2, n1), np.float32)
        prim = handle["prim"]
        for index, location in enumerate(handle["LogicalLocations"][()]):
            i, j, k = (int(value) for value in location)
            fields[:, b3 * k:b3 * (k + 1), b2 * j:b2 * (j + 1), b1 * i:b1 * (i + 1)] = prim[index, :5]
    return fields


def mu_histogram(mu, weights):
    return np.histogram(mu, bins=MU_EDGES, weights=weights)[0].tolist()


def split(mu, weights):
    """Total, top (mu > cos 45) and bottom (mu < -cos 45) sums."""
    return {"total": float(np.sum(weights)), "top": float(np.sum(weights[mu > MU_VERTICAL])),
            "bottom": float(np.sum(weights[mu < -MU_VERTICAL]))}


def measure_snapshot(path, run, t_surf, t_hot, t_cool_min, sigma):
    sim = StratifiedBox(str(find_input_file(run)), dir=str(run))
    reader = sim.reader
    density_unit = sim.code_mass_cgs / sim.code_length_cgs**3
    velocity_unit = sim.code_length_cgs / sim.code_time_cgs
    t_ceil = float(reader.get("cooling", "Tceil"))
    x_h = 1.0 - float(reader.get("hydro", "He_mass_fraction"))
    dx = (float(reader.get("parthenon/mesh", "x1max")) - float(reader.get("parthenon/mesh", "x1min"))) \
        / int(reader.get("parthenon/mesh", "nx1"))
    dv_cgs = (dx * sim.code_length_cgs) ** 3

    fields = load_fields(path)
    temperature = fields[4] / fields[0] * np.float32(velocity_unit**2 * ut.constants.mu * ut.constants.mh
                                                     / ut.constants.kb)
    rows = np.flatnonzero(np.any(temperature < t_ceil, axis=(0, 2)))
    if rows.size == 0:
        raise ValueError("no cold gas")
    window = slice(max(rows[0] - MARGIN, 0), min(rows[-1] + MARGIN + 1, temperature.shape[1]))
    temperature = temperature[:, window]
    rho, v1, v2, v3 = (field[:, window] for field in fields[:4])
    del fields

    cold = temperature < t_surf
    mass = rho * cold
    v_cold = [float(np.sum(mass * v) / np.sum(mass)) for v in (v1, v2, v3)]
    m_cold = float(np.sum(mass, dtype=np.float64)) * dx**3
    del mass

    # Smoothed indicator: periodic in x1, x3; the x2 window has MARGIN cells of hot gas on each side.
    f = gaussian_filter(cold.astype(np.float32), sigma, mode=("wrap", "nearest", "wrap"))
    g3, g2, g1 = np.gradient(f, dx)
    del f
    grad = np.sqrt(g1**2 + g2**2 + g3**2)
    with np.errstate(invalid="ignore", divide="ignore"):
        n1, n2, n3 = (-g / grad for g in (g1, g2, g3))  # -grad f points from cold to hot
    del g1, g2, g3
    surface = grad > 1e-3 * grad.max()
    mu_s = n2[surface]
    area = grad[surface] * dx**3
    inflow = -rho[surface] * ((v1[surface] - v_cold[0]) * n1[surface] + (v2[surface] - v_cold[1]) * n2[surface]
                              + (v3[surface] - v_cold[2]) * n3[surface]) * area  # [code mass / code time]

    log_t, log_lambda = load_cooling_table(reader)
    cooling = (temperature > t_cool_min) & (temperature < t_ceil)
    n_h = rho[cooling].astype(np.float64) * density_unit * x_h / ut.constants.mh
    edot = n_h**2 * 10.0 ** np.interp(np.log10(temperature[cooling]), log_t, log_lambda) * dv_cgs  # erg/s
    enthalpy = 2.5 * ut.constants.kb * (t_hot - 1.0e4) / (ut.constants.mu * ut.constants.mh)
    mdot_cool = edot / enthalpy * sim.code_time_cgs / sim.code_mass_cgs  # [code mass / code time]
    # Cooling cells far from the smoothed surface have no normal; they are dropped and their share reported.
    mu_c = n2[cooling]
    undefined = ~np.isfinite(mu_c)
    out = {"snapshot": path.name, "time": snapshot_time_code(path), "m_cold": m_cold, "v_cold": v_cold,
           "cooling_cells_without_normal": float(np.sum(mdot_cool[undefined]) / np.sum(mdot_cool))}
    mu_c, mdot_cool = mu_c[~undefined], mdot_cool[~undefined]

    out["cool"] = {**split(mu_c, mdot_cool), "hist": mu_histogram(mu_c, mdot_cool)}
    out["area"] = {**split(mu_s, area), "hist": mu_histogram(mu_s, area)}
    out["kin"] = {**split(mu_s, inflow), "hist": mu_histogram(mu_s, inflow)}
    return out


def cold_mass_rate(run, times):
    """d m_c / dt from the history file, averaged over each interval between snapshots."""
    history = run / "out" / "parthenon.out1.hst"
    names = history_columns(history)
    data = np.atleast_2d(np.loadtxt(history))
    t, mc = data[:, names.index("time")], data[:, names.index("mc")]
    edges = np.concatenate([[times[0] - 0.5 * (times[1] - times[0])], 0.5 * (times[1:] + times[:-1]),
                            [times[-1] + 0.5 * (times[-1] - times[-2])]])
    return np.diff(np.interp(edges, t, mc)) / np.diff(edges)


def vertical_fraction(item):
    return (item["top"] + item["bottom"]) / item["total"]


def main():
    args = parse_args()
    try:
        plt.style.use("custom_plot")
    except OSError:
        pass
    name = "/".join(args.run.parts[-2:])
    output = args.output or FIGURES_DIR / (f"mdot_by_surface_orientation_{name.replace('/', '_')}"
                                           f"_cool{args.t_cool_min:.0e}.png")
    cache = {} if args.force or not args.cache.is_file() else json.loads(args.cache.read_text())
    key_prefix = f"surf<{args.t_surf:.3g}|cool>{args.t_cool_min:.3g}|sigma{args.sigma:g}|"

    sim = StratifiedBox(str(find_input_file(args.run)), dir=str(args.run))
    injection_time, _ = blob_injection_time(str(args.run), sim)
    snapshots = sorted(args.run.glob("out/parthenon.prim.[0-9]*.phdf"), key=snapshot_number)
    snapshots = [path for path in snapshots if snapshot_time_code(path) > injection_time][args.first - 1:]
    keys = [key_prefix + str(path) for path in snapshots]
    jobs = [(key, path) for key, path in zip(keys, snapshots) if key not in cache]
    if jobs:
        print(f"Measuring {len(jobs)} snapshots", file=sys.stderr)
        with ProcessPoolExecutor(args.workers) as pool:
            futures = {pool.submit(measure_snapshot, path, args.run, args.t_surf, args.t_hot,
                                   args.t_cool_min, args.sigma): (key, path)
                       for key, path in jobs}
            for future, (key, path) in futures.items():
                try:
                    cache[key] = future.result()
                except Exception as exc:
                    print(f"Skipping {path}: {exc}", file=sys.stderr)
                    continue
                print(f"done {path}", file=sys.stderr)
                args.cache.parent.mkdir(parents=True, exist_ok=True)
                args.cache.write_text(json.dumps(cache, indent=1))

    items = [cache[key] for key in keys if key in cache]
    times = np.array([item["time"] for item in items])
    dmdt = cold_mass_rate(args.run, times)
    t_rel = times - injection_time
    mu_centres = 0.5 * (MU_EDGES[1:] + MU_EDGES[:-1])
    dmu = np.diff(MU_EDGES)

    fig, (ax_mu, ax_frac, ax_cal) = plt.subplots(1, 3, figsize=(18, 5.5), constrained_layout=True)
    cmap = plt.get_cmap("viridis")
    for index, item in enumerate(items):
        colour = cmap(index / max(len(items) - 1, 1))
        for quantity, style in (("cool", "-"), ("area", ":")):
            hist = np.asarray(item[quantity]["hist"])
            ax_mu.plot(mu_centres, hist / (np.sum(hist) * dmu), color=colour, ls=style, lw=1.2, alpha=0.8)
    ax_mu.axhline(0.5, color="black", lw=0.8, ls="--")
    for edge in (-MU_VERTICAL, MU_VERTICAL):
        ax_mu.axvline(edge, color="grey", lw=0.8)
    ax_mu.plot([], [], color="black", ls="-", label=r"$\dot m_{\rm cool}$")
    ax_mu.plot([], [], color="black", ls=":", label="area")
    ax_mu.plot([], [], color="black", ls="--", lw=0.8, label="isotropic")
    ax_mu.set_xlabel(r"$\mu = \hat n \cdot \hat x_2$ (outward normal; $+1$ top, $-1$ bottom)")
    ax_mu.set_ylabel("normalised per unit $\\mu$")
    ax_mu.legend(fontsize=9)
    ax_mu.grid(alpha=0.22)

    for quantity, label, marker in (("cool", r"$\dot m_{\rm cool}$", "o"), ("kin", r"$\dot m_{\rm kin}$ (net inflow)", "s"),
                                    ("area", "area", "^")):
        ax_frac.plot(t_rel, [vertical_fraction(item[quantity]) for item in items], marker=marker, label=label)
    ax_frac.plot(t_rel, [item["cool"]["bottom"] / item["cool"]["total"] for item in items], color="C0", ls="--",
                 lw=0.9, label=r"$\dot m_{\rm cool}$, bottom only")
    ax_frac.axhline(1.0 - MU_VERTICAL, color="black", lw=0.8, ls="--", label="isotropic area")
    ax_frac.axhline(0.5, color="grey", lw=0.8, ls=":")
    ax_frac.set_xlabel(r"$t - t_{\rm inj}$ [Myr]")
    ax_frac.set_ylabel(r"fraction through $|\mu| > \cos 45^\circ$")
    ax_frac.set_ylim(-0.1, 1.1)
    ax_frac.legend(fontsize=8)
    ax_frac.grid(alpha=0.22)

    mdot_cool = np.array([item["cool"]["total"] for item in items])
    ax_cal.plot(t_rel, mdot_cool, marker="o", label=r"$\dot m_{\rm cool}$ (all cooling cells)")
    ax_cal.plot(t_rel, dmdt, marker="s", label=r"$d m_c / dt$ (history)")
    ax_cal.plot(t_rel, [item["kin"]["total"] for item in items], marker="^", label=r"$\dot m_{\rm kin}$")
    ax_cal.axhline(0.0, color="black", lw=0.8)
    ax_cal.set_xlabel(r"$t - t_{\rm inj}$ [Myr]")
    ax_cal.set_ylabel(r"$M_\odot$ / Myr")
    ax_cal.legend(fontsize=8)
    ax_cal.grid(alpha=0.22)
    fig.suptitle(f"{name}: cold-gas growth by surface orientation ($T_{{\\rm surf}} = {args.t_surf:.0e}$ K, "
                 f"cooling cells ${args.t_cool_min:.0e} < T < T_{{\\rm ceil}}$)")

    print(f"{'t-t_inj':>8} {'m_cold':>10} {'dmc/dt':>9} {'mdot_cool':>9} {'f_v cool':>8} {'top':>5} {'bot':>5} "
          f"{'f_v kin':>8} {'mdot_kin':>9} {'f_v area':>8} {'enh':>5} {'v2_cold':>8} {'no-n':>5}")
    for t, rate, item in zip(t_rel, dmdt, items):
        f_cool, f_area = vertical_fraction(item["cool"]), vertical_fraction(item["area"])
        print(f"{t:8.1f} {item['m_cold']:10.3e} {rate:9.3g} {item['cool']['total']:9.3g} {f_cool:8.3f} "
              f"{item['cool']['top'] / item['cool']['total']:5.2f} {item['cool']['bottom'] / item['cool']['total']:5.2f} "
              f"{vertical_fraction(item['kin']):8.3f} {item['kin']['total']:9.3g} {f_area:8.3f} {f_cool / f_area:5.2f} "
              f"{item['v_cold'][1] * sim.code_length_cgs / sim.code_time_cgs / 1e5:8.1f} "
              f"{item['cooling_cells_without_normal']:5.2f}")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    print(f"Saved to: {output}")


if __name__ == "__main__":
    main()
