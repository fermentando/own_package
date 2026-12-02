"""Temperature z-slices through the cloud for runs at the same Mach number but different r_cl, with
the distance from the cloud at which T ~ 1e5 K gas is found.

Rows = r_cl, columns = the same t - t_inj in units of each run's t_cc or t_grow (--unit; the runs never overlap in Myr
after injection: r_cl = 5 pc stops at ~6 Myr, r_cl = 500 pc has its first snapshot at ~26 Myr).
"1e5 K gas" = cells with 10^4.7 < T < 10^5.3 K, over the whole 3D box; its distance is measured from
the centroid of the cold gas (T < 2e4 K), periodic (minimum image) in x1 and x3. R50 / R90 enclose
50% / 90% of that volume. Slices: the x3 plane of the cold centroid, with the 1e5 K contour and
circles at R50 and R90. A second figure shows the cumulative distributions.
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import os
import pickle
import sys
from multiprocessing import Pool

import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle

sys.argv, _argv = sys.argv[:1], sys.argv  # infall_survival_projections parses argv on import
import infall_survival_projections as isp
sys.argv = _argv
import utils as ut

MACH = "m0.3"
RUNS = ["r10", "r50", "r500"]  # r_cloud_inserted = 5, 50, 500 pc (the r10 folder holds r_cl = 5)
TIMES = {"t_cc": [0.25, 1.0, 2.5, 5.0], "t_grow": [0.5, 1.0, 2.0, 3.0]}  # default columns per --unit
UNIT_TEX = {"t_cc": r"t_{\rm cc}", "t_grow": r"t_{\rm grow}"}
T_COLD = 2e4
LOG_T_MIX = (4.7, 5.3)
T_RANGE = (1e4, 1e7)
R_BINS = np.linspace(0, 80, 801)  # r / r_cl
CACHE_DIR = os.path.join(os.path.expanduser("~"), "Analysis", "radius_T1e5_slices")


def time_unit(run):
    """--unit in Myr (= code time): t_cc, or the fitted t_grow stored by mach_support_regime_plane.py."""
    if ARGS.unit == "t_cc":
        return isp.cloud_crushing_time(run)
    with open(isp.MACH_CACHE, "rb") as handle:
        tgrow = {os.path.normpath(item["run"]): item["tgrow_myr"] for item in pickle.load(handle)}
    return tgrow[os.path.normpath(run)]


def load_rho_T(path, pars):
    """rho [code] and T [K] as (x3, x2, x1) arrays, T as in read_hdf5."""
    vel_cgs = pars["length_cgs"] / pars["time_cgs"]
    with h5py.File(path, "r") as f:
        mb3, mb2, mb1 = f["Info"].attrs["MeshBlockSize"]
        nx3, nx2, nx1 = f["Info"].attrs["RootGridSize"]
        rho = np.zeros((nx3, nx2, nx1), dtype=np.float32)
        prs = np.zeros_like(rho)
        for i, (lx, ly, lz) in enumerate(f["LogicalLocations"][()]):
            sl = (slice(lz * mb3, (lz + 1) * mb3), slice(ly * mb2, (ly + 1) * mb2), slice(lx * mb1, (lx + 1) * mb1))
            rho[sl] = f["prim"][i, 0]
            prs[sl] = f["prim"][i, 4]
    T = prs / rho * vel_cgs**2 / ut.constants.kb * ut.constants.mu * ut.constants.mh
    return rho, T


def periodic_centroid(mask, weight, axis_len, axis):
    """Circular mean of the cell index along a periodic axis."""
    w = np.sum(np.where(mask, weight, 0), axis=tuple(a for a in range(3) if a != axis))
    phase = 2 * np.pi * (np.arange(axis_len) + 0.5) / axis_len
    angle = np.arctan2(np.sum(w * np.sin(phase)), np.sum(w * np.cos(phase)))
    return (angle % (2 * np.pi)) / (2 * np.pi) * axis_len - 0.5


def analyse(task):
    run, t_after = task
    pars = isp.read_inputs(run)
    path, time = isp.snapshot_for_time(run, pars["t_inj"] + t_after)
    cache = os.path.join(CACHE_DIR, f"{isp.run_name(run)}_{os.path.basename(path)}.npz")
    if os.path.exists(cache) and not ARGS.recompute:
        return dict(np.load(cache))
    print(f"Analysing {path}", flush=True)
    rho, T = load_rho_T(path, pars)
    nx3, nx2, nx1 = T.shape
    x1min, x1max, x2min, x2max = pars["extent"]
    dx = (x1max - x1min) / nx1  # cubic cells
    cold = T < T_COLD
    c3 = periodic_centroid(cold, rho, nx3, 0)
    c1 = periodic_centroid(cold, rho, nx1, 2)
    c2 = np.sum(np.sum(np.where(cold, rho, 0), axis=(0, 2)) * np.arange(nx2)) / np.sum(rho[cold])

    mix = (T > 10 ** LOG_T_MIX[0]) & (T < 10 ** LOG_T_MIX[1])
    k3, k2, k1 = np.nonzero(mix)
    d1 = (k1 - c1 + nx1 / 2) % nx1 - nx1 / 2
    d3 = (k3 - c3 + nx3 / 2) % nx3 - nx3 / 2
    r = np.sqrt(d1**2 + (k2 - c2) ** 2 + d3**2) * dx / pars["r_cl"]
    hist, _ = np.histogram(r, bins=R_BINS)
    r50, r90 = np.percentile(r, [50, 90]) if r.size else (np.nan, np.nan)

    k = int(round(c3)) % nx3
    out = dict(T=T[k], time=time - pars["t_inj"], hist=hist, r50=r50, r90=r90, n_mix=r.size,
               n_cold=int(cold.sum()), centre=np.array([x1min + (c1 + 0.5) * dx, x2min + (c2 + 0.5) * dx]))
    np.savez_compressed(cache, **out)
    return out


def slice_figure(runs, results, t_unit):
    ncol = len(ARGS.times)
    fig, axes = plt.subplots(len(runs), ncol, figsize=(2.3 * ncol + 1.0, 4.4 * len(runs)), squeeze=False)
    norm = LogNorm(*T_RANGE)
    for i, run in enumerate(runs):
        pars = isp.read_inputs(run)
        r_cl = pars["r_cl"]
        x1min, x1max, x2min, x2max = pars["extent"]
        for j in range(ncol):
            res = results[i * ncol + j]
            cx, cy = res["centre"]
            # coordinates relative to the cold centroid in r_cl; roll x1 so the cloud is centred
            nx1 = res["T"].shape[1]
            dx = (x1max - x1min) / nx1
            shift = int(round(nx1 / 2 - (cx - x1min) / dx))
            T = np.roll(res["T"], shift, axis=1)
            extent = [(x1min - dx * shift - cx) / r_cl, (x1max - dx * shift - cx) / r_cl,
                      (x2min - cy) / r_cl, (x2max - cy) / r_cl]
            ax = axes[i, j]
            im = ax.imshow(T, origin="lower", extent=extent, cmap="RdYlBu_r", norm=norm,
                           interpolation="nearest", aspect="equal")
            x = np.linspace(extent[0], extent[1], T.shape[1])
            y = np.linspace(extent[2], extent[3], T.shape[0])
            ax.contour(x, y, np.log10(T), levels=[5.0], colors="k", linewidths=0.6)
            for radius, ls in ((res["r50"], "--"), (res["r90"], ":")):
                ax.add_patch(Circle((0, 0), radius, fill=False, ec="k", ls=ls, lw=1.0))
            half = ARGS.zoom
            ax.set_xlim(-half, half)
            ax.set_ylim(-half, half)
            if i == 0:
                ax.set_title(rf"$t - t_{{\rm inj}} = {ARGS.times[j]:g}\,{UNIT_TEX[ARGS.unit]}$", fontsize=10)
            ax.text(0.03, 0.03,
                    f"{float(res['time']):.3g} Myr = {float(res['time']) / t_unit[run]:.2f} ${UNIT_TEX[ARGS.unit]}$" + "\n"
                    + rf"$R_{{50}} = {float(res['r50']):.1f}\,r_{{\rm cl}}$ ({float(res['r50']) * r_cl:.3g} pc)" + "\n"
                    + rf"$R_{{90}} = {float(res['r90']):.1f}\,r_{{\rm cl}}$ ({float(res['r90']) * r_cl:.3g} pc)",
                    transform=ax.transAxes, fontsize=7, va="bottom",
                    bbox=dict(fc="w", ec="none", alpha=0.75, pad=1.5))
            if i == len(runs) - 1:
                ax.set_xlabel(r"$(x - x_{\rm cold}) / r_{\rm cl}$")
        axes[i, 0].set_ylabel(rf"$r_{{\rm cl}} = {r_cl:g}$ pc" + "\n" + r"$(y - y_{\rm cold}) / r_{\rm cl}$")
    cbar = fig.colorbar(im, ax=axes, shrink=0.5, pad=0.02)
    cbar.set_label(r"$T$ [K]  (z-slice through cold centroid; black: $10^5$ K)")
    fig.suptitle(f"{MACH}: dashed / dotted circles enclose 50\\% / 90\\% of the "
                 rf"$10^{{{LOG_T_MIX[0]}}}-10^{{{LOG_T_MIX[1]}}}$ K gas (3D)", y=0.93, fontsize=11)
    return fig


def mixing_length(run):
    """c_s * t_cool,mix [code length = pc], with t_cool,mix as in tcoolmix_over_tcc_vs_mach.ipynb:
    rho_mix = sqrt(rho_hot rho_cl), T_mix = sqrt(T_hot T_cl) at the cloud insertion height, and c_s
    at T_hot, T_mix or T_cl (--cs). StratifiedBox rewrites its input file, so it gets a scratch copy."""
    from stratified_box import StratifiedBox
    from cooling import get_t_cool_cgs
    copy = os.path.join(CACHE_DIR, f"{isp.run_name(run)}_strat.in")
    with open(os.path.join(run, "strat.in")) as src, open(copy, "w") as dst:
        dst.write(src.read())
    sim = StratifiedBox(copy, dir=run)
    rho_mix = np.sqrt(sim.env_rho * sim.cloud_rho)
    T_mix = np.sqrt(sim.T_base * sim.T_cloud)
    t_cool_mix = get_t_cool_cgs(rho_mix, T_mix, sim.mbar) * sim._get_lambda_units()
    c_s = sim._get_c_s({"hot": sim.T_base, "mix": T_mix, "cold": sim.T_cloud}[ARGS.cs])
    return c_s * t_cool_mix / sim.code_length_cgs


def cdf_figure(runs, results, length=None):
    """CDFs against r / r_cl, or against r / length[run] when length (pc per run) is given."""
    ncol = len(ARGS.times)
    fig, axes = plt.subplots(1, ncol, figsize=(3.6 * ncol, 3.4), sharey=True)
    centres = 0.5 * (R_BINS[1:] + R_BINS[:-1])
    for j in range(ncol):
        ax = axes[j]
        for i, run in enumerate(runs):
            res = results[i * ncol + j]
            r_cl = isp.read_inputs(run)["r_cl"]
            cdf = np.cumsum(res["hist"]) / max(res["hist"].sum(), 1)
            x = centres if length is None else centres * r_cl / length[run]
            ax.plot(x, cdf, label=rf"$r_{{\rm cl}} = {r_cl:g}$ pc")
        ax.axhline(0.5, color="0.6", lw=0.6, ls="--")
        ax.axhline(0.9, color="0.6", lw=0.6, ls=":")
        ax.set_xscale("log")
        ax.set_title(rf"${ARGS.times[j]:g}\,{UNIT_TEX[ARGS.unit]}$", fontsize=10)
        if length is None:
            ax.set_xlim(0.5, R_BINS[-1])
            ax.set_xlabel(r"$r / r_{\rm cl}$")
        else:
            ax.set_xlabel(rf"$r / (c_{{s,{{\rm {ARGS.cs}}}}}\, t_{{\rm cool,mix}})$")
    axes[0].set_ylabel(r"$V(<r) / V_{\rm tot}$, $10^5$ K gas")
    axes[0].legend(fontsize=8)
    return fig


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    runs = [isp.BASE + f"mach_test_chi100/{MACH}/{r}/" for r in RUNS]
    t_unit = {run: time_unit(run) for run in runs}
    for run in runs:
        print(f"{run}: {ARGS.unit} = {t_unit[run]:.4g} Myr, t_cc = {isp.cloud_crushing_time(run):.4g} Myr")
    tasks = [(run, t * t_unit[run]) for run in runs for t in ARGS.times]
    with Pool(ARGS.n_procs) as pool:
        results = pool.map(analyse, tasks)

    print(f"{'run':>6} {'t/' + ARGS.unit:>8} {'t [Myr]':>9} {'R50/r_cl':>9} {'R90/r_cl':>9} {'R50 [pc]':>9} {'R90 [pc]':>9} {'V_mix/V_cold':>12}")
    for (run, _), res in zip(tasks, results):
        r_cl = isp.read_inputs(run)["r_cl"]
        t = float(res["time"])
        print(f"{r_cl:>6g} {t / t_unit[run]:>8.2f} {t:>9.3g} {float(res['r50']):>9.2f} {float(res['r90']):>9.2f} "
              f"{float(res['r50']) * r_cl:>9.3g} {float(res['r90']) * r_cl:>9.3g} {int(res['n_mix']) / max(int(res['n_cold']), 1):>12.3g}")

    os.makedirs(os.path.dirname(ARGS.output), exist_ok=True)
    fig = slice_figure(runs, results, t_unit)
    print(f"Saving figure to {ARGS.output}")
    fig.savefig(ARGS.output, bbox_inches="tight", dpi=ARGS.dpi)
    fig = cdf_figure(runs, results)
    cdf_path = ARGS.output.replace(".png", "_cdf.png")
    print(f"Saving figure to {cdf_path}")
    fig.savefig(cdf_path, bbox_inches="tight", dpi=ARGS.dpi)

    length = {run: mixing_length(run) for run in runs}
    print(f"\n{'run':>6} {'c_s t_cool,mix [pc]':>20} {'r_cl / (c_s t_cool,mix)':>24}   (c_s at T_{ARGS.cs})")
    for run in runs:
        r_cl = isp.read_inputs(run)["r_cl"]
        print(f"{r_cl:>6g} {length[run]:>20.4g} {r_cl / length[run]:>24.4g}")
    print(f"{'run':>6} {'t/' + ARGS.unit:>8} {'R50/(cs tcm)':>13} {'R90/(cs tcm)':>13}")
    for (run, _), res in zip(tasks, results):
        r_cl = isp.read_inputs(run)["r_cl"]
        scale = r_cl / length[run]
        print(f"{r_cl:>6g} {float(res['time']) / t_unit[run]:>8.2f} {float(res['r50']) * scale:>13.4g} {float(res['r90']) * scale:>13.4g}")
    fig = cdf_figure(runs, results, length)
    cdf_path = ARGS.output.replace(".png", f"_cdf_cs{ARGS.cs}_tcoolmix.png")
    print(f"Saving figure to {cdf_path}")
    fig.savefig(cdf_path, bbox_inches="tight", dpi=ARGS.dpi)


parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--recompute", action="store_true", help="Ignore cached slices")
parser.add_argument("--n_procs", type=int, default=6)
parser.add_argument("--zoom", type=float, default=24.0, help="Half-width of the panels around the cold centroid [r_cl]")
parser.add_argument("--dpi", type=float, default=200)
parser.add_argument("--unit", choices=["t_cc", "t_grow"], default="t_cc",
                    help="Column time unit: t_cc, or the fitted t_grow (tgrow_myr) from the mach_support cache")
parser.add_argument("--times", type=float, nargs="+", default=None, help="t - t_inj per column, in --unit")
parser.add_argument("--cs", choices=["hot", "mix", "cold"], default="hot",
                    help="Temperature of the sound speed in the c_s t_cool,mix CDF (T_base, sqrt(T_base T_cloud), T_cloud)")
parser.add_argument("--output", default=None,
                    help=f"Default ~/Figures/StratifiedAtmospheres/1_overview/{MACH}_radius_T1e5_slices[_tgrow].png")
ARGS = parser.parse_args()
ARGS.times = ARGS.times or TIMES[ARGS.unit]
ARGS.output = ARGS.output or (f"{figure_dir(__file__)}/{MACH}_radius_T1e5_slices"
                              + ("_tgrow" if ARGS.unit == "t_grow" else "") + ".png")

if __name__ == "__main__":
    main()
