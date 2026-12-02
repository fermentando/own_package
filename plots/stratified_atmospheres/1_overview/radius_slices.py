"""Mid-cloud z-slices of chi for runs at the same injection Mach number but different cloud radius.

Rows = r_cl, columns = the same t - t_inj in units of each run's t_cc. The runs are scaled copies
(box = 48 x 96 r_cl), so axes are in r_cl relative to the injection height and only the ratio of
cooling to crushing time changes between rows. chi = rho / rho_hot(y), with rho_hot the median of
each x2 layer of the slice. The slice plane is the rho-weighted x3 centroid of chi > 10 gas.
Helpers (t_cc, snapshot lookup, injection height, colour map) come from infall_survival_projections.
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import os
import sys
from multiprocessing import Pool

import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

sys.argv, _argv = sys.argv[:1], sys.argv  # infall_survival_projections parses argv on import
import infall_survival_projections as isp
sys.argv = _argv

MACH = "m0.5"
RADII = ["r10", "r500", "r5000"]
TIMES_TCC = [0.25, 1.0, 3.0, 6.0]
CHI_CUT = 10.0
CACHE_DIR = os.path.join(os.path.expanduser("~"), "Analysis", "radius_slices")


def load_rho(path):
    with h5py.File(path, "r") as f:
        mb3, mb2, mb1 = f["Info"].attrs["MeshBlockSize"]
        nx3, nx2, nx1 = f["Info"].attrs["RootGridSize"]
        rho = np.zeros((nx3, nx2, nx1), dtype=np.float32)
        for i, (lx, ly, lz) in enumerate(f["LogicalLocations"][()]):
            rho[lz * mb3:(lz + 1) * mb3, ly * mb2:(ly + 1) * mb2, lx * mb1:(lx + 1) * mb1] = f["prim"][i, 0]
    return rho


def cloud_slice(task):
    run, t_after = task
    pars = isp.read_inputs(run)
    path, time = isp.snapshot_for_time(run, pars["t_inj"] + t_after)
    cache = os.path.join(CACHE_DIR, f"{isp.run_name(run)}_{os.path.basename(path)}.npz")
    if os.path.exists(cache) and not ARGS.recompute:
        data = np.load(cache)
        return data["chi"], float(data["time"]) - pars["t_inj"], float(data["k"])
    print(f"Slicing {path}", flush=True)
    rho = load_rho(path)
    chi3d = rho / np.median(rho, axis=(0, 2))[None, :, None]
    weight = np.sum(np.where(chi3d > CHI_CUT, rho, 0), axis=(1, 2))
    k = int(round(np.sum(weight * np.arange(rho.shape[0])) / np.sum(weight))) if weight.sum() > 0 else rho.shape[0] // 2
    chi = rho[k] / np.median(rho[k], axis=1)[:, None]
    np.savez_compressed(cache, chi=chi, time=time, k=k)
    return chi, time - pars["t_inj"], k


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    runs = [isp.BASE + f"mach_test_chi100/{MACH}/{r}/" for r in RADII]
    t_cc = {run: isp.cloud_crushing_time(run) for run in runs}
    tasks = [(run, t * t_cc[run]) for run in runs for t in TIMES_TCC]
    with Pool(ARGS.n_procs) as pool:
        slices = pool.map(cloud_slice, tasks)

    ncol = len(TIMES_TCC)
    fig, axes = plt.subplots(len(runs), ncol, figsize=(2.0 * ncol + 0.8, 4.0 * len(runs)),
                             sharex=True, sharey="row", squeeze=False)
    norm = LogNorm(*isp.CHI_RANGE)
    for i, run in enumerate(runs):
        pars = isp.read_inputs(run)
        r_cl = pars["r_cl"]
        y_inj = isp.injection_height(run)
        x1min, x1max, x2min, x2max = pars["extent"]
        extent = [x1min / r_cl, x1max / r_cl, (x2min - y_inj) / r_cl, (x2max - y_inj) / r_cl]
        for j in range(ncol):
            chi, t_after, _ = slices[i * ncol + j]
            ax = axes[i, j]
            im = ax.imshow(chi, origin="lower", extent=extent, cmap=isp.CMAP, norm=norm,
                           interpolation="nearest", aspect="equal")
            ax.set_xlim(ARGS.xlim)
            if ARGS.ylim:
                ax.set_ylim(ARGS.ylim)
            if i == 0:
                ax.set_title(rf"$t - t_{{\rm inj}} = {TIMES_TCC[j]:g}\,t_{{\rm cc}}$", fontsize=10)
            ax.text(0.04, 0.02, f"{t_after:.3g} Myr\n{t_after / t_cc[run]:.2f}" + r" $t_{\rm cc}$",
                    transform=ax.transAxes, color="w", fontsize=7, va="bottom")
            if i == len(runs) - 1:
                ax.set_xlabel(r"$x / r_{\rm cl}$")
        axes[i, 0].set_ylabel(rf"$r_{{\rm cl}} = {r_cl:g}$ pc" + "\n" + r"$(y - y_{\rm inj}) / r_{\rm cl}$")
    cbar = fig.colorbar(im, ax=axes, shrink=0.5, pad=0.02)
    cbar.set_label(r"$\chi = \rho / \rho_{\rm hot}(y)$  (z-slice through cloud)")
    fig.suptitle(f"{MACH}: same Mach number, different cloud radius", y=0.995)
    os.makedirs(os.path.dirname(ARGS.output), exist_ok=True)
    print(f"Saving figure to {ARGS.output}")
    fig.savefig(ARGS.output, bbox_inches="tight", dpi=ARGS.dpi)


parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--recompute", action="store_true", help="Ignore cached slices")
parser.add_argument("--n_procs", type=int, default=4)
parser.add_argument("--xlim", type=float, nargs=2, default=[-24.0, 24.0], help="x1 range [r_cl]")
parser.add_argument("--ylim", type=float, nargs=2, default=None, help="y - y_inj range [r_cl] (default full box)")
parser.add_argument("--dpi", type=float, default=200)
parser.add_argument("--output", default=str(figure_dir(__file__) / f"{MACH}_radius_slices.png"))
ARGS = parser.parse_args()
isp.ARGS.recompute = False  # use its cached injection heights

if __name__ == "__main__":
    main()
