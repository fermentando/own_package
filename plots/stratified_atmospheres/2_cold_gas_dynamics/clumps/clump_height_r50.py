#!/usr/bin/env python3
"""Height distribution of cold clumps vs time for the r50 m0.1 / m0.8 runs.

Each clump (connected T < TEMP_CUT region) is assigned the mass-weighted y of
its cells. Heights are given relative to the injection height in units of r_cl.
Uses the same snapshots as clump_count_r50.py.
"""
import os
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.colors import LogNorm, Normalize
from scipy.ndimage import label

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clump_count_r50 import N_JOBS, RUNS, T_TAG, TEMP_CUT, select_snapshots
from read_hdf5 import read_hdf5

OUTPUT = f"{figure_dir(__file__)}/clump_height_r50_m0.1_m0.8_{T_TAG}.png"
CACHE_DIR = str(figure_dir(__file__) / ".clump_height_r50_cache")
BIN_WIDTH = 2.0  # r_cl


def clump_heights(filename, strat_in, sim):
    """Mass-weighted height (y - y_inj) / r_cl, mass and cell count of every cold clump."""
    data = read_hdf5(filename, fields=["rho", "T"], n_jobs=N_JOBS, filepath=strat_in)
    labeled, n = label(data["T"] < TEMP_CUT, structure=np.ones((3, 3, 3), dtype=int))
    if n == 0:
        return np.empty(0), np.empty(0), np.empty(0, dtype=int)

    # arrays are (z, y, x): y is the vertical axis
    ymin = float(sim.reader.get("parthenon/mesh", "x2min"))
    ymax = float(sim.reader.get("parthenon/mesh", "x2max"))
    ny = labeled.shape[1]
    y = ymin + (ymax - ymin) / ny * (np.arange(ny) + 0.5)
    y_cells = np.broadcast_to(y[None, :, None], labeled.shape)

    lab = labeled.ravel()
    rho = data["rho"].ravel()
    mass = np.bincount(lab, weights=rho)[1:]
    y_clump = np.bincount(lab, weights=rho * y_cells.ravel())[1:] / mass
    y_inj = float(sim.reader.get("problem/stratified_box", "loc_cloud_inserted")[1])
    ncells = np.bincount(lab)[1:]
    return (y_clump - y_inj) / sim.r_cloud_inserted, mass, ncells


def load_clumps(name, filename, strat_in, sim):
    """Clump catalogue for one snapshot, cached on disk."""
    cache = os.path.join(CACHE_DIR, f"{name}_{os.path.basename(filename)}_T{TEMP_CUT:.0e}.npz")
    if os.path.exists(cache):
        with np.load(cache) as data:
            if "ncells" in data:
                return dict(data)
    h, m, n = clump_heights(filename, strat_in, sim)
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez(cache, height=h, mass=m, ncells=n)
    return {"height": h, "mass": m, "ncells": n}


def process(name, run_dir):
    sim, files, times, _ = select_snapshots(run_dir)
    strat_in = os.path.join(run_dir, "strat.in")
    heights = []
    for f, t in zip(files, times):
        h = load_clumps(name, f, strat_in, sim)["height"]
        print(f"  {os.path.basename(f)}  t={t:6.2f} t_cc  clumps={len(h)}  "
              f"median dy={np.median(h):+.1f} r_cl")
        heights.append(h)
    y_inj = float(sim.reader.get("problem/stratified_box", "loc_cloud_inserted")[1])
    box = [(float(sim.reader.get("parthenon/mesh", k)) - y_inj) / sim.r_cloud_inserted
           for k in ("x2min", "x2max")]
    return times, heights, box


def main():
    plt.style.use("custom_plot")
    results = {name: process(name, run_dir) for name, run_dir in RUNS.items()}

    sim_box = next(iter(results.values()))[2]
    bins = np.arange(np.floor(sim_box[0] / BIN_WIDTH) * BIN_WIDTH, sim_box[1] + BIN_WIDTH, BIN_WIDTH)
    fig, axes = plt.subplots(2, len(results), figsize=(7 * len(results), 10), sharey=True)
    for col, (name, (times, heights, _)) in enumerate(results.items()):
        hist = np.array([np.histogram(h, bins=bins)[0] for h in heights], dtype=float)

        # top: N(height, t) map, with the median clump height
        t_edges = np.concatenate([[times[0]], 0.5 * (times[1:] + times[:-1]), [times[-1]]])
        t_edges[0] -= 0.5 * (times[1] - times[0])
        t_edges[-1] += 0.5 * (times[-1] - times[-2])
        mesh = axes[0, col].pcolormesh(t_edges, bins, np.ma.masked_equal(hist.T, 0),
                                       cmap="magma_r", norm=LogNorm(vmin=1))
        axes[0, col].plot(times, [np.median(h) for h in heights], "c.-", label="median")
        axes[0, col].legend(loc="lower left")
        axes[0, col].set_xlabel(r"Time after injection [$t_{\rm cc}$]")
        axes[0, col].set_title(rf"$\mathcal{{M}}={name[1:]}$")
        fig.colorbar(mesh, ax=axes[0, col], label=rf"$N_{{\rm clumps}}$ per ${BIN_WIDTH:g}\,r_{{\rm cl}}$")

        # bottom: PDF of clump height at each time
        norm = Normalize(0, times.max())
        for t, counts in zip(times, hist):
            axes[1, col].stairs(counts / counts.sum() / BIN_WIDTH, bins, orientation="horizontal",
                                color=cm.viridis(norm(t)), lw=1.5)
        axes[1, col].set_xlabel(r"PDF $[r_{\rm cl}^{-1}]$")
        fig.colorbar(cm.ScalarMappable(norm=norm, cmap="viridis"), ax=axes[1, col],
                     label=r"Time after injection [$t_{\rm cc}$]")

    ymin, ymax = sim_box
    for ax in axes.ravel():
        ax.axhline(0, color="gray", ls=":", lw=1)
        ax.set_ylim(ymin, ymax)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$(y - y_{\rm inj}) / r_{\rm cl}$")
    fig.savefig(OUTPUT, dpi=300)
    print(f"Saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
