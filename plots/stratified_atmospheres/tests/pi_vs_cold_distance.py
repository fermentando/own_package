"""Pressure deficit Pi = P / P_hot(y) against the signed distance to the cold-gas surface, at t_inj + n t_grow.

Does the underpressured gas around the large (r500) clouds reach further than around the small ones, or only go deeper?
For each run the snapshot nearest t_inj + --n-tgrow t_grow (as in supply_transition_radius.py) is read and
  Pi  = P / P_hot(y), P_hot(y) the mean pressure of the hot cells (T > HOT_FRACTION T_hot) in the cell's x2 layer,
  d   signed distance to the cold-gas (T < --t-cold) surface: distance to the nearest cold cell outside the cold gas,
      minus the distance to the nearest non-cold cell inside it (Euclidean distance transform, in cells; the grid is
      rolled along the periodic x1, x3 so the cold gas sits in the middle).
Pi is histogrammed in bins of d (volume-weighted), and the median and 16-84% range drawn against d in cells, in r_cl
and in H. Null: the same with the d map rolled by half the box along x1 and x3, i.e. what the turbulent atmosphere
gives around a spot at the same height with the same geometry; its 16-84% range is the grey band of each run.
The reach of the deficit is where the median comes back into the null band. Histograms are cached in
data/pi_vs_cold_distance.npz.
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
from pathlib import Path

import h5py
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402

import utils as ut  # noqa: E402
import tgrow_vs_mach as tv  # noqa: E402
from overdensity_vs_mach import TGROW_PAGE, page_points  # noqa: E402
FIGURES = figure_dir(__file__)
from supply_transition_radius import MYR, periodic_offsets  # noqa: E402

DATA = tv.PLOTS_DIR / "data" / "pi_vs_cold_distance.npz"
DEFAULT_RUNS = ("m0.3/r10", "m0.3/r50", "m0.3/r500")
# Signed distance bins in cells: inside the cold gas (d < 0) and outside, log-spaced away from the surface.
D_EDGES = np.concatenate([-np.logspace(np.log10(60.0), np.log10(0.5), 12), [0.0], np.logspace(np.log10(0.5), np.log10(400.0), 30)])
LOG_PI_EDGES = np.linspace(-3.0, 1.0, 401)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*", default=DEFAULT_RUNS, help="run labels as on the page")
    parser.add_argument("--page", type=Path, default=TGROW_PAGE)
    parser.add_argument("--n-tgrow", type=float, default=2.0, help="snapshot nearest t_inj + n t_grow")
    parser.add_argument("--t-cold", type=float, default=2e4, help="cold-gas cut [K]")
    parser.add_argument("-o", "--output", type=Path, default=FIGURES / "pi_vs_cold_distance.png")
    parser.add_argument("--force", action="store_true", help="ignore the cache")
    return parser.parse_args()


def profiles(snapshot, sim, t_cold):
    """Volume-weighted histograms of log10 Pi in bins of signed distance (cells), for the snapshot and for the null."""
    velocity_unit = sim.code_length_cgs / sim.code_time_cgs
    to_cut = ut.constants.kb / sim.mbar / velocity_unit**2  # T -> P/rho in code units
    with h5py.File(snapshot, "r") as handle:
        info = handle["Info"].attrs
        if "Levels" in handle and np.any(handle["Levels"][()] != 0):
            raise ValueError("AMR levels are not supported")
        n3, n2, n1 = map(int, info["MeshBlockSize"][::-1])
        root = tuple(map(int, info["RootGridSize"][::-1]))
        prim = handle["prim"]
        pi = np.zeros(root, dtype=np.float32)
        cold = np.zeros(root, dtype=bool)
        hot_p, hot_n = np.zeros(root[1]), np.zeros(root[1])
        for block, location in enumerate(handle["LogicalLocations"][()]):
            i, j, k = (int(value) for value in location)
            where = (slice(k * n3, (k + 1) * n3), slice(j * n2, (j + 1) * n2), slice(i * n1, (i + 1) * n1))
            rho, pressure = prim[block, 0], prim[block, 4]
            hot = pressure > tv.HOT_FRACTION * sim.T_base * to_cut * rho
            pi[where] = pressure
            cold[where] = pressure < t_cold * to_cut * rho
            hot_p[where[1]] += np.where(hot, pressure, 0.0).sum(axis=(0, 2), dtype=np.float64)
            hot_n[where[1]] += hot.sum(axis=(0, 2))
    layer = np.arange(root[1])
    has = hot_n > 0
    pi /= np.interp(layer, layer[has], hot_p[has] / hot_n[has]).astype(np.float32)[None, :, None]
    # Centre the cold gas along the periodic axes so the (non-periodic) distance transform does not cut it.
    k3, _, i1 = np.nonzero(cold)
    shift = (root[0] // 2 - int(round(periodic_offsets(k3, root[0])[1])), root[2] // 2 - int(round(periodic_offsets(i1, root[2])[1])))
    del k3, i1
    pi, cold = (np.roll(field, shift, axis=(0, 2)) for field in (pi, cold))
    distance = distance_transform_edt(~cold).astype(np.float32)
    distance -= distance_transform_edt(cold).astype(np.float32)
    del cold
    log_pi = np.log10(np.clip(pi, 10 ** LOG_PI_EDGES[0], None)).ravel()
    del pi
    real = np.histogram2d(distance.ravel(), log_pi, bins=(D_EDGES, LOG_PI_EDGES))[0]
    null = np.zeros_like(real)
    for roll in ((root[0] // 2, 0), (0, root[2] // 2), (root[0] // 2, root[2] // 2)):
        null += np.histogram2d(np.roll(distance, roll, axis=(0, 2)).ravel(), log_pi, bins=(D_EDGES, LOG_PI_EDGES))[0]
    return real, null


def percentiles(hist, q=(16, 50, 84)):
    """Percentiles of log10 Pi per distance bin (NaN for empty bins), shape (len(q), n_bins)."""
    centres = 0.5 * (LOG_PI_EDGES[1:] + LOG_PI_EDGES[:-1])
    out = np.full((len(q), hist.shape[0]), np.nan)
    for b, counts in enumerate(hist):
        if counts.sum() > 0:
            cumulative = np.cumsum(counts) / counts.sum()
            out[:, b] = [centres[min(np.searchsorted(cumulative, p / 100.0), centres.size - 1)] for p in q]
    return out


def main():
    args = parse_args()
    points = {p["label"]: p for p in page_points(args.page)["points"]}
    cache = np.load(DATA, allow_pickle=True)["cache"].item() if DATA.exists() and not args.force else {}
    rows = []
    for label in args.runs:
        point = points[label]
        run = Path(point["run"])
        sim = tv.plane.StratifiedBox(str(run / "strat.in"), dir=str(run))
        myr_per_code = sim.code_time_cgs / MYR
        snapshots = tv.primitive_snapshots(run)
        # Injection time from the page's late snapshot, whose time after injection the page stores.
        late = point["area"]["late"]
        injection = next(time for number, _, time in snapshots if number == late["snapshot"]) - late["t"] / myr_per_code
        target = injection + args.n_tgrow * point["tgrow"] / myr_per_code
        number, path, time = min(snapshots, key=lambda snapshot: abs(snapshot[2] - target))
        key = f"{run}:{number}:{args.t_cold:g}"
        if key not in cache:
            print(f"{label}: reading {path}")
            cache[key] = profiles(path, sim, args.t_cold)
            DATA.parent.mkdir(parents=True, exist_ok=True)
            np.savez(DATA, cache=np.array(cache, dtype=object))
        mesh = lambda name: float(sim.reader.get("parthenon/mesh", name))
        dx = (mesh("x1max") - mesh("x1min")) / mesh("nx1")
        h = sim.r_cloud_inserted / point["rcl_over_H"]
        rows.append(dict(label=label, real=cache[key][0], null=cache[key][1], t=(time - injection) * myr_per_code / point["tgrow"],
                         scale={"cells": 1.0, "rcl": dx / sim.r_cloud_inserted, "H": dx / h}))

    centres = np.where(D_EDGES[1:] * D_EDGES[:-1] > 0, np.sign(D_EDGES[1:]) * np.sqrt(np.abs(D_EDGES[1:] * D_EDGES[:-1])),
                       0.5 * (D_EDGES[1:] + D_EDGES[:-1]))
    units = (("cells", r"$d\,/\,\Delta x$"), ("rcl", r"$d\,/\,r_{\rm cl}$"), ("H", r"$d\,/\,H$"))
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), sharey=True, constrained_layout=True)
    for i, row in enumerate(rows):
        colour = f"C{i + 1}"
        low, median, high = percentiles(row["real"])
        null_low, null_median, null_high = percentiles(row["null"])
        # Reach of the deficit: first bin outside the cold gas from which the median is no longer below the null
        # 16-84% range (an excess above it is not a deficit).
        outside = centres > 0
        not_below = median >= null_low
        reach_bin = next((b for b in np.flatnonzero(outside) if np.all(not_below[b:][np.isfinite(median[b:])])), None)
        for ax, (unit, xlabel) in zip(axes, units):
            x = centres * row["scale"][unit]
            ax.fill_between(x, 10**null_low, 10**null_high, color=colour, alpha=0.12, lw=0)
            ax.plot(x, 10**null_median, color=colour, ls=":", lw=1)
            ax.fill_between(x, 10**low, 10**high, color=colour, alpha=0.25, lw=0)
            ax.plot(x, 10**median, color=colour, lw=2, label=f"{row['label']} at {row['t']:.2g} " + r"$t_{\rm grow}$")
            if reach_bin is not None:
                ax.axvline(x[reach_bin], color=colour, ls="--", lw=1)
            ax.set_xlabel(xlabel)
        if reach_bin is not None:
            print(f"{row['label']:10s} deficit (median below the null band) ends at d = {centres[reach_bin]:.3g} cells"
                  f" = {centres[reach_bin] * row['scale']['rcl']:.3g} r_cl = {centres[reach_bin] * row['scale']['H']:.3g} H")
        surface = np.flatnonzero(outside & np.isfinite(median))[0]
        print(f"{row['label']:10s} median Pi: deepest inside {10**np.nanmin(median[~outside]):.3g}, first cell outside"
              f" {10**median[surface]:.3g}; null median {10**np.nanmedian(null_median):.3g}")
    for ax, (unit, _) in zip(axes, units):
        # Linear within one cell of the surface (of the finest run in these units), logarithmic beyond.
        ax.set_xscale("symlog", linthresh=min(row["scale"][unit] for row in rows))
        ax.axhline(1.0, color="k", lw=0.8)
        ax.axvline(0.0, color="0.4", lw=0.8)
        ax.set_yscale("log")
        ax.set_ylim(0.05, 2)
        # Label only 0 and the decades outside the linear range, which otherwise overlap at the origin.
        linthresh = ax.xaxis.get_transform().linthresh
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda x, _: "0" if x == 0 else ("" if abs(x) < 1.5 * linthresh else matplotlib.ticker.LogFormatterSciNotation()(abs(x)).replace("$", "$-" if x < 0 else "$", 1))))
        ax.grid(alpha=0.3, which="both")
        ax.set_title({"cells": "distance in cells", "rcl": r"distance in initial $r_{\rm cl}$", "H": "distance in scale heights"}[unit],
                     fontsize=10)
    axes[0].set_ylabel(r"$\Pi = P / P_{\rm hot}(y)$  (median, 16-84%)")
    axes[0].fill_between([], [], [], color="0.6", alpha=0.25, label="16-84% around the cold gas")
    axes[0].fill_between([], [], [], color="0.6", alpha=0.12, label="null: d map shifted by half the box")
    axes[0].plot([], [], color="0.4", ls="--", lw=1, label="deficit ends (median back above null 16%)")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle(rf"Pressure around the cold gas ($T < {args.t_cold:.0f}$ K) vs signed distance to its surface (d < 0: inside)",
                 fontsize=11)
    fig.savefig(args.output, dpi=170)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
