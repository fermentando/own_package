"""Is the cold gas in pressure balance with the hot gas at its height? Phase diagrams of delta = rho / rho_hot(y) vs T.

At the snapshot each run's cold-gas columns use in a tgrow_vs_mach.py --html page (3 t_grow after the fit start for
r500 / r5000, after injection otherwise), every cell is compared with the hot gas (T > HOT_FRACTION T_hot) in its own
x2 layer: delta = rho / rho_hot(y), Pi = P / P_hot(y), with rho_hot(y), P_hot(y) the layer means (as in
tgrow_vs_mach.cold_surface).
  top:    volume-weighted histogram of the cells in (T, delta); the isobar delta = T_hot(y) / T (Pi = 1) and
          Pi = 0.1, 0.01 are dashed, the isochore delta = 1 dotted, and the white diamond is the median delta
          of the T < --t-cold cells.
  bottom: volume-weighted distributions of Pi and delta over the T < --t-cold cells, one line per run.
Gas that cools isobarically moves along the Pi = 1 line to delta ~ chi; gas that cools faster than it is
compressed reaches 1e4 K at low delta and Pi << 1. Histograms are cached in data/cold_pressure_balance.npz.
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

import utils as ut  # noqa: E402
import tgrow_vs_mach as tv  # noqa: E402
from overdensity_vs_mach import TGROW_PAGE, page_points  # noqa: E402
FIGURES = figure_dir(__file__)  # noqa: E402

DATA = tv.PLOTS_DIR / "data" / "cold_pressure_balance.npz"
DEFAULT_RUNS = ("m0.3/r10", "m0.6/r10", "m0.3/r500", "m0.8/r500", "m1.8/r5000")
T_EDGES = np.logspace(3.5, 7.0, 141)
DELTA_EDGES = np.logspace(-1.5, 3.0, 181)
PI_EDGES = np.logspace(-3.0, 1.0, 161)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*", default=DEFAULT_RUNS, help="run labels as on the page (m0.3/r500, ...)")
    parser.add_argument("--page", type=Path, default=TGROW_PAGE)
    parser.add_argument("--t-cold", type=float, default=2e4, help="cold cells for the medians and bottom panels [K]")
    parser.add_argument("-o", "--output", type=Path, default=FIGURES / "cold_pressure_balance.png")
    parser.add_argument("--force", action="store_true", help="ignore the cache")
    return parser.parse_args()


def histograms(snapshot, sim, t_cold):
    """(T, delta) histogram of all cells and Pi, delta histograms of the T < t_cold cells, volume-weighted (cell
    counts on the uniform grid), plus the layer-mean hot temperature (volume-weighted over the cold cells' layers)."""
    velocity_unit = sim.code_length_cgs / sim.code_time_cgs
    to_kelvin = sim.mbar / ut.constants.kb * velocity_unit**2  # P/rho in code units -> T
    with h5py.File(snapshot, "r") as handle:
        info = handle["Info"].attrs
        if "Levels" in handle and np.any(handle["Levels"][()] != 0):
            raise ValueError("AMR levels are not supported")
        n2 = int(info["MeshBlockSize"][1])
        ny = int(info["RootGridSize"][1])
        prim, locations = handle["prim"], handle["LogicalLocations"][()]
        hot_rho, hot_p, hot_n = np.zeros(ny), np.zeros(ny), np.zeros(ny)
        for block, location in enumerate(locations):
            rho, pressure = prim[block, 0], prim[block, 4]
            hot = pressure * to_kelvin > tv.HOT_FRACTION * sim.T_base * rho
            rows = slice(int(location[1]) * n2, (int(location[1]) + 1) * n2)
            hot_rho[rows] += np.where(hot, rho, 0.0).sum(axis=(0, 2), dtype=np.float64)
            hot_p[rows] += np.where(hot, pressure, 0.0).sum(axis=(0, 2), dtype=np.float64)
            hot_n[rows] += hot.sum(axis=(0, 2))
        has = hot_n > 0
        layer = np.arange(ny)
        rho_hot = np.interp(layer, layer[has], hot_rho[has] / hot_n[has])
        p_hot = np.interp(layer, layer[has], hot_p[has] / hot_n[has])
        phase = np.zeros((T_EDGES.size - 1, DELTA_EDGES.size - 1))
        pi_hist, delta_hist = np.zeros(PI_EDGES.size - 1), np.zeros(DELTA_EDGES.size - 1)
        cold_delta, t_hot_cold = [], []
        for block, location in enumerate(locations):
            rho, pressure = prim[block, 0].astype(np.float64), prim[block, 4].astype(np.float64)
            rows = slice(int(location[1]) * n2, (int(location[1]) + 1) * n2)
            temperature = pressure / rho * to_kelvin
            delta = rho / rho_hot[rows][None, :, None]
            keep = temperature < T_EDGES[-1]
            if keep.any():
                phase += np.histogram2d(temperature[keep], delta[keep], bins=(T_EDGES, DELTA_EDGES))[0]
            cold = temperature < t_cold
            if cold.any():
                pi = pressure / p_hot[rows][None, :, None]
                pi_hist += np.histogram(pi[cold], PI_EDGES)[0]
                delta_hist += np.histogram(delta[cold], DELTA_EDGES)[0]
                cold_delta.append(delta[cold])
                t_hot_cold.append(np.broadcast_to((p_hot / rho_hot)[rows][None, :, None], cold.shape)[cold] * to_kelvin)
    cold_delta = np.concatenate(cold_delta) if cold_delta else np.zeros(0)
    t_hot = float(np.mean(np.concatenate(t_hot_cold))) if t_hot_cold else sim.T_base
    return phase, pi_hist, delta_hist, float(np.median(cold_delta)) if cold_delta.size else np.nan, t_hot


def weighted_median(edges, counts):
    cumulative = np.cumsum(counts) / counts.sum()
    centres = np.sqrt(edges[1:] * edges[:-1])
    return float(centres[np.searchsorted(cumulative, 0.5)])


def main():
    args = parse_args()
    points = {p["label"]: p for p in page_points(args.page)["points"]}
    cache = dict(np.load(DATA, allow_pickle=True)["cache"].item()) if DATA.exists() and not args.force else {}
    results = []
    for label in args.runs:
        point = points[label]
        snapshot = point["area"]["late"]["snapshot"]
        key = f"{point['run']}:{snapshot}:{args.t_cold:g}"
        if key not in cache:
            sim = tv.plane.StratifiedBox(str(Path(point["run"]) / "strat.in"), dir=str(point["run"]))
            path = Path(point["run"]) / "out" / f"parthenon.prim.{snapshot:05d}.phdf"
            print(f"{label}: reading {path}")
            cache[key] = histograms(path, sim, args.t_cold)
            DATA.parent.mkdir(parents=True, exist_ok=True)
            np.savez(DATA, cache=np.array(cache, dtype=object))
        results.append((point, cache[key]))

    n = len(results)
    fig = plt.figure(figsize=(3.4 * n, 7.6), constrained_layout=True)
    grid = fig.add_gridspec(2, n, height_ratios=[1.25, 1])
    norm, cmap = LogNorm(min(p["rcl_over_H"] for p, _ in results), max(p["rcl_over_H"] for p, _ in results)), plt.get_cmap("viridis")
    t_line = np.logspace(3.5, 7.0, 50)
    top = [fig.add_subplot(grid[0, i]) for i in range(n)]
    for ax, (point, (phase, _, _, median, t_hot)) in zip(top, results):
        weight = phase / phase.sum()
        image = ax.pcolormesh(T_EDGES, DELTA_EDGES, np.where(weight > 0, weight, np.nan).T, cmap="magma_r",
                              norm=LogNorm(1e-7, 1e-1), rasterized=True)
        for pi, alpha in ((1.0, 0.9), (0.1, 0.6), (0.01, 0.4)):
            ax.plot(t_line, pi * t_hot / t_line, "k--", lw=1.1, alpha=alpha)
            ax.annotate(rf"$\Pi={pi:g}$", (4e3, pi * t_hot / 4e3), xytext=(0, 3), textcoords="offset points",
                        fontsize=7, alpha=alpha, clip_on=True)
        ax.axhline(1.0, color="k", ls=":", lw=1.0)
        ax.axvline(args.t_cold, color="0.5", lw=0.8)
        ax.scatter([1e4], [median], marker="D", s=70, facecolor="white", edgecolor="black", zorder=4)
        ax.annotate(rf"median $\delta$ = {median:.2g}", (1e4, median), xytext=(8, -12), textcoords="offset points",
                    fontsize=8, bbox=dict(fc="white", ec="none", alpha=0.8))
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(T_EDGES[0], T_EDGES[-1]); ax.set_ylim(DELTA_EDGES[0], DELTA_EDGES[-1])
        ax.set_title(f"{point['label']}  ($r_{{\\rm cl}}/H$ = {point['rcl_over_H']:.2g})", fontsize=9)
        ax.set_xlabel(r"$T$ [K]")
    top[0].set_ylabel(r"$\delta = \rho / \rho_{\rm hot}(y)$")
    fig.colorbar(image, ax=top[-1], pad=0.02).set_label("volume fraction")

    left, right = fig.add_subplot(grid[1, : n // 2 + n % 2]), fig.add_subplot(grid[1, n // 2 + n % 2:])
    for point, (_, pi_hist, delta_hist, _, _) in results:
        colour = cmap(norm(point["rcl_over_H"]))
        style = "-" if point["group"] == "r50_r10" else ("--" if point["group"] == "r500" else ":")
        for ax, edges, counts in ((left, PI_EDGES, pi_hist), (right, DELTA_EDGES, delta_hist)):
            centres = np.sqrt(edges[1:] * edges[:-1])
            ax.plot(centres, counts / counts.sum() / np.diff(np.log10(edges)), color=colour, ls=style, lw=2,
                    label=f"{point['label']} (median {weighted_median(edges, counts):.2g})")
    left.axvline(1.0, color="k", lw=0.8)
    left.set_xlabel(r"$\Pi = P / P_{\rm hot}(y)$")
    right.set_xlabel(r"$\delta = \rho / \rho_{\rm hot}(y)$")
    left.set_ylabel(rf"$dV/V_{{\rm cold}}\,/\,d\log_{{10}}$  ($T < {args.t_cold:.0f}$ K)")
    for ax in (left, right):
        ax.set_xscale("log"); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=7.5)
    fig.suptitle(r"Cold gas vs the hot gas at its height ($\Pi = 1$: pressure balance; $\delta = 1$: no compression)",
                 fontsize=11)
    fig.savefig(args.output, dpi=180)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
