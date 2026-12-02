"""Size of the drained (underpressured) hot gas around the cold gas at t_inj + n t_grow against r_x ~ eps H / chi^(1/3).

DEPLETION_TESTS.md: a cloud that grows by condensing hot gas drains a hot volume ~chi times its own, so once the
drained region reaches r_x = eps H / chi^(1/3) the atmosphere has to refill it (t ~ H / c_s) and the supply limit takes
over. Here the drained region is measured directly as the hot gas below the pressure of the atmosphere at its height:
  Pi = P / P_hot(y),  P_hot(y) the mean pressure of the hot cells (T > HOT_FRACTION T_hot) in the cell's x2 layer.
For each run the snapshot nearest t_inj + --n-tgrow t_grow (t_grow and snapshot times from the tgrow_vs_mach.py page)
is read, and the drained region is every hot cell (T > HOT_FRACTION T_hot) with Pi < --pi-cut in a face-connected
patch of such cells that reaches to within tv.SHELL_CELLS cells of the cold gas (T < --t-cold), the mixing layer
between them; the cold and mixing-layer gas themselves are not counted. Null: the same with the cold mask rolled by
half the box along x1 and x3, i.e. the turbulent pressure dips a cold structure of that shape would pick up anywhere
at that height. Its size is
  R_ext  rms distance of its cells from their centre of mass (minimum image along the periodic x1, x3),
  R_eff  (3 V / 4 pi)^(1/3), the radius of a sphere with its volume.
  left:  Pi in the x1-x2 slice through the cold gas's centre of mass; black contour the drained hot region,
         green contour the cold gas, dashed circle R_ext of the drained region.
  right: R / H against the initial r_cl / H. The diagonal is R = r_cl, the horizontal lines r_x for the nominal chi
         and eps = 0.1, 0.3, 1 (eps not measured yet); open circles the cold gas, crosses the null.
Measurements and slices are cached in data/supply_transition_radius.npz.
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from scipy.ndimage import label  # noqa: E402

import utils as ut  # noqa: E402
import tgrow_vs_mach as tv  # noqa: E402
from overdensity_vs_mach import TGROW_PAGE, page_points  # noqa: E402
FIGURES = figure_dir(__file__)

DATA = tv.PLOTS_DIR / "data" / "supply_transition_radius.npz"
DEFAULT_RUNS = ("m0.3/r10", "m0.3/r50", "m0.3/r500")
EPSILONS = (0.1, 0.3, 1.0)
PC = 3.0857e18
MYR = 3.15576e13


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*", default=DEFAULT_RUNS, help="run labels as on the page")
    parser.add_argument("--page", type=Path, default=TGROW_PAGE)
    parser.add_argument("--n-tgrow", type=float, default=2.0, help="snapshot nearest t_inj + n t_grow")
    parser.add_argument("--t-cold", type=float, default=2e4, help="cold-gas cut [K]")
    parser.add_argument("--pi-cut", type=float, default=0.8, help="drained: hot gas with P / P_hot(y) below this")
    parser.add_argument("-o", "--output", type=Path, default=FIGURES / "supply_transition_radius.png")
    parser.add_argument("--force", action="store_true", help="ignore the cache")
    return parser.parse_args()


def periodic_offsets(index, count):
    """Offsets (in cells) of the indices from their circular mean on a periodic axis of `count` cells, and the mean."""
    angle = 2.0 * np.pi * index / count
    centre = np.arctan2(np.sin(angle).mean(), np.cos(angle).mean()) * count / (2.0 * np.pi) % count
    return (index - centre + 0.5 * count) % count - 0.5 * count, centre


def extent(mask, dx):
    """R_ext and R_eff of the cells of mask (code units, x1 and x3 periodic), and the centre (k, j, i) in cells."""
    k3, j2, i1 = (index.astype(np.float64) for index in np.nonzero(mask))
    (off3, c3), (off1, c1) = periodic_offsets(k3, mask.shape[0]), periodic_offsets(i1, mask.shape[2])
    offsets = (off3 * dx[0], (j2 - j2.mean()) * dx[1], off1 * dx[2])
    r_ext = float(np.sqrt(sum(np.mean(offset**2) for offset in offsets)))
    r_eff = float((3.0 * k3.size * dx[0] * dx[1] * dx[2] / (4.0 * np.pi)) ** (1 / 3))
    return r_ext, r_eff, (c3, j2.mean(), c1)


def drained(cold, low_hot):
    """Hot underpressured cells in face-connected patches that reach to within SHELL_CELLS cells of the cold gas."""
    labels, _ = label(low_hot)
    near = tv.grow_mask(cold, tv.SHELL_CELLS) & low_hot
    return np.isin(labels, np.unique(labels[near]))


def measure(snapshot, sim, t_cold, pi_cut):
    """Radii of the cold gas, of the drained hot region next to it and of the null region, and the x1-x2 slices of
    Pi and of the masks through the cold gas's centre of mass, rolled along x1 so that centre is in the middle."""
    velocity_unit = sim.code_length_cgs / sim.code_time_cgs
    to_cut = ut.constants.kb / sim.mbar / velocity_unit**2  # T -> P/rho in code units
    mesh = lambda key: float(sim.reader.get("parthenon/mesh", key))
    with h5py.File(snapshot, "r") as handle:
        info = handle["Info"].attrs
        if "Levels" in handle and np.any(handle["Levels"][()] != 0):
            raise ValueError("AMR levels are not supported")
        n3, n2, n1 = map(int, info["MeshBlockSize"][::-1])
        root = tuple(map(int, info["RootGridSize"][::-1]))
        prim, locations = handle["prim"], handle["LogicalLocations"][()]
        pressure_grid = np.zeros(root, dtype=np.float32)
        cold = np.zeros(root, dtype=bool)
        hot_grid = np.zeros(root, dtype=bool)
        hot_p, hot_n = np.zeros(root[1]), np.zeros(root[1])
        for block, location in enumerate(locations):
            i, j, k = (int(value) for value in location)
            where = (slice(k * n3, (k + 1) * n3), slice(j * n2, (j + 1) * n2), slice(i * n1, (i + 1) * n1))
            rho, pressure = prim[block, 0], prim[block, 4]
            hot = pressure > tv.HOT_FRACTION * sim.T_base * to_cut * rho
            pressure_grid[where] = pressure
            cold[where] = pressure < t_cold * to_cut * rho
            hot_grid[where] = hot
            hot_p[where[1]] += np.where(hot, pressure, 0.0).sum(axis=(0, 2), dtype=np.float64)
            hot_n[where[1]] += hot.sum(axis=(0, 2))
    layer = np.arange(root[1])
    has = hot_n > 0
    p_hot = np.interp(layer, layer[has], hot_p[has] / hot_n[has]).astype(np.float32)
    pressure_grid /= p_hot[None, :, None]  # now Pi
    low_hot = hot_grid & (pressure_grid < pi_cut)
    del hot_grid
    under = drained(cold, low_hot)
    null = drained(np.roll(cold, (root[0] // 2, root[2] // 2), axis=(0, 2)), low_hot)
    del low_hot
    dx = [(mesh(f"x{axis}max") - mesh(f"x{axis}min")) / count for axis, count in zip((3, 2, 1), root)]
    cold_ext, cold_eff, (c3, _, c1) = extent(cold, dx)
    under_ext, under_eff, _ = extent(under, dx) if under.any() else (0.0, 0.0, None)
    null_ext, null_eff, _ = extent(null, dx) if null.any() else (0.0, 0.0, None)
    del null
    k, shift = int(round(c3)) % root[0], root[2] // 2 - int(round(c1))
    roll = lambda field: np.roll(field[k], shift, axis=1)
    return dict(cold_ext=cold_ext, cold_eff=cold_eff, under_ext=under_ext, under_eff=under_eff,
                null_ext=null_ext, null_eff=null_eff,
                pi_slice=roll(pressure_grid), cold_slice=roll(cold), under_slice=roll(under),
                extent=np.array([mesh("x1min"), mesh("x1max"), mesh("x2min"), mesh("x2max")]))


def main():
    args = parse_args()
    points = {p["label"]: p for p in page_points(args.page)["points"]}
    cache = np.load(DATA, allow_pickle=True)["cache"].item() if DATA.exists() and not args.force else {}
    rows = []
    for label_ in args.runs:
        point = points[label_]
        run = Path(point["run"])
        sim = tv.plane.StratifiedBox(str(run / "strat.in"), dir=str(run))
        myr_per_code = sim.code_time_cgs / MYR
        snapshots = tv.primitive_snapshots(run)
        # Injection time from the page's late snapshot, whose time after injection the page stores.
        late = point["area"]["late"]
        injection = next(time for number, _, time in snapshots if number == late["snapshot"]) - late["t"] / myr_per_code
        target = injection + args.n_tgrow * point["tgrow"] / myr_per_code
        number, path, time = min(snapshots, key=lambda snapshot: abs(snapshot[2] - target))
        key = f"{run}:{number}:{args.t_cold:g}:{args.pi_cut:g}:hot"
        if key not in cache:
            print(f"{label_}: reading {path}")
            cache[key] = measure(path, sim, args.t_cold, args.pi_cut)
            DATA.parent.mkdir(parents=True, exist_ok=True)
            np.savez(DATA, cache=np.array(cache, dtype=object))
        h = sim.r_cloud_inserted / point["rcl_over_H"]  # code units
        rows.append(dict(label=label_, rcl=sim.r_cloud_inserted, rcl_over_H=point["rcl_over_H"], h=h, chi=sim.chi,
                         h_kpc=h * sim.code_length_cgs / PC / 1e3, kpc=sim.code_length_cgs / PC / 1e3,
                         t=(time - injection) * myr_per_code / point["tgrow"], **cache[key]))

    n = len(rows)
    fig = plt.figure(figsize=(4.0 * n + 6.0, 5.6), constrained_layout=True)
    grid = fig.add_gridspec(1, n + 1, width_ratios=[1] * n + [1.5])
    norm = TwoSlopeNorm(vmin=-2.0, vcenter=0.0, vmax=0.5)
    for i, row in enumerate(rows):
        ax = fig.add_subplot(grid[0, i])
        x1min, x1max, x2min, x2max = row["extent"]
        nx2, nx1 = row["pi_slice"].shape
        x1 = (x1min + (np.arange(nx1) + 0.5) * (x1max - x1min) / nx1 - 0.5 * (x1min + x1max)) / row["rcl"]
        x2 = (x2min + (np.arange(nx2) + 0.5) * (x2max - x2min) / nx2) / row["rcl"]
        image = ax.pcolormesh(x1, x2, np.log10(row["pi_slice"]), cmap="RdBu", norm=norm, rasterized=True)
        ax.contour(x1, x2, row["under_slice"].astype(float), [0.5], colors="black", linewidths=1.0)
        ax.contour(x1, x2, row["cold_slice"].astype(float), [0.5], colors="limegreen", linewidths=0.8)
        # Window: a few times the larger of the region and the cloud, centred on the cold gas.
        cold_rows = np.flatnonzero(row["cold_slice"].any(axis=1))
        centre = x2[cold_rows].mean() if cold_rows.size else 0.5 * (x2[0] + x2[-1])
        half = 2.5 * max(row["under_ext"], row["rcl"]) / row["rcl"]
        ax.add_patch(plt.Circle((0.0, centre), row["under_ext"] / row["rcl"], fill=False, ls="--", color="k", lw=1.0))
        ax.set(xlim=(-half, half), ylim=(centre - half, centre + half), aspect="equal",
               xlabel=r"$x_1 / r_{\rm cl}$", title=f"{row['label']} at {row['t']:.2g} " + r"$t_{\rm grow}$")
        if i == 0:
            ax.set_ylabel(r"$x_2 / r_{\rm cl}$")
    fig.colorbar(image, ax=ax, pad=0.02, shrink=0.8).set_label(r"$\log_{10}\,\Pi = \log_{10}\,P / P_{\rm hot}(y)$")

    ax = fig.add_subplot(grid[0, n])
    x = np.logspace(-4, 0, 50)
    ax.plot(x, x, color="0.3", lw=1.2, label=r"$R = r_{\rm cl}$")
    chi, h_kpc = rows[0]["chi"], rows[0]["h_kpc"]
    for eps, alpha in zip(EPSILONS, (0.4, 0.7, 1.0)):
        y = eps / chi ** (1 / 3)
        ax.axhline(y, color="C0", ls="--", lw=1.2, alpha=alpha)
        ax.annotate(rf"$r_\times$, $\epsilon={eps:g}$ ({y * h_kpc:.2g} kpc)", (1.3e-4, y), xytext=(0, 4),
                    textcoords="offset points", fontsize=8, color="C0", alpha=alpha)
    print(f"H = {h_kpc:.3g} kpc, chi = {chi:g}, Pi < {args.pi_cut:g}")
    for i, row in enumerate(rows):
        colour, x0 = f"C{i + 1}", row["rcl_over_H"]
        ax.plot([x0] * 2, [row["under_eff"] / row["h"], row["under_ext"] / row["h"]], color=colour, lw=1.5)
        ax.scatter(x0, row["under_ext"] / row["h"], s=80, color=colour, edgecolor="black", zorder=3,
                   label=f"{row['label']}")
        ax.scatter(x0, row["under_eff"] / row["h"], s=80, marker="s", color=colour, edgecolor="black", zorder=3)
        ax.scatter(x0, row["cold_ext"] / row["h"], s=40, facecolor="white", edgecolor=colour, linewidth=1.5, zorder=3)
        if row["null_ext"] > 0:
            ax.scatter(x0, row["null_ext"] / row["h"], s=60, marker="x", color=colour, zorder=3)
        print(f"{row['label']:10s} t = {row['t']:.2f} t_grow  drained hot R_ext = {row['under_ext'] / row['rcl']:.3g} r_cl"
              f" = {row['under_ext'] * row['kpc']:.3g} kpc (R_eff {row['under_eff'] / row['rcl']:.3g} r_cl);"
              f"  null R_ext = {row['null_ext'] / row['rcl']:.3g} r_cl (R_eff {row['null_eff'] / row['rcl']:.3g});"
              f"  cold R_ext = {row['cold_ext'] / row['rcl']:.3g} r_cl")
    ax.scatter([], [], s=80, color="0.6", edgecolor="black", label=rf"hot, $\Pi < {args.pi_cut:g}$: $R_{{\rm ext}}$")
    ax.scatter([], [], s=80, marker="s", color="0.6", edgecolor="black", label=rf"hot, $\Pi < {args.pi_cut:g}$: $R_{{\rm eff}}$")
    ax.scatter([], [], s=40, facecolor="white", edgecolor="0.4", linewidth=1.5, label=r"cold gas: $R_{\rm ext}$")
    ax.scatter([], [], s=60, marker="x", color="0.4", label=r"null (cold gas shifted): $R_{\rm ext}$")
    ax.set(xscale="log", yscale="log", xlim=(1e-4, 1), ylim=(1e-4, 1), xlabel=r"initial $r_{\rm cl}/H$",
           ylabel=r"radius $R/H$")
    ax.set_title(rf"Drained hot gas vs $r_\times = \epsilon H/\chi^{{1/3}}$ ($\chi = {chi:g}$, $H$ = {h_kpc:.2g} kpc)",
                 fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7.5, loc="lower right")
    fig.savefig(args.output, dpi=170)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
