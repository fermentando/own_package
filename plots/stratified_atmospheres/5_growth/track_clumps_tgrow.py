"""Identify cold clumps in two consecutive snapshots around a given number of t_grow and match the
largest of them between the two.

Clumps are connected cold regions (T < sqrt(T_cloud T_hot), or T < --t-cold) labelled as in
count_clumps in mach_dependence/tgrow_vs_mach.py: face, edge and corner neighbours, with regions
touching across the periodic x1 and x3 sides merged. t_grow, the fit-window start and the injection
time come from the fitted-t_grow cache used by tgrow_vs_mach.py (t is counted from the fit start for
r500 / r5000 clouds, from injection otherwise).

Matching: every cell of a clump in the first snapshot is moved by the clump's mass-weighted velocity
times the snapshot spacing, and the clump in the second snapshot holding most of the moved mass is its
match. A match is "mutual" when that clump's own best match back in the first snapshot (moved by
minus its velocity) is the original clump. Clumps in the second snapshot that take more than
--split-fraction of a first-snapshot clump's moved mass are listed as its fragments.
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import pickle
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from scipy.ndimage import label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

PLOTS_DIR = Path(__file__).resolve().parents[1]
import mach_support_regime_plane as plane  # noqa: E402  (also stops StratifiedBox rewriting strat.in)
import tgrow_vs_mach as tv  # noqa: E402

MYR_CGS = 3.15576e13
COLOURS = ["crimson", "royalblue", "goldenrod", "mediumseagreen", "darkorchid",
           "darkorange", "teal", "deeppink", "saddlebrown", "olive", "navy", "tomato"]
# Field over its surrounding hot-gas mean: symbol and colour range of the log ratio.
RATIOS = {"rho": (r"\rho", (-1.0, 2.5)), "prs": ("P", (-1.5, 1.5))}
# Figure panels: cold-mass-weighted projections along x3, then x3 slices through the most massive clump.
PANELS = [("projection", "rho"), ("projection", "prs"), ("slice", "rho"), ("slice", "prs")]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", help="Run directory, or its last two path components as in the cache (e.g. m0.58/k8)")
    parser.add_argument("--tgrow-multiple", type=float, default=3.0,
                        help="Use the snapshot closest to this many t_grow and the one after it (default: 3)")
    parser.add_argument("--snapshots", type=int, nargs=2, default=None, help="Use these two snapshot numbers instead")
    parser.add_argument("--n-largest", type=int, default=10, help="Number of clumps (by mass) to match and plot")
    parser.add_argument("--t-cold", type=float, default=None, help="Cold cut in K (default: sqrt(T_cloud T_hot))")
    parser.add_argument("--split-fraction", type=float, default=0.1,
                        help="List second-snapshot clumps holding more than this fraction of a clump's moved mass")
    parser.add_argument("--cache", type=Path, default=tv.DEFAULT_CACHE)
    parser.add_argument("--settings", type=Path, default=tv.DEFAULT_SETTINGS)
    parser.add_argument("--output", type=Path, default=None,
                        help="Figure (default: ~/Figures/StratifiedAtmospheres/5_growth/tgrow_fit/<run>_clump_tracking.png); the clump table goes next to it")
    return parser.parse_args()


def run_entry(run, cache, settings_file):
    """Cache entry of a run with t_grow and the fit start (in Myr), honouring hand-set fits in the settings.
    A run directory missing from the cache is measured here (as tgrow_vs_mach.py --compare does)."""
    with cache.open("rb") as handle:
        results = pickle.load(handle)
    matches = [item for item in results if item["run"].rstrip("/") == run.rstrip("/")
               or item["run"].rstrip("/").endswith("/" + run.strip("/"))]
    if not matches and Path(run).is_dir():
        matches = [{**plane.analyze_run(run, plane.INFALL_ARGS), "run": run.rstrip("/")}]
    if len(matches) != 1:
        raise ValueError(f"{run}: {len(matches)} matching runs in {cache}")
    item = matches[0]
    override = plane.load_settings(settings_file)["overrides"].get(item["run"], {})
    manual = bool(override.get("tgrow_myr"))
    tgrow = float(override["tgrow_myr"]) if manual else float(item["tgrow_myr"])
    fit_start = (float(override["fit"][0]) if manual and override.get("fit")
                 else float(item.get("tgrow_fit_start_myr", 0.0)))
    origin = fit_start if item["cloud_size_group"] in tv.FIT_START_ORIGIN_GROUPS else 0.0
    return item, tgrow, origin


def read_snapshot(path, sim, t_cold):
    """Cold mask, density, velocities and pressure on the uniform grid (axes x3, x2, x1), code units, and the
    mean density and pressure of the surrounding hot gas (T > HOT_FRACTION T_hot within SHELL_CELLS cells of
    the cold gas, as rho_hot_shell in tgrow_vs_mach.cold_surface and the overdensity histograms)."""
    velocity_unit = sim.code_length_cgs / sim.code_time_cgs
    to_cut = tv.ut.constants.kb / sim.mbar / velocity_unit**2  # temperature -> P/rho in code units
    cold_cut = (np.sqrt(sim.T_cloud * sim.T_base) if t_cold is None else t_cold) * to_cut
    hot_cut = tv.HOT_FRACTION * sim.T_base * to_cut
    with h5py.File(path, "r") as handle:
        info = handle["Info"].attrs
        if "Levels" in handle and np.any(handle["Levels"][()] != 0):
            raise ValueError("AMR levels are not supported")
        n3, n2, n1 = map(int, info["MeshBlockSize"][::-1])
        root = tuple(map(int, info["RootGridSize"][::-1]))
        fields = {name: np.zeros(root, dtype=np.float32) for name in ("rho", "v1", "v2", "v3", "prs")}
        cold = np.zeros(root, dtype=bool)
        hot = np.zeros(root, dtype=bool)
        prim = handle["prim"]
        for block, location in enumerate(handle["LogicalLocations"][()]):
            i, j, k = (int(value) for value in location)
            where = (slice(k * n3, (k + 1) * n3), slice(j * n2, (j + 1) * n2), slice(i * n1, (i + 1) * n1))
            data = prim[block, :5]
            cold[where] = data[4] < cold_cut * data[0]
            hot[where] = data[4] > hot_cut * data[0]
            for index, name in enumerate(("rho", "v1", "v2", "v3", "prs")):
                fields[name][where] = data[index]
        time = float(info["Time"])
    hot &= tv.grow_mask(cold, tv.SHELL_CELLS)
    hot_surr = {name: float(fields[name][hot].mean(dtype=np.float64)) for name in ("rho", "prs")}
    return cold, fields, time, hot_surr


def label_clumps(cold, rho):
    """Clump labels as in tgrow_vs_mach.count_clumps, renumbered by mass: 1 is the most massive, 0 is not cold."""
    labels, count = label(cold, structure=np.ones((3, 3, 3), dtype=int))
    if count == 0:
        return labels, 0
    pairs = []
    for axis in (0, 2):
        first, last = np.take(labels, 0, axis=axis).ravel(), np.take(labels, -1, axis=axis).ravel()
        both = (first > 0) & (last > 0)
        pairs.append(np.stack([first[both], last[both]]))
    pairs = np.concatenate(pairs, axis=1)
    graph = coo_matrix((np.ones(pairs.shape[1]), (pairs[0], pairs[1])), shape=(count + 1, count + 1))
    _, merged = connected_components(graph, directed=False)
    mass = np.bincount(merged[labels[cold]], weights=rho[cold].astype(np.float64), minlength=merged.max() + 1)
    order = np.argsort(-mass)
    rank = np.zeros(len(mass), dtype=np.int32)
    rank[order] = np.arange(1, len(mass) + 1)
    rank[mass == 0.0] = 0  # labels emptied by the merge
    labels[cold] = rank[merged[labels[cold]]]
    return labels, int(np.count_nonzero(mass > 0.0))


def clump_properties(labels, count, fields, dx, lower):
    """Per clump (index 0 = label 1): cells, mass, centre of mass (periodic x1, x3) and mass-weighted velocity."""
    cold = labels > 0
    ids = labels[cold] - 1
    rho = fields["rho"][cold].astype(np.float64)
    cell = dx[0] * dx[1] * dx[2]
    mass = np.bincount(ids, weights=rho, minlength=count)
    props = {"cells": np.bincount(ids, minlength=count), "mass": mass * cell}
    index = np.nonzero(cold)
    centre = []
    for axis in range(3):
        position = index[axis].astype(np.float64)
        if axis == 1:  # x2 is not periodic
            mean = np.bincount(ids, weights=rho * position, minlength=count) / mass
        else:
            angle = 2.0 * np.pi * position / labels.shape[axis]
            mean = np.arctan2(np.bincount(ids, weights=rho * np.sin(angle), minlength=count),
                              np.bincount(ids, weights=rho * np.cos(angle), minlength=count))
            mean = np.mod(mean, 2.0 * np.pi) * labels.shape[axis] / (2.0 * np.pi)
        centre.append(lower[axis] + (mean + 0.5) * dx[axis])
    props["x3"], props["x2"], props["x1"] = centre
    for name in ("v3", "v2", "v1"):
        props[name] = np.bincount(ids, weights=rho * fields[name][cold], minlength=count) / mass
    # Mass-weighted mean density, sum(rho^2) / sum(rho), as rho_cold_mass_weighted in tgrow_vs_mach.cold_surface,
    # and mass-weighted mean pressure.
    props["rho_mw"] = np.bincount(ids, weights=rho**2, minlength=count) / mass
    props["prs_mw"] = np.bincount(ids, weights=rho * fields["prs"][cold], minlength=count) / mass
    return props


def best_matches(labels_from, props, labels_to, dt, dx, n_largest, other_count):
    """For each of the n_largest clumps of labels_from, the mass of its cells moved by v dt that lands in each
    clump of labels_to: returns (moved mass per target clump, total moved mass) per source clump."""
    shape = labels_from.shape
    rows = []
    for number in range(1, n_largest + 1):
        cells = np.nonzero(labels_from == number)
        shifted = []
        for axis, name in enumerate(("v3", "v2", "v1")):
            step = int(np.rint(props[name][number - 1] * dt / dx[axis]))
            shifted.append(cells[axis] + step)
        inside = (shifted[1] >= 0) & (shifted[1] < shape[1])
        shifted = [np.mod(shifted[0], shape[0]), shifted[1], np.mod(shifted[2], shape[2])]
        targets = labels_to[shifted[0][inside], shifted[1][inside], shifted[2][inside]]
        rows.append((np.bincount(targets, minlength=other_count + 1)[1:], int(inside.sum())))
    return rows


def main():
    args = parse_args()
    item, tgrow, origin = run_entry(args.run, args.cache, args.settings)
    run = item["run"]
    name = "/".join(Path(run).parts[-2:])
    sim = plane.StratifiedBox(str(Path(run) / "strat.in"), dir=str(run))
    myr_per_code = sim.code_time_cgs / MYR_CGS
    injection = item["injection_time_code"]
    snapshots = tv.primitive_snapshots(run)
    in_tgrow = lambda time: ((time - injection) * myr_per_code - origin) / tgrow
    if args.snapshots:
        chosen = [next(s for s in snapshots if s[0] == number) for number in args.snapshots]
    else:
        nearest = min(range(len(snapshots)), key=lambda index: abs(in_tgrow(snapshots[index][2]) - args.tgrow_multiple))
        if nearest + 1 >= len(snapshots):
            raise ValueError(f"{name}: snapshot {snapshots[nearest][0]} is the last one")
        chosen = snapshots[nearest:nearest + 2]


    mesh = lambda key: float(sim.reader.get("parthenon/mesh", key))
    lower = [mesh("x3min"), mesh("x2min"), mesh("x1min")]
    states = []
    for number, path, _ in chosen:
        cold, fields, time, hot_surr = read_snapshot(path, sim, args.t_cold)
        dx = [(mesh(f"x{axis}max") - mesh(f"x{axis}min")) / size for axis, size in zip((3, 2, 1), cold.shape)]
        labels, count = label_clumps(cold, fields["rho"])
        props = clump_properties(labels, count, fields, dx, lower)
        cold_rho = np.where(cold, fields["rho"], 0.0)
        column = cold_rho.sum(axis=0, dtype=np.float64)
        # x3 slice through the centre of mass of the most massive clump.
        layer = int(np.clip((props["x3"][0] - lower[0]) // dx[0], 0, cold.shape[0] - 1))
        state = {"number": number, "time": time, "labels": labels, "count": count, "props": props, "column": column,
                 "hot_surr": hot_surr, "cold_mass": props["mass"].sum(), "layer": layer, "cold_slice": cold[layer],
                 "x3_slice": lower[0] + (layer + 0.5) * dx[0]}
        for field in RATIOS:
            reference = hot_surr[field]
            props[f"{field}_ratio"] = props[f"{field}_mw"] / reference
            # Cold-mass-weighted mean of log10(field / field_hot_surr) along x3.
            log_ratio = np.log10(np.where(cold, fields[field], reference) / reference)
            state[("projection", field)] = np.divide((cold_rho * log_ratio).sum(axis=0, dtype=np.float64), column,
                                                     out=np.full(column.shape, np.nan), where=column > 0)
            state[("slice", field)] = np.log10(fields[field][layer] / reference)
            del log_ratio
        states.append(state)
        print(f"{name}: snapshot {number}, {in_tgrow(time):.2f} t_grow: {count} clumps, "
              f"{np.count_nonzero(props['cells'] >= tv.MIN_CLUMP_CELLS)} of >= {tv.MIN_CLUMP_CELLS} cells, "
              f"rho_hot_surr = {hot_surr['rho']:.4g}, P_hot_surr = {hot_surr['prs']:.4g}")
        del fields, cold, cold_rho

    first, second = states
    dt = second["time"] - first["time"]
    n = min(args.n_largest, first["count"], second["count"])
    forward = best_matches(first["labels"], first["props"], second["labels"], dt, dx, n, second["count"])
    backward = best_matches(second["labels"], second["props"], first["labels"], -dt, dx, n, first["count"])
    back_best = [int(np.argmax(overlap)) + 1 if overlap.sum() else 0 for overlap, _ in backward]

    lines = [f"# {name}: snapshots {first['number']} ({in_tgrow(first['time']):.2f} t_grow) -> {second['number']} "
             f"({in_tgrow(second['time']):.2f} t_grow), dt = {dt * myr_per_code:.3g} Myr = {dt * myr_per_code / tgrow:.3g} t_grow, "
             f"t_grow = {tgrow:.3g} Myr; cold mass ratio {second['cold_mass'] / first['cold_mass']:.3f} "
             f"(exp(dt/t_grow) = {np.exp(dt * myr_per_code / tgrow):.3f})",
             f"# rho_hot_surr = {first['hot_surr']['rho']:.4g} (A), {second['hot_surr']['rho']:.4g} (B); "
             f"P_hot_surr = {first['hot_surr']['prs']:.4g} (A), {second['hot_surr']['prs']:.4g} (B); "
             "delta, p = mass-weighted mean rho, P over the surrounding hot gas mean",
             "# id_A  cells_A  mass_A[code]  delta_A  p_A  x1_A  x2_A  x3_A  v1_A  v2_A  v3_A  id_B  mass_B[code]  delta_B  p_B  "
             "m_B/m_A  matched_fraction  mutual  fragments_B(fraction)"]
    matches = {}
    for index, (overlap, moved) in enumerate(forward):
        number = index + 1
        props = first["props"]
        total = overlap.sum()
        target = int(np.argmax(overlap)) + 1 if total else 0
        fraction = overlap[target - 1] / moved if target else 0.0
        mutual = target and target <= n and back_best[target - 1] == number
        fragments = [(int(b) + 1, overlap[b] / moved) for b in np.argsort(-overlap)
                     if overlap[b] / moved > args.split_fraction and b + 1 != target]
        matches[number] = target if fraction > args.split_fraction else 0
        of_b = lambda key: second["props"][key][target - 1] if target else np.nan
        lines.append(f"{number:5d} {props['cells'][index]:8d} {props['mass'][index]:12.4g} "
                     f"{props['rho_ratio'][index]:7.3g} {props['prs_ratio'][index]:6.3g} "
                     f"{props['x1'][index]:6.0f} {props['x2'][index]:6.0f} {props['x3'][index]:6.0f} "
                     f"{props['v1'][index]:6.1f} {props['v2'][index]:6.1f} {props['v3'][index]:6.1f} "
                     f"{target:5d} {of_b('mass'):12.4g} {of_b('rho_ratio'):7.3g} {of_b('prs_ratio'):6.3g} "
                     f"{of_b('mass') / props['mass'][index]:7.3f} {fraction:6.2f} "
                     f"{'yes' if mutual else 'no':>6s}  " + " ".join(f"{b}({f:.2f})" for b, f in fragments))
    print("\n".join(lines))

    output = args.output or figure_dir(__file__, "tgrow_fit") / f"{name.replace('/', '_')}_clump_tracking.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".txt").write_text("\n".join(lines) + "\n")

    # One panel per (PANELS entry, snapshot): wide clouds get a row per PANELS entry, tall clouds a column.
    extent = [mesh("x1min"), mesh("x1max"), mesh("x2min"), mesh("x2max")]
    occupied = np.nonzero((first["column"] > 0) | (second["column"] > 0))
    margin = 10
    rows = slice(max(occupied[0].min() - margin, 0), min(occupied[0].max() + margin, first["column"].shape[0]))
    cols = slice(max(occupied[1].min() - margin, 0), min(occupied[1].max() + margin, first["column"].shape[1]))
    width, height = (cols.stop - cols.start) * dx[2], (rows.stop - rows.start) * dx[1]
    stacked = width > height
    if stacked:
        panel = (7.0, max(7.0 * height / width, 2.0))
        fig, grid = plt.subplots(len(PANELS), 2, sharex=True, sharey=True, constrained_layout=True,
                                 figsize=(2 * panel[0] + 2.0, len(PANELS) * panel[1] + 1.5))
        axis_of = lambda p, s: grid[p, s]
    else:
        panel = (max(7.0 * width / height, 2.0), 7.0)
        fig, grid = plt.subplots(2, len(PANELS), sharex=True, sharey=True, constrained_layout=True,
                                 figsize=(len(PANELS) * panel[0] + 2.0, 2 * panel[1] + 3.0))
        axis_of = lambda p, s: grid[s, p]
    pair_colour = {number: COLOURS[(number - 1) % len(COLOURS)] for number in range(1, n + 1)}
    for p, (kind, field) in enumerate(PANELS):
        symbol, (log_min, log_max) = RATIOS[field]
        norm = TwoSlopeNorm(vmin=log_min, vcenter=0.0, vmax=log_max)
        for s, (state, side) in enumerate(zip(states, ("A", "B"))):
            ax = axis_of(p, s)
            image = ax.imshow(state[(kind, field)], origin="lower", extent=extent, cmap="RdBu_r", norm=norm,
                              interpolation="nearest")
            if kind == "slice":
                ax.contour(state["cold_slice"], levels=[0.5], colors="k", linewidths=0.5, origin="lower", extent=extent)
            # Clump id in this snapshot -> the first-snapshot clumps it holds (several when they merged).
            tracked = {}
            for source, target in matches.items():
                if side == "A" or target:
                    tracked.setdefault(source if side == "A" else target, []).append(source)
            for own, sources in tracked.items():
                source = min(sources)  # colour of the most massive source
                outline = ((state["labels"] == own).any(axis=0) if kind == "projection"
                           else state["labels"][state["layer"]] == own)
                if not outline.any():
                    continue
                ax.contour(outline, levels=[0.5], colors=[pair_colour[source]], linewidths=1.0, origin="lower", extent=extent)
                props = state["props"]
                ax.annotate(f"{source}" if side == "A" else "+".join(map(str, sources)) + f"→{own}",
                            (props["x1"][own - 1], props["x2"][own - 1]), color=pair_colour[source], fontsize=8,
                            fontweight="bold", ha="center", va="center",
                            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.7))
            what = ("cold gas, projected along x3" if kind == "projection"
                    else f"all gas, slice x3 = {state['x3_slice']:.0f}")
            ax.set_title(f"snapshot {state['number']} ({in_tgrow(state['time']):.2f} t_grow){', ' if stacked else chr(10)}{what}",
                         fontsize=9)
            ax.set_facecolor("0.92")
        reference = rf"\bar{{{symbol}}}_{{\rm hot,surr}}"
        label = (rf"cold-mass-weighted{' ' if stacked else chr(10)}$\langle\log_{{10}}{symbol}/{reference}\rangle$"
                 if kind == "projection" else rf"$\log_{{10}}{symbol}/{reference}$")
        fig.colorbar(image, ax=[axis_of(p, 0), axis_of(p, 1)], extend="both", label=label,
                     location="right" if stacked else "bottom", shrink=0.9, aspect=25 if stacked else 12)
    for ax in grid.flat:
        if ax.get_subplotspec().is_first_col():
            ax.set_ylabel("x2 [code length]")
        if ax.get_subplotspec().is_last_row():
            ax.set_xlabel("x1 [code length]")
    grid.flat[0].set_xlim(extent[0] + cols.start * dx[2], extent[0] + cols.stop * dx[2])
    grid.flat[0].set_ylim(extent[2] + rows.start * dx[1], extent[2] + rows.stop * dx[1])
    hot = ", ".join(f"snapshot {state['number']}: " + rf"$\bar\rho_{{\rm hot,surr}}$ = {state['hot_surr']['rho']:.3g}, "
                    + rf"$\bar P_{{\rm hot,surr}}$ = {state['hot_surr']['prs']:.3g}" for state in states)
    fig.suptitle(f"{name}: cold gas T < {np.sqrt(sim.T_cloud * sim.T_base) if args.t_cold is None else args.t_cold:.0e} K "
                 f"(black contour in slices); {n} most massive clumps of snapshot {first['number']} outlined with their "
                 f"matches (A→B ids)\n{hot}", fontsize=10)
    fig.savefig(output, dpi=150)
    print(f"saved {output} and {output.with_suffix('.txt')}")


if __name__ == "__main__":
    main()
