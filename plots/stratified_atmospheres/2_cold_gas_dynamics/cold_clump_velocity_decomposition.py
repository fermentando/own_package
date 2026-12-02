"""Clump-by-clump decomposition of the cold-gas velocity PDFs of infall_survival_velocity_pdf.py.

Cold gas (T < --temp-cut) is split into clumps: face-connected cold cells (scipy.ndimage.label), merged across the
periodic x1 and x3 boundaries. For each clump k, with mass M_k, bulk (mass-weighted mean) velocity V_k and internal
mass-weighted variance s_k^2, the mass-weighted variance of all the cold gas splits exactly into
    sigma_tot^2 = sum_k M_k s_k^2 / M  +  sum_k M_k (V_k - V)^2 / M   (internal + between clumps),
V and M the mean velocity and mass of all the cold gas. Velocities are in c_s,hot, per component, as in
infall_survival_velocity_pdf.py, and the snapshots are its (or --n-times evenly spaced ones per run).

Figures:
  *_pdfs_t{i}.png: rows v_x2, v_x1, v_x3; columns the runs, at the i-th snapshot of each. Black: PDF of all the
    cold gas; colours: the --n-clumps most massive clumps, each weighted by its mass (so the curves add up to the
    black one); grey: all the other clumps together.
  *_sigma.png: sigma_tot, internal and between-clump sigma and the Gaussian-fit sigma of
    infall_survival_velocity_pdf.py against t / t_ent (turbulent runs), and the clump statistics.

Clump catalogues are cached in ~/Analysis/infall_survival_projections/ (pass --recompute to reread snapshots).
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import os
import sys
from multiprocessing import Pool

import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import utils as ut

# infall_survival_velocity_pdf parses sys.argv on import; give it none of ours.
_argv, sys.argv = sys.argv, sys.argv[:1]
import infall_survival_velocity_pdf as ivp
sys.argv = _argv

isp = ivp.isp
SAVE_PATH = str(figure_dir(__file__) / "cold_clump_velocity_decomposition.png")
COMPONENTS = ivp.COMPONENTS  # (prim index, label): v_x2, v_x1, v_x3
MIN_CELLS = 27  # clumps counted in N_clumps: at least this many cells (3^3)


def uniform_grid(path, pars):
    """Cold mask, density and v1, v2, v3 [code units] as (x3, x2, x1) arrays assembled from the mesh blocks."""
    vel_cgs = pars["length_cgs"] / pars["time_cgs"]
    with h5py.File(path, "r") as f:
        mb3, mb2, mb1 = f["Info"].attrs["MeshBlockSize"]
        nx3, nx2, nx1 = f["Info"].attrs["RootGridSize"]
        if "Levels" in f and np.any(f["Levels"][()] != 0):
            raise ValueError(f"{path}: AMR is not supported")
        cold = np.zeros((nx3, nx2, nx1), bool)
        fields = np.zeros((4, nx3, nx2, nx1), np.float32)  # rho, v1, v2, v3
        for i, (lx, ly, lz) in enumerate(f["LogicalLocations"][()]):
            sl = (slice(lz * mb3, (lz + 1) * mb3), slice(ly * mb2, (ly + 1) * mb2), slice(lx * mb1, (lx + 1) * mb1))
            prim = f["prim"][i]
            temp = prim[4] / prim[0] * vel_cgs ** 2 / ut.constants.kb * ut.constants.mu * ut.constants.mh
            cold[sl] = temp < ARGS.temp_cut
            fields[(slice(None),) + sl] = prim[:4]
    return cold, fields


def periodic_labels(cold):
    """Face-connected labels of the cold cells, with clumps touching across the x1 and x3 faces merged."""
    labels, n = ndimage.label(cold)
    pairs = []
    for axis in (0, 2):  # x3, x1 periodic; x2 has walls
        a, b = np.take(labels, 0, axis=axis).ravel(), np.take(labels, -1, axis=axis).ravel()
        both = (a > 0) & (b > 0)
        pairs.append(np.stack([a[both], b[both]]))
    pairs = np.concatenate(pairs, axis=1)
    if pairs.size:
        graph = coo_matrix((np.ones(pairs.shape[1]), (pairs[0], pairs[1])), shape=(n + 1, n + 1))
        _, roots = connected_components(graph, directed=False)
        _, roots = np.unique(roots[1:], return_inverse=True)  # 0..n_merged-1 for labels 1..n
        labels[labels > 0] = roots[labels[labels > 0] - 1] + 1
    return labels




def clump_catalogue(task):
    """Per-clump cells, mass [Msun], bulk velocity and internal variance (velocities in c_s,hot) for the snapshot
    nearest t_inj + target, mass-weighted PDFs of all the cold gas, of the --n-clumps most massive clumps and of the
    rest, the directly computed variance of all the cold gas (to check the decomposition) and the time after injection."""
    run, target = task
    pars = isp.read_inputs(run)
    path, time = isp.snapshot_for_time(run, pars["t_inj"] + target)
    cache = os.path.join(isp.CACHE_DIR, f"{isp.run_name(run)}_{os.path.basename(path)}_coldclumps_T{ARGS.temp_cut:.0e}"
                                        f"_n{ARGS.n_clumps}.npz")
    if os.path.exists(cache) and not ARGS.recompute:
        return dict(np.load(cache))
    print(f"Clumps {path}", flush=True)
    cold, fields = uniform_grid(path, pars)
    labels = periodic_labels(cold)[cold] - 1  # 0-based clump of each cold cell
    c_s = isp.hot_sound_speed(run) * 1e5 * pars["time_cgs"] / pars["length_cgs"]  # code units
    mass = fields[0][cold].astype(np.float64)
    vel = {c: fields[c][cold].astype(np.float64) / c_s for c in (1, 2, 3)}
    del cold, fields
    with h5py.File(path, "r") as f:
        dx = (pars["extent"][1] - pars["extent"][0]) / f["Info"].attrs["RootGridSize"][2]
    cell_volume = dx ** 3  # cubic cells; code length = pc, code mass = Msun

    n = labels.max() + 1 if labels.size else 0
    m_k = np.bincount(labels, mass, n)
    top = np.argsort(-m_k)[:ARGS.n_clumps]
    in_top = np.isin(labels, top)
    edges = np.linspace(-ivp.ARGS.vmax, ivp.ARGS.vmax, ivp.ARGS.bins + 1)
    norm = mass.sum() * np.diff(edges)  # every PDF relative to all the cold gas, so they add up
    out = {"time": time - pars["t_inj"], "edges": edges, "cells": np.bincount(labels, minlength=n),
           "mass": m_k * cell_volume, "top": top}
    for c in (1, 2, 3):
        bulk = np.bincount(labels, mass * vel[c], n) / m_k
        out[f"bulk{c}"] = bulk
        out[f"var{c}"] = np.maximum(np.bincount(labels, mass * vel[c] ** 2, n) / m_k - bulk ** 2, 0.0)
        mean = np.sum(mass * vel[c]) / mass.sum()
        out[f"var_direct{c}"] = np.sum(mass * (vel[c] - mean) ** 2) / mass.sum()
        out[f"pdf_all{c}"] = np.histogram(vel[c], edges, weights=mass)[0] / norm
        out[f"pdf_rest{c}"] = np.histogram(vel[c][~in_top], edges, weights=mass[~in_top])[0] / norm
        out[f"pdf_top{c}"] = np.array([np.histogram(vel[c][labels == k], edges, weights=mass[labels == k])[0] / norm
                                       for k in top])
    np.savez_compressed(cache, **out)
    return out


def decomposition(cat, c):
    """(internal, between-clump, total) mass-weighted sigma of component c [c_s,hot]."""
    m = cat["mass"]
    mean = np.sum(m * cat[f"bulk{c}"]) / m.sum()
    internal = np.sum(m * cat[f"var{c}"]) / m.sum()
    between = np.sum(m * (cat[f"bulk{c}"] - mean) ** 2) / m.sum()
    return np.sqrt(internal), np.sqrt(between), np.sqrt(internal + between)


def clump_stats(cat):
    """Clumps with >= MIN_CELLS cells, number of the most massive clumps holding 90% of the cold mass, and the
    mass fraction of the largest one."""
    frac = np.sort(cat["mass"])[::-1] / cat["mass"].sum()
    return np.sum(cat["cells"] >= MIN_CELLS), np.searchsorted(np.cumsum(frac), 0.9) + 1, frac[0]


def pdf_figure(runs, catalogues, index, output):
    edges = catalogues[0][0]["edges"]
    fig, axes = plt.subplots(len(COMPONENTS), len(runs), figsize=(5 * len(runs), 3.6 * len(COMPONENTS)),
                             sharex=True, sharey=True, constrained_layout=True)
    for col, (run, cats) in enumerate(zip(runs, catalogues)):
        cat = cats[index]
        t_label = (rf"{cat['time'] / run['t_ent']:.2f}\,t_{{\rm ent}}" if run["turbulent"]
                   else rf"{cat['time']:.0f}\,{{\rm Myr}}")
        n_clumps, n_90, _ = clump_stats(cat)
        axes[0, col].set_title(f"{run['label']}, ${t_label}$\n"
                               rf"$N_{{\rm clumps}} = {n_clumps}$, $N_{{90\%}} = {n_90}$", fontsize=11)
        colours = plt.get_cmap("plasma")(np.linspace(0.0, 0.85, len(cat["top"])))
        frac = cat["mass"] / cat["mass"].sum()
        for row, (c, label) in enumerate(COMPONENTS):
            ax = axes[row, col]
            internal, between, total = decomposition(cat, c)
            ax.stairs(cat[f"pdf_all{c}"], edges, color="k", lw=1.8,
                      label=rf"all: $\sigma = {total:.2f}$ (int. ${internal:.2f}$, betw. ${between:.2f}$)")
            for k, pdf, colour in zip(cat["top"], cat[f"pdf_top{c}"], colours):
                ax.stairs(pdf, edges, color=colour, lw=1.2,
                          label=rf"$f = {frac[k]:.2f}$: $V = {cat[f'bulk{c}'][k]:+.2f}$, "
                                rf"$s = {np.sqrt(cat[f'var{c}'][k]):.2f}$")
            if len(cat["mass"]) > len(cat["top"]):
                ax.stairs(cat[f"pdf_rest{c}"], edges, color="0.6", lw=1.0, ls="--",
                          label=rf"other {len(cat['mass']) - len(cat['top'])}: $f = {1 - frac[cat['top']].sum():.2f}$")
            ax.axvline(0.0, color="0.5", ls=":", lw=0.8)
            ax.set_yscale("log")
            ax.set_ylim(1e-3, 30)
            ax.text(0.04, 0.93, rf"${label}$", transform=ax.transAxes, va="top", fontsize=18)
            ax.legend(fontsize=7, loc="upper right")
    for ax in axes[:, 0]:
        ax.set_ylabel("mass-weighted PDF")
    for ax in axes[-1]:
        ax.set_xlabel(r"$v / c_{\rm s,hot}$ of the cold gas")
    print(f"Saving figure to {output}")
    fig.savefig(output, bbox_inches="tight", dpi=ivp.ARGS.dpi)
    plt.close(fig)


def sigma_figure(runs, catalogues, output):
    run_colours = {1: "tab:red", 2: "tab:blue"}  # as in infall_survival_velocity_pdf.py
    fig, axes = plt.subplots(1, len(COMPONENTS) + 2, figsize=(4.2 * (len(COMPONENTS) + 2), 4.0), sharex=True,
                             constrained_layout=True)
    for col, (run, cats) in enumerate(zip(runs, catalogues)):
        if not run["turbulent"]:
            continue
        colour = run_colours.get(col, f"C{col}")
        cats = sorted(cats, key=lambda cat: float(cat["time"]))
        t = np.array([float(cat["time"]) for cat in cats]) / run["t_ent"]
        name = run["label"].split()[0]
        for ax, (c, label) in zip(axes, COMPONENTS):
            internal, between, total = np.array([decomposition(cat, c) for cat in cats]).T
            fit = [ivp.fit_gaussian(cat[f"pdf_all{c}"], cat["edges"])[2] for cat in cats]
            ax.plot(t, total, "o-", color=colour, label=f"{name}: total")
            ax.plot(t, internal, "s:", color=colour, mfc="none", label=f"{name}: internal")
            ax.plot(t, between, "^--", color=colour, mfc="none", label=f"{name}: between clumps")
            ax.plot(t, fit, "x", color=colour, ms=8, label=f"{name}: Gaussian fit")
        n_clumps, n_90, largest = np.array([clump_stats(cat) for cat in cats]).T
        axes[-2].plot(t, n_clumps, "o-", color=colour, label=rf"{name}: $\geq {MIN_CELLS}$ cells")
        axes[-2].plot(t, n_90, "^--", color=colour, mfc="none", label=rf"{name}: $N_{{90\%}}$")
        axes[-1].plot(t, largest, "o-", color=colour, label=name)
    chi = isp.read_inputs(runs[0]["path"])["chi"]
    for ax, (_, label) in zip(axes, COMPONENTS):
        ax.axhline(1 / np.sqrt(chi), color="0.4", ls=":", lw=1.2, label=r"$c_{\rm s,cold}$")
        ax.set_ylim(bottom=0)
        ax.set_ylabel(rf"$\sigma({label}) / c_{{\rm s,hot}}$")
    axes[0].legend(fontsize=7, loc="upper left")
    axes[-2].set_yscale("log")
    axes[-2].set_ylabel("number of clumps")
    axes[-2].legend(fontsize=7)
    axes[-1].set_ylim(0, 1.05)
    axes[-1].set_ylabel("largest clump mass fraction")
    axes[-1].legend(fontsize=7)
    for ax in axes:
        ax.set_xlabel(r"$t / t_{\rm ent}$")
    print(f"Saving figure to {output}")
    fig.savefig(output, bbox_inches="tight", dpi=ivp.ARGS.dpi)
    plt.close(fig)


def main():
    os.makedirs(isp.CACHE_DIR, exist_ok=True)
    runs, targets = [], []
    for path, label, times, unit in ivp.RUNS:
        t_ent = np.sqrt(isp.read_inputs(path)["chi"]) * isp.cloud_crushing_time(path)
        run = {"path": path, "label": label, "t_eddy": isp.eddy_time(path), "t_ent": t_ent, "turbulent": unit != "Myr"}
        scale = run["t_eddy"] if unit == "t_eddy" else 1.0  # to Myr
        extra = np.linspace(times[0], times[-1], ARGS.n_times) if ARGS.n_times else []
        runs.append(run)
        targets.append([f * scale for f in times] + [f * scale for f in extra if not np.isclose(f, times).any()])
    tasks = [(run["path"], t) for run, ts in zip(runs, targets) for t in ts]
    with Pool(min(ARGS.n_procs, len(tasks))) as pool:
        results = iter(pool.map(clump_catalogue, tasks))
    catalogues = [[next(results) for _ in ts] for ts in targets]  # first len(ivp.RUNS[i][2]) are the PDF figure's

    for run, cats in zip(runs, catalogues):
        for cat in cats:
            n_clumps, n_90, largest = clump_stats(cat)
            t_ent = f" = {float(cat['time']) / run['t_ent']:.3g} t_ent" if run["turbulent"] else ""
            print(f"{run['label']}, {float(cat['time']):.0f} Myr{t_ent}: "
                  f"{len(cat['mass'])} clumps ({n_clumps} >= {MIN_CELLS} cells), N_90 = {n_90}, largest {largest:.2f}")
            for c, _ in COMPONENTS:
                internal, between, total = decomposition(cat, c)
                assert np.isclose(total ** 2, cat[f"var_direct{c}"], rtol=1e-6), "variance decomposition is off"
                print(f"  v_x{c}: sigma total = {total:.3f}, internal = {internal:.3f}, between = {between:.3f} c_s,hot")

    os.makedirs(os.path.dirname(ARGS.output), exist_ok=True)
    for i in range(len(ivp.RUNS[0][2])):
        pdf_figure(runs, catalogues, i, ARGS.output.replace(".png", f"_pdfs_t{i}.png"))
    sigma_figure(runs, catalogues, ARGS.output.replace(".png", "_sigma.png"))


parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--recompute", action="store_true", help="Ignore cached clump catalogues")
parser.add_argument("--n_procs", type=int, default=4, help="Each worker holds a full snapshot (~3 GB)")
parser.add_argument("--temp-cut", type=float, default=ivp.ARGS.temp_cut, help="Cold gas: T below this [K]")
parser.add_argument("--n-clumps", type=int, default=5, help="Most massive clumps drawn in the PDF figures")
parser.add_argument("--n-times", type=int, default=0,
                    help="Also N evenly spaced snapshots per run between its first and last time, for the sigma figure")
parser.add_argument("--output", default=SAVE_PATH)
ARGS = parser.parse_args()

if __name__ == "__main__":
    main()
