#!/usr/bin/env python3
"""Cold clump size vs height and time for the r50 m0.1 / m0.8 runs.

Size is the equivalent-sphere radius r_eq = (3 N_cells dx^3 / 4 pi)^(1/3) in r_cl.
Clump catalogues are shared with (and cached by) clump_height_r50.py.
"""
import os
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.colors import Normalize
from matplotlib.ticker import NullFormatter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clump_count_r50 import RUNS, T_TAG, select_snapshots, temp_label
from clump_height_r50 import load_clumps

OUTPUT = f"{figure_dir(__file__)}/clump_size_height_r50_m0.1_m0.8_{T_TAG}.png"
BIN_WIDTH = 5.0  # r_cl, for the binned median
MIN_PER_BIN = 1


def process(name, run_dir):
    sim, files, times, _ = select_snapshots(run_dir)
    strat_in = os.path.join(run_dir, "strat.in")
    dx = (float(sim.reader.get("parthenon/mesh", "x1max"))
          - float(sim.reader.get("parthenon/mesh", "x1min"))) / float(sim.reader.get("parthenon/mesh", "nx1"))
    r_cell = (3 * dx**3 / (4 * np.pi))**(1 / 3) / sim.r_cloud_inserted

    heights, sizes = [], []
    for f, t in zip(files, times):
        c = load_clumps(name, f, strat_in, sim)
        r_eq = r_cell * c["ncells"]**(1 / 3)
        print(f"  {os.path.basename(f)}  t={t:6.2f} t_cc  clumps={len(r_eq)}  "
              f"1-cell={np.mean(c['ncells'] == 1):.0%}  max r_eq={r_eq.max():.2f} r_cl")
        heights.append(c["height"])
        sizes.append(r_eq)
    y_inj = float(sim.reader.get("problem/stratified_box", "loc_cloud_inserted")[1])
    box = [(float(sim.reader.get("parthenon/mesh", k)) - y_inj) / sim.r_cloud_inserted
           for k in ("x2min", "x2max")]
    return times, heights, sizes, r_cell, box


def main():
    plt.style.use("custom_plot")
    results = {name: process(name, run_dir) for name, run_dir in RUNS.items()}

    fig, axes = plt.subplots(2, len(results), figsize=(7 * len(results), 10), sharey=True,
                             layout="constrained")
    for col, (name, (times, heights, sizes, r_cell, box)) in enumerate(results.items()):
        norm = Normalize(0, times.max())
        bins = np.arange(np.floor(box[0] / BIN_WIDTH) * BIN_WIDTH, box[1] + BIN_WIDTH, BIN_WIDTH)
        centres = 0.5 * (bins[1:] + bins[:-1])

        # top: every clump, coloured by time (later times drawn on top)
        for t, h, r in zip(times, heights, sizes):
            axes[0, col].scatter(r, h, s=6, color=cm.viridis(norm(t)), alpha=0.6, lw=0)
        # injected cloud on top of everything, so t=0 is visible
        for ax in axes[:, col]:
            ax.scatter(sizes[0], heights[0], marker="*", s=150, color=cm.viridis(0.0),
                       edgecolor="w", lw=0.8, zorder=5, label=rf"$t=0$ ($r_{{\rm eq}}={sizes[0].max():.2f}$)")

        # bottom: median size in height bins per snapshot; 16-84% band for the last one
        for k, (t, h, r) in enumerate(zip(times, heights, sizes)):
            idx = np.digitize(h, bins) - 1
            pct = np.array([np.percentile(r[idx == i], [16, 50, 84]) if np.sum(idx == i) >= MIN_PER_BIN
                            else [np.nan] * 3 for i in range(len(centres))])
            last = k == len(times) - 1
            axes[1, col].plot(pct[:, 1], centres, "o-", ms=3 if last else 2, lw=2.5 if last else 1,
                              color=cm.viridis(norm(t)), zorder=3 if last else 2)
            if last:
                axes[1, col].fill_betweenx(centres, pct[:, 0], pct[:, 2], color=cm.viridis(norm(t)),
                                           alpha=0.25, lw=0, label=r"16--84\%, last snapshot")

        for ax in axes[:, col]:
            ax.set_xscale("log")
            ax.axvline(r_cell, color="gray", ls="--", lw=1, label="1 cell")
            ax.axhline(0, color="gray", ls=":", lw=1)
            ax.set_ylim(*box)
            ax.set_xlabel(r"$r_{\rm eq} / r_{\rm cl}$")
            ax.xaxis.set_minor_formatter(NullFormatter())
            fig.colorbar(cm.ScalarMappable(norm=norm, cmap="viridis"), ax=ax,
                         label=r"Time after injection [$t_{\rm cc}$]")
        axes[0, col].set_title(rf"$\mathcal{{M}}={name[1:]}$, $T<{temp_label()}$ K")
        axes[0, col].text(0.97, 0.97, "all clumps", transform=axes[0, col].transAxes, ha="right", va="top")
        axes[1, col].text(0.97, 0.97, rf"median per ${BIN_WIDTH:g}\,r_{{\rm cl}}$", transform=axes[1, col].transAxes,
                          ha="right", va="top")
        axes[0, col].legend(loc="lower right")
        axes[1, col].legend(loc="upper left")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$(y - y_{\rm inj}) / r_{\rm cl}$")
    fig.savefig(OUTPUT, dpi=300)
    print(f"Saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
