"""Mass-weighted median velocity width of single cold clumps against the measured injection Mach number, for every
run in the mach_support_regime_plane cache.

Same runs and snapshots as cold_sigma_vs_injection_mach.py (closest to 1 t_ent before log10(m/m0) exceeds
--max-log-mass). Clumps are the face-connected cold cells of cold_clump_velocity_decomposition.py (T < 5e4 K, merged
across the periodic x1, x3 faces); a clump's width s_k is the mass-weighted std of v_x1 (or v_x3) of its cells about
its own bulk velocity, in c_s,hot. Plotted: the median of s_k over the clumps with >= MIN_CELLS cells, each weighted
by its mass (when one clump holds more than half the cold mass, its own width), with the mass-weighted 16-84%
range as error bars. Clouds with log10(m/m0) < 0 at the chosen snapshot (being destroyed) are drawn faded.
"""
import argparse
import os
import sys
from multiprocessing import Pool

import h5py
import numpy as np
import matplotlib.pyplot as plt

# These modules parse sys.argv on import; give them none of ours.
_argv, sys.argv = sys.argv, sys.argv[:1]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "maps"))
import infall_survival_projections as isp
import cold_clump_velocity_decomposition as ccvd
import cold_sigma_vs_injection_mach as csm
sys.argv = _argv

SAVE_PATH = "/u/ferhi/Figures/Comparative_analysis/clump_width_vs_injection_mach.png"
SIZE_COLOURS = csm.SIZE_COLOURS
MIN_CELLS = ccvd.MIN_CELLS


def weighted_quantiles(x, w, q):
    order = np.argsort(x)
    cum = np.cumsum(w[order]) - 0.5 * w[order]  # midpoints, so a clump holding most of the mass returns its value
    return np.interp(q, cum / w.sum(), x[order])


def measure(item):
    """Mass-weighted 16/50/84% clump widths for v_x1, v_x3 [c_s,hot] at the picked snapshot, or None."""
    run = item["run"]
    try:
        picked = csm.pick_snapshot(item)
        if picked is None:
            print(f"{run}: no snapshot before log10(m/m0) > {ARGS.max_log_mass:g}", flush=True)
            return None
        path, t_over_tent, log_mass = picked
        with h5py.File(path, "r") as f:
            t = float(f["Info"].attrs["Time"])
        cat = ccvd.clump_catalogue((run, t - isp.read_inputs(run)["t_inj"]))
        ok = cat["cells"] >= MIN_CELLS
        if not ok.any():
            print(f"{run}: no clump with >= {MIN_CELLS} cells", flush=True)
            return None
        widths = {c: weighted_quantiles(np.sqrt(cat[f"var{c}"][ok]), cat["mass"][ok], [0.16, 0.5, 0.84]) for c in (1, 3)}
    except Exception as exc:  # missing outputs/.hst: report and leave the run out
        print(f"{run}: skipped ({type(exc).__name__}: {exc})", flush=True)
        return None
    return {"run": run, "mach": item["mach"], "r_cl": isp.read_inputs(run)["r_cl"], "snapshot": os.path.basename(path),
            "t_over_tent": t_over_tent, "log_mass": log_mass, "widths": widths, "n_clumps": int(ok.sum()),
            "largest": float(cat["mass"].max() / cat["mass"].sum()),
            "sigma_total": {c: ccvd.decomposition(cat, c)[2] for c in (1, 3)}}


def main():
    csm.ARGS.max_log_mass = ARGS.max_log_mass
    ccvd.ARGS.recompute = ARGS.recompute
    with open(isp.MACH_CACHE, "rb") as handle:
        # M = 0: no t_ent; r_cl = 5000 pc runs left out
        items = [item for item in csm.pickle.load(handle)
                 if item["mach"] > 1e-3 and isp.read_inputs(item["run"])["r_cl"] < 5000]
    with Pool(min(ARGS.n_procs, len(items))) as pool:
        results = [r for r in pool.map(measure, items) if r is not None]

    print(f"\n{'run':55s} {'M_inj':>6s} {'snap':>6s} {'t/t_ent':>7s} {'logm':>5s} {'N':>5s} {'f_max':>5s} "
          f"{'s_x1 (16/50/84)':>17s} {'s_x3 (16/50/84)':>17s} {'tot_x1':>6s} {'tot_x3':>6s}")
    for r in sorted(results, key=lambda r: r["mach"]):
        w1, w3 = ("/".join(f"{v:.2f}" for v in r["widths"][c]) for c in (1, 3))
        print(f"{r['run'].replace(isp.BASE, ''):55s} {r['mach']:6.3f} {r['snapshot'][-10:-5]:>6s} "
              f"{r['t_over_tent']:7.2f} {r['log_mass']:5.2f} {r['n_clumps']:5d} {r['largest']:5.2f} {w1:>17s} {w3:>17s} "
              f"{r['sigma_total'][1]:6.3f} {r['sigma_total'][3]:6.3f}")

    if ARGS.dark:
        plt.style.use("dark_background")
        plt.rcParams.update({key: "none" for key in ("figure.facecolor", "axes.facecolor", "savefig.facecolor")})  # transparent
    grey, grey_marker = ("0.7", "0.8") if ARGS.dark else ("0.4", "0.3")  # reference lines, legend markers
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    for r in results:
        colour = SIZE_COLOURS.get(int(r["r_cl"]), grey)
        destroyed = r["log_mass"] < 0  # cold mass below its initial value: remnants of a dissolving cloud
        for c, marker, shift in ((1, "o", 0.97), (3, "s", 1.03)):  # small Mach offset so the two don't overlap
            low, median, high = r["widths"][c]
            ax.errorbar(r["mach"] * shift, median, yerr=[[median - low], [high - median]], fmt=marker, color=colour,
                        mfc=colour if c == 1 else "none", ms=6, capsize=2, alpha=0.3 if destroyed else 1.0)
    mach = np.geomspace(min(r["mach"] for r in results) / 1.2, max(r["mach"] for r in results) * 1.2, 100)
    ax.plot(mach, mach / np.sqrt(3), color=grey, ls="-.", lw=1.0, label=r"$M_{\rm inj} / \sqrt{3}$")
    ax.axhline(0.1, color=grey, ls=":", lw=1.0, label=r"$c_{\rm s,cold}$")
    ax.plot([], [], "o", color=grey_marker, label=r"$v_{x_1}$")
    ax.plot([], [], "s", color=grey_marker, mfc="none", label=r"$v_{x_3}$")
    ax.plot([], [], "o", color=grey_marker, alpha=0.3, label=r"$\log_{10}(m/m_0) < 0$ (destroyed)")
    for r_cl, colour in SIZE_COLOURS.items():
        if any(int(r["r_cl"]) == r_cl for r in results):
            ax.plot([], [], "o", color=colour, label=rf"$r_{{\rm cl}} = {r_cl}$ pc")
    ax.set_xlabel(r"$M_{\rm inj}$")
    ax.set_ylabel(r"$\sigma_{\rm median} / c_{\rm s,hot}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(mach[0], mach[-1])
    ax.legend(fontsize=9)
    os.makedirs(os.path.dirname(ARGS.output), exist_ok=True)
    print(f"Saving figure to {ARGS.output}")
    fig.savefig(ARGS.output, bbox_inches="tight", dpi=300)
    plt.close(fig)


parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--max-log-mass", type=float, default=2.0, help="Only snapshots before log10(m/m0) exceeds this")
parser.add_argument("--recompute", action="store_true", help="Ignore cached clump catalogues")
parser.add_argument("--n_procs", type=int, default=8, help="Each worker holds a full snapshot (~3 GB)")
parser.add_argument("--output", default=None, help="Default: SAVE_PATH, with _dark for --dark")
parser.add_argument("--dark", action="store_true", help="Dark background")
ARGS = parser.parse_args()
if ARGS.output is None:
    ARGS.output = SAVE_PATH.replace(".png", "_dark.png") if ARGS.dark else SAVE_PATH

if __name__ == "__main__":
    main()
