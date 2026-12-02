"""Cold-gas velocity widths sigma(v_x1), sigma(v_x3) against the measured injection Mach number, for every
run in the mach_support_regime_plane cache.

Per run, the snapshot used is the one after injection closest to t = 1 t_ent, t_ent = chi r_cl / (M c_s,hot)
= sqrt(chi) t_cc, among those before the cold mass first exceeds log10(m / m0) = --max-log-mass (m0 = cold
mass "mc" in the .hst at injection, with single-step jumps corrected as in mass_mdot_by_injection_mach.py).
sigma is the Gaussian fit to the mass-weighted cold-gas (T < 5e4 K) PDF of infall_survival_velocity_pdf.py,
in units of c_s,hot, with the fit uncertainty as error bars. Runs without turbulence (M = 0) have no t_ent
and are left out, as are the r_cl = 5000 pc runs; clouds with log10(m/m0) < 0 at the chosen snapshot (being destroyed) are drawn faded.
"""
import argparse
import glob
import os
import pickle
import sys
from multiprocessing import Pool

import h5py
import numpy as np
import matplotlib.pyplot as plt

# Both modules parse sys.argv on import; give them none of ours.
_argv, sys.argv = sys.argv, sys.argv[:1]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "maps"))
import infall_survival_projections as isp
import infall_survival_velocity_pdf as ivp
from mass_mdot_by_injection_mach import correct_log_mass_jumps, read_hst
sys.argv = _argv

SAVE_PATH = "/u/ferhi/Figures/Comparative_analysis/cold_sigma_vs_injection_mach.png"
# by r_cl [pc] (r10 runs: 5), from the chi colour map of infall_survival_projections.py (its cloud range)
SIZE_COLOURS = {r_cl: isp.CMAP(t) for r_cl, t in ((5, 0.3), (50, 0.6), (500, 0.85))}


def snapshot_times(run):
    """(path, time) of every numbered primitive output of the run (not the duplicate .final)."""
    out = []
    for path in sorted(glob.glob(os.path.join(run, "out", "parthenon.prim.[0-9]*.phdf"))):
        with h5py.File(path, "r") as f:
            out.append((path, float(f["Info"].attrs["Time"])))
    return out


def pick_snapshot(item):
    """Snapshot after injection closest to 1 t_ent while log10(m/m0) has stayed <= ARGS.max_log_mass.

    Returns (path, t / t_ent, log10(m/m0) there) or None when no snapshot qualifies.
    """
    run, t_inj = item["run"], item["injection_time_code"]
    t_ent = np.sqrt(isp.read_inputs(run)["chi"]) * isp.cloud_crushing_time(run)
    hst = read_hst(run)
    idx0 = min(int(np.searchsorted(hst[:, 0], t_inj)), len(hst) - 1)
    t_hst = hst[idx0:, 0]
    log_mass, _ = correct_log_mass_jumps(np.log10(hst[idx0:, 10] / hst[idx0, 10]))
    exceeded = np.maximum.accumulate(log_mass) > ARGS.max_log_mass
    t_limit = t_hst[np.argmax(exceeded)] if exceeded.any() else np.inf  # first time above the limit
    candidates = [(path, t) for path, t in snapshot_times(run) if t_inj < t < t_limit]
    if not candidates:
        return None
    path, t = min(candidates, key=lambda c: abs((c[1] - t_inj) / t_ent - 1.0))
    return path, (t - t_inj) / t_ent, float(np.interp(t, t_hst, log_mass))


def measure(item):
    """Fitted cold sigma and error for v_x1, v_x3 [c_s,hot] at the picked snapshot, or None."""
    run = item["run"]
    try:
        picked = pick_snapshot(item)
        if picked is None:
            print(f"{run}: no snapshot before log10(m/m0) > {ARGS.max_log_mass:g}", flush=True)
            return None
        path, t_over_tent, log_mass = picked
        with h5py.File(path, "r") as f:
            t = float(f["Info"].attrs["Time"])
        pdfs, _, _, hot_sigma = ivp.cached_pdf((run, t - isp.read_inputs(run)["t_inj"]))
        edges = np.linspace(-ivp.ARGS.vmax, ivp.ARGS.vmax, ivp.ARGS.bins + 1)
        fits = {c: ivp.fit_gaussian(pdfs[c], edges)[2:] for c in (1, 3)}
    except Exception as exc:  # missing outputs/.hst or a failed fit: report and leave the run out
        print(f"{run}: skipped ({type(exc).__name__}: {exc})", flush=True)
        return None
    return {"run": run, "mach": item["mach"], "r_cl": isp.read_inputs(run)["r_cl"], "snapshot": os.path.basename(path),
            "t_over_tent": t_over_tent, "log_mass": log_mass, "sigma": fits, "hot_sigma": hot_sigma}


def main():
    with open(isp.MACH_CACHE, "rb") as handle:
        # M = 0: no t_ent; r_cl = 5000 pc runs left out
        items = [item for item in pickle.load(handle)
                 if item["mach"] > 1e-3 and isp.read_inputs(item["run"])["r_cl"] < 5000]
    with Pool(min(ARGS.n_procs, len(items))) as pool:
        results = [r for r in pool.map(measure, items) if r is not None]

    print(f"\n{'run':55s} {'M_inj':>6s} {'snap':>6s} {'t/t_ent':>7s} {'logm':>5s} "
          f"{'sig_x1':>14s} {'sig_x3':>14s} {'hot_x1':>6s} {'hot_x3':>6s}")
    for r in sorted(results, key=lambda r: r["mach"]):
        (s1, e1), (s3, e3) = r["sigma"][1], r["sigma"][3]
        print(f"{r['run'].replace(isp.BASE, ''):55s} {r['mach']:6.3f} {r['snapshot'][-10:-5]:>6s} "
              f"{r['t_over_tent']:7.2f} {r['log_mass']:5.2f} {s1:7.3f}+-{e1:.3f} {s3:7.3f}+-{e3:.3f} "
              f"{r['hot_sigma'][1]:6.3f} {r['hot_sigma'][3]:6.3f}")

    if ARGS.dark:
        plt.style.use("dark_background")
        plt.rcParams.update({key: "none" for key in ("figure.facecolor", "axes.facecolor", "savefig.facecolor")})  # transparent
    grey, grey_marker = ("0.7", "0.8") if ARGS.dark else ("0.4", "0.3")  # reference lines, legend markers
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    for r in results:
        colour = SIZE_COLOURS.get(int(r["r_cl"]), grey)
        destroyed = r["log_mass"] < 0  # cold mass below its initial value: remnants of a dissolving cloud
        for c, marker in ((1, "o"), (3, "s")):
            sigma, error = r["sigma"][c]
            ax.errorbar(r["mach"], sigma, yerr=error, fmt=marker, color=colour, mfc=colour if c == 1 else "none",
                        ms=6, capsize=2, alpha=0.3 if destroyed else 1.0)
    mach = np.geomspace(min(r["mach"] for r in results) / 1.2, max(r["mach"] for r in results) * 1.2, 100)
    ax.plot(mach, mach / np.sqrt(3), color=grey, ls="-.", lw=1.0, label=r"$M_{\rm inj} / \sqrt{3}$")
    ax.axhline(0.1, color=grey, ls=":", lw=1.0, label=r"$c_{\rm s,cold}$")
    ax.plot([], [], "o", color=grey_marker, label=r"$\sigma(v_{x_1})$")
    ax.plot([], [], "s", color=grey_marker, mfc="none", label=r"$\sigma(v_{x_3})$")
    ax.plot([], [], "o", color=grey_marker, alpha=0.3, label=r"$\log_{10}(m/m_0) < 0$ (destroyed)")
    for r_cl, colour in SIZE_COLOURS.items():
        if any(int(r["r_cl"]) == r_cl for r in results):
            ax.plot([], [], "o", color=colour, label=rf"$r_{{\rm cl}} = {r_cl}$ pc")
    ax.set_xlabel(r"$M_{\rm inj}$")
    ax.set_ylabel(r"cold-gas $\sigma / c_{\rm s,hot}$")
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
parser.add_argument("--n_procs", type=int, default=16)
parser.add_argument("--output", default=None, help="Default: SAVE_PATH, with _dark for --dark")
parser.add_argument("--dark", action="store_true", help="Dark background")
ARGS = parser.parse_args()
if ARGS.output is None:
    ARGS.output = SAVE_PATH.replace(".png", "_dark.png") if ARGS.dark else SAVE_PATH

if __name__ == "__main__":
    main()
