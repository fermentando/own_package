"""Saturated cold-gas P_turb / P_th against Mach number, from the per-run caches
(<name>_cold_pressure_evolution.npz) written by cold_pressure_evolution.py.

P_turb / P_th rises after injection and then levels off. The plateau starts at the first snapshot after which
log10(P_turb / P_th) stays within --tol dex of its median over the last --tail fraction of the snapshots;
the plateau value is the median over [plateau start, end], the error bar the 16-84 percentiles.
Bottom: P_turb / (0.5 rho_cold M^2 c_s,hot^2) averaged (median, 16-84 percentiles) over the same window.
Undriven runs (M ~ 0) have no expected P_turb and are left out.
"""

import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import mach_support_regime_plane as plane  # noqa: E402
from cold_pressure_evolution import KB, box_volume, injection_time, param, read_history  # noqa: E402

FIGURES = str(figure_dir(__file__))
CACHES = str(step_figure_dir("2_cold_gas_dynamics"))  # written by cold_pressure_evolution.py
SUFFIX = "_cold_pressure_evolution.npz"
# marker and colour by the inserted cloud radius in pc
CLOUD_STYLES = {5: ("s", "#1f4e79"), 50: ("^", "#2ca02c"), 500: ("o", "#d62728"), 5000: ("D", "#7b3294")}


def cloud_style(r_cl):
    marker, colour = CLOUD_STYLES.get(r_cl, ("x", "0.4"))
    return marker, colour, rf"$r_{{\rm cl}} = {r_cl:g}$ pc"


def plateau_start(log_ratio, tol, tail):
    """Index of the first snapshot after which log_ratio stays within tol of its median over the last tail of snapshots."""
    n = len(log_ratio)
    level = np.median(log_ratio[-max(int(np.ceil(tail * n)), 2):])
    outside = np.where(np.abs(log_ratio - level) > tol)[0]
    return outside[-1] + 1 if len(outside) else 0


def run_plateau(cache, tol, tail):
    """Plateau P_turb / P_th and P_turb / P_drive of one run, or None for undriven runs."""
    data = np.load(cache)
    run = os.path.dirname(os.path.dirname(str(data["files"][0])))
    name = os.path.basename(cache)[:-len(SUFFIX)]
    sim = plane.StratifiedBox(run + "/strat.in", dir=run)
    to_cut = KB / sim.mbar / (sim.code_length_cgs / sim.code_time_cgs)**2
    cs_hot2 = param(run + "/strat.in", "hydro", "gamma") * sim.T_base * to_cut
    hist = read_history(f"{run}/out/parthenon.out1.hst")
    t = data["t"]
    # Mach at injection (the first cached snapshot, so a --t-inj override is honoured), per snapshot otherwise
    t_mach = t if injection_time(run + "/strat.in") is None else t[0]
    mach = np.interp(t_mach, hist[:, 0], hist[:, -1]) / box_volume(run + "/strat.in")
    if np.all(mach < 1e-3):
        return None
    p_drive = 0.5 * data["rho_cold"] * mach**2 * cs_hot2
    good = (data["n_cold"] > 0) & (data["p_turb"] > 0)
    ratio, drive_ratio, chi_eff, t, mach = (np.broadcast_to(a, t.shape)[good] for a in
                                            (data["p_turb"] / data["p_th"], data["p_turb"] / p_drive,
                                             data["rho_cold"] * cs_hot2 / data["p_th"], t, mach))
    if len(ratio) < 3:
        print(f"{name}: only {len(ratio)} snapshots with cold gas, skipped")
        return None
    i0 = plateau_start(np.log10(ratio), tol, tail)
    if len(ratio) - i0 < 3:
        print(f"{name}: no plateau (last {len(ratio) - i0} snapshots within {tol:g} dex), skipped")
        return None
    pct = lambda values: np.percentile(values[i0:], [16, 50, 84])
    r_cl = param(run + "/strat.in", "problem/stratified_box", "r_cloud_inserted")
    return {"name": name, "r_cl": r_cl, "gamma": param(run + "/strat.in", "hydro", "gamma"), "mach": np.median(mach[i0:]), "ratio": pct(ratio), "drive": pct(drive_ratio),
            "chi_eff": np.median(chi_eff[i0:]),
            "n": len(ratio) - i0, "frac": (t[-1] - t[i0]) / (t[-1] - t[0])}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("caches", nargs="*", help=f"*{SUFFIX} caches (default: all in ~/Figures/StratifiedAtmospheres/2_cold_gas_dynamics)")
    parser.add_argument("--tol", type=float, default=0.3, help="plateau band half-width in dex (default: 0.3)")
    parser.add_argument("--tail", type=float, default=1 / 3,
                        help="fraction of the last snapshots that sets the plateau level (default: 1/3)")
    parser.add_argument("--out", default=os.path.join(FIGURES, "saturated_pressure_ratio_vs_mach.png"))
    args = parser.parse_args()

    caches = args.caches or sorted(glob.glob(os.path.join(CACHES, "*" + SUFFIX)))
    rows = [r for r in (run_plateau(c, args.tol, args.tail) for c in caches) if r is not None]
    print(f"{'run':40s} {'M':>6s} {'Pturb/Pth':>10s} {'Pturb/Pdrive':>12s} {'rho c_h^2/Pth':>13s} {'n':>4s} {'t frac':>6s}")
    for r in sorted(rows, key=lambda r: r["mach"]):
        print(f"{r['name']:40s} {r['mach']:6.2f} {r['ratio'][1]:10.3g} {r['drive'][1]:12.3g} {r['chi_eff']:13.3g} "
              f"{r['n']:4d} {r['frac']:6.2f}")
    # predicted P_turb / P_th = P_turb,exp / P_th = 1/2 M^2 rho_cold c_s,hot^2 / P_th; the last factor (~ gamma chi)
    # is the median over runs of its plateau value
    chi_eff = np.median([r["chi_eff"] for r in rows])
    print(f"median rho_cold c_s,hot^2 / P_th = {chi_eff:.3g}")

    fig, (ax, axd) = plt.subplots(2, 1, figsize=(6.5, 6.5), sharex=True, height_ratios=[2.5, 1],
                                  constrained_layout=True)
    for axis, key in ((ax, "ratio"), (axd, "drive")):
        for r in rows:
            marker, colour, _ = cloud_style(r["r_cl"])
            lo, mid, hi = r[key]
            axis.errorbar(r["mach"], mid, yerr=[[mid - lo], [hi - mid]], fmt=marker, color=colour, mec="k",
                          ms=7, capsize=2, lw=1)
        axis.axhline(1, color="0.6", ls=":", lw=1)
        axis.set_yscale("log")
        axis.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}"))
    m_line = np.linspace(0.05, 1.05 * max(r["mach"] for r in rows), 200)
    ax.plot(m_line, 0.5 * chi_eff * m_line**2, color="k", lw=1.5, ls="--", zorder=1,
            label=rf"$\frac{{1}}{{2}}\mathcal{{M}}^2\,\bar\rho_{{\rm cold}} c_{{\rm s,hot}}^2 / P_{{\rm th}}$"
                  rf" ($\bar\rho_{{\rm cold}} c_{{\rm s,hot}}^2 / P_{{\rm th}} = {chi_eff:.0f}$)")
    gamma = np.median([r["gamma"] for r in rows])  # nominal chi = 100: P_th = P_hot = rho_hot c_s,hot^2 / gamma
    ax.plot(m_line, 0.5 * 100 * gamma * m_line**2, color="0.5", lw=1.5, ls=":", zorder=1,
            label=rf"$\frac{{1}}{{2}}\mathcal{{M}}^2\,\gamma\chi$ ($\chi = 100$, $\gamma = {gamma:.3g}$)")
    for marker, colour, label in map(cloud_style, sorted({r["r_cl"] for r in rows})):
        ax.scatter([], [], marker=marker, color=colour, edgecolors="k", label=label)
    ax.legend(fontsize=9)
    ax.set_ylabel(r"saturated $P_{\rm turb} / P_{\rm th}$ (cold gas)")
    ax.set_title(f"cold gas ($T < 10^5$ K): plateau where $\\log(P_{{\\rm turb}}/P_{{\\rm th}})$ stays within "
                 f"{args.tol:g} dex", fontsize=10)
    axd.set_yticks([0.3, 0.5, 1, 2], ["0.3", "0.5", "1", "2"])
    axd.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axd.set_ylabel(r"$\langle P_{\rm turb} / P_{\rm turb,exp} \rangle$")
    axd.set_xlabel(r"$\mathcal{M}$ (at injection)")
    axd.text(0.02, 0.92, r"$P_{\rm turb,exp} = \frac{1}{2}\bar\rho_{\rm cold}\mathcal{M}^2 c_{\rm s,hot}^2$",
             transform=axd.transAxes, va="top", fontsize=9)
    fig.savefig(args.out, dpi=130)
    print(args.out)


if __name__ == "__main__":
    main()
