"""Cold-phase pressure evolution of several stratified-box runs on one figure, from the per-run caches
(<name>_cold_pressure_evolution.npz) written by cold_pressure_evolution.py; run that first for each run.

Top: P_turb = rho sigma_1D^2 and the volume-weighted P_th of the cold gas (T < sqrt(T_cloud T_hot)).
Middle: P_turb / P_th and P_turb / (0.5 rho_cold M^2 c_s,hot^2).
Bottom: m/mdot (running median) with the fitted t_grow and the predicted t_2 = chi (t_cool r_cl / (M c_s,hot))^1/2,
as in the tgrow_vs_mach.py page.
Time is t - t_inj in Myr, so runs with different Mach numbers share one axis.
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mach_dependence"))
import mach_support_regime_plane as plane  # noqa: E402
import tgrow_vs_mach as tv  # noqa: E402
from cold_pressure_evolution import KB, box_volume, injection_time, param, read_history  # noqa: E402

FIGURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
COLOURS = ["#1f4e79", "#d62728", "#2ca02c", "#9467bd"]


def run_curves(run):
    """Cached cold-gas pressures of one run in K cm^-3 against t - t_inj in Myr, plus its m/mdot history."""
    name = "_".join(run.split("/")[-2:])
    cache = os.path.join(FIGURES, f"{name}_cold_pressure_evolution.npz")
    if not os.path.exists(cache):
        raise FileNotFoundError(f"{cache}: run cold_pressure_evolution.py {run} first")
    data = np.load(cache)
    sim = plane.StratifiedBox(run + "/strat.in", dir=run)
    to_cut = KB / sim.mbar / (sim.code_length_cgs / sim.code_time_cgs)**2
    p_to_kb = sim.code_mass_cgs / sim.code_length_cgs / sim.code_time_cgs**2 / KB
    myr_per_code = sim.code_time_cgs / 3.15576e13
    t_inj = injection_time(run + "/strat.in")
    hist = read_history(f"{run}/out/parthenon.out1.hst")
    mach = np.interp(t_inj, hist[:, 0], hist[:, -1]) / box_volume(run + "/strat.in")
    cs_hot2 = param(run + "/strat.in", "hydro", "gamma") * sim.T_base * to_cut
    override = plane.load_settings(tv.DEFAULT_SETTINGS)["overrides"].get(run, {})
    manual = bool(override.get("tgrow_myr"))
    growth = tv.fit_history({"run": run, "name": name, "manual": manual,
                             "tgrow": float(override["tgrow_myr"]) if manual else np.nan}, override)
    return {
        "name": name, "mach": mach, "t": (data["t"] - t_inj) * myr_per_code,
        "p_th": data["p_th"] * p_to_kb, "p_turb": data["p_turb"] * p_to_kb,
        "p_drive": 0.5 * data["rho_cold"] * mach**2 * cs_hot2 * p_to_kb,
        "t_hist": np.array([np.nan if v is None else v for v in growth["t"]]),
        "running": np.array([np.nan if v is None else v for v in growth["running"]]),
        "fit": growth["fit"], "t2": tv.growth_timescales(run, mach)[1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", help="run directories (each with a cold_pressure_evolution.py cache)")
    parser.add_argument("--out", default=None, help="output png")
    args = parser.parse_args()

    curves = [run_curves(run.rstrip("/")) for run in args.runs]
    out = args.out or os.path.join(FIGURES, "compare_" + "_vs_".join(c["name"] for c in curves) + "_cold_pressure.png")
    fig, (ax, axr, axg) = plt.subplots(3, 1, figsize=(7.5, 10), sharex=True, height_ratios=[2, 1, 1],
                                       constrained_layout=True)
    for c, colour in zip(curves, COLOURS):
        label = rf"{c['name']} ($\mathcal{{M}} = {c['mach']:.2f}$)"
        ax.plot(c["t"], c["p_turb"], color=colour, lw=2, label=label + r": $P_{\rm turb}$")
        ax.plot(c["t"], c["p_th"], color=colour, lw=1.5, ls="--", label=r"$P_{\rm th}$ (volume-weighted)")
        axr.plot(c["t"], c["p_turb"] / c["p_th"], color=colour, lw=2, label=r"$P_{\rm turb} / P_{\rm th}$")
        axr.plot(c["t"], c["p_turb"] / c["p_drive"], color=colour, lw=1.5, ls=":",
                 label=r"$P_{\rm turb} / \frac{1}{2}\bar\rho_{\rm cold}\mathcal{M}^2 c_{\rm s,hot}^2$")
        axg.plot(c["t_hist"], c["running"], color=colour, lw=1.5, label=r"$m/\dot m$ (running median)")
        if c["fit"]:
            axg.hlines(c["fit"]["tgrow"], c["fit"]["t0"], c["fit"]["t1"], color=colour, lw=2.5, alpha=0.5,
                       label=rf"fitted $t_{{\rm grow}}$ = {c['fit']['tgrow']:.3g} Myr")
        if c["t2"]:
            axg.axhline(c["t2"], color=colour, lw=1.5, ls="--",
                        label=rf"$t_2 = \chi\,(t_{{\rm cool}} r_{{\rm cl}} / \mathcal{{M}} c_{{\rm s,hot}})^{{1/2}}$ = {c['t2']:.3g} Myr")
    ax.set_yscale("log")
    ax.set_ylabel(r"cold gas $P / k_B$ [K cm$^{-3}$]")
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("cold gas ($T < 10^5$ K), up to $\\log(m/m_0) = 2$", fontsize=11)
    axr.axhline(1, color="0.6", ls=":", lw=1)
    axr.set_yscale("log")
    axr.set_ylabel("ratio")
    axr.legend(fontsize=8, ncol=2)
    t_max = max(c["t"][-1] for c in curves)
    axg.set_xlim(right=1.05 * max(t_max, *(c["fit"]["t1"] for c in curves if c["fit"])))
    axg.set_yscale("log")
    axg.set_ylabel(r"$m/\dot m$ [Myr]")
    axg.set_xlabel(r"$t - t_{\rm inj}$ [Myr]")
    axg.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
