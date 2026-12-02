"""Mass-weighted velocity PDFs of the cold gas in a falling and an airborne surviving cloud.

Columns: a cloud falling without turbulence (m0/r500), the cloud that survives and falls (m0.5/r500,
from infall_survival_projections.py) and one that stays up (m2/r500_lambda0p005_centre_so). Rows: the vertical velocity v_x2 (gravity along -x2) and the horizontal v_x1 and v_x3. Each
curve is one snapshot, chosen in t_eddy (for m0.5/r500, the projection figure's columns; Myr for m0) but labelled in
the entrainment time t_ent = chi r_cl / (M c_s,hot) = sqrt(chi) t_cc (M the measured injection Mach number), with
velocities in units of c_s,hot as in the --lic colour bar. Cold gas is T < --temp-cut. Dashed:
Gaussian fits to each PDF (in linear PDF, so they follow the core), with the fitted sigma in the legend.
Right column: the fitted cold-gas sigma (error bars: fit uncertainty) against the hot gas's 1D Mach number in the same snapshot,
sigma_hot / c_s,hot (mass-weighted std of T > HOT_TEMP gas), the 1D share of the measured injection Mach
number, M_inj / sqrt(3), and c_s,cold = c_s,hot / sqrt(chi).

PDFs are cached in ~/Analysis/infall_survival_projections/ (pass --recompute to reread snapshots).
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import os
import sys
from multiprocessing import Pool

import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

import utils as ut

# infall_survival_projections parses sys.argv on import; give it none of ours.
_argv, sys.argv = sys.argv, sys.argv[:1]
import infall_survival_projections as isp
sys.argv = _argv

# (run, column title, times after injection, their unit). m0/r500 has no turbulence (t_ent, t_eddy infinite),
# so its times are in Myr; the airborne run's outputs end at ~3.4 t_eddy after injection.
RUNS = [
    (isp.BASE + "mach_test_chi100/m0/r500/", "No turbulence (m0/r500)", [76.8, 230.3, 383.8], "Myr"),
    (isp.BASE + "mach_test_chi100/m0.5/r500/", "Infalling (m0.5/r500)", [0.3, 0.6, 1.5], "t_eddy"),
    (isp.BASE + "mach_test_chi100/m2/r500_lambda0p005_centre_so/", r"Airborne (m2/r500, $\lambda = 0.005$)",
     [1.0, 2.0, 3.0], "t_eddy"),
]
COMPONENTS = [(2, r"v_{x_2}"), (1, r"v_{x_1}"), (3, r"v_{x_3}")]  # prim index, label
HOT_TEMP = 3e5  # hot gas for its velocity dispersion: T above this [K]
SAVE_PATH = str(figure_dir(__file__) / "infall_survival_velocity_pdf.png")


def cold_velocities(path, pars, temp_cut):
    """v1, v2, v3 and density [code units] of the cells with T < temp_cut, and the mass-weighted std of
    v1, v2, v3 of the hot (T > HOT_TEMP) gas, read block by block."""
    vel_cgs = pars["length_cgs"] / pars["time_cgs"]
    vel, mass = {1: [], 2: [], 3: []}, []
    hot_moments = np.zeros((3, 4))  # rows: sum w, sum w v, sum w v^2; columns: v1, v2, v3 (index 0 unused)
    with h5py.File(path, "r") as f:
        for i in range(f["prim"].shape[0]):
            prim = f["prim"][i]
            temp = prim[4] / prim[0] * vel_cgs ** 2 / ut.constants.kb * ut.constants.mu * ut.constants.mh
            cold = temp < temp_cut
            for c in (1, 2, 3):
                vel[c].append(prim[c][cold])
            mass.append(prim[0][cold])
            hot = temp > HOT_TEMP
            for c in (1, 2, 3):
                w, v = prim[0][hot].astype(np.float64), prim[c][hot].astype(np.float64)
                hot_moments[:, c] += [w.sum(), (w * v).sum(), (w * v * v).sum()]
    hot_std = {c: np.sqrt(hot_moments[2, c] / hot_moments[0, c] - (hot_moments[1, c] / hot_moments[0, c]) ** 2)
               for c in (1, 2, 3)}
    return {c: np.concatenate(v) for c, v in vel.items()}, np.concatenate(mass), hot_std


def cached_pdf(task):
    """Mass-weighted PDFs of v_x1, v_x2, v_x3 / c_s,hot of the cold gas for the snapshot nearest t_inj + target,
    its cold mass [Msun], time after injection and the hot gas's sigma_v / c_s,hot per component."""
    run, target = task
    pars = isp.read_inputs(run)
    path, time = isp.snapshot_for_time(run, pars["t_inj"] + target)
    cache = os.path.join(isp.CACHE_DIR, f"{isp.run_name(run)}_{os.path.basename(path)}_coldvpdf_T{ARGS.temp_cut:.0e}.npz")
    if os.path.exists(cache) and not ARGS.recompute:
        data = np.load(cache)
        if "hot_sigma3" in data:  # older caches lack v_x3 and the hot-gas dispersion
            return ({c: data[f"pdf{c}"] for c, _ in COMPONENTS}, float(data["mass"]), float(data["time"]),
                    {c: float(data[f"hot_sigma{c}"]) for c, _ in COMPONENTS})
    print(f"Cold velocities {path}", flush=True)
    vel, mass, hot_std = cold_velocities(path, pars, ARGS.temp_cut)
    c_s = isp.hot_sound_speed(run) * 1e5 * pars["time_cgs"] / pars["length_cgs"]  # code units
    edges = np.linspace(-ARGS.vmax, ARGS.vmax, ARGS.bins + 1)
    pdfs = {}
    for c, _ in COMPONENTS:
        counts, _ = np.histogram(vel[c] / c_s, bins=edges, weights=mass)
        pdfs[c] = counts / (mass.sum() * np.diff(edges)) if mass.sum() > 0 else np.zeros(ARGS.bins)
    with h5py.File(path, "r") as f:
        dx = (pars["extent"][1] - pars["extent"][0]) / f["Info"].attrs["RootGridSize"][2]
    cell_volume = dx ** 3  # cubic cells; code length = pc, code mass = Msun
    time -= pars["t_inj"]
    hot_sigma = {c: hot_std[c] / c_s for c in (1, 2, 3)}
    np.savez_compressed(cache, edges=edges, mass=mass.sum() * cell_volume, time=time,
                        **{f"pdf{c}": pdfs[c] for c in (1, 2, 3)}, **{f"hot_sigma{c}": hot_sigma[c] for c in (1, 2, 3)})
    return pdfs, float(mass.sum() * cell_volume), time, hot_sigma


def gaussian(v, amplitude, mean, sigma):
    return amplitude * np.exp(-0.5 * ((v - mean) / sigma) ** 2)


def fit_gaussian(pdf, edges):
    """(amplitude, mean, sigma, error of sigma) of a Gaussian fitted to the binned PDF, from its moments as
    first guess; the error is the 1-sigma fit uncertainty, scaled by the residuals (so it grows with misfit)."""
    centres = 0.5 * (edges[1:] + edges[:-1])
    mean = np.sum(pdf * centres) / np.sum(pdf)
    std = np.sqrt(np.sum(pdf * (centres - mean) ** 2) / np.sum(pdf))
    popt, pcov = curve_fit(gaussian, centres, pdf, p0=[pdf.max(), mean, std])
    return popt[0], popt[1], abs(popt[2]), np.sqrt(pcov[2, 2])


def main():
    os.makedirs(isp.CACHE_DIR, exist_ok=True)
    runs = []
    for path, label, times, unit in RUNS:
        t_ent = np.sqrt(isp.read_inputs(path)["chi"]) * isp.cloud_crushing_time(path)
        run = {"path": path, "label": label, "t_eddy": isp.eddy_time(path), "t_ent": t_ent, "turbulent": unit != "Myr"}
        runs.append((run, [f * run["t_eddy"] if unit == "t_eddy" else f for f in times]))  # in Myr
    tasks = [(run["path"], t) for run, times in runs for t in times]
    with Pool(min(ARGS.n_procs, len(tasks))) as pool:
        results = iter(pool.map(cached_pdf, tasks))

    edges = np.linspace(-ARGS.vmax, ARGS.vmax, ARGS.bins + 1)
    fig, axes = plt.subplots(len(COMPONENTS), len(runs) + 1, figsize=(5 * len(runs) + 4.5, 3.6 * len(COMPONENTS)),
                             sharex="col", width_ratios=[1] * len(runs) + [0.9], constrained_layout=True)
    run_colours = ["0.4", "tab:red", "tab:blue"]  # right column, one per run (turbulent runs only)
    for col, (run, times) in enumerate(runs):
        colours = plt.get_cmap("viridis")(np.linspace(0.1, 0.85, len(times)))
        widths = {c: [] for c, _ in COMPONENTS}  # (t / t_ent, cold sigma, hot sigma) per component
        for _, colour in zip(times, colours):
            pdfs, mass, t_after, hot_sigma = next(results)
            t_label = (rf"{t_after / run['t_ent']:.2f}\,t_{{\rm ent}}" if run["turbulent"]
                       else rf"{t_after:.0f}\,{{\rm Myr}}")
            print(f"{run['label']}, {t_after:.0f} Myr = {t_after / run['t_eddy']:.3g} t_eddy = {t_after / run['t_ent']:.3g} t_ent: "
                  f"cold mass = {mass:.3g} Msun")
            for row, (c, _) in enumerate(COMPONENTS):
                amplitude, mean, sigma, sigma_err = fit_gaussian(pdfs[c], edges)
                widths[c].append((t_after / run["t_ent"], sigma, sigma_err, hot_sigma[c]))
                print(f"  v_x{c}: Gaussian mean = {mean:+.3f}, sigma = {sigma:.3f} +- {sigma_err:.3f} c_s,hot; "
                      f"hot gas sigma = {hot_sigma[c]:.3f} c_s,hot (ratio {sigma / hot_sigma[c]:.2f})")
                axes[row, col].stairs(pdfs[c], edges, color=colour, lw=1.6,
                                      label=rf"${t_label}$: $\sigma = {sigma:.2f}$")
                v = np.linspace(-ARGS.vmax, ARGS.vmax, 400)
                axes[row, col].plot(v, gaussian(v, amplitude, mean, sigma), color=colour, ls="--", lw=1.2)
        axes[0, col].set_title(run["label"].replace("&", r"\&"))
        if not run["turbulent"]:
            continue
        for row, (c, _) in enumerate(COMPONENTS):
            t, cold, cold_err, hot = np.array(widths[c]).T
            ax = axes[row, -1]
            ax.plot(t, hot, "o--", mfc="none", color=run_colours[col], label=f"{run['label'].split()[0]}, hot")
            ax.errorbar(t, cold, yerr=cold_err, fmt="o-", capsize=3, color=run_colours[col],
                        label=f"{run['label'].split()[0]}, cold (fit)")
            ax.axhline(isp.injection_mach(run["path"]) / np.sqrt(3), color=run_colours[col], ls="-.", lw=1.0,
                       label=rf"{run['label'].split()[0]}, $M_{{\rm inj}} / \sqrt{{3}}$")
    axes[0, -1].set_title(r"1D $\sigma$ vs.\ $M_{\rm inj} / \sqrt{3}$")
    for row, (_, label) in enumerate(COMPONENTS):
        ax = axes[row, -1]
        chi = isp.read_inputs(runs[0][0]["path"])["chi"]  # chi = 100 in all runs
        ax.axhline(1 / np.sqrt(chi), color="0.4", ls=":", lw=1.2, label=r"$c_{\rm s,cold}$")
        ax.set_ylim(bottom=0)
        ax.set_ylabel(rf"$\sigma({label}) / c_{{\rm s,hot}}$")
        ax.text(0.04, 0.93, rf"${label}$", transform=ax.transAxes, va="top", fontsize=18)
    axes[-1, -1].set_xlabel(r"$t / t_{\rm ent}$")
    axes[0, -1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    for row, (_, label) in enumerate(COMPONENTS):
        axes[row, 0].set_ylabel("mass-weighted PDF")
        for ax in axes[row, 1:-1]:
            ax.tick_params(labelleft=False)
        for ax in axes[row, :-1]:
            ax.axvline(0.0, color="0.5", ls="--", lw=0.8)
            ax.set_yscale("log")
            ax.set_ylim(1e-3, 30)
            ax.text(0.04, 0.93, rf"${label}$", transform=ax.transAxes, va="top", fontsize=18)
    for ax in axes[-1, :-1]:
        ax.set_xlabel(r"$v / c_{\rm s,hot}$ of the cold gas")
    for ax in axes[:, :-1].flat:
        ax.legend(fontsize=9, loc="upper right", title=r"dashed: Gaussian fit", title_fontsize=8)

    os.makedirs(os.path.dirname(ARGS.output), exist_ok=True)
    print(f"Saving figure to {ARGS.output}")
    fig.savefig(ARGS.output, bbox_inches="tight", dpi=ARGS.dpi)
    plt.close(fig)


parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--recompute", action="store_true", help="Ignore cached PDFs")
parser.add_argument("--n_procs", type=int, default=8)
parser.add_argument("--temp-cut", type=float, default=5e4, help="Cold gas: T below this [K]")
parser.add_argument("--vmax", type=float, default=6.0, help="PDF range +-vmax [c_s,hot]")
parser.add_argument("--bins", type=int, default=240)
parser.add_argument("--dpi", type=float, default=300)
parser.add_argument("--output", default=SAVE_PATH)
ARGS = parser.parse_args()
isp.ARGS.recompute = ARGS.recompute

if __name__ == "__main__":
    main()
