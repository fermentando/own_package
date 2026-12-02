"""Dark-mode cold-gas velocity histogram of the middle top panel of Tvplot_marginals.py, with its fit.

Same snapshot (fv01_30r, prim.00050), velocity correction, binning (|v_x2| / v_w, log-spaced), cold cut
(T < 1e5 K), normalisation (m / m_cl per bin) and fit y = A x^alpha exp(-(x/xc)^beta) as that panel, in the style
of the dark infall/airborne velocity PDFs. --pdf divides the histogram and the fit by the fit's integral,
A xc^(alpha+1) Gamma((alpha+1)/beta) / beta, so the fit becomes a normalised PDF (A drops out).
--lab instead adds the box's frame velocity (vboost in the history file, code units) to v_x2 in cm/s; that panel
added 18 (cm/s, a no-op) and moved all v_x2 < 1e-5 cm/s, half the cold mass, out of its bins.
The histogram and fit are cached next to the run (--recompute rereads).
--signed only writes the cold gas's mass-weighted PDF of signed v_x2 / v_w on linear bins, in the box frame and the
lab frame (+ vboost), to SIGNED_CACHE, for the third panel of maps/infall_survival_velocity_pdf_vx2_dark.py.
"""
import argparse
import os

import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.special import gamma

from read_hdf5 import read_hdf5
from adjust_ics import SingleCloudCC
from Tvplot_marginals import y

RUN = "/viper/ptmp/ferhi/LEGACY/fvLism/01kc/fv01_30r/"
SNAPSHOT = "out/parthenon.prim.00050.phdf"
V_CORRECTION = 18  # as for this snapshot in Tvplot_marginals.py
T_COLD = 1e5  # K
SAVE_PATH = "/u/ferhi/Figures/MulticloudPaper/T_v_plots/T_v_cold_marginal_dark.png"
SIGNED_CACHE = os.path.join(RUN, "Analysis", "cold_vx2_pdf_00050.npz")


def frame_velocity(sim):
    """The box's frame velocity vboost [cm/s] at SNAPSHOT, from the history file (code units)."""
    code_vel = float(sim.reader.get("units", "code_length_cgs")) / float(sim.reader.get("units", "code_time_cgs"))
    with h5py.File(os.path.join(RUN, SNAPSHOT), "r") as f:
        time = f["Info"].attrs["Time"]
    hst = np.loadtxt(os.path.join(RUN, "out/parthenon.out1.hst"))
    return hst[np.argmin(np.abs(hst[:, 0] - time)), -1] * code_vel


def signed_pdf():
    """Mass-weighted PDF of the cold gas's v_x2 / v_w per unit v_x2 / v_w, box and lab frame, saved to SIGNED_CACHE."""
    sim = SingleCloudCC(os.path.join(RUN, "ism.in"), dir=RUN)
    vboost = frame_velocity(sim)
    data = read_hdf5(os.path.join(RUN, SNAPSHOT), ["rho", "vel2", "T"], n_jobs=4)
    cold = data["T"].ravel() < T_COLD
    x = data["vel2"].ravel()[cold] / sim.v_wind
    w = data["rho"].ravel()[cold]
    edges = np.linspace(-1, 1.5, 251)
    pdf_box = np.histogram(x, bins=edges, weights=w)[0] / (w.sum() * np.diff(edges))
    pdf_lab = np.histogram(x + vboost / sim.v_wind, bins=edges, weights=w)[0] / (w.sum() * np.diff(edges))
    np.savez(SIGNED_CACHE, edges=edges, pdf_box=pdf_box, pdf_lab=pdf_lab, vboost_vw=vboost / sim.v_wind)
    print(f"vboost = {vboost / sim.v_wind:.3f} v_w; saved {SIGNED_CACHE}")


def cold_histogram():
    """(edges, m_cold / m_cl per bin, fit parameters A, alpha, xc, beta), from the cache if there."""
    cache = os.path.join(RUN, "Analysis", f"Tv_cold_marginal_00050{'_lab' if ARGS.lab else ''}.npz")
    if os.path.exists(cache) and not ARGS.recompute:
        data = np.load(cache)
        return data["edges"], data["m_cold"], data["popt"]
    sim = SingleCloudCC(os.path.join(RUN, "ism.in"), dir=RUN)
    vol = float(sim.reader.get("units", "code_length_cgs")) ** 3
    m_cloud = 4 * np.pi / 3 * (0.1 * sim.R_cloud) ** 3 * float(sim.reader.get("problem/wtopenrun", "rho_cloud_cgs"))
    data = read_hdf5(os.path.join(RUN, SNAPSHOT), ["rho", "vel2", "T"], n_jobs=4)
    T = data["T"].flatten()
    rho = data["rho"].flatten()
    if ARGS.lab:
        vy = data["vel2"].flatten() + frame_velocity(sim)
        mask = (T < T_COLD) & (vy > 0)
    else:
        vy = data["vel2"].flatten() + V_CORRECTION
        vy[vy < 1e-5] = 2e-5
        mask = (T > 0) & (np.abs(vy) > 0) & (T < T_COLD)
    edges = np.logspace(-5, 1, 80)
    m_cold, _ = np.histogram(np.abs(vy[mask]) / sim.v_wind, bins=edges, weights=rho[mask] * vol / m_cloud)
    centres = np.sqrt(edges[:-1] * edges[1:])
    popt, _ = curve_fit(y, centres, m_cold, p0=[m_cold.max(), 1.0, centres[m_cold.argmax()], 2], maxfev=10000)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, edges=edges, m_cold=m_cold, popt=popt)
    return edges, m_cold, popt


def main():
    edges, m_cold, popt = cold_histogram()
    A, alpha, xc, beta = popt
    norm = A * xc ** (alpha + 1) * gamma((alpha + 1) / beta) / beta  # integral of y over x >= 0
    print(f"Fit: A={A:.2e}, alpha={alpha:.2f}, xc={xc:.2f}, beta={beta:.2f}; integral {norm:.4g} m_cl")
    if ARGS.ylim is None:
        ARGS.ylim = [1e1, 3e5] if ARGS.lab else [5e1, 3e4]
        if ARGS.pdf:
            ARGS.ylim = [lim / norm for lim in ARGS.ylim]

    plt.style.use("custom_plot")  # as in infall_survival_projections.py, which the PDF figures import
    plt.rcParams.update({"font.serif": ["DejaVu Serif"], "axes.grid": False})
    plt.style.use("dark_background")
    plt.rcParams.update({key: "none" for key in ("figure.facecolor", "axes.facecolor", "savefig.facecolor")})  # transparent
    fig, ax = plt.subplots(figsize=(5, 3.8), constrained_layout=True)
    colour = plt.get_cmap("plasma")(0.65)
    x = np.logspace(-5, 1, 400)
    if ARGS.pdf:
        ax.stairs(m_cold / norm, edges, color=colour, lw=1.6, label=rf"cold ($T < 10^5$ K)")
        ax.plot(x, y(x, *popt) / norm, color=colour, ls="--", lw=1.2,
                label=rf"${A / norm:.3g}\, x^{{{alpha:.2f}}} e^{{-(x/{xc:.2f})^{{{beta:.2f}}}}}$")
        ax.set_ylabel("PDF")
    else:
        ax.stairs(m_cold, edges, color=colour, lw=1.6, label=rf"cold ($T < 10^5$ K)")
        ax.plot(x, y(x, *popt), color=colour, ls="--", lw=1.2,
                label=rf"$A x^{{{alpha:.2f}}} e^{{-(x/{xc:.2f})^{{{beta:.2f}}}}}$")
        ax.set_ylabel(r"$m / m_{\rm cl}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(ARGS.xlim)
    ax.set_ylim(ARGS.ylim)
    ax.set_xlabel(r"$v_{x_2} / v_w$" if ARGS.lab else r"$|v_{x_2}| / v_w$")
    ax.legend(fontsize=9, loc="upper left", frameon=False)

    os.makedirs(os.path.dirname(ARGS.output), exist_ok=True)
    print(f"Saving figure to {ARGS.output}")
    fig.savefig(ARGS.output, bbox_inches="tight", dpi=300)
    plt.close(fig)


parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--output", default=None, help="Default: SAVE_PATH, with _pdf for --pdf and _lab for --lab")
parser.add_argument("--recompute", action="store_true", help="Reread the snapshot instead of the cache")
parser.add_argument("--pdf", action="store_true", help="Divide histogram and fit by the fit's integral")
parser.add_argument("--lab", action="store_true", help="v_x2 in the lab frame (adds vboost) instead of as in the paper")
parser.add_argument("--signed", action="store_true", help="Only write the signed v_x2 PDF cache (SIGNED_CACHE)")
parser.add_argument("--xlim", type=float, nargs=2, default=None, help="x range [v_w]")
parser.add_argument("--ylim", type=float, nargs=2, default=None, help="y range [m_cl, or PDF for --pdf]")
ARGS = parser.parse_args()
if ARGS.output is None:
    ARGS.output = SAVE_PATH.replace(".png", ("_lab" if ARGS.lab else "") + ("_pdf" if ARGS.pdf else "") + ".png")
if ARGS.xlim is None:
    ARGS.xlim = [5e-2, 1.5] if ARGS.lab else [1e-4, 1]

if __name__ == "__main__":
    signed_pdf() if ARGS.signed else main()
