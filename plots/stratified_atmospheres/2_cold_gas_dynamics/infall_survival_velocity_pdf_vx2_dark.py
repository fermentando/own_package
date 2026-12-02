"""Dark-mode pair of the v_x2 cold-gas velocity PDFs from infall_survival_velocity_pdf.py.

Left: the cloud falling without turbulence (m0/r500); right: the airborne cloud (m2/r500_lambda0p005_centre_so).
Same snapshots, cache and Gaussian fits as the full figure, without panel titles.
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

# infall_survival_velocity_pdf parses sys.argv on import; give it none of ours.
_argv, sys.argv = sys.argv, sys.argv[:1]
import infall_survival_velocity_pdf as ivp
sys.argv = _argv

isp = ivp.isp
SAVE_PATH = str(figure_dir(__file__) / "infall_survival_velocity_pdf_vx2_dark.png")
COMPONENT = 2  # v_x2, the vertical velocity
# Cold-gas PDF of signed v_x2 / v_w in the Multicloud paper's run, written by MulticloudPaper/Tv_cold_marginal_dark.py --signed
MULTICLOUD_CACHE = "/viper/ptmp/ferhi/LEGACY/fvLism/01kc/fv01_30r/Analysis/cold_vx2_pdf_00050.npz"


def multicloud_panel(ax):
    """The Multicloud cold-gas (T < 1e5 K) mass-weighted v_x2 PDF, read from the snapshot (fv01_30r, prim.00050), with
    a Gaussian fit as in the other panels; lab frame (box frame + vboost) unless --multicloud-frame box."""
    data = np.load(MULTICLOUD_CACHE)
    edges, pdf = data["edges"], data[f"pdf_{ARGS.multicloud_frame}"]
    amplitude, mean, sigma, _ = ivp.fit_gaussian(pdf, edges)
    x = np.linspace(edges[0], edges[-1], 400)
    colour = plt.get_cmap("plasma")(0.65)
    ax.stairs(pdf, edges, color=colour, lw=1.6, label=rf"cold ($T < 10^5$ K): $\sigma = {sigma:.2f}$")
    ax.plot(x, ivp.gaussian(x, amplitude, mean, sigma), color=colour, ls="--", lw=1.2)
    ax.axvline(0.0, color="0.6", ls="--", lw=0.8)
    ax.set_xlim(ARGS.xlim_multicloud)
    ax.set_xlabel(r"$v_{x_2} / v_w$")
    ax.legend(fontsize=9, loc="upper right", frameon=False)


def main():
    plt.style.use("dark_background")
    plt.rcParams.update({key: "none" for key in ("figure.facecolor", "axes.facecolor", "savefig.facecolor")})  # transparent
    edges = np.linspace(-ivp.ARGS.vmax, ivp.ARGS.vmax, ivp.ARGS.bins + 1)
    v = np.linspace(-ivp.ARGS.vmax, ivp.ARGS.vmax, 400)
    runs = [ivp.RUNS[0], ivp.RUNS[2]]
    n_panels = len(runs) + ARGS.multicloud
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 3.8), sharey=True, constrained_layout=True)
    for ax, (path, _, times, unit), xlim in zip(axes, runs, [ARGS.xlim_infall, ARGS.xlim_airborne]):
        t_eddy = isp.eddy_time(path) if unit == "t_eddy" else None
        t_ent = np.sqrt(isp.read_inputs(path)["chi"]) * isp.cloud_crushing_time(path)
        colours = plt.get_cmap("plasma")(np.linspace(0.35, 0.95, len(times)))
        for t, colour in zip(times, colours):
            pdfs, _, t_after, _ = ivp.cached_pdf((path, t * t_eddy if t_eddy else t))
            amplitude, mean, sigma, _ = ivp.fit_gaussian(pdfs[COMPONENT], edges)
            t_label = rf"{t_after / t_ent:.2f}\,t_{{\rm ent}}" if t_eddy else rf"{t_after:.0f}\,{{\rm Myr}}"
            ax.stairs(pdfs[COMPONENT], edges, color=colour, lw=1.6, label=rf"${t_label}$: $\sigma = {sigma:.2f}$")
            ax.plot(v, ivp.gaussian(v, amplitude, mean, sigma), color=colour, ls="--", lw=1.2)
        ax.axvline(0.0, color="0.6", ls="--", lw=0.8)
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 30)
        if ARGS.symlog:
            ax.set_xscale("symlog", linthresh=ARGS.linthresh)  # log in |v|, keeping the sign of v_x2
        ax.set_xlim(xlim)
        ax.set_xlabel(r"$v_{x_2} / c_{\rm s,hot}$")
        ax.legend(fontsize=9, loc="upper right", frameon=False)
    axes[0].axvline(ARGS.vline, color="white", ls="-", lw=1.2)
    if ARGS.multicloud:
        multicloud_panel(axes[-1])
    axes[0].set_ylabel("PDF")

    os.makedirs(os.path.dirname(ARGS.output), exist_ok=True)
    print(f"Saving figure to {ARGS.output}")
    fig.savefig(ARGS.output, bbox_inches="tight", dpi=ivp.ARGS.dpi)
    plt.close(fig)


parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--output", default=None, help="Default: SAVE_PATH, with _symlogx / _multicloud for those flags")
parser.add_argument("--symlog", action="store_true", help="symlog instead of linear velocity axis")
parser.add_argument("--linthresh", type=float, default=0.1, help="symlog linear range |v| < this [c_s,hot]")
parser.add_argument("--xlim-infall", type=float, nargs=2, default=[-2.5, 1.0], help="Left panel x range [c_s,hot]")
parser.add_argument("--xlim-airborne", type=float, nargs=2, default=[-3.5, 3.5], help="Right panel x range [c_s,hot]")
parser.add_argument("--multicloud", action="store_true", help="Add the Multicloud cold-gas PDF as a third panel")
parser.add_argument("--xlim-multicloud", type=float, nargs=2, default=None,
                    help="Third panel x range [v_w]; default -0.1..1 (lab) or -0.5..0.5 (box)")
parser.add_argument("--multicloud-frame", choices=["lab", "box"], default="lab", help="Third panel velocity frame")
parser.add_argument("--vline", type=float, default=-0.6, help="Vertical line in the left panel [c_s,hot]")
ARGS = parser.parse_args()
if ARGS.xlim_multicloud is None:
    ARGS.xlim_multicloud = [-0.1, 1.0] if ARGS.multicloud_frame == "lab" else [-0.5, 0.5]
if ARGS.output is None:
    ARGS.output = SAVE_PATH.replace(".png", ("_symlogx" if ARGS.symlog else "") + ("_multicloud" if ARGS.multicloud else "")
                                    + ".png")

if __name__ == "__main__":
    main()
