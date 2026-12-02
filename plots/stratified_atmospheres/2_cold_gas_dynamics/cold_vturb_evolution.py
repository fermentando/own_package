"""Rough cold-phase turbulent speed from the history file, against time since cloud injection.

v_i = Mcx_i / mc is the mass-weighted mean velocity of the cold gas along i (hst columns mc, Mcx1-3),
and v_turb = sqrt(3/2 v_x^2 + 3/2 v_z^2) uses the two horizontal components, scaled to three
dimensions. These are the cold gas's net (centre-of-mass) motions, not a velocity dispersion inside
it. The cold infall speed -v_y and the injection driving speed M c_s,hot (M measured at injection as
in mach_support_regime_plane.py) and sqrt(alpha H g) (= (2/5) c_s,hot for alpha = (2/5)^2, the velocity
that goes with t_2 = sqrt(alpha H / g)) are drawn for comparison.
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
from pathlib import Path

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

from cooling import get_c_s
from flow_props import blob_injection_time, measured_injection_mach
from tgrow_vs_height import PLOTS_DIR, load_box

DEFAULT_RUN = Path("/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100/m0.8/r500")
# 0-based hst columns.
COLD_MASS, COLD_MOM_X, COLD_MOM_Y, COLD_MOM_Z = 10, 12, 13, 14


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="*", default=[DEFAULT_RUN])
    parser.add_argument("--alpha", type=float, default=(2 / 5)**2,
                        help="sqrt(alpha H g) line; (2/5)^2 gives (2/5) c_s,hot, the velocity of t_2 = sqrt(alpha H / g)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Default: figures/cold_vturb/<run>.png for one run, cold_vturb.png otherwise")
    return parser.parse_args()


def main():
    args = parse_args()
    plt.style.use("custom_plot")
    fig, (ax_v, ax_m) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, constrained_layout=True,
                                     gridspec_kw={"height_ratios": [2, 1]})
    for i, run in enumerate(args.runs):
        name = "/".join(run.parts[-2:])
        box = load_box(run)
        history = np.atleast_2d(np.loadtxt(run / "out" / "parthenon.out1.hst"))
        injection_time, _ = blob_injection_time(str(run), box)
        mach = measured_injection_mach(str(run), box, injection_time)
        after = history[:, 0] >= injection_time
        cold = history[after, COLD_MASS] > 0
        data = history[after][cold]

        velocity_kms = box.code_length_cgs / box.code_time_cgs / 1e5
        vx, vy, vz = (data[:, column] / data[:, COLD_MASS] * velocity_kms
                      for column in (COLD_MOM_X, COLD_MOM_Y, COLD_MOM_Z))
        v_turb = np.sqrt(1.5 * vx**2 + 1.5 * vz**2)
        t_myr = (data[:, 0] - injection_time) * box.code_time_cgs / u.Myr.to("s")
        v_drive = mach * get_c_s(box.T_base) / 1e5
        print(f"{name}: M = {mach:.3f}, M c_s,hot = {v_drive:.3g} km/s, "
              f"median v_turb = {np.median(v_turb):.3g} km/s, median -v_y = {np.median(-vy):.3g} km/s")

        colour = f"C{i}"
        ax_v.plot(t_myr, v_turb, color=colour, lw=1.5, label=rf"{name}: $v_{{\rm turb}}$")
        ax_v.plot(t_myr, -vy, color=colour, lw=1.0, ls="--", alpha=0.7, label=r"$-v_y$ (infall)")
        ax_v.axhline(v_drive, color=colour, ls=":", lw=1.2,
                     label=rf"$\mathcal{{M}}c_{{s,\rm hot}}={v_drive:.3g}$ km/s ($\mathcal{{M}}={mach:.2f}$)")
        v_gravity = np.sqrt(args.alpha * box.H * box.g) / 1e5
        print(f"{name}: sqrt(alpha H g) = {v_gravity:.3g} km/s; v_turb / sqrt(alpha H g): "
              f"median {np.median(v_turb) / v_gravity:.2g}, max {v_turb.max() / v_gravity:.2g}")
        ax_v.axhline(v_gravity, color=colour, ls="-.", lw=1.2,
                     label=rf"$\sqrt{{\alpha Hg}}={v_gravity:.3g}$ km/s ($\alpha={args.alpha:.3g}$)")
        ax_m.plot(t_myr, np.log10(data[:, COLD_MASS] / data[0, COLD_MASS]), color=colour, lw=1.5)

    ax_v.set_ylabel("cold-gas velocity [km/s]")
    ax_v.set_yscale("symlog", linthresh=1.0)
    ax_v.grid(alpha=0.3, which="both")
    ax_v.legend(fontsize=8)
    ax_v.set_title(r"$v_{\rm turb}=\sqrt{\frac{3}{2}v_x^2+\frac{3}{2}v_z^2}$, $v_i=M_{c,x_i}/m_c$", fontsize=12)
    ax_m.set_ylabel(r"$\log(m_c/m_{c,0})$")
    ax_m.set_xlabel("time since injection [Myr]")
    ax_m.grid(alpha=0.3)

    output = args.output or figure_dir(__file__, "cold_vturb") / (
        f"{args.runs[0].parts[-2]}_{args.runs[0].parts[-1]}.png" if len(args.runs) == 1 else "cold_vturb.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
