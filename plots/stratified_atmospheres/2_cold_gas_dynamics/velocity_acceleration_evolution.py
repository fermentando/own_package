#!/usr/bin/env python3
"""Plot infall velocity, acceleration, and shear-time evolution for one run."""

import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import os

import matplotlib.pyplot as plt
import numpy as np

from mass_mdot_by_injection_mach import (
    blob_injection_time,
    first_index_at_or_after,
    load_sim,
    mach_at_injection,
    read_hst,
    smooth,
)


DEFAULT_RUN = (
    "/viper/ptmp/ferhi/InfallTurbulent/"
    "mach_test_chi100/m0/r50"
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run",
        nargs="?",
        default=DEFAULT_RUN,
        help=f"Simulation directory (default: {DEFAULT_RUN})",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output image (default: <run name>_velocity_acceleration_evolution.png)",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=10,
        help="Velocity smoothing window in HST samples (default: 10)",
    )
    parser.add_argument(
        "--tmin",
        type=float,
        default=0.0,
        help="Minimum post-injection t/t_sc (default: 0)",
    )
    parser.add_argument(
        "--tmax",
        type=float,
        default=10.0,
        help="Maximum post-injection t/t_sc (default: 10)",
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def default_output(run):
    run_name = os.path.basename(os.path.normpath(run)).replace(".", "p")
    mach_name = os.path.basename(os.path.dirname(os.path.normpath(run))).replace(
        ".", "p"
    )
    return str(figure_dir(__file__) / f"{mach_name}_{run_name}_velocity_acceleration_evolution.png")


def analyze_run(run, smooth_window):
    sim = load_sim(run)
    data = read_hst(run)
    injection_time, injection_source = blob_injection_time(run, sim)
    idx0 = first_index_at_or_after(data[:, 0], injection_time)

    time_code = data[idx0:, 0] - injection_time
    time_seconds = time_code * sim.code_time_cgs
    mass = data[idx0:, 10]
    if len(mass) < 3 or np.any(mass <= 0.0):
        raise ValueError("need at least three positive cold-mass samples")

    velocity_y_cgs = (
        data[idx0:, 13]
        / mass
        * sim.code_length_cgs
        / sim.code_time_cgs
    )
    velocity_x_cgs = (
        data[idx0:, 12]
        / mass
        * sim.code_length_cgs
        / sim.code_time_cgs
    )

    velocity_z_cgs = (
        data[idx0:, 14]
        / mass
        * sim.code_length_cgs
        / sim.code_time_cgs
    )

    v_signed = np.sign(velocity_y_cgs) * np.sqrt(
        velocity_x_cgs**2 + velocity_y_cgs**2 + velocity_z_cgs**2
    )
    
    v_signed = smooth(v_signed, smooth_window)
    infall_velocity_kms = -v_signed / 1.0e5
    acceleration_y_cgs = smooth(np.gradient(-velocity_y_cgs, time_seconds), smooth_window)
    acceleration_x_cgs = smooth(np.gradient(-velocity_x_cgs, time_seconds), smooth_window)
    acceleration_z_cgs = smooth(np.gradient(-velocity_z_cgs, time_seconds), smooth_window)

    acceleration_total_cgs = smooth(
        np.sqrt(
            acceleration_x_cgs**2
            + acceleration_y_cgs**2
            + acceleration_z_cgs**2
        ),
        smooth_window,
    )
    t_sc_seconds = sim._get_c_s(sim.T_base) / abs(float(sim.g))
    time_tsc = time_seconds / t_sc_seconds

    mach = float(mach_at_injection(data, sim, injection_time))
    return {
        "time_tsc": time_tsc,
        "infall_velocity_kms": infall_velocity_kms,
        "acceleration_y_cgs": acceleration_total_cgs/1e-8,
        "mach": mach,
        "injection_time": injection_time,
        "injection_source": injection_source,
    }


def make_plot(result, args):
    time = result["time_tsc"]
    velocity = result["infall_velocity_kms"]
    acceleration = result["acceleration_y_cgs"]
    time_mask = (
        (time >= args.tmin)
        & (time <= args.tmax)
        & np.isfinite(time)
    )
    velocity_mask = time_mask & np.isfinite(velocity) 
    acceleration_mask = (
        time_mask & np.isfinite(acceleration)
    )

    try:
        plt.style.use("custom_plot")
    except OSError:
        pass
    fig, (ax_velocity, ax_acceleration, ax_shear) = plt.subplots(
        1, 3, figsize=(17, 4.8), constrained_layout=True
    )
    ax_velocity.plot(
        time[velocity_mask],
        velocity[velocity_mask],
        color="#0072B2",
        linewidth=1.5,
    )
    ax_velocity.set_xlabel(r"Time after injection $t/t_{\rm sc}$")
    ax_velocity.set_ylabel(r"Infall velocity $-v_y$ [km s$^{-1}$]")
    ax_velocity.set_yscale("symlog")
    ax_velocity.grid(alpha=0.22, which="both")

    ax_acceleration.plot(
        time[acceleration_mask],
        acceleration[acceleration_mask],
        color="#D55E00",
        linewidth=1.25,
    )
    ax_acceleration.set_xlabel(r"Time after injection $t/t_{\rm sc}$")
    ax_acceleration.set_ylabel(r"$|dv_y/dt|$ [cm s$^{-2}$]")
    ax_acceleration.set_yscale("symlog")
    ax_acceleration.grid(alpha=0.22, which="both")

    rng = np.random.default_rng(0)
    mach_jitter = max(0.005, 0.01 * abs(result["mach"]))
    scattered_mach = result["mach"] + rng.normal(
        0.0, mach_jitter, np.count_nonzero(acceleration_mask)
    )
    points = ax_shear.scatter(
        scattered_mach,
        acceleration[acceleration_mask],
        color="grey",
        alpha=0.1,
        s=18,
        linewidths=0,
    )
    ax_shear.set_xlabel("Mach number at injection")
    ax_shear.set_ylabel(r"$|d\mathbf{v}/dt|/(10^{-8}\ {\rm cm\ s^{-2}})$")
    ax_shear.set_yscale("symlog")
    ax_shear.grid(alpha=0.22, which="both")

    run_label = os.path.basename(os.path.dirname(args.run))
    radius_label = os.path.basename(os.path.normpath(args.run))
    fig.suptitle(
        rf"{run_label}/{radius_label} "
        rf"$(\mathcal{{M}}_{{\rm inj}}={result['mach']:.3f})$"
    )
    return fig


def main():
    args = parse_args()
    result = analyze_run(args.run, args.smooth_window)
    output = args.output or default_output(args.run)
    output_dir = os.path.dirname(os.path.abspath(output))
    os.makedirs(output_dir, exist_ok=True)
    fig = make_plot(result, args)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    print(
        f"Mach={result['mach']:.6g}; "
        f"injection={result['injection_time']:.8g} "
        f"({result['injection_source']})"
    )
    print(f"Saved to: {output}")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
