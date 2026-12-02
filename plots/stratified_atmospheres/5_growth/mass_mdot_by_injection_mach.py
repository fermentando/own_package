import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import os
import re

import astropy.units as u
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from adjust_ics import *
from cooling import get_t_cool_cgs, get_t_cool_n
import utils as ut


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Plot mass evolution and m/dot(m) for simulations listed in a text file. "
            "Runs are colored by the Mach number at blob injection."
        )
    )
    parser.add_argument("paths_file", help="Text file with one simulation path per line")
    parser.add_argument(
        "--output",
        help="Output figure path. Default: ~/Figures/StratifiedAtmospheres/5_growth/<paths_file>_mass_mdot.png",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=10,
        help="Moving-average window for dot(m), in HST samples",
    )
    parser.add_argument(
        "--time-unit",
        choices=("myr", "tcc"),
        default="tcc",
        help="Use Myr or cloud-crushing/eddy time on the x-axis",
    )
    parser.add_argument(
        "--mach-zero-tol",
        type=float,
        default=1e-8,
        help="Tolerance for identifying the Mach=0 reference run",
    )
    parser.add_argument(
        "--mass-jump-threshold",
        type=float,
        default=0.25,
        help="Correct single-step jumps in log10(m/m0) larger than this many dex.",
    )
    return parser.parse_args()


def read_paths(paths_file):
    with open(paths_file) as handle:
        return [
            line.strip()
            for line in handle
            if line.strip() and not line.lstrip().startswith("#")
        ]


def read_hst(run):
    data = np.loadtxt(os.path.join(run, "out/parthenon.out1.hst"))
    return np.where(data == 0, 1e-22, data)


def load_sim(run):
    try:
        return StratifiedBox(os.path.join(run, "strat.in"), dir=run)
    except Exception:
        return TurbulentBox(os.path.join(run, "turbulence.in"), dir=run)


def injection_time_from_slurm(run):
    slurm_file = os.path.join(run, "slurm")
    try:
        with open(slurm_file) as handle:
            for line in handle:
                stripped = line.lstrip()
                if not stripped.startswith("srun "):
                    continue
                match = re.search(
                    r"(?:^|\s)problem/(?:stratified_box|turbulence)/inject_once_at_time=([^\s]+)",
                    stripped,
                )
                if match is not None:
                    return float(match.group(1)), "slurm"
    except FileNotFoundError:
        pass
    return None, None


def blob_injection_time(run, sim):
    slurm_time, source = injection_time_from_slurm(run)
    if slurm_time is not None:
        return slurm_time, source

    for block in ("problem/stratified_box", "problem/turbulence"):
        try:
            return float(sim.reader.get(block, "inject_once_at_time")), "input"
        except Exception:
            pass

    raise ValueError("Could not find inject_once_at_time")


def first_index_at_or_after(time, target_time):
    idx = int(np.searchsorted(time, target_time, side="left"))
    return min(idx, len(time) - 1)


def box_volume(sim):
    reader = sim.reader
    xmin = float(reader.get("parthenon/mesh", "x1min"))
    xmax = float(reader.get("parthenon/mesh", "x1max"))
    ymin = float(reader.get("parthenon/mesh", "x2min"))
    ymax = float(reader.get("parthenon/mesh", "x2max"))
    zmin = float(reader.get("parthenon/mesh", "x3min"))
    zmax = float(reader.get("parthenon/mesh", "x3max"))
    return (xmax - xmin) * (ymax - ymin) * (zmax - zmin)


def mach_at_injection(data, sim, injection_time):
    idx = int(np.argmin(np.abs(data[:, 0] - injection_time)))
    return data[idx, -1] / box_volume(sim)


def smooth(values, window):
    if window <= 1 or len(values) < 2:
        return values
    window = min(window, len(values))
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="same")


def smooth_finite(values, window):
    if window <= 1 or len(values) < 2:
        return values
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values) & (values > 0)
    filled = np.where(valid, values, 0.0)
    weights = smooth(valid.astype(float), window)
    summed = smooth(filled, window)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(weights > 0, summed / weights, np.nan)


def default_output(paths_file):
    stem = os.path.splitext(os.path.basename(paths_file))[0]
    return f"{figure_dir(__file__)}/{stem}_mass_mdot.png"


def finite_mean(values):
    positive = values[np.isfinite(values) & (values > 0)]
    if len(positive) == 0:
        return np.nan
    return np.mean(positive)


def finite_mean_error(values):
    positive = values[np.isfinite(values) ]#& (values > 0)]
    if len(positive) == 0:
        return np.nan, np.nan
    if len(positive) == 1:
        return np.mean(abs(positive)), 0.0
    return np.mean(abs(positive)), np.std(abs(positive), ddof=1) / np.sqrt(len(positive))


def correct_log_mass_jumps(log_mass, threshold=0.25):
    log_mass = np.asarray(log_mass, dtype=float).copy()
    if len(log_mass) == 0:
        return log_mass, []

    log_mass -= log_mass[0]
    corrected = log_mass.copy()
    jumps = []
    correction = 0.0
    for i in range(1, len(log_mass)):
        corrected[i] = log_mass[i] - correction
        step = corrected[i] - corrected[i - 1]
        if not np.isfinite(step) or abs(step) <= threshold:
            continue
        correction += step
        corrected[i:] -= step
        jumps.append((i, step))

    corrected -= corrected[0]
    return corrected, jumps


def tcoolmix_over_tcc(sim):
    lambda_units = sim._get_lambda_units()

    if all(hasattr(sim, attr) for attr in ("env_rho", "cloud_rho", "T_base", "T_cloud")):
        t_cool_mix = get_t_cool_cgs(
            np.sqrt(sim.env_rho * sim.cloud_rho),
            np.sqrt(sim.T_base * sim.T_cloud),
            sim.mbar,
        ) * lambda_units
        tcc = getattr(sim, "t_r_eddy", getattr(sim, "t_cc", None))
        if tcc is None:
            tcc = (
                sim.r_cloud_inserted
                * sim.code_length_cgs
                * sim.chi**0.5
                / (sim.mach * sim._get_c_s(sim.T_base))
            )
        return t_cool_mix / tcc

    reader = sim.reader
    p0 = (
        float(reader.get("problem/turbulence", "p0"))
        * sim.code_mass_cgs
        / sim.code_length_cgs
        / sim.code_time_cgs**2
    )
    rho0 = (
        float(reader.get("problem/turbulence", "rho0"))
        * sim.code_mass_cgs
        / sim.code_length_cgs**3
    )
    T0 = p0 / (rho0 * ut.constants.kb / sim.mbar)
    chi = float(reader.get("problem/turbulence", "chi_inserted_cloud", default=100))
    t_cool_mix = (
        get_t_cool_n(T0 / chi**0.5, rho0 * chi**0.5 / sim.mbar, sim.mbar)
        * lambda_units
    )
    tcc = getattr(sim, "t_r_eddy", getattr(sim, "t_cc", None))
    if tcc is None:
        tcc = sim._compute_t_r_eddy(T0)
    return t_cool_mix / tcc


def linear_norm(values):
    finite_values = values[np.isfinite(values)]
    if len(finite_values) == 0:
        raise SystemExit("No finite values found for color mapping.")
    vmin = np.nanmin(finite_values)
    vmax = np.nanmax(finite_values)
    if np.isclose(vmin, vmax):
        vmin -= 0.5
        vmax += 0.5
    return plt.Normalize(vmin=vmin, vmax=vmax)


def positive_log_norm(values, name):
    finite_values = values[np.isfinite(values) & (values > 0)]
    if len(finite_values) == 0:
        raise SystemExit(f"No positive finite {name} values found for color mapping.")
    vmin = np.nanmin(finite_values)
    vmax = np.nanmax(finite_values)
    if np.isclose(vmin, vmax):
        vmin *= 0.5
        vmax *= 2.0
    return LogNorm(vmin=vmin, vmax=vmax)


def main():
    args = parse_args()
    paths = read_paths(args.paths_file)
    if not paths:
        raise SystemExit("No simulation paths found in paths file.")

    try:
        plt.style.use("custom_plot")
    except OSError:
        pass

    fig = plt.figure(figsize=(15, 16), constrained_layout=True)
    gs = fig.add_gridspec(5, 4)
    ax_mass = fig.add_subplot(gs[0, 0:2])
    ax_mass_tcool = fig.add_subplot(gs[0, 2:4])
    ax_mdot = fig.add_subplot(gs[1, 0:2], sharex=ax_mass)
    ax_mdot_tcool = fig.add_subplot(gs[1, 2:4], sharex=ax_mass_tcool)
    ax_vel = fig.add_subplot(gs[2, 0:2], sharex=ax_mass)
    ax_vel_tcool = fig.add_subplot(gs[2, 2:4], sharex=ax_mass_tcool)
    ax_infall = fig.add_subplot(gs[3, 0:2], sharex=ax_mass)
    ax_infall_tcool = fig.add_subplot(gs[3, 2:4], sharex=ax_mass_tcool)
    ax_avg = fig.add_subplot(gs[4, 1:3])
    xlabel = r"$t/t_{\rm sc}$" if args.time_unit == "tcc" else "Time (Myr)"
    results = []

    for run in paths:
        print(f"\n--- {run} ---")
        try:
            sim = load_sim(run)
            data = read_hst(run)
            injection_time, injection_source = blob_injection_time(run, sim)
            idx0 = first_index_at_or_after(data[:, 0], injection_time)

            time_code = data[idx0:, 0] - injection_time
            time_myr = time_code * sim.code_time_cgs / u.Myr.to("s")

            mass = data[idx0:, 10]
            if len(mass) < 2:
                raise ValueError("Need at least two HST samples after injection")
            mass_linear = mass / mass[0]
            raw_log_mass = np.log10(mass_linear)
            log_mass, mass_jumps = correct_log_mass_jumps(
                raw_log_mass, args.mass_jump_threshold
            )
            if mass_jumps:
                jump_text = ", ".join(
                    f"idx={idx}, delta={jump:+.3f} dex"
                    for idx, jump in mass_jumps
                )
                print(f"Corrected mass jump(s): {jump_text}")
            code_velocity_kms = sim.code_length_cgs / sim.code_time_cgs / 1e5
            velocity_x = data[idx0:, 12] / mass * code_velocity_kms
            velocity_y = -(data[idx0:, 13] / mass) * code_velocity_kms
            velocity_z = data[idx0:, 14] / mass * code_velocity_kms
            velocity_turb = np.sqrt(1.5 * (velocity_x**2 + velocity_z**2))

            log_mass_for_derivative = smooth(log_mass, args.smooth_window)
            dlogmdt = np.gradient(log_mass_for_derivative, time_myr)
            with np.errstate(divide="ignore", invalid="ignore"):
                m_over_mdot = np.where(
                    np.abs(dlogmdt) > 0,
                    1.0 / (np.log(10) * dlogmdt),
                    np.nan,
                )
            m_over_mdot_smooth = smooth_finite(m_over_mdot, args.smooth_window)

            mach = mach_at_injection(data, sim, injection_time)
            tcoolmix_tcc = tcoolmix_over_tcc(sim)

            tnorm = getattr(sim, "t_sc", getattr(sim, "t_sc", None))
            #tnorm = sim._get_c_s(sim.T_base) / sim.g 
            if tnorm is None:
                raise AttributeError("Simulation object has neither t_sx nor t_sc")
            t_over_tcc = time_myr / ((tnorm * u.s).to(u.Myr).value)
            avg_mask = (t_over_tcc >= 5.0) & (t_over_tcc <= 10.0)
            avg_m_over_mdot, err_m_over_mdot = finite_mean_error(m_over_mdot[avg_mask])

            if args.time_unit == "tcc":
                x = t_over_tcc
                xlabel = r"$t/t_{\rm sc}$"
            else:
                x = time_myr
                xlabel = "Time (Myr)"

            print(
                f"Injection t={injection_time:.6e} code units ({injection_source}); "
                f"Mach={mach:.3f}; tcoolmix/tcc={tcoolmix_tcc:.3e}; idx={idx0}"
            )
            results.append(
                {
                    "run": run,
                    "x": x,
                    "t_over_tcc": t_over_tcc,
                    "log_mass": log_mass,
                    "velocity_x": velocity_x,
                    "velocity_y": velocity_y,
                    "velocity_z": velocity_z,
                    "velocity_turb": velocity_turb,
                    "m_over_mdot": m_over_mdot,
                    "m_over_mdot_smooth": m_over_mdot_smooth,
                    "avg_m_over_mdot": avg_m_over_mdot,
                    "err_m_over_mdot": err_m_over_mdot,
                    "mach": mach,
                    "tcoolmix_tcc": tcoolmix_tcc,
                }
            )

        except Exception as exc:
            print(f"Skipping {run}: {exc}")

    if not results:
        raise SystemExit("No valid runs to plot.")

    reference = next(
        (result for result in results if np.isclose(result["mach"], 0.0, atol=args.mach_zero_tol)),
        None,
    )
    if reference is None:
        raise SystemExit(
            f"No Mach=0 reference run found with --mach-zero-tol={args.mach_zero_tol}."
        )

    reference_mask = (
        (reference["t_over_tcc"] >=5.0)
        & (reference["t_over_tcc"] <= 10.0)
    )
    reference_mdot = finite_mean(reference["m_over_mdot"][reference_mask])
    print('This is cs, g, Myr', sim._get_c_s(sim.T_base), sim.g, u.Myr.to('s'))
    reference_mdot = sim._get_c_s(sim.T_base) / sim.g / u.Myr.to('s') 
    print(f"Reference Mach=0 run: {reference['run']}, average m/dot(m) = {reference_mdot:.6e} Myr")
    if not np.isfinite(reference_mdot) or reference_mdot <= 0:
        raise SystemExit(
            "Mach=0 reference run has no positive average m/dot(m) "
            "between t/tcc=50 and 100."
        )

    print(
        f"Using t/tcc=50-100 average from {reference['run']} as Mach=0 scalar "
        f"m/dot(m) reference: {reference_mdot:.6e} Myr."
    )
    mach_values = np.array([result["mach"] for result in results])
    tcoolmix_tcc_values = np.array([result["tcoolmix_tcc"] for result in results])
    mach_cmap = plt.get_cmap("viridis")
    tcool_cmap = plt.get_cmap("plasma")
    mach_norm = linear_norm(mach_values)
    tcool_norm = positive_log_norm(tcoolmix_tcc_values, "tcoolmix/tcc")

    for result in results:
        mach_color = mach_cmap(mach_norm(result["mach"]))
        tcool_color = tcool_cmap(tcool_norm(result["tcoolmix_tcc"]))
        normalized_mdot = result["m_over_mdot_smooth"] / reference_mdot

        ax_mass.plot(result["x"], result["log_mass"], color=mach_color, alpha=0.85)
        ax_mdot.plot(result["x"], normalized_mdot, color=mach_color, alpha=0.85)
        ax_mass_tcool.plot(result["x"], result["log_mass"], color=tcool_color, alpha=0.85)
        ax_mdot_tcool.plot(result["x"], normalized_mdot, color=tcool_color, alpha=0.85)
        ax_vel.plot(result["x"], result["velocity_turb"], color=mach_color, alpha=0.85)
        ax_vel_tcool.plot(result["x"], result["velocity_turb"], color=tcool_color, alpha=0.85)
        ax_infall.plot(result["x"], result["velocity_y"], color=mach_color, alpha=0.85)
        ax_infall_tcool.plot(result["x"], result["velocity_y"], color=tcool_color, alpha=0.85)

    avg_mdot_values = np.array([result["avg_m_over_mdot"] for result in results])
    err_mdot_values = np.array([result["err_m_over_mdot"] for result in results])
    order = np.argsort(mach_values)
    ax_avg.errorbar(
        mach_values[order],
        avg_mdot_values[order],
        yerr=err_mdot_values[order],
        marker="o",
        linestyle="-",
        capsize=3,
        label=r"$\langle m/\dot{m}\rangle$",
    )
    positive = (mach_values > 0) & np.isfinite(avg_mdot_values)
    positive_mach = mach_values[positive]
    positive_avg_mdot = avg_mdot_values[positive]
    if len(positive_mach) > 0:
        first = np.argmin(positive_mach)
        x0 = positive_mach[first]
        y0 = positive_avg_mdot[first]
        x_line = np.logspace(
            np.log10(np.nanmin(positive_mach)),
            np.log10(np.nanmax(positive_mach)),
            200,
        )
        ax_avg.plot(
            x_line,
            y0 * (x_line / 10**-3)**-0.5,
            color="0.4",
            linestyle="--",
            label=r"$\propto x^{1/2}$",
        )

    ax_mass.set_title(r"Colored by $\mathcal{M}_{\rm inj}$")
    ax_mass_tcool.set_title(r"Colored by $t_{\rm cool,mix}/t_{\rm cc}$")
    ax_mass.set_ylabel(r"$\log_{10}(m/m_0)$")
    ax_mass_tcool.set_ylabel(r"$\log_{10}(m/m_0)$")

    for axis in (ax_mdot, ax_mdot_tcool):
        axis.set_ylabel(r"$(m/\dot{m})/(t_{\rm grow, T})$")
        axis.axhline(1, color="0.5", linewidth=0.8, alpha=0.6)
        #axis.set_xlim(left=50, right=100)
        axis.set_ylim(0.1, 10)
        axis.set_yscale("log")

    for axis in (ax_vel, ax_vel_tcool):
        axis.set_ylabel(r"$\sqrt{3(v_x^2+v_z^2)/2}$ [km s$^{-1}$]")
        axis.axhline(0, color="0.5", linewidth=0.8, alpha=0.6)

    for axis in (ax_infall, ax_infall_tcool):
        axis.set_xlabel(xlabel)
        axis.set_ylabel(r"$-v_y$ [km s$^{-1}$]")
        axis.axhline(0, color="0.5", linewidth=0.8, alpha=0.6)
        axis.set_ylim(bottom=1)
        axis.set_yscale("log")

    mach_sm = plt.cm.ScalarMappable(norm=mach_norm, cmap=mach_cmap)
    mach_sm.set_array([])
    mach_cbar = fig.colorbar(mach_sm, ax=[ax_mass, ax_mdot, ax_vel, ax_infall], pad=0.02)
    mach_cbar.set_label(r"$\mathcal{M}_{\rm inj}$")

    tcool_sm = plt.cm.ScalarMappable(norm=tcool_norm, cmap=tcool_cmap)
    tcool_sm.set_array([])
    tcool_cbar = fig.colorbar(tcool_sm, ax=[ax_mass_tcool, ax_mdot_tcool, ax_vel_tcool, ax_infall_tcool], pad=0.02)
    tcool_cbar.set_label(r"$t_{\rm cool,mix}/t_{\rm cc}$")

    ax_avg.set_xlabel(r"$\mathcal{M}_{\rm inj}$")
    ax_avg.set_ylabel(r"$\langle m/\dot{m}\rangle$ [Myr]")
    ax_avg.set_yscale("log")
    ax_avg.set_xscale("log")
    ax_avg.set_xlim(left=0.1)
    ax_avg.set_ylim(0.1, 1000)
    ax_avg.legend()
    ax_infall.set_xlim(0, 10)
    output = args.output or default_output(args.paths_file)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    print(f"Saved to: {output}")
    fig.savefig(output, dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
