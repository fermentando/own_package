import os
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import re
import glob
import argparse
import numpy as np
import matplotlib.pyplot as plt
import astropy.units as u

from utils import *
from adjust_ics import *
from cooling import get_c_s, get_t_cool_n, get_t_cool_cgs


# =========================
# --- DATA ---
# =========================

def read_hst(run):
    data = np.loadtxt(os.path.join(run, 'out/parthenon.out1.hst'))
    return data


def mass_evolution(run):
    data = read_hst(run)
    t = data[:, 0]
    cold_mass = data[:, 10]
    m = np.full(cold_mass.shape, np.nan, dtype=float)
    positive_mass = cold_mass > 0
    m[positive_mass] = np.log10(cold_mass[positive_mass])
    return t, m


def vel_evolution(run):
    data = read_hst(run)
    t = data[:, 0]
    cold_mass = data[:, 10]
    v = np.full(cold_mass.shape, np.nan, dtype=float)
    positive_mass = cold_mass > 0
    v[positive_mass] = -(data[positive_mass, 13] / cold_mass[positive_mass])
    return t, v


def injection_time_from_slurm(run):
    slurm_file = os.path.join(run, "slurm")
    try:
        with open(slurm_file) as handle:
            for line in handle:
                stripped = line.lstrip()
                if not stripped.startswith("srun "):
                    continue
                match = re.search(
                    r"(?:^|\s)problem/stratified_box/inject_once_at_time=([^\s]+)",
                    stripped,
                )
                if match is not None:
                    return float(match.group(1))
    except FileNotFoundError:
        pass
    return None


def blob_injection_time(run, sim):
    slurm_time = injection_time_from_slurm(run)
    if slurm_time is not None:
        return slurm_time, "slurm"
    return float(sim.reader.get("problem/stratified_box", "inject_once_at_time")), "input"


def measured_injection_mach(run, sim, injection_time):
    """Volume-averaged Mach from the last hst column at the hst row closest to injection
    (same measurement as mach_support_regime_plane.py)."""
    data = read_hst(run)
    volume = np.prod([
        float(sim.reader.get('parthenon/mesh', f'x{axis}max'))
        - float(sim.reader.get('parthenon/mesh', f'x{axis}min'))
        for axis in (1, 2, 3)
    ])
    return data[np.argmin(np.abs(data[:, 0] - injection_time)), -1] / volume


def first_index_at_or_after(t, target_time):
    if len(t) == 0:
        return 0
    idx = int(np.searchsorted(t, target_time, side="left"))
    return min(idx, len(t) - 1)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot flow properties for one or more stratified simulations."
    )
    parser.add_argument(
        "--paths-file",
        help="Text file with one simulation directory per line.",
    )
    parser.add_argument(
        "--times", type=float, nargs="+", default=[],
        help="Times after blob injection (code units) to mark with vertical lines, e.g. snapshot times.",
    )
    parser.add_argument(
        "--full", action="store_true",
        help="Plot the whole history, not only up to log(m/m0) = 2 (the fit range).",
    )
    args, _ = parser.parse_known_args()
    return args


def read_paths_file(paths_file):
    with open(paths_file) as handle:
        return [
            line.strip()
            for line in handle
            if line.strip() and not line.lstrip().startswith("#")
        ]


def get_run_paths(args):
    if args.paths_file:
        run_paths = read_paths_file(args.paths_file)
        save_file = os.path.splitext(os.path.basename(args.paths_file))[0]
        return run_paths, save_file

    run_paths, save_file = get_working_dirs()
    return list(run_paths), save_file


# =========================
# --- PHYSICS ---
# =========================

def profile_n(r, sim):
    n0, a, H = sim.rho_base/sim.mbar, sim.a_over_H, sim.H/u.kpc.to('cm')
    return n0 * np.exp(-a * ((1 + (r / (a * H))**2)**0.5 - 1))


def compute_tgrow(sim, t, v, m, code_time, code_length, Lambda_units):
    """All tgrow-related quantities"""

    f_A = 0.23

    t_myr = t * code_time / u.Myr.to('s')
    v_kms = v * code_length / code_time / 1e5
    mach = float(sim.reader.get('problem/turbulence', 'Mach_drive'))

    r = np.where(
    v > 0,
    sim.y_centre / 1e3 - v * t / 1e3,
    sim.y_centre / 1e3 - v * t / 1e3
)
    mrat = 10**m

    tcool0 = get_t_cool_cgs(sim.cloud_rho, sim.T_cloud, sim.mbar) * Lambda_units / u.Myr.to('s')
    tgrow0 = (f_A / 0.23)  * (sim.chi/100.) * (sim.r_cloud_inserted / 100.) *\
            (sim.r_cloud_inserted / 100.)**(-0.25) * (tcool0 / 0.03 )**(0.25) * ( 1 + mach)**(2/3)

    w_KH = np.minimum(1, 3 *  np.sqrt(sim.chi) *
        (sim.r_cloud_inserted / 1000) /
        r)


    tcool_cl = get_t_cool_n( sim.T_cloud, profile_n(r, sim) * sim.chi, sim.mbar) * Lambda_units / u.Myr.to('s')
    cs = get_c_s(sim.T_base) / 1e5
    print('Sound speed: ', cs)
    vrat = cs / np.minimum(abs(np.sqrt(v_kms**2 + (mach * cs)**2)), cs) 
    tcoolrat = tcool_cl / tcool0
    print("This is initial mrat: ", mrat[0])
    rhorat = profile_n(r, sim) / profile_n(sim.y_centre / 1e3, sim)

    tgrow_infall =  w_KH * tgrow0 * u.Myr.to('s') * vrat**(3/5.) * tcoolrat**(1/4.) * (mrat / rhorat)**(1-5/6.)
    tgrowterminal = np.sqrt(2/5) * get_c_s(sim.T_base) / sim.g / u.Myr.to('s') 


    tgrow_mix = sim.chi / 15e5 * sim.r_cloud_inserted * sim.code_length_cgs
    print('This is chi:', sim.chi)
    tgrow_turb = sim.chi * np.sqrt(get_t_cool_cgs(sim.cloud_rho, sim.T_cloud, sim.mbar) * Lambda_units  * sim.r_cloud_inserted * sim.code_length_cgs / (2/5 * cs* 1e5))

    tcc = (
        sim.r_cloud_inserted * sim.code_length_cgs * sim.chi**0.5 /
        np.maximum(v * code_length / code_time, 1e-10)
    )

    return t_myr, v_kms, tgrow_infall, tgrow_mix, tgrow_turb, tcc, tgrowterminal


# =========================
# --- MAIN ---
# =========================

if __name__ == "__main__":

    args = parse_args()
    plt.style.use('custom_plot')

    fig, (ax_mass, ax_vel, ax_tgrow) = plt.subplots(
        3, 1, figsize=(12, 10), sharex=True
    )

    run_paths, saveFile = get_run_paths(args)
    if not run_paths:
        raise SystemExit("No simulation paths found.")
    #run_paths = []
    #run_paths.append('/viper/ptmp/ferhi/StratDisk/noturb/r100')

    tgrow_fits = {}

    for j, run in enumerate(run_paths):

        print(f"\n--- {run} ---")

        try:
            input_file = os.path.join(run, 'strat.in')
            has_gravity = os.path.exists(input_file)
            if not has_gravity:
                # no-gravity turbulent box: reuse the setup of the matched stratified run (first path)
                input_file = os.path.join(run_paths[0], 'strat.in')
            sim = StratifiedBox(input_file, dir=run)

            code_time = sim.code_time_cgs
            code_length = sim.code_length_cgs

            t, m = mass_evolution(run)
            _, v = vel_evolution(run)

            if 'noturb' in run:
                Lambda_units = 1
            else:
                Lambda_units = 0.1
            #Lambda_units = float(sim.reader.get('cooling', 'lambda_units_cgs'))

        except Exception as e:
            print(f"Skipping {run}: {e}")
            continue

        # --- align time to blob injection ---
        injection_time, injection_source = blob_injection_time(run, sim)
        idx0 = first_index_at_or_after(t, injection_time)
        print(
            f"Aligning {os.path.basename(run)} to blob injection time "
            f"t={injection_time:.6e} code units ({injection_source}); idx={idx0}, snapshot={injection_time/float(sim.reader.get('parthenon/output2', 'dt'))}"
        )
        t = t[idx0:] - injection_time
        m = m[idx0:]
        v = v[idx0:]

        positive_cold_mass = np.isfinite(m)
        t = t[positive_cold_mass]
        m = m[positive_cold_mass]
        v = v[positive_cold_mass]
        if len(t) < 2:
            print(f"Skipping {run}: fewer than two positive cold-gas mass samples")
            continue
        m = m - m[0]

        # --- fit growth only up to log(m/m0) = 2 ---
        m_fit_max = 2.0
        above = np.nonzero(m >= m_fit_max)[0]
        fit = slice(None, above[0] + 1) if len(above) else slice(None)
        slope, intercept = np.polyfit(t[fit], m[fit], 1)
        tgrow_fit = 1 / (slope * np.log(10))
        print(f"Exponential fit up to log(m/m0)={m[fit][-1]:.2f} (t={t[fit][-1]:.1f}): tgrow = {tgrow_fit:.3g} code time")
        if not args.full:
            t, m, v = t[fit], m[fit], v[fit]
        tgrow_fits[os.path.basename(run)] = tgrow_fit

        t_cc =(sim.t_sc * u.s).to(u.Myr)

        try:
            if sim.t_eddy is not None:
                t_eddy = (sim.t_eddy * sim.code_time_cgs * u.s).to(u.Myr)
            else:
                t_eddy = t_cc
        except AttributeError:
            t_eddy = t_cc

        label = os.path.basename(run)

        # --- physics ---
        t_myr, v_kms, tgrow_infall, tgrow_vel, tgrow_turb, tcc, tgrowterminal = \
            compute_tgrow(sim, t, v, m, code_time, code_length, Lambda_units)

        mass_linear = 10**m
        dmdt = np.gradient(mass_linear, t)

        window = int(10)  # choose something reasonable

        kernel = np.ones(window) / window
        dmdt_smooth = np.convolve(dmdt, kernel, mode='same')
        tgrow_series = mass_linear / dmdt_smooth
        tgrow = np.mean(tgrow_series)
        tgrow_analytic_code = (
            (2 / 5)
            * get_c_s(sim.T_base)
            / abs(sim.g)
            / code_time
        )
        mach_inj = measured_injection_mach(run, sim, injection_time)
        tcool_cl = get_t_cool_cgs(sim.cloud_rho, sim.T_cloud, sim.mbar) * sim._get_lambda_units()
        tgrow_mach_code = sim.chi * np.sqrt(
            tcool_cl * sim.r_cloud_inserted * code_length
            / (mach_inj * get_c_s(sim.T_base))
        ) / code_time
        print(f"Measured injection Mach: {mach_inj:.3f}; "
              f"chi (t_cool r_cl / (M c_s,hot))^0.5 = {tgrow_mach_code:.3g} code time")

        # =========================
        # --- PLOTS ---
        # =========================

        mass_line, = ax_mass.plot(t_myr/t_eddy, m, label=label, alpha=0.8)
        ax_mass.plot(t_myr/t_eddy, slope * t + intercept,
                     linestyle='--', color=mass_line.get_color(), alpha=0.8)

        line, = ax_vel.plot(t_myr/t_eddy, v_kms, label=label, alpha=0.8)

        #ax_vel.plot(t_myr, tgrow_infall * sim.g/ 1e5,
        #            linestyle='-.', color=line.get_color(), alpha=0.8)
        #ax_vel.plot(t_myr, mass_linear / dmdt_smooth * u.Myr.to('s') * sim.g / 1e5,
        #            linestyle='--', color=line.get_color(), alpha=0.8)

        if has_gravity:
            ax_vel.axhline(2/5 *get_c_s(sim.T_base) / 1e5,
                        linestyle='-.', color=line.get_color(), alpha=0.8)
            ax_vel.axhline(tgrow * code_time * sim.g / 1e5,
                        linestyle='--', color=line.get_color(), alpha=0.8)

        ax_tgrow.plot(
            t_myr/t_eddy,
            tgrow_series,
            color=line.get_color(),
            alpha=0.8,
            label=label,
        )
        if has_gravity:
            ax_tgrow.axhline(
                tgrow_analytic_code,
                color=line.get_color(),
                linestyle="--",
                alpha=0.8,
                label=(r"$(2/5)c_{s,\rm hot}/|g|$" if j == 0 else None),
            )
        ax_tgrow.axhline(
            tgrow_mach_code,
            color=line.get_color(),
            linestyle=":",
            alpha=0.8,
            label=(r"$\chi\,(t_{\rm cool}\,r_{\rm cl}/\mathcal{M}c_{s,\rm hot})^{1/2}$" if j == 0 else None),
        )
        ax_tgrow.axhline(
            tgrow_fit,
            color=line.get_color(),
            linestyle="-.",
            alpha=0.8,
            label=(r"fit to $\log(m/m_0)\leq 2$" if j == 0 else None),
        )

        # --- marked times (code units after injection), on the same t / t_eddy axis ---
        for t_mark in args.times:
            x_mark = (t_mark * code_time / u.Myr.to('s')) / t_eddy.to_value(u.Myr)
            for ax in (ax_mass, ax_vel, ax_tgrow):
                ax.axvline(x_mark, color='0.4', linestyle=':', lw=1.2)
            ax_mass.annotate(f"t={t_mark:g}", (x_mark, 1), xycoords=('data', 'axes fraction'),
                             xytext=(3, -12), textcoords='offset points', fontsize=9, color='0.3')

        #ax_tgrow.plot(t_myr/t_cc, mass_linear / dmdt_smooth / (tgrow_infall / u.Myr.to('s')),
        #              color=line.get_color(), alpha=0.8, label=label)
        #ax_tgrow.plot(t_myr/t_cc, mass_linear / dmdt_smooth / (tgrow_turb / u.Myr.to('s')),
        #              color=line.get_color(), alpha=0.8, label=label, linestyle='--')
    

        #ax_tgrow.axhline(
        #    tgrow_turb / u.Myr.to('s'),
        #    linestyle='--',
        #    color=line.get_color(),
        #    alpha=0.6,
        #    label=r'$t_{\mathrm{grow}}$' if j == 0 else None
        #)

    # =========================
    # --- FORMAT ---
    # =========================

    ax_mass.set_ylabel(r'$\log(m/m_0)$')
    ax_mass.set_ylim(bottom=-2)
    ax_mass.legend()

    ax_vel.set_ylabel('Velocity (km/s)')
    ax_vel.set_ylim(-1000, 1000)
    ax_vel.set_yscale('symlog')
    ax_vel.legend()

    ax_tgrow.set_xlabel('t / t_eddy')
    ax_tgrow.set_ylabel(r'$m / \dot{m}$ (code units)')
    ax_tgrow.set_yscale('log')
    ax_tgrow.legend()
    #ax_tgrow.set_ylim(0.01, 100)

    print("\ntgrow from exponential fit (code time):")
    for name, value in tgrow_fits.items():
        print(f"  {name}: {value:.3g}")

    plt.tight_layout()

    save_path = f"{figure_dir(__file__)}/{saveFile}_cleaned.png"
    print(f"Saved to: {save_path}")
    plt.savefig(save_path)