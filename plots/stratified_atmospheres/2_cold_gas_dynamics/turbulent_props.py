import os
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import glob
import argparse
import numpy as np
from utils import *
import utils as ut
from adjust_ics import *
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import astropy.units as u
import yt
from cooling import get_t_cool_cgs, get_t_cool_n


DEFAULT_RUN_ROOT = "/viper/ptmp/ferhi/TurbulentBox/oldruns/gravity/old_runs"
DEFAULT_DISCOVERY_DEPTH = 2


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot turbulent-box mass and velocity evolution."
    )
    parser.add_argument(
        "root",
        nargs="?",
        default=DEFAULT_RUN_ROOT,
        help="Root directory containing turbulence runs, a paths .txt file, or 'single' to use get_working_dirs().",
    )
    parser.add_argument(
        "--paths-file",
        help="Text file with one turbulence run directory per line.",
    )
    parser.add_argument(
        "--output",
        help="Output figure path. Defaults to ~/Figures/StratifiedAtmospheres/2_cold_gas_dynamics/<save-name>_mass_vel_evolution.png.",
    )
    parser.add_argument(
        "--list-runs",
        action="store_true",
        help="Print discovered run directories and exit without plotting.",
    )
    return parser.parse_args()


def read_paths_file(paths_file):
    with open(paths_file) as handle:
        return [
            line.strip()
            for line in handle
            if line.strip() and not line.lstrip().startswith("#")
        ]


def is_turbulence_run(path):
    return (
        os.path.isfile(os.path.join(path, "turbulence.in"))
        and os.path.isfile(os.path.join(path, "out", "parthenon.out1.hst"))
    )


def discover_run_paths(root, max_depth=DEFAULT_DISCOVERY_DEPTH):
    root = os.path.abspath(root)
    patterns = [root]
    for depth in range(1, max_depth + 1):
        patterns.append(os.path.join(root, *("*" for _ in range(depth))))

    run_paths = []
    seen = set()
    for pattern in patterns:
        for path in glob.glob(pattern):
            if path in seen or not os.path.isdir(path) or not is_turbulence_run(path):
                continue
            seen.add(path)
            run_paths.append(path)
    return sorted(run_paths)


def get_run_paths(args):
    if args.paths_file:
        run_paths = read_paths_file(args.paths_file)
        save_file = os.path.splitext(os.path.basename(args.paths_file))[0]
        return run_paths, save_file

    if args.root == "single":
        run_paths, save_file = get_working_dirs()
        return list(run_paths), save_file

    if os.path.isfile(args.root):
        run_paths = read_paths_file(args.root)
        save_file = os.path.splitext(os.path.basename(args.root))[0]
        return run_paths, save_file

    run_paths = discover_run_paths(args.root)
    save_file = os.path.basename(os.path.normpath(args.root)) or "turbulent_props"
    return run_paths, save_file


def read_hst(run): 
    data = np.loadtxt(os.path.join(run, 'out/parthenon.out1.hst'))
    data = np.where(data == 0, 1e-22, data)
    return data

def mass_evolution(run, gout=False):
    data = read_hst(run)
    mass_ind = 10
    norm_mass = np.log10(data[:, mass_ind] / data[0, mass_ind])
    timeseries = data[:, 0]
    
    wgout = np.zeros_like(timeseries)
    cgout = np.zeros_like(timeseries)
    total = norm_mass
    
    if gout: 
        wgout = np.log10(data[:, -2] / data[0, mass_ind]) 
        cgout = np.log10(data[:, -3] / data[0, mass_ind])
        total = np.log10((data[:, mass_ind] + data[:, -2] + data[:, -3]) / data[0, mass_ind])
    return timeseries, norm_mass, cgout, wgout, total

def yt_coldgs(run, output_dir=None):
        ds = yt.load(os.path.join(run))
        temp = ds.all_data()[('gas', 'temperature')] 
        mass = ds.all_data()[('gas', 'mass')]
        coldg = np.sum(mass[temp <= 2e4])
        ts = ds.current_time
        
        return ts, coldg

def vel_evolution(run):
    data = read_hst(run)
    mass_ind = 10
    vx_ind = 12
    vy_ind = 13
    vz_ind = 14
    timeseries = data[:, 0]
    vx = data[:, vx_ind] / data[:, mass_ind]
    vy = -(data[:, vy_ind] / data[:, mass_ind])
    vz = data[:, vz_ind] / data[:, mass_ind]
    velocity_turb = np.sqrt(1.5 * (vx**2 + vz**2))
    return timeseries, velocity_turb, vy


def first_mass_growth_index(norm_mass):
    finite = np.where(np.isfinite(norm_mass))[0]
    if len(finite) == 0:
        return 0

    growing = np.where((np.isfinite(norm_mass)) & (10**norm_mass > 1.0))[0]
    if len(growing) > 0:
        return int(growing[0])

    return int(finite[0])


def linear_norm(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return plt.Normalize(0.0, 1.0)
    vmin = float(np.min(finite))
    vmax = float(np.max(finite))
    if np.isclose(vmin, vmax):
        pad = 0.5 if np.isclose(vmin, 0.0) else 0.05 * abs(vmin)
        return plt.Normalize(vmin - pad, vmax + pad)
    return plt.Normalize(vmin, vmax)


def positive_log_norm(values, name):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values) & (values > 0)]
    if len(finite) == 0:
        raise SystemExit(f"No positive finite {name} values found for color mapping.")
    vmin = float(np.min(finite))
    vmax = float(np.max(finite))
    if np.isclose(vmin, vmax):
        vmin *= 0.5
        vmax *= 2.0
    return LogNorm(vmin=vmin, vmax=vmax)


def sound_crossing_time(sim):
    p0 = (
        float(sim.reader.get("problem/turbulence", "p0"))
        * sim.code_mass_cgs
        / sim.code_length_cgs
        / sim.code_time_cgs**2
    )
    rho0 = (
        float(sim.reader.get("problem/turbulence", "rho0"))
        * sim.code_mass_cgs
        / sim.code_length_cgs**3
    )
    T0 = p0 / (rho0 * ut.constants.kb / sim.mbar)
    return sim.r_cloud_inserted * sim.code_length_cgs / sim._get_c_s(T0)


def tcoolmix_over_tcc(sim):
    lambda_units = sim._get_lambda_units()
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

if __name__ == "__main__":
    plt.style.use('custom_plot')
    plot_yt = False
    plot_hst = True



    

    args = parse_args()
    run_paths, saveFile = get_run_paths(args)

    if args.list_runs:
        for run in run_paths:
            print(run)
        raise SystemExit

    if not run_paths:
        raise SystemExit("No turbulence runs found.")

    print(f"Reading {len(run_paths)} turbulence runs.")

    if plot_hst:
            # Two subplots: mass evolution (top), velocity (bottom)
        fig, axes = plt.subplots(
            3, 2, figsize=(12, 9), sharex=True, constrained_layout=True
        )
        ax_mass, ax_mass_tcool = axes[0]
        ax_vel, ax_vel_tcool = axes[1]
        ax_infall, ax_infall_tcool = axes[2]
        results = []
        for j, run in enumerate(run_paths):
            sim = TurbulentBox(os.path.join(run, 'turbulence.in'), dir=run)
            code_time_cgs = float(sim.reader.get('units', 'code_time_cgs'))
            code_length_cgs = float(sim.reader.get('units', 'code_length_cgs'))

            try:
                times, norm_mass, cgout, wgout, total = mass_evolution(run, gout=True)
                tvs, vel, infall_vel = vel_evolution(run)
            except Exception as e:
                print(f"Skipping {run}: {e}")
                continue

            idx0 = first_mass_growth_index(norm_mass)
            t_sc = (sound_crossing_time(sim) * u.s).to(u.Myr)
            timeseries = (times[idx0:] - times[idx0])
            norm_mass = norm_mass[idx0:] - norm_mass[idx0]
            vel = vel[idx0:]
            infall_vel = infall_vel[idx0:]

            constr_length = len(timeseries)
            vel = vel[:constr_length]
            infall_vel = infall_vel[:constr_length]
            cgout = cgout[:constr_length]
            wgout = wgout[:constr_length]
            total = total[:constr_length]
            norm_mass = norm_mass[:constr_length]

            x = timeseries * code_time_cgs / u.Myr.to('s') / t_sc
            mach = float(sim.reader.get('problem/turbulence', 'Mach_drive'))
            tcoolmix_tcc = tcoolmix_over_tcc(sim)
            if tcoolmix_tcc > 10:
                print(f"Skipping {run}: tcoolmix/tcc={tcoolmix_tcc:.3e} > 10")
                continue
            results.append(
                {
                    "run": run,
                    "x": x,
                    "mass": norm_mass,
                    "velocity": vel * code_length_cgs / code_time_cgs / 1e5,
                    "infall_velocity": infall_vel * code_length_cgs / code_time_cgs / 1e5,
                    "mach": mach,
                    "tcoolmix_tcc": tcoolmix_tcc,
                }
            )

        if not results:
            raise SystemExit("No valid turbulence runs to plot.")

        mach_values = np.array([result["mach"] for result in results])
        tcoolmix_tcc_values = np.array([result["tcoolmix_tcc"] for result in results])
        mach_cmap = plt.get_cmap("viridis")
        tcool_cmap = plt.get_cmap("plasma")
        mach_norm = linear_norm(mach_values)
        tcool_norm = positive_log_norm(tcoolmix_tcc_values, "tcoolmix/tcc")

        for result in results:
            mach_color = mach_cmap(mach_norm(result["mach"]))
            tcool_color = tcool_cmap(tcool_norm(result["tcoolmix_tcc"]))
            ax_mass.plot(result["x"], result["mass"], color=mach_color, alpha=0.85)
            ax_vel.plot(result["x"], result["velocity"], color=mach_color, alpha=0.85)
            ax_infall.plot(result["x"], result["infall_velocity"], color=mach_color, alpha=0.85)
            ax_mass_tcool.plot(result["x"], result["mass"], color=tcool_color, alpha=0.85)
            ax_vel_tcool.plot(result["x"], result["velocity"], color=tcool_color, alpha=0.85)
            ax_infall_tcool.plot(result["x"], result["infall_velocity"], color=tcool_color, alpha=0.85)

        mach_sm = plt.cm.ScalarMappable(norm=mach_norm, cmap=mach_cmap)
        mach_sm.set_array([])
        mach_cbar = fig.colorbar(mach_sm, ax=[ax_mass, ax_vel, ax_infall], pad=0.02)
        mach_cbar.set_label(r"$\mathcal{M}$")

        tcool_sm = plt.cm.ScalarMappable(norm=tcool_norm, cmap=tcool_cmap)
        tcool_sm.set_array([])
        tcool_cbar = fig.colorbar(tcool_sm, ax=[ax_mass_tcool, ax_vel_tcool, ax_infall_tcool], pad=0.02)
        tcool_cbar.set_label(r"$t_{\rm cool,mix}/t_{\rm cc}$")

        ax_mass.set_title(r"Colored by $\mathcal{M}$")
        ax_mass_tcool.set_title(r"Colored by $t_{\rm cool,mix}/t_{\rm cc}$")

        for axis in (ax_mass, ax_mass_tcool):
            axis.set_ylabel(r'$\log(m/m_0)$')
            axis.set_ylim(bottom=-2, top=2)
            axis.set_xlim(left=0, right=50)

        for axis in (ax_vel, ax_vel_tcool):
            axis.set_ylabel(r'$\sqrt{3(v_x^2+v_z^2)/2}$ [km s$^{-1}$]')
            axis.set_xlim(left=0)

        for axis in (ax_infall, ax_infall_tcool):
            axis.set_xlabel(r'$t/t_{\rm sc}$')
            axis.set_ylabel(r'$-v_y$ [km s$^{-1}$]')
            axis.set_xlim(left=0)


            #if "fv01_narrow" in run:
    if plot_yt:
        for j, pathrun in enumerate(run_paths):
            runs = glob.glob(os.path.join(pathrun, 'out/parthenon.prim.[0-9]*.phdf'))[6:]
            print(len(runs))
            initial_mass = None
            for run in runs:
                ts, coldg = yt_coldgs(run)
            #ts, coldg = run_parallel(runs, func=yt_coldgs_hdf, num_workers=N_procs, output_dir=None)
                label = None
                if (initial_mass == None) and (coldg > 0): initial_mass = coldg
                label = run.split('/')[-1] + (' Hst' if 'Hst' in run else '')
                plt.scatter(ts, np.log10(coldg/initial_mass), label=label, color='blue')
                print(f"Cold gas mass: {np.log10(coldg/initial_mass)}")


    if not plot_hst:
        plt.tight_layout()
    save_path = args.output or f"{figure_dir(__file__)}/{saveFile}_mass_vel_evolution.png"
    print(f"Saved to: {save_path}")
    plt.savefig(save_path)
    

