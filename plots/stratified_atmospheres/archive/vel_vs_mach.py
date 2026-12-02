import argparse
import os
import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import astropy.units as u

from stratified_box import StratifiedBox
from turbulent_box import TurbulentBox
from cooling import get_c_s


DEFAULT_PATHS = "/viper/ptmp/ferhi/InfallTurbulent/mach_dependence.txt"


# -------------------------------
# Utilities
# -------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot mean velocity versus Mach for runs in a path list."
    )
    parser.add_argument(
        "paths_file", nargs="?", default=DEFAULT_PATHS,
        help=f"Run list; blank and commented lines are ignored (default: {DEFAULT_PATHS})",
    )
    parser.add_argument(
        "-o", "--output", default="mean_velocity_vs_mach.png",
        help="Output figure (default: mean_velocity_vs_mach.png)",
    )
    parser.add_argument("--show", action="store_true", help="Display the figure")
    return parser.parse_args()


def read_paths(filename):
    with open(filename) as handle:
        return [
            line.strip()
            for line in handle
            if line.strip() and not line.lstrip().startswith("#")
        ]


def read_hst(run):
    data = np.loadtxt(os.path.join(run, "out/parthenon.out1.hst"))
    data = np.where(data == 0, 1e-22, data)
    return data


def vel_evolution(run):
    data = read_hst(run)
    t = data[:, 0]
    vel = data[:, 13] / data[:, 10]  # momentum / mass
    return t, vel


def extract_r_value(path):
    parts = os.path.normpath(path).split(os.sep)
    radius_part = next(
        (part for part in reversed(parts) if re.fullmatch(r"r[\d.]+(?:_.+)?", part)),
        None,
    )
    m = re.match(r"r([\d.]+)", radius_part) if radius_part else None
    return float(m.group(1)) if m else None


def radius_category(radius):
    return "r5000" if np.isclose(radius, 5000.0) else "other"


def get_mach_at_time(run_dir, target_teddy=1.2):
    data = read_hst(run_dir)

    try:
        run = StratifiedBox(os.path.join(run_dir, "strat.in"), run_dir)
        T0 = float(run.reader.get("problem/stratified_box", "T_base"))
    except:
        run = TurbulentBox(os.path.join(run_dir, "turbulence.in"), run_dir)
        rho0 = float(run.reader.get("problem/turbulence", "rho0")) * run.code_mass_cgs / run.code_length_cgs**3
        p0 = float(run.reader.get("problem/turbulence", "p0")) * run.code_mass_cgs / run.code_length_cgs / run.code_time_cgs**2
        T0 = p0 / (rho0 * run.kb / run.mbar)

    mach_drive = float(run.reader.get("problem/turbulence", "Mach_drive"))

    Lxmin = float(run.reader.get("parthenon/mesh", "x1min"))
    Lxmax = float(run.reader.get("parthenon/mesh", "x1max"))
    L_drive = Lxmax - Lxmin

    cs = get_c_s(T0)
    v_turb = cs * mach_drive / (run.code_length_cgs / run.code_time_cgs)
    t_eddy = L_drive / v_turb

    t_norm = data[:, 0] / t_eddy
    idx = np.argmin(np.abs(t_norm - target_teddy))

    mach = data[idx, -1] / (
        (Lxmax - Lxmin)
        * (float(run.reader.get("parthenon/mesh", "x2max")) - float(run.reader.get("parthenon/mesh", "x2min")))
        * (float(run.reader.get("parthenon/mesh", "x3max")) - float(run.reader.get("parthenon/mesh", "x3min")))
    )

    return mach, t_eddy


# -------------------------------
# Main
# -------------------------------
if __name__ == "__main__":

    args = parse_args()
    run_paths = read_paths(args.paths_file)

    mach_list = []
    vavg_list = []
    verr_list = []
    r_list = []

    for run in run_paths:

        r_cloud = extract_r_value(run)
        if r_cloud is None:
            continue

        try:
            mach, t_eddy = get_mach_at_time(run, target_teddy=1.2)
            sim = StratifiedBox(os.path.join(run, "strat.in"), dir=run)

            code_time = sim.code_time_cgs
            code_length = sim.code_length_cgs

            t, v = vel_evolution(run)

            # physical units
            t_myr = t * code_time / u.Myr.to("s")
            v_kms = v * code_length / code_time / 1e5

            # remove initial artifact
            mask = np.abs(v_kms - 1.0) > 0.1
            t_myr = t_myr[mask]
            v_kms = v_kms[mask]

            t_myr -= t_myr[0]

            # restrict to target eddy time
            t_target = 1.2 * t_eddy * code_time / u.Myr.to("s")
            sel = t_myr <= t_target

            t_sel = t_myr[sel]
            v_sel = v_kms[sel]

            # time-weighted average velocity
            v_avg = np.trapz(v_sel, t_sel) / (t_sel[-1] - t_sel[0])

            # uncertainty from velocity dispersion
            v_err = np.std(v_sel)

            mach_list.append(mach)
            vavg_list.append(v_avg)
            verr_list.append(v_err)
            r_list.append(r_cloud)

            print(f"{run}: Mach={mach:.3f}, <v>={v_avg:.2f} ± {v_err:.2f} km/s")

        except Exception as e:
            print(f"Error extracting evolution for run {run}: {e}")


    # -------------------------------
    # Plot
    # -------------------------------
    from matplotlib.colors import LogNorm

    mach_array = np.array(mach_list)
    vavg_array = np.array(vavg_list) 
    verr_array = np.array(verr_list)
    r_array = np.array(r_list)

    cmap = plt.cm.viridis

    plt.figure(figsize=(7, 5))

    if not len(r_array):
        raise SystemExit("No runs could be analyzed.")

    norm = LogNorm(vmin=max(0.1, np.min(r_array)), vmax=np.max(r_array))
    category_styles = {
        "other": ("o", r"$r_{\rm cloud}<5000\ {\rm pc}$"),
        "r5000": ("^", r"$r_{\rm cloud}=5000\ {\rm pc}$"),
    }
    categories = np.array([radius_category(radius) for radius in r_array])
    sc = None
    for category, (marker, _) in category_styles.items():
        selected = categories == category
        if not np.any(selected):
            continue
        sc = plt.scatter(
            mach_array[selected], vavg_array[selected], c=r_array[selected],
            cmap=cmap, norm=norm, marker=marker,
            s=85 if category == "r5000" else 70,
            edgecolor="k", zorder=3,
        )
        plt.errorbar(
            mach_array[selected], vavg_array[selected], yerr=verr_array[selected],
            fmt="none", ecolor="k", alpha=0.6, zorder=2,
        )

    cbar = plt.colorbar(sc)
    cbar.set_label(r"$r_{\rm cloud}$ [pc]")
    legend_handles = [
        Line2D(
            [], [], marker=marker, linestyle="none", color="k",
            markerfacecolor="0.7", markersize=8, label=label,
        )
        for category, (marker, label) in category_styles.items()
        if np.any(categories == category)
    ]
    plt.legend(handles=legend_handles)

    plt.xlabel(r"Mach number")
    plt.ylabel(r"$\langle v \rangle$ [km s$^{-1}$]")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.output, dpi=300)
    if args.show:
        plt.show()
