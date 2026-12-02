"""Plot cold-gas infall velocity evolution, colored by injection Mach number."""

import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import os

import astropy.units as u
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import seaborn as sns

from mass_mdot_by_injection_mach import (
    blob_injection_time,
    first_index_at_or_after,
    linear_norm,
    load_sim,
    mach_at_injection,
    read_hst,
    read_paths,
)


DEFAULT_PATHS = "/viper/ptmp/ferhi/InfallTurbulent/mach_dependence.txt"
DEFAULT_OUTPUT = str(figure_dir(__file__) / "mach_dependence_infall_velocity_evolution_all.png")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Plot the mass-weighted cold-gas infall velocity for uncommented "
            "runs in a paths file, with line color indicating injection Mach."
        )
    )
    parser.add_argument(
        "paths_file",
        nargs="?",
        default=DEFAULT_PATHS,
        help=f"Run-list file (default: {DEFAULT_PATHS})",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"Output figure (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--time-unit",
        choices=("tcc", "myr"),
        default="tcc",
        help="Horizontal-axis unit (default: tcc, shown as t/t_sc)",
    )
    return parser.parse_args()


def load_infall_velocity(run, time_unit):
    sim = load_sim(run)
    data = read_hst(run)
    injection_time, injection_source = blob_injection_time(run, sim)
    idx0 = first_index_at_or_after(data[:, 0], injection_time)

    mass = data[idx0:, 10]
    if len(mass) < 2:
        raise ValueError("Need at least two HST samples after injection")

    code_velocity_kms = sim.code_length_cgs / sim.code_time_cgs / 1.0e5
    infall_velocity = -(data[idx0:, 13] / mass) * code_velocity_kms

    time_code = data[idx0:, 0] - injection_time
    time_myr = time_code * sim.code_time_cgs / u.Myr.to("s")
    if time_unit == "tcc":
        t_sc = sim._get_c_s(sim.T_base) / sim.g
        x = time_myr / ((t_sc * u.s).to(u.Myr).value)
    else:
        x = time_myr

    return {
        "run": run,
        "x": x,
        "velocity": infall_velocity,
        "mach": mach_at_injection(data, sim, injection_time),
        "injection_time": injection_time,
        "injection_source": injection_source,
    }


def main():
    args = parse_args()
    paths = read_paths(args.paths_file)
    if not paths:
        raise SystemExit(f"No uncommented simulation paths in {args.paths_file}")

    try:
        plt.style.use("custom_plot")
    except OSError:
        pass

    plt.rcParams["font.serif"] = ["DejaVu Serif"]
    plt.rcParams["text.usetex"] = False
    plt.rcParams["axes.grid"] = False
    plt.rcParams["savefig.transparent"] = True
    plt.rcParams["figure.facecolor"] = "none"
    plt.rcParams["axes.facecolor"] = "none"

    results = []
    for run in paths:
        try:
            result = load_infall_velocity(run, args.time_unit)
            results.append(result)
            print(
                f"{run}: Mach={result['mach']:.4g}, "
                f"injection={result['injection_time']:.6e} "
                f"({result['injection_source']})"
            )
        except Exception as exc:
            print(f"Skipping {run}: {exc}")

    if not results:
        raise SystemExit("No valid runs to plot")

    mach_values = np.asarray([result["mach"] for result in results])
    norm = linear_norm(np.asarray([0,1.6]))
    seaborn_cmap = sns.color_palette("rocket_r", as_cmap=True)
    cmap = LinearSegmentedColormap.from_list(
        "rocket_r_dark_mode", seaborn_cmap(np.linspace(0.02, 0.50, 256))
    )

    fig, ax = plt.subplots(figsize=(7.2, 5.2), constrained_layout=True)
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    for result in sorted(results, key=lambda item: item["mach"]):
        ax.plot(
            result["x"],
            result["velocity"],
            color=cmap(norm(result["mach"])),
            linewidth=2.0,
            alpha=0.95,
        )

    ax.axhline(0, color="white", linewidth=0.8, alpha=0.6)
    ax.set_xlabel(r"$t/t_{\rm sc}$" if args.time_unit == "tcc" else "Time (Myr)")
    ax.set_ylabel(r"$\left<v_{\rm infall}\right>$ [km s$^{-1}$]")
    ax.set_yscale("log")
    ax.set_ylim(bottom=0.1)
    ax.set_xlim(right=9)
    ax.tick_params(axis="both", which="both", colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    for spine in ax.spines.values():
        spine.set_color("white")
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.02)
    colorbar.set_label(r"$\mathcal{M}_{\rm inj}$")
    colorbar.ax.tick_params(which="both", colors="white")
    colorbar.ax.yaxis.label.set_color("white")
    colorbar.outline.set_edgecolor("white")

    output_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(args.output, dpi=300, transparent=True)
    plt.close(fig)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
