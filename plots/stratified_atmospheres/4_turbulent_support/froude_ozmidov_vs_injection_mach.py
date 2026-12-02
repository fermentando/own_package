#!/usr/bin/env python3
"""Cloud-scale and driving-scale Froude numbers versus injection Mach.

Runs: one cloud-size family (--group) of the analysis set, as in hot_scale_height_vs_injection_mach.py.

Left: Fr(r_cl) = u(r_cl) / (N r_cl). Right: Fr_L = u_L / (N L) = (l_O / L)^{2/3}, with
l_O = (eps / N^3)^{1/2}; stratification only acts on the cascade between l_O and L. Both take a
Kolmogorov cascade from the driving scale L = L_x1 / kpeak, u(r) = M c_s (r/L)^{1/3} and
eps = (M c_s)^3 / L, with M the injection Mach and c_s the adiabatic sound speed at T_base, so
Fr(r) = (l_O / r)^{2/3}. The buoyancy frequency includes the entropy gradient of the hot
(T > --hot-cut) gas, N^2 = g (1/H_rho - 1/(gamma H_P)), with H_rho and H_P the fitted density and
pressure scale heights of hot_scale_height_vs_injection_mach_r500.py; N = sqrt((gamma-1)/gamma)
sqrt(g/H_iso) for the initial isothermal atmosphere. Filled markers use N at injection, open
markers N on snapshot 0; boxes too short to measure the turbulent profile (short_box) only get
the snapshot-0 marker. With --n-hiso, N is the isothermal value for every run instead (one marker per
run). Reference lines: Fr = 1, and Fr_L = M (N = c_s/H, L = H); a tick in each run's colour marks
Fr_L = (r_cl/L)^{2/3}, where l_O = r_cl, so a marker above its tick has Fr(r_cl) > 1.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import utils as ut
from adjust_ics import StratifiedBox
from hot_flux_divergence_vs_injection_mach import injection_mach
from hot_scale_height_vs_injection_mach import (GROUPS, fitted_scale_height, hot_profiles, initial_and_injection_snapshots,
                                                load_results, output_path, run_colours, short_box)
from tgrow_by_radius_mach import find_input_file

DEFAULT_CACHE = Path(__file__).resolve().parents[1] / "data" / "froude_ozmidov_cache.json"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--group", choices=GROUPS, default="r500", help="Cloud-size family")
    parser.add_argument("-o", "--output", type=Path, help="Default: figures/<script>_<group>.png")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--hot-cut", type=float, default=5.0e5, help="Hot-phase temperature cut [K]")
    parser.add_argument("--force", action="store_true", help="Ignore the cache")
    parser.add_argument("--n-hiso", action="store_true", help="N from H_iso instead of the fitted scale heights")
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def measure_run(run, hot_cut):
    input_file = find_input_file(run)
    sim = StratifiedBox(str(input_file), dir=str(run))
    initial_snapshot, injection_snapshot, _, injection_time, _ = initial_and_injection_snapshots(run, sim)
    row = {
        "mach": injection_mach(Path(run), input_file, injection_time),
        "gamma": float(sim.gamma), "g_cgs": float(np.abs(sim.g)), "H_input_cm": float(sim.H),
        "cs_cgs": float(sim._get_c_s(sim.T_base)),
        "r_cl_cm": float(sim.r_cloud_inserted * sim.code_length_cgs),
        "L_drive_cm": float((float(sim.reader.get("parthenon/mesh", "x1max")) - float(sim.reader.get("parthenon/mesh", "x1min")))
                            * sim.code_length_cgs / float(sim.reader.get("problem/turbulence", "kpeak"))),
        "injection_snapshot": injection_snapshot.name,
    }
    for name, snapshot in (("initial", initial_snapshot), ("injection", injection_snapshot)):
        x2, rho, pressure = hot_profiles(snapshot, sim, hot_cut)
        row[f"H_rho_{name}_cm"] = float(fitted_scale_height(x2, rho, sim))
        row[f"H_P_{name}_cm"] = float(fitted_scale_height(x2, pressure, sim))
    return row


def buoyancy_frequency(row, name):
    n_squared = row["g_cgs"] * (1.0 / row[f"H_rho_{name}_cm"] - 1.0 / (row["gamma"] * row[f"H_P_{name}_cm"]))
    return np.sqrt(n_squared) if n_squared > 0 else np.nan


def isothermal_buoyancy_frequency(row):
    return np.sqrt((row["gamma"] - 1.0) / row["gamma"] * row["g_cgs"] * row["gamma"] / row["H_input_cm"])


def cloud_velocity_and_dissipation(row):
    u_drive = row["mach"] * row["cs_cgs"]
    return u_drive * (row["r_cl_cm"] / row["L_drive_cm"]) ** (1.0 / 3.0), u_drive**3 / row["L_drive_cm"]


def cloud_froude_and_ozmidov(row, n):
    u_cloud, epsilon = cloud_velocity_and_dissipation(row)
    return u_cloud / (n * row["r_cl_cm"]), np.sqrt(epsilon / n**3)


def driving_froude(row, n):
    return row["mach"] * row["cs_cgs"] / (n * row["L_drive_cm"])


def main():
    args = parse_args()
    try:
        plt.style.use("custom_plot")
    except OSError:
        pass
    results = load_results(args, measure_run)

    fig, (ax_froude, ax_drive) = plt.subplots(1, 2, figsize=(12, 5), sharex=True, constrained_layout=True)
    ordered = [item for item in sorted(results.items(), key=lambda item: item[1]["mach"]) if item[1]["mach"] > 0]
    for colour, (run, row) in zip(run_colours(len(ordered)), ordered):
        label = "/".join(Path(run).parts[-2:])
        h_iso = row["H_input_cm"] / row["gamma"]
        values, ozmidov, n_values = {}, {}, {}
        for name in ("initial", "injection"):
            n_values[name] = isothermal_buoyancy_frequency(row) if args.n_hiso else buoyancy_frequency(row, name)
            froude, ozmidov[name] = cloud_froude_and_ozmidov(row, n_values[name])
            values[name] = (froude, driving_froude(row, n_values[name]))
        cloud_tick = (row["r_cl_cm"] / row["L_drive_cm"]) ** (2.0 / 3.0)
        short = short_box(row)
        u_cloud, epsilon = cloud_velocity_and_dissipation(row)
        if args.n_hiso:
            for ax, column in ((ax_froude, 0), (ax_drive, 1)):
                ax.scatter(row["mach"], values["initial"][column], color=colour, edgecolor="black", lw=0.6, s=55,
                           zorder=4, label=label)
            ax_drive.scatter(row["mach"], cloud_tick, color=colour, marker="_", s=150, lw=2, zorder=3)
            print(f"{label}: M_inj={row['mach']:.3g}, r_cl/H_iso={row['r_cl_cm'] / h_iso:.3g}, "
                  f"L/H_iso={row['L_drive_cm'] / h_iso:.3g}, u(r_cl)={u_cloud / 1e5:.3g} km/s "
                  f"= {u_cloud / row['cs_cgs']:.3g} c_s, eps={epsilon:.3g} erg/g/s, "
                  f"N_iso H_iso/c_s={n_values['initial'] * h_iso / row['cs_cgs']:.3g}, "
                  f"Fr(r_cl)={values['initial'][0]:.3g}, Fr_L={values['initial'][1]:.3g}, "
                  f"l_O/L={ozmidov['initial'] / row['L_drive_cm']:.3g}, l_O/H_iso={ozmidov['initial'] / h_iso:.3g}")
            continue
        for ax, column in ((ax_froude, 0), (ax_drive, 1)):
            initial, injection = values["initial"][column], values["injection"][column]
            ax.scatter(row["mach"], initial, facecolor="none", edgecolor=colour, s=45, zorder=3,
                       label=label + r" ($N$ at $t=0$ only)" if short else None)
            if not short:
                ax.plot([row["mach"]] * 2, [initial, injection], color=colour, lw=1, alpha=0.5)
                ax.scatter(row["mach"], injection, color=colour, edgecolor="black", lw=0.6, s=55, zorder=4, label=label)
        ax_drive.scatter(row["mach"], cloud_tick, color=colour, marker="_", s=150, lw=2, zorder=3)
        print(f"{label}: M_inj={row['mach']:.3g}, L/H_iso={row['L_drive_cm'] / h_iso:.3g}, "
              f"N(t=0) H_iso/c_s={buoyancy_frequency(row, 'initial') * h_iso / row['cs_cgs']:.3g}, "
              f"N(inj) H_iso/c_s={buoyancy_frequency(row, 'injection') * h_iso / row['cs_cgs']:.3g}, "
              f"Fr(r_cl): t=0 {values['initial'][0]:.3g}, inj {values['injection'][0]:.3g}; "
              f"Fr_L: t=0 {values['initial'][1]:.3g}, inj {values['injection'][1]:.3g}; "
              f"l_O/L: t=0 {ozmidov['initial'] / row['L_drive_cm']:.3g}, inj {ozmidov['injection'] / row['L_drive_cm']:.3g}")

    rows = list(results.values())
    machs = [row["mach"] for row in rows if row["mach"] > 0]
    mach_grid = np.geomspace(0.7 * min(machs), 1.3 * max(machs), 100)
    ax_froude.axhline(1.0, color="grey", lw=1, ls="--", label=r"${\rm Fr}=1$")
    if not args.n_hiso:
        ax_froude.scatter([], [], facecolor="none", edgecolor="grey", label=r"$N$ at snapshot 0")
    ax_froude.set_ylabel(r"${\rm Fr}(r_{\rm cl}) = u(r_{\rm cl}) / (N r_{\rm cl})$")
    ax_drive.axhline(1.0, color="grey", lw=1, ls="--", label=r"${\rm Fr}_L=1$")
    ax_drive.plot(mach_grid, mach_grid, color="black", lw=1.2, ls=":", label=r"$\mathcal{M}$")
    ax_drive.scatter([], [], color="grey", marker="_", s=150, lw=2,
                     label=r"$(r_{\rm cl}/L)^{2/3}$ ($\ell_O = r_{\rm cl}$)")
    ax_drive.set_ylabel(r"${\rm Fr}_L = u_L / (N L) = (\ell_O / L)^{2/3}$")
    for ax in (ax_froude, ax_drive):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$\mathcal{M}$ at injection")
        ax.grid(alpha=0.22, which="both")
    ax_froude.set_xlim(mach_grid[0], mach_grid[-1])
    ax_froude.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    ax_drive.legend(fontsize=8, handles=ax_drive.get_legend_handles_labels()[0][-3:])
    output = output_path(args, __file__)
    if args.n_hiso and args.output is None:
        output = output.with_name(output.stem + "_Niso" + output.suffix)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    print(f"Saved to: {output}")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
