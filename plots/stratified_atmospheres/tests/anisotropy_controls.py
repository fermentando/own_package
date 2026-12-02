#!/usr/bin/env python3
"""Controls for the T1 velocity anisotropy (test T2 of ANISOTROPY_TESTS.md).

Runs: the T1 set (velocity_anisotropy_vs_ozmidov.py) and the unstratified, periodic, cubic control
TurbulentBox/m0.8_r500_t1e4_cube (no gravity, same L_x, kpeak, mode set and seed as m0.8/r500).

1. Unstratified baseline: A_0 = 2 sigma_2^2 / (sigma_1^2 + sigma_3^2) of the control, measured as in T1
   (last --n-snap snapshots before injection, hot gas, row means removed).
2. Forcing: A_acc measured against the prediction from the input mode set. FMFT projects every mode
   perpendicular to k_code = k_int L_i / L_min (few_modes_ft.cpp), while the mode's physical wavevector
   is k_phys = k_int L_min / L_i (units of 2 pi / L_min). With a random polarisation in the plane
   perpendicular to k_code, <a_i^2> ~ sum_m w_m (1 - khat_code,i^2), w_m the FMFT power weight. The
   compressive fraction of the forcing, <(div a)^2> / (<(div a)^2> + <|curl a|^2>), is measured with
   central differences inside each meshblock (rows inside the driving window only) and predicted as
   sum w k_phys^2 sin^2(k_phys, k_code) / 2 / sum w k_phys^2; it is 0 for a cubic box.
3. Box limits: L = L_x / kpeak against L_y, the driving window (window_xmax - window_xmin) L_y and H_iso.

Left: T1 A vs l_O/L with the control's A_0. Middle: measured vs predicted A_acc. Right: measured vs
predicted compressive fraction of the forcing.
"""

import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import json
import re
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

import utils as ut
from adjust_ics import StratifiedBox
from turbulent_box import TurbulentBox
from froude_ozmidov_vs_injection_mach import (DEFAULT_CACHE as FROUDE_CACHE, cloud_froude_and_ozmidov,
                                              isothermal_buoyancy_frequency)
from hot_flux_divergence_vs_injection_mach import snapshot_number, snapshot_time_code
from hot_scale_height_vs_injection_mach import GROUPS, analysis_runs  # noqa: E402
FIGURES_DIR = figure_dir(__file__)
from ozmidov_over_L_vs_injection_mach import MARKERS
from tgrow_by_radius_mach import find_input_file
from velocity_anisotropy_vs_ozmidov import DATA_DIR, load_cache, measure_snapshots, pre_injection_snapshots

# StratifiedBox / TurbulentBox rewrite their input when loaded; analysis must never change a run's inputs.
ut.AthenaPKInputFileReader.save = lambda self: None

CONTROL_RUN = Path("/viper/ptmp/ferhi/TurbulentBox/m0.8_r500_t1e4_cube")
MATCHED_RUN = "m0.8/r500"  # stratified run the control is matched to


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--output", type=Path, help="Default: figures/<script>.png")
    parser.add_argument("--cache", type=Path, default=DATA_DIR / "anisotropy_controls.json")
    parser.add_argument("--t1-cache", type=Path, help="Default: data/velocity_anisotropy_n<n-snap>.json")
    parser.add_argument("--hot-cut", type=float, default=5.0e5, help="Hot-phase temperature cut [K]")
    parser.add_argument("--n-snap", type=int, default=5, help="Snapshots at or before injection to average")
    parser.add_argument("--force", action="store_true", help="Ignore the controls cache")
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def mesh(sim):
    """Lower edges, lengths and cell counts of the mesh, per direction (code units)."""
    get = lambda key: float(sim.reader.get("parthenon/mesh", key))
    lower = np.array([get(f"x{axis}min") for axis in (1, 2, 3)])
    length = np.array([get(f"x{axis}max") for axis in (1, 2, 3)]) - lower
    cells = np.array([int(get(f"nx{axis}")) for axis in (1, 2, 3)])
    return lower, length, cells


def driving_window(sim):
    """x2 range (fractions of L_y) where the forcing is not tapered."""
    get = lambda key, default: sim.reader.get("problem/turbulence", key, default=default)
    if str(get("window_turbulence", "false")).strip().lower() != "true":
        return 0.0, 1.0
    return float(get("window_xmin", 0.0)), float(get("window_xmax", 1.0))


def input_modes(input_file):
    """Integer wavevectors of the <modes> block, shape (num_modes, 3)."""
    text = Path(input_file).read_text().split("<modes>")[1]
    values = dict(re.findall(r"(k_\d+_\d)\s*=\s*([+-]?\d+)", text))
    count = len(values) // 3
    return np.array([[int(values[f"k_{mode}_{axis}"]) for axis in range(3)] for mode in range(1, count + 1)], float)


def predicted_forcing(modes, length, kpeak):
    """A_acc and compressive fraction of the FMFT forcing for this mode set and box shape."""
    scale_code = length / length.min()
    k_code = modes * scale_code
    k_phys = modes / scale_code
    kpeak_code = kpeak * np.linalg.norm(scale_code)
    kmag = np.linalg.norm(k_code, axis=1)
    weight = np.clip((kmag / kpeak_code) ** 2 * (2.0 - (kmag / kpeak_code) ** 2), 0.0, None) ** 2
    khat_code = k_code / kmag[:, None]
    variance = np.sum(weight[:, None] * (1.0 - khat_code**2), axis=0)
    k_phys_squared = np.sum(k_phys**2, axis=1)
    cos_squared = np.sum(k_phys * khat_code, axis=1) ** 2 / k_phys_squared
    compressive = np.sum(weight * k_phys_squared * (1.0 - cos_squared) / 2.0) / np.sum(weight * k_phys_squared)
    return float(2.0 * variance[1] / (variance[0] + variance[2])), float(compressive)


def measured_compressive_fraction(path, sim):
    """<(div a)^2> / (<(div a)^2> + <|curl a|^2>) of the forcing, block interiors inside the driving window."""
    lower, length, cells = mesh(sim)
    spacing = length / cells
    window_min, window_max = driving_window(sim)
    sum_div, sum_curl = 0.0, 0.0
    with h5py.File(path, "r") as handle:
        acc = handle["acc"]
        logical_locations = handle["LogicalLocations"][()]
        block_n2 = int(handle["Info"].attrs["MeshBlockSize"][1])
        for block_index, location in enumerate(logical_locations):
            a1, a2, a3 = acc[block_index]  # each indexed [k, j, i]
            d = lambda field, axis, step: (np.roll(field, -1, axis) - np.roll(field, 1, axis))[1:-1, 1:-1, 1:-1] \
                / (2.0 * step)
            dx1 = lambda field: d(field, 2, spacing[0])
            dx2 = lambda field: d(field, 1, spacing[1])
            dx3 = lambda field: d(field, 0, spacing[2])
            divergence = dx1(a1) + dx2(a2) + dx3(a3)
            curl_squared = (dx2(a3) - dx3(a2)) ** 2 + (dx3(a1) - dx1(a3)) ** 2 + (dx1(a2) - dx2(a1)) ** 2
            rows = block_n2 * int(location[1]) + np.arange(1, block_n2 - 1)
            y = (rows + 0.5) / cells[1]
            inside = (y > window_min) & (y < window_max)
            sum_div += np.sum(divergence[:, inside, :] ** 2)
            sum_curl += np.sum(curl_squared[:, inside, :])
    return float(sum_div / (sum_div + sum_curl))


def control_snapshots(run, sim, count):
    """The last `count` snapshots before the control's blob injection, snapshot 0 excluded."""
    injection_time = float(sim.reader.get("problem/turbulence", "inject_once_at_time"))
    snapshots = sorted(run.glob("out/parthenon.prim.[0-9]*.phdf"), key=snapshot_number)[1:]
    return [path for path in snapshots if snapshot_time_code(path) <= injection_time * (1 + 1e-6)][-count:]


def forcing_row(sim, input_file, snapshot):
    _, length, _ = mesh(sim)
    kpeak = float(sim.reader.get("problem/turbulence", "kpeak"))
    window_min, window_max = driving_window(sim)
    predicted_a, predicted_compressive = predicted_forcing(input_modes(input_file), length, kpeak)
    return {"A_acc_predicted": predicted_a, "compressive_predicted": predicted_compressive,
            "compressive_measured": measured_compressive_fraction(snapshot, sim),
            "L_x_over_L_y": float(length[0] / length[1]), "window_fraction": window_max - window_min,
            "kpeak": kpeak}


def measure_control(args):
    input_file = CONTROL_RUN / "turbulence.in"
    sim = TurbulentBox(str(input_file), dir=str(CONTROL_RUN))
    snapshots = control_snapshots(CONTROL_RUN, sim, args.n_snap)
    row = measure_snapshots(sim, snapshots, args.hot_cut)
    row.update(forcing_row(sim, input_file, snapshots[-1]))
    return row


def measure_run(run, args):
    input_file = find_input_file(run)
    sim = StratifiedBox(str(input_file), dir=str(run))
    return forcing_row(sim, input_file, pre_injection_snapshots(run, sim, 1)[-1])


def main():
    args = parse_args()
    try:
        plt.style.use("custom_plot")
    except OSError:
        pass
    cache = load_cache(args.cache, args.force)
    t1_cache = load_cache(args.t1_cache or DATA_DIR / f"velocity_anisotropy_n{args.n_snap}.json", False)
    froude_cache = load_cache(FROUDE_CACHE, False)
    key_prefix = f"hot>{args.hot_cut:.3g}|n{args.n_snap}|"

    def cached(key, measure):
        if key not in cache:
            print(f"Measuring {key}", file=sys.stderr)
            cache[key] = measure()
            args.cache.parent.mkdir(parents=True, exist_ok=True)
            args.cache.write_text(json.dumps(cache, indent=1))
        return cache[key]

    control = cached(key_prefix + str(CONTROL_RUN), lambda: measure_control(args))
    sigma = ", ".join(f"{value / 1e5:.3g}" for value in control["sigma_cgs"])
    print(f"control {CONTROL_RUN.name}: A_0={control['A']:.3f}, A_acc={control['A_acc']:.3f} "
          f"(predicted {control['A_acc_predicted']:.3f}), compressive forcing fraction "
          f"{control['compressive_measured']:.3f} (predicted {control['compressive_predicted']:.3f}), "
          f"sigma_1,2,3=({sigma}) km/s, A(x2) range {np.nanmin(control['A_profile']):.2f}-"
          f"{np.nanmax(control['A_profile']):.2f}")

    points = []
    for group in GROUPS:
        for run in analysis_runs(group):
            t1_key = f"hot>{args.hot_cut:.3g}|{run}"
            if t1_key not in t1_cache or t1_key not in froude_cache:
                continue
            try:
                forcing = cached(key_prefix + str(run), lambda: measure_run(run, args))
            except Exception as exc:
                print(f"Skipping {run}: {exc}", file=sys.stderr)
                continue
            row, measured = froude_cache[t1_key], t1_cache[t1_key]
            h_iso = row["H_input_cm"] / row["gamma"]
            _, ozmidov = cloud_froude_and_ozmidov(row, isothermal_buoyancy_frequency(row))
            points.append({"label": "/".join(Path(run).parts[-2:]), "A": measured["A"], "A_acc": measured["A_acc"],
                           "r_cl_pc": int(float(f"{row['r_cl_cm'] / ut.constants.pc_to_cm:.1g}")),
                           "lo_over_l": ozmidov / row["L_drive_cm"], "l_over_h": row["L_drive_cm"] / h_iso,
                           "l_over_ly": row["L_drive_cm"] / row["L_y_cm"],
                           "ly_over_h": row["L_y_cm"] / h_iso, **forcing})

    print(f"\n{'run':<34} {'l_O/L':>7} {'A':>6} {'A/A_0':>6} {'A_acc':>6} {'pred':>6} {'f_comp':>7} {'pred':>6} "
          f"{'L/L_y':>6} {'L/L_win':>7} {'L/H':>6} {'L_y/H':>6}")
    for point in sorted(points, key=lambda p: p["lo_over_l"]):
        l_over_window = point["l_over_ly"] / point["window_fraction"]
        print(f"{point['label']:<34} {point['lo_over_l']:7.3g} {point['A']:6.3f} {point['A'] / control['A']:6.3f} "
              f"{point['A_acc']:6.3f} {point['A_acc_predicted']:6.3f} {point['compressive_measured']:7.3f} "
              f"{point['compressive_predicted']:6.3f} {point['l_over_ly']:6.3f} {l_over_window:7.3f} "
              f"{point['l_over_h']:6.3g} {point['ly_over_h']:6.3g}")

    fig, (ax, ax_acc, ax_comp) = plt.subplots(1, 3, figsize=(18, 5.5), constrained_layout=True)
    norm = LogNorm(min(p["l_over_h"] for p in points), max(p["l_over_h"] for p in points))
    cmap = plt.get_cmap("viridis")
    for point in points:
        marker, colour = MARKERS[point["r_cl_pc"]], cmap(norm(point["l_over_h"]))
        matched = point["label"] == MATCHED_RUN
        style = dict(marker=marker, color=colour, edgecolor="red" if matched else "black", lw=1.5 if matched else 0.6,
                     s=70 if matched else 50, zorder=4)
        ax.scatter(point["lo_over_l"], point["A"], **style)
        ax_acc.scatter(point["A_acc_predicted"], point["A_acc"], **style)
        ax_comp.scatter(point["compressive_predicted"], point["compressive_measured"], **style)

    ax.axhline(control["A"], color="red", lw=1.5, label=rf"unstratified cube $A_0 = {control['A']:.2f}$")
    ax.axhline(1.0, color="grey", lw=1, ls="--", label="isotropic")
    ax.axvline(1.0, color="grey", lw=1, ls=":", label=r"$\ell_O = L$")
    ax.scatter([], [], marker="o", facecolor="none", edgecolor="red", lw=1.5, label=f"{MATCHED_RUN} (matched)")
    for radius in sorted({p["r_cl_pc"] for p in points}):
        ax.scatter([], [], marker=MARKERS[radius], facecolor="none", edgecolor="black",
                   label=rf"$r_{{\rm cl}} = {radius}$ pc")
    ax.set_xscale("log")
    ax.set_xlabel(r"$\ell_O / L$ ($N$ from $H_{\rm iso}$)")
    ax.set_ylabel(r"$A = 2\sigma_2^2 / (\sigma_1^2 + \sigma_3^2)$")
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13))

    for axis, key, label in ((ax_acc, "A_acc", r"$A_{\rm acc}$"), (ax_comp, "compressive", r"$f_{\rm comp}$ of forcing")):
        measured = control[key if key == "A_acc" else "compressive_measured"]
        predicted = control[f"{key}_predicted"]
        axis.scatter(predicted, measured, marker="*", color="red", edgecolor="black", s=200, zorder=5,
                     label="unstratified cube")
        limits = [0.0, 1.05 * max(1.0 if key == "A_acc" else 0.0, max(p[f"{key}_predicted"] for p in points),
                                  max(p[key if key == "A_acc" else "compressive_measured"] for p in points))]
        axis.plot(limits, limits, color="grey", lw=1, ls="--", label="1:1")
        axis.set_xlim(limits)
        axis.set_ylim(limits)
        axis.set_xlabel(label + " predicted from mode set")
        axis.set_ylabel(label + " measured")
        axis.legend(fontsize=8)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax_comp, label=r"$L / H_{\rm iso}$")
    for axis in (ax, ax_acc, ax_comp):
        axis.grid(alpha=0.22, which="both")

    output = args.output or FIGURES_DIR / f"{Path(__file__).stem}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    print(f"Saved to: {output}")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
