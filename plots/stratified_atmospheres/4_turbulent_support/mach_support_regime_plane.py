"""Place the Mach-dependence runs in the (xi, M Fr / (r_c/L)^{1/3}) plane.

Coordinates, with M the measured injection Mach number, L = L_drive = L_x1 / kpeak,
H = c_s,hot^2 / g, Fr = M H / L (as in StratifiedBox.stateICs) and r_c = r_cloud:

    x = xi = M (r_c/L)^{2/3}
    y      = M Fr / (r_c/L)^{1/3}

In this plane the cube-root model M Fr = C (r_c/L)^{1/3} is the horizontal line y = C,
and the linear model M Fr = (r_c/L) M is the line y = xi.

Points are coloured by the measured <v_infall> and |grad <w'^2>|/|g| (the
grad P_eddy / F_grav circles), estimated exactly as in
single_snapshot_w2_vs_x2_r50.ipynb: central r_cloud^2 aperture, hot gas only,
10 primitive snapshots starting nearest snapshot 30, and analyze_run from
average_infall_velocity_vs_injection_mach.py. Results are shared with that
notebook through ~/Analysis/mach_support_10snap_vs_infall.pkl.
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import pickle
from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon

import utils as ut

# StratifiedBox rewrites strat.in when loaded; analysis must never change a run's inputs.
ut.AthenaPKInputFileReader.save = lambda self: None
from adjust_ics import StratifiedBox
from cooling import get_c_s
import average_infall_velocity_vs_injection_mach as infall_module
from average_infall_velocity_vs_injection_mach import (
    analyze_run, read_paths, use_early_teddy_average,
)
from make_plane_runs import (
    DEFAULT_ROOT as PLANE_ROOT, FAMILIES, LDRIVE_ROOT, LDRIVE_RUNS, RUNS as PLANE_RUNS,
    ldrive_run_name, run_name as plane_run_name,
)

# L_drive-scan directories (m<drive>/k<kpeak>) carry no r<radius> label; they are all r500 clouds.
_cloud_size_group = infall_module.cloud_size_group
infall_module.cloud_size_group = lambda run: (
    "r500" if Path(run).resolve().is_relative_to(LDRIVE_ROOT.resolve()) else _cloud_size_group(run)
)

PLOTS_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PATHS_FILE = "/viper/ptmp/ferhi/InfallTurbulent/mach_dependence.txt"
# Fitted-t_grow analysis with every available run; the earlier cache
# (mach_support_10snap_vs_infall.pkl, mean m/mdot t_grow) is left as it was.
DEFAULT_CACHE = Path.home() / "Analysis" / "mach_support_10snap_vs_infall_tgrowfit.pkl"
DEFAULT_OUTPUT = figure_dir(__file__) / "mach_support_regime_plane.png"
HOT_TEMPERATURE_CUT = 1e5  # K

# These settings exactly match average_infall_velocity_vs_injection_mach.py defaults.
INFALL_ARGS = SimpleNamespace(
    smooth_window=10, mass_jump_threshold=0.25, tmin=1.0, tmax=10.0, tgrow_method="fit",
)

GROUP_MARKERS = {"r50_r10": "s", "r500": "o", "r5000": "D"}
GROUP_LABELS = {
    "r50_r10": r"$r_{\rm cl}=10$--$50$ pc",
    "r500": r"$r_{\rm cl}=500$ pc",
    "r5000": r"$r_{\rm cl}=5000$ pc",
}

# Proposed runs, taken from athenapk/make_plane_runs.py so the plot matches the run
# directories. They keep the existing setup (L_x1 = 48 r_cloud on 384 cells, standard
# gravity, H = 6.92 kpc), so r_c/L = kpeak/48 and H/L = H kpeak/(48 r_cloud). "mach" is
# the target *measured* injection Mach number, not Mach_drive.
#   A: between the two boundaries left of their crossing (fit: stalled, alternative: falls)
#   B: right of the crossing (fit: falls, alternative: stalled); set up as driving pilots
#   C: m0.8/r500 at other kpeak, an r_c/L scan at fixed Mach (cube-root vs linear)
STANDARD_H_PC = 6.92e3
PLOT_GROUPS = {"r10": "r50_r10", "r50": "r50_r10", "r500": "r500"}

# Coverage search: what each cloud-size family can reach in the plane. y / xi = M H / r_c,
# so a family (fixed H/r_c) covers a parallelogram spanned by the Mach and kpeak ranges.
COVERAGE_MACH = (0.1, 0.15, 0.2, 0.3, 0.45, 0.65, 1.0, 1.5)  # target measured Mach
COVERAGE_KPEAK = (1.5, 2, 3, 4, 6, 8, 12, 16, 24)           # kpeak = 24 -> L = 2 r_c
COVERAGE_COLOURS = {"r10": "C2", "r50": "C1", "r500": "C0"}
COVERAGE_MIN_SEPARATION = 0.15  # dex; skip candidates this close to an existing run
RC_AXIS_LINEAR_MACH = (0.1, 0.3, 1.0)  # Mach numbers of the linear-model lines under --rc-axis
# <v_infall> / v_exp colour scale: diverging, with its centre at this infall speed.
VINFALL_CENTRE_KMS = 40.0
MACH_CMAP = "viridis"  # --mach-panel
MACH_PANEL_LINES = (0.1, 0.3, 1.0)  # --mach-panel: M of the linear-model lines
L_CHI_MIN_RUNS = 2  # xi plane: draw L = chi r_c for each H/r_c shared by at least this many runs
VINFALL_CMAP = "RdBu"  # red: slow / stalled, blue: falling near v_exp
PROPOSED_RUNS = [
    {
        "label": label, "mach": target_mach, "kpeak": kpeak,
        "r_cloud_pc": FAMILIES[family]["r_cloud"], "group": PLOT_GROUPS[family],
    }
    for label, family, kpeak, _, target_mach, _ in PLANE_RUNS
]


DEFAULT_CHI = 100.0  # for points without a run (proposals, coverage, measured)

# The planes the runs can be drawn in. "linear" is the model Fr = chi r_c/L as y(x[, M]);
# "per_mach" marks planes where it depends on M; "l_chi_x" is where L = chi r_c sits, if a line.
#   xi:  (xi, M Fr (r_c/L)^{-1/3})
#   rc:  (r_c/L, (r_c/L)^{1/3} / (M Fr)), cube-root at 1/C
#   chi: (chi r_c/L, M Fr (r_c/L)^{-1/3}), cube-root at C and L = chi r_c at x = 1
PLANES = {
    "xi": {
        "suffix": "", "cube_root": lambda c: c, "linear": lambda x, chi, mach=None: chi * x, "per_mach": False,
        "l_chi_x": None,
        "xlabel": r"$\xi = \mathcal{M}\,(r_{\rm c}/L)^{2/3}$", "ylabel": r"$\mathcal{M}\,\mathrm{Fr}\,(r_{\rm c}/L)^{-1/3}$",
        "linear_label": r", $y=\chi\,\xi$",
        "html_titles": ("ξ = M (r<sub>c</sub>/L)<sup>2/3</sup>", "M Fr (r<sub>c</sub>/L)<sup>-1/3</sup>"),
    },
    "rc": {
        "suffix": "_rcL", "cube_root": lambda c: 1.0 / c,
        "linear": lambda x, chi, mach: x**(-2.0 / 3.0) / (chi * mach), "per_mach": True,
        "l_chi_x": lambda chi: 1.0 / chi,
        "xlabel": r"$r_{\rm c}/L$", "ylabel": r"$(r_{\rm c}/L)^{1/3}\,/\,(\mathcal{M}\,\mathrm{Fr})$",
        "linear_label": r", $y=(r_{\rm c}/L)^{-2/3}/(\chi\mathcal{M})$",
        "html_titles": ("r<sub>c</sub>/L", "(r<sub>c</sub>/L)<sup>1/3</sup> / (M Fr)"),
    },
    "chi": {
        "suffix": "_chiL", "cube_root": lambda c: c,
        "linear": lambda x, chi, mach: chi * mach * (x / chi)**(2.0 / 3.0), "per_mach": True,
        "l_chi_x": lambda chi: 1.0,
        "xlabel": r"$\chi\,r_{\rm c}/L$", "ylabel": r"$\mathcal{M}\,\mathrm{Fr}\,(r_{\rm c}/L)^{-1/3}$",
        "linear_label": r", $y=\chi\mathcal{M}\,(r_{\rm c}/L)^{2/3}$",
        "html_titles": ("χ r<sub>c</sub>/L", "M Fr (r<sub>c</sub>/L)<sup>-1/3</sup>"),
    },
}


def plot_xy(point, plane="xi"):
    """Plotted position of a run in one of PLANES."""
    if plane == "xi":
        return point["xi"], point["y"]
    if plane == "rc":
        return point["size_ratio"], point["size_ratio"]**(1.0 / 3.0) / (point["mach"] * point["froude"])
    return point.get("chi", DEFAULT_CHI) * point["size_ratio"], point["y"]


def family_region(family):
    """Corners of the (xi, y) region a family reaches over COVERAGE_MACH x COVERAGE_KPEAK."""
    corners = [
        (min(COVERAGE_MACH), min(COVERAGE_KPEAK)), (max(COVERAGE_MACH), min(COVERAGE_KPEAK)),
        (max(COVERAGE_MACH), max(COVERAGE_KPEAK)), (min(COVERAGE_MACH), max(COVERAGE_KPEAK)),
    ]
    r_cloud = FAMILIES[family]["r_cloud"]
    points = [proposed_coordinates({"mach": m, "kpeak": k, "r_cloud_pc": r_cloud}) for m, k in corners]
    return [(point["xi"], point["y"]) for point in points]


def coverage_runs(occupied_xi, occupied_y, count):
    """Greedily pick `count` candidate runs farthest (in log xi, log y) from all occupied points."""
    candidates = [
        {"family": family, "mach": mach, "kpeak": kpeak,
         **proposed_coordinates({"mach": mach, "kpeak": kpeak, "r_cloud_pc": FAMILIES[family]["r_cloud"]})}
        for family in COVERAGE_COLOURS for mach in COVERAGE_MACH for kpeak in COVERAGE_KPEAK
    ]
    occupied = np.column_stack([np.log10(occupied_xi), np.log10(occupied_y)])
    points = np.array([[np.log10(c["xi"]), np.log10(c["y"])] for c in candidates])
    distance = np.min(np.linalg.norm(points[:, None, :] - occupied[None, :, :], axis=2), axis=1)
    chosen = []
    for _ in range(count):
        best = int(np.argmax(distance))
        if distance[best] < COVERAGE_MIN_SEPARATION:
            break
        chosen.append({**candidates[best], "gap": distance[best]})
        distance = np.minimum(distance, np.linalg.norm(points - points[best], axis=1))
    for index, run in enumerate(chosen, start=1):
        run["label"] = f"N{index}"
        run["group"] = PLOT_GROUPS[run["family"]]
    return chosen


def measured_coordinates(run_dir):
    """Plane position of a run from its own output: Mach at injection from the history file and
    the input Parthenon stored in the first snapshot (strat.in is not loaded or rewritten)."""
    run_dir = Path(run_dir)
    with h5py.File(sorted(run_dir.glob("out/parthenon.prim.[0-9]*.phdf"))[0], "r") as handle:
        text = handle["Input"].attrs["File"]
    text = text.decode() if isinstance(text, bytes) else str(text)
    params, section = {}, None
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if line.startswith("<") and line.endswith(">"):
            section = line[1:-1]
        elif "=" in line and section:
            key, value = (part.strip() for part in line.split("=", 1))
            params[f"{section}/{key}"] = value
    value = lambda key: float(params[key])
    length = value("units/code_length_cgs")
    helium = value("hydro/He_mass_fraction")
    mbar = ut.constants.uam / (2.0 * (1.0 - helium) + 0.75 * helium)
    cs_squared = value("hydro/gamma") * ut.constants.kb * value("problem/stratified_box/T_base") / mbar
    g = 2.0 * np.pi * ut.constants.G * value("problem/stratified_box/surface_density") * value("units/code_mass_cgs") / length**2
    lengths = [value(f"parthenon/mesh/x{axis}max") - value(f"parthenon/mesh/x{axis}min") for axis in (1, 2, 3)]
    history = np.atleast_2d(np.loadtxt(run_dir / "out" / "parthenon.out1.hst"))
    injection_time = value("problem/stratified_box/inject_once_at_time")
    mach = history[np.argmin(np.abs(history[:, 0] - injection_time)), -1] / np.prod(lengths)
    driving_length = lengths[0] / value("problem/turbulence/kpeak") * length
    size_ratio = value("problem/stratified_box/r_cloud_inserted") * length / driving_length
    froude = mach * cs_squared / g / driving_length
    return {
        "mach": mach, "froude": froude, "size_ratio": size_ratio,
        "xi": mach * size_ratio**(2.0 / 3.0), "y": mach * froude / size_ratio**(1.0 / 3.0),
    }


def proposed_coordinates(run):
    size_ratio = run["kpeak"] / 48.0
    scale_height_ratio = STANDARD_H_PC * run["kpeak"] / (48.0 * run["r_cloud_pc"])
    mach = run["mach"]
    froude = mach * scale_height_ratio
    return {
        "mach": mach,
        "froude": froude,
        "size_ratio": size_ratio,
        "xi": mach * size_ratio**(2.0 / 3.0),
        "y": mach * froude / size_ratio**(1.0 / 3.0),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", default=DEFAULT_PATHS_FILE, help="Run list (only used when recomputing)")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="Shared measurement cache")
    parser.add_argument("--recompute", action="store_true", help="Ignore the cache and remeasure every run")
    parser.add_argument("--cube-root-const", type=float, default=1.0,
                        help="C in the cube-root model M Fr = C (r_c/L)^{1/3}")
    parser.add_argument("--stall-velocity", type=float, default=1.0,
                        help="Runs with <v_infall> below this [km/s] count as non-infalling")
    parser.add_argument("--proposals", action="store_true",
                        help="Overlay PROPOSED_RUNS and the alternative boundary (writes *_proposed.png)")
    parser.add_argument("--measured", nargs="+", default=[], metavar="RUN_DIR",
                        help="New runs to place at their measured position (Mach at injection from the run)")
    parser.add_argument("--coverage", type=int, metavar="N", default=0,
                        help="Also shade each family's reachable region and suggest N gap-filling runs "
                             "(implies --proposals, writes *_coverage.png)")
    parser.add_argument("--plane", choices=PLANES, default="xi",
                        help="xi: y against xi; rc: (r_c/L)^{1/3}/(M Fr) against r_c/L (*_rcL.png); "
                             "chi: y against chi r_c/L, where L = chi r_c is the line x = 1 (*_chiL.png)")
    parser.add_argument("--rc-axis", action="store_true", help="Same as --plane rc")
    parser.add_argument("--mach-panel", action="store_true",
                        help="Add a panel coloured by M, with the linear model drawn per M in the same colours "
                             "(and not in the other panels); writes *_mach.png")
    parser.add_argument("--html", action="store_true",
                        help="Also write an interactive .html next to the PNG: hovering (or clicking, "
                             "to pin) a run shows its mass, v_y and m/mdot histories with the fitted "
                             "t_grow and the <v_infall> averaging window")
    parser.add_argument("--settings", type=Path, metavar="JSON",
                        help="Run exclusions and <v_infall> windows exported from the .html page")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.rc_axis:
        args.plane = "rc"
    if args.plane != "xi" and args.coverage:
        parser.error("--coverage searches the (xi, y) plane and needs --plane xi")
    return args


# ---------------------------------------------------------------------------
# Measurement: copied from single_snapshot_w2_vs_x2_r50.ipynb (cell 9).
# ---------------------------------------------------------------------------
def next_primitive_snapshots(run_path, target=30, count=10):
    """Closest snapshot to target followed by the next available snapshots."""
    candidates = []
    for candidate in (Path(run_path) / "out").glob("parthenon.prim.*.phdf"):
        try:
            number = int(candidate.name.split(".")[-2])
        except ValueError:
            continue
        candidates.append((number, candidate))
    if not candidates:
        raise FileNotFoundError(f"No primitive PHDF snapshots in {Path(run_path) / 'out'}")
    candidates.sort()
    start = min(range(len(candidates)), key=lambda index: abs(candidates[index][0] - target))
    return candidates[start:start + count]


def cloud_area_support_terms_one_snapshot(run_path, snapshot_used, snapshot_path):
    """Central-r_cloud^2 hot profiles and support terms for one snapshot."""
    run_path = Path(run_path)
    run_sim = StratifiedBox(str(run_path / "strat.in"), dir=str(run_path))

    with h5py.File(snapshot_path, "r") as handle:
        prim = handle["prim"]
        locations = handle["LogicalLocations"][()]
        block_n3, block_n2, block_n1 = map(int, handle["Info"].attrs["MeshBlockSize"])
        root_n3, root_n2, root_n1 = map(int, handle["Info"].attrs["RootGridSize"])
        if "Levels" in handle and np.any(handle["Levels"][()] != 0):
            raise ValueError("AMR levels are not supported by this diagnostic")

        lengths = {
            axis: float(run_sim.reader.get("parthenon/mesh", f"x{axis}max"))
            - float(run_sim.reader.get("parthenon/mesh", f"x{axis}min"))
            for axis in (1, 2, 3)
        }
        # r_cloud_inserted and mesh coordinates use the same code-length unit.
        r_cloud = float(run_sim.r_cloud_inserted)
        cells_x1 = max(1, min(root_n1, int(np.rint(r_cloud / lengths[1] * root_n1))))
        cells_x3 = max(1, min(root_n3, int(np.rint(r_cloud / lengths[3] * root_n3))))
        i0, i1 = (root_n1 - cells_x1) // 2, (root_n1 - cells_x1) // 2 + cells_x1
        k0, k1 = (root_n3 - cells_x3) // 2, (root_n3 - cells_x3) // 2 + cells_x3

        hot_count = np.zeros(root_n2)
        hot_w_sum = np.zeros(root_n2)
        hot_w2_sum = np.zeros(root_n2)
        hot_rho_sum = np.zeros(root_n2)
        velocity_unit = run_sim.code_length_cgs / run_sim.code_time_cgs
        density_unit = run_sim.code_mass_cgs / run_sim.code_length_cgs**3
        pressure_unit = density_unit * velocity_unit**2

        for block_index, location in enumerate(locations):
            bi, bj, bk = (
                block_n1 * int(location[0]),
                block_n2 * int(location[1]),
                block_n3 * int(location[2]),
            )
            gi0, gi1 = max(bi, i0), min(bi + block_n1, i1)
            gk0, gk1 = max(bk, k0), min(bk + block_n3, k1)
            if gi0 >= gi1 or gk0 >= gk1:
                continue
            sample = (
                slice(gk0 - bk, gk1 - bk), slice(None), slice(gi0 - bi, gi1 - bi)
            )
            rho = prim[block_index, 0][sample] * density_unit
            pressure = prim[block_index, 4][sample] * pressure_unit
            temperature = pressure / rho / ut.constants.kb * ut.constants.mu * ut.constants.mh
            w = prim[block_index, 2][sample] * velocity_unit / 1e5
            hot = temperature > HOT_TEMPERATURE_CUT
            x2_slice = slice(bj, bj + block_n2)
            hot_count[x2_slice] += np.sum(hot, axis=(0, 2))
            hot_w_sum[x2_slice] += np.sum(np.where(hot, w, 0.0), axis=(0, 2))
            hot_w2_sum[x2_slice] += np.sum(np.where(hot, w**2, 0.0), axis=(0, 2))
            hot_rho_sum[x2_slice] += np.sum(np.where(hot, rho, 0.0), axis=(0, 2))

    mean_w = np.divide(hot_w_sum, hot_count, out=np.full(root_n2, np.nan), where=hot_count > 0)
    mean_w2 = np.divide(hot_w2_sum, hot_count, out=np.full(root_n2, np.nan), where=hot_count > 0)
    wprime2 = np.maximum(mean_w2 - mean_w**2, 0.0)
    mean_rho = np.divide(hot_rho_sum, hot_count, out=np.full(root_n2, np.nan), where=hot_count > 0)
    x2_min = float(run_sim.reader.get("parthenon/mesh", "x2min"))
    x2_max = float(run_sim.reader.get("parthenon/mesh", "x2max"))
    x2_code = x2_min + (np.arange(root_n2) + 0.5) * (x2_max - x2_min) / root_n2
    x2_kpc = x2_code * run_sim.code_length_cgs / u.kpc.to("cm")

    d_wprime2_dx2 = np.gradient(wprime2, x2_kpc, edge_order=2)
    d_ln_rho_dx2 = np.gradient(np.log(mean_rho), x2_kpc, edge_order=2)
    conversion = 1e10 / u.kpc.to("cm") / np.abs(run_sim.g)
    variance_gradient = np.abs(d_wprime2_dx2) * conversion
    density_gradient = np.abs(wprime2 * d_ln_rho_dx2) * conversion
    central = (x2_code >= x2_min + 0.2 * (x2_max - x2_min)) & (x2_code <= x2_min + 0.8 * (x2_max - x2_min))
    return {
        "snapshot": snapshot_used,
        "r_cloud": r_cloud,
        "cells": (cells_x1, cells_x3),
        "variance_gradient_over_g": np.nanmean(variance_gradient[central]),
        "density_gradient_over_g": np.nanmean(density_gradient[central]),
    }


def cloud_area_support_terms(run_path, target_snapshot=30, snapshot_count=10):
    """Average both support terms over consecutive available snapshots."""
    selected = next_primitive_snapshots(run_path, target_snapshot, snapshot_count)
    per_snapshot = [
        cloud_area_support_terms_one_snapshot(run_path, number, path)
        for number, path in selected
    ]
    return {
        "snapshots": tuple(item["snapshot"] for item in per_snapshot),
        "snapshot": per_snapshot[0]["snapshot"],
        "r_cloud": per_snapshot[0]["r_cloud"],
        "cells": per_snapshot[0]["cells"],
        "variance_gradient_over_g": np.nanmean([
            item["variance_gradient_over_g"] for item in per_snapshot
        ]),
        "density_gradient_over_g": np.nanmean([
            item["density_gradient_over_g"] for item in per_snapshot
        ]),
    }


def negative_infall_fraction(infall):
    """Fraction of samples below zero in analyze_run average window."""
    velocity_series = np.asarray(infall["infall_velocity_kms"], dtype=float)
    time_tgrow = np.asarray(infall["time_tgrow"], dtype=float)
    finite = np.isfinite(velocity_series) & np.isfinite(time_tgrow)
    if use_early_teddy_average(infall["run"]):
        teddy_tgrow = infall["t_eddy_myr"] / infall["tgrow_myr"]
        window = finite & (time_tgrow >= 0.5 * teddy_tgrow) & (time_tgrow <= 1.5 * teddy_tgrow)
    else:
        window = finite & (time_tgrow >= INFALL_ARGS.tmin) & (time_tgrow <= INFALL_ARGS.tmax)
    if np.count_nonzero(window) < 2 and infall["cloud_size_group"] == "r5000":
        window = finite
    if not np.any(window):
        return np.nan
    selected_time = time_tgrow[window]
    selected_negative = (velocity_series[window] < 0.0).astype(float)
    order = np.argsort(selected_time)
    selected_time = selected_time[order]
    selected_negative = selected_negative[order]
    duration = selected_time[-1] - selected_time[0]
    if duration <= 0.0:
        return float(np.mean(selected_negative))
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    return float(trapezoid(selected_negative, selected_time) / duration)


def plane_runs_with_cloud():
    """make_plane_runs runs (not pilots, plus the L_drive scan) whose history already extends
    past cloud injection."""
    run_dirs = [
        (PLANE_ROOT / plane_run_name(label, family, kpeak, drive, pilot), pilot)
        for label, family, kpeak, drive, _, pilot in PLANE_RUNS
    ] + [(LDRIVE_ROOT / ldrive_run_name(kpeak, drive), False) for _, kpeak, drive, _, _ in LDRIVE_RUNS]
    runs = []
    for run_dir, pilot in run_dirs:
        history = run_dir / "out" / "parthenon.out1.hst"
        snapshots = sorted(run_dir.glob("out/parthenon.prim.[0-9]*.phdf"))
        if pilot or not history.is_file() or not snapshots:
            continue
        injection_time = float(sim_input_value(snapshots[0], "inject_once_at_time"))
        last_time = np.atleast_2d(np.loadtxt(history))[-1, 0]
        if 0.0 <= injection_time < last_time:
            runs.append(str(run_dir))
    return runs


def sim_input_value(snapshot, key):
    with h5py.File(snapshot, "r") as handle:
        text = handle["Input"].attrs["File"]
    text = text.decode() if isinstance(text, bytes) else str(text)
    for line in text.splitlines():
        name, _, value = line.split("#")[0].partition("=")
        if name.strip() == key:
            return value.strip()
    raise KeyError(key)


def load_or_measure(paths_file, cache_file, recompute):
    """Cached results, plus measurements of runs that are new or whose history is newer than
    the cache (still running when last measured). --recompute remeasures everything."""
    results = []
    if cache_file.is_file() and not recompute:
        with cache_file.open("rb") as handle:
            results = pickle.load(handle)
        print(f"Loaded {len(results)} cached runs from {cache_file}")
    cache_time = cache_file.stat().st_mtime if results else -np.inf
    cached = {str(Path(item["run"]).resolve()) for item in results}

    pending = []
    for run_name in list(read_paths(paths_file)) + plane_runs_with_cloud():
        key = str(Path(run_name).resolve())
        history = Path(run_name) / "out" / "parthenon.out1.hst"
        if key in cached and not (history.is_file() and history.stat().st_mtime > cache_time):
            continue
        if key in cached:
            results = [item for item in results if str(Path(item["run"]).resolve()) != key]
        pending.append(run_name)
    if not pending:
        return results

    for run_name in pending:
        try:
            support = cloud_area_support_terms(run_name, target_snapshot=30)
            infall = analyze_run(run_name, INFALL_ARGS)
        except Exception as exc:
            print(f"warning: skipping {run_name}: {exc}")
            continue
        result = {**support, **infall}
        result["negative_infall_fraction"] = negative_infall_fraction(infall)
        results.append(result)
        print(
            f"{run_name}: snapshots {support['snapshots'][0]}--"
            f"{support['snapshots'][-1]} ({len(support['snapshots'])} used), "
            f"<v_infall>={infall['mean_infall_velocity_kms']:.3g} km/s"
        )
    if not results:
        raise ValueError("No Mach-dependence runs could be analyzed")
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with cache_file.open("wb") as handle:
        pickle.dump(results, handle)
    print(f"Saved results to {cache_file}")
    return results


# ---------------------------------------------------------------------------
# Plane coordinates.
# ---------------------------------------------------------------------------
def plane_coordinates(item):
    """Return M, Fr, r_c/L, xi and y for one run, plus chi and v_exp = sqrt(3/5) c_s,hot [km/s]."""
    run_path = Path(item["run"])
    sim = StratifiedBox(str(run_path / "strat.in"), dir=str(run_path))
    x1_length = (
        float(sim.reader.get("parthenon/mesh", "x1max"))
        - float(sim.reader.get("parthenon/mesh", "x1min"))
    )
    k_peak = float(sim.reader.get("problem/turbulence", "kpeak"))
    driving_length_cgs = x1_length / k_peak * sim.code_length_cgs
    r_cloud_cgs = sim.r_cloud_inserted * sim.code_length_cgs
    mach = float(item["mach"])
    froude = mach * sim.H / driving_length_cgs
    size_ratio = r_cloud_cgs / driving_length_cgs
    return {
        "mach": mach,
        "froude": froude,
        "size_ratio": size_ratio,
        "xi": mach * size_ratio**(2.0 / 3.0),
        "y": mach * froude / size_ratio**(1.0 / 3.0),
        "chi": float(sim.chi),
        "v_exp": np.sqrt(3.0 / 5.0) * get_c_s(sim.T_base) / 1e5,
        "g": float(abs(sim.g)),  # cm s^-2
        "r_over_H": r_cloud_cgs / sim.H,
    }


def separating_lines(log_xi, log_y, stalled, n_angles=360001):
    """Maximum-margin lines log y = slope log xi + intercept with stalled runs above.

    If no line separates the classes, every single-run exclusion that makes them
    separable is tried. Returns (slope, intercept, margin [dex], excluded indices)
    tuples, largest margin first.
    """
    points = np.column_stack([log_xi, log_y])
    angles = np.linspace(-np.pi, np.pi, n_angles)
    normals = np.column_stack([np.cos(angles), np.sin(angles)])
    projections = points @ normals.T

    def best_line(keep, excluded):
        margins = projections[keep & stalled].min(axis=0) - projections[keep & ~stalled].max(axis=0)
        best = int(np.argmax(margins))
        normal = normals[best]
        offset = 0.5 * (
            projections[keep & stalled, best].min() + projections[keep & ~stalled, best].max()
        )
        return -normal[0] / normal[1], offset / normal[1], margins[best], excluded

    keep = np.ones(len(points), dtype=bool)
    line = best_line(keep, [])
    if line[2] > 0:
        return [line]
    candidates = []
    for index in range(len(points)):
        trial_keep = keep.copy()
        trial_keep[index] = False
        line = best_line(trial_keep, [index])
        if line[2] > 0:
            candidates.append(line)
    if not candidates:
        return [min_error_line(points, stalled, normals, projections)]
    return sorted(candidates, key=lambda line: -line[2])


def min_error_line(points, stalled, normals, projections):
    """Line with the fewest misclassified runs (stalled above), widest gap among those."""
    best = None
    for index in range(normals.shape[0]):
        order = np.argsort(projections[:, index])
        values = projections[order, index]
        labels = stalled[order]
        # Threshold between sorted neighbours k-1 and k: points [k:] are called stalled.
        falls_above = np.concatenate([[0], np.cumsum(labels)])          # stalled below threshold
        stalls_below = np.concatenate([[0], np.cumsum(~labels)])[-1] - np.concatenate([[0], np.cumsum(~labels)])
        errors = falls_above + stalls_below
        gaps = np.concatenate([[np.inf], np.diff(values), [np.inf]])
        k = int(np.lexsort((-gaps, errors))[0])
        key = (errors[k], -gaps[k])
        if best is None or key < best[0]:
            offset = values[0] - 1.0 if k == 0 else values[-1] + 1.0 if k == len(values) else 0.5 * (values[k - 1] + values[k])
            misclassified = [int(i) for i in order[:k][labels[:k]]] + [int(i) for i in order[k:][~labels[k:]]]
            best = (key, index, offset, gaps[k], misclassified)
    (_, _), index, offset, gap, misclassified = best
    normal = normals[index]
    return -normal[0] / normal[1], offset / normal[1], gap, sorted(misclassified)


# ---------------------------------------------------------------------------
# Interactive version: the plane plus, per run, the flow_props-style histories behind <v_infall>.
# ---------------------------------------------------------------------------
HTML_MAX_SAMPLES = 20000  # per-run histories are thinned beyond this many points (none are now)
VTURB_ALPHA = (2 / 5)**2  # html v_turb panel: sqrt(alpha H g) = (2/5) c_s,hot, the speed of t_2 = sqrt(alpha H / g)


def load_settings(path):
    """{"excluded": [run, ...], "overrides": {run: {"fit": [t0, t1], "vwin": [t0, t1], ...}}}, times in
    Myr after injection, as exported by the .html page. Missing file argument: nothing excluded."""
    if path is None:
        return {"excluded": set(), "overrides": {}}
    import json
    settings = json.loads(Path(path).read_text())
    return {"excluded": set(settings.get("excluded", [])), "overrides": settings.get("overrides", {})}


def window_mean_velocity(item, window):
    """Mean v_y over t = window[0]..window[1] Myr after injection, from the cached analyze_run series."""
    time = np.asarray(item["time_tgrow"]) * item["tgrow_myr"]
    velocity = np.asarray(item["infall_velocity_kms"])
    tolerance = 1e-9 * max(1.0, abs(window[1]))
    selected = (time >= window[0] - tolerance) & (time <= window[1] + tolerance) & np.isfinite(velocity)
    if np.count_nonzero(selected) < 2:
        raise ValueError(f"{item['run']}: fewer than two velocity samples in {window} Myr")
    return float(np.mean(velocity[selected]))


def json_list(values):
    """Floats for JSON, with NaN/inf as null."""
    return [float(value) if np.isfinite(value) else None for value in np.asarray(values, dtype=float)]


def run_history(row):
    """Mass, v_y and m/mdot after injection, the chosen t_grow and the <v_infall> window,
    from analyze_run with the same settings as the plotted measurement."""
    infall = analyze_run(row["run"], INFALL_ARGS)
    time = infall["time_myr"]
    window = infall["average_window"]
    stride = max(1, int(np.ceil(len(time) / HTML_MAX_SAMPLES)))
    # Rough cold-phase turbulent speed sqrt(3/2 v_x^2 + 3/2 v_z^2), v_i = Mcx_i / mc (net cold-gas
    # motion, not a dispersion), on the same post-injection samples as analyze_run.
    sim = infall_module.load_sim(row["run"])
    cold = infall_module.read_hst(row["run"])[-len(time):]
    velocity_kms = sim.code_length_cgs / sim.code_time_cgs / 1e5
    with np.errstate(divide="ignore", invalid="ignore"):
        v_x, v_z = (np.where(cold[:, 10] > 0, cold[:, column] / cold[:, 10], np.nan) * velocity_kms for column in (12, 14))
    cs_hot_kms = row["v_exp"] / np.sqrt(3.0 / 5.0)
    return {
        "v_turb": json_list(np.sqrt(1.5 * v_x**2 + 1.5 * v_z**2)[::stride]),
        "v_drive": float(row["mach"] * cs_hot_kms),  # M at injection
        "v_gravity": float(VTURB_ALPHA**0.5 * cs_hot_kms),  # sqrt(alpha H g), since H g = c_s,hot^2
        "t": json_list(time[::stride]),
        "log_mass": json_list(infall["log_mass"][::stride]),
        "v": json_list(infall["infall_velocity_kms"][::stride]),
        "m_over_mdot": json_list(infall["m_over_mdot_myr"][::stride]),
        "window": [float(time[window].min()), float(time[window].max())],
        "window_description": infall["window_description"],
        "window_mean": float(np.mean(infall["infall_velocity_kms"][window])),
        "n_window": int(np.count_nonzero(window)),
        "tgrow": float(infall["tgrow_myr"]),
        "tgrow_method": infall["tgrow_method"],
        "tgrow_error": json_list([infall["tgrow_error_myr"]])[0],
        "tgrow_fit_start": json_list([infall["tgrow_fit_start_myr"]])[0],
        "t_eddy": json_list([infall["t_eddy_myr"]])[0],
    }


def write_html(path, rows, args, model_lines, axis_titles, settings):
    """Interactive plane with every run at its default (analyze_run) values; the page applies
    exclusions and window overrides itself, starting from `settings`."""
    import json

    points = []
    for row in rows:
        try:
            history = run_history(row)
        except Exception as exc:
            print(f"warning: no history for {row['label']}: {exc}")
            history = None
        x, y = plot_xy(row, args.plane)
        points.append({
            "label": row["label"], "run": row["run"], "group": GROUP_LABELS[row["group"]],
            "symbol": {"s": "square", "o": "circle", "D": "diamond"}[GROUP_MARKERS[row["group"]]],
            "x": float(x), "y": float(y),
            "mach": row["mach"], "froude": row["froude"], "size_ratio": row["size_ratio"],
            "velocity": row["velocity"], "v_exp": row["v_exp"], "support": row["support"], "history": history,
        })
    cmap = plt.get_cmap(VINFALL_CMAP)
    data = {
        "name": path.stem, "points": points, "lines": model_lines, "axis_titles": axis_titles,
        "v_exp": float(np.median([row["v_exp"] for row in rows])), "v_centre_kms": VINFALL_CENTRE_KMS,
        "velocity_colourscale": [
            [f, "rgb({:.0f},{:.0f},{:.0f})".format(*(255 * np.array(cmap(f)[:3])))] for f in np.linspace(0, 1, 11)
        ],
        "settings": {"excluded": sorted(settings["excluded"]), "overrides": settings["overrides"]},
    }
    text = HTML_TEMPLATE.replace("__DATA__", json.dumps(data, allow_nan=False))
    path.write_text(text)
    print(f"Saved {path}")


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mach support regime</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.27.0/plotly.min.js"></script>
<style>
  body { margin: 0; padding: 12px 16px; font-family: system-ui, sans-serif; background: #fff; color: #222; font-size: 14px; }
  #wrap { display: flex; flex-wrap: wrap; gap: 16px; }
  #left, #right { flex: 1 1 560px; min-width: 0; }
  #plane { height: 600px; }
  #detail { height: 760px; }
  .bar { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 14px; margin-bottom: 6px; }
  button { font: inherit; padding: 2px 10px; cursor: pointer; }
  #info { font-size: 13px; color: #555; margin-top: 4px; }
  .window { border: 1px solid #ddd; border-radius: 6px; padding: 6px 10px; margin-top: 8px; }
  .window h4 { margin: 0 0 4px; font-size: 13px; }
  .window .row { display: grid; grid-template-columns: 3.2em 1fr 7.5em; align-items: center; gap: 8px; }
  .window input[type=range] { width: 100%; }
  .window .value { font-variant-numeric: tabular-nums; text-align: right; }
  .window .note { font-size: 12px; color: #666; margin-top: 2px; }
  .fit h4 { color: #d62728; } .vwin h4 { color: #e67300; }
  #excludedList { margin: 4px 0 0; padding-left: 18px; }
  #excludedList li { margin: 2px 0; }
  #excludedList button { font-size: 12px; padding: 0 6px; margin-left: 6px; }
  .muted { color: #777; }
  #status { color: #2a7a2a; font-size: 12px; }
</style>
</head>
<body>
<div class="bar">
  <span>Colour by:
    <label><input type="radio" name="colour" value="velocity" checked> ⟨v<sub>infall</sub>⟩</label>
    <label><input type="radio" name="colour" value="support"> ∇P<sub>eddy</sub>/F<sub>grav</sub></label></span>
  <label><input type="checkbox" id="showExcluded"> show excluded runs (grey ×)</label>
  <span class="muted">hover a run to see it; click to pin (click again to unpin)</span>
</div>
<div class="bar">
  <button id="export">Export settings (JSON)</button>
  <button id="copy">Copy JSON</button>
  <button id="clearAll">Clear all exclusions and windows</button>
  <span id="status"></span>
</div>
<div id="wrap">
  <div id="left">
    <div id="plane"></div>
    <div><b>Excluded runs</b> <span id="excludedCount" class="muted"></span>
      <ul id="excludedList"></ul></div>
  </div>
  <div id="right">
    <div id="detail"></div>
    <div id="controls" hidden>
      <div class="bar">
        <label><input type="checkbox" id="excludeRun"> exclude this run from the map</label>
        <button id="resetRun">Reset this run's windows</button>
      </div>
      <div class="window fit">
        <h4>t<sub>grow</sub> fit range (red, straight-line fit to log m)</h4>
        <div class="row"><span>start</span><input type="range" id="fit0"><span class="value" id="fit0v"></span></div>
        <div class="row"><span>end</span><input type="range" id="fit1"><span class="value" id="fit1v"></span></div>
        <div class="note" id="fitNote"></div>
      </div>
      <div class="window vwin">
        <h4>⟨v<sub>infall</sub>⟩ averaging window (orange)</h4>
        <div class="row"><span>start</span><input type="range" id="v0"><span class="value" id="v0v"></span></div>
        <div class="row"><span>end</span><input type="range" id="v1"><span class="value" id="v1v"></span></div>
        <div class="note" id="vNote"></div>
      </div>
    </div>
    <div id="info"></div>
  </div>
</div>
<script>
const DATA = __DATA__;
const points = DATA.points;
const STORAGE_KEY = "mach_support_settings:" + DATA.name + ":" + JSON.stringify(DATA.settings).length + ":" +
  [...JSON.stringify(DATA.settings)].reduce((h, c) => (h * 31 + c.charCodeAt(0)) | 0, 0);
let colourKey = "velocity", pinned = null, shown = null;

// ---------------------------------------------------------------------------------------------
// Settings: excluded runs (by path) and per-run windows in Myr after injection.
// ---------------------------------------------------------------------------------------------
function loadSettings() {
  try {
    const stored = localStorage.getItem(STORAGE_KEY);
    if (stored) return JSON.parse(stored);
  } catch (e) {}
  return JSON.parse(JSON.stringify(DATA.settings));
}
let settings = loadSettings();
settings.excluded = settings.excluded || [];
settings.overrides = settings.overrides || {};

function saveSettings() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(settings)); } catch (e) {}
}
const isExcluded = p => settings.excluded.includes(p.run);

// ---------------------------------------------------------------------------------------------
// Per-run windows and the resulting t_grow and <v_infall>.
// ---------------------------------------------------------------------------------------------
function indicesIn(h, range) {
  const out = [];
  h.t.forEach((t, i) => { if (t >= range[0] && t <= range[1]) out.push(i); });
  return out;
}

function fitTgrow(h, range) {
  const idx = indicesIn(h, range).filter(i => h.log_mass[i] !== null);
  if (idx.length < 3) return NaN;
  const n = idx.length;
  const mt = idx.reduce((s, i) => s + h.t[i], 0) / n, mm = idx.reduce((s, i) => s + h.log_mass[i], 0) / n;
  let num = 0, den = 0;
  idx.forEach(i => { num += (h.t[i] - mt) * (h.log_mass[i] - mm); den += (h.t[i] - mt) ** 2; });
  const slope = num / den;
  return slope > 0 ? 1 / (Math.LN10 * slope) : NaN;
}

function windowMean(h, range) {
  const v = indicesIn(h, range).map(i => h.v[i]).filter(v => v !== null);
  return v.length >= 2 ? { mean: v.reduce((a, b) => a + b, 0) / v.length, n: v.length } : { mean: NaN, n: v.length };
}

function snap(h, range) {  // to the sample times inside the range
  const idx = indicesIn(h, range);
  return idx.length ? [h.t[idx[0]], h.t[idx[idx.length - 1]]] : range;
}

function defaultFit(h) {
  const end = h.t[h.t.length - 1];
  return h.tgrow_method === "fit" && h.tgrow_fit_start !== null ? snap(h, [h.tgrow_fit_start, end]) : snap(h, [0.5 * end, end]);
}

// The analyze_run rule for 1-10 t_grow windows, so the window follows an edited t_grow fit.
function tgrowWindow(h, tgrow) {
  const range = snap(h, [1 * tgrow, 10 * tgrow]);
  return windowMean(h, range).n >= 2 ? range : [h.t[0], h.t[h.t.length - 1]];
}

function state(p) {
  const h = p.history, o = settings.overrides[p.run] || {};
  if (!h) return { velocity: p.velocity, edited: false };
  const fit = o.fit || defaultFit(h);
  const tgrow = o.fit ? fitTgrow(h, fit) : h.tgrow;
  let vwin = o.vwin, vSource = "set by hand";
  if (!vwin && o.fit && h.window_description.startsWith("1 to 10") && isFinite(tgrow)) {
    vwin = tgrowWindow(h, tgrow);
    vSource = "1 to 10 × edited t_grow";
  }
  if (!vwin) { vwin = h.window; vSource = `analyze_run default (${h.window_description})`; }
  const vm = windowMean(h, vwin);
  const edited = Boolean(o.fit || o.vwin || vSource !== `analyze_run default (${h.window_description})`);
  // Unedited runs keep the plotted analyze_run value, including its overrides (80 km/s cap, m3/r500 = 0).
  return { fit, tgrow, vwin, vSource, vmean: vm.mean, n: vm.n, velocity: edited ? vm.mean : p.velocity, edited };
}

// ---------------------------------------------------------------------------------------------
// Plane
// ---------------------------------------------------------------------------------------------
// <v_infall>/v_exp on a diverging scale centred on DATA.v_centre_kms (matplotlib TwoSlopeNorm).
function velocityNorm(values) {
  const centre = DATA.v_centre_kms / DATA.v_exp;
  const low = Math.min(...values, 0.5 * centre), high = Math.max(...values, 1.5 * centre);
  const f = u => u < centre ? 0.5 * (u - low) / (centre - low) : 0.5 + 0.5 * (u - centre) / (high - centre);
  const ticks = [];
  for (let t = Math.ceil(low / 0.2) * 0.2; t <= high + 1e-9; t += 0.2) if (Math.abs(t - centre) > 0.06) ticks.push(t);
  return { f, tickvals: [...ticks, centre].map(f),
           ticktext: [...ticks.map(t => t.toFixed(1)), `${centre.toFixed(2)} (${DATA.v_centre_kms} km/s)`] };
}

function drawPlane() {
  const included = points.filter(p => !isExcluded(p)).map(p => ({ p, s: state(p) }));
  const velocity = colourKey === "velocity";
  const lx = DATA.lines[0].x;
  const traces = DATA.lines.map(l => ({
    x: l.x, y: l.y, mode: "lines", name: l.name, hoverinfo: "skip",
    line: { color: l.colour || "#333", dash: l.dash, width: l.colour ? 2 : 1.5 },
  }));
  traces.push({ x: [], y: [], mode: "markers", hoverinfo: "skip", showlegend: false,  // highlight, see highlight()
                marker: { size: 26, color: "rgba(0,0,0,0)", line: { color: "#1f77b4", width: 3 } } });
  let colour;
  if (velocity) {
    const u = included.map(({ p, s }) => s.velocity / p.v_exp);
    const norm = velocityNorm(u);
    colour = { color: u.map(norm.f), colorscale: DATA.velocity_colourscale, cmin: 0, cmax: 1,
               colorbar: { title: "⟨v<sub>infall</sub>⟩ / v<sub>exp</sub>", tickvals: norm.tickvals, ticktext: norm.ticktext } };
  } else {
    const values = included.map(({ p }) => Math.log10(p.support));
    colour = { color: values, cmin: Math.min(...values), cmax: Math.max(...values),
               colorscale: [[0, "#000004"], [0.25, "#51127c"], [0.5, "#b73779"], [0.75, "#fc8961"], [1, "#fcfdbf"]],
               colorbar: { title: "∇P<sub>eddy</sub>/F<sub>grav</sub>", tickvals: [0.01, 0.1, 1, 10].map(Math.log10),
                           ticktext: ["0.01", "0.1", "1", "10"] } };
  }
  traces.push({
    x: included.map(({ p }) => p.x), y: included.map(({ p }) => p.y), mode: "markers", showlegend: false,
    customdata: included.map(({ p }) => points.indexOf(p)),
    text: included.map(({ p, s }) => `<b>${p.label}</b>${s.edited ? " (edited windows)" : ""}<br>M = ${p.mach.toPrecision(3)}, ` +
      `Fr = ${p.froude.toPrecision(3)}, r<sub>c</sub>/L = ${p.size_ratio.toPrecision(3)}<br>⟨v<sub>infall</sub>⟩ = ` +
      `${s.velocity.toPrecision(3)} km/s = ${(s.velocity / p.v_exp).toPrecision(2)} v<sub>exp</sub>` +
      `<br>∇P<sub>eddy</sub>/F<sub>grav</sub> = ${p.support.toPrecision(3)}<br>${p.group}`),
    hovertemplate: "%{text}<extra></extra>",
    marker: {
      size: 12, symbol: included.map(({ p }) => p.symbol), line: { color: included.map(({ s }) => s.edited ? "#e67300" : "black"),
      width: included.map(({ s }) => s.edited ? 2.5 : 1) }, ...colour,
    },
  });
  const excluded = document.getElementById("showExcluded").checked ? points.filter(isExcluded) : [];
  traces.push({
    x: excluded.map(p => p.x), y: excluded.map(p => p.y), mode: "markers", name: "excluded", showlegend: excluded.length > 0,
    customdata: excluded.map(p => points.indexOf(p)), text: excluded.map(p => `<b>${p.label}</b> (excluded)`),
    hovertemplate: "%{text}<extra></extra>", marker: { size: 11, symbol: "x-thin-open", color: "#999", line: { width: 2, color: "#999" } },
  });
  const ys = points.map(p => p.y);
  return Plotly.react("plane", traces, {
    margin: { l: 70, r: 10, t: 10, b: 60 },
    xaxis: { type: "log", title: DATA.axis_titles[0], range: [Math.log10(Math.min(...lx)), Math.log10(Math.max(...lx))] },
    yaxis: { type: "log", title: DATA.axis_titles[1], range: [Math.log10(0.3 * Math.min(...ys)), Math.log10(3 * Math.max(...ys))] },
    legend: { orientation: "h", y: -0.15, font: { size: 11 } }, hovermode: "closest",
  }, { responsive: true }).then(highlight);
}

function highlight() {
  const p = shown === null ? null : points[shown];
  Plotly.restyle("plane", { x: [p ? [p.x] : []], y: [p ? [p.y] : []] }, [DATA.lines.length]);
}

function drawExcludedList() {
  const list = document.getElementById("excludedList");
  list.innerHTML = "";
  document.getElementById("excludedCount").textContent = `(${settings.excluded.length})`;
  settings.excluded.forEach(run => {
    const p = points.find(q => q.run === run);
    const li = document.createElement("li");
    li.textContent = p ? p.label : run;
    li.title = run;
    const show = document.createElement("button");
    show.textContent = "show";
    show.onclick = () => { if (p) { pinned = points.indexOf(p); shown = null; drawDetail(pinned); } };
    const restore = document.createElement("button");
    restore.textContent = "restore";
    restore.onclick = () => setExcluded(run, false);
    li.append(show, restore);
    list.append(li);
  });
}

function setExcluded(run, excluded) {
  settings.excluded = settings.excluded.filter(r => r !== run);
  if (excluded) settings.excluded.push(run);
  changed();
}

// ---------------------------------------------------------------------------------------------
// Detail panel with the window sliders.
// ---------------------------------------------------------------------------------------------
function finiteMax(values) { return Math.max(...values.filter(v => v !== null)); }

function drawDetail(index, force) {
  if (index === shown && !force) return;
  shown = index;
  highlight();
  const info = document.getElementById("info"), controls = document.getElementById("controls");
  if (index === null) { Plotly.purge("detail"); controls.hidden = true; info.textContent = ""; return; }
  const p = points[index], h = p.history;
  if (!h) { Plotly.purge("detail"); controls.hidden = true; info.textContent = `${p.label}: no history available`; return; }
  const s = state(p);

  const traces = [
    { x: h.t, y: h.log_mass, mode: "lines", name: "log m/m₀", xaxis: "x", yaxis: "y", line: { color: "#1f77b4" } },
    { x: h.t, y: h.v, mode: "lines", name: "v<sub>y</sub>", xaxis: "x", yaxis: "y2", line: { color: "#1f77b4" } },
    { x: h.t, y: h.m_over_mdot, mode: "lines", name: "m/ṁ", xaxis: "x", yaxis: "y3", line: { color: "#1f77b4" } },
  ];
  if (h.v_turb) traces.push({ x: h.t, y: h.v_turb, mode: "lines", name: "v<sub>turb,cold</sub>", xaxis: "x", yaxis: "y4",
                              line: { color: "#1f77b4" } });
  const shapes = [
    { type: "rect", xref: "x", yref: "y domain", x0: s.fit[0], x1: s.fit[1], y0: 0, y1: 1,
      fillcolor: "rgba(214,39,40,0.10)", line: { width: 0 }, layer: "below" },
    { type: "rect", xref: "x", yref: "y3 domain", x0: s.fit[0], x1: s.fit[1], y0: 0, y1: 1,
      fillcolor: "rgba(214,39,40,0.10)", line: { width: 0 }, layer: "below" },
    { type: "rect", xref: "x", yref: "y2 domain", x0: s.vwin[0], x1: s.vwin[1], y0: 0, y1: 1,
      fillcolor: "rgba(255,127,14,0.18)", line: { width: 0 }, layer: "below" },
  ];
  if (isFinite(s.vmean)) shapes.push({ type: "line", xref: "x", yref: "y2", x0: s.vwin[0], x1: s.vwin[1], y0: s.vmean, y1: s.vmean,
                                       line: { color: "#e67300", width: 2.5 } });
  if (isFinite(s.tgrow)) {
    shapes.push({ type: "line", xref: "x domain", yref: "y3", x0: 0, x1: 1, y0: s.tgrow, y1: s.tgrow,
                  line: { color: "#d62728", width: 2, dash: "dash" } });
    const i0 = h.t.findIndex(t => t >= s.fit[0]);
    if (i0 >= 0 && h.log_mass[i0] !== null)
      traces.push({ x: [s.fit[0], s.fit[1]], y: [h.log_mass[i0], h.log_mass[i0] + (s.fit[1] - s.fit[0]) / (s.tgrow * Math.LN10)],
                    mode: "lines", name: "t<sub>grow</sub> slope", xaxis: "x", yaxis: "y", line: { color: "#d62728", dash: "dash", width: 2 } });
  }
  // v_turb panel: driving speed M c_s,hot (M at injection) and sqrt(alpha H g) = (2/5) c_s,hot.
  if (h.v_turb) {
    [[h.v_drive, "#9467bd", "dot", `𝓜c<sub>s,hot</sub> = ${h.v_drive.toPrecision(3)}`],
     [h.v_gravity, "#2ca02c", "dashdot", `√(αHg) = ${h.v_gravity.toPrecision(3)}`]].forEach(([value, colour, dash, text]) => {
      shapes.push({ type: "line", xref: "x domain", yref: "y4", x0: 0, x1: 1, y0: value, y1: value, line: { color: colour, width: 2, dash } });
      traces.push({ x: [h.t[h.t.length - 1]], y: [value], mode: "text", text: [text + " km/s"], textposition: "top left",
                    textfont: { size: 11, color: colour }, xaxis: "x", yaxis: "y4", hoverinfo: "skip" });
    });
  }
  const tgrowText = isFinite(s.tgrow) ? `t<sub>grow</sub> = ${s.tgrow.toPrecision(3)} Myr` : "t<sub>grow</sub>: no growth in range";
  const vMax = finiteMax(h.v.map(v => v === null ? null : Math.abs(v)));
  Plotly.react("detail", traces, {
    title: { text: `<b>${p.label}</b>${isExcluded(p) ? " (excluded)" : ""}  ·  ${tgrowText}  ·  ⟨v⟩ = ${s.velocity.toPrecision(3)} km/s`, font: { size: 14 } },
    margin: { l: 70, r: 10, t: 40, b: 50 }, showlegend: false, shapes,
    xaxis: { title: "t − t<sub>inject</sub> [Myr]", anchor: "y4" },
    yaxis: { domain: [0.79, 1.0], title: "log m/m₀" },
    yaxis2: { domain: [0.535, 0.755], title: "v<sub>y</sub> [km/s]", range: [-1.05 * vMax, 1.05 * vMax], zeroline: true },
    yaxis3: { domain: [0.275, 0.495], title: "m/ṁ [Myr]", type: "log" },
    yaxis4: { domain: [0.0, 0.235], title: "v<sub>turb,cold</sub> [km/s]", type: "log",
              range: h.v_turb ? [0, Math.log10(1.5 * Math.max(finiteMax(h.v_turb), h.v_drive, h.v_gravity, 1))] : undefined },  // floor at 1 km/s
    hovermode: "x",
  }, { responsive: true });

  controls.hidden = false;
  document.getElementById("excludeRun").checked = isExcluded(p);
  setSliders("fit", h, s.fit);
  setSliders("v", h, s.vwin);
  const defaultTgrow = `default ${h.tgrow.toPrecision(3)} Myr (${h.tgrow_method})`;
  document.getElementById("fitNote").innerHTML = (settings.overrides[p.run] || {}).fit
    ? `edited: t<sub>grow</sub> = ${isFinite(s.tgrow) ? s.tgrow.toPrecision(3) + " Myr" : "none (log m not rising)"}; ${defaultTgrow}`
    : `${defaultTgrow}` + (h.tgrow_method === "fit" ? "" : "; shaded range is where the mean of m/ṁ was taken");
  document.getElementById("vNote").innerHTML = `${s.vSource}; ${s.n} samples, mean ${s.vmean.toPrecision(3)} km/s` +
    (s.edited ? "" : (Math.abs(s.vmean - p.velocity) > 1e-6 * Math.max(1, Math.abs(p.velocity))
      ? `; plotted ${p.velocity.toPrecision(3)} km/s (overridden in analyze_run)` : ""));
  info.textContent = p.run;
}

function setSliders(prefix, h, range) {
  const last = h.t.length - 1;
  const i0 = Math.max(0, h.t.findIndex(t => t >= range[0]));
  let i1 = h.t.findIndex(t => t > range[1]);
  i1 = i1 < 0 ? last : Math.max(i0, i1 - 1);
  [[`${prefix}0`, i0], [`${prefix}1`, i1]].forEach(([id, value]) => {
    const input = document.getElementById(id);
    input.min = 0; input.max = last; input.step = 1; input.value = value;
    document.getElementById(id + "v").textContent = `${h.t[value].toPrecision(4)} Myr`;
  });
}

function sliderMoved(prefix, moved) {
  if (shown === null || !points[shown].history) return;
  const p = points[shown], h = p.history;
  const a = document.getElementById(`${prefix}0`), b = document.getElementById(`${prefix}1`);
  let i0 = +a.value, i1 = +b.value;
  if (i1 <= i0) { if (moved === 0) i1 = Math.min(i0 + 1, h.t.length - 1); else i0 = Math.max(i1 - 1, 0); }
  const o = settings.overrides[p.run] = settings.overrides[p.run] || {};
  o[prefix === "fit" ? "fit" : "vwin"] = [h.t[i0], h.t[i1]];
  scheduleChange();
}

function resolvedSettings() {
  // vwin is always written out, so Python needs only the v_y series to reproduce <v_infall>.
  const overrides = {};
  Object.entries(settings.overrides).forEach(([run, o]) => {
    const p = points.find(q => q.run === run);
    if (!p || !p.history || !(o.fit || o.vwin)) return;
    const s = state(p);
    overrides[run] = { ...(o.fit ? { fit: o.fit, tgrow_myr: isFinite(s.tgrow) ? s.tgrow : null } : {}),
                       vwin: s.vwin, v_infall_kms: s.vmean, label: p.label };
  });
  return { excluded: [...settings.excluded].sort(), overrides };
}

// ---------------------------------------------------------------------------------------------
let pending = false;
function scheduleChange() {
  if (pending) return;
  pending = true;
  requestAnimationFrame(() => { pending = false; changed(); });
}

function changed() {
  saveSettings();
  drawExcludedList();
  drawPlane();
  if (shown !== null) drawDetail(shown, true);
}

function flash(text) {
  const status = document.getElementById("status");
  status.textContent = text;
  setTimeout(() => { status.textContent = ""; }, 2500);
}

["fit", "v"].forEach(prefix => [0, 1].forEach(k =>
  document.getElementById(`${prefix}${k}`).addEventListener("input", () => sliderMoved(prefix, k))));
document.getElementById("excludeRun").addEventListener("change", e => setExcluded(points[shown].run, e.target.checked));
document.getElementById("resetRun").addEventListener("click", () => { delete settings.overrides[points[shown].run]; changed(); });
document.getElementById("showExcluded").addEventListener("change", drawPlane);
document.querySelectorAll("input[name=colour]").forEach(input =>
  input.addEventListener("change", () => { colourKey = input.value; drawPlane(); }));
document.getElementById("clearAll").addEventListener("click", () => {
  if (!confirm("Clear every exclusion and edited window on this page?")) return;
  settings = { excluded: [], overrides: {} };
  changed();
});
document.getElementById("export").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(resolvedSettings(), null, 2)], { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = DATA.name + "_settings.json";
  link.click();
  URL.revokeObjectURL(link.href);
});
document.getElementById("copy").addEventListener("click", () => {
  navigator.clipboard.writeText(JSON.stringify(resolvedSettings(), null, 2)).then(() => flash("copied"), () => flash("copy failed"));
});

drawExcludedList();
drawPlane().then(() => {
  const plane = document.getElementById("plane");
  plane.on("plotly_hover", e => { const i = e.points[0].customdata; if (pinned === null && i !== undefined) drawDetail(i); });
  plane.on("plotly_click", e => {
    const i = e.points[0].customdata;
    if (i === undefined) return;
    pinned = pinned === i ? null : i;
    drawDetail(i);
  });
});
</script>
</body>
</html>
"""


def main():
    args = parse_args()
    results = load_or_measure(args.paths, args.cache, args.recompute)

    settings = load_settings(args.settings)
    all_rows, rows = [], []  # every run (for the HTML, which applies settings itself) / after settings
    for item in results:
        coordinates = plane_coordinates(item)
        label = "/".join(Path(item["run"]).parts[-2:])
        if coordinates["mach"] < 1e-3:  # undriven (m0) runs: xi = y = 0
            print(f"{label}: M = {coordinates['mach']:.3g}, undriven, not shown on log axes")
            continue
        row = {
            **coordinates,
            "run": item["run"],
            "label": label,
            "group": item["cloud_size_group"],
            "velocity": float(item["mean_infall_velocity_kms"]),
            "support": float(item["variance_gradient_over_g"]),
        }
        all_rows.append(row)
        print(
            f"{label}: M={coordinates['mach']:.3g} Fr={coordinates['froude']:.3g} "
            f"r_c/L={coordinates['size_ratio']:.3g} xi={coordinates['xi']:.3g} "
            f"y={coordinates['y']:.3g}"
        )
        if item["run"] in settings["excluded"]:
            print(f"  excluded by {args.settings}")
            continue
        window = settings["overrides"].get(item["run"], {}).get("vwin")
        if window:
            row = {**row, "velocity": window_mean_velocity(item, window)}
            print(f"  <v_infall> averaged over t = {window[0]:.4g}--{window[1]:.4g} Myr "
                  f"(from {args.settings}): {row['velocity']:.3g} km/s")
        rows.append(row)

    # Plotted coordinates in args.plane (see PLANES); xi and y hold x and y of that plane.
    xi, y = np.array([plot_xy(row, args.plane) for row in rows]).T
    groups = np.array([row["group"] for row in rows])
    raw_velocity = np.array([row["velocity"] for row in rows])
    v_exp = np.array([row["v_exp"] for row in rows])
    velocity = raw_velocity / v_exp  # <v_infall> / v_exp, v_exp = sqrt(3/5) c_s,hot
    velocity_centre = VINFALL_CENTRE_KMS / np.median(v_exp)
    chi = float(np.median([row["chi"] for row in rows]))
    support = np.array([row["support"] for row in rows])

    stalled = raw_velocity < args.stall_velocity
    # separating_lines puts stalled runs above the line; under --rc-axis they sit below, so the
    # fit is done in -log y and the lines are flipped back.
    sign = -1.0 if args.plane == "rc" else 1.0
    lines = [
        (sign * line_slope, sign * line_intercept, line_margin, line_excluded)
        for line_slope, line_intercept, line_margin, line_excluded
        in separating_lines(np.log10(xi), sign * np.log10(y), stalled)
    ]
    slope, intercept, margin, excluded = lines[0]
    x_symbol = {"xi": r"\xi", "rc": r"(r_{\rm c}/L)", "chi": r"(\chi r_{\rm c}/L)"}[args.plane]
    print(f"Separating lines (non-infalling: <v_infall> < {args.stall_velocity:g} km/s):")
    for line_slope, line_intercept, line_margin, line_excluded in lines:
        print(
            f"  y = {10**line_intercept:.3g} {args.plane}^{line_slope:.3f}  (margin {line_margin:.3f} dex)"
            + "".join(f", misclassifies {rows[index]['label']}" for index in line_excluded)
        )

    proposals = []
    args.proposals = args.proposals or args.coverage > 0
    if args.proposals:
        for run in PROPOSED_RUNS:
            proposals.append({**run, **proposed_coordinates(run)})
            print(
                f"proposed {run['label']}: M={run['mach']:g} r_c={run['r_cloud_pc']:g} pc "
                f"kpeak={run['kpeak']:g} -> r_c/L={proposals[-1]['size_ratio']:.3g} "
                f"xi={proposals[-1]['xi']:.3g} y={proposals[-1]['y']:.3g}"
            )
        args.output = args.output.with_name(args.output.stem + "_proposed" + args.output.suffix)

    measured = []
    for run_dir in args.measured:
        name = "/".join(Path(run_dir).parts[-2:])
        labels = [label for label, family, kpeak, drive, _, pilot in PLANE_RUNS
                  if plane_run_name(label, family, kpeak, drive, pilot) == name]
        point = {**measured_coordinates(run_dir), "label": labels[0] if labels else name}
        predicted = [run for run in proposals if run["label"] == point["label"]]
        if predicted:
            point["predicted"] = (predicted[0]["xi"], predicted[0]["y"])
        measured.append(point)
        print(
            f"measured {point['label']} ({name}): M={point['mach']:.3f} xi={point['xi']:.4g} y={point['y']:.4g}"
            + (f" (predicted xi={point['predicted'][0]:.4g} y={point['predicted'][1]:.4g})" if predicted else "")
        )

    coverage = []
    if args.coverage:
        coverage = coverage_runs(
            np.concatenate([xi, [run["xi"] for run in proposals]]),
            np.concatenate([y, [run["y"] for run in proposals]]),
            args.coverage,
        )
        for run in coverage:
            print(
                f"coverage {run['label']}: {run['family']} (r_c={FAMILIES[run['family']]['r_cloud']:g} pc) "
                f"kpeak={run['kpeak']:g} M={run['mach']:g} -> xi={run['xi']:.3g} y={run['y']:.3g} "
                f"(gap {run['gap']:.2f} dex)"
            )
        args.output = args.output.with_name(args.output.stem.replace("_proposed", "") + "_coverage" + args.output.suffix)

    mach = np.array([row["mach"] for row in rows])
    mach_norm = LogNorm(vmin=mach.min(), vmax=mach.max())
    panels = [
        (velocity, VINFALL_CMAP,
         TwoSlopeNorm(vcenter=velocity_centre, vmin=min(np.nanmin(velocity), 0.5 * velocity_centre),
                      vmax=max(np.nanmax(velocity), 1.5 * velocity_centre)),
         rf"$\langle v_{{\rm infall}}\rangle / v_{{\rm exp}}$,  $v_{{\rm exp}}=\sqrt{{3/5}}\,c_{{s,\rm hot}}"
         rf"={np.median(v_exp):.0f}$ km/s (centre: {VINFALL_CENTRE_KMS:g} km/s)",
         None, None),
        (support, "magma", LogNorm(vmin=np.nanmin(support), vmax=np.nanmax(support)),
         r"$\left.\nabla P_{\rm eddy}\right|_{r_{\rm cloud}}/F_{\rm grav}$",
         [0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"]),
    ]
    if args.mach_panel:  # each run is compared with the linear-model line of its own colour
        panels.append((mach, MACH_CMAP, mach_norm, r"$\mathcal{M}$", None, None))
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 5.5), sharey=True, constrained_layout=True)
    spec = PLANES[args.plane]
    args.output = args.output.with_name(
        args.output.stem + spec["suffix"] + ("_mach" if args.mach_panel else "") + args.output.suffix
    )
    l_chi_x = spec["l_chi_x"](chi) if spec["l_chi_x"] else None  # x of the line L = chi r_c
    for run in proposals + coverage + measured:
        run["plot_x"], run["plot_y"] = plot_xy(run, args.plane)
    all_xi = np.concatenate([xi, [run["plot_x"] for run in proposals + coverage + measured]])
    all_y = np.concatenate([y, [run["plot_y"] for run in proposals + coverage + measured]])
    x_range = [0.5 * all_xi.min(), 2.0 * all_xi.max()]
    if l_chi_x:  # keep L = chi r_c in view
        x_range = [min(x_range[0], 0.5 * l_chi_x), max(x_range[1], 2.0 * l_chi_x)]
    xi_line = np.geomspace(*x_range, 200)
    y_range = (0.3 * all_y.min(), 3.0 * all_y.max())
    # In the xi plane L = chi r_c is not one line: y = chi^{2/3} (H/r_c) xi^2 depends on H/r_c.
    # Draw it for every H/r_c shared by at least L_CHI_MIN_RUNS plotted runs (the cloud-size families).
    l_chi_y = lambda x, h_over_r: chi**(2.0 / 3.0) * h_over_r * x**2
    l_chi_families = []
    if args.plane == "xi":
        h_values = [float(f"{row['froude'] / (row['mach'] * row['size_ratio']):.3g}") for row in rows]
        for h_over_r in sorted(set(h_values)):
            if h_values.count(h_over_r) < L_CHI_MIN_RUNS:
                continue
            # label where the line leaves the top of the panel, or at the right edge
            label_x = min(xi_line[-1], np.sqrt(y_range[1] / 2.0 / l_chi_y(1.0, h_over_r)))
            l_chi_families.append((h_over_r, label_x))
    for ax, (values, cmap, norm, colour_label, ticks, tick_labels) in zip(axes, panels):
        for group, marker in GROUP_MARKERS.items():
            selected = groups == group
            if not np.any(selected):
                continue
            scatter = ax.scatter(
                xi[selected], y[selected], c=values[selected], cmap=cmap, norm=norm,
                marker=marker, s=70, linewidths=0.7, edgecolors="black", zorder=3,
            )
        colorbar = fig.colorbar(scatter, ax=ax, pad=0.02)
        if ticks is not None:
            colorbar.set_ticks(ticks)
            colorbar.set_ticklabels(tick_labels)
            colorbar.minorticks_off()
        colorbar.set_label(colour_label)

        ax.axhline(spec["cube_root"](args.cube_root_const), color="0.2", ls="--", lw=1.6, zorder=1)
        # Linear model Fr = chi r_c/L.
        if not spec["per_mach"]:
            ax.plot(xi_line, spec["linear"](xi_line, chi), color="0.2", ls="-", lw=1.6, zorder=1)
        elif args.mach_panel:  # only in the M panel, one line per M in the colour of that M
            if values is mach:
                for line_mach in MACH_PANEL_LINES:
                    if not mach_norm.vmin / 1.5 <= line_mach <= 1.5 * mach_norm.vmax:
                        continue
                    colour = plt.get_cmap(MACH_CMAP)(mach_norm(line_mach))
                    ax.plot(xi_line, spec["linear"](xi_line, chi, line_mach), color=colour, ls="-", lw=1.6, zorder=1)
                    ax.annotate(
                        rf"$\mathcal{{M}}={line_mach:g}$", (xi_line[-1], spec["linear"](xi_line[-1], chi, line_mach)),
                        xytext=(-4, 3), textcoords="offset points", ha="right", va="bottom",
                        fontsize=8, color=colour, zorder=1,
                    )
        else:  # one line per Mach number
            for mach in RC_AXIS_LINEAR_MACH:
                ax.plot(xi_line, spec["linear"](xi_line, chi, mach), color="0.2", ls="-", lw=1.2, zorder=1)
                ax.annotate(
                    rf"$\mathcal{{M}}={mach:g}$", (xi_line[-1], spec["linear"](xi_line[-1], chi, mach)),
                    xytext=(-4, 3), textcoords="offset points", ha="right", va="bottom",
                    fontsize=8, color="0.2", zorder=1,
                )
        if l_chi_x:
            ax.axvline(l_chi_x, color="C2", ls=":", lw=1.8, zorder=1)
        for h_over_r, label_x in l_chi_families:  # xi plane: L = chi r_c is y = chi^{2/3} (H/r_c) xi^2
            ax.plot(xi_line, l_chi_y(xi_line, h_over_r), color="C2", ls=":", lw=1.6, zorder=1)
            ax.annotate(rf"$H/r_{{\rm c}}={h_over_r:.4g}$", (label_x, l_chi_y(label_x, h_over_r)),
                        xytext=(-3, 2), textcoords="offset points", ha="right", va="bottom",
                        fontsize=8, color="C2", rotation=0, zorder=1)
        if proposals and len(lines) > 1:
            alt_slope, alt_intercept = lines[1][:2]
            ax.plot(xi_line, 10**alt_intercept * xi_line**alt_slope, color="0.5", ls="-.", lw=1.6, zorder=2)
        for run in proposals:
            ax.scatter(
                run["plot_x"], run["plot_y"], marker=GROUP_MARKERS[run["group"]], s=90,
                facecolors="white", edgecolors="C0", linewidths=1.6, zorder=5,
            )
            ax.annotate(
                run["label"], (run["plot_x"], run["plot_y"]), xytext=(6, 4),
                textcoords="offset points", fontsize=9, color="C0", weight="bold", zorder=5,
            )
        if coverage:
            for family, colour in COVERAGE_COLOURS.items():
                ax.add_patch(Polygon(family_region(family), closed=True, facecolor=colour,
                                     edgecolor=colour, alpha=0.08, lw=1.0, zorder=0))
        for point in measured:
            ax.scatter(
                point["plot_x"], point["plot_y"], marker="h", s=150, facecolors="none",
                edgecolors="black", linewidths=1.8, zorder=7,
            )
        for run in coverage:
            ax.scatter(
                run["xi"], run["y"], marker="*", s=170, facecolors=COVERAGE_COLOURS[run["family"]],
                edgecolors="black", linewidths=0.7, zorder=6,
            )
            ax.annotate(
                run["label"], (run["xi"], run["y"]), xytext=(6, -10),
                textcoords="offset points", fontsize=8, weight="bold", zorder=6,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(xi_line[0], xi_line[-1])
        ax.set_ylim(*y_range)
        ax.set_xlabel(spec["xlabel"])
        ax.grid(alpha=0.25, which="both")

    axes[0].set_ylabel(spec["ylabel"])
    handles = [
        Line2D([], [], color="0.2", ls="--", lw=1.6,
               label=rf"cube-root: $\mathcal{{M}}\mathrm{{Fr}}={args.cube_root_const:g}\,(r_{{\rm c}}/L)^{{1/3}}$"),
        Line2D([], [], color="0.2", ls="-", lw=1.6,
               label=rf"linear: $\mathrm{{Fr}}=\chi\,r_{{\rm c}}/L$, $\chi={chi:g}$"
                     + spec["linear_label"] + (r" (per $\mathcal{M}$, right panel)" if args.mach_panel and spec["per_mach"] else "")),
    ] + [
        Line2D([], [], color="C2", ls=":", lw=1.8, label=r"$L=\chi\,r_{\rm c}$"
               + (r": $y=\chi^{2/3}(H/r_{\rm c})\,\xi^2$, per family" if l_chi_families else ""))
        for _ in ([1] if l_chi_x or l_chi_families else [])
    ] + [
        Line2D([], [], color="0.5", ls="-.", lw=1.6,
               label=rf"alternative boundary: $y={10**lines[1][1]:.2g}\,{x_symbol}^{{{lines[1][0]:.2f}}}$")
        for _ in ([1] if proposals and len(lines) > 1 else [])
    ] + [
        Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="C0",
               markeredgewidth=1.6, markersize=9, label="submitted runs")
        for _ in proposals[:1]
    ] + [
        Line2D([], [], marker="h", ls="", markerfacecolor="none", markeredgecolor="black",
               markeredgewidth=1.8, markersize=11, label="measured position (outcome pending)")
        for _ in measured[:1]
    ] + [
        Patch(facecolor=colour, edgecolor=colour, alpha=0.25,
              label=rf"reachable, $r_{{\rm cl}}={FAMILIES[family]['r_cloud']:g}$ pc; $\star$ suggested")
        for family, colour in COVERAGE_COLOURS.items() if coverage
    ] + [
        Line2D([], [], marker=marker, ls="", color="0.7", markeredgecolor="black",
               markersize=8, label=GROUP_LABELS[group])
        for group, marker in GROUP_MARKERS.items() if np.any(groups == group)
    ]
    fig.legend(handles=handles, fontsize=9, loc="outside lower center", ncol=4)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    print(f"Saved {args.output}")

    if args.html:
        model_lines = [{"x": [xi_line[0], xi_line[-1]], "y": [spec["cube_root"](args.cube_root_const)] * 2,
                        "dash": "dash", "name": "cube-root"}]
        if spec["per_mach"]:
            model_lines += [
                {"x": xi_line.tolist(), "y": spec["linear"](xi_line, chi, mach).tolist(),
                 "dash": "solid", "name": f"linear Fr = χ r<sub>c</sub>/L, M = {mach:g}"}
                for mach in RC_AXIS_LINEAR_MACH
            ]
        else:
            model_lines.append({"x": xi_line.tolist(), "y": spec["linear"](xi_line, chi).tolist(), "dash": "solid",
                                "name": f"linear: Fr = χ r<sub>c</sub>/L, y = χ ξ, χ = {chi:g}"})
        if l_chi_x:
            model_lines.append({"x": [l_chi_x] * 2, "y": [1e-8, 1e8], "dash": "dot", "name": "L = χ r<sub>c</sub>",
                                "colour": "#2ca02c"})
        model_lines += [
            {"x": xi_line.tolist(), "y": l_chi_y(xi_line, h_over_r).tolist(), "dash": "dot",
             "name": f"L = χ r<sub>c</sub>, H/r<sub>c</sub> = {h_over_r:.4g}", "colour": "#2ca02c"}
            for h_over_r, _ in l_chi_families
        ]
        axis_titles = spec["html_titles"]
        write_html(args.output.with_suffix(".html"), all_rows, args, model_lines, axis_titles, settings)


if __name__ == "__main__":
    main()
