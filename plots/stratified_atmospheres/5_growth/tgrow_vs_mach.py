"""Fitted cloud growth time t_grow against injection Mach number and against r_cl / H.

t_grow and its error come from the fitted-t_grow regime-plane cache written by
mach_support_regime_plane.py (a straight-line fit to log m over the exponential-growth
phase; the error is half the difference between fits to the two halves of that range).
H = c_s,hot^2 / g and r_cl are read from the input stored in each run's first snapshot.
Excluded runs and hand-set t_grow fit windows come from the settings exported from the
mach_support_regime_plane.py .html page (details_run_overview_plot.json); t_grow from a hand-set
window has no half-range error, so it is drawn without an error bar.

--html also writes an interactive version of the t_grow-Mach panel: hovering over (or clicking)
a point shows how its t_grow was estimated (log m with the fit range and fits, and m/mdot with
the running median and the threshold that sets where the fit starts). A second panel shows the
cold-gas (T < sqrt(T_cloud T_hot), or T < --t-cold) surface area --area-tgrow t_grow after injection over 4 pi r_cl^2,
measured from the nearest snapshot and cached in --area-cache, and a third v_mix = mdot / (A rho_hot)
at the same snapshot: mdot = m_cold / (m/mdot) with the smoothed m/mdot of the mass history, and A rho_hot =
sum(dA rho_hot(y)) over the cold surface. rho_hot(y), the mean density of T > HOT_FRACTION T_hot gas in each x2 cell
layer, is also the reference of the cold-gas overdensities chi = rho / rho_hot(y), so the stratification drops out.
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import json
import pickle
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from scipy.ndimage import label, median_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import mach_support_regime_plane as plane
import utils as ut
from cooling import get_c_s, get_t_cool_cgs

PLOTS_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = Path.home() / "Analysis" / "mach_support_10snap_vs_infall_tgrowfit.pkl"
DEFAULT_SETTINGS = PLOTS_DIR / "common" / "details_run_overview_plot.json"
GROUP_MARKERS = {"r50_r10": "s", "r500": "o", "r5000": "D"}
GROUP_LABELS = {"r50_r10": r"$r_{\rm cl}=5$--$50$ pc", "r500": r"$r_{\rm cl}=500$ pc", "r5000": r"$r_{\rm cl}=5000$ pc"}
# Runs measured here (not taken from --cache) and drawn for comparison, the i-th in COMPARE_COLOURS[i]; left out of the fits.
DEFAULT_COMPARE = ["/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100/m0.8/r500_t1e4_cube768",
                   "/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100/m0.5/r500_t1e4_cube768_wide"]
COMPARE_COLOURS = ["#d62728", "#ff7f0e", "#e377c2", "#8c564b", "#7f7f7f"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS,
                        help="Exclusions and t_grow fit windows exported from the .html page")
    parser.add_argument("--output", type=Path, default=figure_dir(__file__, "tgrow_fit") / "tgrow_vs_mach_and_rcl_over_H.png")
    parser.add_argument("--html", action="store_true",
                        help="Also write an interactive t_grow-Mach page (<output>.html) showing each run's t_grow fit")
    parser.add_argument("--area-tgrow", type=float, default=3.0,
                        help="--html: measure the cold-gas area this many t_grow after injection (default: 3)")
    parser.add_argument("--area-cache", type=Path, default=None,
                        help="--html: cache of cold-gas areas measured from snapshots (default: one per --t-cold)")
    parser.add_argument("--t-cold", type=float, default=None,
                        help="--html: cold-gas cut in K for the snapshot measurements (default: sqrt(T_cloud T_hot)); "
                             "the t_grow fits use the history cold mass (T <= 2 T_cloud) either way")
    parser.add_argument("--compare", nargs="*", default=DEFAULT_COMPARE, metavar="RUN_DIR",
                        help="Runs to measure and draw in their own colours for comparison "
                             "(default: the m0.8/r500_t1e4 768^3 cube and the m0.5 wide 768^3 cube)")
    args = parser.parse_args()
    if args.area_cache is None:
        args.area_cache = (DEFAULT_AREA_CACHE if args.t_cold is None else
                           DEFAULT_AREA_CACHE.with_name(f"{DEFAULT_AREA_CACHE.stem}_tcold{args.t_cold:g}.pkl"))
    return args


HTML_MAX_SAMPLES = 3000  # per-run histories are thinned beyond this many points
T1_FACTOR = np.sqrt(3.0 / 5.0)  # t_1 = T1_FACTOR c_s,hot / g (flow_props.py draws (2/5) c_s,hot / g)


def growth_timescales(run, mach, p_th_cold=None):
    """t_1 = sqrt(3/5) c_s,hot / g and t_2 = chi (t_cool r_cl / (M c_s,hot))^1/2 in Myr, as in
    flow_props.py (t_cool of the cloud at T_cloud), and the length l_cool = c_s,cold (t_cool r_cl / (M c_s,hot))^1/2
    in pc (c_s,cold at T_cloud) with t_cool at T_cloud and the density m_bar p_th_cold / (k_B T_cloud) set by the cold
    gas's thermal pressure p_th_cold [erg cm^-3]; t_2 is None for an undriven run, l_cool also without p_th_cold."""
    sim = plane.StratifiedBox(str(Path(run) / "strat.in"), dir=str(run))
    cs_hot = get_c_s(sim.T_base)
    myr = 3.15576e13
    t1 = T1_FACTOR * cs_hot / abs(sim.g) / myr
    if mach <= 1e-3:
        return float(t1), None, None
    lambda_units = sim._get_lambda_units()
    root = lambda t_cool: np.sqrt(t_cool * sim.r_cloud_inserted * sim.code_length_cgs / (mach * cs_hot))
    t2 = sim.chi * root(get_t_cool_cgs(sim.cloud_rho, sim.T_cloud, sim.mbar) * lambda_units) / myr
    if not p_th_cold or not np.isfinite(p_th_cold):
        return float(t1), float(t2), None
    rho_cold = p_th_cold * sim.mbar / (ut.constants.kb * sim.T_cloud)
    t_cool = get_t_cool_cgs(rho_cold, sim.T_cloud, sim.mbar) * lambda_units
    return float(t1), float(t2), float(get_c_s(sim.T_cloud) * root(t_cool) / 3.0857e18)


def turbulent_buoyant_timescale(run, mach, rcl_over_H):
    """t_3 = chi (t_cool r_cl / (c_s,hot (M (L/r_cl)^0.3 + (r_cl/H)^1/2)))^1/2 in Myr, with t_cool of the cloud at
    T_cloud as in t_2 and L = L_x1 / kpeak; defined also for an undriven run (M = 0)."""
    sim = plane.StratifiedBox(str(Path(run) / "strat.in"), dir=str(run))
    reader = sim.reader.get
    drive_over_rcl = ((float(reader("parthenon/mesh", "x1max")) - float(reader("parthenon/mesh", "x1min")))
                      / float(reader("problem/turbulence", "kpeak")) / sim.r_cloud_inserted)
    t_cool = get_t_cool_cgs(sim.cloud_rho, sim.T_cloud, sim.mbar) * sim._get_lambda_units()
    velocity = get_c_s(sim.T_base) * (mach * drive_over_rcl**0.3 + np.sqrt(rcl_over_H))
    return float(sim.chi * np.sqrt(t_cool * sim.r_cloud_inserted * sim.code_length_cgs / velocity) / 3.15576e13)


def cloud_cooling_length(run, mach):
    """l_cool = c_s,cold (t_cool r_cl / (M c_s,hot))^1/2 in pc, i.e. c_s,cold t_2 / chi, with t_cool of the cloud
    at its initial density and T_cloud as in t_2; None for an undriven run."""
    if mach <= 1e-3:
        return None
    sim = plane.StratifiedBox(str(Path(run) / "strat.in"), dir=str(run))
    t_cool = get_t_cool_cgs(sim.cloud_rho, sim.T_cloud, sim.mbar) * sim._get_lambda_units()
    root = np.sqrt(t_cool * sim.r_cloud_inserted * sim.code_length_cgs / (mach * get_c_s(sim.T_base)))
    return float(get_c_s(sim.T_cloud) * root / 3.0857e18)


DEFAULT_AREA_CACHE = Path.home() / "Analysis" / "tgrow_vs_mach_cold_area.pkl"
# A staircase (cell-face) surface overestimates the area of an isotropically oriented one by
# <|n_x| + |n_y| + |n_z|> = 3/2.
FACE_AREA_CORRECTION = 1.5


def primitive_snapshots(run):
    """(number, path, time) of every primitive snapshot of a run, in time order."""
    snapshots = []
    for path in Path(run).glob("out/parthenon.prim.[0-9]*.phdf"):
        with h5py.File(path, "r") as handle:
            snapshots.append((int(path.name.split(".")[-2]), path, float(handle["Info"].attrs["Time"])))
    if not snapshots:
        raise FileNotFoundError(f"no primitive snapshots in {run}/out")
    return sorted(snapshots, key=lambda snapshot: snapshot[2])


HOT_FRACTION = 0.5  # hot gas: T > HOT_FRACTION T_hot
MIN_CLUMP_CELLS = 8  # clumps of at least this many cells are also counted separately
SHELL_CELLS = 3  # "surrounding" hot gas: within this many cells (face steps) of the cold gas


def grow_mask(mask, steps):
    """mask grown by `steps` face-neighbour steps (no wrap-around at the domain edges)."""
    grown = mask.copy()
    for _ in range(steps):
        previous = grown.copy()
        for axis in range(3):
            lower = [slice(None)] * 3
            upper = [slice(None)] * 3
            lower[axis], upper[axis] = slice(None, -1), slice(1, None)
            grown[tuple(upper)] |= previous[tuple(lower)]
            grown[tuple(lower)] |= previous[tuple(upper)]
    return grown


def count_clumps(cold, rho):
    """Connected cold regions (face, edge and corner neighbours, as in clumps/clump_vel.py), with regions
    touching across the periodic x1 and x3 sides (axes 2 and 0) merged through face neighbours.
    Returns (all clumps, clumps of at least MIN_CLUMP_CELLS cells, mass-weighted effective number of
    clumps 1 / sum(f_i^2) with f_i the fraction of the cold mass in clump i)."""
    labels, count = label(cold, structure=np.ones((3, 3, 3), dtype=int))
    if count == 0:
        return 0, 0, 0.0
    pairs = []
    for axis in (0, 2):
        first, last = np.take(labels, 0, axis=axis).ravel(), np.take(labels, -1, axis=axis).ravel()
        both = (first > 0) & (last > 0)
        pairs.append(np.stack([first[both], last[both]]))
    pairs = np.concatenate(pairs, axis=1)
    graph = coo_matrix((np.ones(pairs.shape[1]), (pairs[0], pairs[1])), shape=(count + 1, count + 1))
    _, merged = connected_components(graph, directed=False)
    clump = merged[labels[cold]]
    cells = np.bincount(clump)
    mass = np.bincount(clump, weights=rho[cold].astype(np.float64))[cells > 0]
    cells = cells[cells > 0]
    fractions = mass / mass.sum()
    return int(len(cells)), int(np.count_nonzero(cells >= MIN_CLUMP_CELLS)), float(1.0 / np.sum(fractions**2))


def cold_surface(snapshot, sim, t_cold=None):
    """Cold gas (T < t_cold, by default sqrt(T_cloud T_hot)) on a uniform grid, in code units: surface area (cell faces
    between cold and other cells, divided by FACE_AREA_CORRECTION), volume, mass, mass-weighted height
    x2, and the mean density of hot gas (T > HOT_FRACTION T_hot) in the x2 cell layer at that height; and, against the
    hot-gas profile rho_hot(y) (that mean in every x2 layer), the mass- and volume-weighted mean and median of
    rho / rho_hot(y) over the cold cells and sum(dA rho_hot(y)) over the cold surface."""
    velocity_unit = sim.code_length_cgs / sim.code_time_cgs
    to_cut = ut.constants.kb / sim.mbar / velocity_unit**2  # temperature -> P/rho in code units
    cold_cut = (np.sqrt(sim.T_cloud * sim.T_base) if t_cold is None else t_cold) * to_cut
    hot_cut = HOT_FRACTION * sim.T_base * to_cut
    mesh = lambda key: float(sim.reader.get("parthenon/mesh", key))
    with h5py.File(snapshot, "r") as handle:
        info = handle["Info"].attrs
        if "Levels" in handle and np.any(handle["Levels"][()] != 0):
            raise ValueError("AMR levels are not supported by the cold-area measurement")
        n3, n2, n1 = map(int, info["MeshBlockSize"][::-1])
        root = tuple(map(int, info["RootGridSize"][::-1]))
        dx = [(mesh(f"x{axis}max") - mesh(f"x{axis}min")) / count for axis, count in zip((3, 2, 1), root)]
        x2 = mesh("x2min") + (np.arange(root[1]) + 0.5) * dx[1]
        cold = np.zeros(root, dtype=bool)
        density = np.zeros(root, dtype=np.float32)  # for the clump masses
        cold_mass = cold_mass_x2 = cold_rho2 = cold_pressure = cold_pressure_mass = 0.0
        hot_rho, hot_count = np.zeros(root[1]), np.zeros(root[1])
        prim = handle["prim"]
        for block, location in enumerate(handle["LogicalLocations"][()]):
            i, j, k = (int(value) for value in location)
            rho, pressure = prim[block, 0], prim[block, 4]
            block_cold = pressure < cold_cut * rho
            hot = pressure > hot_cut * rho
            cold[k * n3:(k + 1) * n3, j * n2:(j + 1) * n2, i * n1:(i + 1) * n1] = block_cold
            density[k * n3:(k + 1) * n3, j * n2:(j + 1) * n2, i * n1:(i + 1) * n1] = rho
            rows = slice(j * n2, (j + 1) * n2)
            cold_rho = np.where(block_cold, rho, 0.0).sum(axis=(0, 2), dtype=np.float64)
            cold_mass += cold_rho.sum()
            cold_mass_x2 += (cold_rho * x2[rows]).sum()
            cold_rho2 += float(np.square(rho[block_cold], dtype=np.float64).sum())
            cold_pressure += float(pressure[block_cold].sum(dtype=np.float64))
            cold_pressure_mass += float((rho[block_cold] * pressure[block_cold]).sum(dtype=np.float64))
            hot_rho[rows] += np.where(hot, rho, 0.0).sum(axis=(0, 2), dtype=np.float64)
            hot_count[rows] += hot.sum(axis=(0, 2))
        # Hot-gas density profile rho_hot(y): mean of the hot cells in each x2 layer, interpolated over layers
        # without hot gas. The overdensities and v_mix compare each cold cell (face) with rho_hot at its height.
        has_hot = hot_count > 0
        rho_hot_y = (np.interp(np.arange(root[1]), np.flatnonzero(has_hot), hot_rho[has_hot] / hot_count[has_hot])
                     if has_hot.any() else np.full(root[1], np.nan))
        # Second pass: hot gas within SHELL_CELLS cells of the cold gas, and rho / rho_hot(y) of the cold cells.
        shell = grow_mask(cold, SHELL_CELLS) & ~cold
        shell_rho = shell_count = 0.0
        chi_cells, mass_cells = [], []
        for block, location in enumerate(handle["LogicalLocations"][()]):
            i, j, k = (int(value) for value in location)
            where = (slice(k * n3, (k + 1) * n3), slice(j * n2, (j + 1) * n2), slice(i * n1, (i + 1) * n1))
            near, block_cold = shell[where], cold[where]
            if not near.any() and not block_cold.any():
                continue
            rho, pressure = prim[block, 0], prim[block, 4]
            hot = near & (pressure > hot_cut * rho)
            shell_rho += float(rho[hot].sum(dtype=np.float64))
            shell_count += float(np.count_nonzero(hot))
            if block_cold.any():
                _, rows, _ = np.nonzero(block_cold)
                mass_cells.append(rho[block_cold].astype(np.float64))
                chi_cells.append(mass_cells[-1] / rho_hot_y[j * n2 + rows])
        del shell
    chi = np.concatenate(chi_cells) if chi_cells else np.zeros(0)
    cell_mass = np.concatenate(mass_cells) if mass_cells else np.zeros(0)
    del chi_cells, mass_cells
    weighted_median = lambda values, weights: (float(values[np.argsort(values)][np.searchsorted(
        np.cumsum(weights[np.argsort(values)]) / weights.sum(), 0.5)]) if values.size else np.nan)
    # Cold-surface faces at each height (x1 and x3 faces in their layer, x2 faces between two layers),
    # weighted by rho_hot there: sum(dA rho_hot(y)), the denominator of v_mix = mdot / (A rho_hot).
    face_rows = [np.count_nonzero(np.diff(cold, axis=axis), axis=tuple(a for a in range(3) if a != 1))
                 for axis in (0, 2)]
    x2_faces = np.count_nonzero(np.diff(cold, axis=1), axis=(0, 2))
    area_rho_hot = (sum(rows * dx[(axis + 1) % 3] * dx[(axis + 2) % 3] for axis, rows in zip((0, 2), face_rows)) @ rho_hot_y
                    + x2_faces * dx[2] * dx[0] @ (0.5 * (rho_hot_y[1:] + rho_hot_y[:-1]))) / FACE_AREA_CORRECTION
    faces = [np.count_nonzero(np.diff(cold, axis=axis)) for axis in range(3)]
    area = sum(count * dx[(axis + 1) % 3] * dx[(axis + 2) % 3] for axis, count in enumerate(faces)) / FACE_AREA_CORRECTION
    cell = dx[0] * dx[1] * dx[2]
    height = cold_mass_x2 / cold_mass if cold_mass > 0.0 else np.nan
    row = int(np.clip(np.searchsorted(x2, height), 0, root[1] - 1)) if np.isfinite(height) else None
    clumps, large_clumps, clumps_eff = count_clumps(cold, density)
    del density
    return {
        "clumps": clumps, "large_clumps": large_clumps, "clumps_eff": clumps_eff,
        "area": float(area), "volume": float(np.count_nonzero(cold) * cell), "mass": float(cold_mass * cell),
        "height": float(height),
        "rho_hot": float(hot_rho[row] / hot_count[row]) if row is not None and hot_count[row] > 0 else np.nan,
        "rho_hot_shell": shell_rho / shell_count if shell_count > 0 else np.nan,
        # Mass-weighted mean cold density, sum(rho^2) / sum(rho), in code units.
        "rho_cold_mass_weighted": cold_rho2 / cold_mass if cold_mass > 0.0 else np.nan,
        # Volume- and mass-weighted mean thermal pressure of the cold cells, in code units.
        "p_th_cold_volume": cold_pressure / np.count_nonzero(cold) if cold.any() else np.nan,
        "p_th_cold_mass": cold_pressure_mass / cold_mass if cold_mass > 0.0 else np.nan,
        # Against the profile rho_hot(y): chi = rho / rho_hot(y) per cold cell, its mass- and volume-weighted
        # means and medians, and sum(dA rho_hot(y)) over the cold surface (code units).
        "chi_mass_profile": float((cell_mass * chi).sum() / cell_mass.sum()) if chi.size else np.nan,
        "chi_volume_profile": float(chi.mean()) if chi.size else np.nan,
        "chi_median_mass_profile": weighted_median(chi, cell_mass),
        "chi_median_volume_profile": float(np.median(chi)) if chi.size else np.nan,
        "area_rho_hot_profile": float(area_rho_hot),
    }


FIT_START_ORIGIN_GROUPS = ("r500", "r5000")  # count --area-tgrow from the t_grow fit-window start


def cold_area_at(item, tgrow_myr, tgrow_multiple, cache, save, t_cold=None):
    """Cold-gas area over 4 pi r_cl^2 at injection (first snapshot holding the cloud) and at
    tgrow_multiple t_grow after a time origin (closest snapshot), plus the area of a sphere holding the
    same cold volume; measured areas are cached by snapshot and save() is called after each new one.
    The origin is the start of the t_grow fit window for clouds in FIT_START_ORIGIN_GROUPS, whose growth
    starts well after injection, and injection otherwise."""
    run = item["run"]
    sim = plane.StratifiedBox(str(Path(run) / "strat.in"), dir=str(run))
    myr_per_code = sim.code_time_cgs / 3.15576e13
    injection = item["injection_time_code"]
    sphere = 4.0 * np.pi * sim.r_cloud_inserted**2
    snapshots = primitive_snapshots(run)
    origin = item["fit_start"] if item["group"] in FIT_START_ORIGIN_GROUPS else 0.0
    target = injection + (origin + tgrow_multiple * tgrow_myr) / myr_per_code
    after_injection = [snapshot for snapshot in snapshots if snapshot[2] >= injection - 1e-6 * max(1.0, abs(injection))]
    if not after_injection:
        raise ValueError("no snapshot after injection")
    def measured(number, path, full=False):
        # Older cache entries lack the mass and hot-gas density ((area, volume) tuples), the clump counts,
        # the surrounding hot-gas density, the mass-weighted cold density, the effective clump number, the
        # comparisons with the hot-gas profile rho_hot(y) or the cold thermal pressure.
        if (run, number) not in cache or (full and (isinstance(cache[(run, number)], tuple)
                                                    or "p_th_cold_volume" not in cache[(run, number)])):
            cache[(run, number)] = cold_surface(path, sim, t_cold)
            save()
            print(f"{run}: snapshot {number}: A_cold / 4 pi r_cl^2 = {cache[(run, number)]['area'] / sphere:.3g}")
        value = cache[(run, number)]
        return {"area": value[0], "volume": value[1]} if isinstance(value, tuple) else value

    # Some outputs written at the stored injection time do not hold the cloud yet: take the first with cold gas.
    initial = next((snapshot for snapshot in after_injection[:3] if measured(*snapshot[:2])["area"] > 0.0), after_injection[0])
    late = min(after_injection, key=lambda snapshot: abs(snapshot[2] - target))
    result = {"t_target": origin + tgrow_multiple * tgrow_myr, "t_origin": origin,
              "origin": "fit start" if item["group"] in FIT_START_ORIGIN_GROUPS else "injection"}
    for key, (number, path, time) in (("initial", initial), ("late", late)):
        value = measured(number, path, full=key == "late")
        result[key] = {
            "snapshot": number, "t": float((time - injection) * myr_per_code),
            "area": value["area"] / sphere,
            "volume": value["volume"] / (4.0 / 3.0 * np.pi * sim.r_cloud_inserted**3),
            "volume_sphere_area": 4.0 * np.pi * (3.0 * value["volume"] / (4.0 * np.pi))**(2 / 3) / sphere,
        }
    # Code-unit pieces of v_mix = mdot / sum(dA rho_hot(y)) over the cold surface; the rate comes from the mass
    # history in write_html. rho_hot is the surface-weighted mean of the hot-gas profile, sum(dA rho_hot(y)) / A.
    value = measured(*late[:2], full=True)
    rho_hot_surface = value["area_rho_hot_profile"] / value["area"] if value["area"] > 0.0 else np.nan
    result["late"].update(clumps=value["clumps"], large_clumps=value["large_clumps"], clumps_eff=value["clumps_eff"],
                          mass_code=value["mass"], area_code=value["area"], rho_hot_code=rho_hot_surface,
                          height_kpc=value["height"] * sim.code_length_cgs / 3.0857e21,
                          km_s_per_code=sim.code_length_cgs / sim.code_time_cgs / 1e5,
                          rho_hot_cgs=rho_hot_surface * sim.code_mass_cgs / sim.code_length_cgs**3)
    # Overdensity of each cold cell over the hot gas at its own height, chi = rho / rho_hot(y) (the hot-gas
    # profile removes the stratification): mass-weighted mean (plotted; dominated by the dense gas holding the
    # mass), volume-weighted mean (pulled down by low-density cells that hold little mass) and the two medians.
    # The *_shell values use one mean density of the hot gas within SHELL_CELLS cells of the cold gas instead.
    cold_density = value["mass"] / value["volume"] if value["volume"] > 0.0 else np.nan
    ratio = lambda rho_cold, rho_hot: float(rho_cold / rho_hot) if np.isfinite(rho_cold / rho_hot) else None
    finite = lambda number: float(number) if np.isfinite(number) else None
    result["late"].update(overdensity=finite(value["chi_mass_profile"]),
                          overdensity_volume=finite(value["chi_volume_profile"]),
                          overdensity_median_mass=finite(value["chi_median_mass_profile"]),
                          overdensity_median_volume=finite(value["chi_median_volume_profile"]),
                          overdensity_shell=ratio(value["rho_cold_mass_weighted"], value["rho_hot_shell"]),
                          overdensity_volume_shell=ratio(cold_density, value["rho_hot_shell"]))
    # Mean thickness of the cold structures, l = V_cold / A_cold, against the cell size and r_cl.
    mesh = lambda key: float(sim.reader.get("parthenon/mesh", key))
    dx = (mesh("x1max") - mesh("x1min")) / mesh("nx1")
    ell = value["volume"] / value["area"] if value["area"] > 0.0 else np.nan
    # Thickness of the mass-holding gas, l_mass = m_cold / (<rho_cold>_mass A_cold).
    ell_mass = value["mass"] / (value["rho_cold_mass_weighted"] * value["area"]) if value["area"] > 0.0 else np.nan
    result["late"].update(ell_over_dx=float(ell / dx) if np.isfinite(ell) else None,
                          ell_mass_pc=float(ell_mass * sim.code_length_cgs / 3.0857e18) if np.isfinite(ell_mass) else None,
                          ell_mass_over_dx=float(ell_mass / dx) if np.isfinite(ell_mass) else None,
                          ell_mass_over_rcl=float(ell_mass / sim.r_cloud_inserted) if np.isfinite(ell_mass) else None,
                          ell_over_rcl=float(ell / sim.r_cloud_inserted) if np.isfinite(ell) else None,
                          ell_pc=float(ell * sim.code_length_cgs / 3.0857e18) if np.isfinite(ell) else None,
                          rcl_over_dx=float(sim.r_cloud_inserted / dx))
    # Mean thermal pressure of the cold gas in erg cm^-3 (volume- and mass-weighted).
    pressure_cgs = sim.code_mass_cgs / sim.code_length_cgs / sim.code_time_cgs**2
    result["late"].update(p_th_cold_cgs=finite(value["p_th_cold_volume"] * pressure_cgs),
                          p_th_cold_mass_cgs=finite(value["p_th_cold_mass"] * pressure_cgs))
    result["reached"] = abs(result["late"]["t"] - result["t_target"]) <= 0.5 * tgrow_myr
    return result


def line_fit(time, log_mass, selected):
    """Straight-line fit to log10 m over the selected samples: range, slope, intercept and t_grow."""
    slope, intercept = np.polyfit(time[selected], log_mass[selected], 1)
    return {
        "t0": float(time[selected].min()), "t1": float(time[selected].max()),
        "slope": float(slope), "intercept": float(intercept),
        "tgrow": float(1.0 / (np.log(10.0) * slope)) if slope > 0.0 else None,
    }


def fit_history(row, override, t_rate=None):
    """Post-injection log m and m/mdot of one run and the pieces of its t_grow estimate, redone with
    the settings of the cached measurement (fitted_tgrow in average_infall_velocity_vs_injection_mach.py),
    plus the smoothed m/mdot at t_rate Myr after injection (None where the cold mass is not growing)."""
    infall = plane.analyze_run(row["run"], plane.INFALL_ARGS)
    time = infall["time_myr"]
    log_mass = infall["log_mass"]
    m_over_mdot = infall["m_over_mdot_myr"]
    rate = float(np.interp(t_rate, time, m_over_mdot)) if t_rate is not None else np.nan
    # Fit start: first time the running median of m/mdot drops to TGROW_FIT_FACTOR x its late value.
    finite = np.isfinite(m_over_mdot) & (m_over_mdot > 0.0)
    late = float(np.nanmedian(m_over_mdot[finite & (time >= 0.75 * time[-1])]))
    window = max(3, int(plane.infall_module.TGROW_RUNNING_FRACTION * len(time)) | 1)
    running = median_filter(np.where(finite, m_over_mdot, np.nanmax(m_over_mdot[finite])), size=window, mode="nearest")
    if row["manual"]:
        fit_range = override.get("fit")
        selected = (time >= fit_range[0]) & (time <= fit_range[1]) if fit_range else None
    else:
        selected = time >= infall["tgrow_fit_start_myr"]
    fit, halves = None, []
    if selected is not None and np.count_nonzero(selected) >= 2:
        fit = line_fit(time, log_mass, selected)
        indices = np.flatnonzero(selected)
        half = len(indices) // 2
        if not row["manual"] and half >= 5:
            halves = [line_fit(time, log_mass, np.isin(np.arange(len(time)), part))
                      for part in (indices[:half], indices[half:])]
    if fit and fit["tgrow"] and abs(fit["tgrow"] / row["tgrow"] - 1.0) > 0.01:
        print(f"warning: {row['name']}: refitted t_grow {fit['tgrow']:.3g} Myr differs from the plotted "
              f"{row['tgrow']:.3g} Myr (history newer than the cache?)")
    stride = max(1, int(np.ceil(len(time) / HTML_MAX_SAMPLES)))
    return {
        "t": plane.json_list(time[::stride]),
        "log_mass": plane.json_list(log_mass[::stride]),
        "m_over_mdot": plane.json_list(m_over_mdot[::stride]),
        "running": plane.json_list(running[::stride]),
        "running_window": int(window),
        "late": late, "fit_factor": float(plane.infall_module.TGROW_FIT_FACTOR),
        "fit": fit, "halves": halves,
        "m_over_mdot_at": rate if np.isfinite(rate) and rate > 0.0 else None,
        "method": infall["tgrow_method"],
        "n_jumps": int(infall["n_corrected_mass_jumps"]) if "n_corrected_mass_jumps" in infall else None,
        "smooth_window": int(plane.INFALL_ARGS.smooth_window),
    }


def write_html(path, rows, settings, r10_amplitude, area_tgrow, area_cache_file, t_cold=None):
    """Interactive t_grow-Mach and cold-area-Mach panels with each run's fit history attached."""
    area_cache = {}
    if area_cache_file.is_file():
        with area_cache_file.open("rb") as handle:
            area_cache = pickle.load(handle)

    def save_areas():
        area_cache_file.parent.mkdir(parents=True, exist_ok=True)
        with area_cache_file.open("wb") as handle:
            pickle.dump(area_cache, handle)

    points = []
    for row in rows:
        try:
            area = cold_area_at(row, row["tgrow"], area_tgrow, area_cache, save_areas, t_cold)
        except Exception as exc:
            print(f"warning: no cold-gas area for {row['name']}: {exc}")
            area = None
        if area and not area["reached"]:
            print(f"{row['name']}: no snapshot within 0.5 t_grow of {area_tgrow:g} t_grow after its {area['origin']}; "
                  f"using the nearest, at {(area['late']['t'] - area['t_origin']) / row['tgrow']:.2f} t_grow")
        try:
            history = fit_history(row, settings["overrides"].get(row["run"], {}), area["late"]["t"] if area else None)
        except Exception as exc:
            print(f"warning: no history for {row['name']}: {exc}")
            history = None
        if area:
            # v_mix = mdot / (A rho_hot), mdot = m_cold / (m/mdot) with the snapshot's cold mass and A rho_hot
            # = sum(dA rho_hot(y)) over the cold surface.
            late = area["late"]
            rate = history["m_over_mdot_at"] if history else None
            denominator = late["area_code"] * late["rho_hot_code"]
            late["m_over_mdot"] = rate
            late["v_mix"] = (late["mass_code"] / (rate * denominator) * late["km_s_per_code"]
                             if rate and np.isfinite(denominator) and denominator > 0.0 else None)
            for key in ("rho_hot_code", "rho_hot_cgs", "height_kpc"):
                late[key] = late[key] if np.isfinite(late[key]) else None
        constrained = row["manual"] or (np.isfinite(row["error"]) and row["error"] < row["tgrow"])
        t1, t2, ell_cool_pc = growth_timescales(row["run"], row["mach"], area["late"]["p_th_cold_cgs"] if area else None)
        # l_cool for the l_mass panel: c_s,cold t_2 / chi, t_cool at the initial cloud density as in t_2.
        ell_cool_mass_pc = cloud_cooling_length(row["run"], row["mach"])
        t3 = turbulent_buoyant_timescale(row["run"], row["mach"], row["rcl_over_H"])
        points.append({
            "t1": t1, "t2": t2, "t3": t3, "ell_cool_pc": ell_cool_pc, "ell_cool_mass_pc": ell_cool_mass_pc, "area": area,
            "label": row["name"], "run": row["run"], "group": row["group"],
            "mach": row["mach"], "rcl_over_H": row["rcl_over_H"], "L_over_Hiso": row["L_over_Hiso"], "tgrow": row["tgrow"],
            "error": float(row["error"]) if np.isfinite(row["error"]) else None,
            "manual": row["manual"], "constrained": bool(constrained), "history": history, "compare": row["compare"],
            "colour": row["colour"],
        })
    cmap = plt.get_cmap("viridis")
    data = {
        "points": points, "r10_amplitude": r10_amplitude, "t1_factor": float(T1_FACTOR), "area_tgrow": area_tgrow,
        "t_cold_label": "√(T<sub>cl</sub> T<sub>hot</sub>) ≈ 10<sup>5</sup> K" if t_cold is None else f"{t_cold:.3g} K",
        "hot_fraction": HOT_FRACTION, "min_clump_cells": MIN_CLUMP_CELLS, "shell_cells": SHELL_CELLS, "cs_cold_kms": float(get_c_s(1e4) / 1e5) if rows else None,
        "groups": {"r50_r10": ["square", "r_cl = 5–50 pc"], "r500": ["circle", "r_cl = 500 pc"],
                   "r5000": ["diamond", "r_cl = 5000 pc"]},
        "colourscale": [[f, "rgb({:.0f},{:.0f},{:.0f})".format(*(255 * np.array(cmap(f)[:3])))]
                        for f in np.linspace(0, 1, 11)],
    }
    path.write_text(HTML_TEMPLATE.replace("__DATA__", json.dumps(data, allow_nan=False)))
    print(f"Saved {path}")


def scale_height_ratios(run):
    """r_cl / H and L / H_iso (L = L_x1 / kpeak, H_iso = H / gamma) from the input stored in the run's first snapshot."""
    snapshot = sorted(Path(run).glob("out/parthenon.prim.[0-9]*.phdf"))[0]
    with h5py.File(snapshot, "r") as handle:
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
    scale_height = cs_squared / g
    drive_length = (value("parthenon/mesh/x1max") - value("parthenon/mesh/x1min")) / value("problem/turbulence/kpeak")
    return (value("problem/stratified_box/r_cloud_inserted") * length / scale_height,
            drive_length * length / (scale_height / value("hydro/gamma")))


def main():
    args = parse_args()
    with args.cache.open("rb") as handle:
        results = pickle.load(handle)

    settings = plane.load_settings(args.settings)

    compare = []
    for i, run in enumerate(args.compare):
        try:
            compare.append({**plane.analyze_run(run, plane.INFALL_ARGS), "run": run, "compare": True,
                            "colour": COMPARE_COLOURS[i % len(COMPARE_COLOURS)]})
        except Exception as exc:
            print(f"warning: skipping comparison run {run}: {exc}")

    rows = []
    for item in results + compare:
        name = "/".join(Path(item["run"]).parts[-2:])
        if item["run"] in settings["excluded"]:
            print(f"{name}: excluded in {args.settings.name}, not plotted")
            continue
        override = settings["overrides"].get(item["run"], {})
        manual = bool(override.get("tgrow_myr"))
        if not manual and not np.isfinite(item.get("tgrow_fit_myr", item["tgrow_myr"])):
            print(f"{name}: no exponential growth to fit ({item['tgrow_method']}), not plotted")
            continue
        rcl_over_H, L_over_Hiso = scale_height_ratios(item["run"])
        rows.append({
            "name": name, "run": item["run"], "injection_time_code": item["injection_time_code"],
            "group": item["cloud_size_group"], "mach": float(item["mach"]), "manual": manual,
            "tgrow": float(override["tgrow_myr"]) if manual else float(item["tgrow_myr"]),
            "fit_start": (float(override["fit"][0]) if manual and override.get("fit")
                          else float(item.get("tgrow_fit_start_myr", 0.0))),
            "error": np.nan if manual else float(item.get("tgrow_error_myr", np.nan)),
            "rcl_over_H": rcl_over_H, "L_over_Hiso": L_over_Hiso, "compare": item.get("compare", False),
            "colour": item.get("colour"),
        })
        print(f"{name}: M = {rows[-1]['mach']:.3f}, r_cl/H = {rows[-1]['rcl_over_H']:.3g}, L/H_iso = {rows[-1]['L_over_Hiso']:.3g}, "
              f"t_grow = {rows[-1]['tgrow']:.3g} +/- {rows[-1]['error']:.2g} Myr")

    mach = np.array([row["mach"] for row in rows])
    ratio = np.array([row["rcl_over_H"] for row in rows])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True, constrained_layout=True)
    panels = (
        (axes[0], mach, ratio, LogNorm(ratio.min(), ratio.max()), "viridis",
         r"$\mathcal{M}_{\rm inj}$", r"$r_{\rm cl}/H$", "linear"),
        (axes[1], ratio, mach, plt.Normalize(0.0, mach.max()), "plasma",
         r"$r_{\rm cl}/H$", r"$\mathcal{M}_{\rm inj}$", "log"),
    )
    for ax, x, colour_values, norm, cmap_name, xlabel, colour_label, xscale in panels:
        cmap = plt.get_cmap(cmap_name)
        for row, x_value, colour_value in zip(rows, x, colour_values):
            colour = row["colour"] if row["compare"] else cmap(norm(colour_value))
            # Fits whose two half-range estimates differ by more than t_grow itself (growth stalling
            # within the fit range) are drawn open, without an error bar.
            constrained = row["manual"] or (np.isfinite(row["error"]) and row["error"] < row["tgrow"])
            if constrained and not row["manual"]:
                ax.errorbar(x_value, row["tgrow"], yerr=row["error"],
                            fmt="none", ecolor=colour, elinewidth=1.2, capsize=3, zorder=2)
            ax.scatter(x_value, row["tgrow"], marker=GROUP_MARKERS[row["group"]], s=80, zorder=3,
                       facecolors=colour if constrained else "white",
                       edgecolors="black" if constrained else colour, linewidths=0.7 if constrained else 2.0,
                       hatch="////" if row["manual"] else None)
            if ax is axes[0]:
                ax.annotate(row["name"], (x_value, row["tgrow"]), xytext=(5, 3), textcoords="offset points", fontsize=6.5)
        colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.02)
        colorbar.set_label(colour_label)
        ax.set_xscale(xscale)
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3, which="both")
    tgrow = np.array([row["tgrow"] for row in rows])
    # t_grow = A M^-0.5 through the r10 (r_cl = 5 pc) runs, A from a least-squares fit in log t_grow;
    # the undriven run (M = 0) is left out.
    r10 = np.array([Path(row["name"]).name.startswith("r10") and row["mach"] > 1e-3 for row in rows])
    amplitude = None
    if np.any(r10):
        amplitude = np.exp(np.mean(np.log(tgrow[r10] * np.sqrt(mach[r10]))))
        mach_line = np.linspace(0.05, 1.3 * mach[r10].max(), 200)
        axes[0].plot(mach_line, amplitude / np.sqrt(mach_line), color="0.3", ls="--", lw=1.5, zorder=1,
                     label=rf"$t_{{\rm grow}} = {amplitude:.2g}\,\mathcal{{M}}^{{-1/2}}$ Myr ($r_{{\rm cl}}=5$ pc)")
        print(f"r10 fit: t_grow = {amplitude:.3g} M^-0.5 Myr from {np.count_nonzero(r10)} runs")
    axes[0].set_ylim(0.5 * tgrow.min(), 3.0 * tgrow.max())
    axes[0].set_ylabel(r"fitted $t_{\rm grow}$ [Myr]")
    axes[0].scatter([], [], marker="o", facecolors="white", edgecolors="0.4", linewidths=2.0,
                    label="unconstrained fit (half-range\nestimates differ by $> t_{\\rm grow}$)")
    if any(row["manual"] for row in rows):
        axes[0].scatter([], [], marker="o", facecolors="0.6", edgecolors="black", linewidths=0.7, hatch="////",
                        label="hand-set fit window (no error)")
    for group, marker in GROUP_MARKERS.items():
        if any(row["group"] == group for row in rows):
            axes[0].scatter([], [], marker=marker, color="0.6", edgecolors="black", label=GROUP_LABELS[group])
    for row in rows:
        if row["compare"]:
            axes[0].scatter([], [], marker=GROUP_MARKERS[row["group"]], color=row["colour"], edgecolors="black",
                            label=row["name"].replace("_", r"\_"))
    axes[0].legend(fontsize=9, loc="lower right")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    print(f"Saved {args.output}")
    if args.html:
        write_html(args.output.with_suffix(".html"), rows, settings,
                   float(amplitude) if amplitude is not None else None, args.area_tgrow, args.area_cache, args.t_cold)


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>t_grow vs Mach</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.27.0/plotly.min.js"></script>
<style>
  body { margin: 0; padding: 12px 16px; font-family: system-ui, sans-serif; background: #fff; color: #222; font-size: 14px; }
  h1 { font-size: 18px; margin: 0 0 4px; }
  .sub { color: #666; margin: 0 0 10px; }
  .layout { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 16px; }
  @media (max-width: 1000px) { .layout { grid-template-columns: minmax(0, 1fr); } }
  .panels { display: flex; flex-direction: column; gap: 8px; min-width: 0; }
  #main { height: 560px; }
  #vmix, #ell, #chitime, #ellmass, #chitimemass { height: 420px; }
  .pair { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 8px; }
  .row3 { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; margin-top: 16px; }
  @media (max-width: 1400px) { .row3 { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 800px) { .row3 { grid-template-columns: minmax(0, 1fr); } }
  .row3 > div { height: 400px; }
  h2 { font-size: 15px; margin: 18px 0 0; }
  .detail { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
  #mass, #mdot { height: 280px; }
  #info { line-height: 1.45; min-height: 3em; }
  #info b { font-variant-numeric: tabular-nums; }
  .controls { margin: 6px 0; color: #444; }
  .pin { color: #b35900; font-weight: 600; }
  #hiddenlist button, #info button { font: inherit; font-size: 12px; margin: 0 2px; padding: 0 6px; cursor: pointer; }
  code { background: #f3f3f3; padding: 0 3px; border-radius: 3px; }
</style>
</head>
<body>
<h1>Fitted t<sub>grow</sub> vs injection Mach number <span style="font-weight:400;color:#666;font-size:14px">(snapshot cold gas: T &lt; <span id="tcut"></span>)</span></h1>
<p class="sub">Hover over a point to see how its t<sub>grow</sub> was estimated; click to pin it (click it again to unpin); shift+click to hide it from every panel and fit.</p>
<div class="controls">
  <label>y axis:
    <select id="yquantity">
      <option value="tgrow">t_grow [Myr]</option>
      <option value="t1">t_grow / t_1</option>
      <option value="t2">t_grow / t_2</option>
      <option value="t3">t_grow / t_3</option>
    </select></label>
  &nbsp; <label><input type="checkbox" id="labels"> show run labels</label>
  &nbsp; <span id="hiddenlist"></span>
</div>
<p class="sub" id="tdef"></p>
<div class="layout">
  <div class="panels">
    <div id="main"></div>
    <div id="vmix"></div>
    <div class="controls"><label>cold-structure thickness (l = V<sub>cold</sub>/A<sub>cold</sub> and l<sub>mass</sub>) in:
      <select id="ellunit">
        <option value="dx">cells (l / Δx)</option>
        <option value="rcl">l / r_cl</option>
        <option value="pc">pc</option>
        <option value="cool">l / c<sub>s,cold</sub> (t<sub>cool</sub> r<sub>cl</sub> / M c<sub>s,hot</sub>)<sup>1/2</sup></option>
      </select></label></div>
    <div class="pair"><div id="ell"></div><div id="chitime"></div></div>
    <div class="pair"><div id="ellmass"></div><div id="chitimemass"></div></div>
  </div>
  <div class="detail">
    <div id="info">No run selected.</div>
    <div id="mass"></div>
    <div id="mdot"></div>
  </div>
</div>
<h2 id="row3title"></h2>
<div class="row3">
  <div id="area"></div>
  <div id="nclumps"></div>
  <div id="volume"></div>
  <div id="overdensity"></div>
  <div id="overdensity_volume"></div>
</div>
<script>
const DATA = __DATA__;
document.getElementById("tcut").innerHTML = DATA.t_cold_label;
// Runs hidden by the viewer (shift+click or the "hide" button) are left out of `points`, so of every panel and fit;
// the colour scale stays that of all runs. The hidden runs are remembered in this browser.
const allPoints = DATA.points;
const HIDDEN_KEY = "tgrow_vs_mach_hidden";
let hidden = new Set();
try { hidden = new Set(JSON.parse(localStorage.getItem(HIDDEN_KEY) || "[]")); } catch (e) {}
let points = allPoints.filter(p => !hidden.has(p.run));
const logRatio = allPoints.map(p => Math.log10(p.L_over_Hiso));
const cmin = Math.min(...logRatio), cmax = Math.max(...logRatio);
const fmt = (v, d = 3) => (v === null || v === undefined || !isFinite(v)) ? "–" : Number(v).toPrecision(d);
const geoMean = vs => 10 ** (vs.reduce((a, v) => a + Math.log10(v), 0) / vs.length);
const colourAt = v => {
  const f = (Math.log10(v) - cmin) / (cmax - cmin || 1);
  const scale = DATA.colourscale;
  for (let i = 1; i < scale.length; i++) if (f <= scale[i][0] + 1e-9) return scale[i][1];
  return scale[scale.length - 1][1];
};

document.getElementById("tdef").innerHTML =
  `t<sub>1</sub> = ${fmt(DATA.t1_factor)} c<sub>s,hot</sub>/g (√(3/5) c<sub>s,hot</sub>/g) and ` +
  `t<sub>2</sub> = χ (t<sub>cool</sub> r<sub>cl</sub> / (M c<sub>s,hot</sub>))<sup>1/2</sup>, with t<sub>cool</sub> of the cloud and M the injection Mach number (no t<sub>2</sub> for M = 0), and ` +
  `t<sub>3</sub> = χ (t<sub>cool</sub> r<sub>cl</sub> / (c<sub>s,hot</sub> (M (L/r<sub>cl</sub>)<sup>0.3</sup> + (r<sub>cl</sub>/H)<sup>1/2</sup>)))<sup>1/2</sup> with L = L<sub>x</sub>/k<sub>peak</sub>.`;
// Value plotted on the main y axis: t_grow, or t_grow over t_1 or t_2 (null when that time scale is undefined).
const scaleOf = (p, q) => q === "tgrow" ? 1 : p[q];
const yValue = (p, q) => scaleOf(p, q) ? p.tgrow / scaleOf(p, q) : null;
const yError = (p, q) => (p.constrained && !p.manual && p.error !== null && scaleOf(p, q)) ? p.error / scaleOf(p, q) : null;
const yTitles = { tgrow: "fitted t<sub>grow</sub> [Myr]", t1: "t<sub>grow</sub> / t<sub>1</sub>", t2: "t<sub>grow</sub> / t<sub>2</sub>", t3: "t<sub>grow</sub> / t<sub>3</sub>" };
let quantity = "tgrow";

// One scatter trace per cloud-size group, coloured by L/H_iso, and one per comparison run in its own p.colour;
// style(p) gives "filled", "open" or "x".
function groupTraces(yOf, errOf, style, hoverY, hoverExtra = () => "") {
  const traces = [];
  for (const [group, [symbol, name]] of Object.entries(DATA.groups)) {
    const idx = points.map((p, i) => i).filter(i => points[i].group === group && !points[i].compare && yOf(points[i]) !== null);
    if (!idx.length) continue;
    const pts = idx.map(i => points[i]);
    const filled = p => style(p) !== "open";
    traces.push({
      type: "scatter", mode: showLabels ? "markers+text" : "markers", name, customdata: idx,
      x: pts.map(p => p.mach), y: pts.map(yOf),
      text: pts.map(p => p.label), textposition: "top right", textfont: { size: 9 },
      error_y: { type: "data", array: pts.map(errOf), color: "#888", thickness: 1, width: 3 },
      marker: {
        size: 12,
        symbol: pts.map(p => ({ filled: symbol, open: symbol + "-open", x: symbol + "-x" })[style(p)]),
        color: pts.map(p => Math.log10(p.L_over_Hiso)), cmin, cmax, colorscale: DATA.colourscale,
        showscale: !traces.length,
        colorbar: { title: { text: "log<sub>10</sub> L/H<sub>iso</sub>", side: "right" }, thickness: 14 },
        line: { color: pts.map(p => filled(p) ? "black" : colourAt(p.L_over_Hiso)), width: pts.map(p => filled(p) ? 0.8 : 2.5) },
      },
      hovertext: pts.map(hoverExtra),
      hovertemplate: "%{text}<br>M = %{x:.3f}<br>" + hoverY + "%{hovertext}<extra></extra>",
    });
  }
  points.forEach((p, i) => {
    if (!p.compare || yOf(p) === null) return;
    const symbol = DATA.groups[p.group][0], filled = style(p) !== "open";
    traces.push({
      type: "scatter", mode: showLabels ? "markers+text" : "markers", name: p.label, customdata: [i],
      x: [p.mach], y: [yOf(p)], text: [p.label], textposition: "top right", textfont: { size: 9, color: p.colour },
      error_y: { type: "data", array: [errOf(p)], color: p.colour, thickness: 1, width: 3 },
      marker: { size: 12, symbol: ({ filled: symbol, open: symbol + "-open", x: symbol + "-x" })[style(p)],
                color: p.colour, line: { color: filled ? "black" : p.colour, width: filled ? 0.8 : 2.5 } },
      hovertext: [hoverExtra(p)],
      hovertemplate: "%{text}<br>M = %{x:.3f}<br>" + hoverY + "%{hovertext}<extra></extra>",
    });
  });
  return traces;
}
const machRange = () => { const xs = points.map(p => p.mach); return [Math.min(...xs), Math.max(...xs)]; };

function mainTraces() {
  const traces = groupTraces(p => yValue(p, quantity), p => yError(p, quantity),
                             p => p.manual ? "x" : (p.constrained ? "filled" : "open"),
                             quantity === "tgrow" ? "t_grow = %{y:.3g} Myr" : `t_grow/t_${quantity[1]} = %{y:.3g}`);
  if (quantity !== "tgrow") {
    const xs = points.map(p => p.mach);
    traces.push({ type: "scatter", mode: "lines", x: [Math.min(...xs), Math.max(...xs)], y: [1, 1], hoverinfo: "skip",
                  line: { color: "#555", width: 1 }, name: `t_grow = t_${quantity[1]}` });
  }
  if (DATA.r10_amplitude && quantity === "tgrow") {
    const machMax = 1.3 * Math.max(...points.filter(p => p.label.split("/").pop().startsWith("r10") && p.mach > 1e-3).map(p => p.mach));
    const xs = Array.from({ length: 100 }, (_, i) => 0.05 + i * (machMax - 0.05) / 99);
    traces.push({ type: "scatter", mode: "lines", x: xs, y: xs.map(m => DATA.r10_amplitude / Math.sqrt(m)),
                  line: { color: "#555", dash: "dash", width: 1.5 }, hoverinfo: "skip",
                  name: `t_grow = ${fmt(DATA.r10_amplitude, 2)} M<sup>-1/2</sup> Myr (r_cl = 5 pc)` });
  }
  traces.push({ type: "scatter", mode: "markers", x: [null], y: [null], name: "unconstrained (half-range fits differ by > t_grow)",
                marker: { symbol: "circle-open", size: 12, color: "#777", line: { width: 2.5 } }, hoverinfo: "skip" });
  traces.push({ type: "scatter", mode: "markers", x: [null], y: [null], name: "hand-set fit window (no error)",
                marker: { symbol: "circle-x", size: 12, color: "#999", line: { color: "black", width: 0.8 } }, hoverinfo: "skip" });
  return traces;
}

let showLabels = false;
function mainLayout() {
  const ys = points.map(p => yValue(p, quantity)).filter(v => v !== null && v > 0);
  return {
    margin: { l: 60, r: 10, t: 10, b: 50 },
    xaxis: { title: "M<sub>inj</sub>", zeroline: false, gridcolor: "#eee" },
    yaxis: { title: yTitles[quantity], type: "log", gridcolor: "#eee",
             range: [Math.log10(0.5 * Math.min(...ys, 1)), Math.log10(3 * Math.max(...ys, 1))] },
    legend: { x: 0.99, xanchor: "right", y: 0.01, yanchor: "bottom", bgcolor: "rgba(255,255,255,0.85)", font: { size: 11 } },
    hovermode: "closest", plot_bgcolor: "#fff",
  };
}
const config = { responsive: true, displaylogo: false };
Plotly.newPlot("main", mainTraces(), mainLayout(), config);

// Cold gas at the snapshot DATA.area_tgrow t_grow after injection, one column each: area over 4 pi r_cl^2,
// number of clumps, volume over 4/3 pi r_cl^3, and the mass- and volume-weighted cold-gas overdensity. Open markers: run ends before that time.
document.getElementById("row3title").innerHTML =
  `Cold gas (T &lt; ${DATA.t_cold_label}) at ${DATA.area_tgrow} t<sub>grow</sub> after the start of the t<sub>grow</sub> fit window ` +
  `(r<sub>cl</sub> = 500, 5000 pc) or after injection (r<sub>cl</sub> = 5, 50 pc) ` +
  `<span style="font-weight:400;color:#666">(open markers: no snapshot within 0.5 t<sub>grow</sub> of that time, the nearest is used)</span>`;
const SNAPSHOT_PANELS = {
  area: { of: p => p.area ? p.area.late.area : null, title: "A<sub>cold</sub> / 4πr<sub>cl</sub><sup>2</sup>",
          hover: "A_cold/4πr_cl² = %{y:.3g}", reference: [1, "initial cloud"] },
  nclumps: { of: p => (p.area && p.area.late.clumps_eff) ? p.area.late.clumps_eff : null,
             title: "effective number of clumps N<sub>eff</sub> = 1/Σf<sub>i</sub><sup>2</sup>",
             hover: "N_eff = %{y:.3g}", reference: [1, "one clump"],
             extra: p => `<br>N clumps = ${p.area.late.clumps} (≥ ${DATA.min_clump_cells} cells: ${p.area.late.large_clumps})` },
  volume: { of: p => p.area ? p.area.late.volume : null, title: "V<sub>cold</sub> / (4/3)πr<sub>cl</sub><sup>3</sup>",
            hover: "V_cold/V_cl = %{y:.3g}", reference: [1, "initial cloud"] },
  overdensity: { of: p => (p.area && p.area.late.overdensity) ? p.area.late.overdensity : null,
                 title: "mass-weighted ⟨ρ / ρ<sub>hot</sub>(y)⟩",
                 hover: "⟨ρ/ρ_hot(y)⟩_mass = %{y:.3g}", reference: [100, "χ = 100 (initial)"],
                 extra: p => `<br>volume-weighted median: ${fmt(p.area.late.overdensity_median_volume)}` +
                             `<br>against one hot-shell mean: ${fmt(p.area.late.overdensity_shell)}` },
  overdensity_volume: { of: p => (p.area && p.area.late.overdensity_median_volume) ? p.area.late.overdensity_median_volume : null,
                        title: "volume-weighted median ρ / ρ<sub>hot</sub>(y)",
                        hover: "median ρ/ρ_hot(y) = %{y:.3g}", reference: [100, "χ = 100 (initial)"],
                        extra: p => `<br>volume-weighted mean: ${fmt(p.area.late.overdensity_volume)}` +
                                    `<br>mass-weighted mean: ${fmt(p.area.late.overdensity)}` },
};
function snapshotTraces(id) {
  const panel = SNAPSHOT_PANELS[id];
  const traces = groupTraces(panel.of, () => null, p => p.area.reached ? "filled" : "open", panel.hover, panel.extra);
  traces.forEach(t => { t.showlegend = false; t.marker.showscale = id === "overdensity" && t === traces[0]; });
  traces.push({ type: "scatter", mode: "lines", x: machRange(), y: [panel.reference[0], panel.reference[0]], hoverinfo: "skip",
                line: { color: "#555", width: 1, dash: "dash" }, name: panel.reference[1] });
  if (id === "area" || id === "volume" || id === "overdensity_volume") traces.push(...groupFitLines(id));
  return traces;
}

// Straight lines in log10 y against M for each cloud-size group: in the area panel the slope is fixed at
// AREA_SLOPE and only the intercept is fitted (all M); in the volume and volume-weighted overdensity panels
// slope and intercept are fitted to the points with M <= FIT_MACH_MAX.
const AREA_SLOPE = 2, FIT_MACH_MAX = 1;
const cloudDir = p => p.label.split("/").pop();
// Fit groups: the r50_r10 marker group is split into its 5 pc (r10*) and 50 pc (r50*) clouds.
const FIT_GROUPS = [
  ["r_cl = 5 pc", p => p.group === "r50_r10" && cloudDir(p).startsWith("r10"), "#1f4e79", "solid"],
  ["r_cl = 50 pc", p => p.group === "r50_r10" && cloudDir(p).startsWith("r50"), "#2ca02c", "dashdot"],
  ["r_cl = 500 pc", p => p.group === "r500", "#d62728", "dash"],
  ["r_cl = 5000 pc", p => p.group === "r5000", "#7b3294", "dot"],
];
function groupFitLines(id) {
  const of = SNAPSHOT_PANELS[id].of, lines = [];
  for (const [name, member, colour, dash] of FIT_GROUPS) {
    const all = points.filter(p => member(p) && !p.compare && of(p));
    const used = id === "area" ? all : all.filter(p => p.mach <= FIT_MACH_MAX);
    if (!used.length || (id !== "area" && used.length < 2)) continue;
    const xs = used.map(p => p.mach), ys = used.map(p => Math.log10(of(p)));
    let slope = AREA_SLOPE, intercept;
    if (id === "area") {
      intercept = ys.reduce((s, y, k) => s + y - slope * xs[k], 0) / ys.length;
    } else {
      const mx = xs.reduce((a, b) => a + b) / xs.length, my = ys.reduce((a, b) => a + b) / ys.length;
      slope = xs.reduce((s, x, k) => s + (x - mx) * (ys[k] - my), 0) / xs.reduce((s, x) => s + (x - mx) ** 2, 0);
      intercept = my - slope * mx;
    }
    const x0 = id === "area" ? 0 : Math.min(...xs), x1 = id === "area" ? Math.max(1, ...xs) : Math.max(...xs);
    lines.push({ type: "scatter", mode: "lines", x: [x0, x1], y: [x0, x1].map(m => 10 ** (intercept + slope * m)),
                 line: { color: colour, width: 1.5, dash }, hoverinfo: "name",
                 name: `${name}: log<sub>10</sub> = ${fmt(intercept, 2)} + ${fmt(slope, 2)} M` +
                       (id !== "area" ? ` (M ≤ ${FIT_MACH_MAX}, ${used.length} runs)` : ` (${used.length} runs)`) });
  }
  return lines;
}
function snapshotLayout(id) {
  const ys = points.map(SNAPSHOT_PANELS[id].of).filter(v => v !== null && v > 0);
  return {
    margin: { l: 60, r: 10, t: 10, b: 50 },
    xaxis: { title: "M<sub>inj</sub>", zeroline: false, gridcolor: "#eee" },
    yaxis: { title: SNAPSHOT_PANELS[id].title, type: "log", gridcolor: "#eee",
             range: [Math.log10(0.5 * Math.min(...ys, 1)), Math.log10(2 * Math.max(...ys, 1))] },
    legend: { x: 0.01, y: 0.99, bgcolor: "rgba(255,255,255,0.85)", font: { size: 11 } },
    hovermode: "closest", plot_bgcolor: "#fff",
  };
}
for (const id of Object.keys(SNAPSHOT_PANELS)) Plotly.newPlot(id, snapshotTraces(id), snapshotLayout(id), config);

// r_cl/H bands fitted in the l/r_cl view, with the powers p of the l/r_cl = A M^-p lines drawn for each;
// the first band also gets a power-law fit in the v_mix panel.
const ELL_FITS = [
  ["r<sub>cl</sub>/H ≈ 10<sup>-3</sup>", [5e-4, 2e-3], [1, 0.5, 0.25]],
  ["r<sub>cl</sub>/H ≈ 7×10<sup>-3</sup>, squares", [5e-3, 1e-2], [0.5, 0.25], "r50_r10"],
  ["r<sub>cl</sub>/H ≈ 0.07", [6.5e-2, 1e-1], [0.5, 0.25]],
];

// v_mix = mdot / (A rho_hot) at the same snapshot as the area.
const vmixOf = p => (p.area && p.area.late.v_mix) ? p.area.late.v_mix : null;
function vmixTraces() {
  const traces = groupTraces(vmixOf, () => null, p => p.area.reached ? "filled" : "open", "v_mix = %{y:.3g} km/s");
  traces.forEach(t => { t.showlegend = false; t.marker.showscale = false; });
  if (DATA.cs_cold_kms) traces.push({ type: "scatter", mode: "lines", x: machRange(), y: [DATA.cs_cold_kms, DATA.cs_cold_kms],
                                      hoverinfo: "skip", line: { color: "#555", width: 1, dash: "dash" },
                                      name: `c<sub>s</sub>(10<sup>4</sup> K) = ${fmt(DATA.cs_cold_kms, 2)} km/s` });
  // Free power law v_mix = A M^s through the driven runs with r_cl/H ~ 1e-3 (least squares in log-log).
  const range = ELL_FITS[0][1];
  const fitted = points.filter(p => !p.compare && p.mach > 1e-3 && p.rcl_over_H > range[0] && p.rcl_over_H < range[1] && vmixOf(p));
  if (fitted.length >= 2) {
    const xs = fitted.map(p => Math.log10(p.mach)), ys = fitted.map(p => Math.log10(vmixOf(p)));
    const mx = xs.reduce((a, b) => a + b) / xs.length, my = ys.reduce((a, b) => a + b) / ys.length;
    const slope = xs.reduce((s, x, k) => s + (x - mx) * (ys[k] - my), 0) / xs.reduce((s, x) => s + (x - mx) ** 2, 0);
    const intercept = my - slope * mx;
    const rms = Math.sqrt(xs.reduce((s, x, k) => s + (ys[k] - intercept - slope * x) ** 2, 0) / xs.length);
    const machs = fitted.map(p => p.mach);
    const line = Array.from({ length: 100 }, (_, i) => 0.6 * Math.min(...machs) + i * (1.5 * Math.max(...machs) - 0.6 * Math.min(...machs)) / 99);
    traces.push({ type: "scatter", mode: "lines", x: line, y: line.map(m => 10 ** intercept * m ** slope), hoverinfo: "name",
                  line: { color: colourAt(geoMean(fitted.map(p => p.L_over_Hiso))), width: 2 },
                  name: `${fmt(10 ** intercept, 2)} M<sup>${fmt(slope, 2)}</sup> km/s (${ELL_FITS[0][0]}, ${fitted.length} runs; rms ${fmt(rms, 2)} dex)` });
  }
  return traces;
}
function vmixLayout() {
  const ys = points.map(vmixOf).filter(v => v !== null && v > 0).concat(DATA.cs_cold_kms ? [DATA.cs_cold_kms] : []);
  return {
    margin: { l: 60, r: 10, t: 10, b: 50 },
    xaxis: { title: "M<sub>inj</sub>", zeroline: false, gridcolor: "#eee" },
    yaxis: { title: `v<sub>mix</sub> = ṁ / (A<sub>cold</sub> ρ<sub>hot</sub>) [km/s]`, type: "log", gridcolor: "#eee",
             range: [Math.log10(0.5 * Math.min(...ys)), Math.log10(2 * Math.max(...ys))] },
    legend: { x: 0.99, xanchor: "right", y: 0.01, yanchor: "bottom", bgcolor: "rgba(255,255,255,0.85)", font: { size: 11 } },
    hovermode: "closest", plot_bgcolor: "#fff",
  };
}
Plotly.newPlot("vmix", vmixTraces(), vmixLayout(), config);

// Mean cold-structure thickness l = V_cold / A_cold at the same snapshot, in cells, r_cl or pc.
let ellUnit = "dx";
const ellKeys = { dx: "ell_over_dx", rcl: "ell_over_rcl", pc: "ell_pc" };
const ellTitles = { dx: "l = V<sub>cold</sub>/A<sub>cold</sub> [cells]", rcl: "l / r<sub>cl</sub>", pc: "l = V<sub>cold</sub>/A<sub>cold</sub> [pc]",
                    cool: "l / c<sub>s,cold</sub> (t<sub>cool</sub> r<sub>cl</sub> / M c<sub>s,hot</sub>)<sup>1/2</sup>" };
// "cool": l over l_cool = c_s,cold (t_cool r_cl / (M c_s,hot))^1/2, c_s,cold and t_cool at T_cloud and t_cool at the
// density the cold gas's measured (volume-weighted) thermal pressure gives at T_cloud; none for M = 0.
const ellOf = p => {
  if (ellUnit === "cool") return (p.area && p.area.late.ell_pc && p.ell_cool_pc) ? p.area.late.ell_pc / p.ell_cool_pc : null;
  return (p.area && p.area.late[ellKeys[ellUnit]]) ? p.area.late[ellKeys[ellUnit]] : null;
};
function ellTraces() {
  const traces = groupTraces(ellOf, () => null, p => p.area.reached ? "filled" : "open",
                             { pc: "l = %{y:.3g} pc", dx: "l = %{y:.3g} cells", rcl: "l/r_cl = %{y:.3g}", cool: "l/l_cool = %{y:.3g}" }[ellUnit],
                             p => ellUnit === "cool" ? `<br>l = ${fmt(p.area.late.ell_pc)} pc, l_cool = ${fmt(p.ell_cool_pc)} pc` +
                                                       `<br>cold P_th/k_B = ${fmt(p.area.late.p_th_cold_cgs / 1.380649e-16)} K cm⁻³` : "");
  traces.forEach(t => { t.showlegend = false; t.marker.showscale = false; });
  if (ellUnit === "dx") traces.push({ type: "scatter", mode: "lines", x: machRange(), y: [1, 1], hoverinfo: "skip",
                                      line: { color: "#555", width: 1, dash: "dash" }, name: "one cell" });
  if (ellUnit === "cool") traces.push({ type: "scatter", mode: "lines", x: machRange(), y: [1, 1], hoverinfo: "skip",
                                        line: { color: "#555", width: 1, dash: "dash" }, name: "l = l<sub>cool</sub>" });
  if (ellUnit === "rcl") traces.push({ type: "scatter", mode: "lines", x: machRange(), y: [1 / 3, 1 / 3], hoverinfo: "skip",
                                       line: { color: "#555", width: 1, dash: "dot" }, name: "sphere: l = r<sub>cl</sub>/3" });
  if (ellUnit === "rcl" || ellUnit === "pc") {
    // l = A M^-p (l/r_cl or l in pc) through the driven runs in each r_cl/H band, A from a least-squares fit in log l.
    for (const [band, range, powers, group] of ELL_FITS) {
      const fitted = points.filter(p => !p.compare && p.mach > 1e-3 && p.rcl_over_H > range[0] && p.rcl_over_H < range[1] && ellOf(p) &&
                                        (!group || p.group === group));
      if (fitted.length < 2) continue;
      const machs = fitted.map(p => p.mach);
      const xs = Array.from({ length: 100 }, (_, i) => 0.6 * Math.min(...machs) + i * (1.5 * Math.max(...machs) - 0.6 * Math.min(...machs)) / 99);
      const colour = colourAt(geoMean(fitted.map(p => p.L_over_Hiso)));
      for (const power of powers) {
        const logs = fitted.map(p => Math.log(ellOf(p) * p.mach ** power));
        const amplitude = Math.exp(logs.reduce((a, b) => a + b) / logs.length);
        const rms = Math.sqrt(fitted.reduce((s, p) => s + Math.log10(ellOf(p) / (amplitude * p.mach ** -power)) ** 2, 0) / fitted.length);
        traces.push({ type: "scatter", mode: "lines", x: xs, y: xs.map(m => amplitude * m ** -power), hoverinfo: "name",
                      line: { color: colour, width: 2, dash: { 1: "dash", 0.5: "solid", 0.25: "dot" }[power] },
                      name: `${fmt(amplitude, 2)}${ellUnit === "pc" ? " pc" : ""} M<sup>-${{ 1: "1", 0.5: "1/2", 0.25: "1/4" }[power]}</sup> (${band}, ${fitted.length} runs; rms ${fmt(rms, 2)} dex)` });
      }
    }
  }
  return traces;
}
function ellLayout() {
  const ys = points.map(ellOf).filter(v => v !== null && v > 0).concat(ellUnit === "dx" || ellUnit === "cool" ? [1] : []);
  return {
    margin: { l: 60, r: 10, t: 10, b: 50 },
    xaxis: { title: "M<sub>inj</sub>", zeroline: false, gridcolor: "#eee" },
    yaxis: { title: ellTitles[ellUnit], type: "log", gridcolor: "#eee",
             range: [Math.log10(0.5 * Math.min(...ys)), Math.log10(2 * Math.max(...ys))] },
    legend: { x: 0.99, xanchor: "right", y: 0.01, yanchor: "bottom", bgcolor: "rgba(255,255,255,0.85)", font: { size: 11 } },
    hovermode: "closest", plot_bgcolor: "#fff",
  };
}
Plotly.newPlot("ell", ellTraces(), ellLayout(), config);
// chi l / v_mix in Myr with l = V_cold/A_cold (the l panel) and chi = <rho / rho_hot(y)>_volume, or with the
// thickness of the mass-holding gas l_mass = m_cold / (<rho_cold>_mass A_cold) and chi = <rho / rho_hot(y)>_mass;
// the fitted t_grow is drawn in grey for comparison.
const MYR_PER_PC_OVER_KMS = 3.0857e13 / 3.15576e13;
const ellMassOf = p => {
  const l = p.area && p.area.late;
  return (l && l.ell_mass_pc) ? l.ell_mass_pc : null;
};
// l_mass in the unit of the l panel; for "cool" over l_cool = c_s,cold (t_cool r_cl / (M c_s,hot))^1/2 = c_s,cold t_2 / chi,
// with t_cool of the cloud at its initial density as in t_2.
const ellMassKeys = { dx: "ell_mass_over_dx", rcl: "ell_mass_over_rcl", pc: "ell_mass_pc" };
const ellMassShownOf = p => {
  const l = p.area && p.area.late;
  if (!l) return null;
  if (ellUnit === "cool") return (l.ell_mass_pc && p.ell_cool_mass_pc) ? l.ell_mass_pc / p.ell_cool_mass_pc : null;
  return l[ellMassKeys[ellUnit]] ? l[ellMassKeys[ellUnit]] : null;
};
const chiTimeOf = p => {
  const l = p.area && p.area.late;
  return (l && l.ell_pc && l.v_mix && l.overdensity_volume) ? l.overdensity_volume * l.ell_pc / l.v_mix * MYR_PER_PC_OVER_KMS : null;
};
const chiTimeMassOf = p => {
  const l = p.area && p.area.late, ell = ellMassOf(p);
  return (ell && l.v_mix) ? l.overdensity * ell / l.v_mix * MYR_PER_PC_OVER_KMS : null;
};
function chiTimeTraces(of, name) {
  const traces = groupTraces(of, () => null, p => p.area.reached ? "filled" : "open", `${name} = %{y:.3g} Myr`,
                             p => `<br>fitted t_grow = ${fmt(p.tgrow)} Myr (ratio ${fmt(of(p) / p.tgrow, 2)})`);
  traces.forEach(t => { t.showlegend = false; t.marker.showscale = false; });
  const shown = points.filter(p => of(p) !== null);
  traces.push({ type: "scatter", mode: "markers", x: shown.map(p => p.mach), y: shown.map(p => p.tgrow), hoverinfo: "skip",
                marker: { symbol: "line-ew-open", size: 14, color: "#888", line: { width: 2 } }, name: "fitted t<sub>grow</sub>" });
  return traces;
}
function chiTimeLayout(of, title) {
  const ys = points.filter(p => of(p) !== null).flatMap(p => [of(p), p.tgrow]).filter(v => v > 0);
  return {
    margin: { l: 60, r: 10, t: 10, b: 50 },
    xaxis: { title: "M<sub>inj</sub>", zeroline: false, gridcolor: "#eee" },
    yaxis: { title, type: "log", gridcolor: "#eee", range: [Math.log10(0.5 * Math.min(...ys)), Math.log10(2 * Math.max(...ys))] },
    legend: { x: 0.99, xanchor: "right", y: 0.01, yanchor: "bottom", bgcolor: "rgba(255,255,255,0.85)", font: { size: 11 } },
    hovermode: "closest", plot_bgcolor: "#fff",
  };
}
const ellMassTitles = {
  dx: "l<sub>mass</sub> = m<sub>cold</sub> / (⟨ρ<sub>cold</sub>⟩<sub>mass</sub> A<sub>cold</sub>) [cells]", rcl: "l<sub>mass</sub> / r<sub>cl</sub>",
  pc: "l<sub>mass</sub> = m<sub>cold</sub> / (⟨ρ<sub>cold</sub>⟩<sub>mass</sub> A<sub>cold</sub>) [pc]",
  cool: "l<sub>mass</sub> / c<sub>s,cold</sub> (t<sub>cool,cl</sub> r<sub>cl</sub> / M c<sub>s,hot</sub>)<sup>1/2</sup>" };
function ellMassTraces() {
  const traces = groupTraces(ellMassShownOf, () => null, p => p.area.reached ? "filled" : "open",
                             { pc: "l_mass = %{y:.3g} pc", dx: "l_mass = %{y:.3g} cells", rcl: "l_mass/r_cl = %{y:.3g}",
                               cool: "l_mass/l_cool = %{y:.3g}" }[ellUnit],
                             p => `<br>l_mass = ${fmt(p.area.late.ell_mass_pc)} pc, l = V/A = ${fmt(p.area.late.ell_pc)} pc` +
                                  (ellUnit === "cool" ? `<br>l_cool = c_s,cold t_2/χ = ${fmt(p.ell_cool_mass_pc)} pc` : ""));
  traces.forEach(t => { t.showlegend = false; t.marker.showscale = false; });
  if (ellUnit === "dx") traces.push({ type: "scatter", mode: "lines", x: machRange(), y: [1, 1], hoverinfo: "skip",
                                      line: { color: "#555", width: 1, dash: "dash" }, name: "one cell" });
  if (ellUnit === "cool") traces.push({ type: "scatter", mode: "lines", x: machRange(), y: [1, 1], hoverinfo: "skip",
                                        line: { color: "#555", width: 1, dash: "dash" }, name: "l<sub>mass</sub> = l<sub>cool</sub>" });
  if (ellUnit === "rcl") traces.push({ type: "scatter", mode: "lines", x: machRange(), y: [1 / 3, 1 / 3], hoverinfo: "skip",
                                       line: { color: "#555", width: 1, dash: "dot" }, name: "sphere: l = r<sub>cl</sub>/3" });
  return traces;
}
function ellMassLayout() {
  const ys = points.map(ellMassShownOf).filter(v => v !== null && v > 0).concat(ellUnit === "dx" || ellUnit === "cool" ? [1] : []);
  return {
    margin: { l: 60, r: 10, t: 10, b: 50 },
    xaxis: { title: "M<sub>inj</sub>", zeroline: false, gridcolor: "#eee" },
    yaxis: { title: ellMassTitles[ellUnit], type: "log", gridcolor: "#eee",
             range: [Math.log10(0.5 * Math.min(...ys)), Math.log10(2 * Math.max(...ys))] },
    hovermode: "closest", plot_bgcolor: "#fff",
  };
}
const CHI_PANELS = {
  chitime: [chiTimeOf, "χ_vol l/v_mix", "χ<sub>vol</sub> l / v<sub>mix</sub> [Myr]"],
  chitimemass: [chiTimeMassOf, "χ l_mass/v_mix", "χ<sub>mass</sub> l<sub>mass</sub> / v<sub>mix</sub> [Myr]"],
};
function drawChiPanels(draw) {
  for (const [id, [of, name, title]] of Object.entries(CHI_PANELS)) draw(id, chiTimeTraces(of, name), chiTimeLayout(of, title), config);
  draw("ellmass", ellMassTraces(), ellMassLayout(), config);
}
drawChiPanels((...args) => Plotly.newPlot(...args));
document.getElementById("ellunit").addEventListener("change", ev => {
  ellUnit = ev.target.value;
  Plotly.react("ell", ellTraces(), ellLayout(), config);
  Plotly.react("ellmass", ellMassTraces(), ellMassLayout(), config);
});

const shade = (fit, colour) => ({ type: "rect", xref: "x", yref: "paper", x0: fit.t0, x1: fit.t1, y0: 0, y1: 1,
                                  fillcolor: colour, opacity: 0.15, line: { width: 0 }, layer: "below" });
const fitLine = (fit, name, style) => ({
  type: "scatter", mode: "lines", name, x: [fit.t0, fit.t1],
  y: [fit.intercept + fit.slope * fit.t0, fit.intercept + fit.slope * fit.t1], line: style, hoverinfo: "name",
});

function areaText(p) {
  if (!p.area) return `<span style="color:#666">No cold-gas area measured for this run.</span><br>`;
  const a = p.area;
  return `A<sub>cold</sub>/4πr<sub>cl</sub><sup>2</sup> = <b>${fmt(a.late.area)}</b> at <b>${fmt((a.late.t - a.t_origin) / p.tgrow, 2)}</b> t<sub>grow</sub> ` +
    `after ${a.origin === "fit start" ? `the fit-window start (${fmt(a.t_origin)} Myr)` : "injection"} ` +
    `(t − t<sub>inj</sub> = ${fmt(a.late.t)} Myr, snapshot ${a.late.snapshot}` +
    (a.reached ? "" : `; no snapshot within 0.5 t<sub>grow</sub> of ${DATA.area_tgrow} t<sub>grow</sub>, nearest used`) + `); ` +
    `V<sub>cold</sub>/(4/3)πr<sub>cl</sub><sup>3</sup> = <b>${fmt(a.late.volume)}</b>; ` +
    (a.late.overdensity ? `χ = ρ/ρ<sub>hot</sub>(y) against the hot gas (T > ${DATA.hot_fraction} T<sub>hot</sub>) at each cell's height: ` +
      `mass-weighted mean <b>${fmt(a.late.overdensity)}</b>, median ${fmt(a.late.overdensity_median_mass)}; ` +
      `volume-weighted mean ${fmt(a.late.overdensity_volume)}, median <b>${fmt(a.late.overdensity_median_volume)}</b> ` +
      `<span style="color:#666">(against one mean of the hot gas within ${DATA.shell_cells} cells: ⟨ρ⟩<sub>mass</sub> ${fmt(a.late.overdensity_shell)}, ` +
      `m/V ${fmt(a.late.overdensity_volume_shell)})</span>; ` : "") +
    `a sphere with that volume would give A/4πr<sub>cl</sub><sup>2</sup> = <b>${fmt(a.late.volume_sphere_area)}</b>. ` +
    (a.late.clumps !== undefined ? `<b>${a.late.clumps}</b> cold clumps (<b>${a.late.large_clumps}</b> with ≥ ${DATA.min_clump_cells} cells), ` +
      `mass-weighted effective number N<sub>eff</sub> = 1/Σf<sub>i</sub><sup>2</sup> = <b>${fmt(a.late.clumps_eff)}</b>. ` : "") +
    `<span style="color:#666">At injection (snapshot ${a.initial.snapshot}) the estimator gives ${fmt(a.initial.area)}.</span><br>` +
    (a.late.ell_pc ? `Cold-structure thickness l = V<sub>cold</sub>/A<sub>cold</sub> = <b>${fmt(a.late.ell_pc)}</b> pc = ` +
      `<b>${fmt(a.late.ell_over_dx, 2)}</b> cells = <b>${fmt(a.late.ell_over_rcl, 2)}</b> r<sub>cl</sub> ` +
      `(r<sub>cl</sub> = ${fmt(a.late.rcl_over_dx, 2)} cells; an intact sphere has l = r<sub>cl</sub>/3).<br>` : "") +
    vmixText(p);
}

function vmixText(p) {
  const l = p.area.late;
  if (!l.v_mix) return `<span style="color:#666">No v<sub>mix</sub>: ` +
    (l.m_over_mdot ? "no hot gas at the cold gas height." : "cold mass not growing at that time.") + `</span><br>`;
  return `v<sub>mix</sub> = ṁ/(A ρ<sub>hot</sub>) = <b>${fmt(l.v_mix)}</b> km/s, with ṁ = m<sub>cold</sub>/(m/ṁ), ` +
    `m/ṁ = <b>${fmt(l.m_over_mdot)}</b> Myr (smoothed history at the snapshot), and A ρ<sub>hot</sub> = Σ dA ρ<sub>hot</sub>(y) over the cold surface, ` +
    `ρ<sub>hot</sub>(y) the mean density of T > ${DATA.hot_fraction} T<sub>hot</sub> gas in each cell layer ` +
    `(surface-weighted mean <b>${fmt(l.rho_hot_cgs)}</b> g/cm³; cold-mass height ${fmt(l.height_kpc)} kpc).<br>`;
}

function showRun(i) {
  const p = points[i], h = p.history;
  const info = document.getElementById("info");
  const tag = pinned === i ? ' <span class="pin">(pinned)</span>' : "";
  if (!h) {
    info.innerHTML = `<b>${p.label}</b>${tag}: no mass history could be read for this run.`;
    Plotly.purge("mass"); Plotly.purge("mdot");
    return;
  }
  let how;
  if (p.manual && h.fit) {
    how = `t<sub>grow</sub> from a <b>hand-set fit window</b> ${fmt(h.fit.t0)}–${fmt(h.fit.t1)} Myr after injection ` +
          `(from <code>details_run_overview_plot.json</code>): straight line in log<sub>10</sub> m, t<sub>grow</sub> = 1/(ln 10 · slope). No error estimate.`;
  } else if (p.manual) {
    how = `t<sub>grow</sub> set by hand in <code>details_run_overview_plot.json</code> (no fit window stored).`;
  } else {
    how = `Fit starts where the running median of m/ṁ (${h.running_window} samples) first drops below ` +
          `${h.fit_factor} × its late-time value (median over the last 25% of the run, <b>${fmt(h.late)}</b> Myr), ` +
          `and runs to the end of the run. t<sub>grow</sub> = 1/(ln 10 · slope) of a straight line in log<sub>10</sub> m. ` +
          `The error is half the difference between fits to the two halves of the range` +
          (h.halves.length ? ` (<b>${fmt(h.halves[0].tgrow)}</b> and <b>${fmt(h.halves[1].tgrow)}</b> Myr).` : ` (too few samples for halves).`) +
          (p.constrained ? "" : ` The halves differ by more than t<sub>grow</sub>, so the point is drawn open.`);
  }
  const compare = `t<sub>1</sub> = <b>${fmt(p.t1)}</b> Myr (t<sub>grow</sub>/t<sub>1</sub> = <b>${fmt(p.tgrow / p.t1, 2)}</b>) · ` +
    (p.t2 ? `t<sub>2</sub> = <b>${fmt(p.t2)}</b> Myr (t<sub>grow</sub>/t<sub>2</sub> = <b>${fmt(p.tgrow / p.t2, 2)}</b>)` : `no t<sub>2</sub> (M = 0)`) +
    ` · t<sub>3</sub> = <b>${fmt(p.t3)}</b> Myr (t<sub>grow</sub>/t<sub>3</sub> = <b>${fmt(p.tgrow / p.t3, 2)}</b>)`;
  info.innerHTML = `<b>${p.label}</b>${tag} <button onclick="hideRun(${i})">hide</button> · M<sub>inj</sub> = <b>${fmt(p.mach)}</b> · r<sub>cl</sub>/H = <b>${fmt(p.rcl_over_H)}</b> · L/H<sub>iso</sub> = <b>${fmt(p.L_over_Hiso)}</b> · ` +
    `t<sub>grow</sub> = <b>${fmt(p.tgrow)}</b>` + (p.error !== null && !p.manual ? ` ± <b>${fmt(p.error, 2)}</b>` : "") + ` Myr<br>` +
    `${compare}<br>` + areaText(p) + how +
    (h.n_jumps ? `<br><span style="color:#666">${h.n_jumps} mass jump(s) removed from log m before fitting.</span>` : "");

  const massTraces = [{ type: "scatter", mode: "lines", name: "log<sub>10</sub>(m/m<sub>0</sub>)", x: h.t, y: h.log_mass,
                        line: { color: "#1f4e79", width: 1.5 }, hovertemplate: "t = %{x:.3g} Myr<br>log m = %{y:.3f}<extra></extra>" }];
  const shapes = [];
  if (p.area) shapes.push({ type: "line", xref: "x", yref: "paper", x0: p.area.late.t, x1: p.area.late.t, y0: 0, y1: 1,
                            line: { color: "#555", width: 1.5, dash: "dot" } });
  if (h.fit) {
    shapes.push(shade(h.fit, "#f0a000"));
    massTraces.push(fitLine(h.fit, `fit: t_grow = ${fmt(h.fit.tgrow)} Myr`, { color: "#d62728", width: 2.5 }));
    const halfColours = ["#2ca02c", "#9467bd"];
    h.halves.forEach((f, k) => massTraces.push(fitLine(f, `${k ? "second" : "first"} half: ${fmt(f.tgrow)} Myr`,
                                                       { color: halfColours[k], width: 2, dash: "dash" })));
  }
  Plotly.react("mass", massTraces, {
    margin: { l: 60, r: 10, t: 6, b: 40 }, shapes,
    xaxis: { title: "t − t<sub>inj</sub> [Myr]", gridcolor: "#eee" }, yaxis: { title: "log<sub>10</sub>(m/m<sub>0</sub>)", gridcolor: "#eee" },
    legend: { x: 0.01, y: 0.99, bgcolor: "rgba(255,255,255,0.85)", font: { size: 11 } },
  }, config);

  const tEnd = h.t[h.t.length - 1];
  const mdotTraces = [
    { type: "scatter", mode: "lines", name: `m/ṁ (smoothed, ${h.smooth_window})`, x: h.t, y: h.m_over_mdot,
      line: { color: "#aab7c4", width: 1 }, hovertemplate: "t = %{x:.3g} Myr<br>m/ṁ = %{y:.3g} Myr<extra></extra>" },
    { type: "scatter", mode: "lines", name: "running median", x: h.t, y: h.running, line: { color: "#1f4e79", width: 2 }, hoverinfo: "skip" },
    { type: "scatter", mode: "lines", name: `${h.fit_factor} × late median`, x: [0, tEnd], y: [h.fit_factor * h.late, h.fit_factor * h.late],
      line: { color: "#f0a000", width: 1.5, dash: "dot" }, hoverinfo: "name" },
    { type: "scatter", mode: "lines", name: "plotted t_grow", x: [0, tEnd], y: [p.tgrow, p.tgrow],
      line: { color: "#d62728", width: 2 }, hoverinfo: "name" },
    { type: "scatter", mode: "lines", name: `t_1 = ${fmt(p.t1)} Myr`, x: [0, tEnd], y: [p.t1, p.t1],
      line: { color: "#2ca02c", width: 2, dash: "dashdot" }, hoverinfo: "name" },
  ];
  if (p.t2) mdotTraces.push({ type: "scatter", mode: "lines", name: `t_2 = ${fmt(p.t2)} Myr`, x: [0, tEnd], y: [p.t2, p.t2],
                              line: { color: "#9467bd", width: 2, dash: "dash" }, hoverinfo: "name" });
  mdotTraces.push({ type: "scatter", mode: "lines", name: `t_3 = ${fmt(p.t3)} Myr`, x: [0, tEnd], y: [p.t3, p.t3],
                    line: { color: "#17becf", width: 2, dash: "longdash" }, hoverinfo: "name" });
  const refs = [p.tgrow, p.t1, p.t3].concat(p.t2 ? [p.t2] : []);
  const positive = h.m_over_mdot.filter(v => v !== null && v > 0).sort((a, b) => a - b);
  const lo = Math.min(...refs, positive.length ? positive[Math.floor(0.02 * positive.length)] : p.tgrow / 10);
  const hi = Math.max(...refs, positive.length ? positive[Math.floor(0.98 * (positive.length - 1))] : p.tgrow * 10);
  Plotly.react("mdot", mdotTraces, {
    margin: { l: 60, r: 10, t: 6, b: 40 }, shapes: h.fit ? [shade(h.fit, "#f0a000")] : [],
    xaxis: { title: "t − t<sub>inj</sub> [Myr]", gridcolor: "#eee" },
    yaxis: { title: "m/ṁ [Myr]", type: "log", gridcolor: "#eee",
             range: [Math.log10(lo / 2), Math.log10(Math.max(hi, h.fit_factor * h.late) * 2)] },
    legend: { x: 0.99, xanchor: "right", y: 0.99, bgcolor: "rgba(255,255,255,0.85)", font: { size: 11 } },
  }, config);
}

let pinned = null;
const pointIndex = ev => (ev.points && ev.points.length && ev.points[0].customdata !== undefined) ? ev.points[0].customdata : null;
for (const id of ["main", "vmix", "ell", "ellmass", ...Object.keys(CHI_PANELS), ...Object.keys(SNAPSHOT_PANELS)]) {
  const panel = document.getElementById(id);
  panel.on("plotly_hover", ev => { const i = pointIndex(ev); if (i !== null && pinned === null) showRun(i); });
  panel.on("plotly_click", ev => {
    const i = pointIndex(ev);
    if (i === null) return;
    if (ev.event && ev.event.shiftKey) { hideRun(i); return; }
    pinned = pinned === i ? null : i;
    showRun(i);
  });
}
function redrawAll() {
  Plotly.react("main", mainTraces(), mainLayout(), config);
  for (const id of Object.keys(SNAPSHOT_PANELS)) Plotly.react(id, snapshotTraces(id), snapshotLayout(id), config);
  Plotly.react("vmix", vmixTraces(), vmixLayout(), config);
  Plotly.react("ell", ellTraces(), ellLayout(), config);
  drawChiPanels((...args) => Plotly.react(...args));
}
// Hide or show runs (by run directory); indices into `points` change, so the pinned run is released.
function setHidden(update) {
  update();
  try { localStorage.setItem(HIDDEN_KEY, JSON.stringify([...hidden])); } catch (e) {}
  points = allPoints.filter(p => !hidden.has(p.run));
  pinned = null;
  document.getElementById("info").innerHTML = "No run selected.";
  Plotly.purge("mass"); Plotly.purge("mdot");
  drawHiddenList();
  redrawAll();
}
const hideRun = i => { const run = points[i].run; setHidden(() => hidden.add(run)); };
const showHidden = run => setHidden(() => hidden.delete(run));
function drawHiddenList() {
  const list = document.getElementById("hiddenlist");
  const shown = allPoints.filter(p => hidden.has(p.run));
  list.innerHTML = shown.length ? `hidden (click to show): ` +
    shown.map(p => `<button data-run="${p.run}">${p.label} ✕</button>`).join("") +
    (shown.length > 1 ? ` <button data-run="">show all</button>` : "") : "";
}
document.getElementById("hiddenlist").addEventListener("click", ev => {
  const run = ev.target.dataset && ev.target.dataset.run;
  if (run === undefined) return;
  run ? showHidden(run) : setHidden(() => hidden.clear());
});
drawHiddenList();
document.getElementById("labels").addEventListener("change", ev => {
  showLabels = ev.target.checked;
  redrawAll();
});
document.getElementById("yquantity").addEventListener("change", ev => {
  quantity = ev.target.value;
  Plotly.react("main", mainTraces(), mainLayout(), config);
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
