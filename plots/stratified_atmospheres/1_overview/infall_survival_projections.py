"""Figure_2-style grid of density-weighted chi projections (rows = runs, columns = times).

Compares a cloud that survives and falls (m0.5/r500), one that survives but is pushed up to the
top of the box (m0.8/r50, the run m0.8/r50_movie was restarted from; the movie's own snapshots
are deleted) and one that is destroyed (m0.66/k24, gone by ~2 t_eddy). Colours follow
projection_plots.py (plasma, log, density-weighted z-projection), but chi = rho / rho_hot(y) is
the overdensity over the hot gas at each height (10th percentile of the projection across x1),
since the atmosphere is stratified by ~1000x over the box. CHI_RANGE puts the hot gas near the
bottom of the colour bar and saturates the cold gas, as the fixed density range of the movies did.

Columns share the same time after injection in units of the eddy turnover time at the driving
scale, t_eddy = (L_x1 / kpeak) / (M c_s,hot) as in StratifiedBox, but with M the measured injection
Mach number from the mach_support_regime_plane cache (as for t_cc = sqrt(chi) r_cl / (M c_s,hot)).
t_eddy = 2.4 t_cc for the kpeak = 2 runs and 0.2 t_cc for m0.66/k24 (kpeak = 24).

Projections are cached in ~/Analysis/infall_survival_projections/ so restyling is quick;
pass --recompute to reread the snapshots.
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import os
import pickle
import re
from multiprocessing import Pool

import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm, Normalize

from plot_2d_image import plot_projection
import utils as ut

BASE = "/viper/ptmp/ferhi/InfallTurbulent/"
# Two blocks of 2 rows x 4 columns side by side, each with its own column times ("unit" is t_eddy
# or t_cc). Left: clouds that fall (one survives, one is destroyed during the fall, with 100x weaker
# cooling); right: turbulence-dominated (one pushed up, one shredded by L_drive ~ 2 r_cl eddies).
BLOCKS = [
    {"unit": "t_eddy", "times": [0.0, 0.3, 0.6, 1.5], "runs": [
        {"path": BASE + "mach_test_chi100/m0.5/r500/", "label": "Infalling & survived"},
        {"path": BASE + "mach_test_chi100/m0/r50_tgtff10/", "label": "Infalling & destroyed"},
    ]},
    {"unit": "t_eddy", "times": [0.0, 1.0, 2.0, 4.0], "runs": [
        {"path": BASE + "mach_test_chi100/m0.8/r50/", "label": "Airborne & surviving"},
        {"path": BASE + "varying_Ldrive/m0.66/k24/", "label": "Airborne & destroyed"},
    ]},
]
RUNS = [run for block in BLOCKS for run in block["runs"]]
MACH_CACHE = os.path.join(os.path.expanduser("~"), "Analysis", "mach_support_10snap_vs_infall_tgrowfit.pkl")

CHI_RANGE = (1.0, 100.0)
LIC_LENGTH = 40  # cells, --lic only
LIC_CMAP = "viridis"  # colour of the --lic background by in-plane Mach number |v| / c_s,hot ...
LIC_MACH_MAX = 1.5  # ... from 0 to this, shared by all panels (~97th percentile over all of them)
LIC_DIM = 0.7  # LIC brightness factor, so the chi overlay stands out
MIN_FONT = 8.0  # smallest font size [pt] when --width shrinks the figure ...
MIN_PANEL_FONT = 7.0  # ... and for the labels and scale-bar text inside the panels
STACKED_CBAR_LENGTH = 0.7  # --layout stacked: colour bar length as a fraction of its rows' height
# The 10 pt Computer Modern designs at every size (LaTeX otherwise switches to cmr5-9 below 10 pt).
SINGLE_DESIGN_CM = (r"\DeclareFontShape{OT1}{cmr}{m}{n}{<->cmr10}{}"
                    r"\DeclareFontShape{OML}{cmm}{m}{it}{<->cmmi10}{}"
                    r"\DeclareFontShape{OMS}{cmsy}{m}{n}{<->cmsy10}{}")


def plasma_with_floor(floor_rgb, switch_chi=3.0):
    """plasma for chi >= switch_chi (cloud colours unchanged); below it, a blend from floor_rgb, so
    the hot gas is dark rather than plasma's blue."""
    norm = LogNorm(*CHI_RANGE)
    t_switch = float(norm(switch_chi))
    t = np.linspace(0, 1, 256)
    colours = plt.get_cmap("plasma")(t)
    low = t < t_switch
    weight = (t[low] / t_switch)[:, None] ** 1.5
    colours[low, :3] = (1 - weight) * np.asarray(floor_rgb) + weight * np.array(plt.get_cmap("plasma")(t_switch)[:3])
    return ListedColormap(colours, name="plasma_viridis_floor")


# The hot gas takes the colour of the slow regions of the dimmed viridis LIC.
CMAP = plasma_with_floor(LIC_DIM * 0.55 * np.array(plt.get_cmap(LIC_CMAP)(0.0)[:3]))
CACHE_DIR = os.path.join(os.path.expanduser("~"), "Analysis", "infall_survival_projections")
SAVE_PATH = str(figure_dir(__file__) / "infall_survival_projections.png")

plt.style.use("custom_plot")
plt.rcParams["font.serif"] = ["DejaVu Serif"]
plt.rcParams["axes.grid"] = False


def read_inputs(run):
    """Return the few strat.in values the figure needs (read-only: StratifiedBox rewrites strat.in)."""
    text = open(os.path.join(run, "strat.in")).read()

    def get(section, key):
        block = re.search(rf"<{re.escape(section)}>(.*?)(?=\n<|\Z)", text, re.S).group(1)
        return re.search(rf"^\s*{key}\s*=\s*(.+?)\s*(#.*)?$", block, re.M).group(1)

    return {
        # -1: the cloud is in the initial conditions (e.g. m0/r50_tgtff10), i.e. injected at t = 0
        "t_inj": max(float(get("problem/stratified_box", "inject_once_at_time")), 0.0),
        "r_cl": float(get("problem/stratified_box", "r_cloud_inserted")),
        "dt_out": float(get("parthenon/output2", "dt")),
        "chi": float(get("problem/stratified_box", "chi_cloud_inserted")),
        "T_hot": float(get("problem/stratified_box", "T_base")),
        "gamma": float(re.search(r"^\s*gamma\s*=\s*(\S+)", text, re.M).group(1)),
        "He_mass_fraction": float(re.search(r"^\s*He_mass_fraction\s*=\s*(\S+)", text, re.M).group(1)),
        "length_cgs": float(get("units", "code_length_cgs")),
        "time_cgs": float(get("units", "code_time_cgs")),
        "rho_cgs": float(get("units", "code_mass_cgs")) / float(get("units", "code_length_cgs")) ** 3,
        "extent": [float(get("parthenon/mesh", k)) for k in ("x1min", "x1max", "x2min", "x2max")],
        "kpeak": float(get("problem/turbulence", "kpeak")),
    }


def injection_mach(run):
    """Measured injection Mach number, as stored by mach_support_regime_plane.py; Mach_drive for
    runs that are not in that cache (e.g. the varying_L_over_r scan)."""
    with open(MACH_CACHE, "rb") as handle:
        machs = {os.path.normpath(item["run"]): item["mach"] for item in pickle.load(handle)}
    if os.path.normpath(run) in machs:
        return machs[os.path.normpath(run)]
    text = open(os.path.join(run, "strat.in")).read()
    mach = float(re.search(r"^\s*Mach_drive\s*=\s*(\S+)", text, re.M).group(1))
    print(f"{run}: not in {os.path.basename(MACH_CACHE)}, using Mach_drive = {mach:g}")
    return mach


def cloud_crushing_time(run):
    """t_cc = sqrt(chi) r_cl / (M c_s,hot) in code time units (mbar as in StratifiedBox)."""
    pars = read_inputs(run)
    y = pars["He_mass_fraction"]
    mbar = ut.constants.uam / (2 * (1 - y) + 3 * y / 4)
    c_s = np.sqrt(pars["gamma"] * ut.constants.kb * pars["T_hot"] / mbar)
    r_cl_cgs = pars["r_cl"] * pars["length_cgs"]
    return np.sqrt(pars["chi"]) * r_cl_cgs / (injection_mach(run) * c_s) / pars["time_cgs"]


def eddy_time(run):
    """t_eddy = (L_x1 / kpeak) / (M c_s,hot) in code time units: t_cc with sqrt(chi) r_cl -> L_drive."""
    pars = read_inputs(run)
    l_drive = (pars["extent"][1] - pars["extent"][0]) / pars["kpeak"]
    return cloud_crushing_time(run) * l_drive / (np.sqrt(pars["chi"]) * pars["r_cl"])


def snapshot_for_time(run, time):
    """Snapshot whose Info/Time is closest to `time` (code units = Myr)."""
    pars = read_inputs(run)
    guess = int(round(time / pars["dt_out"]))
    best = None
    for idx in range(max(guess - 2, 0), guess + 3):
        path = os.path.join(run, "out", f"parthenon.prim.{idx:05d}.phdf")
        if not os.path.exists(path):
            continue
        with h5py.File(path, "r") as f:
            t = float(f["Info"].attrs["Time"])
        if best is None or abs(t - time) < abs(best[1] - time):
            best = (path, t)
    if best is None:
        raise FileNotFoundError(f"No snapshot near t = {time:.4g} in {run}")
    return best


def rho_projection(path, rho_cgs):
    """Density-weighted z-projection of rho [g/cm^3], accumulated block by block (no full 3D array)."""
    with h5py.File(path, "r") as f:
        mb3, mb2, mb1 = f["Info"].attrs["MeshBlockSize"]
        nx3, nx2, nx1 = f["Info"].attrs["RootGridSize"]
        locations = f["LogicalLocations"][()]
        num = np.zeros((nx2, nx1))
        den = np.zeros((nx2, nx1))
        for i, (lx, ly, _) in enumerate(locations):
            rho = f["prim"][i, 0].astype(np.float64) * rho_cgs  # (z, y, x)
            sl = (slice(ly * mb2, (ly + 1) * mb2), slice(lx * mb1, (lx + 1) * mb1))
            num[sl] += np.sum(rho * rho, axis=0)
            den[sl] += np.sum(rho, axis=0)
    return num / den


def run_name(run):
    return run.replace(BASE, "").strip("/").replace("/", "_")


def injection_height(run):
    """x2 of the cloud centre, measured in the first snapshot after injection.

    loc_cloud_inserted is not reliable: the r5000 runs list x2 = 39000, below x2min, yet the
    cloud appears at mid-box. Uses the rho-weighted centroid of cells > 10x their layer median.
    """
    cache = os.path.join(CACHE_DIR, f"{run_name(run)}_yinj.npz")
    if os.path.exists(cache) and not ARGS.recompute:
        return float(np.load(cache)["y_inj"])
    pars = read_inputs(run)
    path, _ = snapshot_for_time(run, pars["t_inj"] + 0.5 * pars["dt_out"])
    with h5py.File(path, "r") as f:
        mb3, mb2, mb1 = f["Info"].attrs["MeshBlockSize"]
        nx3, nx2, nx1 = f["Info"].attrs["RootGridSize"]
        rho = np.zeros((nx3, nx2, nx1), dtype=np.float32)
        for i, (lx, ly, lz) in enumerate(f["LogicalLocations"][()]):
            rho[lz * mb3:(lz + 1) * mb3, ly * mb2:(ly + 1) * mb2, lx * mb1:(lx + 1) * mb1] = f["prim"][i, 0]
    overdense = rho > 10 * np.median(rho, axis=(0, 2))[None, :, None]
    weight = np.sum(np.where(overdense, rho, 0), axis=(0, 2))
    x2min, x2max = pars["extent"][2:]
    centres = x2min + (np.arange(nx2) + 0.5) * (x2max - x2min) / nx2
    y_inj = float(np.sum(weight * centres) / np.sum(weight))
    np.savez(cache, y_inj=y_inj)
    return y_inj


def hot_density_at_injection(run, y_inj):
    """Median density of the x2 layer at the injection height, just before the cloud is inserted.

    The atmospheres differ by ~100x between runs at injection, so a fixed reference
    (projection_plots.py uses 2e-28) saturates some rows; this puts every cloud at chi ~ chi_cloud.
    """
    pars = read_inputs(run)
    path, _ = snapshot_for_time(run, pars["t_inj"] - pars["dt_out"])
    x2min, x2max = pars["extent"][2:]
    with h5py.File(path, "r") as f:
        mb2 = f["Info"].attrs["MeshBlockSize"][1]
        nx2 = f["Info"].attrs["RootGridSize"][1]
        j = int((y_inj - x2min) / (x2max - x2min) * nx2)
        layer = [f["prim"][i, 0, :, j % mb2, :] for i, (_, ly, _) in enumerate(f["LogicalLocations"][()])
                 if ly == j // mb2]
    return float(np.median(np.concatenate(layer))) * pars["rho_cgs"]


def cached_projection(task):
    run, target = task
    pars = read_inputs(run)
    path, time = snapshot_for_time(run, pars["t_inj"] + target)
    cache = os.path.join(CACHE_DIR, f"{run_name(run)}_{os.path.basename(path)}.npz")
    if os.path.exists(cache) and not ARGS.recompute:
        proj = np.load(cache)["rho"]
    else:
        print(f"Projecting {path}", flush=True)
        proj = rho_projection(path, pars["rho_cgs"])
        np.savez_compressed(cache, rho=proj, time=time)
    return proj, time - pars["t_inj"]


def midplane_velocity(path):
    """v1, v2 [code units] in the x3 mid-plane as (x2, x1) images, read block by block."""
    with h5py.File(path, "r") as f:
        mb3, mb2, mb1 = f["Info"].attrs["MeshBlockSize"]
        nx3, nx2, nx1 = f["Info"].attrs["RootGridSize"]
        k = nx3 // 2
        vx = np.zeros((nx2, nx1), np.float32)
        vy = np.zeros((nx2, nx1), np.float32)
        for i, (lx, ly, lz) in enumerate(f["LogicalLocations"][()]):
            if lz != k // mb3:
                continue
            sl = (slice(ly * mb2, (ly + 1) * mb2), slice(lx * mb1, (lx + 1) * mb1))
            vx[sl] = f["prim"][i, 1, k % mb3]  # prim components: rho, v1, v2, v3, p, scalar
            vy[sl] = f["prim"][i, 2, k % mb3]
    return vx, vy


def cached_lic(task):
    """Line integral convolution of the mid-plane (v1, v2), normalised to [0, 1] between its 1st and
    99th percentiles, and the in-plane speed [km/s], for the snapshot cached_projection picks."""
    import lic
    run, target = task
    pars = read_inputs(run)
    path, _ = snapshot_for_time(run, pars["t_inj"] + target)
    cache = os.path.join(CACHE_DIR, f"{run_name(run)}_{os.path.basename(path)}_lic{LIC_LENGTH}.npz")
    if os.path.exists(cache) and not ARGS.recompute:
        data = np.load(cache)
        return data["tex"], data["speed"]
    print(f"LIC {path}", flush=True)
    vx, vy = midplane_velocity(path)
    tex = lic.lic(vy, vx, length=LIC_LENGTH)  # lic's data_x streaks along axis 0 (rows = x2)
    lo, hi = np.percentile(tex, [1, 99])
    tex = np.clip((tex - lo) / (hi - lo), 0, 1).astype(np.float32)
    speed = (np.hypot(vx, vy) * pars["length_cgs"] / pars["time_cgs"] / 1e5).astype(np.float32)
    np.savez_compressed(cache, tex=tex, speed=speed)
    return tex, speed


def hot_sound_speed(run):
    """Adiabatic sound speed of the hot gas, c_s = sqrt(gamma k T / mbar) [km/s]."""
    pars = read_inputs(run)
    y = pars["He_mass_fraction"]
    mbar = ut.constants.uam / (2 * (1 - y) + 3 * y / 4)
    return np.sqrt(pars["gamma"] * ut.constants.kb * pars["T_hot"] / mbar) / 1e5


def lic_colormap():
    """LIC_CMAP as drawn at full texture brightness (for the LIC colour bar)."""
    return ListedColormap(LIC_DIM * plt.get_cmap(LIC_CMAP)(np.linspace(0, 1, 256))[:, :3], name="lic_dimmed")


def lic_background(tex, speed, c_s):
    """RGB image: LIC_CMAP by in-plane Mach number |v| / c_s on 0..LIC_MACH_MAX (the same scale in
    every panel), modulated by the LIC texture and dimmed by LIC_DIM so the chi overlay stands out.
    Gas at rest (t = 0 of a run with the cloud in the initial conditions) is uniformly dark."""
    rgb = plt.get_cmap(LIC_CMAP)(np.clip(speed / c_s / LIC_MACH_MAX, 0, 1))[..., :3]
    return LIC_DIM * rgb * (0.35 + 0.65 * np.nan_to_num(tex)[..., None])


def chi_overlay(chi):
    """RGBA chi image in CMAP, transparent where chi ~ 1 and opaque from chi ~ 6."""
    rgba = plt.get_cmap(CMAP)(LogNorm(*CHI_RANGE)(np.clip(chi, *CHI_RANGE)))
    rgba[..., 3] = np.clip(np.log10(np.maximum(chi, 1.0)) / 0.8, 0, 1)
    return rgba


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    for run in RUNS:
        run["mach"] = injection_mach(run["path"])
        run["t_cc"] = cloud_crushing_time(run["path"])
        run["t_eddy"] = eddy_time(run["path"])
        print(f"{run['label']}: M = {run['mach']:.3f}, t_cc = {run['t_cc']:.1f} Myr, t_eddy = {run['t_eddy']:.1f} Myr")

    tasks, panels = [], []  # panels: (block, row in block, column, run, nominal time)
    for b, block in enumerate(BLOCKS):
        for i, run in enumerate(block["runs"]):
            for j, f in enumerate(block["times"]):
                tasks.append((run["path"], f * run[block["unit"]]))
                panels.append((b, i, j, run, f))
    with Pool(min(ARGS.n_procs, len(tasks))) as pool:
        results = pool.map(cached_projection, tasks)
        lics = pool.map(cached_lic, tasks) if ARGS.lic else [None] * len(tasks)

    # x2 is measured from each run's injection height, and every row shows the window that all runs'
    # boxes share, so all clouds start at the same height and no panel needs padding (a padded band
    # shows as a seam against the turbulent hot gas). Runs injected elsewhere in their box are cropped.
    windows = []
    for run in RUNS:
        run["y_inj"] = injection_height(run["path"])
        pars = read_inputs(run["path"])
        windows.append([(pars["extent"][2] - run["y_inj"]) / pars["r_cl"],
                        (pars["extent"][3] - run["y_inj"]) / pars["r_cl"]])
    shared_window = [max(w[0] for w in windows), min(w[1] for w in windows)]
    for run in RUNS:
        run["ylim"] = ARGS.ylim or shared_window
    xlim = ARGS.xlim
    n_rows = max(len(block["runs"]) for block in BLOCKS)
    n_cols = len(BLOCKS[0]["times"])
    gap = 0.25  # between blocks, in panel widths
    # --width sets the figure size; fonts and line widths shrink with the panels, but text not below
    # MIN_FONT. LaTeX is made to use the 10 pt Computer Modern design at every size, so small text
    # looks like the full-size figure's (rather than the wider cmr7/cmr8 designs).
    stacked = ARGS.layout == "stacked"  # blocks one above the other, colour bars vertical at the right
    cbar_room = 0.75  # stacked: room for the colour bars, in panel widths
    n_panel_cols = n_cols if stacked else n_cols * len(BLOCKS) + gap * (len(BLOCKS) - 1)
    panel_width = ARGS.width / (n_panel_cols + (cbar_room if stacked else 0)) if ARGS.width else 2.4
    scale = min(1.0, panel_width / 2.4)
    fs = lambda size: max(MIN_FONT, size * scale) if scale < 1 else size
    fs_panel = lambda size: max(MIN_PANEL_FONT, size * scale) if scale < 1 else size  # text inside panels
    if scale < 1:
        plt.rcParams["text.latex.preamble"] = SINGLE_DESIGN_CM
    panel_height = panel_width * max(r["ylim"][1] - r["ylim"][0] for r in RUNS) / (xlim[1] - xlim[0])
    axes = {}
    if stacked:
        # rows: block 0's runs, a spacer for block 1's column titles, block 1's runs, ...
        vgap = 0.14  # in panel heights
        height_ratios = sum(([1.0] * n_rows + [vgap] for _ in BLOCKS), [])[:-1]
        fig = plt.figure(figsize=(panel_width * (n_cols + cbar_room) * 1.03,
                                  panel_height * sum(height_ratios) * 1.03 + 0.6 * max(scale, 0.45)))
        grid = fig.add_gridspec(len(height_ratios), n_cols, height_ratios=height_ratios, wspace=0.04, hspace=0.04,
                                left=0.02, right=n_cols / (n_cols + cbar_room), top=0.96, bottom=0.01)
        for b in range(len(BLOCKS)):
            for i in range(n_rows):
                for j in range(n_cols):
                    axes[b, i, j] = fig.add_subplot(grid[b * (n_rows + 1) + i, j])
    else:
        width_ratios = sum(([1.0] * n_cols + [gap] for _ in BLOCKS), [])[:-1]
        fig = plt.figure(figsize=(panel_width * sum(width_ratios), panel_height * n_rows + 1.4 * max(scale, 0.45)))
        grid = fig.add_gridspec(n_rows, len(width_ratios), width_ratios=width_ratios, wspace=0.04, hspace=0.04,
                                left=0.02, right=0.98, top=0.95, bottom=0.12)
        for b in range(len(BLOCKS)):
            for i in range(n_rows):
                for j in range(n_cols):
                    axes[b, i, j] = fig.add_subplot(grid[i, b * (n_cols + 1) + j])
    norm_plot = LogNorm(vmin=CHI_RANGE[0], vmax=CHI_RANGE[1])
    unit_tex = {"t_eddy": r"t_{\rm eddy}", "t_cc": r"t_{\rm cc}"}
    im = None

    for (b, i, j, run, f), (proj, t_after), lic_maps in zip(panels, results, lics):
        if True:
            ax = axes[b, i, j]
            pars = read_inputs(run["path"])
            x1min, x1max, x2min, x2max = pars["extent"]
            proj = proj / np.percentile(proj, 10, axis=1)[:, None]  # rho / rho_hot(y), rows are x2
            ny, nx = proj.shape
            # Lengths in r_cl, with the vertical axis measured from the injection height.
            x_edges = (np.linspace(x2min, x2max, ny + 1) - run["y_inj"]) / pars["r_cl"]
            y_edges = np.linspace(x1min, x1max, nx + 1) / pars["r_cl"]
            if ARGS.lic:  # velocity LIC (viridis by speed) under the chi projection
                extent = [y_edges[0], y_edges[-1], x_edges[0], x_edges[-1]]
                overlay = chi_overlay(proj)
                rgb = ((1 - overlay[..., 3:]) * lic_background(*lic_maps, hot_sound_speed(run["path"]))
                       + overlay[..., 3:] * overlay[..., :3])
                if ARGS.lic == "half":  # x1 > 0: the plain chi projection, as without --lic
                    x_centres = 0.5 * (y_edges[1:] + y_edges[:-1])
                    plain = plt.get_cmap(CMAP)(norm_plot(np.clip(proj, *CHI_RANGE)))[..., :3]
                    rgb[:, x_centres > 0] = plain[:, x_centres > 0]
                    ax.axvline(0.0, color="white", lw=max(0.3, 0.6 * scale), alpha=0.5)
                ax.imshow(rgb, origin="lower", extent=extent, interpolation="nearest")
                im = plt.cm.ScalarMappable(norm=norm_plot, cmap=CMAP)
            else:
                plot_dict = plot_projection(
                    proj[None], view_dir=0, x_data=x_edges, y_data=y_edges,
                    cmap=CMAP, cbar_flag=False, new_fig=False, fig=fig, ax=ax,
                    kwargs={"norm": norm_plot},
                )
                im = plot_dict["slc"]
            ax.set_facecolor(plt.get_cmap(CMAP)(0.0))  # padding outside this run's box
            ax.axhline(0.0, color="white", ls="--", lw=max(0.35, 0.8 * scale), alpha=0.6)
            ax.set_xlim(xlim)
            ax.set_ylim(run["ylim"])
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if scale < 1:
                for spine in ax.spines.values():
                    spine.set_linewidth(max(0.5, plt.rcParams["axes.linewidth"] * scale))
            # nominal time as the column title; the snapshot's actual time is printed only
            if i == 0:
                ax.set_title(rf"${f:g}\,{unit_tex[BLOCKS[b]['unit']]}$", fontsize=fs(14))
            print(f"{run['label']}, column {f:g} {BLOCKS[b]['unit']}: {t_after / run['t_eddy']:.2f} t_eddy = "
                  f"{t_after / run['t_cc']:.2f} t_cc = {t_after:.0f} Myr")

    # In every first (t = 0) panel: a length scale bar at the bottom and the row's label at the top.
    bar = 10
    for (b, i), run in ((key, run) for key, run in
                        (((b, i), run) for b, block in enumerate(BLOCKS) for i, run in enumerate(block["runs"]))):
        ax = axes[b, i, 0]
        ylim = run["ylim"]
        x0, y0 = xlim[0] + 0.08 * (xlim[1] - xlim[0]), ylim[0] + 0.06 * (ylim[1] - ylim[0])
        ax.plot([x0, x0 + bar], [y0, y0], color="white", lw=max(1.0, 2 * scale))
        ax.text(x0 + bar / 2, y0 + 0.015 * (ylim[1] - ylim[0]), rf"${bar}\,r_{{\rm cl}}$",
                color="white", ha="center", va="bottom", fontsize=fs_panel(10))
        label = run["label"].replace(" & ", " &\n" if scale < 0.7 else " & ").replace("&", r"\&")  # wrap if small
        ax.text(0.05, 0.97, label, transform=ax.transAxes, color="white", fontsize=fs_panel(11), linespacing=1.1,
                ha="left", va="top")

    # Thin horizontal colour bars under the panels: chi centred, or with --lic, chi under the left
    # block and the LIC's in-plane Mach number under the right one.
    # Stacked: vertical bars at the right, chi beside the first block and the LIC Mach number beside the
    # second (chi over the full height without --lic).
    orientation = "vertical" if stacked else "horizontal"
    tick_axis = "y" if stacked else "x"
    if stacked:
        top_box = axes[0, 0, n_cols - 1].get_position()
        first_bottom = axes[0, n_rows - 1, n_cols - 1].get_position()
        last_bottom = axes[len(BLOCKS) - 1, n_rows - 1, n_cols - 1].get_position()
        bar_x, bar_w = top_box.x1 + 0.03, 0.07 / fig.get_figwidth()
        # each bar spans STACKED_CBAR_LENGTH of its rows' height, centred beside them
        centred = lambda y0, y1: [bar_x, y0 + 0.5 * (1 - STACKED_CBAR_LENGTH) * (y1 - y0), bar_w,
                                  STACKED_CBAR_LENGTH * (y1 - y0)]
        chi_box = centred((first_bottom if ARGS.lic else last_bottom).y0, top_box.y1)
        second_top = axes[len(BLOCKS) - 1, 0, n_cols - 1].get_position()
        lic_box = centred(last_bottom.y0, second_top.y1)
    else:
        bottom = axes[0, n_rows - 1, 0].get_position().y0
        chi_box = [0.15, bottom - 0.045, 0.3, 0.010] if ARGS.lic else [0.33, bottom - 0.045, 0.34, 0.010]
        lic_box = [0.55, bottom - 0.045, 0.3, 0.010]
    cbar_ax = fig.add_axes(chi_box)
    cbar = fig.colorbar(im, cax=cbar_ax, orientation=orientation)
    cbar_ax.tick_params(axis=tick_axis, which="both", direction="in", length=3 * max(scale, 0.5), labelsize=fs(16))
    cbar.set_label(r"$\chi$", fontsize=fs(16))
    cbar.outline.set_linewidth(max(0.5, plt.rcParams["axes.linewidth"] * scale))
    if ARGS.lic:
        lic_ax = fig.add_axes(lic_box)
        lic_bar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, LIC_MACH_MAX), cmap=lic_colormap()),
                               cax=lic_ax, orientation=orientation, extend="max")
        lic_ax.tick_params(axis=tick_axis, which="both", direction="in", length=3 * max(scale, 0.5), labelsize=fs(16))
        lic_bar.set_label(r"$|v_{\parallel}| / c_{\rm s,hot}$", fontsize=fs(16))
        lic_bar.outline.set_linewidth(max(0.5, plt.rcParams["axes.linewidth"] * scale))

    os.makedirs(os.path.dirname(ARGS.output), exist_ok=True)
    print(f"Saving figure to {ARGS.output}")
    fig.savefig(ARGS.output, bbox_inches="tight", dpi=ARGS.dpi)
    plt.close(fig)


parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--recompute", action="store_true", help="Ignore cached projections")
parser.add_argument("--n_procs", type=int, default=6)
parser.add_argument("--xlim", type=float, nargs=2, default=[-24.0, 24.0], help="x1 range [r_cl]")
parser.add_argument("--ylim", type=float, nargs=2, default=None,
                    help="x2 range [r_cl] relative to the injection height (default: each row's full box)")
parser.add_argument("--lic", nargs="?", const="full", default=None, choices=["full", "half"],
                    help="Draw chi over a mid-plane velocity LIC (viridis by speed) in the whole panel ('full', "
                         "default output *_lic.png) or only its x1 < 0 half, with the plain chi projection in "
                         "the other half ('half', *_lic_half.png)")
parser.add_argument("--chi-cmap", choices=["floor", "inferno"], default="floor",
                    help="chi colour map: plasma with a viridis-dark floor (default) or inferno (*_inferno.png)")
parser.add_argument("--width", type=float, default=None,
                    help="Figure width [inch], e.g. 7 for a two-column page; fonts shrink with it but not below MIN_FONT. "
                         "Default 2.4 inch per panel")
parser.add_argument("--dpi", type=float, default=300,
                    help="Output resolution; a lower dpi gives the same figure, uniformly smaller in pixels")
parser.add_argument("--layout", choices=["wide", "stacked"], default="wide",
                    help="Blocks side by side (wide) or one above the other with vertical colour bars")
parser.add_argument("--output", default=None, help=f"Default {SAVE_PATH} (or *_lic[_half].png with --lic)")
ARGS = parser.parse_args()
ARGS.output = ARGS.output or {None: SAVE_PATH, "full": SAVE_PATH.replace(".png", "_lic.png"),
                              "half": SAVE_PATH.replace(".png", "_lic_half.png")}[ARGS.lic]
if ARGS.chi_cmap == "inferno":
    CMAP = plt.get_cmap("inferno")
    if ARGS.output.startswith(SAVE_PATH[:-4]):
        ARGS.output = ARGS.output.replace(".png", "_inferno.png")

if __name__ == "__main__":
    main()
