"""Vertical gradient of the hot-gas turbulent velocity variance, in three panels.

<|d w'^2 / d x2|> / |g|, averaged over the central 60 % of the box height, against
  (1) the horizontal averaging scale Delta / L_drive   (m0.8/r50 and m0.8/r500_Fr0p1,
      snapshots 20-40),
  (2) the injection Mach number                         (r500 runs, Delta = L_drive,
      10 snapshots around 30-40),
  (3) H / L_drive, normalised by M_inj^2                (m0.5 and m0.8 runs, Delta = L_drive,
      same 10 snapshots as panel 2; error bars = std over snapshots).

Ported from notebooks/single_snapshot_w2_vs_x2_r50.ipynb (cells 1, 13-16). w' is the
x2 velocity of the hot (T > 1e5 K) cells, w'^2 its variance over a centred
Delta x Delta horizontal patch at every x2.

Per-snapshot profiles and per-run points are cached in ~/Analysis under the
notebook's file names, so runs the notebook already processed are not re-read.
The three panels' data are collected in data/w2_gradient_three_panel.npz; pass
--recompute to rebuild that file (e.g. after adding runs to the run list).

    python w2_gradient_three_panel.py [--recompute] [--output FILE]
"""

import os
from figure_paths import figure_dir, step_figure_dir  # noqa: E402

# Prevent BLAS libraries from spawning one worker per CPU on compute nodes.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import re
from pathlib import Path

import astropy.units as u
import h5py
import matplotlib
import numpy as np

import utils as ut
from adjust_ics import StratifiedBox

ut.AthenaPKInputFileReader.save = lambda self: None  # never rewrite strat.in

PLOTS_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = PLOTS_DIR / "data" / "w2_gradient_three_panel.npz"
DEFAULT_OUTPUT = figure_dir(__file__) / "w2_gradient_three_panel.png"
ANALYSIS_DIR = Path.home() / "Analysis"

RUN_LIST = Path("/viper/ptmp/ferhi/InfallTurbulent/mach_dependence.txt")
SCALE_RUNS = {
    "m0.8/r50": Path("/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100/m0.8/r50"),
    "m0.8/r500": Path("/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100/m0.8/r500_Fr0p1"),
}
SCALE_SNAPSHOTS = tuple(range(20, 41))
HOT_TEMPERATURE_CUT = 1e5  # K
CANDIDATE_CELL_COUNTS = np.array([2, 4, 6, 8, 10, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384])


# ----------------------------------------------------------------------------- run set-up

def mesh_length(sim, axis):
    return (float(sim.reader.get("parthenon/mesh", f"x{axis}max"))
            - float(sim.reader.get("parthenon/mesh", f"x{axis}min")))


def history_columns(history_file):
    with history_file.open() as stream:
        for line in stream:
            if line.startswith("# [1]="):
                names = re.findall(r"\[\d+\]=(\S+)", line)
                break
        else:
            raise ValueError(f"History column header not found in {history_file}")
    history = np.atleast_2d(np.loadtxt(history_file))
    return {name: history[:, i] for i, name in enumerate(names)}


def injection_mach(run_path, sim):
    """Mach number of the driven atmosphere at the cloud-injection time."""
    columns = history_columns(run_path / "out" / "parthenon.out1.hst")
    t_inj = float(sim.reader.get("problem/stratified_box", "inject_once_at_time"))
    index = int(np.argmin(np.abs(columns["time"] - t_inj)))
    box_volume = np.prod([mesh_length(sim, axis) for axis in (1, 2, 3)])
    return float(columns["Ms"][index] / box_volume)


def snapshot_files(run_path):
    files = {}
    for path in (run_path / "out").glob("parthenon.prim.*.phdf"):
        try:
            files[int(path.stem.rsplit(".", 1)[-1])] = path
        except ValueError:
            continue
    return files


def root_grid(snapshot_file):
    with h5py.File(snapshot_file, "r") as handle:
        n3, n2, n1 = map(int, handle["Info"].attrs["RootGridSize"])
    return n1, n2, n3


def driving_geometry(sim, snapshot_file):
    """Cell sizes and driving length (L_drive = L_x1 / k_peak) in kpc."""
    n1, _, n3 = root_grid(snapshot_file)
    code_kpc = sim.code_length_cgs / u.kpc.to("cm")
    x1_length, x3_length = mesh_length(sim, 1), mesh_length(sim, 3)
    driving_code = x1_length / float(sim.reader.get("problem/turbulence", "kpeak"))
    return {
        "dx1_kpc": x1_length / n1 * code_kpc,
        "dx3_kpc": x3_length / n3 * code_kpc,
        "driving_code": driving_code,
        "driving_kpc": driving_code * code_kpc,
        "driving_area_cells": (driving_code / (x1_length / n1)) * (driving_code / (x3_length / n3)),
    }


# ----------------------------------------------------------------------------- w'^2 profiles

def variance_profiles(run_path, sim, snapshot_file, cell_counts):
    """Hot-gas w'^2(x2) over centred N x N horizontal patches, one profile per N (cached)."""
    snapshot_file = Path(snapshot_file)
    cell_counts = np.asarray(cell_counts, dtype=int)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    temperature_tag = f"{HOT_TEMPERATURE_CUT:.6e}".replace("+", "").replace(".", "p")
    cache_file = ANALYSIS_DIR / (
        f"variance_profiles__{'__'.join(run_path.parts[-3:])}__{snapshot_file.name}__"
        f"counts_{'-'.join(str(n) for n in cell_counts)}__Thot_{temperature_tag}.npz"
    )
    mtime_ns = snapshot_file.stat().st_mtime_ns
    if cache_file.is_file():
        try:
            with np.load(cache_file) as cached:
                if (np.array_equal(cached["horizontal_cell_counts"], cell_counts)
                        and int(cached["snapshot_mtime_ns"]) == mtime_ns
                        and float(cached["hot_temperature_cut"]) == HOT_TEMPERATURE_CUT):
                    return cached["x2_kpc"], cached["w2_profiles"]
        except (OSError, KeyError, ValueError) as exc:
            print(f"Ignoring invalid profile cache {cache_file}: {exc}")

    velocity_unit = sim.code_length_cgs / sim.code_time_cgs
    density_unit = sim.code_mass_cgs / sim.code_length_cgs**3
    pressure_unit = density_unit * velocity_unit**2
    with h5py.File(snapshot_file, "r") as handle:
        prim = handle["prim"]
        locations = handle["LogicalLocations"][()]
        block_n3, block_n2, block_n1 = map(int, handle["Info"].attrs["MeshBlockSize"])
        root_n3, root_n2, root_n1 = map(int, handle["Info"].attrs["RootGridSize"])
        if "Levels" in handle and np.any(handle["Levels"][()] != 0):
            raise ValueError("AMR levels are not supported")
        i0 = (root_n1 - cell_counts) // 2
        i1 = i0 + cell_counts
        k0 = (root_n3 - cell_counts) // 2
        k1 = k0 + cell_counts
        shape = (cell_counts.size, root_n2)
        count = np.zeros(shape)
        w_sum = np.zeros(shape)
        w2_sum = np.zeros(shape)
        for block, location in enumerate(locations):
            bi0, bj0, bk0 = block_n1 * int(location[0]), block_n2 * int(location[1]), block_n3 * int(location[2])
            x2_slice = slice(bj0, bj0 + block_n2)
            rho = prim[block, 0] * density_unit
            temperature = (prim[block, 4] * pressure_unit / rho / ut.constants.kb
                           * ut.constants.mu * ut.constants.mh)
            w_km_s = prim[block, 2] * velocity_unit / 1e5
            hot = temperature > HOT_TEMPERATURE_CUT
            for n in range(cell_counts.size):
                gi0, gi1 = max(bi0, i0[n]), min(bi0 + block_n1, i1[n])
                gk0, gk1 = max(bk0, k0[n]), min(bk0 + block_n3, k1[n])
                if gi0 >= gi1 or gk0 >= gk1:
                    continue
                patch = (slice(gk0 - bk0, gk1 - bk0), slice(None), slice(gi0 - bi0, gi1 - bi0))
                sel_hot, sel_w = hot[patch], w_km_s[patch]
                count[n, x2_slice] += np.sum(sel_hot, axis=(0, 2))
                w_sum[n, x2_slice] += np.sum(np.where(sel_hot, sel_w, 0.0), axis=(0, 2))
                w2_sum[n, x2_slice] += np.sum(np.where(sel_hot, sel_w**2, 0.0), axis=(0, 2))

    mean_w = np.divide(w_sum, count, out=np.full_like(w_sum, np.nan), where=count > 0)
    mean_w2 = np.divide(w2_sum, count, out=np.full_like(w2_sum, np.nan), where=count > 0)
    w2_profiles = np.maximum(mean_w2 - mean_w**2, 0.0)
    x2_min, x2_max = (float(sim.reader.get("parthenon/mesh", key)) for key in ("x2min", "x2max"))
    x2_kpc = ((x2_min + (np.arange(root_n2) + 0.5) * (x2_max - x2_min) / root_n2)
              * sim.code_length_cgs / u.kpc.to("cm"))
    np.savez(cache_file, x2_kpc=x2_kpc, w2_profiles=w2_profiles, horizontal_cell_counts=cell_counts,
             hot_temperature_cut=float(HOT_TEMPERATURE_CUT), snapshot_mtime_ns=np.int64(mtime_ns))
    print(f"Saved variance profiles to {cache_file}")
    return x2_kpc, w2_profiles


def gradient_vs_cell_count(run_path, sim, snapshots):
    """<|d w'^2/dx2|>/|g| over the central 60 % of x2, for every N and snapshot."""
    files = snapshot_files(run_path)
    n1, _, n3 = root_grid(files[snapshots[0]])
    n_max = min(n1, n3)
    cell_counts = CANDIDATE_CELL_COUNTS[CANDIDATE_CELL_COUNTS <= n_max]
    if cell_counts[-1] != n_max:
        cell_counts = np.append(cell_counts, n_max)
    kpc_per_code = sim.code_length_cgs / u.kpc.to("cm")
    x2_lo = float(sim.reader.get("parthenon/mesh", "x2min")) * kpc_per_code
    x2_span = mesh_length(sim, 2) * kpc_per_code

    per_snapshot = []
    for snapshot in snapshots:
        x2_kpc, profiles = variance_profiles(run_path, sim, files[snapshot], cell_counts)
        central = (x2_kpc >= x2_lo + 0.2 * x2_span) & (x2_kpc <= x2_lo + 0.8 * x2_span)
        means = []
        for w2 in profiles:
            valid = np.isfinite(x2_kpc) & np.isfinite(w2)
            dw2 = np.full_like(w2, np.nan, dtype=float)
            if np.count_nonzero(valid) >= 3:
                dw2[valid] = np.gradient(w2[valid], x2_kpc[valid], edge_order=2)
            # (km/s)^2 / kpc -> cm s^-2, over |g|
            normalised = np.abs(dw2) * 1e10 / u.kpc.to("cm") / np.abs(sim.g)
            means.append(np.nanmean(normalised[central & np.isfinite(normalised)]))
        per_snapshot.append(means)
    return cell_counts, np.asarray(per_snapshot, dtype=float)


# ----------------------------------------------------------------------------- panel data

def scale_panel():
    """Panel 1: dependence on the horizontal averaging scale."""
    out = {}
    for label, run_path in SCALE_RUNS.items():
        sim = StratifiedBox(str(run_path / "strat.in"), dir=str(run_path))
        geometry = driving_geometry(sim, snapshot_files(run_path)[SCALE_SNAPSHOTS[0]])
        cell_counts, per_snapshot = gradient_vs_cell_count(run_path, sim, SCALE_SNAPSHOTS)
        mean = np.nanmean(per_snapshot, axis=0)
        scales_kpc = cell_counts.astype(float) * np.sqrt(geometry["dx1_kpc"] * geometry["dx3_kpc"])
        fit_mask = (cell_counts.astype(float)**2 > geometry["driving_area_cells"]) & np.isfinite(mean) & (mean > 0)
        slope, intercept = np.polyfit(np.log10(scales_kpc[fit_mask]), np.log10(mean[fit_mask]), 1)
        out[label] = {
            "scale_over_Ldrive": scales_kpc / geometry["driving_kpc"],
            "mean": mean, "std": np.nanstd(per_snapshot, axis=0),
            "fit_mask": fit_mask, "fit_values": 10**intercept * scales_kpc**slope, "slope": slope,
        }
        print(f"{label}: slope above L_drive^2 = {slope:.3g}")
    return out


def listed_runs():
    runs = []
    for line in RUN_LIST.read_text().splitlines():
        path = line.split("#", 1)[0].strip()
        if path:
            runs.append(Path(path))
    return runs


def driving_scale_point(run_path, snapshots):
    """<|d w'^2/dx2|>/|g| at Delta = L_drive: mean and std over the given snapshots (cached)."""
    tag = "__".join(run_path.parts[-3:])
    cache_file = ANALYSIS_DIR / f"w2_gradient_Ldrive2__{tag}__snapshots_{'-'.join(map(str, snapshots))}.npz"
    sim = StratifiedBox(str(run_path / "strat.in"), dir=str(run_path))
    geometry = driving_geometry(sim, snapshot_files(run_path)[snapshots[0]])
    point = {
        "run": str(run_path),
        "injection_mach": injection_mach(run_path, sim),
        "H_over_Ldrive": sim.H / (geometry["driving_code"] * sim.code_length_cgs),
    }
    if cache_file.is_file():
        with np.load(cache_file) as cached:
            point.update(mean=float(cached["mean"]), std=float(cached["std"]))
        print(f"Loaded {cache_file.name}")
        return point
    cell_counts, per_snapshot = gradient_vs_cell_count(run_path, sim, snapshots)
    scales_kpc = cell_counts.astype(float) * np.sqrt(geometry["dx1_kpc"] * geometry["dx3_kpc"])
    index = int(np.argmin(np.abs(np.log(scales_kpc / geometry["driving_kpc"]))))
    point.update(mean=float(np.nanmean(per_snapshot, axis=0)[index]),
                 std=float(np.nanstd(per_snapshot, axis=0)[index]))
    np.savez(cache_file, **{k: v for k, v in point.items() if k != "run"},
             sampling_scale_kpc=scales_kpc[index], driving_length_kpc=geometry["driving_kpc"],
             snapshot_numbers=np.array(snapshots, dtype=int))
    print(f"{run_path}: computed, snapshots {snapshots}")
    return point


def snapshot_window(run_path, count=10):
    """`count` snapshots, preferring 30-40, then those nearest 35 (empty if none)."""
    available = snapshot_files(run_path)
    window = sorted(s for s in available if 30 <= s <= 40)
    nearby = sorted((s for s in available if s not in window), key=lambda s: abs(s - 35))
    return tuple(sorted((window + nearby)[:count]))


def panel_points(select):
    points = []
    for run_path in listed_runs():
        if not select(run_path):
            continue
        snapshots = snapshot_window(run_path)
        if not snapshots:
            print(f"Skipping {run_path}: no primitive snapshots")
            continue
        points.append(driving_scale_point(run_path, snapshots))
    return points


def mach_panel():
    """Panel 2: r500 runs (no Fr variants)."""
    points = panel_points(lambda p: re.fullmatch(r"r500(?:_.+)?", p.name) and "Fr" not in p.name)
    return sorted(points, key=lambda p: p["injection_mach"])


def height_panel():
    """Panel 3: m0.5 and m0.8 runs; error bars are the std over the same 10 snapshots as panel 2."""
    points = panel_points(lambda p: any(m in p.parts for m in ("m0.5", "m0.8")))
    return sorted(points, key=lambda p: p["H_over_Ldrive"])


def compute_data():
    data = {}
    for label, panel in scale_panel().items():
        key = label.replace("/", "_")
        for name, value in panel.items():
            data[f"scale__{key}__{name}"] = value
    for prefix, points, fields in (("mach", mach_panel(), ("injection_mach", "mean", "std")),
                                   ("height", height_panel(), ("H_over_Ldrive", "injection_mach", "mean", "std"))):
        for field in fields:
            data[f"{prefix}__{field}"] = np.array([p[field] for p in points], dtype=float)
        data[f"{prefix}__run"] = np.array([p["run"] for p in points])
    data["scale_labels"] = np.array(list(SCALE_RUNS))
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(DATA_FILE, **data)
    print(f"Saved {DATA_FILE}")
    return dict(np.load(DATA_FILE))


# ----------------------------------------------------------------------------- figure

def positive_band(ax, x, mean, std, **kwargs):
    ax.fill_between(x, np.maximum(mean - std, np.finfo(float).tiny), mean + std,
                    alpha=0.2, linewidth=0, **kwargs)


def local_linear_smooth(log_x, log_y, log_x_grid, bandwidth):
    """Gaussian-weighted local linear regression of log_y on log_x, evaluated on log_x_grid."""
    smoothed = np.empty_like(log_x_grid)
    for i, x0 in enumerate(log_x_grid):
        weights = np.exp(-0.5 * ((log_x - x0) / bandwidth) ** 2)
        dx = log_x - x0
        s0, s1, s2 = weights.sum(), (weights * dx).sum(), (weights * dx**2).sum()
        t0, t1 = (weights * log_y).sum(), (weights * dx * log_y).sum()
        denominator = s0 * s2 - s1**2
        smoothed[i] = (s2 * t0 - s1 * t1) / denominator if denominator > 1e-12 * s0**2 else t0 / s0
    return smoothed


def smooth_band(ax, x, mean, std, bandwidth_fraction=0.12, **kwargs):
    """Smooth 1-sigma band: the edges mean +/- std are smoothed in log-log space.

    Runs at the same x and point-to-point jitter are averaged by a local linear
    fit with a Gaussian kernel whose width is a fraction of the log x range.
    """
    log_x = np.log10(x)
    upper = np.log10(mean + std)
    lower = np.log10(np.maximum(mean - std, 0.05 * mean))  # stay finite on the log axis
    bandwidth = bandwidth_fraction * np.ptp(log_x)
    log_grid = np.linspace(log_x.min(), log_x.max(), 300)
    smooth_upper = local_linear_smooth(log_x, upper, log_grid, bandwidth)
    smooth_lower = local_linear_smooth(log_x, lower, log_grid, bandwidth)
    ax.fill_between(10**log_grid, 10**np.minimum(smooth_lower, smooth_upper), 10**smooth_upper,
                    alpha=0.2, linewidth=0, **kwargs)


def reference_line(ax, x, y, slope, x_ref, **kwargs):
    """Power law of fixed slope normalised to the log-mean of (x, y)."""
    intercept = np.mean(np.log10(y) - slope * np.log10(x))
    ax.plot(x_ref, 10**intercept * x_ref**slope, color="0.15", **kwargs)


def plot(data, output):
    import matplotlib.pyplot as plt
    try:
        plt.style.use("custom_plot")
    except OSError:
        pass
    plt.rcParams["text.usetex"] = False
    fig, (ax_scale, ax_mach, ax_height) = plt.subplots(1, 3, figsize=(21, 5.5), constrained_layout=True)

    # Panel 1: dependence on horizontal averaging scale.
    labels = [str(label) for label in data["scale_labels"]]
    for i, label in enumerate(labels):
        key = f"scale__{label.replace('/', '_')}__"
        x, mean, std = (data[key + name] for name in ("scale_over_Ldrive", "mean", "std"))
        fit_mask, fit_values = data[key + "fit_mask"].astype(bool), data[key + "fit_values"]
        line, = ax_scale.plot(x[5:], mean[5:], lw=2)
        color = line.get_color()
        positive_band(ax_scale, x, mean, std, color=color)
        ax_scale.scatter(x[:6], mean[:6], color=color, marker="o", alpha=0.2, zorder=3)
        ax_scale.scatter(x[6:], mean[6:], color=color, marker="o", zorder=3)
        ax_scale.plot(x[fit_mask], fit_values[fit_mask], color=color, ls="--", lw=2,
                      label=rf"$m={float(data[key + 'slope']):.0f}$" if i == 1 else "_nolegend_")
        ax_scale.axvline(1.0, color=color, ls=":", lw=1.5, alpha=0.8)
    key = f"scale__{labels[0].replace('/', '_')}__"
    x, mean, mask = data[key + "scale_over_Ldrive"], data[key + "mean"], data[key + "fit_mask"].astype(bool)
    mask &= np.isfinite(mean) & (mean > 0)
    reference_line(ax_scale, x[mask], mean[mask], -1 / 3, np.geomspace(np.nanmin(x), np.nanmax(x), 200),
                   ls="-.", lw=2.2, label=r"$m=-1/3$")
    ax_scale.set_xlabel(r"$\Delta/L_{\rm drive}$")
    ax_scale.set_ylabel(r"$\langle|d w^{\prime2}/d x_2|\rangle_\Delta/|g|$")
    ax_scale.legend(fontsize=8)

    # Panel 2: r500 runs versus injection Mach.
    mach, mean, std = data["mach__injection_mach"], data["mach__mean"], data["mach__std"]
    ok = np.isfinite(mach) & (mach > 0) & np.isfinite(mean) & (mean > 0)
    mach, mean, std = mach[ok], mean[ok], std[ok]
    line, = ax_mach.plot(mach, mean, marker="o", lw=2)
    smooth_band(ax_mach, mach, mean, std, color=line.get_color())
    reference_line(ax_mach, mach, mean, 2.0, np.geomspace(mach.min(), mach.max(), 200),
                   ls="--", lw=2, label=r"$m=2$")
    ax_mach.set_xlabel(r"$\mathcal{M}_{\rm inj}$")
    ax_mach.set_ylabel(r"$\langle|d w^{\prime2}/d x_2|\rangle_{L_{\rm drive}}/|g|$")
    ax_mach.legend()

    # Panel 3: m0.5 and m0.8 runs versus H/L_drive, normalised by Mach squared.
    h, m_inj = data["height__H_over_Ldrive"], data["height__injection_mach"]
    mean, std = data["height__mean"] / m_inj**2, data["height__std"] / m_inj**2
    ok = np.isfinite(h) & (h > 0) & np.isfinite(m_inj) & (m_inj > 0) & np.isfinite(mean) & (mean > 0)
    h, mean, std = h[ok], mean[ok], std[ok]
    line, = ax_height.plot(h, mean, marker="o", lw=2)
    smooth_band(ax_height, h, mean, std, color=line.get_color())
    reference_line(ax_height, h, mean, 1.0, np.geomspace(h.min(), h.max(), 200),
                   ls="--", lw=2, label=r"$m=1$")
    ax_height.set_xlabel(r"$H/L_{\rm drive}$")
    ax_height.set_ylabel(r"$\langle|d w^{\prime2}/d x_2|\rangle_{L_{\rm drive}}/"
                         r"(\mathcal{M}_{\rm inj}^2|g|)$")
    ax_height.legend()

    for ax in (ax_scale, ax_mach, ax_height):
        ax.set_xscale("log", base=10)
        ax.set_yscale("log")
        ax.grid(alpha=0.25, which="both")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--recompute", action="store_true",
                        help=f"rebuild {DATA_FILE.name} from the runs (per-run caches in ~/Analysis are reused)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    matplotlib.use("Agg")
    data = dict(np.load(DATA_FILE)) if DATA_FILE.is_file() and not args.recompute else compute_data()
    plot(data, args.output)


if __name__ == "__main__":
    main()
