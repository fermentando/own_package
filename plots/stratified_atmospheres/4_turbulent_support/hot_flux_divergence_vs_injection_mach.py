#!/usr/bin/env python3
"""Time-average normalized hot-gas momentum-flux divergence versus injection Mach.

For each run listed in mach_dependence.txt, this computes the same quantity as
hot_velocity_product_profiles_x2: hot T > 1e5 K, x2 height, w=v2,
|d<x rho wprime wprime>/dx2| / (<rho_h> |g|), a centered x2 rolling
mean, the central 70 percent spatial mean, and finally its temporal mean.
"""

import argparse
import csv
import gc
import hashlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ["PATH"] = (
    f"{Path.home()}/Packages/texlive/2025/bin/x86_64-linux:"
    f"{os.environ.get('PATH', '')}"
)

import h5py
import matplotlib.pyplot as plt
import numpy as np

import utils as ut
from adjust_ics import StratifiedBox
from mass_mdot_by_injection_mach import blob_injection_time
from tgrow_by_radius_mach import (
    box_volume,
    find_input_file,
    history_columns,
    radius_group,
    read_paths,
)

DEFAULT_PATHS = Path("/viper/ptmp/ferhi/InfallTurbulent/mach_dependence.txt")
DEFAULT_OUTPUT = Path("hot_flux_divergence_vs_injection_mach.png")
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[1] / ".hot_flux_divergence_cache"
CACHE_VERSION = 5


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths_file", nargs="?", type=Path, default=DEFAULT_PATHS)
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--csv-output", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--hot-cut", type=float, default=1.0e5)
    parser.add_argument("--start-tsc", type=float, default=1.0)
    parser.add_argument("--end-tsc", type=float)
    parser.add_argument("--rolling-window", type=int, default=9)
    parser.add_argument("--central-fraction", type=float, default=0.70)
    parser.add_argument("--normalization", type=float, default=1.0)
    parser.add_argument("--snapshot-stride", type=int, default=1)
    parser.add_argument(
        "--max-snapshots", type=int, default=5,
        help="Maximum number of valid snapshots used per run. Default: 5.",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def snapshot_number(path):
    return int(path.stem.split(".")[-1])


def snapshot_time_code(path):
    with h5py.File(path, "r") as handle:
        return float(handle["Info"].attrs["Time"])


def centered_rolling_nanmean(values, window):
    values = np.asarray(values, dtype=float)
    window = max(1, int(window))
    if window == 1:
        return values.copy()
    kernel = np.ones(window, dtype=float)
    finite = np.isfinite(values)
    rolling_sum = np.convolve(np.where(finite, values, 0.0), kernel, mode="same")
    rolling_count = np.convolve(finite.astype(float), kernel, mode="same")
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(rolling_count > 0, rolling_sum / rolling_count, np.nan)


def injection_mach(run, input_file, injection_time_code):
    history_file = run / "out" / "parthenon.out1.hst"
    names = history_columns(history_file)
    data = np.atleast_2d(np.loadtxt(history_file))
    columns = {name: data[:, index] for index, name in enumerate(names)}
    if "time" not in columns or "Ms" not in columns:
        raise KeyError(f"{history_file} must contain time and Ms columns")
    index = int(np.argmin(np.abs(columns["time"] - injection_time_code)))
    return float(columns["Ms"][index] / box_volume(input_file))


def cache_path_for_run(run, cache_dir):
    digest = hashlib.sha1(str(run.resolve()).encode()).hexdigest()[:12]
    readable = "_".join(run.parts[-3:]).replace(".", "p")
    return cache_dir / f"{readable}_{digest}.npz"


def cache_signature(config):
    return "|".join([
        f"v={CACHE_VERSION}",
        f"hot={config['hot_cut']:.17g}",
        f"roll={config['rolling_window']}",
        f"central={config['central_fraction']:.17g}",
        f"norm={config['normalization']:.17g}",
        "height=x2", "variance=wprime2", "w=v2",
    ])


def load_snapshot_cache(cache_file, signature):
    if not cache_file.is_file():
        return {}
    try:
        with np.load(cache_file) as cached:
            if str(cached["signature"].item()) != signature:
                return {}
            numbers = cached["snapshot_numbers"].astype(int)
            sizes = cached["file_sizes"].astype(np.int64)
            mtimes = cached["mtime_ns"].astype(np.int64)
            times = cached["times_tsc"].astype(float)
            values = cached["spatial_values"].astype(float)
            reynolds_values = cached["reynolds_gradient_values"].astype(float)
            density_values = cached["density_gradient_values"].astype(float)
            w2_values = cached["w2_gradient_values"].astype(float)
        return {
            int(number): (int(size), int(mtime), float(time), float(value), float(reynolds), float(density), float(w2))
            for number, size, mtime, time, value, reynolds, density, w2 in zip(
                numbers, sizes, mtimes, times, values, reynolds_values, density_values, w2_values
            )
        }
    except Exception as exc:
        print(f"Warning: ignoring unreadable cache {cache_file}: {exc}", flush=True)
        return {}


def save_snapshot_cache(cache_file, signature, cached_points):
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    numbers = np.array(sorted(cached_points), dtype=int)
    rows = [cached_points[int(number)] for number in numbers]
    temporary = cache_file.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        signature=np.array(signature),
        snapshot_numbers=numbers,
        file_sizes=np.array([row[0] for row in rows], dtype=np.int64),
        mtime_ns=np.array([row[1] for row in rows], dtype=np.int64),
        times_tsc=np.array([row[2] for row in rows], dtype=float),
        spatial_values=np.array([row[3] for row in rows], dtype=float),
        reynolds_gradient_values=np.array([row[4] for row in rows], dtype=float),
        density_gradient_values=np.array([row[5] for row in rows], dtype=float),
        w2_gradient_values=np.array([row[6] for row in rows], dtype=float),
    )
    temporary.replace(cache_file)


def snapshot_spatial_value(
    path, sim, hot_cut, rolling_window, central_fraction, normalization
):
    """Compute one snapshot using one algebraic hot-cell moment pass."""
    with h5py.File(path, "r") as handle:
        prim = handle["prim"]
        logical_locations = handle["LogicalLocations"][()]
        mesh_block_size = handle["Info"].attrs["MeshBlockSize"]
        root_grid_size = handle["Info"].attrs["RootGridSize"]
        number_blocks = int(handle["Info"].attrs["NumMeshBlocks"])
        block_n3, block_n2, block_n1 = map(int, mesh_block_size)
        root_n3, root_n2, root_n1 = map(int, root_grid_size)
        if "Levels" in handle and np.any(handle["Levels"][()] != 0):
            raise ValueError("AMR levels are not supported by the x2 block mapping")

        reader = sim.reader
        code_length = float(reader.get("units", "code_length_cgs"))
        code_time = float(reader.get("units", "code_time_cgs"))
        code_mass = float(reader.get("units", "code_mass_cgs"))
        velocity_unit = code_length / code_time
        density_unit = code_mass / code_length**3
        pressure_unit = density_unit * velocity_unit**2

        count = np.zeros(root_n2, dtype=np.float64)
        sum_w = np.zeros(root_n2, dtype=np.float64)
        sum_w2 = np.zeros(root_n2, dtype=np.float64)
        sum_rho = np.zeros(root_n2, dtype=np.float64)
        sum_rho_w = np.zeros(root_n2, dtype=np.float64)
        sum_rho_w2 = np.zeros(root_n2, dtype=np.float64)

        for block_index in range(number_blocks):
            location_x1, location_x2, location_x3 = logical_locations[block_index]
            start_x2 = block_n2 * int(location_x2)
            stop_x2 = start_x2 + block_n2
            rho = prim[block_index, 0, :, :, :] * density_unit
            pressure = prim[block_index, 4, :, :, :] * pressure_unit
            temperature = (
                pressure / rho / ut.constants.kb * ut.constants.mu * ut.constants.mh
            )
            velocity_w = prim[block_index, 2, :, :, :] * velocity_unit
            hot = temperature > hot_cut
            index = slice(start_x2, stop_x2)
            count[index] += np.sum(hot, axis=(0, 2))
            sum_w[index] += np.sum(np.where(hot, velocity_w, 0.0), axis=(0, 2))
            sum_w2[index] += np.sum(
                np.where(hot, velocity_w**2, 0.0), axis=(0, 2)
            )
            sum_rho[index] += np.sum(np.where(hot, rho, 0.0), axis=(0, 2))
            sum_rho_w[index] += np.sum(
                np.where(hot, rho * velocity_w, 0.0), axis=(0, 2)
            )
            sum_rho_w2[index] += np.sum(
                np.where(hot, rho * velocity_w**2, 0.0), axis=(0, 2)
            )

    with np.errstate(divide="ignore", invalid="ignore"):
        mean_w = np.where(count > 0, sum_w / count, np.nan)
        mean_rho = np.where(count > 0, sum_rho / count, np.nan)
        vertical_variance = np.where(
            count > 0, sum_w2 / count - mean_w**2, np.nan
        )
        reynolds_stress = vertical_variance
        momentum_flux = np.where(
            count > 0,
            (sum_rho_w2 - 2.0 * mean_w * sum_rho_w + mean_w**2 * sum_rho)
            / count,
            np.nan,
        )

    reader = sim.reader
    x2_min = float(reader.get("parthenon/mesh", "x2min"))
    x2_max = float(reader.get("parthenon/mesh", "x2max"))
    x2_code = x2_min + (np.arange(root_n2) + 0.5) * (x2_max - x2_min) / root_n2
    x2_cgs = x2_code * sim.code_length_cgs
    flux_gradient = np.gradient(momentum_flux, x2_cgs, edge_order=2)
    reynolds_gradient = np.gradient(reynolds_stress, x2_cgs, edge_order=2)
    w2_gradient = np.gradient(vertical_variance, x2_cgs, edge_order=2)
    density_gradient = np.gradient(mean_rho, x2_cgs, edge_order=2)
    density_scale_height = float(np.abs(sim.H))
    with np.errstate(divide="ignore", invalid="ignore"):
        normalized = np.abs(flux_gradient) / (
            normalization * mean_rho * np.abs(sim.g)
        )
        normalized_reynolds = (
            np.abs(reynolds_gradient) * density_scale_height / vertical_variance
        )
        normalized_density = (
            np.abs(density_gradient) * density_scale_height / mean_rho
        )
    smoothed = centered_rolling_nanmean(normalized, rolling_window)
    reynolds_smoothed = centered_rolling_nanmean(normalized_reynolds, rolling_window)
    w2_smoothed = centered_rolling_nanmean(np.abs(w2_gradient), rolling_window)
    density_smoothed = centered_rolling_nanmean(normalized_density, rolling_window)
    edge_fraction = 0.5 * (1.0 - central_fraction)
    span = x2_cgs[-1] - x2_cgs[0]
    central = (
        (x2_cgs >= x2_cgs[0] + edge_fraction * span)
        & (x2_cgs <= x2_cgs[-1] - edge_fraction * span)
    )
    finite = central & np.isfinite(smoothed) & (smoothed > 0)
    reynolds_finite = central & np.isfinite(reynolds_smoothed)
    w2_finite = central & np.isfinite(w2_smoothed)
    density_finite = central & np.isfinite(density_smoothed)
    if (not np.any(finite) or not np.any(reynolds_finite)
            or not np.any(density_finite) or not np.any(w2_finite)):
        raise ValueError("No finite values in the central x2 region")
    return (
        float(np.mean(smoothed[finite])),
        float(np.mean(reynolds_smoothed[reynolds_finite])),
        float(np.mean(density_smoothed[density_finite])),
        float(np.mean(w2_smoothed[w2_finite])),
    )


def analyze_run(run_string, config):
    run = Path(run_string)
    input_file = find_input_file(run)
    group = radius_group(run, input_file)
    if group not in ("r5000", "r500", "r50/r10"):
        raise ValueError(f"unsupported radius group {group}")
    sim = StratifiedBox(str(input_file), dir=str(run))
    cloud_radius = float(sim.r_cloud_inserted)
    cs_hot = float(sim._get_c_s(sim.T_base))
    x1_min = float(sim.reader.get("parthenon/mesh", "x1min"))
    x1_max = float(sim.reader.get("parthenon/mesh", "x1max"))
    half_box_x1 = 0.5 * (x1_max - x1_min) * sim.code_length_cgs
    injection_time_code, injection_source = blob_injection_time(str(run), sim)
    mach = injection_mach(run, input_file, injection_time_code)
    mach2_cs2_over_gL = mach**2 * cs_hot**2 / (np.abs(sim.g) * half_box_x1)
    t_sc_seconds = sim._get_c_s(sim.T_base) / np.abs(sim.g)

    snapshot_files = sorted(
        [
            path for path in (run / "out").glob("parthenon.prim.*.phdf")
            if path.stem.split(".")[-1].isdigit()
        ],
        key=snapshot_number,
    )
    snapshot_times = np.array([snapshot_time_code(path) for path in snapshot_files])
    times_tsc = (
        (snapshot_times - injection_time_code) * sim.code_time_cgs / t_sc_seconds
    )
    selected = np.isfinite(times_tsc) & (times_tsc >= config["start_tsc"])
    if config["end_tsc"] is not None:
        selected &= times_tsc <= config["end_tsc"]
    snapshot_files = list(np.asarray(snapshot_files, dtype=object)[selected])
    times_tsc = times_tsc[selected]
    stride = config["snapshot_stride"]
    snapshot_files = snapshot_files[::stride]
    times_tsc = times_tsc[::stride]
    if not snapshot_files:
        raise ValueError(f"no snapshots at t/tsc >= {config['start_tsc']:g}")

    signature = cache_signature(config)
    cache_file = cache_path_for_run(run, Path(config["cache_dir"]))
    cached_points = {} if config["force"] else load_snapshot_cache(cache_file, signature)
    values = []
    reynolds_values = []
    density_values = []
    w2_values = []
    selected_times = []
    total = len(snapshot_files)
    print(
        f"[{run}] group={group}, Mach={mach:.5g}, snapshots={total}, "
        f"injection={injection_time_code:.6g} ({injection_source})",
        flush=True,
    )
    for index, (path, time_tsc) in enumerate(zip(snapshot_files, times_tsc), start=1):
        number = snapshot_number(path)
        stat = path.stat()
        cached = cached_points.get(number)
        cache_valid = (
            cached is not None
            and cached[0] == stat.st_size
            and cached[1] == stat.st_mtime_ns
            and np.isclose(cached[2], time_tsc)
        )
        try:
            if cache_valid:
                value, reynolds_value, density_value, w2_value = cached[3:]
            else:
                value, reynolds_value, density_value, w2_value = snapshot_spatial_value(
                    path, sim, config["hot_cut"], config["rolling_window"],
                    config["central_fraction"], config["normalization"],
                )
                cached_points[number] = (
                    stat.st_size, stat.st_mtime_ns, float(time_tsc), value,
                    reynolds_value, density_value,
                    w2_value,
                )
        except Exception as exc:
            print(
                f"[{run.name}] skipping invalid snapshot {number}: {exc}",
                file=sys.stderr, flush=True,
            )
            continue
        if np.isfinite(value) and value > 0:
            values.append(value)
            reynolds_values.append(reynolds_value)
            density_values.append(density_value)
            w2_values.append(w2_value)
            selected_times.append(time_tsc)
        if index % 2 == 0 or index == total:
            save_snapshot_cache(cache_file, signature, cached_points)
            print(
                f"[{run.name}] scanned {index}/{total}; valid={len(values)}"
                f"/{config['max_snapshots']}", flush=True,
            )
        if (
            config["max_snapshots"] is not None
            and len(values) >= config["max_snapshots"]
        ):
            save_snapshot_cache(cache_file, signature, cached_points)
            break
        gc.collect()

    values = np.asarray(values, dtype=float)
    reynolds_values = np.asarray(reynolds_values, dtype=float)
    density_values = np.asarray(density_values, dtype=float)
    w2_values = np.asarray(w2_values, dtype=float)
    selected_times = np.asarray(selected_times, dtype=float)
    finite = np.isfinite(values) & (values > 0)
    values = values[finite]
    reynolds_values = reynolds_values[finite]
    density_values = density_values[finite]
    w2_values = w2_values[finite]
    selected_times = selected_times[finite]
    if values.size == 0:
        raise ValueError("no finite positive snapshot averages")
    mean = float(np.mean(values)) 
    if values.size > 1:
        std = float(np.std(values, ddof=1))
        sem = float(std / np.sqrt(values.size))
    else:
        std = 0.0
        sem = 0.0
    reynolds_mean = float(np.mean(reynolds_values))
    reynolds_sem = float(np.std(reynolds_values, ddof=1) / np.sqrt(values.size)) if values.size > 1 else 0.0
    density_mean = float(np.mean(density_values))
    density_sem = float(np.std(density_values, ddof=1) / np.sqrt(values.size)) if values.size > 1 else 0.0
    w2_mean = float(np.mean(w2_values))
    w2_sem = float(np.std(w2_values, ddof=1) / np.sqrt(values.size)) if values.size > 1 else 0.0
    return {
        "run": str(run), "group": group, "mach": mach,
        "cloud_radius": cloud_radius,
        "mach2_cs2_over_gL": mach2_cs2_over_gL,
        "n_snapshots": int(values.size),
        "time_min_tsc": float(np.min(selected_times)),
        "time_max_tsc": float(np.max(selected_times)),
        "mean": mean, "std": std, "sem": sem,
        "reynolds_gradient_mean": reynolds_mean,
        "reynolds_gradient_sem": reynolds_sem,
        "density_gradient_mean": density_mean,
        "density_gradient_sem": density_sem,
        "w2_gradient_mean": w2_mean,
        "w2_gradient_sem": w2_sem,
    }


def write_csv(path, results):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "run", "group", "mach", "cloud_radius", "mach2_cs2_over_gL", "n_snapshots", "time_min_tsc",
        "time_max_tsc", "mean", "std", "sem",
        "reynolds_gradient_mean", "reynolds_gradient_sem",
        "density_gradient_mean", "density_gradient_sem",
        "w2_gradient_mean", "w2_gradient_sem",
    ]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)


def draw_summary(results, output, show):
    try:
        plt.style.use("custom_plot")
    except OSError:
        pass
    colors = {"r5000": "tab:red", "r500": "0.35", "r50/r10": "tab:blue"}
    markers = {"r5000": "^", "r500": "o", "r50/r10": "s"}
    fig, axes = plt.subplots(
        3, 2, figsize=(14, 17), constrained_layout=True
    )
    ax, ax_ratio = axes[0]
    ax_reynolds, ax_density = axes[1]
    ax_w2, ax_unused = axes[2]
    ax_unused.set_visible(False)
    for group in ("r5000", "r500", "r50/r10"):
        rows = sorted(
            [row for row in results if row["group"] == group],
            key=lambda row: row["mach"],
        )
        if not rows:
            continue
        ax.errorbar(
            np.array([row["mach"] for row in rows]),
            np.array([row["mean"] for row in rows]),
            yerr=np.array([row["sem"] for row in rows]),
            fmt=markers[group], color=colors[group], markeredgecolor="black",
            markeredgewidth=0.6, markersize=7, capsize=3, elinewidth=1.1,
            linestyle="none", label=group,
        )
        ax_ratio.scatter(
            np.array([row["mach"] for row in rows]),
            np.array([row["mach2_cs2_over_gL"] for row in rows]),
            marker=markers[group], color=colors[group], edgecolor="black",
            linewidth=0.6, s=55, label=group,
        )
        for diagnostic_ax, mean_key, sem_key in (
            (ax_reynolds, "reynolds_gradient_mean", "reynolds_gradient_sem"),
            (ax_density, "density_gradient_mean", "density_gradient_sem"),
            (ax_w2, "w2_gradient_mean", "w2_gradient_sem"),
        ):
            diagnostic_ax.errorbar(
                np.array([row["mach"] for row in rows]),
                np.array([row[mean_key] for row in rows]),
                yerr=np.array([row[sem_key] for row in rows]),
                fmt=markers[group], color=colors[group], markeredgecolor="black",
                markeredgewidth=0.6, markersize=7, capsize=3, elinewidth=1.1,
                linestyle="none", label=group,
            )
    ax.set_yscale("log")
    ax.set_xlabel("Mach number at injection")
    ax.set_ylabel(
        r"$r_{\rm cloud}\,\left\langle"
        r"|\partial_{x_2}\langle\rho w^{\prime}w^{\prime}\rangle_{\rm hot}|/"
        r"(\langle\rho_h\rangle |g|)"
        r"\right\rangle_{x_2,t}$"
    )
    ax.set_title("Time-averaged hot-gas momentum-flux divergence")
    ax.grid(alpha=0.22, which="both")
    ax.legend(title="Cloud radius")
    ax_ratio.set_xlabel("Mach number at injection")
    ax_ratio.set_ylabel(
        r"$\mathcal{M}_{\rm inj}^2 c_{s,\rm hot}^2/(|g|L)$"
    )
    ax_ratio.set_title(
        r"Turbulent acceleration ratio, $L=L_{x_1}/2$"
    )
    ax_ratio.set_yscale("symlog", linthresh=1e-4)
    ax_ratio.grid(alpha=0.22, which="both")
    ax_ratio.legend(title="Cloud radius")
    ax_reynolds.set_xlabel("Mach number at injection")
    ax_reynolds.set_ylabel(
        r"$\left\langle H|\partial_{x_2}\langle w^{\prime}w^{\prime}\rangle_{\rm hot}|/"
        r"\langle w^{\prime 2}\rangle_{\rm hot}\right\rangle_{x_2,t}$"
    )
    ax_reynolds.set_title(r"Vertical-variance gradient normalized by $w^{\prime 2}/H$")
    ax_density.set_xlabel("Mach number at injection")
    ax_density.set_ylabel(
        r"$\left\langle H|\partial_{x_2}\langle\rho\rangle_{\rm hot}|/"
        r"\langle\rho\rangle_{\rm hot}\right\rangle_{x_2,t}$"
    )
    ax_density.set_title(r"Density gradient normalized by $\rho/H$")
    ax_w2.set_xlabel("Mach number at injection")
    ax_w2.set_ylabel(
        "mean absolute x2 derivative of hot w-prime squared"
    )
    ax_w2.set_title("Hot-gas vertical-variance gradient")
    for diagnostic_ax in (ax_reynolds, ax_density, ax_w2):
        diagnostic_ax.set_yscale("log")
        diagnostic_ax.grid(alpha=0.22, which="both")
        diagnostic_ax.legend(title="Cloud radius")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    print(f"Saved figure: {output}", flush=True)
    if show:
        plt.show()
    plt.close(fig)


def save_progress(results, csv_output, figure_output):
    """Checkpoint the table and redraw the figure after each completed run."""
    ordered = sorted(
        results, key=lambda row: (row["group"], row["mach"], row["run"])
    )
    write_csv(csv_output, ordered)
    draw_summary(ordered, figure_output, show=False)
    suffix = "s" if len(ordered) != 1 else ""
    print(
        f"Updated progress plot ({len(ordered)} completed run{suffix})",
        flush=True,
    )


def main():
    args = parse_args()
    if not 0 < args.central_fraction <= 1:
        raise SystemExit("--central-fraction must lie in (0, 1]")
    if args.rolling_window < 1 or args.snapshot_stride < 1:
        raise SystemExit("rolling window and snapshot stride must be positive")
    if args.max_snapshots is not None and args.max_snapshots < 1:
        raise SystemExit("--max-snapshots must be positive")
    if args.normalization <= 0:
        raise SystemExit("--normalization must be positive")

    runs = []
    for run in read_paths(args.paths_file):
        try:
            input_file = find_input_file(run)
            if radius_group(run, input_file) in ("r5000", "r500", "r50/r10"):
                runs.append(run)
        except Exception as exc:
            print(f"Skipping catalog entry {run}: {exc}", file=sys.stderr)
    print(f"Runs to analyze: {len(runs)}", flush=True)
    config = {
        "hot_cut": args.hot_cut, "start_tsc": args.start_tsc,
        "end_tsc": args.end_tsc, "rolling_window": args.rolling_window,
        "central_fraction": args.central_fraction,
        "normalization": args.normalization,
        "snapshot_stride": args.snapshot_stride,
        "max_snapshots": args.max_snapshots,
        "cache_dir": str(args.cache_dir), "force": args.force,
    }

    results = []
    csv_output = args.csv_output or args.output.with_suffix(".csv")
    workers = max(1, min(args.workers, len(runs)))
    if workers == 1:
        for run in runs:
            try:
                results.append(analyze_run(str(run), config))
                save_progress(results, csv_output, args.output)
            except Exception as exc:
                print(f"Skipping {run}: {exc}", file=sys.stderr, flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(analyze_run, str(run), config): run for run in runs
            }
            for future in as_completed(futures):
                run = futures[future]
                try:
                    results.append(future.result())
                    save_progress(results, csv_output, args.output)
                except Exception as exc:
                    print(f"Skipping {run}: {exc}", file=sys.stderr, flush=True)
    if not results:
        raise SystemExit("No runs produced a valid result")
    results.sort(key=lambda row: (row["group"], row["mach"], row["run"]))
    if args.show:
        draw_summary(results, args.output, show=True)
    print(f"Saved table: {csv_output}", flush=True)
    print("\nRun summary (error is temporal SEM):", flush=True)
    print("group      Mach       mean          SEM       N  run", flush=True)
    for row in results:
        print(
            f"{row['group']:<9} {row['mach']:>7.4f} "
            f"{row['mean']:>12.5e} {row['sem']:>10.3e} "
            f"{row['n_snapshots']:>4d}  {row['run']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
