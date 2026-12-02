#!/usr/bin/env python3
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import glob
import hashlib
import os
import re
import sys
from contextlib import contextmanager

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import label, sum as ndi_sum


ATHENAPK_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../athenapk"))
if ATHENAPK_DIR not in sys.path:
    sys.path.insert(0, ATHENAPK_DIR)


MSUN_CGS = 1.98847e33
MYR_CGS = 1.0e6 * 365.25 * 24.0 * 3600.0
VELOCITY_LINTHRESH_KMS = 1.0


@contextmanager
def no_input_file_writes():
    """StratifiedBox computes what we need, but its initializer saves inputs."""
    import utils as ut

    original_save = ut.AthenaPKInputFileReader.save
    ut.AthenaPKInputFileReader.save = lambda self: None
    try:
        yield
    finally:
        ut.AthenaPKInputFileReader.save = original_save


def snapshot_number(path):
    match = re.search(r"\.(\d+)\.phdf$", os.path.basename(path))
    if match is None:
        return -1
    return int(match.group(1))


def get_snapshot_files(run_dir, start_index):
    pattern = os.path.join(run_dir, "out", "parthenon.prim.*.phdf")
    files = sorted(glob.glob(pattern), key=snapshot_number)
    return [path for path in files if snapshot_number(path) >= start_index]


def object_array(values):
    arr = np.empty(len(values), dtype=object)
    for i, value in enumerate(values):
        arr[i] = np.asarray(value)
    return arr


def cache_settings_key(run_dir, start_index, temp_cut, time_kind=None):
    payload = f"{os.path.abspath(run_dir)}|start={start_index}|temp={temp_cut:.17g}|v3"
    if time_kind is not None:
        payload += f"|time={time_kind}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def default_cache_dir(output):
    output_dir = os.path.dirname(os.path.abspath(output)) or os.getcwd()
    output_base = os.path.splitext(os.path.basename(output))[0]
    return os.path.join(output_dir, f".{output_base}_cache")


def cache_path_for_run(run_dir, start_index, temp_cut, cache_dir, time_kind=None):
    label = os.path.basename(os.path.normpath(run_dir)) or "run"
    safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)
    key = cache_settings_key(run_dir, start_index, temp_cut, time_kind)
    return os.path.join(cache_dir, f"{safe_label}_{key}.npz")


def empty_run_cache(run_dir):
    return {
        "run": os.path.abspath(run_dir),
        "label": os.path.basename(os.path.normpath(run_dir)),
        "snapshots": [],
        "time_abs_tcc": [],
        "mass_msun": [],
        "vel_cells_kms": [],
        "vel_cell_mass_msun": [],
        "vel_mean_kms": [],
        "vel_std_kms": [],
        "clump_vel_kms": [],
        "clump_mass_msun": [],
        "clump_size_cells": [],
    }


def finalize_run_cache(cache):
    time_abs = np.asarray(cache["time_abs_tcc"], dtype=float)
    time_tcc = time_abs - time_abs[0] if len(time_abs) else time_abs
    return {
        "run": cache["run"],
        "label": cache["label"],
        "snapshots": np.asarray(cache["snapshots"], dtype=int),
        "time_tcc": time_tcc,
        "mass_msun": np.asarray(cache["mass_msun"], dtype=float),
        "vel_cells_kms": list(cache["vel_cells_kms"]),
        "vel_cell_mass_msun": list(cache["vel_cell_mass_msun"]),
        "vel_mean_kms": np.asarray(cache["vel_mean_kms"], dtype=float),
        "vel_std_kms": np.asarray(cache["vel_std_kms"], dtype=float),
        "clump_vel_kms": list(cache["clump_vel_kms"]),
        "clump_mass_msun": list(cache["clump_mass_msun"]),
        "clump_size_cells": list(cache["clump_size_cells"]),
    }


def load_run_cache(cache_path, run_dir, start_index, temp_cut, time_kind=None):
    if not cache_path or not os.path.exists(cache_path):
        return empty_run_cache(run_dir)

    try:
        with np.load(cache_path, allow_pickle=True) as data:
            if str(data["settings_key"]) != cache_settings_key(run_dir, start_index, temp_cut, time_kind):
                return empty_run_cache(run_dir)
            cache = empty_run_cache(run_dir)
            cache["snapshots"] = data["snapshots"].astype(int).tolist()
            cache["time_abs_tcc"] = data["time_abs_tcc"].astype(float).tolist()
            cache["mass_msun"] = data["mass_msun"].astype(float).tolist()
            cache["vel_cells_kms"] = list(data["vel_cells_kms"])
            cache["vel_cell_mass_msun"] = list(data["vel_cell_mass_msun"])
            cache["vel_mean_kms"] = data["vel_mean_kms"].astype(float).tolist()
            cache["vel_std_kms"] = data["vel_std_kms"].astype(float).tolist()
            cache["clump_vel_kms"] = list(data["clump_vel_kms"])
            cache["clump_mass_msun"] = list(data["clump_mass_msun"])
            cache["clump_size_cells"] = list(data["clump_size_cells"])
            return cache
    except Exception as exc:
        print(f"Ignoring unreadable cache {cache_path}: {exc}")
        return empty_run_cache(run_dir)


def save_run_cache(cache, cache_path, run_dir, start_index, temp_cut, time_kind=None, time_column_name="time_tcc"):
    if not cache_path:
        return
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tmp_path = f"{cache_path}.tmp"
    np.savez_compressed(
        tmp_path,
        settings_key=cache_settings_key(run_dir, start_index, temp_cut, time_kind),
        run=cache["run"],
        label=cache["label"],
        snapshots=np.asarray(cache["snapshots"], dtype=int),
        time_abs_tcc=np.asarray(cache["time_abs_tcc"], dtype=float),
        mass_msun=np.asarray(cache["mass_msun"], dtype=float),
        vel_cells_kms=object_array(cache["vel_cells_kms"]),
        vel_cell_mass_msun=object_array(cache["vel_cell_mass_msun"]),
        vel_mean_kms=np.asarray(cache["vel_mean_kms"], dtype=float),
        vel_std_kms=np.asarray(cache["vel_std_kms"], dtype=float),
        clump_vel_kms=object_array(cache["clump_vel_kms"]),
        clump_mass_msun=object_array(cache["clump_mass_msun"]),
        clump_size_cells=object_array(cache["clump_size_cells"]),
    )
    tmp_path_npz = f"{tmp_path}.npz" if not tmp_path.endswith(".npz") else tmp_path
    os.replace(tmp_path_npz, cache_path)
    summary_path = os.path.splitext(cache_path)[0] + ".txt"
    with open(summary_path, "w") as handle:
        handle.write(f"# snapshot {time_column_name} mass_msun vel_mean_kms vel_std_kms n_clumps\n")
        result = finalize_run_cache(cache)
        for snap, time_tcc, mass, vmean, vstd, clumps in zip(
            result["snapshots"],
            result["time_tcc"],
            result["mass_msun"],
            result["vel_mean_kms"],
            result["vel_std_kms"],
            result["clump_vel_kms"],
        ):
            handle.write(
                f"{snap:d} {time_tcc:.16e} {mass:.16e} {vmean:.16e} {vstd:.16e} {len(clumps):d}\n"
            )


def mesh_cell_volume_cgs(sim):
    reader = sim.reader
    code_length = sim.code_length_cgs

    nx1 = int(reader.get("parthenon/mesh", "nx1"))
    nx2 = int(reader.get("parthenon/mesh", "nx2"))
    nx3 = int(reader.get("parthenon/mesh", "nx3"))

    x1min = float(reader.get("parthenon/mesh", "x1min"))
    x1max = float(reader.get("parthenon/mesh", "x1max"))
    x2min = float(reader.get("parthenon/mesh", "x2min"))
    x2max = float(reader.get("parthenon/mesh", "x2max"))
    x3min = float(reader.get("parthenon/mesh", "x3min"))
    x3max = float(reader.get("parthenon/mesh", "x3max"))

    dx = (x1max - x1min) * code_length / nx1
    dy = (x2max - x2min) * code_length / nx2
    dz = (x3max - x3min) * code_length / nx3
    return dx * dy * dz


def read_snapshot_time_code(filename):
    import h5py

    with h5py.File(filename, "r") as handle:
        return float(handle["Info"].attrs["Time"])


def clump_velocity_props(cold_mask, density, velocity, cell_volume_cgs):
    structure = np.ones((3,) * cold_mask.ndim, dtype=int)
    labeled, n_clumps = label(cold_mask, structure=structure)
    if n_clumps == 0:
        return np.array([]), np.array([]), np.array([])

    clump_ids = np.arange(1, n_clumps + 1)
    cell_mass = density * cell_volume_cgs
    clump_mass = ndi_sum(cell_mass, labeled, clump_ids)
    clump_momentum = ndi_sum(cell_mass * velocity, labeled, clump_ids)
    clump_size = ndi_sum(np.ones_like(cold_mask, dtype=float), labeled, clump_ids)

    valid = np.isfinite(clump_mass) & (clump_mass > 0) & np.isfinite(clump_size) & (clump_size > 0)
    clump_velocity = np.full(n_clumps, np.nan, dtype=float)
    clump_velocity[valid] = clump_momentum[valid] / clump_mass[valid]
    return clump_velocity[valid], clump_mass[valid] / MSUN_CGS, clump_size[valid]


def cold_props(filename, cell_volume_cgs, temp_cut, n_jobs, strat_in):
    from read_hdf5 import read_hdf5

    data = read_hdf5(
        filename,
        fields=["rho", "T", "vel2"],
        n_jobs=n_jobs,
        filepath=strat_in,
    )

    cold = data["T"] < temp_cut
    if not np.any(cold):
        return np.nan, np.array([]), np.array([]), np.nan, np.nan, np.array([]), np.array([]), np.array([])

    cell_mass = data["rho"][cold] * cell_volume_cgs
    cell_mass_msun = cell_mass / MSUN_CGS
    velocity_field = -data["vel2"] / 1e5
    velocity = velocity_field[cold]
    clump_velocity, clump_mass, clump_size = clump_velocity_props(
        cold,
        data["rho"],
        velocity_field,
        cell_volume_cgs,
    )

    cold_mass_msun = np.sum(cell_mass_msun)
    mean_v = np.average(velocity, weights=cell_mass)
    std_v = np.sqrt(np.average((velocity - mean_v) ** 2, weights=cell_mass))
    return cold_mass_msun, velocity, cell_mass_msun, mean_v, std_v, clump_velocity, clump_mass, clump_size


def append_snapshot_to_cache(cache, snap, time_abs_tcc, snapshot_props, first_snapshot):
    m, v_cells, v_mass, v_mean, v_std, v_clumps, m_clumps, n_clump_cells = snapshot_props
    if first_snapshot:
        v_mass = np.zeros_like(v_mass)
        v_cells = np.zeros_like(v_cells)
        v_mean = 0.0
        v_std = 0.0
        v_clumps = np.zeros_like(v_clumps)

    cache["snapshots"].append(snap)
    cache["time_abs_tcc"].append(time_abs_tcc)
    cache["mass_msun"].append(m)
    cache["vel_cells_kms"].append(v_cells)
    cache["vel_cell_mass_msun"].append(v_mass)
    cache["vel_mean_kms"].append(v_mean)
    cache["vel_std_kms"].append(v_std)
    cache["clump_vel_kms"].append(v_clumps)
    cache["clump_mass_msun"].append(m_clumps)
    cache["clump_size_cells"].append(n_clump_cells)


def time_normalization(sim):
    t_eddy = getattr(sim, "t_eddy", None)
    try:
        unit_seconds = float(t_eddy) * float(sim.code_time_cgs)
    except (TypeError, ValueError):
        unit_seconds = np.nan

    if np.isfinite(unit_seconds) and unit_seconds > 0.0:
        return unit_seconds, r"$t/t_\mathrm{eddy}$", None, "time_teddy"

    return MYR_CGS, r"$t\ [\mathrm{Myr}]$", "time_myr", "time_myr"


def finalize_run_cache_with_time_label(cache, time_label):
    result = finalize_run_cache(cache)
    result["time_label"] = time_label
    return result


def analyse_run(
    run_dir,
    start_index,
    temp_cut,
    n_jobs,
    progress_callback=None,
    progress_every=10,
    cache_dir=None,
    use_cache=True,
):
    from stratified_box import StratifiedBox

    run_dir = os.path.abspath(run_dir)
    strat_in = os.path.join(run_dir, "strat.in")
    if not os.path.exists(strat_in):
        raise FileNotFoundError(f"Missing strat.in in {run_dir}")

    files = get_snapshot_files(run_dir, start_index)
    if not files:
        raise FileNotFoundError(
            f"No parthenon.prim.*.phdf snapshots >= {start_index} in {run_dir}/out"
        )

    with no_input_file_writes():
        sim = StratifiedBox(strat_in, dir=run_dir)

    cell_volume = mesh_cell_volume_cgs(sim)
    time_unit_seconds, time_label, cache_time_kind, time_column_name = time_normalization(sim)

    cache_path = None
    if use_cache:
        if cache_dir is None:
            cache_dir = os.path.join(run_dir, "analysis_cache")
        cache_path = cache_path_for_run(run_dir, start_index, temp_cut, cache_dir, cache_time_kind)
        cache = load_run_cache(cache_path, run_dir, start_index, temp_cut, cache_time_kind)
    else:
        cache = empty_run_cache(run_dir)

    available_snaps = {snapshot_number(path) for path in files}
    keep = [i for i, snap in enumerate(cache["snapshots"]) if snap in available_snaps]
    if len(keep) != len(cache["snapshots"]):
        for key in (
            "snapshots",
            "time_abs_tcc",
            "mass_msun",
            "vel_cells_kms",
            "vel_cell_mass_msun",
            "vel_mean_kms",
            "vel_std_kms",
            "clump_vel_kms",
            "clump_mass_msun",
            "clump_size_cells",
        ):
            cache[key] = [cache[key][i] for i in keep]
        save_run_cache(cache, cache_path, run_dir, start_index, temp_cut, cache_time_kind, time_column_name)

    cached_snaps = set(cache["snapshots"])
    if cached_snaps:
        print(f"[{os.path.basename(run_dir)}] loaded {len(cached_snaps)} cached snapshots from {cache_path}")

    for idx, filename in enumerate(files, 1):
        snap = snapshot_number(filename)
        if snap in cached_snaps:
            print(f"[{os.path.basename(run_dir)}] {idx}/{len(files)} snapshot {snap} cached")
            continue

        print(f"[{os.path.basename(run_dir)}] {idx}/{len(files)} snapshot {snap}")
        snapshot_props = cold_props(filename, cell_volume, temp_cut, n_jobs, strat_in)
        time_abs_tcc = read_snapshot_time_code(filename) * sim.code_time_cgs / time_unit_seconds
        append_snapshot_to_cache(
            cache,
            snap,
            time_abs_tcc,
            snapshot_props,
            first_snapshot=(len(cache["snapshots"]) == 0),
        )
        save_run_cache(cache, cache_path, run_dir, start_index, temp_cut, cache_time_kind, time_column_name)
        cached_snaps.add(snap)

        if progress_callback is not None and progress_every > 0 and len(cache["snapshots"]) % progress_every == 0:
            progress_callback(finalize_run_cache_with_time_label(cache, time_label))

    return finalize_run_cache_with_time_label(cache, time_label)


def format_mass(mass, mode):
    if mode == "absolute":
        return mass, r"$M_\mathrm{cold}\ [M_\odot]$"
    if mode == "relative":
        first = first_finite(mass)
        return mass / first, r"$M_\mathrm{cold}/M_{\mathrm{cold},0}$"
    if mode == "log-relative":
        first = first_finite(mass)
        return np.log10(mass / first), r"$\log_{10}(M_\mathrm{cold}/M_{\mathrm{cold},0})$"
    raise ValueError(f"Unknown mass mode: {mode}")


def first_finite(values):
    finite = np.isfinite(values) & (values > 0)
    if not np.any(finite):
        raise ValueError("No positive finite cold mass values found")
    return values[finite][0]


def read_paths(args):
    paths = list(args.paths)
    if args.paths_file:
        with open(args.paths_file) as handle:
            paths.extend(
                line.strip()
                for line in handle
                if line.strip() and not line.lstrip().startswith("#")
            )
    return paths


def snapshot_time_widths(time):
    time = np.asarray(time)
    if len(time) < 2:
        return np.ones_like(time)

    widths = np.empty_like(time, dtype=float)
    widths[0] = time[1] - time[0]
    widths[-1] = time[-1] - time[-2]
    widths[1:-1] = 0.5 * (time[2:] - time[:-2])
    return np.abs(widths)



def symlog_coord(values, linthresh=VELOCITY_LINTHRESH_KMS):
    values = np.asarray(values, dtype=float)
    return np.sign(values) * np.log10(1.0 + np.abs(values) / linthresh)


def inv_symlog_coord(values, linthresh=VELOCITY_LINTHRESH_KMS):
    values = np.asarray(values, dtype=float)
    return np.sign(values) * linthresh * (10.0 ** np.abs(values) - 1.0)


def velocity_bin_edges(vel_cells, n_bins=160):
    finite_vel = [
        values[np.isfinite(values)]
        for values in vel_cells
        if len(values) > 0 and np.any(np.isfinite(values))
    ]
    if not finite_vel:
        return np.linspace(-VELOCITY_LINTHRESH_KMS, VELOCITY_LINTHRESH_KMS, n_bins + 1)

    values = np.concatenate(finite_vel)
    vmin, vmax = np.nanpercentile(values, [0.5, 99.5])
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        vmin, vmax = np.nanmin(values), np.nanmax(values)
    if vmin == vmax:
        vmin -= VELOCITY_LINTHRESH_KMS
        vmax += VELOCITY_LINTHRESH_KMS

    pad = 0.05 * (vmax - vmin)
    y_min, y_max = symlog_coord([vmin - pad, vmax + pad])
    return inv_symlog_coord(np.linspace(y_min, y_max, n_bins + 1))


def plot_mass_weighted_velocity_pdf(ax, run_data, cmap_name, n_vel_bins=160):
    time = np.asarray(run_data["time_tcc"])
    if len(time) == 0:
        return None

    time_widths = snapshot_time_widths(time)
    rng = np.random.default_rng(12345)
    t_values = []
    v_values = []
    weights = []

    for t_snap, dt_snap, v_cells, m_cells in zip(
        time, time_widths, run_data["vel_cells_kms"], run_data["vel_cell_mass_msun"]
    ):
        if len(v_cells) == 0:
            continue
        if len(m_cells) != len(v_cells):
            continue
        t_values.append(t_snap + rng.uniform(-0.5 * dt_snap, 0.5 * dt_snap, len(v_cells)))
        v_values.append(v_cells)
        weights.append(m_cells)

    if not t_values:
        return None

    t_values = np.concatenate(t_values)
    v_values = np.concatenate(v_values)
    weights = np.concatenate(weights)
    finite = np.isfinite(t_values) & np.isfinite(v_values) & np.isfinite(weights) & (weights > 0)
    if not np.any(finite):
        return None

    t_values = t_values[finite]
    v_values = v_values[finite]
    weights = weights[finite]
    time_edges = np.concatenate(([time[0] - 0.5 * time_widths[0]], time + 0.5 * time_widths))
    vel_edges = velocity_bin_edges(run_data["vel_cells_kms"], n_bins=n_vel_bins)

    hist, t_edges, v_edges = np.histogram2d(
        t_values,
        v_values,
        bins=(time_edges, vel_edges),
        weights=weights,
    )
    col_max = np.max(hist, axis=1)
    nonzero = col_max > 0
    hist[nonzero, :] = hist[nonzero, :] / col_max[nonzero, None]

    return ax.pcolormesh(t_edges, v_edges, hist.T, cmap=cmap_name, shading="auto", rasterized=True)


def plot_clump_velocity_scatter(ax, run_data, cmap_name, seed=24680):
    time = np.asarray(run_data["time_tcc"])
    if len(time) == 0:
        return None

    time_widths = snapshot_time_widths(time)
    rng = np.random.default_rng(seed)
    t_values = []
    v_values = []
    size_values = []

    for t_snap, dt_snap, v_clumps, clump_sizes in zip(
        time,
        time_widths,
        run_data["clump_vel_kms"],
        run_data["clump_size_cells"],
    ):
        if len(v_clumps) == 0:
            continue
        if len(clump_sizes) != len(v_clumps):
            continue
        if len(v_clumps) > 4:
            t_clumps = t_snap + rng.uniform(-0.5 * dt_snap, 0.5 * dt_snap, len(v_clumps))
        else:
            t_clumps = np.full(len(v_clumps), t_snap)
        t_values.append(t_clumps)
        v_values.append(v_clumps)
        size_values.append(clump_sizes)

    if not t_values:
        return None

    t_values = np.concatenate(t_values)
    v_values = np.concatenate(v_values)
    size_values = np.concatenate(size_values)
    finite = np.isfinite(t_values) & np.isfinite(v_values) & np.isfinite(size_values) & (size_values > 0)
    if not np.any(finite):
        return None

    t_values = t_values[finite]
    v_values = v_values[finite]
    size_values = size_values[finite]
    log_size = np.log10(size_values)
    size_min = np.nanmin(log_size)
    size_max = np.nanmax(log_size)
    if size_min == size_max:
        scaled = np.ones_like(log_size)
    else:
        scaled = (log_size - size_min) / (size_max - size_min)

    colors = plt.get_cmap(cmap_name)(scaled)
    colors[:, 3] = 0.2 + 0.8 * scaled

    scatter = ax.scatter(
        t_values,
        v_values,
        s=12,
        c=colors,
        edgecolors="none",
        rasterized=True,
        label="cold clumps",
        zorder=4,
    )
    scatter.set_array(log_size)
    scatter.set_cmap(cmap_name)
    scatter.set_clim(size_min, size_max)
    scatter.clump_size_ticks = np.array([size_min, size_max])
    return scatter


def plot_velocity_mean(ax, run_data, color):
    ax.plot(
        run_data["time_tcc"],
        run_data["vel_mean_kms"],
        "o--",
        ms=3,
        lw=1.5,
        color=color,
        markerfacecolor=color,
        markeredgecolor=color,
        alpha=0.95,
        zorder=5,
    )


def format_velocity_axis(ax):
    ax.set_xlim(left=0)
    ax.grid(alpha=0.2)
    ax.set_yscale("symlog", linthresh=VELOCITY_LINTHRESH_KMS)


def plot_results(results, output, mass_mode, cmap_name, velocity_plot):
    try:
        plt.style.use("custom_plot")
    except OSError:
        pass

    velocity_plot = "both" if velocity_plot == "all" else velocity_plot
    split_velocity_panels = velocity_plot == "both"
    n_rows = 3 if split_velocity_panels else 2
    if velocity_plot == "none":
        n_rows = 1
    n_runs = len(results)
    fig, axes = plt.subplots(
        n_rows,
        n_runs,
        figsize=(6 * n_runs, 5.0 * n_rows),
        sharex=False,
        squeeze=False,
    )
    cmap = plt.get_cmap(cmap_name)
    colors = [cmap(x) for x in np.linspace(0.08, 0.92, max(n_runs, 2))]

    for j, run_data in enumerate(results):
        color = colors[j]
        ax_mass = axes[0, j]
        ax_pdf = axes[1, j] if velocity_plot in ("pdf", "both") else None
        ax_clumps = axes[2, j] if split_velocity_panels else None
        if velocity_plot == "clumps":
            ax_clumps = axes[1, j]

        mass_plot, mass_label = format_mass(run_data["mass_msun"], mass_mode)
        ax_mass.plot(run_data["time_tcc"], mass_plot, color=color, lw=2)
        ax_mass.set_title(run_data["label"])
        ax_mass.set_xlim(left=0)
        ax_mass.grid(alpha=0.2)

        if ax_pdf is not None:
            pdf = plot_mass_weighted_velocity_pdf(ax_pdf, run_data, cmap_name)
            if pdf is not None:
                fig.colorbar(pdf, ax=ax_pdf, pad=0.01, label="density-weighted PDF")
            plot_velocity_mean(ax_pdf, run_data, "white")
            format_velocity_axis(ax_pdf)

        if ax_clumps is not None:
            scatter = plot_clump_velocity_scatter(ax_clumps, run_data, cmap_name, seed=24680 + j)
            plot_velocity_mean(ax_clumps, run_data, "black")
            format_velocity_axis(ax_clumps)
            if scatter is not None:
                fig.colorbar(scatter, ax=ax_clumps, pad=0.01, label=r"$\log_{10}(N_\mathrm{cells})$")
                ax_clumps.legend(loc="best", frameon=False)

        bottom_ax = ax_clumps if ax_clumps is not None else ax_pdf
        if bottom_ax is not None:
            bottom_ax.set_xlabel(run_data.get("time_label", r"$t/t_\mathrm{cc}$"))

        if j == 0:
            ax_mass.set_ylabel(mass_label)
            if ax_pdf is not None:
                ax_pdf.set_ylabel(r"PDF $-v_2\ [\mathrm{km\ s^{-1}}]$")
            if ax_clumps is not None:
                ax_clumps.set_ylabel(r"Clump $-v_2\ [\mathrm{km\ s^{-1}}]$")

    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to {output}")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Plot cold gas mass and infalling velocity from Parthenon PHDF snapshots."
        )
    )
    parser.add_argument("paths", nargs="*", help="Simulation directories containing strat.in and out/")
    parser.add_argument("--paths-file", help="Text file with one simulation directory per line")
    parser.add_argument("--start", type=int, default=40, help="First snapshot index to read")
    parser.add_argument("--temp-cut", type=float, default=5e4, help="Cold gas cut in Kelvin")
    parser.add_argument("--N_procs", type=int, default=1, help="Parallel jobs inside read_hdf5")
    parser.add_argument(
        "--mass-mode",
        choices=("absolute", "relative", "log-relative"),
        default="absolute",
        help="How to plot cold gas mass",
    )
    parser.add_argument("--cmap", default="viridis", help="Matplotlib colormap for run colors")
    parser.add_argument(
        "--velocity-plot",
        choices=("clumps", "pdf", "both", "all", "none"),
        default="clumps",
        help="Velocity panel style: per-clump scatter, cell-mass PDF, or both/all",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=10,
        help="Refresh the output plot every N snapshots while reading each run",
    )
    parser.add_argument(
        "--cache-dir",
        help="Directory for per-run processed data caches; default is next to --output",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable loading and saving processed snapshot caches",
    )
    parser.add_argument(
        "--output",
        default=str(figure_dir(__file__) / "cold_mass_velocity_evolution.png"),
        help="Output figure path",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    paths = read_paths(args)
    if not paths:
        raise SystemExit("Provide at least one simulation path or --paths-file.")

    cache_dir = args.cache_dir or default_cache_dir(args.output)
    if not args.no_cache:
        os.makedirs(cache_dir, exist_ok=True)
        print(f"Using processed-data cache: {cache_dir}")

    results = []
    for path in paths:
        print(f"\n--- {path} ---")
        try:
            def write_progress(current_result):
                plot_results(
                    results + [current_result],
                    args.output,
                    args.mass_mode,
                    args.cmap,
                    args.velocity_plot,
                )

            results.append(
                analyse_run(
                    path,
                    args.start,
                    args.temp_cut,
                    args.N_procs,
                    progress_callback=write_progress,
                    progress_every=args.progress_every,
                    cache_dir=cache_dir,
                    use_cache=not args.no_cache,
                )
            )
        except Exception as exc:
            print(f"Skipping {path}: {exc}")

    if not results:
        raise SystemExit("No runs were successfully analysed.")

    plot_results(results, args.output, args.mass_mode, args.cmap, args.velocity_plot)


if __name__ == "__main__":
    main()
