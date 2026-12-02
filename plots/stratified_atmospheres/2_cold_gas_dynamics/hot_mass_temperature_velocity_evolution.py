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


ATHENAPK_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../athenapk"))
if ATHENAPK_DIR not in sys.path:
    sys.path.insert(0, ATHENAPK_DIR)


MSUN_CGS = 1.98847e33


@contextmanager
def no_input_file_writes():
    import utils as ut

    original_save = ut.AthenaPKInputFileReader.save
    ut.AthenaPKInputFileReader.save = lambda self: None
    try:
        yield
    finally:
        ut.AthenaPKInputFileReader.save = original_save


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Plot hot gas mass, mass-weighted mean temperature, and mass-weighted "
            "velocity standard deviations from AthenaPK PHDF snapshots."
        )
    )
    parser.add_argument("paths", nargs="*", help="Simulation run directories")
    parser.add_argument("--paths-file", help="Text file with one simulation run directory per line")
    parser.add_argument(
        "--output",
        default=str(figure_dir(__file__) / "hot_mass_temperature_velocity_evolution.png"),
        help="Output figure path",
    )
    parser.add_argument(
        "--temp-cut",
        type=float,
        default=5e5,
        help="Hot gas threshold in K. Cells with T > temp_cut are used.",
    )
    parser.add_argument("--start-index", type=int, default=0, help="First snapshot number to include")
    parser.add_argument("--n-jobs", type=int, default=1, help="Worker count passed to read_hdf5")
    parser.add_argument(
        "--progress-every",
        type=int,
        default=10,
        help="Print a progress summary every N newly processed snapshots. Use 0 to disable.",
    )
    parser.add_argument("--cache-dir", help="Cache directory. Default: alongside output figure")
    parser.add_argument("--no-cache", action="store_true", help="Disable reading/writing cache files")
    parser.add_argument(
        "--mass-mode",
        choices=("absolute", "relative", "log-relative"),
        default="log-relative",
        help="How to plot hot mass evolution",
    )
    return parser.parse_args()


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


def snapshot_number(path):
    match = re.search(r"\.(\d+)\.phdf$", os.path.basename(path))
    if match is None:
        return -1
    return int(match.group(1))


def get_snapshot_files(run_dir, start_index):
    pattern = os.path.join(run_dir, "out", "parthenon.prim.*.phdf")
    files = sorted(glob.glob(pattern), key=snapshot_number)
    return [path for path in files if snapshot_number(path) >= start_index]


def cache_settings_key(run_dir, start_index, temp_cut):
    payload = f"{os.path.abspath(run_dir)}|start={start_index}|temp={temp_cut:.17g}|hot-v1"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def default_cache_dir(output):
    output_dir = os.path.dirname(os.path.abspath(output)) or os.getcwd()
    output_base = os.path.splitext(os.path.basename(output))[0]
    return os.path.join(output_dir, f".{output_base}_cache")


def cache_path_for_run(run_dir, start_index, temp_cut, cache_dir):
    label = os.path.basename(os.path.normpath(run_dir)) or "run"
    safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)
    key = cache_settings_key(run_dir, start_index, temp_cut)
    return os.path.join(cache_dir, f"{safe_label}_{key}.npz")


def empty_run_cache(run_dir):
    return {
        "run": os.path.abspath(run_dir),
        "label": os.path.basename(os.path.normpath(run_dir)),
        "snapshots": [],
        "time_abs_tcc": [],
        "mass_msun": [],
        "mean_temperature_K": [],
        "vel_std_x_kms": [],
        "vel_std_y_kms": [],
        "vel_std_z_kms": [],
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
        "mean_temperature_K": np.asarray(cache["mean_temperature_K"], dtype=float),
        "vel_std_x_kms": np.asarray(cache["vel_std_x_kms"], dtype=float),
        "vel_std_y_kms": np.asarray(cache["vel_std_y_kms"], dtype=float),
        "vel_std_z_kms": np.asarray(cache["vel_std_z_kms"], dtype=float),
    }


def load_run_cache(cache_path, run_dir, start_index, temp_cut):
    if not cache_path or not os.path.exists(cache_path):
        return empty_run_cache(run_dir)
    try:
        with np.load(cache_path, allow_pickle=True) as data:
            if str(data["settings_key"]) != cache_settings_key(run_dir, start_index, temp_cut):
                return empty_run_cache(run_dir)
            cache = empty_run_cache(run_dir)
            for key in (
                "snapshots",
                "time_abs_tcc",
                "mass_msun",
                "mean_temperature_K",
                "vel_std_x_kms",
                "vel_std_y_kms",
                "vel_std_z_kms",
            ):
                values = data[key]
                cache[key] = values.astype(int).tolist() if key == "snapshots" else values.astype(float).tolist()
            return cache
    except Exception as exc:
        print(f"Ignoring unreadable cache {cache_path}: {exc}")
        return empty_run_cache(run_dir)


def save_run_cache(cache, cache_path, run_dir, start_index, temp_cut):
    if not cache_path:
        return
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tmp_path = f"{cache_path}.tmp"
    np.savez_compressed(
        tmp_path,
        settings_key=cache_settings_key(run_dir, start_index, temp_cut),
        run=cache["run"],
        label=cache["label"],
        snapshots=np.asarray(cache["snapshots"], dtype=int),
        time_abs_tcc=np.asarray(cache["time_abs_tcc"], dtype=float),
        mass_msun=np.asarray(cache["mass_msun"], dtype=float),
        mean_temperature_K=np.asarray(cache["mean_temperature_K"], dtype=float),
        vel_std_x_kms=np.asarray(cache["vel_std_x_kms"], dtype=float),
        vel_std_y_kms=np.asarray(cache["vel_std_y_kms"], dtype=float),
        vel_std_z_kms=np.asarray(cache["vel_std_z_kms"], dtype=float),
    )
    tmp_path_npz = f"{tmp_path}.npz" if not tmp_path.endswith(".npz") else tmp_path
    os.replace(tmp_path_npz, cache_path)

    summary_path = os.path.splitext(cache_path)[0] + ".txt"
    result = finalize_run_cache(cache)
    with open(summary_path, "w") as handle:
        handle.write(
            "# snapshot time_tcc hot_mass_msun mean_temperature_K "
            "vel_std_x_kms vel_std_y_kms vel_std_z_kms\n"
        )
        for row in zip(
            result["snapshots"],
            result["time_tcc"],
            result["mass_msun"],
            result["mean_temperature_K"],
            result["vel_std_x_kms"],
            result["vel_std_y_kms"],
            result["vel_std_z_kms"],
        ):
            handle.write(
                f"{row[0]:d} {row[1]:.16e} {row[2]:.16e} {row[3]:.16e} "
                f"{row[4]:.16e} {row[5]:.16e} {row[6]:.16e}\n"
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


def weighted_std(values, weights):
    if len(values) == 0 or np.sum(weights) <= 0:
        return np.nan
    mean = np.average(values, weights=weights)
    return np.sqrt(np.average((values - mean) ** 2, weights=weights))


def hot_props(filename, cell_volume_cgs, temp_cut, n_jobs, strat_in):
    from read_hdf5 import read_hdf5

    data = read_hdf5(
        filename,
        fields=["rho", "T", "vel1", "vel2", "vel3"],
        n_jobs=n_jobs,
        filepath=strat_in,
    )
    hot = data["T"] > temp_cut
    if not np.any(hot):
        return np.nan, np.nan, np.nan, np.nan, np.nan

    cell_mass = data["rho"][hot] * cell_volume_cgs
    hot_mass_msun = np.sum(cell_mass) / MSUN_CGS
    mean_temperature = np.average(data["T"][hot], weights=cell_mass)
    vel_std_x = weighted_std(data["vel1"][hot] / 1e5, cell_mass)
    vel_std_y = weighted_std(data["vel2"][hot] / 1e5, cell_mass)
    vel_std_z = weighted_std(data["vel3"][hot] / 1e5, cell_mass)
    return hot_mass_msun, mean_temperature, vel_std_x, vel_std_y, vel_std_z


def append_snapshot_to_cache(cache, snap, time_abs_tcc, props):
    mass, temp, std_x, std_y, std_z = props
    cache["snapshots"].append(snap)
    cache["time_abs_tcc"].append(time_abs_tcc)
    cache["mass_msun"].append(mass)
    cache["mean_temperature_K"].append(temp)
    cache["vel_std_x_kms"].append(std_x)
    cache["vel_std_y_kms"].append(std_y)
    cache["vel_std_z_kms"].append(std_z)


def analyse_run(run_dir, args, progress_callback=None):
    from stratified_box import StratifiedBox

    run_dir = os.path.abspath(run_dir)
    strat_in = os.path.join(run_dir, "strat.in")
    if not os.path.exists(strat_in):
        raise FileNotFoundError(f"Missing strat.in in {run_dir}")

    files = get_snapshot_files(run_dir, args.start_index)
    if not files:
        raise FileNotFoundError(
            f"No parthenon.prim.*.phdf snapshots >= {args.start_index} in {run_dir}/out"
        )

    with no_input_file_writes():
        sim = StratifiedBox(strat_in, dir=run_dir)

    cell_volume = mesh_cell_volume_cgs(sim)
    tcc_seconds = sim.t_eddy * sim.code_time_cgs

    cache_path = None
    if not args.no_cache:
        cache_dir = args.cache_dir or default_cache_dir(args.output)
        cache_path = cache_path_for_run(run_dir, args.start_index, args.temp_cut, cache_dir)
        cache = load_run_cache(cache_path, run_dir, args.start_index, args.temp_cut)
    else:
        cache = empty_run_cache(run_dir)

    available_snaps = {snapshot_number(path) for path in files}
    keep = [i for i, snap in enumerate(cache["snapshots"]) if snap in available_snaps]
    if len(keep) != len(cache["snapshots"]):
        for key in (
            "snapshots",
            "time_abs_tcc",
            "mass_msun",
            "mean_temperature_K",
            "vel_std_x_kms",
            "vel_std_y_kms",
            "vel_std_z_kms",
        ):
            cache[key] = [cache[key][i] for i in keep]
        save_run_cache(cache, cache_path, run_dir, args.start_index, args.temp_cut)

    cached_snaps = set(cache["snapshots"])
    label = os.path.basename(run_dir)
    if cached_snaps:
        print(f"[{label}] loaded {len(cached_snaps)} cached snapshots from {cache_path}")

    new_count = 0
    for idx, filename in enumerate(files, 1):
        snap = snapshot_number(filename)
        if snap in cached_snaps:
            if args.progress_every > 0 and idx % args.progress_every == 0:
                print(f"[{label}] {idx}/{len(files)} snapshot {snap} cached")
            continue

        print(f"[{label}] {idx}/{len(files)} snapshot {snap}")
        props = hot_props(filename, cell_volume, args.temp_cut, args.n_jobs, strat_in)
        time_abs_tcc = read_snapshot_time_code(filename) * sim.code_time_cgs / tcc_seconds
        append_snapshot_to_cache(cache, snap, time_abs_tcc, props)
        save_run_cache(cache, cache_path, run_dir, args.start_index, args.temp_cut)
        cached_snaps.add(snap)
        new_count += 1

        if args.progress_every > 0 and new_count % args.progress_every == 0:
            partial = finalize_run_cache(cache)
            print(
                f"[{label}] progress: {len(partial['snapshots'])}/{len(files)} stored; "
                f"latest t/tcc={partial['time_tcc'][-1]:.3g}, "
                f"Tmean={partial['mean_temperature_K'][-1]:.3e} K"
            )
            if progress_callback is not None:
                progress_callback(partial)

    result = finalize_run_cache(cache)
    if progress_callback is not None:
        progress_callback(result)
    return result


def first_positive_finite(values):
    finite = np.isfinite(values) & (values > 0)
    if not np.any(finite):
        raise ValueError("No positive finite hot mass values found")
    return values[finite][0]


def format_mass(mass, mode):
    if mode == "absolute":
        return mass, r"$M_\mathrm{hot}\ [M_\odot]$"
    first = first_positive_finite(mass)
    if mode == "relative":
        return mass / first, r"$M_\mathrm{hot}/M_{\mathrm{hot},0}$"
    if mode == "log-relative":
        return np.log10(mass / first), r"$\log_{10}(M_\mathrm{hot}/M_{\mathrm{hot},0})$"
    raise ValueError(f"Unknown mass mode: {mode}")


def plot_runs(run_data, args):
    try:
        plt.style.use("custom_plot")
    except OSError:
        pass

    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True, constrained_layout=True)
    ax_mass, ax_temp, ax_vel = axes

    for result in run_data:
        label = result["label"]
        time = result["time_tcc"]
        mass, mass_label = format_mass(result["mass_msun"], args.mass_mode)
        ax_mass.plot(time, mass, label=label, alpha=0.85)
        ax_temp.plot(time, result["mean_temperature_K"], label=label, alpha=0.85)
        line, = ax_vel.plot(time, result["vel_std_x_kms"], label=f"{label} x", alpha=0.85)
        ax_vel.plot(time, result["vel_std_y_kms"], color=line.get_color(), linestyle="--", label=f"{label} y", alpha=0.85)
        ax_vel.plot(time, result["vel_std_z_kms"], color=line.get_color(), linestyle=":", label=f"{label} z", alpha=0.85)

    ax_mass.set_ylabel(mass_label)
    ax_temp.set_ylabel(r"$\langle T_\mathrm{hot}\rangle_M\ [K]$")
    ax_temp.set_yscale("log")
    ax_vel.set_ylabel(r"$\sigma_v\ [\mathrm{km\ s^{-1}}]$")
    ax_vel.set_xlabel(r"$t/t_\mathrm{cc}$")
    ax_mass.legend()
    ax_vel.legend(ncol=3, fontsize="small")

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved to: {args.output}")


def main():
    args = parse_args()
    paths = read_paths(args)
    if not paths:
        raise SystemExit("Provide at least one run directory or --paths-file")

    results = []
    latest_by_run = {}

    def save_progress_plot(partial_result):
        latest_by_run[partial_result["run"]] = partial_result
        plot_runs(list(latest_by_run.values()), args)

    for run_dir in paths:
        print(f"\n--- {run_dir} ---")
        try:
            result = analyse_run(run_dir, args, progress_callback=save_progress_plot)
            latest_by_run[result["run"]] = result
            results.append(result)
        except Exception as exc:
            print(f"Skipping {run_dir}: {exc}")

    if not results:
        raise SystemExit("No valid runs to plot")
    plot_runs(list(latest_by_run.values()), args)


if __name__ == "__main__":
    main()
