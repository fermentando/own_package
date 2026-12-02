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
from scipy.ndimage import label

ATHENAPK_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../athenapk"))
if ATHENAPK_DIR not in sys.path:
    sys.path.insert(0, ATHENAPK_DIR)

MYR_CGS = 1.0e6 * 365.25 * 24.0 * 3600.0
SNAPSHOT_RE = re.compile(r"parthenon\.prim\.(\d+)\.phdf$")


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
            "Count cold gas clumps after cloud injection and plot their evolution "
            "for one or more stratified runs."
        )
    )
    parser.add_argument("--paths-file", help="Text file with one simulation directory per line.")
    parser.add_argument(
        "--temp-cut",
        type=float,
        default=5e5,
        help="Cold gas threshold in K. Default: 5e5.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Number of workers passed to read_hdf5. Default: 1.",
    )
    parser.add_argument(
        "--sample-every",
        type=int,
        default=1,
        help="Process every Nth snapshot after injection. Default: 1.",
    )
    parser.add_argument(
        "--min-cells",
        type=int,
        default=1,
        help="Minimum cells per clump to count. Default: 1.",
    )
    parser.add_argument(
        "--time-unit",
        choices=("tcc", "myr", "code"),
        default="tcc",
        help="X-axis time unit after injection. Default: tcc.",
    )
    parser.add_argument("--output", help="Output figure path.")
    parser.add_argument("--cache-dir", help="Directory for per-run cache files.")
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Do not load or write cache files.",
    )
    return parser.parse_args()


def read_paths_file(paths_file):
    with open(paths_file) as handle:
        return [
            line.strip()
            for line in handle
            if line.strip() and not line.lstrip().startswith("#")
        ]


def discover_stratified_runs(root_dir):
    run_paths = []
    for current, dirs, files in os.walk(root_dir):
        if "strat.in" in files:
            run_paths.append(current)
            dirs[:] = []
    return sorted(run_paths)


def default_save_file(root_dir):
    parts = os.path.abspath(root_dir).split("ferhi/")
    if len(parts) > 1:
        return parts[-1]
    return os.path.basename(os.path.abspath(root_dir)) or "cold_clumps"


def get_run_paths(args):
    if args.paths_file:
        run_paths = read_paths_file(args.paths_file)
        save_file = os.path.splitext(os.path.basename(args.paths_file))[0]
        return run_paths, save_file

    root_dir = os.getcwd()
    run_paths = discover_stratified_runs(root_dir)
    save_file = default_save_file(root_dir)
    return run_paths, save_file


def snapshot_number(path):
    match = SNAPSHOT_RE.search(os.path.basename(path))
    if match is None:
        return -1
    return int(match.group(1))


def snapshot_files(run_dir):
    files = glob.glob(os.path.join(run_dir, "out", "parthenon.prim.*.phdf"))
    numbered = [path for path in files if snapshot_number(path) >= 0]
    return sorted(numbered, key=snapshot_number)


def read_hst_time(run_dir):
    hst_path = os.path.join(run_dir, "out", "parthenon.out1.hst")
    data = np.loadtxt(hst_path)
    if data.ndim == 1:
        data = data[None, :]
    return data[:, 0]


def injection_time_from_slurm(run_dir):
    slurm_file = os.path.join(run_dir, "slurm")
    try:
        with open(slurm_file) as handle:
            for line in handle:
                stripped = line.lstrip()
                if not stripped.startswith("srun "):
                    continue
                match = re.search(
                    r"(?:^|\s)problem/(?:stratified_box|turbulence)/inject_once_at_time=([^\s]+)",
                    stripped,
                )
                if match is not None:
                    return float(match.group(1)), "slurm"
    except FileNotFoundError:
        pass
    return None, None


def blob_injection_time(run_dir, sim):
    slurm_time, source = injection_time_from_slurm(run_dir)
    if slurm_time is not None:
        return slurm_time, source

    for block in ("problem/stratified_box", "problem/turbulence"):
        try:
            return float(sim.reader.get(block, "inject_once_at_time")), "input"
        except Exception:
            pass
    raise ValueError("Could not find inject_once_at_time")


def first_index_at_or_after(values, target):
    if len(values) == 0:
        return 0
    idx = int(np.searchsorted(values, target, side="left"))
    return min(idx, len(values) - 1)


def read_snapshot_time_code(filename):
    import h5py

    with h5py.File(filename, "r") as handle:
        return float(handle["Info"].attrs["Time"])


def count_cold_clumps(filename, temp_cut, min_cells, n_jobs, strat_in):
    from read_hdf5 import read_hdf5

    data = read_hdf5(filename, fields=["T"], n_jobs=n_jobs, filepath=strat_in)
    cold = data["T"] < temp_cut
    if not np.any(cold):
        return 0

    structure = np.ones((3,) * cold.ndim, dtype=int)
    labeled, n_clumps = label(cold, structure=structure)
    if min_cells <= 1 or n_clumps == 0:
        return int(n_clumps)

    clump_sizes = np.bincount(labeled.ravel())[1:]
    return int(np.sum(clump_sizes >= min_cells))


def cache_key(run_dir, temp_cut, min_cells, sample_every, time_unit):
    payload = "|".join(
        [
            os.path.abspath(run_dir),
            f"temp={temp_cut:.17g}",
            f"min_cells={min_cells}",
            f"sample_every={sample_every}",
            f"time={time_unit}",
            "v1",
        ]
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def default_output(save_file):
    return f"{figure_dir(__file__)}/{save_file}_cold_clump_histogram.png"


def default_cache_dir(output):
    output_dir = os.path.dirname(os.path.abspath(output)) or os.getcwd()
    output_base = os.path.splitext(os.path.basename(output))[0]
    return os.path.join(output_dir, f".{output_base}_cache")


def cache_path(run_dir, cache_dir, args):
    label_name = os.path.basename(os.path.normpath(run_dir)) or "run"
    safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label_name)
    key = cache_key(run_dir, args.temp_cut, args.min_cells, args.sample_every, args.time_unit)
    return os.path.join(cache_dir, f"{safe_label}_{key}.npz")


def load_cache(path):
    if not path or not os.path.exists(path):
        return None
    try:
        with np.load(path, allow_pickle=True) as data:
            return {
                "run": str(data["run"]),
                "label": str(data["label"]),
                "snapshots": data["snapshots"].astype(int),
                "time": data["time"].astype(float),
                "num_clumps": data["num_clumps"].astype(int),
            }
    except Exception as exc:
        print(f"Ignoring unreadable cache {path}: {exc}")
        return None


def save_cache(path, result):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path,
        run=result["run"],
        label=result["label"],
        snapshots=result["snapshots"],
        time=result["time"],
        num_clumps=result["num_clumps"],
    )


def time_scale(sim, unit):
    if unit == "code":
        return 1.0, "Time after injection [code]"
    if unit == "myr":
        return sim.code_time_cgs / MYR_CGS, "Time after injection [Myr]"
    return sim.code_time_cgs / sim.t_sc, r"Time after injection [$t_{\rm sc}$]"


def process_run(run_dir, args, cache_file=None):
    if cache_file and not args.no_cache:
        cached = load_cache(cache_file)
        if cached is not None:
            print(f"Loaded cache for {run_dir}: {cache_file}")
            return cached

    from stratified_box import StratifiedBox

    with no_input_file_writes():
        sim = StratifiedBox(os.path.join(run_dir, "strat.in"), dir=run_dir)

    files = snapshot_files(run_dir)
    if not files:
        raise FileNotFoundError(f"No parthenon.prim snapshots found in {run_dir}/out")

    injection_time, injection_source = blob_injection_time(run_dir, sim)

    selected = []
    for filename in files:
        snap_time = read_snapshot_time_code(filename)
        if snap_time >= injection_time:
            selected.append((filename, snap_time))
    selected = selected[::max(1, args.sample_every)]

    scale, _ = time_scale(sim, args.time_unit)
    strat_in = os.path.join(run_dir, "strat.in")
    snapshots = []
    times = []
    counts = []

    print(
        f"Processing {run_dir}: injection t={injection_time:.6e} ({injection_source}), "
        f"using {len(selected)} snapshots after injection."
    )
    for i, (filename, snap_time) in enumerate(selected, start=1):
        snap = snapshot_number(filename)
        count = count_cold_clumps(
            filename,
            temp_cut=args.temp_cut,
            min_cells=args.min_cells,
            n_jobs=args.n_jobs,
            strat_in=strat_in,
        )
        snapshots.append(snap)
        times.append((snap_time - injection_time) * scale)
        counts.append(count)
        print(f"  {i}/{len(selected)} snap={snap:05d} t={times[-1]:.6e} clumps={count}")

    result = {
        "run": os.path.abspath(run_dir),
        "label": os.path.basename(os.path.normpath(run_dir)),
        "snapshots": np.asarray(snapshots, dtype=int),
        "time": np.asarray(times, dtype=float),
        "num_clumps": np.asarray(counts, dtype=int),
    }
    if cache_file and not args.no_cache:
        save_cache(cache_file, result)
    return result


def plot_results(results, output, xlabel):
    fig, ax = plt.subplots(figsize=(10, 6))
    for result in results:
        if len(result["time"]) == 0:
            continue
        order = np.argsort(result["time"])
        ax.step(
            result["time"][order],
            result["num_clumps"][order],
            where="mid",
            label=result["label"],
            alpha=0.85,
        )
        ax.scatter(result["time"][order], result["num_clumps"][order], s=14, alpha=0.85)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"Number of cold gas clumps ($T < 5\times10^5$ K)")
    ax.set_yscale("log")
    ax.set_ylim(bottom=0.8)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    fig.savefig(output, dpi=300)
    print(f"Saved to: {output}")


def main():
    args = parse_args()
    plt.style.use("custom_plot")

    run_paths, save_file = get_run_paths(args)
    if not run_paths:
        raise SystemExit("No simulation paths found.")

    output = args.output or default_output(save_file)
    cache_dir = args.cache_dir or default_cache_dir(output)
    results = []
    xlabel = None

    for run_dir in run_paths:
        try:
            cpath = None if args.no_cache else cache_path(run_dir, cache_dir, args)
            result = process_run(run_dir, args, cache_file=cpath)
            results.append(result)
            if xlabel is None:
                from stratified_box import StratifiedBox
                with no_input_file_writes():
                    sim = StratifiedBox(os.path.join(run_dir, "strat.in"), dir=run_dir)
                _, xlabel = time_scale(sim, args.time_unit)
        except Exception as exc:
            print(f"Skipping {run_dir}: {exc}")

    if not results:
        raise SystemExit("No valid runs to plot.")

    plot_results(results, output, xlabel or "Time after injection")


if __name__ == "__main__":
    main()
