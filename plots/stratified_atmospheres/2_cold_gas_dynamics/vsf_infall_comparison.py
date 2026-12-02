"""Compare the cold-gas 3D VSF of an infalling and a non-infalling cloud at the same times.

The VSF itself is computed with turbulence_profiles/3D_vsf_hdf.py, unchanged (cold gas,
T <= temp_cut). For each run the snapshot closest to t_inject + --time-myr is used. The
injection time, mean molecular mass and cloud radius are read from the input stored in the
run's own output, so strat.in is never rewritten. One npz/png per run and time is written as
by the original script, plus one comparison figure per time.

Each VSF gets a power-law fit, VSF ~ l^slope, over the inertial range --fit-range (in r_cl;
default 1-12 r_cl = 8 cells to L_drive/2 for the r50 runs). With several times, an evolution
figure colours every curve by its slope and plots the slope against time.

The default lean loader keeps only the selected cells, so it runs on a login node;
--loader original uses read_hdf5 and needs a compute node (~45 GB for the r50 boxes).
"""
import os
from figure_paths import figure_dir, step_figure_dir  # noqa: E402

# One BLAS thread per joblib worker: 64 threads per worker hits the login-node thread limit.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import argparse
import csv
import functools
import glob
import importlib.util
import re
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

import utils as ut

PLOTS_DIR = Path(__file__).resolve().parents[1]
VSF_SCRIPT = PLOTS_DIR / "2_cold_gas_dynamics" / "3D_vsf_hdf.py"
DEFAULT_RUNS = [
    "/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100/m0.1/r50",
    "/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100/m0.8/r50",
]
MIN_FIT_POINTS = 5
MIN_FIT_COVERAGE = 0.75  # fraction of the fit range (in log l) the VSF must span to count


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    parser.add_argument("--labels", nargs="+", default=["infalling", "not infalling"])
    parser.add_argument("--time-myr", type=float, nargs="+", default=[69.0],
                        help="Time(s) after injection [code units = Myr]; several also give an evolution figure")
    parser.add_argument("--fit-range", type=float, nargs=2, default=[1.0, 12.0], metavar=("LMIN", "LMAX"),
                        help="Inertial range for the slope fit, in units of r_cl")
    parser.add_argument("--temp-cut", type=float, default=1e5)
    parser.add_argument("--n-jobs", type=int, default=os.cpu_count())
    parser.add_argument("--loader", choices=["lean", "original"], default="lean",
                        help="lean: stream only the cold cells (fits a login node); "
                             "original: the script's read_hdf5-based loader (~45 GB per r50 snapshot)")
    parser.add_argument("--outdir", type=Path, default=figure_dir(__file__, "vsf_infall_comparison"))
    return parser.parse_args()


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem.replace("3D", "vsf3d"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # generate_bins builds an N_ij^3 grid with N_ij = sqrt(N_cells)/10 but keeps only its 5
    # smallest separations, so any cap >= 3 gives identical bins.
    module.generate_bins = functools.partial(module.generate_bins, max_n_ij=32)
    return module


def stored_input(snapshot):
    """Parameters the run was started with, as stored by Parthenon in its output."""
    with h5py.File(snapshot, "r") as handle:
        text = handle["Input"].attrs["File"]
    text = text.decode() if isinstance(text, bytes) else str(text)
    params, section = {}, None
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        match = re.match(r"<(.+)>", line)
        if match:
            section = match.group(1)
        elif "=" in line and section:
            key, value = (part.strip() for part in line.split("=", 1))
            params[f"{section}/{key}"] = value
    return params


def load_cold_lean(snapshot, params, temp_cut):
    """Same arrays as load_cold_gas_region_and_fields in 3D_vsf_hdf.py, streamed per block.

    read_hdf5 holds every field of the whole box in float64 (~45 GB peak for the r50 boxes);
    this keeps only the cold cells, in the same (x3, x2, x1) C-order, so the VSF's random
    sampling picks exactly the same cells.
    """
    cm_to_pc = 3.24078e-19
    length = float(params["units/code_length_cgs"])
    velocity = length / float(params["units/code_time_cgs"])
    density = float(params["units/code_mass_cgs"]) / length**3
    with h5py.File(snapshot, "r") as handle:
        prim = handle["prim"]
        mbl3, mbl2, mbl1 = map(int, handle["Info"].attrs["MeshBlockSize"])
        nz, ny, nx = map(int, handle["Info"].attrs["RootGridSize"])
        locations = handle["LogicalLocations"][()]
        lower = [float(params[f"parthenon/mesh/x{axis}min"]) for axis in (1, 2, 3)]
        upper = [float(params[f"parthenon/mesh/x{axis}max"]) for axis in (1, 2, 3)]
        centres = [
            lower[axis] + (upper[axis] - lower[axis]) / count * (np.arange(count) + 0.5)
            for axis, count in enumerate((nx, ny, nz))
        ]
        kept = {name: [] for name in ("index", "x", "y", "z", "vx", "vy", "vz")}
        for block, (lx, ly, lz) in enumerate(locations):
            rho = prim[block, 0] * density
            temperature = prim[block, 4] * density * velocity**2 / rho / ut.constants.kb * ut.constants.mu * ut.constants.mh
            mask = temperature <= temp_cut
            if not np.any(mask):
                continue
            k, j, i = np.nonzero(mask)
            k, j, i = k + mbl3 * lz, j + mbl2 * ly, i + mbl1 * lx
            kept["index"].append((k * ny + j) * nx + i)
            kept["x"].append(centres[0][i] * length * cm_to_pc)
            kept["y"].append(centres[1][j] * length * cm_to_pc)
            kept["z"].append(centres[2][k] * length * cm_to_pc)
            for component, name in ((1, "vx"), (2, "vy"), (3, "vz")):
                # read_hdf5 stores the float32 product in a float64 array before dividing
                kept[name].append((prim[block, component][mask] * velocity).astype(np.float64) / 1e5)
    order = np.argsort(np.concatenate(kept.pop("index")), kind="stable")
    data = {name: np.concatenate(values)[order] for name, values in kept.items()}
    dx = np.mean(np.diff(np.unique(centres[0] * length * cm_to_pc)))
    return data, dx


def snapshot_time(snapshot):
    with h5py.File(snapshot, "r") as handle:
        return float(handle["Info"].attrs["Time"])


def run_properties(run, time_after_injection):
    snapshots = sorted(glob.glob(os.path.join(run, "out", "parthenon.prim.[0-9]*.phdf")))
    params = stored_input(snapshots[0])
    injection_time = float(params["problem/stratified_box/inject_once_at_time"])
    times = np.array([snapshot_time(snapshot) for snapshot in snapshots]) - injection_time
    # Past the last snapshot the run has no data at this time: skip it rather than reuse the end.
    if time_after_injection > times.max() + 0.5 * np.median(np.diff(times)):
        return None
    index = int(np.argmin(np.abs(times - time_after_injection)))
    helium = float(params["hydro/He_mass_fraction"])
    mu = 1.0 / (2.0 * (1.0 - helium) + 0.75 * helium)
    mbar = mu * ut.constants.uam
    # Normalisation time 100 r_cl / (M c_s,hot), with M the measured Mach number at injection
    # (history Mach column / box volume, as in the plane analysis).
    history = np.atleast_2d(np.loadtxt(os.path.join(run, "out", "parthenon.out1.hst")))
    box_volume = np.prod([
        float(params[f"parthenon/mesh/x{axis}max"]) - float(params[f"parthenon/mesh/x{axis}min"])
        for axis in (1, 2, 3)
    ])
    mach = history[np.argmin(np.abs(history[:, 0] - injection_time)), -1] / box_volume
    mach = mach if mach > 1e-3 else 0.0  # undriven runs: t_norm is infinite
    cs_hot = np.sqrt(float(params["hydro/gamma"]) * ut.constants.kb * float(params["problem/stratified_box/T_base"]) / mbar)
    r_cloud = float(params["problem/stratified_box/r_cloud_inserted"])
    t_norm = (
        100.0 * r_cloud * float(params["units/code_length_cgs"]) / (mach * cs_hot) / float(params["units/code_time_cgs"])
        if mach > 0 else np.inf
    )
    return {
        "snapshot": snapshots[index],
        "time": times[index],
        "mbar": mu * ut.constants.uam,
        "r_cloud": r_cloud,  # pc
        "mach": mach,
        "cs_hot_kms": cs_hot / 1e5,
        "t_norm": t_norm,  # code time units (Myr)
        "t_end": times.max(),  # last snapshot, after injection
        "params": params,
    }


def fit_slope(separation_rcl, vsf, fit_range):
    """Least-squares power law VSF = A l^slope over fit_range; NaN if too few valid bins."""
    valid = (
        (separation_rcl >= fit_range[0]) & (separation_rcl <= fit_range[1])
        & np.isfinite(vsf) & (vsf > 0)
    )
    if np.count_nonzero(valid) < MIN_FIT_POINTS:
        return np.nan, np.nan, 0.0
    log_l = np.log10(separation_rcl[valid])
    coverage = (log_l.max() - log_l.min()) / np.log10(fit_range[1] / fit_range[0])
    slope, intercept = np.polyfit(log_l, np.log10(vsf[valid]), 1)
    return slope, intercept, coverage


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    module = load_module(VSF_SCRIPT)

    evolution = {}
    for time_myr in args.time_myr:
        results = compute_time(args, module, time_myr)
        plot_comparison(args, results, time_myr)
        evolution.update({(run, time_myr): value for run, value in results.items()})
    write_slopes(args, evolution)
    if len(args.time_myr) > 1:
        plot_evolution(args, evolution)


def compute_time(args, module, time_myr):
    results = {}
    for run, label in zip(args.runs, args.labels):
        props = run_properties(run, time_myr)
        run_tag = "_".join(Path(run).parts[-2:])
        if props is None:
            print(f"{run_tag}: no snapshot near t - t_inj = {time_myr:g} Myr (run ends earlier), skipped")
            continue
        outname = str(args.outdir / f"cold3D_vsf_{run_tag}_t{time_myr:g}Myr")
        if not os.path.exists(outname + ".npz"):
            if args.loader == "lean":
                data, dx = load_cold_lean(props["snapshot"], props["params"], args.temp_cut)
            else:
                data, dx = module.load_cold_gas_region_and_fields(
                    props["snapshot"], props["mbar"], temp_cut=args.temp_cut, n_jobs=args.n_jobs,
                )
            print(f"  {len(data['x'])} cold cells, dx = {dx:.3g} pc")
            module.generate_vsf(data, dx, props["r_cloud"], outname, n_jobs=args.n_jobs)
            plt.close("all")
        saved = np.load(outname + ".npz")
        separation_rcl = 10**saved["log_centers"] / props["r_cloud"]
        vsf = saved["vsf"]
        slope, intercept, coverage = fit_slope(separation_rcl, vsf, args.fit_range)
        reliable = coverage >= MIN_FIT_COVERAGE
        print(
            f"{run_tag}: {Path(props['snapshot']).name}, t - t_inj = {props['time']:.2f} Myr, "
            f"slope = {slope:.3f} (covers {coverage:.0%} of fit range{'' if reliable else ', not used'})"
        )
        results[run] = {
            "label": label, "time": props["time"], "separation": separation_rcl, "vsf": vsf,
            "slope": slope, "intercept": intercept, "coverage": coverage, "reliable": reliable,
            "mach": props["mach"], "t_norm": props["t_norm"],
        }
    return results


def write_slopes(args, evolution):
    output = args.outdir / "cold_vsf_slopes.csv"
    rows = sorted(evolution.items(), key=lambda item: (item[0][0], item[1]["time"]))
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run", "requested_time_myr", "snapshot_time_myr", "slope", "fit_coverage",
                         "reliable", "fit_lmin_rcl", "fit_lmax_rcl"])
        for (run, time_myr), result in rows:
            writer.writerow(["/".join(Path(run).parts[-2:]), time_myr, f"{result['time']:.3f}",
                             f"{result['slope']:.4f}", f"{result['coverage']:.2f}", result["reliable"],
                             *args.fit_range])
    print(f"Saved {output}")


def cold_title(temp_cut):
    return rf"cold gas ($T \leq 10^{{{np.log10(temp_cut):g}}}$ K)"


def plot_evolution(args, evolution):
    """One panel per run coloured by inertial-range slope, plus the last run coloured by time.

    Fits whose VSF spans less than MIN_FIT_COVERAGE of the fit range are drawn grey and kept
    out of the colour scale.
    """
    slopes = np.array([result["slope"] for result in evolution.values() if result["reliable"]])
    norm = plt.Normalize(np.nanmin(slopes), np.nanmax(slopes))
    cmap = plt.get_cmap("plasma")
    fig, axes = plt.subplots(
        1, len(args.runs) + 1, figsize=(5.5 * (len(args.runs) + 1), 4.8), constrained_layout=True,
        
    )
    for ax, run, label in zip(axes, args.runs, args.labels):
        ax.axvspan(*args.fit_range, color="0.85", alpha=0.5, zorder=0)
        for time_myr in sorted(args.time_myr):
            result = evolution.get((run, time_myr))
            if result is None:
                continue
            colour = cmap(norm(result["slope"])) if result["reliable"] else "0.6"
            ax.plot(result["separation"], result["vsf"], color=colour, lw=1.5)
            if np.isfinite(result["slope"]):
                fit_l = np.geomspace(*args.fit_range, 20)
                ax.plot(fit_l, 10**result["intercept"] * fit_l**result["slope"], color=colour, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(alpha=0.3, which="both")
        ax.set_title(f"{'/'.join(Path(run).parts[-2:])} ({label})\n" + cold_title(args.temp_cut), fontsize=13)
        ax.set_xlabel(r"$\ell / r_{\rm cl}$")
    axes[0].set_ylabel(r"VSF $[\mathrm{km\,s^{-1}}]$")
    for ax in axes[1:len(args.runs)]:
        ax.sharey(axes[0])
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes[:len(args.runs)], pad=0.02)
    colorbar.set_label(rf"slope of VSF $\propto \ell^{{\,s}}$ over {args.fit_range[0]:g}-{args.fit_range[1]:g} $r_{{\rm cl}}$")

    # Last panel: the last run's VSFs again, coloured by t / (100 r_cl / (M c_s,hot)).
    ax = axes[-1]
    run, label = args.runs[-1], args.labels[-1]
    run_results = sorted(
        (result for (r, _), result in evolution.items() if r == run), key=lambda result: result["time"]
    )
    t_norm = run_results[0]["t_norm"]
    scaled = np.array([result["time"] / t_norm for result in run_results])
    time_norm = plt.Normalize(scaled.min(), scaled.max())
    time_cmap = plt.get_cmap("viridis")
    ax.axvspan(*args.fit_range, color="0.85", alpha=0.5, zorder=0)
    for value, result in zip(scaled, run_results):
        ax.plot(result["separation"], result["vsf"], color=time_cmap(time_norm(value)), lw=1.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.sharey(axes[0])
    ax.grid(alpha=0.3, which="both")
    ax.set_xlabel(r"$\ell / r_{\rm cl}$")
    ax.set_title(
        f"{'/'.join(Path(run).parts[-2:])} ({label})\n"
        rf"$\mathcal{{M}}_{{\rm inj}}={run_results[0]['mach']:.2f}$, $t_{{\rm norm}}={t_norm:.1f}$ Myr",
        fontsize=13,
    )
    time_colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=time_norm, cmap=time_cmap), ax=ax, pad=0.02)
    time_colorbar.set_label(r"$(t - t_{\rm inj})\,/\,[100\,r_{\rm cl}/(\mathcal{M}\,c_{\rm s,hot})]$")

    times = sorted(args.time_myr)
    output = args.outdir / f"vsf_infall_slopes_t{min(times):g}-{max(times):g}Myr.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    print(f"Saved {output}")


def plot_comparison(args, results, time_myr):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.axvspan(*args.fit_range, color="0.85", alpha=0.5, zorder=0)
    for colour, run in zip(("C0", "C3"), args.runs):
        result = results.get(run)
        if result is None:
            continue
        name = "/".join(Path(run).parts[-2:])
        ax.plot(
            result["separation"], result["vsf"], color=colour, lw=2,
            label=rf"{name} ({result['label']}), $t-t_{{\rm inj}}={result['time']:.1f}$ Myr, $s={result['slope']:.2f}$",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\ell / r_{\rm cl}$")
    ax.set_ylabel(r"VSF $[\mathrm{km\,s^{-1}}]$")
    ax.set_title(cold_title(args.temp_cut))
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    output = args.outdir / f"vsf_infall_comparison_t{time_myr:g}Myr.png"
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
