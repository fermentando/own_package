"""Damköhler number and cold-gas mass-weighted density evolution for the r_cl = 5 runs.

The r10 directories hold r_cloud_inserted = 5 clouds. For each run:

    u'(r_cl)   = M c_s,hot (r_cl / L_drive)^{1/3},   L_drive = L_x1 / kpeak
    t_eddy     = r_cl / u'(r_cl)
    t_cool,mix = t_cool(sqrt(rho_hot rho_cl), sqrt(T_hot T_cl)) * lambda_units
    Da         = t_eddy / t_cool,mix

with M the measured injection Mach number (hst Ms / box volume, as in
tgrow_by_radius_mach.py). t_cool,mix / t_cc, the ratio StratifiedBox uses to place
clouds, is printed alongside.

The figure shows <rho>_M = sum(rho^2 dV) / sum(rho dV) over cold cells (T < --t-cold)
against time since injection, normalised by the injected cloud density. The
per-snapshot sums are cached in ~/Analysis so reruns only read new snapshots.
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

import utils as ut

# StratifiedBox rewrites strat.in when loaded; analysis must never change a run's inputs.
ut.AthenaPKInputFileReader.save = lambda self: None
from adjust_ics import StratifiedBox
from cooling import get_c_s, get_t_cool_cgs

BASE = Path("/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100")
DEFAULT_RUNS = [
    BASE / "m0/r10",
    BASE / "m0.3/r10",
    BASE / "m0.5/r10",
    BASE / "m0.6/r10",
    BASE / "m1/r10",
    BASE / "m0.11/r10_k8",
    BASE / "m0.275/r10_Sigma314",
]
PLOTS_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = figure_dir(__file__) / "cold_density_evolution_r5.png"
DEFAULT_CACHE_DIR = Path.home() / "Analysis" / "cold_density_r5"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--t-cold", type=float, default=2e4, help="Cold-gas temperature cut [K]")
    parser.add_argument("--n-snapshots", type=int, default=30, help="Snapshots sampled per run")
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def history(run_dir):
    filename = run_dir / "out" / "parthenon.out1.hst"
    with filename.open() as stream:
        for line in stream:
            if line.startswith("# [1]="):
                names = re.findall(r"\[\d+\]=(\S+)", line)
                break
    data = np.atleast_2d(np.loadtxt(filename))
    return {name: data[:, index] for index, name in enumerate(names)}


def run_properties(run_dir):
    sim = StratifiedBox(str(run_dir / "strat.in"), dir=str(run_dir))
    reader = sim.reader
    lengths = [
        float(reader.get("parthenon/mesh", f"x{axis}max")) - float(reader.get("parthenon/mesh", f"x{axis}min"))
        for axis in (1, 2, 3)
    ]
    t_inj = float(reader.get("problem/stratified_box", "inject_once_at_time"))
    col = history(run_dir)
    mach = float(col["Ms"][np.argmin(np.abs(col["time"] - t_inj))] / np.prod(lengths))

    r_cl = sim.r_cloud_inserted * sim.code_length_cgs
    l_drive = lengths[0] / float(reader.get("problem/turbulence", "kpeak")) * sim.code_length_cgs
    v_turb = mach * get_c_s(sim.T_base)
    lambda_units = sim._get_lambda_units()
    t_cool_mix = get_t_cool_cgs(
        np.sqrt(sim.env_rho * sim.cloud_rho), np.sqrt(sim.T_base * sim.T_cloud), sim.mbar
    ) * lambda_units
    with np.errstate(divide="ignore"):
        t_eddy = r_cl / (v_turb * (r_cl / l_drive) ** (1 / 3))
        t_cc = sim.chi**0.5 * r_cl / v_turb
    return {
        "run": run_dir,
        "label": f"{run_dir.parent.name}/{run_dir.name}",
        "sim": sim,
        "t_inj": t_inj,
        "mach": mach,
        "Da": t_eddy / t_cool_mix,
        "tcoolmix_over_tcc": t_cool_mix / t_cc,
        "t_cool_mix_myr": t_cool_mix / 3.15576e13,
        "rho_cl_code": sim.cloud_rho / (sim.code_mass_cgs / sim.code_length_cgs**3),
    }


def cold_sums(args):
    """Cold-gas sums of dV, rho dV and rho^2 dV for one snapshot (code units)."""
    snapshot, temperature_factor, t_cold = args
    with h5py.File(snapshot, "r") as handle:
        time = float(handle["Info"].attrs["Time"])
        prim = handle["prim"]
        x, y, z = (handle["Locations"][axis][()] for axis in ("x", "y", "z"))
        sums = np.zeros(3)
        for block in range(prim.shape[0]):
            rho = prim[block, 0]
            cold = prim[block, 4] / rho * temperature_factor < t_cold
            if not cold.any():
                continue
            dV = np.diff(x[block])[0] * np.diff(y[block])[0] * np.diff(z[block])[0]
            rho_cold = rho[cold].astype(np.float64)
            sums += dV * np.array([rho_cold.size, rho_cold.sum(), (rho_cold**2).sum()])
    return time, *sums


def cold_density_history(props, args):
    sim = props["sim"]
    velocity_unit = sim.code_length_cgs / sim.code_time_cgs
    # T = P / rho * mbar / kb, with P / rho in code velocity units squared.
    temperature_factor = velocity_unit**2 * sim.mbar / ut.constants.kb

    snapshots = sorted((props["run"] / "out").glob("parthenon.prim.*.phdf"))
    with h5py.File(snapshots[-1], "r") as handle:
        t_last = float(handle["Info"].attrs["Time"])
    # Snapshots are evenly spaced, so pick by index: from injection to the last one.
    first = int(np.floor(props["t_inj"] / t_last * (len(snapshots) - 1)))
    picks = np.unique(np.linspace(first, len(snapshots) - 1, args.n_snapshots).astype(int))
    wanted = [snapshots[index] for index in picks]

    cache_file = args.cache_dir / (props["label"].replace("/", "_") + f"_Tcold{args.t_cold:.0e}.npz")
    cache = {}
    if cache_file.is_file():
        stored = np.load(cache_file, allow_pickle=True)
        cache = dict(zip(stored["names"], stored["rows"]))
    missing = [path for path in wanted if path.name not in cache]
    if missing:
        print(f"{props['label']}: reading {len(missing)} snapshots")
        with ProcessPoolExecutor(args.workers) as pool:
            rows = pool.map(cold_sums, [(path, temperature_factor, args.t_cold) for path in missing])
            for path, row in zip(missing, rows):
                cache[path.name] = np.array(row)
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(cache_file, names=np.array(list(cache)), rows=np.array(list(cache.values())))

    rows = np.array(sorted((cache[path.name] for path in wanted), key=lambda row: row[0]))
    rows = rows[(rows[:, 0] >= props["t_inj"]) & (rows[:, 2] > 0)]
    time, volume, mass, mass_rho = rows.T
    return {
        "time_myr": (time - props["t_inj"]) * sim.code_time_cgs / 3.15576e13,
        "rho_mw": mass_rho / mass,
        "rho_vw": mass / volume,
        "volume": volume,
        "mass": mass,
    }


def plot(results, output, t_cold):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    machs = np.array([result["mach"] for result in results])
    norm = plt.Normalize(machs.min(), machs.max())
    cmap = plt.get_cmap("viridis")
    for result in sorted(results, key=lambda result: result["mach"]):
        color = cmap(norm(result["mach"]))
        label = rf"{result['label']}  $\mathcal{{M}}={result['mach']:.2f}$, Da$={result['Da']:.2g}$"
        curve = result["curve"]
        axes[0].plot(curve["time_myr"], curve["rho_mw"] / result["rho_cl_code"], color=color, lw=2, label=label)
        axes[1].plot(curve["time_myr"], curve["rho_mw"] / curve["rho_vw"], color=color, lw=2)
    axes[0].set_ylabel(r"$\langle\rho\rangle_M / \rho_{\rm cl,0}$")
    axes[1].set_ylabel(r"$\langle\rho\rangle_M / \langle\rho\rangle_V$")
    for ax in axes:
        ax.set_xlabel(r"$t - t_{\rm inj}$ [Myr]")
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
    axes[0].set_title(rf"Cold gas ($T<{t_cold:.0e}$ K), $r_{{\rm cl}}=5$")
    axes[0].legend(fontsize=7)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    print(f"Saved to: {output}")


def main():
    args = parse_args()
    try:
        plt.style.use("custom_plot")
    except OSError:
        pass

    results = [run_properties(run_dir) for run_dir in args.runs]
    print(f"{'run':<24}{'Mach':>8}{'Da':>12}{'tcool,mix/tcc':>16}{'tcool,mix[Myr]':>16}")
    for result in results:
        print(
            f"{result['label']:<24}{result['mach']:>8.3f}{result['Da']:>12.3g}"
            f"{result['tcoolmix_over_tcc']:>16.3g}{result['t_cool_mix_myr']:>16.3g}"
        )
    for result in results:
        result["curve"] = cold_density_history(result, args)
    plot(results, args.output, args.t_cold)


if __name__ == "__main__":
    main()
