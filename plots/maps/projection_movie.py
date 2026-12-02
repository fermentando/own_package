"""Movie of the pressure or density of a cloud, projected along x3.

--quantity pressure: the mean of log10 P along x3,
    --gas cold:                   over the cold gas (T < sqrt(T_cloud T_hot), or T < --t-cold), cold-mass-weighted;
    --gas all --weight volume:    over all gas, volume-weighted;
    --gas all --weight density:   over all gas, density-weighted.
--quantity density: the column density along x3 of all gas (--gas all) or of the cold gas (--gas cold).

--units normalised shows P / P_hot,surr, or the mean density along x3 (column / box length) over
rho_hot_surr; --units absolute shows P / k_B in K cm^-3, or the column density in cm^-2 (with the mean
particle mass), with one colour range (percentiles of all frames) for the whole movie. P_hot,surr and
rho_hot,surr are the mean pressure and density of the hot gas (T > HOT_FRACTION T_hot) within SHELL_CELLS
cells of the cold gas in each snapshot, as in clumps/track_clumps_tgrow.py and the overdensity histograms.
With --gas all, the projected cold gas is outlined. Time is counted from the t_grow fit start for
r500 / r5000 clouds and from injection otherwise (tgrow_vs_mach.cold_area_at).

The per-snapshot maps are cached (--cache-dir), so re-rendering does not re-read the snapshots.
Frames are encoded with the ffmpeg command-line tool (module load ffmpeg).
"""
import argparse
import multiprocessing
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

PLOTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLOTS_DIR / "clumps"))
sys.path.insert(0, str(PLOTS_DIR / "mach_dependence"))
import track_clumps_tgrow as tc  # noqa: E402
import tgrow_vs_mach as tv  # noqa: E402

LOG_RANGE = (-1.5, 1.5)  # colour range of log10(P / P_hot,surr), as in track_clumps_tgrow.py
PERCENTILES = (0.5, 99.5)  # colour range of the other maps, from these percentiles of all frames
WINDOW_MARGIN = 0.1  # extra window size (fraction) beyond the largest cold-gas extent
MIN_WIDTH_OVER_HEIGHT = 0.4  # narrowest window, leaving room for the title
FULL_WIDTH_FRACTION = 0.8  # show the full x1 range when the window would be wider than this fraction of it
CACHE_KEYS = ("cold_p", "all_p_volume", "all_p_density", "all_column", "cold_column")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", nargs="?", default="m0.58/k8",
                        help="Run directory, or its last two path components as in the t_grow cache (default: m0.58/k8)")
    parser.add_argument("--quantity", choices=("pressure", "density"), default="pressure")
    parser.add_argument("--gas", choices=("cold", "all"), default="cold", help="Project the cold gas or all gas")
    parser.add_argument("--weight", choices=("volume", "density"), default="volume",
                        help="--quantity pressure --gas all: weight of log10 P along x3 (cold gas: always density)")
    parser.add_argument("--units", choices=("normalised", "absolute"), default="normalised",
                        help="Over the surrounding hot gas, or in K cm^-3 / cm^-2 with one colour range for all frames")
    parser.add_argument("--t-cold", type=float, default=None, help="Cold cut in K (default: sqrt(T_cloud T_hot))")
    parser.add_argument("--workers", type=int, default=8, help="Snapshots read in parallel (about 4 GB of memory each)")
    parser.add_argument("--every", type=int, default=1, help="Use every n-th snapshot after injection")
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="Per-snapshot maps (default: ~/Analysis/pressure_movie/<run>)")
    parser.add_argument("--output", type=Path, default=None, help="Movie (default: figures/movies/<run>_<map>.mp4)")
    parser.add_argument("--cache", type=Path, default=tv.DEFAULT_CACHE)
    parser.add_argument("--settings", type=Path, default=tv.DEFAULT_SETTINGS)
    return parser.parse_args()


SIM = None  # StratifiedBox of the run, set in main() and inherited by the forked workers


def measure(task):
    """Maps along x3 of one snapshot, cached as .npz: <log10 P / P_hot,surr> over the cold gas weighted by density
    (cold_p) and over all gas weighted by volume (all_p_volume) and density (all_p_density), and log10 of the
    column density of all gas (all_column) and of the cold gas (cold_column) in code units."""
    number, path, t_cold, cache_file = task
    if cache_file.is_file():
        with np.load(cache_file) as cached:
            if all(key in cached for key in CACHE_KEYS):  # older cache files lack some maps
                return cache_file
    cold, fields, time, hot_surr = tc.read_snapshot(path, SIM, t_cold)
    dx3 = (float(SIM.reader.get("parthenon/mesh", "x3max")) - float(SIM.reader.get("parthenon/mesh", "x3min"))) / cold.shape[0]
    reference = hot_surr["prs"]
    rho = fields["rho"]
    cold_rho = np.where(cold, rho, 0.0)
    cold_sum = cold_rho.sum(axis=0, dtype=np.float64)
    all_sum = rho.sum(axis=0, dtype=np.float64)
    log_ratio = np.log10(fields["prs"] / reference)
    maps = {
        "cold_p": np.divide((cold_rho * log_ratio).sum(axis=0, dtype=np.float64), cold_sum,
                            out=np.full(cold_sum.shape, np.nan), where=cold_sum > 0),
        "all_p_volume": log_ratio.mean(axis=0, dtype=np.float64),
        "all_p_density": (rho * log_ratio).sum(axis=0, dtype=np.float64) / all_sum,
        "all_column": np.log10(all_sum * dx3),
        "cold_column": np.log10(np.where(cold_sum > 0, cold_sum * dx3, np.nan)),
    }
    del cold_rho, log_ratio
    rows = np.nonzero(cold_sum.sum(axis=1) > 0)[0]
    mass_rows = cold_sum.sum(axis=1)
    centre_row = float((mass_rows * np.arange(len(mass_rows))).sum() / mass_rows.sum()) if rows.size else np.nan
    np.savez_compressed(cache_file, number=number, time=time, p_hot_surr=reference, rho_hot_surr=hot_surr["rho"],
                        centre_row=centre_row, first_row=rows.min() if rows.size else -1,
                        last_row=rows.max() if rows.size else -1,
                        **{key: value.astype(np.float32) for key, value in maps.items()})
    print(f"snapshot {number}: P_hot_surr = {reference:.4g}, rho_hot_surr = {hot_surr['rho']:.4g}", flush=True)
    return cache_file


def main():
    global SIM
    args = parse_args()
    item, tgrow, origin = tc.run_entry(args.run, args.cache, args.settings)
    run = item["run"]
    name = "/".join(Path(run).parts[-2:])
    sim = SIM = tc.plane.StratifiedBox(str(Path(run) / "strat.in"), dir=str(run))
    myr_per_code = sim.code_time_cgs / tc.MYR_CGS
    injection = item["injection_time_code"]
    snapshots = [s for s in tv.primitive_snapshots(run) if s[2] >= injection - 1e-6 * max(1.0, abs(injection))]
    snapshots = snapshots[::args.every]
    cache_dir = args.cache_dir or Path.home() / "Analysis" / "pressure_movie" / name.replace("/", "_")
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = "" if args.t_cold is None else f"_tcold{args.t_cold:g}"
    tasks = [(number, path, args.t_cold, cache_dir / f"snap_{number:05d}{tag}.npz") for number, path, _ in snapshots]
    print(f"{name}: {len(tasks)} snapshots after injection")
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        files = list(pool.imap(measure, tasks))
    frames = [dict(np.load(f)) for f in files]
    frames = [f for f in frames if f["first_row"] >= 0]  # snapshots without cold gas

    mesh = lambda key: float(sim.reader.get("parthenon/mesh", key))
    x1min, x1max, x2min, x2max = mesh("x1min"), mesh("x1max"), mesh("x2min"), mesh("x2max")
    length3 = mesh("x3max") - mesh("x3min")
    n2, n1 = frames[0]["cold_p"].shape
    dx2, dx1 = (x2max - x2min) / n2, (x1max - x1min) / n1
    # Fixed window (the largest cold-gas extent in x1 and x2 plus a margin), centred on the cold gas extent of
    # each frame; the full x1 range once the cold gas spans most of it (it can wrap around the periodic x1 sides).
    for frame in frames:
        occupied = np.nonzero(np.isfinite(frame["cold_column"]).any(axis=0))[0]
        frame["x1_extent"] = (occupied.max() - occupied.min() + 1) * dx1
        frame["x1_centre"] = x1min + (occupied.min() + occupied.max() + 1) / 2 * dx1
        frame["x2_centre"] = x2min + (float(frame["first_row"]) + float(frame["last_row"]) + 1) / 2 * dx2
    height = min((1.0 + WINDOW_MARGIN) * max((f["last_row"] - f["first_row"] + 1) for f in frames) * dx2, x2max - x2min)
    width = (1.0 + WINDOW_MARGIN) * max(f["x1_extent"] for f in frames)
    width = max(width, MIN_WIDTH_OVER_HEIGHT * height)
    if width > FULL_WIDTH_FRACTION * (x1max - x1min):
        width = x1max - x1min
    # Fixed layout in inches, from the window aspect ratio: the longer side of the map is 8 inches, with
    # margins for the axis labels, the three-line title and the colour bar with its two-line label.
    axes_size = (8.0, 8.0 * height / width) if width >= height else (8.0 * width / height, 8.0)
    left, bottom, top, gap, bar, right = 1.0, 0.7, 0.9, 0.25, 0.3, 1.3
    figsize = (left + axes_size[0] + gap + bar + right, bottom + axes_size[1] + top)
    axes_box = [left / figsize[0], bottom / figsize[1], axes_size[0] / figsize[0], axes_size[1] / figsize[1]]
    bar_box = [(left + axes_size[0] + gap) / figsize[0], bottom / figsize[1], bar / figsize[0], axes_size[1] / figsize[1]]

    # The map to show, converted from the cached code-unit values.
    pressure_unit = sim.code_mass_cgs / (sim.code_length_cgs * sim.code_time_cgs**2) / tv.ut.constants.kb  # -> K cm^-3
    column_unit = sim.code_mass_cgs / sim.code_length_cgs**2 / sim.mbar  # code column density -> cm^-2
    t_cold = np.sqrt(sim.T_cloud * sim.T_base) if args.t_cold is None else args.t_cold
    gas_label = f"cold gas (T < {t_cold:.0e} K)" if args.gas == "cold" else "all gas"
    if args.quantity == "pressure":
        key = "cold_p" if args.gas == "cold" else f"all_p_{args.weight}"
        weight = "mass" if args.gas == "cold" else args.weight
        for frame in frames:
            offset = np.log10(float(frame["p_hot_surr"]) * pressure_unit) if args.units == "absolute" else 0.0
            frame["shown"] = frame[key] + offset
        shown = (r"P/\bar P_{\rm hot,surr}" if args.units == "normalised" else r"(P/k_{\rm B}\,[{\rm K\,cm^{-3}}])")
        label = rf"{gas_label}: {weight}-weighted $\langle\log_{{10}} {shown}\rangle$ along x3"
        stem = "pressure_projection" + ("" if args.gas == "cold" else "_all_gas")
        stem += "_density_weighted" if args.gas == "all" and args.weight == "density" else ""
    else:
        key = f"{args.gas}_column"
        for frame in frames:
            frame["shown"] = (frame[key] + np.log10(column_unit) if args.units == "absolute"
                              else frame[key] - np.log10(float(frame["rho_hot_surr"]) * length3))
        label = (rf"{gas_label}: $\log_{{10}}$ column density along x3 [cm$^{{-2}}$]" if args.units == "absolute" else
                 rf"{gas_label}: $\log_{{10}}\langle\rho\rangle_{{x3}}/\bar\rho_{{\rm hot,surr}}$ (column / box length)")
        stem = "column_density" + ("_cold_gas" if args.gas == "cold" else "")
    stem += "" if args.units == "normalised" else "_absolute"
    if args.gas == "all":
        label += f"\n({'black' if args.units == 'normalised' else 'white'}: cold gas T < {t_cold:.0e} K)"

    if args.quantity == "pressure" and args.units == "normalised":
        norm, cmap = TwoSlopeNorm(vmin=LOG_RANGE[0], vcenter=0.0, vmax=LOG_RANGE[1]), "RdBu_r"
    else:
        values = np.concatenate([frame["shown"][np.isfinite(frame["shown"])] for frame in frames])
        low, high = np.percentile(values, PERCENTILES)
        low, high = np.floor(low * 10) / 10, np.ceil(high * 10) / 10
        if args.units == "normalised" and low < 0.0 < high:
            norm, cmap = TwoSlopeNorm(vmin=low, vcenter=0.0, vmax=high), "RdBu_r"
        else:
            norm, cmap = plt.Normalize(low, high), ("magma" if args.quantity == "pressure" else "viridis")
        print(f"fixed colour range: {low:.1f} to {high:.1f}")
    outline_colour = "k" if args.units == "normalised" else "w"

    frame_dir = cache_dir / f"frames_{stem}{tag}"
    frame_dir.mkdir(exist_ok=True)
    for old in frame_dir.glob("frame_*.png"):
        old.unlink()
    extent = [x1min, x1max, x2min, x2max]
    for index, frame in enumerate(frames):
        fig = plt.figure(figsize=figsize)
        ax = fig.add_axes(axes_box)
        image = ax.imshow(frame["shown"], origin="lower", extent=extent, cmap=cmap, norm=norm, interpolation="nearest")
        if args.gas == "all":  # outline of the projected cold gas
            ax.contour(np.isfinite(frame["cold_p"]), levels=[0.5], colors=outline_colour, linewidths=0.6,
                       origin="lower", extent=extent)
        bottom = float(np.clip(frame["x2_centre"] - height / 2, x2min, x2max - height))
        left = float(np.clip(frame["x1_centre"] - width / 2, x1min, x1max - width))
        ax.set_xlim(left, left + width)
        ax.set_ylim(bottom, bottom + height)
        ax.set_facecolor("0.92")
        ax.set_xlabel("x1 [code length]")
        ax.set_ylabel("x2 [code length]")
        t_myr = (float(frame["time"]) - injection) * myr_per_code
        if args.quantity == "pressure":
            reference = (r"$\bar P_{\rm hot,surr}/k_{\rm B}$"
                         + f" = {float(frame['p_hot_surr']) * pressure_unit:.3g}" + r" K cm$^{-3}$")
        else:
            reference = (r"$\bar n_{\rm hot,surr}$"
                         + f" = {float(frame['rho_hot_surr']) * sim.code_mass_cgs / sim.code_length_cgs**3 / sim.mbar:.3g}"
                         + r" cm$^{-3}$")
        ax.set_title(f"{name}, snapshot {int(frame['number'])}:{' ' if width >= height else chr(10)}t - t_inj = {t_myr:.1f} Myr = "
                     f"{(t_myr - origin) / tgrow:.2f} t_grow" + (" after fit start" if origin else "") + "\n" + reference,
                     fontsize=10)
        fig.colorbar(image, cax=fig.add_axes(bar_box), extend="both", label=label)
        fig.savefig(frame_dir / f"frame_{index:04d}.png", dpi=120)
        plt.close(fig)
    print(f"rendered {len(frames)} frames in {frame_dir}")

    output = args.output or PLOTS_DIR / "figures" / "movies" / f"{name.replace('/', '_')}_{stem}{tag}.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps),
                    "-i", str(frame_dir / "frame_%04d.png"),
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(output)],
                   check=True)
    print(f"saved {output}")


if __name__ == "__main__":
    main()
