"""Mass-weighted histograms of the cold-gas overdensity rho / rho_hot_shell for several runs at matched snapshots.

Cold gas is T < sqrt(T_cloud T_hot) (or T < --t-cold) and rho_hot_shell the mean density of hot gas
(T > HOT_FRACTION T_hot) within SHELL_CELLS cells of the cold gas, as in clumps/track_clumps_tgrow.py.
One panel per snapshot number, one line per run.
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PLOTS_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mach_support_regime_plane as plane  # noqa: E402  (also stops StratifiedBox rewriting strat.in)
from track_clumps_tgrow import read_snapshot  # noqa: E402

BASE = Path("/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*", type=Path,
                        default=[BASE / "m0.8/r500_t1e4", BASE / "m0.8/r500_t1e4_cube768"])
    parser.add_argument("--snapshots", type=int, nargs="+", default=[41, 50, 58])
    parser.add_argument("--t-cold", type=float, default=None, help="Cold cut in K (default: sqrt(T_cloud T_hot))")
    parser.add_argument("--bins", type=int, default=100)
    parser.add_argument("--range", type=float, nargs=2, default=(-1.0, 4.0), help="log10(rho / rho_hot) range")
    parser.add_argument("--output", type=Path, default=figure_dir(__file__) / "overdensity_histogram.png")
    return parser.parse_args()


def main():
    args = parse_args()
    edges = np.linspace(*args.range, args.bins + 1)
    fig, axes = plt.subplots(1, len(args.snapshots), figsize=(4.5 * len(args.snapshots), 3.8), sharey=True, squeeze=False)
    for run in args.runs:
        sim = plane.StratifiedBox(str(run / "strat.in"), dir=str(run))
        nx = "x".join(sim.reader.get("parthenon/mesh", f"nx{axis}") for axis in (1, 2, 3))
        for ax, number in zip(axes[0], args.snapshots):
            path = run / "out" / f"parthenon.prim.{number:05d}.phdf"
            if not path.exists():
                print(f"{run.name}: no snapshot {number}")
                continue
            cold, fields, time, hot_surr = read_snapshot(path, sim, args.t_cold)
            rho = fields["rho"][cold].astype(np.float64)
            ratio = np.log10(rho / hot_surr["rho"])
            hist, _ = np.histogram(ratio, bins=edges, weights=rho)
            hist /= rho.sum() * np.diff(edges)
            mean = np.log10((rho**2).sum() / rho.sum() / hot_surr["rho"])
            line, = ax.step(edges[:-1], hist, where="post", label=f"{run.name} ({nx})")
            ax.axvline(mean, color=line.get_color(), ls=":", lw=1)
            ax.set_title(f"snapshot {number}, t = {time:.0f} Myr")
            print(f"{run.name} #{number} t={time:.1f}: N_cold={cold.sum()}, rho_hot_shell={hot_surr['rho']:.3g}, "
                  f"log <rho>_M/rho_hot={mean:.3f}")
            del cold, fields
    for ax in axes[0]:
        ax.set_xlabel(r"$\log_{10}(\rho / \rho_{\rm hot,shell})$")
        ax.set_yscale("log")
    axes[0, 0].set_ylabel(r"$dM_{\rm cold} / M_{\rm cold}\, / \, d\log_{10}(\rho/\rho_{\rm hot})$")
    axes[0, 0].legend(fontsize=8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
