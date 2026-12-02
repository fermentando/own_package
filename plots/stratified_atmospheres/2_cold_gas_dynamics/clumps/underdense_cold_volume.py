"""Volume of underdense cold gas, over the injected cloud volume 4/3 pi r_cl^3, at the same multiple of t_grow for
several runs (by default the M ~ 0.5 runs with r_cl = 5, 50 and 500 pc).

The snapshot is picked as in tgrow_vs_mach.cold_area_at: the one closest to --tgrow-multiple t_grow after the fit start
(r500 / r5000 clouds) or after injection, with t_grow and the fit start from the fitted-t_grow cache and the hand-set
fits of the settings file. Cold gas is T < sqrt(T_cloud T_hot) and chi = rho / rho_hot,shell, with rho_hot,shell the mean
density of the hot gas within SHELL_CELLS cells of the cold gas (as in overdensity_hist.py).
Left: cold volume with chi below a threshold against the threshold; right: total and underdense (chi < --chi-max,
by default the initial chi = 100) cold volume.
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from track_clumps_tgrow import plane, read_snapshot, run_entry, tv  # noqa: E402

BASE = "/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100"
DEFAULT_RUNS = [f"{BASE}/m0.5/r10", f"{BASE}/m0.6/r10", f"{BASE}/m0.7/r50", f"{BASE}/m0.5/r500"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*", default=DEFAULT_RUNS)
    parser.add_argument("--tgrow-multiple", type=float, default=3.0)
    parser.add_argument("--chi-max", type=float, default=100.0, help="Cold gas with chi below this counts as underdense")
    parser.add_argument("--cache", type=Path, default=tv.DEFAULT_CACHE)
    parser.add_argument("--settings", type=Path, default=tv.DEFAULT_SETTINGS)
    parser.add_argument("--output", type=Path, default=figure_dir(__file__, "tgrow_fit") / "underdense_cold_volume_m0.5.png")
    return parser.parse_args()


def measure(run, args):
    item, tgrow, origin = run_entry(run, args.cache, args.settings)
    sim = plane.StratifiedBox(str(Path(run) / "strat.in"), dir=str(run))
    myr_per_code = sim.code_time_cgs / 3.15576e13
    injection = item["injection_time_code"]
    target = injection + (origin + args.tgrow_multiple * tgrow) / myr_per_code
    snapshots = [s for s in tv.primitive_snapshots(run) if s[2] >= injection - 1e-6 * max(1.0, abs(injection))]
    number, path, time = min(snapshots, key=lambda s: abs(s[2] - target))
    cold, fields, _, hot_surr = read_snapshot(path, sim, None)
    chi = np.sort(fields["rho"][cold].astype(np.float64)) / hot_surr["rho"]
    mesh = lambda key: float(sim.reader.get("parthenon/mesh", key))
    cell = np.prod([(mesh(f"x{a}max") - mesh(f"x{a}min")) / mesh(f"nx{a}") for a in (1, 2, 3)])
    v_cloud = 4.0 / 3.0 * np.pi * sim.r_cloud_inserted**3
    return {"name": "/".join(Path(run).parts[-2:]), "mach": float(item["mach"]), "r_cl": sim.r_cloud_inserted,
            "snapshot": number, "t_grow": tgrow, "n_tgrow": ((time - injection) * myr_per_code - origin) / tgrow,
            "chi": chi, "cell_over_cloud": cell / v_cloud, "excluded": run in plane.load_settings(args.settings)["excluded"]}


def main():
    args = parse_args()
    results = [measure(run, args) for run in args.runs]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.3, 1]}, constrained_layout=True)
    colours = plt.get_cmap("viridis")(np.linspace(0.0, 0.85, len(results)))
    for r, colour in zip(results, colours):
        label = (f"{r['name']} (M = {r['mach']:.2f}, $r_{{\\rm cl}}$ = {r['r_cl']:g} pc; snapshot {r['snapshot']}, "
                 f"{r['n_tgrow']:.2f} $t_{{\\rm grow}}$)" + (" [excluded on page]" if r["excluded"] else ""))
        volume = np.arange(1, r["chi"].size + 1) * r["cell_over_cloud"]
        a.step(r["chi"], volume, where="post", color=colour, lw=1.6, label=label)
        under = np.searchsorted(r["chi"], args.chi_max) * r["cell_over_cloud"]
        r.update(total=r["chi"].size * r["cell_over_cloud"], under=under)
        print(f"{r['name']:12s} M={r['mach']:.2f} r_cl={r['r_cl']:g} snapshot {r['snapshot']} ({r['n_tgrow']:.2f} t_grow): "
              f"V_cold/V_cl={r['total']:.3g}, V(chi<{args.chi_max:g})/V_cl={under:.3g} ({under / r['total']:.1%} of cold volume), "
              f"V(chi<1)/V_cl={np.searchsorted(r['chi'], 1.0) * r['cell_over_cloud']:.3g}")
    a.axvline(args.chi_max, color="k", ls="--", lw=1, label=rf"$\chi = {args.chi_max:g}$ (underdense below)")
    a.axvline(1.0, color="0.5", ls=":", lw=1, label=r"$\chi = 1$")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel(r"$\chi = \rho_{\rm cell}/\bar\rho_{\rm hot,shell}$")
    a.set_ylabel(r"cold volume with $\rho/\bar\rho_{\rm hot,shell} < \chi$, over $\frac{4}{3}\pi r_{\rm cl}^3$")
    a.legend(fontsize=7.5, loc="upper left")
    a.grid(alpha=0.3, which="both")
    x = np.arange(len(results))
    b.bar(x - 0.2, [r["total"] for r in results], 0.4, color=colours, alpha=0.45, edgecolor="k", label="all cold gas")
    bars = b.bar(x + 0.2, [max(r["under"], 1e-30) for r in results], 0.4, color=colours, edgecolor="k", hatch="//",
                 label=rf"underdense cold gas ($\chi < {args.chi_max:g}$)")
    for bar, r in zip(bars, results):
        b.annotate(f"{r['under'] / r['total']:.1%}", (bar.get_x() + bar.get_width() / 2, max(r["under"], 1e-3)),
                   xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    b.set_xticks(x, [f"{r['name']}\n$r_{{\\rm cl}}$={r['r_cl']:g} pc" for r in results], fontsize=8)
    b.set_yscale("log"); b.set_ylabel(r"$V / \frac{4}{3}\pi r_{\rm cl}^3$")
    b.set_title(f"at {args.tgrow_multiple:g} $t_{{\\rm grow}}$ (labels: share of the cold volume with $\\chi < {args.chi_max:g}$)", fontsize=10)
    b.legend(fontsize=8, loc="upper left"); b.grid(alpha=0.3, axis="y", which="both")
    fig.savefig(args.output, dpi=200)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
