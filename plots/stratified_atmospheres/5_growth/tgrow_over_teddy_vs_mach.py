#!/usr/bin/env python3
"""t_grow / t_eddy against injection Mach, coloured by the final over initial cold mass.

Runs: every driven run of the fitted-t_grow regime-plane cache, including those excluded from
mach_support_overview.py, plus the other runs in EXTRA_ROOT except names containing EXTRA_SKIP; the extra runs
take M and the injection time from their own .hst and input. Runs not in the overview get a dashed edge. Runs
with M < 1e-3 (undriven, pilots), injection after the last .hst sample or an unreadable .hst are skipped.

t_grow: r50, r500 and r5000 use one value per cloud size, the median of the well-constrained cached fits of that
size (relative error < MAX_FIT_ERROR or hand-set in details_run_overview_plot.json, runs excluded from the overview
left out); every other size (r0.5, r5, r300, r1000) uses t_2 = chi (t_cool r_cl / (M c_s,hot))^1/2
from the run's input (tgrow_vs_mach.growth_timescales). t_eddy = r_cl / (M c_s,hot), M the injection Mach.
With --tcool, the y axis is chi^1/2 (t_cool / t_eddy)^1/2 instead, except r500 runs, which sit at
R500_GRAVITY_FACTOR c_s,hot / (g chi^1/2 t_eddy), with the line 10^(TCOOL_LINE_DEX M), t_cool of the cloud at T_cloud and the cloud density from
the run's input (times its lambda_units_cgs, as in growth_timescales).
With --special, the --tcool y axis against x = M_turb / M_infall = M_r c_s,hot / v_infall, with M_r = M (r_cl/L)^1/3
the Kolmogorov Mach at the cloud scale and v_infall = INFALL_FAST c_s,hot, or INFALL_SLOW c_s,hot when the measured mean
infall velocity <v_infall> of mach_support_overview.py (cached, with its hand-set windows; measured with the same
analyze_run for the extra runs) is below INFALL_THRESHOLD_KMS.
m_final / m_0: cold mass (history column 10) at the last .hst sample over the first positive one at or after
injection; the colour bar is capped at log10(m_final / m_0) = -MASS_CAP_DEX and +MASS_CAP_DEX.
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import LogNorm

import mach_support_regime_plane as plane
from cooling import get_c_s, get_t_cool_cgs
from average_infall_velocity_vs_injection_mach import stored_injection_time
from mass_mdot_by_injection_mach import blob_injection_time, first_index_at_or_after, mach_at_injection, read_hst
from ozmidov_over_L_vs_injection_mach import DARK, DARK_BACKGROUND, LIGHT, MARKERS
from tgrow_vs_mach import DEFAULT_CACHE, DEFAULT_SETTINGS, growth_timescales
import average_infall_velocity_vs_injection_mach as infall_module

# analyze_run only uses the size group as a label; extra runs (r0.5, r100, r1000, ...) have no r10-r5000 folder name.
infall_module.cloud_size_group = lambda run: "other"

FIGURES_DIR = figure_dir(__file__)
MYR = 3.15576e13
CONSTANT_TGROW_SIZES = (50, 500, 5000)  # cloud radius [pc]; r5 uses t_2
MAX_FIT_ERROR = 0.25  # largest tgrow_error / tgrow of a fit used for the constant t_grow
TCOOL_LINE_DEX = -0.8  # --tcool reference line: chi^1/2 (t_cool / t_eddy)^1/2 = 10^(TCOOL_LINE_DEX M)
R500_GRAVITY_FACTOR = 0.6  # --tcool: r500 runs at y = 0.6 c_s,hot / (g chi^1/2 t_eddy)
INFALL_THRESHOLD_KMS = 20.0  # --special: measured <v_infall> below this counts as not falling
INFALL_FAST, INFALL_SLOW = 0.6, 0.01  # --special: assumed v_infall / c_s,hot for falling and non-falling runs
MASS_CAP_DEX = 1.0  # colour bar spans log10(m_final / m_0) = -1 (loss) to +1 (growth)
MARKERS = {0.5: "v", **MARKERS, 300: "p", 1000: "h"}  # cloud radius [pc]
EXTRA_ROOT = Path("/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100")
EXTRA_SKIP = ("adiabatic", "nog", "shutoff")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS)
    parser.add_argument("--special", action="store_true",
                        help="Plot the --tcool y axis against M_r c_s,hot / <v_infall>")
    parser.add_argument("--tcool", action="store_true", help="Plot t_cool / t_eddy instead of t_grow / t_eddy")
    parser.add_argument("--dark", action="store_true", help="Dark background (default output gets _dark)")
    parser.add_argument("-o", "--output", type=Path)
    return parser.parse_args()


def radius_pc(sim):
    return float(f"{sim.r_cloud_inserted * sim.code_length_cgs / 3.0857e18:.1g}")


def final_mass_ratio(item):
    data = read_hst(item["run"])
    if data.ndim != 2 or data[-1, 0] <= item["injection_time_code"]:
        raise ValueError("no .hst samples after injection")
    start = first_index_at_or_after(data[:, 0], item["injection_time_code"])
    initial = data[start:, 10][data[start:, 10] > 1e-20][0]  # read_hst sets zeros to 1e-22
    return float(data[-1, 10] / initial)


def mean_infall_velocity(item, settings):
    """<v_infall> [km/s] as in mach_support_overview.py: the cached mean or the hand-set window; extra runs measured."""
    if item.get("extra"):
        return float(plane.analyze_run(item["run"], plane.INFALL_ARGS)["mean_infall_velocity_kms"])
    window = settings["overrides"].get(item["run"], {}).get("vwin")
    return plane.window_mean_velocity(item, window) if window else float(item["mean_infall_velocity_kms"])


def extra_runs(cached):
    """Runs in EXTRA_ROOT that are not in the cache, with M and the injection time from the run itself."""
    items = []
    for run in sorted(path.parent for path in EXTRA_ROOT.glob("*/*/strat.in")):
        if str(run.resolve()) in cached or any(word in run.name for word in EXTRA_SKIP):
            continue
        try:
            sim = plane.StratifiedBox(str(run / "strat.in"), dir=str(run))
            injection_time = stored_injection_time(str(run))
            if injection_time is None or injection_time < 0.0:
                injection_time, _ = blob_injection_time(str(run), sim)
            data = read_hst(str(run))
            items.append({"run": str(run), "mach": float(mach_at_injection(data, sim, injection_time)),
                          "injection_time_code": injection_time, "r_cloud": radius_pc(sim), "extra": True})
        except Exception as exc:
            print(f"Skipping {'/'.join(run.parts[-2:])}: {type(exc).__name__}: {exc}")
    return items


def main():
    args = parse_args()
    plt.style.use("custom_plot")
    theme = DARK if args.dark else LIGHT
    if args.dark:
        plt.rcParams.update({key: DARK_BACKGROUND for key in ("figure.facecolor", "axes.facecolor", "savefig.facecolor",
                                                              "legend.facecolor")})
        plt.rcParams.update({key: theme["fg"] for key in ("text.color", "axes.labelcolor", "axes.edgecolor",
                                                          "xtick.color", "ytick.color", "grid.color")})
        plt.rcParams["legend.edgecolor"] = "0.4"

    settings = plane.load_settings(args.settings)
    items = pickle.loads(args.cache.read_bytes())
    items += extra_runs({str(Path(item["run"]).resolve()) for item in items})
    items = [item for item in items if item["mach"] > 1e-3]
    for item in items:
        item["r_cl_pc"] = float(item["r_cloud"])
        if item.get("extra"):
            item["good_fit"] = False
            continue
        hand_set = settings["overrides"].get(item["run"], {}).get("tgrow_myr")
        item["tgrow_fit_myr"] = hand_set or item["tgrow_myr"]
        item["good_fit"] = item["run"] not in settings["excluded"] and (
            bool(hand_set) or item["tgrow_error_myr"] < MAX_FIT_ERROR * item["tgrow_myr"])
    constant_tgrow = {}
    for size in CONSTANT_TGROW_SIZES:
        fits = {"/".join(Path(item["run"]).parts[-2:]): item["tgrow_fit_myr"] for item in items
                if item["r_cl_pc"] == size and item["good_fit"]}
        constant_tgrow[size] = float(np.median(list(fits.values())))
        print(f"r_cl = {size} pc: t_grow = {constant_tgrow[size]:.3g} Myr, median of "
              + ", ".join(f"{label} {value:.3g}" for label, value in sorted(fits.items(), key=lambda kv: kv[1])))

    points = []
    for item in items:
        try:
            mass_ratio = final_mass_ratio(item)
        except Exception as exc:
            print(f"Skipping {'/'.join(Path(item['run']).parts[-2:])}: {exc}")
            continue
        sim = plane.StratifiedBox(str(Path(item["run"]) / "strat.in"), dir=item["run"])
        r_cl = sim.r_cloud_inserted * sim.code_length_cgs
        t_eddy = r_cl / (item["mach"] * get_c_s(sim.T_base)) / MYR
        tgrow = constant_tgrow.get(item["r_cl_pc"]) or growth_timescales(item["run"], item["mach"])[1]
        t_gravity = R500_GRAVITY_FACTOR * get_c_s(sim.T_base) / abs(sim.g) / MYR
        t_cool = get_t_cool_cgs(sim.cloud_rho, sim.T_cloud, sim.mbar) * sim._get_lambda_units() / MYR
        special = {}
        if args.special:
            cs_hot = get_c_s(sim.T_base)
            u_cloud = item["mach"] * cs_hot * plane.plane_coordinates(item)["size_ratio"] ** (1.0 / 3.0)  # M_r c_s
            measured = mean_infall_velocity(item, settings)
            falling = measured >= INFALL_THRESHOLD_KMS
            v_infall = (INFALL_FAST if falling else INFALL_SLOW) * cs_hot
            special = {"x_special": u_cloud / v_infall}
            print(f"{'/'.join(Path(item['run']).parts[-2:]):36s} <v_infall> = {measured:.3g} km/s -> "
                  f"v_infall = {INFALL_FAST if falling else INFALL_SLOW:g} c_s,hot, x = {special['x_special']:.3g}")
        points.append({"label": "/".join(Path(item["run"]).parts[-2:]), "mach": item["mach"],
                       "r_cl_pc": item["r_cl_pc"], "tgrow": tgrow, "t_cool": t_cool, "t_gravity": t_gravity, "t_eddy": t_eddy, "chi": float(sim.chi),
                       "mass_ratio": mass_ratio, "extra": bool(item.get("extra")), **special,
                       "excluded": item["run"] in settings["excluded"] or bool(item.get("extra"))})
        point = points[-1]
        print(f"{point['label']:36s} r_cl={point['r_cl_pc']:>6g} pc M={point['mach']:.3g} t_grow={tgrow:.3g} Myr "
              f"t_eddy={t_eddy:.3g} Myr t_grow/t_eddy={tgrow / t_eddy:.3g} t_cool={t_cool:.3g} Myr t_cool/t_eddy={t_cool / t_eddy:.3g} 0.6c_s/g={t_gravity:.3g} Myr m_f/m_0={point['mass_ratio']:.3g}"
              f"{' (new)' if point['extra'] else ' (excluded)' if point['excluded'] else ''}")

    # Diverging around m_f / m_0 = 1: red lost cold gas (dying), blue grew (surviving).
    norm = LogNorm(10.0**-MASS_CAP_DEX, 10.0**MASS_CAP_DEX, clip=True)
    cmap = sns.color_palette("vlag_r", as_cmap=True).copy()

    fig, ax = plt.subplots(figsize=(7, 5.5), constrained_layout=True)
    for point in sorted(points, key=lambda p: p["r_cl_pc"]):
        x = point["mach"]
        if args.special:
            x = point["x_special"]
        if not (args.tcool or args.special):
            y = point["tgrow"] / point["t_eddy"]
        elif point["r_cl_pc"] == 500:
            y = point["t_gravity"] / (np.sqrt(point["chi"]) * point["t_eddy"])
        else:
            y = np.sqrt(point["chi"] * point["t_cool"] / point["t_eddy"])
        ax.scatter(x, y, marker=MARKERS[point["r_cl_pc"]],
                   color=cmap(norm(point["mass_ratio"])), edgecolor=theme["edge"], lw=0.9 if point["excluded"] else 0.6,
                   linestyle="--" if point["excluded"] else "-", s=55, zorder=4)
    name = r"t_{\rm cool}" if args.tcool else r"t_{\rm grow}"
    if args.special:
        ax.axvline(1.0, color=theme["ref"], lw=1, ls=":", label=r"$\mathcal{M}_{\rm turb} = \mathcal{M}_{\rm infall}$")
    elif args.tcool:
        mach_line = np.geomspace(min(p["mach"] for p in points), max(p["mach"] for p in points), 50)
        ax.plot(mach_line, 10.0**(TCOOL_LINE_DEX * mach_line), color=theme["fg"], lw=1, ls="-.",
                label=rf"$10^{{{TCOOL_LINE_DEX:g}\,\mathcal{{M}}}}$")
    else:
        ax.axhline(1.0, color=theme["ref"], lw=1, ls="--", label=rf"${name} = t_{{\rm eddy}}$")
    for radius in sorted({p["r_cl_pc"] for p in points}):
        ax.scatter([], [], marker=MARKERS[radius], facecolor="none", edgecolor=theme["fg"],
                   label=rf"$r_{{\rm cl}} = {radius:g}$ pc")
    ax.scatter([], [], marker="o", facecolor="none", edgecolor=theme["fg"], linestyle="--",
               label="not in overview")
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, extend="both", extendfrac=0.05,
                            label=r"$m_{\rm final} / m_0$")
    colorbar.set_ticks([0.1, 1.0, 10.0])
    colorbar.set_ticklabels([r"$\leq 0.1$", "1", r"$\geq 10$"])
    colorbar.ax.minorticks_off()
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\mathcal{M}_{\rm turb} / \mathcal{M}_{\rm infall} = \mathcal{M}_r c_{s,\rm hot} / v_{\rm infall}$"
                  if args.special else r"$\mathcal{M}$")
    t_eddy_label = r"$t_{\rm eddy} = r_{\rm cl} / (\mathcal{M} c_{s,\rm hot})$"
    if args.tcool or args.special:
        ax.set_ylabel(r"$\chi^{1/2} (t_{\rm cool} / t_{\rm eddy})^{1/2}$"
                      "\n" r"[r500: $0.6\,c_{s,\rm hot} / (g\,\chi^{1/2} t_{\rm eddy})$]")
    else:
        ax.set_ylabel(rf"${name} / t_{{\rm eddy}}$, " + t_eddy_label)
    ax.grid(alpha=0.22, which="both")
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    stem = ("tcool_over_teddy_vs_turb_over_infall" if args.special else
            "tcool_over_teddy_vs_mach" if args.tcool else Path(__file__).stem)
    output = args.output or FIGURES_DIR / f"{stem}{'_dark' if args.dark else ''}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    print(f"Saved to: {output}")
    plt.close(fig)


if __name__ == "__main__":
    main()
