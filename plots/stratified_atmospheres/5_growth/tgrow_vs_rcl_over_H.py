"""Measured cloud growth time against r_cl / H, with the two analytic estimates for each run.

  turbulent mixing t_1 = chi (t_cool r_cl / (M c_s,hot))^(1/2)
  gravity-limited  t_2 = sqrt(alpha H / g)   (alpha = (2/5)^2 gives (2/5) c_s,hot / g)
t_1 is evaluated for every run with its own cloud cooling time at the injection height (scaled by
its lambda_units_cgs), r_cl, chi and measured injection Mach number, and drawn as a cross joined to
the measured point. Undriven runs (M = 0) have no finite t_1. t_2 is drawn for each H present.
Runs not in the cache yet (--estimate-runs, e.g. still running) are fitted the same way on the data
so far and drawn as stars, with their t_1.

Measured t_grow, exclusions and hand-set windows are taken as in tgrow_vs_mach.py; points and
crosses are coloured by the measured injection Mach number.
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import contextlib
import io
from pathlib import Path

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

from cooling import get_c_s, get_t_cool_cgs
import mach_support_regime_plane as plane
from flow_props import blob_injection_time, measured_injection_mach
from tgrow_vs_height import DEFAULT_REFERENCE, PLOTS_DIR, load_box, load_rows
from tgrow_vs_mach import DEFAULT_CACHE, DEFAULT_SETTINGS

GRAVITY_STYLES = ("--", "-.", ":", (0, (5, 1, 1, 1, 1, 1)), (0, (8, 3)))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS,
                        help="Exclusions and t_grow fit windows exported from the .html page")
    parser.add_argument("--alpha", type=float, default=(2 / 5)**2)
    parser.add_argument("--tmax", type=float, default=1e4, help="Points above this t_grow [Myr] are not drawn")
    parser.add_argument("--H-kpc", type=float, default=None,
                        help="Only plot runs whose scale height is within 5%% of this value [kpc]")
    parser.add_argument("--t1-anchor", type=float, nargs=2, default=None, metavar=("T1_MYR", "RCL_OVER_H"),
                        help="Draw t_1 proportional to (r_cl/H)^(1/2) (fixed t_cool, M, H) through this point")
    parser.add_argument("--estimate-runs", type=Path, nargs="*", default=[],
                        help="Runs not in the cache yet (still running): fitted on the data so far, drawn as stars")
    parser.add_argument("--output", type=Path, default=figure_dir(__file__, "tgrow_fit") / "tgrow_vs_rcl_over_H.png")
    return parser.parse_args()


def estimate_row(run, H_kpc_filter, args_alpha):
    """r_cl/H and t_1 of a run that has no fitted t_grow, with M measured at injection as in
    mach_support_regime_plane.py (or the driving target if the run has not reached injection)."""
    box = load_box(run)
    H_kpc = box.H / u.kpc.to("cm")
    name = "/".join(Path(run).parts[-2:])
    if H_kpc_filter is not None and abs(H_kpc / H_kpc_filter - 1) >= 0.05:
        print(f"{name}: H = {H_kpc:.3g} kpc, not plotted")
        return None
    injection_time, _ = blob_injection_time(str(run), box)
    history = np.atleast_2d(np.loadtxt(Path(run) / "out" / "parthenon.out1.hst"))
    if history[-1, 0] >= injection_time:
        mach, mach_source = measured_injection_mach(str(run), box, injection_time), "measured"
    else:
        mach, mach_source = box.mach, "Mach_drive target"
    r_cl = box.r_cloud_inserted * box.code_length_cgs
    t_cool = get_t_cool_cgs(box.cloud_rho, box.T_cloud, box.mbar) * box._get_lambda_units()
    t1 = (box.chi * np.sqrt(t_cool * r_cl / (mach * get_c_s(box.T_base))) / u.Myr.to("s")
          if mach >= 1e-3 else np.nan)
    # Provisional t_grow: the cache's fit (mach_support_regime_plane.py) on the history so far.
    with contextlib.redirect_stdout(io.StringIO()):
        infall = plane.analyze_run(str(run), plane.INFALL_ARGS)
    fitted = np.isfinite(infall["tgrow_fit_myr"])
    tgrow = infall["tgrow_myr"] if fitted else np.nan
    error = infall["tgrow_error_myr"] if fitted else np.nan
    print(f"{name} (still running): M = {mach:.3f} ({mach_source}), H = {H_kpc:.3g} kpc, "
          f"t_cool = {t_cool / u.Myr.to('s'):.3g} Myr, t_1 = {t1:.3g} Myr, "
          f"t_2 = {np.sqrt(args_alpha * box.H / box.g) / u.Myr.to('s'):.3g} Myr, "
          f"provisional t_grow = {tgrow:.3g} +/- {error:.2g} Myr ({infall['tgrow_method']}, "
          f"data to {(history[-1, 0] - injection_time) * box.code_time_cgs / u.Myr.to('s'):.3g} Myr after injection)")
    return {"name": name, "mach": mach, "x": r_cl / box.H, "t1": t1, "tgrow": tgrow, "error": error}


def main():
    args = parse_args()
    plt.style.use("custom_plot")
    # load_rows needs a reference atmosphere for z_eff, which is not used here.
    rows = load_rows(args, load_box(DEFAULT_REFERENCE))
    if args.H_kpc is not None:
        rows = [row for row in rows if abs(row["H_kpc"] / args.H_kpc - 1) < 0.05]
        print(f"Keeping {len(rows)} runs with H within 5% of {args.H_kpc:g} kpc")
    for row in rows:
        row["x"] = row["r_cl_pc"] * u.pc.to("cm") / (row["H_kpc"] * u.kpc.to("cm"))
        # T_base = 1e6 K and chi = 100 in every run.
        row["t1"] = (100.0 * np.sqrt(row["t_cool_eff"] * row["r_cl_pc"] * u.pc.to("cm") / (row["mach"] * get_c_s(1e6)))
                     / u.Myr.to("s")) if row["mach"] >= 1e-3 else np.nan
        print(f"{row['name']}: t_cool = {row['t_cool_eff'] / u.Myr.to('s'):.3g} Myr, t_1 = {row['t1']:.3g} Myr, "
              f"t_2 = {row['tgrow_gravity']:.3g} Myr, measured = {row['tgrow']:.3g} Myr")

    estimates = [row for row in (estimate_row(run, args.H_kpc, args.alpha) for run in args.estimate_runs) if row is not None]

    fig, ax = plt.subplots(figsize=(10, 6.5), constrained_layout=True)
    cmap = plt.get_cmap("plasma")
    norm = plt.Normalize(0.0, max(row["mach"] for row in rows + estimates))
    x_values = np.array([row["x"] for row in rows + estimates])

    for style, H_kpc in zip(GRAVITY_STYLES, sorted({round(row["H_kpc"], 2) for row in rows})):
        tgrow_gravity = next(row["tgrow_gravity"] for row in rows if round(row["H_kpc"], 2) == H_kpc)
        ax.axhline(tgrow_gravity, color="0.3", linestyle=style, lw=1.5,
                   label=rf"$t_2=(\alpha H/g)^{{1/2}}$, $H={H_kpc:.3g}$ kpc")
    if args.t1_anchor is not None:
        t1_anchor, x_anchor = args.t1_anchor
        x_grid = np.logspace(np.log10(0.5 * x_values.min()), np.log10(2.0 * x_values.max()), 200)
        ax.plot(x_grid, t1_anchor * np.sqrt(x_grid / x_anchor), color="C0", lw=1.8,
                label=rf"$t_1\propto(r_{{\rm cl}}/H)^{{1/2}}$, ${t1_anchor:g}$ Myr at $r_{{\rm cl}}/H={x_anchor:g}$")
        ax.plot(x_anchor, t1_anchor, "o", color="C0", ms=5)
        for H_kpc in sorted({round(row["H_kpc"], 2) for row in rows}):
            tgrow_gravity = next(row["tgrow_gravity"] for row in rows if round(row["H_kpc"], 2) == H_kpc)
            print(f"Anchored t_1 reaches t_2 = {tgrow_gravity:.3g} Myr (H = {H_kpc:g} kpc) at "
                  f"r_cl/H = {x_anchor * (tgrow_gravity / t1_anchor)**2:.3g}")
    ax.scatter([], [], marker="x", color="0.4", s=50,
               label=r"$t_1=\chi(t_{\rm cool}r_{\rm cl}/\mathcal{M}c_{s,\rm hot})^{1/2}$ of each run")

    for row in rows:
        colour = cmap(norm(row["mach"]))
        if np.isfinite(row["t1"]):
            ax.plot([row["x"], row["x"]], [row["t1"], row["tgrow"]], color=colour, lw=0.7, alpha=0.5, zorder=1)
            ax.scatter(row["x"], row["t1"], marker="x", s=50, color=colour, zorder=3)
        # Same conventions as tgrow_vs_mach.py: open = unconstrained fit, hatched = hand-set window.
        constrained = row["manual"] or (np.isfinite(row["error"]) and row["error"] < row["tgrow"])
        if constrained and not row["manual"]:
            ax.errorbar(row["x"], row["tgrow"], yerr=row["error"],
                        fmt="none", ecolor=colour, elinewidth=1.2, capsize=3, zorder=2)
        ax.scatter(row["x"], row["tgrow"], marker="o", s=70, zorder=3,
                   facecolors=colour if constrained else "white",
                   edgecolors="black" if constrained else colour, linewidths=0.7 if constrained else 2.0,
                   hatch="////" if row["manual"] else None)
        ax.annotate(row["name"], (row["x"], row["tgrow"]), xytext=(5, 3), textcoords="offset points", fontsize=6.5)

    if estimates:
        ax.scatter([], [], marker="*", color="0.4", edgecolors="black", s=160, linewidths=0.6,
                   label=r"running: provisional fitted $t_{\rm grow}$ (data so far)")
    for row in estimates:
        # Offset slightly in x so running runs do not hide finished runs at the same r_cl/H.
        x = row["x"] * 1.12
        colour = cmap(norm(row["mach"]))
        if np.isfinite(row["t1"]):
            ax.scatter(x, row["t1"], marker="x", s=50, color=colour, zorder=3)
        if not np.isfinite(row["tgrow"]):
            print(f"{row['name']}: no exponential growth to fit yet, only t_1 drawn")
            continue
        if np.isfinite(row["t1"]):
            ax.plot([x, x], [row["t1"], row["tgrow"]], color=colour, lw=0.7, alpha=0.5, ls="--", zorder=1)
        ax.errorbar(x, row["tgrow"], yerr=row["error"], fmt="none", ecolor=colour, elinewidth=1.2, capsize=3, zorder=2)
        ax.scatter(x, row["tgrow"], marker="*", s=160, zorder=4, color=colour, edgecolors="black", linewidths=0.6)
        ax.annotate(row["name"], (x, row["tgrow"]), xytext=(6, -3), textcoords="offset points", fontsize=6.5,
                    color="0.35")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.5 * x_values.min(), 2.0 * x_values.max())
    ax.set_xlabel(r"$r_{\rm cl}/H$")
    ax.set_ylabel(r"$t_{\rm grow}$ [Myr]")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="upper left")
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.01)
    colorbar.set_label(r"measured $\mathcal{M}$ at injection")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
