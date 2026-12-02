"""Measured and analytic cloud growth times against effective height z_eff / H.

Each run's cooling is rescaled by lambda_units_cgs (t_cool -> lambda_units t_cool), which is the
same as lowering the density by lambda_units. A run injected at z in its own atmosphere is
therefore placed at the effective height z_eff of a reference atmosphere (default: the r10
runs', H = 6.92 kpc) where rho_ref(z_eff) = rho_run(z) / lambda_units. Below z = 0 the
profile is continued as rho_0 exp(-z/H), so strongly boosted cooling gives z_eff < 0.

Analytic lines, drawn with unscaled cooling (lambda_units = 1) in the reference atmosphere:
  turbulent mixing t_grow = chi (t_cool r_cl / (M c_s,hot))^(1/2), one line per Mach number,
                   with t_cool the cloud cooling time at n_cl = chi n_ref(z)
  gravity-limited  t_grow = sqrt(alpha H / g) (alpha = (2/5)^2 gives (2/5) c_s,hot / g),
                   one line for each H present among the runs of a panel
One panel per cloud radius, since the turbulent line depends on r_cl.

Points and lines are divided by sqrt(alpha H / g), so the gravity-limited expectation is 1.
Measured t_grow, exclusions and hand-set windows are taken as in tgrow_vs_mach.py; points
are coloured by the measured injection Mach number. Run parameters come from each run's
strat.in, read from a temporary copy because StratifiedBox rewrites the file it loads.
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import pickle
import shutil
import tempfile
from pathlib import Path

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

import mach_support_regime_plane as plane
from cooling import get_c_s, get_t_cool_cgs
from stratified_box import StratifiedBox
from tgrow_vs_mach import DEFAULT_CACHE, DEFAULT_SETTINGS

PLOTS_DIR = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = Path("/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100/m0.32/r10_k4")
LINE_MACHS = (0.1, 0.3, 0.5, 1.0, 1.5)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS,
                        help="Exclusions and t_grow fit windows exported from the .html page")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE,
                        help="Run whose atmosphere (rho_0, H, a) defines z_eff and the analytic lines")
    parser.add_argument("--alpha", type=float, default=(2 / 5)**2)
    parser.add_argument("--zmin", type=float, default=-4.0, help="Lowest z_eff / H")
    parser.add_argument("--zmax", type=float, default=12.0, help="Highest z_eff / H")
    parser.add_argument("--tmax", type=float, default=1e4, help="Points above this t_grow [Myr] are not drawn")
    parser.add_argument("--output", type=Path, default=figure_dir(__file__, "tgrow_fit") / "tgrow_vs_height.png")
    return parser.parse_args()


def load_box(run):
    with tempfile.TemporaryDirectory() as tmp:
        input_copy = Path(tmp) / "strat.in"
        shutil.copy(Path(run) / "strat.in", input_copy)
        return StratifiedBox(str(input_copy), dir=str(run))


def log_density_drop(z_over_H, a):
    """-ln(rho / rho_0) of the hot profile; continued as z / H below z = 0."""
    z = np.asarray(z_over_H, dtype=float)
    return np.where(z > 0, a * (np.sqrt(1 + (np.abs(z) / a)**2) - 1), z)


def height_from_density_drop(drop, a):
    """Inverse of log_density_drop."""
    drop = np.asarray(drop, dtype=float)
    return np.where(drop > 0, a * np.sqrt((np.abs(drop) / a + 1)**2 - 1), drop)


def effective_height(box, ref):
    rho_eff = box.env_rho / box._get_lambda_units()
    return float(height_from_density_drop(np.log(ref.rho_base / rho_eff), ref.a_over_H))


def turbulent_tgrow_myr(ref, z_over_H, r_cl_cgs, mach):
    rho_hot = ref.rho_base * np.exp(-log_density_drop(z_over_H, ref.a_over_H))
    t_cool = get_t_cool_cgs(ref.chi * rho_hot, ref.T_cloud, ref.mbar)
    return ref.chi * np.sqrt(t_cool * r_cl_cgs / (mach * get_c_s(ref.T_base))) / u.Myr.to("s")


def load_rows(args, ref):
    with args.cache.open("rb") as handle:
        results = pickle.load(handle)
    settings = plane.load_settings(args.settings)
    rows = []
    for item in results:
        name = "/".join(Path(item["run"]).parts[-2:])
        if item["run"] in settings["excluded"]:
            continue
        override = settings["overrides"].get(item["run"], {})
        manual = bool(override.get("tgrow_myr"))
        if not manual and not np.isfinite(item.get("tgrow_fit_myr", item["tgrow_myr"])):
            continue
        tgrow = float(override["tgrow_myr"]) if manual else float(item["tgrow_myr"])
        box = load_box(item["run"])
        row = {
            "name": name, "mach": float(item["mach"]), "manual": manual, "tgrow": tgrow,
            "error": np.nan if manual else float(item.get("tgrow_error_myr", np.nan)),
            "r_cl_pc": round(box.r_cloud_inserted * box.code_length_cgs / u.pc.to("cm")),
            "H_kpc": box.H / u.kpc.to("cm"), "lambda_units": box._get_lambda_units(),
            "z_over_H": box.y_centre * box.code_length_cgs / box.H,
            "z_eff": effective_height(box, ref),
            "n_eff": box.env_rho / box.mbar / box._get_lambda_units(),
            "t_cool_eff": get_t_cool_cgs(box.cloud_rho, box.T_cloud, box.mbar) * box._get_lambda_units(),
            "tgrow_gravity": np.sqrt(args.alpha * box.H / box.g) / u.Myr.to("s"),
        }
        print(f"{name}: M = {row['mach']:.3f}, r_cl = {row['r_cl_pc']} pc, H = {row['H_kpc']:.3g} kpc, "
              f"lambda_units = {row['lambda_units']:.3g}, z/H = {row['z_over_H']:.3g} -> z_eff/H = {row['z_eff']:.3g}, "
              f"t_grow = {tgrow:.3g} Myr" + ("" if tgrow <= args.tmax else " (off scale, not drawn)"))
        if tgrow <= args.tmax:
            rows.append(row)
    return rows


def main():
    args = parse_args()
    plt.style.use("custom_plot")
    ref = load_box(args.reference)
    rows = load_rows(args, ref)

    radii = sorted({row["r_cl_pc"] for row in rows})
    ncols = 2 if len(radii) > 1 else 1
    nrows = int(np.ceil(len(radii) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 5 * nrows), sharex=True, sharey=True,
                             constrained_layout=True, squeeze=False)
    cmap = plt.get_cmap("plasma")
    norm = plt.Normalize(0.0, max(max(LINE_MACHS), max(row["mach"] for row in rows)))
    z_grid = np.linspace(args.zmin, args.zmax, 400)

    for ax, r_cl_pc in zip(axes.flat, radii):
        panel = [row for row in rows if row["r_cl_pc"] == r_cl_pc]
        # Points are normalised by their own run's sqrt(alpha H / g); the turbulent lines (which do not
        # depend on H at fixed z_eff) by that of the H most runs in the panel share.
        H_values = [round(row["H_kpc"], 2) for row in panel]
        H_line = max(set(H_values), key=H_values.count)
        tgrow_gravity_line = next(row["tgrow_gravity"] for row in panel if round(row["H_kpc"], 2) == H_line)
        for mach in LINE_MACHS:
            ax.plot(z_grid, turbulent_tgrow_myr(ref, z_grid, r_cl_pc * u.pc.to("cm"), mach) / tgrow_gravity_line,
                    color=cmap(norm(mach)), lw=1.8)
        ax.axhline(1.0, color="0.3", linestyle="--", lw=1.5, label=r"$(\alpha H/g)^{1/2}$")
        ax.plot([], [], color="0.5", lw=1.8, label=rf"lines normalised with $H={H_line:.3g}$ kpc")
        for row in panel:
            colour = cmap(norm(row["mach"]))
            y, yerr = row["tgrow"] / row["tgrow_gravity"], row["error"] / row["tgrow_gravity"]
            # Same conventions as tgrow_vs_mach.py: open = unconstrained fit, hatched = hand-set window.
            constrained = row["manual"] or (np.isfinite(row["error"]) and row["error"] < row["tgrow"])
            if constrained and not row["manual"]:
                ax.errorbar(row["z_eff"], y, yerr=yerr,
                            fmt="none", ecolor=colour, elinewidth=1.2, capsize=3, zorder=2)
            ax.scatter(row["z_eff"], y, marker="o", s=70, zorder=3,
                       facecolors=colour if constrained else "white",
                       edgecolors="black" if constrained else colour, linewidths=0.7 if constrained else 2.0,
                       hatch="////" if row["manual"] else None)
            ax.annotate(row["name"], (row["z_eff"], y), xytext=(5, 3),
                        textcoords="offset points", fontsize=6.5)
        ax.set_title(rf"$r_{{\rm cl}}={r_cl_pc:g}$ pc", fontsize=12)
        ax.set_yscale("log")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8, loc="upper left")
    for ax in axes.flat[len(radii):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(rf"$z_{{\rm eff}}/H$  (reference $H={ref.H / u.kpc.to('cm'):.3g}$ kpc)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$t_{\rm grow}\,/\,(\alpha H/g)^{1/2}$")
    ax.set_xlim(args.zmin, args.zmax)
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, pad=0.01)
    colorbar.set_label(r"$\mathcal{M}$ (lines: $\chi(t_{\rm cool}r_{\rm cl}/\mathcal{M}c_{s,\rm hot})^{1/2}$; points: measured at injection)")
    for mach in LINE_MACHS:
        colorbar.ax.axhline(mach, color="black", lw=0.8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
