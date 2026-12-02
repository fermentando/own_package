"""<v_infall> versus injection Mach number, with the runs and details of mach_support_overview.py.

Runs, exclusions, <v_infall> windows and t_grow come from mach_support_overview.overview_rows (the
settings exported from the mach_support_regime_plane.py .html page), and cloud sizes are binned and
marked by r_cl/H as in that plot (H = --h-factor * H_formula); only runs with the standard g are kept.
Error bars are the standard deviation of v_infall over the same window as the mean. Open markers: v_terminal = g t_grow. Dashed lines:
linear fits of <v_infall> against M for each size bin; dotted lines: mean g t_grow of each size bin.
"""
from pathlib import Path
from figure_paths import figure_dir, step_figure_dir  # noqa: E402

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.lines import Line2D

import mach_support_overview as overview
import mach_support_regime_plane as plane

DEFAULT_OUTPUT = figure_dir(__file__) / "average_infall_velocity_vs_mach_overview.png"
SIZE_COLOURS = [sns.color_palette("deep")[index] for index in (0, 1, 2)]  # by size bin, smallest first
# Largest clouds (r_cl/H ~ 0.1) are kept only for g t_grow inside this range [km/s].
LARGE_G_TGROW_RANGE = (80.0, 130.0)
# Only runs with the standard gravity of the r50 / r500 families (L_drive scan and Sigma runs differ).
STANDARD_G = 1.095e-8  # cm s^-2


def window_std_velocity(item, window):
    """Standard deviation of v_y over t = window[0]..window[1] Myr after injection (cf. plane.window_mean_velocity)."""
    time = np.asarray(item["time_tgrow"]) * item["tgrow_myr"]
    velocity = np.asarray(item["infall_velocity_kms"])
    tolerance = 1e-9 * max(1.0, abs(window[1]))
    selected = (time >= window[0] - tolerance) & (time <= window[1] + tolerance) & np.isfinite(velocity)
    return float(np.std(velocity[selected], ddof=1))


def errors(rows, args):
    """Per row: std of v_infall over its averaging window (the settings' vwin, else analyze_run's window),
    and the g t_grow error from the fit's half-range t_grow error, as in tgrow_vs_mach.py: NaN for a
    hand-set t_grow or a fit whose half-range estimates differ by more than t_grow."""
    settings = plane.load_settings(args.settings)
    items = {item["run"]: item for item in plane.load_or_measure(args.paths, args.cache, recompute=False)}
    velocity, g_tgrow = [], []
    for row in rows:
        item = items[row["run"]]
        override = settings["overrides"].get(row["run"], {})
        window = override.get("vwin")
        velocity.append(window_std_velocity(item, window) if window else float(item["std_infall_velocity_kms"]))
        tgrow_error = np.nan if override.get("tgrow_myr") else float(item.get("tgrow_error_myr", np.nan))
        g_tgrow.append(row["g_tgrow"] * tgrow_error / float(item["tgrow_myr"])
                       if tgrow_error < float(item["tgrow_myr"]) else np.nan)
    return np.array(velocity), np.array(g_tgrow)


def main():
    overview.DEFAULT_OUTPUT = DEFAULT_OUTPUT  # same options as the overview, own default output
    args = overview.parse_args()
    plt.style.use("custom_plot")
    rows = overview.overview_rows(args)
    rows = [row for row in rows if overview.size_bin(row["r_over_H"]) != 0]  # no r_cl/H ~ 1e-3 (r10) runs
    for row in rows:
        if not np.isclose(row["g"], STANDARD_G, rtol=1e-2, atol=0.0):
            print(f"{row['label']}: g = {row['g']:.3g} cm/s^2 is not the standard {STANDARD_G:g}, not plotted")
    rows = [row for row in rows if np.isclose(row["g"], STANDARD_G, rtol=1e-2, atol=0.0)]
    largest = len(overview.SIZE_MARKERS) - 1
    for row in rows:
        if overview.size_bin(row["r_over_H"]) == largest and not (
                LARGE_G_TGROW_RANGE[0] <= row["g_tgrow"] <= LARGE_G_TGROW_RANGE[1]):
            print(f"{row['label']}: g t_grow = {row['g_tgrow']:.3g} km/s outside {LARGE_G_TGROW_RANGE}, not plotted")
    rows = [row for row in rows if overview.size_bin(row["r_over_H"]) != largest
            or LARGE_G_TGROW_RANGE[0] <= row["g_tgrow"] <= LARGE_G_TGROW_RANGE[1]]

    mach = np.array([row["mach"] for row in rows])
    velocity = np.array([row["velocity"] for row in rows])
    error, g_tgrow_error = errors(rows, args)
    g_tgrow = np.array([row["g_tgrow"] for row in rows])
    bins = np.array([overview.size_bin(row["r_over_H"]) for row in rows])
    r_over_h = np.array([row["r_over_H"] for row in rows])
    for row, value, g_value in zip(rows, error, g_tgrow_error):
        print(f"{row['label']}: <v>={row['velocity']:.3g} +/- {value:.3g} km/s, "
              f"g t_grow={row['g_tgrow']:.3g} +/- {g_value:.2g} km/s, r_cl/H={row['r_over_H']:.3g}")

    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    handles, labels = [], []
    for index, (marker, colour) in enumerate(zip(overview.SIZE_MARKERS, SIZE_COLOURS)):
        selected = bins == index
        if not np.any(selected):
            continue
        ax.errorbar(mach[selected], velocity[selected], yerr=error[selected], marker=marker, ls="none",
                    capsize=3, elinewidth=1.2, ms=7, color=colour, mec="black", mew=0.6, zorder=3)
        ax.errorbar(mach[selected], g_tgrow[selected], yerr=g_tgrow_error[selected], fmt="none", ecolor=colour,
                    elinewidth=1.0, capsize=2, alpha=0.6, zorder=2)
        ax.scatter(mach[selected], g_tgrow[selected], marker=marker, s=45, facecolors="white", edgecolors=colour,
                   linewidths=1.4, zorder=3)
        if np.count_nonzero(selected) >= 2 and not np.allclose(mach[selected], mach[selected][0]):
            slope, intercept = np.polyfit(mach[selected], velocity[selected], 1)
            fit_mach = np.linspace(mach[selected].min(), mach[selected].max(), 100)
            ax.plot(fit_mach, slope * fit_mach + intercept, color=colour, ls="--", lw=2, zorder=2)
            level = float(np.mean(g_tgrow[selected]))  # flat fit: least-squares constant
            ax.plot(fit_mach, np.full_like(fit_mach, level), color=colour, ls=":", lw=2, zorder=2)
            print(f"size bin {index}: g t_grow = {level:.3g} km/s")
        centre = float(np.exp(np.mean(np.log(r_over_h[selected]))))
        handles.append(Line2D([], [], color=colour, marker=marker, ls="--", ms=7, mec="black", mew=0.6))
        labels.append(rf"$r_{{\rm cl}}/H \sim$ {overview.power_of_ten(centre)}")
    handles.append(Line2D([], [], marker="o", ls=":", color="0.3", mfc="none", mec="0.3", ms=7, mew=1.4))
    labels.append(r"$v_{\rm terminal} = g\,t_{\rm grow}$")

    ax.axhline(0.0, color="0.3", lw=0.8, alpha=0.6, zorder=1)
    # y-range from the measured velocities; g t_grow of non-growing runs (t_grow ~ 1e12 Myr) lies far above
    finite = np.isfinite(g_tgrow_error)
    shown = np.concatenate([velocity - error, velocity + error, g_tgrow,
                            g_tgrow[finite] - g_tgrow_error[finite], g_tgrow[finite] + g_tgrow_error[finite]])
    margin = 0.05 * np.ptp(shown)
    ax.set_ylim(shown.min() - margin, shown.max() + margin)
    ax.set_xlabel(r"$\mathcal{M}_{\rm inj}$")
    ax.set_ylabel(r"$\langle v_{\rm infall}\rangle$ [km s$^{-1}$]")
    ax.grid(False)
    ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=12)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
