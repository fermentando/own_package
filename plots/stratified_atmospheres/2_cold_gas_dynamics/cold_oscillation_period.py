#!/usr/bin/env python3
"""Period of the vertical oscillations of the cold gas in runs where it stays up: t_eddy or 2 pi / N?

Cold-gas vertical velocity V_2(t) = Mcx2 / mc from the history file (dt ~ 1e-3 t_eddy), after
injection + --skip t_eddy. "Stays up": |<V_2>| < std(V_2) and a duration >= --min-teddy t_eddy.

Per run: linear detrend, Hann-windowed periodogram, and a fit of an OU (Lorentzian) spectrum
P(f) = A / (1 + (2 pi f tau)^2), the response expected from the OU driving alone. A spectral line is a
peak above the 99% chi^2_2 level of that fit (Bonferroni over the frequencies searched); without one
the motion is red noise with correlation time tau, and the comparison is tau vs t_eddy and 1 / N.
The autocorrelation gives a second estimate: its first maximum after the first zero (a period) if any.

t_eddy = L_drive / (M c_s), t_corr = problem/turbulence corr_time (forcing), N from the fitted
rho and P scale heights at injection (froude_ozmidov cache).

Top: V_2(t) in units of t_eddy. Bottom: periodograms (f t_eddy), OU fit, vertical lines at t_eddy,
1/N and 2 pi / N. Right: first zero of the autocorrelation vs t_eddy and vs 1/N (the OU tau is poorly constrained when
the spectrum is still rising at f = 1 / duration, so it is only printed).
"""

import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import periodogram
from scipy.stats import chi2

import utils as ut
from adjust_ics import StratifiedBox
from froude_ozmidov_vs_injection_mach import DEFAULT_CACHE as FROUDE_CACHE, buoyancy_frequency
FIGURES_DIR = figure_dir(__file__)
from mass_mdot_by_injection_mach import blob_injection_time
from tgrow_by_radius_mach import find_input_file, history_columns

# StratifiedBox rewrites strat.in when loaded; analysis must never change a run's inputs.
ut.AthenaPKInputFileReader.save = lambda self: None

MYR = 3.15576e13


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--output", type=Path, default=FIGURES_DIR / "cold_oscillation_period.png")
    parser.add_argument("--skip", type=float, default=0.5, help="Skip this many t_eddy after injection")
    parser.add_argument("--min-teddy", type=float, default=3.0, help="Minimum duration in t_eddy")
    return parser.parse_args()


def ou_spectrum(f, amplitude, tau):
    return amplitude / (1.0 + (2.0 * np.pi * f * tau) ** 2)


def cold_velocity(run, sim):
    history = run / "out" / "parthenon.out1.hst"
    names = history_columns(history)
    data = np.atleast_2d(np.loadtxt(history))
    t, mc, p2 = (data[:, names.index(n)] for n in ("time", "mc", "Mcx2"))
    injection_time, _ = blob_injection_time(str(run), sim)
    keep = (t > injection_time) & (mc > 0)
    t, v = t[keep], p2[keep] / mc[keep]
    t, unique = np.unique(t, return_index=True)  # restarts can repeat history rows
    return t - injection_time, v[unique] * sim.code_length_cgs / sim.code_time_cgs / 1e5


def first_acf_period(v, dt):
    v = v - v.mean()
    acf = np.correlate(v, v, mode="full")[v.size - 1:]
    acf /= acf[0]
    crossing = np.flatnonzero(acf < 0)
    if crossing.size == 0:
        return np.nan, np.nan
    after = acf[crossing[0]:v.size // 2]
    if after.size < 3:
        return crossing[0] * dt, np.nan
    peak = crossing[0] + int(np.argmax(after))
    return crossing[0] * dt, (peak * dt if acf[peak] > 0 else np.nan)


def analyse(run, row, skip, min_teddy):
    sim = StratifiedBox(str(find_input_file(run)), dir=str(run))
    t_eddy = row["L_drive_cm"] / (row["mach"] * row["cs_cgs"]) / MYR
    n = buoyancy_frequency(row, "injection") * MYR  # 1/Myr
    t, v = cold_velocity(run, sim)
    t_corr = float(sim.reader.get("problem/turbulence", "corr_time"))
    keep = t > skip * t_eddy
    t, v = t[keep], v[keep]
    duration = t[-1] - t[0] if t.size > 1 else 0.0
    if duration < min_teddy * t_eddy or abs(v.mean()) >= v.std():
        return None
    dt = float(np.median(np.diff(t)))
    grid = np.arange(t[0], t[-1], dt)
    v_uniform = np.interp(grid, t, v)
    trend = np.polyval(np.polyfit(grid, v_uniform, 1), grid)
    f, power = periodogram(v_uniform - trend, fs=1.0 / dt, window="hann", detrend=False)
    band = (f > 0) & (f >= 1.0 / duration) & (f < 20.0 / t_eddy)
    f, power = f[band], power[band]
    (amplitude, tau), _ = curve_fit(ou_spectrum, f, power, p0=[power[:3].mean(), t_eddy],
                                    bounds=([0.0, 0.0], [np.inf, 10 * duration]))
    threshold = ou_spectrum(f, amplitude, tau) * chi2.ppf(1.0 - 0.01 / f.size, 2) / 2.0
    lines = f[power > threshold]
    zero, acf_period = first_acf_period(v_uniform - trend, dt)
    return {"run": "/".join(run.parts[-2:]), "mach": row["mach"], "t_eddy": t_eddy, "t_corr": t_corr,
            "inv_n": 1.0 / n if np.isfinite(n) else np.nan, "duration": duration,
            "v_mean": float(v.mean()), "v_std": float(v.std()), "tau": float(tau),
            "line_periods": sorted((1.0 / lines).tolist(), reverse=True), "acf_zero": zero,
            "acf_period": acf_period, "t": t, "v": v, "f": f, "power": power,
            "fit": ou_spectrum(f, amplitude, tau), "threshold": threshold}


def main():
    args = parse_args()
    try:
        plt.style.use("custom_plot")
    except OSError:
        pass
    froude = json.loads(Path(FROUDE_CACHE).read_text())
    results = []
    for key, row in sorted(froude.items()):
        run = Path(key.split("|", 1)[1])
        try:
            item = analyse(run, row, args.skip, args.min_teddy)
        except Exception as exc:
            print(f"Skipping {run}: {exc}")
            continue
        if item is not None:
            results.append(item)

    print(f"{'run':32s} {'M':>5} {'dur':>6} {'t_eddy':>7} {'t_corr':>7} {'1/N':>6} {'2pi/N':>6} {'<V2>':>6} "
          f"{'sV2':>6} {'tau':>6} {'tau/te':>6} {'tauN':>5} {'acf0':>6} {'P_acf':>6}  lines (Myr)")
    for r in results:
        print(f"{r['run']:32s} {r['mach']:5.2f} {r['duration']:6.0f} {r['t_eddy']:7.1f} {r['t_corr']:7.1f} "
              f"{r['inv_n']:6.0f} {2 * np.pi * r['inv_n']:6.0f} {r['v_mean']:6.1f} {r['v_std']:6.1f} {r['tau']:6.1f} "
              f"{r['tau'] / r['t_eddy']:6.2f} {r['tau'] / r['inv_n']:5.2f} {r['acf_zero']:6.1f} {r['acf_period']:6.1f}  "
              + ", ".join(f"{p:.0f}" for p in r["line_periods"][:4]))

    n_runs = len(results)
    fig = plt.figure(figsize=(4.2 * n_runs + 5, 8), constrained_layout=True)
    grid = fig.add_gridspec(2, n_runs + 1, width_ratios=[1] * n_runs + [1.3])
    for column, r in enumerate(results):
        ax_t, ax_f = fig.add_subplot(grid[0, column]), fig.add_subplot(grid[1, column])
        ax_t.plot(r["t"] / r["t_eddy"], r["v"], lw=0.7)
        ax_t.axhline(0.0, color="black", lw=0.6)
        ax_t.set_title(f"{r['run']} (M = {r['mach']:.2f})", fontsize=9)
        ax_t.set_xlabel(r"$(t - t_{\rm inj}) / t_{\rm eddy}$")
        x = r["f"] * r["t_eddy"]
        ax_f.loglog(x, r["power"], lw=0.7, color="C0")
        ax_f.loglog(x, r["fit"], color="black", lw=1, label=rf"OU, $\tau = {r['tau']:.0f}$ Myr")
        ax_f.loglog(x, r["threshold"], color="black", lw=0.7, ls=":", label="99% (Bonferroni)")
        for value, colour, label in ((1.0, "C3", r"$t_{\rm eddy}$"), (r["t_eddy"] / r["inv_n"], "C2", r"$1/N$"),
                                     (r["t_eddy"] / (2 * np.pi * r["inv_n"]), "C2", r"$2\pi/N$")):
            ax_f.axvline(value, color=colour, lw=1, ls="--" if label == r"$2\pi/N$" else "-", label=label)
        ax_f.set_xlabel(r"$f\, t_{\rm eddy}$")
        ax_f.legend(fontsize=7)
        ax_f.grid(alpha=0.2, which="both")
        if column == 0:
            ax_t.set_ylabel(r"$V_{2,\rm cold}$ [km/s]")
            ax_f.set_ylabel("power")

    ax = fig.add_subplot(grid[:, n_runs])
    for r in results:
        ax.scatter(r["t_eddy"], r["acf_zero"], color="C3", marker="o")
        ax.scatter(r["inv_n"], r["acf_zero"], color="C2", marker="s")
        ax.plot([r["t_eddy"], r["inv_n"]], [r["acf_zero"]] * 2, color="grey", lw=0.5)
        ax.annotate(r["run"], (r["t_eddy"], r["acf_zero"]), fontsize=6)
    limits = np.array([0.5, 1e4])
    ax.plot(limits, limits, color="black", lw=0.8, ls="--", label="1:1")
    ax.scatter([], [], color="C3", label=r"vs $t_{\rm eddy}$")
    ax.scatter([], [], color="C2", marker="s", label=r"vs $1/N$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("timescale [Myr]")
    ax.set_ylabel(r"first zero of the autocorrelation of $V_{2,\rm cold}$ [Myr]")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2, which="both")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
