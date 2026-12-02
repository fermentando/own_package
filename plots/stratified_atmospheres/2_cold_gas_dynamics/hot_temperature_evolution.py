"""Temperature evolution of the hot gas (T > 0.5 T_hot) in a stratified-box run.

Top: mass-weighted mean and 10/50/90% mass-weighted percentiles of T_hot against time.
Bottom: horizontally averaged, mass-weighted hot-gas temperature as a function of height and time.
Injection and the log10(m/m0) = 2 time (cold_pressure_evolution conventions) are marked.
"""

import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import glob
import os
from multiprocessing import Pool

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cold_pressure_evolution import HOT_FRACTION, KB, growth_cut_time, injection_time, param, plane

LOGT_BINS = np.linspace(5, 9, 401)


def snapshot_hot_temperature(args):
    fname, to_t, hot_cut = args
    with h5py.File(fname) as f:
        info = f["Info"].attrs
        n2 = int(info["MeshBlockSize"][1])
        ny = int(info["RootGridSize"][1])
        time = float(info["Time"])
        hist = np.zeros(LOGT_BINS.size - 1)
        mt_y, m_y = np.zeros(ny), np.zeros(ny)
        for b, (_, j, _) in enumerate(f["LogicalLocations"][()]):
            rho, pres = f["prim"][b, 0].astype(np.float64), f["prim"][b, 4].astype(np.float64)
            hot = pres > hot_cut * rho
            temp = pres / rho * to_t
            hist += np.histogram(np.log10(temp[hot]), bins=LOGT_BINS, weights=rho[hot])[0]
            ys = slice(j * n2, (j + 1) * n2)
            mt_y[ys] += np.where(hot, rho * temp, 0).sum(axis=(0, 2))
            m_y[ys] += np.where(hot, rho, 0).sum(axis=(0, 2))
    return time, hist, mt_y, m_y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="run directory (contains strat.in and out/)")
    parser.add_argument("--nproc", type=int, default=16)
    parser.add_argument("--t-inj", type=float, default=None, help="injection time, overriding strat.in")
    args = parser.parse_args()

    run = args.run.rstrip("/")
    name = "_".join(run.split("/")[-2:])
    out = os.path.join(figure_dir(__file__), f"{name}_hot_temperature_evolution.png")
    cache = os.path.splitext(out)[0] + ".npz"

    sim = plane.StratifiedBox(run + "/strat.in", dir=run)
    vu = sim.code_length_cgs / sim.code_time_cgs
    to_t = sim.mbar / KB * vu**2  # code P / rho -> T [K]
    hot_cut = HOT_FRACTION * sim.T_base / to_t

    files = sorted(glob.glob(f"{run}/out/parthenon.prim.*.phdf"))
    if os.path.exists(cache) and np.array_equal(np.load(cache)["files"], files):
        t, hist, mt_y, m_y = (np.load(cache)[k] for k in ("t", "hist", "mt_y", "m_y"))
    else:
        with Pool(args.nproc) as pool:
            res = pool.map(snapshot_hot_temperature, [(f, to_t, hot_cut) for f in files])
        t, hist, mt_y, m_y = map(np.array, zip(*res))
        np.savez(cache, files=files, t=t, hist=hist, mt_y=mt_y, m_y=m_y)
    order = np.argsort(t)
    t, hist, mt_y, m_y = t[order], hist[order], mt_y[order], m_y[order]

    centres = 10 ** (0.5 * (LOGT_BINS[1:] + LOGT_BINS[:-1]))
    cdf = np.cumsum(hist, axis=1) / hist.sum(axis=1, keepdims=True)
    q10, q50, q90 = (10 ** np.array([np.interp(q, c, LOGT_BINS[1:]) for c in cdf]) for q in (0.1, 0.5, 0.9))
    t_mean = (hist * centres).sum(axis=1) / hist.sum(axis=1)

    t_inj = injection_time(run + "/strat.in") if args.t_inj is None else args.t_inj
    t_cut = growth_cut_time(run, t_inj, 2.0)[0] if t_inj is not None else np.inf

    fig, (ax, axm) = plt.subplots(2, 1, figsize=(8, 7), sharex=True, height_ratios=[1, 1.3], constrained_layout=True)
    ax.fill_between(t, q10, q90, color="#d62728", alpha=0.2, lw=0, label="10–90% (mass-weighted)")
    ax.plot(t, q50, color="#d62728", lw=1.5, ls="--", label="median")
    ax.plot(t, t_mean, color="#d62728", lw=2, label="mass-weighted mean")
    ax.axhline(sim.T_base, color="0.5", ls=":", lw=1, label=rf"$T_{{\rm hot}}$ (initial) = $10^{{{np.log10(sim.T_base):.3g}}}$ K")
    ax.set_yscale("log")
    ax.set_ylabel(r"$T$ of hot gas [K]")
    ax.set_title(f"{name}: hot gas ($T > {HOT_FRACTION:g}\\,T_{{\\rm hot}}$)", fontsize=11)

    y = np.linspace(param(run + "/strat.in", "parthenon/mesh", "x2min"), param(run + "/strat.in", "parthenon/mesh", "x2max"),
                    m_y.shape[1] + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        t_y = mt_y / m_y
    pcm = axm.pcolormesh(t, 0.5 * (y[1:] + y[:-1]), np.log10(t_y).T,
                         shading="nearest", cmap="inferno")
    fig.colorbar(pcm, ax=axm, label=r"$\log_{10}\langle T_{\rm hot}\rangle_m$ (horizontal average) [K]")
    axm.set_ylabel("height $x_2$ [pc]")
    axm.set_xlabel("t [Myr]")

    for a in (ax, axm):
        if t_inj is not None:
            a.axvline(t_inj, color="k" if a is ax else "w", ls="--", lw=1, label="injection" if a is ax else None)
        if np.isfinite(t_cut):
            a.axvline(t_cut, color="k" if a is ax else "w", ls=":", lw=1, label=r"$\log(m/m_0) = 2$" if a is ax else None)
    ax.legend(fontsize=8)
    fig.savefig(out, dpi=130)
    print(out)
    for x in np.linspace(t[0], t[-1], 8):
        i = np.argmin(abs(t - x))
        print(f"t={t[i]:6.0f}  <T>_m={t_mean[i]:.3g}  10/50/90%: {q10[i]:.3g} {q50[i]:.3g} {q90[i]:.3g}")


if __name__ == "__main__":
    main()
