"""Evolution of thermal and turbulent pressure in the cold gas of a stratified-box run.

The history file only stores cold mass and momenta, so this reads the prim snapshots.
Cold gas: T < sqrt(T_cloud T_hot). Per snapshot:
  P_th   = volume-weighted mean thermal pressure of the cold cells
  P_turb = sum m |v - v_cold|^2 / (3 V_cold), v_cold the cold mass-weighted bulk velocity
  P_hot  = hot (T > 0.5 T_hot) pressure at the heights occupied by the cold gas
For runs with an injected cloud, snapshots after the cold mass (history "mc") exceeds
10**max_log_growth times the injected cloud mass are skipped.
"""

import argparse
import glob
import os
import sys
from multiprocessing import Pool

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mach_dependence"))
import mach_support_regime_plane as plane  # noqa: E402
import tgrow_vs_mach as tv  # noqa: E402

KB = 1.380649e-16
HOT_FRACTION = 0.5
MC_COLUMN = 10  # history column of the cold (T <= 2 T_cloud) mass


def read_history(fname):
    """History rows with restarts resolved: a later segment replaces the overlapping times of earlier ones."""
    d = np.loadtxt(fname)
    seg = np.r_[0, np.cumsum(np.diff(d[:, 0]) < 0)]
    keep = np.ones(len(d), bool)
    for s in range(seg.max()):
        keep[(seg <= s) & (d[:, 0] >= d[seg == s + 1][0, 0])] = False
    return d[keep]


def injection_time(strat_in):
    with open(strat_in) as f:
        for line in f:
            if line.split("=")[0].strip() == "inject_once_at_time":
                return max(float(line.split("=")[1]), 0.0)  # -1: cloud in the initial conditions
    return None


def param(strat_in, section, key):
    current = None
    with open(strat_in) as f:
        for line in f:
            line = line.split("#")[0].strip()
            if line.startswith("<"):
                current = line[1:-1]
            elif current == section and line.split("=")[0].strip() == key:
                return float(line.split("=")[1])
    raise KeyError(f"{section}/{key}")


def box_volume(strat_in):
    return np.prod([param(strat_in, "parthenon/mesh", f"x{a}max") - param(strat_in, "parthenon/mesh", f"x{a}min")
                    for a in (1, 2, 3)])


def growth_cut_time(run, t_inj, max_log_growth):
    """First time the cold mass exceeds 10**max_log_growth m0, m0 the cold mass once the cloud is in."""
    d = read_history(f"{run}/out/parthenon.out1.hst")
    t, mc = d[:, 0], d[:, MC_COLUMN]
    after = np.where(t > t_inj)[0]
    m0 = mc[after[1]]  # the row right at injection can catch the cloud half inserted
    above = after[mc[after] > 10**max_log_growth * m0]
    return (t[above[0]] if len(above) else np.inf), m0


def snapshot_pressures(args):
    fname, cold_cut, hot_cut = args
    with h5py.File(fname) as f:
        info = f["Info"].attrs
        n3, n2, n1 = map(int, info["MeshBlockSize"][::-1])
        ny = int(info["RootGridSize"][1])
        time = float(info["Time"])
        n_cold = 0
        m_sum = p_sum = mp_sum = 0.0
        mv, mv2 = np.zeros(3), 0.0
        cold_y, hot_p_y, hot_n_y = np.zeros(ny), np.zeros(ny), np.zeros(ny)
        for b, (_, j, _) in enumerate(f["LogicalLocations"][()]):
            prim = f["prim"][b].astype(np.float64)
            rho, vel, pres = prim[0], prim[1:4], prim[4]
            cold = pres < cold_cut * rho
            hot = pres > hot_cut * rho
            ys = slice(j * n2, (j + 1) * n2)
            cold_y[ys] += cold.sum(axis=(0, 2))
            hot_p_y[ys] += np.where(hot, pres, 0).sum(axis=(0, 2))
            hot_n_y[ys] += hot.sum(axis=(0, 2))
            if not cold.any():
                continue
            rc, vc = rho[cold], vel[:, cold]
            n_cold += cold.sum()
            m_sum += rc.sum()
            p_sum += pres[cold].sum()
            mp_sum += (rc * pres[cold]).sum()
            mv +=(rc * vc).sum(axis=1)
            mv2 += (rc * (vc**2).sum(axis=0)).sum()
    if n_cold == 0:
        return time, 0, np.nan, np.nan, np.nan, np.nan, np.nan
    v_bulk = mv / m_sum
    p_turb = (mv2 - m_sum * (v_bulk**2).sum()) / (3 * n_cold)  # uniform grid: V_cold = n_cold cells
    has_hot = hot_n_y > 0
    p_hot = np.sum(cold_y[has_hot] * hot_p_y[has_hot] / hot_n_y[has_hot]) / cold_y[has_hot].sum()
    return time, n_cold, p_sum / n_cold, mp_sum / m_sum, p_turb, p_hot, m_sum / n_cold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="run directory (contains strat.in and out/)")
    parser.add_argument("--out", default=None, help="output png")
    parser.add_argument("--nproc", type=int, default=16)
    parser.add_argument("--max-log-growth", type=float, default=2.0,
                        help="injected-cloud runs: stop once log10(m/m0) exceeds this")
    parser.add_argument("--t-inj", type=float, default=None,
                        help="injection time [code units], overriding strat.in (for runs whose strat.in was edited later)")
    args = parser.parse_args()

    run = args.run.rstrip("/")
    name = "_".join(run.split("/")[-2:])
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures",
                                   f"{name}_cold_pressure_evolution.png")
    cache = os.path.splitext(out)[0] + ".npz"

    sim = plane.StratifiedBox(run + "/strat.in", dir=run)
    vu = sim.code_length_cgs / sim.code_time_cgs
    to_cut = KB / sim.mbar / vu**2
    cold_cut = np.sqrt(sim.T_cloud * sim.T_base) * to_cut
    hot_cut = HOT_FRACTION * sim.T_base * to_cut
    p_to_kb = sim.code_mass_cgs / sim.code_length_cgs / sim.code_time_cgs**2 / KB  # -> P/k_B [K cm^-3]

    files = sorted(glob.glob(f"{run}/out/parthenon.prim.*.phdf"))
    t_inj = injection_time(run + "/strat.in") if args.t_inj is None else args.t_inj
    t0, title_cut = 0.0, ""
    if t_inj is not None:
        t_cut, m0 = growth_cut_time(run, t_inj, args.max_log_growth)
        times = [float(h5py.File(f)["Info"].attrs["Time"]) for f in files]
        files = [f for f, ti in zip(files, times) if t_inj - 1e-3 <= ti <= t_cut]
        t0 = t_inj
        if np.isfinite(t_cut):
            title_cut = rf", up to $\log(m/m_0) = {args.max_log_growth:g}$"
        print(f"injection t = {t_inj:.2f}, m0 = {m0:.3e}, cut at t = {t_cut:.2f}: {len(files)} snapshots")
    keys = ("t", "n_cold", "p_th", "p_th_m", "p_turb", "p_hot", "rho_cold")
    if os.path.exists(cache) and set(keys) <= set(np.load(cache)) and np.array_equal(np.load(cache)["files"], files):
        t, n_cold, p_th, p_th_m, p_turb, p_hot, rho_cold = (np.load(cache)[k] for k in keys)
    else:
        with Pool(args.nproc) as pool:
            res = pool.map(snapshot_pressures, [(f, cold_cut, hot_cut) for f in files])
        t, n_cold, p_th, p_th_m, p_turb, p_hot, rho_cold = map(np.array, zip(*res))
        np.savez(cache, files=files, **dict(zip(keys, (t, n_cold, p_th, p_th_m, p_turb, p_hot, rho_cold))))
    # Mach number as in mach_support_regime_plane: volume-averaged v/c_s (history Ms / V_box), at injection
    # for injected-cloud runs, at each snapshot otherwise
    hist = read_history(f"{run}/out/parthenon.out1.hst")
    mach = np.interp(t if t_inj is None else t_inj, hist[:, 0], hist[:, -1]) / box_volume(run + "/strat.in")
    cs_hot2 = param(run + "/strat.in", "hydro", "gamma") * sim.T_base * to_cut
    driven = np.all(mach > 1e-3)  # undriven (m0) runs: no M^2 prediction, no t_eddy
    p_drive = 0.5 * rho_cold * mach**2 * cs_hot2
    if driven:
        print(f"P_turb / (0.5 rho_cold M^2 c_s,hot^2) = {np.round(np.nanpercentile(p_turb / p_drive, [10, 50, 90]), 3)} (10/50/90%)")
    t = t - t0
    # m/mdot and the t_grow fit as in the tgrow_vs_mach.py page (hand-set fits in its settings honoured);
    # its times are in Myr after injection
    if t_inj is not None:
        override = plane.load_settings(tv.DEFAULT_SETTINGS)["overrides"].get(run, {})
        manual = bool(override.get("tgrow_myr"))
        growth = tv.fit_history({"run": run, "name": name, "manual": manual,
                                 "tgrow": float(override["tgrow_myr"]) if manual else np.nan}, override)
        as_array = lambda values: np.array([np.nan if v is None else v for v in values])
        myr_per_code = sim.code_time_cgs / 3.15576e13
        t_hist = as_array(growth["t"]) / myr_per_code
        fit_window = [growth["fit"]["t0"] / myr_per_code, growth["fit"]["t1"] / myr_per_code] if growth["fit"] else None
    if t_inj is not None and driven:  # eddy time t_eddy = L / (M c_s,hot), L = L_x1 / kpeak, as in infall_survival_projections
        l_drive = (param(run + "/strat.in", "parthenon/mesh", "x1max") - param(run + "/strat.in", "parthenon/mesh", "x1min")) \
            / param(run + "/strat.in", "problem/turbulence", "kpeak")
        t_eddy = l_drive / (mach * np.sqrt(cs_hot2))
        print(f"M = {mach:.3f}; t_eddy = {t_eddy:.3g} code time; run covers {t[-1] / t_eddy:.2f} t_eddy")
        t = t / t_eddy
        t_hist = t_hist / t_eddy
        fit_window = [edge / t_eddy for edge in fit_window] if fit_window else None

    if t_inj is not None:
        fig, (ax, axr, axg) = plt.subplots(3, 1, figsize=(7, 8), sharex=True, height_ratios=[2, 1, 1],
                                           constrained_layout=True)
    else:
        fig, (ax, axr) = plt.subplots(2, 1, figsize=(7, 6), sharex=True, height_ratios=[2, 1],
                                      constrained_layout=True)
    ax.plot(t, p_th * p_to_kb, color="#1f4e79", lw=2, label=r"$P_{\rm th}$ (cold, volume-weighted)")
    ax.plot(t, p_th_m * p_to_kb, color="#1f4e79", ls="-.", lw=1.5, label=r"$P_{\rm th}$ (cold, mass-weighted)")
    ax.plot(t, p_turb * p_to_kb, color="#d62728", lw=2, label=r"$P_{\rm turb} = \rho\sigma^2_{\rm 1D}$ (cold)")
    ax.plot(t, (p_th + p_turb) * p_to_kb, color="k", lw=1.5, label=r"$P_{\rm th} + P_{\rm turb}$ (cold)")
    ax.plot(t, p_hot * p_to_kb, color="0.5", ls="--", lw=1.5, label=r"$P_{\rm th}$ (hot, at cold-gas heights)")
    if driven:
        ax.plot(t, p_drive * p_to_kb, color="#ff7f0e", ls=":", lw=2,
                label=r"$\frac{1}{2}\bar\rho_{\rm cold}\,\mathcal{M}^2 c_{\rm s,hot}^2$" + (rf" ($\mathcal{{M}} = {mach:.2f}$)" if np.ndim(mach) == 0 else ""))
    ax.set_yscale("log")
    ax.set_ylabel(r"$P / k_B$ [K cm$^{-3}$]")
    ax.legend(fontsize=8)
    ax.set_title(f"{name}: cold gas ($T < 10^{{{np.log10(np.sqrt(sim.T_cloud * sim.T_base)):.3g}}}$ K){title_cut}",
                 fontsize=11)
    axr.plot(t, p_turb / p_th, color="#d62728", lw=2, label=r"$P_{\rm turb} / P_{\rm th}$")
    if driven:
        axr.plot(t, p_turb / p_drive, color="#ff7f0e", lw=2, label=r"$P_{\rm turb} / \frac{1}{2}\bar\rho_{\rm cold}\mathcal{M}^2 c_{\rm s,hot}^2$")
    axr.legend(fontsize=8)
    axr.axhline(1, color="0.6", ls=":", lw=1)
    axr.set_yscale("log")
    axr.set_ylabel("ratio")
    if t_inj is not None:
        m_over_mdot = as_array(growth["m_over_mdot"])
        threshold = growth["fit_factor"] * growth["late"]
        axg.plot(t_hist, m_over_mdot, color="#aab7c4", lw=1, label=rf"$m/\dot m$ (smoothed, {growth['smooth_window']})")
        axg.plot(t_hist, as_array(growth["running"]), color="#1f4e79", lw=2, label="running median")
        axg.axhline(threshold, color="#f0a000", ls=":", lw=1.5, label=f"{growth['fit_factor']:g} × late median")
        if fit_window:
            axg.axvspan(*fit_window, color="#f0a000", alpha=0.15, lw=0)
            axg.axhline(growth["fit"]["tgrow"], color="#d62728", lw=2,
                        label=rf"fitted $t_{{\rm grow}}$ = {growth['fit']['tgrow']:.3g} Myr")
        positive = np.sort(m_over_mdot[np.isfinite(m_over_mdot) & (m_over_mdot > 0)])
        references = [threshold] + ([growth["fit"]["tgrow"]] if fit_window else [])
        if len(positive):
            axg.set_ylim(0.5 * min(positive[int(0.02 * len(positive))], *references),
                         2 * max(positive[int(0.98 * (len(positive) - 1))], *references))
        axg.set_yscale("log")
        axg.set_ylabel(r"$m/\dot m$ [Myr]")
        axg.legend(fontsize=8)
    (axr if t_inj is None else axg).set_xlabel("t [Myr]" if t_inj is None
                   else r"$t - t_{\rm inj}$ [Myr]" if not driven
                   else r"$(t - t_{\rm inj}) / t_{\rm eddy}$,  $t_{\rm eddy} = L / (\mathcal{M} c_{\rm s,hot})$")
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
