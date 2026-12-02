#!/usr/bin/env python3
"""Cold-gas turbulent velocity vs time since injection, from the prim hdf5 snapshots.

For cells with T < --temp-cut, mass-weighted moments are accumulated block by block:
    <v_i> = sum(m v_i) / sum(m),   sigma_i^2 = sum(m v_i^2) / sum(m) - <v_i>^2
v_turb = sqrt(sigma_x^2 + sigma_y^2 + sigma_z^2) is the 3D cold-gas velocity dispersion and
v_turb,h = sqrt(3/2 (sigma_x^2 + sigma_z^2)) its horizontal estimate (y is the infall direction).
The figure and an .npz cache are rewritten after every snapshot, so progress can be checked live
and a restarted run skips snapshots already in the cache.
"""
import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import os
import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np

import cold_clump_histogram as cch
import utils as ut
from stratified_box import StratifiedBox

DEFAULT_RUN = "/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100/m0.8/r50"
# prim variable indices
RHO, V1, V2, V3, PRS = 0, 1, 2, 3, 4


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", nargs="?", default=DEFAULT_RUN)
    parser.add_argument("--start", type=int, default=None,
                        help="First snapshot number (default: first snapshot at/after injection)")
    parser.add_argument("--temp-cut", type=float, default=2e4)
    parser.add_argument("--alpha", type=float, default=(2 / 5)**2,
                        help="sqrt(alpha H g) reference line; (2/5)^2 gives (2/5) c_s,hot")
    parser.add_argument("--output", default=None,
                        help="Default: ~/Figures/StratifiedAtmospheres/2_cold_gas_dynamics/cold_vturb_hdf5_<mach>_<r>.png")
    return parser.parse_args()


def cold_moments(filename, prs_over_rho_cut):
    """Return time and [sum m, sum m v_i (3), sum m v_i^2 (3)] over cold cells, in code units."""
    sums = np.zeros(7)
    with h5py.File(filename, "r") as handle:
        time = float(handle["Info"].attrs["Time"])
        prim = handle["prim"]
        for i in range(prim.shape[0]):
            block = prim[i, :PRS + 1]
            cold = block[PRS] < prs_over_rho_cut * block[RHO]
            rho = block[RHO][cold].astype(np.float64)
            sums[0] += rho.sum()
            for k, comp in enumerate((V1, V2, V3)):
                v = block[comp][cold].astype(np.float64)
                sums[1 + k] += np.dot(rho, v)
                sums[4 + k] += np.dot(rho, v * v)
    return time, sums


def velocities(sums, velocity_kms):
    mass = sums[:, 0]
    mean = sums[:, 1:4] / mass[:, None]
    sigma2 = np.clip(sums[:, 4:7] / mass[:, None] - mean**2, 0, None)
    sigma = np.sqrt(sigma2) * velocity_kms
    return mean * velocity_kms, sigma


def plot(times_tcc, sums, velocity_kms, v_drive, v_gravity, alpha, title, output):
    mean, sigma = velocities(sums, velocity_kms)
    v_turb = np.sqrt((sigma**2).sum(axis=1))
    v_turb_h = np.sqrt(1.5 * (sigma[:, 0]**2 + sigma[:, 2]**2))

    fig, (ax_v, ax_m) = plt.subplots(2, 1, figsize=(9, 7), sharex=True, constrained_layout=True,
                                     gridspec_kw={"height_ratios": [2, 1]})
    ax_v.plot(times_tcc, v_turb, "o-", label=r"$v_{\rm turb}=\sqrt{\sigma_x^2+\sigma_y^2+\sigma_z^2}$")
    ax_v.plot(times_tcc, v_turb_h, "s-", label=r"$\sqrt{\frac{3}{2}(\sigma_x^2+\sigma_z^2)}$")
    for k, name in enumerate("xyz"):
        ax_v.plot(times_tcc, sigma[:, k], lw=0.8, alpha=0.6, label=rf"$\sigma_{name}$")
    ax_v.plot(times_tcc, -mean[:, 1], "k--", lw=1, label=r"$-\langle v_y\rangle$ (infall)")
    ax_v.axhline(v_drive, color="gray", ls=":", label=rf"$\mathcal{{M}}c_{{s,\rm hot}}={v_drive:.3g}$ km/s")
    ax_v.axhline(v_gravity, color="gray", ls="-.",
                 label=rf"$\sqrt{{\alpha Hg}}={v_gravity:.3g}$ km/s ($\alpha={alpha:.3g}$)")
    ax_v.set_ylabel("cold-gas velocity [km/s]")
    ax_v.set_title(title, fontsize=11)
    ax_v.legend(fontsize=8)
    ax_v.grid(alpha=0.3)

    ax_m.plot(times_tcc, np.log10(sums[:, 0] / sums[0, 0]), "o-")
    ax_m.set_ylabel(r"$\log(m_c/m_{c,0})$")
    ax_m.set_xlabel(r"time since injection [$t_{\rm cc}$]")
    ax_m.grid(alpha=0.3)

    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    run = os.path.abspath(args.run)
    plt.style.use("custom_plot")

    with cch.no_input_file_writes():
        sim = StratifiedBox(os.path.join(run, "strat.in"), dir=run)
    t_inj, _ = cch.blob_injection_time(run, sim)
    velocity_kms = sim.code_length_cgs / sim.code_time_cgs / 1e5
    # T < T_cut  <=>  P/rho < T_cut k_B / (mu m_H), in code units
    prs_over_rho_cut = (args.temp_cut * ut.constants.kb / (ut.constants.mu * ut.constants.mh)
                        / (sim.code_length_cgs / sim.code_time_cgs)**2)
    v_drive = sim.mach * sim._get_c_s(sim.T_base) / 1e5
    v_gravity = np.sqrt(args.alpha * sim.H * sim.g) / 1e5

    files = cch.snapshot_files(run)
    if args.start is None:
        snap_times = np.array([cch.read_snapshot_time_code(f) for f in files])
        files = [f for f, t in zip(files, snap_times) if t >= t_inj * (1 - 1e-6)]
    else:
        files = [f for f in files if cch.snapshot_number(f) >= args.start]

    tag = "_".join(os.path.normpath(run).split(os.sep)[-2:])
    output = args.output or f"{figure_dir(__file__)}/cold_vturb_hdf5_{tag}.png"
    cache = os.path.splitext(output)[0] + ".npz"
    os.makedirs(os.path.dirname(output), exist_ok=True)
    mant, exp = f"{args.temp_cut:.0e}".split("e")
    title = rf"{tag.replace('_', '/', 1)}: cold gas ($T<{mant}\times10^{{{int(exp)}}}$ K), mass-weighted"

    snaps, times, sums = [], [], []
    if os.path.isfile(cache):
        c = np.load(cache)
        if float(c["temp_cut"]) == args.temp_cut:
            snaps, times, sums = list(c["snap"]), list(c["time_code"]), list(c["sums"])
            print(f"Loaded {len(snaps)} cached snapshots from {cache}")

    print(f"Run {run}: injection t = {t_inj:.4g}, {len(files)} snapshots from "
          f"{cch.snapshot_number(files[0]):05d}, output {output}", flush=True)
    print(f"M c_s,hot = {v_drive:.3g} km/s, sqrt(alpha H g) = {v_gravity:.3g} km/s (alpha = {args.alpha:.3g})")
    for f in files:
        n = cch.snapshot_number(f)
        if n in snaps:
            continue
        t, s = cold_moments(f, prs_over_rho_cut)
        if s[0] <= 0:
            print(f"  {n:05d}: no cold gas, skipped", flush=True)
            continue
        snaps.append(n)
        times.append(t)
        sums.append(s)
        order = np.argsort(snaps)
        snaps, times, sums = ([x[i] for i in order] for x in (snaps, times, sums))

        sums_arr = np.array(sums)
        times_tcc = (np.array(times) - t_inj) * sim.code_time_cgs / sim.t_cc
        np.savez(cache, snap=snaps, time_code=times, sums=sums_arr, temp_cut=args.temp_cut)
        plot(times_tcc, sums_arr, velocity_kms, v_drive, v_gravity, args.alpha, title, output)

        i = snaps.index(n)
        _, sigma = velocities(sums_arr[i:i + 1], velocity_kms)
        print(f"  {n:05d}: t = {times_tcc[i]:6.2f} t_cc, v_turb = {np.sqrt((sigma**2).sum()):7.3f} km/s, "
              f"sigma = {np.array2string(sigma[0], precision=2)}, "
              f"m_c/m_c0 = {sums_arr[i, 0] / sums_arr[0, 0]:.3g}", flush=True)
    print(f"Done. Figure: {output}")


if __name__ == "__main__":
    main()
