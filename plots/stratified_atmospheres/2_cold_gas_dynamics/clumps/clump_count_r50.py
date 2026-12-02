#!/usr/bin/env python3
"""Number of cold clumps vs time after injection for the r50 m0.1 / m0.8 runs.

10 snapshots are sampled evenly between injection and
t_end = 2 * 100 * r_cl / (mach * c_s,hot), clipped to the last available snapshot.
"""
import os
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cold_clump_histogram as cch
import utils as ut
from stratified_box import StratifiedBox

RUNS = {
    "m0.1": "/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100/m0.1/r50",
    "m0.8": "/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100/m0.8/r50",
}
N_SNAPSHOTS = 10
TEMP_CUT = 2e4
T_TAG = f"T{TEMP_CUT:.0e}"  # appended to output names
N_JOBS = 8
OUTPUT = f"{figure_dir(__file__)}/clump_count_r50_m0.1_m0.8_{T_TAG}.png"


def temp_label():
    """LaTeX for TEMP_CUT, e.g. 2\\times10^{4}."""
    mant, exp = f"{TEMP_CUT:.0e}".split("e")
    return (rf"{mant}\times" if mant != "1" else "") + rf"10^{{{int(exp)}}}"


def select_snapshots(run_dir, n_snapshots=N_SNAPSHOTS):
    """Return (sim, files, times after injection in t_cc, t_end in t_cc)."""
    with cch.no_input_file_writes():
        sim = StratifiedBox(os.path.join(run_dir, "strat.in"), dir=run_dir)
    cs_hot = sim._get_c_s(sim.T_base)
    t_end = 2 * 100 * sim.r_cloud_inserted * ut.constants.pc_to_cm / (sim.mach * cs_hot)
    t_end_code = t_end / sim.code_time_cgs
    t_inj, _ = cch.blob_injection_time(run_dir, sim)

    files = cch.snapshot_files(run_dir)
    snap_times = np.array([cch.read_snapshot_time_code(f) for f in files])
    t_stop = min(t_inj + t_end_code, snap_times[-1])
    if t_stop < t_inj + t_end_code:
        print(f"  {run_dir}: data ends at {(t_stop - t_inj) / t_end_code:.0%} of t_end")

    targets = np.linspace(t_inj, t_stop, n_snapshots)
    idx = np.unique([np.argmin(np.abs(snap_times - t)) for t in targets])
    times = (snap_times[idx] - t_inj) * sim.code_time_cgs / sim.t_cc
    return sim, [files[i] for i in idx], times, t_end / sim.t_cc


def process(run_dir):
    _, files, times, t_end_tcc = select_snapshots(run_dir)
    counts = []
    for f, t in zip(files, times):
        n = cch.count_cold_clumps(f, TEMP_CUT, 1, N_JOBS, os.path.join(run_dir, "strat.in"))
        print(f"  {os.path.basename(f)}  t={t:6.2f} t_cc  clumps={n}")
        counts.append(n)
    return times, np.array(counts), t_end_tcc


def main():
    plt.style.use("custom_plot")
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, run_dir in RUNS.items():
        print(f"Processing {name}: {run_dir}")
        times, counts, t_end_tcc = process(run_dir)
        np.savez(os.path.splitext(OUTPUT)[0] + f"_{name}.npz", time_tcc=times, num_clumps=counts)
        ax.plot(times, counts, "o-", label=rf"$\mathcal{{M}}={name[1:]}$")
    ax.axvline(t_end_tcc, color="gray", ls=":", lw=1)
    ax.set_xlabel(r"Time after injection [$t_{\rm cc}$]")
    ax.set_ylabel(rf"Number of cold clumps ($T<{temp_label()}$ K)")
    ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT, dpi=300)
    print(f"Saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
