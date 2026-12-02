#!/usr/bin/env python3
"""Save instantaneous-mdot-weighted and unweighted cold-clump velocity PDFs."""

import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import csv
import os
import sys
from contextlib import contextmanager
from pathlib import Path

os.environ["PATH"] = (
    f"{Path.home()}/Packages/texlive/2025/bin/x86_64-linux:"
    f"{os.environ.get('PATH', '')}"
)

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import label as ndi_label, sum as ndi_sum

import utils as ut
from adjust_ics import StratifiedBox
from cold_mass_velocity_evolution import MSUN_CGS, mesh_cell_volume_cgs
from mass_mdot_by_injection_mach import blob_injection_time
from read_hdf5 import read_hdf5


DEFAULT_RUN = Path(
    "/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100/"
    "m2/r500_lambda0p005_centre_so"
)
SOURCE_ROOT = Path("/viper/ptmp/ferhi")
MYR_CGS = 1.0e6 * 365.25 * 24.0 * 3600.0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--temp-cut", type=float, default=5.0e4)
    parser.add_argument("--bins", default="fd")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--max-snapshots", type=int)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


@contextmanager
def no_input_file_writes():
    original_save = ut.AthenaPKInputFileReader.save
    ut.AthenaPKInputFileReader.save = lambda self: None
    try:
        yield
    finally:
        ut.AthenaPKInputFileReader.save = original_save


def default_output_dir(run):
    run = run.expanduser().absolute()
    try:
        relative = run.relative_to(SOURCE_ROOT)
    except ValueError as exc:
        raise ValueError(
            f"{run} is not below {SOURCE_ROOT}; pass --output-dir explicitly"
        ) from exc
    return figure_dir(__file__) / relative / "cold_vel_pdf"


def snapshot_number(path):
    return int(path.stem.split(".")[-1])


def snapshot_time(path):
    with h5py.File(path, "r") as handle:
        return float(handle["Info"].attrs["Time"])


def extract_clumps(path, run, cell_volume_cgs, temp_cut, n_jobs):
    data = read_hdf5(
        str(path),
        fields=["rho", "T", "vel2"],
        n_jobs=n_jobs,
        filepath=str(run / "strat.in"),
    )
    cold = data["T"] < temp_cut
    labels, number = ndi_label(cold, structure=np.ones((3, 3, 3), dtype=int))
    if number == 0:
        return labels, np.array([]), np.array([]), np.array([], dtype=int)
    ids = np.arange(1, number + 1)
    cell_mass = data["rho"] * cell_volume_cgs
    masses_g = np.asarray(ndi_sum(cell_mass, labels, ids), dtype=float)
    momentum = np.asarray(
        ndi_sum(cell_mass * (-data["vel2"] / 1.0e5), labels, ids), dtype=float
    )
    sizes = np.asarray(ndi_sum(cold, labels, ids), dtype=int)
    with np.errstate(divide="ignore", invalid="ignore"):
        velocities = momentum / masses_g
    return labels, masses_g / MSUN_CGS, velocities, sizes


def overlap_matches(previous_labels, current_labels):
    """Greedy one-to-one clump association ordered by shared-cell count."""
    number_current = int(current_labels.max())
    shared = (previous_labels > 0) & (current_labels > 0)
    if not np.any(shared) or number_current == 0:
        return []
    codes = (
        previous_labels[shared].astype(np.int64) * (number_current + 1)
        + current_labels[shared].astype(np.int64)
    )
    pair_codes, overlap_cells = np.unique(codes, return_counts=True)
    previous_ids = pair_codes // (number_current + 1)
    current_ids = pair_codes % (number_current + 1)
    matches, used_previous, used_current = [], set(), set()
    for index in np.argsort(overlap_cells)[::-1]:
        previous_id = int(previous_ids[index])
        current_id = int(current_ids[index])
        if previous_id in used_previous or current_id in used_current:
            continue
        matches.append((previous_id, current_id, int(overlap_cells[index])))
        used_previous.add(previous_id)
        used_current.add(current_id)
    return matches


def histogram_pdf(values, edges, weights=None):
    counts, _ = np.histogram(values, bins=edges, weights=weights)
    widths = np.diff(edges)
    total = counts.sum()
    if total <= 0:
        return np.full(len(widths), np.nan)
    return counts / (total * widths)


def safe_edges(values, bins):
    if len(values) == 1 or np.allclose(values, values[0]):
        center = float(values[0])
        half_width = max(1.0, abs(center) * 0.05)
        return np.array([center - half_width, center + half_width])
    return np.histogram_bin_edges(values, bins=bins)


def save_snapshot_pdf(
    output_dir, number, time_tsc, velocities, masses, sizes, mdots,
    matched, edges, unweighted_pdf, weighted_pdf
):
    stem = f"cold_vel_pdf_{number:05d}"
    growing = matched & np.isfinite(mdots) & (mdots > 0)
    weighted_mean = (
        float(np.average(velocities[growing], weights=mdots[growing]))
        if np.any(growing) else np.nan
    )
    np.savez_compressed(
        output_dir / f"{stem}.npz",
        snapshot=number, time_tsc=time_tsc, velocity_kms=velocities,
        mass_msun=masses, size_cells=sizes, instantaneous_mdot_msun_myr=mdots,
        overlap_matched=matched, bin_edges_kms=edges,
        unweighted_pdf=unweighted_pdf, positive_mdot_weighted_pdf=weighted_pdf,
    )

    fig, ax = plt.subplots(figsize=(8, 5.5), constrained_layout=True)
    ax.stairs(
        unweighted_pdf, edges, lw=2, color="tab:blue",
        label=f"Unweighted ({len(velocities)} clumps)",
    )
    if np.any(growing):
        ax.stairs(
            weighted_pdf, edges, fill=True, alpha=0.30, color="tab:green",
            label=f"Positive instantaneous-mdot weighted ({growing.sum()} matched)",
        )
        ax.axvline(
            weighted_mean, color="tab:red", ls=":", lw=1.8,
            label=rf"Weighted mean = {weighted_mean:.3g} km s$^{{-1}}$",
        )
    else:
        ax.text(
            0.02, 0.96, "No matched clump with positive instantaneous mdot",
            transform=ax.transAxes, va="top", fontsize=9,
        )
    ax.axvline(0, color="0.35", ls="--", lw=1)
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xlabel(r"Cold-clump $-v_y$ [km s$^{-1}$]")
    ax.set_ylabel("Probability density")
    ax.set_title(
        rf"Snapshot {number:05d}: $t-t_{{\rm inject}}={time_tsc:.3g}\,t_{{\rm sc}}$"
    )
    ax.grid(alpha=0.2)
    ax.legend(fontsize=9)
    fig.savefig(output_dir / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return growing, weighted_mean


def save_combined_pdf(output_dir, velocities, mdots, bins):
    """Save PDFs accumulated over every post-injection snapshot."""
    velocities = np.asarray(velocities, dtype=float)
    mdots = np.asarray(mdots, dtype=float)
    finite = np.isfinite(velocities)
    velocities = velocities[finite]
    mdots = mdots[finite]
    growing = np.isfinite(mdots) & (mdots > 0)
    if not len(velocities):
        raise ValueError("No finite clump velocities for the combined PDF")
    edges = safe_edges(velocities, bins)
    unweighted_pdf = histogram_pdf(velocities, edges)
    weighted_pdf = histogram_pdf(velocities[growing], edges, mdots[growing])
    weighted_mean = (
        float(np.average(velocities[growing], weights=mdots[growing]))
        if np.any(growing) else np.nan
    )
    np.savez_compressed(
        output_dir / "cold_vel_pdf_combined.npz",
        velocity_kms=velocities, instantaneous_mdot_msun_myr=mdots,
        bin_edges_kms=edges, unweighted_pdf=unweighted_pdf,
        positive_mdot_weighted_pdf=weighted_pdf,
        weighted_mean_velocity_kms=weighted_mean,
    )
    fig, ax = plt.subplots(figsize=(8, 5.5), constrained_layout=True)
    ax.stairs(unweighted_pdf, edges, lw=2, color="tab:blue",
              label=f"Unweighted ({len(velocities)} clump snapshots)")
    if np.any(growing):
        ax.stairs(weighted_pdf, edges, fill=True, alpha=0.30, color="tab:green",
                  label=f"Positive instantaneous-mdot weighted ({growing.sum()} samples)")
        ax.axvline(weighted_mean, color="tab:red", ls=":", lw=1.8,
                   label=f"Weighted mean = {weighted_mean:.3g} km/s")
    ax.axvline(0, color="0.35", ls="--", lw=1)
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xlabel("Cold-clump -v_y [km/s]")
    ax.set_ylabel("Probability density")
    ax.set_title("Combined cold-clump velocity PDFs after injection")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=9)
    fig.savefig(output_dir / "cold_vel_pdf_combined.png", dpi=220,
                bbox_inches="tight")
    plt.close(fig)
    return len(velocities), int(growing.sum()), weighted_mean


def main():
    args = parse_args()
    requested_run = args.run.expanduser().absolute()
    output_dir = (args.output_dir or default_output_dir(requested_run)).expanduser()
    run = requested_run.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.temp_cut <= 0:
        raise SystemExit("--temp-cut must be positive")

    with no_input_file_writes():
        sim = StratifiedBox(str(run / "strat.in"), dir=str(run))
    injection_time, injection_source = blob_injection_time(str(run), sim)
    t_sc_seconds = sim._get_c_s(sim.T_base) / abs(sim.g)
    files = sorted(
        (
            path for path in (run / "out").glob("parthenon.prim.*.phdf")
            if path.stem.split(".")[-1].isdigit()
        ),
        key=snapshot_number,
    )
    times = np.array([snapshot_time(path) for path in files])
    after = times >= injection_time
    files = list(np.asarray(files, dtype=object)[after])
    times = times[after]
    if args.max_snapshots is not None:
        files, times = files[:args.max_snapshots], times[:args.max_snapshots]
    if not files:
        raise SystemExit("No snapshots exist at or after cloud injection")

    print(
        f"Run: {run}\nInjection: {injection_time:.6g} ({injection_source})\n"
        f"Post-injection snapshots: {len(files)}\nOutput: {output_dir}",
        flush=True,
    )
    cell_volume = mesh_cell_volume_cgs(sim)
    summary = []
    combined_velocities = []
    combined_mdots = []
    previous_labels = previous_masses = previous_time = None
    for index, (path, current_time) in enumerate(zip(files, times), start=1):
        number = snapshot_number(path)
        png_path = output_dir / f"cold_vel_pdf_{number:05d}.png"
        npz_path = output_dir / f"cold_vel_pdf_{number:05d}.npz"
        labels, masses, velocities, sizes = extract_clumps(
            path, run, cell_volume, args.temp_cut, args.n_jobs
        )
        all_masses = masses.copy()
        finite = np.isfinite(velocities) & np.isfinite(masses) & (masses > 0)
        mdots = np.full(len(masses), np.nan)
        matched = np.zeros(len(masses), dtype=bool)
        delta_time_myr = np.nan
        if previous_labels is not None:
            delta_time_myr = (
                (current_time - previous_time) * sim.code_time_cgs / MYR_CGS
            )
            if delta_time_myr > 0:
                for previous_id, current_id, _ in overlap_matches(
                    previous_labels, labels
                ):
                    current_index = current_id - 1
                    mdots[current_index] = (
                        masses[current_index] - previous_masses[previous_id - 1]
                    ) / delta_time_myr
                    matched[current_index] = True

        velocities = velocities[finite]
        masses = masses[finite]
        sizes = sizes[finite]
        mdots = mdots[finite]
        matched = matched[finite]
        if len(velocities):
            combined_velocities.extend(velocities)
            combined_mdots.extend(mdots)
            edges = safe_edges(velocities, args.bins)
            unweighted_pdf = histogram_pdf(velocities, edges)
            growing = matched & np.isfinite(mdots) & (mdots > 0)
            weighted_pdf = histogram_pdf(
                velocities[growing], edges, mdots[growing]
            )
            if args.force or not (png_path.exists() and npz_path.exists()):
                growing, weighted_mean = save_snapshot_pdf(
                    output_dir, number,
                    (current_time - injection_time) * sim.code_time_cgs / t_sc_seconds,
                    velocities, masses, sizes, mdots, matched, edges,
                    unweighted_pdf, weighted_pdf,
                )
            else:
                weighted_mean = (
                    float(np.average(velocities[growing], weights=mdots[growing]))
                    if np.any(growing) else np.nan
                )
            summary.append({
                "snapshot": number,
                "time_tsc": (current_time - injection_time)
                * sim.code_time_cgs / t_sc_seconds,
                "delta_time_myr": delta_time_myr,
                "n_clumps": len(velocities),
                "n_overlap_matched": int(matched.sum()),
                "n_positive_mdot": int(growing.sum()),
                "weighted_mean_velocity_kms": weighted_mean,
            })
        previous_labels = labels
        previous_masses = all_masses
        previous_time = current_time
        print(f"Processed {index}/{len(files)}: snapshot {number:05d}", flush=True)

    fields = list(summary[0]) if summary else []
    with (output_dir / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)
    total_clumps, total_growing, combined_mean = save_combined_pdf(
        output_dir, combined_velocities, combined_mdots, args.bins
    )
    print(
        f"Combined PDF: {total_clumps} clump snapshots, "
        f"{total_growing} positive-mdot matched samples, "
        f"weighted mean={combined_mean:.6g} km/s", flush=True,
    )


if __name__ == "__main__":
    main()
