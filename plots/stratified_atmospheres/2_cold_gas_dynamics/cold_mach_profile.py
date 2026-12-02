#!/usr/bin/env python3
"""Plot the cold-mass-weighted Mach number as a function of height."""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PLOTS_DIR = Path(__file__).resolve().parents[1]
ATHENAPK_DIR = PLOTS_DIR.parents[1] / "athenapk"
for directory in (PLOTS_DIR, ATHENAPK_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from read_hdf5 import read_hdf5


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "files",
        nargs="+",
        type=Path,
        help="AthenaPK parthenon.prim.*.phdf snapshot files.",
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        default=None,
        help="strat.in/turbulence.in used by read_hdf5 (normally auto-detected).",
    )
    parser.add_argument(
        "--temp-cut",
        type=float,
        default=5.0e5,
        help="Maximum cold-gas temperature in K (default: 5e5).",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Workers passed to read_hdf5 (default: 1).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("cold_mach_vs_height.png"),
    )
    parser.add_argument("--title", default=None)
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def find_input_file(snapshot):
    """Find the run input file for a snapshot in RUN/out/."""
    run_dir = snapshot.resolve().parent.parent
    for name in ("strat.in", "turbulence.in"):
        candidate = run_dir / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no strat.in or turbulence.in found under {run_dir}")


def layer_centers(input_file, ny):
    """Return x2 cell centers in simulation length units."""
    import utils as ut

    reader = ut.AthenaPKInputFileReader(str(input_file))
    ymin = float(reader.get("parthenon/mesh", "x2min"))
    ymax = float(reader.get("parthenon/mesh", "x2max"))
    return ymin + (np.arange(ny) + 0.5) * (ymax - ymin) / ny


def snapshot_profile(snapshot, input_file, temp_cut, n_jobs):
    import utils as ut

    reader = ut.AthenaPKInputFileReader(str(input_file))
    gamma = float(reader.get("hydro", "gamma"))
    helium_mass_fraction = float(reader.get("hydro", "He_mass_fraction"))
    mu = 1.0 / (2.0 * (1.0 - helium_mass_fraction) + 0.75 * helium_mass_fraction)
    mbar = mu * ut.constants.uam
    data = read_hdf5(
        str(snapshot),
        fields=["rho", "T", "vel1", "vel2", "vel3"],
        n_jobs=n_jobs,
        filepath=str(input_file),
    )
    rho = np.asarray(data["rho"])
    temperature = np.asarray(data["T"])
    speed = np.sqrt(
        np.asarray(data["vel1"]) ** 2
        + np.asarray(data["vel2"]) ** 2
        + np.asarray(data["vel3"]) ** 2
    )
    sound_speed = np.sqrt(gamma * ut.constants.kb * temperature / mbar)
    mach = speed / sound_speed
    cold = (temperature < temp_cut) & np.isfinite(mach) & (rho > 0.0)

    # read_hdf5 arrays use (x1, x2, x3); sum over each horizontal x1-x3 plane.
    cold_mass_weight = np.where(cold, rho, 0.0)
    mass_by_height = np.sum(cold_mass_weight, axis=(0, 2))
    mach_mass_by_height = np.sum(
        np.where(cold, rho * mach, 0.0), axis=(0, 2)
    )
    return mass_by_height, mach_mass_by_height


def main():
    args = parse_args()
    total_mass = None
    total_mach_mass = None
    first_input = None

    for snapshot in args.files:
        if not snapshot.is_file():
            raise FileNotFoundError(snapshot)
        input_file = args.input_file or find_input_file(snapshot)
        first_input = first_input or input_file
        print(f"Processing {snapshot}")
        mass, mach_mass = snapshot_profile(
            snapshot, input_file, args.temp_cut, args.n_jobs
        )
        if total_mass is None:
            total_mass = np.zeros_like(mass, dtype=float)
            total_mach_mass = np.zeros_like(mach_mass, dtype=float)
        if mass.shape != total_mass.shape:
            raise ValueError(f"{snapshot} has a different x2 resolution")
        total_mass += mass
        total_mach_mass += mach_mass

    profile = np.divide(
        total_mach_mass,
        total_mass,
        out=np.full_like(total_mach_mass, np.nan),
        where=total_mass > 0.0,
    )
    height = layer_centers(first_input, profile.size)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(profile, height, linewidth=2)
    ax.set_xlabel("Cold-mass-weighted Mach number")
    ax.set_ylabel("Height $x_2$ [code length]")
    if args.title:
        ax.set_title(args.title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.output, dpi=300)
    print(f"Saved {args.output}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
