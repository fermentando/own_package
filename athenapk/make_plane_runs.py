#!/usr/bin/env python3
"""Create the (xi, M Fr/(r_c/L)^{1/3}) plane runs from an existing stratified-box run.

Each run copies strat.in and slurm from a template run, sets the base parameters
(box scaled to r_cloud, cloud size and height, cooling normalisation, kpeak,
Mach_drive and a matching <modes> block), then runs ``adjust_ics.py check`` in the
new directory so that StratifiedBox derives accel_rms, corr_time, the injection
time, tlim, output cadences and the sponge exactly as for the existing runs.

Pilot runs drive turbulence only (no cloud, no cooling) to measure the injection
Mach number reached for a given kpeak and Mach_drive.

The template directory is only read, never instantiated with StratifiedBox
(which rewrites strat.in on load).
"""
from __future__ import annotations

import argparse
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import utils as ut

ADJUST_ICS = Path(__file__).resolve().parent / "adjust_ics.py"
DEFAULT_ROOT = Path("/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100")
DEFAULT_TEMPLATE = DEFAULT_ROOT / "m0.8" / "r500"

# Box in units of r_cloud, as in every existing run: L_x1 = L_x3 = 48 r_c, x2 in [28, 124] r_c.
BOX_HALF_WIDTH = 24.0
BOX_X2 = (28.0, 124.0)

# Cloud-size families, copied from the existing runs that define them.
FAMILIES = {
    # m0.8/r500
    "r500": {"r_cloud": 500.0, "loc_y": 49565.670090989865, "lambda_units_cgs": 1.0},
    # m0.8/r50
    "r50": {"r_cloud": 50.0, "loc_y": 5240.0, "lambda_units_cgs": 1575.7900812941812},
    # m0.5/r10 (r_cloud = 5 pc despite the directory name)
    "r10": {"r_cloud": 5.0, "loc_y": 390.0, "lambda_units_cgs": 784.919273414139},
}

PILOT_EDDY_TIMES = 40.0       # pilot length, as the injection time of m2/r500_Fr0p1_v2
PILOT_HDF5_EDDY_TIMES = 5.0   # primitive snapshot cadence during pilots
PILOT_RESTART_EDDY_TIMES = 4.0  # restart cadence: production restarts inject from one of these
PILOT_TIME_LIMIT = "04:00:00"   # ~13 s per code time unit before injection (m2/r500_Fr0p1_v2)

# label, family, kpeak, Mach_drive, target measured Mach, pilot
RUNS = [
    ("A1", "r10", 1.5, 0.44, 0.43, False),
    ("A2", "r10", 3.0, 0.36, 0.30, False),
    ("A3", "r10", 4.0, 0.32, 0.25, False),
    ("C1", "r500", 1.5, 0.74, 0.65, False),
    ("C2", "r500", 4.0, 0.93, 0.65, False),
    ("B1", "r500", 6.0, 1.28, 0.82, True),
    ("B2", "r500", 12.0, 1.07, 0.59, True),
    ("B3", "r500", 24.0, 0.89, 0.42, True),
    # Coverage runs (mach_support_regime_plane.py --coverage 12). Mach_drive inverts the
    # measured-vs-driven Mach curve of the kpeak = 2 runs, scaled by (kpeak/2)^-0.224.
    # Measured Mach saturates near 1.5 at kpeak = 2 even for Mach_drive = 3, so the M = 1.5
    # targets at kpeak >= 4 are pilots at Mach_drive = 3 to find the highest reachable Mach.
    ("N1", "r10", 24.0, 3.0, 1.5, True),
    ("N2", "r50", 12.0, 3.0, 1.5, True),
    ("N3", "r10", 4.0, 3.0, 1.5, True),
    ("N4", "r10", 2.0, 1.25, 1.0, False),
    ("N5", "r50", 6.0, 1.75, 1.0, True),
    ("N6", "r10", 1.5, 0.21, 0.2, False),
    ("N7", "r10", 1.5, 0.10, 0.1, False),
    ("N8", "r500", 6.0, 0.14, 0.1, False),  # a 40 t_eddy pilot would take ~26 h at M = 0.1
    ("N9", "r50", 1.5, 0.16, 0.15, False),
    ("N10", "r500", 24.0, 3.0, 1.5, True),
    ("N11", "r50", 6.0, 1.02, 0.65, True),
    ("N12", "r50", 1.5, 0.48, 0.45, False),
]


# L_drive scan: r500 cloud, box and resolution fixed; kpeak varies L_drive and the surface
# density scales with kpeak so that H/L_drive = 5.77 stays fixed (Sigma = 6.25 kpeak; H = 6.92 kpc
# at Sigma = 125). Mach_drive = 0.5 / (measured/driven ratio at that kpeak) targets M_inj = 0.5.
LDRIVE_ROOT = Path("/viper/ptmp/ferhi/InfallTurbulent/varying_Ldrive")
# label, kpeak, Mach_drive, surface density, slurm time (4 t_eddy takes ~3 h at kpeak 1.5)
LDRIVE_RUNS = [
    ("L1", 1.5, 0.63, 9.375, "06:00:00"),
    ("L2", 2.0, 0.57, 12.5, "06:00:00"),
    ("L3", 4.0, 0.53, 25.0, "04:00:00"),
    ("L4", 8.0, 0.58, 50.0, "04:00:00"),
    ("L5", 16.0, 0.64, 100.0, "04:00:00"),
    ("L6", 24.0, 0.66, 150.0, "04:00:00"),
]


def ldrive_run_name(kpeak, mach_drive):
    return f"m{mach_drive:g}/k{kpeak_tag(kpeak)}"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Where run directories are created")
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--only", nargs="+", help="Labels to create (default: all)")
    parser.add_argument("--max-modes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20190729, help="Seed for the mode sample")
    parser.add_argument("--ldrive", action="store_true",
                        help="Build the L_drive scan (LDRIVE_RUNS) in LDRIVE_ROOT instead of RUNS")
    parser.add_argument("--custom", nargs=4, metavar=("FAMILY", "KPEAK", "MACH_DRIVE", "NAME"),
                        help="Build a single run with these parameters instead of RUNS")
    return parser.parse_args()


def kpeak_tag(kpeak):
    return f"{kpeak:g}".replace(".", "p")


def run_name(label, family, kpeak, mach_drive, pilot):
    name = f"m{mach_drive:g}/{family}_k{kpeak_tag(kpeak)}"
    return name + "_pilot" if pilot else name


def driving_modes(kpeak, max_modes, seed):
    """All positive-power wavevectors of AthenaPK's forcing spectrum, sampled down to max_modes.

    Follows athenapk inputs/generate_fmturb_modes.py, with k_low = max(1, kpeak//2),
    |k| < sqrt(2) kpeak (where the forcing power vanishes) and zero-power modes dropped.
    """
    k_high = int(np.floor(np.sqrt(2.0) * kpeak))
    k_low = max(1, int(kpeak // 2))
    modes = []
    for i in range(k_high + 1):
        for j in range(-k_high, k_high + 1):
            for k in range(-k_high, k_high + 1):
                k_mag = np.sqrt(i * i + j * j + k * k)
                if k_mag < k_low:
                    continue
                if (k_mag / kpeak) ** 2 * (2.0 - (k_mag / kpeak) ** 2) <= 1e-9:
                    continue
                if i == 0 and (0, -j, -k) in modes:
                    continue
                modes.append((i, j, k))
    if len(modes) > max_modes:
        modes = random.Random(seed).sample(modes, k=max_modes)
    return modes


def write_strat_in(path, family, kpeak, mach_drive, modes, surface_density=None):
    reader = ut.AthenaPKInputFileReader(str(path))
    if surface_density is not None:
        reader.set_("problem/stratified_box", "surface_density", surface_density)
    r_cloud = family["r_cloud"]
    for axis in ("x1", "x3"):
        reader.set_("parthenon/mesh", f"{axis}min", -BOX_HALF_WIDTH * r_cloud)
        reader.set_("parthenon/mesh", f"{axis}max", BOX_HALF_WIDTH * r_cloud)
    reader.set_("parthenon/mesh", "x2min", BOX_X2[0] * r_cloud)
    reader.set_("parthenon/mesh", "x2max", BOX_X2[1] * r_cloud)
    reader.set_("problem/stratified_box", "r_cloud_inserted", r_cloud)
    reader.set_("problem/stratified_box", "loc_cloud_inserted", [0, family["loc_y"], 0])
    reader.set_("cooling", "lambda_units_cgs", family["lambda_units_cgs"])
    reader.set_("problem/turbulence", "kpeak", float(kpeak))
    reader.set_("problem/turbulence", "Mach_drive", mach_drive)
    reader.set_("problem/turbulence", "num_modes", len(modes))
    reader.params["modes"] = {
        f"k_{index}_{component}": f"{value:+d}"
        for index, mode in enumerate(modes, start=1)
        for component, value in enumerate(mode)
    }
    reader.save()


def set_slurm(path, job_name, srun_args, time_limit=None):
    text = path.read_text()
    text, count = re.subn(r"^(#SBATCH\s+-J\s+)\S+.*$", rf"\g<1>{job_name}", text, count=1, flags=re.M)
    if count != 1:
        raise ValueError(f"No '#SBATCH -J' line in {path}")
    if time_limit:
        text, count = re.subn(r"^(#SBATCH\s+--time=)\S+", rf"\g<1>{time_limit}", text, count=1, flags=re.M)
        if count != 1:
            raise ValueError(f"No '#SBATCH --time' line in {path}")
    text, count = re.subn(r"^(\s*srun\s+\$bin\s+).*$", rf"\g<1>{srun_args}", text, count=1, flags=re.M)
    if count != 1:
        raise ValueError(f"No 'srun $bin' line in {path}")
    path.write_text(text)


def run_check(run_dir):
    result = subprocess.run(
        [sys.executable, str(ADJUST_ICS), "check"], cwd=run_dir,
        capture_output=True, text=True,
    )
    (run_dir / "check.log").write_text(result.stdout + result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"adjust_ics.py check failed in {run_dir}:\n{result.stderr}")


def build(root, template, name, family_name, kpeak, mach_drive, pilot, max_modes, seed,
          surface_density=None, time_limit=None, job_name=None):
    run_dir = root / name
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} already exists")
    run_dir.mkdir(parents=True)
    shutil.copy2(template / "strat.in", run_dir / "strat.in")
    shutil.copy2(template / "slurm", run_dir / "slurm")

    modes = driving_modes(kpeak, max_modes, seed)
    write_strat_in(run_dir / "strat.in", FAMILIES[family_name], kpeak, mach_drive, modes, surface_density)
    run_check(run_dir)

    job_name = job_name or f"{family_name}k{kpeak_tag(kpeak)}m{mach_drive:g}" + ("P" if pilot else "")
    srun_args = "-i strat.in -d out"
    if pilot:
        t_eddy = float(ut.AthenaPKInputFileReader(str(run_dir / "strat.in")).get("problem/turbulence", "corr_time"))
        srun_args = (
            "-i strat.in"
            " problem/stratified_box/inject_once_at_time=-1"
            " cooling/start_time=1e30"
            f" parthenon/time/tlim={PILOT_EDDY_TIMES * t_eddy:.10g}"
            f" parthenon/output2/dt={PILOT_HDF5_EDDY_TIMES * t_eddy:.10g}"
            f" parthenon/output3/dt={PILOT_RESTART_EDDY_TIMES * t_eddy:.10g}"
            " -d out"
        )
    set_slurm(run_dir / "slurm", job_name, srun_args, PILOT_TIME_LIMIT if pilot else time_limit)
    return run_dir, len(modes)


def main():
    args = parse_args()
    template = args.template.resolve()
    if args.ldrive:
        for label, kpeak, mach_drive, surface_density, time_limit in LDRIVE_RUNS:
            if args.only and label not in args.only:
                continue
            run_dir, n_modes = build(
                LDRIVE_ROOT if args.root == DEFAULT_ROOT else args.root, template,
                ldrive_run_name(kpeak, mach_drive), "r500", kpeak, mach_drive, False,
                args.max_modes, args.seed, surface_density=surface_density, time_limit=time_limit,
                job_name=f"Ldk{kpeak_tag(kpeak)}m{mach_drive:g}",
            )
            print(f"{label}: {run_dir} ({n_modes} modes, Sigma={surface_density:g})")
        return
    if args.custom:
        family_name, kpeak, mach_drive, name = args.custom
        runs = [(name, family_name, float(kpeak), float(mach_drive), False, name)]
    else:
        runs = [
            (label, family, kpeak, mach_drive, pilot, run_name(label, family, kpeak, mach_drive, pilot))
            for label, family, kpeak, mach_drive, _, pilot in RUNS
            if not args.only or label in args.only
        ]
    for label, family_name, kpeak, mach_drive, pilot, name in runs:
        run_dir, n_modes = build(
            args.root, template, name, family_name, kpeak, mach_drive, pilot, args.max_modes, args.seed,
        )
        print(f"{label}: {run_dir} ({n_modes} modes{', pilot' if pilot else ''})")


if __name__ == "__main__":
    main()
