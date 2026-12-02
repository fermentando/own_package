#!/usr/bin/env python3
"""Average infall speed versus injection Mach for two cloud-radius classes."""

import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import os
import re

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

from mass_mdot_by_injection_mach import (
    blob_injection_time,
    first_index_at_or_after,
    finite_mean_error,
    load_sim,
    mach_at_injection,
    read_hst,
)


DEFAULT_PATHS = "/viper/ptmp/ferhi/InfallTurbulent/mach_dependence.txt"
DEFAULT_OUTPUT = str(figure_dir(__file__) / "average_infall_velocity_vs_injection_mach.png")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths_file", nargs="?", default=DEFAULT_PATHS)
    parser.add_argument("-o", "--output", default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--time-min", type=float, default=0.0,
        help="Minimum post-injection t/t_sc (default: 0).",
    )
    parser.add_argument(
        "--time-max", type=float, default=None,
        help="Maximum post-injection t/t_sc (default: use the entire run).",
    )
    parser.add_argument(
        "--active-only",
        action="store_true",
        help="Ignore commented absolute paths (by default they are included).",
    )
    return parser.parse_args()


def read_all_run_paths(filename, include_commented=True):
    """Read absolute paths; optionally include lines written as '#/path'."""
    paths = []
    with open(filename) as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                if not include_commented:
                    continue
                line = line[1:].strip()
            if line.startswith("/"):
                paths.append(line)
    return list(dict.fromkeys(paths))


def radius_class(run):
    """Return the requested broad radius class or None."""
    for part in reversed(run.rstrip("/").split("/")):
        match = re.fullmatch(r"(r(?:500|50|10))(?:_.+)?", part)
        if match:
            return "r500" if match.group(1) == "r500" else "r50/r10"
    return None


def extract_point(run, time_min, time_max):
    sim = load_sim(run)
    data = read_hst(run)
    injection_time, source = blob_injection_time(run, sim)
    idx0 = first_index_at_or_after(data[:, 0], injection_time)

    mass = data[idx0:, 10]
    code_velocity_kms = sim.code_length_cgs / sim.code_time_cgs / 1e5
    # This is the mass-weighted cold-gas y velocity used in mass_mdot; the
    # minus sign makes downward/infalling motion positive.
    infall_velocity = -(data[idx0:, 13] / mass) * code_velocity_kms

    time_code = data[idx0:, 0] - injection_time
    time_myr = time_code * sim.code_time_cgs / u.Myr.to("s")
    t_sc = sim._get_c_s(sim.T_base) / sim.g
    time_tsc = time_myr / ((t_sc * u.s).to(u.Myr).value)
    mask = (time_tsc >= time_min) & np.isfinite(infall_velocity)
    if time_max is not None:
        mask &= time_tsc <= time_max
    if np.count_nonzero(mask) < 2:
        interval = f"t/t_sc >= {time_min:g}"
        if time_max is not None:
            interval += f" and <= {time_max:g}"
        raise ValueError(f"fewer than two samples with {interval}")

    mean_velocity, error_velocity = finite_mean_error(infall_velocity[mask])
    mach = mach_at_injection(data, sim, injection_time)
    return {
        "run": run,
        "class": radius_class(run),
        "mach": mach,
        "velocity": mean_velocity,
        "error": error_velocity,
        "samples": int(np.count_nonzero(mask)),
        "injection_source": source,
    }


def main():
    args = parse_args()
    runs = read_all_run_paths(args.paths_file, include_commented=not args.active_only)
    results = []
    for run in runs:
        group = radius_class(run)
        if group is None:
            continue
        try:
            result = extract_point(run, args.time_min, args.time_max)
        except Exception as exc:
            print(f"Skipping {run}: {exc}")
            continue
        results.append(result)
        print(
            f"{group:7s} Mach={result['mach']:.5g}  "
            f"<v_infall>={result['velocity']:.5g} +/- {result['error']:.3g} km/s  "
            f"N={result['samples']}  {run}"
        )

    if not results:
        raise SystemExit("No valid r500 or r50/r10 runs were found")

    fig, ax = plt.subplots(figsize=(7.2, 5.3))
    styles = {
        "r500": dict(color="tab:blue", marker="o", label=r"$r500$"),
        "r50/r10": dict(color="tab:orange", marker="s", label=r"$r50/r10$"),
    }
    for group in ("r500", "r50/r10"):
        points = sorted(
            (result for result in results if result["class"] == group),
            key=lambda result: result["mach"],
        )
        if not points:
            continue
        ax.errorbar(
            [point["mach"] for point in points],
            [point["velocity"] for point in points],
            yerr=[point["error"] for point in points],
            linestyle="none",
            markersize=7,
            capsize=3,
            elinewidth=1.2,
            markeredgecolor="black",
            markeredgewidth=0.6,
            **styles[group],
        )

    ax.set_xlabel(r"Injection Mach number, $\mathcal{M}_{\rm inj}$")
    ax.set_ylabel(r"Average infalling velocity [km s$^{-1}$]")
    ax.axhline(0, color="0.4", linewidth=0.8, alpha=0.6)
    ax.grid(alpha=0.25)
    ax.legend(title="Cloud-radius class")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
