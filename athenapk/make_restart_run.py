#!/usr/bin/env python3
"""Create a restarted AthenaPK run directory with a changed cooling lambda."""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path


DEFAULT_RESTART = "parthenon.restart.00004.rhdf"


def lambda_tag(value: str) -> str:
    tag = value.strip().replace("+", "")
    tag = tag.replace("-", "m").replace(".", "p")
    return re.sub(r"[^A-Za-z0-9_]+", "", tag)


def update_slurm(text: str, restart_name: str, lambda_value: str, job_suffix: str) -> str:
    srun_re = re.compile(r"^(?P<prefix>\s*srun\s+\$bin\s+).*$", re.MULTILINE)
    job_re = re.compile(r"^(?P<prefix>#SBATCH\s+-J\s+)(?P<name>\S+).*$", re.MULTILINE)
    time_re = re.compile(r"^(?P<prefix>#SBATCH\s+--time=).*", re.MULTILINE)

    text, srun_count = srun_re.subn(
        rf"\g<prefix>-r {restart_name} cooling/lambda_units_cgs={lambda_value} -d out",
        text,
        count=1,
    )
    if srun_count != 1:
        raise ValueError("Expected exactly one 'srun $bin ...' line in slurm.")

    def replace_job(match: re.Match[str]) -> str:
        old_name = match.group("name")
        new_name = f"{old_name}_{job_suffix}"
        return f"{match.group('prefix')}{new_name[:128]}"

    text, job_count = job_re.subn(replace_job, text, count=1)
    if job_count != 1:
        raise ValueError("Expected exactly one '#SBATCH -J ...' line in slurm.")

    text, time_count = time_re.subn(rf"\g<prefix>00:30:00", text, count=1)
    if time_count != 1:
        raise ValueError("Expected exactly one '#SBATCH --time=...' line in slurm.")

    return text


def copy_inputs(src: Path, dst: Path) -> None:
    in_files = sorted(src.glob("*.in"))
    if not in_files:
        raise FileNotFoundError(f"No *.in file found in {src}")

    for in_file in in_files:
        shutil.copy2(in_file, dst / in_file.name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Copy a simulation directory setup and rewrite slurm to restart from "
            f"out/{DEFAULT_RESTART} with a new cooling/lambda_units_cgs value."
        )
    )
    parser.add_argument("sim_dir", type=Path, help="Simulation directory to copy from.")
    parser.add_argument("lambda_units_cgs", help="New cooling/lambda_units_cgs value.")
    parser.add_argument(
        "--new-dir",
        type=Path,
        help="Destination directory. Default: sibling named <sim_dir>_lambda<VALUE>.",
    )
    parser.add_argument(
        "--restart",
        default=DEFAULT_RESTART,
        help=f"Restart filename inside out/. Default: {DEFAULT_RESTART}.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow writing into an existing destination directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    src = args.sim_dir.expanduser().resolve()
    if not src.is_dir():
        raise NotADirectoryError(src)

    restart_src = src / "out" / args.restart
    if not restart_src.is_file():
        raise FileNotFoundError(restart_src)

    tag = f"lambda{lambda_tag(args.lambda_units_cgs)}"
    dst = args.new_dir.expanduser() if args.new_dir else src.with_name(f"{src.name}_{tag}")
    dst = dst.resolve()

    if dst.exists() and not args.force:
        raise FileExistsError(f"{dst} already exists. Use --force or --new-dir.")
    dst.mkdir(parents=True, exist_ok=args.force)
    (dst / "out").mkdir(exist_ok=True)

    copy_inputs(src, dst)
    shutil.copy2(restart_src, dst / args.restart)

    slurm_src = src / "slurm"
    if not slurm_src.is_file():
        raise FileNotFoundError(slurm_src)

    slurm_text = slurm_src.read_text()
    slurm_text = update_slurm(slurm_text, args.restart, args.lambda_units_cgs, tag)
    (dst / "slurm").write_text(slurm_text)

    print(dst)


if __name__ == "__main__":
    main()
