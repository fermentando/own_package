#!/usr/bin/env python3
"""Generate an AthenaPK ``<modes>`` block for few-mode turbulence driving."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def random_driving_modes(num_modes: int, kpeak: float, seed: int = 20190729) -> np.ndarray:
    """Generate random integer modes using AthenaPK's acceptance conditions."""
    rng = np.random.default_rng(seed)
    k_low = np.floor(kpeak / 2.0)
    k_high = int(np.ceil(2.0 * kpeak))
    modes: list[tuple[int, int, int]] = []

    for _ in range(1_000_000):
        if len(modes) == num_modes:
            return np.asarray(modes, dtype=int)

        mode = tuple(int(x) for x in rng.integers(-k_high, k_high + 1, size=3))
        kmag = np.linalg.norm(mode)
        amplitude = (kmag / kpeak) ** 2 * (2.0 - (kmag / kpeak) ** 2)

        # AthenaPK uses an explicit symmetric complex-to-real transform, so kx >= 0.
        if amplitude < 0.0 or kmag < k_low or kmag > k_high or mode[0] < 0:
            continue
        if mode in modes:
            continue

        # AthenaPK rejects the Hermitian partner explicitly only in the kx=0 plane.
        if mode[0] == 0 and (0, -mode[1], -mode[2]) in modes:
            continue

        modes.append(mode)

    raise RuntimeError(f"Could not generate {num_modes} modes after 1,000,000 attempts")


def format_modes(modes: np.ndarray) -> str:
    lines = ["<modes>"]
    for index, mode in enumerate(modes, start=1):
        for component, value in enumerate(mode):
            lines.append(f"k_{index}_{component} = {value:+d}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kpeak", type=float, required=True)
    parser.add_argument("--num-modes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20190729)
    parser.add_argument("--output", type=Path, help="Write the modes block to this file")
    args = parser.parse_args()

    block = format_modes(random_driving_modes(args.num_modes, args.kpeak, args.seed))
    if args.output:
        args.output.write_text(block)
    else:
        print(block, end="")


if __name__ == "__main__":
    main()
