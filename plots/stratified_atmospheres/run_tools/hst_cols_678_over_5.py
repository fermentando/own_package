#!/usr/bin/env python3
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Plot HST columns 6, 7, and 8 divided by column 5 versus "
            "column 1 time. Column numbers are 1-based."
        )
    )
    parser.add_argument(
        "--hst",
        default=os.path.join("out", "parthenon.out1.hst"),
        help="HST file path. Default: out/parthenon.out1.hst",
    )
    parser.add_argument(
        "--output",
        default="hst_cols_678_over_5.png",
        help="Output plot path. Default: hst_cols_678_over_5.png",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    data = np.loadtxt(args.hst)
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] < 8:
        raise SystemExit(f"Expected at least 8 columns in {args.hst}, found {data.shape[1]}.")

    time = data[:, 0]
    denom = data[:, 4]

    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    for col in (5, 6, 7):
        with np.errstate(divide="ignore", invalid="ignore"):
            y = data[:, col] / denom
        ax.plot(time, y, label=f"col {col + 1} / col 5")

    ax.set_xlabel("time [column 1]")
    ax.set_ylabel("value / column 5")
    ax.legend()
    fig.savefig(args.output, dpi=200)
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
