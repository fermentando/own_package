"""Make touching density z-projections for LEGACY snapshots 00004--00011."""

import gc
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from plot_2d_image import plot_projection
from read_hdf5 import read_hdf5

BASE = "/viper/ptmp2/ferhi/LEGACY/d3rcrit/10kc/fv01/out"
SNAPSHOTS = range(4, 12)  # 00012 is absent from the directory.
OUTPUT = os.path.join(HERE, "legacy_00004_00011_density_z_projections.png")

# Density map copied verbatim from single_rendering_plot.py.
DENSITY_CMAP = LinearSegmentedColormap.from_list(
    "stronger_blue_black_orange_yellow",
    [(0.4, 0.7, 1.0), (0.0, 0.2, 0.5), (0.0, 0.0, 0.0),
     (0.5, 0.2, 0.0), (1.0, 0.8, 0.2)],
)


def detect_cold_box(temp, threshold=3e4, padding=5):
    coords = np.argwhere(temp < threshold)
    if coords.size == 0:
        raise ValueError("No cold gas found")
    zmin, ymin, xmin = coords.min(axis=0)
    zmax, ymax, xmax = coords.max(axis=0)
    shape = temp.shape
    return (
        (max(zmin - padding, 0), min(zmax + padding, shape[0])),
        (max(ymin - padding, 0), min(ymax + padding, shape[1])),
        (max(xmin - padding, 0), min(xmax + padding, shape[2])),
    )


def main():
    first_filename = os.path.join(BASE, "parthenon.prim.00004.phdf")
    print(f"Reading crop from {os.path.basename(first_filename)}", flush=True)
    first_data = read_hdf5(first_filename, fields=["T", "rho"], n_jobs=4)
    zrange, yrange, xrange = detect_cold_box(first_data["T"])
    crop = (
        slice(xrange[0], xrange[1]),
        slice(yrange[0] - 100, yrange[1] // 2 - 100),
        slice(zrange[0], zrange[1]),
    )

    # A z projection has shape (crop_x, crop_y), displayed as
    # (width, height) = (crop_y, crop_x). Match that pixel aspect exactly.
    first_rho = first_data["rho"][crop]
    panel_height, panel_width = first_rho.shape[:2]
    dpi = 250
    fig, axes = plt.subplots(
        len(SNAPSHOTS), 1,
        figsize=(panel_width / dpi, len(SNAPSHOTS) * panel_height / dpi),
        squeeze=False,
    )

    for row, snap in enumerate(SNAPSHOTS):
        filename = os.path.join(BASE, f"parthenon.prim.{snap:05d}.phdf")
        print(f"[{row + 1}/{len(SNAPSHOTS)}] {os.path.basename(filename)}", flush=True)
        if snap == 4:
            data = first_data
            rho = first_rho
        else:
            data = read_hdf5(filename, fields=["rho"], n_jobs=4)
            rho = data["rho"][crop]
        ax = axes[row, 0]
        plot_projection(
            np.log10(np.clip(rho, 1e-99, None)),
            view_dir=2,
            weight_data=rho,
            color_range=[-26.4, -24.4],
            cmap=DENSITY_CMAP,
            cbar_flag=False,
            new_fig=False,
            ax=ax,
            fig=fig,
            kwargs={"shading": "auto"},
        )
        ax.set_axis_off()
        del data, rho
        gc.collect()

    # Make every image axis touch its neighbors and the canvas edges exactly.
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0, hspace=0, wspace=0)
    fig.savefig(OUTPUT, dpi=dpi, facecolor="white", pad_inches=0)
    plt.close(fig)
    print(f"Saved {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
