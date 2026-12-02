"""Stack fixed-crop density volume renderings viewed along the z axis."""

import gc
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from read_hdf5 import read_hdf5

BASE = "/viper/ptmp2/ferhi/LEGACY/d3rcrit/10kc/fv01/out"
SNAPSHOTS = range(4, 11)
OUTPUT = os.path.join(HERE, "legacy_00004_00011_density_z_renderings.png")

# Requested density colormap; retain the rendering script's opacity transfer.
DENSITY_CMAP = "inferno"
OPACITY = [0.05, 0.05, 0.05, 0.1, 0.5, 0.8]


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


def render_panel(rho, window_size):
    # Transpose x/y so view_xy matches plot_projection's displayed orientation:
    # original axis 1 is horizontal and original axis 0 is vertical.
    density = np.ascontiguousarray(
        np.log10(np.clip(rho, 1e-99, None)).transpose(1, 0, 2)
    )
    plotter = pv.Plotter(off_screen=True, window_size=window_size)
    plotter.set_background("black")
    actor = plotter.add_volume(
        density,
        cmap=DENSITY_CMAP,
        clim=[-25.8, -23.8],
        opacity=OPACITY,
        show_scalar_bar=False,
    )
    actor.GetProperty().SetInterpolationTypeToLinear()
    # Set the orthographic camera explicitly.  reset_camera() deliberately
    # adds padding, which appears as black bands between stacked domains.
    xmin, xmax, ymin, ymax, zmin, zmax = plotter.bounds
    cx, cy, cz = (xmin + xmax) / 2, (ymin + ymax) / 2, (zmin + zmax) / 2
    aspect = window_size[0] / window_size[1]
    plotter.camera.position = (cx, cy, zmax + max(xmax - xmin, ymax - ymin, zmax - zmin))
    plotter.camera.focal_point = (cx, cy, cz)
    plotter.camera.up = (0, 1, 0)
    plotter.camera.parallel_projection = True
    # Fit both dimensions exactly; one of these two constraints reaches each
    # edge, with no arbitrary camera padding.
    plotter.camera.parallel_scale = max(
        (ymax - ymin) / 2,
        (xmax - xmin) / (2 * aspect),
    )
    plotter.reset_camera_clipping_range()
    image = plotter.screenshot(return_img=True)
    plotter.close()
    return image[:, :, :3]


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
    first_rho = first_data["rho"][crop]
    panel_size = (first_rho.shape[1], first_rho.shape[0])
    panels = []

    for row, snap in enumerate(SNAPSHOTS):
        filename = os.path.join(BASE, f"parthenon.prim.{snap:05d}.phdf")
        print(f"[{row + 1}/{len(SNAPSHOTS)}] {os.path.basename(filename)}", flush=True)
        if snap == 4:
            data, rho = first_data, first_rho
        else:
            data = read_hdf5(filename, fields=["rho"], n_jobs=4)
            rho = data["rho"][crop]
        panels.append(render_panel(rho, panel_size))
        del data, rho
        gc.collect()

    combined = np.vstack(panels)
    plt.imsave(OUTPUT, combined)
    print(f"Saved {OUTPUT} at {combined.shape[1]} x {combined.shape[0]} pixels", flush=True)


if __name__ == "__main__":
    main()
