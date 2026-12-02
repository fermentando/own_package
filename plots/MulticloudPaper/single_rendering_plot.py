import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.ticker import LogFormatterMathtext
import os
from read_hdf5 import read_hdf5
import pyvista as pv
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
import seaborn as sns
import cmcrameri.cm as cm

cmap = cm.roma 
spectral = sns.color_palette("flare", as_cmap=True)
colors = [
    (0.4, 0.7, 1.0),     # stronger light blue (less white)
    (0.0, 0.2, 0.5),     # deep blue
    (0.0, 0.0, 0.0),     # black
    (0.5, 0.2, 0.0),     # dark orange
    (1.0, 0.8, 0.2)      # bright yellow
]

custom_cmap = LinearSegmentedColormap.from_list("stronger_blue_black_orange_yellow", colors)


plt.style.use("custom_plot")

# Select what to render: "density", "turbulent_velocity", or "temperature"
render_quantity = "density"


def detect_cold_box(temp, threshold=1e4, padding=5):
    cold_mask = temp < threshold
    coords = np.argwhere(cold_mask)
    if coords.size == 0:
        raise ValueError("No cold gas found.")
    zmin, ymin, xmin = coords.min(axis=0)
    zmax, ymax, xmax = coords.max(axis=0)
    shape = temp.shape
    return (
        (max(zmin - padding, 0), min(zmax + padding, shape[0])),
        (max(ymin - padding, 0), min(ymax + padding, shape[1])),
        (max(xmin - padding, 0), min(xmax + padding, shape[2]))
    )

# File paths
file_paths = [
    '/viper/ptmp2/ferhi/LEGACY/d3rcrit/10kc/fv01/out/parthenon.prim.00006.phdf',
    #'/viper/ptmp2/ferhi/d3rcrit/kc/fv01_v2/out/parthenon.prim.00000.phdf',
    #'/viper/ptmp2/ferhi/d3rcrit/01kc/fv01/out/parthenon.prim.00000.phdf'
]



opacity = [0.05, 0.05, 0.05, 0.1, 0.5, 0.8]  # Automatically spread over scalar range
# Define colors as RGB tuples (normalized 0 to 1)
metallic_yellow = (1.0, 0.9, 0.4)  # light golden yellow
metallic_blue = (0.2, 0.4, 0.6)     # cool silvery blue

metallic_cmap = LinearSegmentedColormap.from_list(
    "metallic_yellow_blue",
    [metallic_yellow, metallic_blue]
)
# --- Black -> Cool Green -> Metallic Pink ---
cool_green = (0.2, 0.85, 0.65)      # minty metallic green
metallic_pink = (0.9, 0.45, 0.75)   # soft metallic pink
black = (0.0, 0.0, 0.0)
# Custom interface colormap
interface_cmap = LinearSegmentedColormap.from_list(
    "black_blue_pink_white",
    [
        (0.00, (0.0, 0.0, 0.0)),   # black
        (0.15, (0.0, 0.0, 0.0)),   # keep low values black longer

        (0.40, (0.05, 0.15, 0.8)), # electric blue
        (0.70, (0.85, 0.2, 0.75)), # vivid pink

        (1.00, (1.0, 1.0, 1.0)),   # white highlights
    ]
)

# ---------------------------------------------------
# BLACK -> ORANGE -> METALLIC RED -> ORANGE -> BLACK
# ---------------------------------------------------

deep_black = (0.0, 0.0, 0.0)

burnt_orange = (0.95, 0.45, 0.08)
bright_orange = (1.0, 0.62, 0.15)

metallic_red = (0.85, 0.12, 0.18)

metallic_fire_cmap = LinearSegmentedColormap.from_list(
    "metallic_fire",
    [
        (0.00, deep_black),

        # slowly emerge from black
        (0.18, (0.15, 0.04, 0.02)),

        # orange glow region
        (0.35, burnt_orange),
        (0.45, bright_orange),

        # bright metallic red center peak
        (0.50, metallic_red),

        # symmetric falloff
        (0.55, bright_orange),
        (0.65, burnt_orange),

        # fade back to black
        (0.82, (0.15, 0.04, 0.02)),
        (1.00, deep_black),
    ]
)
dark_red   = (0.20, 0.00, 0.00)
glow_red   = (0.95, 0.08, 0.12)

hot_white  = (1.0, 1.0, 1.0)

white_core_red_glow_cmap = LinearSegmentedColormap.from_list(
    "white_core_red_glow",
    [
        (0.00, deep_black),

        # subtle emergence from black
        (0.18, dark_red),

        # strong red glow
        (0.38, glow_red),

        # bright white metallic core
        (0.50, hot_white),

        # symmetric falloff
        (0.62, glow_red),
        (0.82, dark_red),

        # fade back into black
        (1.00, deep_black),
    ]
)

# ---------------------------------------------------
# BLACK -> GREEN GLOW -> WHITE PEAK -> GREEN GLOW -> BLACK
# ---------------------------------------------------

deep_black = (0.0, 0.0, 0.0)

dark_green  = (0.00, 0.10, 0.02)
glow_green  = (0.10, 0.95, 0.35)

hot_white   = (1.0, 1.0, 1.0)

white_core_green_glow_cmap = LinearSegmentedColormap.from_list(
    "white_core_green_glow",
    [
        (0.00, deep_black),

        # subtle emergence from black
        (0.18, dark_green),

        # strong green glow
        (0.38, glow_green),

        # bright white core
        (0.50, hot_white),

        # symmetric falloff
        (0.62, glow_green),
        (0.82, dark_green),

        # fade back into black
        (1.00, deep_black),
    ]
)


def save_horizontal_colorbar(cmap, vmin, vmax, label, output_name, log_scale=False, ticks=None):
    fig, ax = plt.subplots(figsize=(8, 1.4))
    norm = mcolors.LogNorm(vmin=vmin, vmax=vmax) if log_scale else mcolors.Normalize(vmin=vmin, vmax=vmax)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=ax, orientation="horizontal")
    if ticks is not None:
        cbar.set_ticks(ticks)
    if log_scale:
        cbar.ax.xaxis.set_major_formatter(LogFormatterMathtext())
    cbar.set_label(label)
    cbar.ax.xaxis.label.set_color("white")
    cbar.ax.tick_params(axis="x", colors="white", which="both")
    cbar.outline.set_edgecolor("white")
    cbar.outline.set_linewidth(1.0)
    cbar.ax.grid(False)
    cbar.ax.xaxis.grid(False, which="major")
    cbar.ax.xaxis.grid(False, which="minor")
    fig.tight_layout()
    fig.savefig(output_name, dpi=400, transparent=True)
    plt.close(fig)


# Standalone horizontal colorbars for paper annotations
custom_map = custom_cmap
white_core_red_map = white_core_red_glow_cmap

save_horizontal_colorbar(
    white_core_red_map,
    0.1,
    10.0,
    r"$T/T_\mathrm{warm}$",
    "colorbar_white_core_red.png",
    log_scale=True,
    ticks=[0.1, 1.0, 10.0]
)

save_horizontal_colorbar(
    custom_map,
    1.0,
    100.0,
    r"$\rho/\rho_\mathrm{wind}$",
    "colorbar_custom_map.png",
    log_scale=True,
    ticks=[1.0, 10.0, 100.0],
)

save_horizontal_colorbar(
    interface_cmap,
    0.0,
    2.0,
    r"$v_\mathrm{turb}/c_\mathrm{s,cold}$",
    "colorbar_interface_map.png",
)

if True:

    print("Detecting cold gas region...")
    fields_to_read = ['T', 'rho']
    if render_quantity == "turbulent_velocity":
        fields_to_read.extend(['vel1', 'vel3'])

    data0 = read_hdf5(file_paths[0], fields=fields_to_read, n_jobs=4)
    zrange, yrange, xrange_ = detect_cold_box(data0['T'], threshold=3e4, padding=5)

    xs = slice(xrange_[0], xrange_[1])
    ys = slice(yrange[0] - 100, yrange[1] // 2 - 100)
    zs = slice(zrange[0], zrange[1])

    rho = data0['rho'][xs, ys, zs]

    if render_quantity == "density":
        render_data = np.log10(rho)
        clim = [-25.4, -23.8]#[-26.4, -24.4]
        output_name = "multicloud_rendering_density.png"
    elif render_quantity == "turbulent_velocity":
        velx = data0['vel1'][xs, ys, zs]
        velz = data0['vel3'][xs, ys, zs]
        # v_turb = (3/2) * sqrt(vx^2 + vz^2)
        render_data = 1.5 * np.sqrt(velx**2 + velz**2)
        # Robust limits for potentially broad velocity distributions
        clim = np.quantile(render_data, [0.05, 0.95]).tolist()
        output_name = "multicloud_rendering_turbulent_velocity.png"
    elif render_quantity == "temperature":
        temp = data0['T'][xs, ys, zs]
        render_data = np.clip(temp, 1e4, 1e6)
        clim = [1e4, 1e6]
        output_name = "multicloud_rendering_temperature.png"
    else:
        raise ValueError(
            f"Unknown render_quantity='{render_quantity}'. "
            "Use 'density', 'turbulent_velocity', or 'temperature'."
        )

    xmin, xmax = 0, rho.shape[0]
    ymin, ymax = 0, rho.shape[1]
    zmin, zmax = 0, rho.shape[2]
    centre = tuple([s // 2 for s in rho.shape])
    cn1, cn2, cn3 = centre
    eye0 = (cn1 - 2 * rho.shape[2], cn2 - 10 * rho.shape[2], cn3 - 20 * rho.shape[2])
    bounds = (xmin, xmax, ymin, ymax, zmin, zmax)

    pl = pv.Plotter(off_screen=True)
    box = pv.Box(bounds=bounds)
    actor = pl.add_volume(render_data, scalars="values", cmap="berlin", clim=clim, opacity=opacity, show_scalar_bar=False)
    pl.add_mesh(box, color="black", style="wireframe", line_width=2)
    pl.set_background(None, top=None)
    pl.camera_position = [eye0, (cn1 , cn2 , cn3), (1, 0, 0)]
    # Fit camera tightly to your data bounds
    #pl.reset_camera(bounds=bounds)
    pl.camera.zoom(3)

    actor.GetProperty().SetInterpolationTypeToLinear()

    pl.screenshot(
        output_name,
        window_size=[3000, 800],
        scale=8,   # → 10k × 6k final
        transparent_background=True
    )


