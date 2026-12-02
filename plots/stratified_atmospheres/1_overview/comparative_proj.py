import numpy as np
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import matplotlib.pyplot as plt
import os
import re
import argparse
from read_hdf5 import read_hdf5
from matplotlib.colors import LogNorm
from plot_2d_image import plot_projection
from stratified_box import StratifiedBox
import glob
import seaborn as sns

plt.style.use('custom_plot')
cmap = sns.color_palette("vlag", as_cmap=True)
cmap = sns.color_palette("icefire", as_cmap=True)

parser = argparse.ArgumentParser(description='Compare projected density or temperature fields.')
parser.add_argument(
    '--mode',
    choices=['temperature', 'density'],
    default='temperature',
    help='Quantity to project. Default: temperature.',
)
args = parser.parse_args()

MODE_CONFIG = {
    "temperature": {
        "field": "T",
        "label": r"$T / T_{\min,0}$",
        "save_suffix": "temperature",
    },
    "density": {
        "field": "rho",
        "label": r"$\rho / \rho_{\min,0}$",
        "save_suffix": "density",
    },
}
mode_config = MODE_CONFIG[args.mode]


def get_normalized_field(data, mode_config, norm_floor=None):
    field = mode_config["field"]
    raw = data[field]
    if norm_floor is None:
        if field == "T":
            norm_floor = 1e4
        else:
            outer_y_row = raw[:, -1, :]
            positive = outer_y_row[outer_y_row > 0]
            if positive.size == 0:
                raise ValueError("outer y row has no positive density values")
            norm_floor = np.nanmin(positive)
    return raw / norm_floor, norm_floor


def get_vmax(data, mode_config, norm_floor):
    field = mode_config["field"]
    if field == "T":
        return 1e6 / norm_floor

    bottom_y_row = data[field][:, 1, :]
    return np.nanmax(bottom_y_row / norm_floor)


def blob_injection_time(sim):
    for block in ("problem/stratified_box", "problem/turbulence"):
        try:
            return float(sim.reader.get(block, "inject_once_at_time"))
        except Exception:
            pass
    raise ValueError("Could not find inject_once_at_time")


def get_mach_at_time(sim, run_path, target_time):
    hst_path = os.path.join(run_path, "out", "parthenon.out1.hst")
    history = np.loadtxt(hst_path)
    if history.ndim == 1:
        history = history[None, :]

    time = history[:, 0]
    output_mach = history[:, -1]
    lxmin = float(sim.reader.get("parthenon/mesh", "x1min"))
    lxmax = float(sim.reader.get("parthenon/mesh", "x1max"))
    lymin = float(sim.reader.get("parthenon/mesh", "x2min"))
    lymax = float(sim.reader.get("parthenon/mesh", "x2max"))
    lzmin = float(sim.reader.get("parthenon/mesh", "x3min"))
    lzmax = float(sim.reader.get("parthenon/mesh", "x3max"))
    box_volume = (lxmax - lxmin) * (lymax - lymin) * (lzmax - lzmin)

    time_index = np.argmin(np.abs(time - target_time))
    return output_mach[time_index] / box_volume


OUTPUT_INDEX_RE = re.compile(r"parthenon\.prim\.(\d+)\.phdf$")


def output_index(snapshot_path):
    match = OUTPUT_INDEX_RE.search(os.path.basename(snapshot_path))
    if match is None:
        raise ValueError(f"Could not parse output index from {snapshot_path}")
    return int(match.group(1))


def output_files(run_path):
    files = glob.glob(os.path.join(run_path, "out", "parthenon.prim.*.phdf"))
    numbered_files = [
        file for file in files
        if OUTPUT_INDEX_RE.search(os.path.basename(file)) is not None
    ]
    return sorted(numbered_files, key=output_index)


def slurm_output_dt(run_path):
    slurm_path = os.path.join(run_path, "slurm")
    try:
        with open(slurm_path) as handle:
            for line in handle:
                stripped = line.lstrip()
                if not stripped.startswith("srun "):
                    continue
                match = re.search(r"(?:^|\s)parthenon/output2/dt=([^\s]+)", stripped)
                if match is not None:
                    return float(match.group(1))
    except FileNotFoundError:
        pass
    return None


def output_time(snapshot_path, first_index, input_dt, run_dt):
    index = output_index(snapshot_path)
    if run_dt is None:
        return index * input_dt
    return first_index * input_dt + (index - first_index) * run_dt


def select_snapshot(run_path, target_time, input_dt, run_dt):
    files = output_files(run_path)
    if not files:
        raise FileNotFoundError(f"No parthenon.prim outputs found in {run_path}/out")
    first_index = output_index(files[0])
    times = np.array([output_time(file, first_index, input_dt, run_dt) for file in files])
    nearest = int(np.argmin(np.abs(times - target_time)))
    print(
        f"Selected {files[nearest]} at t={times[nearest]:.6e} "
        f"for target t={target_time:.6e}"
    )
    return files[nearest], times[nearest], times


# Define your 4 run paths
base_run_paths = [
    "/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100/m0/r500_centred/", 
    "/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100/m0.1/r500_t1e4/",
    #"/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100/m0.8/r500_t1e4/",
    "/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100/m1.2/r500_intermediate/",
    "/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100/m2/r500_lambda0p005_centre_so/",
]


#[
#    "/viper/ptmp/ferhi/StratDisk/noturb/r100/",
#    "/viper/ptmp/ferhi/StratDisk/m0.1/r100_v2/",
#    "/viper/ptmp/ferhi/StratDisk/m0.3/r100_v2/",
#    "/viper/ptmp/ferhi/StratDisk/m0.5/r100_v2/burnin/"
#]



#[
#    '/viper/ptmp/ferhi/InfallTurbulent/mach_test/m0.1/500lshatter/',
#    '/viper/ptmp/ferhi/InfallTurbulent/mach_test/m0.3/500lshatter/',
#    '/viper/ptmp/ferhi/InfallTurbulent/mach_test/m0.5/500lshatter/'
#]



#[
#    "/viper/ptmp/ferhi/StratDisk/noturb/r100/",
#    "/viper/ptmp/ferhi/StratDisk/m0.1/r100_v2/",
#    "/viper/ptmp/ferhi/StratDisk/m0.3/r100_v2/",
#    "/viper/ptmp/ferhi/StratDisk/m0.5/r100_v2/burnin/"
#]

#[
#    "/viper/ptmp/ferhi/StratDisk/noturb/r100/",
#    "/viper/ptmp/ferhi/StratDisk/m0.1/r100_v2/",
#    "/viper/ptmp/ferhi/StratDisk/m0.3/r100_v2/",
#    "/viper/ptmp/ferhi/StratDisk/m0.5/r100_v2/burnin/"
#]

# [
#    "/viper/ptmp/ferhi/StratDisk/chi1e3/noturb/r100_tcool/",
#    "/viper/ptmp/ferhi/StratDisk/chi1e3/m0.1/r100_tcool/",
#    "/viper/ptmp/ferhi/StratDisk/chi1e3/m0.3/r100_tcool/",
#    "/viper/ptmp/ferhi/StratDisk/chi1e3/m0.5/r100_tcool/"
#]

run_paths = []
title_machs = []
tlim = -1
for path in base_run_paths:
    sim = StratifiedBox(path + "strat.in", path)
    input_dt = float(sim.reader.get('parthenon/output2', 'dt'))
    run_dt = slurm_output_dt(path)
    print(f"input dt for {path}: {input_dt}")
    if run_dt is not None:
        print(f"srun output dt override for {path}: {run_dt}")

    if 'r500_centred' in path:
        files = output_files(path)
        if not files:
            raise FileNotFoundError(f"No parthenon.prim outputs found in {path}/out")
        first_index = output_index(files[0])
        times = np.array([output_time(file, first_index, input_dt, run_dt) for file in files])
        print(f"Calculating tlim for {path}...", len(files))
        tlim = np.nanmax(times)
        shift_time = 0
    else:
        shift_time = float(sim.reader.get('problem/stratified_box', 'inject_once_at_time'))

    # Import the snapshot closest to the same post-injection comparison time.
    snp_interval = shift_time + tlim / 1.2
    snp_path, snp_time, _ = select_snapshot(path, snp_interval, input_dt, run_dt)
    run_paths.append(snp_path)
    injection_time = blob_injection_time(sim)
    title_machs.append(get_mach_at_time(sim, path, injection_time))
    



# Create figure with 1 row, 4 columns
fig = plt.figure(figsize=(3 * len(run_paths), 8))
gs = fig.add_gridspec(
    2, len(run_paths),   # 2 rows, len(run_paths) columns grid
    height_ratios=[1,0.03], 
    hspace = 0.1
)

# Your original plots would be in:
axes = [fig.add_subplot(gs[0, i]) for i in range(len(run_paths))]

reference_data = read_hdf5(run_paths[0], fields=["T", "rho"])
reference_field, norm_floor = get_normalized_field(reference_data, mode_config)
norm_plot = LogNorm(vmin=1.0, vmax=get_vmax(reference_data, mode_config, norm_floor))
print(
    f"{args.mode} normalization: floor={norm_floor:.6e}, "
    f"vmin={norm_plot.vmin:.6e}, vmax={norm_plot.vmax:.6e}"
)

# Storage for colorbar reference
im = None

# Loop through each path
for j, path in enumerate(run_paths):
    print(f"Processing snapshot: {path}")
    try:
        # Read data
        data = reference_data if j == 0 else read_hdf5(path, fields=["T", "rho"])
        plot_field, _ = get_normalized_field(data, mode_config, norm_floor=norm_floor)
        weight_data = data["rho"] if args.mode == "temperature" else None

        # Use your original plotting function
        plot_dict = plot_projection(
            plot_field,
            weight_data=weight_data,
            view_dir=0,
            cmap=cmap,
            new_fig=False,
            cbar_flag=False,
            fig=fig,
            ax=axes[j],
            kwargs={'norm': norm_plot}
        )
        
        axes[j].set_xticks([])
        axes[j].set_yticks([])
        
        # Add title with run info
        #r_val = extract_r(path)
        #mach_val = extract_mach(path)
        #axes[j].set_title(f'r={r_val:.1f}, M={mach_val:.1f}', 
        #                 fontsize=12, color='white')
        
        # Save the image for shared colorbar
        im = plot_dict['slc']
        mach = title_machs[j]
        axes[j].set_title(rf"$\mathcal{{M}} \sim$ {mach:.1f}", color="white")
        
    except Exception as e:
        print(f"Error processing {path}: {e}")
        axes[j].axis('off')


cbar_ax = fig.add_subplot(gs[1, :])

cbar = fig.colorbar(
    im,
    cax=cbar_ax,
    orientation='horizontal'
)

cbar.ax.tick_params(
    axis='x',
    which='both',
    color='white',
    labelcolor='white',
    labelsize=16,
    length=6,
    direction='in'
)
cbar.outline.set_edgecolor('white')
cbar.outline.set_linewidth(1.5)

for ax in axes:
    for spine in ax.spines.values():
        spine.set_edgecolor('white')
        spine.set_linewidth(1.5)
cbar.ax.set_facecolor('none')

for ax in axes:
    ax.set_facecolor('none')
    ax.spines['bottom'].set_color('white')
    ax.spines['left'].set_color('white')
    ax.spines['top'].set_color('white')
    ax.spines['right'].set_color('white')

fig.patch.set_alpha(0)

cbar.set_label(mode_config["label"], fontsize=20, color="white")
plt.tight_layout()

# Save and show
save_path = f"{figure_dir(__file__)}/infall_turbulence_comparison_" + mode_config["save_suffix"] + ".png"
print('Saved to ' + save_path)
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.show()
