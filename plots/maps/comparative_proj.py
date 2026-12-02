import numpy as np
import matplotlib.pyplot as plt
import os
from read_hdf5 import read_hdf5
from matplotlib.colors import LogNorm
from plot_2d_image import plot_projection
from stratified_box import StratifiedBox
import glob
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

plt.style.use('custom_plot')
cmap = sns.color_palette("vlag", as_cmap=True)
cmap = sns.color_palette("icefire", as_cmap=True)

# Define your 4 run paths
base_run_paths = [
    "/viper/ptmp/ferhi/StratDisk/noturb/r100/",
    "/viper/ptmp/ferhi/StratDisk/m0.1/r100_v2/",
    "/viper/ptmp/ferhi/StratDisk/m0.3/r100_v2/",
    "/viper/ptmp/ferhi/StratDisk/m0.5/r100_v2/burnin/"
]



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
tlim = -1
for path in base_run_paths:
    sim = StratifiedBox(path + "strat.in", path)
    dt = float(sim.reader.get('parthenon/output2', 'dt'))
    print(f"dt for {path}: {dt}")
    if 'noturb' in path:
        print(f"Calculating tlim for {path}...", len(glob.glob(path + "out/parthenon.prim.*.phdf")))
        tlim = len(glob.glob(path + "out/parthenon.prim.*.phdf")) * dt
        shift_time = 0
    else:
        shift_time = float(sim.reader.get('problem/stratified_box', 'inject_once_at_time'))


    # Import all snapshots for comparison
    snp_interval = shift_time  + tlim / 1.2
    snp_index = int(snp_interval / dt)
    snp_path = os.path.dirname(path) + f"/out/parthenon.prim.{snp_index:05d}.phdf"
    run_paths.append(snp_path)
    



# Create figure with 1 row, 4 columns
fig = plt.figure(figsize=(12, 8))
gs = fig.add_gridspec(
    2, 4,   # 3 rows, 4 columns grid
    height_ratios=[1,0.03], 
    hspace = 0.1
)

# Your original plots would be in:
ax1 = fig.add_subplot(gs[0,0])
ax2 = fig.add_subplot(gs[0,1])
ax3 = fig.add_subplot(gs[0,2])
ax4 = fig.add_subplot(gs[0,3])
axes = [ax1, ax2, ax3, ax4]
# Define shared normalization
norm_plot = LogNorm(vmin=1, vmax=100)  # Adjust to your density range

# Storage for colorbar reference
im = None

# Loop through each path
for j, path in enumerate(run_paths):
    print(f"Processing snapshot: {path}")
    try:
        # Read data
        data = read_hdf5(path, fields=['T', 'rho'])
        rho = data['rho'][:, :3*np.shape(data['rho'])[1]//4, :]  # Extract mid-plane slice
        rho=np.transpose(rho, (1, 0, 2)) / 1e-25  # Normalize by minimum density

        
        # Use your original plotting function
        plot_dict = plot_projection(
            rho,
            view_dir=2,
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
        mach = path.split('m0')[-1].split("/")[0]
        axes[j].set_title(rf'$\mathcal{{M}} \sim$ 0{mach}', color='black')
        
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
    labelcolor='black',
    labelsize=16,
    length=6,
    direction='in'
)
cbar.outline.set_edgecolor('black')
cbar.outline.set_linewidth(1.5)

for ax in axes:
    for spine in ax.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(1.5)
cbar.ax.set_facecolor('none')

for ax in axes:
    ax.set_facecolor('none')
    ax.spines['bottom'].set_color('black')
    ax.spines['left'].set_color('black')
    ax.spines['top'].set_color('black')
    ax.spines['right'].set_color('black')

fig.patch.set_alpha(0)

cbar.set_label(r'$\chi$', fontsize=20, color='black')
plt.tight_layout()

# Save and show
save_path = '/u/ferhi/Figures/Comparative_analysis/comparative_density_projection_chi2_black.png'
print('Saved to ' + save_path)
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.show()