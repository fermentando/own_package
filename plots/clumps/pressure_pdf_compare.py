"""Volume PDFs of the thermal pressure of the cold cells (T < sqrt(T_cl T_hot)) of several runs, overlaid,
each over its own P_hot,surr (mean P of the hot cells, T > HOT_FRACTION T_hot, within SHELL_CELLS of the cold gas),
as in pressure_hist.py (left), and over P_hot(y), the mean P of the hot cells in the cell's x2 layer, as in
overdensity_height.py (right) (args: output, then run dir, snapshot, label for each run).
With --nonthermal, every cell's pressure is P_th + rho v_nt^2 with v_nt = sqrt(3/2 (v1^2 + v3^2)) (x2 is the vertical),
as in pressure_hist.py; T and the cold/hot cuts use P_th only."""
import sys
from pathlib import Path
import h5py, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/viper/u2/ferhi/own_package/plots/mach_dependence")
import tgrow_vs_mach as tv
import utils as ut
COLOURS = ["#1f4e79", "#d62728", "#2ca02c", "#9467bd"]
NONTHERMAL = "--nonthermal" in sys.argv
ARGS = [arg for arg in sys.argv[1:] if arg != "--nonthermal"]
PNAME = r"(P_{\rm th}+\rho v_{\rm nt}^2)" if NONTHERMAL else r"P_{\rm th}"


def cold_pressure(run, number):
    """log10 P / P_hot,surr and log10 P / P_hot(y) of every cold cell of one snapshot."""
    sim = tv.plane.StratifiedBox(str(run / "strat.in"), dir=str(run))
    to_cut = ut.constants.kb / sim.mbar / (sim.code_length_cgs / sim.code_time_cgs)**2
    with h5py.File(run / "out" / f"parthenon.prim.{number:05d}.phdf", "r") as h:
        info = h["Info"].attrs
        n3, n2, n1 = map(int, info["MeshBlockSize"][::-1]); root = tuple(map(int, info["RootGridSize"][::-1]))
        rho = np.zeros(root, np.float32); P = np.zeros(root, np.float32); Pnt = np.zeros(root if NONTHERMAL else 0, np.float32)
        for b, (i, j, k) in enumerate(h["LogicalLocations"][()]):
            s = np.s_[k*n3:(k+1)*n3, j*n2:(j+1)*n2, i*n1:(i+1)*n1]
            rho[s] = h["prim"][b, 0]; P[s] = h["prim"][b, 4]
            if NONTHERMAL:
                Pnt[s] = rho[s] * 1.5 * (h["prim"][b, 1]**2 + h["prim"][b, 3]**2)
    T = P / rho / to_cut
    if NONTHERMAL:
        P += Pnt
    del Pnt
    del rho
    cold = T < np.sqrt(sim.T_cloud * sim.T_base); hot = T > tv.HOT_FRACTION * sim.T_base
    del T
    shell = tv.grow_mask(cold, tv.SHELL_CELLS) & ~cold & hot
    p_hot_y = np.where(hot, P, 0).sum(axis=(0, 2), dtype=np.float64) / np.maximum(hot.sum(axis=(0, 2)), 1)
    _, row, _ = np.nonzero(cold)
    p_cold = P[cold].astype(np.float64)
    return np.log10(p_cold / P[shell].astype(np.float64).mean()), np.log10(p_cold / p_hot_y[row])


out = Path(ARGS[0])
runs = [(Path(ARGS[i]), int(ARGS[i + 1]), ARGS[i + 2]) for i in range(1, len(ARGS), 3)]
pdfs = [cold_pressure(run, number) for run, number, _ in runs]
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True, constrained_layout=True)
for panel, (ax, reference) in enumerate(zip(axes, (r"\bar P_{\rm hot,surr}", r"P_{\rm hot}(y)"))):
    logx = [pdf[panel] for pdf in pdfs]
    bins = np.linspace(min(np.percentile(v, 0.1) for v in logx) - 0.1, max(v.max() for v in logx) + 0.1, 81)
    for (run, number, label), v, colour in zip(runs, logx, COLOURS):
        mean = np.log10(np.mean(10**v))
        ax.hist(v, bins=bins, weights=np.full(v.size, 1 / v.size), histtype="step", color=colour, lw=1.8,
                label=f"{label}, snapshot {number} ({v.size:.3g} cold cells)")
        ax.axvline(mean, color=colour, ls="--", lw=1.5, label=rf"volume-weighted mean = {10**mean:.3g}")
        ax.axvline(np.median(v), color=colour, ls=":", lw=1.5, label=rf"volume-weighted median = {10**np.median(v):.3g}")
        print(f"{label} {number} over {reference}: mean {10**mean:.3g}, median {10**np.median(v):.3g}, "
              f"below 1/2: {np.mean(v < np.log10(0.5)):.2f}")
    ax.axvline(0, color="k", lw=1, label=rf"pressure equilibrium with ${reference}$")
    ax.set_xlabel(rf"$\log_{{10}} {PNAME}_{{\rm cell}} / {reference}$  (cold cells, $T < 10^5$ K)")
    ax.legend(fontsize=8, loc="upper left")
axes[0].set_title("over one surrounding hot pressure per snapshot" + (" (with non-thermal)" if NONTHERMAL else ""), fontsize=10)
axes[1].set_title("over the hot pressure in the cell's x2 layer" + (" (with non-thermal)" if NONTHERMAL else ""), fontsize=10)
axes[0].set_ylabel("fraction of cold volume per bin")
fig.savefig(out, dpi=130)
print(f"saved {out}")
