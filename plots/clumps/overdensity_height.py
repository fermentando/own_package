"""Cold-gas overdensity against height x2 for one snapshot (args: run dir, snapshot, label, output).

Cold: T < sqrt(T_cl T_hot); hot: T > HOT_FRACTION T_hot. The reference rho_hot(y) is the mean density of the hot cells
in each x2 layer (as rho_hot in tgrow_vs_mach.cold_surface); rho_hot,shell(y) uses only the hot cells within SHELL_CELLS
of the cold gas in that layer. Panels, sharing the height axis: cold mass per layer; cold mass in (rho / rho_hot(y), x2)
with the per-layer mass-weighted mean and median (and the mean over rho_hot,shell(y)); the two hot-density profiles.
With a fifth argument "pressure", the thermal pressure P takes the place of rho (still weighted by cold mass), and the
reference is the layer's mean hot pressure P_hot(y): 0 is pressure equilibrium. With "volume" (in any position after the
output), every cold cell counts equally instead of by its mass, in the histogram, the per-layer statistics and the profile.
With "nonthermal" (implies "pressure"), every cell's pressure is P_th + rho v_nt^2 with v_nt = sqrt(3/2 (v1^2 + v3^2)) (x2 is
the vertical), as in pressure_hist.py, for the cold cells and the hot reference; T and the cold/hot cuts use P_th only.
"""
import sys
from pathlib import Path
import h5py, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
sys.path.insert(0, "/viper/u2/ferhi/own_package/plots/mach_dependence")
import tgrow_vs_mach as tv
import utils as ut
run, number, label, out = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
nonthermal = "nonthermal" in sys.argv[5:]
pressure, volume = "pressure" in sys.argv[5:] or nonthermal, "volume" in sys.argv[5:]
WEIGHT = "volume" if volume else "mass"
Q = r"(P_{\rm th}+\rho v_{\rm nt}^2)" if nonthermal else ("P" if pressure else r"\rho")
LAYERS = 2  # x2 cells per height bin
sim = tv.plane.StratifiedBox(str(run / "strat.in"), dir=str(run))
to_cut = ut.constants.kb / sim.mbar / (sim.code_length_cgs / sim.code_time_cgs)**2
mesh = lambda key: float(sim.reader.get("parthenon/mesh", key))
with h5py.File(run / "out" / f"parthenon.prim.{number:05d}.phdf", "r") as h:
    info = h["Info"].attrs
    n3, n2, n1 = map(int, info["MeshBlockSize"][::-1]); root = tuple(map(int, info["RootGridSize"][::-1]))
    time = float(info["Time"])
    rho = np.zeros(root, np.float32); P = np.zeros(root, np.float32); Pnt = np.zeros(root if nonthermal else 0, np.float32)
    for b, (i, j, k) in enumerate(h["LogicalLocations"][()]):
        s = np.s_[k*n3:(k+1)*n3, j*n2:(j+1)*n2, i*n1:(i+1)*n1]
        rho[s] = h["prim"][b, 0]; P[s] = h["prim"][b, 4]
        if nonthermal:
            Pnt[s] = rho[s] * 1.5 * (h["prim"][b, 1]**2 + h["prim"][b, 3]**2)
T = P / rho / to_cut
if nonthermal:
    P += Pnt
del Pnt
q = P if pressure else rho  # the field compared with the hot gas
if not pressure:
    del P
cold = T < np.sqrt(sim.T_cloud * sim.T_base); hot = T > tv.HOT_FRACTION * sim.T_base
shell = tv.grow_mask(cold, tv.SHELL_CELLS) & ~cold & hot
del T
kpc = sim.code_length_cgs / 3.0857e21
dy = (mesh("x2max") - mesh("x2min")) / root[1]
y = (mesh("x2min") + (np.arange(root[1]) + 0.5) * dy) * kpc
layer_mean = lambda mask: np.where(mask.sum(axis=(0, 2)) > 0, np.where(mask, q, 0).sum(axis=(0, 2), dtype=np.float64)
                                   / np.maximum(mask.sum(axis=(0, 2)), 1), np.nan)
rho_hot_y, rho_shell_y = layer_mean(hot), layer_mean(shell)
rho_shell = q[shell].astype(np.float64).mean()
_, row, _ = np.nonzero(cold)
m = rho[cold].astype(np.float64)
qc = q[cold].astype(np.float64)
x = qc / rho_hot_y[row]
logx = np.log10(x)
wt = np.ones_like(m) if volume else m
cold_mass_y = np.bincount(row, weights=wt, minlength=root[1])
# Height bins of LAYERS cells over the extent of the cold gas (plus a margin).
lo, hi = max(row.min() - 4 * LAYERS, 0), min(row.max() + 4 * LAYERS, root[1] - 1)
edges_row = np.arange(lo, hi + LAYERS + 1, LAYERS)
bin_of = np.digitize(row, edges_row) - 1
nb = len(edges_row) - 1
yb = (mesh("x2min") + edges_row * dy) * kpc
yc = 0.5 * (yb[1:] + yb[:-1])
w = np.bincount(bin_of, weights=wt, minlength=nb)
mean_b = np.bincount(bin_of, weights=wt * x, minlength=nb) / np.where(w > 0, w, np.nan)
mean_shell_b = np.bincount(bin_of, weights=wt * qc / rho_shell_y[row], minlength=nb) / np.where(w > 0, w, np.nan)
median_b = np.full(nb, np.nan)
for b in np.unique(bin_of):
    sel = bin_of == b; o = np.argsort(x[sel]); c = np.cumsum(wt[sel][o]) / wt[sel].sum()
    median_b[b] = x[sel][o][np.searchsorted(c, 0.5)]
y_cold = (cold_mass_y * y).sum() / cold_mass_y.sum()

fig, (a, b, c) = plt.subplots(1, 3, figsize=(17, 7), sharey=True, gridspec_kw={"width_ratios": [0.5, 1.3, 0.7]},
                              constrained_layout=True)
a.step(cold_mass_y[lo:hi + 1] / cold_mass_y.sum(), y[lo:hi + 1], where="mid", color="tab:blue")
a.axhline(y_cold, color="k", ls=":", lw=1, label=f"cold-{WEIGHT}-weighted height = {y_cold:.2f} kpc")
a.set_xscale("log"); a.set_xlabel(f"cold {WEIGHT} fraction per x2 cell"); a.set_ylabel(r"$x_2$ [kpc]")
a.legend(fontsize=8, loc="upper left")
xbins = np.linspace(np.percentile(logx, 0.1) - 0.1, logx.max() + 0.1, 90)
H, _, _ = np.histogram2d(logx, bin_of, bins=(xbins, np.arange(nb + 1) - 0.5), weights=wt)
im = b.pcolormesh(xbins, yb, np.ma.masked_equal(H.T, 0), norm=LogNorm(), cmap="viridis")
fig.colorbar(im, ax=b, label="cold cells per bin" if volume else "cold mass per bin [arbitrary]", pad=0.01)
b.plot(np.log10(mean_b), yc, "r-", lw=1.8, label=rf"{WEIGHT}-weighted mean ${Q}/{Q}_{{\rm hot}}(y)$")
b.plot(np.log10(median_b), yc, color="tab:orange", ls="-.", lw=1.8, label=f"{WEIGHT}-weighted median")
b.plot(np.log10(mean_shell_b), yc, "w--", lw=1.5, label=rf"{WEIGHT}-weighted mean over ${Q}_{{\rm hot,shell}}(y)$")
if pressure:
    b.axvline(0, color="k", ls="--", lw=1.2, label=r"pressure equilibrium with $P_{\rm hot}(y)$")
else:
    b.axvline(2, color="grey", ls=":", lw=1, label=r"$\chi = 100$ (initial)")
    b.axvline(0, color="k", ls=":", lw=0.8)
b.set_xlabel(rf"$\log_{{10}}\,{Q}_{{\rm cell}}/{Q}_{{\rm hot}}(y)$  (cold cells; ${Q}_{{\rm hot}}(y)$: mean of $T > 0.5\,T_{{\rm hot}}$ in the layer)")
b.legend(fontsize=8, loc="upper left")
b.set_title(f"{label}, snapshot {number} (t = {time:.0f} Myr), {WEIGHT}-weighted{', with non-thermal' if nonthermal else ''}", fontsize=11)
c.semilogx(rho_hot_y[lo:hi + 1], y[lo:hi + 1], "k-", label=rf"${Q}_{{\rm hot}}(y)$, all hot cells in the layer")
c.semilogx(rho_shell_y[lo:hi + 1], y[lo:hi + 1], color="tab:orange", lw=1, label=rf"${Q}_{{\rm hot,shell}}(y)$, within {tv.SHELL_CELLS} cells of cold")
c.axvline(rho_shell, color="tab:orange", ls=":", lw=1, label=rf"$\bar {Q}_{{\rm hot,surr}}$ (one value, as in the histograms)")
c.set_xlabel(f"hot {'thermal + non-thermal pressure' if nonthermal else 'thermal pressure' if pressure else 'density'} [code units]"); c.legend(fontsize=8, loc="upper right")
b.set_ylim(yb[0], yb[-1])
fig.savefig(out, dpi=130)
print(f"saved {out}; t={time:.1f}, cold height {y_cold:.2f} kpc, x2 range of cold gas {y[row.min()]:.2f}-{y[row.max()]:.2f} kpc")
for b_ in np.argsort(-w)[:8]:
    print(f"  y={yc[b_]:.2f} kpc  {WEIGHT} frac={w[b_]/w.sum():.3f}  mean={mean_b[b_]:.3g}  median={median_b[b_]:.3g}  mean/shell={mean_shell_b[b_]:.3g}")
