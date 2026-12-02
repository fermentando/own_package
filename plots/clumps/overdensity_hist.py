"""Volume and mass PDFs of rho_cell / rho_hot,surrounding over cold cells (T < sqrt(T_cl T_hot)) of one snapshot, with
the volume- and mass-weighted means, and the rho-T distribution of the cold mass; the surrounding hot cells that set
rho_hot,surr (T > HOT_FRACTION T_hot within SHELL_CELLS of the cold gas) are drawn in both panels (args: run dir, snapshot, label, output)."""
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
sim = tv.plane.StratifiedBox(str(run / "strat.in"), dir=str(run))
to_cut = ut.constants.kb / sim.mbar / (sim.code_length_cgs / sim.code_time_cgs)**2
with h5py.File(run / "out" / f"parthenon.prim.{number:05d}.phdf", "r") as h:
    info = h["Info"].attrs
    n3, n2, n1 = map(int, info["MeshBlockSize"][::-1]); root = tuple(map(int, info["RootGridSize"][::-1]))
    rho = np.zeros(root, np.float32); P = np.zeros(root, np.float32)
    for b, (i, j, k) in enumerate(h["LogicalLocations"][()]):
        s = np.s_[k*n3:(k+1)*n3, j*n2:(j+1)*n2, i*n1:(i+1)*n1]
        rho[s] = h["prim"][b, 0]; P[s] = h["prim"][b, 4]
T = P / rho / to_cut
cold = T < np.sqrt(sim.T_cloud * sim.T_base); hot = T > tv.HOT_FRACTION * sim.T_base
shell = tv.grow_mask(cold, tv.SHELL_CELLS) & ~cold & hot
rho_hot, P_hot = rho[shell].mean(), P[shell].mean()
x = rho[cold].astype(np.float64) / rho_hot; t = T[cold]
xs, ts = rho[shell].astype(np.float64) / rho_hot, T[shell]
logx = np.log10(x)
vol_mean, mass_mean = x.mean(), (x**2).sum() / x.sum()
order = np.argsort(x); cum = np.cumsum(x[order]) / x.sum()
mass_median = x[order][np.searchsorted(cum, 0.5)]
mass_geo = 10 ** ((logx * x).sum() / x.sum())
fig, (a, b) = plt.subplots(1, 2, figsize=(17, 6), gridspec_kw={"width_ratios": [1, 1.1]}, constrained_layout=True)
bins = np.linspace(min(logx.min(), np.log10(xs).min()) - 0.05, logx.max() + 0.05, 71)
a.hist(logx, bins=bins, weights=np.full(x.size, 1 / x.size), histtype="step", color="#1f4e79", lw=1.3, label="fraction of cold cells (volume)")
a.hist(logx, bins=bins, weights=x / x.sum(), histtype="step", color="tab:red", lw=1.3, label="fraction of cold mass")
a.hist(np.log10(xs), bins=bins, weights=np.full(xs.size, 1 / xs.size), histtype="stepfilled", color="tab:orange", alpha=0.35,
       label=f"surrounding hot cells (volume; {xs.size} cells, T > {tv.HOT_FRACTION:g} T_hot within {tv.SHELL_CELLS} cells)")
a.axvline(0, color="tab:orange", lw=1.2, label=r"$\bar\rho_{\rm hot,surr}$ (their mean)")
for v, c, ls, name in ((vol_mean, "k", "--", f"volume-weighted mean $m/V$ = {vol_mean:.3g}"),
                       (mass_mean, "tab:red", "-", f"mass-weighted mean $\\Sigma\\rho^2/\\Sigma\\rho$ = {mass_mean:.3g}"),
                       (mass_median, "tab:orange", "-.", f"mass-weighted median = {mass_median:.3g}"),
                       (mass_geo, "tab:green", ":", f"mass-weighted geometric mean = {mass_geo:.3g}"),
                       (100, "grey", ":", r"$\chi = 100$ (initial)")):
    a.axvline(np.log10(v), color=c, ls=ls, lw=2 if c != "grey" else 1, label=name)
a.set_xlabel(r"$\log_{10}\,\rho_{\rm cell}/\bar\rho_{\rm hot,\,surrounding}$  (cold cells, $T < 10^5$ K)")
a.set_ylabel("fraction per bin"); a.legend(fontsize=9, loc="upper left")
a.set_title(f"{label}, snapshot {number}: {np.mean(x < 1):.0%} of cold cells, {x[x < 1].sum() / x.sum():.1%} of cold mass below $\\bar\\rho_{{\\rm hot,surr}}$", fontsize=10)
tbins = np.linspace(np.log10(t.min()), np.log10(ts.max()) + 0.02, 90)
H, xe, ye = np.histogram2d(np.log10(t), logx, bins=(tbins, bins), weights=x)
im = b.pcolormesh(xe, ye, np.ma.masked_equal(H.T, 0), norm=LogNorm(), cmap="viridis")
fig.colorbar(im, ax=b, label="cold mass per bin [arbitrary]")
Hs, _, _ = np.histogram2d(np.log10(ts), np.log10(xs), bins=(tbins, bins))
ims = b.pcolormesh(xe, ye, np.ma.masked_equal(Hs.T, 0), norm=LogNorm(), cmap="Oranges")
fig.colorbar(ims, ax=b, label="surrounding hot cells per bin", pad=0.01)
b.axvline(np.log10(np.sqrt(sim.T_cloud * sim.T_base)), color="k", lw=0.8, ls=":", label="cold cut")
b.axvline(np.log10(tv.HOT_FRACTION * sim.T_base), color="tab:orange", lw=0.8, ls=":", label="hot cut")
tt = np.linspace(tbins[0], tbins[-1], 50)
b.plot(tt, np.log10(P_hot / (rho_hot * to_cut) / 10**tt), "r--", label=r"pressure equilibrium with $\bar P_{\rm hot,surr}$")
b.set_xlabel(r"$\log_{10} T$ [K]  (cold and surrounding hot cells)"); b.set_ylabel(r"$\log_{10}\,\rho_{\rm cell}/\bar\rho_{\rm hot,surr}$")
b.set_ylim(bins[0], bins[-1]); b.legend(fontsize=9, loc="upper right")
fig.savefig(out, dpi=130)
print(f"saved {out}; vol mean {vol_mean:.3g}, mass mean {mass_mean:.3g}, median {mass_median:.3g}, geo {mass_geo:.3g}; "
      f"P_cold/P_hot median by mass {np.median((P[cold] / P_hot)[np.argsort(x)][np.searchsorted(cum, 0.5)]):.3g}")
