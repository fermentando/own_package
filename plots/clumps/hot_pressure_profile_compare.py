"""Hot-gas pressure profile P_hot(y) (mean P of the T > HOT_FRACTION T_hot cells in each x2 layer, as in
overdensity_height.py) of two or more runs, e.g. different Mach numbers, against each other, thermal and with the
non-thermal rho v_nt^2 (v_nt = sqrt(3/2 (v1^2 + v3^2)), as in pressure_hist.py) (args: output, then run dir,
snapshot, label for each run). Top: all profiles against height; bottom: each run's profile over the first run's
over their common heights, the first run's interpolated (in log) onto the other run's layers. A snapshot can be
"last" (the run's last numbered snapshot) or the path to a restart (.rhdf) file, e.g. the parent run's t = 0
restart for a run started from it; its conserved variables are converted to primitive (hydro only)."""
import sys
from pathlib import Path
import h5py, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/viper/u2/ferhi/own_package/plots/mach_dependence")
import tgrow_vs_mach as tv
import utils as ut
COLOURS = ["#1f4e79", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#7f7f7f"]


def hot_profiles(run, number):
    """Layer heights [kpc], time [code], file name, and P_hot(y) thermal and with non-thermal [code units]."""
    sim = tv.plane.StratifiedBox(str(run / "strat.in"), dir=str(run))
    to_cut = ut.constants.kb / sim.mbar / (sim.code_length_cgs / sim.code_time_cgs)**2
    mesh = lambda key: float(sim.reader.get("parthenon/mesh", key))
    if str(number).endswith(".rhdf"):
        fname = Path(number)
    elif number == "last":
        fname = sorted((run / "out").glob("parthenon.prim.[0-9]*.phdf"))[-1]
    else:
        fname = run / "out" / f"parthenon.prim.{int(number):05d}.phdf"
    gamma = float(sim.reader.get("hydro", "gamma"))
    with h5py.File(fname, "r") as h:
        info = h["Info"].attrs
        n3, n2, n1 = map(int, info["MeshBlockSize"][::-1]); root = tuple(map(int, info["RootGridSize"][::-1]))
        time = float(info["Time"])
        p_sum, pnt_sum, count = np.zeros(root[1]), np.zeros(root[1]), np.zeros(root[1])
        for b, (i, j, k) in enumerate(h["LogicalLocations"][()]):
            if "prim" in h:
                rho, v1, v3, P = h["prim"][b, 0], h["prim"][b, 1], h["prim"][b, 3], h["prim"][b, 4]
            else:
                rho, m1, m2, m3, E = (h["cons"][b, n] for n in range(5))
                v1, v3, P = m1 / rho, m3 / rho, (gamma - 1) * (E - 0.5 * (m1**2 + m2**2 + m3**2) / rho)
            hot = P > tv.HOT_FRACTION * sim.T_base * to_cut * rho
            rows = slice(j * n2, (j + 1) * n2)
            p_sum[rows] += np.where(hot, P, 0).sum(axis=(0, 2), dtype=np.float64)
            pnt_sum[rows] += np.where(hot, rho * 1.5 * (v1**2 + v3**2), 0).sum(axis=(0, 2), dtype=np.float64)
            count[rows] += hot.sum(axis=(0, 2))
    dy = (mesh("x2max") - mesh("x2min")) / root[1]
    y = (mesh("x2min") + (np.arange(root[1]) + 0.5) * dy) * sim.code_length_cgs / 3.0857e21
    with np.errstate(invalid="ignore", divide="ignore"):
        return y, time, fname.name, p_sum / count, (p_sum + pnt_sum) / count


out = Path(sys.argv[1])
runs = [(Path(sys.argv[i]), sys.argv[i + 1], sys.argv[i + 2]) for i in range(2, len(sys.argv), 3)]
profiles = [hot_profiles(run, number) for run, number, _ in runs]
ref_label, (y_ref, *_, ) = runs[0][2], profiles[0]
fig, axes = plt.subplots(2, 2, figsize=(13, 11), sharey=True, constrained_layout=True)
for col, name in enumerate((r"P_{\rm th}", r"P_{\rm th}+\rho v_{\rm nt}^2")):
    a, b = axes[0, col], axes[1, col]
    q_ref = profiles[0][3 + col]
    for (run, number, label), (y, t, snap, *q), colour in zip(runs, profiles, COLOURS):
        a.semilogx(q[col], y, color=colour, lw=1.8, label=f"{label}, {snap} (t = {t:.0f})")
        if label == ref_label:
            continue
        common = (y >= y_ref.min()) & (y <= y_ref.max())
        ratio = q[col][common] / 10**np.interp(y[common], y_ref, np.log10(q_ref))
        b.semilogx(ratio, y[common], color=colour, lw=1.5, label=label)
        print(f"{name}: ratio {label}/{ref_label} median {np.median(ratio):.3g}, 10-90% "
              f"{np.percentile(ratio, 10):.3g}-{np.percentile(ratio, 90):.3g}, min {ratio.min():.3g}, max {ratio.max():.3g}")
    b.axvline(1, color="0.6", lw=0.8, ls=":")
    a.set_xlabel(rf"hot ${name}$ in the layer, $P_{{\rm hot}}(y)$ [code units]")
    b.set_xlabel(rf"$P_{{\rm hot}}(y)$, ${name}$, over {ref_label}")
    for ax in (a, b):
        ax.set_ylabel(r"$x_2$ [kpc]")
    a.legend(fontsize=8, loc="lower left")
    b.legend(fontsize=8, loc="best")
fig.savefig(out, dpi=130)
print(f"saved {out}")
