"""Non-thermal pressure profile rho v_nt^2(y) of the hot gas (mean over the T > HOT_FRACTION T_hot cells in each x2
layer, v_nt = sqrt(3/2 (v1^2 + v3^2)) as in pressure_hist.py) of two runs at several snapshots (args: output, then run
dir and label for each of the two runs, then the snapshot numbers). Left: both profiles against height, one colour per
run and one line style per snapshot; right: their ratio, run 1 / run 2, with run 2 interpolated (in log) onto run 1's layers."""
import sys
from pathlib import Path
import h5py, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/viper/u2/ferhi/own_package/plots/mach_dependence")
import tgrow_vs_mach as tv
import utils as ut
COLOURS = ["#1f4e79", "#d62728"]
STYLES = ["-", "--", ":", "-."]


def hot_nonthermal_profile(run, number):
    """Layer heights [kpc], time [code], and the hot-gas rho v_nt^2(y) [code units]."""
    sim = tv.plane.StratifiedBox(str(run / "strat.in"), dir=str(run))
    to_cut = ut.constants.kb / sim.mbar / (sim.code_length_cgs / sim.code_time_cgs)**2
    mesh = lambda key: float(sim.reader.get("parthenon/mesh", key))
    with h5py.File(run / "out" / f"parthenon.prim.{number:05d}.phdf", "r") as h:
        info = h["Info"].attrs
        n3, n2, n1 = map(int, info["MeshBlockSize"][::-1]); root = tuple(map(int, info["RootGridSize"][::-1]))
        time = float(info["Time"])
        pnt_sum, count = np.zeros(root[1]), np.zeros(root[1])
        for b, (i, j, k) in enumerate(h["LogicalLocations"][()]):
            rho, P = h["prim"][b, 0], h["prim"][b, 4]
            hot = P > tv.HOT_FRACTION * sim.T_base * to_cut * rho
            rows = slice(j * n2, (j + 1) * n2)
            pnt_sum[rows] += np.where(hot, rho * 1.5 * (h["prim"][b, 1]**2 + h["prim"][b, 3]**2), 0).sum(axis=(0, 2), dtype=np.float64)
            count[rows] += hot.sum(axis=(0, 2))
    dy = (mesh("x2max") - mesh("x2min")) / root[1]
    y = (mesh("x2min") + (np.arange(root[1]) + 0.5) * dy) * sim.code_length_cgs / 3.0857e21
    with np.errstate(invalid="ignore", divide="ignore"):
        return y, time, pnt_sum / count


out = Path(sys.argv[1])
runs = [(Path(sys.argv[2]), sys.argv[3]), (Path(sys.argv[4]), sys.argv[5])]
numbers = [int(n) for n in sys.argv[6:]]
fig, (a, r) = plt.subplots(1, 2, figsize=(12, 6.5), sharey=True, constrained_layout=True)
for number, ls in zip(numbers, STYLES):
    (y1, t1, q1), (y2, t2, q2) = (hot_nonthermal_profile(run, number) for run, _ in runs)
    for (run, label), y, q, t, colour in zip(runs, (y1, y2), (q1, q2), (t1, t2), COLOURS):
        a.semilogx(q, y, color=colour, ls=ls, lw=1.8, label=f"{label}, snapshot {number} (t = {t:.0f})")
    common = (y1 >= y2.min()) & (y1 <= y2.max())
    ratio = q1[common] / 10**np.interp(y1[common], y2, np.log10(q2))
    r.semilogx(ratio, y1[common], color="k", ls=ls, lw=1.5, label=f"snapshot {number}: median {np.median(ratio):.3g}")
    print(f"snapshot {number}: rho v_nt^2 ratio {runs[0][1]}/{runs[1][1]} median {np.median(ratio):.3g}, "
          f"10-90% {np.percentile(ratio, 10):.3g}-{np.percentile(ratio, 90):.3g}")
r.axvline(1, color="0.6", lw=0.8, ls=":")
a.set_xlabel(r"hot $\rho v_{\rm nt}^2$ in the layer [code units]")
a.set_ylabel(r"$x_2$ [kpc]")
a.legend(fontsize=8, loc="lower left")
r.set_xlabel(rf"$\rho v_{{\rm nt}}^2$ ratio {runs[0][1]} / {runs[1][1]}")
r.legend(fontsize=8, loc="lower left")
fig.savefig(out, dpi=130)
print(f"saved {out}")
