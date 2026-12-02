#!/usr/bin/env python3
"""Hot-gas inflow through iso-distance shells around the cold gas (test D2 of DEPLETION_TESTS.md).

Large-scale version of D1. If growth is supply limited (t_grow ~ H / c_s), the cloud draws hot gas in
coherently from d ~ H, and the hot gas inside shells of that size is being depleted. If growth is set by
the mixing layer, ordered inflow is confined to d <~ R and beyond that only turbulent exchange remains.

Single snapshot (uniform root grid), box rolled in x1, x3 so the cold gas sits at the centre:
  d       distance to the nearest cold (T < --cold-cut) cell, s = grad d (unit, points away from cold);
  q       = -rho (v - V) . s, inward mass-flux density, V = 0 (--frame lab, fixed shells) or the cold
          gas mean velocity (--frame cold, shells moving with the cloud);
  F(d)    net inward flux through the shell = sum(q dV) / delta d over cells in the d bin (co-area),
          also the gross inflow / outflow, and the part with |s_2| > cos 45 deg (vertical);
  v_in    F / (rho_shell A), against sigma = rms of (v - V_cold) . s in the shell.
Mass conservation: F(d) = mdot_cold + d M_nc(<d) / dt, with M_nc the non-cold mass inside d. In the lab
frame F(d) < mdot means the hot gas around the cloud is being drawn down. In the cold frame the shells
fall into denser gas, which adds ~ (V_2 / H_rho) M_nc(<d) ~ d^3 to F.

Second test: row mean hot (T > --hot-cut) rho and P vs x2 in the snapshot, over the time average of the
--n-pre snapshots before injection; the spread of the individual pre-injection rows is the null.

Results under data/hot_inflow_shells_<run>_<snapshot>.json.
"""

import argparse
from figure_paths import figure_dir, step_figure_dir  # noqa: E402
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt

import utils as ut
from adjust_ics import StratifiedBox
from hot_depletion_around_clouds import hot_row_mean
from hot_flux_divergence_vs_injection_mach import snapshot_number, snapshot_time_code
FIGURES_DIR = figure_dir(__file__)
from mass_mdot_by_injection_mach import blob_injection_time
from mdot_by_surface_orientation import MU_VERTICAL, cold_mass_rate, load_fields
from tgrow_by_radius_mach import find_input_file

# StratifiedBox rewrites strat.in when loaded; analysis must never change a run's inputs.
ut.AthenaPKInputFileReader.save = lambda self: None

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_RUN = Path("/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100/m0.5/r500")
FROUDE_CACHE = DATA_DIR / "froude_ozmidov_cache.json"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, nargs="?", default=DEFAULT_RUN)
    parser.add_argument("--snapshot", type=int, default=48)
    parser.add_argument("--cold-cut", type=float, default=1.0e5, help="Cold-phase temperature cut [K]")
    parser.add_argument("--hot-cut", type=float, default=5.0e5, help="Hot-phase temperature cut [K]")
    parser.add_argument("--frame", choices=("lab", "cold"), default="lab")
    parser.add_argument("--n-pre", type=int, default=10, help="Pre-injection snapshots for the reference profile")
    parser.add_argument("-o", "--output", type=Path)
    return parser.parse_args()


def code_units(sim):
    velocity_unit = sim.code_length_cgs / sim.code_time_cgs
    return np.float32(velocity_unit**2 * ut.constants.mu * ut.constants.mh / ut.constants.kb)


def circular_centre(mask, axis):
    """Index of the circular mean position of `mask` along a periodic axis."""
    n = mask.shape[axis]
    phase = 2.0 * np.pi * np.arange(n) / n
    weights = np.sum(mask, axis=tuple(a for a in range(3) if a != axis))
    angle = np.angle(np.sum(weights * np.exp(1j * phase)))
    return int(round((angle % (2.0 * np.pi)) / (2.0 * np.pi) * n)) % n


def shell_fluxes(path, sim, cold_cut, edges_cells, frame):
    fields = load_fields(path)
    temperature = fields[4] / fields[0] * code_units(sim)
    cold = temperature < cold_cut
    # Centre the cold gas in the periodic directions; the distance transform itself is not periodic.
    shift = tuple(cold.shape[a] // 2 - circular_centre(cold, a) for a in (0, 2))
    fields = np.roll(fields, shift, axis=(1, 3))
    cold = np.roll(cold, shift, axis=(0, 2))
    rho, v1, v2, v3 = fields[:4]
    mass = rho * cold
    v_cold = [float(np.sum(mass * v) / np.sum(mass)) for v in (v1, v2, v3)]
    v_frame = v_cold if frame == "cold" else [0.0, 0.0, 0.0]
    del mass

    distance = distance_transform_edt(~cold).astype(np.float32)  # [cells]
    s3, s2, s1 = np.gradient(distance)
    norm = np.sqrt(s1**2 + s2**2 + s3**2)
    norm[norm == 0] = 1.0
    s1, s2, s3 = s1 / norm, s2 / norm, s3 / norm
    del norm
    u = (v1 - v_frame[0]) * s1 + (v2 - v_frame[1]) * s2 + (v3 - v_frame[2]) * s3  # outward
    q = -rho * u

    dx = (float(sim.reader.get("parthenon/mesh", "x1max")) - float(sim.reader.get("parthenon/mesh", "x1min"))) \
        / rho.shape[2]
    bins = np.digitize(distance, edges_cells) - 1
    valid = (bins >= 0) & (bins < len(edges_cells) - 1) & ~cold
    b = bins[valid]
    n_bins = len(edges_cells) - 1
    width = np.diff(edges_cells) * dx
    vertical = np.abs(s2[valid]) > MU_VERTICAL

    def shell_sum(values, select=None):
        weights = values if select is None else np.where(select, values, 0.0)
        return np.bincount(b, weights=weights.astype(np.float64), minlength=n_bins)[:n_bins]

    qv, uv, rv = q[valid], u[valid], rho[valid]
    count = shell_sum(np.ones_like(qv))
    dv = dx**3
    out = {
        "net": shell_sum(qv) * dv / width, "net_vertical": shell_sum(qv, vertical) * dv / width,
        "inflow": shell_sum(np.maximum(qv, 0.0)) * dv / width, "outflow": shell_sum(np.minimum(qv, 0.0)) * dv / width,
        "area": count * dv / width, "area_vertical": shell_sum(np.ones_like(qv), vertical) * dv / width,
        "rho": shell_sum(rv) / count, "u_mean": shell_sum(uv) / count,
        "sigma": np.sqrt(np.maximum(shell_sum(uv**2) / count - (shell_sum(uv) / count) ** 2, 0.0)),
    }
    cold_cells = np.argwhere(cold)
    centre = cold_cells.mean(axis=0)
    v_cold_volume = float(cold.sum()) * dv
    info = {
        "m_cold": float(np.sum(rho[cold], dtype=np.float64)) * dv, "v_cold": v_cold, "dx": dx,
        "r_eff": (3.0 * v_cold_volume / (4.0 * np.pi)) ** (1.0 / 3.0),
        "r_ext": float(np.sqrt(np.mean(np.sum((cold_cells - centre) ** 2, axis=1)))) * dx,
        "x2_cold": [float(np.percentile(cold_cells[:, 1], p)) for p in (5, 50, 95)],
    }
    return {k: v.tolist() for k, v in out.items()}, info


def hot_profiles(path, sim, hot_cut):
    fields = load_fields(path)
    temperature = fields[4] / fields[0] * code_units(sim)
    hot = temperature > hot_cut
    return hot_row_mean(fields[0], hot), hot_row_mean(fields[4], hot)


def main():
    args = parse_args()
    try:
        plt.style.use("custom_plot")
    except OSError:
        pass
    run = args.run
    name = "/".join(run.parts[-2:])
    sim = StratifiedBox(str(find_input_file(run)), dir=str(run))
    reader = sim.reader
    x2min, x2max = (float(reader.get("parthenon/mesh", f"x2{e}")) for e in ("min", "max"))
    froude = json.loads(FROUDE_CACHE.read_text()).get(f"hot>5e+05|{run}", {})
    h_rho = froude.get("H_rho_injection_cm", np.nan) / sim.code_length_cgs
    h_input = sim.H / sim.code_length_cgs

    snapshots = sorted(run.glob("out/parthenon.prim.[0-9]*.phdf"), key=snapshot_number)
    path = next(p for p in snapshots if snapshot_number(p) == args.snapshot)
    injection_time, _ = blob_injection_time(str(run), sim)
    time = snapshot_time_code(path)
    pre = [p for p in snapshots if snapshot_time_code(p) < injection_time][-args.n_pre:]

    edges_cells = np.concatenate([[0.0, 1.0], np.logspace(np.log10(1.5), np.log10(190.0), 20)])
    shells, info = shell_fluxes(path, sim, args.cold_cut, edges_cells, args.frame)
    step = snapshot_time_code(snapshots[1]) - snapshot_time_code(snapshots[0])
    mdot = float(cold_mass_rate(run, np.array([time - step, time, time + step]))[1])

    rho_post, p_post = hot_profiles(path, sim, args.hot_cut)
    pre_profiles = [hot_profiles(p, sim, args.hot_cut) for p in pre]
    rho_pre = np.array([prof[0] for prof in pre_profiles])
    p_pre = np.array([prof[1] for prof in pre_profiles])
    x2 = x2min + (np.arange(rho_post.size) + 0.5) * (x2max - x2min) / rho_post.size

    result = {"run": str(run), "snapshot": path.name, "t_minus_tinj": time - injection_time, "mdot_history": mdot,
              "H_rho": h_rho, "H_input": h_input, "d_edges_code": (edges_cells * info["dx"]).tolist(),
              **info, "shells": shells, "pre_snapshots": [p.name for p in pre],
              "x2": x2.tolist(), "rho_post": rho_post.tolist(), "p_post": p_post.tolist(),
              "rho_pre": rho_pre.tolist(), "p_pre": p_pre.tolist()}
    cache = DATA_DIR / f"hot_inflow_shells_{name.replace('/', '_')}_{args.snapshot:05d}_{args.frame}.json"
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(result, indent=1))

    d_mid = 0.5 * (edges_cells[1:] + edges_cells[:-1]) * info["dx"]
    s = {k: np.asarray(v) for k, v in shells.items()}
    fig, (ax_f, ax_v, ax_row) = plt.subplots(1, 3, figsize=(19, 5.5), constrained_layout=True)
    ax_f.plot(d_mid, s["net"] / mdot, "o-", color="black", label="net inflow")
    ax_f.plot(d_mid, s["net_vertical"] / mdot, "s--", color="C0", label=r"net, $|\hat s_2| > \cos 45^\circ$")
    ax_f.plot(d_mid, (s["net"] - s["net_vertical"]) / mdot, "^--", color="C1", label="net, horizontal")
    ax_f.plot(d_mid, s["inflow"] / mdot, color="grey", lw=1, label="gross in / out")
    ax_f.plot(d_mid, -s["outflow"] / mdot, color="grey", lw=1)
    ax_f.axhline(1.0, color="black", lw=0.8, ls=":")
    ax_f.set_yscale("symlog", linthresh=0.1)
    ax_f.set_ylabel(r"$F(d) / \dot m_{\rm cold}$ (history)")
    ax_v.plot(d_mid, s["net"] / (s["rho"] * s["area"]) * sim.code_length_cgs / sim.code_time_cgs / 1e5, "o-",
              color="black", label=r"$v_{\rm in} = F / (\bar\rho A)$")
    ax_v.plot(d_mid, s["sigma"] * sim.code_length_cgs / sim.code_time_cgs / 1e5, color="C3",
              label=r"$\sigma[(v - V)\cdot\hat s]$")
    ax_v.set_yscale("log")
    ax_v.set_ylabel("km/s")
    for ax in (ax_f, ax_v):
        ax.set_xscale("log")
        for value, style, label in ((info["r_eff"], ":", r"$R_{\rm eff}$"), (info["r_ext"], "-.", r"$R_{\rm ext}$"),
                                    (h_rho, "--", r"$H_\rho$")):
            ax.axvline(value, color="grey", ls=style, lw=0.9, label=label)
        ax.set_xlabel(r"$d$ [pc]")
        ax.grid(alpha=0.22, which="both")
        ax.legend(fontsize=8)

    for row, (post, pre_rows, label) in enumerate(((rho_post, rho_pre, r"\rho"), (p_post, p_pre, "P"))):
        reference = np.nanmean(pre_rows, axis=0)
        ax_row.plot(x2, post / reference, color=f"C{row}", label=rf"${label}_{{\rm hot}}$, snapshot / pre-injection mean")
        ax_row.fill_between(x2, np.nanmin(pre_rows / reference, axis=0), np.nanmax(pre_rows / reference, axis=0),
                            color=f"C{row}", alpha=0.15, lw=0)
    x2_cold = [x2min + (i + 0.5) * info["dx"] for i in info["x2_cold"]]
    ax_row.axvspan(x2_cold[0], x2_cold[2], color="grey", alpha=0.15, label="cold gas (5-95%)")
    ax_row.axhline(1.0, color="black", lw=0.8)
    ax_row.set_xlabel(r"$x_2$ [pc]")
    ax_row.set_ylabel("row mean / pre-injection mean (band: pre-injection range)")
    ax_row.grid(alpha=0.22)
    ax_row.legend(fontsize=8)
    fig.suptitle(f"{name}, {path.name}, $t - t_{{\\rm inj}} = {time - injection_time:.0f}$ Myr, {args.frame} frame")
    output = args.output or FIGURES_DIR / f"hot_inflow_shells_{name.replace('/', '_')}_{args.snapshot:05d}_{args.frame}.png"
    fig.savefig(output, dpi=200)

    to_kms = sim.code_length_cgs / sim.code_time_cgs / 1e5
    print(f"m_cold={info['m_cold']:.3e} mdot(hist)={mdot:.3g}  R_eff={info['r_eff']:.0f} R_ext={info['r_ext']:.0f} "
          f"H_rho={h_rho:.0f} H_in={h_input:.0f} pc  V_cold={[round(v * to_kms, 1) for v in info['v_cold']]} km/s")
    print(f"{'d[pc]':>7} {'d/Reff':>6} {'F/mdot':>7} {'Fv/F':>6} {'Av/A':>5} {'in/mdot':>8} {'out/mdot':>8} "
          f"{'v_in':>7} {'sigma':>6}")
    for i, d in enumerate(d_mid):
        print(f"{d:7.0f} {d / info['r_eff']:6.2f} {s['net'][i] / mdot:7.2f} {s['net_vertical'][i] / s['net'][i]:6.2f} "
              f"{s['area_vertical'][i] / s['area'][i]:5.2f} {s['inflow'][i] / mdot:8.2f} {s['outflow'][i] / mdot:8.2f} "
              f"{s['net'][i] / (s['rho'][i] * s['area'][i]) * to_kms:7.2f} {s['sigma'][i] * to_kms:6.1f}")
    print(f"Saved to: {output}")


if __name__ == "__main__":
    main()
