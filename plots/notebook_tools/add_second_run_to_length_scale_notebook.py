import json
from pathlib import Path


path = Path("hot_velocity_product_profiles_x2_m2_r500_Fr0p1_v2_snapshot4.ipynb")
notebook = json.loads(path.read_text())

imports = "".join(notebook["cells"][0]["source"])
imports = imports[: imports.index("run = Path(")]
imports += '''runs = [
    {
        "label": "m2/r500, snapshots 4-8",
        "path": Path("/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100/m2/r500_Fr0p1_v2"),
        "snapshots": range(4, 9),
    },
    {
        "label": "m0.8/r50, snapshots 40-50",
        "path": Path("/viper/ptmp/ferhi/InfallTurbulent/mach_test_chi100/m0.8/r50"),
        "snapshots": range(40, 51),
    },
]
hot_temperature_cut = 1e5  # K
profile_rolling_window = 1  # centered rolling mean along x2, in grid cells
profile_central_fraction = 0.70  # compare central 70%; trim 15% per boundary
'''

analysis = "".join(notebook["cells"][1]["source"])
analysis = analysis[: analysis.index("sim = StratifiedBox(")] + analysis[
    analysis.index("# Average hot-gas") : analysis.index("selected_files =")
]
analysis += '''def analyze_run(config):
    run = config["path"]
    snapshot_files = [
        run / "out" / f"parthenon.prim.{number:05d}.phdf"
        for number in config["snapshots"]
    ]
    missing = [path for path in snapshot_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing snapshots: {missing}")

    sim = StratifiedBox(str(run / "strat.in"), dir=str(run))
    cs_hot_cgs = sim._get_c_s(sim.T_base)
    with h5py.File(snapshot_files[0], "r") as handle:
        root_n3, root_n2, root_n1 = map(int, handle["Info"].attrs["RootGridSize"])
    x2_min = float(sim.reader.get("parthenon/mesh", "x2min"))
    x2_max = float(sim.reader.get("parthenon/mesh", "x2max"))
    height_x2_code = x2_min + (np.arange(root_n2) + 0.5) * (x2_max - x2_min) / root_n2
    height_x2_kpc = height_x2_code * sim.code_length_cgs / u.kpc.to("cm")

    snapshot_results = [blockwise_hot_w_variance(path, sim) for path in snapshot_files]
    absolute_w2_profiles = np.abs(np.asarray([result[0] for result in snapshot_results]))
    w2_gradient_profiles = np.asarray([result[2] for result in snapshot_results])
    mean_absolute_w2 = finite_time_mean(absolute_w2_profiles)

    hot_scale_height_cm = cs_hot_cgs**2 / np.abs(sim.g)
    x1_min = float(sim.reader.get("parthenon/mesh", "x1min"))
    x1_max = float(sim.reader.get("parthenon/mesh", "x1max"))
    driving_scale_cm = 0.05 * (x1_max - x1_min) * sim.code_length_cgs
    mean_w2_cgs = mean_absolute_w2 * 1e10
    measured_abs_gradient = finite_time_mean(np.abs(w2_gradient_profiles))
    gradient_from_hot_scale_height = mean_w2_cgs / hot_scale_height_cm
    gradient_from_driving_scale = mean_w2_cgs / driving_scale_cm

    x2_span = np.nanmax(height_x2_kpc) - np.nanmin(height_x2_kpc)
    edge_fraction = 0.5 * (1.0 - profile_central_fraction)
    central_x2 = (
        (height_x2_kpc >= np.nanmin(height_x2_kpc) + edge_fraction * x2_span)
        & (height_x2_kpc <= np.nanmax(height_x2_kpc) - edge_fraction * x2_span)
    )
    valid = (
        central_x2 & np.isfinite(measured_abs_gradient)
        & np.isfinite(gradient_from_hot_scale_height)
        & np.isfinite(gradient_from_driving_scale)
        & (measured_abs_gradient > 0)
        & (gradient_from_hot_scale_height > 0)
        & (gradient_from_driving_scale > 0)
    )
    if not np.any(valid):
        raise ValueError(f"No finite positive central-profile points for {config['label']}")

    def rms_log_mismatch(reference, estimate, mask):
        return np.sqrt(np.mean(np.log10(estimate[mask] / reference[mask])**2))

    hot_mismatch = rms_log_mismatch(
        measured_abs_gradient, gradient_from_hot_scale_height, valid
    )
    driving_mismatch = rms_log_mismatch(
        measured_abs_gradient, gradient_from_driving_scale, valid
    )
    effective_scale_cm = np.divide(
        mean_w2_cgs, measured_abs_gradient,
        out=np.full_like(mean_w2_cgs, np.nan), where=measured_abs_gradient > 0,
    )
    return {
        **config,
        "height_x2_kpc": height_x2_kpc,
        "measured_abs_gradient": measured_abs_gradient,
        "gradient_from_hot_scale_height": gradient_from_hot_scale_height,
        "gradient_from_driving_scale": gradient_from_driving_scale,
        "effective_scale_cm": effective_scale_cm,
        "hot_scale_height_cm": hot_scale_height_cm,
        "driving_scale_cm": driving_scale_cm,
        "hot_mismatch": hot_mismatch,
        "driving_mismatch": driving_mismatch,
    }


results = [analyze_run(config) for config in runs]
'''

plotting = '''# Compare both runs side by side.
for result in results:
    winner = (
        r"$c_{s,\\rm hot}^2/|g|$"
        if result["hot_mismatch"] < result["driving_mismatch"]
        else r"$L_{x1}/20$"
    )
    print(result["label"])
    print(f"  c_s,hot^2/|g| = {result['hot_scale_height_cm'] / u.kpc.to('cm'):.4g} kpc")
    print(f"  Lx1/20         = {result['driving_scale_cm'] / u.kpc.to('cm'):.4g} kpc")
    print(f"  RMS mismatch, c_s,hot^2/|g|: {result['hot_mismatch']:.3f} dex")
    print(f"  RMS mismatch, Lx1/20:         {result['driving_mismatch']:.3f} dex")
    print(f"  Closer over central {100 * profile_central_fraction:.0f}%: {winner}")

fig, axes = plt.subplots(
    2, 2, figsize=(16, 8), sharex="col", constrained_layout=True
)
for column, result in enumerate(results):
    ax_gradient_scale = axes[0, column]
    ax_ratio = axes[1, column]
    height = result["height_x2_kpc"]

    ax_gradient_scale.plot(
        height, result["measured_abs_gradient"], color="k", lw=2.5,
        label=r"measured $|\\partial_{x_2}\\langle w^{\\prime 2}\\rangle_{\\rm hot}|$",
    )
    ax_gradient_scale.plot(
        height, result["gradient_from_hot_scale_height"], color="C1", lw=2,
        label=r"$\\langle w^{\\prime 2}\\rangle_{\\rm hot}/(c_{s,\\rm hot}^2/|g|)$",
    )
    ax_gradient_scale.plot(
        height, result["gradient_from_driving_scale"], color="C2", lw=2,
        label=r"$\\langle w^{\\prime 2}\\rangle_{\\rm hot}/(L_{x1}/20)$",
    )
    ax_gradient_scale.set_yscale("log")
    ax_gradient_scale.set_title(result["label"])
    ax_gradient_scale.legend(fontsize=8)
    ax_gradient_scale.grid(alpha=0.25, which="both")

    ax_ratio.plot(
        height, result["effective_scale_cm"] / result["hot_scale_height_cm"],
        color="C1", lw=2, label=r"$L_{\\rm eff}/(c_{s,\\rm hot}^2/|g|)$",
    )
    ax_ratio.plot(
        height, result["effective_scale_cm"] / result["driving_scale_cm"],
        color="C2", lw=2, label=r"$L_{\\rm eff}/(L_{x1}/20)$",
    )
    ax_ratio.axhline(1.0, color="0.3", lw=1, ls="--")
    ax_ratio.set_yscale("log")
    ax_ratio.set_xlabel(r"$x_2\\ [\\mathrm{kpc}]$")
    ax_ratio.legend(fontsize=8)
    ax_ratio.grid(alpha=0.25, which="both")

axes[0, 0].set_ylabel(r"acceleration $[\\mathrm{cm}\\,\\mathrm{s}^{-2}]$")
axes[1, 0].set_ylabel("effective-scale ratio")
plt.show()
'''

def code_cell(cell_id, source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


notebook["cells"] = [
    code_cell("imports-and-two-run-configuration", imports),
    code_cell("two-run-hot-w-variance", analysis),
    code_cell("side-by-side-length-scale-comparison", plotting),
]
path.write_text(json.dumps(notebook, indent=1) + "\n")
