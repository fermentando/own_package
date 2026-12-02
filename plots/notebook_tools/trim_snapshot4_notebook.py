import json
from pathlib import Path


path = Path("hot_velocity_product_profiles_x2_m2_r500_Fr0p1_v2_snapshot4.ipynb")
notebook = json.loads(path.read_text())

configuration = "".join(notebook["cells"][0]["source"])
configuration = configuration.replace("max_profile_snapshots = 1\n", "")
configuration = configuration.replace("recompute_profiles = True\n", "")
configuration = configuration.replace(
    'profile_cache = Path("m2_r500_Fr0p1_v2_snapshot4_x2_hot_velocity_products_blockwise_cache.npz")',
    'snapshot_file = run / "out" / "parthenon.prim.00004.phdf"',
)

averaging = "".join(notebook["cells"][4]["source"])
averaging = averaging[: averaging.index("used_times_tsc = (")]
selection_start = averaging.index("numeric_files = [")
selection_end = averaging.index("snapshot_results = [")
averaging = (
    averaging[:selection_start]
    + 'selected_files = [snapshot_file]\n'
    + 'selected_times = np.array([snapshot_time_code(snapshot_file)])\n\n'
    + averaging[selection_end:]
)
averaging = averaging.replace("averaging_snapshot_count = 1\n\n", "")
setup = '''\n\ndef centered_rolling_nanmean(values, window):
    values = np.asarray(values, dtype=float)
    window = max(1, int(window))
    if window == 1:
        return values.copy()
    kernel = np.ones(window, dtype=float)
    finite = np.isfinite(values)
    rolling_sum = np.convolve(np.where(finite, values, 0.0), kernel, mode="same")
    rolling_count = np.convolve(finite.astype(float), kernel, mode="same")
    return np.divide(
        rolling_sum, rolling_count,
        out=np.full_like(rolling_sum, np.nan), where=rolling_count > 0,
    )


def snapshot_time_code(path):
    with h5py.File(path, "r") as handle:
        return float(handle["Info"].attrs["Time"])


sim = StratifiedBox(str(run / "strat.in"), dir=str(run))
cs_hot_cgs = sim._get_c_s(sim.T_base)
with h5py.File(snapshot_file, "r") as handle:
    root_n3, root_n2, root_n1 = map(int, handle["Info"].attrs["RootGridSize"])
x2_min = float(sim.reader.get("parthenon/mesh", "x2min"))
x2_max = float(sim.reader.get("parthenon/mesh", "x2max"))
height_x2_code = x2_min + (np.arange(root_n2) + 0.5) * (x2_max - x2_min) / root_n2
height_x2_kpc = height_x2_code * sim.code_length_cgs / u.kpc.to("cm")
'''
averaging = setup + averaging

comparison = "".join(notebook["cells"][10]["source"])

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
    code_cell("imports-and-configuration", configuration),
    code_cell("snapshot4-hot-w-variance", averaging),
    code_cell("compare-w2-gradient-length-scales", comparison),
]
path.write_text(json.dumps(notebook, indent=1) + "\n")
