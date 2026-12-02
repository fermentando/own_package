import json
from pathlib import Path


path = Path("hot_velocity_product_profiles_x2_m2_r500_Fr0p1_v2_snapshot4.ipynb")
notebook = json.loads(path.read_text())
cell1 = "".join(notebook["cells"][1]["source"])
cell2 = "".join(notebook["cells"][2]["source"])

cell1 = cell1.replace(
    "    mean_absolute_w2 = finite_time_mean(absolute_w2_profiles)\n",
    "    mean_absolute_w2 = finite_time_mean(absolute_w2_profiles)\n"
    "    density_gradient_profiles = np.asarray([result[3] for result in snapshot_results])\n"
    "    mean_density_profiles = []\n"
    "    for path in snapshot_files:\n"
    "        with h5py.File(path, \"r\") as handle:\n"
    "            prim = handle[\"prim\"]\n"
    "            locations = handle[\"LogicalLocations\"][()]\n"
    "            block_n3, block_n2, block_n1 = map(int, handle[\"Info\"].attrs[\"MeshBlockSize\"])\n"
    "            code_length = float(sim.reader.get(\"units\", \"code_length_cgs\"))\n"
    "            code_mass = float(sim.reader.get(\"units\", \"code_mass_cgs\"))\n"
    "            density_unit = code_mass / code_length**3\n"
    "            code_time = float(sim.reader.get(\"units\", \"code_time_cgs\"))\n"
    "            velocity_unit = code_length / code_time\n"
    "            pressure_unit = density_unit * velocity_unit**2\n"
    "            hot_count = np.zeros(root_n2, dtype=float)\n"
    "            hot_rho_sum = np.zeros(root_n2, dtype=float)\n"
    "            for block_index, location in enumerate(locations):\n"
    "                index = slice(block_n2 * int(location[1]), block_n2 * (int(location[1]) + 1))\n"
    "                rho = prim[block_index, 0] * density_unit\n"
    "                pressure = prim[block_index, 4] * pressure_unit\n"
    "                temperature = pressure / rho / ut.constants.kb * ut.constants.mu * ut.constants.mh\n"
    "                hot = temperature > hot_temperature_cut\n"
    "                hot_count[index] += np.sum(hot, axis=(0, 2))\n"
    "                hot_rho_sum[index] += np.sum(np.where(hot, rho, 0.0), axis=(0, 2))\n"
    "        mean_density_profiles.append(np.divide(hot_rho_sum, hot_count, out=np.full(root_n2, np.nan), where=hot_count > 0))\n"
    "    mean_hot_density = finite_time_mean(mean_density_profiles)\n",
)

cell1 = cell1.replace(
    "    gradient_from_driving_scale = mean_w2_cgs / driving_scale_cm\n",
    "    gradient_from_driving_scale = mean_w2_cgs / driving_scale_cm\n"
    "    x2_cgs = height_x2_kpc * u.kpc.to(\"cm\")\n"
    "    with np.errstate(divide=\"ignore\", invalid=\"ignore\"):\n"
    "        dlnrho_dx2 = np.gradient(np.log(mean_hot_density), x2_cgs, edge_order=2)\n"
    "        density_scale_height_cm = np.divide(\n"
    "            1.0, np.abs(dlnrho_dx2),\n"
    "            out=np.full_like(dlnrho_dx2, np.nan), where=dlnrho_dx2 != 0,\n"
    "        )\n"
    "        gradient_from_density_scale_height = mean_w2_cgs / density_scale_height_cm\n",
)

cell1 = cell1.replace(
    "        & np.isfinite(gradient_from_driving_scale)\n",
    "        & np.isfinite(gradient_from_driving_scale)\n"
    "        & np.isfinite(gradient_from_density_scale_height)\n",
)
cell1 = cell1.replace(
    "        & (gradient_from_driving_scale > 0)\n",
    "        & (gradient_from_driving_scale > 0)\n"
    "        & (gradient_from_density_scale_height > 0)\n",
)
cell1 = cell1.replace(
    "    effective_scale_cm = np.divide(\n",
    "    density_mismatch = rms_log_mismatch(\n"
    "        measured_abs_gradient, gradient_from_density_scale_height, valid\n"
    "    )\n"
    "    effective_scale_cm = np.divide(\n",
)
cell1 = cell1.replace(
    '        "gradient_from_driving_scale": gradient_from_driving_scale,\n',
    '        "gradient_from_driving_scale": gradient_from_driving_scale,\n'
    '        "gradient_from_density_scale_height": gradient_from_density_scale_height,\n'
    '        "density_scale_height_cm": density_scale_height_cm,\n',
)
cell1 = cell1.replace(
    '        "driving_mismatch": driving_mismatch,\n',
    '        "driving_mismatch": driving_mismatch,\n'
    '        "density_mismatch": density_mismatch,\n',
)

cell2 = cell2.replace(
    "    winner = (\n        r\"$c_{s,\\rm hot}^2/|g|$\"\n        if result[\"hot_mismatch\"] < result[\"driving_mismatch\"]\n        else rf\"$L_{{x1}}/{result['kpeak']}$\"\n    )\n",
    "    candidates = {\n"
    "        r\"$c_{s,\\rm hot}^2/|g|$\": result[\"hot_mismatch\"],\n"
    "        rf\"$L_{{x1}}/{result['kpeak']}$\": result[\"driving_mismatch\"],\n"
    "        r\"$H'=|\\partial_{x_2}\\ln\\rho_{\\rm hot}|^{-1}$\": result[\"density_mismatch\"],\n"
    "    }\n"
    "    winner = min(candidates, key=candidates.get)\n",
)
cell2 = cell2.replace(
    "    print(f\"  RMS mismatch, Lx1/{result['kpeak']}:         {result['driving_mismatch']:.3f} dex\")\n",
    "    print(f\"  RMS mismatch, Lx1/{result['kpeak']}:         {result['driving_mismatch']:.3f} dex\")\n"
    "    print(f\"  RMS mismatch, H-prime:         {result['density_mismatch']:.3f} dex\")\n",
)
cell2 = cell2.replace(
    "    ax_gradient_scale.set_yscale(\"log\")\n",
    "    ax_gradient_scale.plot(\n"
    "        height, result[\"gradient_from_density_scale_height\"], color=\"C3\", lw=2,\n"
    "        label=r\"$\\langle w^{\\prime 2}\\rangle_{\\rm hot}/H'$\",\n"
    "    )\n"
    "    ax_gradient_scale.set_yscale(\"log\")\n",
)
cell2 = cell2.replace(
    "    ax_ratio.axhline(1.0, color=\"0.3\", lw=1, ls=\"--\")\n",
    "    ax_ratio.plot(\n"
    "        height, result[\"effective_scale_cm\"] / result[\"density_scale_height_cm\"],\n"
    "        color=\"C3\", lw=2, label=r\"$L_{\\rm eff}/H'$\",\n"
    "    )\n"
    "    ax_ratio.axhline(1.0, color=\"0.3\", lw=1, ls=\"--\")\n",
)

for cell, source in ((notebook["cells"][1], cell1), (notebook["cells"][2], cell2)):
    cell["source"] = source.splitlines(keepends=True)
    cell["execution_count"] = None
    cell["outputs"] = []

path.write_text(json.dumps(notebook, indent=1) + "\n")
