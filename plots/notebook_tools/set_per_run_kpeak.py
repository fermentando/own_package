import json
from pathlib import Path


path = Path("hot_velocity_product_profiles_x2_m2_r500_Fr0p1_v2_snapshot4.ipynb")
notebook = json.loads(path.read_text())

cell0 = "".join(notebook["cells"][0]["source"])
cell0 = cell0.replace(
    '"snapshots": range(4, 9),',
    '"snapshots": range(4, 9),\n        "kpeak": 20,',
)
cell0 = cell0.replace(
    '"snapshots": range(40, 51),',
    '"snapshots": range(40, 51),\n        "kpeak": 2,',
)

cell1 = "".join(notebook["cells"][1]["source"])
cell1 = cell1.replace(
    'driving_scale_cm = 0.05 * (x1_max - x1_min) * sim.code_length_cgs',
    'driving_scale_cm = (x1_max - x1_min) * sim.code_length_cgs / config["kpeak"]',
)

cell2 = "".join(notebook["cells"][2]["source"])
cell2 = cell2.replace('else r"$L_{x1}/20$"', 'else rf"$L_{{x1}}/{result[\"kpeak\"]}$"')
cell2 = cell2.replace(
    'print(f"  Lx1/20         = {result[\'driving_scale_cm\'] / u.kpc.to(\'cm\'):.4g} kpc")',
    'print(f"  Lx1/{result[\'kpeak\']}         = {result[\'driving_scale_cm\'] / u.kpc.to(\'cm\'):.4g} kpc")',
)
cell2 = cell2.replace(
    'print(f"  RMS mismatch, Lx1/20:         {result[\'driving_mismatch\']:.3f} dex")',
    'print(f"  RMS mismatch, Lx1/{result[\'kpeak\']}:         {result[\'driving_mismatch\']:.3f} dex")',
)
cell2 = cell2.replace(
    'label=r"$\\langle w^{\\prime 2}\\rangle_{\\rm hot}/(L_{x1}/20)$",',
    'label=rf"$\\langle w^{{\\prime 2}}\\rangle_{{\\rm hot}}/(L_{{x1}}/{result[\'kpeak\']})$",',
)
cell2 = cell2.replace(
    'color="C2", lw=2, label=r"$L_{\\rm eff}/(L_{x1}/20)$",',
    'color="C2", lw=2, label=rf"$L_{{\\rm eff}}/(L_{{x1}}/{result[\'kpeak\']})$",',
)

for cell, source in zip(notebook["cells"], (cell0, cell1, cell2)):
    cell["source"] = source.splitlines(keepends=True)
    cell["execution_count"] = None
    cell["outputs"] = []

path.write_text(json.dumps(notebook, indent=1) + "\n")
