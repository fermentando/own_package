import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

notebook_path = Path("hot_velocity_product_profiles_x2_m2_r500_Fr0p1_v2_snapshot4.ipynb")
with notebook_path.open() as stream:
    notebook = json.load(stream)

namespace = {"__name__": "__main__"}
for cell_index in (0, 1):
    source = "".join(notebook["cells"][cell_index]["source"])
    exec(compile(source, f"{notebook_path}:cell-{cell_index}", "exec"), namespace)

comparison_source = "".join(notebook["cells"][2]["source"])
comparison_source = comparison_source.replace(
    "plt.show()",
    'fig.savefig("m2_r500_and_m0p8_r50_w2_gradient_length_scales.png", dpi=180)',
)
exec(compile(comparison_source, f"{notebook_path}:cell-2", "exec"), namespace)
