# Stratified atmospheres: analysis and figures

The folders follow the order of the paper.

| Folder | Content |
|---|---|
| `1_overview/` | Visualisations: projections, slices, movies; atmosphere set-up (profiles, driving spectrum) |
| `2_cold_gas_dynamics/` | Single-run dynamics: cold-gas kinematics, mass growth (`flow_props.py`), pressure, VSFs; `clumps/` for clump statistics |
| `3_kinematic_statistics/` | Many runs: average infall velocity, velocity widths, overdensity, ... versus injection Mach |
| `4_turbulent_support/` | Regime-plane overview, Froude/Ozmidov, grad P_eddy, hot momentum-flux divergence, w'^2-gradient three-panel figure |
| `5_growth/` | Growth curves and t_grow estimates (`tgrow_vs_mach.py`, `tgrow_by_radius_mach.py`, ...) |
| `tests/` | Side investigations: `ANISOTROPY_TESTS.md` (T1, T2) and `DEPLETION_TESTS.md` (D1-D4) with their scripts |
| `common/` | Shared helpers (`read_hdf5.py`, `plot_2d_image.py`) and `details_run_overview_plot.json` (run exclusions / hand-set t_grow) |
| `analytic_model/` | Analytic infall and growth estimates |
| `run_tools/`, `notebook_tools/` | Helpers for preparing runs and editing notebooks |
| `notebooks/` | Exploratory notebooks |
| `archive/` | Superseded scripts (old Mach-dependence plots, `survival/`, `SNInjection/`) |
| `figures/`, `data/`, `logs/`, `results_cache/` | Generated outputs, git-ignored |

## Imports

Scripts import each other by bare module name across folders
(e.g. `import tgrow_vs_mach as tv`). `env.sh` puts `athenapk/` and every code
folder above (not `notebooks/` or `archive/`) on `PYTHONPATH`:

```bash
source /u/ferhi/own_package/plots/stratified_atmospheres/env.sh
```

`~/.bashrc` already does this; SLURM scripts should source it too. Module names
must therefore stay unique across these folders.

Scripts write to `Path(__file__).parents[1] / "figures"` (or `"data"`), which is
this folder, so keep scripts exactly one level below it (two for `clumps/`).
