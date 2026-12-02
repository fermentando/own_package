# own_package

Tools for setting up and analysing [AthenaPK](https://github.com/parthenon-hpc-lab/athenapk)
simulations of cold clouds in hot, stratified and turbulent atmospheres:
initial-condition generators (`athenapk/`) and analysis / figure scripts (`plots/`).

## Layout

```
athenapk/                 Initial conditions and run setup (importable modules)
  adjust_ics.py           Entry point: adjust input files and generate ICs
  stratified_box.py       Stratified-box setup
  turbulent_box.py        Turbulent-box setup
  single_cloud.py         Cloud-in-a-wind (CC) setup
  generate_ics.py, gen_strat.py, adioslib.py   IC writers (HDF5 / binary / ADIOS2)
  cooling.py, cooling_curves.py, tcool_calculation.py, utils_physics.py, utils.py
  make_plane_runs.py      Build parameter-plane runs from an existing stratified run
  make_restart_run.py     Restart a run with a changed cooling lambda
  notebooks/              Scratch / exploratory notebooks
  README_REFACTORING.txt  Notes on the adjust_ics.py module split

plots/
  stratified_atmospheres/ Current project, organised by paper section
                          (1_overview ... 5_growth, tests, archive; see its README)
  MulticloudPaper/        Previous project: multicloud paper figures
                          (self-contained, with its own read_hdf5/plot_2d_image)
```

## Setup

Scripts import each other as top-level modules. Put `athenapk/` and the
stratified-atmospheres code folders on `PYTHONPATH` with

```bash
source /u/ferhi/own_package/plots/stratified_atmospheres/env.sh
```

Python environment: `~/Packages/miniforge3` (Python 3.12). Install dependencies with

```bash
pip install -r requirements.txt
```

(`adios2` is easiest from conda-forge: `conda install -c conda-forge adios2`.)

## Conventions

- **Outputs are not versioned.** Figures, `.npz`/`.pkl` caches, movies and logs
  are ignored by `.gitignore`; regenerate them from the scripts.
- **Notebook outputs are stripped on commit** by
  [nbstripout](https://github.com/kynan/nbstripout) (see `.gitattributes`).
  Local notebooks keep their outputs. After a fresh clone run
  `nbstripout --install --attributes .gitattributes` once.
- Commit small and often, with messages that say what changed
  (e.g. `stratified_box: add cooling-balanced hot profile`).
- `touch_all_files_weekly.sh` refreshes file timestamps so the scratch
  filesystem does not purge them (run weekly from cron).
