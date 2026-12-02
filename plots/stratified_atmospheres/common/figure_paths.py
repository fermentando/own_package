"""Where the stratified-atmospheres scripts save their figures.

Figures go to ~/Figures/StratifiedAtmospheres/, mirroring the code layout:
a script in 5_growth/ saves to ~/Figures/StratifiedAtmospheres/5_growth/,
one in 2_cold_gas_dynamics/clumps/ to .../2_cold_gas_dynamics/clumps/.

    from figure_paths import figure_dir, step_figure_dir
    output = figure_dir(__file__) / "tgrow_vs_mach.png"
    page = step_figure_dir("5_growth", "tgrow_fit") / "tgrow_vs_mach.html"  # another step's output
"""

from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
FIGURES_ROOT = Path.home() / "Figures" / "StratifiedAtmospheres"


def step_figure_dir(step, *subdirs, create=True):
    """FIGURES_ROOT/<step>/<subdirs>, created unless create=False."""
    directory = FIGURES_ROOT.joinpath(step, *subdirs)
    if create:
        directory.mkdir(parents=True, exist_ok=True)
    return directory


def figure_dir(script, *subdirs, create=True):
    """Figure folder of a script: its code folder relative to stratified_atmospheres/, under FIGURES_ROOT."""
    step = Path(script).resolve().parent.relative_to(CODE_ROOT)
    return step_figure_dir(*step.parts, *subdirs, create=create)
