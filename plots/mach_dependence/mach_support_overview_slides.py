"""The overview figure of mach_support_overview.py built up step by step, one image per step, for slides.

Every image has the same size and the axes in the same place: the full figure is drawn and laid out once, and each
step only shows the groups of artists (see mach_support_overview.draw) added up to it. Takes the arguments of
mach_support_overview.py; step i is saved as <output stem>_step<i>_<name>.png.
"""
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

import mach_support_overview as overview

# Axis labels in terms of the physical time and velocity ratios, for the steps that ask for them.
PHYSICAL_LABELS = (r"$\xi \sim (r/r_{\rm turb})^{2/3}$",
                   r"$u_{\rm turb}/v_{\rm infall} \cdot t_{\rm grow}/t_{\rm eddy}$")

# (name, groups added at this step, axis labels from this step on or None to keep the previous ones); each step also
# shows everything before it, the last one adds the rest.
STEPS = [
    ("empty", ["size_legend"], None),
    ("labels", ["axis_labels"], None),
    ("labels_physical", [], PHYSICAL_LABELS),
    ("drag", ["drag"], None),
    ("trapping", ["trapping"], None),
    ("stokes", ["stokes"], None),
    ("full", ["regions", "region_labels", "points", "colorbar"], None),
]


def main():
    args = overview.parse_args()
    fig, groups = overview.draw(args)
    missing = set(groups) - {group for _, added, _ in STEPS for group in added}
    assert not missing, f"groups in no step: {missing}"
    ax = fig.axes[0]
    default_labels = (ax.get_xlabel(), ax.get_ylabel())
    # bbox of the full figure with every set of labels, so every step is the same size
    boxes = []
    for labels in {default_labels} | {labels for _, _, labels in STEPS if labels}:
        ax.set_xlabel(labels[0])
        ax.set_ylabel(labels[1])
        fig.canvas.draw()
        boxes.append(fig.get_tightbbox(fig.canvas.get_renderer()))
        fig.set_layout_engine("none")  # freeze the constrained layout: hiding the colour bar must not move the axes
    bbox = Bbox.union(boxes).padded(0.1)
    shown = set()
    current_labels = default_labels
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for index, (name, added, labels) in enumerate(STEPS, start=1):
        shown |= set(added)
        for group, artists in groups.items():
            for artist in artists:
                artist.set_visible(group in shown)
        current_labels = labels or current_labels
        ax.set_xlabel(current_labels[0])
        ax.set_ylabel(current_labels[1])
        output = args.output.with_stem(f"{args.output.stem}_step{index}_{name}")
        fig.savefig(output, dpi=300, bbox_inches=bbox)
        print(f"Saved {output}")
    plt.close(fig)


if __name__ == "__main__":
    main()
