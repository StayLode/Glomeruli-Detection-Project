"""Compact pipeline overview: one row of stages, grouped by role."""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from _common import save, setup_style

STAGES = [
    ("Renal WSIs\n+ XML", "#eef1f4", "#4f6475"),
    ("Tissue filter\n+ tiling", "#eef1f4", "#4f6475"),
    ("YOLOv8m\ndetection", "#e8f0f8", "#2c6496"),
    ("U-Net\nsegmentation", "#e8f0f8", "#2c6496"),
    ("Global\nNMS", "#e8f0f8", "#2c6496"),
    ("7 morphology\nfeatures", "#f1edf6", "#6b4c9a"),
    ("K-Means\nK = 2, 4, 6", "#f1edf6", "#6b4c9a"),
]
GROUPS = [
    (0, 1, "Preprocessing", "#4f6475"),
    (2, 4, "Detection & segmentation cascade", "#2c6496"),
    (5, 6, "Exploratory clustering", "#6b4c9a"),
]


def main():
    setup_style()
    width, height, gap = 1.3, 0.62, 0.24
    fig, ax = plt.subplots(figsize=(7.0, 1.25))
    ax.set_xlim(-0.05, len(STAGES) * (width + gap) - gap + 0.05)
    ax.set_ylim(-0.42, 0.98)
    ax.axis("off")

    for i, (label, face, edge) in enumerate(STAGES):
        x = i * (width + gap)
        ax.add_patch(FancyBboxPatch((x, 0), width, height, boxstyle="round,pad=0.0,rounding_size=0.06",
                                    facecolor=face, edgecolor=edge, linewidth=1.1))
        ax.text(x + width / 2, height / 2, label, ha="center", va="center", fontsize=6.2, color="#1d2b36")
        if i:
            ax.add_patch(FancyArrowPatch((x - gap + 0.03, height / 2), (x - 0.03, height / 2),
                                         arrowstyle="-|>", mutation_scale=8, color="#4a5560", linewidth=0.9))

    for start, end, label, color in GROUPS:
        x0, x1 = start * (width + gap), end * (width + gap) + width
        ax.plot([x0, x1], [height + 0.12] * 2, color=color, linewidth=1.6, solid_capstyle="butt")
        ax.text((x0 + x1) / 2, height + 0.2, label, ha="center", va="bottom", fontsize=6.8, color=color, fontweight="bold")

    x0 = 5 * (width + gap)
    x1 = 6 * (width + gap) + width
    ax.text((x0 + x1) / 2, -0.1, "fitted on training slides;\nfrozen on validation/test",
            ha="center", va="top", fontsize=6, color="#6b4c9a", style="italic")
    x0 = 2 * (width + gap)
    x1 = 3 * (width + gap) + width
    ax.text((x0 + x1) / 2, -0.1, "trained on patches; applied to whole slides",
            ha="center", va="top", fontsize=6, color="#2c6496", style="italic")
    save(fig, "pipeline_overview.png")


if __name__ == "__main__":
    main()
