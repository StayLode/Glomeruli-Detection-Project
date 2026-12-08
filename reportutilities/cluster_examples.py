"""One glomerulus per K=6 class (report figure) plus alternative selections.

    python reportutilities/cluster_examples.py                # report figure
    python reportutilities/cluster_examples.py --variants     # all variants (figures/variants/)
    python reportutilities/cluster_examples.py --contact-sheet [test|dev]  # candidates per class

Test crops (RECHERCHE-015/017) come from the YOLO + U-Net predictions; development
crops are re-extracted from the XML contours of the training/validation slides.
Values shown are the peripheral clear fractions stored in the assignment files.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from _common import (
    CLASS_COLORS, clear_pixels, dev_assignments, draw_contour, glomerulus_crop,
    peripheral_band, save, setup_style, test_assignments,
)

MIN_AREA_UM2 = 4000  # skips tiny fragments that U-Net occasionally exports
LETTERS = "ABCDEF"
REPORT_VARIANT = "v4_rim_contrast_dev"

# Each variant lists (letter, item id, source). Selection rationale is in the name.
VARIANTS = {
    # Crop nearest to its centroid on the test slides: the most "typical" member.
    "v1_typical_test": "typical",
    # Test only; within each class the crop with a visible white peripheral rim
    # chosen so that the clear fraction decreases from B to F (A has one test member).
    "v2_rim_contrast_test": [
        ("A", "RECHERCHE-017#8", "test"),
        ("B", "RECHERCHE-015#16", "test"),
        ("C", "RECHERCHE-017#9", "test"),
        ("D", "RECHERCHE-017#45", "test"),
        ("E", "RECHERCHE-017#36", "test"),
        ("F", "RECHERCHE-017#47", "test"),
    ],
    # As v2, but class A from the development cohort (its single test member has a
    # low clear fraction), giving a monotonic A->F decrease of the rim proxy.
    "v3_rim_contrast_devA": [
        ("A", "RECHERCHE-010#45", "dev"),
        ("B", "RECHERCHE-015#16", "test"),
        ("C", "RECHERCHE-017#9", "test"),
        ("D", "RECHERCHE-017#45", "test"),
        ("E", "RECHERCHE-017#36", "test"),
        ("F", "RECHERCHE-017#47", "test"),
    ],
    # Development cohort only (XML contours, cleaner masks): members close to their
    # centroid chosen with a monotonic A->F decrease of the clear fraction.
    "v4_rim_contrast_dev": [
        ("A", "RECHERCHE-011#20", "dev"),
        ("B", "RECHERCHE-005#29", "dev"),
        ("C", "RECHERCHE-010#59", "dev"),
        ("D", "RECHERCHE-011#30", "dev"),
        ("E", "RECHERCHE-009#52", "dev"),
        ("F", "RECHERCHE-010#7", "dev"),
    ],
}


def candidates():
    test = test_assignments()
    test = test[test.glom_area_um2 >= MIN_AREA_UM2].assign(source="test")
    return test


def typical_selection():
    test = candidates()
    rows = []
    for letter in LETTERS:
        members = test[test.class_label == letter]
        if len(members):
            best = members.loc[members.distance_to_center.idxmin()]
            rows.append((letter, best.annotation_id, "test"))
        else:
            dev = dev_assignments()
            dev = dev[dev.class_label == letter]
            rows.append((letter, dev.loc[dev.distance_to_center.idxmin()].annotation_id, "dev"))
    return rows


def lookup(item_id, source):
    frame = test_assignments() if source == "test" else dev_assignments()
    return frame.set_index("annotation_id").loc[item_id]


def panel(ax, letter, item_id, source, show_rim, minimal=False):
    rgb, mask = glomerulus_crop(item_id, "test" if source == "test" else "dev")
    if minimal:
        row = lookup(item_id, source)
        ax.imshow(rgb)
        ax.axis("off")
        ax.set_title(f"Class {letter}", color="black", fontweight="bold", fontsize=9, pad=3)
        ax.text(0.5, -0.035, f"{row.slide_id}\nClear: {row.peripheral_clear_fraction:.2f}",
                transform=ax.transAxes, ha="center", va="top", fontsize=6)
        return
    image = rgb
    if show_rim:
        band = peripheral_band(mask)
        overlay = image.copy()
        overlay[band & clear_pixels(rgb)] = (0, 170, 255)
        image = (0.55 * image + 0.45 * overlay).astype(np.uint8)
    image = draw_contour(image, mask, color=(20, 20, 20), thickness=2)
    row = lookup(item_id, source)
    color = CLASS_COLORS[letter]
    ax.imshow(image)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(2.5)
    ax.set_title(f"Class {letter}", color=color, fontweight="bold", fontsize=9, pad=3)
    tag = "" if source == "test" else " (train)" if row.split == "train" else " (val)"
    ax.set_xlabel(
        f"{item_id.replace('RECHERCHE-', 'R-')}{tag}\n"
        f"clear {row.peripheral_clear_fraction:.2f} | {row.glom_area_um2 / 1000:.0f}k µm²",
        fontsize=7, labelpad=2,
    )


def render(filename, selection, show_rim=False, layout=(2, 3), minimal=False):
    rows, cols = layout
    fig, axes = plt.subplots(rows, cols, figsize=(1.45 * cols, (1.85 if minimal else 1.62) * rows))
    for ax, (letter, item_id, source) in zip(np.ravel(axes), selection):
        panel(ax, letter, item_id, source, show_rim, minimal)
    fig.subplots_adjust(wspace=0.06, hspace=0.48 if minimal else 0.42)
    return save(fig, filename)


def contact_sheet(source="test"):
    frame = candidates() if source == "test" else dev_assignments()
    for letter in LETTERS:
        members = frame[frame.class_label == letter].sort_values("peripheral_clear_fraction", ascending=False)
        if source == "dev":
            members = members[members.distance_to_center <= 2.5].head(16)
        n = len(members)
        cols = min(8, n)
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(1.6 * cols, 1.8 * rows), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for ax, (_, row) in zip(axes.ravel(), members.iterrows()):
            rgb, mask = glomerulus_crop(row.annotation_id, source)
            ax.imshow(draw_contour(rgb, mask))
            ax.set_title(f"{row.annotation_id[9:]}\nclear {row.peripheral_clear_fraction:.2f} d {row.distance_to_center:.1f}", fontsize=6)
        save(fig, f"candidates/{source}_class_{letter}.png")


def resolve(selection):
    return typical_selection() if selection == "typical" else selection


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--contact-sheet", choices=["test", "dev"], nargs="?", const="test")
    parser.add_argument("--variants", action="store_true")
    args = parser.parse_args()
    setup_style()
    if args.contact_sheet:
        contact_sheet(args.contact_sheet)
        return
    if args.variants:
        for name, selection in VARIANTS.items():
            render(f"variants/cluster_k6_examples_{name}.png", resolve(selection))
            render(f"variants/cluster_k6_examples_{name}_rim.png", resolve(selection), show_rim=True)
        return
    render("cluster_k6_examples.png", resolve(VARIANTS[REPORT_VARIANT]), layout=(1, 6), minimal=True)


if __name__ == "__main__":
    main()
