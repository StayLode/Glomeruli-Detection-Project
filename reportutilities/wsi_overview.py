"""Whole-slide overview of the best held-out WSI with IoU-0.40 matching outcomes.

    python reportutilities/wsi_overview.py [--slide RECHERCHE-015]
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import openslide
from matplotlib.lines import Line2D

from _common import WSI_DIR, load_json, save, setup_style, slide_path
from src.utils.xml_parser import parse_asap_xml

THUMB_LONG_SIDE = 3000


def tissue_bounds(thumbnail, pad=40):
    gray = np.asarray(thumbnail.convert("L"), dtype=float)
    ys, xs = np.nonzero(gray < 220)
    return max(0, xs.min() - pad), max(0, ys.min() - pad), min(gray.shape[1], xs.max() + pad), min(gray.shape[0], ys.max() + pad)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--slide", default="RECHERCHE-015")
    args = parser.parse_args()
    setup_style()

    metrics = load_json(WSI_DIR / f"{args.slide}_metrics.json")
    predictions = load_json(WSI_DIR / f"{args.slide}_predictions.json")["detections"]
    references = parse_asap_xml(slide_path(args.slide).with_suffix(".xml"))
    matched_pred = {p for p, _ in metrics["matched_pairs"]}
    matched_gt = {g for _, g in metrics["matched_pairs"]}

    with openslide.OpenSlide(str(slide_path(args.slide))) as slide:
        width, height = slide.dimensions
        scale = THUMB_LONG_SIDE / max(width, height)
        thumbnail = slide.get_thumbnail((THUMB_LONG_SIDE, THUMB_LONG_SIDE)).convert("RGB")
    x0, y0, x1, y1 = tissue_bounds(thumbnail)
    image = np.asarray(thumbnail)[y0:y1, x0:x1]

    def centre(box):
        return ((box[0] + box[2]) / 2 * scale - x0, (box[1] + box[3]) / 2 * scale - y0)

    fig_width = 3.45
    fig, ax = plt.subplots(figsize=(fig_width, fig_width * image.shape[0] / image.shape[1] + 0.2))
    ax.imshow(image)
    ax.axis("off")
    style = dict(markersize=3.6, linestyle="none")
    for i, record in enumerate(predictions):
        x, y = centre(record["bbox_l0"])
        if i in matched_pred:
            ax.plot(x, y, marker="o", markerfacecolor="none", markeredgecolor="#0b8a5a", markeredgewidth=0.9, **style)
        else:
            ax.plot(x, y, marker="x", color="#d1293d", markeredgewidth=0.9, **style)
    for j, reference in enumerate(references):
        if j not in matched_gt:
            x, y = centre(reference.bounds)
            ax.plot(x, y, marker="^", markerfacecolor="#f0a400", markeredgecolor="black", markeredgewidth=0.4, **style)

    handles = [
        Line2D([], [], marker="o", markerfacecolor="none", markeredgecolor="#0b8a5a", markeredgewidth=1.4, linestyle="none",
               label=f"Matched (TP {metrics['tp']})"),
        Line2D([], [], marker="x", color="#d1293d", markeredgewidth=1.4, linestyle="none",
               label=f"Unmatched pred. (FP {metrics['fp']})"),
        Line2D([], [], marker="^", markerfacecolor="#f0a400", markeredgecolor="black", markeredgewidth=0.5, linestyle="none",
               label=f"Missed ref. (FN {metrics['fn']})"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=6,
              handletextpad=0.2, columnspacing=0.8)
    save(fig, "wsi_test_overview.png")
    print({k: metrics[k] for k in ("gt_count", "pred_count", "tp", "fp", "fn", "precision", "recall", "f1", "mean_dice", "mean_iou")})


if __name__ == "__main__":
    main()
