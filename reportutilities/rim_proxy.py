"""Illustration of the peripheral clear-fraction proxy used to order cluster letters.

    python reportutilities/rim_proxy.py [--id RECHERCHE-011#20 --source dev]
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from _common import clear_pixels, draw_contour, glomerulus_crop, peripheral_band, save, setup_style


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", default="RECHERCHE-010#59")
    parser.add_argument("--source", default="dev", choices=["dev", "test"])
    args = parser.parse_args()
    setup_style()

    rgb, mask = glomerulus_crop(args.id, args.source)
    band = peripheral_band(mask)
    clear = clear_pixels(rgb)
    fraction = float(clear[band].mean())

    contour = draw_contour(rgb, mask, color=(20, 20, 20), thickness=3)
    band_view = contour.copy()
    band_view[band] = (0.45 * band_view[band] + 0.55 * np.array([255, 200, 0])).astype(np.uint8)
    clear_view = (0.35 * rgb + 0.65 * 255).astype(np.uint8)
    clear_view[band & ~clear] = (210, 60, 60)
    clear_view[band & clear] = (0, 150, 255)
    clear_view = draw_contour(clear_view, mask, color=(20, 20, 20), thickness=3)

    panels = [
        (contour, "(a) Mask contour"),
        (band_view, "(b) Inner band"),
        (clear_view, f"(c) Clear = {fraction:.2f}"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(3.45, 1.35))
    for ax, (image, title) in zip(axes, panels):
        ax.imshow(image)
        ax.set_title(title, fontsize=7, pad=2)
        ax.axis("off")
    fig.subplots_adjust(wspace=0.04)
    save(fig, "rim_proxy.png")
    print(args.id, round(fraction, 4))


if __name__ == "__main__":
    main()
