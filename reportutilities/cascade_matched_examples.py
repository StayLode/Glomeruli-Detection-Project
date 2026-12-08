"""Generate matched WSI examples for the report's four-panel comparison."""

import argparse
import shutil

import matplotlib.pyplot as plt
import numpy as np
import openslide
from PIL import Image, ImageDraw
from shapely.geometry import Polygon

from _common import FIGURES, WSI_DIR, load_json, save, setup_style, slide_path
from src.utils.xml_parser import parse_asap_xml


CANDIDATES = [
    ("015", 4, 8),
    ("015", 19, 25),
    ("017", 27, 23),
]
OUTPUT_SIZE = 512


def rasterize(geometry, origin, scale):
    mask = Image.new("L", (OUTPUT_SIZE, OUTPUT_SIZE), 0)
    draw = ImageDraw.Draw(mask)
    polygons = [geometry] if geometry.geom_type == "Polygon" else list(geometry.geoms)
    for polygon in polygons:
        if polygon.geom_type != "Polygon":
            raise ValueError(f"Unsupported geometry: {polygon.geom_type}")
        convert = lambda points: [
            ((x - origin[0]) * scale, (y - origin[1]) * scale) for x, y in points
        ]
        draw.polygon(convert(polygon.exterior.coords), fill=255)
        for ring in polygon.interiors:
            draw.polygon(convert(ring.coords), fill=0)
    return np.asarray(mask) > 0


def tinted(rgb, regions, opacity=0.55):
    result = rgb.astype(np.float32).copy()
    for mask, color in regions:
        result[mask] = (1 - opacity) * result[mask] + opacity * np.asarray(color)
    return result.astype(np.uint8)


def generate(slide_number, prediction_index, reference_index):
    slide_id = f"RECHERCHE-{slide_number}"
    document = load_json(WSI_DIR / f"{slide_id}_predictions.json")
    metrics = load_json(WSI_DIR / f"{slide_id}_metrics.json")
    if [prediction_index, reference_index] not in metrics["matched_pairs"]:
        raise ValueError(f"Not a matched prediction/reference pair: {slide_id}")
    prediction = document["detections"][prediction_index]
    if prediction["mask_source"] != "unet":
        raise ValueError(f"Prediction has no U-Net mask: {prediction['prediction_id']}")
    predicted = Polygon(prediction["polygon_l0"])
    reference = parse_asap_xml(slide_path(slide_id).with_suffix(".xml"))[reference_index].geometry
    if not predicted.is_valid or predicted.area <= 0 or not reference.is_valid or reference.area <= 0:
        raise ValueError(f"Invalid polygon in {slide_id}, prediction {prediction_index}")
    dice = 2 * predicted.intersection(reference).area / (predicted.area + reference.area)

    bounds = predicted.union(reference).bounds
    side = int(np.ceil(max(bounds[2] - bounds[0], bounds[3] - bounds[1]) * 1.4))
    origin = (int(np.floor((bounds[0] + bounds[2] - side) / 2)),
              int(np.floor((bounds[1] + bounds[3] - side) / 2)))
    with openslide.OpenSlide(str(slide_path(slide_id))) as slide:
        region = slide.read_region(origin, 0, (side, side)).convert("RGBA")
    background = Image.new("RGBA", region.size, "white")
    background.alpha_composite(region)
    rgb = np.asarray(background.convert("RGB").resize((OUTPUT_SIZE, OUTPUT_SIZE), Image.Resampling.LANCZOS))
    ref_mask = rasterize(reference, origin, OUTPUT_SIZE / side)
    pred_mask = rasterize(predicted, origin, OUTPUT_SIZE / side)

    amber = (255, 178, 35)
    green = (0, 170, 128)
    red = (225, 51, 65)
    panels = [
        ("Histology", rgb),
        ("XML reference", tinted(rgb, [(ref_mask, amber)])),
        ("Cascade prediction", tinted(rgb, [(pred_mask, green)])),
        ("Agreement / errors", tinted(rgb, [
            (ref_mask & pred_mask, green),
            (ref_mask & ~pred_mask, amber),
            (pred_mask & ~ref_mask, red),
        ])),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(3.25, 3.35))
    for ax, (title, image) in zip(axes.flat, panels):
        ax.imshow(image)
        ax.axis("off")
        ax.set_title(title, fontsize=8, pad=2)
    fig.subplots_adjust(left=0, right=1, top=0.96, bottom=0.06, wspace=0.02, hspace=0.12)
    fig.text(0.5, 0.005, f"Slide: {slide_id}", ha="center", va="bottom", fontsize=8)
    path = save(fig, f"cascade_candidates/{slide_id}_prediction-{prediction_index}.png")
    if (slide_number, prediction_index, reference_index) == ("015", 4, 8):
        shutil.copy2(path, FIGURES / "cascade_matched_example.png")
    print(f"{path.name}: reference={reference_index}; polygon Dice={dice:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=int, help="Prediction index in the WSI export")
    parser.add_argument("--reference", type=int, help="Matched XML reference index")
    parser.add_argument("--slide", choices=["015", "017"], help="Test slide")
    args = parser.parse_args()
    chosen = (args.slide, args.prediction, args.reference)
    if any(value is not None for value in chosen):
        if any(value is None for value in chosen):
            parser.error("--slide, --prediction and --reference must be supplied together")
        candidates = [chosen]
    else:
        candidates = CANDIDATES
    setup_style()
    for candidate in candidates:
        generate(*candidate)


if __name__ == "__main__":
    main()
