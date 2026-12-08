"""Shared paths, style and crop helpers for the report figures."""

import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIGURES = Path(__file__).resolve().parent / "figures"
SLIDES = ROOT / "glomeruli_grading"
WSI_DIR = ROOT / "runs" / "wsi_inference"
CLUSTER_RUNS = ROOT / "runs" / "clustering"
CLUSTER_PREDICTIONS = ROOT / "runs" / "clustering_predictions"
TEST_SLIDES = ("RECHERCHE-015", "RECHERCHE-017")

CLASS_COLORS = {"A": "#1b9e77", "B": "#66a61e", "C": "#e6ab02", "D": "#e7298a", "E": "#7570b3", "F": "#d95f02"}
FEATURE_LABELS = {
    "glom_area_um2": "Area",
    "glom_perimeter_um": "Perimeter",
    "circularity": "Circularity",
    "solidity": "Solidity",
    "extent": "Extent",
    "aspect_ratio": "Aspect ratio",
    "stain_heterogeneity": "Stain heterog.",
}


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 8,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def save(fig, name):
    path = FIGURES / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"saved {path.relative_to(ROOT)}")
    return path


def load_json(path):
    return json.loads(Path(path).read_text())


def slide_path(slide_id):
    return SLIDES / f"{slide_id}.svs"


def test_assignments(k=6):
    frames = [pd.read_csv(CLUSTER_PREDICTIONS / s / f"clustering_k{k}" / "assignments.csv") for s in TEST_SLIDES]
    return pd.concat(frames, ignore_index=True)


def dev_assignments(k=6):
    return pd.read_csv(CLUSTER_RUNS / f"clustering_k{k}" / "assignments.csv")


def prediction_polygon(prediction_id):
    slide_id = prediction_id.split("#")[0]
    document = load_json(WSI_DIR / f"{slide_id}_predictions.json")
    for record in document["detections"]:
        if record["prediction_id"] == prediction_id:
            return record["polygon_l0"]
    raise KeyError(prediction_id)


def annotation_polygon(annotation_id):
    from src.utils.xml_parser import parse_asap_xml

    slide_id, index = annotation_id.split("#")
    geometry = parse_asap_xml(SLIDES / f"{slide_id}.xml")[int(index)].geometry
    if geometry.geom_type != "Polygon":
        geometry = max(getattr(geometry, "geoms", [geometry]), key=lambda g: g.area)
    return [list(p) for p in geometry.exterior.coords]


def glomerulus_crop(item_id, source="test", size=512):
    """Return (rgb, mask) for a test prediction or a development XML annotation.

    Uses the crop routine of predict_clustering.py, so test crops match the inputs
    of the frozen clustering models.
    """
    import openslide
    from src.clustering.prediction import extract_wsi_crop

    polygon = prediction_polygon(item_id) if source == "test" else annotation_polygon(item_id)
    with openslide.OpenSlide(str(slide_path(item_id.split("#")[0]))) as slide:
        rgb, mask, _ = extract_wsi_crop(slide, polygon, target_size=size)
    return rgb, mask


def peripheral_band(mask, relative_band_width=0.15):
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    radius = np.sqrt(binary.sum() / np.pi)
    distance = cv2.distanceTransform(np.pad(binary, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    return (binary > 0) & (distance <= max(1.0, relative_band_width * radius))


def clear_pixels(rgb, min_value=0.80, max_saturation=0.20):
    hsv = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2HSV)
    return (hsv[..., 2] >= min_value * 255) & (hsv[..., 1] <= max_saturation * 255)


def draw_contour(rgb, mask, color=(0, 0, 0), thickness=2):
    out = rgb.copy()
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, color, thickness)
    return out
