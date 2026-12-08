"""Heatmap of K=6 cluster profiles: train-cluster medians of the 7 features (z-scores)."""

import matplotlib.pyplot as plt
import numpy as np

from _common import FEATURE_LABELS, dev_assignments, load_json, save, setup_style, CLUSTER_RUNS


def main():
    setup_style()
    report = load_json(CLUSTER_RUNS / "clustering_k6" / "clustering_report.json")
    features = report["selected_features"]
    frame = dev_assignments(6)
    train = frame[frame.split == "train"]
    z = (train[features] - train[features].mean()) / train[features].std(ddof=0)
    z["class_label"] = train.class_label
    medians = z.groupby("class_label")[features].median().sort_index()
    counts = train.class_label.value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(3.45, 2.05))
    limit = 2.0
    image = ax.imshow(medians.to_numpy(), cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    for (i, j), value in np.ndenumerate(medians.to_numpy()):
        ax.text(j, i, f"{value:+.1f}", ha="center", va="center", fontsize=6,
                color="white" if abs(value) > 1.2 else "#1d2b36")
    ax.set_xticks(range(len(features)), [FEATURE_LABELS[f] for f in features], rotation=35, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(medians)), [f"{c} (n={counts[c]})" for c in medians.index], fontsize=6.5)
    ax.tick_params(length=0)
    bar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.02)
    bar.ax.tick_params(labelsize=6, length=2)
    bar.set_label("median z-score", fontsize=6.5)
    save(fig, "cluster_k6_profiles.png")
    print(medians.round(2))


if __name__ == "__main__":
    main()
