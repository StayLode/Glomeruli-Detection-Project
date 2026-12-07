**Clustering delle predizioni YOLO + U-Net**

Experimental ordering only: A has the highest train-cluster median peripheral clear fraction and the final letter has the lowest. The letters are shown as a low-to-high necrosis-compatibility proxy for visualization; this is not a measurement of Bowman's space or a validated clinical grade.

Assigned glomeruli: 57/68; excluded: 11. No fitting performed on WSI predictions.

| Model | Split/slide | N | Letter counts | Common silhouette | Median distance | Train criteria |
| --- | --- | --- | --- | --- | --- | --- |
| clustering_k2 | RECHERCHE-017 | 57 | {'A': 46, 'B': 11} | 0.5176 | 2.3236 | — |
| clustering_k4 | RECHERCHE-017 | 57 | {'A': 2, 'B': 19, 'C': 25, 'D': 11} | 0.1193 | 1.9515 | — |
| clustering_k6 | RECHERCHE-017 | 57 | {'A': 1, 'B': 13, 'C': 21, 'D': 9, 'E': 10, 'F': 3} | 0.1457 | 1.9016 | — |

Letters are ordered on the train split and kept fixed on other splits. They do not constitute a validated clinical classification.
Models at different K values are independent: identical letters do not guarantee identical subgroups across K.
A single occupied cluster renders silhouette/DB/CH not evaluable; a single slide renders Cramér's V not estimable.
Distances belong to the model feature space and are not probabilities. The five criteria are evaluated on the train split.
XML files describe positions/contours, not health or necrosis classes. Test WSIs are processed by run_wsi_inference and predict_clustering.
