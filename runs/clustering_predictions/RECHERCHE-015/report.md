**Clustering delle predizioni YOLO + U-Net**

Experimental ordering only: A has the highest train-cluster median peripheral clear fraction and the final letter has the lowest. The letters are shown as a low-to-high necrosis-compatibility proxy for visualization; this is not a measurement of Bowman's space or a validated clinical grade.

Assigned glomeruli: 36/41; excluded: 5. No fitting performed on WSI predictions.

| Model | Split/slide | N | Letter counts | Common silhouette | Median distance | Train criteria |
| --- | --- | --- | --- | --- | --- | --- |
| clustering_k2 | RECHERCHE-015 | 36 | {'A': 25, 'B': 11} | 0.4422 | 2.0847 | — |
| clustering_k4 | RECHERCHE-015 | 36 | {'A': 3, 'B': 8, 'C': 15, 'D': 10} | 0.0224 | 1.6342 | — |
| clustering_k6 | RECHERCHE-015 | 36 | {'A': 0, 'B': 5, 'C': 9, 'D': 8, 'E': 12, 'F': 2} | 0.0421 | 1.5194 | — |

Letters are ordered on the train split and kept fixed on other splits. They do not constitute a validated clinical classification.
Models at different K values are independent: identical letters do not guarantee identical subgroups across K.
A single occupied cluster renders silhouette/DB/CH not evaluable; a single slide renders Cramér's V not estimable.
Distances belong to the model feature space and are not probabilities. The five criteria are evaluated on the train split.
XML files describe positions/contours, not health or necrosis classes. Test WSIs are processed by run_wsi_inference and predict_clustering.
