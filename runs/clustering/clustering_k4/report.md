**clustering_k4: train and validation**

Experimental ordering only: A has the highest train-cluster median peripheral clear fraction and the final letter has the lowest. The letters are shown as a low-to-high necrosis-compatibility proxy for visualization; this is not a measurement of Bowman's space or a validated clinical grade.

Fit on train only; letter mapping frozen prior to held-out assignments. The peripheral clear fraction is an exploratory proxy, not a diagnosis.

| Model | Split/slide | N | Letter counts | Common silhouette | Median distance | Train criteria |
| --- | --- | --- | --- | --- | --- | --- |
| clustering_k4 | train | 411 | {'A': 97, 'B': 101, 'D': 33, 'C': 180} | 0.1736 | 1.3948 | 3/5 |
| clustering_k4 | val | 57 | {'A': 3, 'B': 20, 'D': 0, 'C': 34} | -0.0076 | 1.3618 | None |

Letters are ordered on the train split and kept fixed on other splits. They do not constitute a validated clinical classification.
Models at different K values are independent: identical letters do not guarantee identical subgroups across K.
A single occupied cluster renders silhouette/DB/CH not evaluable; a single slide renders Cramér's V not estimable.
Distances belong to the model feature space and are not probabilities. The five criteria are evaluated on the train split.
XML files describe positions/contours, not health or necrosis classes. Test WSIs are processed by run_wsi_inference and predict_clustering.
