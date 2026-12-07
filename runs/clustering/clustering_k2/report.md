**clustering_k2: train and validation**

Experimental ordering only: A has the highest train-cluster median peripheral clear fraction and the final letter has the lowest. The letters are shown as a low-to-high necrosis-compatibility proxy for visualization; this is not a measurement of Bowman's space or a validated clinical grade.

Fit on train only; letter mapping frozen prior to held-out assignments. The peripheral clear fraction is an exploratory proxy, not a diagnosis.

| Model | Split/slide | N | Letter counts | Common silhouette | Median distance | Train criteria |
| --- | --- | --- | --- | --- | --- | --- |
| clustering_k2 | train | 411 | {'A': 379, 'B': 32} | 0.4593 | 1.8497 | 5/5 |
| clustering_k2 | val | 57 | {'A': 57, 'B': 0} | not evaluable | 1.7097 | None |

Letters are ordered on the train split and kept fixed on other splits. They do not constitute a validated clinical classification.
Models at different K values are independent: identical letters do not guarantee identical subgroups across K.
A single occupied cluster renders silhouette/DB/CH not evaluable; a single slide renders Cramér's V not estimable.
Distances belong to the model feature space and are not probabilities. The five criteria are evaluated on the train split.
XML files describe positions/contours, not health or necrosis classes. Test WSIs are processed by run_wsi_inference and predict_clustering.
