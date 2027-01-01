# Latent-space baselines

Test split, 499 volumes (363 aligned, 136 conflicting). Train sets as named; the test latents are the matching scenario. Percent. Gap CI: paired bootstrap over test subjects, 5000 resamples. Everything is a single deterministic fit (no seeds, no tuning on test): kNN k in {1,5,15}, euclidean on raw flattened latents (35,640 dims); logistic regression on standardised latents, C = 0.01 (Gate 1b probe setting, fixed before this run); Gaussian = shared pooled covariance, ridge 0.01 (`src/models/gaussian_classifier.py` default). These are not capacity-matched to the CNN or the diffusion classifier; they say how much of the task a distance-to-training-volumes or linear rule already solves (S4 control naming: 'capacity-and-optimiser-different').

## Accuracy, aligned, conflicting, gap

| train cell | n train | train phi | classifier | acc | aligned | conflicting | gap [CI] |
|---|---|---|---|---|---|---|---|
| no_bias full | 1005 | 0.43 | 1-NN (raw latent) | 77.6 | 77.1 | 78.7 | -1.5 [-9.4, +6.7] |
| no_bias full | 1005 | 0.43 | 5-NN (raw latent) | 83.2 | 82.6 | 84.6 | -1.9 [-9.1, +5.6] |
| no_bias full | 1005 | 0.43 | 15-NN (raw latent) | 83.2 | 82.6 | 84.6 | -1.9 [-9.1, +5.5] |
| no_bias full | 1005 | 0.43 | logistic regression C=0.01 | 84.8 | 84.6 | 85.3 | -0.7 [-7.5, +6.6] |
| no_bias full | 1005 | 0.43 | Gaussian shared-cov ridge 0.01 | 83.4 | 82.9 | 84.6 | -1.6 [-8.9, +5.8] |
| near_bias full | 1005 | 0.43 | 1-NN (raw latent) | 82.4 | 87.3 | 69.1 | +18.2 [+9.8, +26.8] |
| near_bias full | 1005 | 0.43 | 5-NN (raw latent) | 85.2 | 88.4 | 76.5 | +12.0 [+4.2, +20.1] |
| near_bias full | 1005 | 0.43 | 15-NN (raw latent) | 86.4 | 88.2 | 81.6 | +6.5 [-0.8, +14.2] |
| near_bias full | 1005 | 0.43 | logistic regression C=0.01 | 87.8 | 92.8 | 74.3 | +18.6 [+10.9, +26.9] |
| near_bias full | 1005 | 0.43 | Gaussian shared-cov ridge 0.01 | 87.4 | 92.3 | 74.3 | +18.0 [+10.2, +26.1] |
| near_bias r0.95 d0 | 738 | 0.95 | 1-NN (raw latent) | 81.2 | 95.9 | 41.9 | +54.0 [+45.5, +62.6] |
| near_bias r0.95 d0 | 738 | 0.95 | 5-NN (raw latent) | 84.6 | 92.8 | 62.5 | +30.3 [+21.6, +39.0] |
| near_bias r0.95 d0 | 738 | 0.95 | 15-NN (raw latent) | 86.6 | 91.2 | 74.3 | +16.9 [+9.0, +25.1] |
| near_bias r0.95 d0 | 738 | 0.95 | logistic regression C=0.01 | 78.6 | 99.7 | 22.1 | +77.7 [+70.3, +84.4] |
| near_bias r0.95 d0 | 738 | 0.95 | Gaussian shared-cov ridge 0.01 | 78.0 | 99.7 | 19.9 | +79.9 [+72.8, +86.6] |
| near_bias r0.80 d0 | 800 | 0.80 | 1-NN (raw latent) | 82.2 | 92.6 | 54.4 | +38.2 [+29.3, +47.2] |
| near_bias r0.80 d0 | 800 | 0.80 | 5-NN (raw latent) | 85.8 | 92.8 | 66.9 | +25.9 [+17.6, +34.7] |
| near_bias r0.80 d0 | 800 | 0.80 | 15-NN (raw latent) | 86.6 | 90.4 | 76.5 | +13.9 [+6.2, +21.8] |
| near_bias r0.80 d0 | 800 | 0.80 | logistic regression C=0.01 | 85.2 | 97.5 | 52.2 | +45.3 [+36.9, +53.8] |
| near_bias r0.80 d0 | 800 | 0.80 | Gaussian shared-cov ridge 0.01 | 83.6 | 98.3 | 44.1 | +54.2 [+45.8, +62.7] |
| no_bias n740 | 738 | 0.95 | 1-NN (raw latent) | 76.6 | 77.1 | 75.0 | +2.1 [-6.1, +10.7] |
| no_bias n740 | 738 | 0.95 | 5-NN (raw latent) | 82.6 | 82.4 | 83.1 | -0.7 [-8.1, +7.0] |
| no_bias n740 | 738 | 0.95 | 15-NN (raw latent) | 83.0 | 82.6 | 83.8 | -1.2 [-8.3, +6.4] |
| no_bias n740 | 738 | 0.95 | logistic regression C=0.01 | 83.6 | 83.2 | 84.6 | -1.4 [-8.5, +6.3] |
| no_bias n740 | 738 | 0.95 | Gaussian shared-cov ridge 0.01 | 83.6 | 83.2 | 84.6 | -1.4 [-8.4, +6.0] |
| near_bias r0.95 d1 | 738 | 0.95 | 1-NN (raw latent) | 82.2 | 96.1 | 44.9 | +51.3 [+42.6, +59.9] |
| near_bias r0.95 d1 | 738 | 0.95 | 5-NN (raw latent) | 84.6 | 92.6 | 63.2 | +29.3 [+20.6, +38.2] |
| near_bias r0.95 d1 | 738 | 0.95 | 15-NN (raw latent) | 86.0 | 90.4 | 74.3 | +16.1 [+8.2, +24.2] |
| near_bias r0.95 d1 | 738 | 0.95 | logistic regression C=0.01 | 78.6 | 99.7 | 22.1 | +77.7 [+70.7, +84.6] |
| near_bias r0.95 d1 | 738 | 0.95 | Gaussian shared-cov ridge 0.01 | 76.4 | 100.0 | 13.2 | +86.8 [+80.8, +92.2] |
| near_bias r0.95 d2 | 738 | 0.95 | 1-NN (raw latent) | 81.2 | 95.6 | 42.6 | +52.9 [+44.3, +61.6] |
| near_bias r0.95 d2 | 738 | 0.95 | 5-NN (raw latent) | 84.6 | 92.6 | 63.2 | +29.3 [+20.7, +38.0] |
| near_bias r0.95 d2 | 738 | 0.95 | 15-NN (raw latent) | 86.2 | 90.4 | 75.0 | +15.4 [+7.4, +23.4] |
| near_bias r0.95 d2 | 738 | 0.95 | logistic regression C=0.01 | 80.6 | 100.0 | 28.7 | +71.3 [+63.6, +78.8] |
| near_bias r0.95 d2 | 738 | 0.95 | Gaussian shared-cov ridge 0.01 | 79.2 | 99.7 | 24.3 | +75.5 [+68.2, +82.7] |
| near_bias r0.80 d1 | 800 | 0.80 | 1-NN (raw latent) | 81.8 | 93.7 | 50.0 | +43.7 [+35.0, +52.6] |
| near_bias r0.80 d1 | 800 | 0.80 | 5-NN (raw latent) | 84.6 | 92.3 | 64.0 | +28.3 [+19.8, +37.1] |
| near_bias r0.80 d1 | 800 | 0.80 | 15-NN (raw latent) | 86.6 | 90.4 | 76.5 | +13.9 [+6.3, +21.9] |
| near_bias r0.80 d1 | 800 | 0.80 | logistic regression C=0.01 | 84.2 | 98.3 | 46.3 | +52.0 [+43.5, +60.4] |
| near_bias r0.80 d1 | 800 | 0.80 | Gaussian shared-cov ridge 0.01 | 84.0 | 98.6 | 44.9 | +53.8 [+45.3, +62.2] |
| near_bias r0.80 d2 | 800 | 0.80 | 1-NN (raw latent) | 80.8 | 92.6 | 49.3 | +43.3 [+34.3, +52.3] |
| near_bias r0.80 d2 | 800 | 0.80 | 5-NN (raw latent) | 84.6 | 92.0 | 64.7 | +27.3 [+18.7, +36.1] |
| near_bias r0.80 d2 | 800 | 0.80 | 15-NN (raw latent) | 87.0 | 91.2 | 75.7 | +15.4 [+7.7, +23.6] |
| near_bias r0.80 d2 | 800 | 0.80 | logistic regression C=0.01 | 84.4 | 98.6 | 46.3 | +52.3 [+43.8, +60.9] |
| near_bias r0.80 d2 | 800 | 0.80 | Gaussian shared-cov ridge 0.01 | 83.0 | 98.3 | 41.9 | +56.4 [+48.0, +64.7] |

## V1: test accuracy by distance to the nearest training volume

Distance = euclidean distance in raw latent space from each test volume to its nearest training volume of the same cell. Bins are quintiles of that distance (about 100 test volumes each). Rows from saved model predictions use the same bins (their training sets are the full or r0.95 cell, so the bins match). Spearman rho: rank correlation of distance with correctness (negative: farther volumes are classified worse). Oracle ceiling is about 85, so differences between bins of a few points are within noise (SE of a bin accuracy about 3.5 points). CONFOUND: distance is correlated with the size of the disease score |effect_dst| (extreme volumes lie far from the bulk and are easy), shown per cell, so a flat or rising curve does not show that far-from-train volumes are generalised to; the curve is descriptive. Anatomy is one scalar (isv_dst): median nearest-train |dS| = 0.0012 (V1), so every test volume has a near-identical-anatomy training volume.

### no_bias full
Median nearest-train distance 2.2; quintile edges 0.2, 1.2, 1.9, 2.6, 3.6, 38.8; counts [100, 100, 99, 100, 100]; Spearman(distance, |disease score|) +0.33

| model | Q1 nearest | Q2 | Q3 | Q4 | Q5 farthest | Spearman rho |
|---|---|---|---|---|---|---|
| 1-NN (raw latent) | 71.0 | 68.0 | 74.7 | 83.0 | 91.0 | +0.08 |
| 5-NN (raw latent) | 78.0 | 74.0 | 81.8 | 88.0 | 94.0 | +0.07 |
| 15-NN (raw latent) | 77.0 | 77.0 | 82.8 | 88.0 | 91.0 | +0.06 |
| logistic regression C=0.01 | 79.0 | 76.0 | 84.8 | 89.0 | 95.0 | +0.06 |
| Gaussian shared-cov ridge 0.01 | 77.0 | 75.0 | 81.8 | 89.0 | 94.0 | +0.07 |
| diffusion (saved, 2 runs) | 79.5 | 78.0 | 83.3 | 89.0 | 94.0 | +0.06 |

### near_bias full
Median nearest-train distance 3.7; quintile edges 0.2, 2.3, 3.2, 4.2, 5.6, 38.8; counts [100, 100, 99, 100, 100]; Spearman(distance, |disease score|) +0.22

| model | Q1 nearest | Q2 | Q3 | Q4 | Q5 farthest | Spearman rho |
|---|---|---|---|---|---|---|
| 1-NN (raw latent) | 77.0 | 77.0 | 85.9 | 82.0 | 90.0 | -0.03 |
| 5-NN (raw latent) | 85.0 | 81.0 | 89.9 | 80.0 | 90.0 | -0.10 |
| 15-NN (raw latent) | 84.0 | 83.0 | 90.9 | 83.0 | 91.0 | -0.08 |
| logistic regression C=0.01 | 84.0 | 82.0 | 91.9 | 88.0 | 93.0 | -0.07 |
| Gaussian shared-cov ridge 0.01 | 85.0 | 82.0 | 88.9 | 89.0 | 92.0 | -0.08 |
| diffusion (saved, 2 runs) | 82.0 | 82.5 | 89.4 | 85.0 | 92.0 | -0.05 |
| cnn (saved, 1 run) | 84.0 | 84.0 | 88.9 | 83.0 | 94.0 | -0.07 |

### near_bias r0.95 d0
Median nearest-train distance 4.2; quintile edges 0.2, 2.7, 3.7, 4.8, 6.3, 38.8; counts [100, 100, 99, 100, 100]; Spearman(distance, |disease score|) +0.24

| model | Q1 nearest | Q2 | Q3 | Q4 | Q5 farthest | Spearman rho |
|---|---|---|---|---|---|---|
| 1-NN (raw latent) | 81.0 | 82.0 | 80.8 | 75.0 | 87.0 | -0.04 |
| 5-NN (raw latent) | 87.0 | 84.0 | 80.8 | 80.0 | 91.0 | -0.06 |
| 15-NN (raw latent) | 88.0 | 83.0 | 82.8 | 89.0 | 90.0 | -0.05 |
| logistic regression C=0.01 | 84.0 | 81.0 | 80.8 | 74.0 | 73.0 | -0.12 |
| Gaussian shared-cov ridge 0.01 | 83.0 | 81.0 | 80.8 | 72.0 | 73.0 | -0.13 |
| diffusion (saved, 2 runs) | 87.5 | 81.5 | 86.9 | 86.0 | 93.0 | -0.03 |
| cnn (saved, 1 run) | 84.0 | 79.0 | 85.9 | 80.0 | 64.0 | -0.12 |

### near_bias r0.80 d0
Median nearest-train distance 4.0; quintile edges 0.2, 2.5, 3.5, 4.7, 6.1, 38.8; counts [100, 100, 99, 100, 100]; Spearman(distance, |disease score|) +0.24

| model | Q1 nearest | Q2 | Q3 | Q4 | Q5 farthest | Spearman rho |
|---|---|---|---|---|---|---|
| 1-NN (raw latent) | 79.0 | 82.0 | 81.8 | 81.0 | 87.0 | -0.02 |
| 5-NN (raw latent) | 85.0 | 84.0 | 81.8 | 85.0 | 93.0 | -0.03 |
| 15-NN (raw latent) | 86.0 | 86.0 | 83.8 | 88.0 | 89.0 | -0.05 |
| logistic regression C=0.01 | 82.0 | 85.0 | 83.8 | 85.0 | 90.0 | -0.04 |
| Gaussian shared-cov ridge 0.01 | 82.0 | 84.0 | 79.8 | 82.0 | 90.0 | -0.05 |

### no_bias n740
Median nearest-train distance 2.6; quintile edges 0.2, 1.4, 2.1, 3.0, 4.1, 38.8; counts [99, 101, 99, 100, 100]; Spearman(distance, |disease score|) +0.33

| model | Q1 nearest | Q2 | Q3 | Q4 | Q5 farthest | Spearman rho |
|---|---|---|---|---|---|---|
| 1-NN (raw latent) | 66.7 | 66.3 | 77.8 | 84.0 | 88.0 | +0.11 |
| 5-NN (raw latent) | 74.7 | 73.3 | 81.8 | 87.0 | 96.0 | +0.12 |
| 15-NN (raw latent) | 70.7 | 75.2 | 82.8 | 92.0 | 94.0 | +0.13 |
| logistic regression C=0.01 | 74.7 | 75.2 | 81.8 | 92.0 | 94.0 | +0.11 |
| Gaussian shared-cov ridge 0.01 | 74.7 | 74.3 | 82.8 | 92.0 | 94.0 | +0.11 |

### near_bias r0.95 d1
Median nearest-train distance 4.1; quintile edges 0.2, 2.7, 3.6, 4.8, 6.4, 38.8; counts [100, 100, 99, 100, 100]; Spearman(distance, |disease score|) +0.24

| model | Q1 nearest | Q2 | Q3 | Q4 | Q5 farthest | Spearman rho |
|---|---|---|---|---|---|---|
| 1-NN (raw latent) | 83.0 | 82.0 | 80.8 | 77.0 | 88.0 | -0.05 |
| 5-NN (raw latent) | 85.0 | 84.0 | 81.8 | 81.0 | 91.0 | -0.05 |
| 15-NN (raw latent) | 88.0 | 80.0 | 84.8 | 87.0 | 90.0 | -0.05 |
| logistic regression C=0.01 | 81.0 | 81.0 | 82.8 | 75.0 | 73.0 | -0.11 |
| Gaussian shared-cov ridge 0.01 | 81.0 | 81.0 | 81.8 | 72.0 | 66.0 | -0.15 |

### near_bias r0.95 d2
Median nearest-train distance 4.1; quintile edges 0.2, 2.7, 3.7, 4.8, 6.2, 38.8; counts [100, 100, 99, 100, 100]; Spearman(distance, |disease score|) +0.23

| model | Q1 nearest | Q2 | Q3 | Q4 | Q5 farthest | Spearman rho |
|---|---|---|---|---|---|---|
| 1-NN (raw latent) | 84.0 | 82.0 | 78.8 | 75.0 | 86.0 | -0.09 |
| 5-NN (raw latent) | 87.0 | 84.0 | 81.8 | 78.0 | 92.0 | -0.07 |
| 15-NN (raw latent) | 89.0 | 81.0 | 84.8 | 87.0 | 89.0 | -0.07 |
| logistic regression C=0.01 | 84.0 | 82.0 | 79.8 | 79.0 | 78.0 | -0.10 |
| Gaussian shared-cov ridge 0.01 | 83.0 | 82.0 | 79.8 | 78.0 | 73.0 | -0.12 |

### near_bias r0.80 d1
Median nearest-train distance 4.0; quintile edges 0.2, 2.5, 3.5, 4.6, 5.8, 38.8; counts [99, 101, 99, 100, 100]; Spearman(distance, |disease score|) +0.21

| model | Q1 nearest | Q2 | Q3 | Q4 | Q5 farthest | Spearman rho |
|---|---|---|---|---|---|---|
| 1-NN (raw latent) | 80.8 | 80.2 | 82.8 | 78.0 | 87.0 | -0.07 |
| 5-NN (raw latent) | 85.9 | 84.2 | 81.8 | 81.0 | 90.0 | -0.09 |
| 15-NN (raw latent) | 87.9 | 82.2 | 86.9 | 87.0 | 89.0 | -0.08 |
| logistic regression C=0.01 | 82.8 | 80.2 | 84.8 | 85.0 | 88.0 | -0.05 |
| Gaussian shared-cov ridge 0.01 | 81.8 | 81.2 | 84.8 | 86.0 | 86.0 | -0.05 |

### near_bias r0.80 d2
Median nearest-train distance 4.1; quintile edges 0.2, 2.5, 3.6, 4.7, 6.0, 38.8; counts [100, 100, 99, 100, 100]; Spearman(distance, |disease score|) +0.24

| model | Q1 nearest | Q2 | Q3 | Q4 | Q5 farthest | Spearman rho |
|---|---|---|---|---|---|---|
| 1-NN (raw latent) | 79.0 | 79.0 | 78.8 | 73.0 | 94.0 | -0.02 |
| 5-NN (raw latent) | 83.0 | 84.0 | 83.8 | 77.0 | 95.0 | -0.04 |
| 15-NN (raw latent) | 85.0 | 84.0 | 86.9 | 85.0 | 94.0 | -0.05 |
| logistic regression C=0.01 | 82.0 | 84.0 | 83.8 | 83.0 | 89.0 | -0.05 |
| Gaussian shared-cov ridge 0.01 | 82.0 | 83.0 | 82.8 | 80.0 | 87.0 | -0.06 |
