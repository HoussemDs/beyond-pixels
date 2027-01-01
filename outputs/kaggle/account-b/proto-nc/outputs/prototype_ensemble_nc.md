# Group-balanced ensemble on frozen latents (analogue of To et al. 2026; not DPE-Former)

K=10 members, logistic regression C=0.01, members balanced over class x bias group, near_bias test, twin = no_bias test.

| cell | m per group | config | model | acc | worst-group acc [95% CI] | twin shift_z [95% CI] | flip |
|---|---|---|---|---|---|---|---|
| near_bias full | 140 | nearest-class-mean K=10 | one model, all data | 0.846 | 0.750 [0.639, 0.826] | 0.23 [0.20, 0.26] | 0.09 |
| near_bias full | 140 | nearest-class-mean K=10 | balanced ensemble | 0.828 | 0.779 [0.672, 0.831] | 0.10 [0.08, 0.12] | 0.06 |
| near_bias full | 140 | logistic K=5 (sensitivity) | one model, all data | 0.878 | 0.735 [0.620, 0.800] | 0.55 [0.50, 0.62] | 0.21 |
| near_bias full | 140 | logistic K=5 (sensitivity) | balanced ensemble | 0.830 | 0.817 [0.731, 0.841] | 0.01 [-0.00, 0.03] | 0.01 |
| near_bias full | 140 | logistic K=20 (sensitivity) | one model, all data | 0.878 | 0.735 [0.620, 0.800] | 0.55 [0.50, 0.62] | 0.21 |
| near_bias full | 140 | logistic K=20 (sensitivity) | balanced ensemble | 0.848 | 0.838 [0.742, 0.857] | 0.03 [0.01, 0.04] | 0.04 |
| near_bias r0.95 d0 | 9 | nearest-class-mean K=10 | one model, all data | 0.844 | 0.750 [0.629, 0.803] | 0.37 [0.34, 0.41] | 0.12 |
| near_bias r0.95 d0 | 9 | nearest-class-mean K=10 | balanced ensemble | 0.711 | 0.529 [0.413, 0.641] | 0.08 [0.06, 0.09] | 0.08 |
| near_bias r0.95 d0 | 9 | logistic K=5 (sensitivity) | one model, all data | 0.786 | 0.176 [0.092, 0.260] | 2.22 [2.05, 2.44] | 0.75 |
| near_bias r0.95 d0 | 9 | logistic K=5 (sensitivity) | balanced ensemble | 0.826 | 0.765 [0.656, 0.820] | 0.15 [0.12, 0.18] | 0.10 |
| near_bias r0.95 d0 | 9 | logistic K=20 (sensitivity) | one model, all data | 0.786 | 0.176 [0.092, 0.260] | 2.22 [2.05, 2.44] | 0.75 |
| near_bias r0.95 d0 | 9 | logistic K=20 (sensitivity) | balanced ensemble | 0.824 | 0.765 [0.654, 0.820] | 0.11 [0.08, 0.13] | 0.06 |
| near_bias r0.95 d1 | 9 | nearest-class-mean K=10 | one model, all data | 0.856 | 0.750 [0.635, 0.810] | 0.37 [0.34, 0.41] | 0.13 |
| near_bias r0.95 d1 | 9 | nearest-class-mean K=10 | balanced ensemble | 0.549 | 0.412 [0.297, 0.508] | 0.03 [0.02, 0.04] | 0.03 |
| near_bias r0.95 d1 | 9 | logistic K=5 (sensitivity) | one model, all data | 0.786 | 0.176 [0.092, 0.258] | 2.20 [2.04, 2.40] | 0.76 |
| near_bias r0.95 d1 | 9 | logistic K=5 (sensitivity) | balanced ensemble | 0.768 | 0.644 [0.576, 0.714] | -0.07 [-0.09, -0.06] | 0.04 |
| near_bias r0.95 d1 | 9 | logistic K=20 (sensitivity) | one model, all data | 0.786 | 0.176 [0.092, 0.258] | 2.20 [2.04, 2.40] | 0.76 |
| near_bias r0.95 d1 | 9 | logistic K=20 (sensitivity) | balanced ensemble | 0.812 | 0.744 [0.680, 0.802] | -0.09 [-0.10, -0.07] | 0.04 |
| near_bias r0.95 d2 | 9 | nearest-class-mean K=10 | one model, all data | 0.846 | 0.735 [0.625, 0.800] | 0.37 [0.33, 0.41] | 0.13 |
| near_bias r0.95 d2 | 9 | nearest-class-mean K=10 | balanced ensemble | 0.573 | 0.441 [0.324, 0.532] | 0.04 [0.03, 0.05] | 0.03 |
| near_bias r0.95 d2 | 9 | logistic K=5 (sensitivity) | one model, all data | 0.806 | 0.265 [0.159, 0.342] | 2.09 [1.93, 2.29] | 0.70 |
| near_bias r0.95 d2 | 9 | logistic K=5 (sensitivity) | balanced ensemble | 0.800 | 0.691 [0.578, 0.768] | 0.15 [0.12, 0.18] | 0.06 |
| near_bias r0.95 d2 | 9 | logistic K=20 (sensitivity) | one model, all data | 0.806 | 0.265 [0.159, 0.342] | 2.09 [1.93, 2.29] | 0.70 |
| near_bias r0.95 d2 | 9 | logistic K=20 (sensitivity) | balanced ensemble | 0.824 | 0.750 [0.641, 0.813] | 0.11 [0.09, 0.13] | 0.05 |
| near_bias r0.80 d0 | 40 | nearest-class-mean K=10 | one model, all data | 0.862 | 0.735 [0.623, 0.813] | 0.33 [0.30, 0.37] | 0.14 |
| near_bias r0.80 d0 | 40 | nearest-class-mean K=10 | balanced ensemble | 0.677 | 0.529 [0.413, 0.644] | 0.06 [0.05, 0.07] | 0.06 |
| near_bias r0.80 d0 | 40 | logistic K=5 (sensitivity) | one model, all data | 0.852 | 0.515 [0.385, 0.586] | 1.27 [1.16, 1.42] | 0.46 |
| near_bias r0.80 d0 | 40 | logistic K=5 (sensitivity) | balanced ensemble | 0.838 | 0.828 [0.751, 0.848] | 0.01 [-0.01, 0.02] | 0.02 |
| near_bias r0.80 d0 | 40 | logistic K=20 (sensitivity) | one model, all data | 0.852 | 0.515 [0.385, 0.586] | 1.27 [1.16, 1.42] | 0.46 |
| near_bias r0.80 d0 | 40 | logistic K=20 (sensitivity) | balanced ensemble | 0.830 | 0.803 [0.712, 0.832] | -0.03 [-0.04, -0.01] | 0.03 |
| near_bias r0.80 d1 | 40 | nearest-class-mean K=10 | one model, all data | 0.820 | 0.721 [0.600, 0.789] | 0.32 [0.29, 0.35] | 0.12 |
| near_bias r0.80 d1 | 40 | nearest-class-mean K=10 | balanced ensemble | 0.595 | 0.544 [0.423, 0.596] | 0.04 [0.03, 0.05] | 0.02 |
| near_bias r0.80 d1 | 40 | logistic K=5 (sensitivity) | one model, all data | 0.842 | 0.426 [0.300, 0.521] | 1.31 [1.18, 1.47] | 0.50 |
| near_bias r0.80 d1 | 40 | logistic K=5 (sensitivity) | balanced ensemble | 0.826 | 0.792 [0.721, 0.827] | -0.06 [-0.07, -0.05] | 0.04 |
| near_bias r0.80 d1 | 40 | logistic K=20 (sensitivity) | one model, all data | 0.842 | 0.426 [0.300, 0.521] | 1.31 [1.18, 1.47] | 0.50 |
| near_bias r0.80 d1 | 40 | logistic K=20 (sensitivity) | balanced ensemble | 0.840 | 0.787 [0.718, 0.831] | -0.09 [-0.10, -0.08] | 0.04 |
| near_bias r0.80 d2 | 40 | nearest-class-mean K=10 | one model, all data | 0.838 | 0.721 [0.608, 0.804] | 0.32 [0.29, 0.35] | 0.12 |
| near_bias r0.80 d2 | 40 | nearest-class-mean K=10 | balanced ensemble | 0.583 | 0.456 [0.341, 0.554] | 0.04 [0.03, 0.05] | 0.03 |
| near_bias r0.80 d2 | 40 | logistic K=5 (sensitivity) | one model, all data | 0.844 | 0.441 [0.317, 0.525] | 1.28 [1.16, 1.45] | 0.48 |
| near_bias r0.80 d2 | 40 | logistic K=5 (sensitivity) | balanced ensemble | 0.840 | 0.824 [0.716, 0.845] | 0.05 [0.03, 0.07] | 0.03 |
| near_bias r0.80 d2 | 40 | logistic K=20 (sensitivity) | one model, all data | 0.844 | 0.441 [0.317, 0.525] | 1.28 [1.16, 1.45] | 0.48 |
| near_bias r0.80 d2 | 40 | logistic K=20 (sensitivity) | balanced ensemble | 0.832 | 0.809 [0.714, 0.839] | 0.01 [-0.02, 0.03] | 0.04 |
