# Group-balanced ensemble on frozen latents (analogue of To et al. 2026; not DPE-Former)

K=10 members, logistic regression C=0.01, members balanced over class x bias group, near_bias test, twin = no_bias test.

| cell | m per group | model | acc | worst-group acc [95% CI] | twin shift_z [95% CI] | flip |
|---|---|---|---|---|---|---|
| near_bias full | 140 | one model, all data | 0.878 | 0.735 [0.620, 0.800] | 0.55 [0.50, 0.62] | 0.21 |
| near_bias full | 140 | balanced ensemble | 0.838 | 0.836 [0.732, 0.847] | 0.04 [0.02, 0.05] | 0.04 |
| near_bias r0.95 d0 | 9 | one model, all data | 0.786 | 0.176 [0.092, 0.260] | 2.22 [2.05, 2.44] | 0.75 |
| near_bias r0.95 d0 | 9 | balanced ensemble | 0.826 | 0.779 [0.667, 0.827] | 0.15 [0.12, 0.17] | 0.08 |
| near_bias r0.95 d1 | 9 | one model, all data | 0.786 | 0.176 [0.092, 0.258] | 2.20 [2.04, 2.40] | 0.76 |
| near_bias r0.95 d1 | 9 | balanced ensemble | 0.784 | 0.678 [0.612, 0.743] | -0.05 [-0.07, -0.04] | 0.04 |
| near_bias r0.95 d2 | 9 | one model, all data | 0.806 | 0.265 [0.159, 0.342] | 2.09 [1.93, 2.29] | 0.70 |
| near_bias r0.95 d2 | 9 | balanced ensemble | 0.816 | 0.735 [0.628, 0.790] | 0.16 [0.13, 0.19] | 0.07 |
| near_bias r0.80 d0 | 40 | one model, all data | 0.852 | 0.515 [0.385, 0.586] | 1.27 [1.16, 1.42] | 0.46 |
| near_bias r0.80 d0 | 40 | balanced ensemble | 0.842 | 0.814 [0.746, 0.848] | -0.01 [-0.03, 0.00] | 0.02 |
| near_bias r0.80 d1 | 40 | one model, all data | 0.842 | 0.426 [0.300, 0.521] | 1.31 [1.18, 1.47] | 0.50 |
| near_bias r0.80 d1 | 40 | balanced ensemble | 0.840 | 0.787 [0.718, 0.831] | -0.08 [-0.09, -0.07] | 0.04 |
| near_bias r0.80 d2 | 40 | one model, all data | 0.844 | 0.441 [0.317, 0.525] | 1.28 [1.16, 1.45] | 0.48 |
| near_bias r0.80 d2 | 40 | balanced ensemble | 0.828 | 0.822 [0.721, 0.837] | 0.03 [0.00, 0.05] | 0.04 |
