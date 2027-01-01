# Group-balanced ensemble on frozen latents (analogue of To et al. 2026; not DPE-Former)

K=10 members, logistic regression C=0.01, members balanced over class x bias group, near_bias test, twin = no_bias test.

| cell | m per group | config | model | acc | worst-group acc [95% CI] | twin shift_z [95% CI] | flip |
|---|---|---|---|---|---|---|---|
| far_bias full | 140 | nearest-class-mean K=10 | one model, all data | 0.824 | 0.706 [0.578, 0.765] | 0.52 [0.48, 0.56] | 0.18 |
| far_bias full | 140 | nearest-class-mean K=10 | balanced ensemble | 0.822 | 0.787 [0.723, 0.824] | -0.21 [-0.24, -0.18] | 0.08 |
| far_bias full | 140 | logistic K=5 (sensitivity) | one model, all data | 0.874 | 0.735 [0.613, 0.789] | 0.55 [0.49, 0.62] | 0.21 |
| far_bias full | 140 | logistic K=5 (sensitivity) | balanced ensemble | 0.840 | 0.824 [0.726, 0.847] | 0.00 [-0.02, 0.03] | 0.04 |
| far_bias full | 140 | logistic K=20 (sensitivity) | one model, all data | 0.874 | 0.735 [0.613, 0.789] | 0.55 [0.49, 0.62] | 0.21 |
| far_bias full | 140 | logistic K=20 (sensitivity) | balanced ensemble | 0.842 | 0.809 [0.714, 0.850] | 0.01 [-0.02, 0.04] | 0.04 |
