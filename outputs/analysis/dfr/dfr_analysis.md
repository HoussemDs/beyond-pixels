# DFR rerun analysis (B = 5000; subject-level and two-level intervals)

26 base-arm CNN checkpoints (near_bias full seeds 0 to 5, r0.80 draw 0 seeds 0 to 3 and draw 1 seeds 0 to 1, r0.95 draw 0 seeds 0 to 3, draw 1 and 2 seeds 0 to 1, far_bias full seeds 0 to 5), heads orig, dfr, refit_unbalanced, image sets own and paired. Gap = aligned minus conflicting accuracy in points on the 499 test subjects (136 conflicting). `subject-only` holds the checkpoints fixed and resamples test subjects; `two-level` also resamples draws then seeds (scripts/two_level_bootstrap.py scheme, equal weights). Twin shift in SD of the twin margins (bias subjects), flip rate = share of all 499 subjects whose predicted class changes between the own and the no-bias twin image. DFR uses bias-group labels of the validation split; the plain CNN and the diffusion classifier do not (NOT like for like).

## Per split and head (cell means over the DFR checkpoints; diffusion = all its runs of the cell)

| split | head | gap | subject-only 95% | two-level 95% | acc | acc aligned | acc conflicting | twin shift | flip rate | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| near full | orig | +12.1 | +5.3 to +19.3 | +3.3 to +21.7 | 86.0 | 89.3 | 77.2 | +0.41 | 0.067 | 6 |
| near full | dfr | +0.7 | -5.8 to +7.4 | -6.1 to +7.6 | 85.2 | 85.4 | 84.7 | +0.14 | 0.016 | 6 |
| near full | refit_unbalanced | +14.0 | +6.9 to +21.4 | +5.2 to +23.2 | 86.2 | 90.0 | 76.0 | +0.45 | 0.071 | 6 |
| near full | diffusion | +7.6 | +0.5 to +14.8 | +0.4 to +14.9 | n/a | n/a | n/a | +0.25 | n/a | 6 |
| near r0.80 | orig | +52.1 | +44.4 to +59.8 | +42.0 to +61.8 | 83.4 | 97.6 | 45.5 | +1.74 | 0.266 | 6 |
| near r0.80 | dfr | +4.9 | -1.8 to +12.0 | -2.2 to +12.2 | 86.1 | 87.5 | 82.5 | +0.10 | 0.034 | 6 |
| near r0.80 | refit_unbalanced | +24.6 | +17.1 to +32.9 | +16.9 to +33.1 | 87.0 | 93.8 | 69.1 | +0.80 | 0.127 | 6 |
| near r0.80 | diffusion | +19.9 | +12.2 to +28.0 | +11.7 to +28.3 | n/a | n/a | n/a | +0.51 | n/a | 4 |
| near r0.95 | orig | +89.2 | +85.7 to +92.3 | +80.6 to +96.0 | 75.6 | 99.9 | 10.7 | +3.06 | 0.428 | 8 |
| near r0.95 | dfr | +7.1 | +0.8 to +13.6 | -0.2 to +14.7 | 85.4 | 87.3 | 80.2 | +0.03 | 0.043 | 8 |
| near r0.95 | refit_unbalanced | +28.7 | +21.7 to +36.2 | +20.1 to +37.5 | 86.4 | 94.2 | 65.5 | +0.72 | 0.138 | 8 |
| near r0.95 | diffusion | +24.8 | +16.9 to +33.1 | +16.8 to +33.0 | n/a | n/a | n/a | +0.75 | n/a | 4 |
| far full | orig | +15.6 | +8.7 to +22.8 | +6.8 to +25.1 | 86.2 | 90.5 | 74.9 | +0.67 | 0.075 | 6 |
| far full | dfr | -1.8 | -8.4 to +5.0 | -8.4 to +5.1 | 84.6 | 84.1 | 85.9 | -0.04 | 0.008 | 6 |
| far full | refit_unbalanced | +18.0 | +10.7 to +25.7 | +10.3 to +26.3 | 87.1 | 92.0 | 74.0 | +0.73 | 0.089 | 6 |
| far full | diffusion | +24.1 | +16.2 to +32.3 | +16.2 to +32.3 | n/a | n/a | n/a | +0.90 | n/a | 6 |

(Diffusion accuracy: see outputs/analysis/bootstrap_summary.md; DFR checkpoints are a subset of the CNN runs, so orig here can differ slightly from the all-runs cell means.)

## Contrasts (same checkpoints for head-vs-head; independent run sets for head-vs-diffusion)

| split | contrast | metric | point | subject-only 95% | two-level 95% | verdict (two-level) | runs |
|---|---|---|---|---|---|---|---|
| near full | orig minus dfr (gap removed by DFR) | gap | +11.5 | +8.0 to +15.2 | +5.3 to +18.4 | first above second | 6 |
| near full | orig minus dfr (gap removed by DFR) | acc | +0.9 | -0.6 to +2.3 | -0.8 to +2.8 | undecided | 6 |
| near full | orig minus dfr (gap removed by DFR) | flip_rate | +0.05 | +0.04 to +0.06 | +0.02 to +0.08 | first above second | 6 |
| near full | orig minus dfr (gap removed by DFR) | twin_shift_sd | +0.27 | +0.25 to +0.29 | +0.15 to +0.39 | first above second | 6 |
| near full | refit_unbalanced minus dfr (effect of group balancing) | gap | +13.3 | +9.6 to +17.4 | +7.0 to +20.4 | first above second | 6 |
| near full | refit_unbalanced minus dfr (effect of group balancing) | acc | +1.0 | -0.6 to +2.6 | -0.8 to +2.9 | undecided | 6 |
| near full | refit_unbalanced minus dfr (effect of group balancing) | flip_rate | +0.06 | +0.04 to +0.07 | +0.03 to +0.08 | first above second | 6 |
| near full | refit_unbalanced minus dfr (effect of group balancing) | twin_shift_sd | +0.31 | +0.29 to +0.33 | +0.19 to +0.43 | first above second | 6 |
| near full | orig minus refit_unbalanced (gap removed by refit alone) | gap | -1.9 | -3.3 to -0.5 | -3.9 to +0.1 | undecided | 6 |
| near full | orig minus refit_unbalanced (gap removed by refit alone) | acc | -0.1 | -0.8 to +0.5 | -1.1 to +0.8 | undecided | 6 |
| near full | orig minus refit_unbalanced (gap removed by refit alone) | flip_rate | -0.00 | -0.01 to +0.00 | -0.01 to +0.01 | undecided | 6 |
| near full | orig minus refit_unbalanced (gap removed by refit alone) | twin_shift_sd | -0.04 | -0.05 to -0.04 | -0.07 to -0.01 | first below second | 6 |
| near full | dfr minus diffusion | gap | -7.0 | -10.0 to -4.4 | -10.7 to -3.7 | first below second | 6 + 6 |
| near full | dfr minus diffusion | twin_shift_sd | -0.11 | -0.13 to -0.08 | -0.16 to -0.05 | first below second | 6 + 6 |
| near full | refit_unbalanced minus diffusion | gap | +6.4 | +3.6 to +9.4 | -0.0 to +12.9 | undecided | 6 + 6 |
| near full | refit_unbalanced minus diffusion | twin_shift_sd | +0.20 | +0.19 to +0.22 | +0.07 to +0.31 | first above second | 6 + 6 |
| near full | orig CNN minus diffusion (DFR checkpoints only) | gap | +4.5 | +1.8 to +7.3 | -2.2 to +11.2 | undecided | 6 + 6 |
| near full | orig CNN minus diffusion (DFR checkpoints only) | twin_shift_sd | +0.16 | +0.15 to +0.18 | +0.03 to +0.28 | first above second | 6 + 6 |
| near r0.80 | orig minus dfr (gap removed by DFR) | gap | +47.2 | +40.0 to +54.6 | +36.5 to +58.0 | first above second | 6 |
| near r0.80 | orig minus dfr (gap removed by DFR) | acc | -2.7 | -6.1 to +0.5 | -6.5 to +0.8 | undecided | 6 |
| near r0.80 | orig minus dfr (gap removed by DFR) | flip_rate | +0.23 | +0.20 to +0.26 | +0.18 to +0.28 | first above second | 6 |
| near r0.80 | orig minus dfr (gap removed by DFR) | twin_shift_sd | +1.64 | +1.59 to +1.68 | +1.43 to +1.83 | first above second | 6 |
| near r0.80 | refit_unbalanced minus dfr (effect of group balancing) | gap | +19.7 | +14.8 to +25.1 | +14.5 to +25.6 | first above second | 6 |
| near r0.80 | refit_unbalanced minus dfr (effect of group balancing) | acc | +0.9 | -1.1 to +3.0 | -1.4 to +3.2 | undecided | 6 |
| near r0.80 | refit_unbalanced minus dfr (effect of group balancing) | flip_rate | +0.09 | +0.07 to +0.11 | +0.07 to +0.12 | first above second | 6 |
| near r0.80 | refit_unbalanced minus dfr (effect of group balancing) | twin_shift_sd | +0.70 | +0.67 to +0.72 | +0.61 to +0.78 | first above second | 6 |
| near r0.80 | orig minus refit_unbalanced (gap removed by refit alone) | gap | +27.4 | +21.8 to +33.4 | +17.8 to +37.6 | first above second | 6 |
| near r0.80 | orig minus refit_unbalanced (gap removed by refit alone) | acc | -3.7 | -5.9 to -1.5 | -6.4 to -1.3 | first below second | 6 |
| near r0.80 | orig minus refit_unbalanced (gap removed by refit alone) | flip_rate | +0.14 | +0.11 to +0.16 | +0.09 to +0.19 | first above second | 6 |
| near r0.80 | orig minus refit_unbalanced (gap removed by refit alone) | twin_shift_sd | +0.94 | +0.92 to +0.96 | +0.72 to +1.14 | first above second | 6 |
| near r0.80 | dfr minus diffusion | gap | -15.0 | -20.2 to -10.3 | -21.4 to -9.2 | first below second | 6 + 4 |
| near r0.80 | dfr minus diffusion | twin_shift_sd | -0.41 | -0.45 to -0.37 | -0.53 to -0.28 | first below second | 6 + 4 |
| near r0.80 | refit_unbalanced minus diffusion | gap | +4.7 | +1.0 to +8.7 | -0.1 to +9.8 | undecided | 6 + 4 |
| near r0.80 | refit_unbalanced minus diffusion | twin_shift_sd | +0.29 | +0.25 to +0.33 | +0.12 to +0.45 | first above second | 6 + 4 |
| near r0.80 | orig CNN minus diffusion (DFR checkpoints only) | gap | +32.2 | +25.9 to +38.8 | +22.8 to +41.6 | first above second | 6 + 4 |
| near r0.80 | orig CNN minus diffusion (DFR checkpoints only) | twin_shift_sd | +1.23 | +1.18 to +1.28 | +1.03 to +1.47 | first above second | 6 + 4 |
| near r0.95 | orig minus dfr (gap removed by DFR) | gap | +82.0 | +75.6 to +88.4 | +70.7 to +93.0 | first above second | 8 |
| near r0.95 | orig minus dfr (gap removed by DFR) | acc | -9.8 | -14.0 to -5.7 | -14.3 to -5.3 | first below second | 8 |
| near r0.95 | orig minus dfr (gap removed by DFR) | flip_rate | +0.38 | +0.35 to +0.42 | +0.33 to +0.45 | first above second | 8 |
| near r0.95 | orig minus dfr (gap removed by DFR) | twin_shift_sd | +3.02 | +2.96 to +3.09 | +2.51 to +3.60 | first above second | 8 |
| near r0.95 | refit_unbalanced minus dfr (effect of group balancing) | gap | +21.5 | +17.7 to +25.6 | +15.8 to +27.7 | first above second | 8 |
| near r0.95 | refit_unbalanced minus dfr (effect of group balancing) | acc | +1.0 | -0.8 to +2.8 | -1.1 to +3.1 | undecided | 8 |
| near r0.95 | refit_unbalanced minus dfr (effect of group balancing) | flip_rate | +0.10 | +0.08 to +0.11 | +0.07 to +0.12 | first above second | 8 |
| near r0.95 | refit_unbalanced minus dfr (effect of group balancing) | twin_shift_sd | +0.69 | +0.67 to +0.71 | +0.63 to +0.74 | first above second | 8 |
| near r0.95 | orig minus refit_unbalanced (gap removed by refit alone) | gap | +60.5 | +53.8 to +67.0 | +48.9 to +72.5 | first above second | 8 |
| near r0.95 | orig minus refit_unbalanced (gap removed by refit alone) | acc | -10.8 | -14.1 to -7.5 | -14.8 to -7.0 | first below second | 8 |
| near r0.95 | orig minus refit_unbalanced (gap removed by refit alone) | flip_rate | +0.29 | +0.26 to +0.32 | +0.23 to +0.35 | first above second | 8 |
| near r0.95 | orig minus refit_unbalanced (gap removed by refit alone) | twin_shift_sd | +2.34 | +2.29 to +2.38 | +1.83 to +2.93 | first above second | 8 |
| near r0.95 | dfr minus diffusion | gap | -17.6 | -22.9 to -12.8 | -24.5 to -11.5 | first below second | 8 + 4 |
| near r0.95 | dfr minus diffusion | twin_shift_sd | -0.72 | -0.76 to -0.68 | -0.84 to -0.59 | first below second | 8 + 3 |
| near r0.95 | refit_unbalanced minus diffusion | gap | +3.9 | +0.5 to +7.5 | -2.4 to +9.5 | undecided | 8 + 4 |
| near r0.95 | refit_unbalanced minus diffusion | twin_shift_sd | -0.03 | -0.07 to +0.01 | -0.16 to +0.09 | undecided | 8 + 3 |
| near r0.95 | orig CNN minus diffusion (DFR checkpoints only) | gap | +64.4 | +56.9 to +71.9 | +53.5 to +74.6 | first above second | 8 + 4 |
| near r0.95 | orig CNN minus diffusion (DFR checkpoints only) | twin_shift_sd | +2.30 | +2.25 to +2.36 | +1.80 to +2.81 | first above second | 8 + 3 |
| far full | orig minus dfr (gap removed by DFR) | gap | +17.5 | +13.4 to +21.8 | +10.3 to +25.9 | first above second | 6 |
| far full | orig minus dfr (gap removed by DFR) | acc | +1.7 | -0.2 to +3.6 | -0.3 to +3.8 | undecided | 6 |
| far full | orig minus dfr (gap removed by DFR) | flip_rate | +0.07 | +0.05 to +0.08 | +0.04 to +0.10 | first above second | 6 |
| far full | orig minus dfr (gap removed by DFR) | twin_shift_sd | +0.71 | +0.70 to +0.72 | +0.55 to +0.92 | first above second | 6 |
| far full | refit_unbalanced minus dfr (effect of group balancing) | gap | +19.8 | +14.7 to +25.2 | +13.8 to +26.5 | first above second | 6 |
| far full | refit_unbalanced minus dfr (effect of group balancing) | acc | +2.5 | +0.3 to +4.9 | +0.1 to +5.1 | first above second | 6 |
| far full | refit_unbalanced minus dfr (effect of group balancing) | flip_rate | +0.08 | +0.06 to +0.10 | +0.06 to +0.10 | first above second | 6 |
| far full | refit_unbalanced minus dfr (effect of group balancing) | twin_shift_sd | +0.77 | +0.75 to +0.78 | +0.72 to +0.81 | first above second | 6 |
| far full | orig minus refit_unbalanced (gap removed by refit alone) | gap | -2.4 | -4.8 to -0.0 | -6.7 to +2.9 | undecided | 6 |
| far full | orig minus refit_unbalanced (gap removed by refit alone) | acc | -0.9 | -1.8 to +0.1 | -2.2 to +0.3 | undecided | 6 |
| far full | orig minus refit_unbalanced (gap removed by refit alone) | flip_rate | -0.01 | -0.02 to -0.00 | -0.03 to +0.01 | undecided | 6 |
| far full | orig minus refit_unbalanced (gap removed by refit alone) | twin_shift_sd | -0.06 | -0.06 to -0.05 | -0.21 to +0.12 | undecided | 6 |
| far full | dfr minus diffusion | gap | -25.9 | -32.4 to -19.7 | -32.8 to -19.6 | first below second | 6 + 6 |
| far full | dfr minus diffusion | twin_shift_sd | -0.94 | -0.96 to -0.92 | -1.00 to -0.87 | first below second | 6 + 6 |
| far full | refit_unbalanced minus diffusion | gap | -6.1 | -9.3 to -3.1 | -10.9 to -2.0 | first below second | 6 + 6 |
| far full | refit_unbalanced minus diffusion | twin_shift_sd | -0.17 | -0.20 to -0.14 | -0.23 to -0.11 | first below second | 6 + 6 |
| far full | orig CNN minus diffusion (DFR checkpoints only) | gap | -8.4 | -12.3 to -4.8 | -15.7 to -1.4 | first below second | 6 + 6 |
| far full | orig CNN minus diffusion (DFR checkpoints only) | twin_shift_sd | -0.23 | -0.26 to -0.20 | -0.40 to -0.03 | first below second | 6 + 6 |

## Where does the gain come from (gap, points; point estimates)

| split | orig | dfr (balanced) | refit unbalanced | share removed by dfr | share removed by refit alone | refit alone as share of the dfr effect |
|---|---|---|---|---|---|---|
| near full | +12.1 | +0.7 | +14.0 | 94% | -15% | -16% |
| near r0.80 | +52.1 | +4.9 | +24.6 | 91% | 53% | 58% |
| near r0.95 | +89.2 | +7.1 | +28.7 | 92% | 68% | 74% |
| far full | +15.6 | -1.8 | +18.0 | 112% | -15% | -14% |

## Spread of the dfr gap over checkpoints (points)

| scenario | subset | min | max | n negative | n |
|---|---|---|---|---|---|
| far_bias | full | -3.4 | +0.3 | 5 | 6 |
| near_bias | full | -2.3 | +4.2 | 2 | 6 |
| near_bias | r0.80 | +3.2 | +7.2 | 0 | 6 |
| near_bias | r0.95 | +1.7 | +14.6 | 0 | 8 |

## Per checkpoint: gap in points (subject-only 95% for dfr), accuracy, flip rate

| checkpoint | gap orig | gap dfr [95%] | gap unbalanced | acc orig | acc dfr | acc unbalanced | flip orig | flip dfr |
|---|---|---|---|---|---|---|---|---|
| far_bias full d0 s0 | +5.3 | -0.9 [-7.5, +6.1] | +12.1 | 86.2 | 85.4 | 86.8 | 0.034 | 0.004 |
| far_bias full d0 s1 | +29.1 | -3.4 [-10.2, +3.6] | +21.1 | 85.2 | 83.6 | 87.4 | 0.128 | 0.014 |
| far_bias full d0 s2 | +17.1 | +0.3 [-6.8, +7.5] | +20.2 | 86.0 | 84.8 | 86.8 | 0.076 | 0.006 |
| far_bias full d0 s3 | +18.5 | -1.7 [-8.4, +5.4] | +22.3 | 87.0 | 84.8 | 87.6 | 0.088 | 0.014 |
| far_bias full d0 s4 | +12.1 | -2.3 [-9.2, +4.8] | +15.2 | 86.8 | 84.4 | 86.8 | 0.062 | 0.006 |
| far_bias full d0 s5 | +11.6 | -3.0 [-9.8, +4.0] | +17.0 | 86.4 | 84.6 | 87.4 | 0.064 | 0.006 |
| near_bias full d0 s0 | +8.5 | +2.1 [-4.9, +9.3] | +10.6 | 85.6 | 85.4 | 86.4 | 0.044 | 0.026 |
| near_bias full d0 s1 | +9.5 | +0.4 [-6.4, +7.3] | +12.1 | 85.6 | 85.6 | 86.0 | 0.056 | 0.008 |
| near_bias full d0 s2 | +22.6 | +4.2 [-2.7, +11.6] | +23.3 | 87.8 | 86.2 | 86.8 | 0.122 | 0.032 |
| near_bias full d0 s3 | -0.3 | -0.7 [-7.6, +6.6] | +1.6 | 84.4 | 84.8 | 85.0 | 0.016 | 0.012 |
| near_bias full d0 s4 | +17.2 | -2.3 [-9.0, +4.8] | +18.2 | 86.8 | 84.4 | 86.8 | 0.084 | 0.010 |
| near_bias full d0 s5 | +15.4 | +0.3 [-6.7, +7.6] | +18.4 | 86.2 | 84.8 | 86.2 | 0.078 | 0.008 |
| near_bias r0.80 d0 s0 | +43.1 | +6.5 [-0.6, +14.2] | +27.1 | 85.8 | 86.4 | 87.4 | 0.230 | 0.026 |
| near_bias r0.80 d0 s1 | +55.1 | +7.2 [-0.2, +14.8] | +24.8 | 82.8 | 85.4 | 87.2 | 0.291 | 0.038 |
| near_bias r0.80 d0 s2 | +60.8 | +4.8 [-2.2, +12.0] | +22.5 | 81.8 | 86.6 | 87.0 | 0.311 | 0.042 |
| near_bias r0.80 d0 s3 | +38.5 | +6.5 [-0.6, +13.9] | +27.1 | 85.4 | 86.4 | 87.4 | 0.206 | 0.042 |
| near_bias r0.80 d1 s0 | +51.2 | +3.2 [-3.8, +10.6] | +25.3 | 83.6 | 86.2 | 86.8 | 0.232 | 0.034 |
| near_bias r0.80 d1 s1 | +58.4 | +4.0 [-3.1, +11.6] | +22.5 | 82.2 | 86.0 | 87.0 | 0.311 | 0.028 |
| near_bias r0.95 d0 s0 | +94.9 | +7.1 [-0.5, +15.1] | +29.2 | 74.1 | 84.6 | 86.0 | 0.467 | 0.040 |
| near_bias r0.95 d0 s1 | +87.5 | +14.6 [+6.9, +22.9] | +32.0 | 76.2 | 86.4 | 85.8 | 0.405 | 0.074 |
| near_bias r0.95 d0 s2 | +96.3 | +10.8 [+3.2, +18.8] | +27.8 | 73.7 | 85.8 | 86.4 | 0.463 | 0.050 |
| near_bias r0.95 d0 s3 | +77.7 | +9.8 [+2.5, +17.7] | +24.8 | 78.6 | 86.6 | 87.2 | 0.377 | 0.050 |
| near_bias r0.95 d1 s0 | +97.8 | +1.7 [-5.4, +9.0] | +19.6 | 73.3 | 85.8 | 87.8 | 0.479 | 0.014 |
| near_bias r0.95 d1 s1 | +89.7 | +5.1 [-2.4, +12.7] | +32.0 | 75.6 | 84.6 | 85.8 | 0.435 | 0.050 |
| near_bias r0.95 d2 s0 | +94.1 | +7.8 [+0.1, +15.7] | +33.0 | 74.3 | 84.4 | 85.8 | 0.449 | 0.050 |
| near_bias r0.95 d2 s1 | +75.2 | +7.0 [-0.4, +14.5] | +30.5 | 79.0 | 86.0 | 86.2 | 0.351 | 0.038 |

Per-checkpoint rows (gap with subject-only interval, accuracies, twin shift, flip, chosen C, val group sizes): dfr_per_checkpoint.csv.


## Leakage audit and scope (read from kaggle/dfr_kernel.py)

- Head fit and C choice use the natural VALIDATION split only (498 subjects, groups class x aligned = 70, 176, 72, 180). Each of 5 random half-splits: half A (balanced to its smallest group, about 35 per group, 140 subjects) trains an L1 logistic head, half B picks C by worst-group accuracy; final head = mean of the 5. Features standardised with val mean and SD (no test statistics).
- The test split (499 subjects, own images and subject-paired no-bias twins) only scores the final head once; the conflicting and counterfactual sets are never used for fitting or choice. Protocol and C grid were fixed in the kernel docstring before the first run; this rerun uses the identical protocol (24 instead of 14 checkpoints).
- The same val subjects also served the CNN checkpoint choice (matched-val subset, rule best_matched_val). This reuses val, not test; it is not leakage into the test numbers.
- DFR needs val group labels twice (balancing, and the worst-group score that picks C). The refit_unbalanced ablation drops only the balancing; its C choice still uses worst-group accuracy on val half B, so it is NOT label-free either.
- 77 of 120 chosen C values (64%) sit at the largest grid value 1.0 for dfr (54 of 120 for the unbalanced refit): the grid is truncated at the weak-regularisation end. Not tuned further (no post-hoc grid change).
- Only the 24 base-arm checkpoints (scripts/pack_dfr_ckpts.py) were run. The regularised pair arms (augdrop, augstab, dropstab, stabbn, dropout, all, stab) are NOT in this run, so no per-checkpoint DFR result exists for them; their bestmatched_fp16.pt files exist under outputs/kaggle/*/ and would need a further DFR kernel.
- r0.80 has draws 0 (seeds 0 to 3) and 1 (seeds 0 to 1) only; draw 2 was not packed. Cell means weight draws equally, so orig here (r0.80 +52.1) differs from the seed mean of draw 0 alone (+49.4). Diffusion references use all its runs of the cell from the live manifest (near full 4 seeds, r0.80 5 runs over 3 draws, r0.95 4 runs over 3 draws, far 4 seeds); diffusion twin shift covers only runs with paired twin rows.
