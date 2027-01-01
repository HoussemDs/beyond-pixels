# Paired bootstrap summary

Source of runs: outputs/manifest.csv. 5000 paired resamples of 499 test subjects (363 aligned, 136 conflicting), seed 20261112. All numbers in percentage points, 95% CI.

## Caveats
- Resampling unit: test subject (499, 136 conflicting), B paired resamples (see header), percentile 95% CI; p is the two-sided bootstrap sign p.
- Seed variance is NOT in these CIs: rows flagged single_seed use one training seed. Diffusion seeds agree on 95-99% of predictions and use one fixed noise seed (S6).
- CNN rows use the checkpoint with the best accuracy on the MATCHED validation set (primary rule); last epoch and best natural-val loss are sensitivities in the same prediction files. Every CNN arm is reported (analysis-plan 15 Nov).
- r0.95 rows are one subsample draw (draw 0, D1). near_bias r0.95 vs no_bias full is NOT matched-N (matched n740 diffusion eval CSVs are Kaggle-only).
- Oracle = sign of effect_dst (the disease variable of the generator); a ceiling for any classifier of disease from D alone.

## Oracle ceiling
- accuracy 85.2 [82.0, 88.2] (bootstrap range of the accuracy under test resampling), gap -2.2 [-8.9, +4.6]

## Per-cell gap (aligned minus conflicting)

| family | variant | scenario | subset | draw | train seed | n seeds | acc | aligned | conflicting | gap [CI] | acc - oracle [CI] | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cnn | v2 | far_bias | full | 0 | 0 | 1 | 86.2 | 87.6 | 82.4 | +5.3 [-2.0, +12.4] | +1.0 [-0.6, +2.6] | single seed |
| cnn | v2 | far_bias | full | 0 | 1 | 1 | 85.2 | 93.1 | 64.0 | +29.1 [+21.1, +38.0] | +0.0 [-3.2, +3.2] | single seed |
| cnn | v2 | far_bias | full | 0 | 2 | 1 | 86.0 | 90.6 | 73.5 | +17.1 [+9.4, +25.3] | +0.8 [-1.6, +3.4] | single seed |
| cnn | v2 | far_bias | full | 0 | 3 | 1 | 87.0 | 92.0 | 73.5 | +18.5 [+10.7, +26.6] | +1.8 [-0.8, +4.4] | single seed |
| cnn | v2 | far_bias | full | 0 | 4 | 1 | 86.8 | 90.1 | 77.9 | +12.1 [+4.6, +19.9] | +1.6 [-0.6, +3.8] | single seed |
| cnn | v2 | far_bias | full | 0 | 5 | 1 | 86.4 | 89.5 | 77.9 | +11.6 [+4.1, +19.5] | +1.2 [-1.0, +3.4] | single seed |
| cnn | v2 | far_bias | full | 0 | mean[0, 1, 2, 3, 4, 5] | 6 | 86.2 | 90.5 | 74.9 | +15.6 [+8.7, +22.8] | +1.1 [-0.9, +3.1] | seed mean |
| cnn | v2-balanced | far_bias | full | 0 | 0 | 1 | 84.6 | 83.7 | 86.8 | -3.0 [-9.9, +4.1] | -0.6 [-2.4, +1.2] | single seed |
| cnn | v2-balanced | far_bias | full | 0 | 1 | 1 | 86.0 | 86.0 | 86.0 | -0.1 [-6.8, +6.8] | +0.8 [-0.6, +2.2] | single seed |
| cnn | v2-balanced | far_bias | full | 0 | 2 | 1 | 84.0 | 83.2 | 86.0 | -2.8 [-9.7, +4.6] | -1.2 [-3.0, +0.6] | single seed |
| cnn | v2-balanced | far_bias | full | 0 | 3 | 1 | 84.8 | 85.1 | 83.8 | +1.3 [-5.7, +8.4] | -0.4 [-2.0, +1.4] | single seed |
| cnn | v2-balanced | far_bias | full | 0 | mean[0, 1, 2, 3] | 4 | 84.8 | 84.5 | 85.7 | -1.2 [-7.4, +5.2] | -0.4 [-1.5, +0.9] | seed mean |
| cnn | v1 | near_bias | full | 0 | 1 | 1 | 86.8 | 87.6 | 84.6 | +3.0 [-3.9, +10.2] | +1.6 [+0.2, +3.2] | single seed |
| cnn | v2 | near_bias | full | 0 | 0 | 1 | 85.6 | 87.9 | 79.4 | +8.5 [+1.1, +16.1] | +0.4 [-1.8, +2.6] | single seed |
| cnn | v2 | near_bias | full | 0 | 1 | 1 | 85.6 | 88.2 | 78.7 | +9.5 [+1.8, +17.3] | +0.4 [-1.6, +2.4] | single seed |
| cnn | v2 | near_bias | full | 0 | 2 | 1 | 87.8 | 93.9 | 71.3 | +22.6 [+14.8, +31.0] | +2.6 [-0.2, +5.6] | single seed |
| cnn | v2 | near_bias | full | 0 | 3 | 1 | 84.4 | 84.3 | 84.6 | -0.3 [-7.1, +7.1] | -0.8 [-2.4, +0.8] | single seed |
| cnn | v2 | near_bias | full | 0 | 4 | 1 | 86.8 | 91.5 | 74.3 | +17.2 [+9.5, +25.3] | +1.6 [-1.0, +4.2] | single seed |
| cnn | v2 | near_bias | full | 0 | 5 | 1 | 86.2 | 90.4 | 75.0 | +15.4 [+7.5, +23.6] | +1.0 [-1.4, +3.4] | single seed |
| cnn | v2 | near_bias | full | 0 | mean[0, 1, 2, 3, 4, 5] | 6 | 86.0 | 89.3 | 77.2 | +12.1 [+5.3, +19.3] | +0.9 [-1.0, +2.8] | seed mean |
| cnn | v2-balanced | near_bias | full | 0 | 0 | 1 | 83.6 | 83.5 | 83.8 | -0.4 [-7.4, +7.1] | -1.6 [-3.6, +0.4] | single seed |
| cnn | v2-balanced | near_bias | full | 0 | 1 | 1 | 84.4 | 83.7 | 86.0 | -2.3 [-9.1, +4.9] | -0.8 [-2.6, +1.0] | single seed |
| cnn | v2-balanced | near_bias | full | 0 | 2 | 1 | 85.4 | 85.1 | 86.0 | -0.9 [-7.6, +6.0] | +0.2 [-1.2, +1.8] | single seed |
| cnn | v2-balanced | near_bias | full | 0 | 3 | 1 | 85.2 | 84.3 | 87.5 | -3.2 [-9.9, +3.5] | +0.0 [-1.4, +1.4] | single seed |
| cnn | v2-balanced | near_bias | full | 0 | mean[0, 1, 2, 3] | 4 | 84.6 | 84.2 | 85.8 | -1.7 [-7.9, +4.8] | -0.6 [-1.7, +0.6] | seed mean |
| cnn | v2 | near_bias | r0.80 | 0 | 0 | 1 | 85.8 | 97.5 | 54.4 | +43.1 [+34.6, +51.9] | +0.6 [-3.2, +4.4] | single seed |
| cnn | v2 | near_bias | r0.80 | 0 | 1 | 1 | 82.8 | 97.8 | 42.6 | +55.1 [+46.6, +63.5] | -2.4 [-6.6, +1.6] | single seed |
| cnn | v2 | near_bias | r0.80 | 0 | 2 | 1 | 81.8 | 98.3 | 37.5 | +60.8 [+52.3, +69.0] | -3.4 [-7.6, +0.8] | single seed |
| cnn | v2 | near_bias | r0.80 | 0 | 3 | 1 | 85.4 | 95.9 | 57.4 | +38.5 [+29.9, +47.2] | +0.2 [-3.4, +3.8] | single seed |
| cnn | v2 | near_bias | r0.80 | 0 | mean[0, 1, 2, 3] | 4 | 83.9 | 97.4 | 48.0 | +49.4 [+41.8, +57.1] | -1.3 [-5.0, +2.5] | seed mean |
| cnn | v2-balanced | near_bias | r0.80 | 0 | 0 | 1 | 83.8 | 83.5 | 84.6 | -1.1 [-8.2, +6.0] | -1.4 [-3.0, +0.2] | single seed |
| cnn | v2-balanced | near_bias | r0.80 | 0 | 1 | 1 | 84.8 | 84.0 | 86.8 | -2.7 [-9.4, +4.3] | -0.4 [-1.8, +1.0] | single seed |
| cnn | v2-balanced | near_bias | r0.80 | 0 | 2 | 1 | 84.6 | 84.3 | 85.3 | -1.0 [-7.8, +6.2] | -0.6 [-2.6, +1.6] | single seed |
| cnn | v2-balanced | near_bias | r0.80 | 0 | 3 | 1 | 84.4 | 84.0 | 85.3 | -1.3 [-8.2, +6.1] | -0.8 [-2.6, +0.8] | single seed |
| cnn | v2-balanced | near_bias | r0.80 | 0 | mean[0, 1, 2, 3] | 4 | 84.4 | 84.0 | 85.5 | -1.5 [-7.9, +5.0] | -0.8 [-1.9, +0.3] | seed mean |
| cnn | v2 | near_bias | r0.80 | 1 | 0 | 1 | 83.6 | 97.5 | 46.3 | +51.2 [+42.7, +59.8] | -1.6 [-5.6, +2.4] | single seed |
| cnn | v2 | near_bias | r0.80 | 1 | 1 | 1 | 82.2 | 98.1 | 39.7 | +58.4 [+49.9, +66.7] | -3.0 [-7.4, +1.2] | single seed |
| cnn | v2 | near_bias | r0.80 | 1 | mean[0, 1] | 2 | 82.9 | 97.8 | 43.0 | +54.8 [+46.7, +62.8] | -2.3 [-6.4, +1.8] | seed mean |
| cnn | v2-balanced | near_bias | r0.80 | 1 | 0 | 1 | 85.2 | 86.2 | 82.4 | +3.9 [-3.4, +11.4] | +0.0 [-2.6, +2.8] | single seed |
| cnn | v2-balanced | near_bias | r0.80 | 1 | 1 | 1 | 83.6 | 83.5 | 83.8 | -0.4 [-7.5, +7.1] | -1.6 [-3.8, +0.6] | single seed |
| cnn | v2-balanced | near_bias | r0.80 | 1 | mean[0, 1] | 2 | 84.4 | 84.8 | 83.1 | +1.8 [-4.9, +8.8] | -0.8 [-3.0, +1.4] | seed mean |
| cnn | v2 | near_bias | r0.80 | 2 | 0 | 1 | 82.4 | 97.8 | 41.2 | +56.6 [+48.0, +65.2] | -2.8 [-7.0, +1.4] | single seed |
| cnn | v2 | near_bias | r0.80 | 2 | 1 | 1 | 84.8 | 98.6 | 47.8 | +50.8 [+42.5, +59.7] | -0.4 [-4.4, +3.6] | single seed |
| cnn | v2 | near_bias | r0.80 | 2 | mean[0, 1] | 2 | 83.6 | 98.2 | 44.5 | +53.7 [+46.1, +61.7] | -1.6 [-5.6, +2.3] | seed mean |
| cnn | v2-balanced | near_bias | r0.80 | 2 | 0 | 1 | 84.2 | 84.6 | 83.1 | +1.5 [-5.6, +9.1] | -1.0 [-3.0, +1.0] | single seed |
| cnn | v2-balanced | near_bias | r0.80 | 2 | 1 | 1 | 84.2 | 87.1 | 76.5 | +10.6 [+2.9, +18.6] | -1.0 [-3.8, +1.8] | single seed |
| cnn | v2-balanced | near_bias | r0.80 | 2 | mean[0, 1] | 2 | 84.2 | 85.8 | 79.8 | +6.0 [-0.8, +13.3] | -1.0 [-3.1, +1.1] | seed mean |
| cnn | v1 | near_bias | r0.95 | 0 | 0 | 1 | 73.3 | 100.0 | 2.2 | +97.8 [+95.0, +100.0] | -11.8 [-16.8, -6.8] | single seed |
| cnn | v1 | near_bias | r0.95 | 0 | 1 | 1 | 73.7 | 100.0 | 3.7 | +96.3 [+92.9, +99.2] | -11.4 [-16.4, -6.4] | single seed |
| cnn | v1 | near_bias | r0.95 | 0 | 2 | 1 | 78.8 | 100.0 | 22.1 | +77.9 [+70.7, +84.7] | -6.4 [-11.0, -1.8] | single seed |
| cnn | v1 | near_bias | r0.95 | 0 | mean[0, 1, 2] | 3 | 75.3 | 100.0 | 9.3 | +90.7 [+87.3, +93.8] | -9.9 [-14.6, -5.1] | seed mean |
| cnn | v2 | near_bias | r0.95 | 0 | 0 | 1 | 74.1 | 100.0 | 5.1 | +94.9 [+90.7, +98.4] | -11.0 [-16.0, -6.0] | single seed |
| cnn | v2 | near_bias | r0.95 | 0 | 1 | 1 | 76.2 | 100.0 | 12.5 | +87.5 [+81.7, +92.7] | -9.0 [-14.0, -4.2] | single seed |
| cnn | v2 | near_bias | r0.95 | 0 | 2 | 1 | 73.7 | 100.0 | 3.7 | +96.3 [+92.9, +99.2] | -11.4 [-16.4, -6.4] | single seed |
| cnn | v2 | near_bias | r0.95 | 0 | 3 | 1 | 78.6 | 99.7 | 22.1 | +77.7 [+70.4, +84.5] | -6.6 [-11.2, -2.0] | single seed |
| cnn | v2 | near_bias | r0.95 | 0 | mean[0, 1, 2, 3] | 4 | 75.7 | 99.9 | 10.8 | +89.1 [+85.2, +92.6] | -9.5 [-14.3, -4.8] | seed mean |
| cnn | v2-all | near_bias | r0.95 | 0 | 0 | 1 | 85.8 | 88.4 | 78.7 | +9.8 [+2.1, +17.6] | +0.6 [-1.8, +3.0] | single seed |
| cnn | v2-all | near_bias | r0.95 | 0 | 1 | 1 | 86.0 | 88.2 | 80.1 | +8.0 [+0.5, +15.7] | +0.8 [-1.2, +2.8] | single seed |
| cnn | v2-all | near_bias | r0.95 | 0 | 2 | 1 | 50.3 | 50.4 | 50.0 | +0.4 [-9.4, +10.3] | -34.9 [-40.3, -29.5] | single seed |
| cnn | v2-all | near_bias | r0.95 | 0 | 3 | 1 | 50.3 | 50.4 | 50.0 | +0.4 [-9.4, +10.3] | -34.9 [-40.3, -29.5] | single seed |
| cnn | v2-all | near_bias | r0.95 | 0 | mean[0, 1, 2, 3] | 4 | 68.1 | 69.4 | 64.7 | +4.6 [-1.0, +10.2] | -17.1 [-20.0, -14.2] | seed mean |
| cnn | v2-all-bnfix | near_bias | r0.95 | 0 | 0 | 1 | 55.1 | 54.3 | 57.4 | -3.1 [-12.9, +6.3] | -30.1 [-34.9, -24.8] | single seed |
| cnn | v2-all-bnfix | near_bias | r0.95 | 0 | 1 | 1 | 86.0 | 88.4 | 79.4 | +9.0 [+1.6, +16.8] | +0.8 [-1.4, +3.0] | single seed |
| cnn | v2-all-bnfix | near_bias | r0.95 | 0 | 2 | 1 | 83.0 | 96.7 | 46.3 | +50.4 [+41.6, +59.1] | -2.2 [-6.2, +1.6] | single seed |
| cnn | v2-all-bnfix | near_bias | r0.95 | 0 | 3 | 1 | 74.5 | 99.7 | 7.4 | +92.4 [+87.7, +96.6] | -10.6 [-15.6, -5.8] | single seed |
| cnn | v2-all-bnfix | near_bias | r0.95 | 0 | mean[0, 1, 2, 3] | 4 | 74.6 | 84.8 | 47.6 | +37.2 [+32.2, +42.3] | -10.5 [-13.6, -7.4] | seed mean |
| cnn | v2-aug | near_bias | r0.95 | 0 | 0 | 1 | 76.8 | 97.5 | 21.3 | +76.2 [+69.0, +83.1] | -8.4 [-13.0, -3.8] | single seed |
| cnn | v2-aug | near_bias | r0.95 | 0 | 1 | 1 | 78.0 | 99.2 | 21.3 | +77.9 [+70.5, +84.7] | -7.2 [-11.8, -2.6] | single seed |
| cnn | v2-aug | near_bias | r0.95 | 0 | mean[0, 1] | 2 | 77.4 | 98.3 | 21.3 | +77.0 [+70.6, +83.2] | -7.8 [-12.4, -3.2] | seed mean |
| cnn | v2-augdrop | near_bias | r0.95 | 0 | 0 | 1 | 78.6 | 95.6 | 33.1 | +62.5 [+54.1, +70.8] | -6.6 [-11.2, -2.2] | single seed |
| cnn | v2-augdrop | near_bias | r0.95 | 0 | 1 | 1 | 82.0 | 83.5 | 77.9 | +5.5 [-2.3, +13.8] | -3.2 [-6.2, -0.2] | single seed |
| cnn | v2-augdrop | near_bias | r0.95 | 0 | 2 | 1 | 86.0 | 95.0 | 61.8 | +33.3 [+24.9, +42.3] | +0.8 [-2.6, +4.2] | single seed |
| cnn | v2-augdrop | near_bias | r0.95 | 0 | 3 | 1 | 50.3 | 50.4 | 50.0 | +0.4 [-9.4, +10.3] | -34.9 [-40.3, -29.5] | single seed |
| cnn | v2-augdrop | near_bias | r0.95 | 0 | mean[0, 1, 2, 3] | 4 | 74.2 | 81.1 | 55.7 | +25.4 [+20.4, +30.7] | -11.0 [-13.8, -8.0] | seed mean |
| cnn | v2-augstab-bnfix | near_bias | r0.95 | 0 | 0 | 1 | 85.6 | 87.6 | 80.1 | +7.5 [+0.1, +15.3] | +0.4 [-1.8, +2.6] | single seed |
| cnn | v2-augstab-bnfix | near_bias | r0.95 | 0 | 1 | 1 | 76.4 | 99.7 | 14.0 | +85.8 [+79.6, +91.3] | -8.8 [-13.6, -4.0] | single seed |
| cnn | v2-augstab-bnfix | near_bias | r0.95 | 0 | 2 | 1 | 78.0 | 99.4 | 20.6 | +78.9 [+71.6, +85.5] | -7.2 [-12.0, -2.6] | single seed |
| cnn | v2-augstab-bnfix | near_bias | r0.95 | 0 | 3 | 1 | 87.0 | 94.5 | 66.9 | +27.6 [+19.3, +36.2] | +1.8 [-1.4, +5.0] | single seed |
| cnn | v2-augstab-bnfix | near_bias | r0.95 | 0 | mean[0, 1, 2, 3] | 4 | 81.7 | 95.3 | 45.4 | +49.9 [+44.6, +55.3] | -3.5 [-6.7, -0.2] | seed mean |
| cnn | v2-balanced | near_bias | r0.95 | 0 | 0 | 1 | 79.6 | 97.5 | 31.6 | +65.9 [+57.9, +73.8] | -5.6 [-10.0, -1.4] | single seed |
| cnn | v2-balanced | near_bias | r0.95 | 0 | 1 | 1 | 82.4 | 97.5 | 41.9 | +55.6 [+47.1, +64.0] | -2.8 [-7.0, +1.2] | single seed |
| cnn | v2-balanced | near_bias | r0.95 | 0 | 2 | 1 | 81.2 | 96.7 | 39.7 | +57.0 [+48.3, +65.3] | -4.0 [-8.2, +0.0] | single seed |
| cnn | v2-balanced | near_bias | r0.95 | 0 | 3 | 1 | 81.8 | 97.0 | 41.2 | +55.8 [+47.3, +64.2] | -3.4 [-7.4, +0.6] | single seed |
| cnn | v2-balanced | near_bias | r0.95 | 0 | mean[0, 1, 2, 3] | 4 | 81.2 | 97.2 | 38.6 | +58.6 [+51.0, +66.1] | -4.0 [-8.0, -0.1] | seed mean |
| cnn | v2-balaugdrop | near_bias | r0.95 | 0 | 0 | 1 | 50.3 | 50.4 | 50.0 | +0.4 [-9.4, +10.3] | -34.9 [-40.3, -29.5] | single seed |
| cnn | v2-balaugdrop | near_bias | r0.95 | 0 | 1 | 1 | 72.1 | 75.5 | 63.2 | +12.2 [+2.8, +21.9] | -13.0 [-17.4, -8.8] | single seed |
| cnn | v2-balaugdrop | near_bias | r0.95 | 0 | 2 | 1 | 85.2 | 86.0 | 83.1 | +2.9 [-4.4, +10.5] | +0.0 [-2.2, +2.2] | single seed |
| cnn | v2-balaugdrop | near_bias | r0.95 | 0 | 3 | 1 | 84.8 | 84.0 | 86.8 | -2.7 [-9.4, +4.2] | -0.4 [-1.8, +1.0] | single seed |
| cnn | v2-balaugdrop | near_bias | r0.95 | 0 | mean[0, 1, 2, 3] | 4 | 73.1 | 74.0 | 70.8 | +3.2 [-1.7, +8.3] | -12.1 [-14.3, -9.9] | seed mean |
| cnn | v2-balaugfull | near_bias | r0.95 | 0 | 0 | 1 | 61.5 | 61.4 | 61.8 | -0.3 [-9.7, +9.1] | -23.6 [-28.9, -18.8] | single seed |
| cnn | v2-balaugfull | near_bias | r0.95 | 0 | 1 | 1 | 54.5 | 54.0 | 55.9 | -1.9 [-11.5, +7.6] | -30.7 [-35.7, -25.5] | single seed |
| cnn | v2-balaugfull | near_bias | r0.95 | 0 | mean[0, 1] | 2 | 58.0 | 57.7 | 58.8 | -1.1 [-8.0, +5.6] | -27.2 [-31.4, -23.0] | seed mean |
| cnn | v2-dropout | near_bias | r0.95 | 0 | 0 | 1 | 75.6 | 100.0 | 10.3 | +89.7 [+84.2, +94.4] | -9.6 [-14.6, -4.8] | single seed |
| cnn | v2-dropout | near_bias | r0.95 | 0 | 1 | 1 | 73.9 | 100.0 | 4.4 | +95.6 [+91.8, +98.6] | -11.2 [-16.2, -6.2] | single seed |
| cnn | v2-dropout | near_bias | r0.95 | 0 | mean[0, 1] | 2 | 74.7 | 100.0 | 7.4 | +92.6 [+88.8, +96.1] | -10.4 [-15.3, -5.5] | seed mean |
| cnn | v2-dropstab-bnfix | near_bias | r0.95 | 0 | 0 | 1 | 75.8 | 100.0 | 11.0 | +89.0 [+83.6, +93.8] | -9.4 [-14.4, -4.6] | single seed |
| cnn | v2-dropstab-bnfix | near_bias | r0.95 | 0 | 1 | 1 | 74.3 | 100.0 | 5.9 | +94.1 [+89.8, +97.8] | -10.8 [-15.6, -6.0] | single seed |
| cnn | v2-dropstab-bnfix | near_bias | r0.95 | 0 | mean[0, 1] | 2 | 75.1 | 100.0 | 8.5 | +91.5 [+87.1, +95.4] | -10.1 [-14.9, -5.3] | seed mean |
| cnn | v2-stab | near_bias | r0.95 | 0 | 0 | 1 | 73.9 | 100.0 | 4.4 | +95.6 [+91.9, +98.6] | -11.2 [-16.0, -6.2] | single seed |
| cnn | v2-stab | near_bias | r0.95 | 0 | 1 | 1 | 73.1 | 100.0 | 1.5 | +98.5 [+96.2, +100.0] | -12.0 [-17.0, -7.0] | single seed |
| cnn | v2-stab | near_bias | r0.95 | 0 | mean[0, 1] | 2 | 73.5 | 100.0 | 2.9 | +97.1 [+94.4, +99.2] | -11.6 [-16.6, -6.6] | seed mean |
| cnn | v2-stab-bnfix | near_bias | r0.95 | 0 | 0 | 1 | 74.7 | 100.0 | 7.4 | +92.6 [+88.0, +96.7] | -10.4 [-15.4, -5.4] | single seed |
| cnn | v2-stab-bnfix | near_bias | r0.95 | 0 | 1 | 1 | 74.1 | 100.0 | 5.1 | +94.9 [+90.7, +98.4] | -11.0 [-15.8, -6.2] | single seed |
| cnn | v2-stab-bnfix | near_bias | r0.95 | 0 | 2 | 1 | 76.4 | 100.0 | 13.2 | +86.8 [+80.9, +92.2] | -8.8 [-13.6, -4.0] | single seed |
| cnn | v2-stab-bnfix | near_bias | r0.95 | 0 | 3 | 1 | 77.2 | 100.0 | 16.2 | +83.8 [+77.3, +89.6] | -8.0 [-12.8, -3.2] | single seed |
| cnn | v2-stab-bnfix | near_bias | r0.95 | 0 | mean[0, 1, 2, 3] | 4 | 75.6 | 100.0 | 10.5 | +89.5 [+84.9, +93.5] | -9.6 [-14.4, -4.8] | seed mean |
| cnn | v2 | near_bias | r0.95 | 1 | 0 | 1 | 73.3 | 100.0 | 2.2 | +97.8 [+95.1, +100.0] | -11.8 [-16.8, -6.8] | single seed |
| cnn | v2 | near_bias | r0.95 | 1 | 1 | 1 | 75.6 | 100.0 | 10.3 | +89.7 [+84.5, +94.7] | -9.6 [-14.4, -4.8] | single seed |
| cnn | v2 | near_bias | r0.95 | 1 | mean[0, 1] | 2 | 74.4 | 100.0 | 6.2 | +93.8 [+90.4, +96.8] | -10.7 [-15.6, -5.9] | seed mean |
| cnn | v2-balanced | near_bias | r0.95 | 1 | 0 | 1 | 85.2 | 96.1 | 55.9 | +40.3 [+31.6, +49.1] | +0.0 [-3.6, +3.6] | single seed |
| cnn | v2-balanced | near_bias | r0.95 | 1 | 1 | 1 | 83.6 | 95.6 | 51.5 | +44.1 [+35.4, +52.8] | -1.6 [-5.4, +2.2] | single seed |
| cnn | v2-balanced | near_bias | r0.95 | 1 | mean[0, 1] | 2 | 84.4 | 95.9 | 53.7 | +42.2 [+33.8, +50.7] | -0.8 [-4.3, +2.9] | seed mean |
| cnn | v2 | near_bias | r0.95 | 2 | 0 | 1 | 74.3 | 100.0 | 5.9 | +94.1 [+89.9, +97.7] | -10.8 [-15.8, -5.8] | single seed |
| cnn | v2 | near_bias | r0.95 | 2 | 1 | 1 | 79.0 | 99.4 | 24.3 | +75.2 [+67.8, +82.3] | -6.2 [-10.8, -1.6] | single seed |
| cnn | v2 | near_bias | r0.95 | 2 | mean[0, 1] | 2 | 76.7 | 99.7 | 15.1 | +84.7 [+79.6, +89.2] | -8.5 [-13.1, -3.8] | seed mean |
| cnn | v2-balanced | near_bias | r0.95 | 2 | 0 | 1 | 81.4 | 98.6 | 35.3 | +63.3 [+54.9, +71.3] | -3.8 [-8.2, +0.4] | single seed |
| cnn | v2-balanced | near_bias | r0.95 | 2 | 1 | 1 | 81.0 | 98.9 | 33.1 | +65.8 [+57.6, +73.7] | -4.2 [-8.6, +0.2] | single seed |
| cnn | v2-balanced | near_bias | r0.95 | 2 | mean[0, 1] | 2 | 81.2 | 98.8 | 34.2 | +64.6 [+56.6, +72.2] | -4.0 [-8.3, +0.3] | seed mean |
| cnn | v1 | no_bias | full | 0 | 1 | 1 | 85.8 | 85.4 | 86.8 | -1.4 [-8.0, +5.4] | +0.6 [-0.6, +1.8] | single seed |
| cnn | v2 | no_bias | full | 0 | 0 | 1 | 85.4 | 85.1 | 86.0 | -0.9 [-7.6, +6.3] | +0.2 [-1.2, +1.6] | single seed |
| cnn | v2 | no_bias | full | 0 | 1 | 1 | 85.6 | 85.1 | 86.8 | -1.6 [-8.2, +4.9] | +0.4 [-1.0, +1.8] | single seed |
| cnn | v2 | no_bias | full | 0 | 2 | 1 | 84.6 | 84.3 | 85.3 | -1.0 [-7.9, +6.2] | -0.6 [-2.0, +0.8] | single seed |
| cnn | v2 | no_bias | full | 0 | 3 | 1 | 84.8 | 84.3 | 86.0 | -1.7 [-8.6, +5.3] | -0.4 [-1.8, +1.0] | single seed |
| cnn | v2 | no_bias | full | 0 | 4 | 1 | 85.0 | 84.8 | 85.3 | -0.4 [-7.4, +6.7] | -0.2 [-1.6, +1.4] | single seed |
| cnn | v2 | no_bias | full | 0 | 5 | 1 | 85.6 | 85.4 | 86.0 | -0.6 [-7.4, +6.4] | +0.4 [-0.6, +1.6] | single seed |
| cnn | v2 | no_bias | full | 0 | mean[0, 1, 2, 3, 4, 5] | 6 | 85.1 | 84.8 | 85.9 | -1.1 [-7.6, +5.6] | -0.0 [-1.2, +1.2] | seed mean |
| cnn | v2-balanced | no_bias | full | 0 | 0 | 1 | 83.8 | 83.7 | 83.8 | -0.1 [-7.2, +7.5] | -1.4 [-3.2, +0.4] | single seed |
| cnn | v2-balanced | no_bias | full | 0 | 1 | 1 | 85.8 | 85.4 | 86.8 | -1.4 [-8.1, +5.5] | +0.6 [-0.8, +2.0] | single seed |
| cnn | v2-balanced | no_bias | full | 0 | mean[0, 1] | 2 | 84.8 | 84.6 | 85.3 | -0.7 [-7.4, +6.2] | -0.4 [-1.8, +1.1] | seed mean |
| cnn | v2 | no_bias | n740 | 0 | 0 | 1 | 85.0 | 84.3 | 86.8 | -2.5 [-9.2, +4.5] | -0.2 [-1.6, +1.2] | single seed |
| cnn | v2 | no_bias | n740 | 0 | 1 | 1 | 85.2 | 84.6 | 86.8 | -2.2 [-8.9, +4.8] | +0.0 [-1.2, +1.2] | single seed |
| cnn | v2 | no_bias | n740 | 0 | 2 | 1 | 85.0 | 84.8 | 85.3 | -0.4 [-7.3, +6.6] | -0.2 [-1.8, +1.4] | single seed |
| cnn | v2 | no_bias | n740 | 0 | 3 | 1 | 84.2 | 83.7 | 85.3 | -1.5 [-8.4, +5.7] | -1.0 [-2.6, +0.6] | single seed |
| cnn | v2 | no_bias | n740 | 0 | mean[0, 1, 2, 3] | 4 | 84.8 | 84.4 | 86.0 | -1.7 [-8.2, +5.1] | -0.4 [-1.5, +0.7] | seed mean |
| cnn | v2-all | no_bias | n740 | 0 | 0 | 1 | 84.6 | 84.0 | 86.0 | -2.0 [-9.0, +5.0] | -0.6 [-2.2, +0.8] | single seed |
| cnn | v2-all | no_bias | n740 | 0 | 1 | 1 | 84.6 | 84.3 | 85.3 | -1.0 [-7.9, +6.4] | -0.6 [-2.8, +1.6] | single seed |
| cnn | v2-all | no_bias | n740 | 0 | mean[0, 1] | 2 | 84.6 | 84.2 | 85.7 | -1.5 [-8.1, +5.4] | -0.6 [-2.0, +0.8] | seed mean |
| cnn | v2-balanced | no_bias | n740 | 0 | 0 | 1 | 83.6 | 83.5 | 83.8 | -0.4 [-7.5, +7.3] | -1.6 [-3.8, +0.6] | single seed |
| cnn | v2-balanced | no_bias | n740 | 0 | 1 | 1 | 83.4 | 82.6 | 85.3 | -2.6 [-9.7, +4.3] | -1.8 [-3.8, +0.0] | single seed |
| cnn | v2-balanced | no_bias | n740 | 0 | 2 | 1 | 83.6 | 83.7 | 83.1 | +0.7 [-6.6, +8.4] | -1.6 [-3.8, +0.6] | single seed |
| cnn | v2-balanced | no_bias | n740 | 0 | 3 | 1 | 84.6 | 84.0 | 86.0 | -2.0 [-8.9, +5.2] | -0.6 [-2.4, +1.0] | single seed |
| cnn | v2-balanced | no_bias | n740 | 0 | mean[0, 1, 2, 3] | 4 | 83.8 | 83.5 | 84.6 | -1.1 [-7.5, +5.6] | -1.4 [-2.9, +0.1] | seed mean |
| cnn | v2-balaugdrop | no_bias | n740 | 0 | 0 | 1 | 84.4 | 83.7 | 86.0 | -2.3 [-9.1, +4.5] | -0.8 [-2.0, +0.4] | single seed |
| cnn | v2-balaugdrop | no_bias | n740 | 0 | 1 | 1 | 68.1 | 69.1 | 65.4 | +3.7 [-5.7, +13.1] | -17.0 [-21.4, -12.6] | single seed |
| cnn | v2-balaugdrop | no_bias | n740 | 0 | 2 | 1 | 84.2 | 84.0 | 84.6 | -0.5 [-7.5, +7.0] | -1.0 [-2.6, +0.6] | single seed |
| cnn | v2-balaugdrop | no_bias | n740 | 0 | 3 | 1 | 50.3 | 50.4 | 50.0 | +0.4 [-9.4, +10.3] | -34.9 [-40.3, -29.5] | single seed |
| cnn | v2-balaugdrop | no_bias | n740 | 0 | mean[0, 1, 2, 3] | 4 | 71.7 | 71.8 | 71.5 | +0.3 [-4.9, +5.6] | -13.4 [-15.5, -11.3] | seed mean |
| cnn | v2-balaugfull | no_bias | n740 | 0 | 0 | 1 | 54.5 | 54.3 | 55.1 | -0.9 [-10.7, +8.8] | -30.7 [-35.9, -25.5] | single seed |
| cnn | v2-balaugfull | no_bias | n740 | 0 | 1 | 1 | 83.0 | 82.1 | 85.3 | -3.2 [-10.3, +4.0] | -2.2 [-4.8, +0.4] | single seed |
| cnn | v2-balaugfull | no_bias | n740 | 0 | mean[0, 1] | 2 | 68.7 | 68.2 | 70.2 | -2.0 [-8.6, +4.5] | -16.4 [-19.7, -13.1] | seed mean |
| diffusion | final | far_bias | full | 0 | 0 | 1 | 85.8 | 89.0 | 77.2 | +11.8 [+5.0, +18.6] | +0.6 [-1.2, +2.4] | single seed |
| diffusion | final | far_bias | full | 0 | 1 | 1 | 85.6 | 88.4 | 77.9 | +10.5 [+3.8, +17.4] | +0.4 [-1.5, +2.3] | single seed |
| diffusion | final | far_bias | full | 0 | 2 | 1 | 86.8 | 93.7 | 68.4 | +25.3 [+17.3, +33.8] | +1.6 [-1.4, +4.6] | single seed |
| diffusion | final | far_bias | full | 0 | 3 | 1 | 86.8 | 93.1 | 69.9 | +23.3 [+15.3, +31.7] | +1.6 [-1.2, +4.4] | single seed |
| diffusion | final | far_bias | full | 0 | 4 | 1 | 87.2 | 93.7 | 69.9 | +23.8 [+15.9, +32.1] | +2.0 [-1.0, +5.0] | single seed |
| diffusion | final | far_bias | full | 0 | 5 | 1 | 87.4 | 93.9 | 69.9 | +24.1 [+16.1, +32.5] | +2.2 [-0.8, +5.2] | single seed |
| diffusion | final | far_bias | full | 0 | mean[0, 1, 2, 3, 4, 5] | 6 | 86.6 | 92.0 | 72.2 | +19.8 [+12.4, +27.5] | +1.4 [-1.0, +4.0] | seed mean |
| diffusion | selected | far_bias | full | 0 | 0 | 1 | 84.2 | 83.5 | 86.0 | -2.6 [-9.3, +4.4] | -1.0 [-2.2, +0.0] | single seed |
| diffusion | selected | far_bias | full | 0 | 2 | 1 | 87.0 | 93.7 | 69.1 | +24.5 [+16.6, +32.9] | +1.8 [-1.2, +4.8] | single seed |
| diffusion | selected | far_bias | full | 0 | 3 | 1 | 86.6 | 93.1 | 69.1 | +24.0 [+16.0, +32.5] | +1.4 [-1.6, +4.4] | single seed |
| diffusion | selected | far_bias | full | 0 | 4 | 1 | 87.4 | 93.7 | 70.6 | +23.1 [+15.3, +31.3] | +2.2 [-0.6, +5.2] | single seed |
| diffusion | selected | far_bias | full | 0 | mean[0, 2, 3, 4] | 4 | 86.3 | 91.0 | 73.7 | +17.3 [+10.2, +24.6] | +1.1 [-1.1, +3.4] | seed mean |
| diffusion | final | near_bias | full | 0 | 0 | 1 | 85.6 | 87.3 | 80.9 | +6.4 [-0.8, +13.8] | +0.4 [-1.2, +2.1] | single seed |
| diffusion | final | near_bias | full | 0 | 1 | 1 | 85.4 | 87.0 | 81.4 | +5.6 [-1.4, +12.6] | +0.3 [-1.2, +1.9] | single seed |
| diffusion | final | near_bias | full | 0 | 2 | 1 | 86.2 | 88.2 | 80.9 | +7.3 [-0.2, +14.7] | +1.0 [-0.8, +3.0] | single seed |
| diffusion | final | near_bias | full | 0 | 3 | 1 | 85.8 | 87.6 | 80.9 | +6.7 [-0.7, +14.3] | +0.6 [-1.2, +2.4] | single seed |
| diffusion | final | near_bias | full | 0 | 4 | 1 | 85.4 | 87.1 | 80.9 | +6.2 [-1.2, +13.9] | +0.2 [-1.8, +2.2] | single seed |
| diffusion | final | near_bias | full | 0 | 5 | 1 | 86.8 | 89.3 | 80.1 | +9.1 [+1.6, +16.5] | +1.6 [-0.4, +3.6] | single seed |
| diffusion | final | near_bias | full | 0 | mean[0, 1, 2, 3, 4, 5] | 6 | 85.8 | 87.7 | 80.8 | +6.9 [-0.2, +14.0] | +0.7 [-0.9, +2.4] | seed mean |
| diffusion | selected | near_bias | full | 0 | 3 | 1 | 85.2 | 86.5 | 81.6 | +4.9 [-2.4, +12.4] | +0.0 [-2.0, +2.0] | single seed |
| diffusion | final | near_bias | r0.80 | 0 | 0 | 1 | 85.2 | 88.4 | 76.5 | +12.0 [+4.9, +19.4] | +0.0 [-1.9, +2.0] | single seed |
| diffusion | final | near_bias | r0.80 | 0 | 1 | 1 | 84.6 | 85.1 | 83.1 | +2.0 [-5.2, +9.3] | -0.6 [-2.0, +0.8] | single seed |
| diffusion | final | near_bias | r0.80 | 0 | 2 | 1 | 84.0 | 84.3 | 83.1 | +1.2 [-6.1, +8.7] | -1.2 [-3.0, +0.6] | single seed |
| diffusion | final | near_bias | r0.80 | 0 | 3 | 1 | 84.2 | 84.6 | 83.1 | +1.5 [-5.8, +9.0] | -1.0 [-3.0, +1.0] | single seed |
| diffusion | final | near_bias | r0.80 | 0 | mean[0, 1, 2, 3] | 4 | 84.5 | 85.6 | 81.4 | +4.2 [-2.7, +11.2] | -0.7 [-2.3, +0.9] | seed mean |
| diffusion | selected | near_bias | r0.80 | 0 | 2 | 1 | 83.4 | 83.5 | 83.1 | +0.4 [-6.7, +7.7] | -1.8 [-3.8, +0.0] | single seed |
| diffusion | selected | near_bias | r0.80 | 0 | 3 | 1 | 83.8 | 84.0 | 83.1 | +0.9 [-6.3, +8.4] | -1.4 [-3.2, +0.6] | single seed |
| diffusion | selected | near_bias | r0.80 | 0 | mean[2, 3] | 2 | 83.6 | 83.7 | 83.1 | +0.7 [-6.3, +7.7] | -1.6 [-3.3, +0.1] | seed mean |
| diffusion | final | near_bias | r0.80 | 1 | 0 | 1 | 86.1 | 89.1 | 77.9 | +11.2 [+4.4, +18.3] | +0.9 [-0.9, +2.8] | single seed |
| diffusion | final | near_bias | r0.80 | 1 | 1 | 1 | 87.2 | 91.5 | 75.7 | +15.7 [+8.2, +23.7] | +2.0 [-0.4, +4.4] | single seed |
| diffusion | final | near_bias | r0.80 | 1 | mean[0, 1] | 2 | 86.6 | 90.3 | 76.8 | +13.5 [+6.4, +20.8] | +1.5 [-0.6, +3.6] | seed mean |
| diffusion | selected | near_bias | r0.80 | 1 | 1 | 1 | 86.8 | 91.5 | 74.3 | +17.2 [+9.4, +25.4] | +1.6 [-1.0, +4.2] | single seed |
| diffusion | final | near_bias | r0.80 | 2 | 0 | 1 | 85.9 | 88.7 | 78.3 | +10.4 [+3.7, +17.5] | +0.7 [-1.2, +2.7] | single seed |
| diffusion | selected | near_bias | r0.80 | 2 | 0 | 1 | 86.8 | 92.3 | 72.1 | +20.2 [+12.3, +28.5] | +1.6 [-1.2, +4.4] | single seed |
| diffusion | final | near_bias | r0.95 | 0 | 0 | 1 | 86.1 | 91.3 | 72.3 | +19.0 [+11.6, +26.6] | +0.9 [-1.5, +3.4] | single seed |
| diffusion | final | near_bias | r0.95 | 0 | 1 | 1 | 85.8 | 89.7 | 75.4 | +14.3 [+7.3, +21.5] | +0.6 [-1.4, +2.7] | single seed |
| diffusion | final | near_bias | r0.95 | 0 | 2 | 1 | 85.9 | 89.5 | 76.1 | +13.4 [+6.5, +20.7] | +0.7 [-1.4, +2.9] | single seed |
| diffusion | final | near_bias | r0.95 | 0 | 3 | 1 | 86.2 | 90.2 | 75.4 | +14.9 [+7.8, +22.2] | +1.0 [-1.2, +3.2] | single seed |
| diffusion | final | near_bias | r0.95 | 0 | mean[0, 1, 2, 3] | 4 | 86.0 | 90.2 | 74.8 | +15.4 [+8.5, +22.6] | +0.8 [-1.3, +3.0] | seed mean |
| diffusion | final-aug-light | near_bias | r0.95 | 0 | 0 | 1 | 86.2 | 93.9 | 65.4 | +28.5 [+20.3, +37.2] | +1.0 [-2.2, +4.2] | single seed |
| diffusion | selected | near_bias | r0.95 | 0 | 3 | 1 | 87.2 | 94.2 | 68.4 | +25.8 [+18.0, +34.4] | +2.0 [-1.0, +5.2] | single seed |
| diffusion | final | near_bias | r0.95 | 1 | 0 | 1 | 85.2 | 88.2 | 77.2 | +10.9 [+4.2, +17.7] | +0.0 [-2.2, +2.2] | single seed |
| diffusion | final | near_bias | r0.95 | 1 | 1 | 1 | 82.4 | 81.8 | 83.8 | -2.0 [-9.2, +5.4] | -2.8 [-5.2, -0.6] | single seed |
| diffusion | final | near_bias | r0.95 | 1 | mean[0, 1] | 2 | 83.8 | 85.0 | 80.5 | +4.5 [-2.3, +11.2] | -1.4 [-3.4, +0.6] | seed mean |
| diffusion | selected | near_bias | r0.95 | 1 | 1 | 1 | 82.6 | 81.8 | 84.6 | -2.7 [-9.7, +4.5] | -2.6 [-5.0, -0.2] | single seed |
| diffusion | final | near_bias | r0.95 | 2 | 0 | 1 | 85.3 | 88.8 | 75.7 | +13.1 [+6.2, +20.3] | +0.1 [-2.1, +2.3] | single seed |
| diffusion | final | near_bias | r0.95 | 2 | 1 | 1 | 82.6 | 83.5 | 80.1 | +3.3 [-4.2, +11.2] | -2.6 [-5.2, +0.0] | single seed |
| diffusion | final | near_bias | r0.95 | 2 | mean[0, 1] | 2 | 83.9 | 86.2 | 77.9 | +8.2 [+1.4, +15.3] | -1.3 [-3.4, +0.9] | seed mean |
| diffusion | selected | near_bias | r0.95 | 2 | 0 | 1 | 87.4 | 93.9 | 69.9 | +24.1 [+16.1, +32.4] | +2.2 [-0.8, +5.2] | single seed |
| diffusion | final | no_bias | full | 0 | 0 | 1 | 84.6 | 84.1 | 86.0 | -1.9 [-8.6, +4.9] | -0.5 [-1.2, +0.0] | single seed |
| diffusion | final | no_bias | full | 0 | 1 | 1 | 84.5 | 83.8 | 86.3 | -2.4 [-9.0, +4.2] | -0.7 [-1.5, +0.1] | single seed |
| diffusion | final | no_bias | full | 0 | 2 | 1 | 85.2 | 84.6 | 86.8 | -2.2 [-8.8, +4.5] | +0.0 [-0.6, +0.6] | single seed |
| diffusion | final | no_bias | full | 0 | 3 | 1 | 84.8 | 84.0 | 86.8 | -2.7 [-9.4, +4.0] | -0.4 [-1.8, +1.0] | single seed |
| diffusion | final | no_bias | full | 0 | 4 | 1 | 85.0 | 84.3 | 86.8 | -2.5 [-9.1, +4.3] | -0.2 [-1.8, +1.2] | single seed |
| diffusion | final | no_bias | full | 0 | 5 | 1 | 85.6 | 85.1 | 86.8 | -1.6 [-8.3, +5.1] | +0.4 [-0.8, +1.6] | single seed |
| diffusion | final | no_bias | full | 0 | mean[0, 1, 2, 3, 4, 5] | 6 | 84.9 | 84.3 | 86.6 | -2.2 [-8.6, +4.4] | -0.2 [-1.1, +0.6] | seed mean |
| diffusion | selected | no_bias | full | 0 | 0 | 1 | 84.6 | 84.0 | 86.0 | -2.0 [-8.7, +4.9] | -0.6 [-2.0, +0.6] | single seed |
| diffusion | selected | no_bias | full | 0 | 2 | 1 | 85.2 | 84.6 | 86.8 | -2.2 [-8.8, +4.5] | +0.0 [-0.6, +0.6] | single seed |
| diffusion | selected | no_bias | full | 0 | 3 | 1 | 84.6 | 84.3 | 85.3 | -1.0 [-7.9, +6.2] | -0.6 [-2.2, +1.0] | single seed |
| diffusion | selected | no_bias | full | 0 | 4 | 1 | 85.0 | 84.3 | 86.8 | -2.5 [-8.9, +4.4] | -0.2 [-2.0, +1.4] | single seed |
| diffusion | selected | no_bias | full | 0 | mean[0, 2, 3, 4] | 4 | 84.8 | 84.3 | 86.2 | -1.9 [-8.5, +4.7] | -0.4 [-1.4, +0.7] | seed mean |
| diffusion | final | no_bias | n740 | 0 | 0 | 1 | 83.6 | 83.5 | 83.8 | -0.4 [-7.6, +7.0] | -1.6 [-3.6, +0.4] | single seed |
| diffusion | final | no_bias | n740 | 0 | 1 | 1 | 84.8 | 84.0 | 86.8 | -2.7 [-9.2, +3.8] | -0.4 [-1.5, +0.7] | single seed |
| diffusion | final | no_bias | n740 | 0 | 2 | 1 | 84.2 | 83.5 | 86.0 | -2.6 [-9.4, +4.4] | -1.0 [-2.6, +0.6] | single seed |
| diffusion | final | no_bias | n740 | 0 | 3 | 1 | 83.8 | 83.7 | 83.8 | -0.1 [-7.3, +7.4] | -1.4 [-3.2, +0.4] | single seed |
| diffusion | final | no_bias | n740 | 0 | mean[0, 1, 2, 3] | 4 | 84.1 | 83.7 | 85.1 | -1.4 [-8.2, +5.4] | -1.1 [-2.6, +0.4] | seed mean |
| diffusion | final-aug-light | no_bias | n740 | 0 | 0 | 1 | 83.8 | 83.7 | 83.8 | -0.1 [-7.3, +7.5] | -1.4 [-3.6, +0.8] | single seed |
| diffusion | selected | no_bias | n740 | 0 | 2 | 1 | 83.8 | 83.2 | 85.3 | -2.1 [-9.3, +5.1] | -1.4 [-3.2, +0.4] | single seed |
| diffusion | final | no_bias | n740 | 1 | 0 | 1 | 84.8 | 84.0 | 86.8 | -2.7 [-9.6, +4.1] | -0.4 [-1.6, +0.8] | single seed |
| diffusion | selected | no_bias | n740 | 1 | 0 | 1 | 85.4 | 84.8 | 86.8 | -1.9 [-8.6, +4.7] | +0.2 [-0.8, +1.2] | single seed |
| diffusion | final | no_bias | n740 | 2 | 0 | 1 | 84.4 | 83.5 | 86.8 | -3.3 [-10.1, +3.5] | -0.8 [-2.4, +0.8] | single seed |
| diffusion | selected | no_bias | n740 | 2 | 0 | 1 | 84.4 | 83.2 | 87.5 | -4.3 [-10.9, +2.4] | -0.8 [-2.4, +1.0] | single seed |
| diffusion | final | no_bias | n800 | 0 | 0 | 1 | 85.0 | 84.6 | 86.0 | -1.5 [-8.3, +5.2] | -0.2 [-0.8, +0.4] | single seed |

## Difference in differences (biased-cell gap minus no_bias gap, same subjects)

| contrast | minuend | subtrahend | diff [CI] | p | single seed |
|---|---|---|---|---|---|
| diffusion[final] near_bias[full d0] gap - no_bias[full] gap | diffusion near_bias full d0 s0 | diffusion no_bias full s0 | +8.4 [+4.8, +12.2] | 0.000 | True |
| diffusion[final] near_bias[full d0] gap - no_bias[full] gap | diffusion near_bias full d0 s1 | diffusion no_bias full s1 | +8.0 [+5.1, +11.3] | 0.000 | True |
| diffusion[final] near_bias[full d0] gap - no_bias[full] gap | diffusion near_bias full d0 s2 | diffusion no_bias full s2 | +9.5 [+5.4, +14.1] | 0.000 | True |
| diffusion[final] near_bias[full d0] gap - no_bias[full] gap | diffusion near_bias full d0 s3 | diffusion no_bias full s3 | +9.5 [+5.3, +14.1] | 0.000 | True |
| diffusion[final] near_bias[full d0] gap - no_bias[full] gap | diffusion near_bias full d0 s4 | diffusion no_bias full s4 | +8.6 [+4.5, +13.3] | 0.000 | True |
| diffusion[final] near_bias[full d0] gap - no_bias[full] gap | diffusion near_bias full d0 s5 | diffusion no_bias full s5 | +10.7 [+6.4, +15.6] | 0.000 | True |
| diffusion[final] near_bias[full d0] gap - no_bias[full] gap (seed mean) | diffusion near_bias full d0 mean[0, 1, 2, 3, 4, 5] | diffusion no_bias full mean[0, 1, 2, 3, 4, 5] | +9.1 [+5.9, +12.8] | 0.000 | False |
| diffusion[selected] near_bias[full d0] gap - no_bias[full] gap | diffusion near_bias full d0 s3 | diffusion no_bias full s3 | +5.9 [+2.7, +9.7] | 0.000 | True |
| diffusion[final] near_bias[r0.95 d0] gap - no_bias[n740] gap | diffusion near_bias r0.95 d0 s0 | diffusion no_bias n740 s0 | +19.3 [+14.0, +25.0] | 0.000 | True |
| diffusion[final] near_bias[r0.95 d0] gap - no_bias[n740] gap | diffusion near_bias r0.95 d0 s1 | diffusion no_bias n740 s1 | +17.0 [+12.8, +21.6] | 0.000 | True |
| diffusion[final] near_bias[r0.95 d0] gap - no_bias[n740] gap | diffusion near_bias r0.95 d0 s2 | diffusion no_bias n740 s2 | +16.0 [+11.6, +20.7] | 0.000 | True |
| diffusion[final] near_bias[r0.95 d0] gap - no_bias[n740] gap | diffusion near_bias r0.95 d0 s3 | diffusion no_bias n740 s3 | +14.9 [+10.9, +19.4] | 0.000 | True |
| diffusion[final] near_bias[r0.95 d0] gap - no_bias[n740] gap (seed mean) | diffusion near_bias r0.95 d0 mean[0, 1, 2, 3] | diffusion no_bias n740 mean[0, 1, 2, 3] | +16.8 [+12.8, +21.1] | 0.000 | False |
| diffusion[final] near_bias[r0.95 d0] gap - no_bias[full] gap | diffusion near_bias r0.95 d0 s0 | diffusion no_bias full s0 | +20.9 [+15.1, +26.7] | 0.000 | True |
| diffusion[final] near_bias[r0.95 d0] gap - no_bias[full] gap | diffusion near_bias r0.95 d0 s1 | diffusion no_bias full s1 | +16.7 [+12.3, +21.5] | 0.000 | True |
| diffusion[final] near_bias[r0.95 d0] gap - no_bias[full] gap | diffusion near_bias r0.95 d0 s2 | diffusion no_bias full s2 | +15.6 [+10.5, +20.9] | 0.000 | True |
| diffusion[final] near_bias[r0.95 d0] gap - no_bias[full] gap | diffusion near_bias r0.95 d0 s3 | diffusion no_bias full s3 | +17.6 [+12.2, +23.3] | 0.000 | True |
| diffusion[final] near_bias[r0.95 d0] gap - no_bias[full] gap (seed mean) | diffusion near_bias r0.95 d0 mean[0, 1, 2, 3] | diffusion no_bias full mean[0, 1, 2, 3] | +17.7 [+12.8, +22.7] | 0.000 | False |
| diffusion[final-aug-light] near_bias[r0.95 d0] gap - no_bias[n740] gap | diffusion near_bias r0.95 d0 s0 | diffusion no_bias n740 s0 | +28.6 [+21.4, +36.2] | 0.000 | True |
| diffusion[selected] near_bias[r0.95 d0] gap - no_bias[full] gap | diffusion near_bias r0.95 d0 s3 | diffusion no_bias full s3 | +26.8 [+19.9, +34.2] | 0.000 | True |
| diffusion[final] near_bias[r0.95 d1] gap - no_bias[n740] gap | diffusion near_bias r0.95 d1 s0 | diffusion no_bias n740 s0 | +13.7 [+8.6, +18.9] | 0.000 | True |
| diffusion[final] near_bias[r0.95 d1] gap - no_bias[full] gap | diffusion near_bias r0.95 d1 s0 | diffusion no_bias full s0 | +12.9 [+8.0, +17.8] | 0.000 | True |
| diffusion[final] near_bias[r0.95 d1] gap - no_bias[full] gap | diffusion near_bias r0.95 d1 s1 | diffusion no_bias full s1 | +0.4 [-3.8, +4.8] | 0.840 | True |
| diffusion[final] near_bias[r0.95 d1] gap - no_bias[full] gap (seed mean) | diffusion near_bias r0.95 d1 mean[0, 1] | diffusion no_bias full mean[0, 1] | +6.6 [+2.5, +10.8] | 0.001 | False |
| diffusion[final] near_bias[r0.95 d2] gap - no_bias[n740] gap | diffusion near_bias r0.95 d2 s0 | diffusion no_bias n740 s0 | +16.4 [+11.5, +21.6] | 0.000 | True |
| diffusion[final] near_bias[r0.95 d2] gap - no_bias[full] gap | diffusion near_bias r0.95 d2 s0 | diffusion no_bias full s0 | +15.0 [+10.2, +20.0] | 0.000 | True |
| diffusion[final] near_bias[r0.95 d2] gap - no_bias[full] gap | diffusion near_bias r0.95 d2 s1 | diffusion no_bias full s1 | +5.8 [+0.6, +11.3] | 0.030 | True |
| diffusion[final] near_bias[r0.95 d2] gap - no_bias[full] gap (seed mean) | diffusion near_bias r0.95 d2 mean[0, 1] | diffusion no_bias full mean[0, 1] | +10.4 [+5.9, +15.0] | 0.000 | False |
| diffusion[selected] near_bias[r0.95 d2] gap - no_bias[n740] gap | diffusion near_bias r0.95 d2 s0 | diffusion no_bias n740 s0 | +28.4 [+21.6, +35.6] | 0.000 | True |
| diffusion[selected] near_bias[r0.95 d2] gap - no_bias[full] gap | diffusion near_bias r0.95 d2 s0 | diffusion no_bias full s0 | +26.1 [+19.0, +33.4] | 0.000 | True |
| diffusion[final] near_bias[r0.80 d0] gap - no_bias[n800] gap | diffusion near_bias r0.80 d0 s0 | diffusion no_bias n800 s0 | +13.4 [+9.2, +18.1] | 0.000 | True |
| diffusion[final] near_bias[r0.80 d0] gap - no_bias[full] gap | diffusion near_bias r0.80 d0 s0 | diffusion no_bias full s0 | +13.9 [+9.7, +18.3] | 0.000 | True |
| diffusion[final] near_bias[r0.80 d0] gap - no_bias[full] gap | diffusion near_bias r0.80 d0 s1 | diffusion no_bias full s1 | +4.5 [+1.0, +8.2] | 0.008 | True |
| diffusion[final] near_bias[r0.80 d0] gap - no_bias[full] gap | diffusion near_bias r0.80 d0 s2 | diffusion no_bias full s2 | +3.4 [-0.9, +8.0] | 0.129 | True |
| diffusion[final] near_bias[r0.80 d0] gap - no_bias[full] gap | diffusion near_bias r0.80 d0 s3 | diffusion no_bias full s3 | +4.2 [+0.0, +8.6] | 0.051 | True |
| diffusion[final] near_bias[r0.80 d0] gap - no_bias[full] gap (seed mean) | diffusion near_bias r0.80 d0 mean[0, 1, 2, 3] | diffusion no_bias full mean[0, 1, 2, 3] | +6.5 [+3.4, +9.9] | 0.000 | False |
| diffusion[selected] near_bias[r0.80 d0] gap - no_bias[full] gap | diffusion near_bias r0.80 d0 s2 | diffusion no_bias full s2 | +2.6 [-1.7, +7.3] | 0.251 | True |
| diffusion[selected] near_bias[r0.80 d0] gap - no_bias[full] gap | diffusion near_bias r0.80 d0 s3 | diffusion no_bias full s3 | +1.9 [-1.5, +5.6] | 0.292 | True |
| diffusion[selected] near_bias[r0.80 d0] gap - no_bias[full] gap (seed mean) | diffusion near_bias r0.80 d0 mean[2, 3] | diffusion no_bias full mean[2, 3] | +2.3 [-1.0, +5.7] | 0.183 | False |
| diffusion[final] near_bias[r0.80 d1] gap - no_bias[full] gap | diffusion near_bias r0.80 d1 s0 | diffusion no_bias full s0 | +13.1 [+9.0, +17.5] | 0.000 | True |
| diffusion[final] near_bias[r0.80 d1] gap - no_bias[full] gap | diffusion near_bias r0.80 d1 s1 | diffusion no_bias full s1 | +18.2 [+12.6, +24.1] | 0.000 | True |
| diffusion[final] near_bias[r0.80 d1] gap - no_bias[full] gap (seed mean) | diffusion near_bias r0.80 d1 mean[0, 1] | diffusion no_bias full mean[0, 1] | +15.6 [+11.1, +20.6] | 0.000 | False |
| diffusion[final] near_bias[r0.80 d2] gap - no_bias[full] gap | diffusion near_bias r0.80 d2 s0 | diffusion no_bias full s0 | +12.3 [+8.3, +16.6] | 0.000 | True |
| diffusion[selected] near_bias[r0.80 d2] gap - no_bias[full] gap | diffusion near_bias r0.80 d2 s0 | diffusion no_bias full s0 | +22.2 [+16.0, +28.9] | 0.000 | True |
| cnn[v1] near_bias[full d0] gap - no_bias[full] gap | cnn near_bias full d0 s1 | cnn no_bias full s1 | +4.4 [+1.9, +7.6] | 0.000 | True |
| cnn[v2] near_bias[full d0] gap - no_bias[full] gap | cnn near_bias full d0 s0 | cnn no_bias full s0 | +9.4 [+3.9, +15.0] | 0.000 | True |
| cnn[v2] near_bias[full d0] gap - no_bias[full] gap | cnn near_bias full d0 s1 | cnn no_bias full s1 | +11.1 [+5.8, +16.8] | 0.000 | True |
| cnn[v2] near_bias[full d0] gap - no_bias[full] gap | cnn near_bias full d0 s2 | cnn no_bias full s2 | +23.6 [+17.4, +30.3] | 0.000 | True |
| cnn[v2] near_bias[full d0] gap - no_bias[full] gap | cnn near_bias full d0 s3 | cnn no_bias full s3 | +1.5 [-2.7, +5.7] | 0.482 | True |
| cnn[v2] near_bias[full d0] gap - no_bias[full] gap | cnn near_bias full d0 s4 | cnn no_bias full s4 | +17.6 [+12.3, +23.6] | 0.000 | True |
| cnn[v2] near_bias[full d0] gap - no_bias[full] gap | cnn near_bias full d0 s5 | cnn no_bias full s5 | +16.0 [+10.4, +22.0] | 0.000 | True |
| cnn[v2] near_bias[full d0] gap - no_bias[full] gap (seed mean) | cnn near_bias full d0 mean[0, 1, 2, 3, 4, 5] | cnn no_bias full mean[0, 1, 2, 3, 4, 5] | +13.2 [+9.4, +17.4] | 0.000 | False |
| cnn[v2-balanced] near_bias[full d0] gap - no_bias[full] gap | cnn near_bias full d0 s0 | cnn no_bias full s0 | -0.3 [-3.6, +3.0] | 0.879 | True |
| cnn[v2-balanced] near_bias[full d0] gap - no_bias[full] gap | cnn near_bias full d0 s1 | cnn no_bias full s1 | -0.9 [-5.5, +3.7] | 0.698 | True |
| cnn[v2-balanced] near_bias[full d0] gap - no_bias[full] gap (seed mean) | cnn near_bias full d0 mean[0, 1] | cnn no_bias full mean[0, 1] | -0.6 [-3.1, +2.0] | 0.641 | False |
| cnn[v1] near_bias[r0.95 d0] gap - no_bias[full] gap | cnn near_bias r0.95 d0 s1 | cnn no_bias full s1 | +97.7 [+90.3, +104.9] | 0.000 | True |
| cnn[v2] near_bias[r0.95 d0] gap - no_bias[n740] gap | cnn near_bias r0.95 d0 s0 | cnn no_bias n740 s0 | +97.3 [+89.5, +104.7] | 0.000 | True |
| cnn[v2] near_bias[r0.95 d0] gap - no_bias[n740] gap | cnn near_bias r0.95 d0 s1 | cnn no_bias n740 s1 | +89.7 [+81.3, +97.8] | 0.000 | True |
| cnn[v2] near_bias[r0.95 d0] gap - no_bias[n740] gap | cnn near_bias r0.95 d0 s2 | cnn no_bias n740 s2 | +96.8 [+89.2, +104.2] | 0.000 | True |
| cnn[v2] near_bias[r0.95 d0] gap - no_bias[n740] gap | cnn near_bias r0.95 d0 s3 | cnn no_bias n740 s3 | +79.2 [+70.0, +88.1] | 0.000 | True |
| cnn[v2] near_bias[r0.95 d0] gap - no_bias[n740] gap (seed mean) | cnn near_bias r0.95 d0 mean[0, 1, 2, 3] | cnn no_bias n740 mean[0, 1, 2, 3] | +90.7 [+83.7, +97.7] | 0.000 | False |
| cnn[v2] near_bias[r0.95 d0] gap - no_bias[full] gap | cnn near_bias r0.95 d0 s0 | cnn no_bias full s0 | +95.8 [+88.0, +103.2] | 0.000 | True |
| cnn[v2] near_bias[r0.95 d0] gap - no_bias[full] gap | cnn near_bias r0.95 d0 s1 | cnn no_bias full s1 | +89.1 [+81.1, +97.3] | 0.000 | True |
| cnn[v2] near_bias[r0.95 d0] gap - no_bias[full] gap | cnn near_bias r0.95 d0 s2 | cnn no_bias full s2 | +97.3 [+89.6, +104.8] | 0.000 | True |
| cnn[v2] near_bias[r0.95 d0] gap - no_bias[full] gap | cnn near_bias r0.95 d0 s3 | cnn no_bias full s3 | +79.4 [+70.3, +88.4] | 0.000 | True |
| cnn[v2] near_bias[r0.95 d0] gap - no_bias[full] gap (seed mean) | cnn near_bias r0.95 d0 mean[0, 1, 2, 3] | cnn no_bias full mean[0, 1, 2, 3] | +90.4 [+83.3, +97.3] | 0.000 | False |
| cnn[v2-all] near_bias[r0.95 d0] gap - no_bias[n740] gap | cnn near_bias r0.95 d0 s0 | cnn no_bias n740 s0 | +11.8 [+6.1, +18.1] | 0.000 | True |
| cnn[v2-all] near_bias[r0.95 d0] gap - no_bias[n740] gap | cnn near_bias r0.95 d0 s1 | cnn no_bias n740 s1 | +9.0 [+4.9, +13.7] | 0.000 | True |
| cnn[v2-all] near_bias[r0.95 d0] gap - no_bias[n740] gap (seed mean) | cnn near_bias r0.95 d0 mean[0, 1] | cnn no_bias n740 mean[0, 1] | +10.4 [+6.9, +14.1] | 0.000 | False |
| cnn[v2-balanced] near_bias[r0.95 d0] gap - no_bias[n740] gap | cnn near_bias r0.95 d0 s0 | cnn no_bias n740 s0 | +66.3 [+57.3, +75.4] | 0.000 | True |
| cnn[v2-balanced] near_bias[r0.95 d0] gap - no_bias[n740] gap | cnn near_bias r0.95 d0 s1 | cnn no_bias n740 s1 | +58.3 [+49.2, +67.3] | 0.000 | True |
| cnn[v2-balanced] near_bias[r0.95 d0] gap - no_bias[n740] gap | cnn near_bias r0.95 d0 s2 | cnn no_bias n740 s2 | +56.3 [+47.2, +65.1] | 0.000 | True |
| cnn[v2-balanced] near_bias[r0.95 d0] gap - no_bias[n740] gap | cnn near_bias r0.95 d0 s3 | cnn no_bias n740 s3 | +57.8 [+48.6, +66.9] | 0.000 | True |
| cnn[v2-balanced] near_bias[r0.95 d0] gap - no_bias[n740] gap (seed mean) | cnn near_bias r0.95 d0 mean[0, 1, 2, 3] | cnn no_bias n740 mean[0, 1, 2, 3] | +59.7 [+51.8, +67.4] | 0.000 | False |
| cnn[v2-balanced] near_bias[r0.95 d0] gap - no_bias[full] gap | cnn near_bias r0.95 d0 s0 | cnn no_bias full s0 | +66.0 [+56.7, +74.9] | 0.000 | True |
| cnn[v2-balanced] near_bias[r0.95 d0] gap - no_bias[full] gap | cnn near_bias r0.95 d0 s1 | cnn no_bias full s1 | +57.0 [+47.9, +66.1] | 0.000 | True |
| cnn[v2-balanced] near_bias[r0.95 d0] gap - no_bias[full] gap (seed mean) | cnn near_bias r0.95 d0 mean[0, 1] | cnn no_bias full mean[0, 1] | +61.5 [+53.1, +69.9] | 0.000 | False |
| cnn[v2-balaugdrop] near_bias[r0.95 d0] gap - no_bias[n740] gap | cnn near_bias r0.95 d0 s0 | cnn no_bias n740 s0 | +2.7 [-8.6, +13.9] | 0.650 | True |
| cnn[v2-balaugdrop] near_bias[r0.95 d0] gap - no_bias[n740] gap | cnn near_bias r0.95 d0 s1 | cnn no_bias n740 s1 | +8.5 [-3.2, +20.4] | 0.167 | True |
| cnn[v2-balaugdrop] near_bias[r0.95 d0] gap - no_bias[n740] gap | cnn near_bias r0.95 d0 s2 | cnn no_bias n740 s2 | +3.4 [-0.7, +7.7] | 0.112 | True |
| cnn[v2-balaugdrop] near_bias[r0.95 d0] gap - no_bias[n740] gap | cnn near_bias r0.95 d0 s3 | cnn no_bias n740 s3 | -3.2 [-15.1, +9.1] | 0.616 | True |
| cnn[v2-balaugdrop] near_bias[r0.95 d0] gap - no_bias[n740] gap (seed mean) | cnn near_bias r0.95 d0 mean[0, 1, 2, 3] | cnn no_bias n740 mean[0, 1, 2, 3] | +2.9 [-0.4, +6.2] | 0.097 | False |
| cnn[v2-balaugfull] near_bias[r0.95 d0] gap - no_bias[n740] gap | cnn near_bias r0.95 d0 s0 | cnn no_bias n740 s0 | +0.5 [-12.1, +13.3] | 0.928 | True |
| cnn[v2-balaugfull] near_bias[r0.95 d0] gap - no_bias[n740] gap | cnn near_bias r0.95 d0 s1 | cnn no_bias n740 s1 | +1.3 [-11.7, +13.8] | 0.850 | True |
| cnn[v2-balaugfull] near_bias[r0.95 d0] gap - no_bias[n740] gap (seed mean) | cnn near_bias r0.95 d0 mean[0, 1] | cnn no_bias n740 mean[0, 1] | +0.9 [-9.8, +11.5] | 0.879 | False |
| cnn[v2] near_bias[r0.95 d1] gap - no_bias[full] gap | cnn near_bias r0.95 d1 s0 | cnn no_bias full s0 | +98.7 [+91.3, +105.8] | 0.000 | True |
| cnn[v2] near_bias[r0.95 d1] gap - no_bias[full] gap | cnn near_bias r0.95 d1 s1 | cnn no_bias full s1 | +91.3 [+83.6, +99.4] | 0.000 | True |
| cnn[v2] near_bias[r0.95 d1] gap - no_bias[full] gap (seed mean) | cnn near_bias r0.95 d1 mean[0, 1] | cnn no_bias full mean[0, 1] | +95.0 [+88.2, +102.0] | 0.000 | False |
| cnn[v2-balanced] near_bias[r0.95 d1] gap - no_bias[full] gap | cnn near_bias r0.95 d1 s0 | cnn no_bias full s0 | +40.3 [+31.8, +48.6] | 0.000 | True |
| cnn[v2-balanced] near_bias[r0.95 d1] gap - no_bias[full] gap | cnn near_bias r0.95 d1 s1 | cnn no_bias full s1 | +45.5 [+36.6, +54.3] | 0.000 | True |
| cnn[v2-balanced] near_bias[r0.95 d1] gap - no_bias[full] gap (seed mean) | cnn near_bias r0.95 d1 mean[0, 1] | cnn no_bias full mean[0, 1] | +42.9 [+34.6, +51.0] | 0.000 | False |
| cnn[v2] near_bias[r0.95 d2] gap - no_bias[full] gap | cnn near_bias r0.95 d2 s0 | cnn no_bias full s0 | +95.0 [+87.3, +102.6] | 0.000 | True |
| cnn[v2] near_bias[r0.95 d2] gap - no_bias[full] gap | cnn near_bias r0.95 d2 s1 | cnn no_bias full s1 | +76.8 [+67.9, +85.7] | 0.000 | True |
| cnn[v2] near_bias[r0.95 d2] gap - no_bias[full] gap (seed mean) | cnn near_bias r0.95 d2 mean[0, 1] | cnn no_bias full mean[0, 1] | +85.9 [+78.7, +93.4] | 0.000 | False |
| cnn[v2-balanced] near_bias[r0.95 d2] gap - no_bias[full] gap | cnn near_bias r0.95 d2 s0 | cnn no_bias full s0 | +63.4 [+53.9, +72.8] | 0.000 | True |
| cnn[v2-balanced] near_bias[r0.95 d2] gap - no_bias[full] gap | cnn near_bias r0.95 d2 s1 | cnn no_bias full s1 | +67.2 [+58.0, +76.2] | 0.000 | True |
| cnn[v2-balanced] near_bias[r0.95 d2] gap - no_bias[full] gap (seed mean) | cnn near_bias r0.95 d2 mean[0, 1] | cnn no_bias full mean[0, 1] | +65.3 [+56.5, +73.7] | 0.000 | False |
| cnn[v2] near_bias[r0.80 d0] gap - no_bias[full] gap | cnn near_bias r0.80 d0 s0 | cnn no_bias full s0 | +44.0 [+35.6, +52.6] | 0.000 | True |
| cnn[v2] near_bias[r0.80 d0] gap - no_bias[full] gap | cnn near_bias r0.80 d0 s1 | cnn no_bias full s1 | +56.8 [+47.6, +66.0] | 0.000 | True |
| cnn[v2] near_bias[r0.80 d0] gap - no_bias[full] gap | cnn near_bias r0.80 d0 s2 | cnn no_bias full s2 | +61.8 [+52.6, +71.0] | 0.000 | True |
| cnn[v2] near_bias[r0.80 d0] gap - no_bias[full] gap | cnn near_bias r0.80 d0 s3 | cnn no_bias full s3 | +40.2 [+32.1, +48.8] | 0.000 | True |
| cnn[v2] near_bias[r0.80 d0] gap - no_bias[full] gap (seed mean) | cnn near_bias r0.80 d0 mean[0, 1, 2, 3] | cnn no_bias full mean[0, 1, 2, 3] | +50.7 [+43.0, +58.3] | 0.000 | False |
| cnn[v2-balanced] near_bias[r0.80 d0] gap - no_bias[full] gap | cnn near_bias r0.80 d0 s0 | cnn no_bias full s0 | -1.0 [-6.1, +4.0] | 0.700 | True |
| cnn[v2-balanced] near_bias[r0.80 d0] gap - no_bias[full] gap | cnn near_bias r0.80 d0 s1 | cnn no_bias full s1 | -1.4 [-4.8, +2.2] | 0.438 | True |
| cnn[v2-balanced] near_bias[r0.80 d0] gap - no_bias[full] gap (seed mean) | cnn near_bias r0.80 d0 mean[0, 1] | cnn no_bias full mean[0, 1] | -1.2 [-4.3, +2.0] | 0.458 | False |
| cnn[v2] near_bias[r0.80 d1] gap - no_bias[full] gap | cnn near_bias r0.80 d1 s0 | cnn no_bias full s0 | +52.1 [+43.4, +60.7] | 0.000 | True |
| cnn[v2] near_bias[r0.80 d1] gap - no_bias[full] gap | cnn near_bias r0.80 d1 s1 | cnn no_bias full s1 | +60.0 [+50.9, +69.1] | 0.000 | True |
| cnn[v2] near_bias[r0.80 d1] gap - no_bias[full] gap (seed mean) | cnn near_bias r0.80 d1 mean[0, 1] | cnn no_bias full mean[0, 1] | +56.1 [+47.8, +64.4] | 0.000 | False |
| cnn[v2-balanced] near_bias[r0.80 d1] gap - no_bias[full] gap | cnn near_bias r0.80 d1 s0 | cnn no_bias full s0 | +3.9 [-2.2, +10.0] | 0.211 | True |
| cnn[v2-balanced] near_bias[r0.80 d1] gap - no_bias[full] gap | cnn near_bias r0.80 d1 s1 | cnn no_bias full s1 | +1.0 [-4.1, +6.3] | 0.695 | True |
| cnn[v2-balanced] near_bias[r0.80 d1] gap - no_bias[full] gap (seed mean) | cnn near_bias r0.80 d1 mean[0, 1] | cnn no_bias full mean[0, 1] | +2.5 [-2.5, +7.4] | 0.332 | False |
| cnn[v2] near_bias[r0.80 d2] gap - no_bias[full] gap | cnn near_bias r0.80 d2 s0 | cnn no_bias full s0 | +57.5 [+48.3, +66.6] | 0.000 | True |
| cnn[v2] near_bias[r0.80 d2] gap - no_bias[full] gap | cnn near_bias r0.80 d2 s1 | cnn no_bias full s1 | +52.5 [+43.8, +61.3] | 0.000 | True |
| cnn[v2] near_bias[r0.80 d2] gap - no_bias[full] gap (seed mean) | cnn near_bias r0.80 d2 mean[0, 1] | cnn no_bias full mean[0, 1] | +55.0 [+47.1, +63.0] | 0.000 | False |
| cnn[v2-balanced] near_bias[r0.80 d2] gap - no_bias[full] gap | cnn near_bias r0.80 d2 s0 | cnn no_bias full s0 | +1.6 [-3.5, +6.5] | 0.562 | True |
| cnn[v2-balanced] near_bias[r0.80 d2] gap - no_bias[full] gap | cnn near_bias r0.80 d2 s1 | cnn no_bias full s1 | +11.9 [+5.6, +18.5] | 0.000 | True |
| cnn[v2-balanced] near_bias[r0.80 d2] gap - no_bias[full] gap (seed mean) | cnn near_bias r0.80 d2 mean[0, 1] | cnn no_bias full mean[0, 1] | +6.8 [+2.4, +11.3] | 0.001 | False |
| diffusion[final] far_bias[full d0] gap - no_bias[full] gap | diffusion far_bias full d0 s0 | diffusion no_bias full s0 | +13.7 [+10.1, +17.5] | 0.000 | True |
| diffusion[final] far_bias[full d0] gap - no_bias[full] gap | diffusion far_bias full d0 s1 | diffusion no_bias full s1 | +12.9 [+9.2, +16.9] | 0.000 | True |
| diffusion[final] far_bias[full d0] gap - no_bias[full] gap | diffusion far_bias full d0 s2 | diffusion no_bias full s2 | +27.5 [+20.6, +34.8] | 0.000 | True |
| diffusion[final] far_bias[full d0] gap - no_bias[full] gap | diffusion far_bias full d0 s3 | diffusion no_bias full s3 | +26.0 [+19.3, +33.0] | 0.000 | True |
| diffusion[final] far_bias[full d0] gap - no_bias[full] gap | diffusion far_bias full d0 s4 | diffusion no_bias full s4 | +26.3 [+19.5, +33.4] | 0.000 | True |
| diffusion[final] far_bias[full d0] gap - no_bias[full] gap | diffusion far_bias full d0 s5 | diffusion no_bias full s5 | +25.7 [+19.1, +32.9] | 0.000 | True |
| diffusion[final] far_bias[full d0] gap - no_bias[full] gap (seed mean) | diffusion far_bias full d0 mean[0, 1, 2, 3, 4, 5] | diffusion no_bias full mean[0, 1, 2, 3, 4, 5] | +22.0 [+16.7, +27.7] | 0.000 | False |
| diffusion[selected] far_bias[full d0] gap - no_bias[full] gap | diffusion far_bias full d0 s0 | diffusion no_bias full s0 | -0.6 [-1.7, +0.5] | 0.425 | True |
| diffusion[selected] far_bias[full d0] gap - no_bias[full] gap | diffusion far_bias full d0 s2 | diffusion no_bias full s2 | +26.7 [+19.9, +34.0] | 0.000 | True |
| diffusion[selected] far_bias[full d0] gap - no_bias[full] gap | diffusion far_bias full d0 s3 | diffusion no_bias full s3 | +25.0 [+18.5, +32.0] | 0.000 | True |
| diffusion[selected] far_bias[full d0] gap - no_bias[full] gap | diffusion far_bias full d0 s4 | diffusion no_bias full s4 | +25.5 [+18.9, +32.5] | 0.000 | True |
| diffusion[selected] far_bias[full d0] gap - no_bias[full] gap (seed mean) | diffusion far_bias full d0 mean[0, 2, 3, 4] | diffusion no_bias full mean[0, 2, 3, 4] | +19.2 [+14.5, +24.2] | 0.000 | False |
| cnn[v2] far_bias[full d0] gap - no_bias[full] gap | cnn far_bias full d0 s0 | cnn no_bias full s0 | +6.2 [+2.2, +10.4] | 0.002 | True |
| cnn[v2] far_bias[full d0] gap - no_bias[full] gap | cnn far_bias full d0 s1 | cnn no_bias full s1 | +30.8 [+23.3, +38.8] | 0.000 | True |
| cnn[v2] far_bias[full d0] gap - no_bias[full] gap | cnn far_bias full d0 s2 | cnn no_bias full s2 | +18.1 [+11.6, +24.8] | 0.000 | True |
| cnn[v2] far_bias[full d0] gap - no_bias[full] gap | cnn far_bias full d0 s3 | cnn no_bias full s3 | +20.2 [+14.2, +26.6] | 0.000 | True |
| cnn[v2] far_bias[full d0] gap - no_bias[full] gap | cnn far_bias full d0 s4 | cnn no_bias full s4 | +12.6 [+8.0, +17.6] | 0.000 | True |
| cnn[v2] far_bias[full d0] gap - no_bias[full] gap | cnn far_bias full d0 s5 | cnn no_bias full s5 | +12.2 [+7.5, +17.6] | 0.000 | True |
| cnn[v2] far_bias[full d0] gap - no_bias[full] gap (seed mean) | cnn far_bias full d0 mean[0, 1, 2, 3, 4, 5] | cnn no_bias full mean[0, 1, 2, 3, 4, 5] | +16.7 [+12.5, +21.1] | 0.000 | False |
| cnn[v2-balanced] far_bias[full d0] gap - no_bias[full] gap | cnn far_bias full d0 s0 | cnn no_bias full s0 | -2.9 [-6.2, -0.3] | 0.032 | True |
| cnn[v2-balanced] far_bias[full d0] gap - no_bias[full] gap | cnn far_bias full d0 s1 | cnn no_bias full s1 | +1.3 [-1.3, +4.1] | 0.359 | True |
| cnn[v2-balanced] far_bias[full d0] gap - no_bias[full] gap (seed mean) | cnn far_bias full d0 mean[0, 1] | cnn no_bias full mean[0, 1] | -0.8 [-2.9, +1.1] | 0.425 | False |

## CNN versus diffusion (difference of gaps, same subjects)

| contrast | minuend | subtrahend | diff [CI] | p | single seed |
|---|---|---|---|---|---|
| CNN[v2] gap - diffusion[selected] gap (far_bias full d0) | cnn s0 | diffusion mean[0, 2, 3, 4] | -12.0 [-17.0, -7.7] | 0.000 | True |
| CNN[v2] gap - diffusion[selected] gap (far_bias full d0) | cnn s1 | diffusion mean[0, 2, 3, 4] | +11.9 [+6.2, +17.9] | 0.000 | True |
| CNN[v2] gap - diffusion[selected] gap (far_bias full d0) | cnn s2 | diffusion mean[0, 2, 3, 4] | -0.2 [-5.5, +4.9] | 0.958 | True |
| CNN[v2] gap - diffusion[selected] gap (far_bias full d0) | cnn s3 | diffusion mean[0, 2, 3, 4] | +1.2 [-2.4, +4.6] | 0.506 | True |
| CNN[v2] gap - diffusion[selected] gap (far_bias full d0) | cnn s4 | diffusion mean[0, 2, 3, 4] | -5.1 [-9.4, -1.2] | 0.008 | True |
| CNN[v2] gap - diffusion[selected] gap (far_bias full d0) | cnn s5 | diffusion mean[0, 2, 3, 4] | -5.7 [-10.5, -1.0] | 0.018 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (far_bias full d0) | cnn s0 | diffusion mean[0, 2, 3, 4] | -20.3 [-26.0, -14.9] | 0.000 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (far_bias full d0) | cnn s1 | diffusion mean[0, 2, 3, 4] | -17.3 [-22.8, -12.3] | 0.000 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (far_bias full d0) | cnn s2 | diffusion mean[0, 2, 3, 4] | -20.1 [-26.0, -14.5] | 0.000 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (far_bias full d0) | cnn s3 | diffusion mean[0, 2, 3, 4] | -16.0 [-21.3, -10.9] | 0.000 | True |
| CNN[v1] gap - diffusion[selected] gap (near_bias full d0) | cnn s1 | diffusion mean[3] | -1.8 [-5.2, +1.0] | 0.232 | True |
| CNN[v2] gap - diffusion[selected] gap (near_bias full d0) | cnn s0 | diffusion mean[3] | +3.6 [-2.0, +9.2] | 0.224 | True |
| CNN[v2] gap - diffusion[selected] gap (near_bias full d0) | cnn s1 | diffusion mean[3] | +4.6 [+0.0, +9.5] | 0.056 | True |
| CNN[v2] gap - diffusion[selected] gap (near_bias full d0) | cnn s2 | diffusion mean[3] | +17.7 [+11.8, +24.0] | 0.000 | True |
| CNN[v2] gap - diffusion[selected] gap (near_bias full d0) | cnn s3 | diffusion mean[3] | -5.1 [-10.6, +0.2] | 0.061 | True |
| CNN[v2] gap - diffusion[selected] gap (near_bias full d0) | cnn s4 | diffusion mean[3] | +12.3 [+7.0, +17.8] | 0.000 | True |
| CNN[v2] gap - diffusion[selected] gap (near_bias full d0) | cnn s5 | diffusion mean[3] | +10.5 [+4.9, +16.2] | 0.000 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (near_bias full d0) | cnn s0 | diffusion mean[3] | -5.2 [-11.0, +0.6] | 0.074 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (near_bias full d0) | cnn s1 | diffusion mean[3] | -7.2 [-12.6, -1.8] | 0.004 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (near_bias full d0) | cnn s2 | diffusion mean[3] | -5.8 [-10.0, -2.0] | 0.002 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (near_bias full d0) | cnn s3 | diffusion mean[3] | -8.1 [-12.9, -3.8] | 0.000 | True |
| CNN[v2] gap - diffusion[selected] gap (near_bias r0.80 d0) | cnn s0 | diffusion mean[2, 3] | +42.5 [+34.6, +50.5] | 0.000 | True |
| CNN[v2] gap - diffusion[selected] gap (near_bias r0.80 d0) | cnn s1 | diffusion mean[2, 3] | +54.5 [+45.8, +63.4] | 0.000 | True |
| CNN[v2] gap - diffusion[selected] gap (near_bias r0.80 d0) | cnn s2 | diffusion mean[2, 3] | +60.2 [+51.4, +69.1] | 0.000 | True |
| CNN[v2] gap - diffusion[selected] gap (near_bias r0.80 d0) | cnn s3 | diffusion mean[2, 3] | +37.9 [+29.6, +46.4] | 0.000 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (near_bias r0.80 d0) | cnn s0 | diffusion mean[2, 3] | -1.7 [-4.6, +1.1] | 0.222 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (near_bias r0.80 d0) | cnn s1 | diffusion mean[2, 3] | -3.4 [-7.6, +0.6] | 0.096 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (near_bias r0.80 d0) | cnn s2 | diffusion mean[2, 3] | -1.7 [-6.5, +3.4] | 0.532 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (near_bias r0.80 d0) | cnn s3 | diffusion mean[2, 3] | -1.9 [-6.6, +3.0] | 0.431 | True |
| CNN[v2] gap - diffusion[selected] gap (near_bias r0.80 d1) | cnn s0 | diffusion mean[1] | +34.0 [+26.3, +42.3] | 0.000 | True |
| CNN[v2] gap - diffusion[selected] gap (near_bias r0.80 d1) | cnn s1 | diffusion mean[1] | +41.2 [+32.9, +49.8] | 0.000 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (near_bias r0.80 d1) | cnn s0 | diffusion mean[1] | -13.3 [-19.9, -7.0] | 0.000 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (near_bias r0.80 d1) | cnn s1 | diffusion mean[1] | -17.5 [-24.3, -11.3] | 0.000 | True |
| CNN[v2] gap - diffusion[selected] gap (near_bias r0.80 d2) | cnn s0 | diffusion mean[0] | +36.4 [+28.3, +44.6] | 0.000 | True |
| CNN[v2] gap - diffusion[selected] gap (near_bias r0.80 d2) | cnn s1 | diffusion mean[0] | +30.6 [+23.3, +38.4] | 0.000 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (near_bias r0.80 d2) | cnn s0 | diffusion mean[0] | -18.7 [-25.2, -12.9] | 0.000 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (near_bias r0.80 d2) | cnn s1 | diffusion mean[0] | -9.6 [-16.1, -3.5] | 0.004 | True |
| CNN[v1] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s0 | diffusion mean[3] | +72.0 [+63.3, +80.0] | 0.000 | True |
| CNN[v1] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s1 | diffusion mean[3] | +70.5 [+61.7, +78.7] | 0.000 | True |
| CNN[v1] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s2 | diffusion mean[3] | +52.1 [+43.4, +60.7] | 0.000 | True |
| CNN[v2] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s0 | diffusion mean[3] | +69.0 [+60.2, +77.2] | 0.000 | True |
| CNN[v2] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s1 | diffusion mean[3] | +61.7 [+52.8, +70.0] | 0.000 | True |
| CNN[v2] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s2 | diffusion mean[3] | +70.5 [+61.8, +78.6] | 0.000 | True |
| CNN[v2] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s3 | diffusion mean[3] | +51.8 [+43.1, +60.4] | 0.000 | True |
| CNN[v2-all] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s0 | diffusion mean[3] | -16.1 [-22.2, -10.4] | 0.000 | True |
| CNN[v2-all] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s1 | diffusion mean[3] | -17.8 [-24.0, -12.0] | 0.000 | True |
| CNN[v2-all] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s2 | diffusion mean[3] | -25.4 [-38.3, -12.3] | 0.000 | True |
| CNN[v2-all] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s3 | diffusion mean[3] | -25.4 [-38.3, -12.3] | 0.000 | True |
| CNN[v2-all-bnfix] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s0 | diffusion mean[3] | -28.9 [-41.2, -16.7] | 0.000 | True |
| CNN[v2-all-bnfix] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s1 | diffusion mean[3] | -16.8 [-22.8, -11.2] | 0.000 | True |
| CNN[v2-all-bnfix] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s2 | diffusion mean[3] | +24.5 [+17.1, +32.2] | 0.000 | True |
| CNN[v2-all-bnfix] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s3 | diffusion mean[3] | +66.5 [+57.8, +75.0] | 0.000 | True |
| CNN[v2-aug] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s0 | diffusion mean[3] | +50.4 [+41.2, +59.2] | 0.000 | True |
| CNN[v2-aug] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s1 | diffusion mean[3] | +52.0 [+42.9, +60.8] | 0.000 | True |
| CNN[v2-augdrop] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s0 | diffusion mean[3] | +36.7 [+28.2, +45.7] | 0.000 | True |
| CNN[v2-augdrop] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s1 | diffusion mean[3] | -20.3 [-27.9, -12.8] | 0.000 | True |
| CNN[v2-augdrop] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s2 | diffusion mean[3] | +7.4 [+2.6, +12.6] | 0.004 | True |
| CNN[v2-augdrop] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s3 | diffusion mean[3] | -25.4 [-38.3, -12.3] | 0.000 | True |
| CNN[v2-augstab-bnfix] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s0 | diffusion mean[3] | -18.4 [-24.7, -12.4] | 0.000 | True |
| CNN[v2-augstab-bnfix] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s1 | diffusion mean[3] | +59.9 [+50.9, +68.5] | 0.000 | True |
| CNN[v2-augstab-bnfix] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s2 | diffusion mean[3] | +53.0 [+44.1, +61.7] | 0.000 | True |
| CNN[v2-augstab-bnfix] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s3 | diffusion mean[3] | +1.7 [-2.4, +6.1] | 0.463 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s0 | diffusion mean[3] | +40.1 [+31.8, +48.5] | 0.000 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s1 | diffusion mean[3] | +29.8 [+21.9, +38.1] | 0.000 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s2 | diffusion mean[3] | +31.2 [+23.0, +39.2] | 0.000 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s3 | diffusion mean[3] | +30.0 [+22.1, +38.1] | 0.000 | True |
| CNN[v2-balaugdrop] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s0 | diffusion mean[3] | -25.4 [-38.3, -12.3] | 0.000 | True |
| CNN[v2-balaugdrop] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s1 | diffusion mean[3] | -13.6 [-24.4, -3.2] | 0.010 | True |
| CNN[v2-balaugdrop] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s2 | diffusion mean[3] | -23.0 [-30.0, -16.5] | 0.000 | True |
| CNN[v2-balaugdrop] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s3 | diffusion mean[3] | -28.6 [-36.3, -21.6] | 0.000 | True |
| CNN[v2-balaugfull] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s0 | diffusion mean[3] | -26.2 [-37.5, -15.2] | 0.000 | True |
| CNN[v2-balaugfull] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s1 | diffusion mean[3] | -27.7 [-39.8, -15.8] | 0.000 | True |
| CNN[v2-dropout] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s0 | diffusion mean[3] | +63.9 [+54.8, +72.3] | 0.000 | True |
| CNN[v2-dropout] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s1 | diffusion mean[3] | +69.8 [+60.9, +78.0] | 0.000 | True |
| CNN[v2-dropstab-bnfix] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s0 | diffusion mean[3] | +63.1 [+54.3, +71.7] | 0.000 | True |
| CNN[v2-dropstab-bnfix] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s1 | diffusion mean[3] | +68.3 [+59.3, +76.7] | 0.000 | True |
| CNN[v2-stab] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s0 | diffusion mean[3] | +69.8 [+60.9, +78.0] | 0.000 | True |
| CNN[v2-stab] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s1 | diffusion mean[3] | +72.7 [+64.1, +80.6] | 0.000 | True |
| CNN[v2-stab-bnfix] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s0 | diffusion mean[3] | +66.8 [+57.8, +75.0] | 0.000 | True |
| CNN[v2-stab-bnfix] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s1 | diffusion mean[3] | +69.0 [+60.1, +77.3] | 0.000 | True |
| CNN[v2-stab-bnfix] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s2 | diffusion mean[3] | +60.9 [+52.1, +69.4] | 0.000 | True |
| CNN[v2-stab-bnfix] gap - diffusion[selected] gap (near_bias r0.95 d0) | cnn s3 | diffusion mean[3] | +58.0 [+49.3, +66.6] | 0.000 | True |
| CNN[v2] gap - diffusion[selected] gap (near_bias r0.95 d1) | cnn s0 | diffusion mean[1] | +100.5 [+93.0, +107.9] | 0.000 | True |
| CNN[v2] gap - diffusion[selected] gap (near_bias r0.95 d1) | cnn s1 | diffusion mean[1] | +92.4 [+84.2, +100.8] | 0.000 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (near_bias r0.95 d1) | cnn s0 | diffusion mean[1] | +43.0 [+34.1, +51.8] | 0.000 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (near_bias r0.95 d1) | cnn s1 | diffusion mean[1] | +46.9 [+37.8, +56.0] | 0.000 | True |
| CNN[v2] gap - diffusion[selected] gap (near_bias r0.95 d2) | cnn s0 | diffusion mean[0] | +70.0 [+61.4, +78.4] | 0.000 | True |
| CNN[v2] gap - diffusion[selected] gap (near_bias r0.95 d2) | cnn s1 | diffusion mean[0] | +51.1 [+42.2, +60.0] | 0.000 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (near_bias r0.95 d2) | cnn s0 | diffusion mean[0] | +39.2 [+30.8, +48.2] | 0.000 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (near_bias r0.95 d2) | cnn s1 | diffusion mean[0] | +41.7 [+33.0, +50.7] | 0.000 | True |
| CNN[v1] gap - diffusion[selected] gap (no_bias full d0) | cnn s1 | diffusion mean[0, 2, 3, 4] | +0.6 [-1.7, +2.7] | 0.620 | True |
| CNN[v2] gap - diffusion[selected] gap (no_bias full d0) | cnn s0 | diffusion mean[0, 2, 3, 4] | +1.0 [-1.7, +3.9] | 0.464 | True |
| CNN[v2] gap - diffusion[selected] gap (no_bias full d0) | cnn s1 | diffusion mean[0, 2, 3, 4] | +0.3 [-2.9, +3.2] | 0.863 | True |
| CNN[v2] gap - diffusion[selected] gap (no_bias full d0) | cnn s2 | diffusion mean[0, 2, 3, 4] | +0.9 [-2.2, +4.3] | 0.581 | True |
| CNN[v2] gap - diffusion[selected] gap (no_bias full d0) | cnn s3 | diffusion mean[0, 2, 3, 4] | +0.2 [-2.6, +3.2] | 0.896 | True |
| CNN[v2] gap - diffusion[selected] gap (no_bias full d0) | cnn s4 | diffusion mean[0, 2, 3, 4] | +1.5 [-1.6, +4.9] | 0.370 | True |
| CNN[v2] gap - diffusion[selected] gap (no_bias full d0) | cnn s5 | diffusion mean[0, 2, 3, 4] | +1.3 [-0.9, +3.5] | 0.245 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (no_bias full d0) | cnn s0 | diffusion mean[0, 2, 3, 4] | +1.8 [-2.0, +6.0] | 0.364 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (no_bias full d0) | cnn s1 | diffusion mean[0, 2, 3, 4] | +0.6 [-1.9, +2.9] | 0.644 | True |
| CNN[v2] gap - diffusion[selected] gap (no_bias n740 d0) | cnn s0 | diffusion mean[2] | -0.4 [-5.3, +4.5] | 0.901 | True |
| CNN[v2] gap - diffusion[selected] gap (no_bias n740 d0) | cnn s1 | diffusion mean[2] | -0.1 [-4.8, +4.5] | 0.987 | True |
| CNN[v2] gap - diffusion[selected] gap (no_bias n740 d0) | cnn s2 | diffusion mean[2] | +1.7 [-3.1, +6.4] | 0.493 | True |
| CNN[v2] gap - diffusion[selected] gap (no_bias n740 d0) | cnn s3 | diffusion mean[2] | +0.6 [-4.5, +5.8] | 0.832 | True |
| CNN[v2-all] gap - diffusion[selected] gap (no_bias n740 d0) | cnn s0 | diffusion mean[2] | +0.1 [-5.0, +5.1] | 0.976 | True |
| CNN[v2-all] gap - diffusion[selected] gap (no_bias n740 d0) | cnn s1 | diffusion mean[2] | +1.1 [-5.4, +7.7] | 0.733 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (no_bias n740 d0) | cnn s0 | diffusion mean[2] | +1.7 [-3.9, +7.8] | 0.572 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (no_bias n740 d0) | cnn s1 | diffusion mean[2] | -0.6 [-4.2, +3.2] | 0.771 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (no_bias n740 d0) | cnn s2 | diffusion mean[2] | +2.8 [-3.3, +9.2] | 0.368 | True |
| CNN[v2-balanced] gap - diffusion[selected] gap (no_bias n740 d0) | cnn s3 | diffusion mean[2] | +0.1 [-4.5, +4.7] | 0.976 | True |
| CNN[v2-balaugdrop] gap - diffusion[selected] gap (no_bias n740 d0) | cnn s0 | diffusion mean[2] | -0.2 [-3.3, +2.8] | 0.945 | True |
| CNN[v2-balaugdrop] gap - diffusion[selected] gap (no_bias n740 d0) | cnn s1 | diffusion mean[2] | +5.8 [-4.0, +15.7] | 0.238 | True |
| CNN[v2-balaugdrop] gap - diffusion[selected] gap (no_bias n740 d0) | cnn s2 | diffusion mean[2] | +1.6 [-3.4, +6.7] | 0.542 | True |
| CNN[v2-balaugdrop] gap - diffusion[selected] gap (no_bias n740 d0) | cnn s3 | diffusion mean[2] | +2.5 [-9.0, +14.0] | 0.670 | True |
| CNN[v2-balaugfull] gap - diffusion[selected] gap (no_bias n740 d0) | cnn s0 | diffusion mean[2] | +1.2 [-9.9, +12.2] | 0.827 | True |
| CNN[v2-balaugfull] gap - diffusion[selected] gap (no_bias n740 d0) | cnn s1 | diffusion mean[2] | -1.1 [-7.0, +4.8] | 0.734 | True |
| CNN[v1] DiD - diffusion[selected] DiD (near_bias full d0, control full) | cnn s1 | diffusion mean[3] | -1.5 [-4.8, +1.7] | 0.376 | True |
| CNN[v2] DiD - diffusion[selected] DiD (near_bias full d0, control full) | cnn s0 | diffusion mean[3] | +3.5 [-2.4, +9.4] | 0.254 | True |
| CNN[v2] DiD - diffusion[selected] DiD (near_bias full d0, control full) | cnn s1 | diffusion mean[3] | +5.2 [-0.8, +11.2] | 0.087 | True |
| CNN[v2] DiD - diffusion[selected] DiD (near_bias full d0, control full) | cnn s2 | diffusion mean[3] | +17.7 [+12.0, +24.1] | 0.000 | True |
| CNN[v2] DiD - diffusion[selected] DiD (near_bias full d0, control full) | cnn s3 | diffusion mean[3] | -4.4 [-10.1, +1.2] | 0.128 | True |
| CNN[v2] DiD - diffusion[selected] DiD (near_bias full d0, control full) | cnn s4 | diffusion mean[3] | +11.8 [+6.9, +17.1] | 0.000 | True |
| CNN[v2] DiD - diffusion[selected] DiD (near_bias full d0, control full) | cnn s5 | diffusion mean[3] | +10.1 [+4.7, +15.8] | 0.000 | True |
| CNN[v2-balanced] DiD - diffusion[selected] DiD (near_bias full d0, control full) | cnn s0 | diffusion mean[3] | -6.2 [-11.1, -1.4] | 0.006 | True |
| CNN[v2-balanced] DiD - diffusion[selected] DiD (near_bias full d0, control full) | cnn s1 | diffusion mean[3] | -6.8 [-12.8, -0.8] | 0.025 | True |

## Files used
- outputs/kaggle/account-a/chain-r095-d12/outputs/eval_near_bias_r0.95_d1_seed0/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-a/chain-r095-d12/outputs/eval_near_bias_r0.95_d2_seed0/selected_step12910/near_bias_test_predictions.csv
- outputs/kaggle/account-a/chain-r095-d12/outputs/eval_near_bias_r0.95_d2_seed0/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-a/chain-r095-d12/outputs/eval_no_bias_n740_d1_seed0/selected_step13007/no_bias_test_predictions.csv
- outputs/kaggle/account-a/chain-r095-d12/outputs/eval_no_bias_n740_d1_seed0/step20000/no_bias_test_predictions.csv
- outputs/kaggle/account-a/chain-r095-d12/outputs/eval_no_bias_n740_d2_seed0/selected_step12725/no_bias_test_predictions.csv
- outputs/kaggle/account-a/chain-r095-d12/outputs/eval_no_bias_n740_d2_seed0/step20000/no_bias_test_predictions.csv
- outputs/kaggle/account-a/cnn-near-bias-s1/outputs/cnn_near_bias/near_bias_cnn_test_predictions.csv
- outputs/kaggle/account-a/cnn-near-r095-d0-s01/outputs/cnn_near_bias_r095_d0/seed0/predictions.csv
- outputs/kaggle/account-a/cnn-near-r095-d0-s01/outputs/cnn_near_bias_r095_d0/seed1/predictions.csv
- outputs/kaggle/account-a/cnn-near-r095-d0-s2/outputs/cnn_near_bias_r095_d0/seed2/predictions.csv
- outputs/kaggle/account-a/cnn-no-bias-s1/outputs/cnn_no_bias/no_bias_cnn_test_predictions.csv
- outputs/kaggle/account-a/cnn2-far-bias-full-s01/outputs/cnn_far_bias_v2_full/seed0/predictions.csv
- outputs/kaggle/account-a/cnn2-far-bias-full-s01/outputs/cnn_far_bias_v2_full/seed1/predictions.csv
- outputs/kaggle/account-a/cnn2-far-bias-full-s01-balanced/outputs/cnn_far_bias_v2balanced_full/seed0/predictions.csv
- outputs/kaggle/account-a/cnn2-far-bias-full-s01-balanced/outputs/cnn_far_bias_v2balanced_full/seed1/predictions.csv
- outputs/kaggle/account-a/cnn2-far-bias-full-s23-balanced/outputs/cnn_far_bias_v2balanced_full/seed2/predictions.csv
- outputs/kaggle/account-a/cnn2-far-bias-full-s23-balanced/outputs/cnn_far_bias_v2balanced_full/seed3/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-full-s45/outputs/cnn_near_bias_v2_full/seed4/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-full-s45/outputs/cnn_near_bias_v2_full/seed5/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r080-s01-d1/outputs/cnn_near_bias_v2_r080_d1/seed0/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r080-s01-d1/outputs/cnn_near_bias_v2_r080_d1/seed1/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r080-s01-d1-balanced/outputs/cnn_near_bias_v2balanced_r080_d1/seed0/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r080-s01-d1-balanced/outputs/cnn_near_bias_v2balanced_r080_d1/seed1/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r080-s23/outputs/cnn_near_bias_v2_r080_d0/seed2/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r080-s23/outputs/cnn_near_bias_v2_r080_d0/seed3/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r080-s23-balanced/outputs/cnn_near_bias_v2balanced_r080_d0/seed2/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r080-s23-balanced/outputs/cnn_near_bias_v2balanced_r080_d0/seed3/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r095-s01-augdrop/outputs/cnn_near_bias_v2augdrop_r095_d0/seed0/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r095-s01-augdrop/outputs/cnn_near_bias_v2augdrop_r095_d0/seed1/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r095-s01-balaugfull/outputs/cnn_near_bias_v2balaugfull_r095_d0/seed0/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r095-s01-balaugfull/outputs/cnn_near_bias_v2balaugfull_r095_d0/seed1/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r095-s01-d2/outputs/cnn_near_bias_v2_r095_d2/seed0/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r095-s01-d2/outputs/cnn_near_bias_v2_r095_d2/seed1/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r095-s01-dropstab/outputs/cnn_near_bias_v2dropstab_r095_d0/seed0/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r095-s01-dropstab/outputs/cnn_near_bias_v2dropstab_r095_d0/seed1/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r095-s01-stabbn/outputs/cnn_near_bias_v2stabbn_r095_d0/seed0/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r095-s01-stabbn/outputs/cnn_near_bias_v2stabbn_r095_d0/seed1/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r095-s23-augdrop/outputs/cnn_near_bias_v2augdrop_r095_d0/seed2/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r095-s23-augdrop/outputs/cnn_near_bias_v2augdrop_r095_d0/seed3/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r095-s23-augstab/outputs/cnn_near_bias_v2augstab_r095_d0/seed2/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r095-s23-augstab/outputs/cnn_near_bias_v2augstab_r095_d0/seed3/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r095-s23-balanced/outputs/cnn_near_bias_v2balanced_r095_d0/seed2/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r095-s23-balanced/outputs/cnn_near_bias_v2balanced_r095_d0/seed3/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r095-s23-balaugdrop/outputs/cnn_near_bias_v2balaugdrop_r095_d0/seed2/predictions.csv
- outputs/kaggle/account-a/cnn2-near-bias-r095-s23-balaugdrop/outputs/cnn_near_bias_v2balaugdrop_r095_d0/seed3/predictions.csv
- outputs/kaggle/account-a/cnn2-near-full-s01/outputs/cnn_near_bias_v2_full/seed0/predictions.csv
- outputs/kaggle/account-a/cnn2-near-full-s01/outputs/cnn_near_bias_v2_full/seed1/predictions.csv
- outputs/kaggle/account-a/cnn2-near-r080-d0-s01/outputs/cnn_near_bias_v2_r080_d0/seed0/predictions.csv
- outputs/kaggle/account-a/cnn2-near-r080-d0-s01/outputs/cnn_near_bias_v2_r080_d0/seed1/predictions.csv
- outputs/kaggle/account-a/cnn2-near-r095-d0-s01/outputs/cnn_near_bias_v2_r095_d0/seed0/predictions.csv
- outputs/kaggle/account-a/cnn2-near-r095-d0-s01/outputs/cnn_near_bias_v2_r095_d0/seed1/predictions.csv
- outputs/kaggle/account-a/cnn2-near-r095-d0-s23/outputs/cnn_near_bias_v2_r095_d0/seed2/predictions.csv
- outputs/kaggle/account-a/cnn2-near-r095-d0-s23/outputs/cnn_near_bias_v2_r095_d0/seed3/predictions.csv
- outputs/kaggle/account-a/cnn2-no-bias-full-s23/outputs/cnn_no_bias_v2_full/seed2/predictions.csv
- outputs/kaggle/account-a/cnn2-no-bias-full-s23/outputs/cnn_no_bias_v2_full/seed3/predictions.csv
- outputs/kaggle/account-a/cnn2-no-bias-n740-s01-balanced/outputs/cnn_no_bias_v2balanced_n740_d0/seed0/predictions.csv
- outputs/kaggle/account-a/cnn2-no-bias-n740-s01-balanced/outputs/cnn_no_bias_v2balanced_n740_d0/seed1/predictions.csv
- outputs/kaggle/account-a/cnn2-no-bias-n740-s01-balaugfull/outputs/cnn_no_bias_v2balaugfull_n740_d0/seed0/predictions.csv
- outputs/kaggle/account-a/cnn2-no-bias-n740-s01-balaugfull/outputs/cnn_no_bias_v2balaugfull_n740_d0/seed1/predictions.csv
- outputs/kaggle/account-a/cnn2-no-bias-n740-s23-balanced/outputs/cnn_no_bias_v2balanced_n740_d0/seed2/predictions.csv
- outputs/kaggle/account-a/cnn2-no-bias-n740-s23-balanced/outputs/cnn_no_bias_v2balanced_n740_d0/seed3/predictions.csv
- outputs/kaggle/account-a/cnn2-no-bias-n740-s23-balaugdrop/outputs/cnn_no_bias_v2balaugdrop_n740_d0/seed2/predictions.csv
- outputs/kaggle/account-a/cnn2-no-bias-n740-s23-balaugdrop/outputs/cnn_no_bias_v2balaugdrop_n740_d0/seed3/predictions.csv
- outputs/kaggle/account-a/cnn2allbn-near-r095-d0-s01/outputs/cnn_near_bias_v2allbn_r095_d0/seed0/predictions.csv
- outputs/kaggle/account-a/cnn2allbn-near-r095-d0-s01/outputs/cnn_near_bias_v2allbn_r095_d0/seed1/predictions.csv
- outputs/kaggle/account-a/cnn2aug-near-r095-d0-s01/outputs/cnn_near_bias_v2aug_r095_d0/seed0/predictions.csv
- outputs/kaggle/account-a/cnn2aug-near-r095-d0-s01/outputs/cnn_near_bias_v2aug_r095_d0/seed1/predictions.csv
- outputs/kaggle/account-a/cnn2stab-near-r095-d0-s01/outputs/cnn_near_bias_v2stab_r095_d0/seed0/predictions.csv
- outputs/kaggle/account-a/cnn2stab-near-r095-d0-s01/outputs/cnn_near_bias_v2stab_r095_d0/seed1/predictions.csv
- outputs/kaggle/account-a/diff-bal-r080-d0/outputs/eval_near_bias_r0.80_d0_seed0_bal/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-a/diff-bal-r080-d0/outputs/eval_near_bias_r0.80_d0_seed1_bal/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-a/diff-full-bal-4dec/outputs/eval_far_bias_full_d0_seed0_bal/selected_step13521/far_bias_test_predictions.csv
- outputs/kaggle/account-a/diff-full-bal-4dec/outputs/eval_far_bias_full_d0_seed0_bal/step20000/far_bias_test_predictions.csv
- outputs/kaggle/account-a/diff-full-bal-4dec/outputs/eval_far_bias_full_d0_seed1_bal/step20000/far_bias_test_predictions.csv
- outputs/kaggle/account-a/diff-full-bal-4dec/outputs/eval_near_bias_full_d0_seed0_bal/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-a/diff-full-bal-4dec/outputs/eval_near_bias_full_d0_seed1_bal/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-a/diff-nbbal-4dec/outputs/eval_no_bias_full_d0_seed0_bal/selected_step13006/no_bias_test_predictions.csv
- outputs/kaggle/account-a/diff-nbbal-4dec/outputs/eval_no_bias_full_d0_seed0_bal/step20000/no_bias_test_predictions.csv
- outputs/kaggle/account-a/diff-nbbal-4dec/outputs/eval_no_bias_full_d0_seed1_bal/step20000/no_bias_test_predictions.csv
- outputs/kaggle/account-a/diff-nbbal-4dec/outputs/eval_no_bias_n740_d0_seed2_bal/selected_step12945/no_bias_test_predictions.csv
- outputs/kaggle/account-a/diff-nbbal-4dec/outputs/eval_no_bias_n740_d0_seed2_bal/step20000/no_bias_test_predictions.csv
- outputs/kaggle/account-a/diff-nbbal-4dec/outputs/eval_no_bias_n740_d0_seed3_bal/step20000/no_bias_test_predictions.csv
- outputs/kaggle/account-a/diff-near-full-s23/outputs/eval_near_bias_full_d0_seed2/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-a/diff-near-full-s23/outputs/eval_near_bias_full_d0_seed3/selected_step13089/near_bias_test_predictions.csv
- outputs/kaggle/account-a/diff-near-full-s23/outputs/eval_near_bias_full_d0_seed3/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-a/diff-near-full-s45/outputs/eval_near_bias_full_d0_seed4/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-a/diff-near-full-s45/outputs/eval_near_bias_full_d0_seed5/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-a/diff-nobias-full-s45/outputs/eval_no_bias_full_d0_seed4/selected_step13113/no_bias_test_predictions.csv
- outputs/kaggle/account-a/diff-nobias-full-s45/outputs/eval_no_bias_full_d0_seed4/step20000/no_bias_test_predictions.csv
- outputs/kaggle/account-a/diff-nobias-full-s45/outputs/eval_no_bias_full_d0_seed5/step20000/no_bias_test_predictions.csv
- outputs/kaggle/account-a/eval-near-bias/outputs/eval_near_bias/near_bias_test_predictions.csv
- outputs/kaggle/account-a/eval-near-bias-s1/outputs/eval_near_bias/near_bias_test_predictions.csv
- outputs/kaggle/account-a/eval-near-r095/outputs/eval_near_bias/near_bias_test_predictions.csv
- outputs/kaggle/account-a/eval-near-r095-s1/outputs/eval_near_bias/near_bias_test_predictions.csv
- outputs/kaggle/account-a/evalx-near-full-s0/outputs/eval_near_bias/near_bias_test_predictions.csv
- outputs/kaggle/account-a/evalx-near-full-s1/outputs/eval_near_bias/near_bias_test_predictions.csv
- outputs/kaggle/account-a/evalx-near-r095-s0/outputs/eval_near_bias/near_bias_test_predictions.csv
- outputs/kaggle/account-b/chain-far-r080d12/outputs/eval_far_bias_full_d0_seed0/step20000/far_bias_test_predictions.csv
- outputs/kaggle/account-b/chain-far-r080d12/outputs/eval_near_bias_r0.80_d1_seed0/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-b/chain-far-r080d12/outputs/eval_near_bias_r0.80_d2_seed0/selected_step13274/near_bias_test_predictions.csv
- outputs/kaggle/account-b/chain-far-r080d12/outputs/eval_near_bias_r0.80_d2_seed0/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-b/chain-r080-aug/outputs/eval_near_bias_r0.80_d0_seed0/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-b/chain-r080-aug/outputs/eval_near_bias_r0.95_d0_seed0_auglight/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-b/chain-r080-aug/outputs/eval_no_bias_n740_d0_seed0_auglight/step20000/no_bias_test_predictions.csv
- outputs/kaggle/account-b/chain-r080-aug/outputs/eval_no_bias_n800_d0_seed0/step20000/no_bias_test_predictions.csv
- outputs/kaggle/account-b/chain-seed1-far-r080/outputs/eval_far_bias_full_d0_seed1/step20000/far_bias_test_predictions.csv
- outputs/kaggle/account-b/chain-seed1-far-r080/outputs/eval_near_bias_r0.80_d1_seed1/selected_step13292/near_bias_test_predictions.csv
- outputs/kaggle/account-b/chain-seed1-far-r080/outputs/eval_near_bias_r0.80_d1_seed1/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-b/cnn2-far-bias-full-s23/outputs/cnn_far_bias_v2_full/seed2/predictions.csv
- outputs/kaggle/account-b/cnn2-far-bias-full-s23/outputs/cnn_far_bias_v2_full/seed3/predictions.csv
- outputs/kaggle/account-b/cnn2-far-bias-full-s45/outputs/cnn_far_bias_v2_full/seed4/predictions.csv
- outputs/kaggle/account-b/cnn2-far-bias-full-s45/outputs/cnn_far_bias_v2_full/seed5/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-full-s01-balanced/outputs/cnn_near_bias_v2balanced_full/seed0/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-full-s01-balanced/outputs/cnn_near_bias_v2balanced_full/seed1/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-full-s23/outputs/cnn_near_bias_v2_full/seed2/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-full-s23/outputs/cnn_near_bias_v2_full/seed3/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-full-s23-balanced/outputs/cnn_near_bias_v2balanced_full/seed2/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-full-s23-balanced/outputs/cnn_near_bias_v2balanced_full/seed3/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-r080-s01-balanced/outputs/cnn_near_bias_v2balanced_r080_d0/seed0/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-r080-s01-balanced/outputs/cnn_near_bias_v2balanced_r080_d0/seed1/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-r080-s01-d2/outputs/cnn_near_bias_v2_r080_d2/seed0/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-r080-s01-d2/outputs/cnn_near_bias_v2_r080_d2/seed1/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-r080-s01-d2-balanced/outputs/cnn_near_bias_v2balanced_r080_d2/seed0/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-r080-s01-d2-balanced/outputs/cnn_near_bias_v2balanced_r080_d2/seed1/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-r095-s01-augstab/outputs/cnn_near_bias_v2augstab_r095_d0/seed0/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-r095-s01-augstab/outputs/cnn_near_bias_v2augstab_r095_d0/seed1/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-r095-s01-balanced/outputs/cnn_near_bias_v2balanced_r095_d0/seed0/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-r095-s01-balanced/outputs/cnn_near_bias_v2balanced_r095_d0/seed1/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-r095-s01-balaugdrop/outputs/cnn_near_bias_v2balaugdrop_r095_d0/seed0/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-r095-s01-balaugdrop/outputs/cnn_near_bias_v2balaugdrop_r095_d0/seed1/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-r095-s01-d1/outputs/cnn_near_bias_v2_r095_d1/seed0/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-r095-s01-d1/outputs/cnn_near_bias_v2_r095_d1/seed1/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-r095-s01-d1-balanced/outputs/cnn_near_bias_v2balanced_r095_d1/seed0/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-r095-s01-d1-balanced/outputs/cnn_near_bias_v2balanced_r095_d1/seed1/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-r095-s01-d2-balanced/outputs/cnn_near_bias_v2balanced_r095_d2/seed0/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-r095-s01-d2-balanced/outputs/cnn_near_bias_v2balanced_r095_d2/seed1/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-r095-s23-stabbn/outputs/cnn_near_bias_v2stabbn_r095_d0/seed2/predictions.csv
- outputs/kaggle/account-b/cnn2-near-bias-r095-s23-stabbn/outputs/cnn_near_bias_v2stabbn_r095_d0/seed3/predictions.csv
- outputs/kaggle/account-b/cnn2-no-bias-full-s01-balanced/outputs/cnn_no_bias_v2balanced_full/seed0/predictions.csv
- outputs/kaggle/account-b/cnn2-no-bias-full-s01-balanced/outputs/cnn_no_bias_v2balanced_full/seed1/predictions.csv
- outputs/kaggle/account-b/cnn2-no-bias-full-s45/outputs/cnn_no_bias_v2_full/seed4/predictions.csv
- outputs/kaggle/account-b/cnn2-no-bias-full-s45/outputs/cnn_no_bias_v2_full/seed5/predictions.csv
- outputs/kaggle/account-b/cnn2-no-bias-n740-s01-balaugdrop/outputs/cnn_no_bias_v2balaugdrop_n740_d0/seed0/predictions.csv
- outputs/kaggle/account-b/cnn2-no-bias-n740-s01-balaugdrop/outputs/cnn_no_bias_v2balaugdrop_n740_d0/seed1/predictions.csv
- outputs/kaggle/account-b/cnn2-nobias-full-s01/outputs/cnn_no_bias_v2_full/seed0/predictions.csv
- outputs/kaggle/account-b/cnn2-nobias-full-s01/outputs/cnn_no_bias_v2_full/seed1/predictions.csv
- outputs/kaggle/account-b/cnn2-nobias-n740-d0-s01/outputs/cnn_no_bias_v2_n740_d0/seed0/predictions.csv
- outputs/kaggle/account-b/cnn2-nobias-n740-d0-s01/outputs/cnn_no_bias_v2_n740_d0/seed1/predictions.csv
- outputs/kaggle/account-b/cnn2-nobias-n740-d0-s23/outputs/cnn_no_bias_v2_n740_d0/seed2/predictions.csv
- outputs/kaggle/account-b/cnn2-nobias-n740-d0-s23/outputs/cnn_no_bias_v2_n740_d0/seed3/predictions.csv
- outputs/kaggle/account-b/cnn2all-near-r095-d0-s01/outputs/cnn_near_bias_v2all_r095_d0/seed0/predictions.csv
- outputs/kaggle/account-b/cnn2all-near-r095-d0-s01/outputs/cnn_near_bias_v2all_r095_d0/seed1/predictions.csv
- outputs/kaggle/account-b/cnn2all-near-r095-d0-s23/outputs/cnn_near_bias_v2all_r095_d0/seed2/predictions.csv
- outputs/kaggle/account-b/cnn2all-near-r095-d0-s23/outputs/cnn_near_bias_v2all_r095_d0/seed3/predictions.csv
- outputs/kaggle/account-b/cnn2all-nobias-n740-d0-s01/outputs/cnn_no_bias_v2all_n740_d0/seed0/predictions.csv
- outputs/kaggle/account-b/cnn2all-nobias-n740-d0-s01/outputs/cnn_no_bias_v2all_n740_d0/seed1/predictions.csv
- outputs/kaggle/account-b/cnn2allbn-near-r095-d0-s23/outputs/cnn_near_bias_v2allbn_r095_d0/seed2/predictions.csv
- outputs/kaggle/account-b/cnn2allbn-near-r095-d0-s23/outputs/cnn_near_bias_v2allbn_r095_d0/seed3/predictions.csv
- outputs/kaggle/account-b/cnn2dropout-near-r095-d0-s01/outputs/cnn_near_bias_v2dropout_r095_d0/seed0/predictions.csv
- outputs/kaggle/account-b/cnn2dropout-near-r095-d0-s01/outputs/cnn_near_bias_v2dropout_r095_d0/seed1/predictions.csv
- outputs/kaggle/account-b/diff-bal-r095-d0/outputs/eval_near_bias_r0.95_d0_seed0_bal/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-bal-r095-d0/outputs/eval_near_bias_r0.95_d0_seed1_bal/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-bal-r095-d0/outputs/eval_near_bias_r0.95_d0_seed2_bal/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-bal-r095-d0/outputs/eval_near_bias_r0.95_d0_seed3_bal/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-bal-r095-d12/outputs/eval_near_bias_r0.95_d1_seed0_bal/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-bal-r095-d12/outputs/eval_near_bias_r0.95_d1_seed1_bal/selected_step13317/near_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-bal-r095-d12/outputs/eval_near_bias_r0.95_d1_seed1_bal/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-bal-r095-d12/outputs/eval_near_bias_r0.95_d2_seed0_bal/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-bal-r095-d12/outputs/eval_near_bias_r0.95_d2_seed1_bal/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-far-full-s23/outputs/eval_far_bias_full_d0_seed2/selected_step12887/far_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-far-full-s23/outputs/eval_far_bias_full_d0_seed2/step20000/far_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-far-full-s23/outputs/eval_far_bias_full_d0_seed3/selected_step12949/far_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-far-full-s23/outputs/eval_far_bias_full_d0_seed3/step20000/far_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-far-full-s45/outputs/eval_far_bias_full_d0_seed4/selected_step13426/far_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-far-full-s45/outputs/eval_far_bias_full_d0_seed4/step20000/far_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-far-full-s45/outputs/eval_far_bias_full_d0_seed5/step20000/far_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-nobias-full-s23/outputs/eval_no_bias_full_d0_seed2/selected_step12855/no_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-nobias-full-s23/outputs/eval_no_bias_full_d0_seed2/step20000/no_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-nobias-full-s23/outputs/eval_no_bias_full_d0_seed3/selected_step12909/no_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-nobias-full-s23/outputs/eval_no_bias_full_d0_seed3/step20000/no_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-plain23-balnb/outputs/eval_near_bias_r0.95_d0_seed2/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-plain23-balnb/outputs/eval_near_bias_r0.95_d0_seed3/selected_step13397/near_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-plain23-balnb/outputs/eval_near_bias_r0.95_d0_seed3/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-plain23-balnb/outputs/eval_no_bias_n740_d0_seed0_bal/step20000/no_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-plain23-balnb/outputs/eval_no_bias_n740_d0_seed1_bal/step20000/no_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-r080bal-4dec/outputs/eval_near_bias_r0.80_d0_seed2_bal/selected_step13051/near_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-r080bal-4dec/outputs/eval_near_bias_r0.80_d0_seed2_bal/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-r080bal-4dec/outputs/eval_near_bias_r0.80_d0_seed3_bal/selected_step13148/near_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-r080bal-4dec/outputs/eval_near_bias_r0.80_d0_seed3_bal/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-r080bal-4dec/outputs/eval_near_bias_r0.80_d1_seed0_bal/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-b/diff-r080bal-4dec/outputs/eval_near_bias_r0.80_d2_seed0_bal/step20000/near_bias_test_predictions.csv
- outputs/kaggle/account-b/eval-no-bias/outputs/eval_no_bias/no_bias_test_predictions.csv
- outputs/kaggle/account-b/eval-no-bias-s1/outputs/eval_no_bias/no_bias_test_predictions.csv
- outputs/kaggle/account-b/evalx-nobias-full-s0/outputs/eval_no_bias/no_bias_test_predictions.csv
- outputs/kaggle/account-b/evalx-nobias-full-s1/outputs/eval_no_bias/no_bias_test_predictions.csv
- outputs/kaggle/account-b/evalx-nobias-n740-s1/outputs/eval_no_bias/no_bias_test_predictions.csv
