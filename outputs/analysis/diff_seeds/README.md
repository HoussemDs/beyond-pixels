# Diffusion seeds 2 and 3 (PRO diff-far-full-s23, EDU diff-near-full-s23), 22 Nov
Script scripts/diff_seeds_analysis.py (local CPU, prediction CSVs only; B=5000, seed 20221122; local descriptive two-level bootstrap, not the Kaggle kernel). Convention: final EMA step 20000, noise seed 0, test split, own images.
Files: per_run.csv (gap/acc/flip per run, both families), diffusion_extras.csv (noise-mean gap, selected-step gap, twin gap, train minutes, loss), pooled.csv (mean, SD, t interval over seeds, subject-only and two-level intervals), cnn_minus_diffusion.csv, old_vs_new.csv, agreement_near.csv, agreement_far.csv.

| cell | family | seeds | mean gap | seed SD | range | subject-only 95% | two-level 95% (local) |
|---|---|---|---|---|---|---|---|
| near full | diffusion | 4 | +7.6 | 0.8 | +6.7 to +8.3 | +0.4 to +15.0 | +0.3 to +15.2 |
| near full | CNN v2 | 6 | +12.1 | 8.0 | -0.3 to +22.6 | +5.4 to +19.4 | +3.5 to +21.5 |
| far full | diffusion | 4 | +24.1 | 0.9 | +23.3 to +25.3 | +16.2 to +32.2 | +16.1 to +32.3 |
| far full | CNN v2 | 4 | +17.5 | 9.8 | +5.3 to +29.1 | +10.7 to +25.0 | +6.8 to +29.1 |

CNN minus diffusion: near +4.5 (subject-only +1.7 to +7.7; two-level -2.3 to +11.7; Welch over seeds -3.9 to +12.9, p 0.23); far -6.6 (subject-only -10.5 to -3.1; two-level -16.4 to +3.0; Welch -22.1 to +8.9, p 0.27).
