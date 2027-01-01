# Deviations from the plan (append only; one row per deviation)

Columns: ID, date, planned, actual, reason, timing relative to outcome data, effect on interpretation.

| ID | Date | Planned | Actual | Reason | Timing | Effect on interpretation |
|---|---|---|---|---|---|---|
| D1 | 12 Nov | one fixed diffusion draw, one noise seed | 3 subsample draws and 3 noise seeds for evaluation | measure draw and noise variance | before seeing draw results | adds variance estimates |
| D2 | 14 Nov | strongest-arm rule for CNN baseline | WITHDRAWN 16 Nov: the arm `all` +9 did not replicate under the BN fix | BN statistics of EMA weights were stale | after seeing results | no regularised-CNN claim |
| D3 | 16 Nov | XAI as core (plan 6, 6b, 6c) | 15 Nov demotion to exploratory reverted | explanations are a core part of the plan | before XAI results | XAI stays core |
| D4 | 17 Nov | CNN 5 to 10 seeds, diffusion 2 to 3 | 2 to 4 seeds per cell | free GPU quota | before the remaining runs | wider intervals, "estimates, not tests" |
| D5 | 17 Nov | XAI metrics fixed before any look | primary XAI metrics (partial Spearman given E; AUROC, mass, signed mass) declared after a 2-seed look | bias size confounds reliance | AFTER first look at 2 seeds | results labelled post hoc |
| D6 | 17 Nov | Gate 1b criterion 1 pixel side passes | FAILS the declared rule (median error above half the effect, VAE keeps 67 percent of bias amplitude); extended to 36 subjects | measure the limitation | after seeing results | stated limitation, latent analyses carry caveat |
| D7 | 17 Nov | CPU phase v10 (amendment 17 Nov, CPU phase) | heavy CPU on Kaggle CPU kernels, some GPU used | quota | before the new numbers | adds post hoc controls, all declared first |
