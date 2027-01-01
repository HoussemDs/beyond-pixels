# XAI confound check and report (17 Nov, CPU)

R = causal reliance (score own minus score of the paired no_bias image), E = total exact bias energy of the subject. Partial Spearman = metric vs R controlling for E (rank residuals), 95% subject bootstrap, Holm over the 3 primary metrics per run (declared 17 Nov after a first 2-seed look, so post hoc). Secondary metrics: no claim.

## R vs E and R by group

| run | n | Spearman(R,E) | R aligned | R conflicting |
|---|---|---|---|---|
| cnn_cnn_full_s0 | 135 | 0.59 | 0.9687 | 1.177 |
| cnn_cnn_full_s1 | 135 | 0.37 | 0.758 | 0.8609 |
| cnn_cnn_r095_d0_s0 | 135 | 0.25 | 6.817 | 7.692 |
| cnn_cnn_r095_d0_s1 | 135 | 0.15 | 5.65 | 6.665 |
| diffusion_diff_full_s0 | 248 | 0.88 | 0.0002127 | 0.0004045 |
| diffusion_diff_full_s1 | 248 | 0.87 | 0.0002135 | 0.0004488 |
| diffusion_diff_r095_d0_s0 | 248 | 0.86 | 0.0008107 | 0.001283 |
| diffusion_diff_r095_d0_s1 | 248 | 0.86 | 0.0007986 | 0.001236 |

## Partial Spearman of the primary metrics (given E)

| run | metric | raw rho | partial rho [95% CI] | p (Holm) |
|---|---|---|---|---|
| cnn_cnn_full_s0 | ig|auroc_0.25 | 0.43 | 0.37 [0.20, 0.52] | 0.003 |
| cnn_cnn_full_s0 | ig|mass_0.25 | 0.38 | 0.29 [0.12, 0.44] | 0.003 |
| cnn_cnn_full_s0 | ig|signedmass_0.25 | 0.54 | 0.34 [0.16, 0.51] | 0.003 |
| cnn_cnn_full_s1 | ig|auroc_0.25 | 0.58 | 0.56 [0.42, 0.69] | 0.003 |
| cnn_cnn_full_s1 | ig|mass_0.25 | 0.54 | 0.51 [0.38, 0.64] | 0.003 |
| cnn_cnn_full_s1 | ig|signedmass_0.25 | 0.47 | 0.46 [0.31, 0.59] | 0.003 |
| cnn_cnn_r095_d0_s0 | ig|auroc_0.25 | 0.20 | 0.07 [-0.11, 0.24] | 0.418 |
| cnn_cnn_r095_d0_s0 | ig|mass_0.25 | 0.29 | 0.24 [0.07, 0.40] | 0.012 |
| cnn_cnn_r095_d0_s0 | ig|signedmass_0.25 | 0.55 | 0.52 [0.37, 0.66] | 0.003 |
| cnn_cnn_r095_d0_s1 | ig|auroc_0.25 | 0.30 | 0.26 [0.08, 0.41] | 0.003 |
| cnn_cnn_r095_d0_s1 | ig|mass_0.25 | 0.38 | 0.36 [0.18, 0.51] | 0.003 |
| cnn_cnn_r095_d0_s1 | ig|signedmass_0.25 | 0.64 | 0.63 [0.52, 0.72] | 0.003 |
| diffusion_diff_full_s0 | native|auroc_0.25 | 0.54 | 0.32 [0.19, 0.43] | 0.003 |
| diffusion_diff_full_s0 | native|mass_0.25 | 0.89 | 0.50 [0.36, 0.62] | 0.003 |
| diffusion_diff_full_s0 | native|signedmass_0.25 | 0.90 | 0.62 [0.38, 0.76] | 0.003 |
| diffusion_diff_full_s1 | native|auroc_0.25 | 0.40 | 0.17 [0.04, 0.30] | 0.004 |
| diffusion_diff_full_s1 | native|mass_0.25 | 0.86 | 0.39 [0.22, 0.53] | 0.003 |
| diffusion_diff_full_s1 | native|signedmass_0.25 | 0.86 | 0.51 [0.24, 0.68] | 0.004 |
| diffusion_diff_r095_d0_s0 | native|auroc_0.25 | 0.58 | 0.48 [0.37, 0.56] | 0.003 |
| diffusion_diff_r095_d0_s0 | native|mass_0.25 | 0.92 | 0.67 [0.57, 0.76] | 0.003 |
| diffusion_diff_r095_d0_s0 | native|signedmass_0.25 | 0.94 | 0.74 [0.56, 0.85] | 0.003 |
| diffusion_diff_r095_d0_s1 | native|auroc_0.25 | 0.66 | 0.57 [0.49, 0.65] | 0.003 |
| diffusion_diff_r095_d0_s1 | native|mass_0.25 | 0.91 | 0.65 [0.52, 0.73] | 0.003 |
| diffusion_diff_r095_d0_s1 | native|signedmass_0.25 | 0.93 | 0.71 [0.53, 0.83] | 0.003 |

## Like-for-like: diffusion restricted to the subjects the CNN maps cover (same tag, same seed)

| cell, seed | n | diffusion native signed mass partial rho | CNN IG signed mass partial rho |
|---|---|---|---|
| cnn_full_s0 | 135 | 0.42 [-0.03, 0.67] | 0.34 [0.17, 0.50] |
| cnn_full_s1 | 135 | 0.27 [-0.15, 0.58] | 0.46 [0.30, 0.59] |
| cnn_r095_d0_s0 | 135 | 0.62 [0.25, 0.81] | 0.52 [0.38, 0.65] |
| cnn_r095_d0_s1 | 135 | 0.61 [0.24, 0.80] | 0.63 [0.52, 0.72] |
