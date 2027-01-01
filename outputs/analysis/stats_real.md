# Cross-cell statistics on real data (17 Nov, CPU, descriptive: 3 cells)

Cells: near_bias phi 0.43 (full), 0.80, 0.95, draw 0. Diffusion = final EMA step 20000 (one rule for all three cells; the matched-val selected checkpoint exists only for r0.95 d0); CNN = v2 base. Seeds averaged within subject; subject = resampling unit.

## Per-cell gaps (aligned minus conflicting, points)

| cell | diffusion (n seeds) | CNN v2 base (n seeds) | CNN minus diffusion |
|---|---|---|---|
| full (phi 0.43) | +8.3 (2) | +9.0 (2) | +0.7 |
| r0.80 (phi 0.8) | +21.4 (1) | +49.1 (2) | +27.7 |
| r0.95 (phi 0.95) | +25.6 (2) | +89.1 (4) | +63.5 |

## Dose-response (logistic slope of correctness on phi among conflicting subjects; more negative = faster penalty growth)

Slopes per unit phi: diffusion -1.23, CNN -5.72; difference (diffusion minus CNN) +4.49 [+3.70, +5.34] (subject-cluster bootstrap, 1000 resamples). A positive difference means the diffusion penalty grows more slowly than the CNN's.

## GEE (linear probability, subject-clustered SEs): correct ~ conflict * diffusion * correlation

| index | coef | se | p | p_holm_over_interactions |
|---|---|---|---|---|
| Intercept | 0.7812 | 0.0282 | 0.0 | nan |
| conflict | 0.5662 | 0.0623 | 0.0 | nan |
| diffusion | 0.0577 | 0.0156 | 0.0002 | nan |
| conflict:diffusion | -0.5059 | 0.0447 | 0.0 | 0.0 |
| correlation | 0.2351 | 0.0302 | 0.0 | nan |
| conflict:correlation | -1.4544 | 0.0668 | 0.0 | nan |
| diffusion:correlation | -0.1309 | 0.0257 | 0.0 | nan |
| conflict:diffusion:correlation | 1.1179 | 0.0781 | 0.0 | 0.0 |

Key term (the plan's family by correlation): `conflict:diffusion:correlation`. Negative conflict coefficient = lower accuracy on conflicting subjects; the diffusion interaction says how much of that penalty diffusion avoids.

## Mixed model with random intercept per cell (3 cells: descriptive only)

                                 Coef. Std.Err.        z  P>|z|  [0.025  0.975]
Intercept                        0.781    0.048   16.252  0.000   0.687   0.875
conflict                         0.566    0.059    9.542  0.000   0.450   0.683
diffusion                        0.058    0.044    1.316  0.188  -0.028   0.144
conflict:diffusion              -0.506    0.084   -6.028  0.000  -0.670  -0.341
correlation                      0.235    0.063    3.711  0.000   0.111   0.359
conflict:correlation            -1.454    0.078  -18.597  0.000  -1.608  -1.301
diffusion:correlation           -0.131    0.058   -2.266  0.023  -0.244  -0.018
conflict:diffusion:correlation   1.118    0.111   10.107  0.000   0.901   1.335
Group Var                        0.000    0.002                                

## Bayesian twin on the per-cell paired difference (diffusion minus CNN), 3 cells, df 2: very wide, descriptive

| prior_sd | diff_hat | se | se_t_widened | df | post_mean | post_sd | p_diffusion_smaller | p_rope | tost_p | n_diffusion | n_cnn |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.1 | -0.3064 | 0.182 | 0.3995 | 2 | -0.0181 | 0.097 | 0.5739 | 0.1606 | 0.8719 | 3 | 3 |

Sensitivity over prior scales:

| prior_sd | diff_hat | se | se_t_widened | df | post_mean | post_sd | p_diffusion_smaller | p_rope | tost_p | n_diffusion | n_cnn |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.05 | -0.3064 | 0.182 | 0.3995 | 2 | -0.0047 | 0.0496 | 0.5379 | 0.3118 | 0.8719 | 3 | 3 |
| 0.1 | -0.3064 | 0.182 | 0.3995 | 2 | -0.0181 | 0.097 | 0.5739 | 0.1606 | 0.8719 | 3 | 3 |
| 0.2 | -0.3064 | 0.182 | 0.3995 | 2 | -0.0614 | 0.1788 | 0.6343 | 0.084 | 0.8719 | 3 | 3 |
