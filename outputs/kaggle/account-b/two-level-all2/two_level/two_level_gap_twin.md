# Two-level bootstrap (runs and subjects), B = 5000

Gap in accuracy points (aligned minus conflicting), twin shift in SD of the twin margins. Point = mean over draws of mean over seeds. `subject-only` holds the trained runs fixed (the interval used elsewhere in the paper); `two-level` also resamples draws (diffusion) and seeds. Runs are resampled with replacement; with 1 to 5 runs per cell the run level is coarse. A cell with one run has no run-level variance, its two-level interval equals the subject-only one.

## Gap and twin shift by cell

| quantity | metric | point | subject-only 95% | two-level 95% | runs |
|---|---|---|---|---|---|
| cnn ctrl full | gap | -1.3 | -7.8 to +5.2 | -7.8 to +5.3 | cnn ctrl full: 2 |
| cnn ctrl n740 | gap | -1.7 | -8.2 to +5.1 | -8.2 to +5.2 | cnn ctrl n740: 4 |
| cnn far full all | gap | +17.5 | +10.5 to +24.7 | +6.6 to +29.2 | cnn far full all: 4 |
| cnn far full all | twin | +0.70 | +0.69 to +0.71 | +0.46 to +0.99 | cnn far full all: 4 |
| cnn near full all | gap | +12.1 | +5.3 to +19.3 | +3.0 to +21.4 | cnn near full all: 6 |
| cnn near full all | twin | +0.41 | +0.39 to +0.43 | +0.27 to +0.53 | cnn near full all: 6 |
| cnn near r0.80 all | gap | +49.4 | +41.8 to +57.1 | +37.8 to +61.1 | cnn near r0.80 all: 4 |
| cnn near r0.80 all | twin | +1.80 | +1.75 to +1.85 | +1.42 to +2.15 | cnn near r0.80 all: 4 |
| cnn near r0.95 all | gap | +89.2 | +85.7 to +92.3 | +80.7 to +95.9 | cnn near r0.95 all: 8 |
| cnn near r0.95 all | twin | +3.06 | +2.98 to +3.13 | +2.55 to +3.56 | cnn near r0.95 all: 8 |
| diffusion ctrl full | gap | -2.2 | -8.9 to +4.5 | -8.9 to +4.6 | diffusion ctrl full: 2 |
| diffusion ctrl n740 | gap | -2.9 | -9.4 to +3.6 | -9.5 to +3.7 | diffusion ctrl n740: 3 |
| diffusion ctrl n800 | gap | -1.5 | -8.3 to +5.2 | -8.3 to +5.2 | diffusion ctrl n800: 1 |
| diffusion far full all | gap | +23.9 | +16.1 to +32.3 | +16.0 to +32.3 | diffusion far full all: 2 |
| diffusion far full all | twin | +0.87 | +0.84 to +0.90 | +0.83 to +0.91 | diffusion far full all: 2 |
| diffusion near full all | gap | +8.3 | +0.9 to +15.7 | +0.9 to +15.8 | diffusion near full all: 2 |
| diffusion near full all | twin | +0.25 | +0.23 to +0.27 | +0.23 to +0.27 | diffusion near full all: 2 |
| diffusion near full d0 | gap | +8.3 | +0.9 to +15.7 | +0.9 to +15.8 | diffusion near full d0: 2 |
| diffusion near full d0 | twin | +0.25 | +0.23 to +0.27 | +0.23 to +0.27 | diffusion near full d0: 2 |
| diffusion near r0.80 all | gap | +19.0 | +11.4 to +27.0 | +11.1 to +27.3 | diffusion near r0.80 all: 5 |
| diffusion near r0.80 all | twin | +0.50 | +0.47 to +0.53 | +0.46 to +0.54 | diffusion near r0.80 all: 5 |
| diffusion near r0.80 d0 | gap | +18.7 | +11.2 to +26.6 | +10.2 to +28.0 | diffusion near r0.80 d0: 2 |
| diffusion near r0.80 d0 | twin | +0.51 | +0.48 to +0.55 | +0.46 to +0.57 | diffusion near r0.80 d0: 2 |
| diffusion near r0.95 all | gap | +24.8 | +16.9 to +33.1 | +16.8 to +33.0 | diffusion near r0.95 all: 4 |
| diffusion near r0.95 all | twin | +0.75 | +0.71 to +0.79 | +0.70 to +0.80 | diffusion near r0.95 all: 3 |
| diffusion near r0.95 d0 | gap | +25.6 | +17.7 to +33.8 | +17.5 to +33.9 | diffusion near r0.95 d0: 2 |
| diffusion near r0.95 d0 | twin | +0.77 | +0.73 to +0.82 | +0.73 to +0.82 | diffusion near r0.95 d0: 1 |

## Difference in differences (tab:did convention: biased run minus no-bias run of the same seed index)

| quantity | metric | point | subject-only 95% | two-level 95% | runs |
|---|---|---|---|---|---|
| diffusion near full DiD(full ctrl) | gap | +10.5 | +6.3 to +15.1 | +6.2 to +15.2 | diffusion near full DiD(full ctrl): 2 |
| diffusion near r0.80 DiD(full ctrl) | gap | +21.1 | +15.4 to +27.2 | +15.1 to +27.5 | diffusion near r0.80 DiD(full ctrl): 5 |
| diffusion near r0.95 DiD(full ctrl) | gap | +26.7 | +19.9 to +33.7 | +19.8 to +33.8 | diffusion near r0.95 DiD(full ctrl): 4 |
| diffusion far full DiD(full ctrl) | gap | +26.2 | +19.7 to +33.1 | +19.7 to +33.2 | diffusion far full DiD(full ctrl): 2 |
| diffusion near r0.95 d0 DiD(full ctrl) | gap | +27.8 | +20.9 to +34.9 | +20.8 to +34.9 | diffusion near r0.95 d0 DiD(full ctrl): 2 |
| diffusion near r0.80 d0 DiD(full ctrl) | gap | +20.9 | +15.2 to +27.0 | +14.4 to +28.3 | diffusion near r0.80 d0 DiD(full ctrl): 2 |
| diffusion near r0.95 DiD(n740 matched, same draw) | gap | +27.7 | +21.2 to +34.5 | +21.0 to +34.7 | diffusion near r0.95 DiD(n740 matched, same draw): 3 |
| cnn near full DiD(full ctrl) | gap | +10.2 | +6.7 to +14.1 | +5.5 to +15.5 | cnn near full DiD(full ctrl): 2 |
| cnn near r0.80 DiD(full ctrl) | gap | +50.4 | +42.4 to +58.6 | +38.2 to +62.7 | cnn near r0.80 DiD(full ctrl): 2 |
| cnn near r0.95 DiD(full ctrl) | gap | +91.1 | +84.4 to +98.0 | +81.1 to +100.4 | cnn near r0.95 DiD(full ctrl): 6 |
| cnn far full DiD(full ctrl) | gap | +18.5 | +14.1 to +23.2 | +3.5 to +35.8 | cnn far full DiD(full ctrl): 2 |
| cnn near r0.95 d0 DiD(full ctrl) | gap | +92.4 | +85.4 to +99.5 | +83.4 to +101.1 | cnn near r0.95 d0 DiD(full ctrl): 2 |
| cnn near r0.80 d0 DiD(full ctrl) | gap | +50.4 | +42.4 to +58.6 | +38.6 to +62.7 | cnn near r0.80 d0 DiD(full ctrl): 2 |
| cnn near r0.95 DiD(n740 matched, same draw) | gap | +90.7 | +83.7 to +97.7 | +80.0 to +100.5 | cnn near r0.95 DiD(n740 matched, same draw): 4 |

## CNN gap minus diffusion gap, with equivalence test

| quantity | metric | point | subject-only 95% | two-level 95% | runs | two-level 90% | TOST 3.3 | TOST 1.7 | decision (3.3) | decision, subject-only |
|---|---|---|---|---|---|---|---|---|---|---|
| full: CNN gap - diffusion gap (diffusion all draws) | gap | +3.9 | +1.0 to +6.9 | -3.1 to +10.6 | cnn near full all: 6; diffusion near full all: 2 | -1.9 to +9.5 | no | no | undecided | different |
| full: CNN gap - diffusion gap (diffusion draw 0) | gap | +3.9 | +1.0 to +6.9 | -3.2 to +10.6 | cnn near full all: 6; diffusion near full d0: 2 | -2.0 to +9.5 | no | no | undecided | different |
| r0.80: CNN gap - diffusion gap (diffusion all draws) | gap | +30.4 | +24.5 to +36.8 | +19.6 to +41.9 | cnn near r0.80 all: 4; diffusion near r0.80 all: 5 | +21.2 to +40.0 | no | no | different | different |
| r0.80: CNN gap - diffusion gap (diffusion draw 0) | gap | +30.7 | +24.8 to +37.0 | +19.5 to +42.5 | cnn near r0.80 all: 4; diffusion near r0.80 d0: 2 | +21.1 to +40.6 | no | no | different | different |
| r0.95: CNN gap - diffusion gap (diffusion all draws) | gap | +64.4 | +56.9 to +71.9 | +53.9 to +74.4 | cnn near r0.95 all: 8; diffusion near r0.95 all: 4 | +55.5 to +72.8 | no | no | different | different |
| r0.95: CNN gap - diffusion gap (diffusion draw 0) | gap | +63.6 | +56.0 to +71.0 | +53.0 to +73.8 | cnn near r0.95 all: 8; diffusion near r0.95 d0: 2 | +54.7 to +72.0 | no | no | different | different |
| far: CNN gap - diffusion gap (diffusion all draws) | gap | -6.5 | -10.3 to -2.9 | -15.7 to +2.6 | cnn far full all: 4; diffusion far full all: 2 | -14.2 to +1.4 | no | no | undecided | different |

## CNN DiD minus diffusion DiD

| quantity | metric | point | subject-only 95% | two-level 95% | runs |
|---|---|---|---|---|---|
| full: CNN DiD - diffusion DiD (diffusion all draws) | gap | -0.3 | -3.9 to +3.4 | -5.7 to +4.6 | cnn near full DiD(full ctrl): 2; diffusion near full DiD(full ctrl): 2 |
| full: CNN DiD - diffusion DiD (diffusion draw 0) | gap | -0.3 | -3.9 to +3.4 | -5.7 to +4.6 | cnn near full DiD(full ctrl): 2; diffusion near full DiD(full ctrl): 2 |
| r0.80: CNN DiD - diffusion DiD (diffusion all draws) | gap | +29.3 | +22.3 to +36.6 | +17.9 to +41.5 | cnn near r0.80 DiD(full ctrl): 2; diffusion near r0.80 DiD(full ctrl): 5 |
| r0.80: CNN DiD - diffusion DiD (diffusion draw 0) | gap | +29.5 | +22.4 to +36.8 | +17.5 to +42.0 | cnn near r0.80 DiD(full ctrl): 2; diffusion near r0.80 d0 DiD(full ctrl): 2 |
| r0.95: CNN DiD - diffusion DiD (diffusion all draws) | gap | +64.5 | +56.4 to +72.2 | +53.5 to +74.5 | cnn near r0.95 DiD(full ctrl): 6; diffusion near r0.95 DiD(full ctrl): 4 |
| r0.95: CNN DiD - diffusion DiD (diffusion draw 0) | gap | +63.3 | +55.2 to +71.2 | +52.3 to +73.5 | cnn near r0.95 DiD(full ctrl): 6; diffusion near r0.95 d0 DiD(full ctrl): 2 |
| far: CNN DiD - diffusion DiD (diffusion all draws) | gap | -7.7 | -13.0 to -2.9 | -24.6 to +8.7 | cnn far full DiD(full ctrl): 2; diffusion far full DiD(full ctrl): 2 |

## CNN twin shift minus diffusion twin shift (SD)

| quantity | metric | point | subject-only 95% | two-level 95% | runs |
|---|---|---|---|---|---|
| full: CNN twin shift - diffusion twin shift (diffusion all draws) | twin | +0.16 | +0.14 to +0.17 | +0.02 to +0.28 | cnn near full all: 6; diffusion near full all: 2 |
| full: CNN twin shift - diffusion twin shift (diffusion draw 0) | twin | +0.16 | +0.14 to +0.17 | +0.02 to +0.28 | cnn near full all: 6; diffusion near full d0: 2 |
| r0.80: CNN twin shift - diffusion twin shift (diffusion all draws) | twin | +1.30 | +1.25 to +1.35 | +0.92 to +1.65 | cnn near r0.80 all: 4; diffusion near r0.80 all: 5 |
| r0.80: CNN twin shift - diffusion twin shift (diffusion draw 0) | twin | +1.28 | +1.24 to +1.33 | +0.90 to +1.63 | cnn near r0.80 all: 4; diffusion near r0.80 d0: 2 |
| r0.95: CNN twin shift - diffusion twin shift (diffusion all draws) | twin | +2.30 | +2.25 to +2.36 | +1.80 to +2.81 | cnn near r0.95 all: 8; diffusion near r0.95 all: 3 |
| r0.95: CNN twin shift - diffusion twin shift (diffusion draw 0) | twin | +2.28 | +2.23 to +2.34 | +1.77 to +2.79 | cnn near r0.95 all: 8; diffusion near r0.95 d0: 1 |
| far: CNN twin shift - diffusion twin shift (diffusion all draws) | twin | -0.17 | -0.20 to -0.14 | -0.41 to +0.12 | cnn far full all: 4; diffusion far full all: 2 |

