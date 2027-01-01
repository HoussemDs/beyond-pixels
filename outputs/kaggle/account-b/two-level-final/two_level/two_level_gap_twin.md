# Two-level bootstrap (runs and subjects), B = 5000

Gap in accuracy points (aligned minus conflicting), twin shift in SD of the twin margins. Point = mean over draws of mean over seeds. `subject-only` holds the trained runs fixed (the interval used elsewhere in the paper); `two-level` also resamples draws (diffusion) and seeds. Runs are resampled with replacement; with 1 to 5 runs per cell the run level is coarse. A cell with one run has no run-level variance, its two-level interval equals the subject-only one.

## Gap and twin shift by cell

| quantity | metric | point | subject-only 95% | two-level 95% | runs |
|---|---|---|---|---|---|
| cnn ctrl full | gap | -1.1 | -7.6 to +5.6 | -7.6 to +5.6 | cnn ctrl full: 6 |
| cnn ctrl n740 | gap | -1.7 | -8.2 to +5.1 | -8.2 to +5.2 | cnn ctrl n740: 4 |
| cnn far full all | gap | +15.6 | +8.7 to +22.8 | +6.6 to +25.2 | cnn far full all: 6 |
| cnn far full all | twin | +0.67 | +0.66 to +0.68 | +0.51 to +0.87 | cnn far full all: 6 |
| cnn near full all | gap | +12.1 | +5.3 to +19.3 | +3.0 to +21.4 | cnn near full all: 6 |
| cnn near full all | twin | +0.41 | +0.39 to +0.43 | +0.27 to +0.53 | cnn near full all: 6 |
| cnn near r0.80 all | gap | +52.6 | +45.1 to +60.3 | +43.8 to +61.5 | cnn near r0.80 all: 8 |
| cnn near r0.80 all | twin | +1.68 | +1.63 to +1.73 | +1.53 to +1.88 | cnn near r0.80 all: 8 |
| cnn near r0.95 all | gap | +89.2 | +85.7 to +92.3 | +80.7 to +95.9 | cnn near r0.95 all: 8 |
| cnn near r0.95 all | twin | +3.06 | +2.98 to +3.13 | +2.55 to +3.56 | cnn near r0.95 all: 8 |
| diffusion ctrl full | gap | -2.4 | -8.9 to +4.2 | -8.9 to +4.3 | diffusion ctrl full: 4 |
| diffusion ctrl n740 | gap | -2.9 | -9.4 to +3.6 | -9.5 to +3.7 | diffusion ctrl n740: 3 |
| diffusion ctrl n800 | gap | -1.5 | -8.3 to +5.2 | -8.3 to +5.2 | diffusion ctrl n800: 1 |
| diffusion far full all | gap | +24.1 | +16.2 to +32.3 | +16.2 to +32.3 | diffusion far full all: 6 |
| diffusion far full all | twin | +0.90 | +0.87 to +0.92 | +0.86 to +0.94 | diffusion far full all: 6 |
| diffusion near full all | gap | +7.6 | +0.5 to +14.8 | +0.4 to +14.9 | diffusion near full all: 6 |
| diffusion near full all | twin | +0.25 | +0.23 to +0.27 | +0.22 to +0.27 | diffusion near full all: 6 |
| diffusion near full d0 | gap | +7.6 | +0.5 to +14.8 | +0.3 to +15.0 | diffusion near full d0: 6 |
| diffusion near full d0 | twin | +0.25 | +0.23 to +0.27 | +0.22 to +0.27 | diffusion near full d0: 6 |
| diffusion near r0.80 all | gap | +19.9 | +12.2 to +28.0 | +11.8 to +28.4 | diffusion near r0.80 all: 4 |
| diffusion near r0.80 all | twin | +0.51 | +0.48 to +0.54 | +0.47 to +0.56 | diffusion near r0.80 all: 4 |
| diffusion near r0.80 d0 | gap | +21.4 | +13.5 to +29.9 | +13.5 to +29.9 | diffusion near r0.80 d0: 1 |
| diffusion near r0.80 d0 | twin | +0.55 | +0.52 to +0.59 | +0.52 to +0.59 | diffusion near r0.80 d0: 1 |
| diffusion near r0.95 all | gap | +24.8 | +16.9 to +33.1 | +16.8 to +33.0 | diffusion near r0.95 all: 4 |
| diffusion near r0.95 all | twin | +0.75 | +0.71 to +0.79 | +0.70 to +0.80 | diffusion near r0.95 all: 3 |
| diffusion near r0.95 d0 | gap | +25.6 | +17.7 to +33.8 | +17.5 to +33.9 | diffusion near r0.95 d0: 2 |
| diffusion near r0.95 d0 | twin | +0.77 | +0.73 to +0.82 | +0.73 to +0.82 | diffusion near r0.95 d0: 1 |

## Difference in differences (tab:did convention: biased run minus no-bias run of the same seed index)

| quantity | metric | point | subject-only 95% | two-level 95% | runs |
|---|---|---|---|---|---|
| diffusion near full DiD(full ctrl) | gap | +10.0 | +6.3 to +14.2 | +6.1 to +14.3 | diffusion near full DiD(full ctrl): 4 |
| diffusion near r0.80 DiD(full ctrl) | gap | +21.8 | +15.9 to +28.2 | +15.6 to +28.4 | diffusion near r0.80 DiD(full ctrl): 4 |
| diffusion near r0.95 DiD(full ctrl) | gap | +26.7 | +19.9 to +33.7 | +19.8 to +33.8 | diffusion near r0.95 DiD(full ctrl): 4 |
| diffusion far full DiD(full ctrl) | gap | +26.5 | +20.0 to +33.2 | +19.9 to +33.3 | diffusion far full DiD(full ctrl): 4 |
| diffusion near r0.95 d0 DiD(full ctrl) | gap | +27.8 | +20.9 to +34.9 | +20.8 to +34.9 | diffusion near r0.95 d0 DiD(full ctrl): 2 |
| diffusion near r0.80 d0 DiD(full ctrl) | gap | +23.2 | +16.5 to +30.1 | +16.5 to +30.1 | diffusion near r0.80 d0 DiD(full ctrl): 1 |
| diffusion near r0.95 DiD(n740 matched, same draw) | gap | +27.7 | +21.2 to +34.5 | +21.0 to +34.7 | diffusion near r0.95 DiD(n740 matched, same draw): 3 |
| cnn near full DiD(full ctrl) | gap | +13.2 | +9.4 to +17.4 | +6.4 to +20.7 | cnn near full DiD(full ctrl): 6 |
| cnn near r0.80 DiD(full ctrl) | gap | +53.9 | +46.3 to +61.6 | +44.9 to +62.9 | cnn near r0.80 DiD(full ctrl): 8 |
| cnn near r0.95 DiD(full ctrl) | gap | +90.5 | +83.8 to +97.3 | +80.3 to +100.0 | cnn near r0.95 DiD(full ctrl): 8 |
| cnn far full DiD(full ctrl) | gap | +16.7 | +12.5 to +21.1 | +9.6 to +24.8 | cnn far full DiD(full ctrl): 6 |
| cnn near r0.95 d0 DiD(full ctrl) | gap | +90.4 | +83.3 to +97.3 | +80.2 to +100.1 | cnn near r0.95 d0 DiD(full ctrl): 4 |
| cnn near r0.80 d0 DiD(full ctrl) | gap | +50.7 | +43.0 to +58.3 | +39.1 to +62.1 | cnn near r0.80 d0 DiD(full ctrl): 4 |
| cnn near r0.95 DiD(n740 matched, same draw) | gap | +90.7 | +83.7 to +97.7 | +80.0 to +100.5 | cnn near r0.95 DiD(n740 matched, same draw): 4 |

## CNN gap minus diffusion gap, with equivalence test

| quantity | metric | point | subject-only 95% | two-level 95% | runs | two-level 90% | TOST 3.3 | TOST 1.7 | decision (3.3) | decision, subject-only |
|---|---|---|---|---|---|---|---|---|---|---|
| full: CNN gap - diffusion gap (diffusion all draws) | gap | +4.5 | +1.8 to +7.3 | -2.3 to +11.3 | cnn near full all: 6; diffusion near full all: 6 | -1.2 to +10.2 | no | no | undecided | different |
| full: CNN gap - diffusion gap (diffusion draw 0) | gap | +4.5 | +1.8 to +7.3 | -2.5 to +11.2 | cnn near full all: 6; diffusion near full d0: 6 | -1.3 to +10.2 | no | no | undecided | different |
| r0.80: CNN gap - diffusion gap (diffusion all draws) | gap | +32.7 | +26.5 to +39.3 | +24.5 to +41.2 | cnn near r0.80 all: 8; diffusion near r0.80 all: 4 | +25.8 to +39.8 | no | no | different | different |
| r0.80: CNN gap - diffusion gap (diffusion draw 0) | gap | +31.2 | +24.7 to +38.2 | +23.2 to +39.5 | cnn near r0.80 all: 8; diffusion near r0.80 d0: 1 | +24.4 to +38.1 | no | no | different | different |
| r0.95: CNN gap - diffusion gap (diffusion all draws) | gap | +64.4 | +56.9 to +71.9 | +53.9 to +74.4 | cnn near r0.95 all: 8; diffusion near r0.95 all: 4 | +55.5 to +72.8 | no | no | different | different |
| r0.95: CNN gap - diffusion gap (diffusion draw 0) | gap | +63.6 | +56.0 to +71.0 | +53.0 to +73.8 | cnn near r0.95 all: 8; diffusion near r0.95 d0: 2 | +54.7 to +72.0 | no | no | different | different |
| far: CNN gap - diffusion gap (diffusion all draws) | gap | -8.4 | -12.3 to -4.8 | -15.4 to -1.1 | cnn far full all: 6; diffusion far full all: 6 | -14.3 to -2.4 | no | no | different | different |

## CNN DiD minus diffusion DiD

| quantity | metric | point | subject-only 95% | two-level 95% | runs |
|---|---|---|---|---|---|
| full: CNN DiD - diffusion DiD (diffusion all draws) | gap | +3.2 | -0.2 to +6.6 | -3.5 to +10.3 | cnn near full DiD(full ctrl): 6; diffusion near full DiD(full ctrl): 4 |
| full: CNN DiD - diffusion DiD (diffusion draw 0) | gap | +3.2 | -0.2 to +6.6 | -3.5 to +10.3 | cnn near full DiD(full ctrl): 6; diffusion near full DiD(full ctrl): 4 |
| r0.80: CNN DiD - diffusion DiD (diffusion all draws) | gap | +32.1 | +25.2 to +39.2 | +23.5 to +41.0 | cnn near r0.80 DiD(full ctrl): 8; diffusion near r0.80 DiD(full ctrl): 4 |
| r0.80: CNN DiD - diffusion DiD (diffusion draw 0) | gap | +30.8 | +23.7 to +38.1 | +22.1 to +39.5 | cnn near r0.80 DiD(full ctrl): 8; diffusion near r0.80 d0 DiD(full ctrl): 1 |
| r0.95: CNN DiD - diffusion DiD (diffusion all draws) | gap | +63.8 | +55.7 to +71.5 | +52.8 to +73.7 | cnn near r0.95 DiD(full ctrl): 8; diffusion near r0.95 DiD(full ctrl): 4 |
| r0.95: CNN DiD - diffusion DiD (diffusion draw 0) | gap | +62.7 | +54.5 to +70.4 | +51.5 to +72.9 | cnn near r0.95 DiD(full ctrl): 8; diffusion near r0.95 d0 DiD(full ctrl): 2 |
| far: CNN DiD - diffusion DiD (diffusion all draws) | gap | -9.8 | -14.4 to -5.5 | -17.7 to -1.9 | cnn far full DiD(full ctrl): 6; diffusion far full DiD(full ctrl): 4 |

## CNN twin shift minus diffusion twin shift (SD)

| quantity | metric | point | subject-only 95% | two-level 95% | runs |
|---|---|---|---|---|---|
| full: CNN twin shift - diffusion twin shift (diffusion all draws) | twin | +0.16 | +0.15 to +0.18 | +0.02 to +0.28 | cnn near full all: 6; diffusion near full all: 6 |
| full: CNN twin shift - diffusion twin shift (diffusion draw 0) | twin | +0.16 | +0.15 to +0.18 | +0.03 to +0.28 | cnn near full all: 6; diffusion near full d0: 6 |
| r0.80: CNN twin shift - diffusion twin shift (diffusion all draws) | twin | +1.17 | +1.12 to +1.22 | +1.01 to +1.37 | cnn near r0.80 all: 8; diffusion near r0.80 all: 4 |
| r0.80: CNN twin shift - diffusion twin shift (diffusion draw 0) | twin | +1.13 | +1.08 to +1.17 | +0.98 to +1.32 | cnn near r0.80 all: 8; diffusion near r0.80 d0: 1 |
| r0.95: CNN twin shift - diffusion twin shift (diffusion all draws) | twin | +2.30 | +2.25 to +2.36 | +1.80 to +2.81 | cnn near r0.95 all: 8; diffusion near r0.95 all: 3 |
| r0.95: CNN twin shift - diffusion twin shift (diffusion draw 0) | twin | +2.28 | +2.23 to +2.34 | +1.77 to +2.79 | cnn near r0.95 all: 8; diffusion near r0.95 d0: 1 |
| far: CNN twin shift - diffusion twin shift (diffusion all draws) | twin | -0.23 | -0.26 to -0.20 | -0.40 to -0.03 | cnn far full all: 6; diffusion far full all: 6 |

