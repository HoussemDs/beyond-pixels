# CNN gap with seed-level uncertainty (matched-validation rule, points)

| scenario | subset | seeds | per-seed gaps | mean | subject-only 95% interval (seeds fixed) | two-level 95% interval (seeds and subjects) |
|---|---|---|---|---|---|---|
| far_bias | full d0 | 2 | +5.3, +29.1 | +17.2 | [+10.4, +24.3] | [+0.8, +34.3] |
| near_bias | full d0 | 4 | +8.5, +9.5, +22.6, -0.3 | +10.1 | [+3.3, +16.7] | [+0.1, +21.1] |
| near_bias | r0.80 d0 | 4 | +43.1, +55.1, +60.8, +38.5 | +49.4 | [+42.1, +56.9] | [+38.2, +61.2] |
| near_bias | r0.95 d0 | 4 | +94.9, +87.5, +96.3, +77.7 | +89.1 | [+85.3, +92.7] | [+80.1, +96.3] |
| no_bias | full d0 | 2 | -0.9, -1.6 | -1.3 | [-7.6, +5.2] | [-7.9, +5.7] |
| no_bias | n740 d0 | 4 | -2.5, -2.2, -0.4, -1.5 | -1.7 | [-8.1, +5.4] | [-8.3, +5.6] |
