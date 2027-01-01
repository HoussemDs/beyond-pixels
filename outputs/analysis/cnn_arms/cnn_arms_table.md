# Raw-volume CNN (v2): regularisation arms and draw replicates

Gap = aligned minus conflicting accuracy (points), matched-validation checkpoint rule, own test images, one trained network per seed. Escape = gap < 20 with accuracy >= 80; collapsed = accuracy < 60 (did not learn, gap near 0 is not an escape). Source: outputs/manifest.csv (usable v2 rows), script scripts/cnn_arms_table.py. Seeds are the unit; n is 2 to 4 per arm, so intervals are not given for arm means (range and SD instead).

## Table 1. near_bias r0.95, arms (draw 0 unless stated)

| arm | draw | n | seeds | per-seed gap | mean | SD | min..max | accuracy | collapsed | escapes (gap<20, acc>=80) | below every base run, learned |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 4 | 0,1,2,3 | +94.9, +87.5, +96.3, +77.7 | +89.1 | 8.5 | +77.7..+96.3 | 75.7 | 0 | 0 | 0 |
| base | 1 | 2 | 0,1 | +97.8, +89.7 | +93.8 | 5.7 | +89.7..+97.8 | 74.5 | 0 | 0 | 0 |
| base | 2 | 2 | 0,1 | +94.1, +75.2 | +84.7 | 13.4 | +75.2..+94.1 | 76.7 | 0 | 0 | 1 |
| base | 0-2 pooled | 8 | 0,1,2,3,0,1,0,1 | +94.9, +87.5, +96.3, +77.7, +97.8, +89.7, +94.1, +75.2 | +89.1 | 8.6 | +75.2..+97.8 | 75.6 | 0 | 0 | 1 |
| dropout | 0 | 2 | 0,1 | +89.7, +95.6 | +92.7 | 4.2 | +89.7..+95.6 | 74.8 | 0 | 0 | 0 |
| aug | 0 | 2 | 0,1 | +76.2, +77.9 | +77.0 | 1.2 | +76.2..+77.9 | 77.4 | 0 | 0 | 0 |
| stab | 0 | 4 | 0,1,2,3 | +92.7, +94.9, +86.8, +83.8 | +89.5 | 5.1 | +83.8..+94.9 | 75.6 | 0 | 0 | 0 |
| all | 0 | 4 | 0,1,2,3 | -3.1, +9.0, +50.4, +92.4 | +37.2 | 43.3 | -3.1..+92.4 | 74.7 | 1 | 1 | 2 |
| augdrop | 0 | 4 | 0,1,2,3 | +62.5, +5.5, +33.3, +0.4 | +25.4 | 28.6 | +0.4..+62.5 | 74.2 | 1 | 1 | 3 |
| augstab | 0 | 4 | 0,1,2,3 | +7.5, +85.8, +78.9, +27.6 | +49.9 | 38.4 | +7.5..+85.8 | 81.7 | 0 | 1 | 2 |
| dropstab | 0 | 2 | 0,1 | +89.0, +94.1 | +91.5 | 3.6 | +89.0..+94.1 | 75.1 | 0 | 0 | 0 |
| stab (stale BN, superseded) | 0 | 2 | 0,1 | +95.6, +98.5 | +97.1 | 2.1 | +95.6..+98.5 | 73.6 | 0 | 0 | 0 |
| all (stale BN, superseded) | 0 | 4 | 0,1,2,3 | +9.8, +8.0, +0.4, +0.4 | +4.6 | 4.9 | +0.4..+9.8 | 68.1 | 2 | 2 | 2 |

## Table 2. Base arm in every cell and the no-bias controls

| scenario | subset | draw | arm | n | seeds | per-seed gap | mean | SD | min..max | accuracy |
|---|---|---|---|---|---|---|---|---|---|---|
| far_bias | full | 0 | base | 4 | 0,1,2,3 | +5.3, +29.1, +17.1, +18.5 | +17.5 | 9.8 | +5.3..+29.1 | 86.1 |
| near_bias | full | 0 | base | 6 | 0,1,2,3,4,5 | +8.5, +9.5, +22.6, -0.3, +17.2, +15.4 | +12.1 | 8.0 | -0.3..+22.6 | 86.0 |
| near_bias | r0.80 | 0 | base | 4 | 0,1,2,3 | +43.1, +55.2, +60.9, +38.5 | +49.4 | 10.4 | +38.5..+60.9 | 83.9 |
| near_bias | r0.80 | 1 | base | 2 | 0,1 | +51.2, +58.4 | +54.8 | 5.1 | +51.2..+58.4 | 82.9 |
| near_bias | r0.80 | 2 | base | 2 | 0,1 | +56.6, +50.8 | +53.7 | 4.1 | +50.8..+56.6 | 83.6 |
| near_bias | r0.95 | 0 | base | 4 | 0,1,2,3 | +94.9, +87.5, +96.3, +77.7 | +89.1 | 8.5 | +77.7..+96.3 | 75.7 |
| near_bias | r0.95 | 1 | base | 2 | 0,1 | +97.8, +89.7 | +93.8 | 5.7 | +89.7..+97.8 | 74.5 |
| near_bias | r0.95 | 2 | base | 2 | 0,1 | +94.1, +75.2 | +84.7 | 13.4 | +75.2..+94.1 | 76.7 |
| no_bias | full | 0 | base | 2 | 0,1 | -0.9, -1.6 | -1.3 | 0.5 | -1.6..-0.9 | 85.5 |
| no_bias | n740 | 0 | base | 4 | 0,1,2,3 | -2.5, -2.2, -0.4, -1.5 | -1.7 | 0.9 | -2.5..-0.4 | 84.8 |
| no_bias | n740 | 0 | all (stale BN, superseded) | 2 | 0,1 | -2.0, -1.0 | -1.5 | 0.7 | -2.0..-1.0 | 84.6 |

## Table 3. Tests against base (seeds as units, exact; NOT corrected unless the Holm column says so)

| arm | reference | test | arm | ref | p | p Holm (7 arms) |
|---|---|---|---|---|---|---|
| dropout | base d0 (n=4) | Fisher exact, escape fraction (gap<20 and acc>=80), arm greater | 0/2 | 0/4 | 1.000 | 1.000 |
| dropout | base d0 (n=4) | Fisher exact, escape fraction (gap<30 and acc>=80), arm greater | 0/2 | 0/4 | 1.000 | 1.000 |
| dropout | base d0 (n=4) | Fisher exact, escape fraction (gap<20, collapsed runs count), arm greater | 0/2 | 0/4 | 1.000 | 1.000 |
| dropout | base d0 (n=4) | exact permutation, difference in mean gap (arm lower) | +92.7 | +89.1 | 0.733 | 1.000 |
| dropout | base d0 (n=4) | exact permutation, difference in SD of gap (two-sided; large SD = bimodality) | 4.2 | 8.5 | 0.667 | 1.000 |
| dropout | base d0-2 (n=8) | Fisher exact, escape fraction (gap<20 and acc>=80), arm greater | 0/2 | 0/8 | 1.000 | 1.000 |
| dropout | base d0-2 (n=8) | Fisher exact, escape fraction (gap<30 and acc>=80), arm greater | 0/2 | 0/8 | 1.000 | 1.000 |
| dropout | base d0-2 (n=8) | Fisher exact, escape fraction (gap<20, collapsed runs count), arm greater | 0/2 | 0/8 | 1.000 | 1.000 |
| dropout | base d0-2 (n=8) | exact permutation, difference in mean gap (arm lower) | +92.7 | +89.1 | 0.689 | 1.000 |
| dropout | base d0-2 (n=8) | exact permutation, difference in SD of gap (two-sided; large SD = bimodality) | 4.2 | 8.6 | 0.622 | 1.000 |
| aug | base d0 (n=4) | Fisher exact, escape fraction (gap<20 and acc>=80), arm greater | 0/2 | 0/4 | 1.000 | 1.000 |
| aug | base d0 (n=4) | Fisher exact, escape fraction (gap<30 and acc>=80), arm greater | 0/2 | 0/4 | 1.000 | 1.000 |
| aug | base d0 (n=4) | Fisher exact, escape fraction (gap<20, collapsed runs count), arm greater | 0/2 | 0/4 | 1.000 | 1.000 |
| aug | base d0 (n=4) | exact permutation, difference in mean gap (arm lower) | +77.0 | +89.1 | 0.133 | 0.533 |
| aug | base d0 (n=4) | exact permutation, difference in SD of gap (two-sided; large SD = bimodality) | 1.2 | 8.5 | 0.200 | 1.000 |
| aug | base d0-2 (n=8) | Fisher exact, escape fraction (gap<20 and acc>=80), arm greater | 0/2 | 0/8 | 1.000 | 1.000 |
| aug | base d0-2 (n=8) | Fisher exact, escape fraction (gap<30 and acc>=80), arm greater | 0/2 | 0/8 | 1.000 | 1.000 |
| aug | base d0-2 (n=8) | Fisher exact, escape fraction (gap<20, collapsed runs count), arm greater | 0/2 | 0/8 | 1.000 | 1.000 |
| aug | base d0-2 (n=8) | exact permutation, difference in mean gap (arm lower) | +77.0 | +89.1 | 0.111 | 0.444 |
| aug | base d0-2 (n=8) | exact permutation, difference in SD of gap (two-sided; large SD = bimodality) | 1.2 | 8.6 | 0.178 | 0.889 |
| stab | base d0 (n=4) | Fisher exact, escape fraction (gap<20 and acc>=80), arm greater | 0/4 | 0/4 | 1.000 | 1.000 |
| stab | base d0 (n=4) | Fisher exact, escape fraction (gap<30 and acc>=80), arm greater | 0/4 | 0/4 | 1.000 | 1.000 |
| stab | base d0 (n=4) | Fisher exact, escape fraction (gap<20, collapsed runs count), arm greater | 0/4 | 0/4 | 1.000 | 1.000 |
| stab | base d0 (n=4) | exact permutation, difference in mean gap (arm lower) | +89.5 | +89.1 | 0.529 | 1.000 |
| stab | base d0 (n=4) | exact permutation, difference in SD of gap (two-sided; large SD = bimodality) | 5.1 | 8.5 | 0.371 | 1.000 |
| stab | base d0-2 (n=8) | Fisher exact, escape fraction (gap<20 and acc>=80), arm greater | 0/4 | 0/8 | 1.000 | 1.000 |
| stab | base d0-2 (n=8) | Fisher exact, escape fraction (gap<30 and acc>=80), arm greater | 0/4 | 0/8 | 1.000 | 1.000 |
| stab | base d0-2 (n=8) | Fisher exact, escape fraction (gap<20, collapsed runs count), arm greater | 0/4 | 0/8 | 1.000 | 1.000 |
| stab | base d0-2 (n=8) | exact permutation, difference in mean gap (arm lower) | +89.5 | +89.1 | 0.527 | 1.000 |
| stab | base d0-2 (n=8) | exact permutation, difference in SD of gap (two-sided; large SD = bimodality) | 5.1 | 8.6 | 0.378 | 1.000 |
| all | base d0 (n=4) | Fisher exact, escape fraction (gap<20 and acc>=80), arm greater | 1/4 | 0/4 | 0.500 | 1.000 |
| all | base d0 (n=4) | Fisher exact, escape fraction (gap<30 and acc>=80), arm greater | 1/4 | 0/4 | 0.500 | 1.000 |
| all | base d0 (n=4) | Fisher exact, escape fraction (gap<20, collapsed runs count), arm greater | 2/4 | 0/4 | 0.214 | 1.000 |
| all | base d0 (n=4) | exact permutation, difference in mean gap (arm lower) | +37.2 | +89.1 | 0.043 | 0.257 |
| all | base d0 (n=4) | exact permutation, difference in SD of gap (two-sided; large SD = bimodality) | 43.3 | 8.5 | 0.114 | 0.800 |
| all | base d0-2 (n=8) | Fisher exact, escape fraction (gap<20 and acc>=80), arm greater | 1/4 | 0/8 | 0.333 | 1.000 |
| all | base d0-2 (n=8) | Fisher exact, escape fraction (gap<30 and acc>=80), arm greater | 1/4 | 0/8 | 0.333 | 1.000 |
| all | base d0-2 (n=8) | Fisher exact, escape fraction (gap<20, collapsed runs count), arm greater | 2/4 | 0/8 | 0.091 | 0.636 |
| all | base d0-2 (n=8) | exact permutation, difference in mean gap (arm lower) | +37.2 | +89.1 | 0.010 | 0.061 |
| all | base d0-2 (n=8) | exact permutation, difference in SD of gap (two-sided; large SD = bimodality) | 43.3 | 8.6 | 0.099 | 0.636 |
| augdrop | base d0 (n=4) | Fisher exact, escape fraction (gap<20 and acc>=80), arm greater | 1/4 | 0/4 | 0.500 | 1.000 |
| augdrop | base d0 (n=4) | Fisher exact, escape fraction (gap<30 and acc>=80), arm greater | 1/4 | 0/4 | 0.500 | 1.000 |
| augdrop | base d0 (n=4) | Fisher exact, escape fraction (gap<20, collapsed runs count), arm greater | 2/4 | 0/4 | 0.214 | 1.000 |
| augdrop | base d0 (n=4) | exact permutation, difference in mean gap (arm lower) | +25.4 | +89.1 | 0.014 | 0.100 |
| augdrop | base d0 (n=4) | exact permutation, difference in SD of gap (two-sided; large SD = bimodality) | 28.6 | 8.5 | 0.257 | 1.000 |
| augdrop | base d0-2 (n=8) | Fisher exact, escape fraction (gap<20 and acc>=80), arm greater | 1/4 | 0/8 | 0.333 | 1.000 |
| augdrop | base d0-2 (n=8) | Fisher exact, escape fraction (gap<30 and acc>=80), arm greater | 1/4 | 0/8 | 0.333 | 1.000 |
| augdrop | base d0-2 (n=8) | Fisher exact, escape fraction (gap<20, collapsed runs count), arm greater | 2/4 | 0/8 | 0.091 | 0.636 |
| augdrop | base d0-2 (n=8) | exact permutation, difference in mean gap (arm lower) | +25.4 | +89.1 | 0.002 | 0.014 |
| augdrop | base d0-2 (n=8) | exact permutation, difference in SD of gap (two-sided; large SD = bimodality) | 28.6 | 8.6 | 0.341 | 1.000 |
| augstab | base d0 (n=4) | Fisher exact, escape fraction (gap<20 and acc>=80), arm greater | 1/4 | 0/4 | 0.500 | 1.000 |
| augstab | base d0 (n=4) | Fisher exact, escape fraction (gap<30 and acc>=80), arm greater | 2/4 | 0/4 | 0.214 | 1.000 |
| augstab | base d0 (n=4) | Fisher exact, escape fraction (gap<20, collapsed runs count), arm greater | 1/4 | 0/4 | 0.500 | 1.000 |
| augstab | base d0 (n=4) | exact permutation, difference in mean gap (arm lower) | +49.9 | +89.1 | 0.043 | 0.257 |
| augstab | base d0 (n=4) | exact permutation, difference in SD of gap (two-sided; large SD = bimodality) | 38.4 | 8.5 | 0.429 | 1.000 |
| augstab | base d0-2 (n=8) | Fisher exact, escape fraction (gap<20 and acc>=80), arm greater | 1/4 | 0/8 | 0.333 | 1.000 |
| augstab | base d0-2 (n=8) | Fisher exact, escape fraction (gap<30 and acc>=80), arm greater | 2/4 | 0/8 | 0.091 | 0.636 |
| augstab | base d0-2 (n=8) | Fisher exact, escape fraction (gap<20, collapsed runs count), arm greater | 1/4 | 0/8 | 0.333 | 1.000 |
| augstab | base d0-2 (n=8) | exact permutation, difference in mean gap (arm lower) | +49.9 | +89.1 | 0.014 | 0.071 |
| augstab | base d0-2 (n=8) | exact permutation, difference in SD of gap (two-sided; large SD = bimodality) | 38.4 | 8.6 | 0.091 | 0.636 |
| dropstab | base d0 (n=4) | Fisher exact, escape fraction (gap<20 and acc>=80), arm greater | 0/2 | 0/4 | 1.000 | 1.000 |
| dropstab | base d0 (n=4) | Fisher exact, escape fraction (gap<30 and acc>=80), arm greater | 0/2 | 0/4 | 1.000 | 1.000 |
| dropstab | base d0 (n=4) | Fisher exact, escape fraction (gap<20, collapsed runs count), arm greater | 0/2 | 0/4 | 1.000 | 1.000 |
| dropstab | base d0 (n=4) | exact permutation, difference in mean gap (arm lower) | +91.5 | +89.1 | 0.600 | 1.000 |
| dropstab | base d0 (n=4) | exact permutation, difference in SD of gap (two-sided; large SD = bimodality) | 3.6 | 8.5 | 0.533 | 1.000 |
| dropstab | base d0-2 (n=8) | Fisher exact, escape fraction (gap<20 and acc>=80), arm greater | 0/2 | 0/8 | 1.000 | 1.000 |
| dropstab | base d0-2 (n=8) | Fisher exact, escape fraction (gap<30 and acc>=80), arm greater | 0/2 | 0/8 | 1.000 | 1.000 |
| dropstab | base d0-2 (n=8) | Fisher exact, escape fraction (gap<20, collapsed runs count), arm greater | 0/2 | 0/8 | 1.000 | 1.000 |
| dropstab | base d0-2 (n=8) | exact permutation, difference in mean gap (arm lower) | +91.5 | +89.1 | 0.556 | 1.000 |
| dropstab | base d0-2 (n=8) | exact permutation, difference in SD of gap (two-sided; large SD = bimodality) | 3.6 | 8.6 | 0.556 | 1.000 |
| POOLED all+augdrop+augstab (post hoc) | base d0 (n=4) | Fisher exact, escape fraction (gap<20 and acc>=80), arm greater | 3/12 | 0/4 | 0.393 | n/a |
| POOLED all+augdrop+augstab (post hoc) | base d0 (n=4) | exact permutation, difference in mean gap (arm lower) | +37.5 | +89.1 | 0.005 | n/a |
| POOLED all+augdrop+augstab (post hoc) | base d0-2 (n=8) | Fisher exact, escape fraction (gap<20 and acc>=80), arm greater | 3/12 | 0/8 | 0.193 | n/a |
| POOLED all+augdrop+augstab (post hoc) | base d0-2 (n=8) | exact permutation, difference in mean gap (arm lower) | +37.5 | +89.1 | <0.001 | n/a |
| POST HOC: all+augdrop+augstab (aug inside) | no-aug runs: base d0-2, dropout, stab, dropstab | Fisher exact, escape fraction (gap<20, collapsed runs count), arm greater | 5/12 | 0/16 | 0.008 | n/a |
| POST HOC: all+augdrop+augstab (aug inside) | no-aug runs: base d0-2, dropout, stab, dropstab | Fisher exact, escape fraction (gap<20 and acc>=80), arm greater | 3/12 | 0/16 | 0.067 | n/a |

## Table 4. Draw versus seed variance, base arm (unbalanced one-way ANOVA components, small n)

| cell | draws | runs | seeds per draw | draw means | SD within draw (seed) | SD between draws | draw share of variance | range of draw means | permutation p (F) | SD all runs | range |
|---|---|---|---|---|---|---|---|---|---|---|---|
| near_bias r0.80 | 3 | 8 | 4/2/2 | +49.4, +54.8, +53.7 | 8.5 | 0.0 | 0.00 | 5.4 | 0.762 | 7.7 | +38.5 to +60.9 |
| near_bias r0.95 | 3 | 8 | 4/2/2 | +89.1, +93.8, +84.7 | 9.3 | 0.0 | 0.00 | 9.1 | 0.637 | 8.6 | +75.2 to +97.8 |

## Table 5. Latent-input CNN arms (5 seeds, r0.95 draw 0 and matched no_bias n740 control)

| scenario | arm | n | per-seed gap | mean | min..max | accuracy | seeds with gap < 20 |
|---|---|---|---|---|---|---|---|
| near_bias | all | 5 | +94.9, +87.5, +91.6, +96.3, +94.1 | +92.9 | +87.5..+96.3 | 74.6 | 0 |
| near_bias | all_gn | 5 | +97.1, +90.4, +97.1, +96.3, +94.1 | +95.0 | +90.4..+97.1 | 74.1 | 0 |
| near_bias | aug | 5 | +83.3, +82.1, +85.8, +92.7, +92.7 | +87.3 | +82.1..+92.7 | 76.0 | 0 |
| near_bias | augdrop | 5 | +84.3, +86.8, +89.7, +83.1, +90.4 | +86.9 | +83.1..+90.4 | 76.3 | 0 |
| near_bias | augstab | 5 | +97.1, +93.4, +97.1, +96.3, +95.6 | +95.9 | +93.4..+97.1 | 73.9 | 0 |
| near_bias | base | 5 | +79.9, +81.8, +87.5, +89.7, +79.9 | +83.8 | +79.9..+89.7 | 77.0 | 0 |
| near_bias | base_b4 | 5 | +74.7, +72.5, +79.4, +80.2, +70.3 | +75.4 | +70.3..+80.2 | 79.3 | 0 |
| near_bias | base_b64 | 5 | +79.9, +78.1, +76.7, +80.6, +77.9 | +78.6 | +76.7..+80.6 | 78.2 | 0 |
| near_bias | base_gn | 5 | +84.3, +89.4, +93.4, +84.3, +77.2 | +85.7 | +77.2..+93.4 | 76.5 | 0 |
| near_bias | dropout | 5 | +78.4, +89.0, +81.1, +86.5, +76.9 | +82.4 | +76.9..+89.0 | 77.3 | 0 |
| near_bias | dropstab | 5 | +91.9, +83.8, +91.2, +91.2, +82.1 | +88.0 | +82.1..+91.9 | 75.9 | 0 |
| near_bias | stab | 5 | +94.9, +89.0, +91.9, +89.0, +85.0 | +89.9 | +85.0..+94.9 | 75.4 | 0 |
| no_bias | all | 5 | -2.5, -2.0, -2.5, -0.9, -2.3 | -2.0 | -2.5..-0.9 | 84.8 | 5 |
| no_bias | all_gn | 5 | -1.7, -1.7, -3.5, -2.5, -3.7 | -2.6 | -3.7..-1.7 | 84.8 | 5 |
| no_bias | aug | 5 | -3.8, -2.2, -1.5, -3.2, -2.3 | -2.6 | -3.8..-1.5 | 84.7 | 5 |
| no_bias | augdrop | 5 | -3.7, -1.5, -2.0, +0.0, -2.0 | -1.8 | -3.7..+0.0 | 84.7 | 5 |
| no_bias | augstab | 5 | -2.5, -1.5, -1.5, -2.3, -1.7 | -1.9 | -2.5..-1.5 | 84.8 | 5 |
| no_bias | base | 5 | -1.7, -3.0, -3.0, -3.5, -2.3 | -2.7 | -3.5..-1.7 | 84.7 | 5 |
| no_bias | base_b4 | 5 | -1.5, -2.8, -3.3, -1.6, -2.6 | -2.4 | -3.3..-1.5 | 84.2 | 5 |
| no_bias | base_b64 | 5 | -2.5, -1.7, -2.2, -1.2, -2.7 | -2.1 | -2.7..-1.2 | 85.0 | 5 |
| no_bias | base_gn | 5 | -3.5, -3.6, -2.3, -1.7, -1.7 | -2.6 | -3.6..-1.7 | 84.6 | 5 |
| no_bias | dropout | 5 | -3.8, -2.3, -2.4, -2.0, -2.3 | -2.6 | -3.8..-2.0 | 84.2 | 5 |
| no_bias | dropstab | 5 | -2.9, -1.5, -2.8, -1.7, -1.7 | -2.1 | -2.9..-1.5 | 84.8 | 5 |
| no_bias | stab | 5 | -1.5, -1.7, -3.7, -1.2, -1.2 | -1.9 | -3.7..-1.2 | 85.0 | 5 |
