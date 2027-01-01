# RQ4 latent counterfactuals, headline cell t0 0.5, cfg 3 (full grid in cf_table.csv)

```
             model gen   n  eff_D  eff_D_lo  eff_D_hi  bias_change  bias_change_lo  bias_change_hi  valid  tea_effectiveness  tea_amplification  eff_D_mde95
   cf_ctrl_full_s0   A 100  0.347     0.319     0.376       -1.048          -1.096          -0.997   0.51              0.007              2.041        0.029
   cf_ctrl_full_s0   B 100  0.160     0.154     0.166       -0.439          -0.458          -0.419   0.44              0.010              2.266        0.006
cf_ctrl_n740_d0_s0   A 100  0.338     0.311     0.366       -1.036          -1.084          -0.985   0.65              0.007              2.047        0.028
cf_ctrl_n740_d0_s0   B 100  0.166     0.159     0.172       -0.432          -0.451          -0.412   0.31              0.010              2.104        0.007
        cf_full_s0   A 100  0.375     0.347     0.404       -0.530          -0.576          -0.481   0.54              0.007              1.251        0.029
        cf_full_s0   B 100  0.179     0.173     0.185       -0.153          -0.175          -0.132   0.69              0.010              0.831        0.006
     cf_r095_d0_s0   A 100  0.416     0.391     0.442       -0.571          -0.641          -0.498   0.60              0.008              1.268        0.026
     cf_r095_d0_s0   B 100  0.251     0.242     0.259       -0.202          -0.260          -0.145   0.51              0.012              1.207        0.009

Paired biased minus control (headline):
       biased            control gen  t0  cfg  n_common  headline  eff_D_diff  eff_D_lo  eff_D_hi  bias_change_diff  bias_change_lo  bias_change_hi  tea_amplification_diff  tea_amplification_lo  tea_amplification_hi  valid_diff  valid_lo  valid_hi
cf_r095_d0_s0 cf_ctrl_n740_d0_s0   A 0.5  3.0       100      True       0.078     0.067     0.090             0.465           0.414           0.519                  -0.779                -0.862                -0.700       -0.05     -0.12      0.02
cf_r095_d0_s0 cf_ctrl_n740_d0_s0   B 0.5  3.0       100      True       0.085     0.077     0.092             0.230           0.179           0.281                  -0.898                -0.983                -0.816        0.20      0.12      0.28
   cf_full_s0    cf_ctrl_full_s0   A 0.5  3.0       100      True       0.027     0.020     0.035             0.518           0.501           0.533                  -0.790                -0.844                -0.734        0.03     -0.06      0.12
   cf_full_s0    cf_ctrl_full_s0   B 0.5  3.0       100      True       0.020     0.018     0.021             0.286           0.269           0.303                  -1.435                -1.497                -1.372        0.25      0.16      0.34
```
