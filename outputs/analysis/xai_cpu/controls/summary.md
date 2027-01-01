# Biased vs matched no_bias control maps (paired over common bias subjects)

```
                   biased                   control           map  n_common  mass_biased  mass_control  mass_diff  mass_lo  mass_hi  auroc_biased  auroc_control  auroc_diff  auroc_lo  auroc_hi  mass_mirror_biased  mass_mirror_control  mass_mirror_diff  mass_mirror_lo  mass_mirror_hi  mass_over_mirror_biased  mass_over_mirror_control
   diffusion_diff_full_s0    diffusion_ctrl_full_s0  model:native       248        0.054         0.059     -0.005   -0.006   -0.004         0.959          0.961      -0.002    -0.008     0.004               0.006                0.006            -0.000          -0.000           0.000                   13.231                    17.254
   diffusion_diff_full_s1    diffusion_ctrl_full_s1  model:native       248        0.054         0.061     -0.007   -0.008   -0.006         0.965          0.967      -0.002    -0.006     0.002               0.005                0.006            -0.000          -0.001          -0.000                   16.937                    16.824
diffusion_diff_r095_d0_s0 diffusion_ctrl_n740_d0_s0  model:native       248        0.088         0.063      0.025    0.023    0.028         0.979          0.960       0.018     0.014     0.023               0.009                0.005             0.005           0.004           0.005                   17.238                    23.247
diffusion_diff_r095_d0_s1 diffusion_ctrl_n740_d0_s1  model:native       248        0.090         0.064      0.026    0.023    0.029         0.976          0.970       0.006     0.001     0.011               0.011                0.004             0.006           0.005           0.007                   12.260                    20.334
diffusion_diff_r095_d1_s0 diffusion_ctrl_n740_d1_s0  model:native       248        0.087         0.062      0.026    0.023    0.029         0.980          0.966       0.015     0.011     0.019               0.010                0.006             0.004           0.003           0.005                   14.938                    16.523
diffusion_diff_r095_d2_s0 diffusion_ctrl_n740_d2_s0  model:native       248        0.093         0.062      0.031    0.028    0.034         0.982          0.965       0.017     0.013     0.021               0.010                0.006             0.004           0.003           0.004                   19.337                    17.675
          cnn_cnn_full_s0      cnn_cnn_ctrl_full_s0      model:ig        80        0.028         0.021      0.008    0.007    0.008         0.903          0.750       0.152     0.144     0.159               0.030                0.020             0.009           0.009           0.010                    0.933                     0.980
       cnn_cnn_r095_d0_s0      cnn_cnn_ctrl_n740_s0      model:ig        80        0.032         0.017      0.015    0.014    0.016         0.921          0.618       0.302     0.285     0.319               0.022                0.010             0.013           0.012           0.013                    1.467                     1.738
          cnn_cnn_full_s0      cnn_cnn_ctrl_full_s0 model:gradcam        80        0.026         0.024      0.002    0.001    0.004         0.813          0.787       0.026    -0.004     0.056               0.013                0.011             0.002           0.001           0.004                    1.997                     2.129
       cnn_cnn_r095_d0_s0      cnn_cnn_ctrl_n740_s0 model:gradcam        80        0.027         0.019      0.007    0.005    0.010         0.783          0.728       0.055     0.022     0.086               0.028                0.008             0.021           0.019           0.022                    0.983                     2.213

Control twin shift (diffusion, G1):
            run  n_bias  twin_shift_z
   ctrl_full_s0     248         0.150
   ctrl_full_s1     248         0.180
ctrl_n740_d0_s0     248         0.171
ctrl_n740_d0_s1     248         0.158
ctrl_n740_d1_s0     248         0.156
ctrl_n740_d2_s0     248         0.171
diff_r095_d1_s0     248         0.719
diff_r095_d2_s0     248         0.759

CNN twin shift (biased and control, G2):
             run  n  twin_shift_z
     cnn_full_s0 80         0.344
  cnn_r095_d0_s0 80         3.278
cnn_ctrl_full_s0 80         0.030
cnn_ctrl_n740_s0 80         0.021
cnn_ctrl_full_s1 80         0.022
cnn_ctrl_n740_s1 80         0.008
cnn_ctrl_n740_s2 80         0.007
cnn_ctrl_n740_s3 80         0.061
     cnn_full_s1 80         0.309
  cnn_r095_d0_s1 80         2.799
```
