# Far CNN: biased vs matched no_bias control (paired over common bias subjects)

```
           biased               control           map  n_common  mass_biased  mass_control  mass_diff  mass_lo  mass_hi  auroc_biased  auroc_control  auroc_diff  auroc_lo  auroc_hi  mass_mirror_biased  mass_mirror_control  mass_mirror_diff  mass_mirror_lo  mass_mirror_hi  mass_over_mirror_biased  mass_over_mirror_control
   cnn_cnn_far_s0    cnn_cnn_farctrl_s0      model:ig        80        0.036         0.022      0.015    0.013    0.016         0.685          0.484       0.202     0.192     0.212               0.020                0.018             0.001           0.001           0.002                    1.727                     1.158
   cnn_cnn_far_s0    cnn_cnn_farctrl_s0 model:gradcam        80        0.021         0.011      0.010    0.008    0.011         0.614          0.438       0.176     0.154     0.196               0.014                0.014            -0.000          -0.002           0.002                    1.456                     0.797
   cnn_cnn_far_s1    cnn_cnn_farctrl_s1      model:ig        80        0.034         0.019      0.015    0.014    0.017         0.704          0.464       0.240     0.230     0.251               0.019                0.016             0.003           0.003           0.004                    1.710                     1.237
   cnn_cnn_far_s1    cnn_cnn_farctrl_s1 model:gradcam        80        0.032         0.005      0.027    0.025    0.029         0.714          0.277       0.437     0.416     0.457               0.022                0.011             0.010           0.009           0.012                    1.419                     0.375
   cnn_cnn_far_s2    cnn_cnn_farctrl_s2      model:ig        80        0.047         0.023      0.024    0.021    0.026         0.710          0.491       0.219     0.212     0.226               0.021                0.020             0.001           0.000           0.001                    2.234                     1.119
   cnn_cnn_far_s2    cnn_cnn_farctrl_s2 model:gradcam        80        0.030         0.005      0.025    0.023    0.027         0.678          0.207       0.471     0.438     0.501               0.013                0.012             0.001          -0.000           0.002                    2.403                     0.374
   cnn_cnn_far_s3    cnn_cnn_farctrl_s3      model:ig        80        0.026         0.026      0.000   -0.001    0.001         0.616          0.524       0.092     0.082     0.102               0.016                0.018            -0.002          -0.003          -0.002                    1.584                     1.329
   cnn_cnn_far_s3    cnn_cnn_farctrl_s3 model:gradcam        80        0.013         0.008      0.005    0.004    0.006         0.388          0.342       0.045     0.022     0.068               0.012                0.015            -0.003          -0.005          -0.002                    1.069                     0.529
POOLED_4seeds_far POOLED_4seeds_farctrl      model:ig        80        0.036         0.022      0.014    0.012    0.015         0.679          0.491       0.188     0.181     0.195               0.019                0.018             0.001           0.001           0.001                    1.829                     1.200
POOLED_4seeds_far POOLED_4seeds_farctrl model:gradcam        80        0.024         0.007      0.017    0.015    0.018         0.598          0.316       0.282     0.270     0.294               0.015                0.013             0.002           0.001           0.002                    1.656                     0.518

CNN far twin shift (SD units, bias subjects):
           run  n  twin_shift_z     lo    hi  restricted_to_controls
    cnn_far_s0 80         0.358  0.327 0.410                    True
    cnn_far_s1 80         1.035  0.944 1.173                    True
cnn_farctrl_s0 80         0.029  0.022 0.037                    True
cnn_farctrl_s1 80        -0.000 -0.007 0.007                    True
    cnn_far_s2 80         0.692  0.636 0.778                    True
    cnn_far_s3 80         0.553  0.509 0.623                    True
cnn_farctrl_s2 80         0.019  0.010 0.028                    True
cnn_farctrl_s3 80         0.025  0.017 0.034                    True
```
