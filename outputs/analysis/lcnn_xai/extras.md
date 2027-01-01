# lcnn secondary audit checks (mean [min, max] over 4 seeds) and diffusion reference

```
far_full biased (k=4)
   ig_steps                           16.000 [16.000, 16.000]
   median_rel_resid                   0.020 [0.009, 0.031]
   max_rel_resid                      7.648 [0.262, 24.799]
   patch ig:morf_signed               0.029 [0.020, 0.050]
   patch ig:lerf_signed               0.018 [-0.004, 0.048]
   patch ig:morf_abs                  0.008 [-0.014, 0.034]
   patch gradcam:morf_signed          -0.001 [-0.004, 0.001]
   patch gradcam:lerf_signed          -0.000 [-0.001, 0.000]
   patch random                       0.002 [0.002, 0.002]
   rand ig fc only                    0.562 [0.380, 0.883]
   rand ig to conv1                   0.200 [0.181, 0.213]
   blind ig overlap                   0.000 [0.000, 0.000]
   blind ig p                         1.000 [1.000, 1.000]
   rand gradcam fc only               0.343 [0.091, 0.675]
   rand gradcam to conv1              0.341 [0.207, 0.491]
   blind gradcam overlap              0.000 [0.000, 0.000]
   blind gradcam p                    1.000 [1.000, 1.000]
far_full control (k=4)
   ig_steps                           16.000 [16.000, 16.000]
   median_rel_resid                   0.007 [0.005, 0.010]
   max_rel_resid                      0.383 [0.266, 0.556]
   patch ig:morf_signed               0.308 [0.037, 0.697]
   patch ig:lerf_signed               -0.265 [-0.949, 0.085]
   patch ig:morf_abs                  0.076 [-0.186, 0.232]
   patch gradcam:morf_signed          -0.019 [-0.062, -0.000]
   patch gradcam:lerf_signed          0.002 [-0.006, 0.010]
   patch random                       -0.035 [-0.124, 0.019]
   rand ig fc only                    0.540 [0.427, 0.744]
   rand ig to conv1                   0.098 [0.088, 0.105]
   blind ig overlap                   0.000 [0.000, 0.000]
   blind ig p                         1.000 [1.000, 1.000]
   rand gradcam fc only               0.038 [-0.451, 0.528]
   rand gradcam to conv1              0.122 [-0.273, 0.469]
   blind gradcam overlap              0.000 [0.000, 0.000]
   blind gradcam p                    1.000 [1.000, 1.000]
near_full biased (k=4)
   ig_steps                           16.000 [16.000, 16.000]
   median_rel_resid                   0.007 [0.006, 0.009]
   max_rel_resid                      0.899 [0.035, 3.012]
   patch ig:morf_signed               0.172 [0.148, 0.184]
   patch ig:lerf_signed               0.161 [0.142, 0.185]
   patch ig:morf_abs                  0.394 [0.347, 0.431]
   patch gradcam:morf_signed          0.000 [-0.000, 0.000]
   patch gradcam:lerf_signed          0.000 [-0.000, 0.000]
   patch random                       0.003 [0.003, 0.003]
   rand ig fc only                    0.589 [0.316, 0.830]
   rand ig to conv1                   0.118 [0.109, 0.126]
   blind ig overlap                   0.229 [0.167, 0.333]
   blind ig p                         0.007 [0.000, 0.016]
   rand gradcam fc only               0.252 [0.011, 0.493]
   rand gradcam to conv1              0.228 [-0.067, 0.700]
   blind gradcam overlap              0.000 [0.000, 0.000]
   blind gradcam p                    1.000 [1.000, 1.000]
near_full control (k=4)
   ig_steps                           16.000 [16.000, 16.000]
   median_rel_resid                   0.008 [0.005, 0.011]
   max_rel_resid                      1.614 [0.317, 5.031]
   patch ig:morf_signed               0.166 [0.068, 0.337]
   patch ig:lerf_signed               0.132 [0.074, 0.208]
   patch ig:morf_abs                  0.220 [0.129, 0.351]
   patch gradcam:morf_signed          -0.000 [-0.000, 0.000]
   patch gradcam:lerf_signed          0.000 [-0.000, 0.000]
   patch random                       0.001 [-0.003, 0.004]
   rand ig fc only                    0.525 [0.364, 0.748]
   rand ig to conv1                   0.104 [0.099, 0.108]
   blind ig overlap                   0.062 [0.000, 0.167]
   blind ig p                         0.513 [0.015, 1.000]
   rand gradcam fc only               0.033 [-0.279, 0.551]
   rand gradcam to conv1              0.055 [-0.383, 0.479]
   blind gradcam overlap              0.000 [0.000, 0.000]
   blind gradcam p                    1.000 [1.000, 1.000]
near_r095 biased (k=4)
   ig_steps                           16.000 [16.000, 16.000]
   median_rel_resid                   0.017 [0.004, 0.026]
   max_rel_resid                      5.357 [0.027, 17.184]
   patch ig:morf_signed               0.214 [0.180, 0.233]
   patch ig:lerf_signed               0.153 [0.142, 0.171]
   patch ig:morf_abs                  0.389 [0.355, 0.441]
   patch gradcam:morf_signed          0.000 [-0.000, 0.000]
   patch gradcam:lerf_signed          -0.000 [-0.000, 0.000]
   patch random                       0.003 [0.003, 0.003]
   rand ig fc only                    0.803 [0.616, 0.886]
   rand ig to conv1                   0.098 [0.092, 0.101]
   blind ig overlap                   0.396 [0.333, 0.417]
   blind ig p                         0.000 [0.000, 0.000]
   rand gradcam fc only               -0.162 [-0.561, 0.458]
   rand gradcam to conv1              0.001 [-0.362, 0.571]
   blind gradcam overlap              0.000 [0.000, 0.000]
   blind gradcam p                    1.000 [1.000, 1.000]
near_r095 control (k=4)
   ig_steps                           16.000 [16.000, 16.000]
   median_rel_resid                   0.014 [0.007, 0.019]
   max_rel_resid                      1.763 [0.527, 4.851]
   patch ig:morf_signed               -0.675 [-2.283, 0.245]
   patch ig:lerf_signed               0.873 [0.077, 2.742]
   patch ig:morf_abs                  0.416 [-0.046, 1.301]
   patch gradcam:morf_signed          -0.000 [-0.000, 0.000]
   patch gradcam:lerf_signed          0.000 [-0.000, 0.000]
   patch random                       -0.104 [-0.392, 0.006]
   rand ig fc only                    0.562 [0.373, 0.767]
   rand ig to conv1                   0.110 [0.087, 0.122]
   blind ig overlap                   0.125 [0.083, 0.167]
   blind ig p                         0.030 [0.015, 0.047]
   rand gradcam fc only               0.126 [-0.032, 0.334]
   rand gradcam to conv1              0.466 [0.284, 0.730]
   blind gradcam overlap              0.000 [0.000, 0.000]
   blind gradcam p                    1.000 [1.000, 1.000]
```

Diffusion reference (patching recovery, native map; control rows are checkpoints without the bias):
```
       cell                       run  native:morf_signed  native:lerf_signed  random  rand_native
  near_full    diffusion_diff_full_s0               0.069               0.091   0.002          NaN
  near_full    diffusion_diff_full_s1               0.081               0.033  -0.015          NaN
  near_r095 diffusion_diff_r095_d0_s0               0.118               0.109   0.003          NaN
  near_r095 diffusion_diff_r095_d0_s1               0.204              -0.174   0.003          NaN
 far_biased               far_full_s0               0.011               0.017   0.001        0.070
 far_biased               far_full_s1               0.023               0.030   0.002        0.070
   far_ctrl           farctrl_full_s0               0.106              -0.231  -0.040        0.071
   far_ctrl           farctrl_full_s1               0.379              -0.267   0.129        0.085
near_biased              diff_full_s0               0.069               0.091   0.002       -0.030
near_biased              diff_full_s1               0.081               0.033  -0.015       -0.035
  near_ctrl              ctrl_full_s0              -0.039               0.301   0.049       -0.040
  near_ctrl              ctrl_full_s1               0.015               0.286  -0.017       -0.018
```