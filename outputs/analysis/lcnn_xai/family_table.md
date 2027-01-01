# Family comparison on the identical latent grid (lcnn vs diffusion), 248 bias subjects

Cells show seed mean [min, max] (k seeds). lcnn: seed-level bootstrap intervals are in family_table.csv; diffusion has 2 seeds (range only).

```
far_full biased
  lcnn      ig       AUROC of E                         0.806 [0.788, 0.833] (k=4)
  lcnn      ig       mass in E                          0.012 [0.011, 0.012] (k=4)
  lcnn      ig       mass / mirror mass                 4.572 [3.296, 6.019] (k=4)
  lcnn      igsum    AUROC of E                         0.761 [0.747, 0.779] (k=4)
  lcnn      igsum    mass in E                          0.012 [0.011, 0.013] (k=4)
  lcnn      igsum    mass / mirror mass                 4.608 [3.257, 5.653] (k=4)
  lcnn      gradcam  AUROC of E                         0.746 [0.572, 0.832] (k=4)
  lcnn      gradcam  mass in E                          0.007 [0.006, 0.008] (k=4)
  lcnn      gradcam  mass / mirror mass                 1.657 [1.177, 1.824] (k=4)
  lcnn      model    gap (points)                       17.907 [11.320, 22.060] (k=4)
  lcnn      model    twin shift (SD, bias subjects)     0.746 [0.646, 0.895] (k=4)
  lcnn      ig       partial rho (E)                    0.401 [0.344, 0.443] (k=4)
  lcnn      ig       partial rho (E+label+S+D)          0.427 [0.367, 0.495] (k=4)
  lcnn      gradcam  partial rho (E)                    0.477 [0.215, 0.645] (k=4)
  lcnn      gradcam  partial rho (E+label+S+D)          0.213 [0.043, 0.372] (k=4)
  diffusion native   AUROC of E                         0.965 [0.960, 0.970] (k=2)
  diffusion native   mass in E                          0.059 [0.056, 0.062] (k=2)
  diffusion native   mass / mirror mass                 9.705 [9.370, 10.040] (k=2)
  diffusion native   partial rho (E)                    0.346 [0.275, 0.418] (k=2)
  diffusion native   partial rho (E+label+S+D)          0.318 [0.234, 0.402] (k=2)
far_full control
  lcnn      ig       AUROC of E                         0.361 [0.341, 0.389] (k=4)
  lcnn      ig       mass in E                          0.001 [0.001, 0.001] (k=4)
  lcnn      ig       mass / mirror mass                 0.283 [0.234, 0.359] (k=4)
  lcnn      igsum    AUROC of E                         0.388 [0.377, 0.402] (k=4)
  lcnn      igsum    mass in E                          0.001 [0.001, 0.001] (k=4)
  lcnn      igsum    mass / mirror mass                 0.293 [0.235, 0.364] (k=4)
  lcnn      gradcam  AUROC of E                         0.515 [0.364, 0.679] (k=4)
  lcnn      gradcam  mass in E                          0.005 [0.005, 0.006] (k=4)
  lcnn      gradcam  mass / mirror mass                 1.251 [1.126, 1.413] (k=4)
  lcnn      model    gap (points)                       -2.605 [-3.750, -1.730] (k=4)
  lcnn      model    twin shift (SD, bias subjects)     -0.001 [-0.008, 0.004] (k=4)
  lcnn      ig       partial rho (E)                    -0.133 [-0.519, 0.203] (k=4)
  lcnn      ig       partial rho (E+label+S+D)          0.024 [-0.129, 0.217] (k=4)
  lcnn      gradcam  partial rho (E)                    -0.541 [-0.795, -0.102] (k=4)
  lcnn      gradcam  partial rho (E+label+S+D)          -0.057 [-0.189, 0.018] (k=4)
  diffusion native   AUROC of E                         0.901 [0.892, 0.910] (k=2)
  diffusion native   mass in E                          0.030 [0.029, 0.031] (k=2)
  diffusion native   mass / mirror mass                 3.710 [3.703, 3.717] (k=2)
  diffusion native   partial rho (E)                    -0.101 [-0.129, -0.072] (k=2)
  diffusion native   partial rho (E+label+S+D)          -0.105 [-0.193, -0.018] (k=2)
near_full biased
  lcnn      ig       AUROC of E                         0.942 [0.936, 0.950] (k=4)
  lcnn      ig       mass in E                          0.046 [0.038, 0.051] (k=4)
  lcnn      ig       mass / mirror mass                 5.723 [4.596, 7.288] (k=4)
  lcnn      igsum    AUROC of E                         0.909 [0.904, 0.915] (k=4)
  lcnn      igsum    mass in E                          0.042 [0.039, 0.047] (k=4)
  lcnn      igsum    mass / mirror mass                 4.919 [3.664, 6.135] (k=4)
  lcnn      gradcam  AUROC of E                         0.503 [0.393, 0.616] (k=4)
  lcnn      gradcam  mass in E                          0.004 [0.004, 0.004] (k=4)
  lcnn      gradcam  mass / mirror mass                 1.003 [0.972, 1.063] (k=4)
  lcnn      model    gap (points)                       18.758 [17.930, 19.490] (k=4)
  lcnn      model    twin shift (SD, bias subjects)     0.721 [0.656, 0.848] (k=4)
  lcnn      ig       partial rho (E)                    0.527 [0.406, 0.757] (k=4)
  lcnn      ig       partial rho (E+label+S+D)          0.362 [0.297, 0.397] (k=4)
  lcnn      gradcam  partial rho (E)                    0.386 [-0.149, 0.680] (k=4)
  lcnn      gradcam  partial rho (E+label+S+D)          0.192 [0.007, 0.334] (k=4)
  diffusion native   AUROC of E                         0.962 [0.959, 0.965] (k=2)
  diffusion native   mass in E                          0.054 [0.054, 0.054] (k=2)
  diffusion native   mass / mirror mass                 9.644 [9.121, 10.167] (k=2)
  diffusion native   partial rho (E)                    0.564 [0.507, 0.621] (k=2)
  diffusion native   partial rho (E+label+S+D)          0.254 [0.170, 0.337] (k=2)
near_full control
  lcnn      ig       AUROC of E                         0.928 [0.906, 0.946] (k=4)
  lcnn      ig       mass in E                          0.025 [0.021, 0.032] (k=4)
  lcnn      ig       mass / mirror mass                 4.475 [3.489, 5.413] (k=4)
  lcnn      igsum    AUROC of E                         0.888 [0.858, 0.926] (k=4)
  lcnn      igsum    mass in E                          0.025 [0.020, 0.029] (k=4)
  lcnn      igsum    mass / mirror mass                 4.533 [3.016, 5.782] (k=4)
  lcnn      gradcam  AUROC of E                         0.425 [0.371, 0.521] (k=4)
  lcnn      gradcam  mass in E                          0.004 [0.004, 0.004] (k=4)
  lcnn      gradcam  mass / mirror mass                 1.015 [0.973, 1.046] (k=4)
  lcnn      model    gap (points)                       -2.605 [-3.750, -1.730] (k=4)
  lcnn      model    twin shift (SD, bias subjects)     0.114 [0.097, 0.143] (k=4)
  lcnn      ig       partial rho (E)                    0.083 [-0.131, 0.340] (k=4)
  lcnn      ig       partial rho (E+label+S+D)          0.233 [0.045, 0.481] (k=4)
  lcnn      gradcam  partial rho (E)                    -0.521 [-0.614, -0.448] (k=4)
  lcnn      gradcam  partial rho (E+label+S+D)          0.158 [0.023, 0.243] (k=4)
  diffusion native   AUROC of E                         0.964 [0.961, 0.967] (k=2)
  diffusion native   mass in E                          0.060 [0.059, 0.061] (k=2)
  diffusion native   mass / mirror mass                 10.190 [9.687, 10.693] (k=2)
  diffusion native   partial rho (E)                    0.673 [0.647, 0.699] (k=2)
  diffusion native   partial rho (E+label+S+D)          0.335 [0.317, 0.353] (k=2)
near_r095 biased
  lcnn      ig       AUROC of E                         0.973 [0.969, 0.976] (k=4)
  lcnn      ig       mass in E                          0.058 [0.053, 0.063] (k=4)
  lcnn      ig       mass / mirror mass                 3.533 [3.128, 4.219] (k=4)
  lcnn      igsum    AUROC of E                         0.943 [0.935, 0.955] (k=4)
  lcnn      igsum    mass in E                          0.056 [0.051, 0.061] (k=4)
  lcnn      igsum    mass / mirror mass                 3.895 [2.952, 5.426] (k=4)
  lcnn      gradcam  AUROC of E                         0.644 [0.569, 0.726] (k=4)
  lcnn      gradcam  mass in E                          0.004 [0.004, 0.005] (k=4)
  lcnn      gradcam  mass / mirror mass                 1.026 [0.981, 1.103] (k=4)
  lcnn      model    gap (points)                       87.435 [85.020, 88.240] (k=4)
  lcnn      model    twin shift (SD, bias subjects)     3.064 [2.914, 3.267] (k=4)
  lcnn      ig       partial rho (E)                    0.215 [0.048, 0.311] (k=4)
  lcnn      ig       partial rho (E+label+S+D)          0.311 [0.222, 0.378] (k=4)
  lcnn      gradcam  partial rho (E)                    0.127 [0.015, 0.221] (k=4)
  lcnn      gradcam  partial rho (E+label+S+D)          0.253 [0.138, 0.314] (k=4)
  diffusion native   AUROC of E                         0.977 [0.976, 0.979] (k=2)
  diffusion native   mass in E                          0.089 [0.088, 0.090] (k=2)
  diffusion native   mass / mirror mass                 8.883 [8.461, 9.304] (k=2)
  diffusion native   partial rho (E)                    0.728 [0.713, 0.743] (k=2)
  diffusion native   partial rho (E+label+S+D)          0.108 [0.071, 0.145] (k=2)
near_r095 control
  lcnn      ig       AUROC of E                         0.934 [0.923, 0.954] (k=4)
  lcnn      ig       mass in E                          0.027 [0.020, 0.038] (k=4)
  lcnn      ig       mass / mirror mass                 3.085 [1.320, 4.382] (k=4)
  lcnn      igsum    AUROC of E                         0.899 [0.871, 0.918] (k=4)
  lcnn      igsum    mass in E                          0.026 [0.019, 0.038] (k=4)
  lcnn      igsum    mass / mirror mass                 3.061 [1.214, 4.655] (k=4)
  lcnn      gradcam  AUROC of E                         0.466 [0.355, 0.548] (k=4)
  lcnn      gradcam  mass in E                          0.004 [0.004, 0.004] (k=4)
  lcnn      gradcam  mass / mirror mass                 0.974 [0.933, 0.997] (k=4)
  lcnn      model    gap (points)                       -3.797 [-4.490, -3.110] (k=4)
  lcnn      model    twin shift (SD, bias subjects)     0.135 [0.099, 0.160] (k=4)
  lcnn      ig       partial rho (E)                    0.061 [-0.115, 0.334] (k=4)
  lcnn      ig       partial rho (E+label+S+D)          0.274 [0.131, 0.386] (k=4)
  lcnn      gradcam  partial rho (E)                    -0.570 [-0.621, -0.466] (k=4)
  lcnn      gradcam  partial rho (E+label+S+D)          0.020 [-0.150, 0.191] (k=4)
  diffusion native   AUROC of E                         0.965 [0.960, 0.970] (k=2)
  diffusion native   mass in E                          0.064 [0.063, 0.064] (k=2)
  diffusion native   mass / mirror mass                 13.702 [12.993, 14.412] (k=2)
  diffusion native   partial rho (E)                    0.625 [0.596, 0.653] (k=2)
  diffusion native   partial rho (E+label+S+D)          0.251 [0.250, 0.251] (k=2)
```

Contrasts (biased minus control, lcnn; diffusion rows copied from outputs/analysis/xai_cpu/far/contrasts.csv):

```
   family               cell                         statistic                                                                               contrast  estimate     lo     hi  n_seeds_biased  n_seeds_control
     lcnn           far_full                          ig auroc                                                      biased - control (seed bootstrap)     0.445  0.421  0.470             4.0              4.0
     lcnn           far_full                           ig mass                                                      biased - control (seed bootstrap)     0.011  0.010  0.011             4.0              4.0
     lcnn           far_full               ig mass_over_mirror                                                      biased - control (seed bootstrap)     4.289  3.374  5.327             4.0              4.0
     lcnn           far_full                       igsum auroc                                                      biased - control (seed bootstrap)     0.373  0.358  0.389             4.0              4.0
     lcnn           far_full                        igsum mass                                                      biased - control (seed bootstrap)     0.011  0.011  0.012             4.0              4.0
     lcnn           far_full            igsum mass_over_mirror                                                      biased - control (seed bootstrap)     4.315  3.351  5.104             4.0              4.0
     lcnn           far_full                     gradcam auroc                                                      biased - control (seed bootstrap)     0.232  0.078  0.374             4.0              4.0
     lcnn           far_full                      gradcam mass                                                      biased - control (seed bootstrap)     0.002  0.001  0.003             4.0              4.0
     lcnn           far_full          gradcam mass_over_mirror                                                      biased - control (seed bootstrap)     0.406  0.087  0.639             4.0              4.0
     lcnn           far_full                   twin shift (SD)                                                      biased - control (seed bootstrap)     0.747  0.649  0.843             4.0              4.0
     lcnn           far_full                      gap (points)                                                      biased - control (seed bootstrap)    20.512 16.085 23.888             4.0              4.0
     lcnn          near_full                          ig auroc                                                      biased - control (seed bootstrap)     0.014 -0.004  0.032             4.0              4.0
     lcnn          near_full                           ig mass                                                      biased - control (seed bootstrap)     0.021  0.015  0.027             4.0              4.0
     lcnn          near_full               ig mass_over_mirror                                                      biased - control (seed bootstrap)     1.248  0.026  2.548             4.0              4.0
     lcnn          near_full                       igsum auroc                                                      biased - control (seed bootstrap)     0.020 -0.004  0.043             4.0              4.0
     lcnn          near_full                        igsum mass                                                      biased - control (seed bootstrap)     0.017  0.013  0.022             4.0              4.0
     lcnn          near_full            igsum mass_over_mirror                                                      biased - control (seed bootstrap)     0.386 -1.324  2.014             4.0              4.0
     lcnn          near_full                     gradcam auroc                                                      biased - control (seed bootstrap)     0.079 -0.035  0.189             4.0              4.0
     lcnn          near_full                      gradcam mass                                                      biased - control (seed bootstrap)     0.000  0.000  0.000             4.0              4.0
     lcnn          near_full          gradcam mass_over_mirror                                                      biased - control (seed bootstrap)    -0.011 -0.051  0.037             4.0              4.0
     lcnn          near_full                   twin shift (SD)                                                      biased - control (seed bootstrap)     0.607  0.546  0.695             4.0              4.0
     lcnn          near_full                      gap (points)                                                      biased - control (seed bootstrap)    21.362 20.398 22.392             4.0              4.0
     lcnn          near_r095                          ig auroc                                                      biased - control (seed bootstrap)     0.038  0.025  0.049             4.0              4.0
     lcnn          near_r095                           ig mass                                                      biased - control (seed bootstrap)     0.032  0.023  0.039             4.0              4.0
     lcnn          near_r095               ig mass_over_mirror                                                      biased - control (seed bootstrap)     0.448 -0.721  1.714             4.0              4.0
     lcnn          near_r095                       igsum auroc                                                      biased - control (seed bootstrap)     0.044  0.026  0.065             4.0              4.0
     lcnn          near_r095                        igsum mass                                                      biased - control (seed bootstrap)     0.030  0.022  0.038             4.0              4.0
     lcnn          near_r095            igsum mass_over_mirror                                                      biased - control (seed bootstrap)     0.834 -0.724  2.410             4.0              4.0
     lcnn          near_r095                     gradcam auroc                                                      biased - control (seed bootstrap)     0.178  0.078  0.282             4.0              4.0
     lcnn          near_r095                      gradcam mass                                                      biased - control (seed bootstrap)     0.000  0.000  0.001             4.0              4.0
     lcnn          near_r095          gradcam mass_over_mirror                                                      biased - control (seed bootstrap)     0.052  0.006  0.107             4.0              4.0
     lcnn          near_r095                   twin shift (SD)                                                      biased - control (seed bootstrap)     2.929  2.801  3.069             4.0              4.0
     lcnn          near_r095                      gap (points)                                                      biased - control (seed bootstrap)    91.232 89.578 92.385             4.0              4.0
     lcnn           far_full                partial rho ig (E)                                                   biased - control (subject bootstrap)     0.535  0.426  0.628             4.0              4.0
     lcnn          near_full                partial rho ig (E)                                                   biased - control (subject bootstrap)     0.444  0.279  0.621             4.0              4.0
     lcnn          near_r095                partial rho ig (E)                                                   biased - control (subject bootstrap)     0.154 -0.032  0.353             4.0              4.0
     lcnn         far - near                partial rho ig (E)                                       DiD (far biased-control) - (near biased-control)     0.091 -0.105  0.269             NaN              NaN
     lcnn         far - near                partial rho ig (E) control far - control near (the same no-bias checkpoints, identical training, scored on far and on near images)    -0.216 -0.361 -0.052             NaN              NaN
     lcnn           far_full      partial rho ig (E+label+S+D)                                                   biased - control (subject bootstrap)     0.403  0.296  0.500             4.0              4.0
     lcnn          near_full      partial rho ig (E+label+S+D)                                                   biased - control (subject bootstrap)     0.129  0.029  0.233             4.0              4.0
     lcnn          near_r095      partial rho ig (E+label+S+D)                                                   biased - control (subject bootstrap)     0.037 -0.097  0.167             4.0              4.0
     lcnn         far - near      partial rho ig (E+label+S+D)                                       DiD (far biased-control) - (near biased-control)     0.275  0.128  0.407             NaN              NaN
     lcnn         far - near      partial rho ig (E+label+S+D) control far - control near (the same no-bias checkpoints, identical training, scored on far and on near images)    -0.209 -0.307 -0.092             NaN              NaN
     lcnn           far_full           partial rho gradcam (E)                                                   biased - control (subject bootstrap)     1.018  0.919  1.118             4.0              4.0
     lcnn          near_full           partial rho gradcam (E)                                                   biased - control (subject bootstrap)     0.907  0.773  1.018             4.0              4.0
     lcnn          near_r095           partial rho gradcam (E)                                                   biased - control (subject bootstrap)     0.697  0.515  0.853             4.0              4.0
     lcnn         far - near           partial rho gradcam (E)                                       DiD (far biased-control) - (near biased-control)     0.111 -0.029  0.254             NaN              NaN
     lcnn         far - near           partial rho gradcam (E) control far - control near (the same no-bias checkpoints, identical training, scored on far and on near images)    -0.020 -0.124  0.083             NaN              NaN
     lcnn           far_full partial rho gradcam (E+label+S+D)                                                   biased - control (subject bootstrap)     0.270  0.135  0.408             4.0              4.0
     lcnn          near_full partial rho gradcam (E+label+S+D)                                                   biased - control (subject bootstrap)     0.034 -0.080  0.167             4.0              4.0
     lcnn          near_r095 partial rho gradcam (E+label+S+D)                                                   biased - control (subject bootstrap)     0.233  0.061  0.401             4.0              4.0
     lcnn         far - near partial rho gradcam (E+label+S+D)                                       DiD (far biased-control) - (near biased-control)     0.235  0.046  0.417             NaN              NaN
     lcnn         far - near partial rho gradcam (E+label+S+D) control far - control near (the same no-bias checkpoints, identical training, scored on far and on near images)    -0.215 -0.356 -0.066             NaN              NaN
diffusion far/near (2 seeds)                   partial rho (E)                                                            C1 far biased - far control     0.447  0.256  0.607             2.0              2.0
diffusion far/near (2 seeds)                   partial rho (E)                                                          C2 near biased - near control    -0.109 -0.176 -0.063             2.0              2.0
diffusion far/near (2 seeds)                   partial rho (E)                                                                       C3 DiD (C1 - C2)     0.556  0.371  0.723             2.0              2.0
diffusion far/near (2 seeds)                   partial rho (E)                                                          C4 control far - control near    -0.773 -0.898 -0.541             2.0              2.0
diffusion far/near (2 seeds)         partial rho (E+label+S+D)                                                            C1 far biased - far control     0.423  0.260  0.562             2.0              2.0
diffusion far/near (2 seeds)         partial rho (E+label+S+D)                                                          C2 near biased - near control    -0.081 -0.184  0.042             2.0              2.0
diffusion far/near (2 seeds)         partial rho (E+label+S+D)                                                                       C3 DiD (C1 - C2)     0.505  0.321  0.661             2.0              2.0
diffusion far/near (2 seeds)         partial rho (E+label+S+D)                                                          C4 control far - control near    -0.441 -0.613 -0.257             2.0              2.0
diffusion far/near (2 seeds)            mean native|auroc_0.25                                                            C1 far biased - far control     0.064  0.059  0.069             2.0              2.0
diffusion far/near (2 seeds)            mean native|auroc_0.25                                                          C2 near biased - near control    -0.002 -0.006  0.002             2.0              2.0
diffusion far/near (2 seeds)            mean native|auroc_0.25                                                                       C3 DiD (C1 - C2)     0.066  0.059  0.072             2.0              2.0
diffusion far/near (2 seeds)            mean native|auroc_0.25                                                          C4 control far - control near    -0.063 -0.068 -0.057             2.0              2.0
```